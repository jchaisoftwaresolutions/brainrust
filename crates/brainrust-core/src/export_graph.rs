use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use chrono::Utc;
use rusqlite::params;
use serde::{Deserialize, Serialize};

use crate::vault::{
    CallerContext, ChunkStateSnapshot, MutationDelta, MutationRecord, Vault, VaultKind,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportFormat {
    Markdown,
    Jsonl,
}

impl ExportFormat {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "jsonl" | "json" | "ndjson" => Self::Jsonl,
            _ => Self::Markdown,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Markdown => "markdown",
            Self::Jsonl => "jsonl",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportedChunk {
    pub chunk_id: String,
    pub project_id: String,
    pub user_id: String,
    pub agent_id: String,
    pub trust_tier: String,
    pub temperature: String,
    pub created_at: String,
    pub created_at_epoch: i64,
    pub source_file: Option<String>,
    pub source_span: Option<String>,
    pub verbatim_text: String,
    pub tombstoned: bool,
    pub tombstone_reason: Option<String>,
    pub superseded_by: Option<String>,
    pub retired_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportedOverride {
    pub override_id: String,
    pub project_id: String,
    pub wrong_claim: String,
    pub corrected_fact: String,
    pub created_at: String,
    pub active: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaultExportSnapshot {
    pub vault_name: String,
    pub vault_kind: String,
    pub local_inference_only: bool,
    pub hot_chunks: Vec<ExportedChunk>,
    pub cold_chunks: Vec<ExportedChunk>,
    pub tombstoned_chunks: Vec<ExportedChunk>,
    pub overrides: Vec<ExportedOverride>,
    pub mutations: Vec<MutationRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportStats {
    pub vault_name: String,
    pub out_dir: String,
    pub format: String,
    pub hot_count: usize,
    pub cold_count: usize,
    pub tombstone_count: usize,
    pub override_count: usize,
    pub mutation_count: usize,
    pub written_files: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceGraphNode {
    pub source_label: String,
    pub hot_chunks: usize,
    pub cold_chunks: usize,
    pub tombstoned_chunks: usize,
    pub total_chars: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkGraphLeaf {
    pub chunk_id: String,
    pub temperature: String,
    pub tombstoned: bool,
    pub tombstone_reason: Option<String>,
    pub trust_tier: String,
    pub created_at: String,
    pub char_len: usize,
    pub source_label: String,
    pub preview: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectGraphNode {
    pub project_id: String,
    pub hot_chunks: usize,
    pub cold_chunks: usize,
    pub tombstoned_chunks: usize,
    pub active_overrides: usize,
    pub total_chars: usize,
    pub sources: Vec<SourceGraphNode>,
    pub sample_chunks: Vec<ChunkGraphLeaf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaultGraphSummary {
    pub vault_name: String,
    pub vault_kind: String,
    pub local_inference_only: bool,
    pub breakglass_locked: bool,
    pub total_hot_chunks: usize,
    pub total_cold_chunks: usize,
    pub total_tombstoned_chunks: usize,
    pub total_active_overrides: usize,
    pub total_chars: usize,
    pub projects: Vec<ProjectGraphNode>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SectionAction {
    TombstoneSection,
    ArchiveSection,
    PurgeTombstoned,
}

impl SectionAction {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "tombstone_section" | "forget_section" | "tombstone" | "forget" => {
                Ok(Self::TombstoneSection)
            }
            "archive_section" | "archive" | "cold" => Ok(Self::ArchiveSection),
            "purge_tombstoned" | "purge" => Ok(Self::PurgeTombstoned),
            other => bail!(
                "Unknown section action '{other}'. Expected tombstone_section, archive_section, or purge_tombstoned"
            ),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SectionActionOutcome {
    pub vault_name: String,
    pub project_id: String,
    pub source_filter: Option<String>,
    pub action: String,
    pub affected_chunks: usize,
    pub tx_id: Option<String>,
    pub reversible: bool,
}

pub fn source_label_for(source_file: Option<&str>, agent_id: &str) -> String {
    if let Some(sf) = source_file {
        let trimmed = sf.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    let ag = agent_id.trim();
    if ag.is_empty() {
        "agent:unknown".to_string()
    } else {
        format!("agent:{ag}")
    }
}

fn truncate_preview(text: &str, max_chars: usize) -> String {
    let single_line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if single_line.chars().count() <= max_chars {
        single_line
    } else {
        let mut out: String = single_line.chars().take(max_chars).collect();
        out.push('…');
        out
    }
}

fn render_chunks_markdown(
    vault_name: &str,
    section_title: &str,
    empty_note: &str,
    chunks: &[ExportedChunk],
    include_tombstone_meta: bool,
) -> String {
    let mut out = String::new();
    out.push_str(&format!("# BrainRust Export — `{vault_name}` ({section_title})\n\n"));
    out.push_str(&format!("- **Total Records**: {}\n\n", chunks.len()));

    if chunks.is_empty() {
        out.push_str(&format!("_{empty_note}_\n"));
        return out;
    }

    let mut current_project: Option<&str> = None;
    for c in chunks {
        if current_project != Some(c.project_id.as_str()) {
            current_project = Some(c.project_id.as_str());
            out.push_str(&format!("## Project: `{}`\n\n", c.project_id));
        }
        let src = source_label_for(c.source_file.as_deref(), &c.agent_id);
        out.push_str(&format!("### `{}`\n", c.chunk_id));
        out.push_str(&format!(
            "- **Created**: `{}` | **Tier**: `{}` | **Temp**: `{}` | **Source**: `{}`\n",
            c.created_at, c.trust_tier, c.temperature, src
        ));
        if let Some(span) = &c.source_span {
            if !span.trim().is_empty() {
                out.push_str(&format!("- **Span**: `{}`\n", span.trim()));
            }
        }
        if include_tombstone_meta {
            out.push_str(&format!(
                "- **Retired At**: `{}` | **Reason**: `{}`",
                c.retired_at.as_deref().unwrap_or("unknown"),
                c.tombstone_reason.as_deref().unwrap_or("unspecified")
            ));
            if let Some(sup) = &c.superseded_by {
                if !sup.trim().is_empty() {
                    out.push_str(&format!(" | **Superseded By**: `{sup}`"));
                }
            }
            out.push('\n');
        }
        out.push_str("\n```text\n");
        out.push_str(c.verbatim_text.trim_end());
        out.push_str("\n```\n\n");
    }

    out
}

impl VaultExportSnapshot {
    /// Render deterministic, Git-diff-friendly Markdown audit files (no volatile export timestamps).
    pub fn render_markdown_files(&self) -> Vec<(String, String)> {
        let hot_md = render_chunks_markdown(
            &self.vault_name,
            "Active Hot Memory",
            "No active hot memory chunks.",
            &self.hot_chunks,
            false,
        );
        let cold_md = render_chunks_markdown(
            &self.vault_name,
            "Cold Archive",
            "No active cold archive chunks.",
            &self.cold_chunks,
            false,
        );
        let tomb_md = render_chunks_markdown(
            &self.vault_name,
            "Tombstones (Retired / Forgotten Memories)",
            "No tombstoned chunks.",
            &self.tombstoned_chunks,
            true,
        );

        let mut ovr_md = format!(
            "# BrainRust Export — `{}` (Human Overrides)\n\n- **Total Overrides**: {}\n\n",
            self.vault_name,
            self.overrides.len()
        );
        if self.overrides.is_empty() {
            ovr_md.push_str("_No human overrides recorded._\n");
        } else {
            let mut cur_proj: Option<&str> = None;
            for o in &self.overrides {
                if cur_proj != Some(o.project_id.as_str()) {
                    cur_proj = Some(o.project_id.as_str());
                    ovr_md.push_str(&format!("## Project: `{}`\n\n", o.project_id));
                }
                let status = if o.active { "ACTIVE" } else { "UNDONE/INACTIVE" };
                ovr_md.push_str(&format!(
                    "### `{}` ({status})\n- **Created**: `{}`\n- **Wrong Claim**: {}\n- **Corrected Fact**: {}\n\n",
                    o.override_id,
                    o.created_at,
                    o.wrong_claim.trim(),
                    o.corrected_fact.trim()
                ));
            }
        }

        let mut ledger_md = format!(
            "# BrainRust Export — `{}` (Mutation Ledger)\n\n- **Total Logged Transactions**: {}\n\n",
            self.vault_name,
            self.mutations.len()
        );
        if self.mutations.is_empty() {
            ledger_md.push_str("_No mutations recorded._\n");
        } else {
            for m in &self.mutations {
                let state = if m.undone {
                    format!(
                        "UNDONE at {}",
                        m.undone_at.as_deref().unwrap_or("unknown")
                    )
                } else {
                    "ACTIVE".to_string()
                };
                ledger_md.push_str(&format!(
                    "- **`{}`** (`{}`) [{}] — `{}` by `{}` (`{}`): {}\n",
                    m.tx_id, m.action, state, m.created_at, m.user_id, m.agent_id, m.summary
                ));
            }
        }

        vec![
            ("active_hot.md".to_string(), hot_md),
            ("cold_archive.md".to_string(), cold_md),
            ("overrides.md".to_string(), ovr_md),
            ("tombstones.md".to_string(), tomb_md),
            ("mutation_ledger.md".to_string(), ledger_md),
        ]
    }

    /// Render deterministic JSONL files (one JSON object per line, sorted deterministically).
    pub fn render_jsonl_files(&self) -> Result<Vec<(String, String)>> {
        fn to_jsonl<T: Serialize>(items: &[T]) -> Result<String> {
            let mut buf = String::new();
            for item in items {
                buf.push_str(&serde_json::to_string(item)?);
                buf.push('\n');
            }
            Ok(buf)
        }

        Ok(vec![
            ("active_hot.jsonl".to_string(), to_jsonl(&self.hot_chunks)?),
            (
                "cold_archive.jsonl".to_string(),
                to_jsonl(&self.cold_chunks)?,
            ),
            ("overrides.jsonl".to_string(), to_jsonl(&self.overrides)?),
            (
                "tombstones.jsonl".to_string(),
                to_jsonl(&self.tombstoned_chunks)?,
            ),
            (
                "mutation_ledger.jsonl".to_string(),
                to_jsonl(&self.mutations)?,
            ),
        ])
    }
}

impl Vault {
    /// Collect a deterministic plain-text audit snapshot of this vault.
    ///
    /// For `VaultKind::BreakGlass`, requires `allow_breakglass == true` AND an active
    /// human-approved Break-Glass lease.
    pub fn export_snapshot(
        &self,
        allow_breakglass: bool,
        caller: &CallerContext,
    ) -> Result<VaultExportSnapshot> {
        if self.meta.vault_kind == VaultKind::BreakGlass {
            if !allow_breakglass {
                bail!(
                    "Vault '{}' is a Break-Glass vault and is excluded from plain-text export unless explicitly requested",
                    self.meta.vault_name
                );
            }
            if !self.has_valid_breakglass_lease()? {
                bail!(
                    "Vault '{}' is locked. Approve an active Break-Glass lease before exporting plain-text records",
                    self.meta.vault_name
                );
            }
        }

        let mut stmt = self.conn.prepare(
            "SELECT c.chunk_id, c.project_id, c.user_id, c.agent_id, c.trust_tier, c.temperature,
                    c.created_at, c.created_at_epoch, c.source_file, c.source_span, c.verbatim_text,
                    t.reason, t.superseded_by, t.retired_at
             FROM chunks c
             LEFT JOIN tombstones t ON t.chunk_id = c.chunk_id
             ORDER BY c.project_id ASC, c.created_at_epoch ASC, c.chunk_id ASC",
        )?;

        let rows = stmt.query_map([], |r| {
            let reason: Option<String> = r.get(11)?;
            let superseded_by: Option<String> = r.get(12)?;
            let retired_at: Option<String> = r.get(13)?;
            let tombstoned = reason.is_some() || retired_at.is_some();
            Ok(ExportedChunk {
                chunk_id: r.get(0)?,
                project_id: r.get(1)?,
                user_id: r.get(2)?,
                agent_id: r.get(3)?,
                trust_tier: r.get(4)?,
                temperature: r.get(5)?,
                created_at: r.get(6)?,
                created_at_epoch: r.get(7)?,
                source_file: r.get(8)?,
                source_span: r.get(9)?,
                verbatim_text: r.get(10)?,
                tombstoned,
                tombstone_reason: reason,
                superseded_by,
                retired_at,
            })
        })?;

        let mut hot_chunks = Vec::new();
        let mut cold_chunks = Vec::new();
        let mut tombstoned_chunks = Vec::new();

        for row in rows {
            let chunk = row?;
            if chunk.tombstoned {
                tombstoned_chunks.push(chunk);
            } else if chunk.temperature == "cold" {
                cold_chunks.push(chunk);
            } else {
                hot_chunks.push(chunk);
            }
        }

        let mut ovr_stmt = self.conn.prepare(
            "SELECT override_id, project_id, wrong_claim, corrected_fact, created_at, active
             FROM human_overrides
             ORDER BY project_id ASC, created_at ASC, override_id ASC",
        )?;
        let ovr_rows = ovr_stmt.query_map([], |r| {
            Ok(ExportedOverride {
                override_id: r.get(0)?,
                project_id: r.get(1)?,
                wrong_claim: r.get(2)?,
                corrected_fact: r.get(3)?,
                created_at: r.get(4)?,
                active: r.get::<_, i64>(5)? != 0,
            })
        })?;
        let mut overrides = Vec::new();
        for o in ovr_rows {
            overrides.push(o?);
        }

        let mut mut_stmt = self.conn.prepare(
            "SELECT seq, tx_id, action, summary, created_at, agent_id, user_id, delta_json, undone, undone_at
             FROM mutation_ledger
             ORDER BY seq ASC",
        )?;
        let mut_rows = mut_stmt.query_map([], |r| {
            let delta_str: String = r.get(7)?;
            let undone_int: i64 = r.get(8)?;
            let delta: MutationDelta = serde_json::from_str(&delta_str).unwrap_or_default();
            Ok(MutationRecord {
                seq: r.get(0)?,
                tx_id: r.get(1)?,
                action: r.get(2)?,
                summary: r.get(3)?,
                created_at: r.get(4)?,
                agent_id: r.get(5)?,
                user_id: r.get(6)?,
                undone: undone_int != 0,
                undone_at: r.get(9)?,
                delta,
            })
        })?;
        let mut mutations = Vec::new();
        for m in mut_rows {
            mutations.push(m?);
        }

        self.append_audit(
            caller,
            "export_snapshot",
            &format!(
                "hot={} cold={} tombstones={} overrides={}",
                hot_chunks.len(),
                cold_chunks.len(),
                tombstoned_chunks.len(),
                overrides.len()
            ),
        )?;

        Ok(VaultExportSnapshot {
            vault_name: self.meta.vault_name.clone(),
            vault_kind: self.meta.vault_kind.as_str().to_string(),
            local_inference_only: self.meta.local_inference_only,
            hot_chunks,
            cold_chunks,
            tombstoned_chunks,
            overrides,
            mutations,
        })
    }

    /// Write deterministic Markdown or JSONL audit export files into `vault_out_dir`.
    pub fn write_export_dir(
        &self,
        vault_out_dir: &Path,
        format: ExportFormat,
        allow_breakglass: bool,
        caller: &CallerContext,
    ) -> Result<ExportStats> {
        let snap = self.export_snapshot(allow_breakglass, caller)?;
        std::fs::create_dir_all(vault_out_dir).with_context(|| {
            format!(
                "Failed to create export directory {}",
                vault_out_dir.display()
            )
        })?;

        let files = match format {
            ExportFormat::Markdown => snap.render_markdown_files(),
            ExportFormat::Jsonl => snap.render_jsonl_files()?,
        };

        let mut written_files = Vec::with_capacity(files.len());
        for (name, content) in files {
            let target = vault_out_dir.join(&name);
            std::fs::write(&target, content.as_bytes())
                .with_context(|| format!("Failed to write {}", target.display()))?;
            written_files.push(target.to_string_lossy().to_string());
        }

        Ok(ExportStats {
            vault_name: snap.vault_name,
            out_dir: vault_out_dir.to_string_lossy().to_string(),
            format: format.as_str().to_string(),
            hot_count: snap.hot_chunks.len(),
            cold_count: snap.cold_chunks.len(),
            tombstone_count: snap.tombstoned_chunks.len(),
            override_count: snap.overrides.len(),
            mutation_count: snap.mutations.len(),
            written_files,
        })
    }

    /// Build a hierarchical Vault → Project → Source/Agent summary for the Web GUI Memory Map.
    ///
    /// When a `BreakGlass` vault has no active unlock lease, verbatim previews are masked.
    pub fn graph_summary(&self) -> Result<VaultGraphSummary> {
        let breakglass_locked =
            self.meta.vault_kind == VaultKind::BreakGlass && !self.has_valid_breakglass_lease()?;

        let mut ovr_by_project: BTreeMap<String, usize> = BTreeMap::new();
        let mut ovr_stmt = self.conn.prepare(
            "SELECT project_id, COUNT(*) FROM human_overrides WHERE active = 1 GROUP BY project_id",
        )?;
        let ovr_rows = ovr_stmt.query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as usize))
        })?;
        let mut total_active_overrides = 0usize;
        for row in ovr_rows {
            let (proj, cnt) = row?;
            total_active_overrides += cnt;
            ovr_by_project.insert(proj, cnt);
        }

        #[derive(Default)]
        struct ProjAccum {
            hot_chunks: usize,
            cold_chunks: usize,
            tombstoned_chunks: usize,
            total_chars: usize,
            sources: BTreeMap<String, SourceGraphNode>,
            sample_chunks: Vec<ChunkGraphLeaf>,
        }

        let mut projects_map: BTreeMap<String, ProjAccum> = BTreeMap::new();
        for proj in ovr_by_project.keys() {
            projects_map.entry(proj.clone()).or_default();
        }

        let mut stmt = self.conn.prepare(
            "SELECT c.chunk_id, c.project_id, c.agent_id, c.trust_tier, c.temperature,
                    c.created_at, c.source_file, c.verbatim_text, t.reason
             FROM chunks c
             LEFT JOIN tombstones t ON t.chunk_id = c.chunk_id
             ORDER BY c.created_at_epoch DESC, c.chunk_id ASC",
        )?;

        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, Option<String>>(6)?,
                r.get::<_, String>(7)?,
                r.get::<_, Option<String>>(8)?,
            ))
        })?;

        let mut total_hot_chunks = 0usize;
        let mut total_cold_chunks = 0usize;
        let mut total_tombstoned_chunks = 0usize;
        let mut total_chars = 0usize;

        for row in rows {
            let (
                chunk_id,
                project_id,
                agent_id,
                trust_tier,
                temperature,
                created_at,
                source_file,
                verbatim_text,
                tomb_reason,
            ) = row?;

            let tombstoned = tomb_reason.is_some();
            let char_len = verbatim_text.chars().count();
            let source_label = if breakglass_locked {
                "[locked-source]".to_string()
            } else {
                source_label_for(source_file.as_deref(), &agent_id)
            };

            total_chars += char_len;
            if tombstoned {
                total_tombstoned_chunks += 1;
            } else if temperature == "cold" {
                total_cold_chunks += 1;
            } else {
                total_hot_chunks += 1;
            }

            let accum = projects_map.entry(project_id).or_default();
            accum.total_chars += char_len;
            if tombstoned {
                accum.tombstoned_chunks += 1;
            } else if temperature == "cold" {
                accum.cold_chunks += 1;
            } else {
                accum.hot_chunks += 1;
            }

            let src_entry =
                accum
                    .sources
                    .entry(source_label.clone())
                    .or_insert_with(|| SourceGraphNode {
                        source_label: source_label.clone(),
                        hot_chunks: 0,
                        cold_chunks: 0,
                        tombstoned_chunks: 0,
                        total_chars: 0,
                    });
            src_entry.total_chars += char_len;
            if tombstoned {
                src_entry.tombstoned_chunks += 1;
            } else if temperature == "cold" {
                src_entry.cold_chunks += 1;
            } else {
                src_entry.hot_chunks += 1;
            }

            if accum.sample_chunks.len() < 60 {
                let preview = if breakglass_locked {
                    "[Locked Break-Glass Record — approve unlock lease to view]".to_string()
                } else {
                    truncate_preview(&verbatim_text, 140)
                };
                accum.sample_chunks.push(ChunkGraphLeaf {
                    chunk_id,
                    temperature,
                    tombstoned,
                    tombstone_reason: tomb_reason,
                    trust_tier,
                    created_at,
                    char_len,
                    source_label,
                    preview,
                });
            }
        }

        let mut projects: Vec<ProjectGraphNode> = projects_map
            .into_iter()
            .map(|(project_id, mut accum)| {
                let active_overrides = ovr_by_project.get(&project_id).copied().unwrap_or(0);
                let mut sources: Vec<SourceGraphNode> = accum.sources.into_values().collect();
                sources.sort_by(|a, b| {
                    b.total_chars
                        .cmp(&a.total_chars)
                        .then_with(|| a.source_label.cmp(&b.source_label))
                });
                accum.sample_chunks.sort_by(|a, b| {
                    a.tombstoned
                        .cmp(&b.tombstoned)
                        .then_with(|| b.created_at.cmp(&a.created_at))
                });
                ProjectGraphNode {
                    project_id,
                    hot_chunks: accum.hot_chunks,
                    cold_chunks: accum.cold_chunks,
                    tombstoned_chunks: accum.tombstoned_chunks,
                    active_overrides,
                    total_chars: accum.total_chars,
                    sources,
                    sample_chunks: accum.sample_chunks,
                }
            })
            .collect();

        projects.sort_by(|a, b| {
            b.total_chars
                .cmp(&a.total_chars)
                .then_with(|| a.project_id.cmp(&b.project_id))
        });

        Ok(VaultGraphSummary {
            vault_name: self.meta.vault_name.clone(),
            vault_kind: self.meta.vault_kind.as_str().to_string(),
            local_inference_only: self.meta.local_inference_only,
            breakglass_locked,
            total_hot_chunks,
            total_cold_chunks,
            total_tombstoned_chunks,
            total_active_overrides,
            total_chars,
            projects,
        })
    }

    /// Execute a bulk cleanup action on a Project (and optional Source/Agent subgroup).
    ///
    /// - `TombstoneSection`: forgets all active chunks in the section as ONE undoable `tx:...` ledger entry.
    /// - `ArchiveSection`: moves all active Hot chunks in the section to Cold Archive as ONE undoable `tx:...` entry.
    /// - `PurgeTombstoned`: permanently deletes already-tombstoned chunks in the section (or entire vault when `project_id == "*"`) and runs `VACUUM`.
    pub fn section_action(
        &mut self,
        project_id: &str,
        source_filter: Option<&str>,
        action: SectionAction,
        caller: &CallerContext,
    ) -> Result<SectionActionOutcome> {
        let proj = project_id.trim();
        if proj.is_empty() {
            bail!("project_id cannot be empty");
        }
        if self.meta.vault_kind == VaultKind::BreakGlass && !self.has_valid_breakglass_lease()? {
            bail!(
                "Vault '{}' is locked. Approve a Break-Glass lease before modifying sections",
                self.meta.vault_name
            );
        }

        let norm_source = source_filter
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        #[derive(Clone)]
        struct CandidateRow {
            rowid: i64,
            chunk_id: String,
            project_id: String,
            trust_tier: String,
            temperature: String,
            source_label: String,
            tombstoned: bool,
        }

        let candidates: Vec<CandidateRow> = {
            let mut stmt = self.conn.prepare(
                "SELECT c.rowid, c.chunk_id, c.project_id, c.trust_tier, c.temperature,
                        c.source_file, c.agent_id, t.chunk_id
                 FROM chunks c
                 LEFT JOIN tombstones t ON t.chunk_id = c.chunk_id
                 ORDER BY c.created_at_epoch ASC, c.chunk_id ASC",
            )?;
            let rows = stmt.query_map([], |r| {
                let sf: Option<String> = r.get(5)?;
                let ag: String = r.get(6)?;
                let tomb_id: Option<String> = r.get(7)?;
                Ok(CandidateRow {
                    rowid: r.get(0)?,
                    chunk_id: r.get(1)?,
                    project_id: r.get(2)?,
                    trust_tier: r.get(3)?,
                    temperature: r.get(4)?,
                    source_label: source_label_for(sf.as_deref(), &ag),
                    tombstoned: tomb_id.is_some(),
                })
            })?;
            let mut list = Vec::new();
            for row in rows {
                let item = row?;
                if proj != "*" && item.project_id != proj {
                    continue;
                }
                if let Some(ref sf) = norm_source {
                    if &item.source_label != sf {
                        continue;
                    }
                }
                list.push(item);
            }
            list
        };

        let scope_desc = match &norm_source {
            Some(sf) => format!("project '{proj}' / source '{sf}'"),
            None => format!("project '{proj}'"),
        };

        match action {
            SectionAction::TombstoneSection => {
                let targets: Vec<String> = candidates
                    .into_iter()
                    .filter(|c| !c.tombstoned)
                    .map(|c| c.chunk_id)
                    .collect();

                if targets.is_empty() {
                    return Ok(SectionActionOutcome {
                        vault_name: self.meta.vault_name.clone(),
                        project_id: proj.to_string(),
                        source_filter: norm_source,
                        action: "tombstone_section".to_string(),
                        affected_chunks: 0,
                        tx_id: None,
                        reversible: true,
                    });
                }

                let now = Utc::now().to_rfc3339();
                let mut newly_tombstoned = Vec::with_capacity(targets.len());
                {
                    let tx = self.conn.transaction()?;
                    for cid in &targets {
                        let inserted = tx.execute(
                            "INSERT OR IGNORE INTO tombstones(chunk_id, reason, superseded_by, retired_at)
                             VALUES (?1, 'section_cleanup', NULL, ?2)",
                            params![cid, now],
                        )?;
                        if inserted > 0 {
                            newly_tombstoned.push(cid.clone());
                        }
                    }
                    tx.commit()?;
                }

                let count = newly_tombstoned.len();
                let tx_id = if count > 0 {
                    let delta = MutationDelta {
                        tombstoned_chunk_ids: newly_tombstoned,
                        ..Default::default()
                    };
                    Some(self.record_ledger_entry(
                        "forget_section",
                        &format!("Tombstoned {count} chunk(s) in {scope_desc}"),
                        &delta,
                        caller,
                    )?)
                } else {
                    None
                };

                self.append_audit(
                    caller,
                    "forget_section",
                    &format!("{scope_desc} tombstoned={count}"),
                )?;

                Ok(SectionActionOutcome {
                    vault_name: self.meta.vault_name.clone(),
                    project_id: proj.to_string(),
                    source_filter: norm_source,
                    action: "tombstone_section".to_string(),
                    affected_chunks: count,
                    tx_id,
                    reversible: true,
                })
            }

            SectionAction::ArchiveSection => {
                let hot_targets: Vec<CandidateRow> = candidates
                    .into_iter()
                    .filter(|c| !c.tombstoned && c.temperature != "cold")
                    .collect();

                if hot_targets.is_empty() {
                    return Ok(SectionActionOutcome {
                        vault_name: self.meta.vault_name.clone(),
                        project_id: proj.to_string(),
                        source_filter: norm_source,
                        action: "archive_section".to_string(),
                        affected_chunks: 0,
                        tx_id: None,
                        reversible: true,
                    });
                }

                let mut snapshots = Vec::with_capacity(hot_targets.len());
                {
                    let tx = self.conn.transaction()?;
                    for item in &hot_targets {
                        let updated = tx.execute(
                            "UPDATE chunks SET temperature = 'cold' WHERE chunk_id = ?1",
                            params![item.chunk_id],
                        )?;
                        if updated > 0 {
                            snapshots.push(ChunkStateSnapshot {
                                chunk_id: item.chunk_id.clone(),
                                prev_trust_tier: item.trust_tier.clone(),
                                prev_temperature: item.temperature.clone(),
                            });
                        }
                    }
                    tx.commit()?;
                }

                let count = snapshots.len();
                let tx_id = if count > 0 {
                    let delta = MutationDelta {
                        state_snapshots: snapshots,
                        ..Default::default()
                    };
                    Some(self.record_ledger_entry(
                        "archive_section",
                        &format!("Archived {count} hot chunk(s) to cold in {scope_desc}"),
                        &delta,
                        caller,
                    )?)
                } else {
                    None
                };

                self.append_audit(
                    caller,
                    "archive_section",
                    &format!("{scope_desc} archived={count}"),
                )?;

                Ok(SectionActionOutcome {
                    vault_name: self.meta.vault_name.clone(),
                    project_id: proj.to_string(),
                    source_filter: norm_source,
                    action: "archive_section".to_string(),
                    affected_chunks: count,
                    tx_id,
                    reversible: true,
                })
            }

            SectionAction::PurgeTombstoned => {
                let tomb_targets: Vec<CandidateRow> =
                    candidates.into_iter().filter(|c| c.tombstoned).collect();

                if tomb_targets.is_empty() {
                    return Ok(SectionActionOutcome {
                        vault_name: self.meta.vault_name.clone(),
                        project_id: proj.to_string(),
                        source_filter: norm_source,
                        action: "purge_tombstoned".to_string(),
                        affected_chunks: 0,
                        tx_id: None,
                        reversible: false,
                    });
                }

                let count = tomb_targets.len();
                {
                    let tx = self.conn.transaction()?;
                    for item in &tomb_targets {
                        let _ = tx.execute(
                            "DELETE FROM chunks_vec WHERE chunk_rowid = ?1",
                            params![item.rowid],
                        );
                        tx.execute(
                            "DELETE FROM chunks_fts WHERE chunk_id = ?1",
                            params![item.chunk_id],
                        )?;
                        tx.execute(
                            "DELETE FROM tombstones WHERE chunk_id = ?1",
                            params![item.chunk_id],
                        )?;
                        tx.execute("DELETE FROM chunks WHERE rowid = ?1", params![item.rowid])?;
                    }
                    tx.commit()?;
                }

                self.append_audit(
                    caller,
                    "purge_tombstoned",
                    &format!("{scope_desc} purged={count}"),
                )?;
                let _ = self.conn.execute_batch("VACUUM;");

                Ok(SectionActionOutcome {
                    vault_name: self.meta.vault_name.clone(),
                    project_id: proj.to_string(),
                    source_filter: norm_source,
                    action: "purge_tombstoned".to_string(),
                    affected_chunks: count,
                    tx_id: None,
                    reversible: false,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embeddings::MemoryModels;
    use crate::sanitation::{ChunkContext, Temperature, TrustTier};
    use crate::vault::{InferenceLocality, VaultInitMeta};
    use tempfile::tempdir;

    fn test_caller() -> CallerContext {
        CallerContext {
            agent_id: "unit-agent".to_string(),
            user_id: "unit-user".to_string(),
            inference_locality: InferenceLocality::Local,
        }
    }

    fn test_meta(name: &str, kind: VaultKind, local_only: bool) -> VaultInitMeta {
        VaultInitMeta {
            vault_name: name.to_string(),
            vault_kind: kind,
            local_inference_only: local_only,
            embedding_model_id: "det-64".to_string(),
            vector_dims: 64,
        }
    }

    #[tokio::test]
    async fn deterministic_export_and_reversible_section_cleanup_round_trip() -> Result<()> {
        let dir = tempdir()?;
        let vault_path = dir.path().join("personal.brvault");
        let key = [0x42u8; 32];
        let models = MemoryModels::deterministic(64);
        let meta = test_meta("personal", VaultKind::HotActive, false);
        let mut vault = Vault::open_or_create(&vault_path, &key, &meta)?;
        let caller = test_caller();

        let alpha_ctx = ChunkContext {
            project_id: "alpha".to_string(),
            trust_tier: TrustTier::TierB,
            temperature: Temperature::Hot,
            source_file: Some("docs/alpha.md".to_string()),
            ..Default::default()
        };
        vault
            .stage_note(
                "Alpha service runs on port 9100 and uses SQLite WAL.",
                &alpha_ctx,
                &caller,
                &models,
            )
            .await?;
        vault
            .stage_note(
                "Alpha secondary worker syncs every 15 minutes.",
                &alpha_ctx,
                &caller,
                &models,
            )
            .await?;

        let beta_ctx = ChunkContext {
            project_id: "beta".to_string(),
            trust_tier: TrustTier::TierA,
            temperature: Temperature::Cold,
            ..Default::default()
        };
        vault
            .stage_note(
                "Beta archive note stored in cold storage.",
                &beta_ctx,
                &caller,
                &models,
            )
            .await?;

        vault
            .record_human_correction(
                "Alpha service runs on port 9100",
                "Alpha service runs on port 9200",
                "alpha",
                &caller,
                &models,
            )
            .await?;

        // 1. Deterministic Markdown export: two runs must produce byte-identical output
        let out_a = dir.path().join("export_a");
        let out_b = dir.path().join("export_b");
        let stats_a = vault.write_export_dir(&out_a, ExportFormat::Markdown, false, &caller)?;
        let _stats_b = vault.write_export_dir(&out_b, ExportFormat::Markdown, false, &caller)?;
        assert_eq!(stats_a.hot_count, 2);
        assert_eq!(stats_a.cold_count, 1);
        assert_eq!(stats_a.tombstone_count, 1);
        assert_eq!(stats_a.override_count, 1);

        for name in [
            "active_hot.md",
            "cold_archive.md",
            "overrides.md",
            "tombstones.md",
        ] {
            let bytes_a = std::fs::read_to_string(out_a.join(name))?;
            let bytes_b = std::fs::read_to_string(out_b.join(name))?;
            assert_eq!(
                bytes_a, bytes_b,
                "{name} should be deterministic across runs"
            );
        }

        // 2. Graph summary captures both projects and sources
        let graph = vault.graph_summary()?;
        assert_eq!(graph.total_hot_chunks, 2);
        assert_eq!(graph.total_cold_chunks, 1);
        assert_eq!(graph.total_tombstoned_chunks, 1);
        assert_eq!(graph.projects.len(), 2);

        // 3. ArchiveSection with source filter moves only 'docs/alpha.md' hot chunk to cold, and undo restores it!
        let arch = vault.section_action(
            "alpha",
            Some("docs/alpha.md"),
            SectionAction::ArchiveSection,
            &caller,
        )?;
        assert_eq!(arch.affected_chunks, 1);
        assert!(arch.tx_id.is_some());
        assert_eq!(vault.graph_summary()?.total_hot_chunks, 1);
        assert_eq!(vault.graph_summary()?.total_cold_chunks, 2);

        vault.undo_mutation(arch.tx_id.as_deref(), &caller)?;
        assert_eq!(vault.graph_summary()?.total_hot_chunks, 2);

        // 4. TombstoneSection forgets all active chunks in 'alpha', and undo revives them!
        let forget =
            vault.section_action("alpha", None, SectionAction::TombstoneSection, &caller)?;
        assert_eq!(forget.affected_chunks, 2);
        assert_eq!(vault.graph_summary()?.total_hot_chunks, 0);
        assert_eq!(vault.graph_summary()?.total_tombstoned_chunks, 3);

        vault.undo_mutation(forget.tx_id.as_deref(), &caller)?;
        assert_eq!(vault.graph_summary()?.total_hot_chunks, 2);
        assert_eq!(vault.graph_summary()?.total_tombstoned_chunks, 1);

        // 5. PurgeTombstoned permanently deletes tombstoned chunks while keeping active chunks searchable
        let purge = vault.section_action("*", None, SectionAction::PurgeTombstoned, &caller)?;
        assert_eq!(purge.affected_chunks, 1);
        assert_eq!(vault.graph_summary()?.total_tombstoned_chunks, 0);

        let search = vault
            .search(
                "worker syncs 15 minutes",
                Some("alpha"),
                false,
                5,
                &caller,
                &models,
            )
            .await?;
        assert_eq!(search.chunks.len(), 1);

        Ok(())
    }

    #[tokio::test]
    async fn breakglass_vault_masks_graph_and_blocks_export_when_locked() -> Result<()> {
        let dir = tempdir()?;
        let vault_path = dir.path().join("breakglass.brvault");
        let key = [0x77u8; 32];
        let models = MemoryModels::deterministic(64);
        let meta = test_meta("breakglass", VaultKind::BreakGlass, true);
        let mut vault = Vault::open_or_create(&vault_path, &key, &meta)?;
        let caller = test_caller();

        let ctx = ChunkContext {
            project_id: "ops".to_string(),
            trust_tier: TrustTier::TierA,
            temperature: Temperature::Cold,
            ..Default::default()
        };
        vault
            .stage_note(
                "Emergency recovery code: RECOVERY-9988-ABCD",
                &ctx,
                &caller,
                &models,
            )
            .await?;

        // Graph summary masks preview & source when locked
        let locked_graph = vault.graph_summary()?;
        assert!(locked_graph.breakglass_locked);
        assert!(!locked_graph.projects[0].sample_chunks[0]
            .preview
            .contains("RECOVERY-9988"));

        // Export blocked even with allow_breakglass=true while locked
        assert!(vault.export_snapshot(true, &caller).is_err());

        // Mint temporary lease -> export succeeds, then lock_now -> blocked again
        vault.approve_breakglass_request(None, 120, false, false, "unit-admin")?;
        let snap = vault.export_snapshot(true, &caller)?;
        assert_eq!(snap.cold_chunks.len(), 1);

        vault.revoke_all_breakglass_leases("unit-admin")?;
        assert!(vault.export_snapshot(true, &caller).is_err());
        Ok(())
    }
}
