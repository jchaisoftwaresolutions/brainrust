use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use chrono::Utc;
use reqwest::Client;
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::embeddings::MemoryModels;
use crate::sanitation::{sanitize_text_with_policy, SanitationOutcome};
use crate::vault::{CallerContext, Vault, VaultKind};
use crate::verifier::{evaluate_with_reranker_fallback, CertaintyVerdict, LogprobVerifier};

/// Target fine-tuning dataset format emitted by `brainrust distill`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DistillFormat {
    /// OpenAI / Unsloth / TRL SFTTrainer / Axolotl `{"messages": [...]}` JSONL.
    #[default]
    ChatMl,
    /// Alpaca `{"instruction": "...", "input": "...", "output": "..."}` JSONL.
    Alpaca,
    /// Direct Preference Optimization `{"prompt": "...", "chosen": "...", "rejected": "..."}` JSONL.
    Dpo,
    /// Continued Pre-Training raw clean text `{"text": "..."}` JSONL.
    Cpt,
}

impl DistillFormat {
    pub fn from_str_lossy(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "alpaca" => Self::Alpaca,
            "dpo" | "preference" => Self::Dpo,
            "cpt" | "raw" | "text" => Self::Cpt,
            _ => Self::ChatMl,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ChatMl => "chatml",
            Self::Alpaca => "alpaca",
            Self::Dpo => "dpo",
            Self::Cpt => "cpt",
        }
    }
}

/// Configuration for distilling an encrypted BrainRust vault into LoRA / fine-tuning datasets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillOptions {
    #[serde(default)]
    pub format: DistillFormat,
    /// Include Cold Archive / reference chunks in addition to Hot working memory (default: false).
    #[serde(default)]
    pub include_cold: bool,
    /// Only distill chunks & overrides added since the last `last_distilled_epoch` watermark.
    #[serde(default)]
    pub since_last_run: bool,
    /// Maturity gate: require at least this many eligible records unless `force == true`.
    #[serde(default = "default_min_chunks")]
    pub min_chunks: usize,
    /// Bypass the `min_chunks` maturity threshold.
    #[serde(default)]
    pub force: bool,
    /// Fraction of source chunks held out into `eval.jsonl` (grouped by `source_id`, default: 0.15).
    #[serde(default = "default_eval_split")]
    pub eval_split: f64,
    /// Cosine similarity threshold above which near-duplicate prompts are dropped (default: 0.92).
    #[serde(default = "default_dedup_threshold")]
    pub dedup_threshold: f32,
    /// Optional OpenAI-compatible teacher LLM base URL (e.g. `http://127.0.0.1:8080/v1`).
    #[serde(default)]
    pub teacher_url: Option<String>,
    /// Teacher model name (required when `teacher_url` is set).
    #[serde(default)]
    pub teacher_model: Option<String>,
    /// Optional Bearer API key for the teacher endpoint.
    #[serde(default)]
    pub teacher_api_key: Option<String>,
    /// Target Q&A pairs generated per active chunk in teacher mode (1..=4, default: 2).
    #[serde(default = "default_pairs_per_chunk")]
    pub pairs_per_chunk: usize,
    /// Target Q&A pairs generated per human override in teacher mode (1..=4, default: 3).
    #[serde(default = "default_override_pairs")]
    pub override_pairs: usize,
    /// Verify teacher-generated answers against source chunks via `verify_claim` / cross-encoder.
    #[serde(default = "default_true")]
    pub verify_pairs: bool,
    /// System message embedded in `chatml` examples.
    #[serde(default = "default_system_prompt")]
    pub system_prompt: String,
    /// Optional baseline JSONL file to blend into `train.jsonl` to prevent catastrophic forgetting.
    #[serde(default)]
    pub replay_file: Option<PathBuf>,
    /// Target fraction of `train.jsonl` composed of replay examples (0.0..=0.5, default: 0.15).
    #[serde(default = "default_replay_ratio")]
    pub replay_ratio: f64,
    /// Update `last_distilled_epoch` / `last_distilled_tx` watermark in `vault_meta` on completion.
    #[serde(default = "default_true")]
    pub update_watermark: bool,
}

fn default_min_chunks() -> usize {
    20
}
fn default_eval_split() -> f64 {
    0.15
}
fn default_dedup_threshold() -> f32 {
    0.92
}
fn default_pairs_per_chunk() -> usize {
    2
}
fn default_override_pairs() -> usize {
    3
}
fn default_true() -> bool {
    true
}
fn default_system_prompt() -> String {
    "You are a helpful, accurate assistant grounded in verified domain knowledge.".to_string()
}
fn default_replay_ratio() -> f64 {
    0.15
}

impl Default for DistillOptions {
    fn default() -> Self {
        Self {
            format: DistillFormat::ChatMl,
            include_cold: false,
            since_last_run: false,
            min_chunks: default_min_chunks(),
            force: false,
            eval_split: default_eval_split(),
            dedup_threshold: default_dedup_threshold(),
            teacher_url: None,
            teacher_model: None,
            teacher_api_key: None,
            pairs_per_chunk: default_pairs_per_chunk(),
            override_pairs: default_override_pairs(),
            verify_pairs: true,
            system_prompt: default_system_prompt(),
            replay_file: None,
            replay_ratio: default_replay_ratio(),
            update_watermark: true,
        }
    }
}

/// Summary manifest written to `<out_dir>/manifest.json` alongside `train.jsonl` / `eval.jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillManifest {
    pub vault_name: String,
    pub format: String,
    pub distilled_at: String,
    pub out_dir: String,
    pub used_teacher_llm: bool,
    pub teacher_model: Option<String>,
    pub since_last_run: bool,
    pub previous_watermark_epoch: Option<i64>,
    pub new_watermark_epoch: i64,
    pub last_ledger_tx: Option<String>,
    pub source_chunks: usize,
    pub source_overrides: usize,
    pub generated_candidates: usize,
    pub dropped_unverified: usize,
    pub dropped_secrets: usize,
    pub dropped_duplicates: usize,
    pub train_count: usize,
    pub eval_count: usize,
    pub dpo_count: usize,
    pub replay_mixed: usize,
    pub written_files: Vec<String>,
}

#[derive(Debug, Clone)]
struct SourceChunkRow {
    chunk_id: String,
    project_id: String,
    verbatim_text: String,
    created_at_epoch: i64,
}

#[derive(Debug, Clone)]
struct SourceOverrideRow {
    override_id: String,
    project_id: String,
    wrong_claim: String,
    corrected_fact: String,
}

#[derive(Debug, Clone)]
struct CandidateExample {
    /// Source chunk_id or override_id — used for leak-free train/eval grouping!
    source_id: String,
    project_id: String,
    prompt: String,
    input: String,
    response: String,
    rejected: Option<String>,
    source_evidence: String,
    from_teacher: bool,
}

#[derive(Debug, Deserialize)]
struct TeacherPair {
    instruction: String,
    #[serde(default)]
    input: String,
    output: String,
}

#[derive(Debug, Deserialize)]
struct TeacherCompletionResp {
    choices: Vec<TeacherChoice>,
}

#[derive(Debug, Deserialize)]
struct TeacherChoice {
    #[serde(default)]
    message: Option<TeacherMsg>,
}

#[derive(Debug, Deserialize)]
struct TeacherMsg {
    #[serde(default)]
    content: Option<String>,
}

fn strip_leading_timestamp(text: &str) -> &str {
    let trimmed = text.trim();
    if let Some(rest) = trimmed.strip_prefix('[') {
        if let Some(end_idx) = rest.find(']') {
            let bracket = &rest[..end_idx];
            if bracket.contains("UTC") || bracket.starts_with("20") {
                return rest[end_idx + 1..].trim();
            }
        }
    }
    trimmed
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom > 1e-8 {
        dot / denom
    } else {
        0.0
    }
}

/// Deterministic group-level assignment (`source_id` -> eval or train) so paraphrases
/// derived from the same memory chunk never leak across train and eval splits.
fn is_eval_source(source_id: &str, eval_split: f64) -> bool {
    let split = eval_split.clamp(0.0, 0.5);
    if split <= 0.0 {
        return false;
    }
    let mut hasher = Sha256::new();
    hasher.update(source_id.as_bytes());
    let digest = hasher.finalize();
    let bucket = u16::from_be_bytes([digest[0], digest[1]]) % 1000;
    (bucket as f64) < (split * 1000.0)
}

fn parse_teacher_pairs_json(raw: &str) -> Vec<TeacherPair> {
    let mut cleaned = raw.trim();
    if let Some(stripped) = cleaned.strip_prefix("```json") {
        cleaned = stripped.trim();
    } else if let Some(stripped) = cleaned.strip_prefix("```") {
        cleaned = stripped.trim();
    }
    if let Some(stripped) = cleaned.strip_suffix("```") {
        cleaned = stripped.trim();
    }

    if let Ok(arr) = serde_json::from_str::<Vec<TeacherPair>>(cleaned) {
        return arr;
    }
    // Try extracting the outermost JSON array `[...]` if the model added prose around it
    if let (Some(start), Some(end)) = (cleaned.find('['), cleaned.rfind(']')) {
        if start < end {
            if let Ok(arr) = serde_json::from_str::<Vec<TeacherPair>>(&cleaned[start..=end]) {
                return arr;
            }
        }
    }
    Vec::new()
}

async fn call_teacher_llm(
    client: &Client,
    base_url: &str,
    model: &str,
    api_key: Option<&str>,
    prompt: &str,
) -> Result<Vec<TeacherPair>> {
    let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let body = json!({
        "model": model,
        "temperature": 0.3,
        "max_tokens": 900,
        "messages": [
            {
                "role": "system",
                "content": "You are a dataset curation assistant. Emit ONLY a valid JSON array of objects with keys \"instruction\", \"input\", and \"output\". Every output must be strictly grounded in the provided source text with zero invented facts."
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
    });

    let mut req = client.post(&url).json(&body);
    if let Some(key) = api_key.map(str::trim).filter(|s| !s.is_empty()) {
        req = req.bearer_auth(key);
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("Teacher LLM request to {url} failed"))?;
    if !resp.status().is_success() {
        let st = resp.status();
        let txt = resp.text().await.unwrap_or_default();
        bail!("Teacher LLM HTTP {st}: {txt}");
    }
    let parsed: TeacherCompletionResp = resp.json().await?;
    let content = parsed
        .choices
        .first()
        .and_then(|c| c.message.as_ref())
        .and_then(|m| m.content.as_deref())
        .unwrap_or("");
    Ok(parse_teacher_pairs_json(content))
}

fn format_example_jsonl(ex: &CandidateExample, format: DistillFormat, system_prompt: &str) -> Result<String> {
    let val = match format {
        DistillFormat::ChatMl => {
            let user_msg = if ex.input.trim().is_empty() {
                ex.prompt.clone()
            } else {
                format!("{}\n\n{}", ex.prompt, ex.input)
            };
            json!({
                "messages": [
                    { "role": "system", "content": system_prompt },
                    { "role": "user", "content": user_msg },
                    { "role": "assistant", "content": ex.response }
                ],
                "source_id": ex.source_id,
                "project": ex.project_id
            })
        }
        DistillFormat::Alpaca => json!({
            "instruction": ex.prompt,
            "input": ex.input,
            "output": ex.response,
            "source_id": ex.source_id,
            "project": ex.project_id
        }),
        DistillFormat::Dpo => json!({
            "prompt": ex.prompt,
            "chosen": ex.response,
            "rejected": ex.rejected.as_deref().unwrap_or(""),
            "source_id": ex.source_id,
            "project": ex.project_id
        }),
        DistillFormat::Cpt => json!({
            "text": ex.response,
            "source_id": ex.source_id,
            "project": ex.project_id
        }),
    };
    Ok(serde_json::to_string(&val)?)
}

fn build_offline_chunk_examples(chunk: &SourceChunkRow, format: DistillFormat) -> Vec<CandidateExample> {
    let clean = strip_leading_timestamp(&chunk.verbatim_text).to_string();
    if clean.is_empty() {
        return Vec::new();
    }
    match format {
        DistillFormat::Cpt => vec![CandidateExample {
            source_id: chunk.chunk_id.clone(),
            project_id: chunk.project_id.clone(),
            prompt: clean.clone(),
            input: String::new(),
            response: clean.clone(),
            rejected: None,
            source_evidence: clean,
            from_teacher: false,
        }],
        DistillFormat::Dpo => Vec::new(), // DPO comes from human_overrides (chosen vs rejected)
        DistillFormat::ChatMl | DistillFormat::Alpaca => {
            let first_clause: String = clean
                .split(['.', '\n', ':'])
                .next()
                .unwrap_or(&clean)
                .trim()
                .chars()
                .take(90)
                .collect();
            let prompt = format!(
                "Summarize the verified details for project `{}` regarding: {}",
                chunk.project_id, first_clause
            );
            vec![CandidateExample {
                source_id: chunk.chunk_id.clone(),
                project_id: chunk.project_id.clone(),
                prompt,
                input: String::new(),
                response: clean.clone(),
                rejected: None,
                source_evidence: clean,
                from_teacher: false,
            }]
        }
    }
}

fn build_offline_override_examples(ovr: &SourceOverrideRow, format: DistillFormat) -> Vec<CandidateExample> {
    let mut out = Vec::new();
    let dpo_prompt = format!(
        "For project `{}`, clarify the accurate current configuration or fact regarding: {}",
        ovr.project_id, ovr.wrong_claim
    );
    match format {
        DistillFormat::Cpt => {
            let prose = format!(
                "[Project {}] Verified ground truth: {} (Note: '{}' is obsolete.)",
                ovr.project_id, ovr.corrected_fact, ovr.wrong_claim
            );
            out.push(CandidateExample {
                source_id: ovr.override_id.clone(),
                project_id: ovr.project_id.clone(),
                prompt: prose.clone(),
                input: String::new(),
                response: prose,
                rejected: None,
                source_evidence: ovr.corrected_fact.clone(),
                from_teacher: false,
            });
        }
        DistillFormat::Dpo => {
            out.push(CandidateExample {
                source_id: ovr.override_id.clone(),
                project_id: ovr.project_id.clone(),
                prompt: dpo_prompt,
                input: String::new(),
                response: ovr.corrected_fact.clone(),
                rejected: Some(ovr.wrong_claim.clone()),
                source_evidence: ovr.corrected_fact.clone(),
                from_teacher: false,
            });
        }
        DistillFormat::ChatMl | DistillFormat::Alpaca => {
            out.push(CandidateExample {
                source_id: ovr.override_id.clone(),
                project_id: ovr.project_id.clone(),
                prompt: format!(
                    "Is it still accurate in project `{}` that {}?",
                    ovr.project_id, ovr.wrong_claim
                ),
                input: String::new(),
                response: format!(
                    "No — that is outdated. The verified fact is: {}",
                    ovr.corrected_fact
                ),
                rejected: Some(ovr.wrong_claim.clone()),
                source_evidence: ovr.corrected_fact.clone(),
                from_teacher: false,
            });
            out.push(CandidateExample {
                source_id: ovr.override_id.clone(),
                project_id: ovr.project_id.clone(),
                prompt: dpo_prompt,
                input: String::new(),
                response: ovr.corrected_fact.clone(),
                rejected: Some(ovr.wrong_claim.clone()),
                source_evidence: ovr.corrected_fact.clone(),
                from_teacher: false,
            });
        }
    }
    out
}

impl Vault {
    /// Distill verified, non-secret memories and human overrides into LoRA / SFT / DPO / CPT
    /// training datasets (`train.jsonl`, `eval.jsonl`, optional `dpo.jsonl`, and `manifest.json`).
    ///
    /// Hard-excludes `VaultKind::BreakGlass` vaults unconditionally to prevent leaking secrets
    /// into fine-tuned model weights.
    pub async fn distill_training_data(
        &mut self,
        out_dir: &Path,
        opts: &DistillOptions,
        models: &MemoryModels,
        verifier: Option<&LogprobVerifier>,
        caller: &CallerContext,
    ) -> Result<DistillManifest> {
        if self.meta.vault_kind == VaultKind::BreakGlass {
            bail!(
                "Vault '{}' is a Break-Glass vault and is strictly excluded from LoRA/training data distillation so secrets cannot be baked into model weights.",
                self.meta.vault_name
            );
        }

        let prev_watermark: Option<i64> = self
            .conn
            .query_row(
                "SELECT value FROM vault_meta WHERE key = 'last_distilled_epoch'",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()?
            .and_then(|s| s.parse::<i64>().ok());

        let min_epoch = if opts.since_last_run {
            prev_watermark.unwrap_or(0)
        } else {
            0
        };

        // 1. Collect eligible active (non-tombstoned) chunks
        let mut chunks = Vec::new();
        {
            let sql = if opts.include_cold {
                "SELECT c.chunk_id, c.project_id, c.verbatim_text, c.created_at_epoch
                 FROM chunks c
                 LEFT JOIN tombstones t ON t.chunk_id = c.chunk_id
                 WHERE t.chunk_id IS NULL AND c.created_at_epoch > ?1
                 ORDER BY c.project_id ASC, c.created_at_epoch ASC, c.chunk_id ASC"
            } else {
                "SELECT c.chunk_id, c.project_id, c.verbatim_text, c.created_at_epoch
                 FROM chunks c
                 LEFT JOIN tombstones t ON t.chunk_id = c.chunk_id
                 WHERE t.chunk_id IS NULL AND c.temperature = 'hot' AND c.created_at_epoch > ?1
                 ORDER BY c.project_id ASC, c.created_at_epoch ASC, c.chunk_id ASC"
            };
            let mut stmt = self.conn.prepare(sql)?;
            let rows = stmt.query_map(params![min_epoch], |r| {
                Ok(SourceChunkRow {
                    chunk_id: r.get(0)?,
                    project_id: r.get(1)?,
                    verbatim_text: r.get(2)?,
                    created_at_epoch: r.get(3)?,
                })
            })?;
            for row in rows {
                chunks.push(row?);
            }
        }

        // 2. Collect active human overrides (highest-signal ground truth!)
        let mut overrides = Vec::new();
        {
            let mut stmt = self.conn.prepare(
                "SELECT override_id, project_id, wrong_claim, corrected_fact, created_at
                 FROM human_overrides
                 WHERE active = 1
                 ORDER BY project_id ASC, created_at ASC, override_id ASC",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                ))
            })?;
            for row in rows {
                let (override_id, project_id, wrong_claim, corrected_fact, created_at) = row?;
                if opts.since_last_run && min_epoch > 0 {
                    if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(&created_at) {
                        if dt.timestamp() <= min_epoch {
                            continue;
                        }
                    }
                }
                overrides.push(SourceOverrideRow {
                    override_id,
                    project_id,
                    wrong_claim,
                    corrected_fact,
                });
            }
        }

        let eligible_total = chunks.len() + overrides.len();
        if !opts.force && eligible_total < opts.min_chunks {
            bail!(
                "Vault '{}' has {} eligible record(s) (minimum threshold is {}; pass --force or lower --min-chunks to distill anyway).",
                self.meta.vault_name,
                eligible_total,
                opts.min_chunks
            );
        }

        let teacher_cfg = match (
            opts.teacher_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty()),
            opts.teacher_model
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty()),
        ) {
            (Some(u), Some(m)) => Some((u.to_string(), m.to_string())),
            _ => None,
        };
        let used_teacher_llm = teacher_cfg.is_some()
            && matches!(opts.format, DistillFormat::ChatMl | DistillFormat::Alpaca);
        let http_client = Client::builder().timeout(Duration::from_secs(60)).build()?;
        let pairs_per_chunk = opts.pairs_per_chunk.clamp(1, 4);
        let override_pairs = opts.override_pairs.clamp(1, 4);

        // 3. Generate candidate examples
        let mut candidates: Vec<CandidateExample> = Vec::new();
        let mut dpo_pairs: Vec<CandidateExample> = Vec::new();

        for ovr in &overrides {
            // Always emit a DPO preference pair from every human override!
            dpo_pairs.push(CandidateExample {
                source_id: ovr.override_id.clone(),
                project_id: ovr.project_id.clone(),
                prompt: format!(
                    "In project `{}`, what is the verified current fact regarding: {}?",
                    ovr.project_id, ovr.wrong_claim
                ),
                input: String::new(),
                response: ovr.corrected_fact.clone(),
                rejected: Some(ovr.wrong_claim.clone()),
                source_evidence: ovr.corrected_fact.clone(),
                from_teacher: false,
            });

            if let Some((ref t_url, ref t_model)) = teacher_cfg {
                if matches!(opts.format, DistillFormat::ChatMl | DistillFormat::Alpaca) {
                    let prompt = format!(
                        "Project: {}\nOutdated/Wrong Claim: {}\nVerified Human Correction: {}\n\nGenerate {} diverse Q&A pairs teaching the verified fact and contrasting why the outdated claim is wrong.",
                        ovr.project_id, ovr.wrong_claim, ovr.corrected_fact, override_pairs
                    );
                    match call_teacher_llm(
                        &http_client,
                        t_url,
                        t_model,
                        opts.teacher_api_key.as_deref(),
                        &prompt,
                    )
                    .await
                    {
                        Ok(pairs) if !pairs.is_empty() => {
                            for p in pairs.into_iter().take(override_pairs) {
                                if !p.instruction.trim().is_empty() && !p.output.trim().is_empty() {
                                    candidates.push(CandidateExample {
                                        source_id: ovr.override_id.clone(),
                                        project_id: ovr.project_id.clone(),
                                        prompt: p.instruction.trim().to_string(),
                                        input: p.input.trim().to_string(),
                                        response: p.output.trim().to_string(),
                                        rejected: Some(ovr.wrong_claim.clone()),
                                        source_evidence: format!(
                                            "Verified correction: {} (supersedes: {})",
                                            ovr.corrected_fact, ovr.wrong_claim
                                        ),
                                        from_teacher: true,
                                    });
                                }
                            }
                            continue;
                        }
                        _ => {}
                    }
                }
            }
            candidates.extend(build_offline_override_examples(ovr, opts.format));
        }

        for chunk in &chunks {
            if let Some((ref t_url, ref t_model)) = teacher_cfg {
                if matches!(opts.format, DistillFormat::ChatMl | DistillFormat::Alpaca) {
                    let clean = strip_leading_timestamp(&chunk.verbatim_text);
                    let prompt = format!(
                        "Project: {}\nVerified Memory:\n{}\n\nGenerate {} distinct, natural Q&A instruction pairs strictly grounded in this memory.",
                        chunk.project_id, clean, pairs_per_chunk
                    );
                    match call_teacher_llm(
                        &http_client,
                        t_url,
                        t_model,
                        opts.teacher_api_key.as_deref(),
                        &prompt,
                    )
                    .await
                    {
                        Ok(pairs) if !pairs.is_empty() => {
                            for p in pairs.into_iter().take(pairs_per_chunk) {
                                if !p.instruction.trim().is_empty() && !p.output.trim().is_empty() {
                                    candidates.push(CandidateExample {
                                        source_id: chunk.chunk_id.clone(),
                                        project_id: chunk.project_id.clone(),
                                        prompt: p.instruction.trim().to_string(),
                                        input: p.input.trim().to_string(),
                                        response: p.output.trim().to_string(),
                                        rejected: None,
                                        source_evidence: clean.to_string(),
                                        from_teacher: true,
                                    });
                                }
                            }
                            continue;
                        }
                        _ => {}
                    }
                }
            }
            candidates.extend(build_offline_chunk_examples(chunk, opts.format));
        }

        let generated_candidates = candidates.len();

        // 4. Defense-in-depth Secret Gate + Quality Verification Gate
        let mut dropped_secrets = 0usize;
        let mut dropped_unverified = 0usize;
        let mut verified_candidates = Vec::with_capacity(candidates.len());

        for mut ex in candidates {
            let combined = format!("{}\n{}\n{}", ex.prompt, ex.input, ex.response);
            match sanitize_text_with_policy(&combined, false) {
                SanitationOutcome::RejectedCredentialVaultBoundary { .. } => {
                    dropped_secrets += 1;
                    continue;
                }
                SanitationOutcome::Accepted { redactions, .. } if redactions > 0 => {
                    // Re-sanitize individual fields cleanly if inline secret was detected
                    if let SanitationOutcome::Accepted { sanitized_text, .. } =
                        sanitize_text_with_policy(&ex.response, false)
                    {
                        ex.response = sanitized_text;
                    }
                }
                _ => {}
            }

            if opts.verify_pairs && ex.from_teacher {
                let verdict = if let Some(v) = verifier {
                    match v.verify_claim(&ex.response, &ex.source_evidence).await {
                        Ok(r) => r.verdict,
                        Err(_) => {
                            evaluate_with_reranker_fallback(
                                &ex.response,
                                std::slice::from_ref(&ex.source_evidence),
                                models,
                            )
                            .await?
                            .verdict
                        }
                    }
                } else {
                    evaluate_with_reranker_fallback(
                        &ex.response,
                        std::slice::from_ref(&ex.source_evidence),
                        models,
                    )
                    .await?
                    .verdict
                };

                if verdict == CertaintyVerdict::Unsupported {
                    dropped_unverified += 1;
                    continue;
                }
            }
            verified_candidates.push(ex);
        }

        // 5. Local Cosine-Similarity Deduplication using BrainRust's built-in embedder
        let mut dropped_duplicates = 0usize;
        let mut deduped: Vec<CandidateExample> = Vec::with_capacity(verified_candidates.len());
        if !verified_candidates.is_empty() && opts.dedup_threshold < 1.0 {
            let prompt_texts: Vec<String> = verified_candidates
                .iter()
                .map(|c| format!("{} {}", c.prompt, c.response))
                .collect();
            let embeddings = models.embedder.embed(&prompt_texts).await?;
            let mut kept_embs: Vec<Vec<f32>> = Vec::new();
            for (ex, emb) in verified_candidates.into_iter().zip(embeddings.into_iter()) {
                let is_dup = kept_embs
                    .iter()
                    .any(|prev| cosine_sim(prev, &emb) >= opts.dedup_threshold);
                if is_dup {
                    dropped_duplicates += 1;
                } else {
                    kept_embs.push(emb);
                    deduped.push(ex);
                }
            }
        } else {
            deduped = verified_candidates;
        }

        // 6. Leak-Free Train/Eval Split grouped strictly by `source_id`
        let mut train_lines: Vec<String> = Vec::new();
        let mut eval_lines: Vec<String> = Vec::new();

        for ex in &deduped {
            let line = format_example_jsonl(ex, opts.format, &opts.system_prompt)?;
            if is_eval_source(&ex.source_id, opts.eval_split) {
                eval_lines.push(line);
            } else {
                train_lines.push(line);
            }
        }

        // 7. Optional Replay / Anti-Forgetting Mix-In Buffer
        let mut replay_mixed = 0usize;
        if let Some(ref replay_path) = opts.replay_file {
            if replay_path.exists() && !train_lines.is_empty() {
                let ratio = opts.replay_ratio.clamp(0.0, 0.5);
                if ratio > 0.0 {
                    let raw = std::fs::read_to_string(replay_path).with_context(|| {
                        format!("Failed to read replay mix-in file {}", replay_path.display())
                    })?;
                    let pool: Vec<String> = raw
                        .lines()
                        .map(str::trim)
                        .filter(|l| !l.is_empty() && l.starts_with('{'))
                        .map(str::to_string)
                        .collect();
                    if !pool.is_empty() {
                        let target_mix =
                            (((train_lines.len() as f64) * ratio) / (1.0 - ratio)).round() as usize;
                        let take_n = target_mix.max(1).min(pool.len());
                        for line in pool.into_iter().take(take_n) {
                            train_lines.push(line);
                            replay_mixed += 1;
                        }
                    }
                }
            }
        }

        // 8. Write outputs (`train.jsonl`, `eval.jsonl`, optional `dpo.jsonl`, `manifest.json`)
        std::fs::create_dir_all(out_dir)
            .with_context(|| format!("Failed to create distill output dir {}", out_dir.display()))?;

        let mut written_files = Vec::new();
        let train_path = out_dir.join("train.jsonl");
        let eval_path = out_dir.join("eval.jsonl");
        std::fs::write(&train_path, join_jsonl(&train_lines))?;
        std::fs::write(&eval_path, join_jsonl(&eval_lines))?;
        written_files.push(train_path.to_string_lossy().to_string());
        written_files.push(eval_path.to_string_lossy().to_string());

        let mut dpo_count = 0usize;
        if !dpo_pairs.is_empty() {
            let mut dpo_lines = Vec::with_capacity(dpo_pairs.len());
            for dp in &dpo_pairs {
                dpo_lines.push(format_example_jsonl(dp, DistillFormat::Dpo, &opts.system_prompt)?);
            }
            dpo_count = dpo_lines.len();
            let dpo_path = out_dir.join("dpo.jsonl");
            std::fs::write(&dpo_path, join_jsonl(&dpo_lines))?;
            written_files.push(dpo_path.to_string_lossy().to_string());
        }

        let new_watermark_epoch = chunks
            .iter()
            .map(|c| c.created_at_epoch)
            .max()
            .unwrap_or_else(|| Utc::now().timestamp());
        let last_ledger_tx: Option<String> = self
            .conn
            .query_row(
                "SELECT tx_id FROM mutation_ledger ORDER BY seq DESC LIMIT 1",
                [],
                |r| r.get(0),
            )
            .optional()?;

        if opts.update_watermark {
            self.conn.execute(
                "INSERT OR REPLACE INTO vault_meta(key, value) VALUES ('last_distilled_epoch', ?1)",
                params![new_watermark_epoch.to_string()],
            )?;
            if let Some(ref tx) = last_ledger_tx {
                self.conn.execute(
                    "INSERT OR REPLACE INTO vault_meta(key, value) VALUES ('last_distilled_tx', ?1)",
                    params![tx],
                )?;
            }
        }

        let manifest_path = out_dir.join("manifest.json");
        written_files.push(manifest_path.to_string_lossy().to_string());

        let manifest = DistillManifest {
            vault_name: self.meta.vault_name.clone(),
            format: opts.format.as_str().to_string(),
            distilled_at: Utc::now().to_rfc3339(),
            out_dir: out_dir.to_string_lossy().to_string(),
            used_teacher_llm,
            teacher_model: teacher_cfg.map(|(_, m)| m),
            since_last_run: opts.since_last_run,
            previous_watermark_epoch: prev_watermark,
            new_watermark_epoch,
            last_ledger_tx,
            source_chunks: chunks.len(),
            source_overrides: overrides.len(),
            generated_candidates,
            dropped_unverified,
            dropped_secrets,
            dropped_duplicates,
            train_count: train_lines.len(),
            eval_count: eval_lines.len(),
            dpo_count,
            replay_mixed,
            written_files,
        };

        std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)?;
        self.append_audit(
            caller,
            "distill_training_data",
            &format!(
                "format={} train={} eval={} dpo={} dropped_dup={} dropped_unverified={}",
                manifest.format,
                manifest.train_count,
                manifest.eval_count,
                manifest.dpo_count,
                manifest.dropped_duplicates,
                manifest.dropped_unverified
            ),
        )?;

        Ok(manifest)
    }
}

fn join_jsonl(lines: &[String]) -> String {
    if lines.is_empty() {
        String::new()
    } else {
        let mut s = lines.join("\n");
        s.push('\n');
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sanitation::{ChunkContext, Temperature, TrustTier};
    use crate::vault::VaultInitMeta;
    use std::collections::HashSet;
    use tempfile::tempdir;

    #[tokio::test]
    async fn distill_refuses_breakglass_and_produces_leak_free_split_dpo_watermark_and_replay()
    -> Result<()> {
        let dir = tempdir()?;
        let models = MemoryModels::deterministic(64);
        let caller = CallerContext::default();
        let key = [0x61u8; 32];

        // 1. Break-Glass vault must ALWAYS be refused
        let bg_path = dir.path().join("breakglass.brvault");
        let bg_meta = VaultInitMeta {
            vault_name: "breakglass".to_string(),
            vault_kind: VaultKind::BreakGlass,
            local_inference_only: true,
            embedding_model_id: "det-64".to_string(),
            vector_dims: 64,
        };
        let mut bg = Vault::open_or_create(&bg_path, &key, &bg_meta)?;
        let res = bg
            .distill_training_data(
                &dir.path().join("bg_out"),
                &DistillOptions {
                    force: true,
                    ..Default::default()
                },
                &models,
                None,
                &caller,
            )
            .await;
        assert!(res.is_err(), "Break-Glass vaults must never be distilled");

        // 2. Populate shared vault with 12 distinct chunks + 1 human correction
        let sh_path = dir.path().join("shared.brvault");
        let sh_meta = VaultInitMeta {
            vault_name: "shared".to_string(),
            vault_kind: VaultKind::HotActive,
            local_inference_only: false,
            embedding_model_id: "det-64".to_string(),
            vector_dims: 64,
        };
        let mut vault = Vault::open_or_create(&sh_path, &key, &sh_meta)?;
        for i in 0..12 {
            let ctx = ChunkContext {
                project_id: format!("proj_{}", i % 3),
                trust_tier: TrustTier::TierA,
                temperature: Temperature::Hot,
                ..Default::default()
            };
            vault
                .stage_note(
                    &format!("Service module_{i} listens on port {} and writes metrics to prometheus_{i}.", 8100 + i),
                    &ctx,
                    &caller,
                    &models,
                )
                .await?;
        }
        vault
            .record_human_correction(
                "Service module_0 listens on port 8100",
                "Service module_0 moved to port 9100 with TLS 1.3",
                "proj_0",
                &caller,
                &models,
            )
            .await?;

        // Prepare a replay baseline JSONL file
        let replay_path = dir.path().join("replay.jsonl");
        std::fs::write(
            &replay_path,
            "{\"messages\":[{\"role\":\"user\",\"content\":\"Explain TCP handshake.\"},{\"role\":\"assistant\",\"content\":\"SYN, SYN-ACK, ACK.\"}]}\n",
        )?;

        let out1 = dir.path().join("distill_run1");
        let manifest = vault
            .distill_training_data(
                &out1,
                &DistillOptions {
                    format: DistillFormat::ChatMl,
                    force: true,
                    eval_split: 0.25,
                    replay_file: Some(replay_path),
                    replay_ratio: 0.20,
                    ..Default::default()
                },
                &models,
                None,
                &caller,
            )
            .await?;

        assert!(manifest.train_count > 0);
        assert!(manifest.dpo_count == 1, "human override should emit 1 DPO pair");
        assert_eq!(manifest.replay_mixed, 1, "replay buffer should blend 1 baseline row");
        assert!(out1.join("train.jsonl").exists());
        assert!(out1.join("eval.jsonl").exists());
        assert!(out1.join("dpo.jsonl").exists());
        assert!(out1.join("manifest.json").exists());

        // Verify leak-free split: zero source_ids shared between train.jsonl and eval.jsonl
        let train_ids: HashSet<String> = std::fs::read_to_string(out1.join("train.jsonl"))?
            .lines()
            .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .filter_map(|v| v.get("source_id").and_then(|s| s.as_str()).map(str::to_string))
            .collect();
        let eval_ids: HashSet<String> = std::fs::read_to_string(out1.join("eval.jsonl"))?
            .lines()
            .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .filter_map(|v| v.get("source_id").and_then(|s| s.as_str()).map(str::to_string))
            .collect();
        assert!(
            train_ids.is_disjoint(&eval_ids),
            "source_ids must never leak across train and eval splits"
        );

        // 3. Running again with `since_last_run: true` finds 0 new chunks until new data arrives
        let out2 = dir.path().join("distill_run2");
        let m2 = vault
            .distill_training_data(
                &out2,
                &DistillOptions {
                    format: DistillFormat::Alpaca,
                    since_last_run: true,
                    force: true,
                    ..Default::default()
                },
                &models,
                None,
                &caller,
            )
            .await?;
        assert_eq!(m2.source_chunks, 0);

        Ok(())
    }
}
