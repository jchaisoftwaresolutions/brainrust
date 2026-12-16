use crate::crypto_vfs::{init_sqlite_extensions, register_vault_key, VFS_NAME};
use crate::governance::{ensure_schema_v3, ReadPolicy, WritePolicy};
use crate::embeddings::MemoryModels;
use crate::sanitation::{
    chunk_sanitized_text, sanitize_text_with_policy, ChunkContext, SanitationOutcome,
    SanitizedChunk, Temperature, TrustTier,
};
use crate::verifier::{CertaintyVerdict, LogprobVerifier, VerificationReport};
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use rusqlite::{params, Connection, OpenFlags, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use thiserror::Error;
use tracing::warn;
use zerocopy::AsBytes;

const EBBINGHAUS_LAMBDA: f64 = 0.08; // gentle passive decay rate for unreinforced Tier B hints

#[derive(Debug, Error)]
pub enum VaultError {
    #[error("Model Egress Lock: vault '{vault}' requires local inference (local_inference_only = true); cloud model access was blocked.")]
    EgressBlocked { vault: String },
    #[error("Break-Glass Vault '{vault}' is LOCKED ({matching_hits} matching record(s) found; contents withheld). Request '{req_id}' created for human approval.")]
    BreakGlassLocked {
        vault: String,
        req_id: String,
        matching_hits: usize,
    },
    #[error("Write denied: vault '{vault}' is a read-only reference corpus.")]
    ReadOnlyVault { vault: String },
    #[error("Credential vault boundary violation: {0}")]
    CredentialBoundary(String),
    #[error("Embedding dimension mismatch in vault '{vault}': vault has {vault_dims} dims ({vault_model}), current config uses {config_dims} dims ({config_model}).")]
    EmbeddingMismatch {
        vault: String,
        vault_dims: usize,
        vault_model: String,
        config_dims: usize,
        config_model: String,
    },
}

/// Vault sensitivity / lifecycle classification.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum VaultKind {
    HotActive,
    ColdArchive,
    ReferenceReadOnly,
    BreakGlass,
}

impl VaultKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::HotActive => "hot_active",
            Self::ColdArchive => "cold_archive",
            Self::ReferenceReadOnly => "reference_readonly",
            Self::BreakGlass => "breakglass",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "cold_archive" => Self::ColdArchive,
            "reference_readonly" => Self::ReferenceReadOnly,
            "breakglass" => Self::BreakGlass,
            _ => Self::HotActive,
        }
    }
}

/// Model inference locality reported by the calling MCP client / proxy.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum InferenceLocality {
    Local,
    Cloud,
    Unknown,
}

impl InferenceLocality {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Cloud => "cloud",
            Self::Unknown => "unknown",
        }
    }

    pub fn from_header(val: Option<&str>) -> Self {
        match val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("local") | Some("on-device") | Some("lan") => Self::Local,
            Some("cloud") | Some("remote") | Some("public") => Self::Cloud,
            _ => Self::Unknown,
        }
    }
}

/// Provenance & egress metadata for each caller request.
#[derive(Debug, Clone)]
pub struct CallerContext {
    pub user_id: String,
    pub agent_id: String,
    pub inference_locality: InferenceLocality,
}

impl Default for CallerContext {
    fn default() -> Self {
        Self {
            user_id: "local".to_string(),
            agent_id: "brainrust-cli".to_string(),
            inference_locality: InferenceLocality::Local,
        }
    }
}

/// Metadata stored in `vault_meta`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaultInitMeta {
    pub vault_name: String,
    pub vault_kind: VaultKind,
    pub local_inference_only: bool,
    pub embedding_model_id: String,
    pub vector_dims: usize,
}

/// A human override fact stored with highest retrieval priority.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HumanOverride {
    pub override_id: String,
    pub project_id: String,
    pub wrong_claim: String,
    pub corrected_fact: String,
    pub created_at: String,
}

/// A retrieved memory chunk with provenance and ranking scores.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievedChunk {
    pub chunk_id: String,
    pub verbatim_text: String,
    pub project_id: String,
    pub user_id: String,
    pub agent_id: String,
    pub trust_tier: TrustTier,
    pub temperature: Temperature,
    pub created_at: String,
    pub created_at_epoch: i64,
    pub reinforcement_count: i64,
    pub last_reinforced_epoch: i64,
    pub source_file: Option<String>,
    pub source_span: Option<String>,
    pub score: f64,
}

/// Combined response from `search_memory` / `search_archive`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResponse {
    pub vault: String,
    pub overrides: Vec<HumanOverride>,
    pub chunks: Vec<RetrievedChunk>,
}

/// Summary statistics for a `.brvault`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaultStats {
    pub vault_name: String,
    pub path: PathBuf,
    pub vault_kind: VaultKind,
    pub local_inference_only: bool,
    pub embedding_model_id: String,
    pub vector_dims: usize,
    pub active_hot_chunks: i64,
    pub active_cold_chunks: i64,
    pub tombstoned_chunks: i64,
    pub human_overrides: i64,
    pub manifest_files: i64,
    pub write_policy: WritePolicy,
    pub read_policy: ReadPolicy,
    pub pending_proposals: i64,
}

#[derive(Debug, Clone)]
pub struct ManifestEntry {
    pub file_path: String,
    pub mtime_secs: i64,
    pub file_size: i64,
    pub sha256: String,
    pub chunk_ids: Vec<String>,
}

/// Prior chunk metadata captured before `pin` or `archive` so undo restores exact original state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkStateSnapshot {
    pub chunk_id: String,
    pub prev_trust_tier: String,
    pub prev_temperature: String,
}

/// Reversible mutation delta stored as JSON inside `mutation_ledger`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MutationDelta {
    #[serde(default)]
    pub created_chunk_ids: Vec<String>,
    #[serde(default)]
    pub tombstoned_chunk_ids: Vec<String>,
    #[serde(default)]
    pub override_ids: Vec<String>,
    #[serde(default)]
    pub state_snapshots: Vec<ChunkStateSnapshot>,
}

/// Summary row from `mutation_ledger`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MutationRecord {
    pub seq: i64,
    pub tx_id: String,
    pub action: String,
    pub summary: String,
    pub created_at: String,
    pub agent_id: String,
    pub user_id: String,
    pub undone: bool,
    pub undone_at: Option<String>,
    pub delta: MutationDelta,
}

/// Outcome returned from `stage_note_verified`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageOutcome {
    pub tx_id: Option<String>,
    pub chunk_ids: Vec<String>,
    pub effective_tier: TrustTier,
    pub effective_temperature: Temperature,
    pub verification: Option<VerificationReport>,
}

/// Outcome returned from `record_human_correction`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorrectionOutcome {
    pub tx_id: String,
    pub override_id: String,
    pub tombstoned_chunk_ids: Vec<String>,
    pub created_chunk_ids: Vec<String>,
}

/// Outcome returned from `undo_mutation`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UndoOutcome {
    pub tx_id: String,
    pub original_action: String,
    pub summary: String,
    pub deactivated_overrides: usize,
    pub revived_chunks: usize,
    pub tombstoned_created_chunks: usize,
    pub restored_states: usize,
}

/// Pending or resolved Break-Glass unlock request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BreakGlassRequest {
    pub req_id: String,
    pub query: String,
    pub project_id: Option<String>,
    pub agent_id: String,
    pub user_id: String,
    pub matching_hits: i64,
    pub created_epoch: i64,
    pub expires_epoch: i64,
    pub status: String,
}

/// Active or historical Break-Glass temporary access lease.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BreakGlassLease {
    pub lease_id: String,
    pub req_id: Option<String>,
    pub scope_project: Option<String>,
    pub single_use: bool,
    pub allow_cloud_override: bool,
    pub created_epoch: i64,
    pub expires_epoch: i64,
    pub consumed: bool,
    pub revoked: bool,
    pub approved_by: String,
}

/// Entry from the vault's immutable append-only `audit_log`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditLogEntry {
    pub id: i64,
    pub timestamp: String,
    pub agent_id: String,
    pub user_id: String,
    pub action: String,
    pub inference_locality: String,
    pub details: String,
}

/// Encrypted SQLite + FTS5 + sqlite-vec `.brvault` handle.
pub struct Vault {
    path: PathBuf,
    pub(crate) conn: Connection,
    pub(crate) meta: VaultInitMeta,
    allow_secrets: bool,
}

impl Vault {
    /// Open an existing `.brvault` or create & migrate a new encrypted `.brvault`.
    pub fn open_or_create(
        path: &Path,
        master_key: &[u8; 32],
        init_meta: &VaultInitMeta,
    ) -> Result<Self> {
        init_sqlite_extensions()?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        register_vault_key(path, master_key);

        let flags = OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_CREATE
            | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = Connection::open_with_flags_and_vfs(path, flags, VFS_NAME)
            .with_context(|| format!("Failed to open encrypted vault at {}", path.display()))?;

        conn.execute_batch(
            "PRAGMA page_size = 4096;
             PRAGMA journal_mode = DELETE;
             PRAGMA synchronous = NORMAL;
             PRAGMA temp_store = MEMORY;",
        )?;

        let has_meta: bool = conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='vault_meta')",
            [],
            |r| r.get(0),
        )?;

        if !has_meta {
            Self::run_migration_001(&conn, init_meta)?;
        }
        Self::ensure_schema_v2(&conn)?;
        ensure_schema_v3(&conn)?;

        let meta = Self::read_meta(&conn)?;
        if meta.vector_dims != init_meta.vector_dims {
            return Err(VaultError::EmbeddingMismatch {
                vault: meta.vault_name.clone(),
                vault_dims: meta.vector_dims,
                vault_model: meta.embedding_model_id.clone(),
                config_dims: init_meta.vector_dims,
                config_model: init_meta.embedding_model_id.clone(),
            }
            .into());
        }

        Ok(Self {
            path: path.to_path_buf(),
            conn,
            meta,
            allow_secrets: false,
        })
    }

    /// Open an existing `.brvault` without requiring prior knowledge of its metadata.
    pub fn open_existing(path: &Path, master_key: &[u8; 32]) -> Result<Self> {
        if !path.exists() {
            anyhow::bail!("Vault does not exist at {}", path.display());
        }
        init_sqlite_extensions()?;
        register_vault_key(path, master_key);
        let flags = OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = Connection::open_with_flags_and_vfs(path, flags, VFS_NAME)
            .with_context(|| format!("Failed to open encrypted vault at {}", path.display()))?;
        conn.execute_batch(
            "PRAGMA journal_mode = DELETE;
             PRAGMA synchronous = NORMAL;
             PRAGMA temp_store = MEMORY;",
        )?;
        let meta = Self::read_meta(&conn)?;
        Self::ensure_schema_v2(&conn)?;
        ensure_schema_v3(&conn)?;
        Ok(Self {
            path: path.to_path_buf(),
            conn,
            meta,
            allow_secrets: false,
        })
    }

    fn run_migration_001(conn: &Connection, meta: &VaultInitMeta) -> Result<()> {
        let dims = meta.vector_dims;
        let sql = format!(
            "BEGIN;
             CREATE TABLE vault_meta (
                 key TEXT PRIMARY KEY,
                 value TEXT NOT NULL
             );
             CREATE TABLE chunks (
                 rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                 chunk_id TEXT NOT NULL UNIQUE,
                 verbatim_text TEXT NOT NULL,
                 project_id TEXT NOT NULL,
                 user_id TEXT NOT NULL,
                 agent_id TEXT NOT NULL,
                 trust_tier TEXT NOT NULL CHECK(trust_tier IN ('tier_a', 'tier_b')),
                 temperature TEXT NOT NULL CHECK(temperature IN ('hot', 'cold')),
                 reinforcement_count INTEGER NOT NULL DEFAULT 0,
                 last_reinforced_epoch INTEGER NOT NULL,
                 created_at TEXT NOT NULL,
                 created_at_epoch INTEGER NOT NULL,
                 source_file TEXT,
                 source_sha256 TEXT,
                 source_span TEXT
             );
             CREATE INDEX idx_chunks_project_temp ON chunks(project_id, temperature);
             CREATE INDEX idx_chunks_epoch ON chunks(created_at_epoch);
             CREATE VIRTUAL TABLE chunks_fts USING fts5(
                 chunk_id UNINDEXED,
                 verbatim_text,
                 project_id
             );
             CREATE VIRTUAL TABLE chunks_vec USING vec0(
                 chunk_rowid INTEGER PRIMARY KEY,
                 embedding float[{dims}]
             );
             CREATE TABLE human_overrides (
                 override_id TEXT PRIMARY KEY,
                 project_id TEXT NOT NULL,
                 wrong_claim TEXT NOT NULL,
                 corrected_fact TEXT NOT NULL,
                 created_at TEXT NOT NULL,
                 active INTEGER NOT NULL DEFAULT 1
             );
             CREATE TABLE tombstones (
                 chunk_id TEXT PRIMARY KEY,
                 reason TEXT NOT NULL,
                 superseded_by TEXT,
                 retired_at TEXT NOT NULL
             );
             CREATE TABLE file_manifest (
                 file_path TEXT PRIMARY KEY,
                 mtime_secs INTEGER NOT NULL,
                 file_size INTEGER NOT NULL,
                 sha256 TEXT NOT NULL,
                 chunk_ids_json TEXT NOT NULL,
                 updated_at TEXT NOT NULL
             );
             CREATE TABLE audit_log (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 timestamp TEXT NOT NULL,
                 agent_id TEXT NOT NULL,
                 user_id TEXT NOT NULL,
                 action TEXT NOT NULL,
                 inference_locality TEXT NOT NULL,
                 details TEXT NOT NULL
             );
             COMMIT;"
        );
        conn.execute_batch(&sql)?;

        let pairs = [
            ("schema_version", "1".to_string()),
            ("vault_name", meta.vault_name.clone()),
            ("vault_kind", meta.vault_kind.as_str().to_string()),
            (
                "local_inference_only",
                meta.local_inference_only.to_string(),
            ),
            ("embedding_model_id", meta.embedding_model_id.clone()),
            ("vector_dims", meta.vector_dims.to_string()),
        ];
        for (k, v) in pairs {
            conn.execute(
                "INSERT INTO vault_meta(key, value) VALUES(?1, ?2)",
                params![k, v],
            )?;
        }
        Ok(())
    }

    /// Idempotent schema v2 upgrade adding `mutation_ledger` and Break-Glass tables.
    fn ensure_schema_v2(conn: &Connection) -> Result<()> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS mutation_ledger (
                 seq INTEGER PRIMARY KEY AUTOINCREMENT,
                 tx_id TEXT NOT NULL UNIQUE,
                 action TEXT NOT NULL,
                 summary TEXT NOT NULL,
                 created_at TEXT NOT NULL,
                 agent_id TEXT NOT NULL,
                 user_id TEXT NOT NULL,
                 delta_json TEXT NOT NULL,
                 undone INTEGER NOT NULL DEFAULT 0,
                 undone_at TEXT
             );
             CREATE INDEX IF NOT EXISTS idx_ledger_undone ON mutation_ledger(undone, seq DESC);
             CREATE TABLE IF NOT EXISTS breakglass_requests (
                 req_id TEXT PRIMARY KEY,
                 query TEXT NOT NULL,
                 project_id TEXT,
                 agent_id TEXT NOT NULL,
                 user_id TEXT NOT NULL,
                 matching_hits INTEGER NOT NULL,
                 created_epoch INTEGER NOT NULL,
                 expires_epoch INTEGER NOT NULL,
                 status TEXT NOT NULL DEFAULT 'pending'
             );
             CREATE TABLE IF NOT EXISTS breakglass_leases (
                 lease_id TEXT PRIMARY KEY,
                 req_id TEXT,
                 scope_project TEXT,
                 single_use INTEGER NOT NULL DEFAULT 0,
                 allow_cloud_override INTEGER NOT NULL DEFAULT 0,
                 created_epoch INTEGER NOT NULL,
                 expires_epoch INTEGER NOT NULL,
                 consumed INTEGER NOT NULL DEFAULT 0,
                 revoked INTEGER NOT NULL DEFAULT 0,
                 approved_by TEXT NOT NULL
             );",
        )?;
        Ok(())
    }

    fn read_meta(conn: &Connection) -> Result<VaultInitMeta> {
        let mut stmt = conn.prepare("SELECT key, value FROM vault_meta")?;
        let mut map = HashMap::new();
        let rows = stmt.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?;
        for r in rows {
            let (k, v) = r?;
            map.insert(k, v);
        }
        Ok(VaultInitMeta {
            vault_name: map
                .get("vault_name")
                .cloned()
                .unwrap_or_else(|| "personal".to_string()),
            vault_kind: map
                .get("vault_kind")
                .map(|s| VaultKind::from_str_lossy(s))
                .unwrap_or(VaultKind::HotActive),
            local_inference_only: map
                .get("local_inference_only")
                .map(|s| s == "true")
                .unwrap_or(false),
            embedding_model_id: map
                .get("embedding_model_id")
                .cloned()
                .unwrap_or_else(|| "BAAI/bge-small-en-v1.5".to_string()),
            vector_dims: map
                .get("vector_dims")
                .and_then(|s| s.parse().ok())
                .unwrap_or(384),
        })
    }

    pub fn meta(&self) -> &VaultInitMeta {
        &self.meta
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn set_local_inference_only(&mut self, enabled: bool) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO vault_meta(key, value) VALUES('local_inference_only', ?1)",
            params![enabled.to_string()],
        )?;
        self.meta.local_inference_only = enabled;
        Ok(())
    }

    /// Enable or disable encrypted credential/password storage for this vault handle.
    /// Effective only when `meta.vault_kind == VaultKind::BreakGlass`.
    pub fn set_allow_secrets(&mut self, allow: bool) {
        self.allow_secrets = allow;
    }

    fn effective_allow_secrets(&self) -> bool {
        self.allow_secrets && self.meta.vault_kind == VaultKind::BreakGlass
    }

    fn enforce_egress(&self, caller: &CallerContext, action: &str) -> Result<()> {
        if self.meta.local_inference_only && caller.inference_locality == InferenceLocality::Cloud {
            self.append_audit(
                caller,
                action,
                &format!("BLOCKED cloud egress on vault '{}'", self.meta.vault_name),
            )?;
            return Err(VaultError::EgressBlocked {
                vault: self.meta.vault_name.clone(),
            }
            .into());
        }
        Ok(())
    }

    pub(crate) fn append_audit(&self, caller: &CallerContext, action: &str, details: &str) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        self.conn.execute(
            "INSERT INTO audit_log(timestamp, agent_id, user_id, action, inference_locality, details)
             VALUES(?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                now,
                caller.agent_id,
                caller.user_id,
                action,
                caller.inference_locality.as_str(),
                details
            ],
        )?;
        Ok(())
    }

    pub(crate) fn record_ledger_entry(
        &self,
        action: &str,
        summary: &str,
        delta: &MutationDelta,
        caller: &CallerContext,
    ) -> Result<String> {
        let tx_id = format!("tx:{}", &uuid::Uuid::new_v4().simple().to_string()[..10]);
        let now = Utc::now().to_rfc3339();
        let delta_json = serde_json::to_string(delta)?;
        self.conn.execute(
            "INSERT INTO mutation_ledger(tx_id, action, summary, created_at, agent_id, user_id, delta_json, undone)
             VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, 0)",
            params![
                tx_id,
                action,
                summary,
                now,
                caller.agent_id,
                caller.user_id,
                delta_json
            ],
        )?;
        Ok(tx_id)
    }

    /// Record an external batch mutation (such as directory ingestion) into `mutation_ledger`.
    pub fn record_batch_mutation(
        &self,
        action: &str,
        summary: &str,
        delta: &MutationDelta,
        caller: &CallerContext,
    ) -> Result<String> {
        self.record_ledger_entry(action, summary, delta, caller)
    }

    /// Run text through the Pre-Write Sanitation Gate, chunk to 256 tokens, embed, and store in the vault.
    pub async fn stage_note(
        &mut self,
        raw_text: &str,
        ctx: &ChunkContext,
        caller: &CallerContext,
        models: &MemoryModels,
    ) -> Result<Vec<String>> {
        let outcome = self
            .stage_note_verified(raw_text, ctx, None, None, caller, models)
            .await?;
        Ok(outcome.chunk_ids)
    }

    /// Stage a note with optional 1-token `logprobs` verification and transactional undo logging.
    pub async fn stage_note_verified(
        &mut self,
        raw_text: &str,
        ctx: &ChunkContext,
        evidence: Option<&str>,
        verifier: Option<&LogprobVerifier>,
        caller: &CallerContext,
        models: &MemoryModels,
    ) -> Result<StageOutcome> {
        if self.meta.vault_kind == VaultKind::ReferenceReadOnly {
            return Err(VaultError::ReadOnlyVault {
                vault: self.meta.vault_name.clone(),
            }
            .into());
        }
        self.enforce_egress(caller, "stage_note")?;

        let sanitized = match sanitize_text_with_policy(raw_text, self.effective_allow_secrets()) {
            SanitationOutcome::Accepted { sanitized_text, .. } => sanitized_text,
            SanitationOutcome::RejectedCredentialVaultBoundary { reason } => {
                return Err(VaultError::CredentialBoundary(reason).into());
            }
            SanitationOutcome::DroppedEmpty => {
                return Ok(StageOutcome {
                    tx_id: None,
                    chunk_ids: Vec::new(),
                    effective_tier: ctx.trust_tier,
                    effective_temperature: ctx.temperature,
                    verification: None,
                });
            }
        };

        let mut effective_ctx = ctx.clone();
        let mut verification_report = None;

        if let Some(ver) = verifier {
            if ctx.trust_tier == TrustTier::TierB || evidence.is_some() {
                let ev_text = evidence.unwrap_or(&sanitized);
                match ver.verify_claim(&sanitized, ev_text).await {
                    Ok(report) => {
                        match report.verdict {
                            CertaintyVerdict::Verified => {
                                effective_ctx.trust_tier = TrustTier::TierA;
                            }
                            CertaintyVerdict::Uncertain => {
                                effective_ctx.trust_tier = TrustTier::TierB;
                            }
                            CertaintyVerdict::Unsupported => {
                                effective_ctx.trust_tier = TrustTier::TierB;
                                effective_ctx.temperature = Temperature::Cold;
                            }
                        }
                        verification_report = Some(report);
                    }
                    Err(err) => {
                        warn!(
                            "Logprob verifier unreachable ({err}); continuing with caller trust tier {}",
                            ctx.trust_tier.as_str()
                        );
                    }
                }
            }
        }

        let chunks = chunk_sanitized_text(&sanitized, &effective_ctx);
        if chunks.is_empty() {
            return Ok(StageOutcome {
                tx_id: None,
                chunk_ids: Vec::new(),
                effective_tier: effective_ctx.trust_tier,
                effective_temperature: effective_ctx.temperature,
                verification: verification_report,
            });
        }
        let texts: Vec<String> = chunks.iter().map(|c| c.verbatim_text.clone()).collect();
        let embeddings = models.embedder.embed(&texts).await?;
        let ids = self.insert_chunks_sync(&chunks, &embeddings)?;

        let summary = format!(
            "Staged {} chunk(s) into project='{}' tier={} temp={}",
            ids.len(),
            effective_ctx.project_id,
            effective_ctx.trust_tier.as_str(),
            effective_ctx.temperature.as_str()
        );
        let delta = MutationDelta {
            created_chunk_ids: ids.clone(),
            ..Default::default()
        };
        let tx_id = self.record_ledger_entry("stage_note", &summary, &delta, caller)?;
        self.append_audit(caller, "stage_note", &format!("{summary} tx={tx_id}"))?;

        Ok(StageOutcome {
            tx_id: Some(tx_id),
            chunk_ids: ids,
            effective_tier: effective_ctx.trust_tier,
            effective_temperature: effective_ctx.temperature,
            verification: verification_report,
        })
    }

    /// Insert pre-sanitized chunks (used by `brainrust-ingest` for `reference_readonly` corpora).
    pub fn insert_chunks_admin(
        &mut self,
        chunks: &[SanitizedChunk],
        embeddings: &[Vec<f32>],
        caller: &CallerContext,
    ) -> Result<Vec<String>> {
        let ids = self.insert_chunks_sync(chunks, embeddings)?;
        self.append_audit(
            caller,
            "ingest_chunks",
            &format!("Ingested {} chunk(s)", ids.len()),
        )?;
        Ok(ids)
    }

    fn insert_chunks_sync(
        &mut self,
        chunks: &[SanitizedChunk],
        embeddings: &[Vec<f32>],
    ) -> Result<Vec<String>> {
        if chunks.len() != embeddings.len() {
            anyhow::bail!(
                "Chunk count ({}) does not match embedding count ({})",
                chunks.len(),
                embeddings.len()
            );
        }
        let tx = self.conn.transaction()?;
        let mut inserted_ids = Vec::with_capacity(chunks.len());

        for (chunk, emb) in chunks.iter().zip(embeddings.iter()) {
            if emb.len() != self.meta.vector_dims {
                anyhow::bail!(
                    "Vector dimension mismatch: expected {}, got {}",
                    self.meta.vector_dims,
                    emb.len()
                );
            }
            let ts_rfc = chunk.timestamp_utc.to_rfc3339();
            let epoch = chunk.timestamp_utc.timestamp();

            tx.execute(
                "INSERT INTO chunks (
                    chunk_id, verbatim_text, project_id, user_id, agent_id,
                    trust_tier, temperature, reinforcement_count, last_reinforced_epoch,
                    created_at, created_at_epoch, source_file, source_sha256, source_span
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 0, ?8, ?9, ?10, ?11, ?12, ?13)",
                params![
                    chunk.chunk_id,
                    chunk.verbatim_text,
                    chunk.project_id,
                    chunk.user_id,
                    chunk.agent_id,
                    chunk.trust_tier.as_str(),
                    chunk.temperature.as_str(),
                    epoch,
                    ts_rfc,
                    epoch,
                    chunk.source_file,
                    chunk.source_sha256,
                    chunk.source_span,
                ],
            )?;
            let rowid = tx.last_insert_rowid();

            tx.execute(
                "INSERT INTO chunks_fts(chunk_id, verbatim_text, project_id) VALUES (?1, ?2, ?3)",
                params![chunk.chunk_id, chunk.verbatim_text, chunk.project_id],
            )?;

            tx.execute(
                "INSERT INTO chunks_vec(chunk_rowid, embedding) VALUES (?1, ?2)",
                params![rowid, emb.as_slice().as_bytes()],
            )?;

            inserted_ids.push(chunk.chunk_id.clone());
        }

        tx.commit()?;
        Ok(inserted_ids)
    }

    /// Hybrid dense + BM25 search, cross-encoder reranking, trust/Ebbinghaus weighting,
    /// tombstone exclusion, and chronological oldest-to-newest final sorting.
    pub async fn search(
        &mut self,
        query: &str,
        project_filter: Option<&str>,
        include_cold: bool,
        top_k: usize,
        caller: &CallerContext,
        models: &MemoryModels,
    ) -> Result<SearchResponse> {
        let now_epoch = Utc::now().timestamp();
        let mut active_lease: Option<BreakGlassLease> = None;
        let mut effective_include_cold = include_cold;

        if self.meta.vault_kind == VaultKind::BreakGlass {
            active_lease = self.find_active_breakglass_lease(project_filter, now_epoch)?;
            if self.meta.local_inference_only
                && caller.inference_locality == InferenceLocality::Cloud
                && !active_lease.as_ref().is_some_and(|l| l.allow_cloud_override)
            {
                self.append_audit(
                    caller,
                    "breakglass_search",
                    &format!("BLOCKED cloud egress on break-glass vault '{}'", self.meta.vault_name),
                )?;
                return Err(VaultError::EgressBlocked {
                    vault: self.meta.vault_name.clone(),
                }
                .into());
            }
            effective_include_cold = true;
        } else {
            self.enforce_egress(
                caller,
                if include_cold {
                    "search_archive"
                } else {
                    "search_memory"
                },
            )?;
        }

        let top_k = top_k.clamp(1, 32);
        let q_vecs = models.embedder.embed(&[query.to_string()]).await?;
        let q_vec = &q_vecs[0];

        let (overrides, candidates) =
            self.collect_hybrid_candidates(query, q_vec, project_filter, effective_include_cold)?;

        if self.meta.vault_kind == VaultKind::BreakGlass && active_lease.is_none() {
            let matching_hits = candidates.len();
            let req_id = self.create_breakglass_request(
                query,
                project_filter,
                caller,
                matching_hits as i64,
                now_epoch,
            )?;
            self.append_audit(
                caller,
                "breakglass_locked_request",
                &format!("Locked read attempt; minted {req_id} (hits={matching_hits})"),
            )?;
            return Err(VaultError::BreakGlassLocked {
                vault: self.meta.vault_name.clone(),
                req_id,
                matching_hits,
            }
            .into());
        }

        if candidates.is_empty() {
            if let Some(ref lease) = active_lease {
                if lease.single_use {
                    self.consume_breakglass_lease(&lease.lease_id)?;
                }
                self.append_audit(
                    caller,
                    "breakglass_authorized_read",
                    &format!("lease={} query='{query}' hits=0", lease.lease_id),
                )?;
            } else {
                self.append_audit(caller, "search", &format!("query='{query}' hits=0"))?;
            }
            return Ok(SearchResponse {
                vault: self.meta.vault_name.clone(),
                overrides,
                chunks: Vec::new(),
            });
        }

        let candidate_texts: Vec<String> = candidates
            .iter()
            .map(|c| c.chunk.verbatim_text.clone())
            .collect();
        let rerank_scores = models.reranker.rerank(query, &candidate_texts).await?;

        let mut scored: Vec<(f64, RetrievedChunk)> = candidates
            .into_iter()
            .zip(rerank_scores.into_iter())
            .filter_map(|(cand, rerank)| {
                if rerank < 0.05 && !cand.has_fts_match && cand.vec_dist.unwrap_or(2.0) > 1.10 {
                    return None;
                }
                let mut chunk = cand.chunk;
                let age_days = ((now_epoch - chunk.last_reinforced_epoch).max(0) as f64) / 86400.0;
                let trust_decay = if effective_include_cold || chunk.trust_tier == TrustTier::TierA {
                    1.0
                } else {
                    let reinforcement_factor = 1.0 + (1.0 + chunk.reinforcement_count.max(0) as f64).ln();
                    (-EBBINGHAUS_LAMBDA * age_days / reinforcement_factor).exp()
                };
                let combined = (0.65 * (rerank as f64) + 0.35 * cand.rrf_norm) * trust_decay;
                chunk.score = combined;
                Some((combined, chunk))
            })
            .collect();

        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut winners: Vec<RetrievedChunk> =
            scored.into_iter().take(top_k).map(|(_, c)| c).collect();

        // Sort final winners chronologically oldest-to-newest so the LLM tracks latest fixes cleanly
        winners.sort_by_key(|c| c.created_at_epoch);

        // Passive reinforcement on hot chunks returned
        let reinforced_ids: Vec<String> = winners
            .iter()
            .filter(|c| c.temperature == Temperature::Hot)
            .map(|c| c.chunk_id.clone())
            .collect();
        self.reinforce_chunks(&reinforced_ids, now_epoch)?;

        if let Some(ref lease) = active_lease {
            if lease.single_use {
                self.consume_breakglass_lease(&lease.lease_id)?;
            }
            self.append_audit(
                caller,
                "breakglass_authorized_read",
                &format!(
                    "lease={} single_use={} hits={}",
                    lease.lease_id,
                    lease.single_use,
                    winners.len()
                ),
            )?;
        } else {
            self.append_audit(
                caller,
                if include_cold {
                    "search_archive"
                } else {
                    "search_memory"
                },
                &format!("query='{query}' hits={}", winners.len()),
            )?;
        }

        Ok(SearchResponse {
            vault: self.meta.vault_name.clone(),
            overrides,
            chunks: winners,
        })
    }

    fn collect_hybrid_candidates(
        &self,
        query: &str,
        q_vec: &[f32],
        project_filter: Option<&str>,
        include_cold: bool,
    ) -> Result<(Vec<HumanOverride>, Vec<CandidateChunk>)> {
        let overrides = self.fetch_overrides(project_filter)?;

        // 1. Dense KNN top-60 filtered by cosine/L2 distance ceiling (< 1.30)
        let mut vec_ranks: HashMap<i64, usize> = HashMap::new();
        let mut vec_dists: HashMap<i64, f32> = HashMap::new();
        {
            let mut stmt = self.conn.prepare(
                "SELECT chunk_rowid, distance FROM chunks_vec WHERE embedding MATCH ?1 ORDER BY distance LIMIT 60",
            )?;
            let rows = stmt.query_map(params![q_vec.as_bytes()], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, f32>(1)?))
            })?;
            let mut rank = 0usize;
            for row in rows {
                let (rowid, dist) = row?;
                if dist < 1.30 {
                    rank += 1;
                    vec_ranks.insert(rowid, rank);
                    vec_dists.insert(rowid, dist);
                }
            }
        }

        // 2. BM25 FTS5 top-30
        let mut fts_ranks: HashMap<i64, usize> = HashMap::new();
        if let Some(fts_expr) = build_safe_fts_query(query) {
            let sql = "SELECT c.rowid
                       FROM chunks_fts f
                       JOIN chunks c ON c.chunk_id = f.chunk_id
                       WHERE chunks_fts MATCH ?1
                       ORDER BY bm25(chunks_fts)
                       LIMIT 60";
            if let Ok(mut stmt) = self.conn.prepare(sql) {
                if let Ok(rows) = stmt.query_map(params![fts_expr], |r| r.get::<_, i64>(0)) {
                    for (rank, row) in rows.enumerate() {
                        if let Ok(rid) = row {
                            fts_ranks.insert(rid, rank + 1);
                        }
                    }
                }
            }
        }

        let mut all_rowids: HashSet<i64> = HashSet::new();
        all_rowids.extend(vec_ranks.keys().copied());
        all_rowids.extend(fts_ranks.keys().copied());

        if all_rowids.is_empty() {
            return Ok((overrides, Vec::new()));
        }

        let mut raw_candidates = Vec::new();
        let mut max_rrf = 0.0f64;

        let mut fetch_stmt = self.conn.prepare(
            "SELECT c.chunk_id, c.verbatim_text, c.project_id, c.user_id, c.agent_id,
                    c.trust_tier, c.temperature, c.reinforcement_count, c.last_reinforced_epoch,
                    c.created_at, c.created_at_epoch, c.source_file, c.source_span
             FROM chunks c
             LEFT JOIN tombstones t ON t.chunk_id = c.chunk_id
             WHERE c.rowid = ?1 AND t.chunk_id IS NULL",
        )?;

        for rowid in all_rowids {
            let opt: Option<RetrievedChunk> = fetch_stmt
                .query_row(params![rowid], |r| {
                    let tier_str: String = r.get(5)?;
                    let temp_str: String = r.get(6)?;
                    Ok(RetrievedChunk {
                        chunk_id: r.get(0)?,
                        verbatim_text: r.get(1)?,
                        project_id: r.get(2)?,
                        user_id: r.get(3)?,
                        agent_id: r.get(4)?,
                        trust_tier: TrustTier::from_input(&tier_str),
                        temperature: Temperature::from_str_lossy(&temp_str),
                        reinforcement_count: r.get(7)?,
                        last_reinforced_epoch: r.get(8)?,
                        created_at: r.get(9)?,
                        created_at_epoch: r.get(10)?,
                        source_file: r.get(11)?,
                        source_span: r.get(12)?,
                        score: 0.0,
                    })
                })
                .optional()?;

            if let Some(chunk) = opt {
                if !include_cold && chunk.temperature == Temperature::Cold {
                    continue;
                }
                if let Some(proj) = project_filter {
                    if !proj.is_empty() && chunk.project_id != proj {
                        continue;
                    }
                }
                let mut rrf = 0.0f64;
                if let Some(r) = vec_ranks.get(&rowid) {
                    rrf += 1.0 / (60.0 + *r as f64);
                }
                let has_fts_match = if let Some(r) = fts_ranks.get(&rowid) {
                    rrf += 1.0 / (60.0 + *r as f64);
                    true
                } else {
                    false
                };
                if rrf > max_rrf {
                    max_rrf = rrf;
                }
                let vec_dist = vec_dists.get(&rowid).copied();
                raw_candidates.push((rrf, has_fts_match, vec_dist, chunk));
            }
        }

        let norm_denom = max_rrf.max(1e-9);
        raw_candidates.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let top10 = raw_candidates
            .into_iter()
            .take(10)
            .map(|(rrf, has_fts_match, vec_dist, chunk)| CandidateChunk {
                rrf_norm: rrf / norm_denom,
                has_fts_match,
                vec_dist,
                chunk,
            })
            .collect();

        Ok((overrides, top10))
    }

    fn fetch_overrides(&self, project_filter: Option<&str>) -> Result<Vec<HumanOverride>> {
        let mut out = Vec::new();
        if let Some(proj) = project_filter.filter(|p| !p.is_empty()) {
            let mut stmt = self.conn.prepare(
                "SELECT override_id, project_id, wrong_claim, corrected_fact, created_at
                 FROM human_overrides WHERE active = 1 AND project_id = ?1
                 ORDER BY created_at DESC LIMIT 10",
            )?;
            let rows = stmt.query_map(params![proj], |r| {
                Ok(HumanOverride {
                    override_id: r.get(0)?,
                    project_id: r.get(1)?,
                    wrong_claim: r.get(2)?,
                    corrected_fact: r.get(3)?,
                    created_at: r.get(4)?,
                })
            })?;
            for r in rows {
                out.push(r?);
            }
        } else {
            let mut stmt = self.conn.prepare(
                "SELECT override_id, project_id, wrong_claim, corrected_fact, created_at
                 FROM human_overrides WHERE active = 1
                 ORDER BY created_at DESC LIMIT 10",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok(HumanOverride {
                    override_id: r.get(0)?,
                    project_id: r.get(1)?,
                    wrong_claim: r.get(2)?,
                    corrected_fact: r.get(3)?,
                    created_at: r.get(4)?,
                })
            })?;
            for r in rows {
                out.push(r?);
            }
        }
        Ok(out)
    }

    fn reinforce_chunks(&self, chunk_ids: &[String], now_epoch: i64) -> Result<()> {
        for cid in chunk_ids {
            self.conn.execute(
                "UPDATE chunks
                 SET reinforcement_count = reinforcement_count + 1,
                     last_reinforced_epoch = ?1
                 WHERE chunk_id = ?2",
                params![now_epoch, cid],
            )?;
        }
        Ok(())
    }

    /// Record an immutable human override, tombstone matching stale chunks, and store the corrected fact as Tier A.
    /// Logs the full reversible delta in `mutation_ledger`.
    pub async fn record_human_correction(
        &mut self,
        wrong_fact: &str,
        corrected_fact: &str,
        project_scope: &str,
        caller: &CallerContext,
        models: &MemoryModels,
    ) -> Result<CorrectionOutcome> {
        if self.meta.vault_kind == VaultKind::ReferenceReadOnly {
            return Err(VaultError::ReadOnlyVault {
                vault: self.meta.vault_name.clone(),
            }
            .into());
        }
        self.enforce_egress(caller, "record_human_correction")?;

        let allow_secrets = self.effective_allow_secrets();
        let sanitized_wrong = match sanitize_text_with_policy(wrong_fact, allow_secrets) {
            SanitationOutcome::Accepted { sanitized_text, .. } => sanitized_text,
            SanitationOutcome::RejectedCredentialVaultBoundary { reason } => {
                return Err(VaultError::CredentialBoundary(reason).into());
            }
            SanitationOutcome::DroppedEmpty => wrong_fact.trim().to_string(),
        };
        let sanitized_corrected = match sanitize_text_with_policy(corrected_fact, allow_secrets) {
            SanitationOutcome::Accepted { sanitized_text, .. } => sanitized_text,
            SanitationOutcome::RejectedCredentialVaultBoundary { reason } => {
                return Err(VaultError::CredentialBoundary(reason).into());
            }
            SanitationOutcome::DroppedEmpty => {
                anyhow::bail!("corrected_fact cannot be empty");
            }
        };

        let override_id = format!("ovr:{}", &uuid::Uuid::new_v4().simple().to_string()[..10]);
        let now = Utc::now().to_rfc3339();

        self.conn.execute(
            "INSERT INTO human_overrides(override_id, project_id, wrong_claim, corrected_fact, created_at, active)
             VALUES (?1, ?2, ?3, ?4, ?5, 1)",
            params![
                override_id,
                project_scope,
                sanitized_wrong,
                sanitized_corrected,
                now
            ],
        )?;

        // Tombstone existing chunks conflicting with the wrong claim
        let candidate_ids = self.find_conflicting_chunks(project_scope, &sanitized_wrong)?;
        let mut tombstoned = Vec::new();
        for cid in candidate_ids {
            if self.tombstone_chunk_internal(&cid, "human_correction", Some(&override_id))? {
                tombstoned.push(cid);
            }
        }

        // Store the corrected fact as a Tier A ground-truth chunk
        let ctx = ChunkContext {
            project_id: project_scope.to_string(),
            user_id: caller.user_id.clone(),
            agent_id: caller.agent_id.clone(),
            trust_tier: TrustTier::TierA,
            temperature: Temperature::Hot,
            timestamp_utc: Utc::now(),
            ..Default::default()
        };
        let chunks = chunk_sanitized_text(
            &format!("HUMAN CORRECTION [supersedes: {sanitized_wrong}]: {sanitized_corrected}"),
            &ctx,
        );
        let created_chunk_ids = if !chunks.is_empty() {
            let texts: Vec<String> = chunks.iter().map(|c| c.verbatim_text.clone()).collect();
            let embeddings = models.embedder.embed(&texts).await?;
            self.insert_chunks_sync(&chunks, &embeddings)?
        } else {
            Vec::new()
        };

        let delta = MutationDelta {
            created_chunk_ids: created_chunk_ids.clone(),
            tombstoned_chunk_ids: tombstoned.clone(),
            override_ids: vec![override_id.clone()],
            state_snapshots: Vec::new(),
        };
        let summary = format!(
            "Correction {override_id} ({project_scope}): '{sanitized_wrong}' -> '{sanitized_corrected}'"
        );
        let tx_id =
            self.record_ledger_entry("record_human_correction", &summary, &delta, caller)?;

        self.append_audit(
            caller,
            "record_human_correction",
            &format!(
                "tx={} override={} tombstoned={} project={}",
                tx_id,
                override_id,
                tombstoned.len(),
                project_scope
            ),
        )?;

        Ok(CorrectionOutcome {
            tx_id,
            override_id,
            tombstoned_chunk_ids: tombstoned,
            created_chunk_ids,
        })
    }

    fn find_conflicting_chunks(
        &self,
        project_scope: &str,
        sanitized_wrong: &str,
    ) -> Result<Vec<String>> {
        let wrong_lower = sanitized_wrong.trim().to_ascii_lowercase();
        if wrong_lower.is_empty() {
            return Ok(Vec::new());
        }

        let digit_identifiers: Vec<String> = wrong_lower
            .split_whitespace()
            .map(|w| w.trim_matches(|c: char| matches!(c, '.' | ',' | ';' | ':' | '\'' | '"' | '(' | ')' | '[' | ']' | '{' | '}')))
            .filter(|w| w.len() >= 2 && w.chars().any(|c| c.is_ascii_digit()))
            .map(|w| w.to_string())
            .collect();

        const STOPWORDS: &[&str] = &[
            "that", "this", "with", "from", "have", "been", "were", "what", "when", "where",
            "which", "their", "there", "about", "wrong", "moved",
        ];
        let lexical_tokens: Vec<String> = wrong_lower
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .filter(|w| w.len() >= 4 && !STOPWORDS.contains(w))
            .map(|w| w.to_string())
            .collect();

        let mut stmt = self.conn.prepare(
            "SELECT c.chunk_id, c.verbatim_text FROM chunks c
             LEFT JOIN tombstones t ON t.chunk_id = c.chunk_id
             WHERE t.chunk_id IS NULL
               AND (?1 = '' OR c.project_id = ?1)",
        )?;
        let rows = stmt.query_map(params![project_scope], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })?;

        let mut matched = Vec::new();
        for r in rows {
            let (cid, text) = r?;
            let chunk_lower = text.to_ascii_lowercase();
            let is_match = if chunk_lower.contains(&wrong_lower) {
                true
            } else if !digit_identifiers.is_empty() {
                digit_identifiers.iter().all(|id| {
                    chunk_lower.contains(id.as_str())
                        || id
                            .split_once(':')
                            .is_some_and(|(base, _)| base.len() >= 4 && chunk_lower.contains(base))
                })
            } else if lexical_tokens.len() >= 2 {
                let hits = lexical_tokens
                    .iter()
                    .filter(|t| chunk_lower.contains(t.as_str()))
                    .count();
                hits * 4 >= lexical_tokens.len() * 3
            } else {
                false
            };

            if is_match {
                matched.push(cid);
            }
        }
        Ok(matched)
    }

    pub fn tombstone_chunk(&self, chunk_id: &str, reason: &str, caller: &CallerContext) -> Result<()> {
        let newly = self.tombstone_chunk_internal(chunk_id, reason, None)?;
        if newly {
            let delta = MutationDelta {
                tombstoned_chunk_ids: vec![chunk_id.to_string()],
                ..Default::default()
            };
            self.record_ledger_entry(
                "forget",
                &format!("Tombstoned {chunk_id} ({reason})"),
                &delta,
                caller,
            )?;
        }
        self.append_audit(caller, "tombstone", &format!("chunk={chunk_id} reason={reason}"))
    }

    /// Tombstone without creating an individual ledger entry (used by batch `ingest` which logs one summary transaction).
    pub fn tombstone_chunk_no_ledger(&self, chunk_id: &str, reason: &str) -> Result<bool> {
        self.tombstone_chunk_internal(chunk_id, reason, None)
    }

    pub(crate) fn tombstone_chunk_internal(
        &self,
        chunk_id: &str,
        reason: &str,
        superseded_by: Option<&str>,
    ) -> Result<bool> {
        let now = Utc::now().to_rfc3339();
        let inserted = self.conn.execute(
            "INSERT OR IGNORE INTO tombstones(chunk_id, reason, superseded_by, retired_at)
             VALUES (?1, ?2, ?3, ?4)",
            params![chunk_id, reason, superseded_by, now],
        )?;
        Ok(inserted > 0)
    }

    pub fn pin_chunk(&self, chunk_id: &str, caller: &CallerContext) -> Result<usize> {
        let prev = self.snapshot_chunk_state(chunk_id)?;
        let updated = self.conn.execute(
            "UPDATE chunks SET trust_tier = 'tier_a', temperature = 'hot' WHERE chunk_id = ?1",
            params![chunk_id],
        )?;
        if updated > 0 {
            if let Some(snap) = prev {
                let delta = MutationDelta {
                    state_snapshots: vec![snap],
                    ..Default::default()
                };
                self.record_ledger_entry("pin", &format!("Pinned {chunk_id}"), &delta, caller)?;
            }
        }
        self.append_audit(caller, "pin", &format!("chunk={chunk_id} updated={updated}"))?;
        Ok(updated)
    }

    pub fn archive_chunk(&self, chunk_id: &str, caller: &CallerContext) -> Result<usize> {
        let prev = self.snapshot_chunk_state(chunk_id)?;
        let updated = self.conn.execute(
            "UPDATE chunks SET temperature = 'cold' WHERE chunk_id = ?1",
            params![chunk_id],
        )?;
        if updated > 0 {
            if let Some(snap) = prev {
                let delta = MutationDelta {
                    state_snapshots: vec![snap],
                    ..Default::default()
                };
                self.record_ledger_entry(
                    "archive",
                    &format!("Archived {chunk_id}"),
                    &delta,
                    caller,
                )?;
            }
        }
        self.append_audit(caller, "archive", &format!("chunk={chunk_id} updated={updated}"))?;
        Ok(updated)
    }

    pub(crate) fn snapshot_chunk_state(&self, chunk_id: &str) -> Result<Option<ChunkStateSnapshot>> {
        self.conn
            .query_row(
                "SELECT chunk_id, trust_tier, temperature FROM chunks WHERE chunk_id = ?1",
                params![chunk_id],
                |r| {
                    Ok(ChunkStateSnapshot {
                        chunk_id: r.get(0)?,
                        prev_trust_tier: r.get(1)?,
                        prev_temperature: r.get(2)?,
                    })
                },
            )
            .optional()
            .map_err(Into::into)
    }

    /// List recent entries from `mutation_ledger` (newest first).
    pub fn list_mutations(&self, limit: usize) -> Result<Vec<MutationRecord>> {
        let lim = limit.clamp(1, 100) as i64;
        let mut stmt = self.conn.prepare(
            "SELECT seq, tx_id, action, summary, created_at, agent_id, user_id, delta_json, undone, undone_at
             FROM mutation_ledger
             ORDER BY seq DESC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![lim], |r| {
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
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Atomically undo a logged mutation by `tx_id`, `ovr_id`, or `"last"` (default).
    pub fn undo_mutation(
        &mut self,
        target: Option<&str>,
        caller: &CallerContext,
    ) -> Result<UndoOutcome> {
        let target_norm = target.map(|s| s.trim()).unwrap_or("");
        let record = self.find_undo_target(target_norm)?;

        let tx = self.conn.transaction()?;
        let now = Utc::now().to_rfc3339();

        let mut deactivated_overrides = 0usize;
        for ovr_id in &record.delta.override_ids {
            deactivated_overrides += tx.execute(
                "UPDATE human_overrides SET active = 0 WHERE override_id = ?1",
                params![ovr_id],
            )?;
        }

        let mut revived_chunks = 0usize;
        for cid in &record.delta.tombstoned_chunk_ids {
            revived_chunks += tx.execute(
                "DELETE FROM tombstones WHERE chunk_id = ?1",
                params![cid],
            )?;
        }

        let mut tombstoned_created_chunks = 0usize;
        for cid in &record.delta.created_chunk_ids {
            tombstoned_created_chunks += tx.execute(
                "INSERT OR IGNORE INTO tombstones(chunk_id, reason, superseded_by, retired_at)
                 VALUES (?1, 'undone_mutation', ?2, ?3)",
                params![cid, record.tx_id, now],
            )?;
        }

        let mut restored_states = 0usize;
        for snap in &record.delta.state_snapshots {
            restored_states += tx.execute(
                "UPDATE chunks SET trust_tier = ?1, temperature = ?2 WHERE chunk_id = ?3",
                params![snap.prev_trust_tier, snap.prev_temperature, snap.chunk_id],
            )?;
        }

        tx.execute(
            "UPDATE mutation_ledger SET undone = 1, undone_at = ?1 WHERE tx_id = ?2",
            params![now, record.tx_id],
        )?;
        tx.commit()?;

        self.append_audit(
            caller,
            "undo",
            &format!(
                "Reverted {} ({}) revived={} tombstoned_created={} overrides_off={} restored_states={}",
                record.tx_id,
                record.action,
                revived_chunks,
                tombstoned_created_chunks,
                deactivated_overrides,
                restored_states
            ),
        )?;

        Ok(UndoOutcome {
            tx_id: record.tx_id,
            original_action: record.action,
            summary: record.summary,
            deactivated_overrides,
            revived_chunks,
            tombstoned_created_chunks,
            restored_states,
        })
    }

    fn find_undo_target(&self, target: &str) -> Result<MutationRecord> {
        if target.is_empty() || target.eq_ignore_ascii_case("last") || target.eq_ignore_ascii_case("latest") {
            return self
                .list_mutations(100)?
                .into_iter()
                .find(|m| !m.undone)
                .context("No active (non-undone) mutations available to undo");
        }

        if target.starts_with("ovr:") {
            return self
                .list_mutations(100)?
                .into_iter()
                .find(|m| !m.undone && m.delta.override_ids.iter().any(|id| id == target))
                .with_context(|| format!("No active mutation found for override '{target}'"));
        }

        self.list_mutations(100)?
            .into_iter()
            .find(|m| !m.undone && m.tx_id == target)
            .with_context(|| format!("No active (non-undone) transaction found with id '{target}'"))
    }

    // --- Break-Glass Vault & Audit Log Management ---

    /// Non-consuming check whether an active, unrevoked, unconsumed Break-Glass lease exists.
    pub fn has_valid_breakglass_lease(&self) -> Result<bool> {
        let now_epoch = Utc::now().timestamp();
        Ok(self.find_active_breakglass_lease(None, now_epoch)?.is_some())
    }

    fn find_active_breakglass_lease(
        &self,
        project_filter: Option<&str>,
        now_epoch: i64,
    ) -> Result<Option<BreakGlassLease>> {
        let mut stmt = self.conn.prepare(
            "SELECT lease_id, req_id, scope_project, single_use, allow_cloud_override,
                    created_epoch, expires_epoch, consumed, revoked, approved_by
             FROM breakglass_leases
             WHERE revoked = 0 AND consumed = 0 AND expires_epoch > ?1
             ORDER BY created_epoch DESC",
        )?;
        let rows = stmt.query_map(params![now_epoch], |r| {
            Ok(BreakGlassLease {
                lease_id: r.get(0)?,
                req_id: r.get(1)?,
                scope_project: r.get(2)?,
                single_use: r.get::<_, i64>(3)? != 0,
                allow_cloud_override: r.get::<_, i64>(4)? != 0,
                created_epoch: r.get(5)?,
                expires_epoch: r.get(6)?,
                consumed: r.get::<_, i64>(7)? != 0,
                revoked: r.get::<_, i64>(8)? != 0,
                approved_by: r.get(9)?,
            })
        })?;
        for row in rows {
            let lease = row?;
            let scope_ok = match (&lease.scope_project, project_filter) {
                (None, _) => true,
                (Some(sp), _) if sp.is_empty() => true,
                (Some(sp), Some(pf)) => sp == pf,
                (Some(_), None) => true,
            };
            if scope_ok {
                return Ok(Some(lease));
            }
        }
        Ok(None)
    }

    fn create_breakglass_request(
        &self,
        query: &str,
        project_filter: Option<&str>,
        caller: &CallerContext,
        matching_hits: i64,
        now_epoch: i64,
    ) -> Result<String> {
        let req_id = format!("bgreq:{}", &uuid::Uuid::new_v4().simple().to_string()[..10]);
        let expires_epoch = now_epoch + 600;
        self.conn.execute(
            "INSERT INTO breakglass_requests(req_id, query, project_id, agent_id, user_id, matching_hits, created_epoch, expires_epoch, status)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 'pending')",
            params![
                req_id,
                query,
                project_filter,
                caller.agent_id,
                caller.user_id,
                matching_hits,
                now_epoch,
                expires_epoch
            ],
        )?;
        Ok(req_id)
    }

    fn consume_breakglass_lease(&self, lease_id: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE breakglass_leases SET consumed = 1 WHERE lease_id = ?1",
            params![lease_id],
        )?;
        Ok(())
    }

    /// Approve a pending Break-Glass request (or mint a direct temporary lease when `req_id` is None).
    pub fn approve_breakglass_request(
        &mut self,
        req_id: Option<&str>,
        duration_secs: i64,
        single_use: bool,
        allow_cloud_override: bool,
        approved_by: &str,
    ) -> Result<BreakGlassLease> {
        let now_epoch = Utc::now().timestamp();
        let mut scope_project: Option<String> = None;

        if let Some(rid) = req_id.filter(|s| !s.trim().is_empty()) {
            let req = self
                .get_breakglass_request(rid)?
                .with_context(|| format!("Break-Glass request '{rid}' not found"))?;
            scope_project = req.project_id;
            self.conn.execute(
                "UPDATE breakglass_requests SET status = 'approved' WHERE req_id = ?1",
                params![rid],
            )?;
        }

        let lease_id = format!("lease:{}", &uuid::Uuid::new_v4().simple().to_string()[..10]);
        let expires_epoch = now_epoch + duration_secs.clamp(30, 86400);
        self.conn.execute(
            "INSERT INTO breakglass_leases(lease_id, req_id, scope_project, single_use, allow_cloud_override, created_epoch, expires_epoch, consumed, revoked, approved_by)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 0, 0, ?8)",
            params![
                lease_id,
                req_id,
                scope_project,
                if single_use { 1 } else { 0 },
                if allow_cloud_override { 1 } else { 0 },
                now_epoch,
                expires_epoch,
                approved_by
            ],
        )?;

        let caller = CallerContext {
            user_id: approved_by.to_string(),
            agent_id: "breakglass-approval".to_string(),
            inference_locality: InferenceLocality::Local,
        };
        self.append_audit(
            &caller,
            "breakglass_approved",
            &format!(
                "lease={lease_id} req={req_id:?} single_use={single_use} allow_cloud={allow_cloud_override} ttl={duration_secs}s"
            ),
        )?;

        Ok(BreakGlassLease {
            lease_id,
            req_id: req_id.map(|s| s.to_string()),
            scope_project,
            single_use,
            allow_cloud_override,
            created_epoch: now_epoch,
            expires_epoch,
            consumed: false,
            revoked: false,
            approved_by: approved_by.to_string(),
        })
    }

    pub fn deny_breakglass_request(&mut self, req_id: &str, actor: &str) -> Result<()> {
        let updated = self.conn.execute(
            "UPDATE breakglass_requests SET status = 'denied' WHERE req_id = ?1",
            params![req_id],
        )?;
        if updated == 0 {
            anyhow::bail!("Break-Glass request '{req_id}' not found");
        }
        let caller = CallerContext {
            user_id: actor.to_string(),
            agent_id: "breakglass-approval".to_string(),
            inference_locality: InferenceLocality::Local,
        };
        self.append_audit(&caller, "breakglass_denied", &format!("req={req_id}"))?;
        Ok(())
    }

    pub fn revoke_all_breakglass_leases(&mut self, actor: &str) -> Result<usize> {
        let revoked = self.conn.execute(
            "UPDATE breakglass_leases SET revoked = 1 WHERE revoked = 0 AND consumed = 0",
            [],
        )?;
        let caller = CallerContext {
            user_id: actor.to_string(),
            agent_id: "breakglass-lock-now".to_string(),
            inference_locality: InferenceLocality::Local,
        };
        self.append_audit(
            &caller,
            "breakglass_lock_now",
            &format!("Revoked {revoked} active lease(s)"),
        )?;
        Ok(revoked)
    }

    pub fn get_breakglass_request(&self, req_id: &str) -> Result<Option<BreakGlassRequest>> {
        self.conn
            .query_row(
                "SELECT req_id, query, project_id, agent_id, user_id, matching_hits, created_epoch, expires_epoch, status
                 FROM breakglass_requests WHERE req_id = ?1",
                params![req_id],
                |r| {
                    Ok(BreakGlassRequest {
                        req_id: r.get(0)?,
                        query: r.get(1)?,
                        project_id: r.get(2)?,
                        agent_id: r.get(3)?,
                        user_id: r.get(4)?,
                        matching_hits: r.get(5)?,
                        created_epoch: r.get(6)?,
                        expires_epoch: r.get(7)?,
                        status: r.get(8)?,
                    })
                },
            )
            .optional()
            .map_err(Into::into)
    }

    pub fn list_breakglass_state(&self) -> Result<(Vec<BreakGlassRequest>, Vec<BreakGlassLease>)> {
        let mut reqs = Vec::new();
        {
            let mut stmt = self.conn.prepare(
                "SELECT req_id, query, project_id, agent_id, user_id, matching_hits, created_epoch, expires_epoch, status
                 FROM breakglass_requests ORDER BY created_epoch DESC LIMIT 30",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok(BreakGlassRequest {
                    req_id: r.get(0)?,
                    query: r.get(1)?,
                    project_id: r.get(2)?,
                    agent_id: r.get(3)?,
                    user_id: r.get(4)?,
                    matching_hits: r.get(5)?,
                    created_epoch: r.get(6)?,
                    expires_epoch: r.get(7)?,
                    status: r.get(8)?,
                })
            })?;
            for row in rows {
                reqs.push(row?);
            }
        }

        let mut leases = Vec::new();
        {
            let mut stmt = self.conn.prepare(
                "SELECT lease_id, req_id, scope_project, single_use, allow_cloud_override,
                        created_epoch, expires_epoch, consumed, revoked, approved_by
                 FROM breakglass_leases ORDER BY created_epoch DESC LIMIT 30",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok(BreakGlassLease {
                    lease_id: r.get(0)?,
                    req_id: r.get(1)?,
                    scope_project: r.get(2)?,
                    single_use: r.get::<_, i64>(3)? != 0,
                    allow_cloud_override: r.get::<_, i64>(4)? != 0,
                    created_epoch: r.get(5)?,
                    expires_epoch: r.get(6)?,
                    consumed: r.get::<_, i64>(7)? != 0,
                    revoked: r.get::<_, i64>(8)? != 0,
                    approved_by: r.get(9)?,
                })
            })?;
            for row in rows {
                leases.push(row?);
            }
        }

        Ok((reqs, leases))
    }

    pub fn list_audit_logs(&self, limit: usize) -> Result<Vec<AuditLogEntry>> {
        let lim = limit.clamp(1, 200) as i64;
        let mut stmt = self.conn.prepare(
            "SELECT id, timestamp, agent_id, user_id, action, inference_locality, details
             FROM audit_log ORDER BY id DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![lim], |r| {
            Ok(AuditLogEntry {
                id: r.get(0)?,
                timestamp: r.get(1)?,
                agent_id: r.get(2)?,
                user_id: r.get(3)?,
                action: r.get(4)?,
                inference_locality: r.get(5)?,
                details: r.get(6)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn stats(&self) -> Result<VaultStats> {
        let active_hot_chunks: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM chunks c LEFT JOIN tombstones t ON t.chunk_id = c.chunk_id
             WHERE t.chunk_id IS NULL AND c.temperature = 'hot'",
            [],
            |r| r.get(0),
        )?;
        let active_cold_chunks: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM chunks c LEFT JOIN tombstones t ON t.chunk_id = c.chunk_id
             WHERE t.chunk_id IS NULL AND c.temperature = 'cold'",
            [],
            |r| r.get(0),
        )?;
        let tombstoned_chunks: i64 =
            self.conn
                .query_row("SELECT COUNT(*) FROM tombstones", [], |r| r.get(0))?;
        let human_overrides: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM human_overrides WHERE active = 1",
            [],
            |r| r.get(0),
        )?;
        let manifest_files: i64 =
            self.conn
                .query_row("SELECT COUNT(*) FROM file_manifest", [], |r| r.get(0))?;
        let pending_proposals = self.pending_proposals_count().unwrap_or(0);

        Ok(VaultStats {
            vault_name: self.meta.vault_name.clone(),
            path: self.path.clone(),
            vault_kind: self.meta.vault_kind,
            local_inference_only: self.meta.local_inference_only,
            embedding_model_id: self.meta.embedding_model_id.clone(),
            vector_dims: self.meta.vector_dims,
            active_hot_chunks,
            active_cold_chunks,
            tombstoned_chunks,
            human_overrides,
            manifest_files,
            write_policy: self.write_policy(),
            read_policy: self.read_policy(),
            pending_proposals,
        })
    }

    // --- File manifest helpers used by `brainrust-ingest` ---

    pub fn get_file_manifest(&self, file_path: &str) -> Result<Option<ManifestEntry>> {
        let opt = self
            .conn
            .query_row(
                "SELECT file_path, mtime_secs, file_size, sha256, chunk_ids_json
                 FROM file_manifest WHERE file_path = ?1",
                params![file_path],
                |r| {
                    let ids_json: String = r.get(4)?;
                    let chunk_ids: Vec<String> =
                        serde_json::from_str(&ids_json).unwrap_or_default();
                    Ok(ManifestEntry {
                        file_path: r.get(0)?,
                        mtime_secs: r.get(1)?,
                        file_size: r.get(2)?,
                        sha256: r.get(3)?,
                        chunk_ids,
                    })
                },
            )
            .optional()?;
        Ok(opt)
    }

    pub fn upsert_file_manifest(&self, entry: &ManifestEntry) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let ids_json = serde_json::to_string(&entry.chunk_ids)?;
        self.conn.execute(
            "INSERT OR REPLACE INTO file_manifest(file_path, mtime_secs, file_size, sha256, chunk_ids_json, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                entry.file_path,
                entry.mtime_secs,
                entry.file_size,
                entry.sha256,
                ids_json,
                now
            ],
        )?;
        Ok(())
    }

    pub fn list_all_manifest_entries(&self) -> Result<Vec<ManifestEntry>> {
        let mut stmt = self.conn.prepare(
            "SELECT file_path, mtime_secs, file_size, sha256, chunk_ids_json FROM file_manifest",
        )?;
        let rows = stmt.query_map([], |r| {
            let ids_json: String = r.get(4)?;
            let chunk_ids: Vec<String> = serde_json::from_str(&ids_json).unwrap_or_default();
            Ok(ManifestEntry {
                file_path: r.get(0)?,
                mtime_secs: r.get(1)?,
                file_size: r.get(2)?,
                sha256: r.get(3)?,
                chunk_ids,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn delete_manifest_entry(&self, file_path: &str) -> Result<()> {
        self.conn.execute(
            "DELETE FROM file_manifest WHERE file_path = ?1",
            params![file_path],
        )?;
        Ok(())
    }

    pub fn audit_entries_count(&self) -> Result<i64> {
        Ok(self
            .conn
            .query_row("SELECT COUNT(*) FROM audit_log", [], |r| r.get(0))?)
    }

    /// Update a chunk's timestamp directly (test/migration helper).
    pub fn set_chunk_epoch_for_test(&self, chunk_id: &str, epoch: i64, ts: DateTime<Utc>) -> Result<()> {
        self.conn.execute(
            "UPDATE chunks SET created_at_epoch = ?1, last_reinforced_epoch = ?1, created_at = ?2 WHERE chunk_id = ?3",
            params![epoch, ts.to_rfc3339(), chunk_id],
        )?;
        Ok(())
    }
}

struct CandidateChunk {
    rrf_norm: f64,
    has_fts_match: bool,
    vec_dist: Option<f32>,
    chunk: RetrievedChunk,
}

fn build_safe_fts_query(query: &str) -> Option<String> {
    let tokens: Vec<String> = query
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|t| t.len() >= 2)
        .map(|t| format!("\"{}\"", t.replace('"', "")))
        .collect();
    if tokens.is_empty() {
        None
    } else {
        Some(tokens.join(" OR "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto_vfs::BRVAULT_MAGIC;
    use crate::key_manager::generate_new_master_key;
    use chrono::Duration;
    use tempfile::TempDir;

    fn test_meta(name: &str, local_only: bool) -> VaultInitMeta {
        VaultInitMeta {
            vault_name: name.to_string(),
            vault_kind: VaultKind::HotActive,
            local_inference_only: local_only,
            embedding_model_id: "deterministic-hash-v1".to_string(),
            vector_dims: 384,
        }
    }

    #[tokio::test]
    async fn encryption_at_rest_proof_and_hybrid_recall() {
        let dir = TempDir::new().unwrap();
        let vault_path = dir.path().join("test.brvault");
        let (key, _) = generate_new_master_key().unwrap();
        let (wrong_key, _) = generate_new_master_key().unwrap();
        let models = MemoryModels::deterministic(384);
        let caller = CallerContext::default();

        let marker = "UNIQUE_MARKER_PATIENT_CASE_88412";
        {
            let mut vault =
                Vault::open_or_create(&vault_path, &key, &test_meta("test", false)).unwrap();
            let ctx = ChunkContext {
                project_id: "clinic".into(),
                ..Default::default()
            };
            let ids = vault
                .stage_note(
                    &format!("Encounter summary with {marker} and follow-up protocol."),
                    &ctx,
                    &caller,
                    &models,
                )
                .await
                .unwrap();
            assert_eq!(ids.len(), 1);
        }

        // Verify raw file bytes on disk are encrypted and carry BRVAULT1 header
        let raw_bytes = std::fs::read(&vault_path).unwrap();
        assert!(raw_bytes.starts_with(BRVAULT_MAGIC));
        let sqlite_sig = b"SQLite format 3";
        assert!(
            !raw_bytes.windows(sqlite_sig.len()).any(|w| w == sqlite_sig),
            "Raw vault must not contain unencrypted SQLite header"
        );
        let marker_bytes = marker.as_bytes();
        assert!(
            !raw_bytes.windows(marker_bytes.len()).any(|w| w == marker_bytes),
            "Raw vault must not contain plaintext chunk marker"
        );

        // Wrong key must fail to open
        assert!(Vault::open_existing(&vault_path, &wrong_key).is_err());

        // Correct key reopens and retrieves via FTS5 + sqlite-vec
        let mut reopened = Vault::open_existing(&vault_path, &key).unwrap();
        let res = reopened
            .search("PATIENT_CASE_88412", Some("clinic"), false, 5, &caller, &models)
            .await
            .unwrap();
        assert_eq!(res.chunks.len(), 1);
        assert!(res.chunks[0].verbatim_text.contains(marker));
    }

    #[tokio::test]
    async fn human_override_tombstoning_and_chronological_sort() {
        let dir = TempDir::new().unwrap();
        let vault_path = dir.path().join("infra.brvault");
        let (key, _) = generate_new_master_key().unwrap();
        let models = MemoryModels::deterministic(384);
        let caller = CallerContext::default();

        let mut vault =
            Vault::open_or_create(&vault_path, &key, &test_meta("infra", false)).unwrap();

        let ctx_old = ChunkContext {
            project_id: "infra".into(),
            ..Default::default()
        };
        let old_ids = vault
            .stage_note(
                "Primary network gateway configured at 10.0.0.1 for rack A.",
                &ctx_old,
                &caller,
                &models,
            )
            .await
            .unwrap();
        let t_old = Utc::now() - Duration::days(10);
        vault
            .set_chunk_epoch_for_test(&old_ids[0], t_old.timestamp(), t_old)
            .unwrap();

        let corr = vault
            .record_human_correction("10.0.0.1", "10.0.0.254", "infra", &caller, &models)
            .await
            .unwrap();
        assert!(corr.override_id.starts_with("ovr:"));
        assert_eq!(corr.tombstoned_chunk_ids, old_ids);

        let extra_ids = vault
            .stage_note(
                "Rack A gateway firewall updated after migration to 10.0.0.254.",
                &ctx_old,
                &caller,
                &models,
            )
            .await
            .unwrap();
        let t_mid = Utc::now() - Duration::days(2);
        vault
            .set_chunk_epoch_for_test(&extra_ids[0], t_mid.timestamp(), t_mid)
            .unwrap();

        let res = vault
            .search("network gateway 10.0.0", Some("infra"), false, 5, &caller, &models)
            .await
            .unwrap();
        assert_eq!(res.overrides.len(), 1);
        assert_eq!(res.overrides[0].corrected_fact, "10.0.0.254");
        assert!(res
            .chunks
            .iter()
            .all(|c| !old_ids.contains(&c.chunk_id)));
        assert!(res.chunks.windows(2).all(|w| w[0].created_at_epoch <= w[1].created_at_epoch));
    }

    #[tokio::test]
    async fn model_egress_lock_blocks_cloud_and_audits() {
        let dir = TempDir::new().unwrap();
        let vault_path = dir.path().join("restricted_phi.brvault");
        let (key, _) = generate_new_master_key().unwrap();
        let models = MemoryModels::deterministic(384);
        let local_caller = CallerContext {
            user_id: "dr_smith".into(),
            agent_id: "hermes".into(),
            inference_locality: InferenceLocality::Local,
        };
        let cloud_caller = CallerContext {
            user_id: "dr_smith".into(),
            agent_id: "cloud-bot".into(),
            inference_locality: InferenceLocality::Cloud,
        };

        let mut vault =
            Vault::open_or_create(&vault_path, &key, &test_meta("restricted_phi", true)).unwrap();
        vault
            .stage_note(
                "Patient triage note: systolic BP 124/80.",
                &ChunkContext::default(),
                &local_caller,
                &models,
            )
            .await
            .unwrap();

        let err = vault
            .search("triage", None, false, 5, &cloud_caller, &models)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("Model Egress Lock"));
        assert!(vault.audit_entries_count().unwrap() >= 2);

        let ok = vault
            .search("triage", None, false, 5, &local_caller, &models)
            .await
            .unwrap();
        assert_eq!(ok.chunks.len(), 1);
    }

    #[tokio::test]
    async fn undo_mistaken_human_correction_restores_model_memory() {
        let dir = TempDir::new().unwrap();
        let vault_path = dir.path().join("undo_corr.brvault");
        let (key, _) = generate_new_master_key().unwrap();
        let models = MemoryModels::deterministic(384);
        let caller = CallerContext::default();

        let mut vault =
            Vault::open_or_create(&vault_path, &key, &test_meta("undo_corr", false)).unwrap();
        let ctx = ChunkContext {
            project_id: "clinical".into(),
            ..Default::default()
        };

        let orig_ids = vault
            .stage_note(
                "Dosage protocol: 500mg twice daily after meals.",
                &ctx,
                &caller,
                &models,
            )
            .await
            .unwrap();

        // User mistakenly overrides the model's memory
        let corr = vault
            .record_human_correction("500mg", "250mg once daily", "clinical", &caller, &models)
            .await
            .unwrap();
        assert_eq!(corr.tombstoned_chunk_ids, orig_ids);

        let during_override = vault
            .search("Dosage protocol", Some("clinical"), false, 5, &caller, &models)
            .await
            .unwrap();
        assert_eq!(during_override.overrides.len(), 1);
        assert!(during_override
            .chunks
            .iter()
            .all(|c| !orig_ids.contains(&c.chunk_id)));

        // User realizes model was right -> undo last mutation
        let undo_res = vault.undo_mutation(Some("last"), &caller).unwrap();
        assert_eq!(undo_res.tx_id, corr.tx_id);
        assert_eq!(undo_res.deactivated_overrides, 1);
        assert_eq!(undo_res.revived_chunks, 1);
        assert_eq!(undo_res.tombstoned_created_chunks, corr.created_chunk_ids.len());

        let after_undo = vault
            .search("Dosage protocol", Some("clinical"), false, 5, &caller, &models)
            .await
            .unwrap();
        assert!(after_undo.overrides.is_empty());
        assert_eq!(after_undo.chunks.len(), 1);
        assert_eq!(after_undo.chunks[0].chunk_id, orig_ids[0]);
        assert!(after_undo.chunks[0].verbatim_text.contains("500mg twice daily"));

        let ledger = vault.list_mutations(10).unwrap();
        assert!(ledger.iter().any(|m| m.tx_id == corr.tx_id && m.undone));
    }

    #[tokio::test]
    async fn undo_forget_and_archive_restores_previous_state() {
        let dir = TempDir::new().unwrap();
        let vault_path = dir.path().join("undo_ops.brvault");
        let (key, _) = generate_new_master_key().unwrap();
        let models = MemoryModels::deterministic(384);
        let caller = CallerContext::default();

        let mut vault =
            Vault::open_or_create(&vault_path, &key, &test_meta("undo_ops", false)).unwrap();
        let ctx = ChunkContext {
            project_id: "ops".into(),
            ..Default::default()
        };
        let ids = vault
            .stage_note("Server rack 4 uses dual 10GbE uplinks.", &ctx, &caller, &models)
            .await
            .unwrap();
        let cid = &ids[0];

        // Archive hot -> cold, then undo back to hot
        assert_eq!(vault.archive_chunk(cid, &caller).unwrap(), 1);
        let cold_check = vault
            .search("dual 10GbE", Some("ops"), false, 5, &caller, &models)
            .await
            .unwrap();
        assert!(cold_check.chunks.is_empty());

        let undo_arch = vault.undo_mutation(Some("last"), &caller).unwrap();
        assert_eq!(undo_arch.original_action, "archive");
        assert_eq!(undo_arch.restored_states, 1);
        let hot_again = vault
            .search("dual 10GbE", Some("ops"), false, 5, &caller, &models)
            .await
            .unwrap();
        assert_eq!(hot_again.chunks.len(), 1);

        // Forget (tombstone), then undo back to visible
        vault.tombstone_chunk(cid, "accidental_forget", &caller).unwrap();
        let forgotten = vault
            .search("dual 10GbE", Some("ops"), false, 5, &caller, &models)
            .await
            .unwrap();
        assert!(forgotten.chunks.is_empty());

        let undo_forget = vault.undo_mutation(Some("last"), &caller).unwrap();
        assert_eq!(undo_forget.original_action, "forget");
        assert_eq!(undo_forget.revived_chunks, 1);
        let revived = vault
            .search("dual 10GbE", Some("ops"), false, 5, &caller, &models)
            .await
            .unwrap();
        assert_eq!(revived.chunks.len(), 1);
    }

    #[tokio::test]
    async fn fuzzy_identifier_correction_tombstones_and_undoes() {
        let dir = TempDir::new().unwrap();
        let vault_path = dir.path().join("fuzzy_corr.brvault");
        let (key, _) = generate_new_master_key().unwrap();
        let models = MemoryModels::deterministic(384);
        let caller = CallerContext::default();

        let mut vault =
            Vault::open_or_create(&vault_path, &key, &test_meta("fuzzy_corr", false)).unwrap();
        let ctx = ChunkContext {
            project_id: "p40_rig".into(),
            ..Default::default()
        };
        let orig_ids = vault
            .stage_note(
                "4x P40 server is at 10.10.40.12:8080 running llama-server with -ctk q8_0.",
                &ctx,
                &caller,
                &models,
            )
            .await
            .unwrap();

        // Paraphrased wrong_fact (no exact substring match!) still catches `10.10.40.12` + `p40`
        let corr = vault
            .record_human_correction(
                "The P40 server is at 10.10.40.12.",
                "Moved P40 server to 10.10.40.99",
                "p40_rig",
                &caller,
                &models,
            )
            .await
            .unwrap();
        assert_eq!(corr.tombstoned_chunk_ids, orig_ids);

        // Undo revives original chunk cleanly
        let undo = vault.undo_mutation(Some("last"), &caller).unwrap();
        assert_eq!(undo.revived_chunks, 1);
        let after = vault
            .search("10.10.40.12", Some("p40_rig"), false, 5, &caller, &models)
            .await
            .unwrap();
        assert_eq!(after.chunks.len(), 1);
        assert_eq!(after.chunks[0].chunk_id, orig_ids[0]);
    }

    #[tokio::test]
    async fn breakglass_vault_locked_single_use_lease_egress_and_lock_now() {
        let dir = TempDir::new().unwrap();
        let vault_path = dir.path().join("breakglass.brvault");
        let (key, _) = generate_new_master_key().unwrap();
        let models = MemoryModels::deterministic(384);
        let local_caller = CallerContext {
            user_id: "dr_smith".into(),
            agent_id: "hermes".into(),
            inference_locality: InferenceLocality::Local,
        };
        let cloud_caller = CallerContext {
            user_id: "dr_smith".into(),
            agent_id: "cloud-bot".into(),
            inference_locality: InferenceLocality::Cloud,
        };

        let bg_meta = VaultInitMeta {
            vault_name: "breakglass".into(),
            vault_kind: VaultKind::BreakGlass,
            local_inference_only: true,
            embedding_model_id: "deterministic-hash-v1".into(),
            vector_dims: 384,
        };
        let mut vault = Vault::open_or_create(&vault_path, &key, &bg_meta).unwrap();
        vault
            .stage_note(
                "Patient case 2023-07: Jane Doe presented with foreign object retention.",
                &ChunkContext {
                    project_id: "clinic_cases".into(),
                    ..Default::default()
                },
                &local_caller,
                &models,
            )
            .await
            .unwrap();

        // 1. Locked by default: returns BreakGlassLocked with hit count, never plaintext
        let err = vault
            .search("Jane Doe foreign object", Some("clinic_cases"), true, 5, &local_caller, &models)
            .await
            .unwrap_err();
        let req_id = match err.downcast_ref::<VaultError>() {
            Some(VaultError::BreakGlassLocked {
                req_id,
                matching_hits,
                ..
            }) => {
                assert!(*matching_hits >= 1);
                req_id.clone()
            }
            other => panic!("expected BreakGlassLocked, got {other:?}"),
        };

        // 2. Cloud caller blocked by egress lock
        let cloud_err = vault
            .search("Jane Doe", Some("clinic_cases"), true, 5, &cloud_caller, &models)
            .await
            .unwrap_err();
        assert!(matches!(
            cloud_err.downcast_ref::<VaultError>(),
            Some(VaultError::EgressBlocked { .. })
        ));

        // 3. Approve single-use lease -> 1st read succeeds, 2nd read locked again!
        vault
            .approve_breakglass_request(Some(&req_id), 300, true, false, "operator")
            .unwrap();
        let res = vault
            .search("Jane Doe foreign object", Some("clinic_cases"), true, 5, &local_caller, &models)
            .await
            .unwrap();
        assert_eq!(res.chunks.len(), 1);
        assert!(res.chunks[0].verbatim_text.contains("Jane Doe"));

        let second_err = vault
            .search("Jane Doe", Some("clinic_cases"), true, 5, &local_caller, &models)
            .await
            .unwrap_err();
        assert!(matches!(
            second_err.downcast_ref::<VaultError>(),
            Some(VaultError::BreakGlassLocked { .. })
        ));

        // 4. Approve multi-use lease, then test lock_now kill switch
        vault
            .approve_breakglass_request(None, 300, false, false, "operator")
            .unwrap();
        assert_eq!(vault.revoke_all_breakglass_leases("operator").unwrap(), 1);
        let third_err = vault
            .search("Jane Doe", Some("clinic_cases"), true, 5, &local_caller, &models)
            .await
            .unwrap_err();
        assert!(matches!(
            third_err.downcast_ref::<VaultError>(),
            Some(VaultError::BreakGlassLocked { .. })
        ));
    }

    #[tokio::test]
    async fn personal_blocks_secrets_while_breakglass_allows_encrypted_storage() {
        let dir = TempDir::new().unwrap();
        let (key, _) = generate_new_master_key().unwrap();
        let models = MemoryModels::deterministic(384);
        let local_caller = CallerContext {
            agent_id: "test-agent".into(),
            user_id: "operator".into(),
            inference_locality: InferenceLocality::Local,
        };

        // 1. Standard personal vault blocks passwords even if allow_secrets were toggled on
        let personal_path = dir.path().join("personal.brvault");
        let personal_meta = VaultInitMeta {
            vault_name: "personal".into(),
            vault_kind: VaultKind::HotActive,
            local_inference_only: false,
            embedding_model_id: "deterministic-hash-v1".into(),
            vector_dims: 384,
        };
        let mut personal = Vault::open_or_create(&personal_path, &key, &personal_meta).unwrap();
        personal.set_allow_secrets(true);

        let ctx = ChunkContext {
            project_id: "creds".into(),
            user_id: "operator".into(),
            agent_id: "test-agent".into(),
            trust_tier: TrustTier::TierA,
            temperature: Temperature::Hot,
            timestamp_utc: Utc::now(),
            ..Default::default()
        };
        let reject_err = personal
            .stage_note_verified(
                "my password is SuperSecretPassword!99",
                &ctx,
                None,
                None,
                &local_caller,
                &models,
            )
            .await
            .unwrap_err();
        assert!(matches!(
            reject_err.downcast_ref::<VaultError>(),
            Some(VaultError::CredentialBoundary(_))
        ));

        // 2. Break-Glass vault with allow_secrets=true stores password encrypted behind Break-Glass lock
        let bg_path = dir.path().join("breakglass.brvault");
        let bg_meta = VaultInitMeta {
            vault_name: "breakglass".into(),
            vault_kind: VaultKind::BreakGlass,
            local_inference_only: true,
            embedding_model_id: "deterministic-hash-v1".into(),
            vector_dims: 384,
        };
        let mut bg = Vault::open_or_create(&bg_path, &key, &bg_meta).unwrap();
        bg.set_allow_secrets(true);
        let staged = bg
            .stage_note_verified(
                "Router admin password is SuperSecretPassword!99",
                &ctx,
                None,
                None,
                &local_caller,
                &models,
            )
            .await
            .unwrap();
        assert_eq!(staged.chunk_ids.len(), 1);

        // Search must require lease approval first
        let locked = bg
            .search("Router admin password", Some("creds"), true, 5, &local_caller, &models)
            .await
            .unwrap_err();
        assert!(matches!(
            locked.downcast_ref::<VaultError>(),
            Some(VaultError::BreakGlassLocked { .. })
        ));

        bg.approve_breakglass_request(None, 120, true, false, "operator")
            .unwrap();
        let unlocked = bg
            .search("Router admin password", Some("creds"), true, 5, &local_caller, &models)
            .await
            .unwrap();
        assert_eq!(unlocked.chunks.len(), 1);
        assert!(unlocked.chunks[0]
            .verbatim_text
            .contains("SuperSecretPassword!99"));
    }
}
