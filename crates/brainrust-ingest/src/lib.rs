pub mod extractors;
pub mod mempalace;

pub use mempalace::{
    discover_mempalace_path, import_mempalace, MemPalaceImportOptions, MemPalaceImportStats,
};

use anyhow::{Context, Result};
use brainrust_core::{
    chunk_sanitized_text, sanitize_text, CallerContext, ChunkContext, ManifestEntry, MemoryModels,
    MutationDelta, SanitationOutcome, Temperature, TrustTier, Vault,
};
use chrono::Utc;
use extractors::{extract_segments, is_supported_extension};
use ignore::WalkBuilder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;
use tracing::{debug, warn};

const MAX_FILE_BYTES: u64 = 25 * 1024 * 1024; // 25 MB safety guard

#[derive(Debug, Clone)]
pub struct IngestOptions {
    pub project_id: String,
    pub user_id: String,
    pub agent_id: String,
}

impl Default for IngestOptions {
    fn default() -> Self {
        Self {
            project_id: "corpus".to_string(),
            user_id: "local".to_string(),
            agent_id: "brainrust-ingest".to_string(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IngestStats {
    pub files_scanned: usize,
    pub files_indexed: usize,
    pub files_skipped: usize,
    pub files_deleted: usize,
    pub chunks_created: usize,
    pub chunks_tombstoned: usize,
}

/// Incrementally ingest a file or directory into a BrainRust vault using SHA-256 content hashing.
/// Honors `.gitignore` and `.brvaultignore`, skips unchanged files, re-indexes modified files,
/// and tombstones chunks belonging to deleted files.
pub async fn ingest_path(
    vault: &mut Vault,
    target_path: &Path,
    options: &IngestOptions,
    models: &MemoryModels,
) -> Result<IngestStats> {
    let canonical_root = std::fs::canonicalize(target_path)
        .with_context(|| format!("Target path does not exist: {}", target_path.display()))?;
    let root_str = normalize_path_str(&canonical_root);

    let caller = CallerContext {
        user_id: options.user_id.clone(),
        agent_id: options.agent_id.clone(),
        inference_locality: brainrust_core::InferenceLocality::Local,
    };

    let mut stats = IngestStats::default();
    let mut seen_paths: HashSet<String> = HashSet::new();
    let mut batch_delta = MutationDelta::default();

    let files = collect_candidate_files(Path::new(&root_str));
    for file_path in files {
        stats.files_scanned += 1;
        let canon = std::fs::canonicalize(&file_path).unwrap_or_else(|_| file_path.clone());
        let canon_str = normalize_path_str(&canon);
        seen_paths.insert(canon_str.clone());

        let meta = match std::fs::metadata(&canon) {
            Ok(m) => m,
            Err(err) => {
                warn!("Skipping {}: {err}", canon.display());
                continue;
            }
        };
        if meta.len() > MAX_FILE_BYTES || meta.len() == 0 {
            stats.files_skipped += 1;
            continue;
        }

        let mtime_secs = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let file_size = meta.len() as i64;

        let existing = vault.get_file_manifest(&canon_str)?;
        if let Some(ref entry) = existing {
            if entry.mtime_secs == mtime_secs && entry.file_size == file_size {
                stats.files_skipped += 1;
                continue;
            }
        }

        let bytes = match std::fs::read(&canon) {
            Ok(b) => b,
            Err(err) => {
                warn!("Failed to read {}: {err}", canon.display());
                continue;
            }
        };
        let sha256 = hex::encode(Sha256::digest(&bytes));

        if let Some(ref entry) = existing {
            if entry.sha256 == sha256 {
                // Content unchanged despite mtime touch; refresh manifest metadata
                let updated = ManifestEntry {
                    file_path: canon_str.clone(),
                    mtime_secs,
                    file_size,
                    sha256: sha256.clone(),
                    chunk_ids: entry.chunk_ids.clone(),
                };
                vault.upsert_file_manifest(&updated)?;
                stats.files_skipped += 1;
                continue;
            }
        }

        let segments = match extract_segments(&canon, &bytes) {
            Ok(s) => s,
            Err(err) => {
                debug!("Extractor skipped {}: {err}", canon.display());
                stats.files_skipped += 1;
                continue;
            }
        };

        let mut new_chunks = Vec::new();
        for seg in segments {
            let clean_text = match sanitize_text(&seg.text) {
                SanitationOutcome::Accepted { sanitized_text, .. } => sanitized_text,
                _ => continue,
            };
            let ctx = ChunkContext {
                project_id: options.project_id.clone(),
                user_id: options.user_id.clone(),
                agent_id: options.agent_id.clone(),
                trust_tier: TrustTier::TierA,
                temperature: Temperature::Cold,
                source_file: Some(canon_str.clone()),
                source_sha256: Some(sha256.clone()),
                source_span: Some(seg.span_label),
                timestamp_utc: Utc::now(),
            };
            new_chunks.extend(chunk_sanitized_text(&clean_text, &ctx));
        }

        // Tombstone outdated chunks if file was previously indexed
        if let Some(ref old_entry) = existing {
            for old_cid in &old_entry.chunk_ids {
                if vault.tombstone_chunk_no_ledger(old_cid, "file_updated")? {
                    batch_delta.tombstoned_chunk_ids.push(old_cid.clone());
                    stats.chunks_tombstoned += 1;
                }
            }
        }

        let mut created_ids = Vec::new();
        for batch in new_chunks.chunks(32) {
            let texts: Vec<String> = batch.iter().map(|c| c.verbatim_text.clone()).collect();
            let embs = models.embedder.embed(&texts).await?;
            let ids = vault.insert_chunks_admin(batch, &embs, &caller)?;
            created_ids.extend(ids);
        }

        batch_delta.created_chunk_ids.extend(created_ids.iter().cloned());
        stats.chunks_created += created_ids.len();
        stats.files_indexed += 1;

        vault.upsert_file_manifest(&ManifestEntry {
            file_path: canon_str,
            mtime_secs,
            file_size,
            sha256,
            chunk_ids: created_ids,
        })?;
    }

    // Tombstone deleted files under this root
    let all_manifest = vault.list_all_manifest_entries()?;
    for entry in all_manifest {
        let belongs_to_root = entry.file_path == root_str
            || entry.file_path.starts_with(&format!("{root_str}/"))
            || entry.file_path.starts_with(&format!("{root_str}\\"));
        if belongs_to_root && !seen_paths.contains(&entry.file_path) && !Path::new(&entry.file_path).exists() {
            for cid in &entry.chunk_ids {
                if vault.tombstone_chunk_no_ledger(cid, "file_deleted")? {
                    batch_delta.tombstoned_chunk_ids.push(cid.clone());
                    stats.chunks_tombstoned += 1;
                }
            }
            vault.delete_manifest_entry(&entry.file_path)?;
            stats.files_deleted += 1;
        }
    }

    if !batch_delta.created_chunk_ids.is_empty() || !batch_delta.tombstoned_chunk_ids.is_empty() {
        let summary = format!(
            "Ingested {} ({} indexed, {} deleted, {} created, {} tombstoned)",
            root_str,
            stats.files_indexed,
            stats.files_deleted,
            stats.chunks_created,
            stats.chunks_tombstoned
        );
        vault.record_batch_mutation("ingest", &summary, &batch_delta, &caller)?;
    }

    Ok(stats)
}

fn collect_candidate_files(root: &Path) -> Vec<PathBuf> {
    if root.is_file() {
        return if is_supported_extension(root) {
            vec![root.to_path_buf()]
        } else {
            Vec::new()
        };
    }

    let mut out = Vec::new();
    let walker = WalkBuilder::new(root)
        .standard_filters(true)
        .require_git(false)
        .add_custom_ignore_filename(".brvaultignore")
        .filter_entry(|entry| {
            if entry.file_type().is_some_and(|ft| ft.is_dir()) {
                let name = entry.file_name().to_string_lossy();
                if matches!(
                    name.as_ref(),
                    ".git" | "node_modules" | "target" | "__pycache__" | ".venv" | "dist" | "build"
                ) {
                    return false;
                }
            }
            true
        })
        .build();

    for dent in walker.flatten() {
        let path = dent.path();
        if path.is_file() && is_supported_extension(path) {
            out.push(path.to_path_buf());
        }
    }
    out
}

fn normalize_path_str(p: &Path) -> String {
    let s = p.to_string_lossy().to_string();
    #[cfg(windows)]
    {
        s.strip_prefix(r"\\?\").unwrap_or(&s).to_string()
    }
    #[cfg(not(windows))]
    {
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brainrust_core::{generate_new_master_key, VaultInitMeta, VaultKind};
    use tempfile::TempDir;

    #[tokio::test]
    async fn incremental_ingestion_respects_gitignore_updates_and_deletions() {
        let work = TempDir::new().unwrap();
        let corpus = work.path().join("docs");
        std::fs::create_dir_all(&corpus).unwrap();

        std::fs::write(corpus.join(".gitignore"), "ignored_dir/\n*.secret\n").unwrap();
        std::fs::create_dir_all(corpus.join("ignored_dir")).unwrap();
        std::fs::write(corpus.join("ignored_dir/skip.md"), "SHOULD_NOT_BE_INDEXED").unwrap();
        std::fs::write(corpus.join("keys.secret"), "SHOULD_NOT_BE_INDEXED_SECRET").unwrap();

        std::fs::write(
            corpus.join("arch.md"),
            "# Architecture\nBrainRust uses AES-256-GCM page encryption and SQLite FTS5.",
        )
        .unwrap();
        std::fs::write(
            corpus.join("metrics.csv"),
            "component,latency_ms\nsearch,12\ningest,45\n",
        )
        .unwrap();
        std::fs::write(
            corpus.join("notes.rs"),
            "pub fn hello_brainrust() -> &'static str { \"ok\" }\n",
        )
        .unwrap();

        let vault_path = work.path().join("org_docs.brvault");
        let (key, _) = generate_new_master_key().unwrap();
        let models = MemoryModels::deterministic(384);
        let meta = VaultInitMeta {
            vault_name: "org_docs".into(),
            vault_kind: VaultKind::ReferenceReadOnly,
            local_inference_only: false,
            embedding_model_id: "deterministic-hash-v1".into(),
            vector_dims: 384,
        };
        let mut vault = Vault::open_or_create(&vault_path, &key, &meta).unwrap();
        let opts = IngestOptions {
            project_id: "org_docs".into(),
            ..Default::default()
        };

        // Pass 1: Initial index
        let s1 = ingest_path(&mut vault, &corpus, &opts, &models).await.unwrap();
        assert_eq!(s1.files_indexed, 3);
        assert_eq!(s1.files_skipped, 0);
        assert!(s1.chunks_created >= 3);

        // Verify ignored files were excluded
        let caller = CallerContext::default();
        let ignored_hit = vault
            .search("SHOULD_NOT_BE_INDEXED", None, true, 5, &caller, &models)
            .await
            .unwrap();
        assert!(ignored_hit.chunks.is_empty());

        // Pass 2: Re-run with no edits -> all 3 skipped
        let s2 = ingest_path(&mut vault, &corpus, &opts, &models).await.unwrap();
        assert_eq!(s2.files_indexed, 0);
        assert_eq!(s2.files_skipped, 3);

        // Pass 3: Modify arch.md and delete notes.rs
        std::fs::write(
            corpus.join("arch.md"),
            "# Architecture v2\nBrainRust updated to include cross-encoder reranking.",
        )
        .unwrap();
        std::fs::remove_file(corpus.join("notes.rs")).unwrap();

        let s3 = ingest_path(&mut vault, &corpus, &opts, &models).await.unwrap();
        assert_eq!(s3.files_indexed, 1);
        assert_eq!(s3.files_skipped, 1);
        assert_eq!(s3.files_deleted, 1);
        assert!(s3.chunks_tombstoned >= 2);

        let hit_new = vault
            .search("cross-encoder reranking", None, true, 5, &caller, &models)
            .await
            .unwrap();
        assert_eq!(hit_new.chunks.len(), 1);

        let hit_deleted = vault
            .search("hello_brainrust", None, true, 5, &caller, &models)
            .await
            .unwrap();
        assert!(hit_deleted.chunks.is_empty());
    }
}
