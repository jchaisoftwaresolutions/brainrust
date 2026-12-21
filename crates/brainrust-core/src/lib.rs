pub mod config;
pub mod crypto_vfs;
pub mod distill;
pub mod embeddings;
pub mod export_graph;
pub mod governance;
pub mod key_manager;
pub mod sanitation;
pub mod snapshots;
pub mod vault;
pub mod verifier;

pub use config::{
    is_ip_allowed, private_vault_name_for_user, sanitize_vault_name, team_vault_name_for_scope,
    validate_ip_allowlist_entry, BrainRustConfig, EmbedderConfig, VerifierConfig,
};
pub use crypto_vfs::{init_sqlite_extensions, register_vault_key, unregister_vault_key, VFS_NAME};
pub use distill::{DistillFormat, DistillManifest, DistillOptions};
pub use embeddings::{
    download_default_models, download_hf_model, is_model_cached, model_subdir, CandleEmbedder,
    CandleReranker, DeterministicHashEmbedder, EmbeddingProvider, HttpEmbedder, LexicalReranker,
    MemoryModels, RerankProvider,
};
pub use export_graph::{
    source_label_for, ChunkGraphLeaf, ExportFormat, ExportStats, ExportedChunk, ExportedOverride,
    ProjectGraphNode, SectionAction, SectionActionOutcome, SourceGraphNode, VaultExportSnapshot,
    VaultGraphSummary,
};
pub use governance::{
    CallerRole, KnowledgeProposal, NewProposal, ProposalDecisionOutcome, ReadPolicy, WritePolicy,
};
pub use key_manager::{
    generate_new_master_key, hash_breakglass_passphrase, keyfile_path, load_master_key,
    parse_key_material, recover_from_mnemonic, store_master_key, verify_breakglass_passphrase,
    KeySource,
};
pub use sanitation::{
    chunk_sanitized_text, chunk_with_params, prune_retry_loops, sanitize_text,
    sanitize_text_with_policy, ChunkContext, SanitationOutcome, SanitizedChunk, StagingTurn,
    Temperature, TrustTier,
};
pub use snapshots::{
    create_vault_snapshot, delete_vault_snapshot, list_vault_snapshots, resolve_snapshot_target,
    rollback_vault_file, snapshots_root_dir, vault_snapshots_dir, HorizonRecommendations,
    RollbackOutcome, SnapshotCreateOutcome, SnapshotListResponse, SnapshotMeta,
    SnapshotRetentionPolicy,
};
pub use vault::{
    AuditLogEntry, BreakGlassLease, BreakGlassRequest, CallerContext, ChunkStateSnapshot,
    CorrectionOutcome, HumanOverride, InferenceLocality, ManifestEntry, MutationDelta,
    MutationRecord, RetrievedChunk, SearchResponse, StageOutcome, UndoOutcome, Vault, VaultError,
    VaultInitMeta, VaultKind, VaultStats,
};
pub use verifier::{
    evaluate_with_reranker_fallback, CertaintyVerdict, LogprobVerifier, VerificationReport,
};
