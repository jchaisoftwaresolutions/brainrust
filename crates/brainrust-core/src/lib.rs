pub mod config;
pub mod crypto_vfs;
pub mod embeddings;
pub mod key_manager;
pub mod sanitation;
pub mod vault;
pub mod verifier;

pub use config::{sanitize_vault_name, BrainRustConfig, EmbedderConfig, VerifierConfig};
pub use crypto_vfs::{init_sqlite_extensions, register_vault_key, unregister_vault_key, VFS_NAME};
pub use embeddings::{
    download_default_models, download_hf_model, is_model_cached, model_subdir, CandleEmbedder,
    CandleReranker, DeterministicHashEmbedder, EmbeddingProvider, HttpEmbedder, LexicalReranker,
    MemoryModels, RerankProvider,
};
pub use key_manager::{
    generate_new_master_key, keyfile_path, load_master_key, parse_key_material,
    recover_from_mnemonic, store_master_key, KeySource,
};
pub use sanitation::{
    chunk_sanitized_text, chunk_with_params, prune_retry_loops, sanitize_text,
    sanitize_text_with_policy, ChunkContext, SanitationOutcome, SanitizedChunk, StagingTurn,
    Temperature, TrustTier,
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
