use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Embedding and reranking provider configuration.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum EmbedderConfig {
    /// Local pure-Rust Candle BERT bi-encoder + cross-encoder reranker.
    LocalCandle {
        embed_model_id: String,
        rerank_model_id: String,
        vector_dims: usize,
    },
    /// External OpenAI-compatible embeddings endpoint (e.g., llama-server or Ollama).
    OpenAiCompatible {
        embed_url: String,
        embed_model: String,
        #[serde(default)]
        api_key: Option<String>,
        vector_dims: usize,
    },
    /// Fast deterministic local feature-hashing embedder (zero downloads, ideal for tests/fallback).
    DeterministicHash { vector_dims: usize },
}

impl Default for EmbedderConfig {
    fn default() -> Self {
        Self::LocalCandle {
            embed_model_id: "BAAI/bge-small-en-v1.5".to_string(),
            rerank_model_id: "cross-encoder/ms-marco-MiniLM-L-6-v2".to_string(),
            vector_dims: 384,
        }
    }
}

impl EmbedderConfig {
    pub fn model_id(&self) -> &str {
        match self {
            Self::LocalCandle { embed_model_id, .. } => embed_model_id,
            Self::OpenAiCompatible { embed_model, .. } => embed_model,
            Self::DeterministicHash { .. } => "deterministic-hash-v1",
        }
    }

    pub fn vector_dims(&self) -> usize {
        match self {
            Self::LocalCandle { vector_dims, .. }
            | Self::OpenAiCompatible { vector_dims, .. }
            | Self::DeterministicHash { vector_dims } => *vector_dims,
        }
    }
}

/// Optional local OpenAI-compatible LLM verifier using 1-token `logprobs` certainty checks.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VerifierConfig {
    #[serde(default)]
    pub enabled: bool,
    pub chat_completions_url: String,
    pub model: String,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default = "default_verified_threshold")]
    pub verified_threshold: f64,
    #[serde(default = "default_uncertain_threshold")]
    pub uncertain_threshold: f64,
    #[serde(default = "default_verifier_timeout_secs")]
    pub timeout_secs: u64,
}

fn default_verified_threshold() -> f64 {
    0.80
}

fn default_uncertain_threshold() -> f64 {
    0.45
}

fn default_verifier_timeout_secs() -> u64 {
    30
}

fn default_true() -> bool {
    true
}

/// Top-level BrainRust node configuration stored in `<data_dir>/config.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainRustConfig {
    #[serde(default = "default_active_vault")]
    pub active_vault: String,
    #[serde(default = "default_http_host")]
    pub http_host: String,
    #[serde(default = "default_http_port")]
    pub http_port: u16,
    #[serde(default)]
    pub auth_token: Option<String>,
    #[serde(default)]
    pub gui_token: Option<String>,
    #[serde(default)]
    pub headless_mode: bool,
    /// Allow explicit credential/password storage inside `BreakGlass` vaults (default: true).
    #[serde(default = "default_true")]
    pub allow_breakglass_secrets: bool,
    #[serde(default)]
    pub embedder: EmbedderConfig,
    #[serde(default)]
    pub verifier: Option<VerifierConfig>,
}

fn default_active_vault() -> String {
    "personal".to_string()
}

fn default_http_host() -> String {
    "127.0.0.1".to_string()
}

fn default_http_port() -> u16 {
    8765
}

impl Default for BrainRustConfig {
    fn default() -> Self {
        Self {
            active_vault: default_active_vault(),
            http_host: default_http_host(),
            http_port: default_http_port(),
            auth_token: None,
            gui_token: None,
            headless_mode: false,
            allow_breakglass_secrets: true,
            embedder: EmbedderConfig::default(),
            verifier: None,
        }
    }
}

impl BrainRustConfig {
    /// Resolve the BrainRust data directory from explicit override, `BRAINRUST_HOME`, or `~/.brainrust`.
    pub fn resolve_data_dir(explicit: Option<&Path>) -> Result<PathBuf> {
        if let Some(p) = explicit {
            return Ok(p.to_path_buf());
        }
        if let Ok(env_dir) = std::env::var("BRAINRUST_HOME") {
            let trimmed = env_dir.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed));
            }
        }
        let home = dirs::home_dir().context("Could not determine user home directory")?;
        Ok(home.join(".brainrust"))
    }

    pub fn config_path(data_dir: &Path) -> PathBuf {
        data_dir.join("config.toml")
    }

    pub fn vaults_dir(data_dir: &Path) -> PathBuf {
        data_dir.join("vaults")
    }

    pub fn models_dir(data_dir: &Path) -> PathBuf {
        data_dir.join("models")
    }

    pub fn vault_path(data_dir: &Path, vault_name: &str) -> Result<PathBuf> {
        let sanitized = sanitize_vault_name(vault_name)?;
        Ok(Self::vaults_dir(data_dir).join(format!("{sanitized}.brvault")))
    }

    pub fn load_or_default(data_dir: &Path) -> Result<Self> {
        let path = Self::config_path(data_dir);
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("Failed to read config at {}", path.display()))?;
        let cfg: Self = toml::from_str(&raw)
            .with_context(|| format!("Failed to parse TOML config at {}", path.display()))?;
        Ok(cfg)
    }

    pub fn ensure_gui_token(&mut self) -> String {
        if let Some(tok) = &self.gui_token {
            if !tok.trim().is_empty() {
                return tok.clone();
            }
        }
        let fresh = uuid::Uuid::new_v4().simple().to_string();
        self.gui_token = Some(fresh.clone());
        fresh
    }

    pub fn save(&self, data_dir: &Path) -> Result<()> {
        std::fs::create_dir_all(data_dir)?;
        std::fs::create_dir_all(Self::vaults_dir(data_dir))?;
        std::fs::create_dir_all(Self::models_dir(data_dir))?;
        let path = Self::config_path(data_dir);
        let serialized = toml::to_string_pretty(self)?;
        std::fs::write(&path, serialized)
            .with_context(|| format!("Failed to write config to {}", path.display()))?;
        Ok(())
    }
}

/// Validate a vault name to prevent path traversal and invalid filenames.
pub fn sanitize_vault_name(name: &str) -> Result<String> {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        anyhow::bail!("Vault name must be 1..=64 characters");
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        anyhow::bail!(
            "Vault name '{trimmed}' must contain only ASCII letters, digits, '_' or '-'"
        );
    }
    Ok(trimmed.to_string())
}
