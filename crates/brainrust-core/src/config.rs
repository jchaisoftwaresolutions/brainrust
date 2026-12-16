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
    /// Optional IP / CIDR allowlist (e.g. `["192.168.1.0/24", "172.16.0.0/12"]`).
    /// Empty = open default. Loopback (`127.0.0.1`, `::1`) is always permitted.
    #[serde(default)]
    pub allowed_ips: Vec<String>,
    /// Optional Argon2id human approval passphrase hash (`BRBG1:...`) required to unlock Break-Glass vaults.
    #[serde(default)]
    pub breakglass_passphrase_hash: Option<String>,
    #[serde(default)]
    pub headless_mode: bool,
    /// Allow explicit credential/password storage inside `BreakGlass` vaults (default: true).
    #[serde(default = "default_true")]
    pub allow_breakglass_secrets: bool,
    /// Enterprise / LDAP mode: trust forwarded Open WebUI user identity headers
    /// (`X-OpenWebUI-User-Email`, `X-OpenWebUI-User-Id`, `X-OpenWebUI-User-Role`).
    /// Only enable when `allowed_ips` and/or `auth_token` restricts `/mcp` to your Open WebUI host.
    #[serde(default)]
    pub trust_openwebui_headers: bool,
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
            allowed_ips: Vec::new(),
            breakglass_passphrase_hash: None,
            headless_mode: false,
            allow_breakglass_secrets: true,
            trust_openwebui_headers: false,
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

    pub fn ensure_auth_token(&mut self) -> String {
        if let Some(tok) = &self.auth_token {
            if !tok.trim().is_empty() {
                return tok.clone();
            }
        }
        let fresh = format!("br_mcp_{}", uuid::Uuid::new_v4().simple());
        self.auth_token = Some(fresh.clone());
        fresh
    }

    pub fn has_breakglass_passphrase(&self) -> bool {
        self.breakglass_passphrase_hash
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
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

/// Derive a deterministic, safe private vault name (`user_<slug>`) for an LDAP/Open WebUI user ID or email.
pub fn private_vault_name_for_user(user_id: &str) -> String {
    let mut slug = String::new();
    let mut prev_underscore = false;
    for ch in user_id.trim().to_ascii_lowercase().chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch);
            prev_underscore = false;
        } else if !prev_underscore && !slug.is_empty() {
            slug.push('_');
            prev_underscore = true;
        }
        if slug.len() >= 48 {
            break;
        }
    }
    let clean = slug.trim_matches('_');
    if clean.is_empty() {
        "user_unknown".to_string()
    } else if clean.starts_with("user_") {
        clean.to_string()
    } else {
        format!("user_{clean}")
    }
}

/// Normalize an Open WebUI `?team=<name>` query parameter into a scoped team vault (`team_<slug>`).
pub fn team_vault_name_for_scope(raw: &str) -> Result<String> {
    let mut slug = String::new();
    let mut prev_underscore = false;
    for ch in raw.trim().to_ascii_lowercase().chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' {
            slug.push(ch);
            prev_underscore = false;
        } else if !prev_underscore && !slug.is_empty() {
            slug.push('_');
            prev_underscore = true;
        }
        if slug.len() >= 48 {
            break;
        }
    }
    let clean = slug.trim_matches('_');
    if clean.is_empty() {
        anyhow::bail!("Team scope name cannot be empty");
    }
    let prefixed = if clean.starts_with("team_") {
        clean.to_string()
    } else {
        format!("team_{clean}")
    };
    sanitize_vault_name(&prefixed)
}

fn normalize_ip(ip: std::net::IpAddr) -> std::net::IpAddr {
    match ip {
        std::net::IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                std::net::IpAddr::V4(v4)
            } else {
                std::net::IpAddr::V6(v6)
            }
        }
        v4 => v4,
    }
}

/// Validate a single IP address or CIDR block entry (e.g. `192.168.1.50` or `192.168.1.0/24`).
pub fn validate_ip_allowlist_entry(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        anyhow::bail!("IP allowlist entry cannot be empty");
    }
    if let Some((ip_part, prefix_part)) = trimmed.split_once('/') {
        let addr: std::net::IpAddr = ip_part
            .trim()
            .parse()
            .with_context(|| format!("Invalid IP address in CIDR '{trimmed}'"))?;
        let prefix: u8 = prefix_part
            .trim()
            .parse()
            .with_context(|| format!("Invalid CIDR prefix length in '{trimmed}'"))?;
        let max_prefix = match addr {
            std::net::IpAddr::V4(_) => 32,
            std::net::IpAddr::V6(_) => 128,
        };
        if prefix > max_prefix {
            anyhow::bail!("CIDR prefix /{prefix} exceeds maximum /{max_prefix} in '{trimmed}'");
        }
        Ok(format!("{}/{prefix}", ip_part.trim()))
    } else {
        let addr: std::net::IpAddr = trimmed
            .parse()
            .with_context(|| format!("Invalid IP address '{trimmed}'"))?;
        Ok(addr.to_string())
    }
}

/// Check whether `peer` is permitted by `allowlist`.
/// Empty `allowlist` permits all peers; loopback (`127.0.0.1` / `::1`) is always permitted.
pub fn is_ip_allowed(peer: std::net::IpAddr, allowlist: &[String]) -> bool {
    let peer = normalize_ip(peer);
    if peer.is_loopback() || allowlist.is_empty() {
        return true;
    }
    for entry in allowlist {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some((ip_part, prefix_part)) = trimmed.split_once('/') {
            let (Ok(net_ip), Ok(prefix)) = (
                ip_part.trim().parse::<std::net::IpAddr>(),
                prefix_part.trim().parse::<u8>(),
            ) else {
                continue;
            };
            match (peer, normalize_ip(net_ip)) {
                (std::net::IpAddr::V4(p), std::net::IpAddr::V4(n)) if prefix <= 32 => {
                    let mask = if prefix == 0 {
                        0u32
                    } else {
                        u32::MAX << (32 - prefix)
                    };
                    if (u32::from(p) & mask) == (u32::from(n) & mask) {
                        return true;
                    }
                }
                (std::net::IpAddr::V6(p), std::net::IpAddr::V6(n)) if prefix <= 128 => {
                    let mask = if prefix == 0 {
                        0u128
                    } else {
                        u128::MAX << (128 - prefix)
                    };
                    if (u128::from(p) & mask) == (u128::from(n) & mask) {
                        return true;
                    }
                }
                _ => {}
            }
        } else if let Ok(exact) = trimmed.parse::<std::net::IpAddr>() {
            if peer == normalize_ip(exact) {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::IpAddr;

    #[test]
    fn ip_allowlist_supports_loopback_exact_cidr_and_ipv4_mapped_v6() {
        let open: Vec<String> = Vec::new();
        assert!(is_ip_allowed("203.0.113.9".parse().unwrap(), &open));

        let rules = vec![
            validate_ip_allowlist_entry("192.168.1.0/24").unwrap(),
            validate_ip_allowlist_entry("10.42.0.5").unwrap(),
        ];
        // Loopback always allowed
        assert!(is_ip_allowed("127.0.0.1".parse().unwrap(), &rules));
        assert!(is_ip_allowed("::1".parse().unwrap(), &rules));
        // CIDR match & IPv4-mapped IPv6 match
        assert!(is_ip_allowed("192.168.1.99".parse().unwrap(), &rules));
        let mapped: IpAddr = "::ffff:192.168.1.42".parse().unwrap();
        assert!(is_ip_allowed(mapped, &rules));
        // Exact match
        assert!(is_ip_allowed("10.42.0.5".parse().unwrap(), &rules));
        // Blocked outside range
        assert!(!is_ip_allowed("192.168.2.1".parse().unwrap(), &rules));
        assert!(!is_ip_allowed("203.0.113.10".parse().unwrap(), &rules));
        // Invalid CIDR rejected
        assert!(validate_ip_allowlist_entry("192.168.1.0/33").is_err());
    }
}
