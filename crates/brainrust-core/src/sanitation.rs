use chrono::{DateTime, Utc};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::LazyLock;

const MAX_LOG_LINE_CHARS: usize = 4000;
const DEFAULT_CHUNK_TOKENS: usize = 256;
const DEFAULT_OVERLAP_TOKENS: usize = 32;

/// Trust tier assigned at write time.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TrustTier {
    /// Explicit user statement, manual correction, or deterministic tool verification.
    TierA,
    /// Agent-inferred summary or tentative working hypothesis subject to passive rank decay.
    TierB,
}

impl TrustTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::TierA => "tier_a",
            Self::TierB => "tier_b",
        }
    }

    pub fn from_input(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "tier_b" | "agent_inferred" | "inferred" | "tentative" => Self::TierB,
            _ => Self::TierA,
        }
    }
}

/// Temperature tier governing passive auto-injection vs explicit archive recall.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Temperature {
    Hot,
    Cold,
}

impl Temperature {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Hot => "hot",
            Self::Cold => "cold",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "cold" | "archive" => Self::Cold,
            _ => Self::Hot,
        }
    }
}

/// Result of running text through the Pre-Write Sanitation Gate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SanitationOutcome {
    /// Clean or safely redacted text ready for chunking and indexing.
    Accepted {
        sanitized_text: String,
        redactions: usize,
        truncated_bloat: bool,
    },
    /// Rejected outright because the note attempts to store raw credentials/secrets.
    RejectedCredentialVaultBoundary { reason: String },
    /// Empty or pure retry-noise after pruning.
    DroppedEmpty,
}

/// A single turn in a multi-turn staging batch for retry-loop pruning.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StagingTurn {
    pub role: String,
    pub content: String,
    pub exit_code: Option<i32>,
    pub verified: bool,
}

/// A sanitized, timestamp-stamped verbatim chunk ready for vault persistence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SanitizedChunk {
    pub chunk_id: String,
    pub verbatim_text: String,
    pub timestamp_utc: DateTime<Utc>,
    pub project_id: String,
    pub user_id: String,
    pub agent_id: String,
    pub trust_tier: TrustTier,
    pub temperature: Temperature,
    pub source_file: Option<String>,
    pub source_sha256: Option<String>,
    pub source_span: Option<String>,
}

/// Metadata attached to chunk production.
#[derive(Debug, Clone)]
pub struct ChunkContext {
    pub project_id: String,
    pub user_id: String,
    pub agent_id: String,
    pub trust_tier: TrustTier,
    pub temperature: Temperature,
    pub source_file: Option<String>,
    pub source_sha256: Option<String>,
    pub source_span: Option<String>,
    pub timestamp_utc: DateTime<Utc>,
}

impl Default for ChunkContext {
    fn default() -> Self {
        Self {
            project_id: "default".to_string(),
            user_id: "local".to_string(),
            agent_id: "brainrust".to_string(),
            trust_tier: TrustTier::TierA,
            temperature: Temperature::Hot,
            source_file: None,
            source_sha256: None,
            source_span: None,
            timestamp_utc: Utc::now(),
        }
    }
}

static RE_PRIVATE_KEY: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----")
        .unwrap()
});

static RE_INLINE_SECRETS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    vec![
        // OpenAI / Stripe / generic sk- keys
        Regex::new(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}\b").unwrap(),
        // AWS Access Key ID
        Regex::new(r"\bAKIA[0-9A-Z]{16}\b").unwrap(),
        // GitHub tokens
        Regex::new(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b").unwrap(),
        Regex::new(r"\bgithub_pat_[A-Za-z0-9_]{30,}\b").unwrap(),
        // Slack tokens
        Regex::new(r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b").unwrap(),
        // US SSN pattern
        Regex::new(r"\b\d{3}-\d{2}-\d{4}\b").unwrap(),
        // Bearer tokens
        Regex::new(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]{24,}=*").unwrap(),
        // Explicit inline password/secret assignments
        Regex::new(r#"(?i)\b(password|passwd|api_secret|client_secret|secret_key)\s*[:=]\s*['"]?([^\s'"]{8,})['"]?"#).unwrap(),
    ]
});

static RE_PURE_SECRET_INTENT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?is)^\s*(?:remember|save|store|keep)?\s*(?:my|the)?\s*(?:master\s+)?(?:password|passphrase|pin|api[ _-]?key|private[ _-]?key|secret[ _-]?token|cvv|credit\s+card)\s*(?:is|=|:)").unwrap()
});

static RE_BASE64_BLOB: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b[A-Za-z0-9+/]{256,}={0,2}\b").unwrap());

/// Run the deterministic Pre-Write Sanitation Gate on incoming raw text with standard boundary checks.
/// Preserves technical details, CLI flags, and code verbatim while blocking raw secrets and bloat.
pub fn sanitize_text(raw: &str) -> SanitationOutcome {
    sanitize_text_with_policy(raw, false)
}

/// Run the Pre-Write Sanitation Gate with configurable secret-storage policy.
/// When `allow_secrets` is `true` (used by `BreakGlass` vaults when enabled), passwords, tokens,
/// and private keys are preserved inside the locked encrypted vault; base64 blobs and oversized log
/// lines are still truncated. When `false`, raw secrets are rejected or redacted with guidance.
pub fn sanitize_text_with_policy(raw: &str, allow_secrets: bool) -> SanitationOutcome {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return SanitationOutcome::DroppedEmpty;
    }

    if !allow_secrets && RE_PRIVATE_KEY.is_match(trimmed) && trimmed.len() < 4096 {
        return SanitationOutcome::RejectedCredentialVaultBoundary {
            reason: "Rejected: `personal` and `shared` vaults block raw private keys, and pasting credentials into chat leaves them in chat history. To store an emergency Break-Glass credential without touching chat logs, enter it directly in the Local Web GUI (`/?tab=breakglass`) under `breakglass`."
                .to_string(),
        };
    }

    if !allow_secrets && RE_PURE_SECRET_INTENT.is_match(trimmed) && trimmed.lines().count() <= 3 {
        return SanitationOutcome::RejectedCredentialVaultBoundary {
            reason: "Rejected: `personal` and `shared` vaults block raw passwords and API keys (and typing secrets in chat leaves them in your chat client's history). BrainRust is an AI memory engine rather than a dedicated password manager like Bitwarden/1Password; to store an emergency Break-Glass credential encrypted without chat logs, enter it directly in the Local Web GUI (`/?tab=breakglass`)."
                .to_string(),
        };
    }

    let mut working = trimmed.to_string();
    let mut redactions = 0usize;

    if !allow_secrets {
        if RE_PRIVATE_KEY.is_match(&working) {
            let count = RE_PRIVATE_KEY.find_iter(&working).count();
            redactions += count;
            working = RE_PRIVATE_KEY
                .replace_all(&working, "[REDACTED_PRIVATE_KEY]")
                .into_owned();
        }

        for pat in RE_INLINE_SECRETS.iter() {
            if pat.is_match(&working) {
                let count = pat.find_iter(&working).count();
                redactions += count;
                working = pat.replace_all(&working, "[REDACTED_SECRET]").into_owned();
            }
        }
    }

    let mut truncated_bloat = false;
    if RE_BASE64_BLOB.is_match(&working) {
        truncated_bloat = true;
        working = RE_BASE64_BLOB
            .replace_all(&working, "[REDACTED_BASE64_BLOB]")
            .into_owned();
    }

    let mut cleaned_lines = Vec::new();
    for line in working.lines() {
        if line.chars().count() > MAX_LOG_LINE_CHARS {
            truncated_bloat = true;
            let prefix: String = line.chars().take(MAX_LOG_LINE_CHARS).collect();
            cleaned_lines.push(format!("{prefix} [...TRUNCATED_LOG_BLOAT...]"));
        } else {
            cleaned_lines.push(line.to_string());
        }
    }

    let final_text = cleaned_lines.join("\n").trim().to_string();
    if final_text.is_empty() {
        return SanitationOutcome::DroppedEmpty;
    }

    SanitationOutcome::Accepted {
        sanitized_text: final_text,
        redactions,
        truncated_bloat,
    }
}

/// Prune dead-end failed retry turns that precede a successful turn in the same session batch.
pub fn prune_retry_loops(turns: &[StagingTurn]) -> Vec<StagingTurn> {
    let mut out = Vec::with_capacity(turns.len());
    for (idx, turn) in turns.iter().enumerate() {
        let is_failed = turn.exit_code.is_some_and(|c| c != 0) && !turn.verified;
        if is_failed {
            let has_later_success = turns[idx + 1..]
                .iter()
                .any(|later| later.verified || later.exit_code == Some(0));
            if has_later_success {
                continue;
            }
        }
        out.push(turn.clone());
    }
    out
}

/// Split sanitized text into ~256-token overlapping chunks and stamp each with an immutable UTC timestamp.
pub fn chunk_sanitized_text(text: &str, ctx: &ChunkContext) -> Vec<SanitizedChunk> {
    chunk_with_params(text, ctx, DEFAULT_CHUNK_TOKENS, DEFAULT_OVERLAP_TOKENS)
}

pub fn chunk_with_params(
    text: &str,
    ctx: &ChunkContext,
    max_tokens: usize,
    overlap_tokens: usize,
) -> Vec<SanitizedChunk> {
    let ts_prefix = format!("[{}]", ctx.timestamp_utc.format("%Y-%m-%d %H:%M UTC"));
    let tokens: Vec<&str> = text.split_whitespace().collect();
    if tokens.is_empty() {
        return Vec::new();
    }

    let step = max_tokens.saturating_sub(overlap_tokens).max(1);
    let mut chunks = Vec::new();
    let mut start = 0usize;

    while start < tokens.len() {
        let end = (start + max_tokens).min(tokens.len());
        let body = tokens[start..end].join(" ");
        let stamped = format!("{ts_prefix} {body}");
        let id = format!(
            "mem:{}",
            &uuid::Uuid::new_v4().simple().to_string()[..10]
        );
        chunks.push(SanitizedChunk {
            chunk_id: id,
            verbatim_text: stamped,
            timestamp_utc: ctx.timestamp_utc,
            project_id: ctx.project_id.clone(),
            user_id: ctx.user_id.clone(),
            agent_id: ctx.agent_id.clone(),
            trust_tier: ctx.trust_tier,
            temperature: ctx.temperature,
            source_file: ctx.source_file.clone(),
            source_sha256: ctx.source_sha256.clone(),
            source_span: ctx.source_span.clone(),
        });
        if end == tokens.len() {
            break;
        }
        start += step;
    }

    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_explicit_password_or_private_key_vaulting() {
        let out = sanitize_text("Remember my password is SuperSecretPassword123!");
        assert!(matches!(
            out,
            SanitationOutcome::RejectedCredentialVaultBoundary { .. }
        ));

        let pk = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEAtest\n-----END RSA PRIVATE KEY-----";
        let out_pk = sanitize_text(pk);
        assert!(matches!(
            out_pk,
            SanitationOutcome::RejectedCredentialVaultBoundary { .. }
        ));
    }

    #[test]
    fn redacts_inline_tokens_and_ssns_while_keeping_cli_flags() {
        let input = "Deployed llama-server -ctk q8_0 -ctv q8_0 --split-mode row with key sk-proj-abcdefghijklmnopqrstuvwxyz1234 and ssn 123-45-6789";
        match sanitize_text(input) {
            SanitationOutcome::Accepted {
                sanitized_text,
                redactions,
                ..
            } => {
                assert_eq!(redactions, 2);
                assert!(sanitized_text.contains("-ctk q8_0 -ctv q8_0 --split-mode row"));
                assert!(!sanitized_text.contains("sk-proj-"));
                assert!(!sanitized_text.contains("123-45-6789"));
                assert!(sanitized_text.contains("[REDACTED_SECRET]"));
            }
            other => panic!("unexpected outcome: {other:?}"),
        }
    }

    #[test]
    fn truncates_massive_log_bloat_and_chunks_256_tokens() {
        let huge = "[INFO] verbose log line entry=12345 status=ok; ".repeat(150);
        match sanitize_text(&huge) {
            SanitationOutcome::Accepted {
                sanitized_text,
                truncated_bloat,
                ..
            } => {
                assert!(truncated_bloat);
                assert!(sanitized_text.contains("[...TRUNCATED_LOG_BLOAT...]"));
            }
            other => panic!("unexpected outcome: {other:?}"),
        }

        let b64 = "A".repeat(400);
        match sanitize_text(&b64) {
            SanitationOutcome::Accepted {
                sanitized_text,
                truncated_bloat,
                ..
            } => {
                assert!(truncated_bloat);
                assert!(sanitized_text.contains("[REDACTED_BASE64_BLOB]"));
            }
            other => panic!("unexpected outcome: {other:?}"),
        }

        let words: Vec<String> = (0..600).map(|i| format!("tok{i}")).collect();
        let long_text = words.join(" ");
        let chunks = chunk_sanitized_text(&long_text, &ChunkContext::default());
        assert_eq!(chunks.len(), 3);
        assert!(chunks[0].verbatim_text.starts_with('['));
        assert!(chunks[0].verbatim_text.contains("tok0"));
        assert!(chunks[1].verbatim_text.contains("tok224"));
    }

    #[test]
    fn prunes_failed_retries_before_verified_fix() {
        let turns = vec![
            StagingTurn {
                role: "tool".into(),
                content: "cmd failed".into(),
                exit_code: Some(1),
                verified: false,
            },
            StagingTurn {
                role: "tool".into(),
                content: "cmd succeeded".into(),
                exit_code: Some(0),
                verified: true,
            },
        ];
        let pruned = prune_retry_loops(&turns);
        assert_eq!(pruned.len(), 1);
        assert_eq!(pruned[0].content, "cmd succeeded");
    }
}
