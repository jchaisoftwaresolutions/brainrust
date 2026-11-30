use crate::config::VerifierConfig;
use crate::embeddings::MemoryModels;
use anyhow::{Context, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::time::Duration;

/// Plain-English certainty verdict derived from token log-probabilities (or reranker fallback).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CertaintyVerdict {
    Verified,
    Uncertain,
    Unsupported,
}

impl CertaintyVerdict {
    pub fn as_label(&self) -> &'static str {
        match self {
            Self::Verified => "VERIFIED",
            Self::Uncertain => "UNCERTAIN",
            Self::Unsupported => "UNSUPPORTED",
        }
    }
}

/// Human-friendly verification output with zero exposed probability algebra.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationReport {
    pub verdict: CertaintyVerdict,
    pub support_pct: u8,
    pub plain_summary: String,
    pub used_logprobs: bool,
}

/// Local OpenAI-compatible 1-token `logprobs` verifier designed to tolerate small-model output quirks.
#[derive(Debug, Clone)]
pub struct LogprobVerifier {
    cfg: VerifierConfig,
    client: Client,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResp {
    choices: Vec<ChatChoice>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    #[serde(default)]
    message: Option<ChatMsg>,
    #[serde(default)]
    logprobs: Option<ChoiceLogprobs>,
}

#[derive(Debug, Deserialize)]
struct ChatMsg {
    #[serde(default)]
    content: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChoiceLogprobs {
    #[serde(default)]
    content: Option<Vec<TokenLogprob>>,
}

#[derive(Debug, Deserialize)]
struct TokenLogprob {
    token: String,
    logprob: f64,
    #[serde(default)]
    top_logprobs: Vec<TopLogprob>,
}

#[derive(Debug, Deserialize)]
struct TopLogprob {
    token: String,
    logprob: f64,
}

impl LogprobVerifier {
    pub fn new(cfg: VerifierConfig) -> Result<Self> {
        let client = Client::builder()
            .timeout(Duration::from_secs(cfg.timeout_secs.max(1)))
            .build()
            .context("Failed to build verifier HTTP client")?;
        Ok(Self { cfg, client })
    }

    pub fn config(&self) -> &VerifierConfig {
        &self.cfg
    }

    /// Ask a binary `YES`/`NO` question against a local LLM and inspect internal token probabilities.
    pub async fn verify_claim(&self, claim: &str, evidence: &str) -> Result<VerificationReport> {
        let system_prompt = "Answer strictly YES or NO. Do not explain.";
        let user_prompt = format!(
            "Evidence:\n{evidence}\n\nClaim:\n{claim}\n\nDoes the Evidence directly support the Claim? Answer YES or NO:"
        );

        let body_with_kwargs = json!({
            "model": self.cfg.model,
            "messages": [
                { "role": "system", "content": system_prompt },
                { "role": "user", "content": user_prompt }
            ],
            "temperature": 0.0,
            "max_tokens": 4,
            "logprobs": true,
            "top_logprobs": 5,
            "chat_template_kwargs": { "enable_thinking": false }
        });

        let resp = self.send_probe(&body_with_kwargs).await?;
        let resp = if resp.status().as_u16() == 400 || resp.status().as_u16() == 422 {
            // Retry once without llama.cpp/Qwen-specific `chat_template_kwargs`
            let fallback_body = json!({
                "model": self.cfg.model,
                "messages": [
                    { "role": "system", "content": system_prompt },
                    { "role": "user", "content": user_prompt }
                ],
                "temperature": 0.0,
                "max_tokens": 4,
                "logprobs": true,
                "top_logprobs": 5
            });
            self.send_probe(&fallback_body).await?
        } else {
            resp
        };

        let parsed: ChatCompletionResp = resp.error_for_status()?.json().await?;
        let choice = parsed
            .choices
            .into_iter()
            .next()
            .context("Verifier endpoint returned no choices")?;

        Ok(self.score_choice(choice))
    }

    async fn send_probe(&self, body: &Value) -> Result<reqwest::Response> {
        let mut req = self.client.post(&self.cfg.chat_completions_url).json(body);
        let token = self
            .cfg
            .api_key
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                std::env::var("BRAINRUST_VERIFIER_API_KEY")
                    .ok()
                    .filter(|s| !s.is_empty())
            });
        if let Some(key) = token {
            req = req.bearer_auth(key);
        }
        Ok(req.send().await?)
    }

    fn score_choice(&self, choice: ChatChoice) -> VerificationReport {
        if let Some(tokens) = choice.logprobs.and_then(|lp| lp.content) {
            if let Some(decision_tok) = find_decision_token(&tokens) {
                let (p_yes, p_no) = aggregate_yes_no_probs(decision_tok);
                let total_binary = p_yes + p_no;
                let binary_share = if total_binary > 0.01 {
                    p_yes / total_binary
                } else {
                    p_yes
                };
                let effective_support = p_yes.max(0.0).min(binary_share).clamp(0.0, 1.0);
                let pct = (effective_support * 100.0).round() as u8;

                let (verdict, plain_summary) =
                    if effective_support >= self.cfg.verified_threshold {
                        (
                            CertaintyVerdict::Verified,
                            format!(
                                "VERIFIED ({pct}% internal token certainty) — Directly supported; safe to rely on."
                            ),
                        )
                    } else if effective_support >= self.cfg.uncertain_threshold {
                        (
                            CertaintyVerdict::Uncertain,
                            format!(
                                "UNCERTAIN ({pct}% internal token certainty; model probabilities split) — Saved as a tentative hint; double-check source."
                            ),
                        )
                    } else {
                        (
                            CertaintyVerdict::Unsupported,
                            format!(
                                "UNSUPPORTED ({pct}% internal token certainty) — Likely a guess or unsupported claim; verify manually."
                            ),
                        )
                    };

                return VerificationReport {
                    verdict,
                    support_pct: pct,
                    plain_summary,
                    used_logprobs: true,
                };
            }
        }

        // Fallback when endpoint omitted `logprobs` or emitted unexpected text
        let raw_text = choice
            .message
            .and_then(|m| m.content)
            .unwrap_or_default();
        let norm = normalize_token_text(&raw_text);
        if norm.starts_with("yes") || norm.starts_with("true") {
            VerificationReport {
                verdict: CertaintyVerdict::Uncertain,
                support_pct: 60,
                plain_summary: "UNCERTAIN — Model answered YES, but endpoint did not provide token probabilities; treated cautiously as a tentative hint.".to_string(),
                used_logprobs: false,
            }
        } else {
            VerificationReport {
                verdict: CertaintyVerdict::Unsupported,
                support_pct: 20,
                plain_summary: "UNSUPPORTED — Could not confirm support from model response; verify manually.".to_string(),
                used_logprobs: false,
            }
        }
    }
}

/// Fallback evaluator when no external `verifier_llm` URL is configured: uses the local
/// cross-encoder / lexical reranker against retrieved evidence chunks.
pub async fn evaluate_with_reranker_fallback(
    claim: &str,
    evidence_chunks: &[String],
    models: &MemoryModels,
) -> Result<VerificationReport> {
    if evidence_chunks.is_empty() {
        return Ok(VerificationReport {
            verdict: CertaintyVerdict::Unsupported,
            support_pct: 0,
            plain_summary: "UNSUPPORTED — No matching evidence chunks were found in the vault."
                .to_string(),
            used_logprobs: false,
        });
    }

    let scores = models.reranker.rerank(claim, evidence_chunks).await?;
    let best = scores.into_iter().fold(0.0f32, f32::max).clamp(0.0, 1.0);
    let pct = (best * 100.0).round() as u8;

    let (verdict, plain_summary) = if best >= 0.72 {
        (
            CertaintyVerdict::Verified,
            format!("VERIFIED ({pct}% evidence match via local reranker) — Directly backed by stored vault evidence."),
        )
    } else if best >= 0.35 {
        (
            CertaintyVerdict::Uncertain,
            format!("UNCERTAIN ({pct}% evidence match via local reranker) — Partial match only; review the cited chunks below."),
        )
    } else {
        (
            CertaintyVerdict::Unsupported,
            format!("UNSUPPORTED ({pct}% evidence match via local reranker) — Weak or missing evidence in vault; verify manually."),
        )
    };

    Ok(VerificationReport {
        verdict,
        support_pct: pct,
        plain_summary,
        used_logprobs: false,
    })
}

fn find_decision_token(tokens: &[TokenLogprob]) -> Option<&TokenLogprob> {
    for tok in tokens {
        let norm = normalize_token_text(&tok.token);
        if norm.is_empty()
            || norm == "<think>"
            || norm == "</think>"
            || norm.chars().all(|c| !c.is_ascii_alphanumeric())
        {
            continue;
        }
        if is_yes_token(&norm) || is_no_token(&norm) {
            return Some(tok);
        }
        // Check top_logprobs at this first meaningful position too
        if tok.top_logprobs.iter().any(|t| {
            let tn = normalize_token_text(&t.token);
            is_yes_token(&tn) || is_no_token(&tn)
        }) {
            return Some(tok);
        }
    }
    None
}

fn aggregate_yes_no_probs(tok: &TokenLogprob) -> (f64, f64) {
    let mut p_yes = 0.0f64;
    let mut p_no = 0.0f64;

    if tok.top_logprobs.is_empty() {
        let norm = normalize_token_text(&tok.token);
        let p = tok.logprob.exp().clamp(0.0, 1.0);
        if is_yes_token(&norm) {
            p_yes += p;
        } else if is_no_token(&norm) {
            p_no += p;
        }
        return (p_yes, p_no);
    }

    let mut seen_chosen = false;
    for item in &tok.top_logprobs {
        let norm = normalize_token_text(&item.token);
        if item.token == tok.token {
            seen_chosen = true;
        }
        let p = item.logprob.exp().clamp(0.0, 1.0);
        if is_yes_token(&norm) {
            p_yes += p;
        } else if is_no_token(&norm) {
            p_no += p;
        }
    }

    if !seen_chosen {
        let norm = normalize_token_text(&tok.token);
        let p = tok.logprob.exp().clamp(0.0, 1.0);
        if is_yes_token(&norm) {
            p_yes += p;
        } else if is_no_token(&norm) {
            p_no += p;
        }
    }

    (p_yes.min(1.0), p_no.min(1.0))
}

fn normalize_token_text(s: &str) -> String {
    s.trim()
        .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '<' && c != '>' && c != '/')
        .to_ascii_lowercase()
}

fn is_yes_token(norm: &str) -> bool {
    norm == "yes" || norm == "y" || norm == "true"
}

fn is_no_token(norm: &str) -> bool {
    norm == "no" || norm == "n" || norm == "false"
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{routing::post, Json, Router};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    async fn mock_verifier_server() -> (String, tokio::task::JoinHandle<()>) {
        let call_idx = Arc::new(AtomicUsize::new(0));
        let idx_clone = Arc::clone(&call_idx);

        let app = Router::new().route(
            "/v1/chat/completions",
            post(move |Json(req): Json<Value>| {
                let idx = idx_clone.fetch_add(1, Ordering::SeqCst);
                async move {
                    let user_msg = req["messages"][1]["content"].as_str().unwrap_or("");
                    if user_msg.contains("CASE_CONFIDENT_YES") {
                        Json(json!({
                            "choices": [{
                                "message": { "content": " yes" },
                                "logprobs": {
                                    "content": [{
                                        "token": " yes",
                                        "logprob": -0.05,
                                        "top_logprobs": [
                                            { "token": " yes", "logprob": -0.05 },
                                            { "token": " no", "logprob": -3.20 }
                                        ]
                                    }]
                                }
                            }]
                        }))
                    } else if user_msg.contains("CASE_SPLIT_DOUBT") {
                        // Model picked YES on the surface, but internal probabilities are split 52% vs 46%
                        Json(json!({
                            "choices": [{
                                "message": { "content": "YES" },
                                "logprobs": {
                                    "content": [{
                                        "token": "YES",
                                        "logprob": -0.65,
                                        "top_logprobs": [
                                            { "token": "YES", "logprob": -0.65 },
                                            { "token": "NO", "logprob": -0.77 }
                                        ]
                                    }]
                                }
                            }]
                        }))
                    } else if user_msg.contains("CASE_NEWLINE_NO") {
                        Json(json!({
                            "choices": [{
                                "message": { "content": "\nNo" },
                                "logprobs": {
                                    "content": [
                                        {
                                            "token": "\n",
                                            "logprob": -0.01,
                                            "top_logprobs": [{ "token": "\n", "logprob": -0.01 }]
                                        },
                                        {
                                            "token": "No",
                                            "logprob": -0.10,
                                            "top_logprobs": [
                                                { "token": "No", "logprob": -0.10 },
                                                { "token": "Yes", "logprob": -2.50 }
                                            ]
                                        }
                                    ]
                                }
                            }]
                        }))
                    } else {
                        let _ = idx;
                        Json(json!({
                            "choices": [{
                                "message": { "content": "YES" },
                                "logprobs": null
                            }]
                        }))
                    }
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (format!("http://{addr}/v1/chat/completions"), handle)
    }

    #[tokio::test]
    async fn logprob_yes_no_handles_confident_split_and_small_model_quirks() {
        let (url, handle) = mock_verifier_server().await;
        let verifier = LogprobVerifier::new(VerifierConfig {
            enabled: true,
            chat_completions_url: url,
            model: "qwen3.8-local".to_string(),
            api_key: None,
            verified_threshold: 0.80,
            uncertain_threshold: 0.45,
            timeout_secs: 5,
        })
        .unwrap();

        // 1. Confident YES with leading space
        let r1 = verifier
            .verify_claim("CASE_CONFIDENT_YES", "Explicit evidence line.")
            .await
            .unwrap();
        assert_eq!(r1.verdict, CertaintyVerdict::Verified);
        assert!(r1.support_pct >= 90);
        assert!(r1.used_logprobs);

        // 2. Hidden split doubt even though surface text said YES
        let r2 = verifier
            .verify_claim("CASE_SPLIT_DOUBT", "Ambiguous evidence.")
            .await
            .unwrap();
        assert_eq!(r2.verdict, CertaintyVerdict::Uncertain);
        assert!(r2.support_pct < 60);
        assert!(r2.used_logprobs);

        // 3. Leading newline skipped cleanly -> NO detected
        let r3 = verifier
            .verify_claim("CASE_NEWLINE_NO", "Contradicting evidence.")
            .await
            .unwrap();
        assert_eq!(r3.verdict, CertaintyVerdict::Unsupported);
        assert!(r3.support_pct < 20);
        assert!(r3.used_logprobs);

        // 4. Missing logprobs fallback -> cautious Uncertain
        let r4 = verifier
            .verify_claim("CASE_NO_LOGPROBS", "Some evidence.")
            .await
            .unwrap();
        assert_eq!(r4.verdict, CertaintyVerdict::Uncertain);
        assert!(!r4.used_logprobs);

        handle.abort();
    }
}
