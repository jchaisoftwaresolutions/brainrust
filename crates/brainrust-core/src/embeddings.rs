use crate::config::EmbedderConfig;
use anyhow::{Context, Result};
use async_trait::async_trait;
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Linear, Module, VarBuilder};
use candle_transformers::models::bert::{BertModel, Config as BertConfig};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokenizers::{EncodeInput, PaddingParams, Tokenizer, TruncationParams};
use tracing::{info, warn};

/// Trait for dense vector embedding providers.
#[async_trait]
pub trait EmbeddingProvider: Send + Sync {
    fn model_id(&self) -> &str;
    fn dims(&self) -> usize;
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
}

/// Trait for cross-encoder or lexical query-passage rerankers.
#[async_trait]
pub trait RerankProvider: Send + Sync {
    async fn rerank(&self, query: &str, documents: &[String]) -> Result<Vec<f32>>;
}

/// Combined embedder + reranker bundle used by vaults and MCP handlers.
pub struct MemoryModels {
    pub embedder: Arc<dyn EmbeddingProvider>,
    pub reranker: Arc<dyn RerankProvider>,
}

impl MemoryModels {
    /// Load models according to configuration, falling back gracefully to deterministic hashing
    /// when local Candle weights have not yet been downloaded.
    pub fn from_config(cfg: &EmbedderConfig, models_dir: &Path) -> Result<Self> {
        match cfg {
            EmbedderConfig::LocalCandle {
                embed_model_id,
                rerank_model_id,
                vector_dims,
            } => {
                let embed_dir = model_subdir(models_dir, embed_model_id);
                let rerank_dir = model_subdir(models_dir, rerank_model_id);

                let embedder: Arc<dyn EmbeddingProvider> =
                    if is_model_cached(&embed_dir) {
                        Arc::new(CandleEmbedder::load(
                            embed_model_id,
                            &embed_dir,
                            *vector_dims,
                        )?)
                    } else {
                        warn!(
                            "Local embedding model '{}' not found in {}; using DeterministicHash fallback until `brainrust init` downloads models.",
                            embed_model_id,
                            embed_dir.display()
                        );
                        Arc::new(DeterministicHashEmbedder::new(*vector_dims))
                    };

                let reranker: Arc<dyn RerankProvider> = if is_model_cached(&rerank_dir) {
                    Arc::new(CandleReranker::load(rerank_model_id, &rerank_dir)?)
                } else {
                    Arc::new(LexicalReranker)
                };

                Ok(Self { embedder, reranker })
            }
            EmbedderConfig::OpenAiCompatible {
                embed_url,
                embed_model,
                api_key,
                vector_dims,
            } => Ok(Self {
                embedder: Arc::new(HttpEmbedder::new(
                    embed_url.clone(),
                    embed_model.clone(),
                    api_key.clone(),
                    *vector_dims,
                )),
                reranker: Arc::new(LexicalReranker),
            }),
            EmbedderConfig::DeterministicHash { vector_dims } => Ok(Self {
                embedder: Arc::new(DeterministicHashEmbedder::new(*vector_dims)),
                reranker: Arc::new(LexicalReranker),
            }),
        }
    }

    pub fn deterministic(dims: usize) -> Self {
        Self {
            embedder: Arc::new(DeterministicHashEmbedder::new(dims)),
            reranker: Arc::new(LexicalReranker),
        }
    }
}

pub fn model_subdir(models_dir: &Path, model_id: &str) -> PathBuf {
    models_dir.join(model_id.replace('/', "__"))
}

pub fn is_model_cached(dir: &Path) -> bool {
    dir.join("config.json").exists()
        && dir.join("tokenizer.json").exists()
        && dir.join("model.safetensors").exists()
}

/// Download `config.json`, `tokenizer.json`, and `model.safetensors` from Hugging Face into `models_dir`.
pub async fn download_hf_model(models_dir: &Path, model_id: &str) -> Result<PathBuf> {
    let target_dir = model_subdir(models_dir, model_id);
    std::fs::create_dir_all(&target_dir)?;
    let client = Client::builder()
        .user_agent("brainrust/0.1.0")
        .build()?;

    for file in ["config.json", "tokenizer.json", "model.safetensors"] {
        let dest = target_dir.join(file);
        if dest.exists() && std::fs::metadata(&dest)?.len() > 0 {
            continue;
        }
        let url = format!("https://huggingface.co/{model_id}/resolve/main/{file}");
        info!("Downloading {url} -> {}", dest.display());
        let resp = client
            .get(&url)
            .send()
            .await
            .with_context(|| format!("Failed to request {url}"))?;
        if !resp.status().is_success() {
            anyhow::bail!("HTTP {} downloading {}", resp.status(), url);
        }
        let bytes = resp.bytes().await?;
        let tmp = target_dir.join(format!("{file}.part"));
        std::fs::write(&tmp, &bytes)?;
        std::fs::rename(&tmp, &dest)?;
    }

    Ok(target_dir)
}

/// Download the default local bi-encoder and cross-encoder reranker models.
pub async fn download_default_models(models_dir: &Path, cfg: &EmbedderConfig) -> Result<()> {
    if let EmbedderConfig::LocalCandle {
        embed_model_id,
        rerank_model_id,
        ..
    } = cfg
    {
        download_hf_model(models_dir, embed_model_id).await?;
        download_hf_model(models_dir, rerank_model_id).await?;
    }
    Ok(())
}

/// Pure-Rust Candle BERT bi-encoder (e.g., `BAAI/bge-small-en-v1.5`).
pub struct CandleEmbedder {
    model_id: String,
    dims: usize,
    model: Arc<BertModel>,
    tokenizer: Arc<Tokenizer>,
    device: Device,
}

impl CandleEmbedder {
    pub fn load(model_id: &str, dir: &Path, dims: usize) -> Result<Self> {
        let device = Device::Cpu;
        let cfg_bytes = std::fs::read(dir.join("config.json"))?;
        let cfg: BertConfig = serde_json::from_slice(&cfg_bytes)?;
        let mut tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("Tokenizer load error: {e}"))?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: 512,
                ..Default::default()
            }))
            .map_err(|e| anyhow::anyhow!("Tokenizer truncation error: {e}"))?;
        tokenizer.with_padding(Some(PaddingParams::default()));

        let weights_path = dir.join("model.safetensors");
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[weights_path], DType::F32, &device)?
        };
        let model = BertModel::load(vb.clone(), &cfg)
            .or_else(|_| BertModel::load(vb.pp("bert"), &cfg))
            .context("Failed to load BERT weights into Candle")?;

        Ok(Self {
            model_id: model_id.to_string(),
            dims,
            model: Arc::new(model),
            tokenizer: Arc::new(tokenizer),
            device,
        })
    }

    fn embed_sync(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let inputs: Vec<EncodeInput> = texts.iter().map(|t| EncodeInput::from(t.as_str())).collect();
        let encodings = self
            .tokenizer
            .encode_batch(inputs, true)
            .map_err(|e| anyhow::anyhow!("Tokenization error: {e}"))?;

        let batch = encodings.len();
        let seq_len = encodings.iter().map(|e| e.get_ids().len()).max().unwrap_or(0);
        let mut ids_flat = Vec::with_capacity(batch * seq_len);
        let mut mask_flat = Vec::with_capacity(batch * seq_len);
        let mut type_flat = Vec::with_capacity(batch * seq_len);

        for enc in &encodings {
            ids_flat.extend_from_slice(enc.get_ids());
            mask_flat.extend_from_slice(enc.get_attention_mask());
            type_flat.extend_from_slice(enc.get_type_ids());
        }

        let input_ids = Tensor::from_vec(ids_flat, (batch, seq_len), &self.device)?;
        let attention_mask = Tensor::from_vec(mask_flat, (batch, seq_len), &self.device)?;
        let token_type_ids = Tensor::from_vec(type_flat, (batch, seq_len), &self.device)?;

        let hidden = self
            .model
            .forward(&input_ids, &token_type_ids, Some(&attention_mask))?;
        let cls = hidden.i((.., 0, ..))?;
        let norms = cls.sqr()?.sum_keepdim(1)?.sqrt()?;
        let normalized = cls.broadcast_div(&norms.clamp(1e-12, f64::INFINITY)?)?;
        let rows: Vec<Vec<f32>> = normalized.to_vec2()?;
        Ok(rows)
    }
}

#[async_trait]
impl EmbeddingProvider for CandleEmbedder {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dims(&self) -> usize {
        self.dims
    }

    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let cloned = texts.to_vec();
        let model = Arc::clone(&self.model);
        let tokenizer = Arc::clone(&self.tokenizer);
        let device = self.device.clone();
        let model_id = self.model_id.clone();
        let dims = self.dims;
        tokio::task::spawn_blocking(move || {
            let runner = CandleEmbedder {
                model_id,
                dims,
                model,
                tokenizer,
                device,
            };
            runner.embed_sync(&cloned)
        })
        .await?
    }
}

/// Pure-Rust Candle Cross-Encoder Reranker (e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2`).
pub struct CandleReranker {
    _model_id: String,
    model: Arc<BertModel>,
    pooler_dense: Arc<Linear>,
    classifier: Arc<Linear>,
    tokenizer: Arc<Tokenizer>,
    device: Device,
}

impl CandleReranker {
    pub fn load(model_id: &str, dir: &Path) -> Result<Self> {
        let device = Device::Cpu;
        let cfg_bytes = std::fs::read(dir.join("config.json"))?;
        let cfg: BertConfig = serde_json::from_slice(&cfg_bytes)?;
        let mut tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("Reranker tokenizer load error: {e}"))?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: 256,
                ..Default::default()
            }))
            .map_err(|e| anyhow::anyhow!("Reranker truncation error: {e}"))?;
        tokenizer.with_padding(Some(PaddingParams::default()));

        let weights_path = dir.join("model.safetensors");
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[weights_path], DType::F32, &device)?
        };
        let model = BertModel::load(vb.pp("bert"), &cfg)
            .or_else(|_| BertModel::load(vb.clone(), &cfg))
            .context("Failed to load cross-encoder BERT backbone")?;
        let pooler_dense = candle_nn::linear(
            cfg.hidden_size,
            cfg.hidden_size,
            vb.pp("bert.pooler.dense"),
        )
        .or_else(|_| candle_nn::linear(cfg.hidden_size, cfg.hidden_size, vb.pp("pooler.dense")))
        .context("Failed to load cross-encoder pooler")?;
        let classifier = candle_nn::linear(cfg.hidden_size, 1, vb.pp("classifier"))
            .context("Failed to load cross-encoder classifier head")?;

        Ok(Self {
            _model_id: model_id.to_string(),
            model: Arc::new(model),
            pooler_dense: Arc::new(pooler_dense),
            classifier: Arc::new(classifier),
            tokenizer: Arc::new(tokenizer),
            device,
        })
    }

    fn rerank_sync(&self, query: &str, documents: &[String]) -> Result<Vec<f32>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let mut all_scores = Vec::with_capacity(documents.len());
        for sub in documents.chunks(4) {
            let inputs: Vec<EncodeInput> = sub
                .iter()
                .map(|doc| EncodeInput::Dual(query.into(), doc.as_str().into()))
                .collect();
            let encodings = self
                .tokenizer
                .encode_batch(inputs, true)
                .map_err(|e| anyhow::anyhow!("Reranker tokenization error: {e}"))?;

            let batch = encodings.len();
            let seq_len = encodings.iter().map(|e| e.get_ids().len()).max().unwrap_or(0);
            let mut ids_flat = Vec::with_capacity(batch * seq_len);
            let mut mask_flat = Vec::with_capacity(batch * seq_len);
            let mut type_flat = Vec::with_capacity(batch * seq_len);

            for enc in &encodings {
                ids_flat.extend_from_slice(enc.get_ids());
                mask_flat.extend_from_slice(enc.get_attention_mask());
                type_flat.extend_from_slice(enc.get_type_ids());
            }

            let input_ids = Tensor::from_vec(ids_flat, (batch, seq_len), &self.device)?;
            let attention_mask = Tensor::from_vec(mask_flat, (batch, seq_len), &self.device)?;
            let token_type_ids = Tensor::from_vec(type_flat, (batch, seq_len), &self.device)?;

            let hidden = self
                .model
                .forward(&input_ids, &token_type_ids, Some(&attention_mask))?;
            let cls = hidden.i((.., 0, ..))?;
            let pooled = self.pooler_dense.forward(&cls)?.tanh()?;
            let logits = self.classifier.forward(&pooled)?.squeeze(1)?;
            let raw_logits: Vec<f32> = logits.to_vec1()?;
            // Map logits to (0, 1) via sigmoid for clean fusion with temporal decay
            for x in raw_logits {
                all_scores.push(1.0 / (1.0 + (-x).exp()));
            }
        }
        Ok(all_scores)
    }
}

#[async_trait]
impl RerankProvider for CandleReranker {
    async fn rerank(&self, query: &str, documents: &[String]) -> Result<Vec<f32>> {
        let q = query.to_string();
        let docs = documents.to_vec();
        let runner = Self {
            _model_id: self._model_id.clone(),
            model: Arc::clone(&self.model),
            pooler_dense: Arc::clone(&self.pooler_dense),
            classifier: Arc::clone(&self.classifier),
            tokenizer: Arc::clone(&self.tokenizer),
            device: self.device.clone(),
        };
        tokio::task::spawn_blocking(move || runner.rerank_sync(&q, &docs)).await?
    }
}

/// External OpenAI-compatible embeddings client (`llama-server --embeddings`, Ollama, LiteLLM).
pub struct HttpEmbedder {
    url: String,
    model: String,
    api_key: Option<String>,
    dims: usize,
    client: Client,
}

impl HttpEmbedder {
    pub fn new(url: String, model: String, api_key: Option<String>, dims: usize) -> Self {
        Self {
            url,
            model,
            api_key,
            dims,
            client: Client::new(),
        }
    }
}

#[derive(Serialize)]
struct OpenAiEmbedReq<'a> {
    input: &'a [String],
    model: &'a str,
}

#[derive(Deserialize)]
struct OpenAiEmbedResp {
    data: Vec<OpenAiEmbedItem>,
}

#[derive(Deserialize)]
struct OpenAiEmbedItem {
    embedding: Vec<f32>,
}

#[async_trait]
impl EmbeddingProvider for HttpEmbedder {
    fn model_id(&self) -> &str {
        &self.model
    }

    fn dims(&self) -> usize {
        self.dims
    }

    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut req = self.client.post(&self.url).json(&OpenAiEmbedReq {
            input: texts,
            model: &self.model,
        });
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }
        let resp = req.send().await?.error_for_status()?;
        let parsed: OpenAiEmbedResp = resp.json().await?;
        let mut out = Vec::with_capacity(parsed.data.len());
        for item in parsed.data {
            out.push(l2_normalize(item.embedding));
        }
        Ok(out)
    }
}

/// Fast deterministic feature-hashing embedder (zero external weights, used for tests and offline fallback).
pub struct DeterministicHashEmbedder {
    dims: usize,
}

impl DeterministicHashEmbedder {
    pub fn new(dims: usize) -> Self {
        Self { dims }
    }

    pub fn embed_one(&self, text: &str) -> Vec<f32> {
        let mut vec = vec![0.0f32; self.dims];
        let lower = text.to_ascii_lowercase();
        let tokens: Vec<&str> = lower
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-' && c != '.')
            .filter(|t| !t.is_empty())
            .collect();

        for tok in &tokens {
            let h = fnv1a_64(tok.as_bytes());
            let idx = (h as usize) % self.dims;
            let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
            vec[idx] += sign;

            // Character trigrams capture partial identifiers & IP/error fragments
            let bytes = tok.as_bytes();
            if bytes.len() >= 3 {
                for w in bytes.windows(3) {
                    let gh = fnv1a_64(w);
                    let gidx = (gh as usize) % self.dims;
                    let gsign = if (gh >> 63) == 0 { 0.5 } else { -0.5 };
                    vec[gidx] += gsign;
                }
            }
        }
        l2_normalize(vec)
    }
}

#[async_trait]
impl EmbeddingProvider for DeterministicHashEmbedder {
    fn model_id(&self) -> &str {
        "deterministic-hash-v1"
    }

    fn dims(&self) -> usize {
        self.dims
    }

    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| self.embed_one(t)).collect())
    }
}

/// Lightweight lexical overlap reranker used when cross-encoder weights are not present.
pub struct LexicalReranker;

#[async_trait]
impl RerankProvider for LexicalReranker {
    async fn rerank(&self, query: &str, documents: &[String]) -> Result<Vec<f32>> {
        let q_lower = query.to_ascii_lowercase();
        let q_terms: HashSet<String> = tokenize_terms(&q_lower).into_iter().collect();
        if q_terms.is_empty() {
            return Ok(vec![0.5; documents.len()]);
        }

        let scores = documents
            .iter()
            .map(|doc| {
                let d_lower = doc.to_ascii_lowercase();
                let mut term_counts: HashMap<String, usize> = HashMap::new();
                for t in tokenize_terms(&d_lower) {
                    *term_counts.entry(t).or_insert(0) += 1;
                }
                let matched = q_terms
                    .iter()
                    .filter(|t| term_counts.contains_key(*t))
                    .count() as f32;
                let exact_bonus = if d_lower.contains(&q_lower) { 0.25 } else { 0.0 };
                ((matched / q_terms.len() as f32) * 0.75 + exact_bonus).clamp(0.0, 1.0)
            })
            .collect();

        Ok(scores)
    }
}

fn tokenize_terms(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-' && c != '.')
        .filter(|t| t.len() >= 2)
        .map(|t| t.to_string())
        .collect()
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn l2_normalize(mut v: Vec<f32>) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for x in &mut v {
            *x /= norm;
        }
    }
    v
}
