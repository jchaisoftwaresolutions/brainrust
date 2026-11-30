use anyhow::Result;
use brainrust_core::{
    sanitize_vault_name, BrainRustConfig, LogprobVerifier, MemoryModels, Vault, VaultInitMeta,
    VaultKind, VaultStats,
};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::{Mutex, RwLock};
use zeroize::Zeroizing;

/// Shared state for BrainRust stdio and Streamable HTTP MCP transports.
pub struct McpState {
    pub data_dir: PathBuf,
    master_key: Zeroizing<[u8; 32]>,
    pub config: RwLock<BrainRustConfig>,
    pub models: Arc<MemoryModels>,
    pub verifier: Option<Arc<LogprobVerifier>>,
    vaults: RwLock<HashMap<String, Arc<Mutex<Vault>>>>,
    pub sessions: RwLock<HashSet<String>>,
}

impl McpState {
    pub fn new(
        data_dir: PathBuf,
        master_key: Zeroizing<[u8; 32]>,
        config: BrainRustConfig,
        models: Arc<MemoryModels>,
    ) -> Result<Self> {
        std::fs::create_dir_all(BrainRustConfig::vaults_dir(&data_dir))?;
        let verifier = match &config.verifier {
            Some(vc) if vc.enabled => Some(Arc::new(LogprobVerifier::new(vc.clone())?)),
            _ => None,
        };
        Ok(Self {
            data_dir,
            master_key,
            config: RwLock::new(config),
            models,
            verifier,
            vaults: RwLock::new(HashMap::new()),
            sessions: RwLock::new(HashSet::new()),
        })
    }

    pub async fn active_vault_name(&self) -> String {
        self.config.read().await.active_vault.clone()
    }

    pub async fn http_port(&self) -> u16 {
        self.config.read().await.http_port
    }

    pub async fn ensure_gui_token(&self) -> Result<String> {
        let mut cfg = self.config.write().await;
        if let Some(tok) = &cfg.gui_token {
            if !tok.trim().is_empty() {
                return Ok(tok.clone());
            }
        }
        let fresh = cfg.ensure_gui_token();
        cfg.save(&self.data_dir)?;
        Ok(fresh)
    }

    pub async fn set_active_vault(&self, name: &str) -> Result<()> {
        let clean = sanitize_vault_name(name)?;
        let _ = self.get_or_open_vault(&clean).await?;
        let mut cfg = self.config.write().await;
        cfg.active_vault = clean;
        cfg.save(&self.data_dir)?;
        Ok(())
    }

    pub async fn set_breakglass_secrets(&self, enabled: bool) -> Result<()> {
        {
            let mut cfg = self.config.write().await;
            cfg.allow_breakglass_secrets = enabled;
            cfg.save(&self.data_dir)?;
        }
        let open: Vec<Arc<Mutex<Vault>>> = self.vaults.read().await.values().cloned().collect();
        for v_arc in open {
            let mut guard = v_arc.lock().await;
            if guard.meta().vault_kind == VaultKind::BreakGlass {
                guard.set_allow_secrets(enabled);
            }
        }
        Ok(())
    }

    /// Ensure the 3 standard vaults (`personal`, `shared`, `breakglass`) exist and are initialized.
    pub async fn ensure_standard_vaults(&self) -> Result<()> {
        for (name, kind, local_only) in [
            ("personal", VaultKind::HotActive, false),
            ("shared", VaultKind::HotActive, false),
            ("breakglass", VaultKind::BreakGlass, true),
        ] {
            let path = BrainRustConfig::vault_path(&self.data_dir, name)?;
            if !path.exists() {
                let _ = self.create_vault(name, kind, local_only).await?;
            } else {
                let _ = self.get_or_open_vault(name).await?;
            }
        }
        Ok(())
    }

    pub async fn create_vault(
        &self,
        name: &str,
        kind: VaultKind,
        local_inference_only: bool,
    ) -> Result<Arc<Mutex<Vault>>> {
        let clean = sanitize_vault_name(name)?;
        let cfg = self.config.read().await.clone();
        let path = BrainRustConfig::vault_path(&self.data_dir, &clean)?;
        let meta = VaultInitMeta {
            vault_name: clean.clone(),
            vault_kind: kind,
            local_inference_only,
            embedding_model_id: cfg.embedder.model_id().to_string(),
            vector_dims: cfg.embedder.vector_dims(),
        };
        let mut vault = Vault::open_or_create(&path, &self.master_key, &meta)?;
        if vault.meta().vault_kind == VaultKind::BreakGlass {
            vault.set_allow_secrets(cfg.allow_breakglass_secrets);
        }
        let arc = Arc::new(Mutex::new(vault));
        let mut map = self.vaults.write().await;
        map.insert(clean, Arc::clone(&arc));
        Ok(arc)
    }

    pub async fn get_or_open_vault(&self, name: &str) -> Result<Arc<Mutex<Vault>>> {
        let clean = sanitize_vault_name(name)?;
        {
            let map = self.vaults.read().await;
            if let Some(v) = map.get(&clean) {
                return Ok(Arc::clone(v));
            }
        }

        let cfg = self.config.read().await.clone();
        let path = BrainRustConfig::vault_path(&self.data_dir, &clean)?;
        let mut vault = if path.exists() {
            Vault::open_existing(&path, &self.master_key)?
        } else {
            let is_bg = clean.eq_ignore_ascii_case("breakglass");
            let meta = VaultInitMeta {
                vault_name: clean.clone(),
                vault_kind: if is_bg {
                    VaultKind::BreakGlass
                } else {
                    VaultKind::HotActive
                },
                local_inference_only: is_bg,
                embedding_model_id: cfg.embedder.model_id().to_string(),
                vector_dims: cfg.embedder.vector_dims(),
            };
            Vault::open_or_create(&path, &self.master_key, &meta)?
        };
        if vault.meta().vault_kind == VaultKind::BreakGlass {
            vault.set_allow_secrets(cfg.allow_breakglass_secrets);
        }

        let arc = Arc::new(Mutex::new(vault));
        let mut map = self.vaults.write().await;
        let entry = map.entry(clean).or_insert_with(|| Arc::clone(&arc));
        Ok(Arc::clone(entry))
    }

    /// Discover all `.brvault` files in `<data_dir>/vaults` and return their stats.
    pub async fn list_all_vault_stats(&self) -> Result<Vec<VaultStats>> {
        let vaults_dir = BrainRustConfig::vaults_dir(&self.data_dir);
        let mut names = Vec::new();
        if vaults_dir.exists() {
            for entry in std::fs::read_dir(&vaults_dir)? {
                let entry = entry?;
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) == Some("brvault") {
                    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                        names.push(stem.to_string());
                    }
                }
            }
        }
        names.sort();
        let mut out = Vec::new();
        for name in names {
            let v_arc = self.get_or_open_vault(&name).await?;
            let guard = v_arc.lock().await;
            out.push(guard.stats()?);
        }
        Ok(out)
    }

    pub async fn register_session(&self, sid: String) {
        self.sessions.write().await.insert(sid);
    }

    pub async fn remove_session(&self, sid: &str) -> bool {
        self.sessions.write().await.remove(sid)
    }

    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }
}
