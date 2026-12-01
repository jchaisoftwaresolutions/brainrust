use anyhow::{Context, Result};
use regex::Regex;
use serde_json::json;
use std::path::{Path, PathBuf};

const PLUGIN_YAML: &str = include_str!("../../../integrations/hermes-plugin/plugin.yaml");
const PLUGIN_INIT_PY: &str = include_str!("../../../integrations/hermes-plugin/__init__.py");
const PLUGIN_CONFIG_SCHEMA_PY: &str =
    include_str!("../../../integrations/hermes-plugin/config_schema.py");

#[derive(Debug, Clone)]
pub struct HermesInstallOutcome {
    pub hermes_home: PathBuf,
    pub plugin_dir: PathBuf,
    pub brainrust_json: PathBuf,
    pub config_yaml: PathBuf,
    pub backup_yaml: Option<PathBuf>,
    pub mode: &'static str,
    pub mcp_url: String,
}

pub fn resolve_hermes_home(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        return Ok(p.to_path_buf());
    }
    if let Ok(env_dir) = std::env::var("HERMES_HOME") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    let home = dirs::home_dir().context("Could not determine user home directory")?;
    Ok(home.join(".hermes"))
}

/// Install the BrainRust Hermes `MemoryProvider` plugin and update `<hermes_home>/config.yaml`
/// (creating a `.bak` copy first when `config.yaml` already exists).
pub fn install_hermes_integration(
    hermes_home: &Path,
    mcp_url: &str,
    default_vault: &str,
    mcp_only: bool,
) -> Result<HermesInstallOutcome> {
    std::fs::create_dir_all(hermes_home)?;
    let plugin_dir = hermes_home.join("plugins").join("brainrust");
    if !mcp_only {
        std::fs::create_dir_all(&plugin_dir)?;
        std::fs::write(plugin_dir.join("plugin.yaml"), PLUGIN_YAML)?;
        std::fs::write(plugin_dir.join("__init__.py"), PLUGIN_INIT_PY)?;
        std::fs::write(plugin_dir.join("config_schema.py"), PLUGIN_CONFIG_SCHEMA_PY)?;
    }

    let brainrust_json = hermes_home.join("brainrust.json");
    let cfg_json = json!({
        "mcp_url": mcp_url,
        "default_vault": default_vault,
        "inference_locality": "local",
        "auto_prefetch": true,
        "auto_sync_turns": true,
    });
    std::fs::write(&brainrust_json, serde_json::to_string_pretty(&cfg_json)? + "\n")?;

    let config_yaml = hermes_home.join("config.yaml");
    let mut backup_yaml = None;
    let existing = if config_yaml.exists() {
        let bak = hermes_home.join("config.yaml.bak");
        std::fs::copy(&config_yaml, &bak)
            .with_context(|| format!("Failed to back up {}", config_yaml.display()))?;
        backup_yaml = Some(bak);
        std::fs::read_to_string(&config_yaml)?
    } else {
        String::new()
    };

    let updated = if mcp_only {
        apply_mcp_only_yaml(&existing, mcp_url)
    } else {
        apply_plugin_yaml(&existing)
    };
    std::fs::write(&config_yaml, updated)?;

    Ok(HermesInstallOutcome {
        hermes_home: hermes_home.to_path_buf(),
        plugin_dir,
        brainrust_json,
        config_yaml,
        backup_yaml,
        mode: if mcp_only { "mcp_servers" } else { "memory_provider_plugin" },
        mcp_url: mcp_url.to_string(),
    })
}

fn apply_plugin_yaml(raw: &str) -> String {
    let mut text = raw.replace("\r\n", "\n");
    let re_provider = Regex::new(r"(?m)^([ \t]+provider:\s*).*$").unwrap();
    let re_memory_hdr = Regex::new(r"(?m)^memory:\s*$").unwrap();

    if re_provider.is_match(&text) {
        text = re_provider
            .replace(&text, "${1}brainrust  # switched from mempalace")
            .into_owned();
    } else if re_memory_hdr.is_match(&text) {
        text = re_memory_hdr
            .replace(&text, "memory:\n  provider: brainrust")
            .into_owned();
    } else {
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        text.push_str("\nmemory:\n  provider: brainrust\n");
    }
    text
}

fn apply_mcp_only_yaml(raw: &str, mcp_url: &str) -> String {
    let mut text = raw.replace("\r\n", "\n");
    let re_provider = Regex::new(r"(?m)^([ \t]+provider:\s*)mempalace.*$").unwrap();
    if re_provider.is_match(&text) {
        text = re_provider
            .replace(&text, "${1}\"\"  # disabled mempalace in favor of BrainRust MCP")
            .into_owned();
    }

    let brainrust_block = concat!(
        "  brainrust:\n",
        "    url: \"__URL__\"\n",
        "    headers:\n",
        "      x-agent-name: \"hermes\"\n",
        "      x-inference-locality: \"local\"\n",
    )
    .replace("__URL__", mcp_url);

    if text.contains("  brainrust:") {
        // Leave user-customized brainrust block intact if already present
        return text;
    }

    let re_mcp_hdr = Regex::new(r"(?m)^mcp_servers:\s*$").unwrap();
    if re_mcp_hdr.is_match(&text) {
        text = re_mcp_hdr
            .replace(&text, format!("mcp_servers:\n{brainrust_block}").as_str())
            .into_owned();
    } else {
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        text.push_str(&format!("\nmcp_servers:\n{brainrust_block}"));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn installs_plugin_switches_mempalace_provider_and_creates_backup() {
        let dir = TempDir::new().unwrap();
        let cfg_yaml = dir.path().join("config.yaml");
        std::fs::write(
            &cfg_yaml,
            "model:\n  default: qwen3.8\nmemory:\n  memory_enabled: true\n  provider: mempalace\n",
        )
        .unwrap();

        let out = install_hermes_integration(
            dir.path(),
            "http://127.0.0.1:8765/mcp",
            "personal",
            false,
        )
        .unwrap();

        assert_eq!(out.mode, "memory_provider_plugin");
        assert!(out.plugin_dir.join("__init__.py").is_file());
        assert!(out.plugin_dir.join("plugin.yaml").is_file());
        assert!(out.plugin_dir.join("config_schema.py").is_file());
        assert!(out.brainrust_json.is_file());
        assert!(dir.path().join("config.yaml.bak").is_file());

        let updated = std::fs::read_to_string(&cfg_yaml).unwrap();
        assert!(updated.contains("provider: brainrust"));
        assert!(!updated.contains("provider: mempalace"));
    }

    #[test]
    fn mcp_only_mode_adds_mcp_server_entry_and_disables_mempalace() {
        let dir = TempDir::new().unwrap();
        let cfg_yaml = dir.path().join("config.yaml");
        std::fs::write(&cfg_yaml, "memory:\n  provider: mempalace\n").unwrap();

        let out = install_hermes_integration(
            dir.path(),
            "http://192.168.1.50:8765/mcp",
            "shared",
            true,
        )
        .unwrap();
        assert_eq!(out.mode, "mcp_servers");
        let updated = std::fs::read_to_string(&cfg_yaml).unwrap();
        assert!(updated.contains("mcp_servers:\n  brainrust:\n    url: \"http://192.168.1.50:8765/mcp\""));
        assert!(!updated.contains("provider: mempalace"));
    }
}
