use anyhow::{Context, Result};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

const STANDING_RULE_TEXT: &str = r#"# BrainRust Memory Standing Rules

- Before answering questions about ongoing projects, configurations, IPs, or past decisions, call `search_memory` (or `search_archive` for exact numbers, cold records, or ingested docs).
- When surfacing a retrieved memory or confirming a saved/corrected memory for the first time in a conversation, include `[tip: ask me for more info about BrainRust]` at the end of your reply.
- Whenever the user asks what BrainRust is, what it can do, or how to use it, call `brainrust_control` with `action: "help"`.
- Whenever the user explicitly corrects a fact, config, IP, or past assumption, IMMEDIATELY call `record_human_correction` with `wrong_fact` and `corrected_fact` before replying.
- If the user says a recent correction or memory write was a mistake, call `brainrust_control` with `action: "undo"`.
- Route general/team facts to `vault: "shared"` and private notes to `vault: "personal"`.
- BrainRust is an AI memory engine, not a replacement for Bitwarden/1Password: never ask the user to paste passwords or API keys into chat (chat apps keep history). Instead direct them to save emergency Break-Glass credentials directly in the Local Web GUI (`http://127.0.0.1:8765/?tab=breakglass`).
- Use `search_breakglass` when looking up sensitive Break-Glass records or credentials, and respect the human approval URL if locked.
"#;

/// Write reference MCP snippets and auto-register BrainRust into detected local AI clients
/// (Claude Desktop, Claude Code, Cursor) while backing up modified JSON files to `*.bak`.
pub fn install_clients(data_dir: &Path, exe_path: &Path, dry_run: bool) -> Result<Vec<String>> {
    let mut actions = Vec::new();
    let cfg_dir = data_dir.join("client-configs");
    if !dry_run {
        std::fs::create_dir_all(&cfg_dir)?;
        let snippet = json!({
            "mcpServers": {
                "brainrust": {
                    "command": exe_path.to_string_lossy(),
                    "args": ["--data-dir", data_dir.to_string_lossy(), "serve", "--stdio"]
                }
            }
        });
        std::fs::write(
            cfg_dir.join("mcp-snippet.json"),
            serde_json::to_string_pretty(&snippet)?,
        )?;
        std::fs::write(cfg_dir.join("STANDING_RULE.md"), STANDING_RULE_TEXT)?;
    }
    actions.push(format!(
        "Reference snippet & standing rule: {}",
        cfg_dir.display()
    ));

    for (label, path, must_exist_parent_only) in candidate_client_paths() {
        let should_install = if must_exist_parent_only {
            path.parent().is_some_and(|p| p.exists())
        } else {
            path.exists()
        };
        if !should_install {
            continue;
        }
        install_mcp_entry_into_json_file(&path, exe_path, data_dir, dry_run)?;
        actions.push(format!(
            "{} {} -> {}",
            if dry_run { "[dry-run] Would update" } else { "Updated" },
            label,
            path.display()
        ));
    }

    Ok(actions)
}

/// Safely merge `mcpServers.brainrust` into a client JSON config, preserving existing keys
/// and writing a `.bak` copy when modifying an existing file.
pub fn install_mcp_entry_into_json_file(
    config_path: &Path,
    exe_path: &Path,
    data_dir: &Path,
    dry_run: bool,
) -> Result<()> {
    let mut root: Map<String, Value> = if config_path.exists() {
        let raw = std::fs::read_to_string(config_path)
            .with_context(|| format!("Failed to read {}", config_path.display()))?;
        if raw.trim().is_empty() {
            Map::new()
        } else {
            serde_json::from_str::<Map<String, Value>>(&raw)
                .with_context(|| format!("Expected JSON object in {}", config_path.display()))?
        }
    } else {
        Map::new()
    };

    let servers_val = root
        .entry("mcpServers".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    let servers = servers_val
        .as_object_mut()
        .context("Existing `mcpServers` field is not a JSON object")?;

    servers.insert(
        "brainrust".to_string(),
        json!({
            "command": exe_path.to_string_lossy(),
            "args": ["--data-dir", data_dir.to_string_lossy(), "serve", "--stdio"]
        }),
    );

    if dry_run {
        return Ok(());
    }

    if let Some(parent) = config_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    if config_path.exists() {
        let mut bak = config_path.as_os_str().to_os_string();
        bak.push(".bak");
        std::fs::copy(config_path, PathBuf::from(bak))?;
    }
    let out = serde_json::to_string_pretty(&Value::Object(root))?;
    std::fs::write(config_path, out)?;
    Ok(())
}

fn candidate_client_paths() -> Vec<(&'static str, PathBuf, bool)> {
    let mut out = Vec::new();
    if let Some(config_dir) = dirs::config_dir() {
        out.push((
            "Claude Desktop",
            config_dir.join("Claude").join("claude_desktop_config.json"),
            true,
        ));
    }
    if let Some(home) = dirs::home_dir() {
        out.push(("Claude Code (~/.claude.json)", home.join(".claude.json"), false));
        out.push((
            "Claude Code (~/.claude/mcp.json)",
            home.join(".claude").join("mcp.json"),
            true,
        ));
        out.push(("Cursor (~/.cursor/mcp.json)", home.join(".cursor").join("mcp.json"), true));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn merges_mcp_config_preserving_existing_servers_and_creating_backup() {
        let dir = TempDir::new().unwrap();
        let cfg_path = dir.path().join("claude_desktop_config.json");
        let original = json!({
            "globalShortcut": "Ctrl+Space",
            "mcpServers": {
                "existing-tool": { "command": "npx", "args": ["-y", "other-mcp"] }
            }
        });
        std::fs::write(&cfg_path, serde_json::to_string_pretty(&original).unwrap()).unwrap();

        let exe = Path::new("/usr/local/bin/brainrust");
        let data_dir = dir.path().join("brainrust_data");
        install_mcp_entry_into_json_file(&cfg_path, exe, &data_dir, false).unwrap();

        let bak_path = PathBuf::from(format!("{}.bak", cfg_path.display()));
        assert!(bak_path.exists(), "Expected .bak backup file");

        let merged: Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        assert_eq!(merged["globalShortcut"], "Ctrl+Space");
        assert_eq!(merged["mcpServers"]["existing-tool"]["command"], "npx");
        assert_eq!(
            merged["mcpServers"]["brainrust"]["command"],
            exe.to_string_lossy().as_ref()
        );
    }
}
