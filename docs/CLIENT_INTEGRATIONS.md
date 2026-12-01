# Connecting Other MCP Clients to BrainRust

BrainRust supports **both** local `stdio` JSON-RPC (desktop IDEs & CLI agents) and **dual-era Streamable HTTP** (`/mcp`, Open WebUI & networked agents) from the same single binary and encrypted `.brvault` store.

---

## Automatic Registration (Claude Desktop, Claude Code, Cursor)

Run once after building or installing BrainRust:

```bash
brainrust install-clients
```

Use `--dry-run` first to preview file edits (existing client JSON configs are automatically backed up to `*.bak`).

This creates reference snippets under `~/.brainrust/client-configs/mcp-snippet.json` and registers:

```json
{
  "mcpServers": {
    "brainrust": {
      "command": "/path/to/brainrust",
      "args": ["--data-dir", "/path/to/.brainrust", "serve", "--stdio"]
    }
  }
}
```

> **Note:** When running `--stdio` without `--no-gui`, BrainRust automatically launches the localhost Web GUI sidecar on `127.0.0.1:8765` (when the port is free) so Break-Glass unlock links always work in your browser.

---

## Claude Code Lifecycle Hooks (`PreCompact` / `SessionEnd`)

Prevent reasoning loss when Claude Code compacts context or closes a session by staging the session transcript automatically (with deterministic retry-loop pruning):

Add to `~/.claude/settings.json`:

```json
{
  "hooks": {
    "PreCompact": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "brainrust hook-stage --project workspace --agent claude-code"
          }
        ]
      }
    ]
  }
}
```

---

## Cursor / Windsurf / VS Code (MCP `stdio`)

Paste into `.cursor/mcp.json`, `~/.cursor/mcp.json`, or your IDE's MCP config:

```json
{
  "mcpServers": {
    "brainrust": {
      "command": "brainrust",
      "args": ["serve", "--stdio"]
    }
  }
}
```

---

## Hermes Agent (Native Plugin + MemPalace Migration)

See **[Hermes Agent & MemPalace Migration Guide](HERMES_MIGRATION.md)** for full instructions, including:
- One-command migration (`brainrust setup-hermes`) that imports `~/.mempalace` read-only and switches `memory.provider: mempalace` → `memory.provider: brainrust` (`integrations/hermes-plugin/`).
- Split-host setups (`brainrust setup-hermes --skip-import --url http://<HOST_IP>:8765/mcp`).
- Manual `mcp_servers.brainrust` Streamable HTTP YAML configuration (`--mcp-only`).

---

## Generic Streamable HTTP Clients

Start BrainRust in service or HTTP mode:

```bash
brainrust setup --lan --service
```

Connect your HTTP MCP client to:
- **Endpoint**: `http://127.0.0.1:8765/mcp` (or `http://<HOST_IP>:8765/mcp` across LAN)
- **Supported MCP protocol versions**: `2026-07-28`, `2025-11-25`, `2025-06-18`, `2025-03-26`, `2024-11-05`
- **Optional caller provenance headers** (used in Break-Glass policies & Audit Log):
  - `x-agent-name`: e.g. `hermes-agent`, `openwebui`
  - `x-user-id`: e.g. `operator`
  - `x-inference-locality`: `local` or `cloud` (enforces Model Egress Lock on `local_only` vaults)
- **Optional Bearer Auth**: If `auth_token` is set in `config.toml`, pass `Authorization: Bearer <auth_token>`.
