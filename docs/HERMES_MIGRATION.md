# Using BrainRust with Hermes Agent & Migrating from MemPalace

You can run BrainRust with your existing **Hermes Agent** installation in either of two ways:

1. **Native Hermes `MemoryProvider` Plugin (`memory.provider: brainrust`)** *(recommended)* — gives you automatic pre-turn prefetching, automatic substantive-turn staging, pre-compress checkpoints (`checkpoint_api_version = 2`), native `MEMORY.md`/`USER.md` write mirroring, **and** all 7 BrainRust tools (`brainrust_search_memory`, `brainrust_search_archive`, `brainrust_stage_note`, `brainrust_record_correction`, `brainrust_verify_claim`, `brainrust_search_breakglass`, `brainrust_control`). Zero third-party Python packages required (`pip_dependencies: []`).
2. **Streamable HTTP MCP Only (`mcp_servers.brainrust`)** — connects Hermes directly to BrainRust's `/mcp` server while disabling MemPalace.

---

## Option A — Same Machine Turnkey Setup & MemPalace Migration

If Hermes and BrainRust run on the same computer/server, run one command:

```bash
# Preview what will be imported from ~/.mempalace without writing anything
brainrust import-mempalace --dry-run

# Initialize BrainRust, import MemPalace -> `personal` vault, install the Hermes plugin, and switch config.yaml
brainrust setup-hermes
```

What `brainrust setup-hermes` does safely:
1. Ensures BrainRust's 3 default encrypted vaults (`personal`, `shared`, `breakglass`) exist.
2. Auto-discovers your MemPalace palace (`~/.hermes/mempalace.json`, `MEMPALACE_PALACE_PATH`, `~/.mempalace/config.json`, or `~/.mempalace/palace`) and imports it **read-only** into BrainRust (leaving `~/.mempalace` completely untouched so you can keep it or roll back anytime).
3. Backs up `~/.hermes/config.yaml` to `~/.hermes/config.yaml.bak`.
4. Installs the zero-dependency BrainRust plugin into `~/.hermes/plugins/brainrust/`, writes `~/.hermes/brainrust.json`, and switches `memory.provider: mempalace` → `memory.provider: brainrust`.

Start or check BrainRust's background HTTP/MCP server (required so the plugin can talk to `http://127.0.0.1:8765/mcp`):

```bash
brainrust service install --lan
brainrust service status
```

Then restart Hermes and check:

```bash
hermes memory status
```

---

## Option B — Split-Host Setup (Hermes on Linux/Docker, BrainRust on Another Host)

If your **Hermes Agent** runs on a remote Linux workstation/GPU server and **BrainRust** runs elsewhere on your LAN (e.g. `192.168.1.50`), you have two clean choices:

### B1. Keep BrainRust on your workstation, point remote Hermes over LAN
1. On the BrainRust machine:
   ```bash
   brainrust setup --lan --service
   brainrust import-mempalace /path/to/copied/palace_or_export
   ```
   *(Or copy `~/.mempalace/` / run `mempalace export` on Linux and import that folder via **Settings & Quick Setup → Migrate from MemPalace / Hermes** in the Web GUI!)*
2. On the Hermes machine, run:
   ```bash
   brainrust setup-hermes --skip-import --url http://192.168.1.50:8765/mcp
   ```
   *(Or copy `integrations/hermes-plugin/` to `~/.hermes/plugins/brainrust/`, write `~/.hermes/brainrust.json` with `"mcp_url": "http://192.168.1.50:8765/mcp"`, and set `memory.provider: brainrust` in `~/.hermes/config.yaml`.)*

### B2. Run BrainRust directly on the Hermes Linux server *(fastest, localhost-only)*
```bash
# On the Linux server (headless keyfile mode, no desktop browser needed on the box):
brainrust setup --lan --service --headless
brainrust setup-hermes
```

---

## How MemPalace Data Maps into BrainRust

| MemPalace Source | How BrainRust Imports It |
|---|---|
| `chroma.sqlite3` or `sqlite_exact.sqlite3` drawers | Encrypted into `.brvault` chunks with original `filed_at` / `created_at` timestamps preserved (`Wing/Room` → `project`, `\x01mpesc:` unescaped cleanly, `_bookkeeping` skipped) |
| Secrets & API keys inside drawers | Run through BrainRust's **Sanitation Gate**: inline API keys/tokens are redacted, raw password lines are skipped and counted without aborting the import |
| `knowledge_graph.sqlite3` (`entities` + `triples`) | Active triples (`valid_to` empty) → **Hot** `mempalace/knowledge_graph` facts; Ended triples (`valid_to` set) → **Cold** historical facts |
| `diary.jsonl` & `identity.txt` | Imported into `mempalace/diary` and `mempalace/identity` |
| `mempalace export` Markdown folder (`<wing>/<room>.md`) | Parsed section-by-section preserving blockquote text, source file, and timestamp |
| Re-running import | **Idempotent**: skips unchanged records (`sha256` manifest check) |
| Rolling back an import | Every import creates a single `tx:...` ledger transaction — revert anytime with `brainrust undo tx:... --vault personal` or in the Web GUI **History & Undo** tab |

---

## CLI Reference & Web GUI Importer

```bash
# Preview counts and redactions without modifying any vault
brainrust import-mempalace --dry-run

# Import an explicit `mempalace export` folder or sqlite file into Cold Archive
brainrust import-mempalace ./palace_export --vault shared --cold

# Install Hermes in pure MCP HTTP mode instead of the MemoryProvider plugin
brainrust setup-hermes --mcp-only --url http://127.0.0.1:8765/mcp
```

You can also run dry-run previews and imports visually from the BrainRust Local Web GUI: **Settings & Quick Setup → Migrate from MemPalace / Hermes**.

---

## Manual `config.yaml` Reference (MCP-Only Alternative)

If you prefer not to use Hermes's `MemoryProvider` plugin API, add BrainRust directly under `mcp_servers:` in `~/.hermes/config.yaml` and clear `memory.provider`:

```yaml
memory:
  memory_enabled: true
  provider: ""

mcp_servers:
  brainrust:
    url: "http://127.0.0.1:8765/mcp"
    headers:
      x-agent-name: "hermes"
      x-inference-locality: "local"
```
