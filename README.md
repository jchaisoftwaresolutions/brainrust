# BrainRust

**Local-first, AES-256-GCM encrypted AI memory engine & dual-era MCP server in a single Rust binary.**

BrainRust replaces fragile cloud memory silos and noisy flat Markdown files with encrypted `.brvault` SQLite containers featuring hybrid **BM25 + `sqlite-vec` + pure-Rust Candle cross-encoder reranking**, deterministic secret gating, lossless **transaction undo**, **Break-Glass human-approved credential & sensitive vaults**, and dual **stdio + Streamable HTTP** MCP transports.

[![CI](https://github.com/jchaisoftwaresolutions/brainrust/actions/workflows/ci.yml/badge.svg)](https://github.com/jchaisoftwaresolutions/brainrust/actions/workflows/ci.yml)

---

## 60-Second Turnkey Setup

> Both setup scripts automatically download the latest prebuilt release binary when available (no Rust installation required). Pass `-FromSource` (Windows) or `--from-source` (Linux/macOS) if you prefer compiling locally.

### Windows (PowerShell)
```powershell
git clone https://github.com/jchaisoftwaresolutions/brainrust.git
cd brainrust
.\scripts\setup.ps1
```

### Linux / macOS
```bash
git clone https://github.com/jchaisoftwaresolutions/brainrust.git
cd brainrust
chmod +x scripts/setup.sh
./scripts/setup.sh
```

Or if `brainrust` is already built/installed on your `PATH`:

```bash
brainrust setup --lan --service --install-clients
```

This single command:
1. Generates your master key (OS Keychain by default, or `--headless` restricted keyfile) + 24-word BIP-39 recovery kit.
2. Downloads local embedding (`BAAI/bge-small-en-v1.5`) & reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) models.
3. Initializes the 3 default vaults: **`personal`**, **`shared`**, and **`breakglass`**.
4. Configures LAN/Docker HTTP access (`http://<HOST_IP>:8765/mcp`) and registers & starts a native background OS service (`brainrust service status|start|stop|uninstall`).
5. Registers `brainrust` automatically in detected Claude Desktop, Claude Code, and Cursor configs.

---

## Documentation & Visual Guides

- **[User Guide](docs/USER_GUIDE.md)** — `personal` vs `shared` vs `breakglass`, storing & retrieving emergency credentials safely in the Web GUI (`/?tab=breakglass`), Break-Glass human passphrase (`brainrust set-breakglass-passphrase`), visual **Memory Map & Cleanup** (Node Graph + Proportional Treemap), plain-text Git drift-audit exports (`brainrust export`), and lossless Undo.
- **[Hermes Agent & MemPalace Migration Guide](docs/HERMES_MIGRATION.md)** — Turnkey `brainrust setup-hermes` plugin install and read-only `brainrust import-mempalace` migration (`chroma.sqlite3`, `sqlite_exact.sqlite3`, `knowledge_graph.sqlite3`, `diary.jsonl`, `mempalace export` Markdown).
- **[Open WebUI Visual Setup Guide](docs/OPEN_WEBUI_SETUP.md)** — Step-by-step screenshots covering MCP Streamable HTTP type, Tool ID, Access Control (`Private → Public`), and per-model Native Function Calling.
- **[Client Integrations Guide](docs/CLIENT_INTEGRATIONS.md)** — Claude Desktop, Claude Code (`PreCompact` hooks), Cursor, Windsurf, and Hermes HTTP MCP setup.

---

## Web GUI & Break-Glass Preview

| Vaults & Quick Guide | Memory Map (Node Graph) | Memory Map (Proportional Treemap) |
|---|---|---|
| ![Vaults Overview](docs/images/brainrust-web-gui-vaults.png) | ![Memory Map Node Graph](docs/images/brainrust-web-gui-map-graph.png) | ![Memory Map Treemap](docs/images/brainrust-web-gui-map-treemap.png) |

| Direct Break-Glass Save (Zero Chat Log) | Break-Glass Human Approval | Settings, Allowlist & Plain-Text Export |
|---|---|---|
| ![Break-Glass Direct Entry](docs/images/brainrust-web-gui-breakglass.png) | ![Break-Glass Unlock](docs/images/brainrust-breakglass-unlock.png) | ![Web GUI Settings](docs/images/brainrust-web-gui-settings.png) |

---

## Architecture Highlights

- **Single Static Binary, Zero Python/ONNX Runtime**: Built with pure Rust (`candle`, `rusqlite` `bundled`, `sqlite-vec`, `axum`, `ring`/`aes-gcm`).
- **Custom SQLite `brvault` VFS**: Page-level `AES-256-GCM` encryption (4096-byte pages, HKDF-SHA256 page/journal subkeys, encrypted rollback journals). Plain `.brvault` files reveal zero readable strings to `strings` or hex inspection.
- **3-Tier Vault Separation**:
  - `personal` — Default private memory (secrets rejected with Break-Glass guidance).
  - `shared` — Team/public memory (automatically searched alongside your active vault).
  - `breakglass` — Encrypted sensitive/credential vault (`local_inference_only = true` by default); blocked from normal `search_memory` and locked behind single-use or time-limited human approval leases + optional **Argon2id human passphrase** (`brainrust set-breakglass-passphrase`, rejecting non-TTY bot shells).
- **Opt-In Network Hardening (Frictionless Open Default)**: Default setup stays open for zero-friction local Open WebUI/Docker installs, while `brainrust setup` and Web GUI Settings let you restrict HTTP/MCP by **IP/CIDR allowlist** (`--allow-ips 192.168.1.0/24,172.16.0.0/12`) and/or **MCP Bearer token** (`--require-auth`).
- **Plain-Text & Git Drift-Audit Exports (`brainrust export`)**: Export active hot memories, cold archives, human overrides, tombstones, and the reversible mutation ledger into deterministic Markdown (`.md`) or `.jsonl` files sorted for zero-noise weekly `git diff` team audits (skipping `breakglass` by default).
- **Visual Memory Map & Bulk Section Cleanup**: Offline SVG Web GUI (`/?tab=map`) with a live toggle between **Clustered Node Graph** and **Proportional Treemap** to forget an entire Project/Source section, move Hot sections to Cold Archive (as one undoable `tx:...`), or permanently purge tombstones + `VACUUM`.
- **Chronological Ground-Truth Retrieval**: Hybrid Reciprocal Rank Fusion (`top-10`) → CPU mini-batched Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`) → **human overrides pinned first**, remaining chunks sorted oldest-to-newest.
- **Lossless Mutation Ledger & Undo**: Every `stage_note`, `record_human_correction`, `archive`, `forget`, and batch `ingest` records a `tx:...` ledger entry enabling full state restoration (`/brainrust undo`).
- **Encrypted Snapshots & Time-Travel Rollbacks (`12h` / `7d` / `2w` / `1mo`)**: Automatic hourly AES-256-GCM encrypted point-in-time vault snapshots (skipping unchanged vaults via SHA-256) with GFS-style tiered retention across **Last 12 hours**, **7 days**, **2 weeks**, and **1 month**, live hot-reload rollback in the Web GUI (`/?tab=history`) or CLI (`brainrust snapshots rollback 7d`), and an automatic `pre_rollback` safety snapshot before every restore.
- **Enterprise LDAP / Open WebUI Multi-User & Per-Vault Governance**: Opt-in `trust_openwebui_headers` mode reads Open WebUI's forwarded LDAP identity headers (`X-OpenWebUI-User-Email`, `X-OpenWebUI-User-Role`) to isolate every user into their own encrypted `user_<slug>.brvault`, supports group-scoped department endpoints (`/mcp?team=engineering`), and provides per-vault `write_policy` (`open` default, `propose` Admin Approval queue, `admin_only`) and `read_policy` (`open`, `approval_required`).
- **Turnkey LoRA / Fine-Tuning Dataset Distillation (`brainrust distill`)**: Convert verified non-Break-Glass memories and `human_overrides` into **Unsloth / TRL / Axolotl-ready** `train.jsonl`, leak-free `eval.jsonl` (grouped by source chunk ID), automatic `dpo.jsonl` preference pairs, and `manifest.json` (`--format chatml|alpaca|dpo|cpt`, optional local teacher LLM + `verify_claim` quality gate, local `bge-small` cosine deduplication, `--since-last-run` ledger watermark, and anti-forgetting `--replay-file` mix-in).
- **Logprobs Claim Verifier (`verify_claim`)**: Optional 1-token `YES`/`NO` `logprobs` certainty check against local OpenAI-compatible inference servers (with deterministic cross-encoder fallback) so small models avoid stated-confidence overconfidence.
- **Dual-Era MCP Server**: Simultaneous `stdio` + Axum Streamable HTTP (`/mcp`) supporting MCP `2026-07-28`, `2025-11-25`, and earlier specs.

---

## Workspace Crates

- [`crates/brainrust-core`](crates/brainrust-core) — Encrypted SQLite VFS, key manager, sanitation gate, Candle embedder/reranker, `logprobs` verifier, vault engine, ledger undo.
- [`crates/brainrust-ingest`](crates/brainrust-ingest) — Incremental `SHA-256`/`mtime` file & document (`PDF`, `DOCX`, `CSV`, Markdown, code) ingestion.
- [`crates/brainrust-mcp`](crates/brainrust-mcp) — Dual-era MCP server (`stdio` + Axum HTTP) + embedded localhost Web GUI (`ui.html`).
- [`crates/brainrust-cli`](crates/brainrust-cli) — `brainrust` binary (`setup`, `service`, `init`, `serve`, `ingest`, `search`, `stage`, `status`, `history`, `undo`, `snapshots`, `verify`, `ui`, `unlock`, `set-breakglass-passphrase`, `export`, `distill`, `import-mempalace`, `setup-hermes`, `install-clients`, `hook-stage`, `recover`).

---

## Building from Source & Testing

Requires **Rust / Cargo 1.89+**.

```bash
cargo test --workspace
cargo build --release --bin brainrust
```

### Troubleshooting: "Cargo needs to be updated" / `Cargo.lock version 4` / `edition2024`
`cargo update` only updates crate dependencies in `Cargo.lock` — it **does not** upgrade the `cargo` binary itself.

1. Update Rust/Cargo via `rustup`:
   ```bash
   rustup update stable
   rustup default stable
   cargo --version
   ```
2. **Linux / Ubuntu / Debian / Mint note:** If `cargo --version` still prints an old distro version (e.g. `1.75` from `apt`), remove the OS package or ensure `rustup` comes first on `PATH`:
   ```bash
   sudo apt remove -y cargo rustc
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
   source "$HOME/.cargo/env"
   ```
   Or skip compiling completely and use the prebuilt binary via `./scripts/setup.sh`!

## License

Dual-crate repository licensed under the **PolyForm Small Business License 1.0.0** — see [LICENSE](LICENSE).
