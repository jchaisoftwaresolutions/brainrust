# BrainRust User Guide

BrainRust gives your local and cloud AI assistants **persistent, AES-256-GCM encrypted memory** with deterministic secret protection, lossless correction undo, and zero cloud dependencies for embeddings or reranking.

---

## 1. Turnkey One-Command Install & Background Service

### Windows (PowerShell)
```powershell
.\scripts\setup.ps1
```

### Linux / macOS (Bash)
```bash
./scripts/setup.sh
```

Or run directly if `brainrust` is already on your `PATH`:

```bash
brainrust setup --lan --service --install-clients
```

What `brainrust setup` does automatically:
1. Generates your master encryption key (stored in the OS Keychain, or restricted keyfile with `--headless`) and prints your **24-word BIP-39 recovery mnemonic** once.
2. Downloads the pure-Rust local embedding & cross-encoder reranking models (`BAAI/bge-small-en-v1.5` and `cross-encoder/ms-marco-MiniLM-L-6-v2`).
3. Initializes **three ready-to-use encrypted vaults**: `personal`, `shared`, and `breakglass`.
4. With `--lan`, sets `http_host = "0.0.0.0"` so Docker containers (like Open WebUI) and LAN tools can reach `/mcp` (defaulting to frictionless open access, while interactively asking if you want an optional **IP/CIDR whitelist**, **MCP Bearer token**, or **Break-Glass human passphrase**).
5. With `--service`, registers and starts BrainRust as a native background OS service:
   - **Windows**: Hidden background launcher in Startup (`BrainRustServer.vbs`)
   - **Linux**: User systemd unit (`~/.config/systemd/user/brainrust.service`)
   - **macOS**: User LaunchAgent (`~/Library/LaunchAgents/io.brainrust.server.plist`)

Manage the background service anytime:
```bash
brainrust service status
brainrust service stop
brainrust service start
brainrust service uninstall
```

---

## 2. Personal vs. Shared vs. Break-Glass Vaults

BrainRust ships with three default vaults so you don't have to organize anything up front:

| Vault | Purpose | Egress Lock | Automatic Search | Secret Storage (`passwords` / `API keys`) |
|---|---|---|---|---|
| **`personal`** *(active default)* | Private notes, personal workflows, dev preferences | `open` (toggleable) | Included by default | **Blocked** (guides agent to `breakglass`) |
| **`shared`** | Team docs, shared infra IPs, project architecture | `open` (toggleable) | **Automatically searched** alongside your active vault | **Blocked** |
| **`breakglass`** | Passwords, API tokens, legal/medical/financial records | **`local_only` ON** | Never searched unless explicitly queried via `search_breakglass` **and** unlocked by a human | **Allowed (encrypted)** & gated behind Break-Glass lease |

![BrainRust Local Web GUI — Vaults Overview](images/brainrust-web-gui-vaults.png)

### Telling Your AI Where to Save Notes
Just talk naturally in Open WebUI, Claude, or Cursor:
- **Personal note** *(goes to active default `personal`)*:
  > *"Remember that I prefer Rust 2024 idioms and `tokio` over `async-std`."*
- **Shared / team note** *(goes to `shared`, found by everyone)*:
  > *"Save this to my shared vault: our staging database moved to `pg-stage:5433`."*
- **Searching**: You don't need to specify a vault! When you ask *"What port is staging Postgres on?"*, `search_memory` automatically searches **both** your active vault (`personal`) and `shared`.

---

## 3. Saving Sensitive Notes & Emergency Credentials (Without Touching Chat History)

BrainRust is an **AI memory engine, not a replacement for dedicated password managers** like Bitwarden or 1Password. Standard memory vaults (`personal` and `shared`) intentionally reject raw passwords, private keys, AWS/OpenAI/GitHub tokens, and SSNs — and typing credentials into Open WebUI or another chat app still leaves them inside that chat client's own conversation history.

When you genuinely need an AI assistant to have access to an emergency homelab/API credential or sensitive record on occasion:

### Storing Directly via the Local Web GUI *(Recommended)*
1. Open **`http://127.0.0.1:8765/?tab=breakglass`** in your browser.
2. Fill in **System / Label**, **Project Tag**, and **Sensitive Note / Secret Value**, then click **Encrypt & Lock in Break-Glass**.
3. The secret is encrypted straight from `localhost` into `breakglass.brvault` — Open WebUI, chat logs, and external models never see or record it during entry.

![BrainRust Break-Glass Direct Encrypted Entry](images/brainrust-web-gui-breakglass.png)

- `breakglass` sets `local_inference_only = true` (`Local AI Only`) by default so cloud models are blocked unless you explicitly approve a Cloud Override.
- Normal `search_memory` queries will **never** read or leak records from `breakglass`.

### Retrieving & Unlocking a Break-Glass Record
1. Ask your assistant:
   > *"Look up the IPMI password for proxmox-node-01 in my breakglass vault."*
2. The assistant calls `search_breakglass`. When locked, BrainRust returns **zero plaintext and zero match count** and prints your localhost approval link:
   `http://127.0.0.1:8765/unlock/bgreq:...`
3. Open that link in your browser (or run `brainrust unlock bgreq:... --single-use`):

![BrainRust Break-Glass Human Approval Banner](images/brainrust-breakglass-unlock.png)

4. Choose **Approve Single-Use (5m)** *(recommended for passwords — automatically re-locks immediately after 1 read!)* or **Approve 5-Min Lease**.
5. Ask the assistant *"Retry that lookup"* — it reads the encrypted record once, answers you, and the lease immediately locks again.
6. **Emergency Kill Switch**: Type `/brainrust lock_now` in chat or click **Lock All Break-Glass Now** in the Web GUI to revoke every active lease immediately.

### Shared-Machine Hardening: Break-Glass Human Passphrase *(Recommended When Bots Share One Host)*
If autonomous agents or multiple bots run on the same OS user account with local shell access, protect `breakglass` with an **Argon2id human passphrase**:

```bash
brainrust set-breakglass-passphrase
```

- `brainrust unlock` will now require a **real interactive controlling terminal (TTY)** with echo disabled — piped stdin and non-interactive agent shell calls are rejected automatically, and the passphrase is never passed on the command line where `ps` could expose it.
- Web GUI approvals (`POST /api/v1/breakglass/approve`) also require entering the passphrase.
- You can set, update, or remove the passphrase anytime in **Settings & Quick Setup** (`/?tab=settings`) or via `brainrust set-breakglass-passphrase --clear`.

---

## 4. Asking Your Assistant What BrainRust Can Do, Changing Settings & Undoing Mistakes

Whenever BrainRust reads or saves a memory in chat, the assistant includes a small hint (`[tip: ask me for more info about BrainRust]`). Just ask **"What is BrainRust and what can I do with it?"** in plain English and the model calls `/brainrust help` (`brainrust_control(action="help")`) to inspect your live vaults and give an accurate guide right inside chat.

You can also change settings anytime in **Open WebUI chat** or the **Local Web GUI** (`http://127.0.0.1:8765/?tab=settings`):

### Option A — Web GUI (**Settings & Quick Setup** tab)
Open the Local Web GUI URL printed during `brainrust setup` (also shown when you type `/brainrust status` in chat):

![BrainRust Web GUI — Settings and Quick Setup](images/brainrust-web-gui-settings.png)

From **Settings & Quick Setup** you can:
- Switch the default active vault (`personal` vs `shared` vs custom).
- Toggle **Allow encrypted passwords & API tokens inside `breakglass`**.
- Switch Bind Host between `127.0.0.1` (localhost-only) and `0.0.0.0` (LAN / Open WebUI Docker).
- Configure opt-in **IP / CIDR Allowlist** (e.g. `192.168.1.0/24, 172.16.0.0/12`; `127.0.0.1` is always allowed) and/or generate an **MCP Bearer Token** — applied live without restarting.
- Set or update your **Break-Glass Human Passphrase** (Argon2id).
- Trigger a **Plain-Text & Git Drift-Audit Export** (`.md` or `.jsonl`).
- Configure or toggle the optional **Logprob Fact Verifier** (`verify_claim` endpoint, model, and API key — never exposed back to the browser).
- Copy your ready-to-paste Open WebUI MCP URL (`http://.../mcp`).

### Option B — Inside Chat (Open WebUI / Claude / Cursor)
Ask your assistant in plain English, or invoke `/brainrust` (`brainrust_control`):
- `/brainrust help` — Ask your AI in chat for a live plain-English BrainRust walkthrough
- `/brainrust status` — Show vaults, active settings, and your Local Web GUI link
- `/brainrust vault shared` — Switch your default write vault to `shared` (or `personal`)
- `/brainrust secrets off` / `/brainrust secrets on` — Disable or re-enable password storage in `breakglass`
- `/brainrust egress local` / `/brainrust egress open` — Toggle Model Egress Lock on the active vault
- `/brainrust history` — List recent memory writes, corrections, and deletions (`tx:...`)
- `/brainrust undo` *(or `/brainrust undo tx:...`)* — **Lossless Undo!** If you corrected the model and later realized you were wrong (or accidentally deleted a memory), BrainRust reverts the override and restores every tombstoned chunk identically.

---

## 5. Ingesting Manuals & Codebases (Read-Only Reference Vaults)

Index an entire repository, SOP folder, PDF manual, or DOCX corpus into an encrypted read-only `.brvault`:

```bash
brainrust ingest ./docs --vault team_manuals --local-only
```

- Only modified/new files are re-chunked (tracked by `mtime` + `SHA-256`), and deleted files are cleanly tombstoned.
- Search any reference vault anytime with `search_archive` or `brainrust search "..." --archive`.

---

## 6. Visual Memory Map & Bulk Section Cleanup

Open **`http://127.0.0.1:8765/?tab=map`** (**Memory Map & Cleanup** tab) to inspect your encrypted memory visually and clean up stale sections without hunting chunk-by-chunk:

| Clustered Node Graph | Proportional Treemap |
|---|---|
| ![Memory Map — Clustered Node Graph](images/brainrust-web-gui-map-graph.png) | ![Memory Map — Proportional Treemap](images/brainrust-web-gui-map-treemap.png) |

- Toggle live between **Clustered Node Graph** (`Vault → Project clusters → Source/Agent nodes`) and **Proportional Treemap** (rectangles sized by character/KB footprint).
- Click any **Project** or **Source / Agent** subgroup to open the **Section Inspector**:
  - **Forget Section** — Tombstones all active chunks in that project/source as **one reversible transaction** (`tx:...`) that you can restore in one click in *History & Undo*.
  - **Move Hot → Cold Archive** — Demotes active working-set notes in that section to Cold Archive as **one reversible transaction**.
  - **Purge Tombstones** — Optional permanent hard-delete (`chunks`, `chunks_fts`, `chunks_vec`, `tombstones` + SQLite `VACUUM`) when you want to permanently reclaim disk space.

---

## 7. Plain-Text & Git Drift-Audit Exports (`brainrust export`)

Encrypted `.brvault` databases protect data at rest, while teams often want readable weekly drift audits or Git-tracked plain-text backups. Export deterministic plain-text snapshots anytime from the CLI or Web GUI (**Settings & Quick Setup**):

```bash
# Export all non-Break-Glass vaults as Git-diff-friendly Markdown files
brainrust export ./memory-audit

# Or export structured JSONL records for a single vault
brainrust export ./memory-audit --vault shared --format jsonl
```

Each exported vault folder (`./memory-audit/<vault>/`) contains deterministically sorted files with **no volatile export-timestamp headers**, so unchanged memories produce a completely clean `git diff`:
- `active_hot.md` — Active hot working-set chunks grouped by project
- `cold_archive.md` — Permanent cold archive & ingested reference chunks
- `overrides.md` — Active and historical human corrections
- `tombstones.md` — Retired/forgotten chunks with retirement timestamps, reasons, and superseding IDs
- `mutation_ledger.md` — Chronological reversible transaction log (`tx:...`)

*(Locked `breakglass` vaults are automatically skipped unless `--include-breakglass` is passed with interactive human passphrase/TTY confirmation.)*

---

## 8. Encrypted Point-in-Time Snapshots & Time-Travel Rollbacks (`12h` / `7d` / `2w` / `1mo`)

In addition to per-edit transaction undo (`/brainrust undo`), BrainRust automatically maintains **AES-256-GCM encrypted point-in-time vault snapshots** (`<data_dir>/snapshots/<vault>/`) on a tiered retention schedule whenever a vault changes:

| Retention Bucket | What Is Kept | Rollback Shortcut |
|---|---|---|
| **Last 12 Hours** | Up to 1 hourly snapshot per hour for the last 12 hours | `12h` |
| **7 Days (1 Week)** | 1 daily snapshot per day across the last 7 days | `7d` (or `1w`) |
| **2 Weeks** | Closest anchor snapshot in the 7–14 day window | `2w` |
| **1 Month** | Closest anchor snapshot in the 14–45 day window | `1mo` (or `30d`) |
| **Manual / Safety** | Pinned snapshots + up to 24 manual & `pre_rollback` snapshots | `snap:...` |

![BrainRust Encrypted Snapshots and Time-Travel Rollback](images/brainrust-web-gui-snapshots.png)

- **Zero Disk Waste on Idle Vaults**: The hourly background sweep compares the vault's SHA-256 hash against the latest snapshot and skips unchanged vaults.
- **Reversible Rollbacks**: Before restoring any snapshot, BrainRust verifies the snapshot's SHA-256 and decryption key, then automatically takes a **`pre_rollback`** safety snapshot of your current state so you can roll forward again in one click.
- **Live Hot-Reload**: Clicking **Rollback** in the Web GUI (`http://127.0.0.1:8765/?tab=history`) swaps the encrypted `.brvault` and re-opens it live with zero server restart.
- **CLI Commands**:
  ```bash
  brainrust snapshots list --vault personal
  brainrust snapshots create --vault personal --note "before refactor" --pin
  brainrust snapshots rollback 7d --vault personal
  brainrust snapshots rollback snap:20261208T120000Z-a1b2c3 --vault personal
  ```

---

## 9. Enterprise Multi-User LDAP (Open WebUI), Team Silos & Admin Approval

BrainRust stays zero-friction for solo/homelab installs by default (`trust_openwebui_headers = false`), and scales cleanly to LDAP-authenticated Open WebUI deployments:

1. **Enable LDAP Identity Forwarding**:
   - On Open WebUI, set `ENABLE_FORWARD_USER_INFO_HEADERS=true`.
   - In BrainRust **Settings & Quick Setup** (`/?tab=settings`), restrict `/mcp` to your Open WebUI host via **Allowed IPs** and/or **MCP Bearer Auth**, then enable **Enterprise LDAP Mode** (`trust_openwebui_headers = true`).
   - Each signed-in LDAP user's `personal` calls automatically route to their own isolated `user_<slug>.brvault` — no other user can read or write it.
2. **Department / Team Silos via Open WebUI Groups**:
   - Add a scoped MCP tool server in Open WebUI pointing to `http://<HOST_IP>:8765/mcp?team=engineering` and restrict its **Access** to the Open WebUI **Engineering** group.
   - Members automatically search & write to `team_engineering.brvault`, while non-members cannot see or query it.
3. **Per-Vault Write & Read Governance**:
   - In **Vaults & AI Access**, every vault defaults to `write_policy = open` and `read_policy = open` (with `breakglass` defaulting to `approval_required`).
   - Switch `shared` (or any team vault) to **`propose`** so non-admin additions/corrections queue as encrypted **`prop:...`** proposals for Admins to approve or reject in the Web GUI or in chat (`/brainrust proposals`, `/brainrust approve prop:...`).

---

## 10. Turnkey LoRA / Fine-Tuning Dataset Distillation (`brainrust distill`)

Once a vault has accumulated verified memories and human corrections, you can convert it directly into fine-tuning datasets for **Unsloth, TRL (`SFTTrainer` / `DPOTrainer`), or Axolotl** from either the CLI or the Web GUI (**Settings & Quick Setup → Distill LoRA / Fine-Tuning Training Dataset**):

```bash
# Teacher-LLM distilled ChatML dataset (incremental since last monthly run)
brainrust distill \
  --vault shared \
  --since-last-run \
  --teacher-url http://127.0.0.1:8080/v1 \
  --teacher-model qwen3 \
  --format chatml \
  --eval-split 0.15 \
  --replay-file ./baseline_replay.jsonl \
  --out ./distill-2026-12/

# Zero-LLM offline export (ChatML, Alpaca, DPO from human overrides, or CPT raw text)
brainrust distill --vault shared --format dpo --force --out ./dpo-pairs/
```

Built-in safety & quality guarantees:
- **Hard Break-Glass Exclusion**: `breakglass` vaults are unconditionally rejected, tombstoned chunks are skipped, and every output passes BrainRust's secret sanitation gate so credentials are never baked into model weights.
- **Verification Quality Gate**: Teacher-generated answers are checked against their source chunks via `verify_claim` (1-token `logprobs` or Candle cross-encoder) to automatically drop hallucinated pairs.
- **Local Cosine Deduplication & Leak-Free Eval Split**: Uses BrainRust's built-in `BAAI/bge-small-en-v1.5` embedder to drop near-duplicates and splits `train.jsonl` vs `eval.jsonl` strictly by **source chunk ID** so paraphrases of the same memory never leak across train and eval.
- **Automatic DPO Pairs & Watermarks**: Active `human_overrides` (`corrected_fact` vs `wrong_claim`) are emitted automatically into `dpo.jsonl`, and `manifest.json` records the `tx:...` ledger watermark for `--since-last-run`.
