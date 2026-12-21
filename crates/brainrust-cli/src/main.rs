mod hermes;
mod installer;
mod service;
mod tty;

use anyhow::{bail, Result};
use brainrust_core::{
    create_vault_snapshot, delete_vault_snapshot, download_default_models,
    evaluate_with_reranker_fallback, generate_new_master_key, hash_breakglass_passphrase,
    list_vault_snapshots, load_master_key, prune_retry_loops, recover_from_mnemonic,
    rollback_vault_file, sanitize_vault_name, store_master_key, validate_ip_allowlist_entry,
    verify_breakglass_passphrase, BrainRustConfig, CallerContext, ChunkContext, DistillFormat,
    DistillOptions, EmbedderConfig, ExportFormat, InferenceLocality, LogprobVerifier,
    MemoryModels, SnapshotRetentionPolicy, StagingTurn, Temperature, TrustTier, Vault,
    VaultInitMeta, VaultKind, VerifierConfig,
};
use brainrust_ingest::{
    discover_mempalace_path, import_mempalace, ingest_path, IngestOptions, MemPalaceImportOptions,
};
use brainrust_mcp::{run_http, run_stdio, McpState};
use chrono::Utc;
use clap::{Parser, Subcommand};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(
    name = "brainrust",
    version,
    about = "BrainRust — Local-first encrypted AI memory engine & dual-era MCP server"
)]
struct Cli {
    /// Override the BrainRust data directory (defaults to $BRAINRUST_HOME or ~/.brainrust)
    #[arg(long, global = true, env = "BRAINRUST_HOME")]
    data_dir: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum ServiceCmd {
    /// Install & start BrainRust HTTP/MCP server as a background OS service (Windows Startup, Linux systemd --user, macOS LaunchAgent)
    Install {
        /// Bind HTTP/MCP to 0.0.0.0 so LAN / Docker containers (e.g. Open WebUI) can reach it
        #[arg(long)]
        lan: bool,
        /// Custom HTTP port override
        #[arg(long)]
        port: Option<u16>,
    },
    /// Stop and remove the BrainRust background service registration
    Uninstall,
    /// Start the BrainRust background service
    Start,
    /// Stop the running BrainRust background service
    Stop,
    /// Check whether BrainRust background HTTP service is running and registered
    Status,
}

#[derive(Subcommand)]
enum SnapshotCmd {
    /// List encrypted point-in-time snapshots and recommended 12h / 7d / 2w / 1mo rollback horizons
    List {
        /// Vault name (defaults to active vault)
        #[arg(long)]
        vault: Option<String>,
    },
    /// Create an immediate encrypted snapshot of a vault
    Create {
        /// Vault name (defaults to active vault)
        #[arg(long)]
        vault: Option<String>,
        /// Optional note/reason label (default: manual)
        #[arg(long, default_value = "manual")]
        note: String,
        /// Pin this snapshot so automatic retention pruning never deletes it
        #[arg(long)]
        pin: bool,
    },
    /// Roll back a vault to a snapshot ID (snap:...) or horizon shortcut (12h, 7d, 2w, 1mo)
    Rollback {
        /// Target snapshot ID (snap:...) or horizon shortcut: 12h | 7d | 2w | 1mo | latest
        target: String,
        /// Vault name (defaults to active vault)
        #[arg(long)]
        vault: Option<String>,
    },
    /// Delete a specific encrypted snapshot
    Delete {
        /// Snapshot ID (snap:...)
        snap_id: String,
        /// Vault name (defaults to active vault)
        #[arg(long)]
        vault: Option<String>,
    },
    /// Run a tiered auto-snapshot sweep across all vaults (skips unchanged vaults via SHA-256)
    Sweep,
}

#[derive(Subcommand)]
enum Commands {
    /// Turnkey idempotent one-command setup (init + 3 standard vaults + optional LAN/service/client setup)
    Setup {
        /// Bind HTTP/MCP server to 0.0.0.0 for Open WebUI in Docker or LAN clients
        #[arg(long)]
        lan: bool,
        /// Install and start BrainRust as a background OS service on login
        #[arg(long)]
        service: bool,
        /// Store master key in restricted local keyfile instead of OS keychain
        #[arg(long)]
        headless: bool,
        /// Skip downloading local Hugging Face embedding/reranker models
        #[arg(long)]
        skip_models: bool,
        /// Auto-register BrainRust stdio MCP into detected Claude Desktop, Claude Code, and Cursor
        #[arg(long)]
        install_clients: bool,
        /// Custom HTTP port (default: 8765)
        #[arg(long)]
        port: Option<u16>,
        /// Optional comma-separated IP/CIDR whitelist for HTTP/MCP access (loopback 127.0.0.1 is always permitted)
        #[arg(long)]
        allow_ips: Option<String>,
        /// Generate and require an MCP Bearer token for HTTP/MCP requests
        #[arg(long)]
        require_auth: bool,
        /// Do not prompt interactively for optional network whitelist or Break-Glass passphrase
        #[arg(long)]
        non_interactive: bool,
    },
    /// Manage BrainRust background OS service (install, uninstall, start, stop, status)
    Service {
        #[command(subcommand)]
        action: ServiceCmd,
    },
    /// Initialize encrypted BrainRust data directory, master key, recovery kit, and personal vault
    Init {
        /// Store master key in restricted local keyfile instead of OS keychain (for headless Linux servers)
        #[arg(long)]
        headless: bool,
        /// Skip downloading local Hugging Face safetensors models (uses deterministic hash fallback until downloaded)
        #[arg(long)]
        skip_models: bool,
        /// External OpenAI-compatible embeddings endpoint (e.g. http://127.0.0.1:8080/v1/embeddings)
        #[arg(long)]
        embed_url: Option<String>,
        /// Model name when using --embed-url
        #[arg(long, default_value = "text-embedding")]
        embed_model: String,
        /// Vector dimensions (defaults to 384)
        #[arg(long, default_value_t = 384)]
        vector_dims: usize,
        /// Optional local OpenAI-compatible chat completions URL for 1-token logprobs certainty checks
        #[arg(long)]
        verifier_url: Option<String>,
        /// Model name when using --verifier-url
        #[arg(long, default_value = "qwen3.8")]
        verifier_model: String,
        /// Optional API key for --verifier-url (can also be supplied via BRAINRUST_VERIFIER_API_KEY)
        #[arg(long)]
        verifier_api_key: Option<String>,
        /// Automatically register BrainRust into detected local MCP clients (Claude Desktop, Claude Code, Cursor)
        #[arg(long)]
        install_clients: bool,
        /// Overwrite existing config/key initialization
        #[arg(long)]
        force: bool,
    },
    /// Run the BrainRust MCP server over stdio, Streamable HTTP, or both
    Serve {
        /// Serve MCP over newline-delimited JSON-RPC stdio (for Claude Desktop, Claude Code, Cursor)
        #[arg(long)]
        stdio: bool,
        /// Serve MCP over dual-era Streamable HTTP (/mcp) (for Open WebUI, Hermes, LAN clients)
        #[arg(long)]
        http: bool,
        /// Disable the embedded 127.0.0.1 Web GUI sidecar when running --stdio only
        #[arg(long)]
        no_gui: bool,
        /// Bind host for Streamable HTTP
        #[arg(long)]
        host: Option<String>,
        /// Bind port for Streamable HTTP
        #[arg(long)]
        port: Option<u16>,
    },
    /// Incrementally ingest a directory or file into a read-only reference .brvault
    Ingest {
        /// Path to directory or file to index
        path: PathBuf,
        /// Target vault name (defaults to directory/file stem)
        #[arg(long)]
        vault: Option<String>,
        /// Project scope tag stored on chunks (defaults to vault name)
        #[arg(long)]
        project: Option<String>,
        /// Enforce Model Egress Lock (local_inference_only = true) on this ingested vault
        #[arg(long)]
        local_only: bool,
    },
    /// Search encrypted memory or cold archive from the CLI
    Search {
        /// Search query
        query: String,
        /// Vault name (defaults to active vault, or 'all')
        #[arg(long)]
        vault: Option<String>,
        /// Include permanent Cold Archive & reference chunks
        #[arg(long)]
        archive: bool,
        /// Filter by project scope
        #[arg(long)]
        project: Option<String>,
        /// Maximum chunks to return
        #[arg(long, default_value_t = 8)]
        top_k: usize,
    },
    /// Stage and encrypt a verbatim note directly from the CLI
    Stage {
        /// Text content to sanitize, chunk, and persist
        text: String,
        /// Target vault name (defaults to active vault)
        #[arg(long)]
        vault: Option<String>,
        /// Project scope
        #[arg(long, default_value = "default")]
        project: String,
        /// Trust tier: user_stated | tool_verified | agent_inferred
        #[arg(long, default_value = "user_stated")]
        tier: String,
        /// Store directly in Cold Archive instead of Hot Memory
        #[arg(long)]
        cold: bool,
    },
    /// Show BrainRust configuration, embedder, and encrypted vault statistics
    Status,
    /// Show recent reversible vault transactions from the mutation ledger
    History {
        /// Vault name (defaults to active vault)
        #[arg(long)]
        vault: Option<String>,
        /// Maximum entries to display
        #[arg(long, default_value_t = 15)]
        limit: usize,
    },
    /// Undo a mistaken correction, forget, archive, pin, stage, or ingest transaction
    Undo {
        /// Transaction ID (tx:...), override ID (ovr:...), or 'last'
        #[arg(default_value = "last")]
        target: String,
        /// Vault name (defaults to active vault)
        #[arg(long)]
        vault: Option<String>,
    },
    /// Manage AES-256-GCM encrypted point-in-time snapshots & rollbacks (12h / 7d / 2w / 1mo)
    Snapshots {
        #[command(subcommand)]
        action: SnapshotCmd,
    },
    /// Check whether a claim is backed by stored vault evidence (uses local logprobs if configured)
    Verify {
        /// Claim or statement to check
        claim: String,
        /// Vault name (defaults to active vault, or 'all')
        #[arg(long)]
        vault: Option<String>,
        /// Optional project scope filter
        #[arg(long)]
        project: Option<String>,
    },
    /// Start the local 127.0.0.1 Web GUI and print the authenticated browser URL
    Ui {
        /// Bind host for Web GUI / HTTP MCP
        #[arg(long)]
        host: Option<String>,
        /// Bind port for Web GUI / HTTP MCP
        #[arg(long)]
        port: Option<u16>,
    },
    /// Approve a Break-Glass unlock request (or revoke all active leases with --lock-now)
    Unlock {
        /// Pending request ID (bgreq:...) or omit to mint a direct temporary lease
        req_id: Option<String>,
        /// Break-Glass vault name
        #[arg(long, default_value = "breakglass")]
        vault: String,
        /// Lease duration in minutes
        #[arg(long, default_value_t = 5)]
        minutes: i64,
        /// Allow only a single read before re-locking automatically
        #[arg(long)]
        single_use: bool,
        /// Allow cloud inference models during this lease
        #[arg(long)]
        allow_cloud: bool,
        /// Revoke all active Break-Glass leases immediately
        #[arg(long)]
        lock_now: bool,
    },
    /// Configure or remove the Argon2id human passphrase protecting `brainrust unlock` and Web GUI Break-Glass approvals
    SetBreakglassPassphrase {
        /// Remove the configured Break-Glass passphrase (requires entering the current passphrase on TTY)
        #[arg(long)]
        clear: bool,
    },
    /// Export decrypted memories, overrides, tombstones, and ledger as plain-text Markdown or JSONL for drift audits & Git backup
    Export {
        /// Destination directory (writes <out_dir>/<vault>/{active_hot,cold_archive,overrides,tombstones,mutation_ledger})
        #[arg(default_value = "brainrust-export")]
        out_dir: PathBuf,
        /// Vault name to export, or 'all' (skips breakglass by default)
        #[arg(long, default_value = "all")]
        vault: String,
        /// Output format: markdown | jsonl
        #[arg(long, default_value = "markdown")]
        format: String,
        /// Explicitly include breakglass vault (requires interactive human passphrase/approval)
        #[arg(long)]
        include_breakglass: bool,
    },
    /// Distill verified non-Break-Glass memories & human overrides into LoRA/SFT/DPO/CPT training JSONL datasets
    Distill {
        /// Output directory for train.jsonl, eval.jsonl, optional dpo.jsonl, and manifest.json
        #[arg(long, default_value = "brainrust-distill")]
        out: PathBuf,
        /// Vault name to distill (defaults to active vault; breakglass is strictly excluded)
        #[arg(long)]
        vault: Option<String>,
        /// Output format: chatml | alpaca | dpo | cpt
        #[arg(long, default_value = "chatml")]
        format: String,
        /// Only distill memories & overrides added since the last distillation watermark
        #[arg(long)]
        since_last_run: bool,
        /// Include Cold Archive / reference chunks in addition to Hot working memory
        #[arg(long)]
        include_cold: bool,
        /// Minimum eligible record threshold before distilling (bypass with --force)
        #[arg(long, default_value_t = 20)]
        min_chunks: usize,
        /// Bypass minimum eligible record threshold
        #[arg(long)]
        force: bool,
        /// Held-out eval split fraction grouped by source chunk ID (0.0..=0.5)
        #[arg(long, default_value_t = 0.15)]
        eval_split: f64,
        /// Cosine similarity threshold for local embedding deduplication (default: 0.92)
        #[arg(long, default_value_t = 0.92)]
        dedup_threshold: f32,
        /// Optional OpenAI-compatible teacher LLM base URL (e.g. http://127.0.0.1:8080/v1)
        #[arg(long)]
        teacher_url: Option<String>,
        /// Teacher model ID (required when --teacher-url is supplied)
        #[arg(long)]
        teacher_model: Option<String>,
        /// Optional API key for --teacher-url (or BRAINRUST_TEACHER_API_KEY env var)
        #[arg(long, env = "BRAINRUST_TEACHER_API_KEY")]
        teacher_api_key: Option<String>,
        /// Disable verify_claim quality filtering on teacher-generated pairs
        #[arg(long)]
        no_verify: bool,
        /// Optional baseline JSONL file to blend into train.jsonl to prevent catastrophic forgetting
        #[arg(long)]
        replay_file: Option<PathBuf>,
        /// Replay mix-in fraction of train.jsonl (default: 0.15)
        #[arg(long, default_value_t = 0.15)]
        replay_ratio: f64,
    },
    /// Auto-register BrainRust stdio MCP into detected local AI clients (Claude Desktop, Claude Code, Cursor)
    InstallClients {
        /// Preview changes without modifying client configuration files
        #[arg(long)]
        dry_run: bool,
    },
    /// Import drawers, Knowledge Graph triples, diary, or exports from an existing MemPalace install
    ImportMempalace {
        /// Explicit MemPalace directory (`~/.mempalace/palace` or `mempalace export` dir) or `.sqlite3` file
        path: Option<PathBuf>,
        /// Target BrainRust vault (defaults to 'personal')
        #[arg(long, default_value = "personal")]
        vault: String,
        /// Optional Hermes home directory (defaults to $HERMES_HOME or ~/.hermes)
        #[arg(long)]
        hermes_home: Option<PathBuf>,
        /// Preview counts and secret redactions without writing to the vault
        #[arg(long)]
        dry_run: bool,
        /// Store imported drawers as permanent Cold Archive chunks instead of Hot memory
        #[arg(long)]
        cold: bool,
    },
    /// Configure Hermes Agent to use BrainRust (and optionally migrate an existing MemPalace store)
    SetupHermes {
        /// Optional Hermes home directory (defaults to $HERMES_HOME or ~/.hermes)
        #[arg(long)]
        hermes_home: Option<PathBuf>,
        /// Explicit MemPalace directory/file to import before switching Hermes provider
        #[arg(long)]
        palace: Option<PathBuf>,
        /// Target BrainRust vault for imported MemPalace notes and Hermes writes
        #[arg(long, default_value = "personal")]
        vault: String,
        /// Skip MemPalace import and only install the Hermes integration
        #[arg(long)]
        skip_import: bool,
        /// Use `mcp_servers.brainrust` in config.yaml instead of installing the MemoryProvider plugin
        #[arg(long)]
        mcp_only: bool,
        /// Custom BrainRust Streamable HTTP MCP URL (e.g. http://192.168.1.50:8765/mcp for remote Hermes hosts)
        #[arg(long)]
        url: Option<String>,
    },
    /// Stage a client lifecycle hook transcript (PreCompact / SessionEnd) with retry-loop pruning
    HookStage {
        /// Optional transcript file path (reads stdin if omitted)
        #[arg(long)]
        file: Option<PathBuf>,
        /// Target vault name (defaults to active vault)
        #[arg(long)]
        vault: Option<String>,
        /// Project scope
        #[arg(long, default_value = "default")]
        project: String,
        /// Agent identifier for provenance
        #[arg(long, default_value = "lifecycle-hook")]
        agent: String,
    },
    /// Recover the vault master key from your 24-word BIP-39 recovery mnemonic
    Recover {
        /// 24-word BIP-39 recovery phrase (if omitted, reads interactively from stdin)
        #[arg(long)]
        words: Option<String>,
        /// Store recovered key in headless keyfile instead of OS keychain
        #[arg(long)]
        headless: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    // Always direct logs to stderr so --stdio stdout stays strictly JSON-RPC clean
    let env_filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
    tracing_subscriber::fmt()
        .with_env_filter(env_filter)
        .with_writer(io::stderr)
        .init();

    let cli = Cli::parse();
    let data_dir = BrainRustConfig::resolve_data_dir(cli.data_dir.as_deref())?;

    match cli.command {
        Commands::Setup {
            lan,
            service,
            headless,
            skip_models,
            install_clients,
            port,
            allow_ips,
            require_auth,
            non_interactive,
        } => {
            cmd_setup(
                &data_dir,
                lan,
                service,
                headless,
                skip_models,
                install_clients,
                port,
                allow_ips,
                require_auth,
                non_interactive,
            )
            .await
        }
        Commands::Service { action } => {
            let act = match action {
                ServiceCmd::Install { lan, port } => service::ServiceAction::Install { lan, port },
                ServiceCmd::Uninstall => service::ServiceAction::Uninstall,
                ServiceCmd::Start => service::ServiceAction::Start,
                ServiceCmd::Stop => service::ServiceAction::Stop,
                ServiceCmd::Status => service::ServiceAction::Status,
            };
            service::handle_service_command(&data_dir, act)
        }
        Commands::Init {
            headless,
            skip_models,
            embed_url,
            embed_model,
            vector_dims,
            verifier_url,
            verifier_model,
            verifier_api_key,
            install_clients,
            force,
        } => {
            cmd_init(
                &data_dir,
                headless,
                skip_models,
                embed_url,
                embed_model,
                vector_dims,
                verifier_url,
                verifier_model,
                verifier_api_key,
                install_clients,
                force,
            )
            .await
        }
        Commands::Serve {
            stdio,
            http,
            no_gui,
            host,
            port,
        } => cmd_serve(&data_dir, stdio, http, no_gui, host, port).await,
        Commands::Ingest {
            path,
            vault,
            project,
            local_only,
        } => cmd_ingest(&data_dir, &path, vault, project, local_only).await,
        Commands::Search {
            query,
            vault,
            archive,
            project,
            top_k,
        } => cmd_search(&data_dir, &query, vault, archive, project, top_k).await,
        Commands::Stage {
            text,
            vault,
            project,
            tier,
            cold,
        } => cmd_stage(&data_dir, &text, vault, &project, &tier, cold).await,
        Commands::Status => cmd_status(&data_dir),
        Commands::History { vault, limit } => cmd_history(&data_dir, vault, limit),
        Commands::Undo { target, vault } => cmd_undo(&data_dir, &target, vault),
        Commands::Snapshots { action } => cmd_snapshots(&data_dir, action),
        Commands::Verify {
            claim,
            vault,
            project,
        } => cmd_verify(&data_dir, &claim, vault, project).await,
        Commands::Ui { host, port } => cmd_ui(&data_dir, host, port).await,
        Commands::Unlock {
            req_id,
            vault,
            minutes,
            single_use,
            allow_cloud,
            lock_now,
        } => cmd_unlock(&data_dir, req_id, &vault, minutes, single_use, allow_cloud, lock_now),
        Commands::SetBreakglassPassphrase { clear } => {
            cmd_set_breakglass_passphrase(&data_dir, clear)
        }
        Commands::Export {
            out_dir,
            vault,
            format,
            include_breakglass,
        } => cmd_export(&data_dir, &out_dir, &vault, &format, include_breakglass),
        Commands::Distill {
            out,
            vault,
            format,
            since_last_run,
            include_cold,
            min_chunks,
            force,
            eval_split,
            dedup_threshold,
            teacher_url,
            teacher_model,
            teacher_api_key,
            no_verify,
            replay_file,
            replay_ratio,
        } => {
            cmd_distill(
                &data_dir,
                &out,
                vault,
                &format,
                since_last_run,
                include_cold,
                min_chunks,
                force,
                eval_split,
                dedup_threshold,
                teacher_url,
                teacher_model,
                teacher_api_key,
                !no_verify,
                replay_file,
                replay_ratio,
            )
            .await
        }
        Commands::InstallClients { dry_run } => cmd_install_clients(&data_dir, dry_run),
        Commands::ImportMempalace {
            path,
            vault,
            hermes_home,
            dry_run,
            cold,
        } => {
            cmd_import_mempalace(
                &data_dir,
                path.as_deref(),
                &vault,
                hermes_home.as_deref(),
                dry_run,
                cold,
            )
            .await
        }
        Commands::SetupHermes {
            hermes_home,
            palace,
            vault,
            skip_import,
            mcp_only,
            url,
        } => {
            cmd_setup_hermes(
                &data_dir,
                hermes_home.as_deref(),
                palace.as_deref(),
                &vault,
                skip_import,
                mcp_only,
                url.as_deref(),
            )
            .await
        }
        Commands::HookStage {
            file,
            vault,
            project,
            agent,
        } => cmd_hook_stage(&data_dir, file, vault, &project, &agent).await,
        Commands::Recover { words, headless } => cmd_recover(&data_dir, words, headless),
    }
}

fn ensure_standard_vaults_sync(
    data_dir: &Path,
    cfg: &BrainRustConfig,
    master_key: &[u8; 32],
) -> Result<()> {
    for (name, kind, local_only) in [
        ("personal", VaultKind::HotActive, false),
        ("shared", VaultKind::HotActive, false),
        ("breakglass", VaultKind::BreakGlass, true),
    ] {
        let p = BrainRustConfig::vault_path(data_dir, name)?;
        if !p.exists() {
            let meta = VaultInitMeta {
                vault_name: name.to_string(),
                vault_kind: kind,
                local_inference_only: local_only,
                embedding_model_id: cfg.embedder.model_id().to_string(),
                vector_dims: cfg.embedder.vector_dims(),
            };
            let _ = Vault::open_or_create(&p, master_key, &meta)?;
        }
    }
    Ok(())
}

fn parse_csv_allowlist(raw: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for item in raw.split(',') {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            continue;
        }
        out.push(validate_ip_allowlist_entry(trimmed)?);
    }
    Ok(out)
}

fn interactive_prompt_new_passphrase(cfg: &mut BrainRustConfig) -> Result<bool> {
    let p1 = tty::prompt_passphrase_tty("  New Break-Glass human passphrase (min 6 chars): ")?;
    if p1.trim().is_empty() {
        println!("  Skipped Break-Glass passphrase.");
        return Ok(false);
    }
    if p1.chars().count() < 6 {
        bail!("Break-Glass passphrase must be at least 6 characters.");
    }
    let p2 = tty::prompt_passphrase_tty("  Confirm Break-Glass human passphrase: ")?;
    if *p1 != *p2 {
        bail!("Passphrases did not match.");
    }
    cfg.breakglass_passphrase_hash = Some(hash_breakglass_passphrase(&p1)?);
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
async fn cmd_setup(
    data_dir: &Path,
    lan: bool,
    install_svc: bool,
    headless: bool,
    skip_models: bool,
    run_install_clients: bool,
    port_override: Option<u16>,
    allow_ips_arg: Option<String>,
    require_auth: bool,
    non_interactive: bool,
) -> Result<()> {
    let cfg_path = BrainRustConfig::config_path(data_dir);
    let already_init = cfg_path.exists() && load_master_key(data_dir).is_ok();
    if !already_init {
        cmd_init(
            data_dir,
            headless,
            skip_models,
            None,
            "text-embedding".to_string(),
            384,
            None,
            "qwen3.8".to_string(),
            None,
            run_install_clients,
            true,
        )
        .await?;
    }

    let mut cfg = BrainRustConfig::load_or_default(data_dir)?;
    let gui_token = cfg.ensure_gui_token();
    if lan {
        cfg.http_host = "0.0.0.0".to_string();
    }
    if let Some(p) = port_override {
        cfg.http_port = p;
    }

    let mut minted_auth_token: Option<String> = None;
    if let Some(ref csv_ips) = allow_ips_arg {
        cfg.allowed_ips = parse_csv_allowlist(csv_ips)?;
    }
    if require_auth {
        minted_auth_token = Some(cfg.ensure_auth_token());
    }

    if !non_interactive
        && tty::is_interactive_terminal()
        && allow_ips_arg.is_none()
        && !require_auth
        && cfg.allowed_ips.is_empty()
        && cfg.auth_token.is_none()
    {
        println!("\nOptional Network & Shared-Machine Security (press Enter for frictionless default):");
        println!("  [1] Open network access (default — easiest for Open WebUI / Docker / local homelab)");
        println!("  [2] Restrict by IP / CIDR whitelist (loopback 127.0.0.1 is always permitted)");
        println!("  [3] Require MCP Bearer token");
        println!("  [4] Both IP / CIDR whitelist + MCP Bearer token");
        let choice = tty::prompt_line("  Select [1-4, Enter=1]: ")?;
        if choice == "2" || choice == "4" {
            let raw_ips = tty::prompt_line(
                "  Allowed IPs/CIDRs (comma-separated, e.g. 192.168.1.0/24, 172.16.0.0/12): ",
            )?;
            if !raw_ips.is_empty() {
                cfg.allowed_ips = parse_csv_allowlist(&raw_ips)?;
            }
        }
        if choice == "3" || choice == "4" {
            minted_auth_token = Some(cfg.ensure_auth_token());
        }

        if !cfg.has_breakglass_passphrase() {
            let ans = tty::prompt_line(
                "  Set a Break-Glass human passphrase (recommended if bots share this machine)? [y/N]: ",
            )?;
            if ans.eq_ignore_ascii_case("y") || ans.eq_ignore_ascii_case("yes") {
                if interactive_prompt_new_passphrase(&mut cfg)? {
                    println!("  Break-Glass Argon2id passphrase enabled.");
                }
            }
        }
    }

    cfg.save(data_dir)?;

    let (master_key, _) = load_master_key(data_dir)?;
    ensure_standard_vaults_sync(data_dir, &cfg, &master_key)?;

    if already_init && run_install_clients {
        let exe = std::env::current_exe()?;
        let actions = installer::install_clients(data_dir, &exe, false)?;
        println!("\nClient Auto-Installer:");
        for a in actions {
            println!("  - {a}");
        }
    }

    if install_svc {
        service::handle_service_command(
            data_dir,
            service::ServiceAction::Install {
                lan,
                port: port_override,
            },
        )?;
    }

    println!("\nBrainRust Setup Summary:");
    println!("  Standard Vaults: `personal` (private), `shared` (team/public), `breakglass` (locked secrets)");
    println!(
        "  Network Access:  {}",
        if cfg.allowed_ips.is_empty() {
            "open (all reachable interfaces)".to_string()
        } else {
            format!("IP/CIDR allowlist [{}]", cfg.allowed_ips.join(", "))
        }
    );
    if let Some(tok) = minted_auth_token.as_deref().or(cfg.auth_token.as_deref()) {
        println!("  MCP Auth Token:  {tok}");
    }
    println!(
        "  Break-Glass Passphrase: {}",
        if cfg.has_breakglass_passphrase() {
            "enabled (Argon2id TTY + Web GUI)"
        } else {
            "not set (run `brainrust set-breakglass-passphrase` anytime)"
        }
    );
    println!("  Web GUI & Settings: http://127.0.0.1:{}/?token={gui_token}", cfg.http_port);
    println!("  Open WebUI MCP URL: http://<HOST_IP>:{}/mcp", cfg.http_port);
    if !install_svc {
        println!(
            "  Run server now:     brainrust serve --http --host {} --port {}",
            cfg.http_host, cfg.http_port
        );
        println!("  Or install service: brainrust service install{}", if lan { " --lan" } else { "" });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn cmd_init(
    data_dir: &Path,
    headless: bool,
    skip_models: bool,
    embed_url: Option<String>,
    embed_model: String,
    vector_dims: usize,
    verifier_url: Option<String>,
    verifier_model: String,
    verifier_api_key: Option<String>,
    run_install_clients: bool,
    force: bool,
) -> Result<()> {
    let cfg_path = BrainRustConfig::config_path(data_dir);
    if cfg_path.exists() && !force {
        anyhow::bail!(
            "BrainRust is already initialized at {}. Pass --force to re-initialize config (existing vaults are preserved).",
            data_dir.display()
        );
    }

    let embedder = if let Some(url) = embed_url {
        EmbedderConfig::OpenAiCompatible {
            embed_url: url,
            embed_model,
            api_key: None,
            vector_dims,
        }
    } else if skip_models {
        EmbedderConfig::DeterministicHash { vector_dims }
    } else {
        EmbedderConfig::LocalCandle {
            embed_model_id: "BAAI/bge-small-en-v1.5".to_string(),
            rerank_model_id: "cross-encoder/ms-marco-MiniLM-L-6-v2".to_string(),
            vector_dims,
        }
    };

    let verifier = verifier_url.map(|url| VerifierConfig {
        enabled: true,
        chat_completions_url: url,
        model: verifier_model,
        api_key: verifier_api_key,
        verified_threshold: 0.80,
        uncertain_threshold: 0.45,
        timeout_secs: 30,
    });

    let mut cfg = BrainRustConfig {
        headless_mode: headless,
        embedder,
        verifier,
        ..Default::default()
    };
    let gui_token = cfg.ensure_gui_token();
    cfg.save(data_dir)?;

    let (master_key, key_source, maybe_mnemonic) = if let Ok((existing_key, src)) = load_master_key(data_dir) {
        (existing_key, src, None)
    } else {
        let (new_key, mnemonic) = generate_new_master_key()?;
        let src = store_master_key(data_dir, &new_key, headless)?;
        (new_key, src, Some(mnemonic))
    };

    if !skip_models && matches!(cfg.embedder, EmbedderConfig::LocalCandle { .. }) {
        println!("Downloading local Candle embedding & cross-encoder models...");
        download_default_models(&BrainRustConfig::models_dir(data_dir), &cfg.embedder).await?;
    }

    ensure_standard_vaults_sync(data_dir, &cfg, &master_key)?;
    let personal_path = BrainRustConfig::vault_path(data_dir, &cfg.active_vault)?;
    if !personal_path.exists() {
        let meta = VaultInitMeta {
            vault_name: cfg.active_vault.clone(),
            vault_kind: VaultKind::HotActive,
            local_inference_only: false,
            embedding_model_id: cfg.embedder.model_id().to_string(),
            vector_dims: cfg.embedder.vector_dims(),
        };
        let _vault = Vault::open_or_create(&personal_path, &master_key, &meta)?;
    }

    println!("BrainRust initialized at: {}", data_dir.display());
    println!("Master key backend:       {key_source:?}");
    println!("Active encrypted vault:   {}", personal_path.display());
    println!("Standard vaults ready:    personal, shared, breakglass");

    if let Some(words) = maybe_mnemonic {
        println!("\n=== SAVE YOUR 24-WORD RECOVERY KIT (ZERO-SERVER BACKUP) ===");
        println!("{words}");
        println!("===========================================================\n");
    }

    println!("Open WebUI Integration (Streamable HTTP):");
    println!("  1. Start server:  brainrust serve --http --host 0.0.0.0 --port {}", cfg.http_port);
    println!("  2. In Open WebUI: Admin Panel -> Settings -> Integrations -> External Tool Servers");
    println!("     Add MCP Streamable HTTP URL: http://<THIS_HOST_IP>:{}/mcp", cfg.http_port);
    println!("  3. Enable BrainRust tools per chat, or invoke `/brainrust` / `brainrust_control`.");
    println!("  4. Local Web GUI: http://127.0.0.1:{}/?token={gui_token}", cfg.http_port);

    if run_install_clients {
        let exe = std::env::current_exe()?;
        let actions = installer::install_clients(data_dir, &exe, false)?;
        println!("\nClient Auto-Installer:");
        for a in actions {
            println!("  - {a}");
        }
    }
    Ok(())
}

async fn cmd_serve(
    data_dir: &Path,
    stdio: bool,
    http: bool,
    no_gui: bool,
    host: Option<String>,
    port: Option<u16>,
) -> Result<()> {
    let cfg = BrainRustConfig::load_or_default(data_dir)?;
    let (master_key, _) = load_master_key(data_dir)?;
    let models = Arc::new(MemoryModels::from_config(
        &cfg.embedder,
        &BrainRustConfig::models_dir(data_dir),
    )?);

    let bind_host = host.unwrap_or_else(|| cfg.http_host.clone());
    let bind_port = port.unwrap_or(cfg.http_port);

    let state = Arc::new(McpState::new(
        data_dir.to_path_buf(),
        master_key,
        cfg,
        models,
    )?);

    // Ensure standard 3-tier vaults + active vault exist on boot
    state.ensure_standard_vaults().await?;
    let active = state.active_vault_name().await;
    let _ = state.get_or_open_vault(&active).await?;

    let run_stdio_mode = stdio || !http;
    match (run_stdio_mode, http) {
        (true, true) => {
            let s1 = Arc::clone(&state);
            let s2 = Arc::clone(&state);
            tokio::try_join!(run_stdio(s1), run_http(s2, &bind_host, bind_port))?;
        }
        (true, false) => {
            if !no_gui {
                let s2 = Arc::clone(&state);
                let gui_port = bind_port;
                tokio::spawn(async move {
                    if let Err(err) = run_http(s2, "127.0.0.1", gui_port).await {
                        tracing::debug!("Embedded localhost Web GUI sidecar skipped: {err}");
                    }
                });
            }
            run_stdio(state).await?;
        }
        (false, true) => {
            run_http(state, &bind_host, bind_port).await?;
        }
        (false, false) => unreachable!(),
    }

    Ok(())
}

async fn cmd_ingest(
    data_dir: &Path,
    target: &Path,
    vault_arg: Option<String>,
    project_arg: Option<String>,
    local_only: bool,
) -> Result<()> {
    let cfg = BrainRustConfig::load_or_default(data_dir)?;
    let (master_key, _) = load_master_key(data_dir)?;
    let models = MemoryModels::from_config(&cfg.embedder, &BrainRustConfig::models_dir(data_dir))?;

    let default_name = target
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("corpus");
    let raw_name = vault_arg.as_deref().unwrap_or(default_name);
    let vault_name = sanitize_vault_name(raw_name)?;
    let project_id = project_arg.unwrap_or_else(|| vault_name.clone());

    let vault_path = BrainRustConfig::vault_path(data_dir, &vault_name)?;
    let meta = VaultInitMeta {
        vault_name: vault_name.clone(),
        vault_kind: VaultKind::ReferenceReadOnly,
        local_inference_only: local_only,
        embedding_model_id: cfg.embedder.model_id().to_string(),
        vector_dims: cfg.embedder.vector_dims(),
    };
    let mut vault = Vault::open_or_create(&vault_path, &master_key, &meta)?;
    if local_only && !vault.meta().local_inference_only {
        vault.set_local_inference_only(true)?;
    }

    let opts = IngestOptions {
        project_id,
        user_id: "local".to_string(),
        agent_id: "brainrust-ingest".to_string(),
    };
    let stats = ingest_path(&mut vault, target, &opts, &models).await?;

    println!("Ingested into vault `{vault_name}` ({}):", vault_path.display());
    println!("  files_scanned:    {}", stats.files_scanned);
    println!("  files_indexed:    {}", stats.files_indexed);
    println!("  files_skipped:    {}", stats.files_skipped);
    println!("  files_deleted:    {}", stats.files_deleted);
    println!("  chunks_created:   {}", stats.chunks_created);
    println!("  chunks_tombstoned:{}", stats.chunks_tombstoned);
    Ok(())
}

async fn cmd_search(
    data_dir: &Path,
    query: &str,
    vault_arg: Option<String>,
    archive: bool,
    project: Option<String>,
    top_k: usize,
) -> Result<()> {
    let cfg = BrainRustConfig::load_or_default(data_dir)?;
    let (master_key, _) = load_master_key(data_dir)?;
    let models = MemoryModels::from_config(&cfg.embedder, &BrainRustConfig::models_dir(data_dir))?;
    let caller = CallerContext {
        user_id: "local".to_string(),
        agent_id: "brainrust-cli".to_string(),
        inference_locality: InferenceLocality::Local,
    };

    let target = vault_arg.unwrap_or_else(|| {
        if archive {
            "all".to_string()
        } else {
            cfg.active_vault.clone()
        }
    });

    let vault_names = if target.eq_ignore_ascii_case("all") {
        discover_vault_names(data_dir)?
    } else {
        vec![sanitize_vault_name(&target)?]
    };

    for name in vault_names {
        let path = BrainRustConfig::vault_path(data_dir, &name)?;
        if !path.exists() {
            continue;
        }
        let mut vault = Vault::open_existing(&path, &master_key)?;
        let res = vault
            .search(query, project.as_deref(), archive, top_k, &caller, &models)
            .await?;

        if !res.overrides.is_empty() {
            println!("=== Overrides ({name}) ===");
            for ov in &res.overrides {
                println!(
                    "[{}] {} (supersedes: {})",
                    ov.override_id, ov.corrected_fact, ov.wrong_claim
                );
            }
        }
        if !res.chunks.is_empty() {
            println!("=== Results ({name}, oldest-to-newest) ===");
            for c in &res.chunks {
                println!(
                    "[{} | {} | {} | score={:.3}] {}",
                    c.chunk_id,
                    c.created_at,
                    c.trust_tier.as_str(),
                    c.score,
                    c.verbatim_text
                );
            }
        }
    }

    Ok(())
}

async fn cmd_stage(
    data_dir: &Path,
    text: &str,
    vault_arg: Option<String>,
    project: &str,
    tier: &str,
    cold: bool,
) -> Result<()> {
    let cfg = BrainRustConfig::load_or_default(data_dir)?;
    let (master_key, _) = load_master_key(data_dir)?;
    let models = MemoryModels::from_config(&cfg.embedder, &BrainRustConfig::models_dir(data_dir))?;
    let caller = CallerContext::default();

    let vault_name = sanitize_vault_name(vault_arg.as_deref().unwrap_or(&cfg.active_vault))?;
    let vault_path = BrainRustConfig::vault_path(data_dir, &vault_name)?;
    let meta = VaultInitMeta {
        vault_name: vault_name.clone(),
        vault_kind: VaultKind::HotActive,
        local_inference_only: false,
        embedding_model_id: cfg.embedder.model_id().to_string(),
        vector_dims: cfg.embedder.vector_dims(),
    };
    let mut vault = Vault::open_or_create(&vault_path, &master_key, &meta)?;

    let ctx = ChunkContext {
        project_id: project.to_string(),
        user_id: caller.user_id.clone(),
        agent_id: caller.agent_id.clone(),
        trust_tier: TrustTier::from_input(tier),
        temperature: if cold {
            Temperature::Cold
        } else {
            Temperature::Hot
        },
        timestamp_utc: Utc::now(),
        ..Default::default()
    };

    let ids = vault.stage_note(text, &ctx, &caller, &models).await?;
    println!(
        "Staged {} chunk(s) into `{vault_name}`: {}",
        ids.len(),
        ids.join(", ")
    );
    Ok(())
}

fn cmd_status(data_dir: &Path) -> Result<()> {
    let cfg = BrainRustConfig::load_or_default(data_dir)?;
    let (master_key, src) = load_master_key(data_dir)?;
    let names = discover_vault_names(data_dir)?;

    println!("BrainRust Status");
    println!("  Data Dir:     {}", data_dir.display());
    println!("  Key Source:   {src:?}");
    println!("  Active Vault: {}", cfg.active_vault);
    println!("  Embedder:     {:?}", cfg.embedder);
    println!("  HTTP Bind:    {}:{}", cfg.http_host, cfg.http_port);
    println!(
        "  HTTP Access:  {} (bearer_auth={})",
        if cfg.allowed_ips.is_empty() {
            "open".to_string()
        } else {
            format!("allowlist [{}]", cfg.allowed_ips.join(", "))
        },
        cfg.auth_token
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
    );
    println!(
        "  Break-Glass Passphrase: {}",
        if cfg.has_breakglass_passphrase() {
            "enabled (Argon2id)"
        } else {
            "unset"
        }
    );
    println!("  Vaults ({}):", names.len());

    for name in names {
        let path = BrainRustConfig::vault_path(data_dir, &name)?;
        let vault = Vault::open_existing(&path, &master_key)?;
        let s = vault.stats()?;
        println!(
            "    - {} [kind={}, local_only={}, hot={}, cold={}, tombstoned={}, overrides={}, files={}]",
            s.vault_name,
            s.vault_kind.as_str(),
            s.local_inference_only,
            s.active_hot_chunks,
            s.active_cold_chunks,
            s.tombstoned_chunks,
            s.human_overrides,
            s.manifest_files
        );
    }
    Ok(())
}

fn cmd_history(data_dir: &Path, vault_arg: Option<String>, limit: usize) -> Result<()> {
    let cfg = BrainRustConfig::load_or_default(data_dir)?;
    let (master_key, _) = load_master_key(data_dir)?;
    let vault_name = sanitize_vault_name(vault_arg.as_deref().unwrap_or(&cfg.active_vault))?;
    let path = BrainRustConfig::vault_path(data_dir, &vault_name)?;
    let vault = Vault::open_existing(&path, &master_key)?;
    let rows = vault.list_mutations(limit)?;

    if rows.is_empty() {
        println!("No mutations recorded yet in vault `{vault_name}`.");
        return Ok(());
    }

    println!("Mutation History (vault: `{vault_name}`):");
    for m in rows {
        let state = if m.undone { "undone" } else { "active" };
        println!(
            "  {} [{}] {} | {} | {}",
            m.tx_id, state, m.action, m.created_at, m.summary
        );
    }
    Ok(())
}

fn cmd_undo(data_dir: &Path, target: &str, vault_arg: Option<String>) -> Result<()> {
    let cfg = BrainRustConfig::load_or_default(data_dir)?;
    let (master_key, _) = load_master_key(data_dir)?;
    let vault_name = sanitize_vault_name(vault_arg.as_deref().unwrap_or(&cfg.active_vault))?;
    let path = BrainRustConfig::vault_path(data_dir, &vault_name)?;
    let mut vault = Vault::open_existing(&path, &master_key)?;
    let caller = CallerContext::default();
    let res = vault.undo_mutation(Some(target), &caller)?;

    println!(
        "Reverted {} (`{}`) in vault `{vault_name}`:\n  deactivated overrides: {}\n  revived chunks:        {}\n  retired new chunks:    {}\n  restored states:       {}",
        res.tx_id,
        res.original_action,
        res.deactivated_overrides,
        res.revived_chunks,
        res.tombstoned_created_chunks,
        res.restored_states
    );
    Ok(())
}

async fn cmd_verify(
    data_dir: &Path,
    claim: &str,
    vault_arg: Option<String>,
    project: Option<String>,
) -> Result<()> {
    let cfg = BrainRustConfig::load_or_default(data_dir)?;
    let (master_key, _) = load_master_key(data_dir)?;
    let models = MemoryModels::from_config(&cfg.embedder, &BrainRustConfig::models_dir(data_dir))?;
    let caller = CallerContext::default();

    let target = vault_arg.unwrap_or_else(|| cfg.active_vault.clone());
    let vault_names = if target.eq_ignore_ascii_case("all") {
        discover_vault_names(data_dir)?
    } else {
        vec![sanitize_vault_name(&target)?]
    };

    let mut evidence = Vec::new();
    for name in vault_names {
        let path = BrainRustConfig::vault_path(data_dir, &name)?;
        if !path.exists() {
            continue;
        }
        let mut vault = Vault::open_existing(&path, &master_key)?;
        let res = vault
            .search(claim, project.as_deref(), true, 5, &caller, &models)
            .await?;
        for ov in &res.overrides {
            evidence.push(format!("Override [{}]: {}", ov.override_id, ov.corrected_fact));
        }
        for c in &res.chunks {
            evidence.push(c.verbatim_text.clone());
        }
    }

    let report = match &cfg.verifier {
        Some(vc) if vc.enabled => {
            let verifier = LogprobVerifier::new(vc.clone())?;
            let joined = if evidence.is_empty() {
                "(no supporting vault evidence found)".to_string()
            } else {
                evidence.join("\n---\n")
            };
            match verifier.verify_claim(claim, &joined).await {
                Ok(r) => r,
                Err(_) => evaluate_with_reranker_fallback(claim, &evidence, &models).await?,
            }
        }
        _ => evaluate_with_reranker_fallback(claim, &evidence, &models).await?,
    };

    println!("Claim Verification: {}", report.verdict.as_label());
    println!("  {}", report.plain_summary);
    Ok(())
}

async fn cmd_ui(data_dir: &Path, host: Option<String>, port: Option<u16>) -> Result<()> {
    let mut cfg = BrainRustConfig::load_or_default(data_dir)?;
    let gui_token = cfg.ensure_gui_token();
    cfg.save(data_dir)?;

    let (master_key, _) = load_master_key(data_dir)?;
    let models = Arc::new(MemoryModels::from_config(
        &cfg.embedder,
        &BrainRustConfig::models_dir(data_dir),
    )?);
    let bind_host = host.unwrap_or_else(|| cfg.http_host.clone());
    let bind_port = port.unwrap_or(cfg.http_port);

    let state = Arc::new(McpState::new(
        data_dir.to_path_buf(),
        master_key,
        cfg,
        models,
    )?);
    state.ensure_standard_vaults().await?;
    let active = state.active_vault_name().await;
    let _ = state.get_or_open_vault(&active).await?;

    println!("BrainRust Local Web GUI: http://{bind_host}:{bind_port}/?token={gui_token}");
    println!("Streamable HTTP MCP:     http://{bind_host}:{bind_port}/mcp");
    run_http(state, &bind_host, bind_port).await
}

fn cmd_unlock(
    data_dir: &Path,
    req_id: Option<String>,
    vault_name: &str,
    minutes: i64,
    single_use: bool,
    allow_cloud: bool,
    lock_now: bool,
) -> Result<()> {
    let clean = sanitize_vault_name(vault_name)?;
    let cfg = BrainRustConfig::load_or_default(data_dir)?;
    let (master_key, _) = load_master_key(data_dir)?;
    let path = BrainRustConfig::vault_path(data_dir, &clean)?;
    let mut vault = Vault::open_existing(&path, &master_key)?;

    if lock_now {
        let count = vault.revoke_all_breakglass_leases("cli")?;
        println!("Locked `{clean}` immediately (revoked {count} active lease(s)).");
        return Ok(());
    }

    if let Some(hash) = cfg
        .breakglass_passphrase_hash
        .as_deref()
        .filter(|s| !s.trim().is_empty())
    {
        let entered = tty::prompt_passphrase_tty("Break-Glass human passphrase: ")?;
        if !verify_breakglass_passphrase(hash, &entered) {
            bail!("Invalid Break-Glass human passphrase. Unlock denied.");
        }
    }

    let lease = vault.approve_breakglass_request(
        req_id.as_deref(),
        minutes.max(1) * 60,
        single_use,
        allow_cloud,
        "cli",
    )?;
    println!(
        "Approved Break-Glass lease `{}` on `{clean}` (single_use={}, allow_cloud={}, ttl={}m).",
        lease.lease_id,
        lease.single_use,
        lease.allow_cloud_override,
        minutes.max(1)
    );
    Ok(())
}

fn cmd_set_breakglass_passphrase(data_dir: &Path, clear: bool) -> Result<()> {
    let mut cfg = BrainRustConfig::load_or_default(data_dir)?;
    if let Some(existing) = cfg
        .breakglass_passphrase_hash
        .as_deref()
        .filter(|s| !s.trim().is_empty())
    {
        let cur = tty::prompt_passphrase_tty("Current Break-Glass human passphrase: ")?;
        if !verify_breakglass_passphrase(existing, &cur) {
            bail!("Current Break-Glass passphrase did not match.");
        }
    }

    if clear {
        cfg.breakglass_passphrase_hash = None;
        cfg.save(data_dir)?;
        println!("Removed Break-Glass human passphrase.");
        return Ok(());
    }

    let p1 = tty::prompt_passphrase_tty("New Break-Glass human passphrase (min 6 chars): ")?;
    if p1.chars().count() < 6 {
        bail!("Break-Glass passphrase must be at least 6 characters.");
    }
    let p2 = tty::prompt_passphrase_tty("Confirm Break-Glass human passphrase: ")?;
    if *p1 != *p2 {
        bail!("Passphrases did not match.");
    }
    cfg.breakglass_passphrase_hash = Some(hash_breakglass_passphrase(&p1)?);
    cfg.save(data_dir)?;
    println!(
        "Break-Glass Argon2id human passphrase saved. Both `brainrust unlock` (TTY) and Web GUI Break-Glass approvals now require it."
    );
    Ok(())
}

fn cmd_export(
    data_dir: &Path,
    out_dir: &Path,
    vault_arg: &str,
    format_arg: &str,
    include_breakglass: bool,
) -> Result<()> {
    let cfg = BrainRustConfig::load_or_default(data_dir)?;
    let (master_key, _) = load_master_key(data_dir)?;
    let fmt = ExportFormat::from_str_lossy(format_arg);

    let explicit_single = !vault_arg.trim().eq_ignore_ascii_case("all");
    let names = if explicit_single {
        vec![sanitize_vault_name(vault_arg)?]
    } else {
        discover_vault_names(data_dir)?
    };

    if names.is_empty() {
        println!("No vaults found in {}.", data_dir.display());
        return Ok(());
    }

    let caller = CallerContext {
        user_id: "local".to_string(),
        agent_id: "cli-export".to_string(),
        inference_locality: InferenceLocality::Local,
    };

    let mut passphrase_verified = false;
    let mut exported_any = false;

    for name in names {
        let path = BrainRustConfig::vault_path(data_dir, &name)?;
        if !path.exists() {
            if explicit_single {
                bail!("Vault `{name}` does not exist at {}", path.display());
            }
            continue;
        }
        let mut vault = Vault::open_existing(&path, &master_key)?;
        let is_bg = vault.meta().vault_kind == VaultKind::BreakGlass;

        if is_bg && !include_breakglass && !explicit_single {
            println!("  Skipping locked Break-Glass vault `{name}` (pass --include-breakglass to export).");
            continue;
        }

        let mut minted_temp_lease = false;
        if is_bg {
            if let Some(hash) = cfg
                .breakglass_passphrase_hash
                .as_deref()
                .filter(|s| !s.trim().is_empty())
            {
                if !passphrase_verified {
                    let entered = tty::prompt_passphrase_tty(
                        "Break-Glass human passphrase for plain-text export: ",
                    )?;
                    if !verify_breakglass_passphrase(hash, &entered) {
                        bail!("Invalid Break-Glass passphrase. Export aborted.");
                    }
                    passphrase_verified = true;
                }
            }
            if !vault.has_valid_breakglass_lease()? {
                if passphrase_verified {
                    let _ = vault.approve_breakglass_request(None, 60, true, false, "cli-export")?;
                    minted_temp_lease = true;
                } else if tty::is_interactive_terminal() {
                    let confirm = tty::prompt_line(&format!(
                        "Export decrypted Break-Glass vault `{name}` to plain text? [y/N]: "
                    ))?;
                    if !confirm.eq_ignore_ascii_case("y") && !confirm.eq_ignore_ascii_case("yes") {
                        println!("  Skipped `{name}`.");
                        continue;
                    }
                    let _ = vault.approve_breakglass_request(None, 60, true, false, "cli-export")?;
                    minted_temp_lease = true;
                } else {
                    bail!(
                        "Vault `{name}` is locked. Approve a Break-Glass lease first or run interactively on a TTY."
                    );
                }
            }
        }

        let target_dir = out_dir.join(&name);
        let res = vault.write_export_dir(&target_dir, fmt, is_bg, &caller);
        if minted_temp_lease {
            let _ = vault.revoke_all_breakglass_leases("cli-export");
        }
        let stats = res?;
        exported_any = true;
        println!(
            "Exported `{}` ({}) -> {} [hot={}, cold={}, tombstones={}, overrides={}, mutations={}]",
            stats.vault_name,
            stats.format,
            stats.out_dir,
            stats.hot_count,
            stats.cold_count,
            stats.tombstone_count,
            stats.override_count,
            stats.mutation_count
        );
    }

    if !exported_any {
        println!("No vaults were exported.");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn cmd_distill(
    data_dir: &Path,
    out_dir: &Path,
    vault_arg: Option<String>,
    format_arg: &str,
    since_last_run: bool,
    include_cold: bool,
    min_chunks: usize,
    force: bool,
    eval_split: f64,
    dedup_threshold: f32,
    teacher_url: Option<String>,
    teacher_model: Option<String>,
    teacher_api_key: Option<String>,
    verify_pairs: bool,
    replay_file: Option<PathBuf>,
    replay_ratio: f64,
) -> Result<()> {
    let cfg = BrainRustConfig::load_or_default(data_dir)?;
    let (master_key, _) = load_master_key(data_dir)?;
    let models = MemoryModels::from_config(&cfg.embedder, &BrainRustConfig::models_dir(data_dir))?;
    let verifier = match &cfg.verifier {
        Some(vc) if vc.enabled => LogprobVerifier::new(vc.clone()).ok(),
        _ => None,
    };

    let vname = sanitize_vault_name(vault_arg.as_deref().unwrap_or(&cfg.active_vault))?;
    let path = BrainRustConfig::vault_path(data_dir, &vname)?;
    let mut vault = Vault::open_existing(&path, &master_key)?;
    let caller = CallerContext {
        user_id: "local".to_string(),
        agent_id: "cli-distill".to_string(),
        inference_locality: InferenceLocality::Local,
    };

    let opts = DistillOptions {
        format: DistillFormat::from_str_lossy(format_arg),
        include_cold,
        since_last_run,
        min_chunks,
        force,
        eval_split,
        dedup_threshold,
        teacher_url,
        teacher_model,
        teacher_api_key,
        verify_pairs,
        replay_file,
        replay_ratio,
        ..Default::default()
    };

    let m = vault
        .distill_training_data(out_dir, &opts, &models, verifier.as_ref(), &caller)
        .await?;

    println!("BrainRust Training Dataset Distilled (`{}` -> {}):", m.vault_name, m.out_dir);
    println!(
        "  Format:   {} ({})",
        m.format,
        if m.used_teacher_llm {
            format!("teacher={}", m.teacher_model.as_deref().unwrap_or("configured"))
        } else {
            "offline deterministic".to_string()
        }
    );
    println!(
        "  Sources:  {} active chunk(s), {} human override(s)",
        m.source_chunks, m.source_overrides
    );
    println!(
        "  Filtered: {} near-duplicate(s), {} unverified, {} secret-rejected",
        m.dropped_duplicates, m.dropped_unverified, m.dropped_secrets
    );
    println!(
        "  Output:   train.jsonl={} (+{} replay), eval.jsonl={} (leak-free), dpo.jsonl={}",
        m.train_count, m.replay_mixed, m.eval_count, m.dpo_count
    );
    if let Some(tx) = &m.last_ledger_tx {
        println!("  Watermark: epoch={} tx={}", m.new_watermark_epoch, tx);
    }
    Ok(())
}

fn cmd_snapshots(data_dir: &Path, action: SnapshotCmd) -> Result<()> {
    let cfg = BrainRustConfig::load_or_default(data_dir)?;
    let policy = SnapshotRetentionPolicy::default();

    match action {
        SnapshotCmd::List { vault } => {
            let vname = sanitize_vault_name(vault.as_deref().unwrap_or(&cfg.active_vault))?;
            let list = list_vault_snapshots(data_dir, &vname)?;
            println!("Encrypted Snapshots for `{}` ({}):", list.vault_name, list.snapshots.len());
            println!(
                "  Horizons: 12h={} | 7d={} | 2w={} | 1mo={}",
                list.horizons.last_12h.as_deref().unwrap_or("—"),
                list.horizons.d7.as_deref().unwrap_or("—"),
                list.horizons.w2.as_deref().unwrap_or("—"),
                list.horizons.mo1.as_deref().unwrap_or("—"),
            );
            for s in list.snapshots {
                let buckets = if s.buckets.is_empty() {
                    s.reason.clone()
                } else {
                    format!("{} ({})", s.buckets.join(","), s.reason)
                };
                println!(
                    "  - {} | {} | [{}] | hot={} cold={} tomb={} ovr={} | {} bytes",
                    s.snap_id,
                    s.created_at,
                    buckets,
                    s.hot_chunks,
                    s.cold_chunks,
                    s.tombstoned_chunks,
                    s.human_overrides,
                    s.size_bytes
                );
            }
            Ok(())
        }
        SnapshotCmd::Create { vault, note, pin } => {
            let vname = sanitize_vault_name(vault.as_deref().unwrap_or(&cfg.active_vault))?;
            let (master_key, _) = load_master_key(data_dir)?;
            let path = BrainRustConfig::vault_path(data_dir, &vname)?;
            let stats = Vault::open_existing(&path, &master_key)?.stats()?;
            let res = create_vault_snapshot(
                data_dir,
                &vname,
                &note,
                pin,
                Some(&stats),
                None,
                &policy,
            )?;
            if let Some(s) = res.snapshot {
                println!(
                    "Created encrypted snapshot `{}` for `{vname}` ({} bytes, pruned={}).",
                    s.snap_id, s.size_bytes, res.pruned_count
                );
            } else {
                println!(
                    "Snapshot skipped for `{vname}`: {}",
                    res.skipped_reason.unwrap_or_default()
                );
            }
            Ok(())
        }
        SnapshotCmd::Rollback { target, vault } => {
            let vname = sanitize_vault_name(vault.as_deref().unwrap_or(&cfg.active_vault))?;
            let (master_key, _) = load_master_key(data_dir)?;
            let path = BrainRustConfig::vault_path(data_dir, &vname)?;
            let (is_bg, current_stats) = {
                let v = Vault::open_existing(&path, &master_key)?;
                (v.meta().vault_kind == VaultKind::BreakGlass, v.stats()?)
            };
            if is_bg {
                if let Some(hash) = cfg
                    .breakglass_passphrase_hash
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                {
                    let entered = tty::prompt_passphrase_tty(
                        "Break-Glass human passphrase required for rollback: ",
                    )?;
                    if !verify_breakglass_passphrase(hash, &entered) {
                        bail!("Invalid Break-Glass human passphrase. Rollback denied.");
                    }
                }
            }
            let out = rollback_vault_file(
                data_dir,
                &vname,
                &target,
                &master_key,
                Some(&current_stats),
            )?;
            println!(
                "Rolled back `{}` to `{}` (created {}).",
                out.vault_name, out.restored_snap_id, out.restored_created_at
            );
            if let Some(safety) = out.safety_snap_id {
                println!(
                    "  Saved pre-rollback safety snapshot: `{safety}` (roll forward anytime with `brainrust snapshots rollback {safety} --vault {vname}`)."
                );
            }
            println!("  Note: If `brainrust serve` is running as a background service, use the Web GUI Rollback button for live hot-reload or restart the service.");
            Ok(())
        }
        SnapshotCmd::Delete { snap_id, vault } => {
            let vname = sanitize_vault_name(vault.as_deref().unwrap_or(&cfg.active_vault))?;
            let deleted = delete_vault_snapshot(data_dir, &vname, &snap_id)?;
            if deleted {
                println!("Deleted snapshot `{snap_id}` from `{vname}`.");
            } else {
                println!("Snapshot `{snap_id}` not found in `{vname}`.");
            }
            Ok(())
        }
        SnapshotCmd::Sweep => {
            let (master_key, _) = load_master_key(data_dir)?;
            let names = discover_vault_names(data_dir)?;
            let mut created = 0usize;
            for name in names {
                let path = BrainRustConfig::vault_path(data_dir, &name)?;
                let stats = Vault::open_existing(&path, &master_key)
                    .ok()
                    .and_then(|v| v.stats().ok());
                let res = create_vault_snapshot(
                    data_dir,
                    &name,
                    "auto",
                    false,
                    stats.as_ref(),
                    None,
                    &policy,
                )?;
                if res.created {
                    created += 1;
                    if let Some(s) = res.snapshot {
                        println!("  Created `{}` for `{name}` (pruned={})", s.snap_id, res.pruned_count);
                    }
                }
            }
            println!("Auto-snapshot sweep finished ({created} new encrypted snapshot(s)).");
            Ok(())
        }
    }
}

fn cmd_install_clients(data_dir: &Path, dry_run: bool) -> Result<()> {
    let exe = std::env::current_exe()?;
    let actions = installer::install_clients(data_dir, &exe, dry_run)?;
    println!("BrainRust Client Integration:");
    for a in actions {
        println!("  - {a}");
    }
    Ok(())
}

async fn cmd_hook_stage(
    data_dir: &Path,
    file: Option<PathBuf>,
    vault_arg: Option<String>,
    project: &str,
    agent: &str,
) -> Result<()> {
    let raw = if let Some(path) = file {
        std::fs::read_to_string(&path)?
    } else {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf)?;
        buf
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(());
    }

    let text_to_stage = if let Ok(turns) = serde_json::from_str::<Vec<StagingTurn>>(trimmed) {
        let pruned = prune_retry_loops(&turns);
        pruned
            .into_iter()
            .map(|t| format!("{}: {}", t.role, t.content))
            .collect::<Vec<_>>()
            .join("\n")
    } else if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        if let Some(arr) = val.get("turns").and_then(|v| serde_json::from_value::<Vec<StagingTurn>>(v.clone()).ok()) {
            prune_retry_loops(&arr)
                .into_iter()
                .map(|t| format!("{}: {}", t.role, t.content))
                .collect::<Vec<_>>()
                .join("\n")
        } else if let Some(content) = val.get("content").and_then(|v| v.as_str()) {
            content.to_string()
        } else {
            trimmed.to_string()
        }
    } else {
        trimmed.to_string()
    };

    if text_to_stage.trim().is_empty() {
        return Ok(());
    }

    let cfg = BrainRustConfig::load_or_default(data_dir)?;
    let (master_key, _) = load_master_key(data_dir)?;
    let models = MemoryModels::from_config(&cfg.embedder, &BrainRustConfig::models_dir(data_dir))?;
    let vault_name = sanitize_vault_name(vault_arg.as_deref().unwrap_or(&cfg.active_vault))?;
    let path = BrainRustConfig::vault_path(data_dir, &vault_name)?;
    let meta = VaultInitMeta {
        vault_name: vault_name.clone(),
        vault_kind: VaultKind::HotActive,
        local_inference_only: false,
        embedding_model_id: cfg.embedder.model_id().to_string(),
        vector_dims: cfg.embedder.vector_dims(),
    };
    let mut vault = Vault::open_or_create(&path, &master_key, &meta)?;
    let caller = CallerContext {
        user_id: "local".to_string(),
        agent_id: agent.to_string(),
        inference_locality: InferenceLocality::Local,
    };
    let ctx = ChunkContext {
        project_id: project.to_string(),
        user_id: caller.user_id.clone(),
        agent_id: caller.agent_id.clone(),
        trust_tier: TrustTier::TierA,
        temperature: Temperature::Hot,
        timestamp_utc: Utc::now(),
        ..Default::default()
    };
    let ids = vault.stage_note(&text_to_stage, &ctx, &caller, &models).await?;
    println!("Hook staged {} chunk(s) into `{vault_name}`: {}", ids.len(), ids.join(", "));
    Ok(())
}

fn cmd_recover(data_dir: &Path, words_arg: Option<String>, headless: bool) -> Result<()> {
    let phrase = if let Some(w) = words_arg {
        w
    } else {
        print!("Enter your 24-word BIP-39 recovery mnemonic: ");
        io::stdout().flush()?;
        let mut line = String::new();
        io::stdin().read_line(&mut line)?;
        line
    };

    let key = recover_from_mnemonic(&phrase)?;
    let src = store_master_key(data_dir, &key, headless)?;
    println!("Recovered master key and stored via {src:?}.");
    Ok(())
}

async fn cmd_import_mempalace(
    data_dir: &Path,
    explicit_path: Option<&Path>,
    vault_name: &str,
    hermes_home: Option<&Path>,
    dry_run: bool,
    cold: bool,
) -> Result<()> {
    let source = discover_mempalace_path(explicit_path, hermes_home)?;
    let cfg = BrainRustConfig::load_or_default(data_dir)?;
    let (master_key, _) = load_master_key(data_dir)?;
    ensure_standard_vaults_sync(data_dir, &cfg, &master_key)?;
    let models = MemoryModels::from_config(&cfg.embedder, &BrainRustConfig::models_dir(data_dir))?;

    let clean_vault = sanitize_vault_name(vault_name)?;
    let vault_path = BrainRustConfig::vault_path(data_dir, &clean_vault)?;
    let meta = VaultInitMeta {
        vault_name: clean_vault.clone(),
        vault_kind: if cold {
            VaultKind::ColdArchive
        } else {
            VaultKind::HotActive
        },
        local_inference_only: false,
        embedding_model_id: cfg.embedder.model_id().to_string(),
        vector_dims: cfg.embedder.vector_dims(),
    };
    let mut vault = Vault::open_or_create(&vault_path, &master_key, &meta)?;

    let opts = MemPalaceImportOptions {
        user_id: "local".to_string(),
        agent_id: "mempalace-import".to_string(),
        dry_run,
        default_cold: cold,
    };
    let stats = import_mempalace(&mut vault, &source, &opts, &models).await?;

    println!(
        "MemPalace {} Report (target vault: `{}`):",
        if stats.dry_run { "Dry-Run Preview" } else { "Import" },
        clean_vault
    );
    println!("  Source path:          {}", stats.source_path);
    println!(
        "  Detected drawers:     {} chroma, {} sqlite_exact, {} markdown",
        stats.chroma_drawers, stats.sqlite_exact_drawers, stats.markdown_drawers
    );
    println!(
        "  Knowledge graph:      {} active triples, {} historical/ended triples",
        stats.kg_active_triples, stats.kg_historical_triples
    );
    println!(
        "  Diary & identity:     {} diary entries, {} identity profile(s)",
        stats.diary_entries, stats.identity_records
    );
    println!(
        "  Wings / Rooms:        {} wing(s) ({}), {} room(s)",
        stats.wings.len(),
        if stats.wings.is_empty() {
            "none".to_string()
        } else {
            stats.wings.join(", ")
        },
        stats.rooms_count
    );
    println!(
        "  Records to import:    {} (skipped existing/unchanged: {})",
        stats.records_imported, stats.records_skipped_existing
    );
    println!("  Encrypted chunks:     {}", stats.chunks_created);
    println!(
        "  Secret gate:          {} inline redactions, {} raw password/key records skipped",
        stats.secrets_redacted, stats.secrets_rejected
    );
    if let Some(tx) = &stats.tx_id {
        println!("  Reversible ledger tx: {tx} (revert with `brainrust undo {tx} --vault {clean_vault}`)");
    }
    Ok(())
}

async fn cmd_setup_hermes(
    data_dir: &Path,
    hermes_home_arg: Option<&Path>,
    palace_override: Option<&Path>,
    vault_name: &str,
    skip_import: bool,
    mcp_only: bool,
    url_override: Option<&str>,
) -> Result<()> {
    if !BrainRustConfig::config_path(data_dir).exists() || load_master_key(data_dir).is_err() {
        cmd_setup(
            data_dir, true, false, false, false, false, None, None, false, true,
        )
        .await?;
    } else {
        let cfg = BrainRustConfig::load_or_default(data_dir)?;
        let (master_key, _) = load_master_key(data_dir)?;
        ensure_standard_vaults_sync(data_dir, &cfg, &master_key)?;
    }

    let cfg = BrainRustConfig::load_or_default(data_dir)?;
    let hermes_home = hermes::resolve_hermes_home(hermes_home_arg)?;

    if !skip_import {
        match discover_mempalace_path(palace_override, Some(&hermes_home)) {
            Ok(palace_path) => {
                println!(
                    "Found MemPalace store at {} — importing into `{vault_name}`...",
                    palace_path.display()
                );
                cmd_import_mempalace(
                    data_dir,
                    Some(&palace_path),
                    vault_name,
                    Some(&hermes_home),
                    false,
                    false,
                )
                .await?;
            }
            Err(_) if palace_override.is_some() => {
                anyhow::bail!(
                    "Requested MemPalace path not found: {}",
                    palace_override.unwrap().display()
                );
            }
            Err(_) => {
                println!("No existing MemPalace directory detected — skipping import.");
            }
        }
    }

    let mcp_url = url_override
        .map(str::to_string)
        .unwrap_or_else(|| format!("http://127.0.0.1:{}/mcp", cfg.http_port));
    let out = hermes::install_hermes_integration(&hermes_home, &mcp_url, vault_name, mcp_only)?;

    println!("\nHermes Agent Integration Installed:");
    println!("  Hermes home:   {}", out.hermes_home.display());
    println!("  Mode:          {}", out.mode);
    println!("  MCP endpoint:  {}", out.mcp_url);
    println!("  Config file:   {}", out.config_yaml.display());
    if let Some(bak) = out.backup_yaml {
        println!("  YAML backup:   {}", bak.display());
    }
    if !mcp_only {
        println!("  Plugin folder: {}", out.plugin_dir.display());
        println!("  Plugin config: {}", out.brainrust_json.display());
    }
    println!("\nNext steps:");
    println!(
        "  1. Ensure BrainRust background service is running: `brainrust service status` (or `brainrust service install --lan`)"
    );
    println!("  2. Restart Hermes (`hermes memory status` should list `brainrust` active).");
    Ok(())
}

fn discover_vault_names(data_dir: &Path) -> Result<Vec<String>> {
    let dir = BrainRustConfig::vaults_dir(data_dir);
    let mut names = Vec::new();
    if dir.exists() {
        for entry in std::fs::read_dir(&dir)? {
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
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[tokio::test]
    async fn cli_setup_allowlist_export_and_non_tty_unlock_rejection() -> Result<()> {
        let dir = tempdir()?;
        let data_dir = dir.path().join("br_home");

        cmd_setup(
            &data_dir,
            true,
            false,
            true, // headless keyfile so OS keychain isn't touched in unit tests
            true, // skip_models
            false,
            Some(18765),
            Some("192.168.1.0/24, 172.16.0.0/12".to_string()),
            true,
            true,
        )
        .await?;

        let mut cfg = BrainRustConfig::load_or_default(&data_dir)?;
        assert_eq!(cfg.allowed_ips, vec!["192.168.1.0/24", "172.16.0.0/12"]);
        assert!(cfg.auth_token.is_some());

        // Stage a note & export plain-text Markdown
        cmd_stage(
            &data_dir,
            "Staging redis cluster runs on 10.20.0.5:6379.",
            Some("shared".to_string()),
            "infra",
            "user_stated",
            false,
        )
        .await?;

        let exp_dir = dir.path().join("audit_export");
        cmd_export(&data_dir, &exp_dir, "all", "markdown", false)?;
        assert!(exp_dir.join("shared").join("active_hot.md").exists());
        assert!(
            !exp_dir.join("breakglass").exists(),
            "breakglass must be skipped by default"
        );

        // Configure Break-Glass passphrase hash and verify non-TTY `cmd_unlock` fails closed
        cfg.breakglass_passphrase_hash = Some(hash_breakglass_passphrase("correct-horse-99")?);
        cfg.save(&data_dir)?;

        let unlock_res = cmd_unlock(&data_dir, None, "breakglass", 5, true, false, false);
        assert!(
            unlock_res.is_err(),
            "Non-interactive / non-TTY unlock must fail when passphrase is enabled"
        );

        Ok(())
    }
}
