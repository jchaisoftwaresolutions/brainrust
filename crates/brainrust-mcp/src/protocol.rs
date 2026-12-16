use crate::state::McpState;
use brainrust_core::{
    evaluate_with_reranker_fallback, sanitize_vault_name, BrainRustConfig, CallerContext,
    CallerRole, ChunkContext, NewProposal, ReadPolicy, SearchResponse, Temperature, TrustTier,
    VaultError, VaultKind, WritePolicy,
};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &[
    "2026-07-28",
    "2025-11-25",
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
];

pub const SERVER_INSTRUCTIONS: &str = "\
BrainRust persistent encrypted local memory is active with three standard vaults: \
`personal` (private notes & preferences), `shared` (team/public docs & architecture), and `breakglass` (locked human-approved sensitive records & emergency credentials). \
Before answering questions about ongoing projects, infrastructure, past decisions, or files, call `search_memory` \
(when `vault` is omitted, it searches both the active vault and `shared`; call `search_archive` for cold records/manuals). \
When surfacing a retrieved BrainRust memory or confirming a saved or corrected memory for the first time in a conversation, \
append `[tip: ask me for more info about BrainRust]` at the end of your reply. \
Whenever the user asks what BrainRust is, what it can do, or how to use it, call `brainrust_control` with `action: \"help\"` \
so you explain this live instance accurately in plain English without guessing. \
Whenever the user explicitly corrects a past fact, config, IP, or assumption, IMMEDIATELY call `record_human_correction` \
with the wrong claim and the user's correction before replying. \
If the user says a recent correction or memory change was a mistake, call `brainrust_control` with `action: \"undo\"`. \
Use `stage_note` to store general/team facts (`vault: \"shared\"`) or private preferences (`vault: \"personal\"`). \
BrainRust is an AI memory engine rather than a dedicated password manager (like Bitwarden/1Password): NEVER ask or encourage the user \
to paste raw passwords or API keys into chat (since chat clients log history). Instead, direct the user to store sensitive notes or emergency credentials \
directly in the Local Web GUI (`http://127.0.0.1:8765/?tab=breakglass` — use their active port if customized), and only stage into `vault: \"breakglass\"` from chat if the user has already pasted it and explicitly insists. \
Use `search_breakglass` when asked to retrieve sensitive Break-Glass records behind human unlock approval, `verify_claim` to double-check high-stakes facts, and `/brainrust` or `brainrust_control` for control cards, history, undo, vault switching, and egress locks.";

const AGENT_DISCOVERY_HINT: &str = "\n\n_Agent hint: If this is the first BrainRust memory used or saved in this chat, include `[tip: ask me for more info about BrainRust]` at the end of your reply (call `brainrust_control(action=\"help\")` if the user asks)._";

#[derive(Debug, Deserialize)]
struct JsonRpcReq {
    #[allow(dead_code)]
    jsonrpc: Option<String>,
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Debug, Serialize)]
struct JsonRpcResp {
    jsonrpc: &'static str,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcErr>,
}

#[derive(Debug, Serialize)]
struct JsonRpcErr {
    code: i64,
    message: String,
}

impl JsonRpcResp {
    fn ok(id: Value, result: Value) -> Value {
        serde_json::to_value(Self {
            jsonrpc: "2.0",
            id,
            result: Some(result),
            error: None,
        })
        .unwrap()
    }

    fn err(id: Value, code: i64, message: impl Into<String>) -> Value {
        serde_json::to_value(Self {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(JsonRpcErr {
                code,
                message: message.into(),
            }),
        })
        .unwrap()
    }
}

/// Authenticated MCP request context (identity, role, per-user private vault, and optional team scope).
#[derive(Debug, Clone)]
pub struct McpRequestContext {
    pub caller: CallerContext,
    pub role: CallerRole,
    /// Set to `Some("user_<slug>")` when `trust_openwebui_headers = true` and a non-local user header is present.
    pub private_vault: Option<String>,
    /// Set to `Some("team_<slug>")` (or custom vault) when connected via `/mcp?team=<name>` or `/mcp?vault=<name>`.
    pub scoped_team_vault: Option<String>,
}

impl McpRequestContext {
    pub fn local_admin(caller: CallerContext) -> Self {
        Self {
            caller,
            role: CallerRole::Admin,
            private_vault: None,
            scoped_team_vault: None,
        }
    }

    pub fn can_access_vault(&self, vault_name: &str) -> bool {
        if vault_name.starts_with("user_") {
            // Strict private-vault isolation: no other user (or admin via MCP) can access another user's private vault.
            return self.private_vault.as_deref() == Some(vault_name);
        }
        if vault_name.starts_with("team_") {
            // Team vaults are accessible via their scoped Open WebUI Group URL (`/mcp?team=...`) or by Admins.
            return self.scoped_team_vault.as_deref() == Some(vault_name)
                || self.role == CallerRole::Admin;
        }
        true
    }

    pub fn is_vault_visible_in_all(&self, vault_name: &str) -> bool {
        if !self.can_access_vault(vault_name) {
            return false;
        }
        if self.private_vault.is_some() && vault_name.eq_ignore_ascii_case("personal") {
            return false;
        }
        true
    }

    pub fn default_vault(&self, global_active: &str) -> String {
        if let Some(ref pv) = self.private_vault {
            return pv.clone();
        }
        if let Some(ref tv) = self.scoped_team_vault {
            return tv.clone();
        }
        global_active.to_string()
    }

    pub fn resolve_vault(&self, raw: Option<&str>, global_active: &str) -> anyhow::Result<String> {
        let resolved = match raw.map(str::trim).filter(|s| !s.is_empty()) {
            None => self.default_vault(global_active),
            Some(v) if v.eq_ignore_ascii_case("personal") => {
                if let Some(ref pv) = self.private_vault {
                    pv.clone()
                } else {
                    "personal".to_string()
                }
            }
            Some(v) if v.eq_ignore_ascii_case("team") => {
                if let Some(ref tv) = self.scoped_team_vault {
                    tv.clone()
                } else {
                    anyhow::bail!("No team scope configured on this MCP connection (use /mcp?team=<name>)");
                }
            }
            Some(v) => sanitize_vault_name(v)?,
        };

        if !self.can_access_vault(&resolved) {
            anyhow::bail!(
                "Access denied: caller '{}' is not authorized to access vault '{}'",
                self.caller.user_id,
                resolved
            );
        }
        Ok(resolved)
    }
}

/// Output of processing a JSON-RPC payload (single message or batch).
pub struct HandleOutcome {
    pub body: Option<Value>,
    pub new_session_id: Option<String>,
}

pub async fn handle_jsonrpc_payload(
    state: &McpState,
    req_ctx: &McpRequestContext,
    payload: Value,
    existing_session_id: Option<&str>,
) -> HandleOutcome {
    match payload {
        Value::Array(items) => {
            let mut responses = Vec::new();
            let mut minted_sid = None;
            for item in items {
                let single = handle_single(state, req_ctx, item, existing_session_id).await;
                if single.new_session_id.is_some() {
                    minted_sid = single.new_session_id;
                }
                if let Some(resp) = single.body {
                    responses.push(resp);
                }
            }
            HandleOutcome {
                body: if responses.is_empty() {
                    None
                } else {
                    Some(Value::Array(responses))
                },
                new_session_id: minted_sid,
            }
        }
        other => handle_single(state, req_ctx, other, existing_session_id).await,
    }
}

async fn handle_single(
    state: &McpState,
    req_ctx: &McpRequestContext,
    val: Value,
    existing_session_id: Option<&str>,
) -> HandleOutcome {
    let req: JsonRpcReq = match serde_json::from_value(val) {
        Ok(r) => r,
        Err(err) => {
            return HandleOutcome {
                body: Some(JsonRpcResp::err(Value::Null, -32600, format!("Invalid JSON-RPC request: {err}"))),
                new_session_id: None,
            };
        }
    };

    // Notifications carry no `id`
    let Some(id) = req.id else {
        return HandleOutcome {
            body: None,
            new_session_id: None,
        };
    };

    let mut new_session_id = None;
    let body = match req.method.as_str() {
        "initialize" => {
            let requested = req
                .params
                .get("protocolVersion")
                .and_then(|v| v.as_str())
                .unwrap_or("2026-07-28");
            let negotiated = if SUPPORTED_PROTOCOL_VERSIONS.contains(&requested) {
                requested
            } else {
                "2026-07-28"
            };
            if existing_session_id.is_none() {
                let sid = uuid::Uuid::new_v4().to_string();
                state.register_session(sid.clone()).await;
                new_session_id = Some(sid);
            }
            JsonRpcResp::ok(
                id,
                json!({
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": { "listChanged": false },
                        "prompts": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "brainrust",
                        "version": env!("CARGO_PKG_VERSION")
                    },
                    "instructions": SERVER_INSTRUCTIONS
                }),
            )
        }
        "ping" => JsonRpcResp::ok(id, json!({})),
        "tools/list" => JsonRpcResp::ok(id, json!({ "tools": tool_definitions() })),
        "tools/call" => handle_tool_call(state, req_ctx, id, req.params).await,
        "prompts/list" => JsonRpcResp::ok(
            id,
            json!({
                "prompts": [
                    {
                        "name": "brainrust",
                        "description": "BrainRust memory control card and inline commands (/brainrust)",
                        "arguments": [
                            {
                                "name": "command",
                                "description": "Optional inline command: status | vaults | history | undo [id] | pin <id> | archive <id> | forget <id> | egress local|open | lock_now",
                                "required": false
                            }
                        ]
                    }
                ]
            }),
        ),
        "prompts/get" => handle_prompt_get(state, req_ctx, id, req.params).await,
        other => JsonRpcResp::err(id, -32601, format!("Method not found: {other}")),
    };

    HandleOutcome {
        body: Some(body),
        new_session_id,
    }
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "search_memory",
            "description": "Search BrainRust encrypted hot working memory using hybrid vector + BM25 + cross-encoder reranking. Returns active human overrides first, followed by chronological verified chunks.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Natural language query, exact hostname, error code, or identifier." },
                    "project": { "type": "string", "description": "Optional project scope filter." },
                    "vault": { "type": "string", "description": "Vault name (`personal`, `shared`, custom name, or `'all'`). When omitted, searches both the active vault and `shared`." },
                    "top_k": { "type": "integer", "minimum": 1, "maximum": 20, "default": 8 }
                },
                "required": ["query"]
            }
        },
        {
            "name": "search_archive",
            "description": "Deep lookup across permanent Cold Archive records and ingested Read-Only Reference Vaults (exact figures, resolved tickets, manuals, codebases).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Exact query, invoice/case reference, symbol, or topic." },
                    "project": { "type": "string", "description": "Optional project/corpus filter." },
                    "vault": { "type": "string", "description": "Vault name or 'all' (defaults to 'all')." },
                    "top_k": { "type": "integer", "minimum": 1, "maximum": 25, "default": 10 }
                },
                "required": ["query"]
            }
        },
        {
            "name": "stage_note",
            "description": "Sanitize, timestamp-stamp, chunk, and store a verified decision, configuration, or preference into encrypted BrainRust memory. Route public/team notes to `vault: \"shared\"` and private notes to `vault: \"personal\"`. Direct users to save passwords/API keys in the Local Web GUI (`/?tab=breakglass`) so secrets never touch chat logs; only stage into `vault: \"breakglass\"` from chat if already pasted and explicitly requested.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "content": { "type": "string", "description": "Verbatim decision, command, troubleshooting result, or preference to encrypt and store." },
                    "project": { "type": "string", "description": "Project scope (defaults to 'default')." },
                    "trust_tier": { "type": "string", "enum": ["user_stated", "tool_verified", "agent_inferred"], "default": "user_stated" },
                    "temperature": { "type": "string", "enum": ["hot", "cold"], "default": "hot" },
                    "evidence": { "type": "string", "description": "Optional supporting evidence or tool output used for local certainty gating." },
                    "vault": { "type": "string", "description": "Target vault name (`personal`, `shared`, `breakglass`, or custom vault; defaults to active vault)." }
                },
                "required": ["content"]
            }
        },
        {
            "name": "record_human_correction",
            "description": "Record an immutable human override whenever the user corrects a fact, config, IP, or past assumption, tombstoning stale conflicting chunks (reversible via undo).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "wrong_fact": { "type": "string", "description": "The obsolete or incorrect claim being superseded." },
                    "corrected_fact": { "type": "string", "description": "The user's explicit corrected ground truth." },
                    "project": { "type": "string", "description": "Project scope (defaults to 'default')." },
                    "vault": { "type": "string", "description": "Target vault name (defaults to active vault)." }
                },
                "required": ["wrong_fact", "corrected_fact"]
            }
        },
        {
            "name": "verify_claim",
            "description": "Check whether a claim is directly supported by stored vault evidence using local token certainty (when configured) or reranker evidence matching. Returns VERIFIED, UNCERTAIN, or UNSUPPORTED.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "claim": { "type": "string", "description": "Statement, number, config, or answer to verify against stored evidence." },
                    "project": { "type": "string", "description": "Optional project scope filter when searching vault evidence." },
                    "vault": { "type": "string", "description": "Vault name or 'all' (defaults to active vault)." },
                    "evidence": { "type": "string", "description": "Optional explicit evidence text to check against instead of searching the vault." }
                },
                "required": ["claim"]
            }
        },
        {
            "name": "search_breakglass",
            "description": "Search the locked sensitive Break-Glass Vault (`breakglass`). Locked by default: returns a secure localhost unlock URL and CLI command for explicit human approval before releasing decrypted records.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Sensitive case, legal, patient, or exact financial lookup query." },
                    "project": { "type": "string", "description": "Optional project scope filter." },
                    "vault": { "type": "string", "description": "Break-glass vault name (defaults to 'breakglass').", "default": "breakglass" },
                    "top_k": { "type": "integer", "minimum": 1, "maximum": 20, "default": 6 }
                },
                "required": ["query"]
            }
        },
        {
            "name": "brainrust_control",
            "description": "Power-user control card, plain-English help guide, & vault/config operations (equivalent to /brainrust): show plain-English capabilities guide (`help`), inspect status & Web GUI URL (`status`), switch active default vault, toggle Break-Glass secret storage, view mutation history, undo mistaken corrections/writes, pin/archive/forget chunks, toggle egress lock, or revoke break-glass leases (`lock_now`).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["help", "status", "vaults", "history", "undo", "pin", "archive", "forget", "set_egress", "set_active_vault", "set_breakglass_secrets", "proposals", "approve_proposal", "reject_proposal", "set_write_policy", "set_read_policy", "lock_now"], "default": "status" },
                    "target_id": { "type": "string", "description": "Chunk ID (mem:xxxx) for pin/archive/forget, or transaction/override ID (tx:xxxx, ovr:xxxx, or 'last') for undo." },
                    "vault": { "type": "string", "description": "Target vault name (defaults to active vault)." },
                    "value": { "type": "string", "description": "For set_egress: 'local' or 'open'. For set_active_vault: vault name (e.g. 'personal' or 'shared'). For set_breakglass_secrets: 'on'/'true' or 'off'/'false'." }
                }
            }
        }
    ])
}

struct ToolOutcome {
    text: String,
    meta: Option<Value>,
}

impl ToolOutcome {
    fn text(text: String) -> Self {
        Self { text, meta: None }
    }
}

async fn handle_tool_call(
    state: &McpState,
    req_ctx: &McpRequestContext,
    id: Value,
    params: Value,
) -> Value {
    let Some(name) = params.get("name").and_then(|v| v.as_str()) else {
        return JsonRpcResp::err(id, -32602, "Missing tool name");
    };
    let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));

    let res: anyhow::Result<ToolOutcome> = match name {
        "search_memory" => exec_search(state, req_ctx, &args, false).await.map(ToolOutcome::text),
        "search_archive" => exec_search(state, req_ctx, &args, true).await.map(ToolOutcome::text),
        "search_breakglass" => exec_breakglass_search(state, req_ctx, &args).await,
        "stage_note" => exec_stage(state, req_ctx, &args).await.map(ToolOutcome::text),
        "record_human_correction" => exec_correction(state, req_ctx, &args).await.map(ToolOutcome::text),
        "verify_claim" => exec_verify(state, req_ctx, &args).await.map(ToolOutcome::text),
        "brainrust_control" => exec_control(state, req_ctx, &args).await.map(ToolOutcome::text),
        unknown => Err(anyhow::anyhow!("Unknown tool: {unknown}")),
    };

    match res {
        Ok(outcome) => {
            let mut payload = json!({
                "content": [{ "type": "text", "text": outcome.text }],
                "isError": false
            });
            if let Some(meta) = outcome.meta {
                payload.as_object_mut().unwrap().insert("_meta".to_string(), meta);
            }
            JsonRpcResp::ok(id, payload)
        }
        Err(err) => JsonRpcResp::ok(
            id,
            json!({
                "content": [{ "type": "text", "text": format!("Error: {err}") }],
                "isError": true
            }),
        ),
    }
}

async fn exec_search(
    state: &McpState,
    req_ctx: &McpRequestContext,
    args: &Value,
    include_cold: bool,
) -> anyhow::Result<String> {
    let caller = &req_ctx.caller;
    let query = args
        .get("query")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow::anyhow!("Missing required argument 'query'"))?;
    let project = args.get("project").and_then(|v| v.as_str());
    let top_k = args
        .get("top_k")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .unwrap_or(if include_cold { 10 } else { 8 });

    let explicit_vault = args.get("vault").and_then(|v| v.as_str());
    let mut responses = Vec::new();
    let mut blocked_notes = Vec::new();

    if explicit_vault.map(|v| v.eq_ignore_ascii_case("all")).unwrap_or(include_cold) {
        let stats = state.list_all_vault_stats().await?;
        for vs in stats {
            if !req_ctx.is_vault_visible_in_all(&vs.vault_name) {
                continue;
            }
            if vs.vault_kind == VaultKind::BreakGlass && !include_cold {
                continue;
            }
            if vs.read_policy == ReadPolicy::ApprovalRequired && vs.vault_kind != VaultKind::BreakGlass {
                let v_arc = state.get_or_open_vault(&vs.vault_name).await?;
                let guard = v_arc.lock().await;
                if !guard.has_valid_breakglass_lease()? {
                    blocked_notes.push(format!(
                        "Vault '{}' requires read approval (`read_policy = approval_required`); call `search_breakglass(vault=\"{}\")` to request temporary access.",
                        vs.vault_name, vs.vault_name
                    ));
                    continue;
                }
            }
            let v_arc = state.get_or_open_vault(&vs.vault_name).await?;
            let mut guard = v_arc.lock().await;
            match guard
                .search(query, project, include_cold, top_k, caller, &state.models)
                .await
            {
                Ok(r) => responses.push(r),
                Err(e) => {
                    if let Some(VaultError::BreakGlassLocked {
                        vault,
                        matching_hits,
                        ..
                    }) = e.downcast_ref::<VaultError>()
                    {
                        if *matching_hits > 0 {
                            blocked_notes.push(format!(
                                "Break-Glass vault '{vault}' has {matching_hits} locked match(es); call `search_breakglass` to request human unlock."
                            ));
                        }
                    } else if e.downcast_ref::<VaultError>().is_some() {
                        blocked_notes.push(e.to_string());
                    } else {
                        return Err(e);
                    }
                }
            }
        }
    } else if let Some(vault_arg) = explicit_vault {
        let global_active = state.active_vault_name().await;
        let target_vault = req_ctx.resolve_vault(Some(vault_arg), &global_active)?;
        let v_arc = state.get_or_open_vault(&target_vault).await?;
        let mut guard = v_arc.lock().await;
        if guard.read_policy() == ReadPolicy::ApprovalRequired
            && guard.meta().vault_kind != VaultKind::BreakGlass
            && !guard.has_valid_breakglass_lease()?
        {
            anyhow::bail!(
                "Vault '{target_vault}' has read_policy = approval_required and is currently locked. Approve a temporary lease first."
            );
        }
        let r = guard
            .search(query, project, include_cold, top_k, caller, &state.models)
            .await?;
        responses.push(r);
    } else {
        // Default hot search: search user's private/active vault + scoped team vault (if any) + `shared`.
        let global_active = state.active_vault_name().await;
        let primary = req_ctx.default_vault(&global_active);
        let mut targets = vec![primary.clone()];
        if let Some(ref tv) = req_ctx.scoped_team_vault {
            if !targets.iter().any(|t| t.eq_ignore_ascii_case(tv)) {
                targets.push(tv.clone());
            }
        }
        if !targets.iter().any(|t| t.eq_ignore_ascii_case("shared"))
            && BrainRustConfig::vault_path(&state.data_dir, "shared")
                .map(|p| p.exists())
                .unwrap_or(false)
        {
            targets.push("shared".to_string());
        }
        for target_vault in targets {
            let v_arc = state.get_or_open_vault(&target_vault).await?;
            let mut guard = v_arc.lock().await;
            if guard.read_policy() == ReadPolicy::ApprovalRequired
                && guard.meta().vault_kind != VaultKind::BreakGlass
                && !guard.has_valid_breakglass_lease()?
            {
                blocked_notes.push(format!(
                    "Vault '{target_vault}' requires read approval (`read_policy = approval_required`)."
                ));
                continue;
            }
            match guard
                .search(query, project, include_cold, top_k, caller, &state.models)
                .await
            {
                Ok(r) => responses.push(r),
                Err(e) => {
                    if let Some(VaultError::BreakGlassLocked {
                        vault,
                        matching_hits,
                        ..
                    }) = e.downcast_ref::<VaultError>()
                    {
                        blocked_notes.push(format!(
                            "Break-Glass vault '{vault}' is locked ({matching_hits} match(es)); call `search_breakglass`."
                        ));
                    } else if e.downcast_ref::<VaultError>().is_some() {
                        blocked_notes.push(e.to_string());
                    } else {
                        return Err(e);
                    }
                }
            }
        }
    }

    Ok(format_search_markdown(&responses, &blocked_notes))
}

async fn exec_breakglass_search(
    state: &McpState,
    req_ctx: &McpRequestContext,
    args: &Value,
) -> anyhow::Result<ToolOutcome> {
    let caller = &req_ctx.caller;
    let query = args
        .get("query")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow::anyhow!("Missing required argument 'query'"))?;
    let project = args.get("project").and_then(|v| v.as_str());
    let raw_vault = args
        .get("vault")
        .and_then(|v| v.as_str())
        .unwrap_or("breakglass");
    let vault_name = req_ctx.resolve_vault(Some(raw_vault), "breakglass")?;
    let top_k = args
        .get("top_k")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .unwrap_or(6);

    let v_arc = state.get_or_open_vault(&vault_name).await?;
    let mut guard = v_arc.lock().await;
    match guard
        .search(query, project, true, top_k, caller, &state.models)
        .await
    {
        Ok(resp) => Ok(ToolOutcome::text(format_search_markdown(&[resp], &[]))),
        Err(err) => {
            if let Some(VaultError::BreakGlassLocked {
                vault,
                req_id,
                ..
            }) = err.downcast_ref::<VaultError>()
            {
                let port = state.http_port().await;
                let unlock_url = format!("http://127.0.0.1:{port}/unlock/{req_id}");
                let text = format!(
                    "🔒 Break-Glass Vault '{vault}' is LOCKED (contents and match count withheld until human approval).\n\n\
                     Action required by human user:\n\
                     - Open in browser to inspect request & approve a temporary lease: {unlock_url}\n\
                     - Or run in terminal: brainrust unlock {req_id}\n\n\
                     Once approved, re-run search_breakglass."
                );
                let meta = json!({
                    "elicitation": {
                        "mode": "url",
                        "requestId": req_id,
                        "url": unlock_url,
                        "message": format!("Approve temporary Break-Glass access to vault '{vault}'")
                    }
                });
                Ok(ToolOutcome {
                    text,
                    meta: Some(meta),
                })
            } else {
                Err(err)
            }
        }
    }
}

fn format_search_markdown(responses: &[SearchResponse], blocked_notes: &[String]) -> String {
    let mut out = String::new();
    let mut total_overrides = 0usize;
    let mut total_chunks = 0usize;

    for r in responses {
        if !r.overrides.is_empty() {
            out.push_str(&format!("### Verified Human Overrides (vault: `{}`)\n", r.vault));
            for ov in &r.overrides {
                total_overrides += 1;
                out.push_str(&format!(
                    "- **[{} | project:`{}`]** {} _(supersedes: {})_\n",
                    ov.override_id, ov.project_id, ov.corrected_fact, ov.wrong_claim
                ));
            }
            out.push('\n');
        }
    }

    for r in responses {
        if !r.chunks.is_empty() {
            out.push_str(&format!("### Retrieved Memory (vault: `{}`, oldest-to-newest)\n", r.vault));
            for c in &r.chunks {
                total_chunks += 1;
                let source_tag = match (&c.source_file, &c.source_span) {
                    (Some(f), Some(sp)) => format!(" | {f}:{sp}"),
                    (Some(f), None) => format!(" | {f}"),
                    _ => String::new(),
                };
                out.push_str(&format!(
                    "- `[{} | {} | {} | {}{}]`\n  {}\n",
                    c.chunk_id,
                    c.created_at,
                    c.agent_id,
                    c.trust_tier.as_str(),
                    source_tag,
                    c.verbatim_text
                ));
            }
            out.push('\n');
        }
    }

    if total_overrides == 0 && total_chunks == 0 {
        out.push_str("No matching memories found.\n");
    }
    if !blocked_notes.is_empty() {
        out.push_str("### Egress Notices\n");
        for note in blocked_notes {
            out.push_str(&format!("- {note}\n"));
        }
    }
    if total_overrides > 0 || total_chunks > 0 {
        out.push_str(AGENT_DISCOVERY_HINT);
    }
    out
}

async fn exec_stage(
    state: &McpState,
    req_ctx: &McpRequestContext,
    args: &Value,
) -> anyhow::Result<String> {
    let caller = &req_ctx.caller;
    let content = args
        .get("content")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow::anyhow!("Missing required argument 'content'"))?;
    let project = args
        .get("project")
        .and_then(|v| v.as_str())
        .unwrap_or("default");
    let tier = args
        .get("trust_tier")
        .and_then(|v| v.as_str())
        .map(TrustTier::from_input)
        .unwrap_or(TrustTier::TierA);
    let temp = args
        .get("temperature")
        .and_then(|v| v.as_str())
        .map(Temperature::from_str_lossy)
        .unwrap_or(Temperature::Hot);
    let evidence = args.get("evidence").and_then(|v| v.as_str());
    let global_active = state.active_vault_name().await;
    let vault_name = req_ctx.resolve_vault(args.get("vault").and_then(|v| v.as_str()), &global_active)?;

    let ctx = ChunkContext {
        project_id: project.to_string(),
        user_id: caller.user_id.clone(),
        agent_id: caller.agent_id.clone(),
        trust_tier: tier,
        temperature: temp,
        timestamp_utc: Utc::now(),
        ..Default::default()
    };

    let v_arc = state.get_or_open_vault(&vault_name).await?;
    let mut guard = v_arc.lock().await;

    if req_ctx.role != CallerRole::Admin {
        match guard.write_policy() {
            WritePolicy::AdminOnly => {
                anyhow::bail!(
                    "Vault '{vault_name}' has write_policy = admin_only; only administrators can write to it."
                );
            }
            WritePolicy::Propose => {
                let prop = guard.create_proposal(
                    &NewProposal {
                        action: "stage_note".to_string(),
                        project_id: project.to_string(),
                        content: content.to_string(),
                        wrong_fact: None,
                        trust_tier: tier.as_str().to_string(),
                        temperature: temp.as_str().to_string(),
                    },
                    caller,
                )?;
                return Ok(format!(
                    "Submitted proposal `{}` to vault `{}` (project `{}`) for Admin approval (status: pending). An administrator can approve it in the BrainRust Web GUI or via `brainrust_control(action=\"approve_proposal\", target_id=\"{}\", vault=\"{}\")`.{}",
                    prop.prop_id, vault_name, project, prop.prop_id, vault_name, AGENT_DISCOVERY_HINT
                ));
            }
            WritePolicy::Open => {}
        }
    }

    let outcome = guard
        .stage_note_verified(
            content,
            &ctx,
            evidence,
            state.verifier.as_deref(),
            caller,
            &state.models,
        )
        .await?;

    let tx_str = outcome.tx_id.as_deref().unwrap_or("none");
    let ver_note = outcome
        .verification
        .as_ref()
        .map(|v| format!("\nVerification: {}", v.plain_summary))
        .unwrap_or_default();

    Ok(format!(
        "Staged {} chunk(s) into vault `{}` (tx `{}`, project `{}`, tier `{}`, temp `{}`): {}{}{}",
        outcome.chunk_ids.len(),
        vault_name,
        tx_str,
        project,
        outcome.effective_tier.as_str(),
        outcome.effective_temperature.as_str(),
        outcome.chunk_ids.join(", "),
        ver_note,
        AGENT_DISCOVERY_HINT
    ))
}

async fn exec_correction(
    state: &McpState,
    req_ctx: &McpRequestContext,
    args: &Value,
) -> anyhow::Result<String> {
    let caller = &req_ctx.caller;
    let wrong_fact = args
        .get("wrong_fact")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow::anyhow!("Missing required argument 'wrong_fact'"))?;
    let corrected_fact = args
        .get("corrected_fact")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow::anyhow!("Missing required argument 'corrected_fact'"))?;
    let project = args
        .get("project")
        .and_then(|v| v.as_str())
        .unwrap_or("default");
    let global_active = state.active_vault_name().await;
    let vault_name = req_ctx.resolve_vault(args.get("vault").and_then(|v| v.as_str()), &global_active)?;

    let v_arc = state.get_or_open_vault(&vault_name).await?;
    let mut guard = v_arc.lock().await;

    if req_ctx.role != CallerRole::Admin {
        match guard.write_policy() {
            WritePolicy::AdminOnly => {
                anyhow::bail!(
                    "Vault '{vault_name}' has write_policy = admin_only; only administrators can record corrections."
                );
            }
            WritePolicy::Propose => {
                let prop = guard.create_proposal(
                    &NewProposal {
                        action: "record_human_correction".to_string(),
                        project_id: project.to_string(),
                        content: corrected_fact.to_string(),
                        wrong_fact: Some(wrong_fact.to_string()),
                        trust_tier: "tier_a".to_string(),
                        temperature: "hot".to_string(),
                    },
                    caller,
                )?;
                return Ok(format!(
                    "Submitted correction proposal `{}` to vault `{}` (project `{}`) for Admin approval (status: pending). An administrator can approve it in the BrainRust Web GUI or via `brainrust_control(action=\"approve_proposal\", target_id=\"{}\", vault=\"{}\")`.{}",
                    prop.prop_id, vault_name, project, prop.prop_id, vault_name, AGENT_DISCOVERY_HINT
                ));
            }
            WritePolicy::Open => {}
        }
    }

    let corr = guard
        .record_human_correction(wrong_fact, corrected_fact, project, caller, &state.models)
        .await?;

    Ok(format!(
        "Recorded human override `{}` (tx `{}`) in vault `{}` (project `{}`). Tombstoned {} conflicting chunk(s). (To revert if mistaken: `/brainrust undo {}`){}",
        corr.override_id,
        corr.tx_id,
        vault_name,
        project,
        corr.tombstoned_chunk_ids.len(),
        corr.tx_id,
        AGENT_DISCOVERY_HINT
    ))
}

async fn exec_verify(
    state: &McpState,
    req_ctx: &McpRequestContext,
    args: &Value,
) -> anyhow::Result<String> {
    let caller = &req_ctx.caller;
    let claim = args
        .get("claim")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow::anyhow!("Missing required argument 'claim'"))?;
    let project = args.get("project").and_then(|v| v.as_str());
    let explicit_evidence = args.get("evidence").and_then(|v| v.as_str());
    let global_active = state.active_vault_name().await;
    let raw_vault = args.get("vault").and_then(|v| v.as_str());

    let mut evidence_chunks = Vec::new();
    let mut cited_lines = Vec::new();

    if let Some(ev) = explicit_evidence {
        evidence_chunks.push(ev.to_string());
    } else {
        let vault_names = if raw_vault.is_some_and(|v| v.eq_ignore_ascii_case("all")) {
            state
                .list_all_vault_stats()
                .await?
                .into_iter()
                .filter(|s| req_ctx.is_vault_visible_in_all(&s.vault_name))
                .map(|s| s.vault_name)
                .collect()
        } else {
            vec![req_ctx.resolve_vault(raw_vault, &global_active)?]
        };

        for vname in vault_names {
            let v_arc = state.get_or_open_vault(&vname).await?;
            let mut guard = v_arc.lock().await;
            if let Ok(res) = guard
                .search(claim, project, true, 5, caller, &state.models)
                .await
            {
                for ov in &res.overrides {
                    let line = format!("Override [{}]: {}", ov.override_id, ov.corrected_fact);
                    evidence_chunks.push(line.clone());
                    cited_lines.push(format!("- `{}`: {}", ov.override_id, ov.corrected_fact));
                }
                for ch in &res.chunks {
                    evidence_chunks.push(ch.verbatim_text.clone());
                    cited_lines.push(format!("- `[{} | {}]` {}", ch.chunk_id, ch.created_at, ch.verbatim_text));
                }
            }
        }
    }

    let report = if let Some(verifier) = &state.verifier {
        let joined_ev = if evidence_chunks.is_empty() {
            "(no supporting vault evidence found)".to_string()
        } else {
            evidence_chunks.join("\n---\n")
        };
        match verifier.verify_claim(claim, &joined_ev).await {
            Ok(r) => r,
            Err(_) => evaluate_with_reranker_fallback(claim, &evidence_chunks, &state.models).await?,
        }
    } else {
        evaluate_with_reranker_fallback(claim, &evidence_chunks, &state.models).await?
    };

    let mut out = format!(
        "### Claim Verification: **{}**\n{}\n",
        report.verdict.as_label(),
        report.plain_summary
    );
    if !cited_lines.is_empty() {
        out.push_str("\n**Evidence Checked:**\n");
        for line in cited_lines.iter().take(6) {
            out.push_str(line);
            out.push('\n');
        }
    }
    Ok(out)
}

async fn exec_control(
    state: &McpState,
    req_ctx: &McpRequestContext,
    args: &Value,
) -> anyhow::Result<String> {
    let caller = &req_ctx.caller;
    let action = args
        .get("action")
        .and_then(|v| v.as_str())
        .unwrap_or("status");
    let global_active = state.active_vault_name().await;
    let vault_name = req_ctx.resolve_vault(args.get("vault").and_then(|v| v.as_str()), &global_active)?;

    match action {
        "help" => render_help_guide(state, caller).await,
        "status" | "vaults" => render_control_card(state, req_ctx).await,
        "history" => {
            let v_arc = state.get_or_open_vault(&vault_name).await?;
            let guard = v_arc.lock().await;
            let entries = guard.list_mutations(12)?;
            if entries.is_empty() {
                return Ok(format!("No recorded mutations yet in vault `{vault_name}`."));
            }
            let mut out = format!(
                "### Mutation History (vault: `{vault_name}`)\n\
                 | Tx ID | Action | Status | When | Summary |\n\
                 |---|---|---|---|---|\n"
            );
            for m in entries {
                let status = if m.undone { "undone" } else { "active" };
                out.push_str(&format!(
                    "| `{}` | {} | {} | {} | {} |\n",
                    m.tx_id, m.action, status, m.created_at, m.summary
                ));
            }
            out.push_str("\nUse `/brainrust undo` or `brainrust_control(action=\"undo\", target_id=\"tx:...\")` to revert.");
            Ok(out)
        }
        "undo" => {
            let target = args.get("target_id").and_then(|v| v.as_str());
            let v_arc = state.get_or_open_vault(&vault_name).await?;
            let mut guard = v_arc.lock().await;
            let res = guard.undo_mutation(target, caller)?;
            Ok(format!(
                "Reverted `{}` (`{}`) in vault `{}`: deactivated {} override(s), revived {} tombstoned chunk(s), retired {} created chunk(s), restored {} state snapshot(s).",
                res.tx_id,
                res.original_action,
                vault_name,
                res.deactivated_overrides,
                res.revived_chunks,
                res.tombstoned_created_chunks,
                res.restored_states
            ))
        }
        "pin" => {
            let cid = args
                .get("target_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("Missing target_id for pin"))?;
            let v_arc = state.get_or_open_vault(&vault_name).await?;
            let guard = v_arc.lock().await;
            let count = guard.pin_chunk(cid, caller)?;
            Ok(format!("Pinned `{cid}` as Tier A hot memory in `{vault_name}` (updated {count} row)."))
        }
        "archive" => {
            let cid = args
                .get("target_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("Missing target_id for archive"))?;
            let v_arc = state.get_or_open_vault(&vault_name).await?;
            let guard = v_arc.lock().await;
            let count = guard.archive_chunk(cid, caller)?;
            Ok(format!("Moved `{cid}` to Cold Archive in `{vault_name}` (updated {count} row)."))
        }
        "forget" => {
            let cid = args
                .get("target_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("Missing target_id for forget"))?;
            let v_arc = state.get_or_open_vault(&vault_name).await?;
            let guard = v_arc.lock().await;
            guard.tombstone_chunk(cid, "user_forget_command", caller)?;
            Ok(format!("Tombstoned `{cid}` in `{vault_name}`. It will no longer appear in retrievals."))
        }
        "set_egress" => {
            if req_ctx.role != CallerRole::Admin
                && req_ctx.private_vault.as_deref() != Some(vault_name.as_str())
            {
                anyhow::bail!("Only administrators can change egress policy on shared/team vaults.");
            }
            let val = args
                .get("value")
                .and_then(|v| v.as_str())
                .unwrap_or("local");
            let lock_local = matches!(val.to_ascii_lowercase().as_str(), "local" | "true" | "lock");
            let v_arc = state.get_or_open_vault(&vault_name).await?;
            let mut guard = v_arc.lock().await;
            guard.set_local_inference_only(lock_local)?;
            Ok(format!(
                "Set `local_inference_only = {lock_local}` on vault `{vault_name}`."
            ))
        }
        "set_active_vault" => {
            if req_ctx.private_vault.is_some() && req_ctx.role != CallerRole::Admin {
                anyhow::bail!(
                    "In multi-user LDAP mode, your private vault is automatically `{}`. Pass `vault` explicitly on tool calls to target `shared` or your team vault.",
                    req_ctx.private_vault.as_deref().unwrap_or("personal")
                );
            }
            let target = args
                .get("value")
                .or_else(|| args.get("vault"))
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("Missing vault name in 'value' or 'vault'"))?;
            let clean = sanitize_vault_name(target)?;
            state.set_active_vault(&clean).await?;
            Ok(format!("Switched default active vault to `{clean}`."))
        }
        "set_breakglass_secrets" => {
            if req_ctx.role != CallerRole::Admin {
                anyhow::bail!("Only administrators can modify Break-Glass secret storage policy.");
            }
            let val = args
                .get("value")
                .and_then(|v| v.as_str())
                .unwrap_or("on");
            let enabled = matches!(
                val.to_ascii_lowercase().as_str(),
                "on" | "true" | "yes" | "enable" | "enabled" | "1"
            );
            state.set_breakglass_secrets(enabled).await?;
            Ok(format!(
                "Set `allow_breakglass_secrets = {enabled}` for Break-Glass vaults."
            ))
        }
        "proposals" => {
            let target_v = args
                .get("vault")
                .and_then(|v| v.as_str())
                .map(|v| req_ctx.resolve_vault(Some(v), "shared"))
                .transpose()?
                .unwrap_or_else(|| "shared".to_string());
            let v_arc = state.get_or_open_vault(&target_v).await?;
            let guard = v_arc.lock().await;
            let list = guard.list_proposals(Some("pending"), 25)?;
            if list.is_empty() {
                return Ok(format!("No pending knowledge proposals in vault `{target_v}`."));
            }
            let mut out = format!(
                "### Pending Knowledge Proposals (vault: `{target_v}`)\n\
                 | Prop ID | Proposer | Action | Project | Content |\n\
                 |---|---|---|---|---|\n"
            );
            for p in list {
                let preview: String = p.content.chars().take(80).collect();
                out.push_str(&format!(
                    "| `{}` | {} | {} | `{}` | {} |\n",
                    p.prop_id, p.proposer_user_id, p.action, p.project_id, preview
                ));
            }
            out.push_str("\nAdmins: approve with `brainrust_control(action=\"approve_proposal\", target_id=\"prop:...\", vault=\"...\")` or in the BrainRust Web GUI.");
            Ok(out)
        }
        "approve_proposal" => {
            if req_ctx.role != CallerRole::Admin {
                anyhow::bail!("Only administrators can approve knowledge proposals.");
            }
            let prop_id = args
                .get("target_id")
                .or_else(|| args.get("value"))
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("Missing target_id (prop:...) for approve_proposal"))?;
            let target_v = args
                .get("vault")
                .and_then(|v| v.as_str())
                .map(|v| req_ctx.resolve_vault(Some(v), "shared"))
                .transpose()?
                .unwrap_or_else(|| "shared".to_string());
            let v_arc = state.get_or_open_vault(&target_v).await?;
            let mut guard = v_arc.lock().await;
            let res = guard
                .approve_proposal(prop_id, args.get("value").and_then(|v| v.as_str()), caller, &state.models)
                .await?;
            Ok(format!(
                "Approved proposal `{}` in `{target_v}` (committed tx `{}`).",
                res.proposal.prop_id,
                res.committed_tx_id.as_deref().unwrap_or("none")
            ))
        }
        "reject_proposal" => {
            if req_ctx.role != CallerRole::Admin {
                anyhow::bail!("Only administrators can reject knowledge proposals.");
            }
            let prop_id = args
                .get("target_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("Missing target_id (prop:...) for reject_proposal"))?;
            let target_v = args
                .get("vault")
                .and_then(|v| v.as_str())
                .map(|v| req_ctx.resolve_vault(Some(v), "shared"))
                .transpose()?
                .unwrap_or_else(|| "shared".to_string());
            let v_arc = state.get_or_open_vault(&target_v).await?;
            let guard = v_arc.lock().await;
            let p = guard.reject_proposal(prop_id, args.get("value").and_then(|v| v.as_str()), caller)?;
            Ok(format!("Rejected proposal `{}` in `{target_v}`.", p.prop_id))
        }
        "set_write_policy" => {
            if req_ctx.role != CallerRole::Admin
                && req_ctx.private_vault.as_deref() != Some(vault_name.as_str())
            {
                anyhow::bail!("Only administrators can change write_policy on shared/team vaults.");
            }
            let val = args.get("value").and_then(|v| v.as_str()).unwrap_or("open");
            let policy = WritePolicy::from_str_lossy(val);
            let v_arc = state.get_or_open_vault(&vault_name).await?;
            let guard = v_arc.lock().await;
            guard.set_write_policy(policy, caller)?;
            Ok(format!("Set `write_policy = {}` on vault `{vault_name}`.", policy.as_str()))
        }
        "set_read_policy" => {
            if req_ctx.role != CallerRole::Admin
                && req_ctx.private_vault.as_deref() != Some(vault_name.as_str())
            {
                anyhow::bail!("Only administrators can change read_policy on shared/team vaults.");
            }
            let val = args.get("value").and_then(|v| v.as_str()).unwrap_or("open");
            let policy = ReadPolicy::from_str_lossy(val);
            let v_arc = state.get_or_open_vault(&vault_name).await?;
            let guard = v_arc.lock().await;
            guard.set_read_policy(policy, caller)?;
            Ok(format!("Set `read_policy = {}` on vault `{vault_name}`.", policy.as_str()))
        }
        "lock_now" => {
            let stats = state.list_all_vault_stats().await?;
            let mut revoked_total = 0usize;
            for vs in stats {
                if vs.vault_kind == VaultKind::BreakGlass {
                    let v_arc = state.get_or_open_vault(&vs.vault_name).await?;
                    let mut guard = v_arc.lock().await;
                    revoked_total += guard.revoke_all_breakglass_leases(&caller.user_id)?;
                }
            }
            Ok(format!(
                "Locked all Break-Glass vaults immediately (revoked {revoked_total} active lease(s))."
            ))
        }
        other => Err(anyhow::anyhow!("Unknown control action: {other}")),
    }
}

async fn render_control_card(state: &McpState, req_ctx: &McpRequestContext) -> anyhow::Result<String> {
    let caller = &req_ctx.caller;
    let cfg = state.config.read().await.clone();
    let active = req_ctx.default_vault(&cfg.active_vault);
    let stats: Vec<_> = state
        .list_all_vault_stats()
        .await?
        .into_iter()
        .filter(|s| req_ctx.is_vault_visible_in_all(&s.vault_name))
        .collect();
    let mut out = format!(
        "## BrainRust Memory Control (`/brainrust`)\n\
         - **Active Vault**: `{active}`\n\
         - **Break-Glass Secret Storage**: `{}`\n\
         - **Local Web GUI & Settings**: `http://127.0.0.1:{}/`\n\
         - **Caller**: agent=`{}` user=`{}` role=`{}` locality=`{}`{}\n\n\
         | Vault | Kind | Write | Read | Local-Only | Hot | Cold | Pending Proposals |\n\
         |---|---|---|---|---|---|---|---|\n",
        cfg.allow_breakglass_secrets,
        cfg.http_port,
        caller.agent_id,
        caller.user_id,
        req_ctx.role.as_str(),
        caller.inference_locality.as_str(),
        req_ctx
            .scoped_team_vault
            .as_deref()
            .map(|t| format!(" team=`{t}`"))
            .unwrap_or_default()
    );
    for s in stats {
        out.push_str(&format!(
            "| `{}` | {} | {} | {} | {} | {} | {} | {} |\n",
            s.vault_name,
            s.vault_kind.as_str(),
            s.write_policy.as_str(),
            s.read_policy.as_str(),
            s.local_inference_only,
            s.active_hot_chunks,
            s.active_cold_chunks,
            s.pending_proposals
        ));
    }
    out.push_str(
        "\n**Inline commands via `brainrust_control` or `/brainrust <command>`**:\n\
         - `help` — Plain-English BrainRust user & capability guide for this live instance\n\
         - `vault <personal|shared|...>` — Switch the default active vault\n\
         - `secrets on | off` — Allow or block password/secret storage inside `breakglass`\n\
         - `history` — View recent reversible transactions (`tx:...` / `ovr:...`)\n\
         - `undo [last | tx:... | ovr:...]` — Revert a mistaken correction, forget, archive, or stage\n\
         - `pin <chunk_id>` — Promote chunk to Tier A hot memory\n\
         - `archive <chunk_id>` — Move chunk to permanent Cold Archive\n\
         - `forget <chunk_id>` — Tombstone chunk immediately\n\
         - `egress local | open` — Toggle `local_inference_only` on active vault\n\
         - `lock_now` — Revoke all active Break-Glass leases immediately\n",
    );
    Ok(out)
}

async fn render_help_guide(state: &McpState, caller: &CallerContext) -> anyhow::Result<String> {
    let cfg = state.config.read().await.clone();
    let stats = state.list_all_vault_stats().await?;
    let vault_names: Vec<String> = stats
        .iter()
        .map(|s| format!("`{}` ({})", s.vault_name, s.vault_kind.as_str()))
        .collect();
    let gui_base = format!("http://127.0.0.1:{}/", cfg.http_port);
    let bg_url = format!("http://127.0.0.1:{}/?tab=breakglass", cfg.http_port);
    let settings_url = format!("http://127.0.0.1:{}/?tab=settings", cfg.http_port);

    Ok(format!(
        "## What BrainRust Is & How to Use This Instance\n\
         BrainRust is your local, AES-256-GCM encrypted AI notebook and memory layer. Your assistant searches stored notes before guessing, writes down important decisions, and pins your corrections to the top across every conversation.\n\n\
         ### Your Live Setup\n\
         - **Default Active Vault**: `{active}` (automatic searches check both `{active}` and `shared`)\n\
         - **Available Vaults**: {vaults}\n\
         - **Local Web GUI**: {gui_base} (Settings tab: {settings_url})\n\
         - **Direct Encrypted Break-Glass Entry**: {bg_url}\n\
         - **Current Caller**: agent=`{agent}` user=`{user}` locality=`{locality}`\n\n\
         ### Day-to-Day Commands (Just Talk Naturally)\n\
         1. **Ask questions normally**: The assistant calls `search_memory` (or `search_archive` for cold history & ingested manuals).\n\
         2. **Remember things on purpose**: Say *\"Remember in my personal vault...\"* or *\"Save to shared: ...\"* (`stage_note`).\n\
         3. **Correct the AI permanently**: Say *\"Actually that's wrong, it's ...\"* (`record_human_correction` puts your override first and retires stale notes).\n\
         4. **Lossless Undo**: Realized your correction was wrong or deleted something by mistake? Say *\"Undo the last BrainRust change\"* or type `/brainrust undo`.\n\
         5. **Verify high-stakes claims**: Ask the assistant to run `verify_claim` before relying on exact numbers or commands.\n\
         6. **Ingest folders, PDFs & docs**: Run `brainrust ingest <folder> --vault team_docs --local-only` from terminal.\n\n\
         ### Sensitive Notes & Emergency Credentials (Important!)\n\
         - BrainRust is an **AI memory engine, not a full password manager** like Bitwarden or 1Password.\n\
         - Standard vaults (`personal` / `shared`) block raw passwords and API keys. And typing secrets into chat leaves them inside your chat app's history.\n\
         - **Recommended way to save an emergency credential or sensitive record**: Open **{bg_url}** directly on `localhost` and enter it in the **Break-Glass Vault** form — it encrypts straight into `breakglass.brvault` without Open WebUI or any LLM ever seeing it.\n\
         - When an AI later needs it via `search_breakglass`, `breakglass` stays **LOCKED** (withholding both contents and match count) until you click the 1-use or 5-minute approval link, and `/brainrust lock_now` revokes all leases immediately.\n",
        active = cfg.active_vault,
        vaults = if vault_names.is_empty() {
            "none yet".to_string()
        } else {
            vault_names.join(", ")
        },
        agent = caller.agent_id,
        user = caller.user_id,
        locality = caller.inference_locality.as_str()
    ))
}

async fn handle_prompt_get(
    state: &McpState,
    req_ctx: &McpRequestContext,
    id: Value,
    params: Value,
) -> Value {
    let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
    if name != "brainrust" {
        return JsonRpcResp::err(id, -32602, format!("Unknown prompt: {name}"));
    }

    let cmd_str = params
        .get("arguments")
        .and_then(|a| a.get("command"))
        .and_then(|v| v.as_str())
        .unwrap_or("status")
        .trim();

    let parts: Vec<&str> = cmd_str.split_whitespace().collect();
    let args = match parts.as_slice() {
        [] | ["status"] | ["vaults"] => json!({ "action": "status" }),
        ["help"] => json!({ "action": "help" }),
        ["history"] => json!({ "action": "history" }),
        ["undo"] => json!({ "action": "undo", "target_id": "last" }),
        ["undo", target] => json!({ "action": "undo", "target_id": target }),
        ["pin", cid] => json!({ "action": "pin", "target_id": cid }),
        ["archive", cid] => json!({ "action": "archive", "target_id": cid }),
        ["forget", cid] => json!({ "action": "forget", "target_id": cid }),
        ["egress", val] => json!({ "action": "set_egress", "value": val }),
        ["vault", name] | ["use", name] => json!({ "action": "set_active_vault", "value": name }),
        ["secrets", val] => json!({ "action": "set_breakglass_secrets", "value": val }),
        ["proposals"] => json!({ "action": "proposals" }),
        ["approve", prop_id] | ["approve_proposal", prop_id] => {
            json!({ "action": "approve_proposal", "target_id": prop_id })
        }
        ["reject", prop_id] | ["reject_proposal", prop_id] => {
            json!({ "action": "reject_proposal", "target_id": prop_id })
        }
        ["lock_now"] | ["lock-now"] => json!({ "action": "lock_now" }),
        _ => json!({ "action": "status" }),
    };

    match exec_control(state, req_ctx, &args).await {
        Ok(card) => JsonRpcResp::ok(
            id,
            json!({
                "description": "BrainRust memory control card",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": card
                        }
                    }
                ]
            }),
        ),
        Err(err) => JsonRpcResp::err(id, -32000, err.to_string()),
    }
}
