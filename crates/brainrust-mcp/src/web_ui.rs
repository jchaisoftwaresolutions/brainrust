use crate::state::McpState;
use axum::{
    extract::{Path, Query, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use brainrust_core::{
    hash_breakglass_passphrase, sanitize_vault_name, validate_ip_allowlist_entry,
    verify_breakglass_passphrase, CallerContext, ChunkContext, DistillFormat, DistillOptions,
    ExportFormat, InferenceLocality, ReadPolicy, SectionAction, Temperature, TrustTier, VaultKind,
    VerifierConfig, WritePolicy,
};
use brainrust_ingest::{discover_mempalace_path, import_mempalace, MemPalaceImportOptions};
use chrono::Utc;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;

const INDEX_HTML: &str = include_str!("ui.html");
const COOKIE_NAME: &str = "brainrust_gui_session";

pub fn web_ui_routes() -> Router<Arc<McpState>> {
    Router::new()
        .route("/", get(index_handler))
        .route("/unlock/{req_id}", get(unlock_page_handler))
        .route("/api/v1/auth", post(auth_handler))
        .route("/api/v1/overview", get(overview_handler))
        .route("/api/v1/vaults", post(vaults_post_handler))
        .route("/api/v1/vaults/{name}/egress", post(egress_post_handler))
        .route("/api/v1/vaults/{name}/policy", post(vault_policy_post_handler))
        .route("/api/v1/proposals", get(proposals_list_handler))
        .route("/api/v1/proposals/approve", post(proposals_approve_handler))
        .route("/api/v1/proposals/reject", post(proposals_reject_handler))
        .route("/api/v1/search", post(search_handler))
        .route("/api/v1/stage", post(stage_handler))
        .route("/api/v1/correction", post(correction_handler))
        .route("/api/v1/chunk-action", post(chunk_action_handler))
        .route("/api/v1/history/{vault}", get(history_handler))
        .route("/api/v1/undo", post(undo_handler))
        .route("/api/v1/audit/{vault}", get(audit_handler))
        .route("/api/v1/breakglass", get(breakglass_list_handler))
        .route("/api/v1/breakglass/approve", post(breakglass_approve_handler))
        .route("/api/v1/breakglass/deny", post(breakglass_deny_handler))
        .route("/api/v1/breakglass/lock-now", post(breakglass_lock_now_handler))
        .route("/api/v1/settings", get(settings_get_handler).post(settings_post_handler))
        .route("/api/v1/import-mempalace", post(import_mempalace_handler))
        .route("/api/v1/graph/{vault}", get(graph_handler))
        .route("/api/v1/section-action", post(section_action_handler))
        .route("/api/v1/export", post(export_handler))
        .route("/api/v1/distill", post(distill_handler))
        .route("/api/v1/snapshots/{vault}", get(snapshots_list_handler).post(snapshots_create_handler))
        .route("/api/v1/snapshots/{vault}/rollback", post(snapshots_rollback_handler))
        .route("/api/v1/snapshots/{vault}/delete", post(snapshots_delete_handler))
}

#[derive(Deserialize)]
struct TokenQuery {
    token: Option<String>,
}

async fn index_handler(
    State(state): State<Arc<McpState>>,
    Query(q): Query<TokenQuery>,
) -> Response {
    serve_html_with_optional_cookie(&state, q.token.as_deref()).await
}

async fn unlock_page_handler(
    State(state): State<Arc<McpState>>,
    Path(_req_id): Path<String>,
    Query(q): Query<TokenQuery>,
) -> Response {
    serve_html_with_optional_cookie(&state, q.token.as_deref()).await
}

async fn serve_html_with_optional_cookie(state: &McpState, query_token: Option<&str>) -> Response {
    let mut resp = Html(INDEX_HTML).into_response();
    if let Some(tok) = query_token {
        if let Ok(expected) = state.ensure_gui_token().await {
            if tok == expected {
                let cookie = format!("{COOKIE_NAME}={tok}; HttpOnly; SameSite=Strict; Path=/");
                if let Ok(val) = HeaderValue::from_str(&cookie) {
                    resp.headers_mut().insert(header::SET_COOKIE, val);
                }
            }
        }
    }
    resp
}

#[derive(Deserialize)]
struct AuthReq {
    token: String,
}

async fn auth_handler(
    State(state): State<Arc<McpState>>,
    Json(body): Json<AuthReq>,
) -> Response {
    let Ok(expected) = state.ensure_gui_token().await else {
        return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "Failed to read gui_token");
    };
    if body.token.trim() != expected {
        return err_resp(StatusCode::UNAUTHORIZED, "Invalid gui_token");
    }
    let cookie = format!("{COOKIE_NAME}={expected}; HttpOnly; SameSite=Strict; Path=/");
    let mut resp = (StatusCode::OK, Json(json!({ "ok": true }))).into_response();
    if let Ok(val) = HeaderValue::from_str(&cookie) {
        resp.headers_mut().insert(header::SET_COOKIE, val);
    }
    resp
}

async fn is_gui_authorized(state: &McpState, headers: &HeaderMap) -> bool {
    let Ok(expected) = state.ensure_gui_token().await else {
        return false;
    };
    if let Some(tok) = headers.get("x-gui-token").and_then(|v| v.to_str().ok()) {
        if tok == expected {
            return true;
        }
    }
    if let Some(auth) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        if auth.strip_prefix("Bearer ").is_some_and(|t| t == expected) {
            return true;
        }
    }
    if let Some(cookie_hdr) = headers.get(header::COOKIE).and_then(|v| v.to_str().ok()) {
        for part in cookie_hdr.split(';') {
            let trimmed = part.trim();
            if let Some(val) = trimmed.strip_prefix(&format!("{COOKIE_NAME}=")) {
                if val == expected {
                    return true;
                }
            }
        }
    }
    false
}

fn err_resp(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({ "error": msg.into() }))).into_response()
}

fn gui_caller() -> CallerContext {
    CallerContext {
        user_id: "local".to_string(),
        agent_id: "web-gui".to_string(),
        inference_locality: InferenceLocality::Local,
    }
}

async fn overview_handler(State(state): State<Arc<McpState>>, headers: HeaderMap) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let active_vault = state.active_vault_name().await;
    match state.list_all_vault_stats().await {
        Ok(vaults) => Json(json!({ "active_vault": active_vault, "vaults": vaults })).into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct CreateVaultReq {
    name: String,
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    local_inference_only: bool,
    #[serde(default)]
    set_active: bool,
}

async fn vaults_post_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Json(body): Json<CreateVaultReq>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    if body.set_active {
        return match state.set_active_vault(&body.name).await {
            Ok(()) => Json(json!({ "ok": true, "active_vault": body.name })).into_response(),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }
    let kind = body
        .kind
        .as_deref()
        .map(VaultKind::from_str_lossy)
        .unwrap_or(VaultKind::HotActive);
    match state
        .create_vault(&body.name, kind, body.local_inference_only)
        .await
    {
        Ok(_) => Json(json!({ "ok": true, "vault": body.name })).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

#[derive(Deserialize)]
struct EgressReq {
    local_inference_only: bool,
}

async fn egress_post_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Path(name): Path<String>,
    Json(body): Json<EgressReq>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let Ok(v_arc) = state.get_or_open_vault(&name).await else {
        return err_resp(StatusCode::NOT_FOUND, "Vault not found");
    };
    let mut guard = v_arc.lock().await;
    match guard.set_local_inference_only(body.local_inference_only) {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct SearchReq {
    query: String,
    #[serde(default)]
    vault: Option<String>,
    #[serde(default)]
    project: Option<String>,
    #[serde(default)]
    include_cold: bool,
    #[serde(default = "default_top_k")]
    top_k: usize,
}

fn default_top_k() -> usize {
    12
}

async fn search_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Json(body): Json<SearchReq>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let caller = gui_caller();
    let target = body
        .vault
        .unwrap_or_else(|| "all".to_string());
    let mut results = Vec::new();
    let names: Vec<String> = if target.eq_ignore_ascii_case("all") {
        match state.list_all_vault_stats().await {
            Ok(s) => s
                .into_iter()
                .filter(|v| v.vault_kind != VaultKind::BreakGlass)
                .map(|v| v.vault_name)
                .collect(),
            Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        }
    } else {
        vec![target]
    };

    for name in names {
        let Ok(v_arc) = state.get_or_open_vault(&name).await else {
            continue;
        };
        let mut guard = v_arc.lock().await;
        if let Ok(r) = guard
            .search(
                &body.query,
                body.project.as_deref(),
                body.include_cold,
                body.top_k,
                &caller,
                &state.models,
            )
            .await
        {
            results.push(r);
        }
    }
    Json(json!({ "results": results })).into_response()
}

#[derive(Deserialize)]
struct StageReq {
    vault: Option<String>,
    #[serde(default = "default_project")]
    project: String,
    #[serde(default = "default_tier")]
    trust_tier: String,
    #[serde(default = "default_temp")]
    temperature: String,
    content: String,
}

fn default_project() -> String {
    "default".to_string()
}
fn default_tier() -> String {
    "user_stated".to_string()
}
fn default_temp() -> String {
    "hot".to_string()
}

async fn stage_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Json(body): Json<StageReq>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let vault_name = match body.vault {
        Some(v) if !v.is_empty() => v,
        _ => state.active_vault_name().await,
    };
    let Ok(v_arc) = state.get_or_open_vault(&vault_name).await else {
        return err_resp(StatusCode::BAD_REQUEST, "Invalid vault");
    };
    let caller = gui_caller();
    let ctx = ChunkContext {
        project_id: body.project,
        user_id: caller.user_id.clone(),
        agent_id: caller.agent_id.clone(),
        trust_tier: TrustTier::from_input(&body.trust_tier),
        temperature: Temperature::from_str_lossy(&body.temperature),
        timestamp_utc: Utc::now(),
        ..Default::default()
    };
    let mut guard = v_arc.lock().await;
    match guard
        .stage_note_verified(&body.content, &ctx, None, None, &caller, &state.models)
        .await
    {
        Ok(out) => Json(out).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

#[derive(Deserialize)]
struct CorrectionReq {
    vault: Option<String>,
    #[serde(default = "default_project")]
    project: String,
    wrong_fact: String,
    corrected_fact: String,
}

async fn correction_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Json(body): Json<CorrectionReq>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let vault_name = match body.vault {
        Some(v) if !v.is_empty() => v,
        _ => state.active_vault_name().await,
    };
    let Ok(v_arc) = state.get_or_open_vault(&vault_name).await else {
        return err_resp(StatusCode::BAD_REQUEST, "Invalid vault");
    };
    let caller = gui_caller();
    let mut guard = v_arc.lock().await;
    match guard
        .record_human_correction(
            &body.wrong_fact,
            &body.corrected_fact,
            &body.project,
            &caller,
            &state.models,
        )
        .await
    {
        Ok(out) => Json(out).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

#[derive(Deserialize)]
struct ChunkActionReq {
    vault: String,
    action: String,
    chunk_id: String,
}

async fn chunk_action_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Json(body): Json<ChunkActionReq>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let Ok(v_arc) = state.get_or_open_vault(&body.vault).await else {
        return err_resp(StatusCode::NOT_FOUND, "Vault not found");
    };
    let caller = gui_caller();
    let guard = v_arc.lock().await;
    let res = match body.action.as_str() {
        "pin" => guard.pin_chunk(&body.chunk_id, &caller).map(|_| ()),
        "archive" => guard.archive_chunk(&body.chunk_id, &caller).map(|_| ()),
        "forget" => guard.tombstone_chunk(&body.chunk_id, "web_gui_forget", &caller),
        other => Err(anyhow::anyhow!("Unknown chunk action: {other}")),
    };
    match res {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

async fn history_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Path(vault): Path<String>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let Ok(v_arc) = state.get_or_open_vault(&vault).await else {
        return err_resp(StatusCode::NOT_FOUND, "Vault not found");
    };
    let guard = v_arc.lock().await;
    match guard.list_mutations(30) {
        Ok(mutations) => Json(json!({ "mutations": mutations })).into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct UndoReq {
    vault: Option<String>,
    target_id: Option<String>,
}

async fn undo_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Json(body): Json<UndoReq>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let vault_name = match body.vault {
        Some(v) if !v.is_empty() => v,
        _ => state.active_vault_name().await,
    };
    let Ok(v_arc) = state.get_or_open_vault(&vault_name).await else {
        return err_resp(StatusCode::NOT_FOUND, "Vault not found");
    };
    let caller = gui_caller();
    let mut guard = v_arc.lock().await;
    match guard.undo_mutation(body.target_id.as_deref(), &caller) {
        Ok(out) => Json(out).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

async fn audit_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Path(vault): Path<String>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let Ok(v_arc) = state.get_or_open_vault(&vault).await else {
        return err_resp(StatusCode::NOT_FOUND, "Vault not found");
    };
    let guard = v_arc.lock().await;
    match guard.list_audit_logs(100) {
        Ok(entries) => Json(json!({ "entries": entries })).into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn breakglass_list_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let stats = match state.list_all_vault_stats().await {
        Ok(s) => s,
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let mut requests: Vec<Value> = Vec::new();
    let mut leases: Vec<Value> = Vec::new();
    for vs in stats {
        if vs.vault_kind != VaultKind::BreakGlass {
            continue;
        }
        let Ok(v_arc) = state.get_or_open_vault(&vs.vault_name).await else {
            continue;
        };
        let guard = v_arc.lock().await;
        if let Ok((reqs, ls)) = guard.list_breakglass_state() {
            for r in reqs {
                let mut v = serde_json::to_value(r).unwrap();
                v.as_object_mut().unwrap().insert("vault".into(), json!(vs.vault_name));
                requests.push(v);
            }
            for l in ls {
                let mut v = serde_json::to_value(l).unwrap();
                v.as_object_mut().unwrap().insert("vault".into(), json!(vs.vault_name));
                leases.push(v);
            }
        }
    }
    let passphrase_required = state.config.read().await.has_breakglass_passphrase();
    Json(json!({
        "requests": requests,
        "leases": leases,
        "passphrase_required": passphrase_required
    }))
    .into_response()
}

#[derive(Deserialize)]
struct BgApproveReq {
    req_id: Option<String>,
    #[serde(default)]
    vault: Option<String>,
    #[serde(default = "default_duration")]
    duration_secs: i64,
    #[serde(default)]
    single_use: bool,
    #[serde(default)]
    allow_cloud_override: bool,
    #[serde(default)]
    passphrase: Option<String>,
}

fn default_duration() -> i64 {
    300
}

async fn breakglass_approve_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Json(body): Json<BgApproveReq>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    {
        let cfg = state.config.read().await;
        if let Some(hash) = cfg
            .breakglass_passphrase_hash
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            let candidate = body.passphrase.as_deref().unwrap_or("");
            if candidate.is_empty() || !verify_breakglass_passphrase(hash, candidate) {
                return err_resp(
                    StatusCode::FORBIDDEN,
                    "Break-Glass human passphrase required or invalid",
                );
            }
        }
    }
    let vault_name = body
        .vault
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or("breakglass");
    let Ok(v_arc) = state.get_or_open_vault(vault_name).await else {
        return err_resp(StatusCode::NOT_FOUND, "Break-Glass vault not found");
    };
    let mut guard = v_arc.lock().await;
    match guard.approve_breakglass_request(
        body.req_id.as_deref(),
        body.duration_secs,
        body.single_use,
        body.allow_cloud_override,
        "web-gui",
    ) {
        Ok(lease) => Json(json!({ "ok": true, "lease": lease })).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

#[derive(Deserialize)]
struct BgDenyReq {
    req_id: String,
    #[serde(default)]
    vault: Option<String>,
}

async fn breakglass_deny_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Json(body): Json<BgDenyReq>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let vault_name = body
        .vault
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or("breakglass");
    let Ok(v_arc) = state.get_or_open_vault(vault_name).await else {
        return err_resp(StatusCode::NOT_FOUND, "Break-Glass vault not found");
    };
    let mut guard = v_arc.lock().await;
    match guard.deny_breakglass_request(&body.req_id, "web-gui") {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

async fn breakglass_lock_now_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let stats = match state.list_all_vault_stats().await {
        Ok(s) => s,
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let mut revoked = 0usize;
    for vs in stats {
        if vs.vault_kind == VaultKind::BreakGlass {
            if let Ok(v_arc) = state.get_or_open_vault(&vs.vault_name).await {
                let mut guard = v_arc.lock().await;
                if let Ok(n) = guard.revoke_all_breakglass_leases("web-gui") {
                    revoked += n;
                }
            }
        }
    }
    Json(json!({ "ok": true, "revoked": revoked })).into_response()
}

async fn settings_get_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let cfg = state.config.read().await.clone();
    let breakglass_passphrase_set = cfg.has_breakglass_passphrase();
    let v = cfg.verifier.unwrap_or(VerifierConfig {
        enabled: false,
        chat_completions_url: "http://127.0.0.1:8080/v1".to_string(),
        model: String::new(),
        api_key: None,
        verified_threshold: 0.80,
        uncertain_threshold: 0.45,
        timeout_secs: 30,
    });
    let has_api_key = v
        .api_key
        .as_deref()
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false)
        || std::env::var("BRAINRUST_VERIFIER_API_KEY")
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false);
    let has_auth_token = cfg
        .auth_token
        .as_deref()
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false);

    Json(json!({
        "active_vault": cfg.active_vault,
        "http_host": cfg.http_host,
        "http_port": cfg.http_port,
        "allow_breakglass_secrets": cfg.allow_breakglass_secrets,
        "trust_openwebui_headers": cfg.trust_openwebui_headers,
        "headless_mode": cfg.headless_mode,
        "has_auth_token": has_auth_token,
        "allowed_ips": cfg.allowed_ips,
        "breakglass_passphrase_set": breakglass_passphrase_set,
        "verifier": {
            "enabled": v.enabled,
            "base_url": v.chat_completions_url,
            "model": v.model,
            "timeout_secs": v.timeout_secs,
            "has_api_key": has_api_key
        }
    }))
    .into_response()
}

#[derive(Deserialize)]
struct SettingsPatchReq {
    #[serde(default)]
    active_vault: Option<String>,
    #[serde(default)]
    http_host: Option<String>,
    #[serde(default)]
    http_port: Option<u16>,
    #[serde(default)]
    allow_breakglass_secrets: Option<bool>,
    #[serde(default)]
    trust_openwebui_headers: Option<bool>,
    #[serde(default)]
    allowed_ips: Option<Vec<String>>,
    #[serde(default)]
    generate_auth_token: Option<bool>,
    #[serde(default)]
    clear_auth_token: Option<bool>,
    #[serde(default)]
    current_breakglass_passphrase: Option<String>,
    #[serde(default)]
    new_breakglass_passphrase: Option<String>,
    #[serde(default)]
    clear_breakglass_passphrase: Option<bool>,
    #[serde(default)]
    verifier_enabled: Option<bool>,
    #[serde(default)]
    verifier_base_url: Option<String>,
    #[serde(default)]
    verifier_model: Option<String>,
    #[serde(default)]
    verifier_api_key: Option<String>,
}

async fn settings_post_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Json(body): Json<SettingsPatchReq>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }

    if let Some(vault_name) = &body.active_vault {
        if sanitize_vault_name(vault_name).is_err() {
            return err_resp(StatusCode::BAD_REQUEST, "Invalid vault name");
        }
    }
    if let Some(port) = body.http_port {
        if port == 0 {
            return err_resp(StatusCode::BAD_REQUEST, "Invalid HTTP port");
        }
    }

    let mut validated_ips: Option<Vec<String>> = None;
    if let Some(raw_ips) = &body.allowed_ips {
        let mut clean_list = Vec::new();
        for entry in raw_ips {
            let trimmed = entry.trim();
            if trimmed.is_empty() {
                continue;
            }
            match validate_ip_allowlist_entry(trimmed) {
                Ok(norm) => clean_list.push(norm),
                Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
            }
        }
        validated_ips = Some(clean_list);
    }

    if let Some(allow_secrets) = body.allow_breakglass_secrets {
        if let Err(e) = state.set_breakglass_secrets(allow_secrets).await {
            return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
        }
    }

    let mut restart_needed = false;
    let mut generated_auth_token: Option<String> = None;
    {
        let mut cfg = state.config.write().await;

        let wants_pass_change = body
            .new_breakglass_passphrase
            .as_deref()
            .is_some_and(|s| !s.is_empty())
            || body.clear_breakglass_passphrase == Some(true);

        if wants_pass_change {
            if let Some(existing_hash) = cfg
                .breakglass_passphrase_hash
                .as_deref()
                .filter(|s| !s.trim().is_empty())
            {
                let cur = body
                    .current_breakglass_passphrase
                    .as_deref()
                    .unwrap_or("");
                if cur.is_empty() || !verify_breakglass_passphrase(existing_hash, cur) {
                    return err_resp(
                        StatusCode::FORBIDDEN,
                        "Current Break-Glass passphrase is required to change or remove it",
                    );
                }
            }
            if body.clear_breakglass_passphrase == Some(true) {
                cfg.breakglass_passphrase_hash = None;
            } else if let Some(new_pass) = body
                .new_breakglass_passphrase
                .as_deref()
                .filter(|s| !s.is_empty())
            {
                if new_pass.chars().count() < 6 {
                    return err_resp(
                        StatusCode::BAD_REQUEST,
                        "Break-Glass passphrase must be at least 6 characters",
                    );
                }
                match hash_breakglass_passphrase(new_pass) {
                    Ok(hashed) => cfg.breakglass_passphrase_hash = Some(hashed),
                    Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
                }
            }
        }

        if let Some(ips) = validated_ips {
            cfg.allowed_ips = ips;
        }
        if let Some(trust) = body.trust_openwebui_headers {
            cfg.trust_openwebui_headers = trust;
        }
        if body.clear_auth_token == Some(true) {
            cfg.auth_token = None;
        } else if body.generate_auth_token == Some(true) {
            cfg.auth_token = None;
            generated_auth_token = Some(cfg.ensure_auth_token());
        }

        if let Some(vault_name) = body.active_vault {
            let clean = sanitize_vault_name(&vault_name).unwrap();
            cfg.active_vault = clean;
        }
        if let Some(host) = body.http_host {
            let trimmed = host.trim().to_string();
            if !trimmed.is_empty() && trimmed != cfg.http_host {
                cfg.http_host = trimmed;
                restart_needed = true;
            }
        }
        if let Some(port) = body.http_port {
            if port != cfg.http_port {
                cfg.http_port = port;
                restart_needed = true;
            }
        }
        if body.verifier_enabled.is_some()
            || body.verifier_base_url.is_some()
            || body.verifier_model.is_some()
            || body.verifier_api_key.is_some()
        {
            let mut v = cfg.verifier.clone().unwrap_or(VerifierConfig {
                enabled: false,
                chat_completions_url: "http://127.0.0.1:8080/v1".to_string(),
                model: String::new(),
                api_key: None,
                verified_threshold: 0.80,
                uncertain_threshold: 0.45,
                timeout_secs: 30,
            });
            if let Some(en) = body.verifier_enabled {
                v.enabled = en;
            }
            if let Some(url) = body.verifier_base_url {
                let u = url.trim().to_string();
                if !u.is_empty() {
                    v.chat_completions_url = u;
                }
            }
            if let Some(m) = body.verifier_model {
                v.model = m.trim().to_string();
            }
            if let Some(k) = body.verifier_api_key {
                let trimmed = k.trim().to_string();
                if !trimmed.is_empty() {
                    v.api_key = Some(trimmed);
                }
            }
            cfg.verifier = Some(v);
            restart_needed = true;
        }
        if let Err(e) = cfg.save(&state.data_dir) {
            return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
        }
    }

    Json(json!({
        "ok": true,
        "restart_needed": restart_needed,
        "generated_auth_token": generated_auth_token
    }))
    .into_response()
}

#[derive(Deserialize)]
struct ImportMempalaceReq {
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    vault: Option<String>,
    #[serde(default)]
    dry_run: bool,
    #[serde(default)]
    cold: bool,
}

async fn import_mempalace_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Json(body): Json<ImportMempalaceReq>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let explicit = body
        .path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from);
    let source = match discover_mempalace_path(explicit.as_deref(), None) {
        Ok(p) => p,
        Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    };

    let target_vault = match body.vault.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) => v.to_string(),
        None => state.active_vault_name().await,
    };
    let clean_vault = match sanitize_vault_name(&target_vault) {
        Ok(v) => v,
        Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let v_arc = match state.get_or_open_vault(&clean_vault).await {
        Ok(v) => v,
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let mut guard = v_arc.lock().await;
    let opts = MemPalaceImportOptions {
        user_id: "local".to_string(),
        agent_id: "web-gui-import".to_string(),
        dry_run: body.dry_run,
        default_cold: body.cold,
    };
    match import_mempalace(&mut guard, &source, &opts, &state.models).await {
        Ok(stats) => Json(stats).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

async fn graph_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Path(vault): Path<String>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let Ok(v_arc) = state.get_or_open_vault(&vault).await else {
        return err_resp(StatusCode::NOT_FOUND, "Vault not found");
    };
    let guard = v_arc.lock().await;
    match guard.graph_summary() {
        Ok(summary) => Json(summary).into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct SectionActionReq {
    vault: String,
    project_id: String,
    #[serde(default)]
    source_filter: Option<String>,
    action: String,
}

async fn section_action_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Json(body): Json<SectionActionReq>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let act = match SectionAction::parse(&body.action) {
        Ok(a) => a,
        Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let Ok(v_arc) = state.get_or_open_vault(&body.vault).await else {
        return err_resp(StatusCode::NOT_FOUND, "Vault not found");
    };
    let caller = gui_caller();
    let mut guard = v_arc.lock().await;
    match guard.section_action(
        &body.project_id,
        body.source_filter.as_deref(),
        act,
        &caller,
    ) {
        Ok(outcome) => Json(outcome).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

#[derive(Deserialize)]
struct ExportReq {
    #[serde(default)]
    vault: Option<String>,
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    out_dir: Option<String>,
}

async fn export_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Json(body): Json<ExportReq>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let fmt = body
        .format
        .as_deref()
        .map(ExportFormat::from_str_lossy)
        .unwrap_or(ExportFormat::Markdown);
    let base_dir = match body
        .out_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(custom) => std::path::PathBuf::from(custom),
        None => state.data_dir().join("exports"),
    };

    let target = body
        .vault
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("all");

    let explicit_breakglass;
    let vault_names: Vec<String> = if target.eq_ignore_ascii_case("all") {
        explicit_breakglass = false;
        match state.list_all_vault_stats().await {
            Ok(stats) => stats
                .into_iter()
                .filter(|v| v.vault_kind != VaultKind::BreakGlass)
                .map(|v| v.vault_name)
                .collect(),
            Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        }
    } else {
        let clean = match sanitize_vault_name(target) {
            Ok(c) => c,
            Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
        explicit_breakglass = true;
        vec![clean]
    };

    let caller = gui_caller();
    let mut exports = Vec::new();
    for vname in vault_names {
        let v_arc = match state.get_or_open_vault(&vname).await {
            Ok(v) => v,
            Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
        let guard = v_arc.lock().await;
        let vault_dir = base_dir.join(&vname);
        match guard.write_export_dir(&vault_dir, fmt, explicit_breakglass, &caller) {
            Ok(stats) => exports.push(stats),
            Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        }
    }

    Json(json!({
        "ok": true,
        "base_dir": base_dir.to_string_lossy(),
        "format": fmt.as_str(),
        "exports": exports
    }))
    .into_response()
}

async fn snapshots_list_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Path(vault): Path<String>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    match state.list_snapshots(&vault).await {
        Ok(list) => Json(list).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

#[derive(Deserialize)]
struct SnapshotCreateReq {
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    pinned: bool,
}

async fn snapshots_create_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Path(vault): Path<String>,
    Json(body): Json<SnapshotCreateReq>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let reason = body
        .reason
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("manual");
    match state.snapshot_vault(&vault, reason, body.pinned).await {
        Ok(out) => Json(out).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

#[derive(Deserialize)]
struct SnapshotRollbackReq {
    target: String,
    #[serde(default)]
    passphrase: Option<String>,
}

async fn snapshots_rollback_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Path(vault): Path<String>,
    Json(body): Json<SnapshotRollbackReq>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    // Enforce Break-Glass human passphrase if rolling back a Break-Glass vault
    let is_bg = if let Ok(v_arc) = state.get_or_open_vault(&vault).await {
        v_arc.lock().await.meta().vault_kind == VaultKind::BreakGlass
    } else {
        vault.eq_ignore_ascii_case("breakglass")
    };
    if is_bg {
        let cfg = state.config.read().await;
        if let Some(hash) = cfg
            .breakglass_passphrase_hash
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            let candidate = body.passphrase.as_deref().unwrap_or("");
            if candidate.is_empty() || !verify_breakglass_passphrase(hash, candidate) {
                return err_resp(
                    StatusCode::FORBIDDEN,
                    "Break-Glass human passphrase required to roll back a Break-Glass vault",
                );
            }
        }
    }
    match state.rollback_vault(&vault, &body.target).await {
        Ok(out) => Json(out).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

#[derive(Deserialize)]
struct SnapshotDeleteReq {
    snap_id: String,
}

async fn snapshots_delete_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Path(vault): Path<String>,
    Json(body): Json<SnapshotDeleteReq>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    match state.delete_snapshot(&vault, &body.snap_id).await {
        Ok(deleted) => Json(json!({ "ok": true, "deleted": deleted })).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

#[derive(Deserialize)]
struct VaultPolicyReq {
    #[serde(default)]
    write_policy: Option<String>,
    #[serde(default)]
    read_policy: Option<String>,
}

async fn vault_policy_post_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Path(name): Path<String>,
    Json(body): Json<VaultPolicyReq>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let Ok(v_arc) = state.get_or_open_vault(&name).await else {
        return err_resp(StatusCode::NOT_FOUND, "Vault not found");
    };
    let caller = gui_caller();
    let guard = v_arc.lock().await;
    if let Some(wp) = body.write_policy.as_deref() {
        if let Err(e) = guard.set_write_policy(WritePolicy::from_str_lossy(wp), &caller) {
            return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
        }
    }
    if let Some(rp) = body.read_policy.as_deref() {
        if let Err(e) = guard.set_read_policy(ReadPolicy::from_str_lossy(rp), &caller) {
            return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
        }
    }
    Json(json!({
        "ok": true,
        "write_policy": guard.write_policy(),
        "read_policy": guard.read_policy()
    }))
    .into_response()
}

async fn proposals_list_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let stats = match state.list_all_vault_stats().await {
        Ok(s) => s,
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let mut proposals = Vec::new();
    for vs in stats {
        if let Ok(v_arc) = state.get_or_open_vault(&vs.vault_name).await {
            let guard = v_arc.lock().await;
            if let Ok(list) = guard.list_proposals(None, 50) {
                proposals.extend(list);
            }
        }
    }
    proposals.sort_by(|a, b| {
        let a_pend = a.status == "pending";
        let b_pend = b.status == "pending";
        b_pend
            .cmp(&a_pend)
            .then_with(|| b.created_at.cmp(&a.created_at))
    });
    Json(json!({ "proposals": proposals })).into_response()
}

#[derive(Deserialize)]
struct ProposalDecisionReq {
    vault: String,
    prop_id: String,
    #[serde(default)]
    review_note: Option<String>,
}

async fn proposals_approve_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Json(body): Json<ProposalDecisionReq>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let Ok(v_arc) = state.get_or_open_vault(&body.vault).await else {
        return err_resp(StatusCode::NOT_FOUND, "Vault not found");
    };
    let caller = gui_caller();
    let mut guard = v_arc.lock().await;
    match guard
        .approve_proposal(&body.prop_id, body.review_note.as_deref(), &caller, &state.models)
        .await
    {
        Ok(out) => Json(out).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

async fn proposals_reject_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Json(body): Json<ProposalDecisionReq>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let Ok(v_arc) = state.get_or_open_vault(&body.vault).await else {
        return err_resp(StatusCode::NOT_FOUND, "Vault not found");
    };
    let caller = gui_caller();
    let guard = v_arc.lock().await;
    match guard.reject_proposal(&body.prop_id, body.review_note.as_deref(), &caller) {
        Ok(p) => Json(p).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

#[derive(Deserialize)]
struct DistillReq {
    #[serde(default)]
    vault: Option<String>,
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    out_dir: Option<String>,
    #[serde(default)]
    include_cold: bool,
    #[serde(default)]
    since_last_run: bool,
    #[serde(default)]
    force: bool,
    #[serde(default)]
    eval_split: Option<f64>,
    #[serde(default)]
    teacher_url: Option<String>,
    #[serde(default)]
    teacher_model: Option<String>,
    #[serde(default)]
    use_verifier_as_teacher: bool,
}

async fn distill_handler(
    State(state): State<Arc<McpState>>,
    headers: HeaderMap,
    Json(body): Json<DistillReq>,
) -> Response {
    if !is_gui_authorized(&state, &headers).await {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let target_vault = match body.vault.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) => v.to_string(),
        None => state.active_vault_name().await,
    };
    let clean_vault = match sanitize_vault_name(&target_vault) {
        Ok(v) => v,
        Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let out_dir = match body
        .out_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(custom) => std::path::PathBuf::from(custom),
        None => state.data_dir().join("distill").join(&clean_vault),
    };

    let cfg = state.config.read().await.clone();
    let (teacher_url, teacher_model, teacher_api_key) = if body.use_verifier_as_teacher {
        if let Some(ref v) = cfg.verifier {
            (
                Some(v.chat_completions_url.clone()),
                if v.model.trim().is_empty() {
                    body.teacher_model.clone()
                } else {
                    Some(v.model.clone())
                },
                v.api_key
                    .clone()
                    .or_else(|| std::env::var("BRAINRUST_VERIFIER_API_KEY").ok()),
            )
        } else {
            (body.teacher_url.clone(), body.teacher_model.clone(), None)
        }
    } else {
        (body.teacher_url.clone(), body.teacher_model.clone(), None)
    };

    let opts = DistillOptions {
        format: body
            .format
            .as_deref()
            .map(DistillFormat::from_str_lossy)
            .unwrap_or(DistillFormat::ChatMl),
        include_cold: body.include_cold,
        since_last_run: body.since_last_run,
        force: body.force,
        eval_split: body.eval_split.unwrap_or(0.15),
        teacher_url,
        teacher_model,
        teacher_api_key,
        ..Default::default()
    };

    let v_arc = match state.get_or_open_vault(&clean_vault).await {
        Ok(v) => v,
        Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let mut guard = v_arc.lock().await;
    match guard
        .distill_training_data(
            &out_dir,
            &opts,
            &state.models,
            state.verifier.as_deref(),
            &gui_caller(),
        )
        .await
    {
        Ok(manifest) => Json(manifest).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}
