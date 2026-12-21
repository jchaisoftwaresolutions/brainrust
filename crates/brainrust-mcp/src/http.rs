use crate::protocol::{handle_jsonrpc_payload, McpRequestContext};
use crate::state::McpState;
use crate::web_ui::web_ui_routes;
use anyhow::Result;
use axum::{
    extract::{ConnectInfo, Query, Request, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    middleware::{self, Next},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use brainrust_core::{
    is_ip_allowed, private_vault_name_for_user, sanitize_vault_name, team_vault_name_for_scope,
    CallerContext, CallerRole, InferenceLocality,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;
use tower_http::cors::CorsLayer;
use tracing::info;

/// Build the dual-era Streamable HTTP (`2026-07-28` stateless + `2025-11-25` sessioned) Axum router.
pub fn build_router(state: Arc<McpState>) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route(
            "/mcp",
            post(mcp_post_handler)
                .get(mcp_get_handler)
                .delete(mcp_delete_handler),
        )
        .merge(web_ui_routes())
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            ip_allowlist_middleware,
        ))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

pub async fn run_http(state: Arc<McpState>, host: &str, port: u16) -> Result<()> {
    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!("BrainRust Streamable HTTP MCP listening on http://{addr}/mcp");

    // Background hourly encrypted auto-snapshot sweep (tiered retention: 12h, 7d, 2w, 1mo).
    // Skips unchanged vaults via SHA-256 comparison so idle vaults cost zero disk writes.
    let snap_state = Arc::clone(&state);
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_secs(15)).await;
        let mut ticker = tokio::time::interval(Duration::from_secs(3600));
        loop {
            ticker.tick().await;
            match snap_state.run_auto_snapshot_sweep().await {
                Ok(n) if n > 0 => info!("Auto-snapshot sweep created {n} encrypted vault snapshot(s)"),
                Ok(_) => {}
                Err(e) => tracing::warn!("Auto-snapshot sweep error: {e}"),
            }
        }
    });

    let app = build_router(state);
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .await?;
    Ok(())
}

async fn ip_allowlist_middleware(
    State(state): State<Arc<McpState>>,
    req: Request,
    next: Next,
) -> Response {
    let peer_ip = req
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ci| ci.0.ip())
        .unwrap_or(IpAddr::V4(Ipv4Addr::LOCALHOST));
    let allowed = {
        let cfg = state.config.read().await;
        is_ip_allowed(peer_ip, &cfg.allowed_ips)
    };
    if !allowed {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": format!("Peer IP {peer_ip} is not in BrainRust allowed_ips whitelist")
            })),
        )
            .into_response();
    }
    next.run(req).await
}

async fn health_handler() -> impl IntoResponse {
    Json(json!({
        "status": "ok",
        "service": "brainrust",
        "version": env!("CARGO_PKG_VERSION")
    }))
}

async fn authorize_if_configured(state: &McpState, headers: &HeaderMap) -> bool {
    let cfg = state.config.read().await;
    let Some(expected) = cfg.auth_token.as_deref() else {
        return true;
    };
    if expected.is_empty() {
        return true;
    }
    let Some(auth) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    auth.strip_prefix("Bearer ").is_some_and(|tok| tok == expected)
}

#[derive(Debug, Default, Deserialize)]
struct McpScopeQuery {
    #[serde(default)]
    team: Option<String>,
    #[serde(default)]
    vault: Option<String>,
}

fn header_str<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn request_context_from_headers(
    headers: &HeaderMap,
    scope: &McpScopeQuery,
    trust_openwebui_headers: bool,
) -> McpRequestContext {
    let agent_id = header_str(headers, "x-agent-name")
        .unwrap_or("http-client")
        .to_string();
    let locality_hdr =
        header_str(headers, "x-inference-locality").or_else(|| header_str(headers, "x-model-locality"));

    let scoped_team_vault = if let Some(team) = scope.team.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        team_vault_name_for_scope(team).ok()
    } else if let Some(v) = scope.vault.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        sanitize_vault_name(v).ok()
    } else {
        None
    };

    if trust_openwebui_headers {
        let owui_identity = header_str(headers, "x-openwebui-user-email")
            .or_else(|| header_str(headers, "x-openwebui-user-id"))
            .or_else(|| header_str(headers, "x-openwebui-user-name"));
        let user_id = owui_identity
            .or_else(|| header_str(headers, "x-user-id"))
            .unwrap_or("local")
            .to_string();
        let role_hdr = header_str(headers, "x-openwebui-user-role")
            .or_else(|| header_str(headers, "x-user-role"));
        let role = if owui_identity.is_some() || role_hdr.is_some() {
            CallerRole::from_header(role_hdr)
        } else {
            CallerRole::Admin
        };
        let private_vault = if owui_identity.is_some() && !user_id.eq_ignore_ascii_case("local") {
            Some(private_vault_name_for_user(&user_id))
        } else {
            None
        };
        McpRequestContext {
            caller: CallerContext {
                user_id,
                agent_id,
                inference_locality: InferenceLocality::from_header(locality_hdr),
            },
            role,
            private_vault,
            scoped_team_vault,
        }
    } else {
        let user_id = header_str(headers, "x-user-id")
            .unwrap_or("local")
            .to_string();
        McpRequestContext {
            caller: CallerContext {
                user_id,
                agent_id,
                inference_locality: InferenceLocality::from_header(locality_hdr),
            },
            role: CallerRole::Admin,
            private_vault: None,
            scoped_team_vault,
        }
    }
}

async fn mcp_post_handler(
    State(state): State<Arc<McpState>>,
    Query(scope): Query<McpScopeQuery>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    if !authorize_if_configured(&state, &headers).await {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "Unauthorized" })),
        )
            .into_response();
    }

    let existing_sid = headers
        .get("mcp-session-id")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    let trust_owui = state.config.read().await.trust_openwebui_headers;
    let req_ctx = request_context_from_headers(&headers, &scope, trust_owui);

    let outcome = handle_jsonrpc_payload(&state, &req_ctx, payload, existing_sid.as_deref()).await;

    let mut resp = match outcome.body {
        Some(body) => (StatusCode::OK, Json(body)).into_response(),
        None => StatusCode::ACCEPTED.into_response(),
    };

    if let Some(sid) = outcome.new_session_id.or(existing_sid) {
        if let Ok(val) = HeaderValue::from_str(&sid) {
            resp.headers_mut().insert("mcp-session-id", val);
        }
    }
    resp
}

async fn mcp_get_handler(State(state): State<Arc<McpState>>, headers: HeaderMap) -> Response {
    if !authorize_if_configured(&state, &headers).await {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    let stream = futures_util_pending_sse();
    Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)).text("keepalive"))
        .into_response()
}

fn futures_util_pending_sse() -> impl futures_core::Stream<Item = Result<Event, Infallible>> {
    struct Pending;
    impl futures_core::Stream for Pending {
        type Item = Result<Event, Infallible>;
        fn poll_next(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<Self::Item>> {
            std::task::Poll::Pending
        }
    }
    Pending
}

async fn mcp_delete_handler(State(state): State<Arc<McpState>>, headers: HeaderMap) -> Response {
    if !authorize_if_configured(&state, &headers).await {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if let Some(sid) = headers.get("mcp-session-id").and_then(|v| v.to_str().ok()) {
        state.remove_session(sid).await;
    }
    StatusCode::OK.into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use brainrust_core::{generate_new_master_key, BrainRustConfig, EmbedderConfig, MemoryModels};
    use http_body_util::BodyExt;
    use tempfile::TempDir;
    use tower::ServiceExt;

    async fn test_app() -> (TempDir, Router) {
        let dir = TempDir::new().unwrap();
        let (key, _) = generate_new_master_key().unwrap();
        let cfg = BrainRustConfig {
            embedder: EmbedderConfig::DeterministicHash { vector_dims: 384 },
            ..Default::default()
        };
        let models = Arc::new(MemoryModels::deterministic(384));
        let state = Arc::new(McpState::new(dir.path().to_path_buf(), key, cfg, models).unwrap());
        (dir, build_router(state))
    }

    async fn post_mcp(app: &Router, sid: Option<&str>, body: Value) -> (StatusCode, HeaderMap, Value) {
        let mut builder = axum::http::Request::builder()
            .method("POST")
            .uri("/mcp")
            .header("content-type", "application/json")
            .header("x-agent-name", "openwebui-test")
            .header("x-user-id", "alice")
            .header("x-inference-locality", "local");
        if let Some(s) = sid {
            builder = builder.header("mcp-session-id", s);
        }
        let req = builder
            .body(axum::body::Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let headers = resp.headers().clone();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let json: Value = if bytes.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&bytes).unwrap()
        };
        (status, headers, json)
    }

    #[tokio::test]
    async fn dual_era_streamable_http_stateless_and_sessioned() {
        let (_dir, app) = test_app().await;

        // 1. Stateless 2026-07-28 (Open WebUI style — no initialize or Mcp-Session-Id required)
        let (st, _, list_resp) = post_mcp(
            &app,
            None,
            json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let tools = list_resp["result"]["tools"].as_array().unwrap();
        assert!(tools.iter().any(|t| t["name"] == "search_memory"));
        assert!(tools.iter().any(|t| t["name"] == "record_human_correction"));

        let (st, _, stage_resp) = post_mcp(
            &app,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "stage_note",
                    "arguments": {
                        "content": "P40 rig runs llama-server on port 8080 with -ctk q8_0.",
                        "project": "p40_rig"
                    }
                }
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(stage_resp["result"]["isError"], false);

        let (st, _, search_resp) = post_mcp(
            &app,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "search_memory",
                    "arguments": { "query": "llama-server port 8080", "project": "p40_rig" }
                }
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(search_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("8080"));

        let (st, _, prompt_resp) = post_mcp(
            &app,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "prompts/get",
                "params": { "name": "brainrust", "arguments": { "command": "status" } }
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(prompt_resp["result"]["messages"][0]["content"]["text"]
            .as_str()
            .unwrap()
            .contains("BrainRust Memory Control"));

        // 2. Stateful 2025-11-25 initialize -> capture Mcp-Session-Id -> tools/call
        let (st, hdrs, init_resp) = post_mcp(
            &app,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "initialize",
                "params": { "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": { "name": "legacy-test", "version": "1.0" } }
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(init_resp["result"]["protocolVersion"], "2025-11-25");
        let sid = hdrs
            .get("mcp-session-id")
            .expect("Mcp-Session-Id header must be returned")
            .to_str()
            .unwrap()
            .to_string();

        let (st, _, corr_resp) = post_mcp(
            &app,
            Some(&sid),
            json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "record_human_correction",
                    "arguments": {
                        "wrong_fact": "8080",
                        "corrected_fact": "llama-server moved to port 8081",
                        "project": "p40_rig"
                    }
                }
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(corr_resp["result"]["isError"], false);

        // 3. History + Undo mistaken correction + Verify original claim
        let (st, _, hist_resp) = post_mcp(
            &app,
            Some(&sid),
            json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": { "name": "brainrust_control", "arguments": { "action": "history" } }
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(hist_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("record_human_correction"));

        let (st, _, undo_resp) = post_mcp(
            &app,
            Some(&sid),
            json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "brainrust_control",
                    "arguments": { "action": "undo", "target_id": "last" }
                }
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(undo_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("revived 1 tombstoned chunk"));

        let (st, _, verify_resp) = post_mcp(
            &app,
            Some(&sid),
            json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "verify_claim",
                    "arguments": {
                        "claim": "llama-server port 8080 -ctk q8_0",
                        "project": "p40_rig"
                    }
                }
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(verify_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("Claim Verification"));
    }

    #[tokio::test]
    async fn web_gui_auth_and_breakglass_api_flow() {
        let dir = TempDir::new().unwrap();
        let (key, _) = generate_new_master_key().unwrap();
        let mut cfg = BrainRustConfig {
            embedder: EmbedderConfig::DeterministicHash { vector_dims: 384 },
            ..Default::default()
        };
        let gui_tok = cfg.ensure_gui_token();
        cfg.save(dir.path()).unwrap();

        let models = Arc::new(MemoryModels::deterministic(384));
        let state = Arc::new(McpState::new(dir.path().to_path_buf(), key, cfg, models).unwrap());
        let app = build_router(state);

        // 1. Unauthenticated API call must be rejected with 401
        let req_unauth = axum::http::Request::builder()
            .method("GET")
            .uri("/api/v1/overview")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp_unauth = app.clone().oneshot(req_unauth).await.unwrap();
        assert_eq!(resp_unauth.status(), StatusCode::UNAUTHORIZED);

        // 2. Visiting /?token=<gui_token> sets HttpOnly session cookie
        let req_html = axum::http::Request::builder()
            .method("GET")
            .uri(format!("/?token={gui_tok}"))
            .body(axum::body::Body::empty())
            .unwrap();
        let resp_html = app.clone().oneshot(req_html).await.unwrap();
        assert_eq!(resp_html.status(), StatusCode::OK);
        let set_cookie = resp_html
            .headers()
            .get(header::SET_COOKIE)
            .expect("Set-Cookie expected")
            .to_str()
            .unwrap()
            .to_string();
        let cookie_pair = set_cookie.split(';').next().unwrap().to_string();

        // 3. Stage sensitive record into breakglass vault via MCP
        let (st, _, _) = post_mcp(
            &app,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "stage_note",
                    "arguments": {
                        "vault": "breakglass",
                        "project": "legal",
                        "content": "Settlement agreement case 2024-881 final amount $42,500."
                    }
                }
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);

        // 4. search_breakglass returns locked elicitation URL (no plaintext leaked)
        let (st, _, bg_locked) = post_mcp(
            &app,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "search_breakglass",
                    "arguments": { "query": "Settlement agreement 42500", "project": "legal" }
                }
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let locked_txt = bg_locked["result"]["content"][0]["text"].as_str().unwrap();
        assert!(locked_txt.contains("LOCKED"));
        assert!(!locked_txt.contains("42,500"));
        let req_id = bg_locked["result"]["_meta"]["elicitation"]["requestId"]
            .as_str()
            .unwrap()
            .to_string();

        // 5. Approve via Web GUI API using session cookie
        let req_approve = axum::http::Request::builder()
            .method("POST")
            .uri("/api/v1/breakglass/approve")
            .header("content-type", "application/json")
            .header(header::COOKIE, &cookie_pair)
            .body(axum::body::Body::from(
                serde_json::to_vec(&json!({
                    "req_id": req_id,
                    "vault": "breakglass",
                    "duration_secs": 300,
                    "single_use": false
                }))
                .unwrap(),
            ))
            .unwrap();
        let resp_approve = app.clone().oneshot(req_approve).await.unwrap();
        assert_eq!(resp_approve.status(), StatusCode::OK);

        // 6. Re-running search_breakglass now returns decrypted record
        let (st, _, bg_unlocked) = post_mcp(
            &app,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "search_breakglass",
                    "arguments": { "query": "Settlement agreement 42500", "project": "legal" }
                }
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(bg_unlocked["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("$42,500"));

        // 7. Lock-now kill switch immediately re-locks vault
        let req_lock = axum::http::Request::builder()
            .method("POST")
            .uri("/api/v1/breakglass/lock-now")
            .header(header::COOKIE, &cookie_pair)
            .body(axum::body::Body::empty())
            .unwrap();
        let resp_lock = app.clone().oneshot(req_lock).await.unwrap();
        assert_eq!(resp_lock.status(), StatusCode::OK);

        let (st, _, bg_relocked) = post_mcp(
            &app,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {
                    "name": "search_breakglass",
                    "arguments": { "query": "Settlement agreement", "project": "legal" }
                }
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(bg_relocked["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("LOCKED"));
    }

    #[tokio::test]
    async fn settings_api_and_standard_vaults_work_without_exposing_secrets() {
        let dir = TempDir::new().unwrap();
        let (key, _) = generate_new_master_key().unwrap();
        let cfg = BrainRustConfig {
            embedder: EmbedderConfig::DeterministicHash { vector_dims: 384 },
            verifier: Some(brainrust_core::VerifierConfig {
                enabled: true,
                chat_completions_url: "http://127.0.0.1:8080/v1".to_string(),
                model: "test-model".to_string(),
                api_key: Some("super-secret-do-not-expose".to_string()),
                verified_threshold: 0.80,
                uncertain_threshold: 0.45,
                timeout_secs: 15,
            }),
            ..Default::default()
        };
        let models = Arc::new(MemoryModels::deterministic(384));
        let state = Arc::new(McpState::new(dir.path().to_path_buf(), key, cfg, models).unwrap());
        state.ensure_standard_vaults().await.unwrap();
        let app = build_router(Arc::clone(&state));

        let tok = state.ensure_gui_token().await.unwrap();
        let req_auth = axum::http::Request::builder()
            .method("POST")
            .uri("/api/v1/auth")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(serde_json::to_vec(&json!({ "token": tok })).unwrap()))
            .unwrap();
        let resp_auth = app.clone().oneshot(req_auth).await.unwrap();
        let cookie_val = resp_auth
            .headers()
            .get(header::SET_COOKIE)
            .unwrap()
            .to_str()
            .unwrap()
            .split(';')
            .next()
            .unwrap()
            .to_string();

        // GET /api/v1/settings never leaks raw api_key
        let req_get = axum::http::Request::builder()
            .method("GET")
            .uri("/api/v1/settings")
            .header(header::COOKIE, &cookie_val)
            .body(axum::body::Body::empty())
            .unwrap();
        let resp_get = app.clone().oneshot(req_get).await.unwrap();
        assert_eq!(resp_get.status(), StatusCode::OK);
        let raw_get = String::from_utf8(
            resp_get.into_body().collect().await.unwrap().to_bytes().to_vec(),
        )
        .unwrap();
        assert!(!raw_get.contains("super-secret-do-not-expose"));
        let json_get: Value = serde_json::from_str(&raw_get).unwrap();
        assert_eq!(json_get["verifier"]["has_api_key"], true);
        assert_eq!(json_get["allow_breakglass_secrets"], true);

        // POST /api/v1/settings switches active vault to shared & disables breakglass secrets live
        let req_post = axum::http::Request::builder()
            .method("POST")
            .uri("/api/v1/settings")
            .header("content-type", "application/json")
            .header(header::COOKIE, &cookie_val)
            .body(axum::body::Body::from(
                serde_json::to_vec(&json!({
                    "active_vault": "shared",
                    "allow_breakglass_secrets": false
                }))
                .unwrap(),
            ))
            .unwrap();
        let resp_post = app.clone().oneshot(req_post).await.unwrap();
        assert_eq!(resp_post.status(), StatusCode::OK);
        assert_eq!(state.active_vault_name().await, "shared");
        assert!(!state.config.read().await.allow_breakglass_secrets);

        // Staging a note into `shared` is automatically found when search_memory omits `vault` after switching back to `personal`
        state.set_active_vault("personal").await.unwrap();
        let (st, _, _) = post_mcp(
            &app,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 21,
                "method": "tools/call",
                "params": {
                    "name": "stage_note",
                    "arguments": {
                        "content": "Shared wiki rule: deployment port is 9443.",
                        "vault": "shared"
                    }
                }
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);

        let (st2, _, srch) = post_mcp(
            &app,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 22,
                "method": "tools/call",
                "params": {
                    "name": "search_memory",
                    "arguments": { "query": "deployment port 9443" }
                }
            }),
        )
        .await;
        assert_eq!(st2, StatusCode::OK);
        let srch_text = srch["result"]["content"][0]["text"].as_str().unwrap();
        assert!(srch_text.contains("9443"));
        assert!(srch_text.contains("[tip: ask me for more info about BrainRust]"));

        // brainrust_control(action="help") returns plain-English capabilities guide with Break-Glass Web GUI link
        let (st3, _, help_resp) = post_mcp(
            &app,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 23,
                "method": "tools/call",
                "params": {
                    "name": "brainrust_control",
                    "arguments": { "action": "help" }
                }
            }),
        )
        .await;
        assert_eq!(st3, StatusCode::OK);
        let help_text = help_resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(help_text.contains("/?tab=breakglass"));
        assert!(help_text.contains("not a full password manager"));
    }

    #[tokio::test]
    async fn v0_2_ip_allowlist_passphrase_graph_and_export() {
        let dir = TempDir::new().unwrap();
        let (key, _) = generate_new_master_key().unwrap();
        let mut cfg = BrainRustConfig {
            embedder: EmbedderConfig::DeterministicHash { vector_dims: 384 },
            allowed_ips: vec!["192.168.1.0/24".to_string()],
            ..Default::default()
        };
        let gui_tok = cfg.ensure_gui_token();
        let models = Arc::new(MemoryModels::deterministic(384));
        let state = Arc::new(McpState::new(dir.path().to_path_buf(), key, cfg, models).unwrap());
        state.ensure_standard_vaults().await.unwrap();
        let app = build_router(Arc::clone(&state));

        // 1. Disallowed remote IP gets 403 Forbidden
        let mut bad_req = axum::http::Request::builder()
            .method("GET")
            .uri("/health")
            .body(axum::body::Body::empty())
            .unwrap();
        bad_req
            .extensions_mut()
            .insert(ConnectInfo("203.0.113.42:55100".parse::<SocketAddr>().unwrap()));
        let bad_resp = app.clone().oneshot(bad_req).await.unwrap();
        assert_eq!(bad_resp.status(), StatusCode::FORBIDDEN);

        // 2. Allowed subnet IP gets 200 OK
        let mut ok_req = axum::http::Request::builder()
            .method("GET")
            .uri("/health")
            .body(axum::body::Body::empty())
            .unwrap();
        ok_req
            .extensions_mut()
            .insert(ConnectInfo("192.168.1.55:55101".parse::<SocketAddr>().unwrap()));
        let ok_resp = app.clone().oneshot(ok_req).await.unwrap();
        assert_eq!(ok_resp.status(), StatusCode::OK);

        // 3. Configure Break-Glass Argon2id passphrase via /api/v1/settings and verify /api/v1/breakglass/approve enforces it
        let set_pass_req = axum::http::Request::builder()
            .method("POST")
            .uri("/api/v1/settings")
            .header("content-type", "application/json")
            .header("x-gui-token", &gui_tok)
            .body(axum::body::Body::from(
                serde_json::to_vec(&json!({
                    "new_breakglass_passphrase": "horse-battery-staple"
                }))
                .unwrap(),
            ))
            .unwrap();
        let set_pass_resp = app.clone().oneshot(set_pass_req).await.unwrap();
        assert_eq!(set_pass_resp.status(), StatusCode::OK);

        // Missing passphrase -> 403 Forbidden
        let bg_no_pass = axum::http::Request::builder()
            .method("POST")
            .uri("/api/v1/breakglass/approve")
            .header("content-type", "application/json")
            .header("x-gui-token", &gui_tok)
            .body(axum::body::Body::from(
                serde_json::to_vec(&json!({ "vault": "breakglass", "duration_secs": 120 })).unwrap(),
            ))
            .unwrap();
        assert_eq!(
            app.clone().oneshot(bg_no_pass).await.unwrap().status(),
            StatusCode::FORBIDDEN
        );

        // Correct passphrase -> 200 OK
        let bg_ok_pass = axum::http::Request::builder()
            .method("POST")
            .uri("/api/v1/breakglass/approve")
            .header("content-type", "application/json")
            .header("x-gui-token", &gui_tok)
            .body(axum::body::Body::from(
                serde_json::to_vec(&json!({
                    "vault": "breakglass",
                    "duration_secs": 120,
                    "passphrase": "horse-battery-staple"
                }))
                .unwrap(),
            ))
            .unwrap();
        assert_eq!(
            app.clone().oneshot(bg_ok_pass).await.unwrap().status(),
            StatusCode::OK
        );

        // 4. Stage a note, query /api/v1/graph/personal, tombstone section, and run /api/v1/export
        let _ = post_mcp(
            &app,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 31,
                "method": "tools/call",
                "params": {
                    "name": "stage_note",
                    "arguments": {
                        "content": "Project Mercury uses port 7443 for telemetry.",
                        "project": "mercury"
                    }
                }
            }),
        )
        .await;

        let graph_req = axum::http::Request::builder()
            .method("GET")
            .uri("/api/v1/graph/personal")
            .header("x-gui-token", &gui_tok)
            .body(axum::body::Body::empty())
            .unwrap();
        let graph_resp = app.clone().oneshot(graph_req).await.unwrap();
        assert_eq!(graph_resp.status(), StatusCode::OK);
        let graph_bytes = graph_resp.into_body().collect().await.unwrap().to_bytes();
        let graph_json: Value = serde_json::from_slice(&graph_bytes).unwrap();
        assert_eq!(graph_json["total_hot_chunks"], 1);
        assert_eq!(graph_json["projects"][0]["project_id"], "mercury");

        let sec_req = axum::http::Request::builder()
            .method("POST")
            .uri("/api/v1/section-action")
            .header("content-type", "application/json")
            .header("x-gui-token", &gui_tok)
            .body(axum::body::Body::from(
                serde_json::to_vec(&json!({
                    "vault": "personal",
                    "project_id": "mercury",
                    "action": "tombstone_section"
                }))
                .unwrap(),
            ))
            .unwrap();
        let sec_resp = app.clone().oneshot(sec_req).await.unwrap();
        assert_eq!(sec_resp.status(), StatusCode::OK);

        let exp_dir = dir.path().join("web_export");
        let exp_req = axum::http::Request::builder()
            .method("POST")
            .uri("/api/v1/export")
            .header("content-type", "application/json")
            .header("x-gui-token", &gui_tok)
            .body(axum::body::Body::from(
                serde_json::to_vec(&json!({
                    "vault": "all",
                    "format": "markdown",
                    "out_dir": exp_dir.to_string_lossy()
                }))
                .unwrap(),
            ))
            .unwrap();
        let exp_resp = app.clone().oneshot(exp_req).await.unwrap();
        assert_eq!(exp_resp.status(), StatusCode::OK);
        assert!(exp_dir.join("personal").join("tombstones.md").exists());
        assert!(!exp_dir.join("breakglass").exists(), "all export must skip breakglass");

        // 5. Encrypted snapshot create -> mutate -> live HTTP rollback -> restore works with zero restart
        let snap_create = axum::http::Request::builder()
            .method("POST")
            .uri("/api/v1/snapshots/personal")
            .header("content-type", "application/json")
            .header("x-gui-token", &gui_tok)
            .body(axum::body::Body::from(
                serde_json::to_vec(&json!({ "reason": "before_experiment", "pinned": true })).unwrap(),
            ))
            .unwrap();
        let sc_resp = app.clone().oneshot(snap_create).await.unwrap();
        assert_eq!(sc_resp.status(), StatusCode::OK);
        let sc_json: Value = serde_json::from_slice(&sc_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        let snap_id = sc_json["snapshot"]["snap_id"].as_str().unwrap().to_string();

        // Stage an extra chunk after the snapshot
        let _ = post_mcp(
            &app,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 32,
                "method": "tools/call",
                "params": {
                    "name": "stage_note",
                    "arguments": { "content": "Temporary experiment note to be rolled back.", "project": "exp" }
                }
            }),
        )
        .await;

        // Roll back via HTTP API
        let rb_req = axum::http::Request::builder()
            .method("POST")
            .uri("/api/v1/snapshots/personal/rollback")
            .header("content-type", "application/json")
            .header("x-gui-token", &gui_tok)
            .body(axum::body::Body::from(
                serde_json::to_vec(&json!({ "target": snap_id })).unwrap(),
            ))
            .unwrap();
        let rb_resp = app.clone().oneshot(rb_req).await.unwrap();
        assert_eq!(rb_resp.status(), StatusCode::OK);
        let rb_json: Value = serde_json::from_slice(&rb_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert!(rb_json["safety_snap_id"].as_str().is_some());

        // Verify live graph immediately reflects rolled-back state (0 hot chunks!)
        let g2_req = axum::http::Request::builder()
            .method("GET")
            .uri("/api/v1/graph/personal")
            .header("x-gui-token", &gui_tok)
            .body(axum::body::Body::empty())
            .unwrap();
        let g2_json: Value = serde_json::from_slice(
            &app.clone().oneshot(g2_req).await.unwrap().into_body().collect().await.unwrap().to_bytes(),
        )
        .unwrap();
        assert_eq!(g2_json["total_hot_chunks"], 0);
    }

    async fn post_mcp_as(
        app: &Router,
        uri: &str,
        email: &str,
        role: &str,
        body: Value,
    ) -> (StatusCode, Value) {
        let req = axum::http::Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json")
            .header("x-agent-name", "openwebui")
            .header("x-openwebui-user-email", email)
            .header("x-openwebui-user-role", role)
            .header("x-inference-locality", "local")
            .body(axum::body::Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        let st = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let json: Value = serde_json::from_slice(&bytes).unwrap();
        (st, json)
    }

    #[tokio::test]
    async fn enterprise_ldap_isolation_team_scopes_and_admin_proposals() {
        let dir = TempDir::new().unwrap();
        let (key, _) = generate_new_master_key().unwrap();
        let mut cfg = BrainRustConfig {
            embedder: EmbedderConfig::DeterministicHash { vector_dims: 384 },
            trust_openwebui_headers: true,
            ..Default::default()
        };
        let gui_tok = cfg.ensure_gui_token();
        let models = Arc::new(MemoryModels::deterministic(384));
        let state = Arc::new(McpState::new(dir.path().to_path_buf(), key, cfg, models).unwrap());
        state.ensure_standard_vaults().await.unwrap();
        let app = build_router(Arc::clone(&state));

        // 1. Default policy: Alice writes to her private vault AND to shared directly
        let (st, r1) = post_mcp_as(
            &app,
            "/mcp",
            "alice@acme.com",
            "user",
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "stage_note",
                    "arguments": { "content": "ALICE_PRIVATE_SECRET_NOTE: Q4 draft roadmap." }
                }
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(r1["result"]["isError"], false);
        assert!(r1["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("user_alice_acme_com"));

        // Bob cannot see Alice's private note via default search, archive(all), or explicit vault targeting
        let (_, bob_search) = post_mcp_as(
            &app,
            "/mcp",
            "bob@acme.com",
            "user",
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "search_archive",
                    "arguments": { "query": "ALICE_PRIVATE_SECRET_NOTE", "vault": "all" }
                }
            }),
        )
        .await;
        assert!(!bob_search["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("ALICE_PRIVATE_SECRET_NOTE"));

        let (_, bob_explicit) = post_mcp_as(
            &app,
            "/mcp",
            "bob@acme.com",
            "user",
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "search_memory",
                    "arguments": { "query": "roadmap", "vault": "user_alice_acme_com" }
                }
            }),
        )
        .await;
        assert_eq!(bob_explicit["result"]["isError"], true);
        assert!(bob_explicit["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("Access denied"));

        // 2. Scoped team endpoint `/mcp?team=engineering` isolates team_engineering from unscoped Bob
        let (_, eng_write) = post_mcp_as(
            &app,
            "/mcp?team=engineering",
            "alice@acme.com",
            "user",
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "stage_note",
                    "arguments": { "vault": "team", "content": "ENG_INTERNAL: Cluster runs on Rust 1.89." }
                }
            }),
        )
        .await;
        assert_eq!(eng_write["result"]["isError"], false);

        let (_, bob_unscoped_eng) = post_mcp_as(
            &app,
            "/mcp",
            "bob@acme.com",
            "user",
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "search_memory",
                    "arguments": { "query": "ENG_INTERNAL", "vault": "team_engineering" }
                }
            }),
        )
        .await;
        assert_eq!(bob_unscoped_eng["result"]["isError"], true);

        let (_, bob_scoped_eng) = post_mcp_as(
            &app,
            "/mcp?team=engineering",
            "bob@acme.com",
            "user",
            json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "search_memory",
                    "arguments": { "query": "ENG_INTERNAL" }
                }
            }),
        )
        .await;
        assert!(bob_scoped_eng["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("ENG_INTERNAL"));

        // 3. Configure `shared` write_policy = propose -> Alice's write queues as proposal until Admin approves
        let pol_req = axum::http::Request::builder()
            .method("POST")
            .uri("/api/v1/vaults/shared/policy")
            .header("content-type", "application/json")
            .header("x-gui-token", &gui_tok)
            .body(axum::body::Body::from(
                serde_json::to_vec(&json!({ "write_policy": "propose" })).unwrap(),
            ))
            .unwrap();
        assert_eq!(app.clone().oneshot(pol_req).await.unwrap().status(), StatusCode::OK);

        let (_, alice_prop) = post_mcp_as(
            &app,
            "/mcp",
            "alice@acme.com",
            "user",
            json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "stage_note",
                    "arguments": {
                        "vault": "shared",
                        "project": "policy",
                        "content": "SHARED_APPROVED_RULE: Two reviewers required for prod deploys."
                    }
                }
            }),
        )
        .await;
        let prop_text = alice_prop["result"]["content"][0]["text"].as_str().unwrap();
        assert!(prop_text.contains("Submitted proposal `prop:"));

        // Extract prop_id
        let prop_id = prop_text
            .split('`')
            .find(|s| s.starts_with("prop:"))
            .unwrap()
            .to_string();

        // Not yet visible in shared search before approval
        let (_, before_appr) = post_mcp_as(
            &app,
            "/mcp",
            "bob@acme.com",
            "user",
            json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": { "name": "search_memory", "arguments": { "query": "SHARED_APPROVED_RULE" } }
            }),
        )
        .await;
        assert!(!before_appr["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("SHARED_APPROVED_RULE"));

        // Non-admin Bob cannot approve it
        let (_, bob_try_appr) = post_mcp_as(
            &app,
            "/mcp",
            "bob@acme.com",
            "user",
            json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "brainrust_control",
                    "arguments": { "action": "approve_proposal", "target_id": prop_id, "vault": "shared" }
                }
            }),
        )
        .await;
        assert_eq!(bob_try_appr["result"]["isError"], true);

        // Admin approves via MCP chat -> immediately searchable by Bob!
        let (_, admin_appr) = post_mcp_as(
            &app,
            "/mcp",
            "admin@acme.com",
            "admin",
            json!({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "brainrust_control",
                    "arguments": { "action": "approve_proposal", "target_id": prop_id, "vault": "shared" }
                }
            }),
        )
        .await;
        assert_eq!(admin_appr["result"]["isError"], false);

        let (_, after_appr) = post_mcp_as(
            &app,
            "/mcp",
            "bob@acme.com",
            "user",
            json!({
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": { "name": "search_memory", "arguments": { "query": "SHARED_APPROVED_RULE" } }
            }),
        )
        .await;
        assert!(after_appr["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("SHARED_APPROVED_RULE"));

        // 4. Distill training dataset via /api/v1/distill (shared succeeds; breakglass strictly rejected)
        let dist_dir = dir.path().join("distill_shared");
        let dist_req = axum::http::Request::builder()
            .method("POST")
            .uri("/api/v1/distill")
            .header("content-type", "application/json")
            .header("x-gui-token", &gui_tok)
            .body(axum::body::Body::from(
                serde_json::to_vec(&json!({
                    "vault": "shared",
                    "format": "chatml",
                    "force": true,
                    "out_dir": dist_dir.to_string_lossy()
                }))
                .unwrap(),
            ))
            .unwrap();
        assert_eq!(app.clone().oneshot(dist_req).await.unwrap().status(), StatusCode::OK);
        assert!(dist_dir.join("train.jsonl").exists());
        assert!(dist_dir.join("eval.jsonl").exists());
        assert!(dist_dir.join("manifest.json").exists());

        let dist_bg = axum::http::Request::builder()
            .method("POST")
            .uri("/api/v1/distill")
            .header("content-type", "application/json")
            .header("x-gui-token", &gui_tok)
            .body(axum::body::Body::from(
                serde_json::to_vec(&json!({ "vault": "breakglass", "force": true })).unwrap(),
            ))
            .unwrap();
        assert_eq!(
            app.clone().oneshot(dist_bg).await.unwrap().status(),
            StatusCode::BAD_REQUEST
        );
    }
}
