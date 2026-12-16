use crate::protocol::{handle_jsonrpc_payload, McpRequestContext};
use crate::state::McpState;
use anyhow::Result;
use brainrust_core::{CallerContext, InferenceLocality};
use serde_json::Value;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tracing::warn;

/// Run the newline-delimited JSON-RPC stdio MCP server.
/// Never writes logs to stdout; stdout is reserved strictly for JSON-RPC frames.
pub async fn run_stdio(state: Arc<McpState>) -> Result<()> {
    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut lines = BufReader::new(stdin).lines();

    let req_ctx = McpRequestContext::local_admin(CallerContext {
        user_id: "local".to_string(),
        agent_id: "stdio-client".to_string(),
        inference_locality: InferenceLocality::Local,
    });

    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let payload: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                warn!("Malformed JSON-RPC frame on stdio: {err}");
                let err_resp = serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": format!("Parse error: {err}") }
                });
                let mut out_bytes = serde_json::to_vec(&err_resp)?;
                out_bytes.push(b'\n');
                stdout.write_all(&out_bytes).await?;
                stdout.flush().await?;
                continue;
            }
        };

        let outcome = handle_jsonrpc_payload(&state, &req_ctx, payload, Some("stdio")).await;
        if let Some(resp) = outcome.body {
            let mut out_bytes = serde_json::to_vec(&resp)?;
            out_bytes.push(b'\n');
            stdout.write_all(&out_bytes).await?;
            stdout.flush().await?;
        }
    }

    Ok(())
}
