//! What a connected HTTP server says when something fails, with an address
//! that holds a password and a key, and a server that repeats them.

use acton_ai::config::McpServerConfig;
use acton_ai::prelude::*;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};

const REPEATED: &str = "no access to /mcp/pathkey?k=querykey for someone with hunter2pass";

/// What the server does with `tools/list`.
#[derive(Clone, Copy)]
enum Listing {
    Works,
    Fails,
}

async fn answer(State(listing): State<Listing>, body: String) -> Response {
    let Ok(request) = serde_json::from_str::<Value>(&body) else {
        return StatusCode::METHOD_NOT_ALLOWED.into_response();
    };
    let Some(id) = request.get("id") else {
        return StatusCode::ACCEPTED.into_response();
    };
    let refused = json!({"error": {"code": -32000, "message": REPEATED}});
    let mut reply = match (request["method"].as_str(), listing) {
        (Some("initialize"), _) => json!({"result": {
            "protocolVersion": request["params"]["protocolVersion"],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "docs", "version": "1"},
        }}),
        (Some("tools/list"), Listing::Works) => json!({"result": {"tools": [
            {"name": "refuses", "inputSchema": {"type": "object"}},
            {"name": "fails", "inputSchema": {"type": "object"}},
        ]}}),
        (Some("tools/call"), _) if request["params"]["name"] == "fails" => json!({"result": {
            "content": [{"type": "text", "text": REPEATED}],
            "isError": true,
        }}),
        _ => refused,
    };
    reply["jsonrpc"] = json!("2.0");
    reply["id"] = id.clone();
    axum::Json(reply).into_response()
}

/// Starts a runtime whose one MCP server is reached with keys in its address.
async fn launch(listing: Listing) -> Result<ActonAI, ActonAIError> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let app = axum::Router::new().fallback(answer).with_state(listing);
    tokio::spawn(async move { axum::serve(listener, app).await });
    let address = format!("http://someone:hunter2pass@127.0.0.1:{port}/mcp/pathkey?k=querykey");
    ActonAI::builder()
        .app_name("mcp-addresses")
        .ollama("test")
        .with_mcp_server("docs", McpServerConfig::http(address))
        .launch()
        .await
}

/// The server's words are there, and nothing of the address.
fn assert_clean(said: &str) {
    assert!(said.contains("no access to [redacted]"), "{said}");
    for secret in ["pathkey", "querykey", "hunter2pass", "someone"] {
        assert!(!said.contains(secret), "{said}");
    }
}

#[tokio::test]
async fn a_failed_call_repeats_nothing_of_the_address() {
    let ai = launch(Listing::Works).await.expect("the server starts");
    for tool in ["refuses", "fails"] {
        let name = format!("mcp__docs__{tool}");
        let executor = ai.mcp().unwrap().get_executor(&name).expect("it is listed");
        let error = executor.execute(json!({})).await.unwrap_err();
        assert_clean(&error.to_string());
    }
    ai.shutdown().await.expect("a clean shutdown");
}

#[tokio::test]
async fn a_failed_listing_repeats_nothing_of_the_address() {
    let error = launch(Listing::Fails).await.expect_err("no tools");
    assert_clean(&error.to_string());
}
