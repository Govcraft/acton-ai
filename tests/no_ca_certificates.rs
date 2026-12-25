//! Runs the CLI on a system that has no CA certificates, as in a slim
//! container image. The HTTP clients of MCP and telemetry used to panic
//! there, even for a server reached over plain HTTP.
#![cfg(all(target_os = "linux", feature = "otel"))]
mod mock_llm;

use axum::{http::StatusCode, response::IntoResponse, routing::post, Json, Router};
use mock_llm::{provider_toml, tool_named, MockServer, Round};
use serde_json::{json, Value};
use std::process::Stdio;

/// An MCP server with one tool, answering in plain JSON.
async fn mcp(Json(call): Json<Value>) -> axum::response::Response {
    let result = match call["method"].as_str() {
        Some("initialize") => json!({
            "protocolVersion": call["params"]["protocolVersion"],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "stock", "version": "1"},
        }),
        Some("tools/list") => json!({
            "tools": [{"name": "count", "inputSchema": {"type": "object"}}],
        }),
        _ => return StatusCode::ACCEPTED.into_response(),
    };
    Json(json!({"jsonrpc": "2.0", "id": call["id"], "result": result})).into_response()
}

#[tokio::test]
async fn mcp_and_telemetry_work_without_system_certificates() {
    let app = Router::new()
        .route(
            "/mcp",
            post(mcp).get(|| async { StatusCode::METHOD_NOT_ALLOWED }),
        )
        // The telemetry collector.
        .fallback(|| async { StatusCode::OK });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let server = MockServer::start(vec![Round::text("done")]).await;
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("acton-ai.toml");
    std::fs::write(
        &config,
        format!(
            r#"{}
            [mcp_servers.stock]
            url = "http://{address}/mcp"
            [telemetry]
            otlp_endpoint = "http://{address}"
            [jobs.work]
            system_prompt = "Do the work."
            message_template = "Go."
            "#,
            provider_toml("local", &server, "mock-model")
        ),
    )
    .unwrap();
    let empty = dir.path().join("empty.pem");
    std::fs::write(&empty, "").unwrap();

    let output = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .arg("--config")
        .arg(&config)
        .args(["run-job", "work"])
        .env_remove("ACTON_SESSION")
        // Where the system's certificates are read from, in place of the
        // usual directories.
        .env("SSL_CERT_FILE", &empty)
        .env_remove("SSL_CERT_DIR")
        .env("HOME", dir.path())
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .unwrap();

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{output:?}");
    assert!(!stderr.contains("panicked"), "{stderr}");
    let requests = server.requests();
    assert!(
        tool_named(&requests[0], "mcp__stock__count").is_some(),
        "the MCP server's tool is offered: {}\n{stderr}",
        requests[0]
    );
}
