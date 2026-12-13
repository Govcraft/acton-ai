#![cfg(feature = "transport")]

use acton_llm::{build_client, LLMError, Message, ProviderConfig, StopReason};
use axum::{routing::post, Json, Router};
use serde_json::{json, Value};
use std::time::Duration;
use tokio::net::TcpListener;

async fn respond(Json(body): Json<Value>) -> Json<Value> {
    assert_eq!(body["model"], "local-model");
    assert_eq!(body["messages"][0]["content"], "Hello");
    assert_eq!(body["stream"], false);
    Json(json!({
        "id": "completion",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Hi"},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": 1,
            "prompt_tokens_details": {"cached_tokens": 5}
        }
    }))
}

#[tokio::test]
async fn endpoint_override_routes_to_the_new_server_and_normalizes_usage() -> Result<(), LLMError> {
    let socket = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("loopback listener");
    let address = socket.local_addr().expect("bound address");
    let router = Router::new().route("/custom/chat/completions", post(respond));
    let server = tokio::spawn(async move { axum::serve(socket, router).await });

    let config = ProviderConfig::openai_compatible(format!("http://{address}/old"), "local-model")
        .with_base_url(format!("http://{address}/custom"))
        .with_timeout(Duration::from_secs(5));
    let client = build_client(&config)?;
    let reply = client
        .send_request(&[Message::user("Hello")], None, None, None)
        .await?;
    server.abort();

    assert_eq!(reply.content, "Hi");
    assert_eq!(reply.stop_reason, StopReason::EndTurn);
    assert_eq!(reply.usage.input_tokens, 7);
    assert_eq!(reply.usage.cache_read_tokens, 5);
    assert_eq!(reply.usage.total_tokens(), 13);
    Ok(())
}
