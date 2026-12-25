#![cfg(feature = "transport")]

use acton_llm::{
    build_client, ClientRequest, LLMError, Message, ProviderConfig, SamplingParams, StopReason,
};
use axum::{routing::post, Json, Router};
use serde_json::{json, Value};
use std::time::Duration;
use tokio::net::TcpListener;

#[tokio::test]
async fn only_compatible_providers_send_configured_top_k_in_both_modes() -> Result<(), LLMError> {
    let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", socket.local_addr().unwrap());
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let router = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let tx = tx.clone();
            async move {
                tx.send(body).await.unwrap();
                Json(json!({
                    "id": "completion",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hi"},
                        "finish_reason": "stop"
                    }]
                }))
            }
        }),
    );
    let server = tokio::spawn(async move { axum::serve(socket, router).await });
    let messages = [Message::user("Hello")];
    let defaults = SamplingParams::new().with_seed(42).with_temperature(1.0);
    for (config, supports_top_k) in [
        (ProviderConfig::openai_compatible(&url, "local"), true),
        (ProviderConfig::ollama("local").with_base_url(&url), true),
        (ProviderConfig::openai("key").with_base_url(&url), false),
    ] {
        let client = build_client(&config)?;
        for params in [defaults.clone().with_top_k(1), defaults.clone()] {
            for stream in [false, true] {
                if stream {
                    drop(
                        client
                            .send_streaming_request(ClientRequest::new(&messages).sampling(&params))
                            .await?,
                    );
                } else {
                    client
                        .send_request(ClientRequest::new(&messages).sampling(&params))
                        .await?;
                }
                let body = rx.recv().await.unwrap();
                assert_eq!(body["stream"], stream);
                assert_eq!(body["seed"], 42);
                assert_eq!(body["temperature"], 1.0);
                let expected = params.top_k.filter(|_| supports_top_k).map(Value::from);
                assert_eq!(body.get("top_k"), expected.as_ref());
            }
        }
    }
    server.abort();
    Ok(())
}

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
        .send_request(ClientRequest::new(&[Message::user("Hello")]))
        .await?;
    server.abort();

    assert_eq!(reply.content, "Hi");
    assert_eq!(reply.stop_reason, StopReason::EndTurn);
    assert_eq!(reply.usage.input_tokens, 7);
    assert_eq!(reply.usage.cache_read_tokens, 5);
    assert_eq!(reply.usage.total_tokens(), 13);
    Ok(())
}
