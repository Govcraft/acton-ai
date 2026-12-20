//! The public clients must apply provider extensions even without a runtime.
#![cfg(feature = "transport")]

use acton_llm::{build_client, LLMError, Message, ProviderConfig, SamplingParams};
use axum::{routing::post, Json, Router};
use serde_json::{json, Value};
use tokio::net::TcpListener;

#[tokio::test]
async fn extra_body_is_scoped_to_each_request_on_all_providers() -> Result<(), LLMError> {
    let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", socket.local_addr().unwrap());
    let url = format!("{base}/v1");
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let capture = post(move |Json(body): Json<Value>| {
        let tx = tx.clone();
        async move {
            tx.send(body).await.unwrap();
            // A minimal response readable by both non-streaming clients.
            Json(json!({
                "id": "completion", "model": "local",
                "content": [{"type": "text", "text": "Hi"}], "stop_reason": "end_turn",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hi"},
                    "finish_reason": "stop"
                }]
            }))
        }
    });
    let router = Router::new()
        .route("/v1/chat/completions", capture.clone())
        .route("/v1/messages", capture);
    let server = tokio::spawn(async move { axum::serve(socket, router).await });
    let messages = [Message::user("Hello")];
    let defaults = json!({
        "lora": [{"id": 0, "scale": 0}],
        "chat_template_kwargs": {"model": "other", "enable_thinking": true},
        "custom": [1, false, null]
    });
    let params = SamplingParams::new()
        .with_temperature(0.25)
        .with_extra_body(json!({
            "lora": [{"id": 0, "scale": 1}],
            "chat_template_kwargs": {"enable_thinking": false},
            "new_option": {"tools": 2}
        }))?;
    for config in [
        ProviderConfig::openai_compatible(&url, "local"),
        ProviderConfig::ollama("local").with_base_url(&url),
        ProviderConfig::openai("key").with_base_url(&url),
        ProviderConfig::anthropic("key").with_base_url(&base),
    ] {
        let config = config
            .with_model("local")
            .with_extra_body(defaults.clone())?;
        let client = build_client(&config)?;
        for stream in [false, true] {
            for sampling in [Some(&params), None] {
                if stream {
                    drop(
                        client
                            .send_streaming_request(&messages, None, sampling, None)
                            .await?,
                    );
                } else {
                    client.send_request(&messages, None, sampling, None).await?;
                }
                let body = rx.recv().await.unwrap();
                assert_eq!(body["stream"], stream);
                assert_eq!(body["model"], "local");
                assert_eq!(body["messages"][0]["role"], "user");
                assert!(body.get("extra_body").is_none());
                assert!(body.get("tools").is_none());
                assert_eq!(body["custom"], defaults["custom"]);
                if sampling.is_some() {
                    assert_eq!(body["temperature"], 0.25);
                    assert_eq!(body["lora"], json!([{"id": 0, "scale": 1}]));
                    assert_eq!(
                        body["chat_template_kwargs"],
                        json!({"enable_thinking": false})
                    );
                    assert_eq!(body["new_option"], json!({"tools": 2}));
                } else {
                    assert_eq!(body["lora"], defaults["lora"]);
                    assert_eq!(
                        body["chat_template_kwargs"],
                        defaults["chat_template_kwargs"]
                    );
                    assert!(body.get("temperature").is_none());
                    assert!(body.get("new_option").is_none());
                }
            }
        }
    }
    server.abort();
    Ok(())
}
