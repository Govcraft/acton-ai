#![cfg(feature = "transport")]

use acton_llm::{build_client, LLMError, LLMStreamEvent, Message, ProviderConfig, StopReason};
use axum::{routing::post, Router};
use futures::TryStreamExt;
use serde_json::json;
use tokio::net::TcpListener;

#[tokio::test]
async fn repeated_stop_at_eof_keeps_a_split_tool_call_and_its_usage() -> Result<(), LLMError> {
    // Ollama can finish a tool call with "stop". The final usage line has
    // neither a newline nor [DONE], so the client reads it in a later batch.
    let body = [
        json!({"id":"completion","choices":[{"index":0,"delta":{"tool_calls":[{
            "index":0,"id":"call-1","function":{"name":"echo","arguments":"{\"value\":"}
        }]}}]}),
        json!({"id":"completion","choices":[{"index":0,"delta":{"tool_calls":[{
            "index":0,"function":{"arguments":"42}"}
        }]},"finish_reason":"stop"}]}),
        json!({"id":"completion","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],
               "usage":{"prompt_tokens":8,"completion_tokens":3}}),
    ]
    .map(|chunk| format!("data: {chunk}"))
    .join("\n\n");
    let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", socket.local_addr().unwrap());
    let router = Router::new().route("/v1/chat/completions", post(|| async move { body }));
    let server = tokio::spawn(async move { axum::serve(socket, router).await });

    let client = build_client(&ProviderConfig::ollama("local").with_base_url(url))?;
    let events: Vec<_> = client
        .send_streaming_request(&[Message::user("echo")], None, None, None)
        .await?
        .try_collect()
        .await?;
    server.abort();

    let [LLMStreamEvent::Start { id }, LLMStreamEvent::ToolCall { tool_call }, LLMStreamEvent::End { stop_reason, usage }] =
        events.as_slice()
    else {
        panic!("expected one call followed by one terminal event, got {events:?}");
    };
    assert_eq!(id, "completion");
    assert_eq!(tool_call.id, "call-1");
    assert_eq!(tool_call.arguments, json!({"value": 42}));
    assert_eq!(*stop_reason, StopReason::ToolUse);
    assert_eq!(usage.total_tokens(), 11);
    Ok(())
}
