//! Exercise both HTTP response paths through the public client API.
#![cfg(feature = "transport")]

use acton_llm::{
    build_client, ClientRequest, LLMError, LLMStreamEvent, Message, ProviderConfig, StopReason,
    Usage,
};
use axum::{response::IntoResponse, routing::post, Json, Router};
use futures::StreamExt;
use serde_json::{json, Value};
use tokio::net::TcpListener;

async fn serve(path: &str, full: Value, events: &[Value]) -> String {
    let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = socket.local_addr().unwrap();
    let mut sse = String::new();
    for event in events {
        sse.push_str("data: ");
        sse.push_str(&event.to_string());
        sse.push_str("\n\n");
    }
    if path == "/v1/chat/completions" {
        sse.push_str("data: [DONE]\n\n");
    }
    let reply = move |Json(request): Json<Value>| async move {
        if request["stream"] == true {
            ([("content-type", "text/event-stream")], sse).into_response()
        } else {
            Json(full).into_response()
        }
    };
    let router = Router::new().route(path, post(reply));
    tokio::spawn(async move { axum::serve(socket, router).await });
    format!("http://{address}")
}

async fn check_both(
    config: ProviderConfig,
    expected_fragments: &[&str],
    expected_usage: Usage,
) -> Result<(), LLMError> {
    let client = build_client(&config)?;
    let messages = [Message::user("Hello")];
    let reply = client.send_request(ClientRequest::new(&messages)).await?;
    assert_eq!(reply.content, "answer");
    assert_eq!(
        reply.reasoning,
        (!expected_fragments.is_empty()).then(|| expected_fragments.concat())
    );
    assert_eq!(reply.usage, expected_usage);
    assert_eq!(reply.stop_reason, StopReason::EndTurn);

    let mut stream = client
        .send_streaming_request(ClientRequest::new(&messages))
        .await?;
    let mut fragments = Vec::new();
    let mut answer = String::new();
    while let Some(event) = stream.next().await {
        match event? {
            LLMStreamEvent::Start { .. } => {}
            LLMStreamEvent::Reasoning { text } => {
                assert!(
                    answer.is_empty(),
                    "reasoning should precede the scripted answer"
                );
                fragments.push(text);
            }
            LLMStreamEvent::Token { text } => answer.push_str(&text),
            LLMStreamEvent::End { stop_reason, usage } => {
                assert_eq!(fragments, expected_fragments);
                assert_eq!(answer, reply.content);
                assert_eq!(usage, reply.usage);
                assert_eq!(stop_reason, reply.stop_reason);
                return Ok(());
            }
            other => panic!("unexpected event {other:?}"),
        }
    }
    panic!("missing End event")
}

async fn openai(message: Value, deltas: &[Value], usage: Value) -> ProviderConfig {
    let full = json!({
        "id":"chat", "choices":[{"index":0,"finish_reason":"stop","message":message}],
        "usage":usage
    });
    let mut events: Vec<_> = deltas
        .iter()
        .map(|delta| json!({"id":"chat","choices":[{"index":0,"delta":delta}]}))
        .collect();
    events.push(json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}));
    events.push(json!({"choices":[],"usage":usage}));
    let base = serve("/v1/chat/completions", full, &events).await;
    ProviderConfig::openai_compatible(format!("{base}/v1"), "judge")
}

#[tokio::test]
async fn openai_keeps_aliases_and_answer_in_the_same_delta_separate() -> Result<(), LLMError> {
    let config = openai(
        json!({"role":"assistant","content":"answer","reasoning_content":"a b","reasoning":"duplicate"}),
        &[
            json!({"reasoning_content":"a","reasoning":"duplicate"}),
            json!({"reasoning_content":null,"reasoning":" "}),
            json!({"reasoning":"b","content":"answer"}),
        ],
        json!({"prompt_tokens":7,"completion_tokens":5,"completion_tokens_details":{"reasoning_tokens":3}}),
    ).await;
    check_both(
        config,
        &["a", " ", "b"],
        Usage {
            input_tokens: 7,
            output_tokens: 5,
            reasoning_tokens: 3,
            ..Usage::default()
        },
    )
    .await
}

#[tokio::test]
async fn compatible_server_can_use_reasoning_and_a_top_level_token_count() -> Result<(), LLMError> {
    let config = openai(
        json!({"role":"assistant","content":"answer","reasoning":"plan"}),
        &[
            json!({"reasoning_content":"","reasoning":"plan"}),
            json!({"content":"answer"}),
        ],
        json!({"completion_tokens":5,"reasoning_tokens":2}),
    )
    .await;
    check_both(
        config,
        &["plan"],
        Usage {
            output_tokens: 5,
            reasoning_tokens: 2,
            ..Usage::default()
        },
    )
    .await
}

#[tokio::test]
async fn disabled_reasoning_has_no_text_or_events() -> Result<(), LLMError> {
    let config = openai(
        json!({"role":"assistant","content":"answer"}),
        &[
            json!({"reasoning_content":"","reasoning":null}),
            json!({"content":"answer","reasoning":{"metadata":"opaque"}}),
        ],
        Value::Null,
    )
    .await;
    check_both(config, &[], Usage::default()).await
}

#[tokio::test]
async fn anthropic_assembles_thinking_without_signatures_or_redactions() -> Result<(), LLMError> {
    let usage =
        json!({"input_tokens":7,"output_tokens":5,"output_tokens_details":{"thinking_tokens":3}});
    let full = json!({
        "id":"msg","model":"claude","stop_reason":"end_turn","usage":usage,
        "content":[
            {"type":"thinking","thinking":"first ","signature":"opaque"},
            {"type":"redacted_thinking","data":"hidden"},
            {"type":"thinking","thinking":"second","signature":"opaque"},
            {"type":"text","text":"answer"}
        ]
    });
    let events = [
        json!({"type":"message_start","message":{"id":"msg","usage":{"input_tokens":7,"output_tokens":1}}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"first"}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":" "}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"opaque"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"hidden"}}),
        json!({"type":"content_block_stop","index":1}),
        json!({"type":"content_block_start","index":2,"content_block":{"type":"thinking","thinking":""}}),
        json!({"type":"content_block_delta","index":2,"delta":{"type":"thinking_delta","thinking":"second"}}),
        json!({"type":"content_block_stop","index":2}),
        json!({"type":"content_block_delta","index":3,"delta":{"type":"text_delta","text":"answer"}}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},
            "usage":{"output_tokens":5,"output_tokens_details":{"thinking_tokens":3}}}),
        json!({"type":"message_stop"}),
    ];
    let base = serve("/v1/messages", full, &events).await;
    check_both(
        ProviderConfig::anthropic("key").with_base_url(base),
        &["first", " ", "second"],
        Usage {
            input_tokens: 7,
            output_tokens: 5,
            reasoning_tokens: 3,
            ..Usage::default()
        },
    )
    .await
}

#[tokio::test]
async fn withheld_thinking_can_still_have_a_reported_count() -> Result<(), LLMError> {
    let usage = json!({"output_tokens":5,"output_tokens_details":{"thinking_tokens":3}});
    let full = json!({
        "id":"msg","model":"claude","stop_reason":"end_turn","usage":usage,
        "content":[{"type":"redacted_thinking","data":"hidden"},{"type":"text","text":"answer"}]
    });
    let events = [
        json!({"type":"content_block_start","index":0,"content_block":{"type":"redacted_thinking","data":"hidden"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"answer"}}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":usage}),
    ];
    let base = serve("/v1/messages", full, &events).await;
    check_both(
        ProviderConfig::anthropic("key").with_base_url(base),
        &[],
        Usage {
            output_tokens: 5,
            reasoning_tokens: 3,
            ..Usage::default()
        },
    )
    .await
}
