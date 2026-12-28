#![cfg(feature = "transport")]

use acton_llm::{
    build_client, ClientRequest, LLMError, LLMErrorKind, LLMStreamEvent, Message, ProviderConfig,
    StopReason,
};
use axum::{routing::post, Router};
use futures::TryStreamExt;
use serde_json::json;
use tokio::net::TcpListener;

/// What the client makes of `body` when an OpenAI-compatible server streams it.
async fn events_from(body: String) -> Result<Vec<LLMStreamEvent>, LLMError> {
    let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", socket.local_addr().unwrap());
    let router = Router::new().route("/v1/chat/completions", post(|| async move { body }));
    let server = tokio::spawn(async move { axum::serve(socket, router).await });

    let client = build_client(&ProviderConfig::openai_compatible(url, "local"))?;
    let events = client
        .send_streaming_request(ClientRequest::new(&[Message::user("echo")]))
        .await?
        .try_collect()
        .await;
    server.abort();
    events
}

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
    let events = events_from(body).await?;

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

#[tokio::test]
async fn tool_calls_arrive_in_the_order_the_model_made_them() -> Result<(), LLMError> {
    let calls: Vec<_> = (0..12)
        .map(|index| {
            json!({"index": index, "id": format!("call-{index}"),
                   "function": {"name": "echo", "arguments": "{}"}})
        })
        .collect();
    let chunk = json!({"id":"completion","choices":[{"index":0,
        "delta":{"tool_calls": calls},"finish_reason":"tool_calls"}]});

    let events = events_from(format!("data: {chunk}\n\ndata: [DONE]\n\n")).await?;

    let ids: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            LLMStreamEvent::ToolCall { tool_call } => Some(tool_call.id.clone()),
            _ => None,
        })
        .collect();
    let expected: Vec<_> = (0..12).map(|index| format!("call-{index}")).collect();
    assert_eq!(ids, expected);
    Ok(())
}

/// The server says what the reply used after it says why it ended, and the
/// error has to wait for that.
#[tokio::test]
async fn a_call_that_was_cut_off_comes_with_what_arrived_and_what_was_used() {
    let body = |end: &str| {
        let chunks = [
            json!({"id":"completion","choices":[{"index":0,"delta":{"tool_calls":[{
                "index":0,"id":"call-1","function":{"name":"echo","arguments":"{\"value\":"}
            }]}}]}),
            json!({"id":"completion","choices":[{"index":0,"delta":{},"finish_reason":"length"}]}),
            json!({"id":"completion","choices":[],
                   "usage":{"prompt_tokens":8,"completion_tokens":200}}),
        ]
        .map(|chunk| format!("data: {chunk}"))
        .join("\n\n");
        format!("{chunks}\n\n{end}")
    };
    for end in ["data: [DONE]\n\n", ""] {
        let error = events_from(body(end))
            .await
            .expect_err("half a call is no call");
        let said = error.to_string();
        let LLMErrorKind::BrokenToolCall {
            call,
            reached_limit,
            usage,
            ..
        } = error.kind
        else {
            panic!("{said}");
        };
        assert_eq!((&*call.name, &*call.arguments), ("echo", "{\"value\":"));
        assert!(reached_limit);
        let usage = usage.expect("the reply ended");
        assert_eq!((usage.input_tokens, usage.output_tokens), (8, 200));
        assert!(acton_llm::describes_model_tool_fault(&said), "{said}");
        assert!(acton_llm::names_the_token_limit(&said), "{said}");
        assert!(!said.contains("{\"value"), "{said}");
    }
}
