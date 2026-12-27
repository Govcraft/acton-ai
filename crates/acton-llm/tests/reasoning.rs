//! Exercise both HTTP response paths through the public client API.
#![cfg(feature = "transport")]

use acton_llm::{
    build_client, ClientRequest, LLMError, LLMStreamEvent, Message, ProviderConfig, ReasoningField,
    ReasoningKept, ReasoningState, StopReason, Usage,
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
            // Kept to send back, and the same in both response modes.
            LLMStreamEvent::ReasoningState { state } => {
                assert_eq!(state.text, expected_fragments.concat());
                assert_eq!(Some(state), reply.reasoning_state);
            }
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
async fn anthropic_shows_thinking_without_signatures_or_redactions() -> Result<(), LLMError> {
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
        json!({"type":"content_block_delta","index":2,"delta":{"type":"signature_delta","signature":"opaque"}}),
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

/// A server that answers every request the same way and keeps the requests.
async fn listening(
    message: Value,
    deltas: &[Value],
) -> (String, std::sync::Arc<std::sync::Mutex<Vec<Value>>>) {
    let kept = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let full = json!({
        "id":"chat", "choices":[{"index":0,"finish_reason":"stop","message":message}]
    });
    let mut sse = String::new();
    for delta in deltas {
        let chunk = json!({"id":"chat","choices":[{"index":0,"delta":delta}]});
        sse.push_str(&format!("data: {chunk}\n\n"));
    }
    let end = json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]});
    sse.push_str(&format!("data: {end}\n\ndata: [DONE]\n\n"));
    let requests = std::sync::Arc::clone(&kept);
    let reply = move |Json(request): Json<Value>| async move {
        let streams = request["stream"] == true;
        requests.lock().unwrap().push(request);
        if streams {
            ([("content-type", "text/event-stream")], sse).into_response()
        } else {
            Json(full).into_response()
        }
    };
    let router = Router::new().route("/v1/chat/completions", post(reply));
    let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = socket.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(socket, router).await });
    (format!("http://user:secret@{address}/v1"), kept)
}

/// The reasoning a reply is kept with, asked for whole and as a stream.
async fn kept_from(config: &ProviderConfig) -> [Option<ReasoningState>; 2] {
    let client = build_client(config).unwrap();
    let messages = [Message::user("Hello")];
    let whole = client
        .send_request(ClientRequest::new(&messages))
        .await
        .unwrap()
        .reasoning_state;
    let mut events = client
        .send_streaming_request(ClientRequest::new(&messages))
        .await
        .unwrap();
    let mut streamed = None;
    while let Some(event) = events.next().await {
        match event.unwrap() {
            LLMStreamEvent::ReasoningState { state } => {
                assert!(streamed.replace(state).is_none(), "sent once");
            }
            LLMStreamEvent::End { .. } => break,
            _ => {}
        }
    }
    [whole, streamed]
}

#[tokio::test]
async fn reasoning_goes_back_only_in_the_field_the_provider_is_set_to() {
    let (base, requests) = listening(
        json!({"role":"assistant","content":"answer","reasoning_content":"a plan"}),
        &[
            json!({"reasoning_content":"a "}),
            json!({"reasoning_content":"plan"}),
            json!({"content":"answer"}),
        ],
    )
    .await;
    let plain = ProviderConfig::openai_compatible(base, "thinker");

    // Not asked for: nothing is kept, and nothing is sent back even when a
    // history has some.
    assert_eq!(kept_from(&plain).await, [None, None]);

    for (field, name) in [
        (ReasoningField::ReasoningContent, "reasoning_content"),
        (ReasoningField::Reasoning, "reasoning"),
    ] {
        let config = plain.clone().with_reasoning_field(field);
        let [whole, streamed] = kept_from(&config).await;
        assert_eq!(whole, streamed);
        let state = whole.expect("reasoning to send back");
        assert_eq!(state.text, "a plan");
        assert_eq!(state.kept, ReasoningKept::Chat);
        assert_eq!(Some(&state.provider), config.reasoning_origin().as_ref());
        // The address in it is without what it can hold of a sign-in.
        assert!(!state.provider.contains("secret"), "{}", state.provider);

        let elsewhere = ReasoningState::new("another provider", Vec::new()).with_text("theirs");
        let history = [
            Message::user("one"),
            Message::assistant("first").with_reasoning_state(state),
            Message::user("two"),
            Message::assistant("second").with_reasoning_state(elsewhere),
            Message::user("three"),
            Message::assistant("third"),
            Message::user("four"),
        ];
        requests.lock().unwrap().clear();
        for config in [&config, &plain] {
            build_client(config)
                .unwrap()
                .send_request(ClientRequest::new(&history))
                .await
                .unwrap();
        }
        let sent = requests.lock().unwrap().clone();
        let field_of =
            |request: usize, message: usize| sent[request]["messages"][message].get(name).cloned();
        assert_eq!(field_of(0, 1), Some(json!("a plan")));
        // DeepSeek refuses a request in which one assistant message lacks
        // the field, so it is there with nothing in it.
        let missing = (field == ReasoningField::ReasoningContent).then(|| json!(""));
        assert_eq!(field_of(0, 3), missing);
        assert_eq!(field_of(0, 5), missing);
        // On what the model wrote, and on nothing else.
        assert_eq!(field_of(0, 0), None);
        assert!(!sent[0].to_string().contains("theirs"));
        assert!(!sent[1].to_string().contains("reasoning"), "{}", sent[1]);
    }
}

#[tokio::test]
async fn reasoning_details_go_back_as_whole_entries_in_their_order() {
    let entries = json!([
        {"type":"reasoning.text","text":"first second","signature":"signed","index":0},
        {"type":"reasoning.encrypted","data":"opaque-1","index":1},
        {"type":"reasoning.encrypted","data":"opaque-2","index":1},
        {"type":"reasoning.summary","summary":"in short","index":2},
    ]);
    let (base, requests) = listening(
        json!({"role":"assistant","content":"answer","reasoning_details":entries}),
        &[
            json!({"reasoning_details":[{"type":"reasoning.text","text":"first ","signature":null,"index":0}]}),
            json!({"reasoning_details":[{"type":"reasoning.text","text":"second","index":0}]}),
            json!({"reasoning_details":[{"type":"reasoning.text","signature":"signed","index":0}]}),
            json!({"reasoning_details":[{"type":"reasoning.encrypted","data":"opaque-1","index":1}]}),
            json!({"reasoning_details":[
                {"type":"reasoning.encrypted","data":"opaque-2","index":1},
                {"type":"reasoning.summary","summary":"in ","index":2}
            ]}),
            json!({"reasoning_details":[{"type":"reasoning.summary","summary":"short","index":2}]}),
            json!({"content":"answer"}),
        ],
    )
    .await;
    let config = ProviderConfig::openai_compatible(base, "thinker")
        .with_reasoning_field(ReasoningField::ReasoningDetails);
    let [whole, streamed] = kept_from(&config).await;
    assert_eq!(whole, streamed);
    let state = whole.expect("reasoning to send back");
    assert_eq!(json!(state.items), entries);
    assert_eq!(state.text, "first second\nin short");

    // A record shows the text, and of the entries how many and how large.
    let shown = state.for_record();
    assert_eq!(shown.text, state.text);
    let size = shown.not_shown.expect("the size of the entries");
    assert_eq!(size.items, 4);
    assert!(size.bytes > 100);
    assert!(!json!(shown).to_string().contains("opaque"));

    requests.lock().unwrap().clear();
    let history = [
        Message::user("one"),
        Message::assistant("first").with_reasoning_state(state),
        Message::user("two"),
        Message::assistant("from a record").with_reasoning_state(shown),
        Message::user("three"),
    ];
    build_client(&config)
        .unwrap()
        .send_request(ClientRequest::new(&history))
        .await
        .unwrap();
    let sent = requests.lock().unwrap()[0].clone();
    assert_eq!(sent["messages"][1]["reasoning_details"], entries);
    assert_eq!(sent["messages"][3].get("reasoning_details"), None);
}
