#![cfg(feature = "transport")]
//! The Responses client with an API key, against a local stand-in that
//! answers with one response object, streamed or whole as it is asked.

use acton_llm::{
    build_client, ClientRequest, LLMClient, LLMClientResponse, LLMError, LLMErrorKind,
    LLMStreamEvent, Message, OpenAiApi, ProviderConfig, ReasoningEffort, ReasoningState,
    ResponseFormat, SamplingParams, StopReason, ToolCall, ToolChoice, ToolDefinition,
};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use axum::routing::post;
use axum::{Json, Router};
use futures::TryStreamExt;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;

const KEY: &str = "sk-a-test-key";

/// What the server saw of a request: its credential and its body.
type Seen = Arc<Mutex<Vec<(Option<String>, Value)>>>;

#[derive(Clone)]
struct StandIn {
    status: u16,
    answer: Value,
    seen: Seen,
}

/// The events a stream says `response` in, as OpenAI documents them.
fn events_of(response: &Value) -> String {
    let mut events = vec![json!({"type": "response.created", "response": {"id": response["id"]}})];
    for item in response["output"].as_array().into_iter().flatten() {
        for part in item["summary"].as_array().into_iter().flatten() {
            events.push(json!({"type": "response.reasoning_summary_text.delta",
                               "delta": part["text"]}));
        }
        for part in item["content"].as_array().into_iter().flatten() {
            events.push(json!({"type": "response.output_text.delta", "delta": part["text"]}));
        }
        events.push(json!({"type": "response.output_item.done", "item": item}));
    }
    let end = format!("response.{}", response["status"].as_str().unwrap());
    events.push(json!({"type": end, "response": response}));
    events
        .iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect()
}

async fn responses(
    State(server): State<StandIn>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> axum::response::Response {
    let credential = headers
        .get("authorization")
        .map(|value| value.to_str().unwrap().to_owned());
    let streams = body["stream"] == true;
    server.seen.lock().unwrap().push((credential, body));
    let status = StatusCode::from_u16(server.status).unwrap();
    if streams && status.is_success() {
        events_of(&server.answer).into_response()
    } else {
        (status, [("retry-after", "7")], Json(server.answer)).into_response()
    }
}

struct Rig {
    config: ProviderConfig,
    seen: Seen,
    server: tokio::task::JoinHandle<std::io::Result<()>>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        self.server.abort();
    }
}

impl Rig {
    async fn answering(status: u16, answer: Value) -> Self {
        let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", socket.local_addr().unwrap());
        let seen = Seen::default();
        let state = StandIn {
            status,
            answer,
            seen: Arc::clone(&seen),
        };
        let router = Router::new()
            .route("/v1/responses", post(responses))
            .with_state(state);
        let server = tokio::spawn(async move { axum::serve(socket, router).await });
        let config = ProviderConfig::openai(KEY)
            .with_model("gpt-6")
            .with_base_url(url)
            .with_api(OpenAiApi::Responses);
        Self {
            config,
            seen,
            server,
        }
    }

    fn client(&self) -> Arc<dyn LLMClient> {
        build_client(&self.config).expect("the settings are right")
    }

    /// Fails with the error of a request that is refused.
    async fn refused(self) -> LLMErrorKind {
        let messages = [Message::user("Hi")];
        self.client()
            .send_request(ClientRequest::new(&messages))
            .await
            .expect_err("it is refused")
            .kind
    }

    fn only_request(&self) -> (Option<String>, Value) {
        let seen = self.seen.lock().unwrap();
        assert_eq!(seen.len(), 1, "one request was expected");
        seen[0].clone()
    }
}

fn reasoning_item() -> Value {
    json!({"type": "reasoning", "id": "rs_1", "encrypted_content": "c2VhbGVk",
           "summary": [{"type": "summary_text", "text": "Add them."}]})
}

/// A reply that reasons, says something and calls a tool.
fn a_call() -> Value {
    json!({
        "id": "resp_1", "status": "completed",
        "output": [
            reasoning_item(),
            {"type": "message", "role": "assistant",
             "content": [{"type": "output_text", "text": "Adding."}]},
            {"type": "function_call", "call_id": "call_1", "name": "add",
             "arguments": "{\"a\":1,\"b\":2}"},
        ],
        "usage": {"input_tokens": 50, "input_tokens_details": {"cached_tokens": 20},
                  "output_tokens": 30, "output_tokens_details": {"reasoning_tokens": 12}},
    })
}

fn add_tool() -> ToolDefinition {
    ToolDefinition {
        name: "add".into(),
        description: "Adds two numbers.".into(),
        input_schema: json!({"type": "object", "properties": {
            "a": {"type": "number"}, "b": {"type": "number"}}}),
        idempotent: false,
        parallel: false,
    }
}

/// The whole body, so that nothing is sent that is not meant to be.
#[tokio::test]
async fn a_request_is_sent_exactly_like_this() -> Result<(), LLMError> {
    let rig = Rig::answering(200, a_call()).await;
    let origin = rig.config.reasoning_origin().expect("it has a name");
    let call = ToolCall {
        id: "call_0".into(),
        name: "add".into(),
        arguments: json!({"a": 1}),
    };
    let mut said = Message::assistant_with_tools("On it.", vec![call]);
    said.reasoning_state = Some(ReasoningState::new(origin, vec![reasoning_item()]));
    // What another provider reasoned, the plan among them, stays out.
    let mut elsewhere = Message::assistant("Hello.");
    elsewhere.reasoning_state = Some(ReasoningState::new("chatgpt", vec![json!({"a": 1})]));
    let messages = [
        Message::system("Be brief."),
        Message::user("Hi"),
        elsewhere,
        Message::user("Add 1"),
        said,
        Message::tool("call_0", "1"),
        Message::system("Summarized."),
    ];
    let tools = [add_tool()];
    let sampling = SamplingParams::default()
        .with_temperature(0.5)
        .with_top_p(0.9)
        .with_top_k(40)
        .with_reasoning_effort(ReasoningEffort::High)
        .with_response_format(ResponseFormat::json_schema(
            "out",
            json!({"type": "object"}),
        ))
        .with_extra_body(json!({
            "service_tier": "flex",
            "text": {"verbosity": "low"},
            "reasoning": {"summary": "auto"},
        }))?;
    let force = ToolChoice::Tool("add".into());
    let mut request = ClientRequest::new(&messages)
        .tools(&tools)
        .tool_choice(&force)
        .sampling(&sampling);
    request.max_tokens = Some(1_000);
    rig.client().send_request(request).await?;

    let (credential, body) = rig.only_request();
    assert_eq!(credential.as_deref(), Some("Bearer sk-a-test-key"));
    assert_eq!(
        body,
        json!({
            "model": "gpt-6",
            "store": false,
            "stream": false,
            "max_output_tokens": 1_000,
            "temperature": 0.5,
            "top_p": 0.9,
            "service_tier": "flex",
            "instructions": "Be brief.",
            // A part from the settings stands beside the client's own.
            "reasoning": {"effort": "high", "summary": "auto"},
            "text": {"verbosity": "low",
                     "format": {"type": "json_schema", "name": "out",
                                "schema": {"type": "object"}}},
            "tool_choice": {"type": "function", "name": "add"},
            "tools": [{"type": "function", "name": "add", "description": "Adds two numbers.",
                       "parameters": tools[0].input_schema, "strict": false}],
            "input": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello."},
                {"role": "user", "content": "Add 1"},
                reasoning_item(),
                {"role": "assistant", "content": "On it."},
                {"type": "function_call", "call_id": "call_0", "name": "add",
                 "arguments": "{\"a\":1}"},
                {"type": "function_call_output", "call_id": "call_0", "output": "1"},
                {"role": "developer", "content": "Summarized."},
            ],
        })
    );
    Ok(())
}

/// Puts a stream together the way a caller does.
async fn streamed(rig: &Rig) -> Result<LLMClientResponse, LLMError> {
    let messages = [Message::user("1 + 2?")];
    let events: Vec<LLMStreamEvent> = rig
        .client()
        .send_streaming_request(ClientRequest::new(&messages))
        .await?
        .try_collect()
        .await?;
    let mut reply = LLMClientResponse::new(String::new(), StopReason::EndTurn);
    for event in events {
        match event {
            LLMStreamEvent::Token { text } => reply.content.push_str(&text),
            LLMStreamEvent::Reasoning { text } => {
                reply
                    .reasoning
                    .get_or_insert_with(String::new)
                    .push_str(&text);
            }
            LLMStreamEvent::ToolCall { tool_call } => reply.tool_calls.push(tool_call),
            LLMStreamEvent::ReasoningState { state } => reply.reasoning_state = Some(state),
            LLMStreamEvent::End { stop_reason, usage } => {
                reply.stop_reason = stop_reason;
                reply.usage = usage;
            }
            _ => {}
        }
    }
    Ok(reply)
}

#[tokio::test]
async fn a_reply_reads_the_same_streamed_and_whole() -> Result<(), LLMError> {
    let cut_off = json!({
        "id": "resp_2", "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "Thr"}]}],
        "usage": {"input_tokens": 5, "output_tokens": 1},
    });
    for (answer, stop) in [
        (a_call(), StopReason::ToolUse),
        (cut_off, StopReason::MaxTokens),
    ] {
        let rig = Rig::answering(200, answer).await;
        let messages = [Message::user("1 + 2?")];
        let whole = rig
            .client()
            .send_request(ClientRequest::new(&messages))
            .await?;
        let streamed = streamed(&rig).await?;

        assert_eq!(whole.stop_reason, stop);
        assert_eq!(format!("{whole:?}"), format!("{streamed:?}"));
        if stop == StopReason::ToolUse {
            assert_eq!(whole.content, "Adding.");
            assert_eq!(whole.reasoning.as_deref(), Some("Add them."));
            assert_eq!(whole.tool_calls[0].arguments, json!({"a": 1, "b": 2}));
            assert_eq!(whole.usage.input_tokens, 30, "without the cached ones");
            assert_eq!(whole.usage.cache_read_tokens, 20);
            assert_eq!(whole.usage.reasoning_tokens, 12);
            let state = whole.reasoning_state.expect("it is handed back");
            assert_eq!(state.items, [reasoning_item()]);
            assert_eq!(Some(state.provider), rig.config.reasoning_origin());
        }
        let seen = rig.seen.lock().unwrap();
        assert_eq!(
            [&seen[0].1["stream"], &seen[1].1["stream"]],
            [&json!(false), &json!(true)]
        );
    }
    Ok(())
}

#[tokio::test]
async fn a_whole_reply_that_failed_or_never_ended_is_an_error() {
    let failed = json!({"id": "resp_1", "status": "failed", "output": [],
                        "error": {"code": "server_error", "message": "try again"}});
    let kind = Rig::answering(200, failed).await.refused().await;
    assert!(
        matches!(&kind, LLMErrorKind::StreamError { message } if message.contains("try again")),
        "{kind:?}"
    );
    let running = json!({"id": "resp_1", "status": "in_progress", "output": []});
    let kind = Rig::answering(200, running).await.refused().await;
    assert!(matches!(kind, LLMErrorKind::ParseError { .. }), "{kind:?}");
}

fn error(kind: &str, code: Value, param: Value, message: &str) -> Value {
    json!({"error": {"type": kind, "code": code, "param": param, "message": message}})
}

#[tokio::test]
async fn a_refusal_is_the_kind_chat_completions_gives() {
    // A wrong key is a matter of the key and never of a sign-in, and is not
    // repeated.
    let wrong = error(
        "invalid_request_error",
        json!("invalid_api_key"),
        Value::Null,
        "Incorrect API key provided: sk-a-test-key.",
    );
    let kind = Rig::answering(401, wrong).await.refused().await;
    let LLMErrorKind::AuthenticationFailed { reason } = kind else {
        panic!("another error: {kind:?}");
    };
    assert!(!reason.contains(KEY), "{reason}");

    let empty = error(
        "insufficient_quota",
        json!("insufficient_quota"),
        Value::Null,
        "You exceeded your current quota.",
    );
    let kind = Rig::answering(429, empty).await.refused().await;
    assert!(
        matches!(kind, LLMErrorKind::QuotaExhausted { .. }),
        "{kind:?}"
    );

    let fast = error(
        "requests",
        json!("rate_limit_exceeded"),
        Value::Null,
        "Slow down.",
    );
    let kind = Rig::answering(429, fast).await.refused().await;
    assert!(
        matches!(kind, LLMErrorKind::RateLimited { retry_after } if retry_after.as_secs() == 7),
        "{kind:?}"
    );

    let kind = Rig::answering(503, json!({"error": {"message": "overloaded"}}))
        .await
        .refused()
        .await;
    assert!(
        matches!(
            kind,
            LLMErrorKind::ApiError {
                status_code: 503,
                ..
            }
        ),
        "{kind:?}"
    );
}

#[tokio::test]
async fn a_refused_extra_field_is_told_the_way_to_chat_completions() -> Result<(), LLMError> {
    let unknown = |param: &str| {
        error(
            "invalid_request_error",
            json!("unknown_parameter"),
            json!(param),
            &format!("Unknown parameter: '{param}'."),
        )
    };
    let extra = json!({"logit_bias": {"50256": -100}});
    let mut rig = Rig::answering(400, unknown("logit_bias")).await;
    rig.config = rig.config.clone().with_extra_body(extra)?;
    let LLMErrorKind::InvalidRequest { reason } = rig.refused().await else {
        panic!("another error");
    };
    assert!(
        reason.contains("Unknown parameter: 'logit_bias'"),
        "{reason}"
    );
    assert!(reason.contains("api = \"chat-completions\""), "{reason}");

    // Nothing is guessed about a refusal that names something else.
    let rig = Rig::answering(400, unknown("tools[0].name")).await;
    let LLMErrorKind::InvalidRequest { reason } = rig.refused().await else {
        panic!("another error");
    };
    assert!(!reason.contains("chat-completions"), "{reason}");
    Ok(())
}

#[tokio::test]
async fn a_setting_without_a_field_is_refused_before_anything_is_sent() {
    let rig = Rig::answering(200, a_call()).await;
    let messages = [Message::user("Hi")];
    let sampling = SamplingParams::default().with_seed(7);
    let refused = rig
        .client()
        .send_request(ClientRequest::new(&messages).sampling(&sampling))
        .await
        .expect_err("a seed has no field");
    assert!(
        matches!(&refused.kind, LLMErrorKind::InvalidConfig { field, .. } if field == "seed"),
        "{refused:?}"
    );
    assert!(rig.seen.lock().unwrap().is_empty());

    let config = rig.config.clone().with_sampling(sampling);
    assert!(build_client(&config).is_err());
}

#[test]
fn a_key_is_not_in_the_debug_output() -> Result<(), LLMError> {
    for api in [OpenAiApi::Responses, OpenAiApi::ChatCompletions] {
        let client = build_client(&ProviderConfig::openai(KEY).with_api(api))?;
        assert_eq!(client.provider_name(), "openai");
        assert!(!format!("{client:?}").contains(KEY), "{client:?}");
    }
    Ok(())
}
