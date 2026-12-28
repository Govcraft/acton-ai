#![cfg(feature = "transport")]
//! The Responses client against a local stand-in for OpenAI's ChatGPT plan
//! route. The stand-in refuses what OpenAI's documentation says the route
//! refuses, so a request that passes here is one the documentation allows.

use acton_llm::{
    async_trait, AccessToken, AccessTokens, ClientRequest, Content, Image, LLMClient, LLMError,
    LLMErrorKind, LLMStreamEvent, Message, ProviderConfig, ReasoningEffort, ReasoningState,
    ResponseFormat, ResponsesClient, SamplingParams, StopReason, ToolCall, ToolChoice,
    ToolDefinition,
};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::TryStreamExt;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;

const FIRST_TOKEN: &str = "token-one";
const RENEWED_TOKEN: &str = "token-two";

/// A sign-in with one token, renewed once when the server refuses it.
#[derive(Debug, Default)]
struct SignIn {
    renewals: AtomicUsize,
    /// Whether a refused token can be replaced.
    renewable: bool,
}

#[async_trait]
impl AccessTokens for SignIn {
    async fn current(&self) -> Result<AccessToken, LLMError> {
        Ok(AccessToken::new(FIRST_TOKEN))
    }

    async fn replace(&self, refused: &AccessToken) -> Result<AccessToken, LLMError> {
        assert_eq!(refused.expose(), FIRST_TOKEN);
        self.renewals.fetch_add(1, Ordering::SeqCst);
        if self.renewable {
            Ok(AccessToken::new(RENEWED_TOKEN))
        } else {
            Err(LLMError::sign_in_required("the session was disconnected"))
        }
    }
}

/// What the stand-in answers a request with, once it has passed the checks.
#[derive(Clone)]
enum Answer {
    /// These events, as a stream.
    Events(Vec<Value>),
    /// This status and body, before any stream opens.
    Refusal(u16, Value),
}

#[derive(Clone)]
struct StandIn {
    /// The token the server accepts.
    accepts: &'static str,
    answer: Answer,
    /// The bodies of the requests that passed the checks.
    seen: Arc<Mutex<Vec<Value>>>,
}

/// The request fields OpenAI lists as refused on this route.
const REFUSED: &[&str] = &[
    "background",
    "conversation",
    "max_output_tokens",
    "max_tool_calls",
    "metadata",
    "moderation",
    "multi_agent",
    "prompt",
    "prompt_cache_retention",
    "safety_identifier",
    "temperature",
    "top_logprobs",
    "top_p",
    "truncation",
    "user",
    "previous_response_id",
];

/// Why the route would refuse this body, if it would.
fn objection(body: &Value) -> Option<String> {
    if body["store"] != json!(false) || body["stream"] != json!(true) {
        return Some("store must be false and stream true".into());
    }
    if let Some(field) = REFUSED.iter().find(|field| body.get(**field).is_some()) {
        return Some(format!("{field} is not supported"));
    }
    let Some(input) = body["input"].as_array() else {
        return Some("input must be an array".into());
    };
    if input.iter().any(|item| item["role"] == "system") {
        return Some("system items are rejected".into());
    }
    let tools = body.get("tools").and_then(Value::as_array);
    if tools.is_some_and(|tools| tools.iter().any(|tool| tool["type"] != "namespace")) {
        return Some("function tools must be grouped in a namespace".into());
    }
    None
}

fn authorized(headers: &HeaderMap, accepts: &str) -> bool {
    headers
        .get("authorization")
        .and_then(|value| value.to_str().ok())
        == Some(&format!("Bearer {accepts}"))
}

async fn responses(
    State(server): State<StandIn>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> axum::response::Response {
    if !authorized(&headers, server.accepts) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"detail": "the signed identity was not accepted"})),
        )
            .into_response();
    }
    if let Some(objection) = objection(&body) {
        let error = json!({"error": {
            "code": "subscription_sharing_unsupported_capability", "message": objection}});
        return (StatusCode::BAD_REQUEST, Json(error)).into_response();
    }
    server.seen.lock().unwrap().push(body);
    match server.answer {
        Answer::Events(events) => events
            .iter()
            .map(|event| {
                format!(
                    "event: {}\ndata: {event}\n\n",
                    event["type"].as_str().unwrap()
                )
            })
            .collect::<String>()
            .into_response(),
        Answer::Refusal(status, body) => (
            StatusCode::from_u16(status).unwrap(),
            [("x-request-id", "req_123")],
            Json(body),
        )
            .into_response(),
    }
}

async fn models(State(server): State<StandIn>, headers: HeaderMap) -> axum::response::Response {
    if !authorized(&headers, server.accepts) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    Json(json!({"models": [
        {"slug": "gpt-large", "display_name": "GPT Large", "visibility": "list"},
        {"slug": "gpt-internal", "display_name": "Internal", "visibility": "hide"},
        {"slug": "gpt-small", "display_name": "GPT Small", "visibility": "list"},
    ]}))
    .into_response()
}

/// A running stand-in, a client pointed at it, and what each saw.
struct Rig {
    client: ResponsesClient,
    sign_in: Arc<SignIn>,
    seen: Arc<Mutex<Vec<Value>>>,
    server: tokio::task::JoinHandle<std::io::Result<()>>,
}

impl Rig {
    async fn start(accepts: &'static str, renewable: bool, answer: Answer) -> Self {
        let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", socket.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let state = StandIn {
            accepts,
            answer,
            seen: Arc::clone(&seen),
        };
        let router = Router::new()
            .route("/v1/responses", post(responses))
            .route("/v1/models", get(models))
            .with_state(state);
        let server = tokio::spawn(async move { axum::serve(socket, router).await });
        let sign_in = Arc::new(SignIn {
            renewable,
            ..SignIn::default()
        });
        let config = ProviderConfig::chatgpt_plan("gpt-large").with_base_url(url);
        let client = ResponsesClient::new(&config, sign_in.clone()).unwrap();
        Self {
            client,
            sign_in,
            seen,
            server,
        }
    }

    /// A stand-in that accepts the first token and streams `events`.
    async fn streaming(events: Vec<Value>) -> Self {
        Self::start(FIRST_TOKEN, true, Answer::Events(events)).await
    }

    async fn events(&self, request: ClientRequest<'_>) -> Result<Vec<LLMStreamEvent>, LLMError> {
        self.client
            .send_streaming_request(request)
            .await?
            .try_collect()
            .await
    }

    fn requests(&self) -> Vec<Value> {
        self.seen.lock().unwrap().clone()
    }

    fn only_request(&self) -> Value {
        let seen = self.seen.lock().unwrap();
        assert_eq!(seen.len(), 1, "one request was expected");
        seen[0].clone()
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        self.server.abort();
    }
}

fn completed(usage: Value) -> Value {
    json!({"type": "response.completed", "response": {"id": "resp_1", "usage": usage}})
}

fn hello() -> Vec<Value> {
    vec![
        json!({"type": "response.created", "response": {"id": "resp_1"}}),
        json!({"type": "response.in_progress", "response": {"id": "resp_1"}}),
        json!({"type": "response.reasoning_summary_text.delta", "delta": "Greeting."}),
        json!({"type": "response.output_text.delta", "delta": "Hello, "}),
        json!({"type": "response.output_text.delta", "delta": "world!"}),
        json!({"type": "response.output_item.done", "item": {"type": "message"}}),
        completed(json!({
            "input_tokens": 20, "input_tokens_details": {"cached_tokens": 5},
            "output_tokens": 9, "output_tokens_details": {"reasoning_tokens": 4}})),
    ]
}

fn echo_tool() -> ToolDefinition {
    ToolDefinition::new(
        "echo",
        "Says it back.",
        json!({"type": "object", "properties": {"value": {"type": "integer"}}}),
    )
}

#[tokio::test]
async fn a_reply_streams_in_order_and_counts_cached_input_apart() -> Result<(), LLMError> {
    let rig = Rig::streaming(hello()).await;
    let messages = [Message::user("Say hello")];

    let events = rig.events(ClientRequest::new(&messages)).await?;

    let [LLMStreamEvent::Start { id }, LLMStreamEvent::Reasoning { text: reasoning }, LLMStreamEvent::Token { text: first }, LLMStreamEvent::Token { text: second }, LLMStreamEvent::End { stop_reason, usage }] =
        events.as_slice()
    else {
        panic!("unexpected events: {events:?}");
    };
    assert_eq!(id, "resp_1");
    assert_eq!(reasoning, "Greeting.");
    assert_eq!(format!("{first}{second}"), "Hello, world!");
    assert_eq!(*stop_reason, StopReason::EndTurn);
    assert_eq!(
        (usage.input_tokens, usage.cache_read_tokens),
        (15, 5),
        "cached tokens are taken out of the input count"
    );
    assert_eq!((usage.output_tokens, usage.reasoning_tokens), (9, 4));
    Ok(())
}

#[tokio::test]
async fn a_whole_reply_is_read_from_the_stream() -> Result<(), LLMError> {
    let rig = Rig::streaming(hello()).await;

    let reply = rig
        .client
        .send_request(ClientRequest::new(&[Message::user("Say hello")]))
        .await?;

    assert_eq!(reply.content, "Hello, world!");
    assert_eq!(reply.reasoning.as_deref(), Some("Greeting."));
    assert_eq!(reply.usage.output_tokens, 9);
    assert_eq!(rig.only_request()["stream"], json!(true));
    Ok(())
}

#[tokio::test]
async fn a_history_is_sent_in_the_shape_the_route_accepts() -> Result<(), LLMError> {
    let rig = Rig::streaming(hello()).await;
    let call = ToolCall {
        id: "call_1".into(),
        name: "echo".into(),
        arguments: json!({"value": 42}),
    };
    let messages = [
        Message::system("Be brief."),
        Message::system("Answer in English."),
        Message::user("Echo 42"),
        Message::assistant_with_tools("On it.", vec![call]),
        Message::tool("call_1", "42"),
        Message::system("The earlier turns were summarized."),
        Message::user("Thanks"),
    ];
    let tools = [echo_tool()];
    // The provider's configured reply limit and a request's own are both
    // left out: the route does not take one.
    let mut request = ClientRequest::new(&messages)
        .tools(&tools)
        .tool_choice(&ToolChoice::Any);
    request.max_tokens = Some(64);

    rig.events(request).await?;

    let body = rig.only_request();
    assert_eq!(body["model"], "gpt-large");
    assert_eq!(body["instructions"], "Be brief.\n\nAnswer in English.");
    assert_eq!(
        body["input"],
        json!([
            {"role": "user", "content": "Echo 42"},
            {"role": "assistant", "content": "On it."},
            {"type": "function_call", "call_id": "call_1", "namespace": "tools",
             "name": "echo", "arguments": "{\"value\":42}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "42"},
            {"role": "developer", "content": "The earlier turns were summarized."},
            {"role": "user", "content": "Thanks"},
        ])
    );
    assert_eq!(body["tools"][0]["type"], "namespace");
    assert_eq!(body["tools"][0]["tools"][0]["name"], "echo");
    assert_eq!(body["tool_choice"], "required");
    Ok(())
}

/// The whole body, so that a change to the code shared with other routes
/// cannot change what this one sends.
#[tokio::test]
async fn a_request_is_sent_exactly_like_this() -> Result<(), LLMError> {
    let rig = Rig::streaming(hello()).await;
    let calls = ["call_1", "call_2"].map(|id| ToolCall {
        id: id.into(),
        name: "echo".into(),
        arguments: json!({"value": 42}),
    });
    let reasoning = json!({"type": "reasoning", "id": "rs_1", "summary": [],
                           "encrypted_content": "c2VhbGVk"});
    let mut said = Message::assistant_with_tools("On it.", calls.to_vec());
    said.reasoning_state = Some(ReasoningState::new("chatgpt", vec![reasoning.clone()]));
    let mut elsewhere = Message::assistant("Hello.");
    elsewhere.reasoning_state = Some(ReasoningState::new("another", vec![json!({"a": 1})]));
    let picture = |data: &str| Image::from_base64("image/png", data);
    let messages = [
        Message::system("Be brief."),
        Message::user("Hi"),
        elsewhere,
        Message::user(Content::from("Echo this").image(picture("aGk="))),
        said,
        Message::tool("call_1", "42"),
        Message::tool("call_2", picture("eW8=")),
        Message::system("Summarized."),
    ];
    let tools = [echo_tool()];
    let sampling = SamplingParams::default()
        .with_reasoning_effort(ReasoningEffort::High)
        .with_response_format(ResponseFormat::json_schema(
            "out",
            json!({"type": "object"}),
        ))
        .with_extra_body(json!({"service_tier": "flex"}))?;
    let force = ToolChoice::Tool("echo".into());
    rig.events(
        ClientRequest::new(&messages)
            .tools(&tools)
            .tool_choice(&force)
            .sampling(&sampling),
    )
    .await?;

    let call = |id: &str| {
        json!({"type": "function_call", "call_id": id, "namespace": "tools", "name": "echo",
               "arguments": "{\"value\":42}"})
    };
    let echo = &tools[0];
    assert_eq!(
        rig.only_request(),
        json!({
            "model": "gpt-large",
            "store": false,
            "stream": true,
            "service_tier": "flex",
            "instructions": "Be brief.",
            "reasoning": {"effort": "high"},
            "text": {"format": {"type": "json_schema", "name": "out",
                                "schema": {"type": "object"}}},
            "tool_choice": {"type": "function", "name": "echo"},
            "tools": [{
                "type": "namespace",
                "name": "tools",
                "description": "The tools available in this session.",
                "tools": [{"type": "function", "name": "echo", "description": echo.description,
                           "parameters": echo.input_schema}],
            }],
            "input": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello."},
                {"role": "user", "content": [
                    {"type": "input_text", "text": "Echo this"},
                    {"type": "input_image", "image_url": "data:image/png;base64,aGk="},
                ]},
                reasoning,
                {"role": "assistant", "content": "On it."},
                call("call_1"),
                call("call_2"),
                {"type": "function_call_output", "call_id": "call_1", "output": "42"},
                {"type": "function_call_output", "call_id": "call_2",
                 "output": "The tool returned an image. It follows in the next message."},
                {"role": "user", "content": [
                    {"type": "input_text", "text": "Image returned by tool call call_2:"},
                    {"type": "input_image", "image_url": "data:image/png;base64,eW8="},
                ]},
                {"role": "developer", "content": "Summarized."},
            ],
        })
    );
    Ok(())
}

#[tokio::test]
async fn a_tool_call_ends_the_round_as_tool_use() -> Result<(), LLMError> {
    let rig = Rig::streaming(vec![
        json!({"type": "response.created", "response": {"id": "resp_1"}}),
        json!({"type": "response.output_item.done", "item": {
            "type": "function_call", "call_id": "call_9", "namespace": "tools",
            "name": "echo", "arguments": "{\"value\": 7}"}}),
        json!({"type": "response.output_item.done", "item": {
            "type": "function_call", "call_id": "call_10", "name": "echo", "arguments": ""}}),
        completed(json!({"input_tokens": 3, "output_tokens": 2})),
    ])
    .await;
    let tools = [echo_tool()];

    let events = rig
        .events(ClientRequest::new(&[Message::user("Echo 7")]).tools(&tools))
        .await?;

    let calls: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            LLMStreamEvent::ToolCall { tool_call } => Some(tool_call.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(calls[0].id, "call_9");
    assert_eq!(calls[0].name, "echo");
    assert_eq!(calls[0].arguments, json!({"value": 7}));
    assert_eq!(
        calls[1].arguments,
        json!({}),
        "no arguments is an empty object"
    );
    assert!(matches!(
        events.last(),
        Some(LLMStreamEvent::End {
            stop_reason: StopReason::ToolUse,
            ..
        })
    ));
    Ok(())
}

#[tokio::test]
async fn reasoning_returned_with_a_call_goes_back_before_it_on_the_next_request(
) -> Result<(), LLMError> {
    let reasoning = json!({"type": "reasoning", "id": "rs_1", "summary": [],
        "encrypted_content": "gAAAA-only-the-api-reads-this"});
    let rig = Rig::streaming(vec![
        json!({"type": "response.created", "response": {"id": "resp_1"}}),
        json!({"type": "response.output_item.done", "item": reasoning.clone()}),
        // One with nothing to hand back is not kept.
        json!({"type": "response.output_item.done", "item": {"type": "reasoning", "id": "rs_2"}}),
        json!({"type": "response.output_item.done", "item": {
            "type": "function_call", "call_id": "call_9", "namespace": "tools",
            "name": "echo", "arguments": "{\"value\": 7}"}}),
        completed(json!({"input_tokens": 3, "output_tokens": 2})),
    ])
    .await;
    let tools = [echo_tool()];

    // The first request of the turn: the reply carries its reasoning.
    let reply = rig
        .client
        .send_request(ClientRequest::new(&[Message::user("Echo 7")]).tools(&tools))
        .await?;
    let state = reply.reasoning_state.expect("reasoning to hand back");
    assert_eq!(state.provider, "chatgpt");
    assert_eq!(state.items, vec![reasoning.clone()]);
    // It is not for showing, and does not print.
    assert!(!format!("{state:?}").contains("gAAAA"));

    // The next one: the item stands before the call it led to, as it came.
    let call = reply.tool_calls[0].clone();
    let asked = Message::assistant_with_tools("", vec![call]).with_reasoning_state(state.clone());
    // Reasoning another provider returned is not this route's to read.
    let mut foreign = state;
    foreign.provider = "anthropic".into();
    let earlier = Message::assistant_with_tools(
        "",
        vec![ToolCall {
            id: "call_1".into(),
            name: "echo".into(),
            arguments: json!({}),
        }],
    )
    .with_reasoning_state(foreign);
    let messages = [
        Message::user("Echo 1"),
        earlier,
        Message::tool("call_1", "1"),
        Message::user("Echo 7"),
        asked,
        Message::tool("call_9", "7"),
    ];
    rig.events(ClientRequest::new(&messages).tools(&tools))
        .await?;

    let bodies = rig.requests();
    assert_eq!(
        bodies[1]["input"],
        json!([
            {"role": "user", "content": "Echo 1"},
            {"type": "function_call", "call_id": "call_1", "namespace": "tools",
             "name": "echo", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "1"},
            {"role": "user", "content": "Echo 7"},
            reasoning,
            {"type": "function_call", "call_id": "call_9", "namespace": "tools",
             "name": "echo", "arguments": "{\"value\":7}"},
            {"type": "function_call_output", "call_id": "call_9", "output": "7"},
        ])
    );
    Ok(())
}

#[tokio::test]
async fn reasoning_of_a_reply_that_calls_nothing_is_not_kept() -> Result<(), LLMError> {
    let mut events = hello();
    events.insert(
        1,
        json!({"type": "response.output_item.done", "item": {"type": "reasoning", "id": "rs_1",
            "encrypted_content": "gAAAA"}}),
    );
    let rig = Rig::streaming(events).await;

    let reply = rig
        .client
        .send_request(ClientRequest::new(&[Message::user("Hello")]))
        .await?;

    assert!(reply.reasoning_state.is_none());
    Ok(())
}

#[tokio::test]
async fn a_stream_that_stops_short_is_not_a_reply() {
    let mut events = hello();
    events.pop();
    let rig = Rig::streaming(events).await;

    let error = rig
        .events(ClientRequest::new(&[Message::user("Say hello")]))
        .await
        .expect_err("no response.completed arrived");

    assert!(
        matches!(error.kind, LLMErrorKind::StreamError { .. }),
        "{error}"
    );
    assert!(error.is_transient(), "the round can be run again");
}

#[tokio::test]
async fn a_reply_cut_at_its_length_limit_says_so() -> Result<(), LLMError> {
    let rig = Rig::streaming(vec![
        json!({"type": "response.output_text.delta", "delta": "Once upon"}),
        json!({"type": "response.incomplete", "response": {
            "incomplete_details": {"reason": "max_output_tokens"},
            "usage": {"input_tokens": 1, "output_tokens": 2}}}),
    ])
    .await;

    let events = rig
        .events(ClientRequest::new(&[Message::user("A story")]))
        .await?;

    assert!(matches!(
        events.last(),
        Some(LLMStreamEvent::End { stop_reason: StopReason::MaxTokens, usage }) if usage.output_tokens == 2
    ));
    Ok(())
}

#[tokio::test]
async fn a_call_that_was_cut_off_says_whether_the_token_limit_did_it() {
    let incomplete = |reason: &str| {
        json!({"type": "response.incomplete",
            "response": {"incomplete_details": {"reason": reason},
                "usage": {"input_tokens": 1, "output_tokens": 2}}})
    };
    let completed = json!({"type": "response.completed",
        "response": {"usage": {"input_tokens": 1, "output_tokens": 2}}});
    for (end, limit) in [
        (Some(incomplete("max_output_tokens")), true),
        (Some(incomplete("content_filter")), false),
        (Some(completed), false),
        // The stream just ends: nobody knows what the reply costs.
        (None, false),
    ] {
        let half = json!({"type": "response.output_item.done", "item": {
            "type": "function_call", "call_id": "call_1", "name": "bash",
            "arguments": "{\"command\":\"ec"}});
        let used = end.is_some().then_some(2);
        let rig = Rig::streaming([Some(half), end].into_iter().flatten().collect()).await;

        let error = rig
            .events(ClientRequest::new(&[Message::user("Go")]))
            .await
            .expect_err("half a call is no call");
        let LLMErrorKind::BrokenToolCall { call, usage, .. } = &error.kind else {
            panic!("{error:?}");
        };
        assert_eq!(call.arguments, "{\"command\":\"ec");
        assert_eq!(usage.map(|usage| usage.output_tokens), used);

        let error = error.to_string();
        assert_eq!(acton_llm::names_the_token_limit(&error), limit, "{error}");
        assert!(acton_llm::describes_model_tool_fault(&error), "{error}");
    }
}

#[tokio::test]
async fn a_plan_limit_that_arrives_mid_stream_is_reported_as_one() {
    let rig = Rig::streaming(vec![
        json!({"type": "response.created", "response": {"id": "resp_1"}}),
        json!({"type": "response.failed", "response": {"error": {
            "code": "subscription_sharing_usage_limit_exceeded",
            "message": "The usage limit has been reached."}}}),
    ])
    .await;

    let error = rig
        .events(ClientRequest::new(&[Message::user("Hello")]))
        .await
        .expect_err("the response failed");

    assert!(
        matches!(error.kind, LLMErrorKind::PlanLimitReached { .. }),
        "{error}"
    );
    assert!(
        !error.is_transient(),
        "the same request would be refused again"
    );
    assert!(
        error.to_string().contains(acton_llm::CHATGPT_USAGE_URL),
        "{error}"
    );
}

/// The error a refusal with this status and body becomes.
async fn refusal(status: u16, body: Value) -> LLMError {
    let rig = Rig::start(FIRST_TOKEN, true, Answer::Refusal(status, body)).await;
    rig.events(ClientRequest::new(&[Message::user("Hello")]))
        .await
        .expect_err("the request was refused")
}

#[tokio::test]
async fn refusals_before_the_stream_keep_their_meaning() {
    let coded = |code: &str| json!({"error": {"code": code, "message": "No.", "param": "tools"}});

    let limit = refusal(429, coded("subscription_sharing_usage_limit_exceeded")).await;
    assert!(
        matches!(limit.kind, LLMErrorKind::PlanLimitReached { .. }),
        "{limit}"
    );
    assert_eq!(limit.retry_after(), None, "no reset time is guessed");
    assert!(
        limit.to_string().contains("req_123"),
        "the request ID is kept: {limit}"
    );

    // A rate limit is waited out, with a code or without one.
    for body in [
        coded("rate_limit_exceeded"),
        json!({"error": {"message": "Slow down."}}),
    ] {
        let limited = refusal(429, body).await;
        assert!(
            matches!(limited.kind, LLMErrorKind::RateLimited { .. }),
            "{limited}"
        );
        assert!(limited.is_retriable());
    }
    // An empty account is not: waiting does not fill it.
    let empty = refusal(429, coded("insufficient_quota")).await;
    assert!(!empty.is_retriable(), "{empty}");
    assert!(
        matches!(empty.kind, LLMErrorKind::QuotaExhausted { .. }),
        "{empty}"
    );

    let not_eligible = refusal(403, coded("subscription_sharing_user_not_eligible")).await;
    assert!(matches!(
        not_eligible.kind,
        LLMErrorKind::PlanNotEligible { .. }
    ));

    let unsupported = refusal(400, coded("subscription_sharing_unsupported_capability")).await;
    assert!(matches!(
        unsupported.kind,
        LLMErrorKind::InvalidRequest { .. }
    ));
    assert!(unsupported.to_string().contains("tools"), "{unsupported}");

    let unavailable = refusal(503, coded("subscription_sharing_usage_unavailable")).await;
    assert!(
        unavailable.is_retriable(),
        "a 503 is retried with backoff: {unavailable}"
    );

    let wrong_route = refusal(403, coded("subscription_sharing_route_not_supported")).await;
    assert!(!wrong_route.is_transient(), "{wrong_route}");

    // The admission check answers in another shape.
    let region = refusal(403, json!({"detail": "This region is not permitted."})).await;
    assert!(
        region.to_string().contains("This region is not permitted."),
        "{region}"
    );
    assert!(!region.is_transient());
}

#[tokio::test]
async fn a_refused_token_is_replaced_once_and_the_request_sent_again() -> Result<(), LLMError> {
    let rig = Rig::start(RENEWED_TOKEN, true, Answer::Events(hello())).await;

    let reply = rig
        .client
        .send_request(ClientRequest::new(&[Message::user("Say hello")]))
        .await?;

    assert_eq!(reply.content, "Hello, world!");
    assert_eq!(rig.sign_in.renewals.load(Ordering::SeqCst), 1);
    Ok(())
}

#[tokio::test]
async fn a_token_refused_twice_asks_for_a_new_sign_in() {
    let rig = Rig::start("some-other-token", true, Answer::Events(hello())).await;

    let error = rig
        .events(ClientRequest::new(&[Message::user("Say hello")]))
        .await
        .expect_err("the renewed token was refused too");

    assert!(
        matches!(error.kind, LLMErrorKind::SignInRequired { .. }),
        "{error}"
    );
    assert_eq!(rig.sign_in.renewals.load(Ordering::SeqCst), 1, "no loop");
    assert!(!format!("{error:?}{error}").contains(RENEWED_TOKEN));
}

#[tokio::test]
async fn a_sign_in_that_cannot_be_renewed_is_the_error() {
    let rig = Rig::start(RENEWED_TOKEN, false, Answer::Events(hello())).await;

    let error = rig
        .events(ClientRequest::new(&[Message::user("Say hello")]))
        .await
        .expect_err("the session was disconnected");

    assert!(
        matches!(error.kind, LLMErrorKind::SignInRequired { .. }),
        "{error}"
    );
    assert!(rig.seen.lock().unwrap().is_empty());
}

#[tokio::test]
async fn a_refusal_from_the_model_is_its_answer_and_not_an_empty_reply() -> Result<(), LLMError> {
    let rig = Rig::streaming(vec![
        json!({"type": "response.created", "response": {"id": "resp_1"}}),
        json!({"type": "response.refusal.delta", "delta": "I can't "}),
        json!({"type": "response.refusal.delta", "delta": "help with that."}),
        json!({"type": "response.refusal.done", "refusal": "I can't help with that."}),
        completed(json!({"input_tokens": 4, "output_tokens": 6})),
    ])
    .await;
    let messages = [Message::user("Do the thing")];

    let events = rig.events(ClientRequest::new(&messages)).await?;

    let said: String = events
        .iter()
        .filter_map(|event| match event {
            LLMStreamEvent::Token { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(said, "I can't help with that.");
    assert!(matches!(
        events.last(),
        Some(LLMStreamEvent::End {
            stop_reason: StopReason::EndTurn,
            ..
        })
    ));
    Ok(())
}

#[tokio::test]
async fn sampling_the_route_does_not_take_is_refused_by_name_before_sending() {
    let rig = Rig::streaming(hello()).await;
    let messages = [Message::user("Hello")];

    let sampling = SamplingParams::new().with_temperature(0.0);
    let error = rig
        .events(ClientRequest::new(&messages).sampling(&sampling))
        .await
        .expect_err("temperature cannot be set here");
    assert!(matches!(error.kind, LLMErrorKind::InvalidConfig { .. }));
    let text = error.to_string();
    assert!(
        text.contains("`temperature`") && text.contains("chatgpt"),
        "{text}"
    );

    let extra = SamplingParams::new()
        .with_extra_body(json!({"max_output_tokens": 10}))
        .unwrap();
    let error = rig
        .events(ClientRequest::new(&messages).sampling(&extra))
        .await
        .expect_err("a reply limit cannot be set here");
    assert!(
        error.to_string().contains("extra_body.max_output_tokens"),
        "{error}"
    );

    assert!(rig.seen.lock().unwrap().is_empty(), "nothing was sent");

    // The same for a provider configured with one.
    let config = ProviderConfig::chatgpt_plan("gpt-large").with_top_p(0.9);
    let error = ResponsesClient::new(&config, rig.sign_in.clone()).expect_err("top_p is set");
    assert!(matches!(&error.kind, LLMErrorKind::InvalidConfig { field, .. } if field == "top_p"));
}

#[tokio::test]
async fn the_accounts_models_are_listed_in_the_servers_order() -> Result<(), LLMError> {
    let rig = Rig::streaming(hello()).await;

    let models = rig.client.list_models().await?;

    let listed: Vec<_> = models
        .iter()
        .map(|model| (model.slug.as_str(), model.display_name.as_str()))
        .collect();
    assert_eq!(
        listed,
        [("gpt-large", "GPT Large"), ("gpt-small", "GPT Small")]
    );
    Ok(())
}

#[test]
fn a_token_is_not_printed() {
    let token = AccessToken::new("very-secret");
    assert!(!format!("{token:?}").contains("very-secret"));
}

#[test]
fn only_the_application_can_build_the_client() {
    let error = acton_llm::build_client(&ProviderConfig::chatgpt_plan("gpt-large"))
        .expect_err("there is no sign-in to take tokens from");
    assert!(
        error.to_string().contains("ResponsesClient::new"),
        "{error}"
    );
}
