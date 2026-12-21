//! A scripted OpenAI-compatible server for driving the real stack in tests.
//!
//! Shared by `tests/structured_output.rs` and `tests/tool_macro.rs`. Both need
//! the same thing — a server that hands out pre-written rounds so a test can
//! assert on what actually went out on the wire and what actually came back —
//! and a second copy of it would be a second thing to keep in sync with
//! `src/llm/openai.rs`.
//!
//! Lives under `tests/mock_llm/` rather than as `tests/mock_llm.rs` because
//! Cargo compiles every `tests/*.rs` file as its own test binary, but leaves
//! subdirectories alone for exactly this purpose.
//!
//! # Wire shape
//!
//! The SSE bodies replicate what `OpenAIClient` parses: `data: {…}` lines
//! carrying a chunk with a non-empty `id` and a `choices` array whose entries
//! have `index`, `delta`, and an optional `finish_reason`, terminated by
//! `data: [DONE]`. Tool calls arrive as `delta.tool_calls` entries with
//! `index`/`id`/`function.name`/`function.arguments`, where `arguments` is a
//! **JSON-encoded string**, and the client only emits the accumulated calls
//! once it sees a `finish_reason` — so every scripted round ends with a
//! finish chunk.
//!
//! # Determinism
//!
//! Nothing sleeps. The server hands out scripted rounds in order and the
//! prompt loop blocks on the collector's completion signal, so each test's
//! request count is exact. Asking for more rounds than a test scripted is a
//! 500, not a hang.

use acton_ai::prelude::*;
use axum::extract::State;
use axum::http::header;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

// =============================================================================
// Scripted responses
// =============================================================================

/// One tool call the mock server should emit.
#[derive(Clone)]
pub struct ScriptedToolCall {
    id: String,
    name: String,
    arguments: Value,
}

impl ScriptedToolCall {
    fn new(id: &str, name: &str, arguments: Value) -> Self {
        Self {
            id: id.to_string(),
            name: name.to_string(),
            arguments,
        }
    }
}

/// Token counts a round should report in its final usage chunk.
#[derive(Clone, Copy)]
pub struct ScriptedUsage {
    prompt_tokens: u64,
    completion_tokens: u64,
    cached_tokens: u64,
}

/// An HTTP failure a round should answer with instead of a stream.
#[derive(Clone, Copy)]
pub struct ScriptedFailure {
    status: u16,
    /// Seconds for the `retry-after` header, which is what turns a 429 into a
    /// rate limit the client can honour rather than a bare error.
    retry_after_secs: Option<u64>,
}

/// One complete scripted response: some text, some tool calls, then a finish.
///
/// Or, for the failover suites, an HTTP failure — a provider that is down is
/// exactly as scriptable as one that answers.
#[derive(Clone, Default)]
pub struct Round {
    text: Option<String>,
    reasoning: Option<(String, u64)>,
    tool_calls: Vec<ScriptedToolCall>,
    usage: Option<ScriptedUsage>,
    finish_reason: Option<&'static str>,
    usage_finish_reason: Option<&'static str>,
    failure: Option<ScriptedFailure>,
    /// An in-band `data: {"error": …}` event that kills the stream after
    /// any scripted text, standing in for a provider whose 200 response
    /// dies mid-flight.
    mid_stream_error: Option<String>,
}

impl Round {
    /// A plain prose answer that ends the turn.
    pub fn text(text: &str) -> Self {
        Self {
            text: Some(text.to_string()),
            ..Self::default()
        }
    }

    /// A round whose only content is one tool call.
    pub fn tool_call(id: &str, name: &str, arguments: Value) -> Self {
        Self {
            tool_calls: vec![ScriptedToolCall::new(id, name, arguments)],
            ..Self::default()
        }
    }

    /// A round the server refuses with HTTP 500.
    ///
    /// A 500 carries no `retry-after`, so the client treats it as a terminal
    /// failure rather than something to wait out — which is the signal both
    /// the circuit breaker and the failover chain react to.
    pub fn server_error() -> Self {
        Self {
            failure: Some(ScriptedFailure {
                status: 500,
                retry_after_secs: None,
            }),
            ..Self::default()
        }
    }

    /// A round that starts streaming, emits its text, then dies with an
    /// in-band `data: {"error": …}` event instead of finishing.
    ///
    /// This is what a hosted provider's mid-stream failure actually looks
    /// like on the wire: the HTTP status was already 200 when the stream
    /// broke, so the only place the error can go is into the stream itself.
    pub fn mid_stream_error(text: &str, message: &str) -> Self {
        Self {
            text: Some(text.to_string()),
            mid_stream_error: Some(message.to_string()),
            ..Self::default()
        }
    }

    /// A round the server refuses with HTTP 429 and a `retry-after`.
    ///
    /// This is the provider saying "come back later", which is what model
    /// degradation reacts to — distinct from the outright failure above.
    pub fn rate_limited(retry_after_secs: u64) -> Self {
        Self {
            failure: Some(ScriptedFailure {
                status: 429,
                retry_after_secs: Some(retry_after_secs),
            }),
            ..Self::default()
        }
    }

    /// Sends private reasoning before the answer. With usage enabled, the
    /// given count is the portion of completion tokens spent on reasoning.
    #[must_use]
    pub fn with_reasoning(mut self, text: &str, tokens: u64) -> Self {
        self.reasoning = Some((text.to_string(), tokens));
        self
    }

    /// Makes this round report token usage in a final `stream_options` chunk.
    ///
    /// Without this the round sends no usage at all, standing in for an
    /// OpenAI-compatible server that ignores `stream_options`.
    #[must_use]
    pub fn with_usage(mut self, prompt_tokens: u64, completion_tokens: u64) -> Self {
        self.usage = Some(ScriptedUsage {
            prompt_tokens,
            completion_tokens,
            cached_tokens: 0,
        });
        self
    }

    /// Override the finish chunk, for example when output is cut off at a token limit.
    #[must_use]
    pub fn with_finish_reason(mut self, reason: &'static str) -> Self {
        self.finish_reason = Some(reason);
        self
    }

    /// Some compatible servers repeat the finish choice on the usage chunk.
    #[must_use]
    pub fn with_usage_finish_reason(mut self, reason: &'static str) -> Self {
        self.usage_finish_reason = Some(reason);
        self
    }

    /// Same as [`Self::with_usage`], but also reports a cached-prompt split.
    ///
    /// `prompt_tokens` is inclusive of `cached_tokens`, matching the real
    /// wire semantics — the client is responsible for splitting them.
    #[must_use]
    pub fn with_cached_usage(
        mut self,
        prompt_tokens: u64,
        completion_tokens: u64,
        cached_tokens: u64,
    ) -> Self {
        self.usage = Some(ScriptedUsage {
            prompt_tokens,
            completion_tokens,
            cached_tokens,
        });
        self
    }

    /// Adds another tool call to the same round, as a model emitting
    /// parallel calls would.
    #[must_use]
    pub fn with_tool_call(mut self, id: &str, name: &str, arguments: Value) -> Self {
        self.tool_calls
            .push(ScriptedToolCall::new(id, name, arguments));
        self
    }

    /// Renders the round as an SSE body in the exact shape the OpenAI client
    /// parses.
    fn to_sse(&self) -> String {
        let mut body = String::new();
        let mut push = |chunk: Value| {
            body.push_str("data: ");
            body.push_str(&serde_json::to_string(&chunk).expect("chunk must serialize"));
            body.push_str("\n\n");
        };

        if let Some((text, _)) = &self.reasoning {
            push(json!({
                "id": "chatcmpl-mock",
                "choices": [{"index": 0, "delta": {"reasoning_content": text}}],
            }));
        }

        if let Some(ref text) = self.text {
            push(json!({
                "id": "chatcmpl-mock",
                "choices": [{"index": 0, "delta": {"content": text}}],
            }));
        }

        for (index, call) in self.tool_calls.iter().enumerate() {
            push(json!({
                "id": "chatcmpl-mock",
                "choices": [{
                    "index": 0,
                    "delta": {"tool_calls": [{
                        "index": index,
                        "id": call.id,
                        "function": {
                            "name": call.name,
                            // The client accumulates `arguments` as a string
                            // and parses it once the round finishes.
                            "arguments": call.arguments.to_string(),
                        },
                    }]},
                }],
            }));
        }

        // A stream that dies mid-flight never reaches a finish chunk or
        // the `[DONE]` sentinel — the error event is the last thing sent.
        if let Some(ref message) = self.mid_stream_error {
            body.push_str("data: ");
            body.push_str(
                &serde_json::to_string(&json!({
                    "error": {"message": message, "type": "internal_server_error"},
                }))
                .expect("error event must serialize"),
            );
            body.push_str("\n\n");
            return body;
        }

        let finish_reason = self.finish_reason.unwrap_or(if self.tool_calls.is_empty() {
            "stop"
        } else {
            "tool_calls"
        });
        push(json!({
            "id": "chatcmpl-mock",
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }));

        // Usage arrives after the finish chunk, usually with no choices.
        if let Some(usage) = self.usage {
            let choices = match self.usage_finish_reason {
                Some(reason) => json!([{"index": 0, "delta": {}, "finish_reason": reason}]),
                None => json!([]),
            };
            push(json!({
                "id": "chatcmpl-mock",
                "choices": choices,
                "usage": {
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.prompt_tokens + usage.completion_tokens,
                    "prompt_tokens_details": {"cached_tokens": usage.cached_tokens},
                    "completion_tokens_details": self.reasoning.as_ref().map(
                        |(_, tokens)| json!({"reasoning_tokens": tokens})
                    ),
                },
            }));
        }

        body.push_str("data: [DONE]\n\n");
        body
    }

    /// The round as one body, for a request that did not ask for a stream.
    fn to_completion(&self) -> Value {
        let tool_calls: Vec<Value> = self
            .tool_calls
            .iter()
            .map(|call| {
                json!({
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments.to_string()},
                })
            })
            .collect();
        let finish_reason = if tool_calls.is_empty() {
            "stop"
        } else {
            "tool_calls"
        };
        let usage = self.usage.map_or((0, 0), |usage| {
            (usage.prompt_tokens, usage.completion_tokens)
        });
        json!({
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "created": 0,
            "model": "mock-model",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": self.text,
                    "tool_calls": if tool_calls.is_empty() { Value::Null } else { json!(tool_calls) },
                },
                "finish_reason": self.finish_reason.unwrap_or(finish_reason),
            }],
            "usage": {
                "prompt_tokens": usage.0,
                "completion_tokens": usage.1,
                "total_tokens": usage.0 + usage.1,
            },
        })
    }
}

// =============================================================================
// Mock server
// =============================================================================

#[derive(Clone)]
struct MockState {
    /// Rounds to serve, in order.
    script: Arc<Vec<Round>>,
    /// How many requests have been served so far.
    served: Arc<AtomicUsize>,
    /// Every request body the server received, in order.
    received: Arc<Mutex<Vec<Value>>>,
}

/// A running scripted OpenAI-compatible server.
pub struct MockServer {
    base_url: String,
    received: Arc<Mutex<Vec<Value>>>,
}

impl MockServer {
    /// Binds an ephemeral port and starts serving `script`, one round per
    /// request.
    pub async fn start(script: Vec<Round>) -> Self {
        let received = Arc::new(Mutex::new(Vec::new()));
        let state = MockState {
            script: Arc::new(script),
            served: Arc::new(AtomicUsize::new(0)),
            received: Arc::clone(&received),
        };

        let app = Router::new()
            .route("/v1/chat/completions", post(chat_completions))
            .with_state(state);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("binding an ephemeral port must succeed");
        let addr = listener
            .local_addr()
            .expect("a bound listener must have an address");

        tokio::spawn(async move {
            // Ends when the test's runtime is dropped.
            let _ = axum::serve(listener, app).await;
        });

        Self {
            base_url: format!("http://{addr}/v1"),
            received,
        }
    }

    /// The `/v1` base URL this server is listening on.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Every request body received so far, in order.
    pub fn requests(&self) -> Vec<Value> {
        self.received
            .lock()
            .expect("request log must not be poisoned")
            .clone()
    }

    /// How many requests the server has received.
    pub fn request_count(&self) -> usize {
        self.requests().len()
    }
}

async fn chat_completions(State(state): State<MockState>, Json(body): Json<Value>) -> Response {
    let streams = body["stream"] == Value::Bool(true);
    state
        .received
        .lock()
        .expect("request log must not be poisoned")
        .push(body);

    let index = state.served.fetch_add(1, Ordering::SeqCst);
    let Some(round) = state.script.get(index) else {
        // The prompt loop asked for more rounds than the test scripted —
        // surface that as a server error rather than hanging.
        return (
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            format!("mock server has no scripted round #{index}"),
        )
            .into_response();
    };

    if let Some(failure) = round.failure {
        let status = axum::http::StatusCode::from_u16(failure.status)
            .expect("a scripted failure must use a real status code");
        let mut response = (status, format!("scripted failure #{index}")).into_response();
        if let Some(secs) = failure.retry_after_secs {
            response.headers_mut().insert(
                header::RETRY_AFTER,
                header::HeaderValue::from_str(&secs.to_string())
                    .expect("a number is a valid header value"),
            );
        }
        return response;
    }

    if !streams {
        return Json(round.to_completion()).into_response();
    }

    (
        [(header::CONTENT_TYPE, "text/event-stream")],
        round.to_sse(),
    )
        .into_response()
}

// =============================================================================
// Helpers
// =============================================================================

/// Launches a runtime whose only provider is `server`.
pub async fn runtime_pointed_at(server: &MockServer, app_name: &str) -> ActonAI {
    ActonAI::builder()
        .app_name(app_name)
        .provider(ProviderConfig::openai_compatible(
            server.base_url.clone(),
            "mock-model",
        ))
        .launch()
        .await
        .expect("launching the runtime must succeed")
}

/// Renders a `[providers.<name>]` TOML block pointing at `server`.
///
/// Tests that need real TOML parsing — pricing especially, where the whole
/// point is that dollars survive the round trip from a config file — build
/// their config from these blocks rather than constructing config structs by
/// hand.
pub fn provider_toml(name: &str, server: &MockServer, model: &str) -> String {
    format!(
        "[providers.{name}]\ntype = \"openai\"\nmodel = \"{model}\"\nbase_url = \"{}\"\n",
        server.base_url
    )
}

/// The `model` field of every request the server received, in order.
///
/// This is the only honest way to see model degradation: the served model is
/// whatever went out on the wire, not whatever the config says.
pub fn models_requested(server: &MockServer) -> Vec<String> {
    server
        .requests()
        .iter()
        .map(|body| {
            body["model"]
                .as_str()
                .expect("every request must name a model")
                .to_string()
        })
        .collect()
}

/// Finds a named tool's entry in a recorded request body.
pub fn tool_named<'a>(request: &'a Value, name: &str) -> Option<&'a Value> {
    request
        .get("tools")?
        .as_array()?
        .iter()
        .find(|tool| tool["function"]["name"] == name)
}

// =============================================================================
// Harness self-test
// =============================================================================

/// Pins the SSE shape this harness renders.
///
/// Every suite that uses the mock is really asserting against
/// `src/llm/openai.rs`'s parser, so the bytes here have to keep matching the
/// wire format that parser expects. This test is the thing that notices when
/// they drift — and, because Cargo compiles this module into each test binary
/// separately, it is also what keeps every builder below exercised no matter
/// which subset a given suite happens to call.
#[test]
fn scripted_rounds_render_the_wire_shape_the_client_parses() {
    let body = Round::text("hello")
        .with_tool_call("call_1", "echo", json!({"value": "hi"}))
        .with_cached_usage(100, 5, 40)
        .to_sse();

    let chunks: Vec<Value> = body
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("every chunk must be valid JSON"))
        .collect();

    // Tool-call arguments ride as a JSON-encoded *string*, not an object.
    let tool_call = &chunks[1]["choices"][0]["delta"]["tool_calls"][0];
    assert_eq!(
        tool_call["function"]["arguments"],
        json!(r#"{"value":"hi"}"#)
    );

    // A round with tool calls must finish as `tool_calls`, or the client
    // never flushes the accumulated call.
    let finish = &chunks[2];
    assert_eq!(finish["choices"][0]["finish_reason"], json!("tool_calls"));

    // The usage chunk comes *after* the finish chunk and carries an EMPTY
    // `choices` array — the case the parser has to tolerate.
    let usage = chunks.last().expect("a usage chunk must be present");
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"]["prompt_tokens"], json!(100));
    assert_eq!(usage["usage"]["completion_tokens"], json!(5));
    assert_eq!(
        usage["usage"]["prompt_tokens_details"]["cached_tokens"],
        json!(40)
    );

    // `Round::with_usage` is the same path with no cache split.
    let plain = Round::text("hi")
        .with_usage(7, 8)
        .with_reasoning("plan", 3)
        .to_sse();
    assert!(plain.contains(r#""reasoning_content":"plan""#), "{plain}");
    assert!(
        plain.contains(r#""completion_tokens_details":{"reasoning_tokens":3}"#),
        "{plain}"
    );
    assert!(plain.contains(r#""prompt_tokens":7"#), "{plain}");
    let repeated = Round::text("hi")
        .with_usage(7, 8)
        .with_usage_finish_reason("stop")
        .to_sse();
    assert_eq!(repeated.matches(r#""finish_reason":"stop""#).count(), 2);
    let truncated = Round::text("partial").with_finish_reason("length").to_sse();
    assert!(
        truncated.contains(r#""finish_reason":"length""#),
        "{truncated}"
    );
    assert!(
        plain.ends_with("data: [DONE]\n\n"),
        "the stream must terminate"
    );
}

/// Pins the shape of a stream that dies mid-flight.
///
/// The whole point of [`Round::mid_stream_error`] is what it does NOT send:
/// no finish chunk, no `[DONE]` sentinel — the in-band error event is the
/// last thing on the wire, exactly as a hosted provider's dropped stream
/// looks after the 200 headers have already gone out.
#[test]
fn a_mid_stream_error_round_dies_without_finishing() {
    let body = Round::mid_stream_error("partial ", "connection reset").to_sse();

    assert!(body.contains(r#""content":"partial ""#), "{body}");
    assert!(
        body.contains(r#""message":"connection reset""#),
        "the error event must carry the scripted message: {body}"
    );
    assert!(
        !body.contains("[DONE]") && !body.contains("finish_reason"),
        "a dying stream must never look finished: {body}"
    );
}

/// Keeps the bare tool-call constructor and the request-inspection helpers
/// exercised in every binary, per this module's own compile-per-suite rule.
#[test]
fn request_helpers_pick_tools_out_of_a_captured_body() {
    let body = Round::tool_call("call_9", "echo", json!({"value": "hi"})).to_sse();
    assert!(body.contains(r#""finish_reason":"tool_calls""#), "{body}");

    let request = json!({"tools": [
        {"type": "function", "function": {"name": "echo", "parameters": {"type": "object"}}},
    ]});
    assert!(tool_named(&request, "echo").is_some());
    assert!(tool_named(&request, "missing").is_none());
    assert!(!contains_ref(&request));
    assert!(contains_ref(&json!({"schema": {"$ref": "#/defs/x"}})));
}

/// Pins the TOML this harness renders, and that it round-trips through the
/// real config parser back to the address the server is actually listening on.
///
/// Suites that build a runtime from a config file depend on both halves; this
/// is what notices if either drifts.
#[tokio::test]
async fn rendered_provider_toml_round_trips_through_the_config_parser() {
    let server = MockServer::start(vec![Round::text("unused")]).await;

    let toml = provider_toml("claude", &server, "sonnet-mock");
    let config = acton_ai::config::from_str(&toml).expect("the rendered TOML must parse");

    let provider = config
        .providers
        .get("claude")
        .expect("the provider must be keyed by the name it was given");
    assert_eq!(provider.model, "sonnet-mock");
    assert_eq!(
        provider.base_url.as_deref(),
        Some(server.base_url.as_str()),
        "the block must point at the port this server actually bound"
    );
}

/// Pins the failure shapes the harness serves, and that the client turns each
/// into the error the failover machinery keys off.
///
/// A 500 must be terminal and a 429 must carry its `retry-after`; if either
/// drifts, the circuit-breaker and degradation suites would still pass while
/// testing something else entirely.
#[tokio::test]
async fn scripted_failures_come_back_as_the_statuses_they_claim() {
    let server = MockServer::start(vec![
        Round::server_error(),
        Round::rate_limited(7),
        Round::text("recovered"),
    ])
    .await;
    let url = format!("{}/chat/completions", server.base_url());
    let client = reqwest::Client::new();
    let body = json!({"model": "mock-model", "messages": []});

    let first = client
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("the mock must answer");
    assert_eq!(first.status().as_u16(), 500);
    assert!(
        first.headers().get(header::RETRY_AFTER).is_none(),
        "a 500 must not look retriable"
    );

    let second = client
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("the mock must answer");
    assert_eq!(second.status().as_u16(), 429);
    assert_eq!(
        second
            .headers()
            .get(header::RETRY_AFTER)
            .and_then(|value| value.to_str().ok()),
        Some("7"),
        "without this header the client has no rate limit to honour"
    );

    // A failure round consumes its slot, so the script advances past it.
    let third = client
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("the mock must answer");
    assert_eq!(third.status().as_u16(), 200);

    assert_eq!(
        models_requested(&server),
        vec![
            "mock-model".to_string(),
            "mock-model".to_string(),
            "mock-model".to_string()
        ],
        "every request, including the refused ones, is logged with its model"
    );
}

/// Recursively reports whether any `$ref` appears in a JSON value.
///
/// Provider support for `$ref`/`$defs` inside a tool's `input_schema` is
/// inconsistent, so both suites assert their schemas are self-contained.
pub fn contains_ref(value: &Value) -> bool {
    match value {
        Value::Object(map) => map.contains_key("$ref") || map.values().any(contains_ref),
        Value::Array(items) => items.iter().any(contains_ref),
        _ => false,
    }
}
