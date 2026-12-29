#![doc = include_str!("../README.md")]

#[cfg(feature = "chatgpt")]
pub mod chatgpt;
mod responses;

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

// =============================================================================
// Scripted responses
// =============================================================================

/// One tool call for the model to make.
#[derive(Clone, Debug)]
struct ScriptedToolCall {
    id: String,
    name: String,
    /// The JSON text that goes on the wire, which need not parse.
    arguments: String,
}

impl ScriptedToolCall {
    fn new(id: &str, name: &str, arguments: String) -> Self {
        Self {
            id: id.to_string(),
            name: name.to_string(),
            arguments,
        }
    }
}

/// Token counts a round should report in its final usage chunk.
#[derive(Clone, Copy, Debug)]
struct ScriptedUsage {
    prompt_tokens: u64,
    completion_tokens: u64,
    cached_tokens: u64,
}

/// An HTTP failure a round should answer with instead of a stream.
#[derive(Clone, Debug)]
struct ScriptedFailure {
    status: u16,
    /// What the server says about it, in the error object OpenAI uses.
    /// `None` answers with a plain line of text.
    message: Option<String>,
    /// Seconds for the `retry-after` header, which is what turns a 429 into a
    /// rate limit the client can honour rather than a bare error.
    retry_after_secs: Option<u64>,
}

/// One complete scripted response: some text, some tool calls, then a finish.
///
/// Or an HTTP failure, since a provider that is down is exactly as scriptable
/// as one that answers.
#[derive(Clone, Debug, Default)]
pub struct Round {
    /// The answer, in the pieces it arrives in. Empty means no text at all.
    text: Vec<String>,
    /// How long a stream waits before each event after its first.
    pace: Option<Duration>,
    reasoning: Option<(String, u64)>,
    tool_calls: Vec<ScriptedToolCall>,
    usage: Option<ScriptedUsage>,
    finish_reason: Option<String>,
    usage_finish_reason: Option<String>,
    failure: Option<ScriptedFailure>,
    /// An in-band `data: {"error": …}` event that kills the stream after
    /// any scripted text, standing in for a provider whose 200 response
    /// dies mid-flight.
    mid_stream_error: Option<String>,
    /// Whether the stream ends after the scripted text and calls, with
    /// nothing that says so.
    breaks_off: bool,
}

impl Round {
    /// A plain prose answer that ends the turn.
    pub fn text(text: &str) -> Self {
        Self {
            text: vec![text.to_string()],
            ..Self::default()
        }
    }

    /// A prose answer that arrives in the given pieces, one stream event
    /// each, as a real model's does.
    ///
    /// The agent sees the pieces joined with nothing between them. A request
    /// that did not ask for a stream gets the whole answer at once.
    pub fn text_chunks<I>(chunks: I) -> Self
    where
        I: IntoIterator,
        I::Item: AsRef<str>,
    {
        Self {
            text: chunks
                .into_iter()
                .map(|chunk| chunk.as_ref().to_string())
                .collect(),
            ..Self::default()
        }
    }

    /// A prose answer that arrives a word at a time.
    ///
    /// Each piece is a word with the whitespace before it, so the pieces
    /// join back into exactly `text`.
    pub fn text_by_word(text: &str) -> Self {
        Self::text_chunks(words(text))
    }

    /// Makes a streamed round wait this long before every event after its
    /// first, so the answer arrives over time instead of all at once.
    ///
    /// This is what lets a test act in the middle of an answer: cancel it,
    /// draw it as it grows, or time out on it. The response starts at once;
    /// only the events are spaced. A request that did not ask for a stream
    /// is answered without waiting.
    #[must_use]
    pub fn paced(mut self, pause: Duration) -> Self {
        self.pace = Some(pause);
        self
    }

    /// A round whose only content is one tool call.
    ///
    /// `arguments` are sent as given and never checked against the tool's
    /// schema, so a test can also script a call that is wrong.
    pub fn tool_call(id: &str, name: &str, arguments: Value) -> Self {
        Self {
            tool_calls: vec![ScriptedToolCall::new(id, name, arguments.to_string())],
            ..Self::default()
        }
    }

    /// A round whose tool call stops partway through its arguments, as one
    /// does when the reply reaches its token limit.
    ///
    /// `arguments` is the text the model got out before it was cut off.
    pub fn cut_off_tool_call(id: &str, name: &str, arguments: &str) -> Self {
        Self {
            tool_calls: vec![ScriptedToolCall::new(id, name, arguments.to_string())],
            finish_reason: Some("length".to_string()),
            ..Self::default()
        }
    }

    /// A round the server refuses with HTTP 500.
    ///
    /// The response carries no `retry-after`, so `acton-ai` treats it as a
    /// failure rather than something to wait out. Both the circuit breaker
    /// and the failover chain react to it.
    pub fn server_error() -> Self {
        Self {
            failure: Some(ScriptedFailure {
                status: 500,
                message: None,
                retry_after_secs: None,
            }),
            ..Self::default()
        }
    }

    /// A round the server refuses with this HTTP status, saying why.
    ///
    /// For a refusal whose words matter, such as a model that takes no
    /// images. The body is the error object OpenAI uses, with `message` in
    /// it.
    ///
    /// # Panics
    ///
    /// The server panics when it plays the round and `status` is not a
    /// valid HTTP status.
    pub fn refused(status: u16, message: &str) -> Self {
        Self {
            failure: Some(ScriptedFailure {
                status,
                message: Some(message.to_string()),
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
    ///
    /// A request that did not ask for a stream gets the same error object
    /// with HTTP 500.
    pub fn mid_stream_error(text: &str, message: &str) -> Self {
        Self {
            text: vec![text.to_string()],
            mid_stream_error: Some(message.to_string()),
            ..Self::default()
        }
    }

    /// The connection closes after `text`, without an error and without a
    /// word that the reply is over: a server that was stopped, or a proxy
    /// that gave up on it.
    ///
    /// A request that did not ask for a stream gets `text` as a whole
    /// reply, since its length says when it is all there.
    pub fn breaks_off(text: &str) -> Self {
        Self {
            text: vec![text.to_string()],
            breaks_off: true,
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
                message: None,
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
    pub fn with_finish_reason(mut self, reason: &str) -> Self {
        self.finish_reason = Some(reason.to_string());
        self
    }

    /// Some compatible servers repeat the finish choice on the usage chunk.
    #[must_use]
    pub fn with_usage_finish_reason(mut self, reason: &str) -> Self {
        self.usage_finish_reason = Some(reason.to_string());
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
            .push(ScriptedToolCall::new(id, name, arguments.to_string()));
        self
    }

    fn finish_reason(&self) -> &str {
        let default = if self.tool_calls.is_empty() {
            "stop"
        } else {
            "tool_calls"
        };
        self.finish_reason.as_deref().unwrap_or(default)
    }

    fn usage_json(&self, usage: ScriptedUsage) -> Value {
        json!({
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.prompt_tokens + usage.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": usage.cached_tokens},
            "completion_tokens_details": self.reasoning.as_ref().map(
                |(_, tokens)| json!({"reasoning_tokens": tokens})
            ),
        })
    }

    /// The round as server-sent events, in the order they go out.
    ///
    /// Tool-call arguments travel as a JSON-encoded string. Clients emit the
    /// accumulated calls once they see a `finish_reason`, so every round that
    /// is not cut off ends with a finish chunk.
    fn sse_events(&self) -> Vec<String> {
        let mut events = Vec::new();
        let mut push = |chunk: Value| events.push(format!("data: {chunk}\n\n"));

        if let Some((text, _)) = &self.reasoning {
            push(json!({
                "id": "chatcmpl-mock",
                "choices": [{"index": 0, "delta": {"reasoning_content": text}}],
            }));
        }

        for piece in &self.text {
            push(json!({
                "id": "chatcmpl-mock",
                "choices": [{"index": 0, "delta": {"content": piece}}],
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
                            "arguments": call.arguments,
                        },
                    }]},
                }],
            }));
        }

        // A stream that dies mid-flight never reaches a finish chunk or
        // the `[DONE]` sentinel — the error event is the last thing sent.
        if let Some(ref message) = self.mid_stream_error {
            push(error_json(message));
            return events;
        }

        if self.breaks_off {
            return events;
        }

        let finish_reason = self.finish_reason();
        push(json!({
            "id": "chatcmpl-mock",
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }));

        // Usage arrives after the finish chunk, usually with no choices.
        if let Some(usage) = self.usage {
            let choices = match &self.usage_finish_reason {
                Some(reason) => json!([{"index": 0, "delta": {}, "finish_reason": reason}]),
                None => json!([]),
            };
            push(json!({
                "id": "chatcmpl-mock",
                "choices": choices,
                "usage": self.usage_json(usage),
            }));
        }

        events.push("data: [DONE]\n\n".to_string());
        events
    }

    /// The whole answer, or `None` for a round that scripted no text.
    fn whole_text(&self) -> Option<String> {
        (!self.text.is_empty()).then(|| self.text.concat())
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
                    "function": {"name": call.name, "arguments": call.arguments},
                })
            })
            .collect();
        json!({
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "created": 0,
            "model": "mock-model",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": self.whole_text(),
                    "reasoning_content": self.reasoning.as_ref().map(|(text, _)| text),
                    "tool_calls": if tool_calls.is_empty() { Value::Null } else { json!(tool_calls) },
                },
                "finish_reason": self.finish_reason(),
            }],
            "usage": self.usage.map(|usage| self.usage_json(usage)),
        })
    }
}

/// Splits text into words, each keeping the whitespace before it.
fn words(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut start = 0;
    let mut in_word = false;
    for (at, character) in text.char_indices() {
        if character.is_whitespace() {
            if in_word {
                pieces.push(&text[start..at]);
                start = at;
            }
            in_word = false;
        } else {
            in_word = true;
        }
    }
    if start < text.len() {
        pieces.push(&text[start..]);
    }
    pieces
}

/// A response body that sends the events one at a time, waiting `pause`
/// before each one after the first.
///
/// Nothing runs in the background: the wait happens when the connection asks
/// for the next piece, so a client that hangs up ends it there.
fn paced_body(events: Vec<String>, pause: Duration) -> Body {
    let events = events.into_iter().enumerate();
    Body::from_stream(futures_util::stream::unfold(
        events,
        move |mut events| async move {
            let (index, event) = events.next()?;
            if index > 0 {
                tokio::time::sleep(pause).await;
            }
            Some((Ok::<_, Infallible>(event), events))
        },
    ))
}

fn error_json(message: &str) -> Value {
    json!({"error": {"message": message, "type": "internal_server_error"}})
}

// =============================================================================
// Mock server
// =============================================================================

#[derive(Clone, Debug)]
struct MockState {
    /// Rounds to serve, in order.
    script: Arc<[Round]>,
    /// Whether a request past the last round starts the script again.
    looping: bool,
    /// Every request body the server received, in order. The next round to
    /// serve is the length of this log.
    received: Arc<Mutex<Vec<Value>>>,
}

impl MockState {
    fn received(&self) -> MutexGuard<'_, Vec<Value>> {
        self.received
            .lock()
            .expect("request log must not be poisoned")
    }

    /// The round that answers request number `index`, counted from zero.
    fn round(&self, index: usize) -> Option<&Round> {
        if self.looping && !self.script.is_empty() {
            return self.script.get(index % self.script.len());
        }
        self.script.get(index)
    }
}

/// A running scripted OpenAI-compatible server.
///
/// It listens on a free local port and stops accepting connections when
/// dropped, so keep it alive for as long as the agent under test runs.
#[derive(Debug)]
pub struct MockServer {
    base_url: String,
    state: MockState,
    task: tokio::task::JoinHandle<()>,
}

impl MockServer {
    /// Starts a server that answers one request with each round, in order.
    ///
    /// A request past the end of the script gets HTTP 500 with a message that
    /// names the missing round, so a runaway agent fails instead of hanging.
    /// It is still recorded in [`requests`](Self::requests).
    ///
    /// Rounds go out in the order requests arrive. If several agents run at
    /// once, give each its own server to keep the test repeatable.
    ///
    /// # Panics
    ///
    /// Panics if no local port can be bound, or outside a Tokio runtime.
    pub async fn start(script: Vec<Round>) -> Self {
        Self::serve(script, false).await
    }

    /// Starts a server that never runs out: the request after the last round
    /// gets the first round again.
    ///
    /// For a model that has to keep answering for as long as something is
    /// run by hand or shown, such as an app in a demo, where nobody can say
    /// ahead of time how many questions will come. A test that knows its
    /// script should use [`start`](Self::start), which fails an agent that
    /// asks for more than was scripted.
    ///
    /// # Panics
    ///
    /// Panics if no local port can be bound, or outside a Tokio runtime.
    pub async fn start_looping(script: Vec<Round>) -> Self {
        Self::serve(script, true).await
    }

    /// Starts a server as [`start`](Self::start) does that also says which
    /// models it has, at `GET /v1/models`.
    ///
    /// A server started any other way answers that request with HTTP 404, as
    /// one without a list does. Neither counts it in
    /// [`requests`](Self::requests).
    ///
    /// # Panics
    ///
    /// Panics if no local port can be bound, or outside a Tokio runtime.
    pub async fn start_with_models(script: Vec<Round>, models: &[&str]) -> Self {
        let models: Vec<Value> = models.iter().map(|id| json!({ "id": id })).collect();
        let list = json!({ "object": "list", "data": models });
        let listing = Router::new().route("/v1/models", get(|| async move { Json(list) }));
        Self::serve_with(script, false, listing).await
    }

    async fn serve(script: Vec<Round>, looping: bool) -> Self {
        Self::serve_with(script, looping, Router::new()).await
    }

    async fn serve_with(script: Vec<Round>, looping: bool, more: Router) -> Self {
        let state = MockState {
            script: script.into(),
            looping,
            received: Arc::default(),
        };

        let app = Router::new()
            .route("/v1/chat/completions", post(chat_completions))
            .route("/v1/responses", post(responses))
            .with_state(state.clone())
            .merge(more);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("binding an ephemeral port must succeed");
        let addr = listener
            .local_addr()
            .expect("a bound listener must have an address");

        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        Self {
            base_url: format!("http://{addr}/v1"),
            state,
            task,
        }
    }

    /// The `/v1` base URL this server is listening on.
    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Every request body received so far, in order.
    ///
    /// These are the bytes that went out on the wire, parsed as JSON: the
    /// messages, the tools on offer and the sampling settings.
    #[must_use]
    pub fn requests(&self) -> Vec<Value> {
        self.state.received().clone()
    }

    /// How many requests the server has received, refused ones included.
    #[must_use]
    pub fn request_count(&self) -> usize {
        self.state.received().len()
    }

    /// How many scripted rounds nobody has asked for yet.
    ///
    /// Assert that this is zero to catch an agent that stopped early. On a
    /// looping server it counts the first pass through the script only.
    #[must_use]
    pub fn remaining_rounds(&self) -> usize {
        self.state.script.len().saturating_sub(self.request_count())
    }

    /// The model named by each request, in order.
    ///
    /// # Panics
    ///
    /// Panics if a request did not name a model.
    #[must_use]
    pub fn models_requested(&self) -> Vec<String> {
        self.state
            .received()
            .iter()
            .map(|body| {
                body["model"]
                    .as_str()
                    .expect("every request must name a model")
                    .to_string()
            })
            .collect()
    }

    /// Renders a `[providers.<name>]` block of `acton-ai.toml` that points at
    /// this server, for testing a config file or the `acton-ai` CLI.
    #[must_use]
    pub fn provider_toml(&self, name: &str, model: &str) -> String {
        format!(
            "[providers.{name}]\ntype = \"openai\"\nmodel = \"{model}\"\nbase_url = \"{}\"\n",
            self.base_url
        )
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn chat_completions(State(state): State<MockState>, Json(body): Json<Value>) -> Response {
    answer(
        &state,
        body,
        &Shape {
            events: Round::sse_events,
            whole: Round::to_completion,
        },
    )
}

async fn responses(State(state): State<MockState>, Json(body): Json<Value>) -> Response {
    if let Some(error) = responses::objection(&body) {
        // It takes its round with it, as every request does.
        state.received().push(body);
        return (StatusCode::BAD_REQUEST, Json(error)).into_response();
    }
    answer(
        &state,
        body,
        &Shape {
            events: Round::response_events,
            whole: Round::to_response,
        },
    )
}

/// How one of the two APIs writes a round.
struct Shape {
    events: fn(&Round) -> Vec<String>,
    whole: fn(&Round) -> Value,
}

/// Records a request and answers it with its round.
fn answer(state: &MockState, body: Value, shape: &Shape) -> Response {
    let streams = body["stream"] == Value::Bool(true);
    let index = {
        let mut received = state.received();
        received.push(body);
        received.len() - 1
    };
    let Some(round) = state.round(index) else {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("mock server has no scripted round #{index}"),
        )
            .into_response();
    };

    if let Some(failure) = &round.failure {
        let status = StatusCode::from_u16(failure.status)
            .expect("a scripted failure must use a real status code");
        let mut response = match &failure.message {
            Some(message) => (status, Json(error_json(message))).into_response(),
            None => (status, format!("scripted failure #{index}")).into_response(),
        };
        if let Some(secs) = failure.retry_after_secs {
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, header::HeaderValue::from(secs));
        }
        return response;
    }

    if streams {
        let events = (shape.events)(round);
        let body = match round.pace {
            Some(pause) => paced_body(events, pause),
            None => Body::from(events.concat()),
        };
        return ([(header::CONTENT_TYPE, "text/event-stream")], body).into_response();
    }

    match &round.mid_stream_error {
        Some(message) => {
            (StatusCode::INTERNAL_SERVER_ERROR, Json(error_json(message))).into_response()
        }
        None => Json((shape.whole)(round)).into_response(),
    }
}

// =============================================================================
// Reading requests
// =============================================================================

/// Finds the definition of a named tool in a recorded request body.
///
/// `None` means the agent did not offer that tool to the model.
#[must_use]
pub fn tool_named<'a>(request: &'a Value, name: &str) -> Option<&'a Value> {
    request
        .get("tools")?
        .as_array()?
        .iter()
        .find(|tool| tool["function"]["name"] == name || tool["name"] == name)
}

/// What each tool call returned to the model, in the order of the messages in
/// a recorded request body.
///
/// A request carries the whole conversation, so results from earlier rounds
/// are included.
#[must_use]
pub fn tool_results(request: &Value) -> Vec<&str> {
    let list = |name: &str| request[name].as_array().into_iter().flatten();
    let of_chat_completions = list("messages")
        .filter(|message| message["role"] == "tool")
        .filter_map(|message| message["content"].as_str());
    let of_responses = list("input")
        .filter(|item| item["type"] == "function_call_output")
        .filter_map(|item| item["output"].as_str());
    of_chat_completions.chain(of_responses).collect()
}

#[cfg(test)]
mod tests;
