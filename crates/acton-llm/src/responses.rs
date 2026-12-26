//! Client for OpenAI's Responses API on a person's ChatGPT plan.
//!
//! A person who signs in with ChatGPT can let an open-source app that runs
//! on their own machine use their plan. The app then sends its requests to
//! `POST /v1/responses` with the access token of that sign-in instead of an
//! API key. OpenAI documents the route at
//! <https://developers.openai.com/siwc/token-sharing-open-source>.
//!
//! This client speaks the part of the Responses API that route accepts,
//! and nothing else:
//!
//! - every request is sent with `store: false` and `stream: true`, and
//!   carries the whole history in `input`;
//! - system messages go in `instructions` or as developer messages, since a
//!   system item is refused;
//! - function tools are grouped in one namespace;
//! - a reply's length, temperature and nucleus cannot be set, so a request
//!   that sets one is refused here, by name, before it is sent.
//!
//! Signing in, keeping the tokens and renewing them is the application's
//! work. The client only asks an [`AccessTokens`] source for the token to
//! send.

use crate::client::{ClientRequest, LLMClient, LLMClientResponse, LLMEventStream, LLMStreamEvent};
use crate::config::{ProviderConfig, ResponseFormat, SamplingParams};
use crate::content::{Content, ContentPart, Image, ImageDetail};
use crate::error::LLMError;
use crate::limits::{self, ModelLimits};
use crate::messages::{
    Message, MessageRole, ReasoningState, StopReason, ToolCall, ToolChoice, ToolDefinition, Usage,
};
use crate::ExtraBody;
use async_trait::async_trait;
use futures::StreamExt;
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

/// Where a person reviews what apps have used of their ChatGPT plan, and
/// sets each app's limit. Show it wherever plan usage or a plan limit is
/// shown.
pub const CHATGPT_USAGE_URL: &str = "https://chatgpt.com/settings/usage";

/// The namespace every function tool is sent in.
const TOOL_NAMESPACE: &str = "tools";

/// What the model is told the namespace holds.
const TOOL_NAMESPACE_DESCRIPTION: &str = "The tools available in this session.";

/// What a tool result says when the tool returned an image and nothing else.
const IMAGE_ONLY_TOOL_RESULT: &str = "The tool returned an image. It follows in the next message.";

/// The provider name in errors about a setting this route does not take.
const ROUTE: &str = "ChatGPT plan usage (provider type `chatgpt`)";

/// An access token from a person's sign-in.
///
/// It is a credential. It never appears in `Debug` output, and the only way
/// to read it is [`expose`](Self::expose), so that each place it is read
/// can be found.
#[derive(Clone, PartialEq, Eq)]
pub struct AccessToken(String);

impl AccessToken {
    /// Wraps a token as the token endpoint returned it.
    #[must_use]
    pub fn new(token: impl Into<String>) -> Self {
        Self(token.into())
    }

    /// The token itself, for the `Authorization` header or the credential
    /// store. Never log it.
    #[must_use]
    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for AccessToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("AccessToken([redacted])")
    }
}

/// Where a [`ResponsesClient`] gets the access token for each request.
///
/// The application implements this over whatever owns the sign-in. An
/// access token lasts about an hour, so the source renews it; the client
/// never keeps one between requests.
///
/// Both methods are called from the task a request runs on, never from the
/// owner's own message handling, so an implementation may wait for the
/// owner's answer.
#[async_trait]
pub trait AccessTokens: Send + Sync + fmt::Debug {
    /// A token that is valid now, renewed first if it is about to expire.
    ///
    /// # Errors
    ///
    /// [`LLMError::sign_in_required`] when nobody is signed in or the
    /// sign-in has ended, and the error of the renewal when that failed for
    /// another reason.
    async fn current(&self) -> Result<AccessToken, LLMError>;

    /// A replacement for a token the API has just refused.
    ///
    /// The client calls this once for a refused request and sends the
    /// request again with the answer. An implementation whose current token
    /// already differs from `refused` hands that one back, so that several
    /// requests refused at once cause one renewal.
    ///
    /// # Errors
    ///
    /// As [`current`](Self::current).
    async fn replace(&self, refused: &AccessToken) -> Result<AccessToken, LLMError>;
}

/// A model the signed-in account may use.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[non_exhaustive]
pub struct PlanModel {
    /// The name to send as the model of a request.
    pub slug: String,
    /// The name to show a person.
    pub display_name: String,
}

/// Client for OpenAI's Responses API on a person's ChatGPT plan.
///
/// The route is OpenAI's documented one for open-source apps that run on the
/// person's own machine, at
/// <https://developers.openai.com/siwc/token-sharing-open-source>. A paid or
/// remotely hosted product is not covered by it.
///
/// It accepts less than the API does with a key, and the client sends
/// nothing else:
///
/// - every request has `store: false` and `stream: true`, and carries the
///   whole history;
/// - system messages go in `instructions`, or as developer messages when
///   they come later in a history;
/// - function tools are grouped in one namespace;
/// - a reply's length, temperature and nucleus cannot be set. A request or a
///   configuration that sets one is refused by name before anything is sent.
///
/// A reply counts only once the service reports it complete.
///
/// ```no_run
/// use acton_llm::{
///     async_trait, AccessToken, AccessTokens, ClientRequest, LLMClient, LLMError, Message,
///     ProviderConfig, ResponsesClient,
/// };
/// use std::sync::Arc;
///
/// /// A token that was read from somewhere and is never renewed.
/// #[derive(Debug)]
/// struct Fixed(AccessToken);
///
/// #[async_trait]
/// impl AccessTokens for Fixed {
///     async fn current(&self) -> Result<AccessToken, LLMError> {
///         Ok(self.0.clone())
///     }
///     async fn replace(&self, _refused: &AccessToken) -> Result<AccessToken, LLMError> {
///         Err(LLMError::sign_in_required("the access token was refused"))
///     }
/// }
///
/// # async fn example(token: AccessToken) -> Result<(), LLMError> {
/// let config = ProviderConfig::chatgpt_plan("gpt-5.2");
/// let client = ResponsesClient::new(&config, Arc::new(Fixed(token)))?;
/// let reply = client
///     .send_request(ClientRequest::new(&[Message::user("Hello!")]))
///     .await?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct ResponsesClient {
    client: Client,
    base_url: String,
    model: String,
    tokens: Arc<dyn AccessTokens>,
    extra_body: ExtraBody,
}

/// The request fields this route refuses, as OpenAI lists them, and the
/// ones this client sets itself. An extra body may name none of them.
const CLOSED_FIELDS: &[&str] = &[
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
    "store",
    "stream",
    "input",
    "instructions",
    "reasoning",
    "text",
];

/// The first sampling setting in `sampling` that this route does not take.
fn refused_setting(sampling: &SamplingParams) -> Option<String> {
    let named = [
        ("temperature", sampling.temperature.is_some()),
        ("top_p", sampling.top_p.is_some()),
        ("top_k", sampling.top_k.is_some()),
        ("frequency_penalty", sampling.frequency_penalty.is_some()),
        ("presence_penalty", sampling.presence_penalty.is_some()),
        ("seed", sampling.seed.is_some()),
        ("stop_sequences", sampling.stop_sequences.is_some()),
    ];
    named
        .into_iter()
        .find_map(|(name, set)| set.then(|| name.to_string()))
        .or_else(|| refused_extra(&sampling.extra_body))
}

/// The first field of an extra body that this route does not take.
fn refused_extra(extra: &ExtraBody) -> Option<String> {
    extra
        .as_object()
        .keys()
        .find(|key| CLOSED_FIELDS.contains(&key.as_str()))
        .map(|key| format!("extra_body.{key}"))
}

/// What to tell someone who set `setting`.
fn refusal(setting: &str) -> String {
    format!(
        "`{setting}` is set, and {ROUTE} does not accept it; remove it for this provider, or \
         use a provider with an API key"
    )
}

impl ResponsesClient {
    /// Creates a client that sends to `config`'s base URL as `config`'s
    /// model, with tokens from `tokens`.
    ///
    /// # Errors
    ///
    /// [`LLMError::invalid_config`] when the configuration sets a sampling
    /// parameter or an extra body field this route does not accept, naming
    /// it; and [`LLMError::network`] if the HTTP client cannot be created.
    pub fn new(config: &ProviderConfig, tokens: Arc<dyn AccessTokens>) -> Result<Self, LLMError> {
        if let Some(setting) =
            refused_setting(&config.sampling).or_else(|| refused_extra(&config.extra_body))
        {
            return Err(LLMError::invalid_config(&setting, refusal(&setting)));
        }
        #[cfg(feature = "fips")]
        crate::ensure_fips()?;
        let client = Client::builder()
            .timeout(config.timeout)
            .build()
            .map_err(|e| LLMError::network(format!("failed to create HTTP client: {e}")))?;
        Ok(Self {
            client,
            base_url: config.base_url.trim_end_matches('/').to_string(),
            model: config.model.clone(),
            tokens,
            extra_body: config.extra_body.clone(),
        })
    }

    /// The models the signed-in account may choose from, in the order the
    /// service lists them.
    ///
    /// The list belongs to the account: ask again after another account
    /// signs in.
    ///
    /// # Errors
    ///
    /// As a request: a sign-in that has ended, a plan that may not be used
    /// here, or the network.
    pub async fn list_models(&self) -> Result<Vec<PlanModel>, LLMError> {
        #[derive(Deserialize)]
        struct Listed {
            #[serde(default)]
            visibility: String,
            #[serde(flatten)]
            model: PlanModel,
        }
        #[derive(Deserialize)]
        struct Catalog {
            models: Vec<Listed>,
        }

        let url = format!("{}/models", self.base_url);
        let response = self.send(|| self.client.get(&url)).await?;
        let catalog: Catalog = response
            .json()
            .await
            .map_err(|e| LLMError::parse_error(format!("the model list was not readable: {e}")))?;
        Ok(catalog
            .models
            .into_iter()
            .filter(|listed| listed.visibility == "list")
            .map(|listed| listed.model)
            .collect())
    }

    /// Sends a request with the current token, and once more with a
    /// replacement when the API refuses the token.
    async fn send(
        &self,
        build: impl Fn() -> reqwest::RequestBuilder,
    ) -> Result<reqwest::Response, LLMError> {
        let mut token = self.tokens.current().await?;
        let mut renewed = false;
        loop {
            let response = build()
                .bearer_auth(token.expose())
                .send()
                .await
                .map_err(|e| {
                    if e.is_connect() {
                        LLMError::connection_failed(format!("request failed: {e}"))
                    } else {
                        LLMError::network(format!("request failed: {e}"))
                    }
                })?;
            if response.status().is_success() {
                return Ok(response);
            }
            let failure = Failure::read(response, &token).await;
            if failure.status == 401 && !renewed {
                // The token may have been revoked or have expired on the
                // way. Whoever owns the sign-in decides whether it can be
                // renewed; a second refusal is final.
                token = self.tokens.replace(&token).await?;
                renewed = true;
                continue;
            }
            return Err(failure.into_error());
        }
    }

    /// The body of a request for a reply.
    fn body(&self, request: &ClientRequest<'_>) -> Result<Value, LLMError> {
        if let Some(setting) = request.sampling.and_then(refused_setting) {
            // A setting of ours and not the server's verdict: nothing is
            // sent, and the caller is told which setting to remove.
            return Err(LLMError::invalid_config(&setting, refusal(&setting)));
        }
        crate::validate_images(request.messages)?;

        let (instructions, input) = convert_messages(request.messages);
        let mut body = Map::new();
        body.insert("model".into(), json!(self.model));
        if let Some(instructions) = instructions {
            body.insert("instructions".into(), json!(instructions));
        }
        body.insert("input".into(), Value::Array(input));
        if let Some(tools) = request.tools.filter(|tools| !tools.is_empty()) {
            body.insert("tools".into(), json!([namespace_of(tools)]));
            if let Some(choice) = request.tool_choice {
                body.insert("tool_choice".into(), tool_choice(choice));
            }
        }
        if let Some(effort) = request.sampling.and_then(|s| s.reasoning_effort) {
            body.insert("reasoning".into(), json!({ "effort": effort }));
        }
        if let Some(format) = request.sampling.and_then(|s| s.response_format.as_ref()) {
            body.insert("text".into(), json!({ "format": text_format(format) }));
        }
        for (key, value) in self.extra_body.for_request(request.sampling).as_object() {
            body.insert(key.clone(), value.clone());
        }
        // Last, so that nothing above can change them: the route takes no
        // other values.
        body.insert("store".into(), json!(false));
        body.insert("stream".into(), json!(true));
        Ok(Value::Object(body))
    }
}

/// All function tools, as the one namespace this route wants them in.
fn namespace_of(tools: &[ToolDefinition]) -> Value {
    let functions: Vec<Value> = tools
        .iter()
        .map(|tool| {
            json!({
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            })
        })
        .collect();
    json!({
        "type": "namespace",
        "name": TOOL_NAMESPACE,
        "description": TOOL_NAMESPACE_DESCRIPTION,
        "tools": functions,
    })
}

fn tool_choice(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::Any => json!("required"),
        ToolChoice::Tool(name) => json!({ "type": "function", "name": name }),
        ToolChoice::None => json!("none"),
    }
}

/// A structured-output format in the shape the Responses API takes, which
/// names the schema beside its type and not in an object of its own.
fn text_format(format: &ResponseFormat) -> Value {
    match format {
        ResponseFormat::JsonSchema { json_schema } => json!({
            "type": "json_schema",
            "name": json_schema.name,
            "schema": json_schema.schema,
        }),
    }
}

/// A message's content as a string, or as parts when it has an image.
fn input_content(content: &Content) -> Value {
    if !content.has_images() {
        return json!(content.to_text());
    }
    Value::Array(
        content
            .parts()
            .iter()
            .filter_map(|part| match part {
                ContentPart::Text(text) if text.trim().is_empty() => None,
                ContentPart::Text(text) => Some(json!({ "type": "input_text", "text": text })),
                ContentPart::Image(image) => Some(input_image(image)),
            })
            .collect(),
    )
}

fn input_image(image: &Image) -> Value {
    let mut part = json!({ "type": "input_image", "image_url": image.to_url() });
    if let Some(detail) = image.detail.map(ImageDetail::as_str) {
        part["detail"] = json!(detail);
    }
    part
}

/// Sends the images a round's tools returned as one user message.
fn flush_tool_images(input: &mut Vec<Value>, images: &mut Vec<Value>) {
    if !images.is_empty() {
        input.push(json!({ "role": "user", "content": std::mem::take(images) }));
    }
}

/// What this client calls itself, and what marks reasoning as its own.
const PROVIDER_NAME: &str = crate::config::CHATGPT_ORIGIN;

/// Turns a history into the `instructions` and `input` of a request.
///
/// The system messages a history opens with become the instructions. One
/// that comes later is sent as a developer message where it stands, since
/// this route refuses a system item.
///
/// A tool's result is text here. An image a tool returned is sent in a
/// user message after the last result of its round, where the model sees
/// it before it answers.
fn convert_messages(messages: &[Message]) -> (Option<String>, Vec<Value>) {
    let history = crate::sanitize::sanitize_history(messages);
    let opening = history
        .iter()
        .take_while(|message| message.role == MessageRole::System)
        .count();
    let instructions: Vec<_> = history[..opening]
        .iter()
        .map(|message| message.text().into_owned())
        .filter(|text| !text.trim().is_empty())
        .collect();
    let instructions = (!instructions.is_empty()).then(|| instructions.join("\n\n"));

    let mut input = Vec::with_capacity(history.len());
    let mut tool_images = Vec::new();
    for message in &history[opening..] {
        if message.role != MessageRole::Tool {
            flush_tool_images(&mut input, &mut tool_images);
        }
        match message.role {
            MessageRole::System => {
                input.push(json!({ "role": "developer", "content": message.text() }));
            }
            MessageRole::User => {
                input.push(json!({ "role": "user", "content": input_content(&message.content) }));
            }
            MessageRole::Assistant => {
                // The reasoning this route returned with the reply goes
                // back first, where it stood in the output: before the
                // text and the calls it led to. Another provider's is not
                // sent here.
                if let Some(state) = message
                    .reasoning_state
                    .as_ref()
                    .filter(|state| state.provider == PROVIDER_NAME)
                {
                    input.extend(state.items.iter().cloned());
                }
                if !message.content.is_empty() {
                    input.push(json!({ "role": "assistant", "content": message.text() }));
                }
                for call in message.tool_calls.iter().flatten() {
                    input.push(json!({
                        "type": "function_call",
                        "call_id": call.id,
                        "namespace": TOOL_NAMESPACE,
                        "name": call.name,
                        "arguments": call.arguments.to_string(),
                    }));
                }
            }
            MessageRole::Tool => {
                let call_id = message.tool_call_id.as_deref().unwrap_or_default();
                let mut images = message.content.images().peekable();
                if images.peek().is_some() {
                    tool_images.push(json!({
                        "type": "input_text",
                        "text": format!("Image returned by tool call {call_id}:"),
                    }));
                    tool_images.extend(images.map(input_image));
                }
                let text = message.text();
                input.push(json!({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": if text.trim().is_empty() { IMAGE_ONLY_TOOL_RESULT } else { &*text },
                }));
            }
        }
    }
    flush_tool_images(&mut input, &mut tool_images);
    (instructions, input)
}

/// A response that was not a success, read once.
struct Failure {
    status: u16,
    /// `error.code`, when the body is the API's error object.
    code: Option<String>,
    /// `error.param`, which names the unsupported part of a request.
    param: Option<String>,
    /// The API's message, or the body as text when it has another shape.
    message: String,
    request_id: Option<String>,
    retry_after: Option<Duration>,
}

/// The parts of the API's error object this client reads.
#[derive(Debug, Default, Deserialize)]
struct ErrorObject {
    #[serde(default)]
    code: Option<Value>,
    #[serde(default)]
    param: Option<Value>,
    #[serde(default)]
    message: Option<String>,
}

impl Failure {
    async fn read(response: reqwest::Response, sent: &AccessToken) -> Self {
        let status = response.status().as_u16();
        let header = |name: &str| {
            response
                .headers()
                .get(name)
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned)
        };
        let request_id = header("x-request-id");
        let retry_after = header("retry-after")
            .and_then(|seconds| seconds.parse().ok())
            .map(Duration::from_secs);
        let body = response.text().await.unwrap_or_default();
        // A server that refuses a token may quote it back.
        let body = crate::openai::without_key(&body, Some(sent.expose()));
        let mut failure = Self::of_body(status, &body);
        failure.request_id = request_id;
        failure.retry_after = retry_after;
        failure
    }

    /// Reads a body that is the API's `{"error": {...}}`, the admission
    /// check's `{"detail": "..."}`, or anything else.
    fn of_body(status: u16, body: &str) -> Self {
        let parsed: Option<Value> = serde_json::from_str(body).ok();
        let error = parsed
            .as_ref()
            .and_then(|value| value.get("error"))
            .and_then(|error| ErrorObject::deserialize(error).ok());
        let detail = parsed
            .as_ref()
            .and_then(|value| value.get("detail"))
            .and_then(Value::as_str);
        let (code, param, message) = match error {
            Some(error) => (text_of(error.code), text_of(error.param), error.message),
            None => (None, None, detail.map(str::to_owned)),
        };
        Self {
            status,
            code,
            param,
            message: message
                .filter(|message| !message.trim().is_empty())
                .unwrap_or_else(|| {
                    if body.trim().is_empty() {
                        format!("HTTP {status} with no explanation")
                    } else {
                        body.to_owned()
                    }
                }),
            request_id: None,
            retry_after: None,
        }
    }

    /// The message with what a person needs to report the failure.
    fn described(&self) -> String {
        let mut text = self.message.clone();
        if let Some(param) = &self.param {
            text.push_str(&format!(" (parameter: {param})"));
        }
        if let Some(request_id) = &self.request_id {
            text.push_str(&format!(" (request ID: {request_id})"));
        }
        text
    }

    fn into_error(self) -> LLMError {
        let described = self.described();
        match (self.code.as_deref(), self.status) {
            (Some("subscription_sharing_usage_limit_exceeded"), _) => {
                LLMError::plan_limit_reached(described)
            }
            (Some("subscription_sharing_user_not_eligible"), _) => {
                LLMError::plan_not_eligible(described)
            }
            (Some("subscription_sharing_unsupported_capability"), _) => {
                LLMError::invalid_request(described)
            }
            (Some("subscription_sharing_invalid_user"), _) | (_, 401) => {
                LLMError::sign_in_required(format!(
                    "OpenAI did not accept the sign-in: {described}"
                ))
            }
            // An account with nothing left to spend. Waiting does not help,
            // so it is not retried.
            (Some("insufficient_quota"), _) => LLMError::quota_exhausted(described),
            // Any other 429 is a rate limit, whatever code it carries: the
            // plan limit is matched above. It is waited out and retried.
            (_, 429) => LLMError::rate_limited(self.retry_after.unwrap_or(Duration::from_secs(60))),
            (None, 400) => LLMError::invalid_request(described),
            // Everything else keeps its status and code. A 503, such as
            // `subscription_sharing_usage_unavailable`, is retried with
            // backoff by whoever dispatches; a 403 is not.
            (code, status) => LLMError::api_error(status, described, code.map(str::to_owned)),
        }
    }
}

/// An error field that is a string, or a number written as one.
fn text_of(value: Option<Value>) -> Option<String> {
    match value? {
        Value::String(text) => Some(text),
        Value::Null => None,
        other => Some(other.to_string()),
    }
}

/// Usage as the Responses API reports it.
#[derive(Debug, Default, Deserialize)]
struct ResponsesUsage {
    #[serde(default)]
    input_tokens: u64,
    #[serde(default)]
    output_tokens: u64,
    #[serde(default)]
    input_tokens_details: Option<InputDetails>,
    #[serde(default)]
    output_tokens_details: Option<OutputDetails>,
}

#[derive(Debug, Default, Deserialize)]
struct InputDetails {
    #[serde(default)]
    cached_tokens: u64,
}

#[derive(Debug, Default, Deserialize)]
struct OutputDetails {
    #[serde(default)]
    reasoning_tokens: u64,
}

impl ResponsesUsage {
    /// `input_tokens` counts cached tokens here, so they are taken out to
    /// mean what [`Usage::input_tokens`] means for every provider.
    fn to_usage(&self) -> Usage {
        let cache_read = self
            .input_tokens_details
            .as_ref()
            .map_or(0, |details| details.cached_tokens);
        Usage {
            input_tokens: self.input_tokens.saturating_sub(cache_read),
            output_tokens: self.output_tokens,
            reasoning_tokens: self
                .output_tokens_details
                .as_ref()
                .map_or(0, |details| details.reasoning_tokens),
            cache_read_tokens: cache_read,
            cache_creation_tokens: 0,
        }
    }
}

fn usage_of(response: &Value) -> Usage {
    response
        .get("usage")
        .and_then(|usage| ResponsesUsage::deserialize(usage).ok())
        .unwrap_or_default()
        .to_usage()
}

/// One reply as it streams in: what has been seen, and whether it is over.
#[derive(Debug, Default)]
struct Reply {
    started: bool,
    called_a_tool: bool,
    /// The reasoning items of the reply, kept to be handed back.
    reasoning: Vec<Value>,
    /// A terminal event arrived. Nothing after it is read.
    over: bool,
}

type Event = Result<LLMStreamEvent, LLMError>;

impl Reply {
    /// What one line of the stream means. Lines that are not `data:` say
    /// nothing this client needs: the event's name is also in its data.
    fn read_line(&mut self, line: &str) -> Vec<Event> {
        let Some(data) = line.strip_prefix("data:").map(str::trim) else {
            return Vec::new();
        };
        if self.over || data.is_empty() || data == "[DONE]" {
            return Vec::new();
        }
        match serde_json::from_str::<Value>(data) {
            Ok(event) => self.read(&event),
            Err(e) => vec![Err(LLMError::parse_error(format!(
                "failed to parse a stream event: {e}"
            )))],
        }
    }

    fn read(&mut self, event: &Value) -> Vec<Event> {
        let kind = event
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let response = event.get("response").unwrap_or(&Value::Null);
        let delta = || {
            event
                .get("delta")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
                .map(str::to_owned)
        };
        match kind {
            "response.created" | "response.in_progress" if !self.started => {
                self.started = true;
                let id = response
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                vec![Ok(LLMStreamEvent::Start { id: id.to_owned() })]
            }
            // A refusal is the model's answer, in its own channel. Shown as
            // the answer, so that a refused request is not an empty reply.
            "response.output_text.delta" | "response.refusal.delta" => delta()
                .map(|text| Ok(LLMStreamEvent::Token { text }))
                .into_iter()
                .collect(),
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => delta()
                .map(|text| Ok(LLMStreamEvent::Reasoning { text }))
                .into_iter()
                .collect(),
            "response.output_item.done" => {
                self.read_item(event.get("item").unwrap_or(&Value::Null))
            }
            "response.completed" => {
                self.over = true;
                let stop_reason = if self.called_a_tool {
                    StopReason::ToolUse
                } else {
                    StopReason::EndTurn
                };
                let mut events = Vec::with_capacity(2);
                // Only with calls is there a next request of the turn to
                // hand the reasoning back on.
                let items = std::mem::take(&mut self.reasoning);
                if self.called_a_tool && !items.is_empty() {
                    events.push(Ok(LLMStreamEvent::ReasoningState {
                        state: ReasoningState::new(PROVIDER_NAME, items),
                    }));
                }
                events.push(Ok(LLMStreamEvent::End {
                    stop_reason,
                    usage: usage_of(response),
                }));
                events
            }
            "response.incomplete" => {
                self.over = true;
                let reason = response
                    .pointer("/incomplete_details/reason")
                    .and_then(Value::as_str)
                    .unwrap_or("no reason given");
                if reason == "max_output_tokens" {
                    vec![Ok(LLMStreamEvent::End {
                        stop_reason: StopReason::MaxTokens,
                        usage: usage_of(response),
                    })]
                } else {
                    vec![Err(LLMError::stream_error(format!(
                        "the reply was left incomplete: {reason}"
                    )))]
                }
            }
            "response.failed" => {
                self.over = true;
                vec![Err(in_band_failure(response.get("error")))]
            }
            "error" => {
                self.over = true;
                vec![Err(in_band_failure(Some(event)))]
            }
            _ => Vec::new(),
        }
    }

    /// A finished output item. Only a function call matters here: text
    /// already arrived as deltas.
    fn read_item(&mut self, item: &Value) -> Vec<Event> {
        let kind = item.get("type").and_then(Value::as_str);
        if kind == Some("reasoning") {
            // With `store` false the item carries its reasoning in a form
            // only the API reads, and takes it back as it is. One without
            // that has nothing to hand back, and its id means nothing to a
            // route that stores no response.
            if item
                .get("encrypted_content")
                .and_then(Value::as_str)
                .is_some_and(|content| !content.is_empty())
            {
                self.reasoning.push(item.clone());
            }
            return Vec::new();
        }
        if kind != Some("function_call") {
            return Vec::new();
        }
        let field = |name: &str| item.get(name).and_then(Value::as_str).unwrap_or_default();
        let name = field("name");
        let raw = field("arguments");
        let arguments = if raw.trim().is_empty() {
            Ok(Value::Object(Map::new()))
        } else {
            serde_json::from_str(raw).map_err(|e| {
                LLMError::parse_error(format!(
                    "tool call `{name}` supplied unparseable arguments: {e}"
                ))
            })
        };
        vec![arguments.map(|arguments| {
            self.called_a_tool = true;
            LLMStreamEvent::ToolCall {
                tool_call: ToolCall {
                    id: field("call_id").to_owned(),
                    name: name.to_owned(),
                    arguments,
                },
            }
        })]
    }

    /// What to say when the stream ended. A reply counts only once
    /// `response.completed` has arrived.
    fn at_end(&mut self) -> Option<Event> {
        if self.over {
            return None;
        }
        self.over = true;
        Some(Err(LLMError::stream_error(
            "the stream ended before the reply was complete",
        )))
    }
}

/// A failure reported inside a stream that had already opened with a
/// success status: a usage limit can arrive this way.
fn in_band_failure(error: Option<&Value>) -> LLMError {
    let error = error
        .and_then(|error| ErrorObject::deserialize(error).ok())
        .unwrap_or_default();
    let code = text_of(error.code);
    let failure = Failure {
        // Only the code decides the kind of an in-band failure. Without
        // one it is a stream that failed, which a caller may run again.
        status: 0,
        param: text_of(error.param),
        message: error
            .message
            .unwrap_or_else(|| "the response failed without saying why".to_owned()),
        request_id: None,
        retry_after: None,
        code,
    };
    match failure.code.as_deref() {
        Some(code)
            if code.starts_with("subscription_sharing_") || code.starts_with("chatpass_") =>
        {
            let status = match code {
                "subscription_sharing_usage_unavailable"
                | "subscription_sharing_user_unavailable" => 503,
                _ => 403,
            };
            Failure { status, ..failure }.into_error()
        }
        Some(code) => LLMError::stream_error(format!(
            "the response failed: {} (code: {code})",
            failure.described()
        )),
        None => LLMError::stream_error(format!("the response failed: {}", failure.described())),
    }
}

#[async_trait]
impl LLMClient for ResponsesClient {
    /// Waits for the whole reply. The route only streams, so this reads the
    /// stream to its end.
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        let mut events = self.send_streaming_request(request).await?;
        let mut reply = LLMClientResponse::new(String::new(), StopReason::EndTurn);
        let mut reasoning = String::new();
        while let Some(event) = events.next().await {
            match event? {
                LLMStreamEvent::Token { text } => reply.content.push_str(&text),
                LLMStreamEvent::Reasoning { text } => reasoning.push_str(&text),
                LLMStreamEvent::ToolCall { tool_call } => reply.tool_calls.push(tool_call),
                LLMStreamEvent::ReasoningState { state } => reply.reasoning_state = Some(state),
                LLMStreamEvent::End { stop_reason, usage } => {
                    reply.stop_reason = stop_reason;
                    reply.usage = usage;
                }
                LLMStreamEvent::Error {
                    error_type,
                    message,
                } => {
                    return Err(LLMError::stream_error(format!("{error_type}: {message}")));
                }
                LLMStreamEvent::Start { .. } => {}
            }
        }
        reply.reasoning = (!reasoning.is_empty()).then_some(reasoning);
        Ok(reply)
    }

    async fn send_streaming_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMEventStream, LLMError> {
        let body = self.body(&request)?;
        let url = format!("{}/responses", self.base_url);
        let response = self.send(|| self.client.post(&url).json(&body)).await?;

        // A network chunk can end anywhere, so lines are put back together
        // before they are read.
        let lines = crate::sse::lines(response.bytes_stream());
        let events = futures::stream::unfold(
            (lines, Reply::default(), VecDeque::<Event>::new()),
            |(mut lines, mut reply, mut pending)| async move {
                loop {
                    if let Some(event) = pending.pop_front() {
                        return Some((event, (lines, reply, pending)));
                    }
                    if reply.over {
                        return None;
                    }
                    match lines.next().await {
                        Some(Ok(batch)) => {
                            for line in &batch {
                                pending.extend(reply.read_line(line));
                            }
                        }
                        Some(Err(error)) => pending.push_back(Err(error)),
                        None => pending.extend(reply.at_end()),
                    }
                }
            },
        );
        Ok(Box::pin(events))
    }

    /// The model's size, where the model is one this crate knows. The
    /// account's model list does not state it.
    async fn model_limits(&self) -> Option<ModelLimits> {
        limits::catalog_limits(&limits::host_of(&self.base_url)?, &self.model)
    }

    fn provider_name(&self) -> &'static str {
        PROVIDER_NAME
    }
}
