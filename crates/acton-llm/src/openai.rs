//! OpenAI-compatible API client.
//!
//! HTTP client for communicating with OpenAI-compatible APIs including
//! OpenAI, Ollama, vLLM, LocalAI, and other compatible endpoints.

use crate::client::{
    ClientRequest, LLMClient, LLMClientResponse, LLMEventStream, LLMStreamEvent, WindowSettlement,
};
use crate::config::{ProviderConfig, ReasoningEffort, ReasoningField};
use crate::content::{Content, ContentPart, Image, ImageDetail};
use crate::error::{BrokenCall, LLMError};
use crate::limits::{self, ModelLimits};
use crate::messages::{
    Message, MessageRole, ReasoningState, StopReason, ToolCall, ToolChoice, ToolDefinition, Usage,
};
use crate::models::{chats, not_listed, read_models, ListedModel, LIST_TIMEOUT};
use crate::responses::AccessToken;
use crate::ExtraBody;
use async_trait::async_trait;
use futures::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Duration;

/// What the server says of the configured model.
struct Described {
    limits: ModelLimits,
    /// What the model does when no effort is named.
    thinking: Option<crate::ThinkingDefault>,
}

/// Client for OpenAI-compatible APIs (OpenAI, Ollama, vLLM, LocalAI, etc.).
#[derive(Debug, Clone)]
pub struct OpenAIClient {
    /// HTTP client
    client: Client,
    /// Base URL for the API
    base_url: String,
    /// API key (optional for local providers like Ollama)
    api_key: Option<AccessToken>,
    /// Model name
    model: String,
    /// Maximum tokens to generate
    max_tokens: u32,
    openai_extensions: bool,
    extra_body: ExtraBody,
    /// How reasoning goes back to this provider, if it does.
    reasoning: Option<SentBack>,
}

/// How a model's reasoning goes back to the provider it came from.
#[derive(Debug, Clone)]
struct SentBack {
    field: ReasoningField,
    /// The name this provider's reasoning goes by.
    origin: String,
}

impl SentBack {
    /// What an assistant message carries in the provider's field.
    ///
    /// Reasoning is not saved with a chat, so in a reopened one the earlier
    /// messages have none, and neither has a message another model wrote.
    /// DeepSeek, which asks for `reasoning_content`, refuses a request in
    /// which one assistant message lacks the field and takes an empty text
    /// in its place. The other two fields are left out.
    fn on(&self, message: &Message) -> Option<serde_json::Value> {
        let state = message
            .reasoning_state
            .as_ref()
            .filter(|state| state.provider == self.origin);
        match self.field {
            ReasoningField::ReasoningContent => {
                Some(state.map_or("", |state| state.text.as_str()).into())
            }
            ReasoningField::Reasoning => state
                .filter(|state| !state.text.is_empty())
                .map(|state| state.text.as_str().into()),
            ReasoningField::ReasoningDetails => state
                .filter(|state| !state.items.is_empty())
                .map(|state| state.items.clone().into()),
        }
    }

    /// What a reply's reasoning is kept as, if it had any.
    fn keep(&self, received: ReceivedReasoning) -> Option<ReasoningState> {
        let items = match self.field {
            ReasoningField::ReasoningDetails => received.details,
            _ => Vec::new(),
        };
        let text = if received.text.is_empty() {
            readable(&items)
        } else {
            received.text
        };
        (!items.is_empty() || !text.is_empty()).then(|| {
            ReasoningState::new(self.origin.clone(), items)
                .with_text(text)
                .kept_for_the_chat()
        })
    }
}

/// A reply's reasoning as it comes in.
#[derive(Debug, Default)]
struct ReceivedReasoning {
    text: String,
    details: Vec<serde_json::Value>,
}

impl ReceivedReasoning {
    /// Adds the details of one chunk.
    ///
    /// A stream spells each one out in pieces: the text of an entry in many
    /// chunks, and its signature in a last one. Pieces that follow each
    /// other and belong to one entry are put together again, so that what
    /// goes back is one entry and not hundreds.
    fn add_details(&mut self, details: serde_json::Value) {
        let serde_json::Value::Array(details) = details else {
            return;
        };
        for detail in details {
            match self.details.last_mut() {
                Some(last) if continues(last, &detail) => append(last, detail),
                _ => self.details.push(detail),
            }
        }
    }
}

/// The fields of a reasoning entry that arrive in pieces.
const DETAIL_TEXTS: [&str; 2] = ["text", "summary"];

/// Whether `next` is another piece of the entry `last`.
fn continues(last: &serde_json::Value, next: &serde_json::Value) -> bool {
    let same = |key: &str| last.get(key) == next.get(key);
    let written = |entry: &serde_json::Value| {
        DETAIL_TEXTS
            .iter()
            .any(|key| entry.get(key).is_some_and(serde_json::Value::is_string))
    };
    // An encrypted entry has neither text, and is whole as it comes. One
    // that was signed is complete.
    let signed = last
        .get("signature")
        .is_some_and(serde_json::Value::is_string);
    same("type") && same("index") && written(last) && !signed
}

/// Puts another piece of an entry to what there is of it.
fn append(entry: &mut serde_json::Value, piece: serde_json::Value) {
    let (Some(entry), serde_json::Value::Object(piece)) = (entry.as_object_mut(), piece) else {
        return;
    };
    for (key, value) in piece {
        match (entry.get_mut(&key), value) {
            (Some(serde_json::Value::String(so_far)), serde_json::Value::String(more))
                if DETAIL_TEXTS.contains(&key.as_str()) =>
            {
                so_far.push_str(&more);
            }
            (Some(present), more) if present.is_null() => *present = more,
            (Some(_), _) => {}
            (None, more) => {
                entry.insert(key, more);
            }
        }
    }
}

/// The text in a reply's reasoning entries.
fn readable(details: &[serde_json::Value]) -> String {
    details
        .iter()
        .flat_map(|detail| {
            DETAIL_TEXTS
                .iter()
                .filter_map(|key| detail.get(key)?.as_str())
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Request body for OpenAI chat completions API.
#[derive(Debug, Clone, Serialize)]
struct ChatCompletionRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<super::config::ResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<super::config::ReasoningEffort>,
    model: String,
    messages: Vec<OpenAIMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<OpenAITool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<serde_json::Value>,
    stream: bool,
    /// Only ever set on streaming requests, where it asks the server to send
    /// a final usage chunk. Omitted entirely otherwise — non-streaming
    /// responses carry `usage` unconditionally, and some OpenAI-compatible
    /// servers reject the key on a non-streaming call.
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<StreamOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    frequency_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    presence_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop: Option<Vec<String>>,
    #[serde(flatten)]
    extra_body: ExtraBody,
}

/// Streaming-only options block.
///
/// `include_usage` asks the server to append a final chunk carrying `usage`
/// and an **empty** `choices` array. Servers that do not implement
/// `stream_options` ignore the key, which is why absent usage has to degrade
/// to [`Usage::default()`] rather than erroring.
#[derive(Debug, Clone, Serialize)]
struct StreamOptions {
    include_usage: bool,
}

/// Usage as it appears on the OpenAI wire.
#[derive(Debug, Clone, Default, Deserialize)]
struct OpenAIUsage {
    #[serde(default)]
    prompt_tokens: u64,
    #[serde(default)]
    completion_tokens: u64,
    #[serde(default)]
    prompt_tokens_details: Option<PromptTokensDetails>,
    completion_tokens_details: Option<CompletionTokensDetails>,
    // Some compatible servers report this directly on usage.
    reasoning_tokens: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
struct CompletionTokensDetails {
    reasoning_tokens: Option<u64>,
}

/// Breakdown of `prompt_tokens`. Only OpenAI proper reports this; compatible
/// servers usually omit it.
#[derive(Debug, Clone, Default, Deserialize)]
struct PromptTokensDetails {
    #[serde(default)]
    cached_tokens: u64,
}

impl OpenAIUsage {
    /// Converts to the canonical [`Usage`].
    ///
    /// OpenAI's `prompt_tokens` is *inclusive* of cached tokens, whereas
    /// Anthropic's `input_tokens` excludes them. The cached count is
    /// subtracted here so `Usage::input_tokens` means the same thing for both
    /// providers — which is what lets the pricing table apply one input rate
    /// and one cache-read rate without knowing the vendor.
    fn to_usage(&self) -> Usage {
        let cache_read = self
            .prompt_tokens_details
            .as_ref()
            .map_or(0, |details| details.cached_tokens);

        Usage {
            input_tokens: self.prompt_tokens.saturating_sub(cache_read),
            output_tokens: self.completion_tokens,
            reasoning_tokens: self
                .completion_tokens_details
                .as_ref()
                .and_then(|details| details.reasoning_tokens)
                .or(self.reasoning_tokens)
                .unwrap_or_default(),
            cache_read_tokens: cache_read,
            // OpenAI-compatible servers do not report cache writes.
            cache_creation_tokens: 0,
        }
    }
}

/// An outgoing message.
#[derive(Debug, Clone, Serialize)]
struct OpenAIMessage {
    role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<OpenAIContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<OpenAIToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
    /// The model's reasoning in the field its provider wants it in, when it
    /// wants it back. See [`SentBack`].
    #[serde(flatten)]
    reasoning: BTreeMap<&'static str, serde_json::Value>,
}

/// Message content: a plain string, or parts when there is an image.
///
/// Text alone is always sent as a string. Many compatible servers accept
/// nothing else.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(untagged)]
enum OpenAIContent {
    Text(String),
    Parts(Vec<OpenAIPart>),
}

/// One part of a message that carries an image.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum OpenAIPart {
    Text { text: String },
    ImageUrl { image_url: OpenAIImageUrl },
}

/// An image as an address: its own, or a `data:` URI of its bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct OpenAIImageUrl {
    url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<&'static str>,
}

impl OpenAIContent {
    fn text(content: &Content) -> Self {
        Self::Text(content.to_text().into_owned())
    }

    fn of(content: &Content) -> Self {
        if content.has_images() {
            Self::Parts(content.parts().iter().filter_map(part).collect())
        } else {
            Self::text(content)
        }
    }
}

fn part(part: &ContentPart) -> Option<OpenAIPart> {
    match part {
        ContentPart::Text(text) if text.trim().is_empty() => None,
        ContentPart::Text(text) => Some(OpenAIPart::Text { text: text.clone() }),
        ContentPart::Image(image) => Some(image_part(image)),
    }
}

fn image_part(image: &Image) -> OpenAIPart {
    OpenAIPart::ImageUrl {
        image_url: OpenAIImageUrl {
            url: image.to_url().into_owned(),
            detail: image.detail.map(ImageDetail::as_str),
        },
    }
}

/// What a tool message says when its result was an image and nothing else.
const IMAGE_ONLY_TOOL_RESULT: &str = "The tool returned an image. It follows in the next message.";

/// A tool definition in OpenAI format.
#[derive(Debug, Clone, Serialize)]
struct OpenAITool {
    #[serde(rename = "type")]
    tool_type: String,
    function: OpenAIFunction,
}

/// A function definition in OpenAI format.
#[derive(Debug, Clone, Serialize)]
struct OpenAIFunction {
    name: String,
    description: String,
    parameters: serde_json::Value,
}

/// A tool call in OpenAI format.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct OpenAIToolCall {
    id: String,
    #[serde(rename = "type")]
    call_type: String,
    function: OpenAIFunctionCall,
}

/// A function call in OpenAI format.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct OpenAIFunctionCall {
    name: String,
    arguments: String,
}

/// Non-streaming response from OpenAI API.
#[derive(Debug, Clone, Deserialize)]
struct ChatCompletionResponse {
    #[serde(rename = "id")]
    _id: String,
    choices: Vec<ChatCompletionChoice>,
    #[serde(default)]
    usage: Option<OpenAIUsage>,
}

/// A choice in the response.
#[derive(Debug, Clone, Deserialize)]
struct ChatCompletionChoice {
    #[serde(rename = "index")]
    _index: usize,
    message: AssistantOutput<OpenAIToolCall>,
    finish_reason: Option<String>,
}

/// Streaming chunk from OpenAI API.
#[derive(Debug, Clone, Deserialize)]
struct ChatCompletionChunk {
    /// Compatible providers do not all send an id on every chunk.
    #[serde(default)]
    id: String,
    /// Usually empty on the final usage chunk. Some providers repeat
    /// the finished choice there.
    #[serde(default)]
    choices: Vec<ChatCompletionChunkChoice>,
    #[serde(default)]
    usage: Option<OpenAIUsage>,
}

/// A choice in a streaming chunk.
#[derive(Debug, Clone, Deserialize)]
struct ChatCompletionChunkChoice {
    #[serde(rename = "index")]
    _index: usize,
    delta: AssistantOutput<OpenAIToolCallDelta>,
    finish_reason: Option<String>,
}

/// Shared fields of a complete reply and a stream delta. The tool call
/// format differs because streaming may split arguments across chunks.
#[derive(Debug, Clone, Deserialize)]
struct AssistantOutput<Call> {
    content: Option<String>,
    tool_calls: Option<Vec<Call>>,
    #[serde(default)]
    reasoning_content: serde_json::Value,
    #[serde(default)]
    reasoning: serde_json::Value,
    #[serde(default)]
    reasoning_details: serde_json::Value,
}

impl<Call> AssistantOutput<Call> {
    // Gateways can send both names, or a structured object in place of
    // plain text. Take at most one string and preserve fragment whitespace.
    fn take_reasoning(&mut self) -> Option<String> {
        [self.reasoning_content.take(), self.reasoning.take()]
            .into_iter()
            .find_map(|value| match value {
                serde_json::Value::String(text) if !text.is_empty() => Some(text),
                _ => None,
            })
    }
}

/// Tool call delta in streaming.
#[derive(Debug, Clone, Deserialize)]
struct OpenAIToolCallDelta {
    index: usize,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: Option<OpenAIFunctionCallDelta>,
}

/// Function call delta in streaming.
#[derive(Debug, Clone, Deserialize)]
struct OpenAIFunctionCallDelta {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

/// Error response from OpenAI API.
#[derive(Debug, Clone, Deserialize)]
struct OpenAIErrorResponse {
    error: OpenAIErrorDetail,
}

/// Error detail from the API.
#[derive(Debug, Clone, Deserialize)]
struct OpenAIErrorDetail {
    #[serde(rename = "type")]
    error_type: Option<String>,
    /// A narrower name for the failure. OpenAI sends a string such as
    /// `invalid_api_key`; llama.cpp sends the HTTP status as a number.
    #[serde(default)]
    code: Option<serde_json::Value>,
    message: String,
}

/// An error body with the key that was sent taken out of it.
///
/// A server that refuses a key may quote it back, and the error it becomes
/// is logged and shown. Servers that mask the key themselves are left as
/// they are: only the key exactly as it was sent is recognised.
pub(crate) fn without_key<'a>(body: &'a str, key: Option<&str>) -> std::borrow::Cow<'a, str> {
    match key {
        Some(key) if !key.is_empty() && body.contains(key) => {
            std::borrow::Cow::Owned(body.replace(key, "[redacted]"))
        }
        _ => std::borrow::Cow::Borrowed(body),
    }
}

/// Turns a failed response's status and body into the error to report.
///
/// A key the server refuses is reported as a credentials problem whatever
/// the body calls it: OpenAI answers a wrong key with HTTP 401 and
/// `"type": "invalid_request_error"`, naming the real cause only in
/// `"code": "invalid_api_key"`.
fn classify_error(status: reqwest::StatusCode, body: &str) -> LLMError {
    let status_code = status.as_u16();
    let unauthorized = status == reqwest::StatusCode::UNAUTHORIZED;

    let Ok(api_error) = serde_json::from_str::<OpenAIErrorResponse>(body) else {
        let message = if body.trim().is_empty() {
            status.canonical_reason().unwrap_or("Unknown error")
        } else {
            body
        };
        return if unauthorized {
            LLMError::authentication_failed(message)
        } else {
            LLMError::api_error(status_code, message, None)
        };
    };

    let detail = api_error.error;
    let error_type = detail.error_type.as_deref().unwrap_or("unknown");
    let code = detail.code.as_ref().and_then(serde_json::Value::as_str);
    let key_refused = unauthorized
        || matches!(error_type, "authentication_error" | "invalid_api_key")
        || code == Some("invalid_api_key");

    if key_refused {
        LLMError::authentication_failed(&detail.message)
    } else if let Some(code) = code.filter(|code| NAMED_REFUSALS.contains(code)) {
        LLMError::api_error(status_code, detail.message, Some(code.to_owned()))
    } else if error_type == "invalid_request_error" {
        LLMError::invalid_request(&detail.message)
    } else {
        LLMError::api_error(status_code, detail.message, detail.error_type)
    }
}

/// The codes whose name tells more than the `invalid_request_error` that
/// OpenAI sends with them. The error keeps them as its type.
pub(crate) const NAMED_REFUSALS: [&str; 2] = ["model_not_found", "context_length_exceeded"];

/// Whether an error's `type` or `code` says that the account can pay for no
/// more: its credit is used up, or a limit on what it may spend is reached.
/// <https://developers.openai.com/api/docs/guides/error-codes>
pub(crate) fn is_out_of_quota(named: Option<&str>) -> bool {
    matches!(
        named,
        Some(
            "insufficient_quota"
                | "credit_balance_exhausted"
                | "organization_spend_limit_exceeded"
                | "project_spend_limit_exceeded"
                | "api_key_spend_limit_exceeded"
                | "organization_usage_limit_exceeded"
        )
    )
}

/// What a 429 means. Most ask the caller to slow down and are waited out.
/// One that says the account is out of quota is not: no wait refills an
/// account, so retrying only keeps the person waiting for the same refusal.
fn too_many_requests(body: &str, retry_after: Duration) -> LLMError {
    let Ok(said) = serde_json::from_str::<OpenAIErrorResponse>(body) else {
        return LLMError::rate_limited(retry_after);
    };
    let detail = said.error;
    let code = detail.code.as_ref().and_then(serde_json::Value::as_str);
    if is_out_of_quota(detail.error_type.as_deref()) || is_out_of_quota(code) {
        LLMError::quota_exhausted(detail.message)
    } else {
        LLMError::rate_limited(retry_after)
    }
}

/// Sends the images a round's tools returned as one user message.
fn flush_tool_images(messages: &mut Vec<OpenAIMessage>, images: &mut Vec<OpenAIPart>) {
    if images.is_empty() {
        return;
    }
    messages.push(OpenAIMessage {
        role: "user".to_string(),
        content: Some(OpenAIContent::Parts(std::mem::take(images))),
        tool_calls: None,
        tool_call_id: None,
        reasoning: BTreeMap::new(),
    });
}

/// Accumulator for building tool calls from streaming deltas.
#[derive(Debug, Clone, Default)]
struct ToolCallAccumulator {
    id: Option<String>,
    name: Option<String>,
    arguments: String,
}

/// Parses the arguments of a tool call, which this API carries as a JSON
/// string rather than as JSON.
///
/// An absent or blank argument string means "no arguments" and yields an empty
/// object. Anything else that fails to parse is an error: a truncated or
/// malformed fragment must never be silently rounded down to `{}`, because the
/// tool would then run against inputs the model never supplied.
///
/// In a reply that its token limit `cut` off, a blank string is one more
/// fragment: the arguments had not begun.
fn parse_tool_arguments(
    tool_name: &str,
    raw: &str,
    cut: bool,
) -> Result<serde_json::Value, BrokenCall> {
    if raw.trim().is_empty() && !cut {
        return Ok(serde_json::Value::Object(serde_json::Map::new()));
    }

    serde_json::from_str(raw).map_err(|e| BrokenCall::new(tool_name, raw, e))
}

/// No server answered a probe: the connection failed or timed out.
#[derive(Debug)]
struct Unreachable;

impl OpenAIClient {
    /// Creates a new OpenAI-compatible client.
    ///
    /// # Arguments
    ///
    /// * `base_url` - Base URL for the API (e.g., "http://localhost:11434/v1")
    /// * `config` - Provider configuration with model, max_tokens, timeout
    ///
    /// # Returns
    ///
    /// A new `OpenAIClient` instance.
    ///
    /// # Errors
    ///
    /// Returns `LLMError::network` if the HTTP client cannot be created.
    pub fn new(base_url: String, config: &ProviderConfig) -> Result<Self, LLMError> {
        Self::with_extensions(base_url, config, config.openai_extensions)
    }

    fn with_extensions(
        base_url: String,
        config: &ProviderConfig,
        openai_extensions: bool,
    ) -> Result<Self, LLMError> {
        #[cfg(feature = "fips")]
        crate::ensure_fips()?;
        let client = Client::builder()
            .timeout(config.timeout)
            .build()
            .map_err(|e| LLMError::network(format!("failed to create HTTP client: {}", e)))?;

        let api_key = if config.api_key.is_empty() {
            None
        } else {
            Some(AccessToken::new(&config.api_key))
        };

        Ok(Self {
            client,
            base_url,
            api_key,
            model: config.model.clone(),
            max_tokens: config.max_tokens,
            openai_extensions,
            extra_body: config.extra_body.clone(),
            reasoning: config
                .reasoning_field
                .zip(config.reasoning_origin())
                .map(|(field, origin)| SentBack { field, origin }),
        })
    }

    /// Creates a client configured for Ollama.
    ///
    /// # Arguments
    ///
    /// * `config` - Provider configuration
    ///
    /// # Errors
    ///
    /// Returns an error if the HTTP client cannot be created.
    pub fn for_ollama(config: &ProviderConfig) -> Result<Self, LLMError> {
        Self::with_extensions("http://localhost:11434/v1".to_string(), config, true)
    }

    /// Creates a client configured for OpenAI.
    ///
    /// # Arguments
    ///
    /// * `config` - Provider configuration with API key
    ///
    /// # Errors
    ///
    /// Returns an error if the HTTP client cannot be created.
    pub fn for_openai(config: &ProviderConfig) -> Result<Self, LLMError> {
        Self::with_extensions("https://api.openai.com/v1".to_string(), config, false)
    }

    /// Fetches a JSON document the server offers about itself.
    ///
    /// `None` for anything but a successful JSON reply: an endpoint that is
    /// missing is how one kind of server is told from another.
    async fn fetch_json(
        &self,
        request: reqwest::RequestBuilder,
        timeout: Duration,
    ) -> Option<serde_json::Value> {
        self.reach(request, timeout).await.ok().flatten()
    }

    /// Sends a probe. `Err` when no server answered at all, `Ok(None)` when
    /// one answered with anything but JSON under a success status.
    async fn reach(
        &self,
        request: reqwest::RequestBuilder,
        timeout: Duration,
    ) -> Result<Option<serde_json::Value>, Unreachable> {
        let request = match &self.api_key {
            Some(api_key) => {
                request.header("Authorization", format!("Bearer {}", api_key.expose()))
            }
            None => request,
        };
        let response = request
            .timeout(timeout)
            .send()
            .await
            .map_err(|_| Unreachable)?;
        if !response.status().is_success() {
            return Ok(None);
        }
        Ok(response.json().await.ok())
    }

    /// Asks the server for every model it serves.
    async fn fetch_models(&self) -> Result<Vec<ListedModel>, LLMError> {
        let mut request = self.client.get(format!("{}/models", self.base_url));
        if let Some(api_key) = &self.api_key {
            request = request.bearer_auth(api_key.expose());
        }
        let response = request
            .timeout(LIST_TIMEOUT)
            .send()
            .await
            .map_err(not_listed)?;
        if !response.status().is_success() {
            return Err(self.parse_error_response(response).await);
        }
        let mut models = read_models(response, "data", "id").await?;
        models.retain(|model| chats(&self.base_url, &model.name));
        Ok(models)
    }

    /// Asks the server what the configured model can take.
    ///
    /// The model list comes first, since gateways and vLLM state the size
    /// there. A server that does not is asked in its own dialect: llama.cpp
    /// at `/props`, Ollama at `/api/ps` and LM Studio at `/api/v1/models`,
    /// all beside the `/v1` this client sends requests to. Each of those
    /// answers with the window the model is loaded with.
    async fn fetch_model(&self) -> Option<Described> {
        // OpenAI's own model list states no sizes and it runs none of the
        // local servers, so there is nothing there to ask.
        if limits::host_of(&self.base_url).is_some_and(|host| limits::is_openai_host(&host)) {
            return None;
        }
        let probe = limits::PROBE_TIMEOUT;
        // A server that is not there is not asked three more times.
        let list = self
            .reach(self.client.get(format!("{}/models", self.base_url)), probe)
            .await
            .ok()?;
        let thinking = list
            .as_ref()
            .and_then(|body| crate::thinking_from_model_list(body, &self.model));
        if let Some(limits) = list
            .as_ref()
            .and_then(|body| limits::limits_from_model_list(body, &self.model))
        {
            return Some(Described { limits, thinking });
        }
        let sized = |limits| Described {
            limits,
            thinking: thinking.clone(),
        };

        let root = limits::server_root(&self.base_url);
        let (props, running, lm_studio) = futures::join!(
            self.fetch_json(
                // Named for a router serving several models; one serving a
                // single model ignores it.
                self.client
                    .get(format!("{root}/props"))
                    .query(&[("model", &self.model)]),
                probe,
            ),
            self.fetch_json(self.client.get(format!("{root}/api/ps")), probe),
            self.fetch_json(self.client.get(format!("{root}/api/v1/models")), probe),
        );

        if let Some(found) = props.as_ref().and_then(limits::limits_from_llamacpp_props) {
            return Some(sized(found));
        }
        if let Some(found) = lm_studio
            .as_ref()
            .and_then(|body| limits::limits_from_lmstudio_models(body, &self.model))
        {
            let thinking = lm_studio
                .as_ref()
                .and_then(|body| crate::thinking_from_lmstudio_models(body, &self.model));
            return Some(Described {
                limits: found,
                thinking,
            });
        }
        // Only Ollama answers `/api/ps` with a list of running models.
        let running = running.filter(|body| body["models"].is_array())?;
        match limits::limits_from_ollama_ps(&running, &self.model) {
            Some(found) => Some(sized(found)),
            None => self.ollama_limits_once_loaded(root).await.map(sized),
        }
    }

    /// Compares the prompts llama.cpp renders for each effort.
    ///
    /// Its `/apply-template` lays out a request as the model would get it
    /// and runs nothing. Only a server whose `/props` are llama.cpp's is
    /// asked, with a message made up here.
    async fn rendered_thinking(&self) -> Option<crate::ThinkingDefault> {
        if limits::host_of(&self.base_url).is_some_and(|host| limits::is_openai_host(&host)) {
            return None;
        }
        let root = limits::server_root(&self.base_url);
        let props = self
            .client
            .get(format!("{root}/props"))
            .query(&[("model", &self.model)]);
        let props = self.fetch_json(props, limits::PROBE_TIMEOUT).await?;
        if !(props["default_generation_settings"].is_object() && props["chat_template"].is_string())
        {
            return None;
        }
        let mut prompts = Vec::new();
        for effort in std::iter::once(None).chain(ReasoningEffort::ALL.map(Some)) {
            let mut body = serde_json::json!({
                "model": self.model,
                "messages": [{"role": "user", "content": "Hello."}],
            });
            if let Some(effort) = effort {
                body["reasoning_effort"] = serde_json::json!(effort);
            }
            let ask = self
                .client
                .post(format!("{root}/apply-template"))
                .json(&body);
            let answer = self
                .reach(ask, limits::PROBE_TIMEOUT)
                .await
                // One question without an answer leaves nothing to compare.
                .ok()?;
            let prompt = answer.and_then(|answer| answer["prompt"].as_str().map(str::to_string));
            prompts.push((effort, prompt));
        }
        crate::thinking_from_prompts(|asked| {
            prompts
                .iter()
                .find(|(effort, _)| *effort == asked)
                .and_then(|(_, prompt)| prompt.clone())
        })
    }

    /// Learns the window of an Ollama model that is not running yet.
    ///
    /// A `num_ctx` in the Modelfile settles it. Otherwise the window is the
    /// server's default, which depends on its settings and on how much
    /// memory it found, and is only reported for a running model. So the
    /// model is loaded, which the first request would do anyway, and the
    /// server is asked again.
    async fn ollama_limits_once_loaded(&self, root: &str) -> Option<ModelLimits> {
        let named = serde_json::json!({ "model": self.model });
        let shown = self
            .fetch_json(
                self.client.post(format!("{root}/api/show")).json(&named),
                limits::PROBE_TIMEOUT,
            )
            .await?;
        if let Some(pinned) = limits::limits_from_ollama_show(&shown) {
            return Some(pinned);
        }

        // A generate request with no prompt loads the model and returns.
        self.fetch_json(
            self.client
                .post(format!("{root}/api/generate"))
                .json(&named),
            limits::MODEL_LOAD_TIMEOUT,
        )
        .await?;
        let running = self
            .fetch_json(
                self.client.get(format!("{root}/api/ps")),
                limits::PROBE_TIMEOUT,
            )
            .await?;
        limits::limits_from_ollama_ps(&running, &self.model)
    }

    /// Returns the chat completions endpoint URL.
    fn chat_completions_endpoint(&self) -> String {
        format!("{}/chat/completions", self.base_url)
    }

    /// Converts internal messages to OpenAI API format.
    /// Converts internal messages to API format.
    ///
    /// The history is structurally repaired first (see
    /// [`crate::sanitize_history`]) so that no `tool` message arrives without the
    /// `tool_call_id` this format requires, and no `tool_calls` array is left
    /// without its answering messages.
    ///
    /// A tool message takes text only in this format. An image a tool
    /// returned is sent in a user message placed after the last result of
    /// that round, where the model sees it before it answers.
    fn convert_messages(&self, messages: &[Message]) -> Vec<OpenAIMessage> {
        let mut converted = Vec::with_capacity(messages.len());
        // Images from the tool results of the round being converted.
        let mut tool_images: Vec<OpenAIPart> = Vec::new();

        for msg in &crate::sanitize::sanitize_history(messages) {
            if msg.role != MessageRole::Tool {
                flush_tool_images(&mut converted, &mut tool_images);
            }
            converted.push(match msg.role {
                MessageRole::System => OpenAIMessage {
                    role: "system".to_string(),
                    content: Some(OpenAIContent::text(&msg.content)),
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning: BTreeMap::new(),
                },
                MessageRole::User => OpenAIMessage {
                    role: "user".to_string(),
                    content: Some(OpenAIContent::of(&msg.content)),
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning: BTreeMap::new(),
                },
                MessageRole::Assistant => {
                    let tool_calls = msg.tool_calls.as_ref().map(|tcs| {
                        tcs.iter()
                            .map(|tc| OpenAIToolCall {
                                id: tc.id.clone(),
                                call_type: "function".to_string(),
                                function: OpenAIFunctionCall {
                                    name: tc.name.clone(),
                                    arguments: tc.arguments.to_string(),
                                },
                            })
                            .collect()
                    });

                    OpenAIMessage {
                        role: "assistant".to_string(),
                        content: if msg.content.is_empty() {
                            None
                        } else {
                            Some(OpenAIContent::text(&msg.content))
                        },
                        tool_calls,
                        tool_call_id: None,
                        reasoning: self
                            .reasoning
                            .as_ref()
                            .and_then(|sent| Some((sent.field.name(), sent.on(msg)?)))
                            .into_iter()
                            .collect(),
                    }
                }
                MessageRole::Tool => {
                    let mut images = msg.content.images().peekable();
                    if images.peek().is_some() {
                        tool_images.push(OpenAIPart::Text {
                            text: format!(
                                "Image returned by tool call {}:",
                                msg.tool_call_id.as_deref().unwrap_or_default()
                            ),
                        });
                        tool_images.extend(images.map(image_part));
                    }
                    let text = msg.content.to_text();
                    OpenAIMessage {
                        role: "tool".to_string(),
                        content: Some(OpenAIContent::Text(if text.trim().is_empty() {
                            IMAGE_ONLY_TOOL_RESULT.to_string()
                        } else {
                            text.into_owned()
                        })),
                        tool_calls: None,
                        tool_call_id: msg.tool_call_id.clone(),
                        reasoning: BTreeMap::new(),
                    }
                }
            });
        }
        flush_tool_images(&mut converted, &mut tool_images);

        converted
    }

    /// Converts tool definitions to OpenAI API format.
    fn convert_tools(&self, tools: &[ToolDefinition]) -> Vec<OpenAITool> {
        tools
            .iter()
            .map(|t| OpenAITool {
                tool_type: "function".to_string(),
                function: OpenAIFunction {
                    name: t.name.clone(),
                    description: t.description.clone(),
                    parameters: t.input_schema.clone(),
                },
            })
            .collect()
    }

    /// Encodes a [`ToolChoice`] in the OpenAI chat-completions wire format.
    ///
    /// OpenAI accepts either a bare string (`"auto"`, `"required"`, `"none"`)
    /// or an object naming one function, so the return type is a raw
    /// [`serde_json::Value`] rather than a typed struct. Callers pass
    /// `None` through untouched so the key is omitted entirely.
    fn convert_tool_choice(choice: &ToolChoice) -> serde_json::Value {
        match choice {
            ToolChoice::Auto => serde_json::json!("auto"),
            ToolChoice::Any => serde_json::json!("required"),
            ToolChoice::Tool(name) => serde_json::json!({
                "type": "function",
                "function": { "name": name },
            }),
            ToolChoice::None => serde_json::json!("none"),
        }
    }

    /// Parses OpenAI stop reason to internal format.
    #[must_use]
    pub fn parse_stop_reason(reason: Option<&str>) -> StopReason {
        match reason {
            Some("stop") => StopReason::EndTurn,
            Some("length") => StopReason::MaxTokens,
            Some("tool_calls") => StopReason::ToolUse,
            _ => StopReason::EndTurn,
        }
    }

    /// Both response modes use the same sampling and tool settings.
    fn chat_request(
        &self,
        request: ClientRequest<'_>,
        stream: bool,
    ) -> Result<ChatCompletionRequest, LLMError> {
        let max_tokens = request.reply_limit(self.max_tokens);
        let ClientRequest {
            messages,
            tools,
            sampling,
            tool_choice,
            ..
        } = request;
        crate::validate_images(messages)?;
        Ok(ChatCompletionRequest {
            response_format: sampling.and_then(|s| s.response_format.clone()),
            reasoning_effort: sampling.and_then(|s| s.reasoning_effort),
            model: self.model.clone(),
            max_tokens: Some(max_tokens),
            messages: self.convert_messages(messages),
            tools: tools.map(|t| self.convert_tools(t)),
            tool_choice: tool_choice.map(Self::convert_tool_choice),
            stream,
            stream_options: stream.then_some(StreamOptions {
                include_usage: true,
            }),
            temperature: sampling.and_then(|s| s.temperature),
            top_p: sampling.and_then(|s| s.top_p),
            top_k: sampling
                .and_then(|s| s.top_k)
                .filter(|_| self.openai_extensions),
            frequency_penalty: sampling.and_then(|s| s.frequency_penalty),
            presence_penalty: sampling.and_then(|s| s.presence_penalty),
            seed: sampling.and_then(|s| s.seed),
            stop: sampling.and_then(|s| s.stop_sequences.clone()),
            extra_body: self.extra_body.for_request(sampling),
        })
    }

    /// Builds the request with optional authorization header.
    fn build_request(
        &self,
        request_body: &ChatCompletionRequest,
    ) -> Result<reqwest::RequestBuilder, LLMError> {
        let mut request = self
            .client
            .post(self.chat_completions_endpoint())
            .header("content-type", "application/json")
            .json(request_body);

        if let Some(ref api_key) = self.api_key {
            request = request.header("Authorization", format!("Bearer {}", api_key.expose()));
        }

        Ok(request)
    }

    /// Parses an error response from the API.
    async fn parse_error_response(&self, response: reqwest::Response) -> LLMError {
        let status = response.status();
        let status_code = status.as_u16();

        // Check for rate limit
        if status_code == 429 {
            let retry_after = response
                .headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(60);

            let body = response.text().await.unwrap_or_default();
            let body = without_key(&body, self.api_key.as_ref().map(AccessToken::expose));
            return too_many_requests(&body, Duration::from_secs(retry_after));
        }

        let error_body = response.text().await.unwrap_or_default();
        classify_error(
            status,
            &without_key(&error_body, self.api_key.as_ref().map(AccessToken::expose)),
        )
    }

    /// Parses SSE events from a text chunk.
    fn parse_sse_line(line: &str) -> Option<Result<ChatCompletionChunk, LLMError>> {
        let data = line.strip_prefix("data: ")?;

        if data == "[DONE]" {
            return None;
        }

        // A mid-stream failure arrives as an in-band `{"error": ...}`
        // object, not an HTTP status — the headers were already 200 by the
        // time the provider hit trouble. Checked before the chunk parse
        // because the chunk's fields are all defaulted, so an error object
        // would otherwise deserialize as an empty chunk and vanish.
        if let Ok(api_error) = serde_json::from_str::<OpenAIErrorResponse>(data) {
            return Some(Err(LLMError::stream_error(format!(
                "provider reported an error mid-stream: {}",
                api_error.error.message
            ))));
        }

        Some(
            serde_json::from_str::<ChatCompletionChunk>(data)
                .map_err(|e| LLMError::parse_error(format!("failed to parse SSE event: {}", e))),
        )
    }
}

#[async_trait]
impl LLMClient for OpenAIClient {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        let request_body = self.chat_request(request, false)?;
        let request = self.build_request(&request_body)?;

        let response = request.send().await.map_err(|e| {
            if e.is_connect() {
                LLMError::connection_failed(format!("request failed: {e}"))
            } else {
                LLMError::network(format!("request failed: {e}"))
            }
        })?;

        if !response.status().is_success() {
            return Err(self.parse_error_response(response).await);
        }

        let completion: ChatCompletionResponse = response
            .json()
            .await
            .map_err(|e| LLMError::parse_error(format!("failed to parse response: {}", e)))?;

        let mut choice =
            completion.choices.into_iter().next().ok_or_else(|| {
                LLMError::parse_error("response contained no choices".to_string())
            })?;

        let reasoning = choice.message.take_reasoning();
        let reasoning_state = self.reasoning.as_ref().and_then(|sent| {
            let mut received = ReceivedReasoning {
                text: reasoning.clone().unwrap_or_default(),
                ..ReceivedReasoning::default()
            };
            received.add_details(choice.message.reasoning_details.take());
            sent.keep(received)
        });
        let content = choice.message.content.unwrap_or_default();

        // A call whose arguments will not parse is an error, not something to
        // quietly leave out: dropping it strands the model mid-plan and the
        // turn ends as though it had simply chosen to answer.
        let usage = completion.usage.map(|u| u.to_usage()).unwrap_or_default();
        let cut = choice.finish_reason.as_deref() == Some("length");
        let tool_calls = choice
            .message
            .tool_calls
            .iter()
            .flatten()
            .map(|tc| {
                let (name, raw) = (&tc.function.name, &tc.function.arguments);
                Ok(ToolCall {
                    id: tc.id.clone(),
                    name: name.clone(),
                    arguments: parse_tool_arguments(name, raw, cut)
                        .map_err(|broken| broken.error(cut, usage))?,
                })
            })
            .collect::<Result<Vec<_>, LLMError>>()?;

        // If tool calls are present, force ToolUse stop reason even if the
        // provider (e.g. Ollama) sent "stop" instead of "tool_calls".
        let stop_reason = if !tool_calls.is_empty() {
            StopReason::ToolUse
        } else {
            Self::parse_stop_reason(choice.finish_reason.as_deref())
        };

        Ok(LLMClientResponse {
            content,
            reasoning,
            tool_calls,
            stop_reason,
            usage,
            reasoning_state,
        })
    }

    async fn send_streaming_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMEventStream, LLMError> {
        use std::collections::VecDeque;

        let request_body = self.chat_request(request, true)?;
        let request = self.build_request(&request_body)?;

        let response = request.send().await.map_err(|e| {
            if e.is_connect() {
                LLMError::connection_failed(format!("request failed: {e}"))
            } else {
                LLMError::network(format!("request failed: {e}"))
            }
        })?;

        if !response.status().is_success() {
            return Err(self.parse_error_response(response).await);
        }

        // Chunk boundaries can split an SSE line (or a UTF-8 character)
        // anywhere, so reassemble complete lines before parsing.
        let stream = crate::sse::lines(response.bytes_stream());

        // State carried through the unfold iteration.
        // This eliminates the need for Arc<Mutex<>> by owning state directly.
        struct StreamState<S> {
            stream: S,
            /// How this reply's reasoning goes back, and what came of it.
            /// Nothing is gathered for a provider that wants none.
            sent_back: Option<SentBack>,
            reasoning: ReceivedReasoning,
            /// By index, so the calls come out in the order the model made them.
            tool_accumulators: BTreeMap<usize, ToolCallAccumulator>,
            pending_events: VecDeque<Result<LLMStreamEvent, LLMError>>,
            /// Usage from the final `stream_options` chunk, if the server
            /// sends one. Stays default when it does not.
            usage: Usage,
            /// The round's stop reason, held back until usage can ride with
            /// it. OpenAI sends the usage chunk *after* the chunk carrying
            /// `finish_reason`, so emitting `End` on sight of the finish
            /// reason would publish a round whose usage had not arrived yet.
            pending_end: Option<StopReason>,
            /// A call that did not parse, held back for the usage as the stop
            /// reason is. The round ends with it.
            broken: Option<BrokenCall>,
            /// Whether the reply reached its token limit.
            cut: bool,
            /// Each network batch can repeat the same response ID.
            started: bool,
            /// Both [DONE] and EOF seal the stream. Drain pending events
            /// without polling the completed line stream again.
            finished: bool,
        }

        impl<S> StreamState<S> {
            /// How the round ends, once its last chunk has arrived.
            fn ended(&mut self) -> Option<Result<LLMStreamEvent, LLMError>> {
                let stop_reason = self.pending_end.take()?;
                let usage = self.usage;
                Some(match self.broken.take() {
                    Some(broken) => Err(broken.error(self.cut, usage)),
                    None => Ok(LLMStreamEvent::End { stop_reason, usage }),
                })
            }
        }

        let event_stream = futures::stream::unfold(
            StreamState {
                stream,
                sent_back: self.reasoning.clone(),
                reasoning: ReceivedReasoning::default(),
                tool_accumulators: BTreeMap::new(),
                pending_events: VecDeque::new(),
                usage: Usage::default(),
                pending_end: None,
                broken: None,
                cut: false,
                started: false,
                finished: false,
            },
            |mut state| async move {
                loop {
                    // Return any pending events first
                    if let Some(event) = state.pending_events.pop_front() {
                        return Some((event, state));
                    }
                    if state.finished {
                        return None;
                    }

                    // Get next chunk from stream. A stream that ends
                    // without a `[DONE]` sentinel still has to close its
                    // round, so flush any held terminal event first.
                    let Some(result) = state.stream.next().await else {
                        state.finished = true;
                        let end = state.ended()?;
                        return Some((end, state));
                    };

                    match result {
                        Ok(lines) => {
                            let mut first_id = None;

                            for line in &lines {
                                if line.trim() == "data: [DONE]" {
                                    state.finished = true;
                                    break;
                                }
                                if let Some(chunk_result) = OpenAIClient::parse_sse_line(line) {
                                    match chunk_result {
                                        Ok(chunk) => {
                                            // Capture first ID for Start event
                                            if !state.started && !chunk.id.is_empty() {
                                                state.started = true;
                                                first_id = Some(chunk.id);
                                            }

                                            // Usage can arrive after the choice has finished.
                                            if let Some(usage) = chunk.usage {
                                                state.usage = usage.to_usage();
                                            }

                                            for mut choice in chunk.choices {
                                                // We request one choice. Its first finish seals
                                                // both the calls and their stop reason. A repeat
                                                // on the usage chunk must not replay a call or
                                                // turn ToolUse back into EndTurn.
                                                if state.pending_end.is_some() {
                                                    break;
                                                }
                                                if state.sent_back.is_some() {
                                                    state.reasoning.add_details(
                                                        choice.delta.reasoning_details.take(),
                                                    );
                                                }
                                                if let Some(text) = choice.delta.take_reasoning() {
                                                    if state.sent_back.is_some() {
                                                        state.reasoning.text.push_str(&text);
                                                    }
                                                    state.pending_events.push_back(Ok(
                                                        LLMStreamEvent::Reasoning { text },
                                                    ));
                                                }

                                                // Handle content delta
                                                if let Some(content) = choice.delta.content {
                                                    if !content.is_empty() {
                                                        state.pending_events.push_back(Ok(
                                                            LLMStreamEvent::Token { text: content },
                                                        ));
                                                    }
                                                }

                                                // Handle tool call deltas
                                                if let Some(tool_deltas) = choice.delta.tool_calls {
                                                    for delta in tool_deltas {
                                                        let acc = state
                                                            .tool_accumulators
                                                            .entry(delta.index)
                                                            .or_default();

                                                        if let Some(id) = delta.id {
                                                            acc.id = Some(id);
                                                        }

                                                        if let Some(ref func) = delta.function {
                                                            if let Some(ref name) = func.name {
                                                                acc.name = Some(name.clone());
                                                            }
                                                            if let Some(ref args) = func.arguments {
                                                                acc.arguments.push_str(args);
                                                            }
                                                        }
                                                    }
                                                }

                                                // Handle finish reason
                                                if let Some(ref reason) = choice.finish_reason {
                                                    state.cut = reason == "length";
                                                    // Emit any accumulated tool calls
                                                    let mut emitted_tool_calls = false;
                                                    for acc in
                                                        std::mem::take(&mut state.tool_accumulators)
                                                            .into_values()
                                                    {
                                                        if let (Some(id), Some(name)) =
                                                            (acc.id, acc.name)
                                                        {
                                                            // A stream cut mid-JSON leaves a
                                                            // fragment. Defaulting it to `{}`
                                                            // would run the tool with arguments
                                                            // the model never sent, so the
                                                            // round fails instead.
                                                            let arguments =
                                                                match parse_tool_arguments(
                                                                    &name,
                                                                    &acc.arguments,
                                                                    state.cut,
                                                                ) {
                                                                    Ok(arguments) => arguments,
                                                                    Err(broken) => {
                                                                        state
                                                                            .broken
                                                                            .get_or_insert(broken);
                                                                        continue;
                                                                    }
                                                                };

                                                            state.pending_events.push_back(Ok(
                                                                LLMStreamEvent::ToolCall {
                                                                    tool_call: ToolCall {
                                                                        id,
                                                                        name,
                                                                        arguments,
                                                                    },
                                                                },
                                                            ));
                                                            emitted_tool_calls = true;
                                                        }
                                                    }

                                                    // If tool calls were emitted, force ToolUse
                                                    // stop reason even if the provider (e.g. Ollama)
                                                    // sent "stop" instead of "tool_calls".
                                                    let stop_reason = if emitted_tool_calls {
                                                        StopReason::ToolUse
                                                    } else {
                                                        OpenAIClient::parse_stop_reason(Some(
                                                            reason,
                                                        ))
                                                    };

                                                    let received =
                                                        std::mem::take(&mut state.reasoning);
                                                    if let Some(kept) = state
                                                        .sent_back
                                                        .as_ref()
                                                        .and_then(|sent| sent.keep(received))
                                                    {
                                                        state.pending_events.push_back(Ok(
                                                            LLMStreamEvent::ReasoningState {
                                                                state: kept,
                                                            },
                                                        ));
                                                    }

                                                    // Held back until the
                                                    // usage chunk (or the end
                                                    // of the stream) arrives.
                                                    state.pending_end = Some(stop_reason);
                                                }
                                            }
                                        }
                                        Err(e) => {
                                            state.pending_events.push_back(Err(e));
                                        }
                                    }
                                }
                            }

                            // Add Start event at the front if we have an ID
                            if let Some(id) = first_id {
                                state
                                    .pending_events
                                    .push_front(Ok(LLMStreamEvent::Start { id }));
                            }

                            // `[DONE]` is the last thing the server sends, so
                            // whatever usage was going to arrive has arrived.
                            if state.finished {
                                if let Some(end) = state.ended() {
                                    state.pending_events.push_back(end);
                                }
                            }

                            // Loop continues to return first pending event (or get next chunk if none)
                        }
                        Err(e) => {
                            return Some((
                                Err(LLMError::stream_error(format!("stream read error: {}", e))),
                                state,
                            ));
                        }
                    }
                }
            },
        );

        Ok(Box::pin(event_stream))
    }

    async fn model_limits(&self) -> Option<ModelLimits> {
        self.fetch_model().await.map(|described| described.limits)
    }

    async fn settle_window(
        &self,
        _wanted: Option<usize>,
    ) -> Result<Option<WindowSettlement>, LLMError> {
        Ok(self.fetch_model().await.map(|described| WindowSettlement {
            thinking: described.thinking,
            ..WindowSettlement::fixed(described.limits)
        }))
    }

    async fn model_thinking(&self) -> Option<crate::ThinkingDefault> {
        self.rendered_thinking().await
    }

    async fn available_models(&self) -> Result<Option<Vec<ListedModel>>, LLMError> {
        self.fetch_models().await.map(Some)
    }

    fn provider_name(&self) -> &'static str {
        "openai"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::LLMErrorKind;

    #[test]
    fn a_429_for_an_empty_account_is_not_waited_out() {
        // What api.openai.com answers when the account has no credit.
        let empty = r#"{"error":{"message":"You exceeded your current quota, please check your plan and billing details.","type":"insufficient_quota","param":null,"code":"insufficient_quota"}}"#;
        let error = too_many_requests(empty, Duration::from_secs(20));
        assert!(
            matches!(error.kind, LLMErrorKind::QuotaExhausted { ref message } if message.starts_with("You exceeded")),
            "{error}"
        );
        assert!(!error.is_retriable());
        assert_eq!(error.retry_after(), None);
        assert!(error.is_account_state());

        // Either field is enough: servers that copy the API send one.
        for body in [
            r#"{"error":{"message":"no credit","type":"insufficient_quota"}}"#,
            r#"{"error":{"message":"no credit","type":"error","code":"insufficient_quota"}}"#,
            r#"{"error":{"message":"no credit","type":"error","code":"credit_balance_exhausted"}}"#,
            r#"{"error":{"message":"at its limit","type":"error","code":"project_spend_limit_exceeded"}}"#,
        ] {
            let error = too_many_requests(body, Duration::from_secs(20));
            assert!(
                matches!(error.kind, LLMErrorKind::QuotaExhausted { .. }),
                "{body}"
            );
        }

        // A request to slow down, and a 429 that says nothing readable,
        // are still waited out for as long as the server asked.
        for body in [
            r#"{"error":{"message":"Rate limit reached for requests","type":"requests","code":"rate_limit_exceeded"}}"#,
            r#"{"error":{"message":"slow down","type":"error","code":429}}"#,
            "Too Many Requests",
            "",
        ] {
            let error = too_many_requests(body, Duration::from_secs(20));
            assert_eq!(error.retry_after(), Some(Duration::from_secs(20)), "{body}");
        }
    }

    #[test]
    fn a_refusal_openai_names_with_a_code_keeps_that_code() {
        let cases = [
            (
                reqwest::StatusCode::NOT_FOUND,
                r#"{"error":{"message":"The model `gpt-x` does not exist or you do not have access to it.","type":"invalid_request_error","param":null,"code":"model_not_found"}}"#,
                "model_not_found",
            ),
            (
                reqwest::StatusCode::BAD_REQUEST,
                r#"{"error":{"message":"Your input exceeds the context window of this model.","type":"invalid_request_error","param":"input","code":"context_length_exceeded"}}"#,
                "context_length_exceeded",
            ),
        ];
        for (status, body, code) in cases {
            let error = classify_error(status, body);
            assert!(
                matches!(
                    error.kind,
                    LLMErrorKind::ApiError { status_code, error_type: Some(ref named), .. }
                        if status_code == status.as_u16() && named == code
                ),
                "{error}"
            );
            assert!(!error.is_retriable());
        }
    }

    #[test]
    fn a_wrong_openai_key_is_a_credentials_problem_not_an_invalid_request() {
        // What api.openai.com answers a wrong key with: the type says
        // "invalid request", and only the status and the code say why.
        let body = r#"{"error":{"message":"Incorrect API key provided: sk-wrong. You can find your API key at https://platform.openai.com/account/api-keys.","type":"invalid_request_error","param":null,"code":"invalid_api_key"}}"#;

        let error = classify_error(reqwest::StatusCode::UNAUTHORIZED, body);

        assert!(
            matches!(error.kind, LLMErrorKind::AuthenticationFailed { ref reason } if reason.starts_with("Incorrect API key")),
            "{error}"
        );
        assert!(!error.to_string().contains("invalid request"), "{error}");
    }

    #[test]
    fn a_key_the_server_quotes_back_is_not_repeated() {
        let body = r#"{"error":{"message":"Invalid key sk-live-123 (sk-live-123)","type":"authentication_error"}}"#;

        let scrubbed = without_key(body, Some("sk-live-123"));
        let error = classify_error(reqwest::StatusCode::UNAUTHORIZED, &scrubbed);

        assert!(!error.to_string().contains("sk-live-123"), "{error}");
        assert!(error.to_string().contains("[redacted]"), "{error}");
        // Nothing to take out: the body is passed through untouched.
        assert!(matches!(
            without_key(body, Some("another")),
            std::borrow::Cow::Borrowed(_)
        ));
        assert!(matches!(
            without_key(body, Some("")),
            std::borrow::Cow::Borrowed(_)
        ));
        assert!(matches!(
            without_key(body, None),
            std::borrow::Cow::Borrowed(_)
        ));
    }

    #[test]
    fn a_refused_key_is_recognised_by_status_code_or_type_alone() {
        use reqwest::StatusCode;
        let cases = [
            // llama.cpp started with --api-key: a numeric code.
            (
                StatusCode::UNAUTHORIZED,
                r#"{"error":{"code":401,"message":"Invalid API Key","type":"authentication_error"}}"#,
            ),
            // A gateway that answers in its own words, or in none.
            (StatusCode::UNAUTHORIZED, "<html>401 Unauthorized</html>"),
            (StatusCode::UNAUTHORIZED, ""),
            // The code names the key whatever the status is.
            (
                StatusCode::BAD_REQUEST,
                r#"{"error":{"message":"bad key","type":"invalid_request_error","code":"invalid_api_key"}}"#,
            ),
            (
                StatusCode::FORBIDDEN,
                r#"{"error":{"message":"bad key","type":"authentication_error"}}"#,
            ),
        ];

        for (status, body) in cases {
            let error = classify_error(status, body);
            assert!(
                matches!(error.kind, LLMErrorKind::AuthenticationFailed { .. }),
                "{status} {body}: {error}"
            );
        }
    }

    #[test]
    fn other_failures_keep_their_own_kind() {
        use reqwest::StatusCode;

        let invalid = classify_error(
            StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"max_tokens is too large","type":"invalid_request_error","param":"max_tokens","code":null}}"#,
        );
        assert!(
            matches!(invalid.kind, LLMErrorKind::InvalidRequest { .. }),
            "{invalid}"
        );

        let server = classify_error(StatusCode::INTERNAL_SERVER_ERROR, "");
        assert!(
            matches!(
                server.kind,
                LLMErrorKind::ApiError { status_code: 500, ref message, .. } if message == "Internal Server Error"
            ),
            "{server}"
        );

        let forbidden = classify_error(
            StatusCode::FORBIDDEN,
            r#"{"error":{"message":"Country, region, or territory not supported","type":"request_forbidden","code":"unsupported_country_region_territory"}}"#,
        );
        assert!(
            matches!(
                forbidden.kind,
                LLMErrorKind::ApiError {
                    status_code: 403,
                    ..
                }
            ),
            "{forbidden}"
        );
    }

    #[test]
    fn parse_sse_in_band_error_surfaces_the_provider_message() {
        let line = r#"data: {"error":{"message":"Please try again","type":"internal_server_error","code":"service_unavailable"}}"#;
        let error = OpenAIClient::parse_sse_line(line)
            .expect("an error event is an event")
            .expect_err("an error object must not parse as a chunk");
        assert!(
            error.to_string().contains("Please try again"),
            "the provider's message must survive: {error}"
        );
    }

    #[test]
    fn parse_sse_chunk_without_id_still_parses() {
        let line =
            r#"data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}"#;
        let chunk = OpenAIClient::parse_sse_line(line)
            .expect("a chunk is an event")
            .expect("an id-less chunk must parse");
        assert!(chunk.id.is_empty());
        assert_eq!(chunk.choices[0].delta.content.as_deref(), Some("hi"));
    }

    #[test]
    fn a_requests_own_reply_limit_goes_on_the_wire_when_it_is_the_smaller() {
        let client = create_test_client();
        let configured = client.max_tokens;
        let wire = |request: ClientRequest<'_>| {
            let body = client.chat_request(request, false).unwrap();
            serde_json::to_value(&body).unwrap()["max_tokens"].clone()
        };

        assert_eq!(wire(ClientRequest::new(&[])), configured);
        assert_eq!(
            wire(ClientRequest::new(&[]).max_tokens(configured - 1)),
            configured - 1
        );
        assert_eq!(
            wire(ClientRequest::new(&[]).max_tokens(configured + 1)),
            configured
        );
    }

    fn tool_choice_body(choice: Option<&ToolChoice>) -> serde_json::Value {
        let mut request = ClientRequest::new(&[]);
        request.tool_choice = choice;
        let body = create_test_client().chat_request(request, false).unwrap();
        serde_json::to_value(&body).unwrap()
    }

    #[test]
    fn reasoning_effort_serializes_on_wire_only_when_set() {
        let mut request = create_test_client()
            .chat_request(ClientRequest::new(&[]), false)
            .unwrap();
        assert!(serde_json::to_value(&request)
            .unwrap()
            .get("reasoning_effort")
            .is_none());
        assert!(serde_json::to_value(&request)
            .unwrap()
            .get("response_format")
            .is_none());
        request.response_format = Some(crate::ResponseFormat::json_schema(
            "chapter",
            serde_json::json!({"type":"object"}),
        ));
        assert_eq!(
            serde_json::to_value(&request).unwrap()["response_format"]["json_schema"]["name"],
            "chapter"
        );
        request.reasoning_effort = Some(crate::ReasoningEffort::None);
        assert_eq!(
            serde_json::to_value(&request).unwrap()["reasoning_effort"],
            "none"
        );
    }

    #[test]
    fn openai_tool_choice_auto_serializes_as_string() {
        assert_eq!(
            tool_choice_body(Some(&ToolChoice::Auto))["tool_choice"],
            "auto"
        );
    }

    #[test]
    fn openai_tool_choice_any_serializes_as_required() {
        assert_eq!(
            tool_choice_body(Some(&ToolChoice::Any))["tool_choice"],
            "required"
        );
    }

    #[test]
    fn openai_tool_choice_named_tool_serializes_as_function_object() {
        let body = tool_choice_body(Some(&ToolChoice::Tool("structured_output".to_string())));
        assert_eq!(
            body["tool_choice"],
            serde_json::json!({
                "type": "function",
                "function": {"name": "structured_output"}
            })
        );
    }

    #[test]
    fn openai_tool_choice_none_serializes_as_string() {
        assert_eq!(
            tool_choice_body(Some(&ToolChoice::None))["tool_choice"],
            "none"
        );
    }

    #[test]
    fn openai_tool_choice_absent_omits_the_key() {
        let body = tool_choice_body(None);
        assert!(
            body.get("tool_choice").is_none(),
            "tool_choice must not appear in the body when unset: {body}"
        );
    }

    fn text(text: &str) -> OpenAIContent {
        OpenAIContent::Text(text.to_string())
    }

    fn create_test_client() -> OpenAIClient {
        let config = ProviderConfig::ollama("llama3.2");
        OpenAIClient::for_ollama(&config).unwrap()
    }

    #[test]
    fn openai_client_is_debug() {
        let client = create_test_client();
        let debug_str = format!("{:?}", client);
        assert!(debug_str.contains("OpenAIClient"));
    }

    #[test]
    fn openai_client_for_ollama() {
        let config = ProviderConfig::ollama("llama3.2");
        let client = OpenAIClient::for_ollama(&config).unwrap();
        assert_eq!(client.base_url, "http://localhost:11434/v1");
        assert!(client.api_key.is_none());
        assert_eq!(client.model, "llama3.2");
    }

    #[test]
    fn openai_client_for_openai() {
        let config = ProviderConfig::openai("test-key");
        let client = OpenAIClient::for_openai(&config).unwrap();
        assert_eq!(client.base_url, "https://api.openai.com/v1");
        assert_eq!(client.api_key, Some(AccessToken::new("test-key")));
        assert!(!format!("{client:?}").contains("test-key"));
        assert_eq!(client.model, "gpt-4o");
    }

    #[test]
    fn openai_client_chat_completions_endpoint() {
        let client = create_test_client();
        assert_eq!(
            client.chat_completions_endpoint(),
            "http://localhost:11434/v1/chat/completions"
        );
    }

    #[test]
    fn openai_convert_user_message() {
        let client = create_test_client();
        let messages = vec![Message::user("Hello!")];
        let api_messages = client.convert_messages(&messages);

        assert_eq!(api_messages.len(), 1);
        assert_eq!(api_messages[0].role, "user");
        assert_eq!(api_messages[0].content, Some(text("Hello!")));
    }

    #[test]
    fn openai_convert_system_message() {
        let client = create_test_client();
        let messages = vec![Message::system("You are helpful.")];
        let api_messages = client.convert_messages(&messages);

        assert_eq!(api_messages.len(), 1);
        assert_eq!(api_messages[0].role, "system");
        assert_eq!(api_messages[0].content, Some(text("You are helpful.")));
    }

    #[test]
    fn openai_convert_assistant_message() {
        let client = create_test_client();
        let messages = vec![Message::assistant("I can help.")];
        let api_messages = client.convert_messages(&messages);

        assert_eq!(api_messages.len(), 1);
        assert_eq!(api_messages[0].role, "assistant");
        assert_eq!(api_messages[0].content, Some(text("I can help.")));
    }

    #[test]
    fn openai_convert_assistant_message_with_tools() {
        let client = create_test_client();
        let tool_calls = vec![ToolCall {
            id: "tc_123".to_string(),
            name: "search".to_string(),
            arguments: serde_json::json!({"query": "rust"}),
        }];
        // A complete exchange: a call with no answering result is stripped
        // before serialization, so the fixture has to include the result.
        let messages = vec![
            Message::user("search for rust"),
            Message::assistant_with_tools("I'll search.", tool_calls),
            Message::tool("tc_123", "Search results..."),
        ];
        let api_messages = client.convert_messages(&messages);

        assert_eq!(api_messages.len(), 3);
        assert_eq!(api_messages[1].role, "assistant");
        assert!(api_messages[1].tool_calls.is_some());

        let tool_calls = api_messages[1].tool_calls.as_ref().unwrap();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].id, "tc_123");
        assert_eq!(tool_calls[0].function.name, "search");
    }

    #[test]
    fn openai_convert_tool_response() {
        let client = create_test_client();
        let messages = vec![
            Message::user("search for rust"),
            Message::assistant_with_tools(
                "I'll search.",
                vec![ToolCall {
                    id: "tc_123".to_string(),
                    name: "search".to_string(),
                    arguments: serde_json::json!({"query": "rust"}),
                }],
            ),
            Message::tool("tc_123", "Search results..."),
        ];
        let api_messages = client.convert_messages(&messages);

        assert_eq!(api_messages.len(), 3);
        assert_eq!(api_messages[2].role, "tool");
        assert_eq!(api_messages[2].tool_call_id, Some("tc_123".to_string()));
        assert_eq!(api_messages[2].content, Some(text("Search results...")));
    }

    #[test]
    fn openai_tool_message_without_an_id_is_never_serialized() {
        let client = create_test_client();
        // `tool_call_id` is required by this format; without it the message
        // serializes as a `tool` role naming no call, which is rejected.
        let messages = vec![
            Message::user("search"),
            Message {
                role: MessageRole::Tool,
                content: "results".into(),
                tool_calls: None,
                tool_call_id: None,
                reasoning_state: None,
            },
        ];

        let api_messages = client.convert_messages(&messages);

        assert!(api_messages.iter().all(|m| m.role != "tool"));
    }

    #[test]
    fn openai_unparseable_tool_arguments_are_an_error() {
        let result = parse_tool_arguments("bash", "{\"command\":\"rm -", false);

        assert!(
            result.is_err(),
            "a truncated argument list must not become {{}}"
        );
    }

    #[test]
    fn openai_absent_tool_arguments_mean_no_arguments() {
        let parsed = parse_tool_arguments("now", "", false).unwrap();

        assert_eq!(parsed, serde_json::json!({}));
    }

    #[test]
    fn openai_convert_tools() {
        let client = create_test_client();
        let tools = vec![ToolDefinition {
            idempotent: false,
            parallel: false,
            name: "calculator".to_string(),
            description: "Performs math".to_string(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "expression": {"type": "string"}
                }
            }),
        }];

        let api_tools = client.convert_tools(&tools);

        assert_eq!(api_tools.len(), 1);
        assert_eq!(api_tools[0].tool_type, "function");
        assert_eq!(api_tools[0].function.name, "calculator");
        assert_eq!(api_tools[0].function.description, "Performs math");
    }

    #[test]
    fn openai_parse_stop_reason_stop() {
        assert_eq!(
            OpenAIClient::parse_stop_reason(Some("stop")),
            StopReason::EndTurn
        );
    }

    #[test]
    fn openai_parse_stop_reason_length() {
        assert_eq!(
            OpenAIClient::parse_stop_reason(Some("length")),
            StopReason::MaxTokens
        );
    }

    #[test]
    fn openai_parse_stop_reason_tool_calls() {
        assert_eq!(
            OpenAIClient::parse_stop_reason(Some("tool_calls")),
            StopReason::ToolUse
        );
    }

    #[test]
    fn openai_parse_stop_reason_unknown_defaults_to_end_turn() {
        assert_eq!(
            OpenAIClient::parse_stop_reason(Some("unknown")),
            StopReason::EndTurn
        );
        assert_eq!(OpenAIClient::parse_stop_reason(None), StopReason::EndTurn);
    }

    #[test]
    fn openai_parse_sse_text_delta() {
        let line =
            r#"data: {"id":"chatcmpl-123","choices":[{"index":0,"delta":{"content":"Hello"}}]}"#;

        let result = OpenAIClient::parse_sse_line(line).unwrap().unwrap();
        assert_eq!(result.id, "chatcmpl-123");
        assert_eq!(result.choices.len(), 1);
        assert_eq!(result.choices[0].delta.content, Some("Hello".to_string()));
    }

    #[test]
    fn openai_parse_sse_done_marker() {
        let line = "data: [DONE]";
        let result = OpenAIClient::parse_sse_line(line);
        assert!(result.is_none());
    }

    #[test]
    fn openai_parse_sse_finish_reason() {
        let line = r#"data: {"id":"chatcmpl-123","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#;

        let result = OpenAIClient::parse_sse_line(line).unwrap().unwrap();
        assert_eq!(result.choices[0].finish_reason, Some("stop".to_string()));
    }

    #[test]
    fn openai_parse_sse_tool_call() {
        let line = r#"data: {"id":"chatcmpl-123","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_123","function":{"name":"search"}}]}}]}"#;

        let result = OpenAIClient::parse_sse_line(line).unwrap().unwrap();
        let tool_calls = result.choices[0].delta.tool_calls.as_ref().unwrap();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].id, Some("call_123".to_string()));
        assert_eq!(
            tool_calls[0].function.as_ref().unwrap().name,
            Some("search".to_string())
        );
    }

    #[test]
    fn openai_client_implements_llm_client() {
        let config = ProviderConfig::ollama("llama3.2");
        let client = OpenAIClient::for_ollama(&config).unwrap();
        let _boxed: Box<dyn LLMClient> = Box::new(client);
    }

    #[test]
    fn openai_client_provider_name() {
        let client = create_test_client();
        assert_eq!(client.provider_name(), "openai");
    }
}
