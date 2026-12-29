//! Anthropic API client.
//!
//! HTTP client for communicating with the Anthropic Claude API,
//! including streaming SSE response handling.

mod answer;
mod cache;
mod schema;
mod thinking;

use cache::CacheControl;

use crate::client::{ClientRequest, LLMClient, LLMClientResponse, LLMEventStream, LLMStreamEvent};
use crate::config::{ProviderConfig, ReasoningEffort, SamplingParams, ANTHROPIC_ORIGIN};
use crate::content::{Content, ContentPart, ImageSource};
use crate::error::{BrokenCall, LLMError};
use crate::limits::ModelLimits;
use crate::messages::{
    Message, MessageRole, StopReason, ToolCall, ToolChoice, ToolDefinition, Usage,
};
use crate::models::{not_listed, read_models, ListedModel, LIST_TIMEOUT};
use crate::transport::{no_response, not_read};
use crate::ExtraBody;
use async_trait::async_trait;
use futures::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::time::Duration;

/// Client for the Anthropic Claude API.
#[derive(Debug, Clone)]
pub struct AnthropicClient {
    /// HTTP client
    client: Client,
    /// Configuration
    config: ProviderConfig,
}

/// The room kept for the answer when a request's reply limit would fall
/// into a fixed thinking budget. See [`AnthropicClient::reply_limit`].
const ANSWER_BEYOND_THINKING: u32 = 1_024;

/// Request body for the Anthropic messages API.
#[derive(Debug, Clone, Serialize)]
struct MessagesRequest {
    model: String,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<ApiSystem>,
    messages: Vec<ApiMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<ApiTool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<ApiToolChoice>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_sequences: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_config: Option<serde_json::Value>,
    #[serde(flatten)]
    extra_body: ExtraBody,
}

/// The system prompt: a string, or a block when it carries a cache mark.
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
enum ApiSystem {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

/// A message in the API format.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ApiMessage {
    role: String,
    content: ApiContent,
}

/// Content in the API format (can be string or array of content blocks).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
enum ApiContent {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

/// A content block in the API format.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
enum ContentBlock {
    #[serde(rename = "text")]
    Text {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
    #[serde(rename = "tool_result")]
    ToolResult {
        tool_use_id: String,
        content: ToolResultContent,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
    #[serde(rename = "image")]
    Image {
        source: ApiImageSource,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
    /// Thinking of Claude's own, sent back exactly as it came.
    #[serde(untagged)]
    Returned(serde_json::Value),
}

impl ContentBlock {
    /// A text block with no cache mark.
    fn text(text: impl Into<String>) -> Self {
        Self::Text {
            text: text.into(),
            cache_control: None,
        }
    }

    /// A tool call with no cache mark.
    fn tool_use(call: &ToolCall) -> Self {
        Self::ToolUse {
            id: call.id.clone(),
            name: call.name.clone(),
            input: call.arguments.clone(),
            cache_control: None,
        }
    }
}

/// What a tool returned: a string, or text and image blocks when the result
/// carries an image.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
enum ToolResultContent {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

/// Where an image block's data comes from.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ApiImageSource {
    Base64 { media_type: String, data: String },
    Url { url: String },
}

/// One block per part, in order. The API rejects an empty text block, so
/// text that is only whitespace is left out.
fn content_blocks(content: &Content) -> Vec<ContentBlock> {
    content
        .parts()
        .iter()
        .filter_map(|part| match part {
            ContentPart::Text(text) if text.trim().is_empty() => None,
            ContentPart::Text(text) => Some(ContentBlock::text(text)),
            ContentPart::Image(image) => Some(ContentBlock::Image {
                source: match &image.source {
                    ImageSource::Base64 { media_type, data } => ApiImageSource::Base64 {
                        media_type: media_type.clone(),
                        data: data.to_string(),
                    },
                    ImageSource::Url(url) => ApiImageSource::Url { url: url.clone() },
                    // `ImageSource` is non-exhaustive for callers, not here.
                },
                cache_control: None,
            }),
            // `ContentPart` is non-exhaustive for callers, not here.
        })
        .collect()
}

/// Text stays the plain string it always was. Blocks are for images.
fn user_content(content: &Content) -> ApiContent {
    if content.has_images() {
        ApiContent::Blocks(content_blocks(content))
    } else {
        ApiContent::Text(content.to_text().into_owned())
    }
}

/// Tool definition in the API format.
#[derive(Debug, Clone, Serialize)]
struct ApiTool {
    name: String,
    description: String,
    input_schema: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<CacheControl>,
}

/// The tools that `messages` hold calls of, each once, for a request that
/// defines none. It goes with [`ApiToolChoice::None`], so none of them can
/// be called.
///
/// A conversation can go on without the tools it began with, as when a test
/// case is run by a job that has none. The service is said to refuse a
/// request with tool blocks and no tools: another client,
/// [LiteLLM](https://github.com/BerriAI/litellm), defines a made-up tool for
/// this case. The
/// [documentation](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools)
/// does not mention it, and nobody has tried it here with a real key.
fn tools_used(messages: &[ApiMessage]) -> Vec<ApiTool> {
    let mut used: Vec<ApiTool> = Vec::new();
    for message in messages {
        let ApiContent::Blocks(blocks) = &message.content else {
            continue;
        };
        for block in blocks {
            let name = match block {
                ContentBlock::ToolUse { name, .. } => name.as_str(),
                // A reply sent back exactly as it came.
                ContentBlock::Returned(block) if block["type"] == "tool_use" => {
                    block["name"].as_str().unwrap_or_default()
                }
                _ => continue,
            };
            if !name.is_empty() && !used.iter().any(|tool| tool.name == name) {
                used.push(ApiTool {
                    name: name.to_string(),
                    description: "Used earlier in this conversation. Not available now."
                        .to_string(),
                    input_schema: serde_json::json!({ "type": "object" }),
                    cache_control: None,
                });
            }
        }
    }
    used
}

/// Tool-choice constraint in the Anthropic Messages API format.
///
/// The API models this as an object with a discriminating `type` key, so it
/// serializes as an internally tagged enum: `{"type":"auto"}`,
/// `{"type":"any"}`, `{"type":"tool","name":"…"}`, `{"type":"none"}`.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ApiToolChoice {
    Auto,
    Any,
    Tool { name: String },
    None,
}

impl From<&ToolChoice> for ApiToolChoice {
    fn from(choice: &ToolChoice) -> Self {
        match choice {
            ToolChoice::Auto => Self::Auto,
            ToolChoice::Any => Self::Any,
            ToolChoice::Tool(name) => Self::Tool { name: name.clone() },
            ToolChoice::None => Self::None,
        }
    }
}

/// Response from the Anthropic messages API (non-streaming).
#[derive(Debug, Clone, Deserialize)]
pub struct MessagesResponse {
    /// Unique ID for this response
    pub id: String,
    /// The model that generated the response
    pub model: String,
    /// The stop reason
    pub stop_reason: Option<String>,
    /// The content blocks
    pub content: Vec<ResponseContentBlock>,
    /// Usage statistics
    #[serde(default)]
    pub usage: ApiUsage,
}

/// A content block in the response.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type")]
pub enum ResponseContentBlock {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "thinking")]
    Thinking {
        thinking: String,
        /// The signature, and whatever else came with the block. All of it
        /// has to go back unchanged.
        #[serde(flatten)]
        rest: serde_json::Map<String, serde_json::Value>,
    },
    /// Encrypted reasoning. It never forms part of an answer or of the
    /// reasoning a person reads, and goes back like any other.
    #[serde(rename = "redacted_thinking")]
    RedactedThinking {
        #[serde(flatten)]
        rest: serde_json::Map<String, serde_json::Value>,
    },
    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
}

/// Usage statistics as they appear on the Anthropic wire.
///
/// Every field is optional because the API reports different subsets in
/// different places: `message_start` carries input and cache counts (plus a
/// provisional `output_tokens`), while `message_delta` carries the final
/// cumulative `output_tokens` and usually nothing else. Absent fields must
/// never fail deserialization, so each is an `Option` that
/// [`ApiUsage::apply_to`] simply skips.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ApiUsage {
    /// Uncached input tokens.
    #[serde(default)]
    pub input_tokens: Option<u64>,
    /// Output tokens generated so far (cumulative within a stream).
    #[serde(default)]
    pub output_tokens: Option<u64>,
    /// Breakdown of the cumulative output, if reported.
    pub output_tokens_details: Option<OutputTokensDetails>,
    /// Input tokens served from the prompt cache.
    #[serde(default)]
    pub cache_read_input_tokens: Option<u64>,
    /// Input tokens written into the prompt cache.
    #[serde(default)]
    pub cache_creation_input_tokens: Option<u64>,
}

/// Reasoning tokens are included in the provider's output count.
#[derive(Debug, Clone, Deserialize)]
pub struct OutputTokensDetails {
    /// Tokens spent on reasoning, independent of visible summary length.
    pub thinking_tokens: Option<u64>,
}

impl ApiUsage {
    /// Folds whatever this event reported onto `total`.
    ///
    /// Each field **overwrites** rather than adds, because Anthropic reports
    /// cumulative figures within one stream: `message_delta` restates the
    /// running `output_tokens` total, so adding would double-count. A field
    /// the event omits leaves the running total untouched, which is what
    /// keeps `message_start`'s input count alive through the final
    /// `message_delta`.
    pub fn apply_to(&self, total: &mut Usage) {
        if let Some(input) = self.input_tokens {
            total.input_tokens = input;
        }
        if let Some(output) = self.output_tokens {
            total.output_tokens = output;
        }
        if let Some(thinking) = self
            .output_tokens_details
            .as_ref()
            .and_then(|details| details.thinking_tokens)
        {
            total.reasoning_tokens = thinking;
        }
        if let Some(read) = self.cache_read_input_tokens {
            total.cache_read_tokens = read;
        }
        if let Some(creation) = self.cache_creation_input_tokens {
            total.cache_creation_tokens = creation;
        }
    }

    /// Converts a standalone (non-streaming) usage object.
    #[must_use]
    pub fn to_usage(&self) -> Usage {
        let mut usage = Usage::default();
        self.apply_to(&mut usage);
        usage
    }
}

/// Error response from the Anthropic API.
#[derive(Debug, Clone, Deserialize)]
struct ApiErrorResponse {
    error: ApiErrorDetail,
}

/// Error detail from the API.
#[derive(Debug, Clone, Deserialize)]
struct ApiErrorDetail {
    #[serde(rename = "type")]
    error_type: String,
    message: String,
    /// What the API adds to some errors whose type has several causes. Read
    /// as any value, so that another server's `details` never costs the
    /// message.
    #[serde(default)]
    details: serde_json::Value,
}

impl ApiErrorDetail {
    /// The code that names one of those causes.
    fn error_code(&self) -> Option<&str> {
        self.details.get("error_code")?.as_str()
    }
}

/// Whether a refused request says that the account can pay for no more.
///
/// The API sends this as an `invalid_request_error` like any other, so only
/// its words tell. The first two are how its documentation says that the
/// message starts when a limit the customer set is reached:
/// <https://platform.claude.com/docs/en/api/rate-limits#setting-your-own-spend-limit>
fn says_nothing_left_to_spend(message: &str) -> bool {
    [
        "You have reached your specified API usage limits",
        "You have reached your specified workspace API usage limits",
        "Your credit balance is too low",
    ]
    .iter()
    .any(|start| message.starts_with(start))
}

/// What a 429 means. One that says the month's spending cap is reached keeps
/// failing until the next month, so it is not waited out:
/// <https://platform.claude.com/docs/en/api/errors#error-codes>
fn too_many_requests(body: &str, retry_after: Duration) -> LLMError {
    match serde_json::from_str::<ApiErrorResponse>(body) {
        Ok(ApiErrorResponse { error })
            if error.error_code() == Some("enforced_spend_limit_reached") =>
        {
            LLMError::quota_exhausted(error.message)
        }
        _ => LLMError::rate_limited(retry_after),
    }
}

/// Turns a failed response's status and body into the error to report.
///
/// HTTP 401 is a credentials problem whatever the body says, so a gateway
/// in front of the API that refuses the key in its own words is reported
/// the same way as Anthropic's `authentication_error`.
fn classify_error(status: reqwest::StatusCode, body: &str, model: &str) -> LLMError {
    let status_code = status.as_u16();
    let unauthorized = status == reqwest::StatusCode::UNAUTHORIZED;

    let Ok(api_error) = serde_json::from_str::<ApiErrorResponse>(body) else {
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
    match detail.error_type.as_str() {
        "authentication_error" => LLMError::authentication_failed(&detail.message),
        _ if unauthorized => LLMError::authentication_failed(&detail.message),
        "invalid_request_error" if says_nothing_left_to_spend(&detail.message) => {
            LLMError::quota_exhausted(detail.message)
        }
        "invalid_request_error" => LLMError::invalid_request(&detail.message),
        "overloaded_error" => LLMError::model_overloaded(model),
        _ => LLMError::api_error(status_code, detail.message, Some(detail.error_type)),
    }
}

/// SSE event types from the streaming API.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    /// Stream has started
    MessageStart {
        /// Response ID
        id: String,
        /// Usage reported alongside the opening message: input tokens and,
        /// when prompt caching is in play, the cache counters.
        usage: ApiUsage,
    },
    /// Content block started
    ContentBlockStart {
        /// Index of the content block
        index: usize,
        /// Type of content block
        block_type: String,
        /// Tool ID (for tool_use blocks)
        tool_id: Option<String>,
        /// Tool name (for tool_use blocks)
        tool_name: Option<String>,
        /// Initial reasoning text (for thinking blocks)
        thinking: Option<String>,
        /// The block as it was sent (for thinking and redacted blocks)
        reasoning_block: Option<serde_json::Value>,
    },
    /// Text delta in content
    ContentBlockDelta {
        /// Index of the content block
        index: usize,
        /// Delta type
        delta_type: String,
        /// Text content (for text deltas)
        text: Option<String>,
        /// Reasoning text (for thinking deltas)
        thinking: Option<String>,
        /// The signature of a thinking block (for signature deltas)
        signature: Option<String>,
        /// Partial JSON (for tool input deltas)
        partial_json: Option<String>,
    },
    /// Content block stopped
    ContentBlockStop {
        /// Index of the content block
        index: usize,
    },
    /// Message completed
    MessageDelta {
        /// Stop reason
        stop_reason: Option<String>,
        /// Final cumulative usage for the message. Note this rides on the
        /// event itself, **not** inside `delta` — verified against the
        /// Anthropic SSE reference.
        usage: ApiUsage,
    },
    /// Stream ended
    MessageStop,
    /// Ping event (keep-alive)
    Ping,
    /// Error event
    Error {
        /// Error type
        error_type: String,
        /// Error message
        message: String,
    },
}

/// Raw SSE event data from the API.
#[derive(Debug, Clone, Deserialize)]
struct RawStreamEvent {
    #[serde(rename = "type")]
    event_type: String,
    #[serde(default)]
    message: Option<serde_json::Value>,
    #[serde(default)]
    index: Option<usize>,
    #[serde(default)]
    content_block: Option<serde_json::Value>,
    #[serde(default)]
    delta: Option<serde_json::Value>,
    #[serde(default)]
    error: Option<serde_json::Value>,
    /// Top-level usage. Present on `message_delta`; `message_start` instead
    /// nests its usage inside `message`.
    #[serde(default)]
    usage: Option<ApiUsage>,
}

impl AnthropicClient {
    /// Creates a new Anthropic client with the given configuration.
    ///
    /// # Arguments
    ///
    /// * `config` - Provider configuration including API key and settings
    ///
    /// # Returns
    ///
    /// A new `AnthropicClient` instance.
    ///
    /// # Errors
    ///
    /// Returns an error if the HTTP client cannot be created.
    pub fn new(config: ProviderConfig) -> Result<Self, LLMError> {
        #[cfg(feature = "fips")]
        crate::ensure_fips()?;
        let client = Client::builder()
            .timeout(config.timeout)
            .build()
            .map_err(|e| LLMError::network(format!("failed to create HTTP client: {}", e)))?;

        Ok(Self { client, config })
    }

    /// Asks the Models API what the configured model can take.
    ///
    /// Any failure is an unknown size, never an error: the caller has other
    /// ways to learn it and the model can be used without it.
    async fn fetch_model_limits(&self) -> Option<ModelLimits> {
        let url = format!("{}/v1/models/{}", self.config.base_url, self.config.model);
        let response = self
            .client
            .get(url)
            .header("x-api-key", &self.config.api_key)
            .header("anthropic-version", &self.config.api_version)
            .timeout(crate::limits::PROBE_TIMEOUT)
            .send()
            .await
            .ok()?;
        if !response.status().is_success() {
            return None;
        }
        let body: serde_json::Value = response.json().await.ok()?;
        crate::limits::limits_from_anthropic_model(&body)
    }

    /// Asks the Models API for every model the key can use.
    async fn fetch_models(&self) -> Result<Vec<ListedModel>, LLMError> {
        let response = self
            .client
            .get(format!("{}/v1/models", self.config.base_url))
            // The most one page holds, and far more than there are.
            .query(&[("limit", "1000")])
            .header("x-api-key", &self.config.api_key)
            .header("anthropic-version", &self.config.api_version)
            .timeout(LIST_TIMEOUT)
            .send()
            .await
            .map_err(not_listed)?;
        if !response.status().is_success() {
            return Err(self.parse_error_response(response).await);
        }
        read_models(response, "data", "id").await
    }

    /// The request as it goes on the wire, the same for both response modes.
    fn request_body(
        &self,
        request: ClientRequest<'_>,
        stream: bool,
        without: Without,
    ) -> Result<(MessagesRequest, thinking::Asked, Option<answer::Answer>), LLMError> {
        let mut extra_body = self.config.extra_body.for_request(request.sampling);
        let max_tokens = self.reply_limit(&request, &extra_body);
        let ClientRequest {
            messages,
            tools,
            sampling,
            tool_choice,
            ..
        } = request;
        crate::validate_images(messages)?;
        let mut form = answer::Form::of(
            &self.config.model,
            tools.unwrap_or_default(),
            tool_choice,
            sampling.and_then(|s| s.response_format.as_ref()),
        );
        if without.schema && form.answer.is_some() {
            form = answer::Form::left_to_claude();
        }
        let (thinking, mut output_config) = self.effort(sampling, &mut extra_body)?;
        if form.schema.is_some() {
            output_config = output_config.or_else(|| extra_body.remove("output_config"));
            form.put_into(&mut output_config);
        }
        let (system, mut api_messages, returned) = self.convert_messages(messages);
        let system = system.map(ApiSystem::Text);
        let mut tools = tools.map(|t| self.convert_tools(t));
        if tools.as_ref().is_none_or(Vec::is_empty) {
            let used = tools_used(&api_messages);
            if !used.is_empty() {
                tools = Some(used);
                form.tool_choice = Some(ApiToolChoice::None);
            }
        }
        let fingerprint = thinking::settle(
            thinking::Opening {
                base_url: &self.config.base_url,
                api_key: &self.config.api_key,
                tools: tools.as_deref(),
                system: system.as_ref(),
            },
            &mut api_messages,
            &returned,
        );
        if without.thinking {
            thinking::take_out(&mut api_messages);
        }

        let mut body = MessagesRequest {
            model: self.config.model.clone(),
            max_tokens,
            system,
            messages: api_messages,
            tools,
            tool_choice: form.tool_choice,
            stream,
            temperature: sampling.and_then(|s| s.temperature),
            top_k: sampling.and_then(|s| s.top_k),
            top_p: sampling.and_then(|s| s.top_p),
            stop_sequences: sampling.and_then(|s| s.stop_sequences.clone()),
            thinking,
            output_config,
            extra_body,
        };
        if self.config.prompt_caching {
            cache::mark(&mut body);
        }
        let asked = thinking::Asked {
            fingerprint,
            refused: None,
        };
        Ok((body, asked, form.answer))
    }

    /// The `thinking` and `output_config` fields that carry the reasoning
    /// effort of a request.
    ///
    /// A level goes with adaptive thinking on a model that has it, since
    /// some models do not think unless asked, and asks for a summary a
    /// person can read. [`ReasoningEffort::None`] turns thinking off.
    ///
    /// Fields the caller wrote in `extra_body` come first: their
    /// `thinking` stays, and so does an effort in their `output_config`.
    fn effort(
        &self,
        sampling: Option<&SamplingParams>,
        extra_body: &mut ExtraBody,
    ) -> Result<(Option<serde_json::Value>, Option<serde_json::Value>), LLMError> {
        let Some(effort) = sampling.and_then(|sampling| sampling.reasoning_effort) else {
            return Ok((None, None));
        };
        let model = crate::effort::claude_effort(&self.config.model);
        crate::check_effort(&self.config.model, model.levels, effort)?;

        let own_thinking = extra_body.remove("thinking");
        let mut output = extra_body.remove("output_config");
        if effort == ReasoningEffort::None {
            let off = (!model.levels.is_empty()).then(|| json!({ "type": "disabled" }));
            return Ok((own_thinking.or(off), output));
        }
        match &mut output {
            Some(serde_json::Value::Object(theirs)) => {
                theirs.entry("effort").or_insert_with(|| json!(effort));
            }
            Some(_) => {}
            None => output = Some(json!({ "effort": effort })),
        }
        let adaptive = model
            .adaptive
            .then(|| json!({ "type": "adaptive", "display": "summarized" }));
        Ok((own_thinking.or(adaptive), output))
    }

    /// The `max_tokens` to send: the request's own limit, never above the
    /// configured one.
    ///
    /// A fixed thinking budget, set through `extra_body`, is spent out of
    /// `max_tokens`, and the API refuses a request whose `max_tokens` is
    /// not larger than the budget. So a request's limit is not lowered into
    /// the budget: the budget and [`ANSWER_BEYOND_THINKING`] tokens for the
    /// answer are kept, up to the configured limit. A model that thinks
    /// adaptively has no budget to keep.
    fn reply_limit(&self, request: &ClientRequest<'_>, extra_body: &ExtraBody) -> u32 {
        let configured = self.config.max_tokens;
        let limit = request.reply_limit(configured);
        let budget = extra_body
            .as_object()
            .get("thinking")
            .and_then(|thinking| thinking.get("budget_tokens"))
            .and_then(serde_json::Value::as_u64)
            .and_then(|budget| u32::try_from(budget).ok());
        match budget {
            Some(budget) => limit
                .max(budget.saturating_add(ANSWER_BEYOND_THINKING))
                .min(configured),
            None => limit,
        }
    }

    /// Sends a request in either response mode. Beside the response comes
    /// what is needed to read it: what the reply answers, for the reasoning
    /// in it, and the tool call it stands for, if it does.
    ///
    /// The service can refuse two things for reasons it alone knows: the
    /// thinking of earlier replies, and a schema this client asks for in
    /// place of a forced call. The request then goes out once more without
    /// the one it refused.
    async fn send(
        &self,
        request: ClientRequest<'_>,
        stream: bool,
    ) -> Result<(reqwest::Response, thinking::Asked, Option<answer::Answer>), LLMError> {
        let mut without = Without::default();
        let mut refused = None;
        // Each pass leaves out one thing more, so there are three at most.
        loop {
            let (body, mut asked, answer) = self.request_body(request, stream, without)?;
            let error = match self.post(&body).await {
                Ok(response) => {
                    asked.refused = refused;
                    return Ok((response, asked, answer));
                }
                Err(error) => error,
            };
            let thought = thinking::refused(&error).filter(|_| thinking::any_in(&body.messages));
            if let Some(thought) = thought {
                refused = Some(thought.to_string());
                without.thinking = true;
            } else if answer.is_some() && answer::too_complex(&error) {
                without.schema = true;
            } else {
                return Err(error);
            }
        }
    }

    /// Posts `body`, and reads what the service says when it refuses it.
    async fn post(&self, body: &MessagesRequest) -> Result<reqwest::Response, LLMError> {
        let response = self
            .client
            .post(self.config.messages_endpoint())
            .header("x-api-key", &self.config.api_key)
            .header("anthropic-version", &self.config.api_version)
            .header("content-type", "application/json")
            .json(body)
            .send()
            .await
            .map_err(|e| no_response(&e, self.config.timeout))?;
        if response.status().is_success() {
            Ok(response)
        } else {
            Err(self.parse_error_response(response).await)
        }
    }

    /// Sends a messages request to the Anthropic API (non-streaming).
    ///
    /// # Arguments
    ///
    /// * `messages` - The conversation messages
    /// * `tools` - Optional tool definitions
    ///
    /// # Returns
    ///
    /// The API response with generated content.
    ///
    /// # Errors
    ///
    /// Returns an error if the request fails or the API returns an error.
    pub async fn send_messages(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
        sampling: Option<&SamplingParams>,
        tool_choice: Option<&ToolChoice>,
    ) -> Result<MessagesResponse, LLMError> {
        self.messages(request_of(messages, tools, sampling, tool_choice))
            .await
            .map(|(response, _)| response)
    }

    /// Sends one request and reads the whole reply.
    async fn messages(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<(MessagesResponse, thinking::Asked), LLMError> {
        let (response, asked, answer) = self.send(request, false).await?;
        let mut response = response.json::<MessagesResponse>().await.map_err(|e| {
            not_read(&e, self.config.timeout, |e| {
                LLMError::parse_error(format!("failed to parse response: {e}"))
            })
        })?;
        if response.stop_reason.as_deref() == Some(answer::SCHEMA_ENFORCEMENT_FAILED) {
            // No part of such a reply is to be used.
            response.content.clear();
        } else if let Some(answer) = answer {
            answer.read(&mut response);
        }
        Ok((response, asked))
    }

    /// Sends a streaming messages request to the Anthropic API.
    ///
    /// # Arguments
    ///
    /// * `messages` - The conversation messages
    /// * `tools` - Optional tool definitions
    ///
    /// # Returns
    ///
    /// A stream of SSE events.
    ///
    /// # Errors
    ///
    /// Returns an error if the request fails.
    pub async fn send_messages_streaming(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
        sampling: Option<&SamplingParams>,
        tool_choice: Option<&ToolChoice>,
    ) -> Result<impl futures::Stream<Item = Result<StreamEvent, LLMError>>, LLMError> {
        self.messages_streaming(request_of(messages, tools, sampling, tool_choice))
            .await
            .map(|(stream, _)| stream)
    }

    /// Sends one request and reads the reply as it is written.
    async fn messages_streaming(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<
        (
            impl futures::Stream<Item = Result<StreamEvent, LLMError>>,
            thinking::Asked,
        ),
        LLMError,
    > {
        let (response, asked, answer) = self.send(request, true).await?;

        // Chunk boundaries can split an SSE line (or a UTF-8 character)
        // anywhere, so reassemble complete lines before parsing.
        let stream = crate::sse::lines(response.bytes_stream(), self.config.timeout)
            .map(|result| result.and_then(|lines| Self::parse_sse_events(&lines.join("\n"))));

        // Flatten the nested stream
        let events = stream.flat_map(|result| {
            futures::stream::iter(match result {
                Ok(events) => events.into_iter().map(Ok).collect::<Vec<_>>(),
                Err(e) => vec![Err(e)],
            })
        });
        Ok((answer::read_stream(answer, events), asked))
    }

    /// Converts internal messages to API format.
    ///
    /// The history is structurally repaired first (see
    /// [`crate::sanitize_history`]), so this only has the wire format to worry
    /// about. Two Anthropic rules shape what follows:
    ///
    /// - A text block must be non-empty, so a tool-calling turn with no
    ///   preamble contributes only its `tool_use` blocks.
    /// - Tool results are `user` messages, and every result answering one
    ///   assistant turn must ride in a *single* user message. Adjacent
    ///   same-role messages are therefore coalesced rather than pushed
    ///   individually.
    ///
    /// Claude's own thinking stands where it stood in the reply it came
    /// with. The last value names those messages, for [`thinking::settle`].
    fn convert_messages(
        &self,
        messages: &[Message],
    ) -> (Option<String>, Vec<ApiMessage>, Vec<thinking::Returned>) {
        let messages = crate::sanitize::sanitize_history(messages);
        let mut system = None;
        let mut api_messages: Vec<ApiMessage> = Vec::new();
        let mut returned = Vec::new();

        for msg in &messages {
            match msg.role {
                MessageRole::System => {
                    system = Some(msg.content.to_text().into_owned());
                }
                MessageRole::User => {
                    push_or_coalesce(&mut api_messages, "user", user_content(&msg.content));
                }
                MessageRole::Assistant => {
                    // Thinking is left out where the reply joins one
                    // already there: the two were never one reply.
                    let joins = api_messages
                        .last()
                        .is_some_and(|last| last.role == "assistant");
                    let state = msg
                        .reasoning_state
                        .as_ref()
                        .filter(|state| state.provider == ANTHROPIC_ORIGIN);
                    let whole = state
                        .filter(|_| !joins)
                        .and_then(|state| thinking::laid_out(msg, state));
                    if let Some(state) = state {
                        let place = api_messages.len() - usize::from(joins);
                        let kept = whole.is_some();
                        returned.push(thinking::Returned::new(place, state, kept));
                    }
                    let content = match (whole, &msg.tool_calls) {
                        (Some(blocks), _) => ApiContent::Blocks(blocks),
                        (None, Some(tool_calls)) => {
                            let mut blocks = Vec::with_capacity(tool_calls.len() + 1);
                            // An empty text block is rejected outright, and a
                            // tool call with no preamble text is the common
                            // case.
                            if !msg.content.is_blank() {
                                blocks.push(ContentBlock::text(msg.content.to_text()));
                            }
                            blocks.extend(tool_calls.iter().map(ContentBlock::tool_use));
                            ApiContent::Blocks(blocks)
                        }
                        (None, None) => ApiContent::Text(msg.content.to_text().into_owned()),
                    };
                    push_or_coalesce(&mut api_messages, "assistant", content);
                }
                MessageRole::Tool => {
                    if let Some(tool_call_id) = &msg.tool_call_id {
                        push_or_coalesce(
                            &mut api_messages,
                            "user",
                            ApiContent::Blocks(vec![ContentBlock::ToolResult {
                                tool_use_id: tool_call_id.clone(),
                                content: if msg.content.has_images() {
                                    ToolResultContent::Blocks(content_blocks(&msg.content))
                                } else {
                                    ToolResultContent::Text(msg.content.to_text().into_owned())
                                },
                                cache_control: None,
                            }]),
                        );
                    }
                }
            }
        }

        (system, api_messages, returned)
    }

    /// Converts tool definitions to API format.
    fn convert_tools(&self, tools: &[ToolDefinition]) -> Vec<ApiTool> {
        tools
            .iter()
            .map(|t| ApiTool {
                name: t.name.clone(),
                description: t.description.clone(),
                input_schema: t.input_schema.clone(),
                cache_control: None,
            })
            .collect()
    }

    /// Parses an error response from the API.
    async fn parse_error_response(&self, response: reqwest::Response) -> LLMError {
        let status = response.status();
        let retry_after = response
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(60);

        let error_body = response.text().await.unwrap_or_default();
        let error_body =
            crate::openai::without_key(&error_body, Some(self.config.api_key.as_str()));
        if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
            return too_many_requests(&error_body, Duration::from_secs(retry_after));
        }
        classify_error(status, &error_body, &self.config.model)
    }

    /// Parses SSE events from a text chunk.
    fn parse_sse_events(text: &str) -> Result<Vec<StreamEvent>, LLMError> {
        let mut events = Vec::new();

        for line in text.lines() {
            if let Some(data) = line.strip_prefix("data: ") {
                if data == "[DONE]" {
                    continue;
                }

                if let Ok(raw_event) = serde_json::from_str::<RawStreamEvent>(data) {
                    if let Some(event) = Self::convert_raw_event(raw_event)? {
                        events.push(event);
                    }
                }
            }
        }

        Ok(events)
    }

    /// Converts a raw SSE event to a typed event.
    fn convert_raw_event(raw: RawStreamEvent) -> Result<Option<StreamEvent>, LLMError> {
        match raw.event_type.as_str() {
            "message_start" => {
                let message = raw.message;
                let id = message
                    .as_ref()
                    .and_then(|m| m.get("id").and_then(|v| v.as_str().map(String::from)))
                    .unwrap_or_default();
                // A usage block that fails to parse is not worth failing the
                // whole stream over — degrade to "reported nothing".
                let usage = message
                    .and_then(|m| m.get("usage").cloned())
                    .and_then(|u| serde_json::from_value::<ApiUsage>(u).ok())
                    .unwrap_or_default();
                Ok(Some(StreamEvent::MessageStart { id, usage }))
            }
            "content_block_start" => {
                let block = raw.content_block.unwrap_or_default();
                let reasons = matches!(
                    block["type"].as_str(),
                    Some("thinking" | "redacted_thinking")
                );
                Ok(Some(StreamEvent::ContentBlockStart {
                    index: raw.index.unwrap_or(0),
                    block_type: block["type"].as_str().unwrap_or("text").to_owned(),
                    tool_id: block["id"].as_str().map(String::from),
                    tool_name: block["name"].as_str().map(String::from),
                    thinking: block["thinking"].as_str().map(String::from),
                    reasoning_block: reasons.then(|| block.clone()),
                }))
            }
            "content_block_delta" => {
                let delta = raw.delta.unwrap_or_default();
                Ok(Some(StreamEvent::ContentBlockDelta {
                    index: raw.index.unwrap_or(0),
                    delta_type: delta["type"].as_str().unwrap_or("text_delta").to_owned(),
                    text: delta["text"].as_str().map(String::from),
                    thinking: delta["thinking"].as_str().map(String::from),
                    signature: delta["signature"].as_str().map(String::from),
                    partial_json: delta["partial_json"].as_str().map(String::from),
                }))
            }
            "content_block_stop" => {
                let index = raw.index.unwrap_or(0);
                Ok(Some(StreamEvent::ContentBlockStop { index }))
            }
            "message_delta" => {
                let stop_reason = raw.delta.and_then(|d| {
                    d.get("stop_reason")
                        .and_then(|v| v.as_str().map(String::from))
                });
                Ok(Some(StreamEvent::MessageDelta {
                    stop_reason,
                    usage: raw.usage.unwrap_or_default(),
                }))
            }
            "message_stop" => Ok(Some(StreamEvent::MessageStop)),
            "ping" => Ok(Some(StreamEvent::Ping)),
            "error" => {
                let (error_type, message) = raw
                    .error
                    .map(|e| {
                        let error_type = e
                            .get("type")
                            .and_then(|v| v.as_str())
                            .unwrap_or("error")
                            .to_string();
                        let message = e
                            .get("message")
                            .and_then(|v| v.as_str())
                            .unwrap_or("Unknown error")
                            .to_string();
                        (error_type, message)
                    })
                    .unwrap_or(("error".to_string(), "Unknown error".to_string()));

                Ok(Some(StreamEvent::Error {
                    error_type,
                    message,
                }))
            }
            _ => Ok(None), // Ignore unknown event types
        }
    }

    /// Returns a reference to the configuration.
    #[must_use]
    pub fn config(&self) -> &ProviderConfig {
        &self.config
    }
}

/// What the service has just refused, so that the request goes out without
/// it.
#[derive(Debug, Clone, Copy, Default)]
struct Without {
    /// The thinking of earlier replies. Otherwise it goes back, where what
    /// came before it is unchanged.
    thinking: bool,
    /// The schema of a reply that stands for a forced call. A schema the
    /// caller asked for is never left out.
    schema: bool,
}

/// The parts of a request as [`ClientRequest`] carries them.
fn request_of<'a>(
    messages: &'a [Message],
    tools: Option<&'a [ToolDefinition]>,
    sampling: Option<&'a SamplingParams>,
    tool_choice: Option<&'a ToolChoice>,
) -> ClientRequest<'a> {
    let mut request = ClientRequest::new(messages);
    request.tools = tools;
    request.sampling = sampling;
    request.tool_choice = tool_choice;
    request
}

#[async_trait]
impl LLMClient for AnthropicClient {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        let (response, asked) = self.messages(request).await?;
        let stop_reason = response
            .stop_reason
            .as_ref()
            .map(|s| parse_stop_reason(s))
            .unwrap_or(StopReason::EndTurn);
        let mut reply = LLMClientResponse::new(extract_text_content(&response), stop_reason)
            .with_tool_calls(extract_tool_calls(&response))
            .with_usage(response.usage.to_usage());
        reply.reasoning = extract_reasoning(&response);
        reply.reasoning_state = thinking::Collected::of(&response.content).take(&asked);
        Ok(reply)
    }

    async fn send_streaming_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMEventStream, LLMError> {
        let (stream, asked) = self.messages_streaming(request).await?;
        Ok(Box::pin(convert_anthropic_stream(stream, asked)))
    }

    async fn model_limits(&self) -> Option<ModelLimits> {
        self.fetch_model_limits().await
    }

    async fn available_models(&self) -> Result<Option<Vec<ListedModel>>, LLMError> {
        self.fetch_models().await.map(Some)
    }

    fn provider_name(&self) -> &'static str {
        "anthropic"
    }
}

/// Converts Anthropic stream events to unified LLMStreamEvent.
///
/// Two things have to survive across events, so both ride in a [`StreamState`]
/// threaded through with `scan`:
///
/// - Usage arrives split across two events — `message_start` carries the input
///   and cache counts, `message_delta` the final output count — and is attached
///   to whichever terminal event closes the round.
/// - A `tool_use` block is announced, streamed as JSON fragments, then closed,
///   so a tool call is only whole at `content_block_stop`. So is thinking,
///   which goes out in one piece just before the end.
///
/// `asked` is what the reply answers.
fn convert_anthropic_stream(
    stream: impl futures::Stream<Item = Result<StreamEvent, LLMError>> + Send + 'static,
    asked: thinking::Asked,
) -> impl futures::Stream<Item = Result<LLMStreamEvent, LLMError>> + Send {
    stream
        .map(Some)
        // The source's end, for a reply that never said how it ended.
        .chain(futures::stream::iter([None]))
        .scan(StreamState::default(), move |state, result| {
            // Never yields `None`: the stream ends when the source does, not
            // when an event happens to carry nothing worth emitting.
            let event = match result {
                Some(result) => convert_one_event(state, result),
                None if state.over => None,
                None => Some(Err(match state.broken.take() {
                    Some(broken) => broken.error_without_an_end(),
                    None => LLMError::ended_early(),
                })),
            };
            state.over |= matches!(
                event,
                Some(Err(_) | Ok(LLMStreamEvent::End { .. } | LLMStreamEvent::Error { .. }))
            );
            let thought = match &event {
                // Nothing of a discarded reply is kept.
                Some(Ok(LLMStreamEvent::End {
                    stop_reason: StopReason::SchemaEnforcementFailed,
                    ..
                })) => None,
                Some(Ok(LLMStreamEvent::End { .. })) => state.reply.take(&asked),
                _ => None,
            };
            let events = thought
                .map(|state| Ok(LLMStreamEvent::ReasoningState { state }))
                .into_iter()
                .chain(event);
            futures::future::ready(Some(futures::stream::iter(events)))
        })
        .flatten()
}

/// Appends `content` to the last API message when it shares `role`, otherwise
/// starts a new message.
///
/// Anthropic requires alternating roles, and requires every tool result
/// answering one assistant turn to arrive in a single user message. Both fall
/// out of coalescing on the way in.
fn push_or_coalesce(messages: &mut Vec<ApiMessage>, role: &str, content: ApiContent) {
    if let Some(last) = messages.last_mut() {
        if last.role == role {
            append_content(&mut last.content, content);
            return;
        }
    }
    messages.push(ApiMessage {
        role: role.to_string(),
        content,
    });
}

/// Concatenates two content bodies, promoting plain text to a block list so
/// the two representations can be joined.
fn append_content(existing: &mut ApiContent, incoming: ApiContent) {
    let mut blocks = match std::mem::replace(existing, ApiContent::Blocks(Vec::new())) {
        ApiContent::Text(text) => vec![ContentBlock::text(text)],
        ApiContent::Blocks(blocks) => blocks,
    };

    match incoming {
        ApiContent::Text(text) => blocks.push(ContentBlock::text(text)),
        ApiContent::Blocks(incoming) => blocks.extend(incoming),
    }

    *existing = ApiContent::Blocks(blocks);
}

/// A `tool_use` content block being assembled across SSE deltas.
///
/// Anthropic announces the id and name in `content_block_start`, then streams
/// the arguments as a sequence of `input_json_delta` fragments that are only
/// valid JSON once concatenated.
#[derive(Debug, Clone)]
struct ToolBlock {
    id: String,
    name: String,
    /// Concatenated `partial_json` fragments. Empty for a tool taking no
    /// arguments, which Anthropic streams with no deltas at all.
    json: String,
}

/// State threaded through the SSE stream by [`Self::convert_stream`].
#[derive(Debug, Default)]
struct StreamState {
    /// Running usage total, folded from whichever events report it.
    usage: Usage,
    /// Tool blocks open right now, keyed by their content-block index.
    /// Anthropic may interleave blocks, so this cannot be a single slot.
    tools: std::collections::HashMap<usize, ToolBlock>,
    /// A call that did not parse. The end of the message says whether the
    /// token limit was the reason.
    broken: Option<BrokenCall>,
    /// Whether the end of the reply was passed on, or an error.
    over: bool,
    /// The parts of this reply, to send its thinking back in their midst.
    reply: thinking::Collected,
}

/// Folds one Anthropic event into the running stream state and maps it onto
/// the unified event type. Returns `None` for events with no unified
/// counterpart (pings, the boundaries of a text block).
fn convert_one_event(
    state: &mut StreamState,
    result: Result<StreamEvent, LLMError>,
) -> Option<Result<LLMStreamEvent, LLMError>> {
    let event = match result {
        Ok(event) => event,
        Err(e) => return Some(Err(e)),
    };

    match event {
        StreamEvent::MessageStart { id, usage } => {
            usage.apply_to(&mut state.usage);
            Some(Ok(LLMStreamEvent::Start { id }))
        }
        StreamEvent::ContentBlockStart {
            index,
            thinking,
            reasoning_block: Some(block),
            ..
        } => {
            state.reply.begin(index, block);
            thinking
                .filter(|text| !text.is_empty())
                .map(|text| Ok(LLMStreamEvent::Reasoning { text }))
        }
        StreamEvent::ContentBlockDelta {
            index,
            delta_type,
            thinking,
            ..
        } if delta_type == "thinking_delta" => {
            let text = thinking.filter(|text| !text.is_empty())?;
            state.reply.add(index, "thinking", &text);
            Some(Ok(LLMStreamEvent::Reasoning { text }))
        }
        StreamEvent::ContentBlockDelta {
            index,
            signature: Some(signature),
            ..
        } => {
            state.reply.add(index, "signature", &signature);
            None
        }
        StreamEvent::ContentBlockStart {
            index,
            block_type,
            tool_id,
            tool_name,
            ..
        } => {
            // Only `tool_use` blocks carry an id and a name; a text block
            // opens with neither and needs no state.
            if block_type == "tool_use" {
                if let (Some(id), Some(name)) = (tool_id, tool_name) {
                    state.tools.insert(
                        index,
                        ToolBlock {
                            id,
                            name,
                            json: String::new(),
                        },
                    );
                }
            }
            None
        }
        StreamEvent::ContentBlockDelta {
            index,
            delta_type,
            text,
            partial_json,
            ..
        } => {
            // An argument fragment belongs to the tool block at this index,
            // never to the caller's token stream.
            if let Some(fragment) = partial_json {
                if let Some(block) = state.tools.get_mut(&index) {
                    block.json.push_str(&fragment);
                }
                return None;
            }
            if delta_type != "text_delta" {
                return None;
            }
            let text = text?;
            state.reply.text(index, &text);
            Some(Ok(LLMStreamEvent::Token { text }))
        }
        StreamEvent::ContentBlockStop { index } => {
            state.reply.end(index);
            // The close of a tool block is the only point at which its
            // arguments are complete enough to parse.
            let block = state.tools.remove(&index)?;
            let arguments = if block.json.trim().is_empty() {
                serde_json::Value::Object(serde_json::Map::new())
            } else {
                match serde_json::from_str(&block.json) {
                    Ok(value) => value,
                    // Never fall back to empty arguments: that runs the tool
                    // with inputs the model did not ask for.
                    Err(why) => {
                        state
                            .broken
                            .get_or_insert_with(|| BrokenCall::new(&block.name, &block.json, why));
                        return None;
                    }
                }
            };
            let tool_call = ToolCall {
                id: block.id,
                name: block.name,
                arguments,
            };
            state.reply.tool_call(index, &tool_call);
            Some(Ok(LLMStreamEvent::ToolCall { tool_call }))
        }
        StreamEvent::MessageDelta { stop_reason, usage } => {
            usage.apply_to(&mut state.usage);
            let total = state.usage;
            let stop_reason = parse_stop_reason(&stop_reason?);
            if let Some(broken) = state.broken.take() {
                let reached_limit = stop_reason == StopReason::MaxTokens;
                return Some(Err(broken.error(reached_limit, total)));
            }
            Some(Ok(LLMStreamEvent::End {
                stop_reason,
                usage: total,
            }))
        }
        StreamEvent::MessageStop => Some(match state.broken.take() {
            Some(broken) => Err(broken.error(false, state.usage)),
            None => Ok(LLMStreamEvent::End {
                stop_reason: StopReason::EndTurn,
                usage: state.usage,
            }),
        }),
        StreamEvent::Error {
            error_type,
            message,
        } => Some(Ok(LLMStreamEvent::Error {
            error_type,
            message,
        })),
        StreamEvent::Ping => None,
    }
}

/// Converts an API stop reason string to our `StopReason` enum.
#[must_use]
pub fn parse_stop_reason(reason: &str) -> StopReason {
    match reason {
        "end_turn" => StopReason::EndTurn,
        "max_tokens" => StopReason::MaxTokens,
        "tool_use" => StopReason::ToolUse,
        "stop_sequence" => StopReason::StopSequence,
        answer::SCHEMA_ENFORCEMENT_FAILED => StopReason::SchemaEnforcementFailed,
        _ => StopReason::EndTurn,
    }
}

/// Extracts text content from a response.
#[must_use]
pub fn extract_text_content(response: &MessagesResponse) -> String {
    response
        .content
        .iter()
        .filter_map(|block| match block {
            ResponseContentBlock::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("")
}

/// Concatenate only the thinking text the provider chose to return.
fn extract_reasoning(response: &MessagesResponse) -> Option<String> {
    let reasoning: String = response
        .content
        .iter()
        .filter_map(|block| match block {
            ResponseContentBlock::Thinking { thinking, .. } => Some(thinking.as_str()),
            _ => None,
        })
        .collect();
    (!reasoning.is_empty()).then_some(reasoning)
}

/// Extracts tool calls from a response.
#[must_use]
pub fn extract_tool_calls(response: &MessagesResponse) -> Vec<ToolCall> {
    response
        .content
        .iter()
        .filter_map(|block| match block {
            ResponseContentBlock::ToolUse { id, name, input } => Some(ToolCall {
                id: id.clone(),
                name: name.clone(),
                arguments: input.clone(),
            }),
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::LLMErrorKind;
    use futures::FutureExt as _;

    fn tool_choice_body(choice: Option<&ToolChoice>) -> serde_json::Value {
        let request = MessagesRequest {
            model: "claude-test".to_string(),
            max_tokens: 16,
            system: None,
            messages: Vec::new(),
            tools: None,
            tool_choice: choice.map(ApiToolChoice::from),
            stream: false,
            temperature: None,
            top_k: None,
            top_p: None,
            stop_sequences: None,
            thinking: None,
            output_config: None,
            extra_body: ExtraBody::default(),
        };
        serde_json::to_value(&request).unwrap()
    }

    /// The `max_tokens` a client configured with `config` sends for `request`.
    fn wire_limit(config: ProviderConfig, request: ClientRequest<'_>) -> serde_json::Value {
        let client = AnthropicClient::new(config).unwrap();
        let (body, ..) = client
            .request_body(request, false, Without::default())
            .unwrap();
        serde_json::to_value(&body).unwrap()["max_tokens"].clone()
    }

    #[test]
    fn a_requests_own_reply_limit_goes_on_the_wire_when_it_is_the_smaller() {
        let config = || ProviderConfig::anthropic("key").with_max_tokens(4_096);

        assert_eq!(wire_limit(config(), ClientRequest::new(&[])), 4_096);
        assert_eq!(
            wire_limit(config(), ClientRequest::new(&[]).max_tokens(4_095)),
            4_095
        );
        assert_eq!(
            wire_limit(config(), ClientRequest::new(&[]).max_tokens(4_097)),
            4_096
        );
    }

    #[test]
    fn a_reply_limit_is_not_lowered_into_a_thinking_budget() {
        // The API refuses `max_tokens` at or under `thinking.budget_tokens`.
        let thinking = |budget: u32| {
            ProviderConfig::anthropic("key")
                .with_max_tokens(16_000)
                .with_extra_body(serde_json::json!({
                    "thinking": {"type": "enabled", "budget_tokens": budget},
                }))
                .unwrap()
        };
        let lowered =
            |budget, limit| wire_limit(thinking(budget), ClientRequest::new(&[]).max_tokens(limit));

        // Above the budget and room for an answer, the limit stands.
        assert_eq!(lowered(10_000, 12_000), 12_000);
        // Below, the budget and an answer are kept.
        assert_eq!(lowered(10_000, 8_000), 11_024);
        assert_eq!(lowered(10_000, 10_000), 11_024);
        // Never above what the provider is configured for.
        assert_eq!(lowered(15_500, 8_000), 16_000);
        // Without a request limit nothing changes.
        assert_eq!(
            wire_limit(thinking(10_000), ClientRequest::new(&[])),
            16_000
        );

        // A budget set for one request counts the same way.
        let per_request = SamplingParams::new()
            .with_extra_body(serde_json::json!({
                "thinking": {"type": "enabled", "budget_tokens": 6_000},
            }))
            .unwrap();
        let plain = ProviderConfig::anthropic("key").with_max_tokens(16_000);
        assert_eq!(
            wire_limit(
                plain,
                ClientRequest::new(&[])
                    .sampling(&per_request)
                    .max_tokens(2_048)
            ),
            7_024
        );

        // Thinking with no fixed budget takes nothing out of the limit.
        let adaptive = ProviderConfig::anthropic("key")
            .with_max_tokens(16_000)
            .with_extra_body(serde_json::json!({"thinking": {"type": "adaptive"}}))
            .unwrap();
        assert_eq!(
            wire_limit(adaptive, ClientRequest::new(&[]).max_tokens(2_048)),
            2_048
        );
    }

    #[test]
    fn a_refused_key_is_a_credentials_problem_whatever_the_body_says() {
        use reqwest::StatusCode;
        let cases = [
            (
                StatusCode::UNAUTHORIZED,
                r#"{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}"#,
            ),
            // A gateway in front of the API, answering in its own words.
            (
                StatusCode::UNAUTHORIZED,
                r#"{"type":"error","error":{"type":"invalid_request_error","message":"key not recognised"}}"#,
            ),
            (StatusCode::UNAUTHORIZED, "Unauthorized"),
            (StatusCode::UNAUTHORIZED, ""),
        ];

        for (status, body) in cases {
            let error = classify_error(status, body, "claude-test");
            assert!(
                matches!(error.kind, LLMErrorKind::AuthenticationFailed { .. }),
                "{status} {body}: {error}"
            );
        }
    }

    #[test]
    fn an_anthropic_account_with_nothing_left_to_spend_is_not_waited_out() {
        // From https://platform.claude.com/docs/en/api/rate-limits, and what
        // the API answers an account without credit.
        let cap = r#"{"type":"error","error":{"type":"rate_limit_error","message":"You have reached your API usage limits: your organization has crossed its monthly API usage threshold, set based on your organization's API tier. You will regain access on 2026-09-01 at 00:00 UTC.","details":{"error_code":"enforced_spend_limit_reached"}},"request_id":"req_018EeWyXxfu5pfWkrYcMdjWG"}"#;
        let own_limit = r#"{"type":"error","error":{"type":"invalid_request_error","message":"You have reached your specified API usage limits. You will regain access on 2026-09-01 at 00:00 UTC."}}"#;
        let no_credit = r#"{"type":"error","error":{"type":"invalid_request_error","message":"Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing to upgrade or purchase credits."}}"#;
        let bad = reqwest::StatusCode::BAD_REQUEST;
        for error in [
            too_many_requests(cap, Duration::from_secs(60)),
            classify_error(bad, own_limit, "claude-test"),
            classify_error(bad, no_credit, "claude-test"),
        ] {
            assert!(
                matches!(error.kind, LLMErrorKind::QuotaExhausted { .. }),
                "{error}"
            );
            assert!(!error.is_retriable(), "{error}");
        }

        for limited in [
            r#"{"type":"error","error":{"type":"rate_limit_error","message":"Number of request tokens has exceeded your per-minute rate limit"}}"#,
            r#"{"type":"error","error":{"type":"rate_limit_error","message":"later","details":{"error_code":"schema_compilation_rate_limit_exceeded"}}}"#,
            "",
        ] {
            let error = too_many_requests(limited, Duration::from_secs(7));
            assert_eq!(error.retry_after(), Some(Duration::from_secs(7)), "{error}");
        }
    }

    #[test]
    fn details_of_any_shape_leave_the_message_readable() {
        for details in [
            "null",
            r#""why""#,
            r#"["why"]"#,
            r#"{"error_code":7}"#,
            r#"{"other":true}"#,
        ] {
            let body = format!(
                r#"{{"error":{{"type":"invalid_request_error","message":"bad field","details":{details}}}}}"#
            );
            let error = classify_error(reqwest::StatusCode::BAD_REQUEST, &body, "claude-test");
            assert!(
                matches!(error.kind, LLMErrorKind::InvalidRequest { ref reason } if reason == "bad field"),
                "{details}: {error}"
            );
            let limited = too_many_requests(&body, Duration::from_secs(7));
            assert_eq!(limited.retry_after(), Some(Duration::from_secs(7)));
        }
    }

    #[test]
    fn other_anthropic_failures_keep_their_own_kind() {
        use reqwest::StatusCode;

        let invalid = classify_error(
            StatusCode::BAD_REQUEST,
            r#"{"type":"error","error":{"type":"invalid_request_error","message":"max_tokens: too large"}}"#,
            "claude-test",
        );
        assert!(
            matches!(invalid.kind, LLMErrorKind::InvalidRequest { .. }),
            "{invalid}"
        );

        let overloaded = classify_error(
            StatusCode::from_u16(529).expect("a valid status"),
            r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
            "claude-test",
        );
        assert!(
            matches!(overloaded.kind, LLMErrorKind::ModelOverloaded { ref model } if model == "claude-test"),
            "{overloaded}"
        );

        let forbidden = classify_error(
            StatusCode::FORBIDDEN,
            r#"{"type":"error","error":{"type":"permission_error","message":"no access"}}"#,
            "claude-test",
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
    fn anthropic_tool_choice_auto_serializes_as_typed_object() {
        let body = tool_choice_body(Some(&ToolChoice::Auto));
        assert_eq!(body["tool_choice"], serde_json::json!({"type": "auto"}));
    }

    #[test]
    fn anthropic_tool_choice_any_serializes_as_typed_object() {
        let body = tool_choice_body(Some(&ToolChoice::Any));
        assert_eq!(body["tool_choice"], serde_json::json!({"type": "any"}));
    }

    #[test]
    fn anthropic_tool_choice_named_tool_serializes_with_name() {
        let body = tool_choice_body(Some(&ToolChoice::Tool("structured_output".to_string())));
        assert_eq!(
            body["tool_choice"],
            serde_json::json!({"type": "tool", "name": "structured_output"})
        );
    }

    #[test]
    fn anthropic_tool_choice_none_serializes_as_typed_object() {
        let body = tool_choice_body(Some(&ToolChoice::None));
        assert_eq!(body["tool_choice"], serde_json::json!({"type": "none"}));
    }

    #[test]
    fn anthropic_tool_choice_absent_omits_the_key() {
        let body = tool_choice_body(None);
        assert!(
            body.get("tool_choice").is_none(),
            "tool_choice must not appear in the body when unset: {body}"
        );
    }

    #[test]
    fn parse_stop_reason_end_turn() {
        assert_eq!(parse_stop_reason("end_turn"), StopReason::EndTurn);
    }

    #[test]
    fn parse_stop_reason_max_tokens() {
        assert_eq!(parse_stop_reason("max_tokens"), StopReason::MaxTokens);
    }

    #[test]
    fn parse_stop_reason_tool_use() {
        assert_eq!(parse_stop_reason("tool_use"), StopReason::ToolUse);
    }

    #[test]
    fn parse_stop_reason_unknown_defaults_to_end_turn() {
        assert_eq!(parse_stop_reason("unknown"), StopReason::EndTurn);
    }

    #[test]
    fn convert_messages_extracts_system() {
        let config = ProviderConfig::new("test-key");
        let client = AnthropicClient::new(config).unwrap();

        let messages = vec![Message::system("You are helpful"), Message::user("Hello")];

        let (system, api_messages, _) = client.convert_messages(&messages);

        assert_eq!(system, Some("You are helpful".to_string()));
        assert_eq!(api_messages.len(), 1);
        assert_eq!(api_messages[0].role, "user");
    }

    #[test]
    fn tool_call_with_no_preamble_emits_no_empty_text_block() {
        let config = ProviderConfig::new("test-key");
        let client = AnthropicClient::new(config).unwrap();

        let messages = vec![
            Message::user("search for rust"),
            Message::assistant_with_tools(
                "",
                vec![ToolCall {
                    id: "tc_1".to_string(),
                    name: "search".to_string(),
                    arguments: serde_json::json!({}),
                }],
            ),
            Message::tool("tc_1", "results"),
        ];

        let (_, api_messages, _) = client.convert_messages(&messages);
        let wire = serde_json::to_string(&api_messages).unwrap();

        assert!(
            !wire.contains(r#"{"type":"text","text":""}"#),
            "empty text block reached the wire: {wire}"
        );
        assert!(wire.contains("tool_use"));
    }

    #[test]
    fn a_request_without_tools_names_the_ones_its_history_called() {
        let client = AnthropicClient::new(ProviderConfig::new("test-key")).unwrap();
        let call = |id: &str, name: &str| ToolCall {
            id: id.to_string(),
            name: name.to_string(),
            arguments: serde_json::json!({}),
        };
        let messages = [
            Message::user("look around"),
            Message::assistant_with_tools("", vec![call("1", "glob"), call("2", "read_file")]),
            Message::tool("1", "a.rs"),
            Message::tool("2", "fn main() {}"),
            Message::assistant_with_tools("", vec![call("3", "glob")]),
            Message::tool("3", "b.rs"),
            Message::user("and now?"),
        ];
        let sent = |messages: &[Message], tools: Option<&[ToolDefinition]>| {
            let request = request_of(messages, tools, None, None);
            let (body, ..) = client
                .request_body(request, false, Without::default())
                .unwrap();
            serde_json::to_value(&body).unwrap()
        };

        for none in [None, Some(&[][..])] {
            let body = sent(&messages, none);
            let tools = body["tools"].as_array().unwrap();
            let names: Vec<_> = tools.iter().map(|tool| &tool["name"]).collect();
            assert_eq!(names, ["glob", "read_file"]);
            assert_eq!(body["tool_choice"], serde_json::json!({ "type": "none" }));
        }

        // Nothing is added where nothing was called, or where the request
        // has tools of its own.
        let body = sent(&messages[..1], None);
        assert!(body.get("tools").is_none() && body.get("tool_choice").is_none());
        let own = [ToolDefinition {
            name: "bash".to_string(),
            description: "Runs a command".to_string(),
            input_schema: serde_json::json!({ "type": "object" }),
            idempotent: false,
            parallel: false,
        }];
        let body = sent(&messages, Some(&own));
        assert_eq!(body["tools"].as_array().unwrap().len(), 1);
        assert!(body.get("tool_choice").is_none());
    }

    #[test]
    fn parallel_tool_results_ride_in_one_user_message() {
        let config = ProviderConfig::new("test-key");
        let client = AnthropicClient::new(config).unwrap();

        let calls = vec![
            ToolCall {
                id: "tc_1".to_string(),
                name: "search".to_string(),
                arguments: serde_json::json!({}),
            },
            ToolCall {
                id: "tc_2".to_string(),
                name: "search".to_string(),
                arguments: serde_json::json!({}),
            },
        ];
        let messages = vec![
            Message::user("search twice"),
            Message::assistant_with_tools("on it", calls),
            Message::tool("tc_1", "first"),
            Message::tool("tc_2", "second"),
        ];

        let (_, api_messages, _) = client.convert_messages(&messages);

        assert_eq!(api_messages.len(), 3);
        assert_eq!(api_messages[2].role, "user");
        let ApiContent::Blocks(blocks) = &api_messages[2].content else {
            panic!("tool results must serialize as blocks")
        };
        assert_eq!(blocks.len(), 2);
    }

    #[test]
    fn roles_never_repeat_on_the_wire() {
        let config = ProviderConfig::new("test-key");
        let client = AnthropicClient::new(config).unwrap();

        let messages = vec![
            Message::user("extract the data"),
            Message::user("record your answer"),
        ];

        let (_, api_messages, _) = client.convert_messages(&messages);

        assert_eq!(api_messages.len(), 1);
        assert!(api_messages
            .windows(2)
            .all(|pair| pair[0].role != pair[1].role));
    }

    #[test]
    fn dangling_tool_call_never_reaches_the_wire() {
        let config = ProviderConfig::new("test-key");
        let client = AnthropicClient::new(config).unwrap();

        // The shape a turn leaves behind when it dies between issuing a call
        // and recording its result.
        let messages = vec![
            Message::user("search for rust"),
            Message::assistant_with_tools(
                "looking",
                vec![ToolCall {
                    id: "tc_1".to_string(),
                    name: "search".to_string(),
                    arguments: serde_json::json!({}),
                }],
            ),
            Message::user("never mind"),
        ];

        let (_, api_messages, _) = client.convert_messages(&messages);
        let wire = serde_json::to_string(&api_messages).unwrap();

        assert!(!wire.contains("tool_use"), "dangling call survived: {wire}");
    }

    #[test]
    fn streaming_reassembles_a_tool_call_from_json_fragments() {
        let events = events_from_sse(&[
            r#"data: {"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":10}}}"#,
            r#"data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"tc_1","name":"search"}}"#,
            r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"query\":"}}"#,
            r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"\"rust\"}"}}"#,
            r#"data: {"type":"content_block_stop","index":0}"#,
            r#"data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":5}}"#,
        ]);

        let tool_call = events
            .iter()
            .find_map(|event| match event {
                Ok(LLMStreamEvent::ToolCall { tool_call }) => Some(tool_call),
                _ => None,
            })
            .expect("the stream must yield the tool call it described");

        assert_eq!(tool_call.id, "tc_1");
        assert_eq!(tool_call.name, "search");
        assert_eq!(tool_call.arguments["query"], "rust");
    }

    #[test]
    fn streaming_tool_call_with_no_arguments_yields_an_empty_object() {
        let events = events_from_sse(&[
            r#"data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"tc_1","name":"now"}}"#,
            r#"data: {"type":"content_block_stop","index":0}"#,
        ]);

        let tool_call = events
            .iter()
            .find_map(|event| match event {
                Ok(LLMStreamEvent::ToolCall { tool_call }) => Some(tool_call),
                _ => None,
            })
            .expect("a tool taking no arguments still produces a call");

        assert_eq!(tool_call.arguments, serde_json::json!({}));
    }

    #[test]
    fn truncated_tool_arguments_error_rather_than_running_empty() {
        let events = events_from_sse(&[
            r#"data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"tc_1","name":"bash"}}"#,
            r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"command\":\"rm -"}}"#,
            r#"data: {"type":"content_block_stop","index":0}"#,
        ]);

        assert!(
            events.iter().any(Result::is_err),
            "a half-streamed argument list must not be rounded down to {{}}"
        );
        assert!(events
            .iter()
            .all(|event| !matches!(event, Ok(LLMStreamEvent::ToolCall { .. }))));
    }

    #[test]
    fn text_deltas_are_not_confused_with_tool_arguments() {
        let events = events_from_sse(&[
            r#"data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
            r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hello"}}"#,
            r#"data: {"type":"content_block_stop","index":0}"#,
        ]);

        let tokens: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                Ok(LLMStreamEvent::Token { text }) => Some(text.as_str()),
                _ => None,
            })
            .collect();

        assert_eq!(tokens, vec!["hello"]);
        assert!(events
            .iter()
            .all(|event| !matches!(event, Ok(LLMStreamEvent::ToolCall { .. }))));
    }

    #[test]
    fn convert_messages_handles_tool_calls() {
        let config = ProviderConfig::new("test-key");
        let client = AnthropicClient::new(config).unwrap();

        let tool_calls = vec![ToolCall {
            id: "tc_123".to_string(),
            name: "search".to_string(),
            arguments: serde_json::json!({"query": "rust"}),
        }];

        let messages = vec![
            Message::user("Search for rust"),
            Message::assistant_with_tools("I'll search for that.", tool_calls),
            Message::tool("tc_123", "Search results: ..."),
        ];

        let (_, api_messages, _) = client.convert_messages(&messages);

        assert_eq!(api_messages.len(), 3);
        assert_eq!(api_messages[0].role, "user");
        assert_eq!(api_messages[1].role, "assistant");
        assert_eq!(api_messages[2].role, "user"); // Tool results are user messages
    }

    #[test]
    fn convert_tools() {
        let config = ProviderConfig::new("test-key");
        let client = AnthropicClient::new(config).unwrap();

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
        assert_eq!(api_tools[0].name, "calculator");
    }

    #[test]
    fn parse_sse_events_text_delta() {
        let text = r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}"#;

        let events = AnthropicClient::parse_sse_events(text).unwrap();

        assert_eq!(events.len(), 1);
        match &events[0] {
            StreamEvent::ContentBlockDelta {
                index,
                delta_type,
                text,
                ..
            } => {
                assert_eq!(*index, 0);
                assert_eq!(delta_type, "text_delta");
                assert_eq!(text, &Some("Hello".to_string()));
            }
            _ => panic!("Expected ContentBlockDelta"),
        }
    }

    #[test]
    fn parse_sse_events_message_stop() {
        let text = r#"data: {"type":"message_stop"}"#;

        let events = AnthropicClient::parse_sse_events(text).unwrap();

        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], StreamEvent::MessageStop));
    }

    // -------------------------------------------------------------------
    // Usage extraction
    //
    // Wire shapes below are the documented Anthropic SSE payloads. The one
    // that is easy to get wrong: on `message_delta`, `usage` is a **sibling**
    // of `delta`, not a field inside it.
    // -------------------------------------------------------------------

    /// Runs a scripted set of SSE lines through the same conversion the
    /// client uses, returning the usage attached to the terminal event.
    fn usage_from_sse(lines: &[&str]) -> Usage {
        let mut ended = None;

        for event in events_from_sse(lines) {
            if let Ok(LLMStreamEvent::End { usage, .. }) = event {
                ended = Some(usage);
            }
        }

        ended.expect("the scripted stream must produce a terminal event")
    }

    /// The one error that a call with half its arguments comes to, when the
    /// message goes on with `rest`.
    fn error_of_half_a_call(rest: &[&str]) -> (String, Option<Usage>) {
        let half = [
            r#"data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"bash","input":{}}}"#,
            r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"command\":\"ec"}}"#,
            r#"data: {"type":"content_block_stop","index":0}"#,
        ];
        let read = events_from_sse(&[&half[..], rest].concat());
        let [Err(error)] = &read[..] else {
            panic!("one error and nothing else: {read:?}");
        };
        let LLMErrorKind::BrokenToolCall { call, usage, .. } = &error.kind else {
            panic!("{error:?}");
        };
        assert_eq!(call.arguments, r#"{"command":"ec"#);
        (error.to_string(), *usage)
    }

    #[test]
    fn a_call_that_was_cut_off_says_whether_the_token_limit_did_it() {
        let end = |reason: &str| {
            format!(
                r#"data: {{"type":"message_delta","delta":{{"stop_reason":"{reason}"}},"usage":{{"output_tokens":8}}}}"#
            )
        };

        let (error, usage) = error_of_half_a_call(&[&end("max_tokens")]);
        assert_eq!(usage.expect("the reply ended").output_tokens, 8);
        assert!(crate::names_the_token_limit(&error), "{error}");
        assert!(crate::describes_model_tool_fault(&error), "{error}");

        // Without the end of the reply nobody knows what it costs.
        for (rest, ended) in [(&[end("tool_use").as_str()][..], true), (&[], false)] {
            let (error, usage) = error_of_half_a_call(rest);
            assert_eq!(usage.is_some(), ended);
            assert!(!crate::names_the_token_limit(&error), "{error}");
            assert!(crate::describes_model_tool_fault(&error), "{error}");
        }
    }

    /// Runs a scripted set of SSE lines through the same conversion the
    /// client uses, returning every unified event it produced.
    fn events_from_sse(lines: &[&str]) -> Vec<Result<LLMStreamEvent, LLMError>> {
        let events: Vec<_> = lines
            .iter()
            .flat_map(|line| AnthropicClient::parse_sse_events(line).unwrap())
            .map(Ok)
            .collect();
        let asked = thinking::Asked {
            fingerprint: 0,
            refused: None,
        };
        convert_anthropic_stream(futures::stream::iter(events), asked)
            .collect()
            .now_or_never()
            .expect("every event is there already")
    }

    #[test]
    fn message_start_carries_input_and_cache_tokens() {
        let usage = usage_from_sse(&[
            r#"data: {"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":25,"output_tokens":1,"cache_read_input_tokens":100,"cache_creation_input_tokens":40}}}"#,
            r#"data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":15}}"#,
        ]);

        assert_eq!(usage.input_tokens, 25);
        assert_eq!(usage.cache_read_tokens, 100);
        assert_eq!(usage.cache_creation_tokens, 40);
    }

    #[test]
    fn message_delta_output_tokens_replace_the_provisional_count() {
        // message_start reports output_tokens=1 as a placeholder; the final
        // figure on message_delta is cumulative, so it must overwrite rather
        // than add — 15, never 16.
        let usage = usage_from_sse(&[
            r#"data: {"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":25,"output_tokens":1}}}"#,
            r#"data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":15}}"#,
        ]);

        assert_eq!(usage.output_tokens, 15);
    }

    #[test]
    fn message_delta_usage_is_read_from_the_event_not_the_delta() {
        // A parser that looked inside `delta` would report 0 here.
        let usage = usage_from_sse(&[
            r#"data: {"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":7}}}"#,
            r#"data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":99}}"#,
        ]);

        assert_eq!(usage.output_tokens, 99);
    }

    #[test]
    fn absent_cache_fields_default_to_zero() {
        let usage = usage_from_sse(&[
            r#"data: {"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":25,"output_tokens":1}}}"#,
            r#"data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":15}}"#,
        ]);

        assert_eq!(usage.cache_read_tokens, 0);
        assert_eq!(usage.cache_creation_tokens, 0);
    }

    #[test]
    fn a_stream_with_no_usage_at_all_degrades_to_default() {
        let usage = usage_from_sse(&[
            r#"data: {"type":"message_start","message":{"id":"msg_1"}}"#,
            r#"data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}"#,
        ]);

        assert_eq!(usage, Usage::default());
    }

    #[test]
    fn unknown_usage_fields_do_not_fail_deserialization() {
        // Forward compatibility: a new counter must not break the round.
        let usage = usage_from_sse(&[
            r#"data: {"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":5,"some_future_counter":123}}}"#,
            r#"data: {"type":"message_stop"}"#,
        ]);

        assert_eq!(usage.input_tokens, 5);
    }

    #[test]
    fn message_stop_closes_the_round_with_the_accumulated_usage() {
        let usage = usage_from_sse(&[
            r#"data: {"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":11,"output_tokens":2}}}"#,
            r#"data: {"type":"message_stop"}"#,
        ]);

        assert_eq!(usage.input_tokens, 11);
        assert_eq!(usage.output_tokens, 2);
    }

    #[test]
    fn non_streaming_usage_converts_from_the_wire_shape() {
        let api = ApiUsage {
            input_tokens: Some(3),
            output_tokens: Some(4),
            output_tokens_details: Some(OutputTokensDetails {
                thinking_tokens: Some(2),
            }),
            cache_read_input_tokens: Some(5),
            cache_creation_input_tokens: Some(6),
        };

        assert_eq!(
            api.to_usage(),
            Usage {
                input_tokens: 3,
                output_tokens: 4,
                reasoning_tokens: 2,
                cache_read_tokens: 5,
                cache_creation_tokens: 6,
            }
        );
    }

    #[test]
    fn parse_sse_events_done_marker() {
        let text = "data: [DONE]";

        let events = AnthropicClient::parse_sse_events(text).unwrap();

        assert!(events.is_empty());
    }

    #[test]
    fn parse_sse_events_ping() {
        let text = r#"data: {"type":"ping"}"#;

        let events = AnthropicClient::parse_sse_events(text).unwrap();

        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], StreamEvent::Ping));
    }

    #[test]
    fn extract_text_content_from_response() {
        let response = MessagesResponse {
            id: "msg_123".to_string(),
            model: "claude-3-sonnet".to_string(),
            stop_reason: Some("end_turn".to_string()),
            content: vec![
                ResponseContentBlock::Text {
                    text: "Hello ".to_string(),
                },
                ResponseContentBlock::Text {
                    text: "World".to_string(),
                },
            ],
            usage: ApiUsage {
                input_tokens: Some(10),
                output_tokens: Some(5),
                ..ApiUsage::default()
            },
        };

        assert_eq!(extract_text_content(&response), "Hello World");
    }

    #[test]
    fn extract_tool_calls_from_response() {
        let response = MessagesResponse {
            id: "msg_123".to_string(),
            model: "claude-3-sonnet".to_string(),
            stop_reason: Some("tool_use".to_string()),
            content: vec![
                ResponseContentBlock::Text {
                    text: "I'll use a tool".to_string(),
                },
                ResponseContentBlock::ToolUse {
                    id: "tc_456".to_string(),
                    name: "search".to_string(),
                    input: serde_json::json!({"query": "rust"}),
                },
            ],
            usage: ApiUsage {
                input_tokens: Some(10),
                output_tokens: Some(5),
                ..ApiUsage::default()
            },
        };

        let tool_calls = extract_tool_calls(&response);

        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].id, "tc_456");
        assert_eq!(tool_calls[0].name, "search");
    }

    #[test]
    fn anthropic_client_implements_llm_client() {
        let config = ProviderConfig::anthropic("test-key");
        let client = AnthropicClient::new(config).unwrap();
        let _boxed: Box<dyn LLMClient> = Box::new(client);
    }

    #[test]
    fn anthropic_client_provider_name() {
        let config = ProviderConfig::anthropic("test-key");
        let client = AnthropicClient::new(config).unwrap();
        assert_eq!(client.provider_name(), "anthropic");
    }
}
