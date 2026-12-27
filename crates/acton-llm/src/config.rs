//! LLM provider configuration.
//!
//! Provider settings and policies for applications that manage dispatch.

use crate::{ExtraBody, LLMError, OpenAiApi};
use serde::{Deserialize, Serialize};
use std::time::Duration;

/// The type of LLM provider to use.
///
/// More kinds may be added, so a `match` on this type needs a wildcard arm.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ProviderType {
    /// Anthropic Claude API
    #[default]
    Anthropic,
    /// OpenAI-compatible API (vLLM, llama.cpp, LM Studio, LocalAI, and
    /// Ollama's `/v1`)
    OpenAI {
        /// Base URL for the API (e.g., "http://localhost:8080/v1")
        base_url: String,
    },
    /// Ollama's own API, `/api/chat`.
    ///
    /// Unlike Ollama's OpenAI-compatible `/v1`, it lets a request say how
    /// large a context window the model is loaded with, which `/v1` leaves
    /// at the server's default of 4096 tokens on most machines.
    Ollama {
        /// The server's address, without a path (e.g.,
        /// "http://localhost:11434"). A trailing `/v1` or `/api` is dropped.
        base_url: String,
    },
    /// A client the application supplies itself, as an implementation of
    /// [`LLMClient`](crate::LLMClient).
    ///
    /// The configuration then describes everything around the client (the
    /// model name reported in usage and records, rate limits, retries, the
    /// circuit breaker, failover) while the client decides how a request
    /// reaches a model. [`build_client`](crate::build_client) cannot build
    /// one and says so.
    Custom,
    /// OpenAI's Responses API, paid for by the ChatGPT plan of a person who
    /// signed in with ChatGPT.
    ///
    /// This is OpenAI's route for open-source apps that run on the person's
    /// own machine. A paid or remotely hosted product is not covered by it
    /// and needs its own agreement with OpenAI.
    ///
    /// There is no API key: each request carries an access token from the
    /// person's sign-in, which the application supplies as an
    /// [`AccessTokens`](crate::AccessTokens) source to
    /// [`ResponsesClient::new`](crate::ResponsesClient::new).
    /// [`build_client`](crate::build_client) cannot build one and says so.
    ChatGptPlan {
        /// Base URL for the API, `https://api.openai.com/v1`.
        base_url: String,
    },
}

impl ProviderType {
    /// Whether this is a person's ChatGPT plan, which is reached with a
    /// sign-in instead of an API key.
    #[must_use]
    pub const fn is_chatgpt_plan(&self) -> bool {
        matches!(self, Self::ChatGptPlan { .. })
    }

    /// Creates an OpenAI-compatible provider with the given base URL.
    #[must_use]
    pub fn openai_compatible(base_url: impl Into<String>) -> Self {
        Self::OpenAI {
            base_url: base_url.into(),
        }
    }

    /// Ollama's own API on this machine, at `http://localhost:11434`.
    ///
    /// To reach Ollama through its OpenAI-compatible endpoint instead, use
    /// [`openai_compatible`](Self::openai_compatible) with
    /// `http://localhost:11434/v1`.
    #[must_use]
    pub fn ollama() -> Self {
        Self::ollama_at(OLLAMA_LOCAL_URL)
    }

    /// Ollama's own API at `base_url`.
    ///
    /// The address is the server's, with no path. One that ends in `/v1`
    /// or `/api`, as a configuration written for the OpenAI-compatible
    /// endpoint does, has that ending dropped.
    #[must_use]
    pub fn ollama_at(base_url: impl AsRef<str>) -> Self {
        Self::Ollama {
            base_url: ollama_root(base_url.as_ref()).to_string(),
        }
    }
}

/// Where Ollama listens on the machine it runs on.
const OLLAMA_LOCAL_URL: &str = "http://localhost:11434";

/// An Ollama server's address without the path a client adds to it.
fn ollama_root(base_url: &str) -> &str {
    let root = base_url.trim().trim_end_matches('/');
    let root = root
        .strip_suffix("/v1")
        .or_else(|| root.strip_suffix("/api"))
        .unwrap_or(root);
    root.trim_end_matches('/')
}

impl ProviderType {
    /// Creates an OpenAI-compatible provider configured for OpenAI.
    #[must_use]
    pub fn openai() -> Self {
        Self::OpenAI {
            base_url: OPENAI_API_URL.to_string(),
        }
    }

    /// OpenAI's Responses API on a signed-in person's ChatGPT plan.
    #[must_use]
    pub fn chatgpt_plan() -> Self {
        Self::ChatGptPlan {
            base_url: OPENAI_API_URL.to_string(),
        }
    }
}

/// The name Claude's thinking goes by.
pub(crate) const ANTHROPIC_ORIGIN: &str = "anthropic";

/// The name reasoning from a ChatGPT plan goes by.
pub(crate) const CHATGPT_ORIGIN: &str = "chatgpt";

/// The name reasoning from `model` at `base_url` goes by. An address can
/// hold a password or a key, and this name ends up in run records.
fn reasoning_origin(base_url: &str, model: &str) -> String {
    let address = base_url.split(['?', '#']).next().unwrap_or_default();
    let (scheme, rest) = address.split_once("://").unwrap_or(("", address));
    let (host, path) = rest.split_once('/').unwrap_or((rest, ""));
    let host = host.rsplit_once('@').map_or(host, |(_, host)| host);
    let scheme = if scheme.is_empty() { "http" } else { scheme };
    format!("{scheme}://{host}/{path} {model}")
}

/// Where OpenAI's API lives.
const OPENAI_API_URL: &str = "https://api.openai.com/v1";

/// How much a model reasons before it answers.
///
/// A model takes some of these levels, and which ones differs:
/// [`ProviderConfig::reasoning_efforts`] lists them. A level a model lacks is
/// an error, never swapped for another.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ReasoningEffort {
    /// No reasoning, on a model that can go without.
    None,
    /// The least a model reasons.
    Minimal,
    /// Little reasoning.
    Low,
    /// A balance of depth, time and cost.
    Medium,
    /// Thorough reasoning.
    High,
    /// More than `high`, for long work.
    XHigh,
    /// The most the model can do.
    Max,
}

impl ReasoningEffort {
    /// Every level, least first.
    pub const ALL: [Self; 7] = [
        Self::None,
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::XHigh,
        Self::Max,
    ];

    /// The level as a configuration writes it.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }

    /// The level a configuration writes as `name`.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|level| level.as_str() == name)
    }
}

impl std::fmt::Display for ReasoningEffort {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The field an OpenAI-compatible provider wants a model's reasoning back
/// in, on the assistant messages of a request.
///
/// Providers disagree: one refuses a request that leaves the reasoning out,
/// another refuses one that has it, and they don't agree on its name. So it
/// is a setting, [`ProviderConfig::reasoning_field`], and nothing is sent
/// back without it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ReasoningField {
    /// `reasoning_content`, a text.
    ReasoningContent,
    /// `reasoning`, a text.
    Reasoning,
    /// `reasoning_details`, a list of objects.
    ReasoningDetails,
}

impl ReasoningField {
    /// The field's name, in a request and in a configuration.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::ReasoningContent => "reasoning_content",
            Self::Reasoning => "reasoning",
            Self::ReasoningDetails => "reasoning_details",
        }
    }
}

impl std::fmt::Display for ReasoningField {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// JSON schema supplied to an OpenAI-compatible structured-output endpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonSchemaFormat {
    /// Short schema name identifying the requested result.
    pub name: String,
    /// Complete JSON schema, including referenced definitions.
    pub schema: serde_json::Value,
}
/// Requested response representation for a compatible endpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    /// Constrain generated content to the supplied JSON schema.
    JsonSchema {
        /// Schema descriptor sent as the `json_schema` object.
        json_schema: JsonSchemaFormat,
    },
}
impl ResponseFormat {
    /// Creates a schema-constrained response format.
    #[must_use]
    pub fn json_schema(name: impl Into<String>, schema: serde_json::Value) -> Self {
        Self::JsonSchema {
            json_schema: JsonSchemaFormat {
                name: name.into(),
                schema,
            },
        }
    }
}

/// Sampling parameters for LLM text generation.
///
/// These parameters control the randomness and creativity of the model's output.
/// All fields are optional — only set values are sent to the API.
///
/// The merge order is: per-prompt overrides > per-provider defaults > API defaults.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    /// Provider-specific request fields. Each top-level key overrides the
    /// corresponding key in [`ProviderConfig::extra_body`] for this call.
    #[serde(default, skip_serializing_if = "ExtraBody::is_empty")]
    pub extra_body: ExtraBody,
    /// The JSON Schema to hold the answer to.
    ///
    /// Anthropic takes only a part of JSON Schema, so the schema is written
    /// in the form it accepts and the rest is told to the model in words:
    /// check the answer against your own schema. Ignored by a Claude model
    /// that has no structured outputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,
    /// How much the model reasons before it answers. `None` leaves it to
    /// the provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Controls randomness in generation.
    ///
    /// - Anthropic: 0.0 to 1.0 (default 1.0)
    /// - OpenAI: 0.0 to 2.0 (default 1.0)
    ///
    /// Lower values produce more deterministic output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,

    /// Limits sampling to the top K most likely tokens.
    ///
    /// Sent to Anthropic, Ollama, and custom OpenAI-compatible providers.
    /// Omitted for the OpenAI provider, which rejects this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,

    /// Nucleus sampling: limits to tokens whose cumulative probability
    /// exceeds this threshold.
    ///
    /// Supported by both Anthropic and OpenAI.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,

    /// Penalizes tokens based on their frequency in the generated text so far.
    ///
    /// Supported by OpenAI (-2.0 to 2.0). Not supported by Anthropic (ignored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f64>,

    /// Penalizes tokens based on whether they appear in the generated text so far.
    ///
    /// Supported by OpenAI (-2.0 to 2.0). Not supported by Anthropic (ignored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,

    /// Seed for deterministic generation.
    ///
    /// Supported by OpenAI. Not supported by Anthropic (ignored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,

    /// Sequences that will cause the model to stop generating.
    ///
    /// - Anthropic: `stop_sequences` field
    /// - OpenAI: `stop` field
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_sequences: Option<Vec<String>>,
}

impl SamplingParams {
    /// Creates new empty sampling parameters.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the request-specific JSON fields sent alongside typed parameters.
    ///
    /// # Errors
    ///
    /// Rejects non-objects and fields managed by the client, such as `tools`.
    pub fn with_extra_body(mut self, body: serde_json::Value) -> Result<Self, LLMError> {
        self.extra_body = ExtraBody::try_from(body)?;
        Ok(self)
    }

    /// Sets the structured response representation.
    #[must_use]
    pub fn with_response_format(mut self, format: ResponseFormat) -> Self {
        self.response_format = Some(format);
        self
    }

    /// Sets the reasoning budget for compatible endpoints.
    #[must_use]
    pub fn with_reasoning_effort(mut self, effort: ReasoningEffort) -> Self {
        self.reasoning_effort = Some(effort);
        self
    }

    /// Sets the temperature.
    #[must_use]
    pub fn with_temperature(mut self, temperature: f64) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Sets top_k sampling.
    #[must_use]
    pub fn with_top_k(mut self, top_k: u32) -> Self {
        self.top_k = Some(top_k);
        self
    }

    /// Sets top_p (nucleus) sampling.
    #[must_use]
    pub fn with_top_p(mut self, top_p: f64) -> Self {
        self.top_p = Some(top_p);
        self
    }

    /// Sets the frequency penalty.
    #[must_use]
    pub fn with_frequency_penalty(mut self, penalty: f64) -> Self {
        self.frequency_penalty = Some(penalty);
        self
    }

    /// Sets the presence penalty.
    #[must_use]
    pub fn with_presence_penalty(mut self, penalty: f64) -> Self {
        self.presence_penalty = Some(penalty);
        self
    }

    /// Sets the seed for deterministic generation.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Sets the stop sequences.
    #[must_use]
    pub fn with_stop_sequences(mut self, sequences: Vec<String>) -> Self {
        self.stop_sequences = Some(sequences);
        self
    }

    /// Returns true if no parameters are set.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.extra_body.is_empty()
            && self.response_format.is_none()
            && self.reasoning_effort.is_none()
            && self.temperature.is_none()
            && self.top_k.is_none()
            && self.top_p.is_none()
            && self.frequency_penalty.is_none()
            && self.presence_penalty.is_none()
            && self.seed.is_none()
            && self.stop_sequences.is_none()
    }

    /// Merges two `SamplingParams`, with `overrides` taking precedence.
    ///
    /// Fields set in `overrides` replace fields in `self`. The `extra_body`
    /// objects merge by top-level key, with each override replacing one value.
    #[must_use]
    pub fn merge_with(&self, overrides: &SamplingParams) -> SamplingParams {
        SamplingParams {
            extra_body: self.extra_body.merge_with(&overrides.extra_body),
            response_format: overrides
                .response_format
                .clone()
                .or_else(|| self.response_format.clone()),
            reasoning_effort: overrides.reasoning_effort.or(self.reasoning_effort),
            temperature: overrides.temperature.or(self.temperature),
            top_k: overrides.top_k.or(self.top_k),
            top_p: overrides.top_p.or(self.top_p),
            frequency_penalty: overrides.frequency_penalty.or(self.frequency_penalty),
            presence_penalty: overrides.presence_penalty.or(self.presence_penalty),
            seed: overrides.seed.or(self.seed),
            stop_sequences: overrides
                .stop_sequences
                .clone()
                .or_else(|| self.stop_sequences.clone()),
        }
    }
}

/// Provider configuration shared by HTTP clients and their callers.
///
/// The client uses connection and model settings. Callers manage rate
/// limits, retries, circuit breaking and selection of fallback providers.
///
/// Construct via [`ProviderConfig::new`], [`anthropic`](Self::anthropic),
/// [`openai`](Self::openai), [`ollama`](Self::ollama), or
/// [`openai_compatible`](Self::openai_compatible), then customize with the
/// `with_*` builder methods. The struct is `#[non_exhaustive]` so new
/// settings can be added without a breaking change.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ProviderConfig {
    /// The type of LLM provider
    pub provider_type: ProviderType,
    /// The OpenAI wire protocol is shared by OpenAI and compatible servers.
    /// Keep the latter's sampling extensions independent of URL overrides.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) openai_extensions: bool,
    /// The API key for authentication (may be empty for local providers)
    pub api_key: String,
    /// The model to use (e.g., "claude-sonnet-4-20250514")
    pub model: String,
    /// Maximum tokens to generate
    pub max_tokens: u32,
    /// Base URL for the API
    pub base_url: String,
    /// API version header
    pub api_version: String,
    /// Request timeout
    pub timeout: Duration,
    /// Rate limiting configuration
    pub rate_limit: RateLimitConfig,
    /// Retry configuration
    pub retry: RetryConfig,
    /// Additional request fields sent on every call to this provider.
    /// Request-specific [`SamplingParams::extra_body`] keys take precedence.
    #[serde(default, skip_serializing_if = "ExtraBody::is_empty")]
    pub extra_body: ExtraBody,
    /// Default sampling parameters for this provider
    #[serde(default, skip_serializing_if = "SamplingParams::is_empty")]
    pub sampling: SamplingParams,
    /// Whether to stream responses token by token.
    ///
    /// Defaults to `true`. Set to `false` for providers or workloads where a
    /// single complete response is preferable to incremental tokens.
    #[serde(default = "default_streaming")]
    pub streaming: bool,
    /// Circuit breaker settings for this provider.
    ///
    /// Enabled by default: a provider that fails five times in a row is
    /// tripped open for thirty seconds rather than hammered. See
    /// [`CircuitBreakerConfig`].
    #[serde(default)]
    pub circuit_breaker: CircuitBreakerConfig,
    /// Other configured providers to try, in order, when this one fails.
    ///
    /// Empty by default, because a chain changes where requests are routed
    /// and therefore who is billed. Names must be other providers configured
    /// in the same runtime; the chains of those fallbacks are *not* followed,
    /// so this list is the whole candidate set.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failover: Vec<String>,
    /// A cheaper model to fall back to while this provider is rate limited.
    ///
    /// `None` by default. When set, a request that would otherwise be queued
    /// behind an API-reported rate limit is dispatched immediately against
    /// this model instead. Self-healing: once the rate limit clears, traffic
    /// returns to [`model`](Self::model) with no operator action.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_model: Option<String>,
    /// Whether requests ask the provider to cache their prompt.
    ///
    /// Read by the Anthropic client, which has to ask; other providers cache
    /// on their own or not at all. `true` by default: a chat, or a turn with
    /// tools, sends the same text again every round, and a cached token
    /// costs a tenth of its price or less. Writing one costs a quarter more
    /// than plain input, so turn this off for a workload whose requests
    /// share nothing.
    #[serde(default = "default_prompt_caching")]
    pub prompt_caching: bool,
    /// The field this provider wants a model's reasoning back in, for as
    /// long as a chat goes on. `None` by default: nothing is sent back.
    ///
    /// Read by the OpenAI-compatible client only. Set it for a provider
    /// that asks for it, since others refuse a request that has the field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_field: Option<ReasoningField>,
    /// Which of OpenAI's two APIs an OpenAI or OpenAI-compatible provider is
    /// sent requests on. `None` by default, which goes by the address: see
    /// [`openai_api`](Self::openai_api).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api: Option<OpenAiApi>,
}

/// Serde default for [`ProviderConfig::prompt_caching`].
const fn default_prompt_caching() -> bool {
    true
}

/// Serde default for [`ProviderConfig::streaming`].
const fn default_streaming() -> bool {
    true
}

/// Per-provider circuit breaker settings.
///
/// The breaker counts *consecutive* failures. Reaching
/// [`failure_threshold`](Self::failure_threshold) trips the circuit open for
/// [`cooldown`](Self::cooldown); the first request after the cooldown expires
/// is a half-open probe made of real traffic, and its outcome either closes
/// the circuit or opens it again.
///
/// Enabled by default with a threshold of 5 and a 30-second cooldown. Opt out
/// with [`ProviderConfig::without_circuit_breaker`] or `enabled = false`.
///
/// ```
/// use acton_llm::CircuitBreakerConfig;
/// use std::time::Duration;
///
/// let breaker = CircuitBreakerConfig::new(3, Duration::from_secs(10));
///
/// assert!(breaker.enabled);
/// assert_eq!(breaker.failure_threshold, 3);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CircuitBreakerConfig {
    /// Whether the breaker may trip at all. `false` means failures are still
    /// counted but the circuit never opens.
    pub enabled: bool,
    /// Consecutive failures that trip the circuit open.
    pub failure_threshold: u32,
    /// How long the circuit stays open before the next request probes.
    pub cooldown: Duration,
}

/// Consecutive failures that trip a circuit open by default.
pub const DEFAULT_FAILURE_THRESHOLD: u32 = 5;

/// How long a tripped circuit stays open by default.
pub const DEFAULT_COOLDOWN: Duration = Duration::from_secs(30);

impl CircuitBreakerConfig {
    /// Creates an enabled breaker with the given threshold and cooldown.
    #[must_use]
    pub const fn new(failure_threshold: u32, cooldown: Duration) -> Self {
        Self {
            enabled: true,
            failure_threshold,
            cooldown,
        }
    }

    /// A breaker that never trips, whatever the failure count.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            failure_threshold: DEFAULT_FAILURE_THRESHOLD,
            cooldown: DEFAULT_COOLDOWN,
        }
    }
}

impl Default for CircuitBreakerConfig {
    fn default() -> Self {
        Self::new(DEFAULT_FAILURE_THRESHOLD, DEFAULT_COOLDOWN)
    }
}

impl ProviderConfig {
    /// Creates a new provider configuration with the given API key.
    ///
    /// Uses default values for all other settings optimized for Anthropic Claude.
    /// This is equivalent to calling `anthropic()` for backwards compatibility.
    ///
    /// # Arguments
    ///
    /// * `api_key` - The Anthropic API key
    ///
    /// # Examples
    ///
    /// ```
    /// use acton_llm::ProviderConfig;
    ///
    /// let config = ProviderConfig::new("sk-ant-api03-...");
    /// assert!(!config.api_key.is_empty());
    /// ```
    #[must_use]
    pub fn new(api_key: impl Into<String>) -> Self {
        Self::anthropic(api_key)
    }

    /// Creates a new provider configuration for Anthropic.
    ///
    /// # Arguments
    ///
    /// * `api_key` - The Anthropic API key
    ///
    /// # Examples
    ///
    /// ```
    /// use acton_llm::ProviderConfig;
    ///
    /// let config = ProviderConfig::anthropic("sk-ant-api03-...");
    /// assert!(!config.api_key.is_empty());
    /// ```
    #[must_use]
    pub fn anthropic(api_key: impl Into<String>) -> Self {
        Self {
            provider_type: ProviderType::Anthropic,
            openai_extensions: false,
            api_key: api_key.into(),
            model: "claude-sonnet-4-20250514".to_string(),
            max_tokens: 4096,
            base_url: "https://api.anthropic.com".to_string(),
            api_version: "2023-06-01".to_string(),
            timeout: Duration::from_secs(120),
            rate_limit: RateLimitConfig::default(),
            retry: RetryConfig::default(),
            extra_body: ExtraBody::default(),
            sampling: SamplingParams::default(),
            streaming: default_streaming(),
            circuit_breaker: CircuitBreakerConfig::default(),
            failover: Vec::new(),
            fallback_model: None,
            prompt_caching: true,
            reasoning_field: None,
            api: None,
        }
    }

    /// Creates a configuration for a client the application supplies.
    ///
    /// Use it with a runtime that accepts an
    /// [`LLMClient`](crate::LLMClient) of your own. There is no API key, no
    /// base URL and no rate limit to start with; the model name is what
    /// usage reports and run records will show, and what price tables are
    /// looked up by.
    ///
    /// # Examples
    ///
    /// ```
    /// use acton_llm::{ProviderConfig, ProviderType};
    ///
    /// let config = ProviderConfig::custom("my-model");
    /// assert_eq!(config.provider_type, ProviderType::Custom);
    /// assert_eq!(config.model, "my-model");
    /// ```
    #[must_use]
    pub fn custom(model: impl Into<String>) -> Self {
        Self {
            provider_type: ProviderType::Custom,
            openai_extensions: false,
            api_key: String::new(),
            model: model.into(),
            max_tokens: 4096,
            base_url: String::new(),
            api_version: String::new(),
            timeout: Duration::from_secs(300),
            rate_limit: RateLimitConfig::unlimited(),
            retry: RetryConfig::default(),
            extra_body: ExtraBody::default(),
            sampling: SamplingParams::default(),
            streaming: default_streaming(),
            circuit_breaker: CircuitBreakerConfig::default(),
            failover: Vec::new(),
            fallback_model: None,
            prompt_caching: true,
            reasoning_field: None,
            api: None,
        }
    }

    /// Creates a new provider configuration for Ollama.
    ///
    /// Ollama runs locally and does not require an API key.
    ///
    /// The client this builds is [`OllamaClient`](crate::OllamaClient),
    /// which speaks Ollama's own API at `http://localhost:11434` and so can
    /// have the model loaded with a context window larger than the server's
    /// default. [`with_base_url`](Self::with_base_url) names another server,
    /// and takes an address written with a trailing `/v1` as the same one.
    /// To use Ollama's OpenAI-compatible endpoint instead, with the window
    /// left to the server, use
    /// [`openai_compatible`](Self::openai_compatible) with
    /// `http://localhost:11434/v1`.
    ///
    /// # Arguments
    ///
    /// * `model` - The model name (e.g., "llama3.2", "mistral")
    ///
    /// # Examples
    ///
    /// ```
    /// use acton_llm::{ProviderConfig, ProviderType};
    ///
    /// let config = ProviderConfig::ollama("llama3.2");
    /// assert!(config.api_key.is_empty());
    /// assert_eq!(config.base_url, "http://localhost:11434");
    ///
    /// let remote = ProviderConfig::ollama("llama3.2").with_base_url("http://gpu-box:11434/v1");
    /// assert_eq!(remote.provider_type, ProviderType::ollama_at("http://gpu-box:11434"));
    /// ```
    #[must_use]
    pub fn ollama(model: impl Into<String>) -> Self {
        Self {
            provider_type: ProviderType::ollama(),
            openai_extensions: false,
            api_key: String::new(),
            model: model.into(),
            max_tokens: 4096,
            base_url: OLLAMA_LOCAL_URL.to_string(),
            api_version: String::new(),
            timeout: Duration::from_secs(300), // Longer timeout for local inference
            rate_limit: RateLimitConfig::unlimited(),
            retry: RetryConfig::default(),
            extra_body: ExtraBody::default(),
            sampling: SamplingParams::default(),
            streaming: default_streaming(),
            circuit_breaker: CircuitBreakerConfig::default(),
            failover: Vec::new(),
            fallback_model: None,
            prompt_caching: true,
            reasoning_field: None,
            api: None,
        }
    }

    /// Creates a new provider configuration for OpenAI.
    ///
    /// # Arguments
    ///
    /// * `api_key` - The OpenAI API key
    ///
    /// # Examples
    ///
    /// ```
    /// use acton_llm::ProviderConfig;
    ///
    /// let config = ProviderConfig::openai("sk-...");
    /// assert!(!config.api_key.is_empty());
    /// ```
    #[must_use]
    pub fn openai(api_key: impl Into<String>) -> Self {
        Self {
            provider_type: ProviderType::openai(),
            openai_extensions: false,
            api_key: api_key.into(),
            model: "gpt-4o".to_string(),
            max_tokens: 4096,
            base_url: "https://api.openai.com/v1".to_string(),
            api_version: String::new(),
            timeout: Duration::from_secs(120),
            rate_limit: RateLimitConfig::default(),
            retry: RetryConfig::default(),
            extra_body: ExtraBody::default(),
            sampling: SamplingParams::default(),
            streaming: default_streaming(),
            circuit_breaker: CircuitBreakerConfig::default(),
            failover: Vec::new(),
            fallback_model: None,
            prompt_caching: true,
            reasoning_field: None,
            api: None,
        }
    }

    /// Creates a configuration for OpenAI's Responses API on a signed-in
    /// person's ChatGPT plan. See [`ProviderType::ChatGptPlan`].
    ///
    /// The model is one the account lists, see
    /// [`ResponsesClient::list_models`](crate::ResponsesClient::list_models).
    /// The API key stays empty: the access token comes from the sign-in.
    ///
    /// This route does not let a request cap the length of a reply, so
    /// [`max_tokens`](Self::max_tokens) is never sent. It still says how
    /// much room a runtime keeps free for the reply.
    ///
    /// ```
    /// use acton_llm::{ProviderConfig, ProviderType};
    ///
    /// let config = ProviderConfig::chatgpt_plan("gpt-5.2");
    /// assert!(config.api_key.is_empty());
    /// assert_eq!(config.provider_type, ProviderType::chatgpt_plan());
    /// ```
    #[must_use]
    pub fn chatgpt_plan(model: impl Into<String>) -> Self {
        Self {
            provider_type: ProviderType::chatgpt_plan(),
            api_key: String::new(),
            model: model.into(),
            ..Self::openai("")
        }
    }

    /// Creates a configuration for a custom OpenAI-compatible endpoint.
    ///
    /// # Arguments
    ///
    /// * `base_url` - The base URL of the API
    /// * `model` - The model name
    ///
    /// # Examples
    ///
    /// ```
    /// use acton_llm::ProviderConfig;
    ///
    /// let config = ProviderConfig::openai_compatible("http://localhost:8080/v1", "custom-model");
    /// assert!(config.api_key.is_empty());
    /// ```
    #[must_use]
    pub fn openai_compatible(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        let base_url_string = base_url.into();
        Self {
            provider_type: ProviderType::openai_compatible(&base_url_string),
            openai_extensions: true,
            api_key: String::new(),
            model: model.into(),
            max_tokens: 4096,
            base_url: base_url_string,
            api_version: String::new(),
            timeout: Duration::from_secs(300),
            rate_limit: RateLimitConfig::unlimited(),
            retry: RetryConfig::default(),
            extra_body: ExtraBody::default(),
            sampling: SamplingParams::default(),
            streaming: default_streaming(),
            circuit_breaker: CircuitBreakerConfig::default(),
            failover: Vec::new(),
            fallback_model: None,
            prompt_caching: true,
            reasoning_field: None,
            api: None,
        }
    }

    /// Sets the provider type.
    #[must_use]
    pub fn with_provider_type(mut self, provider_type: ProviderType) -> Self {
        self.openai_extensions = matches!(provider_type, ProviderType::OpenAI { .. })
            && provider_type != ProviderType::openai();
        self.provider_type = provider_type;
        self
    }

    /// Sets the API key.
    #[must_use]
    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = api_key.into();
        self
    }

    /// Sets the model to use.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Sets the maximum tokens to generate.
    #[must_use]
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = max_tokens;
        self
    }

    /// Sets the base URL for the API.
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        match &mut self.provider_type {
            ProviderType::OpenAI { base_url } | ProviderType::ChatGptPlan { base_url } => {
                base_url.clone_from(&self.base_url);
            }
            ProviderType::Ollama { base_url } => {
                self.base_url = ollama_root(&self.base_url).to_string();
                base_url.clone_from(&self.base_url);
            }
            ProviderType::Anthropic | ProviderType::Custom => {}
        }
        self
    }

    /// Chooses which of OpenAI's two APIs requests are sent on, whatever the
    /// address. See [`openai_api`](Self::openai_api).
    #[must_use]
    pub const fn with_api(mut self, api: OpenAiApi) -> Self {
        self.api = Some(api);
        self
    }

    /// Has the model's reasoning sent back to the provider in `field`. See
    /// [`reasoning_field`](Self::reasoning_field).
    #[must_use]
    pub const fn with_reasoning_field(mut self, field: ReasoningField) -> Self {
        self.reasoning_field = Some(field);
        self
    }

    /// The name this provider's reasoning goes by in
    /// [`ReasoningState::provider`](crate::ReasoningState::provider), when
    /// its built-in client sends reasoning back. Reasoning with another
    /// name is not sent to it.
    ///
    /// For an OpenAI-compatible provider that is its address, without
    /// credentials, and the model: reasoning goes back to the model that
    /// wrote it. The two APIs carry it in different shapes, so each has
    /// its own name.
    #[must_use]
    pub fn reasoning_origin(&self) -> Option<String> {
        match &self.provider_type {
            ProviderType::OpenAI { base_url }
                if self.openai_api() == Some(OpenAiApi::Responses) =>
            {
                let endpoint = format!("{}/responses", base_url.trim_end_matches('/'));
                Some(reasoning_origin(&endpoint, &self.model))
            }
            ProviderType::OpenAI { base_url } => self
                .reasoning_field
                .map(|_| reasoning_origin(base_url, &self.model)),
            ProviderType::ChatGptPlan { .. } => Some(CHATGPT_ORIGIN.to_string()),
            ProviderType::Anthropic => Some(ANTHROPIC_ORIGIN.to_string()),
            ProviderType::Ollama { .. } | ProviderType::Custom => None,
        }
    }

    /// Sets the API version header.
    #[must_use]
    pub fn with_api_version(mut self, api_version: impl Into<String>) -> Self {
        self.api_version = api_version.into();
        self
    }

    /// Sets the request timeout.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Disables token-by-token streaming for this provider.
    ///
    /// Responses are delivered as a single `LLMResponse` once generation
    /// completes. Streaming is enabled by default.
    #[must_use]
    pub fn without_streaming(mut self) -> Self {
        self.streaming = false;
        self
    }

    /// Sets the rate limit configuration.
    #[must_use]
    pub fn with_rate_limit(mut self, rate_limit: RateLimitConfig) -> Self {
        self.rate_limit = rate_limit;
        self
    }

    /// Sets the retry configuration.
    #[must_use]
    pub fn with_retry(mut self, retry: RetryConfig) -> Self {
        self.retry = retry;
        self
    }

    /// Sets the circuit breaker configuration.
    ///
    /// ```
    /// use acton_llm::{CircuitBreakerConfig, ProviderConfig};
    /// use std::time::Duration;
    ///
    /// let config = ProviderConfig::new("key")
    ///     .with_circuit_breaker(CircuitBreakerConfig::new(3, Duration::from_secs(10)));
    ///
    /// assert_eq!(config.circuit_breaker.failure_threshold, 3);
    /// ```
    #[must_use]
    pub fn with_circuit_breaker(mut self, circuit_breaker: CircuitBreakerConfig) -> Self {
        self.circuit_breaker = circuit_breaker;
        self
    }

    /// Turns the circuit breaker off, so consecutive failures never trip it.
    ///
    /// ```
    /// use acton_llm::ProviderConfig;
    ///
    /// let config = ProviderConfig::new("key").without_circuit_breaker();
    ///
    /// assert!(!config.circuit_breaker.enabled);
    /// ```
    #[must_use]
    pub fn without_circuit_breaker(mut self) -> Self {
        self.circuit_breaker.enabled = false;
        self
    }

    /// Sets the providers to fall back to, in order, when this one fails.
    ///
    /// The caller validates the chain. Each fallback must name a distinct
    /// provider configured in the same runtime.
    ///
    /// ```
    /// use acton_llm::ProviderConfig;
    ///
    /// let config = ProviderConfig::new("key").with_failover(["backup", "local"]);
    ///
    /// assert_eq!(config.failover, vec!["backup".to_string(), "local".to_string()]);
    /// ```
    #[must_use]
    pub fn with_failover<I, S>(mut self, providers: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.failover = providers.into_iter().map(Into::into).collect();
        self
    }

    /// Sets a cheaper model to serve from while this provider is rate limited.
    ///
    /// A fallback should differ from [`model`](Self::model). The caller
    /// decides when to apply it.
    ///
    /// ```
    /// use acton_llm::ProviderConfig;
    ///
    /// let config = ProviderConfig::new("key").with_fallback_model("claude-haiku-4-5");
    ///
    /// assert_eq!(config.fallback_model.as_deref(), Some("claude-haiku-4-5"));
    /// ```
    #[must_use]
    pub fn with_fallback_model(mut self, model: impl Into<String>) -> Self {
        self.fallback_model = Some(model.into());
        self
    }

    /// Stops requests from asking the provider to cache their prompt.
    ///
    /// See [`prompt_caching`](Self::prompt_caching) for when that is worth
    /// doing.
    ///
    /// # Example
    ///
    /// ```
    /// use acton_llm::ProviderConfig;
    ///
    /// let config = ProviderConfig::anthropic("key").without_prompt_caching();
    ///
    /// assert!(!config.prompt_caching);
    /// ```
    #[must_use]
    pub fn without_prompt_caching(mut self) -> Self {
        self.prompt_caching = false;
        self
    }

    /// Sets JSON fields for every request sent to this provider.
    ///
    /// The client merges request-specific keys over these defaults without
    /// changing the provider or subsequent requests.
    ///
    /// # Errors
    ///
    /// Rejects non-objects and fields managed by the client, such as `messages`.
    ///
    /// ```
    /// use acton_llm::{LLMError, ProviderConfig, SamplingParams};
    /// use serde_json::json;
    ///
    /// # fn main() -> Result<(), LLMError> {
    /// let config = ProviderConfig::openai_compatible("http://localhost:8080/v1", "gemma")
    ///     .with_extra_body(json!({"chat_template_kwargs": {"enable_thinking": false}}))?;
    /// let writing = SamplingParams::new()
    ///     .with_extra_body(json!({"lora": [{"id": 0, "scale": 1}]}))?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_extra_body(mut self, body: serde_json::Value) -> Result<Self, LLMError> {
        self.extra_body = ExtraBody::try_from(body)?;
        Ok(self)
    }

    /// Sets the default sampling parameters for this provider.
    #[must_use]
    pub fn with_sampling(mut self, sampling: SamplingParams) -> Self {
        self.sampling = sampling;
        self
    }

    /// Sets the default temperature for this provider.
    #[must_use]
    pub fn with_temperature(mut self, temperature: f64) -> Self {
        self.sampling.temperature = Some(temperature);
        self
    }

    /// Sets the default top_p for this provider.
    #[must_use]
    pub fn with_top_p(mut self, top_p: f64) -> Self {
        self.sampling.top_p = Some(top_p);
        self
    }

    /// Sets the default top_k for this provider.
    #[must_use]
    pub fn with_top_k(mut self, top_k: u32) -> Self {
        self.sampling.top_k = Some(top_k);
        self
    }

    /// Sets the default stop sequences for this provider.
    #[must_use]
    pub fn with_stop_sequences(mut self, sequences: Vec<String>) -> Self {
        self.sampling.stop_sequences = Some(sequences);
        self
    }

    /// What the built-in table says `model` can take at this provider's
    /// endpoint.
    ///
    /// `None` unless the endpoint is the model vendor's own API: see
    /// [`catalog_limits`](crate::catalog_limits). A custom client has no
    /// endpoint to go by.
    #[must_use]
    pub fn catalog_limits(&self, model: &str) -> Option<crate::ModelLimits> {
        if matches!(self.provider_type, ProviderType::Custom) {
            return None;
        }
        let host = crate::limits::host_of(&self.base_url)?;
        crate::catalog_limits(&host, model)
    }

    /// Returns the full API endpoint URL for messages.
    #[must_use]
    pub fn messages_endpoint(&self) -> String {
        format!("{}/v1/messages", self.base_url)
    }
}

/// Rate limiting configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RateLimitConfig {
    /// Maximum requests per minute. Zero disables the client-side request cap.
    pub requests_per_minute: u32,
    /// Token budget per minute. Zero means unlimited. The acton-ai runtime
    /// tracks estimated tokens but only gates dispatch on request count.
    pub tokens_per_minute: u32,
    /// Whether to queue requests when rate limited
    pub queue_when_limited: bool,
    /// Maximum queue size (0 = unlimited)
    pub max_queue_size: usize,
}

impl RateLimitConfig {
    /// No client-side rate limits. Server-reported limits still apply.
    #[must_use]
    pub fn unlimited() -> Self {
        Self::new(0, 0)
    }

    /// Creates a new rate limit configuration.
    #[must_use]
    pub fn new(requests_per_minute: u32, tokens_per_minute: u32) -> Self {
        Self {
            requests_per_minute,
            tokens_per_minute,
            queue_when_limited: true,
            max_queue_size: 100,
        }
    }

    /// Disables queuing when rate limited (requests will fail immediately).
    #[must_use]
    pub fn without_queueing(mut self) -> Self {
        self.queue_when_limited = false;
        self
    }

    /// Sets the maximum queue size.
    #[must_use]
    pub fn with_max_queue_size(mut self, max_size: usize) -> Self {
        self.max_queue_size = max_size;
        self
    }
}

impl Default for RateLimitConfig {
    fn default() -> Self {
        // Default limits for Anthropic API (Tier 1)
        Self {
            requests_per_minute: 50,
            tokens_per_minute: 40_000,
            queue_when_limited: true,
            max_queue_size: 100,
        }
    }
}

/// Retry configuration for failed requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetryConfig {
    /// Maximum number of retry attempts
    pub max_retries: u32,
    /// Initial backoff duration
    pub initial_backoff: Duration,
    /// Maximum backoff duration
    pub max_backoff: Duration,
    /// Backoff multiplier (exponential factor)
    pub backoff_multiplier: u32,
    /// Whether to add jitter to backoff
    pub jitter: bool,
}

impl RetryConfig {
    /// Creates a new retry configuration.
    #[must_use]
    pub fn new(max_retries: u32) -> Self {
        Self {
            max_retries,
            initial_backoff: Duration::from_millis(500),
            max_backoff: Duration::from_secs(60),
            backoff_multiplier: 2,
            jitter: true,
        }
    }

    /// Disables retries.
    #[must_use]
    pub fn no_retries() -> Self {
        Self {
            max_retries: 0,
            ..Default::default()
        }
    }

    /// Sets the initial backoff duration.
    #[must_use]
    pub fn with_initial_backoff(mut self, duration: Duration) -> Self {
        self.initial_backoff = duration;
        self
    }

    /// Sets the maximum backoff duration.
    #[must_use]
    pub fn with_max_backoff(mut self, duration: Duration) -> Self {
        self.max_backoff = duration;
        self
    }

    /// Sets the backoff multiplier.
    #[must_use]
    pub fn with_backoff_multiplier(mut self, multiplier: u32) -> Self {
        self.backoff_multiplier = multiplier;
        self
    }

    /// Disables jitter.
    #[must_use]
    pub fn without_jitter(mut self) -> Self {
        self.jitter = false;
        self
    }

    /// Calculates the backoff duration for a given attempt.
    #[must_use]
    pub fn backoff_for_attempt(&self, attempt: u32) -> Duration {
        if attempt == 0 {
            return Duration::ZERO;
        }

        let multiplier = self.backoff_multiplier.saturating_pow(attempt - 1);
        let backoff = self.initial_backoff.saturating_mul(multiplier);

        if backoff > self.max_backoff {
            self.max_backoff
        } else {
            backoff
        }
    }
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_retries: 3,
            initial_backoff: Duration::from_millis(500),
            max_backoff: Duration::from_secs(60),
            backoff_multiplier: 2,
            jitter: true,
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn response_format_preserves_schema_and_override() {
        use super::{ResponseFormat, SamplingParams};
        let schema = serde_json::json!({"type":"object","properties":{"moments":{"type":"array"}},"$defs":{"Moment":{"type":"object"}}});
        let format = ResponseFormat::json_schema("chapter", schema.clone());
        let empty = SamplingParams::default();
        assert!(serde_json::to_value(&empty)
            .unwrap()
            .get("response_format")
            .is_none());
        let configured = empty.with_response_format(format.clone());
        assert!(!configured.is_empty());
        let merged = configured.merge_with(&SamplingParams::default().with_temperature(0.7));
        assert_eq!(merged.response_format, Some(format));
        let wire = serde_json::to_value(&merged).unwrap();
        assert_eq!(wire["response_format"]["type"], "json_schema");
        assert_eq!(wire["response_format"]["json_schema"]["schema"], schema);
        let different = ResponseFormat::json_schema("other", serde_json::json!({"type":"string"}));
        assert_eq!(
            merged
                .merge_with(&SamplingParams::default().with_response_format(different.clone()))
                .response_format,
            Some(different)
        );
    }

    #[test]
    fn reasoning_effort_omission_serialization_and_override() {
        use super::{ReasoningEffort, SamplingParams};
        let empty = SamplingParams::default();
        assert!(empty.is_empty());
        assert!(serde_json::to_value(&empty)
            .unwrap()
            .get("reasoning_effort")
            .is_none());
        let disabled = empty.with_reasoning_effort(ReasoningEffort::None);
        assert!(!disabled.is_empty());
        assert_eq!(
            serde_json::to_value(&disabled).unwrap()["reasoning_effort"],
            "none"
        );
        assert_eq!(
            disabled
                .merge_with(&SamplingParams::default())
                .reasoning_effort,
            Some(ReasoningEffort::None)
        );
        assert_eq!(
            disabled
                .merge_with(&SamplingParams::default().with_reasoning_effort(ReasoningEffort::High))
                .reasoning_effort,
            Some(ReasoningEffort::High)
        );
        let decoded: SamplingParams =
            serde_json::from_str(r#"{"reasoning_effort":"none"}"#).unwrap();
        assert_eq!(decoded, disabled);
    }

    use super::*;

    #[test]
    fn a_chatgpt_plan_provider_finds_its_models_window_in_the_table() {
        // The plan goes to OpenAI's own API, so the table for that host
        // applies and the window is not guessed.
        let plan = ProviderConfig::chatgpt_plan("gpt-6-luna");
        let limits = plan.catalog_limits("gpt-6-luna").expect("in the table");
        assert_eq!(
            limits,
            crate::catalog_limits("api.openai.com", "gpt-6-luna").unwrap()
        );
        assert_eq!(plan.catalog_limits("gpt-stand-in"), None);
    }

    // ProviderType tests
    #[test]
    fn provider_type_default_is_anthropic() {
        assert_eq!(ProviderType::default(), ProviderType::Anthropic);
    }

    #[test]
    fn provider_type_ollama_creates_correct_url() {
        let provider = ProviderType::ollama();
        assert!(matches!(
            provider,
            ProviderType::Ollama { base_url } if base_url == "http://localhost:11434"
        ));
    }

    #[test]
    fn an_ollama_address_written_for_the_openai_endpoint_still_names_the_server() {
        for written in [
            "http://gpu-box:11434",
            "http://gpu-box:11434/",
            "http://gpu-box:11434/v1",
            "http://gpu-box:11434/v1/",
            "http://gpu-box:11434/api",
            " http://gpu-box:11434/v1 ",
        ] {
            assert_eq!(
                ProviderType::ollama_at(written),
                ProviderType::Ollama {
                    base_url: "http://gpu-box:11434".to_string()
                },
                "{written}"
            );
            let config = ProviderConfig::ollama("llama3.2").with_base_url(written);
            assert_eq!(config.base_url, "http://gpu-box:11434", "{written}");
            assert_eq!(
                config.provider_type,
                ProviderType::ollama_at("http://gpu-box:11434")
            );
        }
        // A proxy that serves Ollama under a path keeps the path.
        assert_eq!(
            ProviderType::ollama_at("https://proxy.example/ollama/v1"),
            ProviderType::Ollama {
                base_url: "https://proxy.example/ollama".to_string()
            }
        );
    }

    #[test]
    fn provider_type_openai_creates_correct_url() {
        let provider = ProviderType::openai();
        assert!(matches!(
            provider,
            ProviderType::OpenAI { base_url } if base_url == "https://api.openai.com/v1"
        ));
    }

    #[test]
    fn provider_type_openai_compatible_uses_custom_url() {
        let provider = ProviderType::openai_compatible("http://custom:8000/v1");
        assert!(matches!(
            provider,
            ProviderType::OpenAI { base_url } if base_url == "http://custom:8000/v1"
        ));
    }

    // ProviderConfig tests
    #[test]
    fn provider_config_new() {
        let config = ProviderConfig::new("test-api-key");

        assert_eq!(config.provider_type, ProviderType::Anthropic);
        assert_eq!(config.api_key, "test-api-key");
        assert_eq!(config.model, "claude-sonnet-4-20250514");
        assert_eq!(config.max_tokens, 4096);
    }

    #[test]
    fn provider_config_anthropic_creates_anthropic_provider() {
        let config = ProviderConfig::anthropic("test-key");
        assert_eq!(config.provider_type, ProviderType::Anthropic);
        assert_eq!(config.api_key, "test-key");
        assert!(config.model.contains("claude"));
    }

    #[test]
    fn provider_config_ollama_has_empty_api_key() {
        let config = ProviderConfig::ollama("llama3.2");
        assert!(matches!(config.provider_type, ProviderType::Ollama { .. }));
        assert!(config.api_key.is_empty());
        assert_eq!(config.model, "llama3.2");
        assert_eq!(config.base_url, "http://localhost:11434");
    }

    #[test]
    fn provider_config_openai_creates_openai_provider() {
        let config = ProviderConfig::openai("test-key");
        assert!(matches!(config.provider_type, ProviderType::OpenAI { .. }));
        assert_eq!(config.api_key, "test-key");
        assert_eq!(config.model, "gpt-4o");
        assert_eq!(config.base_url, "https://api.openai.com/v1");
    }

    #[test]
    fn provider_config_openai_compatible_creates_custom_provider() {
        let config = ProviderConfig::openai_compatible("http://custom:8000/v1", "custom-model");
        assert!(matches!(config.provider_type, ProviderType::OpenAI { .. }));
        assert!(config.api_key.is_empty());
        assert_eq!(config.model, "custom-model");
        assert_eq!(config.base_url, "http://custom:8000/v1");
    }

    #[test]
    fn provider_config_new_is_anthropic_for_backwards_compat() {
        let config = ProviderConfig::new("test-key");
        assert_eq!(config.provider_type, ProviderType::Anthropic);
    }

    #[test]
    fn provider_config_builder_pattern() {
        let config = ProviderConfig::new("test-key")
            .with_model("claude-3-haiku-20240307")
            .with_max_tokens(1024)
            .with_timeout(Duration::from_secs(30));

        assert_eq!(config.model, "claude-3-haiku-20240307");
        assert_eq!(config.max_tokens, 1024);
        assert_eq!(config.timeout, Duration::from_secs(30));
    }

    #[test]
    fn provider_config_messages_endpoint() {
        let config = ProviderConfig::new("test-key");
        assert_eq!(
            config.messages_endpoint(),
            "https://api.anthropic.com/v1/messages"
        );
    }

    #[test]
    fn provider_config_custom_base_url() {
        let config = ProviderConfig::new("test-key").with_base_url("https://custom.api.com");

        assert_eq!(
            config.messages_endpoint(),
            "https://custom.api.com/v1/messages"
        );
    }

    #[test]
    fn overriding_the_openai_endpoint_changes_the_dispatch_url() {
        let custom = "http://127.0.0.1:8080/v1";
        let config = ProviderConfig::openai("test-key").with_base_url(custom);
        assert_eq!(config.base_url, custom);
        assert_eq!(
            config.provider_type,
            ProviderType::openai_compatible(custom)
        );
    }

    #[test]
    fn provider_config_with_provider_type() {
        let config =
            ProviderConfig::anthropic("test-key").with_provider_type(ProviderType::ollama());

        assert!(matches!(config.provider_type, ProviderType::Ollama { .. }));
    }

    #[test]
    fn provider_config_with_api_key() {
        let config = ProviderConfig::ollama("llama3.2").with_api_key("new-key");

        assert_eq!(config.api_key, "new-key");
    }

    #[test]
    fn rate_limit_config_default() {
        let config = RateLimitConfig::default();

        assert_eq!(config.requests_per_minute, 50);
        assert_eq!(config.tokens_per_minute, 40_000);
        assert!(config.queue_when_limited);
    }

    #[test]
    fn rate_limit_config_without_queueing() {
        let config = RateLimitConfig::default().without_queueing();

        assert!(!config.queue_when_limited);
    }

    #[test]
    fn retry_config_default() {
        let config = RetryConfig::default();

        assert_eq!(config.max_retries, 3);
        assert!(config.jitter);
    }

    #[test]
    fn retry_config_no_retries() {
        let config = RetryConfig::no_retries();

        assert_eq!(config.max_retries, 0);
    }

    #[test]
    fn retry_config_backoff_for_attempt() {
        let config = RetryConfig::new(5)
            .with_initial_backoff(Duration::from_secs(1))
            .with_backoff_multiplier(2)
            .without_jitter();

        assert_eq!(config.backoff_for_attempt(0), Duration::ZERO);
        assert_eq!(config.backoff_for_attempt(1), Duration::from_secs(1));
        assert_eq!(config.backoff_for_attempt(2), Duration::from_secs(2));
        assert_eq!(config.backoff_for_attempt(3), Duration::from_secs(4));
        assert_eq!(config.backoff_for_attempt(4), Duration::from_secs(8));
    }

    #[test]
    fn retry_config_backoff_respects_max() {
        let config = RetryConfig::new(10)
            .with_initial_backoff(Duration::from_secs(1))
            .with_max_backoff(Duration::from_secs(5))
            .with_backoff_multiplier(2);

        // 1, 2, 4, 8 -> should cap at 5
        assert_eq!(config.backoff_for_attempt(4), Duration::from_secs(5));
        assert_eq!(config.backoff_for_attempt(10), Duration::from_secs(5));
    }

    #[test]
    fn provider_config_serialization_roundtrip() {
        let config = ProviderConfig::new("test-key").with_model("claude-3-haiku-20240307");

        let json = serde_json::to_string(&config).unwrap();
        let deserialized: ProviderConfig = serde_json::from_str(&json).unwrap();

        assert_eq!(config, deserialized);
    }

    // SamplingParams tests

    #[test]
    fn extra_body_merges_by_key_and_survives_config_serialization() -> Result<(), LLMError> {
        use serde_json::json;
        let base = SamplingParams::new().with_extra_body(json!({"a": 1, "b": [2]}))?;
        assert!(!base.is_empty());
        let overrides = SamplingParams::new().with_extra_body(json!({"b": [], "c": null}))?;
        let merged = base.merge_with(&overrides);
        assert_eq!(
            serde_json::to_value(&merged).unwrap(),
            json!({"extra_body": {"a": 1, "b": [], "c": null}})
        );
        assert_eq!(base.extra_body.as_object()["b"], json!([2]));

        let provider = ProviderConfig::ollama("local");
        assert!(serde_json::to_value(&provider)
            .unwrap()
            .get("extra_body")
            .is_none());
        let provider = provider
            .with_extra_body(json!({"a": 1}))?
            .with_sampling(merged);
        let encoded = serde_json::to_value(&provider).unwrap();
        assert_eq!(encoded["extra_body"], json!({"a": 1}));
        let decoded: ProviderConfig = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded, provider);
        Ok(())
    }

    #[test]
    fn sampling_params_default_is_all_none() {
        let params = SamplingParams::default();
        assert!(params.temperature.is_none());
        assert!(params.top_k.is_none());
        assert!(params.top_p.is_none());
        assert!(params.frequency_penalty.is_none());
        assert!(params.presence_penalty.is_none());
        assert!(params.seed.is_none());
        assert!(params.stop_sequences.is_none());
    }

    #[test]
    fn sampling_params_is_empty_when_default() {
        assert!(SamplingParams::default().is_empty());
    }

    #[test]
    fn sampling_params_is_not_empty_with_temperature() {
        let params = SamplingParams::new().with_temperature(0.7);
        assert!(!params.is_empty());
    }

    #[test]
    fn sampling_params_builder_pattern() {
        let params = SamplingParams::new()
            .with_temperature(0.7)
            .with_top_k(40)
            .with_top_p(0.9)
            .with_frequency_penalty(0.5)
            .with_presence_penalty(0.3)
            .with_seed(42)
            .with_stop_sequences(vec!["END".to_string()]);

        assert_eq!(params.temperature, Some(0.7));
        assert_eq!(params.top_k, Some(40));
        assert_eq!(params.top_p, Some(0.9));
        assert_eq!(params.frequency_penalty, Some(0.5));
        assert_eq!(params.presence_penalty, Some(0.3));
        assert_eq!(params.seed, Some(42));
        assert_eq!(params.stop_sequences, Some(vec!["END".to_string()]));
    }

    #[test]
    fn sampling_params_merge_override_takes_precedence() {
        let base = SamplingParams::new().with_temperature(0.5);
        let overrides = SamplingParams::new().with_temperature(0.9);

        let merged = base.merge_with(&overrides);
        assert_eq!(merged.temperature, Some(0.9));
    }

    #[test]
    fn sampling_params_merge_preserves_base_when_override_is_none() {
        let base = SamplingParams::new().with_top_p(0.8).with_temperature(0.5);
        let overrides = SamplingParams::new().with_temperature(0.9);

        let merged = base.merge_with(&overrides);
        assert_eq!(merged.temperature, Some(0.9));
        assert_eq!(merged.top_p, Some(0.8));
    }

    #[test]
    fn sampling_params_merge_both_empty() {
        let base = SamplingParams::default();
        let overrides = SamplingParams::default();
        let merged = base.merge_with(&overrides);
        assert!(merged.is_empty());
    }

    #[test]
    fn sampling_params_serialization_roundtrip() {
        let params = SamplingParams::new().with_temperature(0.7).with_top_k(40);

        let json = serde_json::to_string(&params).unwrap();
        let deserialized: SamplingParams = serde_json::from_str(&json).unwrap();

        assert_eq!(params, deserialized);
    }

    #[test]
    fn sampling_params_serialization_skips_none() {
        let params = SamplingParams::new().with_temperature(0.7);
        let json = serde_json::to_string(&params).unwrap();

        assert!(json.contains("temperature"));
        assert!(!json.contains("top_k"));
        assert!(!json.contains("top_p"));
    }

    #[test]
    fn provider_config_with_sampling() {
        let config = ProviderConfig::new("test-key")
            .with_sampling(SamplingParams::new().with_temperature(0.7));

        assert_eq!(config.sampling.temperature, Some(0.7));
    }

    #[test]
    fn provider_config_with_temperature() {
        let config = ProviderConfig::new("test-key").with_temperature(0.5);
        assert_eq!(config.sampling.temperature, Some(0.5));
    }

    #[test]
    fn provider_config_serialization_roundtrip_with_sampling() {
        let config = ProviderConfig::new("test-key")
            .with_model("claude-3-haiku-20240307")
            .with_temperature(0.7);

        let json = serde_json::to_string(&config).unwrap();
        let deserialized: ProviderConfig = serde_json::from_str(&json).unwrap();

        assert_eq!(config, deserialized);
    }
}
