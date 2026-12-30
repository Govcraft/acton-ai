//! LLM provider module.
//!
//! This module contains the LLM Provider actor implementation, API clients for
//! Anthropic and OpenAI-compatible endpoints, and streaming message handling
//! for token-by-token responses.

mod describe;
pub(crate) mod failover;
pub(crate) mod outages;
pub(crate) mod pacer;
mod provider;
mod streaming;

/// The log target of what a provider's actor does.
pub(crate) const PROVIDER_LOG: &str = "acton_ai::llm::provider";

/// The log target of requests that failed, a part of the one above.
pub(crate) const REQUEST_LOG: &str = "acton_ai::llm::provider::requests";

pub use acton_llm::{
    async_trait, AnthropicClient, BrokenToolCall, CircuitBreakerConfig, ClientRequest, ExtraBody,
    JsonSchemaFormat, LLMClient, LLMClientResponse, LLMError, LLMErrorKind, LLMEventStream,
    LLMStreamEvent, ListedModel, ModelLimits, OllamaClient, OpenAIClient, OpenAiApi,
    ProviderConfig, ProviderType, RateLimitConfig, ReasoningEffort, ReasoningField, ResponseFormat,
    RetryConfig, SamplingParams, ThinkingDefault, Unset, WindowSettlement, DEFAULT_COOLDOWN,
    DEFAULT_FAILURE_THRESHOLD,
};
pub(crate) use acton_llm::{describes_model_tool_fault, names_the_token_limit, sanitize};
pub(crate) use describe::{AskThinking, TakeSampling, ThinkingLearned};
pub use describe::{DescribeModel, HoldWindow, ModelDescription};
pub use failover::{CheckHealth, FailoverEvent, ProviderHealth, StoodIn};
pub(crate) use pacer::RequestPacer;
pub use provider::{InitLLMProvider, LLMProvider};
pub(crate) use provider::{JoinOutages, SendNothingMore, ShareLimit, WhenIdle};
pub use streaming::{ActiveStream, StreamAccumulator};
