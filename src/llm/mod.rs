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

/// The log target of the requests to a provider and what came of them.
pub(crate) const REQUEST_LOG: &str = "acton_ai::llm::provider";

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
pub use failover::{CheckHealth, FailoverEvent, ProviderHealth};
pub(crate) use pacer::RequestPacer;
pub use provider::{InitLLMProvider, LLMProvider};
pub(crate) use provider::{SendNothingMore, ShareLimit, WhenIdle};
pub use streaming::{ActiveStream, StreamAccumulator};
