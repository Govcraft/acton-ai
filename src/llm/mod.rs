//! LLM provider module.
//!
//! This module contains the LLM Provider actor implementation, API clients for
//! Anthropic and OpenAI-compatible endpoints, and streaming message handling
//! for token-by-token responses.

pub(crate) mod failover;
mod provider;
mod streaming;

pub use acton_llm::{
    async_trait, AnthropicClient, CircuitBreakerConfig, ClientRequest, ExtraBody, JsonSchemaFormat,
    LLMClient, LLMClientResponse, LLMError, LLMErrorKind, LLMEventStream, LLMStreamEvent,
    OpenAIClient, ProviderConfig, ProviderType, RateLimitConfig, ReasoningEffort, ResponseFormat,
    RetryConfig, SamplingParams, DEFAULT_COOLDOWN, DEFAULT_FAILURE_THRESHOLD,
};
pub(crate) use acton_llm::{describes_model_tool_fault, sanitize};
pub use failover::{CheckHealth, FailoverEvent, ProviderHealth};
pub use provider::{InitLLMProvider, LLMProvider};
pub use streaming::{ActiveStream, StreamAccumulator};
