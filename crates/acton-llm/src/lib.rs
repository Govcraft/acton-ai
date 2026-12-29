#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

pub mod breaker;
mod claude;
mod config;
mod content;
mod effort;
mod error;
mod extra_body;
pub mod limits;
mod messages;
mod models;
mod openai_api;
pub mod sanitize;

pub use config::{
    CircuitBreakerConfig, JsonSchemaFormat, ProviderConfig, ProviderType, RateLimitConfig,
    ReasoningEffort, ReasoningField, ResponseFormat, RetryConfig, SamplingParams, DEFAULT_COOLDOWN,
    DEFAULT_FAILURE_THRESHOLD,
};
pub use content::{
    sniff_media_type, validate_images, Content, ContentPart, Image, ImageDetail, ImageSource,
    DEFAULT_IMAGE_TOKENS, SUPPORTED_IMAGE_MEDIA_TYPES,
};
pub use effort::{
    check_configured_effort, check_effort, efforts_from_ollama_show, fallback_effort,
    takes_no_effort, thinking_from_lmstudio_models, thinking_from_model_list,
    thinking_from_ollama_show, thinking_from_prompts, ModelEfforts, ThinkingDefault, Unset,
};
pub use error::{
    describes_model_tool_fault, names_the_token_limit, BrokenToolCall, LLMError, LLMErrorKind,
};
pub use extra_body::ExtraBody;
pub use limits::{catalog_limits, ModelLimits};
pub use messages::{
    Message, MessageRole, ReasoningKept, ReasoningPlace, ReasoningSize, ReasoningState, ReplyPart,
    StopReason, ToolCall, ToolChoice, ToolDefinition, Usage,
};
pub use models::{models_in, ListedModel};
pub use openai_api::{OpenAiApi, SettingRules};
pub use sanitize::sanitize_history;

#[cfg(feature = "transport")]
mod anthropic;
#[cfg(feature = "client")]
mod client;
#[cfg(feature = "transport")]
mod ollama;
#[cfg(feature = "transport")]
mod openai;
#[cfg(feature = "transport")]
mod responses;
#[cfg(feature = "transport")]
mod sse;
#[cfg(feature = "transport")]
mod transport;

#[cfg(feature = "transport")]
pub use anthropic::AnthropicClient;
/// The attribute an implementation of [`LLMClient`] is written with,
/// re-exported so a custom client does not need its own dependency on
/// `async-trait`.
#[cfg(feature = "client")]
pub use async_trait::async_trait;
#[cfg(feature = "client")]
pub use client::{
    ClientRequest, LLMClient, LLMClientResponse, LLMEventStream, LLMStreamEvent, WindowSettlement,
};
#[cfg(feature = "transport")]
pub use ollama::{OllamaClient, OLLAMA_DEFAULT_WINDOW, OLLAMA_WORKABLE_WINDOW};
#[cfg(feature = "transport")]
pub use openai::OpenAIClient;
#[cfg(feature = "transport")]
pub use responses::{AccessToken, AccessTokens, PlanModel, ResponsesClient, CHATGPT_USAGE_URL};
#[cfg(feature = "transport")]
use std::sync::Arc;

/// Construct a client from a provider configuration. Reuse it across requests.
///
/// [`ProviderConfig::openai_compatible`] selects the OpenAI protocol for a
/// custom endpoint. [`ProviderConfig::openai_api`] says which of OpenAI's two
/// APIs that is. [`ProviderConfig::anthropic`] selects the Messages API.
/// Pass [`ProviderConfig::sampling`] to each request that should use those
/// parameters. Provider-level [`extra_body`](ProviderConfig::extra_body) fields
/// apply to every request, even when no sampling parameters are supplied.
/// The client does not execute tools or apply retry policy.
///
/// # Errors
///
/// Returns an [`LLMError`] if the HTTP client cannot be initialized, if the
/// configuration sets something the Responses API does not take, or if the configuration is for a [`ProviderType::Custom`] client, which only
/// the application can supply.
#[cfg(feature = "transport")]
pub fn build_client(config: &ProviderConfig) -> Result<Arc<dyn LLMClient>, LLMError> {
    match &config.provider_type {
        ProviderType::Anthropic => {
            AnthropicClient::new(config.clone()).map(|c| Arc::new(c) as Arc<dyn LLMClient>)
        }
        ProviderType::OpenAI { .. } if config.openai_api() == Some(OpenAiApi::Responses) => {
            ResponsesClient::with_key(config).map(|c| Arc::new(c) as Arc<dyn LLMClient>)
        }
        ProviderType::OpenAI { base_url } => {
            OpenAIClient::new(base_url.clone(), config).map(|c| Arc::new(c) as Arc<dyn LLMClient>)
        }
        ProviderType::Ollama { base_url } => {
            OllamaClient::new(base_url, config).map(|c| Arc::new(c) as Arc<dyn LLMClient>)
        }
        ProviderType::Custom => Err(LLMError::invalid_config(
            "provider_type",
            "a custom provider has no built-in client; supply your own LLMClient",
        )),
        ProviderType::ChatGptPlan { .. } => Err(LLMError::invalid_config(
            "provider_type",
            "a ChatGPT plan provider needs the access tokens of a sign-in; build it with \
             ResponsesClient::new(config, tokens)",
        )),
    }
}

/// Select AWS-LC on first use and verify the process-wide rustls provider.
///
/// FIPS builds check this automatically when constructing their clients.
/// Applications with other rustls users can call it during startup, before
/// their first TLS connection.
///
/// # Errors
///
/// Returns a configuration error if the active provider does not report
/// FIPS mode. A process-wide default cannot be replaced once installed.
#[cfg(feature = "fips")]
pub fn ensure_fips() -> Result<(), LLMError> {
    use rustls::crypto::CryptoProvider;
    if CryptoProvider::get_default().is_none() {
        // Another thread may install the provider concurrently. Always check
        // the active provider, even when this thread lost that race.
        let _ = rustls::crypto::default_fips_provider().install_default();
    }
    if CryptoProvider::get_default().is_some_and(|provider| provider.fips()) {
        Ok(())
    } else {
        Err(LLMError::invalid_config(
            "fips",
            "the active rustls provider is not operating in FIPS mode",
        ))
    }
}

#[cfg(all(test, feature = "transport"))]
mod tests {
    use super::*;

    #[test]
    fn build_client_selects_the_providers_wire_protocol() -> Result<(), LLMError> {
        let custom = ProviderConfig::openai_compatible("http://127.0.0.1:8080/v1", "model");
        for (config, protocol) in [
            (ProviderConfig::anthropic("key"), "anthropic"),
            (ProviderConfig::openai("key"), "openai"),
            (ProviderConfig::ollama("model"), "ollama"),
            (custom, "openai"),
        ] {
            assert_eq!(build_client(&config)?.provider_name(), protocol);
        }
        Ok(())
    }
}
