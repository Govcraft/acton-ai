//! One request or stream per call, shared across provider implementations.

use crate::config::SamplingParams;
use crate::error::LLMError;
use crate::messages::{Message, StopReason, ToolCall, ToolChoice, ToolDefinition, Usage};
use async_trait::async_trait;
use futures::Stream;
use std::fmt;
use std::pin::Pin;

/// A streaming event from an LLM provider.
#[derive(Clone)]
pub enum LLMStreamEvent {
    /// Stream has started with the given response ID
    Start {
        /// The response ID from the provider
        id: String,
    },
    /// A text token was generated
    Token {
        /// The text content of the token
        text: String,
    },
    /// Provider-supplied reasoning, separate from the answer in [`Self::Token`].
    Reasoning {
        /// Append in arrival order. May contain sensitive information.
        text: String,
    },
    /// A tool call was generated
    ToolCall {
        /// The tool call details
        tool_call: ToolCall,
    },
    /// The stream has ended
    End {
        /// The reason the stream ended
        stop_reason: StopReason,
        /// Token usage the provider reported for this stream.
        ///
        /// [`Usage::default()`] when the provider reported none — an
        /// OpenAI-compatible server that ignores `stream_options`, for
        /// instance. Absent usage degrades, it never errors.
        usage: Usage,
    },
    /// An error occurred during streaming
    Error {
        /// The type of error
        error_type: String,
        /// The error message
        message: String,
    },
}

// Do not expose reasoning through diagnostics. Only consumers explicitly
// handling the reasoning event should see its text.
impl fmt::Debug for LLMStreamEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Start { id } => f.debug_struct("Start").field("id", id).finish(),
            Self::Token { text } => f.debug_struct("Token").field("text", text).finish(),
            Self::Reasoning { .. } => f.debug_struct("Reasoning").finish_non_exhaustive(),
            Self::ToolCall { tool_call } => f
                .debug_struct("ToolCall")
                .field("tool_call", tool_call)
                .finish(),
            Self::End { stop_reason, usage } => f
                .debug_struct("End")
                .field("stop_reason", stop_reason)
                .field("usage", usage)
                .finish(),
            Self::Error {
                error_type,
                message,
            } => f
                .debug_struct("Error")
                .field("error_type", error_type)
                .field("message", message)
                .finish(),
        }
    }
}

/// Response from a non-streaming LLM request.
#[derive(Clone)]
pub struct LLMClientResponse {
    /// The generated answer, separate from [`Self::reasoning`].
    pub content: String,
    /// Reasoning text the provider chose to share. May be a summary.
    ///
    /// `None` when absent, empty or redacted. Treat as sensitive data.
    pub reasoning: Option<String>,
    /// Tool calls requested by the model
    pub tool_calls: Vec<ToolCall>,
    /// The reason the model stopped generating
    pub stop_reason: StopReason,
    /// Token usage the provider reported for this request.
    ///
    /// [`Usage::default()`] when the provider reported none.
    pub usage: Usage,
}

impl fmt::Debug for LLMClientResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LLMClientResponse")
            .field("content", &self.content)
            .field("reasoning", &self.reasoning.as_ref().map(|_| "[redacted]"))
            .field("tool_calls", &self.tool_calls)
            .field("stop_reason", &self.stop_reason)
            .field("usage", &self.usage)
            .finish()
    }
}

/// Type alias for boxed stream of LLM events.
pub type LLMEventStream = Pin<Box<dyn Stream<Item = Result<LLMStreamEvent, LLMError>> + Send>>;

/// Trait for LLM API clients.
///
/// Implementations translate provider-specific formats into shared messages.
///
/// # Example
///
/// ```no_run
/// use acton_llm::{LLMClient, ProviderConfig, Message, AnthropicClient};
/// # async fn example() -> Result<(), acton_llm::LLMError> {
///
/// let config = ProviderConfig::anthropic("api-key");
/// let client = AnthropicClient::new(config)?;
///
/// let messages = vec![Message::user("Hello!")];
/// let response = client.send_request(&messages, None, None, None).await?;
/// # Ok(())
/// # }
/// ```
#[async_trait]
pub trait LLMClient: Send + Sync + std::fmt::Debug {
    /// Sends a non-streaming request to the LLM.
    ///
    /// # Arguments
    ///
    /// * `messages` - The conversation messages
    /// * `tools` - Optional tool definitions available to the LLM
    /// * `sampling` - Optional sampling parameters for this request
    /// * `tool_choice` - Optional constraint on how the model picks a tool.
    ///   `None` omits the field from the wire request, leaving the
    ///   provider's default in force.
    ///
    /// # Returns
    ///
    /// The complete response from the LLM.
    ///
    /// # Errors
    ///
    /// Returns an error if the request fails.
    async fn send_request(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
        sampling: Option<&SamplingParams>,
        tool_choice: Option<&ToolChoice>,
    ) -> Result<LLMClientResponse, LLMError>;

    /// Sends a streaming request to the LLM.
    ///
    /// # Arguments
    ///
    /// * `messages` - The conversation messages
    /// * `tools` - Optional tool definitions available to the LLM
    /// * `sampling` - Optional sampling parameters for this request
    /// * `tool_choice` - Optional constraint on how the model picks a tool.
    ///   `None` omits the field from the wire request, leaving the
    ///   provider's default in force.
    ///
    /// # Returns
    ///
    /// A stream of events from the LLM.
    ///
    /// # Errors
    ///
    /// Returns an error if the request fails to start.
    async fn send_streaming_request(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
        sampling: Option<&SamplingParams>,
        tool_choice: Option<&ToolChoice>,
    ) -> Result<LLMEventStream, LLMError>;

    /// Returns the name of this provider for logging/metrics.
    fn provider_name(&self) -> &'static str;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llm_stream_event_is_debug() {
        let event = LLMStreamEvent::Token {
            text: "Hello".to_string(),
        };
        let debug_str = format!("{:?}", event);
        assert!(debug_str.contains("Token"));
        assert!(debug_str.contains("Hello"));
    }

    #[test]
    fn llm_stream_event_is_clone() {
        let event = LLMStreamEvent::Start {
            id: "test-id".to_string(),
        };
        let cloned = event.clone();
        assert!(matches!(cloned, LLMStreamEvent::Start { id } if id == "test-id"));
    }

    #[test]
    fn llm_client_response_is_debug() {
        let response = LLMClientResponse {
            content: "Hello".to_string(),
            reasoning: Some("private reasoning".to_string()),
            tool_calls: vec![],
            stop_reason: StopReason::EndTurn,
            usage: Usage::default(),
        };
        let debug_str = format!("{:?}", response);
        assert!(debug_str.contains("Hello"));
        assert!(debug_str.contains("EndTurn"));
        assert!(!debug_str.contains("private reasoning"));
        let event = LLMStreamEvent::Reasoning {
            text: "private reasoning".to_string(),
        };
        assert!(!format!("{event:?}").contains("private reasoning"));
    }

    #[test]
    fn llm_client_response_is_clone() {
        let response = LLMClientResponse {
            content: "Hello".to_string(),
            reasoning: None,
            tool_calls: vec![],
            stop_reason: StopReason::EndTurn,
            usage: Usage {
                input_tokens: 3,
                output_tokens: 4,
                ..Usage::default()
            },
        };
        let cloned = response.clone();
        assert_eq!(cloned.content, "Hello");
        assert_eq!(cloned.stop_reason, StopReason::EndTurn);
        assert_eq!(cloned.usage.input_tokens, 3);
        assert_eq!(cloned.usage.output_tokens, 4);
    }

    #[test]
    fn llm_stream_event_error_variant() {
        let event = LLMStreamEvent::Error {
            error_type: "rate_limit".to_string(),
            message: "Too many requests".to_string(),
        };
        assert!(matches!(
            event,
            LLMStreamEvent::Error { error_type, message }
            if error_type == "rate_limit" && message == "Too many requests"
        ));
    }

    #[test]
    fn llm_stream_event_end_variant() {
        let event = LLMStreamEvent::End {
            stop_reason: StopReason::ToolUse,
            usage: Usage {
                output_tokens: 12,
                ..Usage::default()
            },
        };
        assert!(matches!(
            event,
            LLMStreamEvent::End { stop_reason, usage }
            if stop_reason == StopReason::ToolUse && usage.output_tokens == 12
        ));
    }

    #[test]
    fn llm_stream_event_tool_call_variant() {
        let tool_call = ToolCall {
            id: "tc_123".to_string(),
            name: "search".to_string(),
            arguments: serde_json::json!({"query": "test"}),
        };
        let event = LLMStreamEvent::ToolCall {
            tool_call: tool_call.clone(),
        };
        assert!(matches!(
            event,
            LLMStreamEvent::ToolCall { tool_call: tc }
            if tc.id == "tc_123" && tc.name == "search"
        ));
    }
}
