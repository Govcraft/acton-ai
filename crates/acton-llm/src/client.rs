//! One request or stream per call, shared across provider implementations.

use crate::config::{ReasoningEffort, SamplingParams};
use crate::effort::ThinkingDefault;
use crate::error::LLMError;
use crate::limits::ModelLimits;
use crate::messages::{
    Message, ReasoningState, StopReason, ToolCall, ToolChoice, ToolDefinition, Usage,
};
use crate::models::ListedModel;
use async_trait::async_trait;
use futures::Stream;
use std::fmt;
use std::pin::Pin;

/// One request to a model: the conversation and how to answer it.
///
/// Build it with [`new`](Self::new) and add what applies. New fields can be
/// added without breaking a client that reads only the ones it knows.
///
/// ```
/// use acton_llm::{ClientRequest, Message, ToolChoice};
///
/// let messages = [Message::user("Hello!")];
/// let request = ClientRequest::new(&messages).tool_choice(&ToolChoice::Auto);
/// assert_eq!(request.messages.len(), 1);
/// assert!(request.tools.is_none());
/// ```
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct ClientRequest<'a> {
    /// The conversation so far.
    pub messages: &'a [Message],
    /// The tools the model may call.
    pub tools: Option<&'a [ToolDefinition]>,
    /// Sampling parameters for this request.
    pub sampling: Option<&'a SamplingParams>,
    /// How the model picks a tool. `None` leaves the provider's default.
    pub tool_choice: Option<&'a ToolChoice>,
    /// The most tokens this reply may take, where that is less than the
    /// provider's configured `max_tokens`. A model with a small context
    /// window is asked for a shorter reply, so that the prompt and the reply
    /// fit the window together. `None` leaves the configured limit.
    pub max_tokens: Option<u32>,
    /// The context window to load the model with, for a server that sizes
    /// it request by request: Ollama's `num_ctx`. It is what
    /// [`LLMClient::settle_window`] settled, and has to be the same on every
    /// request, since a different value makes such a server load the model
    /// again. A client for any other kind of server ignores it.
    pub context_window: Option<usize>,
    /// The reasoning levels the model takes, where
    /// [`LLMClient::settle_window`] learned them. A client whose server
    /// takes a level the model lacks without saying so refuses it instead.
    pub reasoning_efforts: Option<&'a [ReasoningEffort]>,
}

impl<'a> ClientRequest<'a> {
    /// A request with no tools, default sampling and the provider's own
    /// tool choice.
    #[must_use]
    pub const fn new(messages: &'a [Message]) -> Self {
        Self {
            messages,
            tools: None,
            sampling: None,
            tool_choice: None,
            max_tokens: None,
            context_window: None,
            reasoning_efforts: None,
        }
    }

    /// Offers these tools to the model.
    #[must_use]
    pub const fn tools(mut self, tools: &'a [ToolDefinition]) -> Self {
        self.tools = Some(tools);
        self
    }

    /// Uses these sampling parameters.
    #[must_use]
    pub const fn sampling(mut self, sampling: &'a SamplingParams) -> Self {
        self.sampling = Some(sampling);
        self
    }

    /// Constrains how the model picks a tool.
    #[must_use]
    pub const fn tool_choice(mut self, tool_choice: &'a ToolChoice) -> Self {
        self.tool_choice = Some(tool_choice);
        self
    }

    /// Asks for a reply of at most `max_tokens`, when the provider's
    /// configured limit is larger.
    #[must_use]
    pub const fn max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Names the context window a server that sizes it per request should
    /// load the model with.
    #[must_use]
    pub const fn context_window(mut self, tokens: usize) -> Self {
        self.context_window = Some(tokens);
        self
    }

    /// Names the reasoning levels the model is known to take.
    #[must_use]
    pub const fn reasoning_efforts(mut self, levels: &'a [ReasoningEffort]) -> Self {
        self.reasoning_efforts = Some(levels);
        self
    }

    /// The reply limit to send: the request's own, never above `configured`.
    #[must_use]
    pub fn reply_limit(&self, configured: u32) -> u32 {
        self.max_tokens
            .map_or(configured, |cap| cap.min(configured))
    }
}

/// What a client and its server settled about the model's context window.
///
/// The answer of [`LLMClient::settle_window`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct WindowSettlement {
    /// What the model takes, as the server has it now.
    pub limits: ModelLimits,
    /// The window to name on every request, as
    /// [`ClientRequest::context_window`]. `None` for a server that fixes the
    /// window itself.
    pub per_request: Option<usize>,
    /// What the person running the program should be told about how the
    /// window was chosen: that a larger one did not fit, or that the model
    /// does not fit the video memory. One sentence each.
    pub notices: Vec<String>,
    /// The reasoning levels the server says the model takes, for a caller
    /// to hand back as [`ClientRequest::reasoning_efforts`]. `None` when it
    /// does not say.
    pub reasoning_efforts: Option<Vec<ReasoningEffort>>,
    /// What the server says the model does when a request names no
    /// reasoning effort. `None` when it says nothing about thinking.
    pub thinking: Option<ThinkingDefault>,
}

impl WindowSettlement {
    /// A window the server fixed: nothing to send, nothing to say.
    #[must_use]
    pub const fn fixed(limits: ModelLimits) -> Self {
        Self {
            limits,
            per_request: None,
            notices: Vec::new(),
            reasoning_efforts: None,
            thinking: None,
        }
    }

    /// A window of `tokens` that every request has to name.
    #[must_use]
    pub const fn per_request(tokens: usize) -> Self {
        Self {
            limits: ModelLimits::new(tokens),
            per_request: Some(tokens),
            notices: Vec::new(),
            reasoning_efforts: None,
            thinking: None,
        }
    }

    /// Adds something the person should be told.
    #[must_use]
    pub fn with_notice(mut self, notice: impl Into<String>) -> Self {
        self.notices.push(notice.into());
        self
    }
}

/// A streaming event from an LLM provider.
///
/// Marked `#[non_exhaustive]`: match with a wildcard arm.
#[derive(Clone)]
#[non_exhaustive]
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
    /// Reasoning the provider wants handed back with this reply's
    /// assistant message on the next request of the turn. Arrives at most
    /// once, before [`Self::End`]. Not for showing: see [`ReasoningState`].
    ReasoningState {
        /// What to keep on the assistant message.
        state: ReasoningState,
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
            Self::ReasoningState { state } => f
                .debug_struct("ReasoningState")
                .field("state", state)
                .finish(),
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
///
/// Build one with [`new`](Self::new):
///
/// ```
/// use acton_llm::{LLMClientResponse, StopReason, Usage};
///
/// let reply = LLMClientResponse::new("Hi", StopReason::EndTurn).with_usage(Usage {
///     input_tokens: 3,
///     output_tokens: 1,
///     ..Usage::default()
/// });
/// assert_eq!(reply.content, "Hi");
/// ```
#[derive(Clone)]
#[non_exhaustive]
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
    /// Reasoning to hand back with this reply's assistant message on the
    /// next request of the turn. `None` from a provider that has none.
    pub reasoning_state: Option<ReasoningState>,
}

impl LLMClientResponse {
    /// An answer with no reasoning, no tool calls and no reported usage.
    #[must_use]
    pub fn new(content: impl Into<String>, stop_reason: StopReason) -> Self {
        Self {
            content: content.into(),
            reasoning: None,
            tool_calls: Vec::new(),
            stop_reason,
            usage: Usage::default(),
            reasoning_state: None,
        }
    }

    /// Adds reasoning to hand back on the next request of the turn.
    #[must_use]
    pub fn with_reasoning_state(mut self, state: ReasoningState) -> Self {
        self.reasoning_state = Some(state);
        self
    }

    /// Adds reasoning text the provider shared.
    #[must_use]
    pub fn with_reasoning(mut self, reasoning: impl Into<String>) -> Self {
        self.reasoning = Some(reasoning.into());
        self
    }

    /// Adds the tool calls the model asked for.
    #[must_use]
    pub fn with_tool_calls(mut self, tool_calls: Vec<ToolCall>) -> Self {
        self.tool_calls = tool_calls;
        self
    }

    /// Adds the token usage the provider reported.
    #[must_use]
    pub const fn with_usage(mut self, usage: Usage) -> Self {
        self.usage = usage;
        self
    }

    /// The same reply as a stream that is already complete: reasoning,
    /// the answer, each tool call, then the end.
    pub fn into_stream(self) -> LLMEventStream {
        let mut events = vec![LLMStreamEvent::Start { id: String::new() }];
        if let Some(text) = self.reasoning {
            events.push(LLMStreamEvent::Reasoning { text });
        }
        if !self.content.is_empty() {
            events.push(LLMStreamEvent::Token { text: self.content });
        }
        events.extend(
            self.tool_calls
                .into_iter()
                .map(|tool_call| LLMStreamEvent::ToolCall { tool_call }),
        );
        if let Some(state) = self.reasoning_state {
            events.push(LLMStreamEvent::ReasoningState { state });
        }
        events.push(LLMStreamEvent::End {
            stop_reason: self.stop_reason,
            usage: self.usage,
        });
        Box::pin(futures::stream::iter(events.into_iter().map(Ok)))
    }
}

impl fmt::Debug for LLMClientResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LLMClientResponse")
            .field("content", &self.content)
            .field("reasoning", &self.reasoning.as_ref().map(|_| "[redacted]"))
            .field("tool_calls", &self.tool_calls)
            .field("stop_reason", &self.stop_reason)
            .field("usage", &self.usage)
            .field("reasoning_state", &self.reasoning_state)
            .finish()
    }
}

/// Type alias for boxed stream of LLM events.
pub type LLMEventStream = Pin<Box<dyn Stream<Item = Result<LLMStreamEvent, LLMError>> + Send>>;

/// A client for one model API.
///
/// Implement it to connect a model this crate has no client for. Only
/// [`send_request`](Self::send_request) and
/// [`provider_name`](Self::provider_name) are required:
///
/// ```
/// use acton_llm::{ClientRequest, LLMClient, LLMClientResponse, LLMError, StopReason};
/// use async_trait::async_trait;
///
/// #[derive(Debug)]
/// struct Echo;
///
/// #[async_trait]
/// impl LLMClient for Echo {
///     async fn send_request(
///         &self,
///         request: ClientRequest<'_>,
///     ) -> Result<LLMClientResponse, LLMError> {
///         let last = request.messages.last().map(|m| m.text().into_owned());
///         Ok(LLMClientResponse::new(last.unwrap_or_default(), StopReason::EndTurn))
///     }
///
///     fn provider_name(&self) -> &'static str {
///         "echo"
///     }
/// }
/// ```
///
/// # What a client must do
///
/// - **Report failures with the right [`LLMError`].** A caller decides what
///   to retry from it: [`LLMError::rate_limited`] is waited out,
///   [`LLMError::network`] and [`LLMError::timeout`] count as transient, and
///   [`LLMError::invalid_request`] is never sent again.
/// - **Be safe to drop.** A caller cancels a request by dropping its future
///   or its stream, at any `.await`. Hold nothing that a drop leaves broken.
/// - **Check the images.** [`validate_images`](crate::validate_images) rejects
///   what no provider accepts. Return [`LLMError::invalid_request`] if the
///   model takes no images at all.
///
/// # Example
///
/// ```no_run
/// use acton_llm::{AnthropicClient, ClientRequest, LLMClient, Message, ProviderConfig};
/// # async fn example() -> Result<(), acton_llm::LLMError> {
///
/// let config = ProviderConfig::anthropic("api-key");
/// let client = AnthropicClient::new(config)?;
///
/// let messages = vec![Message::user("Hello!")];
/// let response = client.send_request(ClientRequest::new(&messages)).await?;
/// # Ok(())
/// # }
/// ```
#[async_trait]
pub trait LLMClient: Send + Sync + std::fmt::Debug {
    /// Sends a request and waits for the whole reply.
    ///
    /// # Errors
    ///
    /// Returns an error if the request fails.
    async fn send_request(&self, request: ClientRequest<'_>)
        -> Result<LLMClientResponse, LLMError>;

    /// Sends a request and returns the reply as it arrives.
    ///
    /// The default waits for [`send_request`](Self::send_request) and hands
    /// back its reply as one finished stream. Override it for a model that
    /// streams.
    ///
    /// # Errors
    ///
    /// Returns an error if the request fails to start.
    async fn send_streaming_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMEventStream, LLMError> {
        Ok(self.send_request(request).await?.into_stream())
    }

    /// Asks the server how much the model this client sends to can take.
    ///
    /// A runtime calls this once, when it starts, for a model whose size it
    /// was not told, and bounds every request by the answer. `None` means
    /// the server does not say, which is the default: a client for a model
    /// with a fixed, known window should answer with it.
    ///
    /// For a local server the answer is the window the model is *loaded*
    /// with, which is often far less than the model was trained with.
    async fn model_limits(&self) -> Option<ModelLimits> {
        None
    }

    /// Settles the context window with the server before the first request.
    ///
    /// `wanted` is the window the user set, when they set one. A runtime
    /// calls this once, when it starts, and from then on sizes every request
    /// by the answer and passes
    /// [`per_request`](WindowSettlement::per_request) back on each one as
    /// [`ClientRequest::context_window`].
    ///
    /// Most servers fix the window themselves, so the default only reports
    /// what [`model_limits`](Self::model_limits) says. A client for a server
    /// that loads the model with whatever window a request names, as Ollama
    /// does, chooses one here.
    ///
    /// # Errors
    ///
    /// Returns an error when the server cannot give the window the user set,
    /// or is not the kind of server this client speaks to. A runtime should
    /// refuse to start on it, since every request would fail or be cut
    /// short. A server that is not reachable is not an error here: the
    /// first request says so.
    async fn settle_window(
        &self,
        wanted: Option<usize>,
    ) -> Result<Option<WindowSettlement>, LLMError> {
        let _ = wanted;
        Ok(self.model_limits().await.map(WindowSettlement::fixed))
    }

    /// Asks the server what its model does when a request names no reasoning
    /// effort, for a server that says so only when asked again.
    ///
    /// [`settle_window`](Self::settle_window) carries the answer where it
    /// comes with the size of the window. This one may take several
    /// requests, so a program asks beside its other work and goes on without
    /// the answer. It never runs the model and sends nothing of a person's.
    /// `None`, which is the default, when the server does not say.
    async fn model_thinking(&self) -> Option<ThinkingDefault> {
        None
    }

    /// Asks the service which models it has, for a person to choose from.
    ///
    /// `None` means that the client can't say, which is the default. A
    /// program may call this at any time, so it must not disturb a request
    /// that is under way.
    ///
    /// # Errors
    ///
    /// Whatever the request fails with: a refused key, a sign-in that has
    /// ended, a server that is not there.
    async fn available_models(&self) -> Result<Option<Vec<ListedModel>>, LLMError> {
        Ok(None)
    }

    /// Returns the name of this provider for logging/metrics.
    fn provider_name(&self) -> &'static str;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_can_lower_the_reply_limit_and_never_raise_it() {
        let request = ClientRequest::new(&[]);
        assert_eq!(request.reply_limit(4_096), 4_096);
        assert_eq!(request.max_tokens(2_048).reply_limit(4_096), 2_048);
        assert_eq!(request.max_tokens(100_000).reply_limit(4_096), 4_096);
    }

    #[derive(Debug)]
    struct Fixed;

    #[async_trait]
    impl LLMClient for Fixed {
        async fn send_request(
            &self,
            request: ClientRequest<'_>,
        ) -> Result<LLMClientResponse, LLMError> {
            Ok(
                LLMClientResponse::new(request.messages.len().to_string(), StopReason::ToolUse)
                    .with_reasoning("because")
                    .with_tool_calls(vec![ToolCall {
                        id: "tc_1".to_string(),
                        name: "search".to_string(),
                        arguments: serde_json::json!({}),
                    }])
                    .with_usage(Usage {
                        output_tokens: 7,
                        ..Usage::default()
                    }),
            )
        }

        fn provider_name(&self) -> &'static str {
            "fixed"
        }
    }

    #[tokio::test]
    async fn the_default_stream_replays_the_whole_reply_in_order() {
        use futures::TryStreamExt;

        let messages = [Message::user("a"), Message::user("b")];
        let events: Vec<LLMStreamEvent> = Fixed
            .send_streaming_request(ClientRequest::new(&messages))
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        assert!(matches!(&events[0], LLMStreamEvent::Start { .. }));
        assert!(matches!(&events[1], LLMStreamEvent::Reasoning { text } if text == "because"));
        assert!(matches!(&events[2], LLMStreamEvent::Token { text } if text == "2"));
        assert!(
            matches!(&events[3], LLMStreamEvent::ToolCall { tool_call } if tool_call.id == "tc_1")
        );
        assert!(matches!(
            &events[4],
            LLMStreamEvent::End { stop_reason: StopReason::ToolUse, usage } if usage.output_tokens == 7
        ));
        assert_eq!(events.len(), 5);
    }

    #[test]
    fn a_request_carries_only_what_was_added() {
        let messages = [Message::user("a")];
        let sampling = SamplingParams::default();
        let request = ClientRequest::new(&messages).sampling(&sampling);
        assert!(request.sampling.is_some());
        assert!(request.tools.is_none());
        assert!(request.tool_choice.is_none());
    }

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
            reasoning_state: None,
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
            reasoning_state: None,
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
