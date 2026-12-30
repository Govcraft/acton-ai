//! Core message type definitions.
//!
//! All messages implement Send + Sync + Debug + Clone + 'static as required by acton-reactive.

use crate::error::AgentError;
use crate::llm::SamplingParams;
use crate::stream::CollectedResponse;
use crate::types::{AgentId, CorrelationId, TaskId, TurnId};
pub use acton_llm::{
    Content, ContentPart, Image, ImageDetail, ImageSource, Message, MessageRole, ReasoningState,
    StopReason, ToolCall, ToolChoice, ToolDefinition, Usage,
};
use acton_reactive::prelude::*;
use serde::{Deserialize, Serialize};
use std::time::Duration;

// =============================================================================
// Agent Lifecycle Messages
// =============================================================================

/// Request for agent status.
#[acton_message]
#[derive(Serialize, Deserialize)]
pub struct GetAgentStatus {
    /// The ID of the agent to query
    pub agent_id: AgentId,
}

/// Response with agent status.
#[acton_message]
#[derive(Serialize, Deserialize)]
pub struct AgentStatusResponse {
    /// The ID of the agent
    pub agent_id: AgentId,
    /// The current state of the agent
    pub state: String,
    /// Number of messages in conversation
    pub conversation_length: usize,
}

/// User prompt sent to an agent, which replies with an [`AgentAnswer`].
///
/// Asking waits 30 seconds by default, which a turn can easily exceed. Use
/// `ask_with_timeout` to wait longer.
#[acton_message]
#[derive(Serialize, Deserialize)]
pub struct UserPrompt {
    /// Unique identifier for this request-response cycle
    pub correlation_id: CorrelationId,
    /// The user's message content
    pub content: String,
}

impl UserPrompt {
    /// Creates a new UserPrompt with a fresh correlation ID.
    #[must_use]
    pub fn new(content: impl Into<String>) -> Self {
        Self {
            correlation_id: CorrelationId::new(),
            content: content.into(),
        }
    }
}

impl Request for UserPrompt {
    type Response = AgentAnswer;
}

/// An agent's reply to a [`UserPrompt`].
#[acton_message]
pub struct AgentAnswer {
    /// The prompt's [`correlation_id`](UserPrompt::correlation_id).
    pub correlation_id: CorrelationId,
    /// The answer, or why there is none.
    pub result: Result<CollectedResponse, AgentError>,
}

/// Asks an agent to stop working on a prompt.
///
/// The prompt's asker receives an [`AgentAnswer`] whose error is
/// [`AgentErrorKind::Cancelled`](crate::error::AgentErrorKind::Cancelled).
/// Cancelling a prompt the agent is not working on does nothing.
#[acton_message]
#[derive(PartialEq, Eq, Serialize, Deserialize)]
pub struct CancelPrompt {
    /// The [`UserPrompt::correlation_id`] to stop.
    pub correlation_id: CorrelationId,
}

/// Request the current status of an agent (read-only).
#[acton_message]
#[derive(Serialize, Deserialize)]
pub struct GetStatus;

impl Request for GetStatus {
    type Response = AgentStatusResponse;
}

/// Internal message to update agent state.
#[acton_message]
#[derive(Serialize, Deserialize)]
pub struct UpdateState {
    /// The new state string
    pub new_state: String,
}

/// Request to the LLM provider.
#[acton_message]
#[derive(Serialize, Deserialize)]
#[non_exhaustive]
pub struct LLMRequest {
    /// Correlation ID for matching request to response
    pub correlation_id: CorrelationId,
    /// The agent making the request
    pub agent_id: AgentId,
    /// The messages to send to the LLM
    pub messages: Vec<Message>,
    /// Optional tool definitions available to the LLM
    pub tools: Option<Vec<ToolDefinition>>,
    /// Optional sampling parameters for this request
    pub sampling: Option<SamplingParams>,
    /// How the model should choose among `tools`.
    ///
    /// `None` (the default) omits the field from the wire request, so the
    /// provider's own default applies — that is the behavior every request
    /// had before this field existed.
    pub tool_choice: Option<ToolChoice>,
    /// The most tokens the reply may take, where that is less than the
    /// provider's own `max_tokens`.
    ///
    /// The prompt and the reply share the model's context window, so a
    /// prompt that fills most of a small window leaves less than the
    /// configured limit for the reply. `None` (the default) leaves the
    /// provider's limit in force; a larger value is ignored.
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// Whether each tool call in the reply is named with an id of ours, a
    /// [`ToolCallId`](crate::types::ToolCallId), in place of the provider's.
    ///
    /// A provider's ids are strings of its own making that another provider
    /// may refuse. A turn whose tool calls are kept in a history asks for
    /// ids every provider accepts, from the moment the call arrives, so the
    /// call is the same bytes in every later request. `false` (the default)
    /// passes the provider's ids on.
    #[serde(default)]
    pub own_call_ids: bool,
    /// The size of the context window the turn began with, in tokens.
    ///
    /// For a provider whose server loads the model with the window each
    /// request names, as Ollama does. The history was cut to this size, so
    /// a request that named a smaller one, set while the turn runs, would
    /// lose its beginning at the server without a word. A size the provider
    /// never had is ignored. So is any size where a provider names none, and
    /// on a request that goes to its fallback model. `None` (the default)
    /// names the provider's current one.
    #[serde(default)]
    pub context_window: Option<usize>,
}

/// Asks a provider to stop working on one request.
///
/// Send it to the provider actor that was sent the [`LLMRequest`]. A request
/// still waiting out a rate limit is never sent, and one already on the wire
/// has its connection closed, so the provider stops generating. Either way
/// the round ends with one [`LLMStreamEnd`] whose stop reason is
/// [`StopReason::Error`], and the provider's circuit breaker is unaffected.
///
/// Cancelling a request that has already finished does nothing.
#[acton_message]
#[derive(PartialEq, Eq, Serialize, Deserialize)]
pub struct CancelRequest {
    /// The [`LLMRequest::correlation_id`] to stop.
    pub correlation_id: CorrelationId,
}

impl LLMRequest {
    /// Creates a simple request with just user content.
    ///
    /// IDs are generated internally - users don't need to manage them.
    /// This is the simplest way to create an LLM request.
    ///
    /// # Example
    ///
    /// ```
    /// use acton_ai::messages::LLMRequest;
    ///
    /// let request = LLMRequest::simple("What is the capital of France?");
    /// assert!(!request.messages.is_empty());
    /// ```
    #[must_use]
    pub fn simple(content: impl Into<Content>) -> Self {
        Self {
            correlation_id: CorrelationId::new(),
            agent_id: AgentId::new(),
            messages: vec![Message::user(content)],
            tools: None,
            sampling: None,
            tool_choice: None,
            max_tokens: None,
            own_call_ids: false,
            context_window: None,
        }
    }

    /// Creates a request with a system prompt and user content.
    ///
    /// IDs are generated internally.
    ///
    /// # Example
    ///
    /// ```
    /// use acton_ai::messages::LLMRequest;
    ///
    /// let request = LLMRequest::with_system(
    ///     "You are a helpful assistant.",
    ///     "What is 2 + 2?"
    /// );
    /// assert_eq!(request.messages.len(), 2);
    /// ```
    #[must_use]
    pub fn with_system(system: impl Into<Content>, content: impl Into<Content>) -> Self {
        Self {
            correlation_id: CorrelationId::new(),
            agent_id: AgentId::new(),
            messages: vec![Message::system(system), Message::user(content)],
            tools: None,
            sampling: None,
            tool_choice: None,
            max_tokens: None,
            own_call_ids: false,
            context_window: None,
        }
    }

    /// Creates a builder for advanced request configuration.
    ///
    /// Use the builder when you need to:
    /// - Set explicit correlation or agent IDs (for tracking/persistence)
    /// - Add multiple messages
    /// - Include tool definitions
    ///
    /// # Example
    ///
    /// ```
    /// use acton_ai::messages::LLMRequest;
    ///
    /// let request = LLMRequest::builder()
    ///     .system("You are a helpful assistant.")
    ///     .user("Hello!")
    ///     .build();
    /// ```
    #[must_use]
    pub fn builder() -> LLMRequestBuilder {
        LLMRequestBuilder::default()
    }
}

/// Builder for constructing LLM requests with advanced options.
///
/// Use `LLMRequest::builder()` to create an instance.
///
/// # Example
///
/// ```
/// use acton_ai::messages::LLMRequest;
/// use acton_ai::types::CorrelationId;
///
/// let request = LLMRequest::builder()
///     .correlation_id(CorrelationId::new())
///     .system("You are an expert.")
///     .user("Explain Rust ownership.")
///     .build();
/// ```
#[derive(Default)]
pub struct LLMRequestBuilder {
    correlation_id: Option<CorrelationId>,
    agent_id: Option<AgentId>,
    messages: Vec<Message>,
    tools: Option<Vec<ToolDefinition>>,
    sampling: Option<SamplingParams>,
    tool_choice: Option<ToolChoice>,
    max_tokens: Option<u32>,
    own_call_ids: bool,
    context_window: Option<usize>,
}

impl LLMRequestBuilder {
    /// Sets an explicit correlation ID.
    ///
    /// Use this when you need to track requests across systems
    /// or match requests to responses manually.
    #[must_use]
    pub fn correlation_id(mut self, id: CorrelationId) -> Self {
        self.correlation_id = Some(id);
        self
    }

    /// Sets an explicit agent ID.
    ///
    /// Use this in multi-agent scenarios where you need to
    /// identify which agent made the request.
    #[must_use]
    pub fn agent_id(mut self, id: AgentId) -> Self {
        self.agent_id = Some(id);
        self
    }

    /// Adds a system message.
    #[must_use]
    pub fn system(mut self, content: impl Into<Content>) -> Self {
        self.messages.push(Message::system(content));
        self
    }

    /// Adds a user message.
    #[must_use]
    pub fn user(mut self, content: impl Into<Content>) -> Self {
        self.messages.push(Message::user(content));
        self
    }

    /// Adds an assistant message.
    #[must_use]
    pub fn assistant(mut self, content: impl Into<Content>) -> Self {
        self.messages.push(Message::assistant(content));
        self
    }

    /// Adds a custom message.
    #[must_use]
    pub fn message(mut self, message: Message) -> Self {
        self.messages.push(message);
        self
    }

    /// Adds multiple messages.
    #[must_use]
    pub fn messages(mut self, messages: impl IntoIterator<Item = Message>) -> Self {
        self.messages.extend(messages);
        self
    }

    /// Sets the tool definitions available to the LLM.
    #[must_use]
    pub fn tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = Some(tools);
        self
    }

    /// Adds a single tool definition.
    #[must_use]
    pub fn tool(mut self, tool: ToolDefinition) -> Self {
        self.tools.get_or_insert_with(Vec::new).push(tool);
        self
    }

    /// Sets the sampling parameters for this request.
    #[must_use]
    pub fn sampling(mut self, params: SamplingParams) -> Self {
        self.sampling = Some(params);
        self
    }

    /// Sets how the model should choose among the request's tools.
    ///
    /// Leave unset to send no `tool_choice` at all, which keeps the
    /// provider's default behavior.
    #[must_use]
    pub fn tool_choice(mut self, choice: ToolChoice) -> Self {
        self.tool_choice = Some(choice);
        self
    }

    /// Asks for a reply of at most `max_tokens`.
    ///
    /// Only ever lowers the provider's own `max_tokens`: a larger value
    /// leaves the provider's limit in force.
    #[must_use]
    pub const fn max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Has the provider actor name each tool call in the reply with a
    /// `ToolCallId` of ours in place of the provider's id.
    #[must_use]
    pub const fn own_call_ids(mut self, own_call_ids: bool) -> Self {
        self.own_call_ids = own_call_ids;
        self
    }

    /// Has a server that loads the model with the window each request names
    /// use one of `tokens` again, which the provider had before.
    ///
    /// See [`LLMRequest::context_window`].
    #[must_use]
    pub const fn context_window(mut self, tokens: usize) -> Self {
        self.context_window = Some(tokens);
        self
    }

    /// Builds the LLM request.
    ///
    /// IDs are auto-generated if not explicitly set.
    #[must_use]
    pub fn build(self) -> LLMRequest {
        LLMRequest {
            correlation_id: self.correlation_id.unwrap_or_default(),
            agent_id: self.agent_id.unwrap_or_default(),
            messages: self.messages,
            tools: self.tools,
            sampling: self.sampling,
            tool_choice: self.tool_choice,
            max_tokens: self.max_tokens,
            own_call_ids: self.own_call_ids,
            context_window: self.context_window,
        }
    }
}

/// Complete response from the LLM (non-streaming).
#[acton_message]
#[derive(Serialize, Deserialize)]
pub struct LLMResponse {
    /// Correlation ID matching the request
    pub correlation_id: CorrelationId,
    /// The generated content
    pub content: String,
    /// Tool calls requested by the LLM
    pub tool_calls: Option<Vec<ToolCall>>,
    /// The reason the model stopped generating
    pub stop_reason: StopReason,
}

// =============================================================================
// Streaming LLM Messages
// =============================================================================

/// A provider hands a request to a client, bound to this model.
///
/// Broadcast right before the request goes out, for a streamed answer and a
/// whole one. A request that was refused for a rate limit goes out again
/// under the same correlation ID, possibly to the provider's fallback model,
/// and is announced again.
#[acton_message]
pub(crate) struct RequestSent {
    /// Correlation ID of the request.
    pub(crate) correlation_id: CorrelationId,
    /// The model it is sent to.
    pub(crate) model: String,
    /// How long the provider has for the whole answer.
    pub(crate) allowed: Duration,
}

/// A request that was sent is over and goes out again later, under the same
/// correlation ID: the provider's rate limit was reached. Nobody is asked
/// until the next [`RequestSent`].
#[acton_message]
pub(crate) struct RequestHeld {
    /// Correlation ID of the request.
    pub(crate) correlation_id: CorrelationId,
}

/// Indicates the start of a streaming LLM response.
#[acton_message]
#[derive(Serialize, Deserialize)]
pub struct LLMStreamStart {
    /// Correlation ID for this stream
    pub correlation_id: CorrelationId,
}

/// A single token in a streaming response.
#[acton_message]
#[derive(Serialize, Deserialize)]
pub struct LLMStreamToken {
    /// Correlation ID for this stream
    pub correlation_id: CorrelationId,
    /// The token text
    pub token: String,
}

/// A tool call in a streaming response.
#[acton_message]
#[derive(Serialize, Deserialize)]
pub struct LLMStreamToolCall {
    /// Correlation ID for this stream
    pub correlation_id: CorrelationId,
    /// The tool call
    pub tool_call: ToolCall,
}

/// Indicates the end of a streaming LLM response.
#[acton_message]
#[derive(Serialize, Deserialize)]
#[non_exhaustive]
pub struct LLMStreamEnd {
    /// Correlation ID for this stream
    pub correlation_id: CorrelationId,
    /// The reason the stream ended
    pub stop_reason: StopReason,
    /// Token usage the provider reported for this round.
    ///
    /// [`Usage::default()`] (all zeros) when the provider reported nothing —
    /// absent usage is never an error, so a zeroed value means "not reported",
    /// not "nothing was spent".
    pub usage: Usage,
    /// The model that actually served this round.
    ///
    /// Per-dispatch, not per-provider: a provider that degraded to its
    /// `fallback_model` because it was rate limited reports the model that
    /// really answered, which is what the round span and the latency
    /// histogram are then labelled with. Empty when no dispatch reached a
    /// client at all.
    pub model: String,
    /// Why the round failed, when re-dispatching it may succeed.
    ///
    /// `Some` only alongside [`StopReason::Error`], and only when the
    /// failure was transient — a stream dropped mid-flight, a network
    /// error, a 5xx. Permanent failures (bad credentials, an invalid
    /// request) and rounds the provider already retried to exhaustion
    /// leave this `None`, so a caller can key a bounded retry off it
    /// without re-running requests that are doomed to fail identically.
    #[serde(default)]
    pub transient_error: Option<String>,
    /// Why the round failed, in words for whoever ran the turn.
    ///
    /// `Some` only alongside [`StopReason::Error`], and only for a failure
    /// the provider can name without repeating what the server sent back:
    /// so far, credentials the server refused. It says nothing about
    /// whether another request could succeed; that is
    /// [`transient_error`](Self::transient_error). What the server itself
    /// said stays in the provider's log.
    #[serde(default)]
    pub failure_reason: Option<String>,
    /// What a person can do about the failure, where it tells.
    ///
    /// `Some` only alongside [`StopReason::Error`]. It reaches whoever ran
    /// the turn through [`ActonAIError::remedies`](crate::error::ActonAIError::remedies).
    #[serde(default)]
    pub remedy: Option<crate::remedy::Remedy>,
    /// What the provider's failure was, where that decides what to do next:
    /// it is left alone for its failures, no connection to it could be made,
    /// or it works and refused the request. The first two mean that the
    /// request was not sent, and not at an earlier attempt either.
    ///
    /// `Some` only alongside [`StopReason::Error`]. For a turn ask
    /// [`ActonAIError::left_alone_for`](crate::error::ActonAIError::left_alone_for),
    /// [`ActonAIError::had_no_connection`](crate::error::ActonAIError::had_no_connection)
    /// and [`ActonAIError::was_refused`](crate::error::ActonAIError::was_refused).
    #[serde(default)]
    pub fault: Option<crate::error::ProviderFault>,
    /// Whether the round failed because the sign-in it needs is missing or
    /// has ended, which only the person can mend by signing in again.
    ///
    /// `true` only alongside [`StopReason::Error`]. It is what lets a
    /// caller tell this from a provider that is failing: no retry and no
    /// other key helps, and the person has to be asked.
    #[serde(default)]
    pub sign_in_required: bool,
    /// Whether the round was refused because the model's chat template
    /// takes no message from the user right after tool results.
    ///
    /// `true` only alongside [`StopReason::Error`]. The same request with a
    /// message from the assistant in between is taken, and a turn sends it
    /// that way by itself.
    #[serde(default)]
    pub user_after_tools_refused: bool,
    /// Whether the provider refused the request itself, and what that says
    /// about the images in it.
    ///
    /// `Some` only alongside [`StopReason::Error`], and never for a rate
    /// limit, an outage, a refused key or a cap: the same request can go
    /// through after those. A turn can send it again without its images:
    /// see [`TurnOptions::leave_out_refused_images`](crate::conversation::TurnOptions::leave_out_refused_images).
    #[serde(default)]
    pub request_refused: Option<crate::prompt::RequestRefused>,
    /// Reasoning the provider wants handed back with this round's
    /// assistant message on the next request of the turn.
    ///
    /// `Some` only for a round that called tools, from a provider that
    /// returns such reasoning. It is not for showing and is never written
    /// out with this message: see [`acton_llm::ReasoningState`].
    #[serde(skip)]
    pub reasoning_state: Option<acton_llm::ReasoningState>,
    /// The tool call the reply ended in the middle of, or whose arguments
    /// are not valid JSON. It did not run.
    ///
    /// `Some` only alongside [`StopReason::Error`].
    #[serde(default)]
    pub broken_call: Option<acton_llm::BrokenToolCall>,
}

impl LLMStreamEnd {
    /// The end of a round that reported no usage, no model and no failure.
    /// Set the other fields on the value.
    ///
    /// For a test of your own stream handler: the provider actor builds the
    /// message it sends itself.
    #[must_use]
    pub fn new(correlation_id: CorrelationId, stop_reason: StopReason) -> Self {
        Self {
            correlation_id,
            stop_reason,
            usage: Usage::default(),
            model: String::new(),
            transient_error: None,
            failure_reason: None,
            remedy: None,
            fault: None,
            sign_in_required: false,
            user_after_tools_refused: false,
            request_refused: None,
            reasoning_state: None,
            broken_call: None,
        }
    }
}

/// Broadcast whenever a provider finishes a request, successful or not.
///
/// Providers publish this unconditionally: it is a tiny message, and with no
/// subscriber a broadcast is a no-op. Whether anything tallies it is decided
/// by [`ActonAIBuilder::usage_tracking`](crate::facade::ActonAIBuilder::usage_tracking),
/// which governs only whether the accountant actor exists.
#[acton_message]
#[derive(Serialize, Deserialize)]
#[non_exhaustive]
pub struct UsageReport {
    /// The **configured** provider name — the key under which the runtime
    /// registered it, not the vendor (`"claude"`, not `"anthropic"`).
    pub provider: String,
    /// The model that served the request.
    pub model: String,
    /// Correlation ID of the request this usage belongs to.
    pub correlation_id: CorrelationId,
    /// The agent that made the request.
    pub agent_id: AgentId,
    /// What the provider reported. May be [`Usage::default()`].
    ///
    /// When [`estimated`](Self::estimated) is set, it is what the runtime
    /// worked out for a request the provider reported nothing for.
    pub usage: Usage,
    /// Whether `usage` is the runtime's estimate and not the provider's
    /// figures.
    ///
    /// Some servers send no usage, most often when streaming, and none
    /// arrives for a request that was cancelled, timed out or cut off. Such
    /// a request still used tokens, as far as anybody can tell, so the
    /// provider actor counts one token for every three bytes of what was
    /// sent and of what came back, which overstates most text, and says so
    /// here.
    #[serde(default)]
    pub estimated: bool,
}

impl UsageReport {
    /// A report of what a provider said a request used.
    #[must_use]
    pub fn new(
        provider: impl Into<String>,
        model: impl Into<String>,
        correlation_id: CorrelationId,
        agent_id: AgentId,
        usage: Usage,
    ) -> Self {
        Self {
            provider: provider.into(),
            model: model.into(),
            correlation_id,
            agent_id,
            usage,
            estimated: false,
        }
    }

    /// Marks the usage as the runtime's estimate.
    #[must_use]
    pub const fn estimated(mut self) -> Self {
        self.estimated = true;
        self
    }
}

/// Broadcast once when a request to a provider is over, after any
/// [`UsageReport`] for it and before its [`LLMStreamEnd`].
///
/// It says what is known about whether the request cost anything, which the
/// token counts alone cannot: a request that was cancelled or broke partway
/// reports few or no tokens and may still be billed. A budget that keeps a
/// ledger uses it to settle what it set aside for the request.
#[acton_message]
#[derive(Serialize, Deserialize)]
pub struct RoundSettled {
    /// Correlation ID of the request.
    pub correlation_id: CorrelationId,
    /// What is known about its cost.
    pub outcome: RoundOutcome,
}

/// What is known about the cost of a finished request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RoundOutcome {
    /// The provider answered in full. Its usage report is the cost.
    Served,
    /// The request was sent and did not finish cleanly: it was cancelled,
    /// the connection failed, or the stream broke. The provider may have
    /// billed for it and the tokens reported, if any, may be short.
    Unknown,
    /// The request was never sent, or the provider refused it with an error
    /// before producing anything. It cost nothing.
    NotServed,
}

/// Result of executing a tool call, broadcast after `PromptBuilder::collect`
/// runs the tool. Consumers (e.g. the chat REPL) render this inline so the
/// user can see tool success/failure in the same timeline as the
/// preceding [`LLMStreamToolCall`].
///
/// This is a CLI-observability event — the tool result also lives in
/// `ExecutedToolCall` returned from `CollectedResponse` and in the tool
/// message appended to conversation history.
#[acton_message]
#[derive(Serialize, Deserialize)]
#[non_exhaustive]
pub struct LLMStreamToolResult {
    /// Correlation ID for the stream this result belongs to
    pub correlation_id: CorrelationId,
    /// The turn the call belongs to.
    ///
    /// A turn spans every round of the tool loop, so the correlation ID above
    /// names only the round that asked for this call. A consumer routing
    /// events into one client session needs the coarser identity, and the
    /// same one appears on the [`TurnLifecycle::ToolStarted`] and
    /// [`TurnLifecycle::ToolFinished`] events for this call.
    pub turn_id: TurnId,
    /// ID of the tool call that produced this result (matches
    /// [`ToolCall::id`]).
    pub tool_call_id: String,
    /// Name of the tool that ran
    pub tool_name: String,
    /// True if the tool returned `Ok`, false if it returned `Err`
    pub success: bool,
    /// Short human-readable preview of the result or error, flattened to
    /// one line and truncated to ~200 chars. Full payload is still
    /// available via `CollectedResponse::tool_calls`.
    pub summary: String,
    /// What the tool returned, or for a call that failed, its error in
    /// full as a string. `None` when the call never ran.
    ///
    /// For a consumer that shows more than the one-line summary can hold,
    /// such as the diff an edit made. It is not redacted and not bounded
    /// beyond what the tool itself bounds, so it is for the person's own
    /// screen and not for a log.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<serde_json::Value>,
    /// Why the call did not run, when the gate refused it. `None` for a
    /// call that ran, whether or not it then failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refused: Option<crate::policy::Refused>,
}

impl LLMStreamToolResult {
    /// The result of one tool call, with no [`output`](Self::output). Set
    /// that on the value.
    ///
    /// For a test of your own stream handler: the prompt loop builds the
    /// message it sends itself.
    #[must_use]
    pub fn new(
        correlation_id: CorrelationId,
        turn_id: TurnId,
        tool_call_id: impl Into<String>,
        tool_name: impl Into<String>,
        success: bool,
        summary: impl Into<String>,
    ) -> Self {
        Self {
            correlation_id,
            turn_id,
            tool_call_id: tool_call_id.into(),
            tool_name: tool_name.into(),
            success,
            summary: summary.into(),
            output: None,
            refused: None,
        }
    }
}

/// Asks a running turn to stop.
///
/// Broadcast it, from any actor or with
/// [`ActonAI::cancel_turn`](crate::facade::ActonAI::cancel_turn):
///
/// ```rust,ignore
/// broker.broadcast(CancelTurn::new(turn_id)).await;
/// ```
///
/// The turn ends as it does when its caller stops waiting: the request or
/// tool call it was in the middle of is dropped, what it had spent is
/// settled, and it is recorded as interrupted. Whoever was waiting for its
/// answer gets [`ActonAIErrorKind::TurnCancelled`] instead, in the
/// [`TurnEnded`](crate::conversation::TurnEnded) message when the turn
/// reports to an actor.
///
/// A turn that has already ended, and an id that names no turn, are ignored.
/// A message still waiting its turn in a
/// [`Conversation`](crate::conversation::Conversation) is taken out of the
/// line.
///
/// [`ActonAIErrorKind::TurnCancelled`]: crate::error::ActonAIErrorKind::TurnCancelled
#[acton_message]
#[derive(PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CancelTurn {
    /// The turn to stop.
    pub turn_id: TurnId,
}

impl CancelTurn {
    /// A request to stop the turn `turn_id`.
    #[must_use]
    pub fn new(turn_id: TurnId) -> Self {
        Self { turn_id }
    }
}

/// The lifecycle bracket of one turn and of the tools it runs.
///
/// Broadcast by the prompt loop so an observer can answer "what is this
/// process doing *right now*" without being on the turn's call path. The
/// [`IntrospectionActor`](crate::introspection::IntrospectionActor) is the
/// only subscriber in this crate.
///
/// # Why a bracket and not inference
///
/// In-flight state could almost be inferred from the existing stream events —
/// [`LLMStreamStart`]/[`LLMStreamEnd`] per round, [`LLMStreamToolCall`] and
/// [`LLMStreamToolResult`] per tool. Almost: a *turn* spans many rounds, so
/// rounds cannot bound it; and the model can emit tool calls the loop
/// deliberately never executes (the siblings of a `structured_output` call,
/// or anything past the round limit), so a call-minus-result count leaks and
/// the reported in-flight number drifts upward for the life of the process.
/// An explicit bracket cannot drift.
///
/// Published unconditionally, like [`UsageReport`]: these are tiny messages
/// and a broadcast with no subscriber is a no-op, so a runtime that never
/// arms introspection pays nothing but the send.
///
/// # The tool bracket is total
///
/// Every [`Self::ToolFinished`] — and every [`LLMStreamToolResult`] — is
/// preceded by exactly one [`Self::ToolStarted`] carrying the same `turn_id`
/// and `tool_call_id`. That holds for a call the policy gate **refused** as
/// well as one that ran: the start event is published before the gate is
/// consulted, and a refusal is reported as a finish with `success: false`.
///
/// A consumer that maps these onto a protocol where a result may only follow
/// an announced call (ACP's `tool_call` / `tool_call_update`, say) therefore
/// never has to synthesize a start event it did not see.
#[acton_message]
#[derive(Serialize, Deserialize)]
#[non_exhaustive]
pub enum TurnLifecycle {
    /// A turn was admitted and is now running.
    #[non_exhaustive]
    TurnStarted {
        /// Identifies this turn across its whole lifecycle.
        ///
        /// Either minted by the prompt loop or supplied by the caller through
        /// [`PromptBuilder::turn_id`](crate::prompt::PromptBuilder::turn_id);
        /// either way it is the id
        /// [`CollectedResponse::turn_id`](crate::stream::CollectedResponse::turn_id)
        /// reports when the turn ends.
        turn_id: TurnId,
    },
    /// A turn ended, successfully or not.
    ///
    /// Always published for a turn that published [`Self::TurnStarted`],
    /// whatever the outcome — including a turn whose driving future was
    /// dropped mid-flight, which a guard in the prompt loop finishes with
    /// [`TurnOutcome::Interrupted`] so a drain can still complete.
    #[non_exhaustive]
    TurnFinished {
        /// The turn that ended.
        turn_id: TurnId,
        /// How it ended. An observer balancing starts against finishes can
        /// ignore this; an observer reporting *what happened* cannot.
        outcome: TurnOutcome,
    },
    /// A turn was never admitted, because admission was closed.
    ///
    /// Published *instead of* the [`Self::TurnStarted`]/[`Self::TurnFinished`]
    /// pair, never alongside it: a refused turn never ran, so counting it as
    /// in-flight even momentarily would make a drain look unfinished.
    #[non_exhaustive]
    TurnRefused {
        /// The caller-supplied or newly minted identity of the attempt.
        turn_id: TurnId,
        /// The rendered admission refusal.
        reason: String,
    },
    /// A tool call was dispatched inside a turn.
    ///
    /// Published *before* the approval gate runs, so a call the gate goes on
    /// to refuse is announced like any other. See the type-level note on the
    /// bracket for why.
    #[non_exhaustive]
    ToolStarted {
        /// The turn running this tool.
        turn_id: TurnId,
        /// The provider-assigned call ID (matches [`ToolCall::id`]).
        tool_call_id: String,
        /// The tool being executed.
        tool_name: String,
        /// The arguments **the model proposed**, redacted like the trail.
        ///
        /// Not the arguments that necessarily ran: an approval hook may
        /// rewrite them, and the gate may refuse the call outright. This is
        /// what the model asked for, which is the thing a client renders next
        /// to the tool's name, and it is the only version that exists at the
        /// point the call is announced. What actually ran is in the audit
        /// trail.
        ///
        /// When an audit trail with a redaction list is configured, the
        /// listed keys arrive as `[redacted]` here too. This broadcast lands
        /// in every subscriber's mailbox — a lifecycle forwarder that
        /// renders or persists arguments is exactly the place a redaction
        /// config exists to keep a secret out of — so it crosses the same
        /// boundary the trail's entries cross, redacted the same way.
        arguments: serde_json::Value,
    },
    /// A tool call finished, successfully or not — including a call the gate
    /// refused, which finishes without ever having run.
    #[non_exhaustive]
    ToolFinished {
        /// The turn that ran this tool.
        turn_id: TurnId,
        /// The call that finished.
        tool_call_id: String,
        /// True when the tool ran and returned a value; false when it failed
        /// or when the gate refused it.
        success: bool,
        /// A bounded one-line preview of the result, the error, or the
        /// denial reason — the same text [`LLMStreamToolResult::summary`]
        /// carries for this call.
        summary: String,
    },
    /// A turn's history was compacted between rounds.
    ///
    /// Published only by a runtime with
    /// [`CompactionConfig`](crate::memory::CompactionConfig) in force, and
    /// only on a round where compaction actually changed the history: the
    /// elided span was summarized by the turn's own provider and the summary
    /// spliced in where the removed messages were. It is the one lifecycle
    /// event that reports work done *to* a turn rather than *by* it, and it
    /// exists because compaction rewrites what the model sees: an operator
    /// debugging a model that "forgot" something needs to be able to see that
    /// the framework took it away — and what it was told instead.
    ContextCompacted {
        /// The turn whose history was compacted.
        turn_id: TurnId,
        /// Estimated tokens before compaction.
        tokens_before: u64,
        /// Estimated tokens after compaction.
        tokens_after: u64,
        /// Messages the summary replaced.
        messages_elided: u64,
    },
    /// A request to summarize a turn's older history has just been sent.
    ///
    /// Published only when a summary is really asked for, which is not
    /// every round of a runtime that compacts. It is followed by
    /// [`Self::ContextCompacted`] when the summary was usable, and by
    /// nothing when it was not: the turn then goes on with the history it
    /// had. It lets something that shows the turn to a person say why
    /// nothing else is happening for a while.
    #[non_exhaustive]
    ContextCompacting {
        /// The turn whose history is being summarized.
        turn_id: TurnId,
    },
    /// A request of a turn waits until others on their way have ended,
    /// because together they could cross a spending cap.
    ///
    /// Published only for a turn whose requests may wait, see
    /// [`PromptBuilder::wait_for_room`](crate::prompt::PromptBuilder::wait_for_room),
    /// and only when one really has to. [`Self::WaitForRoomOver`] follows, or
    /// the turn's [`Self::TurnFinished`] when the turn ends while it waits.
    /// The request may be one for a summary of the turn's history.
    #[non_exhaustive]
    WaitingForRoom {
        /// The turn whose request waits.
        turn_id: TurnId,
        /// The turn a caller started that this one works for, when an agent
        /// runs it for another turn.
        begun_by: Option<TurnId>,
    },
    /// The request that was [waiting for room](Self::WaitingForRoom) does not
    /// wait any more: it goes to its provider, or it was refused because the
    /// cap is reached.
    #[non_exhaustive]
    WaitForRoomOver {
        /// The turn whose request waited.
        turn_id: TurnId,
        /// The turn a caller started that this one works for, when an agent
        /// runs it for another turn.
        begun_by: Option<TurnId>,
    },
    /// How large a turn's history is as a round begins, and how much room
    /// the model has for it.
    ///
    /// Published on every round of a turn whose provider has a context
    /// window, before anything is left out to make the history fit. Both
    /// numbers are estimates in tokens and leave the system messages out:
    /// the room is the window less the reply held back for the model, the
    /// tool definitions and the system messages. A history larger than its
    /// room is shortened, and [`Self::ContextTrimmed`] follows.
    #[non_exhaustive]
    ContextMeasured {
        /// The turn that was measured.
        turn_id: TurnId,
        /// Estimated tokens of the history, without its system messages.
        history_tokens: u64,
        /// Estimated tokens the model has room for beside its system
        /// messages, its tools and its reply.
        history_room: u64,
    },
    /// A round's history did not fit the model's window, and older parts
    /// of it were left out of the request.
    ///
    /// Published on each round where that happens. Unlike
    /// [`Self::ContextCompacted`] no summary stands in for what was left
    /// out: the model no longer sees it. The task the turn was given is
    /// kept. The two message counts can be equal, because a note about
    /// what was left out can take the place of a message.
    #[non_exhaustive]
    ContextTrimmed {
        /// The turn whose request was shortened.
        turn_id: TurnId,
        /// Estimated tokens of the history before it was shortened.
        tokens_before: u64,
        /// Estimated tokens the history had room for.
        tokens_available: u64,
        /// Messages in the history before it was shortened.
        messages_before: u64,
        /// Messages in the request that was sent.
        messages_after: u64,
    },
    /// A turn is repeating itself, and its model has just been told so.
    ///
    /// Published each time a round only repeats earlier ones, with the same
    /// tool calls and the same results, once that has happened a few times
    /// in a row. The model reads the same news in the result of the call it
    /// repeated. A turn that carries on to `left == 0` is not announced
    /// here: it ends, and its [`Self::TurnFinished`] follows with
    /// [`ActonAIErrorKind::NoProgress`](crate::error::ActonAIErrorKind::NoProgress)
    /// returned to the caller. See
    /// [`PromptBuilder::max_repeated_rounds`](crate::prompt::PromptBuilder::max_repeated_rounds).
    #[non_exhaustive]
    RoundsRepeating {
        /// The turn that is repeating itself.
        turn_id: TurnId,
        /// How many rounds in a row repeated an earlier one.
        repeated_rounds: u64,
        /// How many more may repeat before the turn is stopped.
        left: u64,
    },
}

/// A plan the model published, broadcast the moment it is recorded.
///
/// The `update_plan` built-in tool validates the plan; the prompt round loop
/// — the single owner of a turn's current plan — records it and publishes
/// this event. Published unconditionally, like [`UsageReport`] and
/// [`TurnLifecycle`]: a broadcast nobody is subscribed to costs one send, and
/// a UI that wants to draw the model's progress should not have to be wired
/// in specially to get it. A plan the validator refused is never published —
/// the refusal goes back to the model as that call's tool result instead.
///
/// The turn's *final* plan is also returned on
/// [`CollectedResponse::plan`](crate::stream::CollectedResponse::plan), for
/// callers who want the state rather than the stream.
///
/// Subscribe on an actor's **builder**, before `start()`:
///
/// ```rust,ignore
/// builder.handle().subscribe::<PlanUpdated>().await;
/// ```
#[acton_message]
#[derive(Serialize, Deserialize)]
pub struct PlanUpdated {
    /// The turn whose model published this plan.
    pub turn_id: TurnId,
    /// The round that made the call.
    pub correlation_id: CorrelationId,
    /// The provider-assigned call ID, matching the [`ToolCall::id`] it came
    /// from.
    pub tool_call_id: String,
    /// The plan as recorded, already validated.
    pub plan: crate::tools::plan::Plan,
}

/// How a turn ended.
///
/// Carried by [`TurnLifecycle::TurnFinished`] so an observer — an embedder's
/// session UI, an audit consumer — can tell a turn that answered from one
/// that failed from one whose driving future was simply dropped. Downstream
/// embedders that let a user cancel a turn (by dropping the `collect()`
/// future) need [`Interrupted`](Self::Interrupted) to render "cancelled"
/// rather than mislabelling the turn as completed or errored.
///
/// Marked `#[non_exhaustive]` so a future outcome can be added without
/// breaking downstream `match`es.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum TurnOutcome {
    /// The turn ran to completion and its caller got a response.
    Completed,
    /// The turn ended with an error returned to its caller.
    Failed,
    /// The future driving the turn was dropped before the turn ended.
    ///
    /// Published by the turn's own actor once it notices, so it can arrive
    /// shortly after the drop. Without this outcome an interrupted turn would
    /// leave its [`TurnLifecycle::TurnStarted`] unmatched forever, and a drain
    /// waiting for in-flight turns to reach zero would never complete.
    Interrupted,
}

impl TurnOutcome {
    /// Short, stable label, for logs and JSON surfaces.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Interrupted => "interrupted",
        }
    }
}

impl std::fmt::Display for TurnOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

// =============================================================================
// System Events (Pub/Sub)
// =============================================================================

/// System-wide events broadcast via the broker.
#[acton_message]
#[derive(Serialize, Deserialize)]
pub enum SystemEvent {
    /// An agent was spawned
    AgentSpawned {
        /// The ID of the spawned agent
        id: AgentId,
    },
    /// An agent stopped
    AgentStopped {
        /// The ID of the stopped agent
        id: AgentId,
        /// The reason for stopping
        reason: String,
    },
    /// A tool was registered
    ToolRegistered {
        /// The name of the registered tool
        name: String,
    },
    /// Rate limit was hit
    RateLimitHit {
        /// The provider that hit the limit
        provider: String,
        /// Seconds until retry is allowed
        retry_after_secs: u64,
    },
}

// =============================================================================
// Multi-Agent Messages (Phase 6)
// =============================================================================

#[acton_message]
#[derive(Serialize, Deserialize)]
pub struct TaskAccepted {
    /// The task that was accepted
    pub task_id: TaskId,
    /// The agent that accepted the task
    pub agent_id: AgentId,
}

/// Notification that a delegated task completed successfully.
#[acton_message]
#[derive(Serialize, Deserialize)]
pub struct TaskCompleted {
    /// The task that completed
    pub task_id: TaskId,
    /// The result of the task as JSON
    pub result: serde_json::Value,
}

/// Notification that a delegated task failed.
#[acton_message]
#[derive(Serialize, Deserialize)]
pub struct TaskFailed {
    /// The task that failed
    pub task_id: TaskId,
    /// The error message
    pub error: String,
}

///
/// This is what an agent receives when another agent sends it a message.
#[acton_message]
#[derive(Serialize, Deserialize)]
pub struct IncomingAgentMessage {
    /// The agent that sent the message
    pub from: AgentId,
    /// The message content
    pub content: String,
    /// Optional metadata
    pub metadata: Option<serde_json::Value>,
}

impl IncomingAgentMessage {
    /// Creates a new incoming agent message.
    #[must_use]
    pub fn new(from: AgentId, content: impl Into<String>) -> Self {
        Self {
            from,
            content: content.into(),
            metadata: None,
        }
    }

    /// Adds metadata to the message.
    #[must_use]
    pub fn with_metadata(mut self, metadata: serde_json::Value) -> Self {
        self.metadata = Some(metadata);
        self
    }
}

/// Incoming task delegation.
#[acton_message]
#[derive(Serialize, Deserialize)]
pub struct IncomingTask {
    /// The agent that delegated the task
    pub from: AgentId,
    /// The task identifier
    pub task_id: TaskId,
    /// The type of task
    pub task_type: String,
    /// The task payload
    pub payload: serde_json::Value,
    /// Optional deadline
    pub deadline: Option<std::time::Duration>,
}

impl IncomingTask {
    /// Creates a new incoming task with a fresh task ID.
    #[must_use]
    pub fn new(from: AgentId, task_type: impl Into<String>, payload: serde_json::Value) -> Self {
        Self {
            from,
            task_id: TaskId::new(),
            task_type: task_type.into(),
            payload,
            deadline: None,
        }
    }

    /// Sets a deadline for task completion.
    #[must_use]
    pub fn with_deadline(mut self, deadline: std::time::Duration) -> Self {
        self.deadline = Some(deadline);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_prompt_creates_correlation_id() {
        let prompt1 = UserPrompt::new("Hello");
        let prompt2 = UserPrompt::new("World");

        assert_ne!(prompt1.correlation_id, prompt2.correlation_id);
    }

    #[test]
    fn system_event_agent_spawned() {
        let agent_id = AgentId::new();
        let event = SystemEvent::AgentSpawned {
            id: agent_id.clone(),
        };

        if let SystemEvent::AgentSpawned { id } = event {
            assert_eq!(id, agent_id);
        } else {
            panic!("Expected AgentSpawned event");
        }
    }

    // LLMRequest convenience method tests
    #[test]
    fn llm_request_simple_creates_user_message() {
        let request = LLMRequest::simple("Hello");

        assert_eq!(request.messages.len(), 1);
        assert_eq!(request.messages[0].role, MessageRole::User);
        assert_eq!(request.messages[0].content, "Hello");
        assert!(request.tools.is_none());
    }

    #[test]
    fn llm_request_simple_generates_ids() {
        let request1 = LLMRequest::simple("Hello");
        let request2 = LLMRequest::simple("World");

        assert_ne!(request1.correlation_id, request2.correlation_id);
        assert_ne!(request1.agent_id, request2.agent_id);
    }

    #[test]
    fn llm_request_with_system_creates_two_messages() {
        let request = LLMRequest::with_system("Be helpful", "Hello");

        assert_eq!(request.messages.len(), 2);
        assert_eq!(request.messages[0].role, MessageRole::System);
        assert_eq!(request.messages[0].content, "Be helpful");
        assert_eq!(request.messages[1].role, MessageRole::User);
        assert_eq!(request.messages[1].content, "Hello");
    }

    #[test]
    fn llm_request_builder_basic() {
        let request = LLMRequest::builder().user("Hello").build();

        assert_eq!(request.messages.len(), 1);
        assert_eq!(request.messages[0].content, "Hello");
    }

    #[test]
    fn llm_request_builder_with_system_and_user() {
        let request = LLMRequest::builder()
            .system("Be concise")
            .user("What is 2+2?")
            .build();

        assert_eq!(request.messages.len(), 2);
        assert_eq!(request.messages[0].role, MessageRole::System);
        assert_eq!(request.messages[1].role, MessageRole::User);
    }

    #[test]
    fn llm_request_builder_with_explicit_ids() {
        let corr_id = CorrelationId::new();
        let agent_id = AgentId::new();

        let request = LLMRequest::builder()
            .correlation_id(corr_id.clone())
            .agent_id(agent_id.clone())
            .user("Hello")
            .build();

        assert_eq!(request.correlation_id, corr_id);
        assert_eq!(request.agent_id, agent_id);
    }

    #[test]
    fn llm_request_builder_with_tools() {
        let tool = ToolDefinition {
            idempotent: false,
            parallel: false,
            name: "calculator".to_string(),
            description: "Math".to_string(),
            input_schema: serde_json::json!({}),
        };

        let request = LLMRequest::builder()
            .user("Calculate 2+2")
            .tool(tool.clone())
            .build();

        assert!(request.tools.is_some());
        assert_eq!(request.tools.as_ref().unwrap().len(), 1);
        assert_eq!(request.tools.as_ref().unwrap()[0].name, "calculator");
    }

    #[test]
    fn llm_request_builder_with_multiple_tools() {
        let tools = vec![
            ToolDefinition {
                idempotent: false,
                parallel: false,
                name: "calc".to_string(),
                description: "Math".to_string(),
                input_schema: serde_json::json!({}),
            },
            ToolDefinition {
                idempotent: false,
                parallel: false,
                name: "search".to_string(),
                description: "Search".to_string(),
                input_schema: serde_json::json!({}),
            },
        ];

        let request = LLMRequest::builder().user("Hello").tools(tools).build();

        assert!(request.tools.is_some());
        assert_eq!(request.tools.as_ref().unwrap().len(), 2);
    }

    #[test]
    fn llm_request_builder_with_assistant() {
        let request = LLMRequest::builder()
            .user("Hello")
            .assistant("Hi there!")
            .user("How are you?")
            .build();

        assert_eq!(request.messages.len(), 3);
        assert_eq!(request.messages[1].role, MessageRole::Assistant);
    }

    #[test]
    fn llm_request_builder_with_custom_message() {
        let custom_msg = Message::tool("tc_123", "Result: 4");

        let request = LLMRequest::builder()
            .user("Calculate 2+2")
            .message(custom_msg)
            .build();

        assert_eq!(request.messages.len(), 2);
        assert_eq!(request.messages[1].role, MessageRole::Tool);
    }

    #[test]
    fn llm_request_builder_generates_ids_when_not_set() {
        let request1 = LLMRequest::builder().user("Hello").build();
        let request2 = LLMRequest::builder().user("World").build();

        assert_ne!(request1.correlation_id, request2.correlation_id);
        assert_ne!(request1.agent_id, request2.agent_id);
    }
}
