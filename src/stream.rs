//! Stream handling for LLM responses.
//!
//! This module provides the `StreamHandler` trait for custom actors that need
//! to handle streaming LLM responses with their own state management.
//!
//! # Example
//!
//! ```rust,ignore
//! use acton_ai::prelude::*;
//!
//! #[acton_actor]
//! struct TokenCollector {
//!     buffer: String,
//!     token_count: usize,
//! }
//!
//! impl StreamHandler for TokenCollector {
//!     fn on_token(&mut self, token: &str) {
//!         self.buffer.push_str(token);
//!         self.token_count += 1;
//!     }
//!
//!     fn on_end(&mut self, reason: StopReason) -> StreamAction {
//!         println!("Collected {} tokens: {}", self.token_count, self.buffer);
//!         StreamAction::Complete
//!     }
//! }
//! ```

use crate::llm::StoodIn;
use crate::messages::{StopReason, Usage};
use crate::record::AnsweredBy;
use crate::types::{CorrelationId, TurnId};

/// Who a stream event belongs to: the turn, and the round inside it.
///
/// Handed to [`PromptBuilder::on_start`](crate::prompt::PromptBuilder::on_start)
/// and [`on_end`](crate::prompt::PromptBuilder::on_end) so a caller driving a
/// UI can bind what it renders to the operation that produced it, without
/// having to invent a correlation scheme of its own.
///
/// The two IDs answer different questions and neither replaces the other:
/// [`turn_id`](Self::turn_id) names the whole `collect()` call, and
/// [`correlation_id`](Self::correlation_id) names the one provider round that
/// is starting or ending — a turn that drives four rounds fires the callbacks
/// four times under one turn id.
///
/// `#[non_exhaustive]`: a later addition here should cost a downstream
/// callback nothing, since callbacks read fields rather than destructure.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct StreamContext {
    /// The turn this round belongs to.
    pub turn_id: TurnId,
    /// The round that is starting or ending.
    pub correlation_id: CorrelationId,
    /// Whether the round is in the place of one that broke off or failed,
    /// with the same provider or with the next one of its chain. What that
    /// one streamed is not part of the answer.
    pub starts_over: bool,
}

impl StreamContext {
    /// Pairs a turn with one of its rounds.
    #[must_use]
    pub fn new(turn_id: TurnId, correlation_id: CorrelationId) -> Self {
        Self {
            turn_id,
            correlation_id,
            starts_over: false,
        }
    }
}

/// Action to take after processing a stream event.
///
/// Returned from `StreamHandler::on_end` to indicate what should happen
/// after the stream completes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StreamAction {
    /// Continue listening for more streams.
    ///
    /// Use this when the handler should stay active to handle
    /// subsequent LLM requests.
    #[default]
    Continue,

    /// Signal completion to any waiters.
    ///
    /// Use this when you want to notify code that's waiting for
    /// the stream to complete (e.g., via `collect().await`).
    Complete,

    /// Stop the actor after this stream.
    ///
    /// Use this when the handler should be cleaned up after
    /// processing this stream.
    Stop,
}

impl StreamAction {
    /// Returns true if the action is Continue.
    #[must_use]
    pub fn is_continue(&self) -> bool {
        matches!(self, Self::Continue)
    }

    /// Returns true if the action is Complete.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        matches!(self, Self::Complete)
    }

    /// Returns true if the action is Stop.
    #[must_use]
    pub fn is_stop(&self) -> bool {
        matches!(self, Self::Stop)
    }
}

/// Trait for handling streaming LLM responses.
///
/// Implement this trait on your actor to receive streaming tokens
/// with full access to actor state. This is the Layer 3 API for
/// users who need custom stream processing with stateful actors.
///
/// # Example
///
/// ```rust,ignore
/// #[acton_actor]
/// struct MyCollector {
///     buffer: String,
///     word_count: usize,
/// }
///
/// impl StreamHandler for MyCollector {
///     fn on_start(&mut self, correlation_id: &CorrelationId) {
///         println!("Stream {} starting", correlation_id);
///         self.buffer.clear();
///         self.word_count = 0;
///     }
///
///     fn on_token(&mut self, token: &str) {
///         self.buffer.push_str(token);
///         // Count words as they come in
///         self.word_count += token.split_whitespace().count();
///     }
///
///     fn on_end(&mut self, reason: StopReason) -> StreamAction {
///         println!("Stream ended: {:?}, {} words", reason, self.word_count);
///         StreamAction::Complete
///     }
/// }
/// ```
///
/// # Subscription
///
/// When using `ActonAI::spawn_stream_handler()`, the handler is automatically
/// subscribed to `LLMStreamStart`, `LLMStreamToken`, and `LLMStreamEnd` messages.
/// No manual subscription is required.
pub trait StreamHandler: Send + 'static {
    /// Called when a new stream starts.
    ///
    /// Use this to initialize any per-stream state.
    ///
    /// # Arguments
    ///
    /// * `correlation_id` - The correlation ID for this stream, useful for
    ///   tracking which request this stream belongs to.
    fn on_start(&mut self, _correlation_id: &CorrelationId) {}

    /// Called for each token in the stream.
    ///
    /// This is the only required method. Tokens are delivered in order
    /// as they are received from the LLM.
    ///
    /// # Arguments
    ///
    /// * `token` - The token text. May be a partial word, punctuation, or whitespace.
    fn on_token(&mut self, token: &str);

    /// Called when the stream ends.
    ///
    /// Returns a `StreamAction` indicating what should happen next.
    ///
    /// # Arguments
    ///
    /// * `stop_reason` - Why the LLM stopped generating:
    ///   - `EndTurn`: Normal completion
    ///   - `MaxTokens`: Reached token limit
    ///   - `ToolUse`: Model wants to call tools
    ///   - `StopSequence`: Hit a stop sequence
    ///
    /// # Returns
    ///
    /// - `StreamAction::Continue`: Keep listening for more streams
    /// - `StreamAction::Complete`: Signal waiters that this stream is done
    /// - `StreamAction::Stop`: Stop the actor
    fn on_end(&mut self, _stop_reason: StopReason) -> StreamAction {
        StreamAction::Continue
    }
}

/// Record of a tool call that was executed during the conversation.
///
/// This captures all information about a tool invocation, including
/// the arguments passed and the result returned.
///
/// Serializable so a turn's executed calls survive in a
/// [`CheckpointRecord`](crate::checkpoint::CheckpointRecord): a resumed turn
/// has to hand back the tools it ran before the interruption as well as the
/// ones it runs after, or the caller sees half a turn.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ExecutedToolCall {
    /// The unique ID of the tool call (assigned by the LLM)
    pub id: String,
    /// The name of the tool that was called
    pub name: String,
    /// The arguments passed to the tool (as JSON)
    pub arguments: serde_json::Value,
    /// The result of the tool execution (Ok = JSON result, Err = error message)
    pub result: Result<serde_json::Value, String>,
}

impl ExecutedToolCall {
    /// Whether the call was refused because it needed a yes and there was
    /// nobody to give one.
    #[must_use]
    pub fn had_nobody_to_ask(&self) -> bool {
        let told = self.result.as_ref().err();
        told.is_some_and(|told| crate::approval::refusal::is_for_want_of_a_yes(told))
    }

    /// Creates a new executed tool call record with a successful result.
    #[must_use]
    pub fn success(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: serde_json::Value,
        result: serde_json::Value,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments,
            result: Ok(result),
        }
    }

    /// Creates a new executed tool call record with an error result.
    #[must_use]
    pub fn error(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: serde_json::Value,
        error: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments,
            result: Err(error.into()),
        }
    }

    /// Returns true if the tool execution succeeded.
    #[must_use]
    pub fn is_success(&self) -> bool {
        self.result.is_ok()
    }

    /// Returns true if the tool execution failed.
    #[must_use]
    pub fn is_error(&self) -> bool {
        self.result.is_err()
    }
}

/// Response collected from a completed stream.
///
/// Returned by `PromptBuilder::collect()` after the stream completes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CollectedResponse {
    /// The complete text generated by the LLM.
    pub text: String,

    /// Why the LLM stopped generating.
    pub stop_reason: StopReason,

    /// Number of **streamed token events** observed for this response.
    ///
    /// This counts `LLMStreamToken` broadcasts, which is a transport-level
    /// figure, not a billed one: it is zero on non-streaming providers and
    /// does not correspond to any provider's tokenizer. For anything to do
    /// with cost or quota, read [`Self::usage`] instead.
    pub token_count: usize,

    /// Token usage the provider reported, summed across every round of the
    /// tool loop.
    ///
    /// Unlike [`Self::token_count`] these are the provider's own billed
    /// figures. All zeros means the provider reported nothing — never that
    /// nothing was spent.
    pub usage: Usage,

    /// How many requests of the turn used more tokens than
    /// [`usage`](Self::usage) says, as far as anybody can tell: they broke
    /// off and were made again, or their provider reported none. What the
    /// turn cost is then not known in full. A turn that went on from a
    /// checkpoint counts those since.
    pub unreported: usize,

    /// Tool calls that were executed during the conversation (if any).
    ///
    /// This is populated when tools were used and contains all tool calls
    /// that were executed during the conversation loop.
    pub tool_calls: Vec<ExecutedToolCall>,

    /// The plan as it stood when the turn ended, when the model published one
    /// via the `update_plan` built-in tool.
    ///
    /// Owned by the prompt round loop for the life of the turn and carried
    /// across every round of the tool loop, so this is the *last* plan the
    /// model recorded — each update replaces the previous one wholesale, and
    /// an update the validator refused leaves the recorded plan untouched.
    /// Live observers get the same plans as they land, via the
    /// [`PlanUpdated`](crate::messages::PlanUpdated) broadcast.
    pub plan: Option<crate::tools::plan::Plan>,
    /// Compactions the prompt loop performed during this turn, oldest first.
    ///
    /// Empty unless auto-compaction is configured *and* fired. Each record
    /// carries the provider-written summary that replaced the elided span and
    /// the measured effect; a caller that persists sessions can store
    /// [`CompactionRecord::as_message`](crate::memory::CompactionRecord::as_message)
    /// so the stored conversation records that compaction happened.
    pub compactions: Vec<crate::memory::CompactionRecord>,
    /// The turn that produced this response.
    ///
    /// The same id every [`TurnLifecycle`](crate::messages::TurnLifecycle)
    /// event of the turn carried, so a caller holding the response can match
    /// it against events it already saw — or against events that are still
    /// arriving — without keeping a side table keyed on anything else.
    ///
    /// A response built by hand rather than by a turn (the constructors
    /// below, and [`Default`]) gets a fresh id, so the field is never absent
    /// and two unrelated responses never collide.
    pub turn_id: TurnId,
    /// The images the model was not shown because its provider had refused
    /// them, when there were any. Only for a turn that was asked to go on
    /// without them, with
    /// [`TurnOptions::leave_out_refused_images`](crate::conversation::TurnOptions::leave_out_refused_images):
    /// any other fails.
    pub images_left_out: Option<crate::prompt::ImagesLeftOut>,
    /// Who answered the turn's rounds, each once, in the order they first
    /// did. In a failover chain it can be another provider than the one that
    /// was asked, and more than one. Empty for a response that no turn made.
    pub answered_by: Vec<AnsweredBy>,
    /// The providers of the chain that did not serve a round and who
    /// answered it instead, each reason once.
    pub stood_in: Vec<StoodIn>,
}

impl CollectedResponse {
    /// Creates a new collected response.
    #[must_use]
    pub fn new(text: String, stop_reason: StopReason, token_count: usize) -> Self {
        Self {
            text,
            stop_reason,
            token_count,
            usage: Usage::default(),
            unreported: 0,
            tool_calls: Vec::new(),
            plan: None,
            compactions: Vec::new(),
            turn_id: TurnId::new(),
            images_left_out: None,
            answered_by: Vec::new(),
            stood_in: Vec::new(),
        }
    }

    /// Notes how many requests did not report all they used.
    pub(crate) const fn with_unreported(mut self, unreported: usize) -> Self {
        self.unreported = unreported;
        self
    }

    /// Attaches provider-reported usage to this response.
    #[must_use]
    pub fn with_usage(mut self, usage: Usage) -> Self {
        self.usage = usage;
        self
    }

    /// Says who answered, and in whose place.
    #[must_use]
    pub(crate) fn with_answered_by(
        mut self,
        answered_by: Vec<AnsweredBy>,
        stood_in: Vec<StoodIn>,
    ) -> Self {
        self.answered_by = answered_by;
        self.stood_in = stood_in;
        self
    }

    /// Attaches the turn's final plan to this response.
    #[must_use]
    pub fn with_plan(mut self, plan: Option<crate::tools::plan::Plan>) -> Self {
        self.plan = plan;
        self
    }

    /// Attaches the compactions the turn performed.
    #[must_use]
    pub fn with_compactions(mut self, compactions: Vec<crate::memory::CompactionRecord>) -> Self {
        self.compactions = compactions;
        self
    }

    /// Returns true if the prompt loop compacted the history during this turn.
    #[must_use]
    pub fn was_compacted(&self) -> bool {
        !self.compactions.is_empty()
    }

    /// Attaches the turn that produced this response.
    ///
    /// Used by the prompt loop, which knows the real id; a response built any
    /// other way keeps the fresh one its constructor minted.
    #[must_use]
    pub fn with_turn_id(mut self, turn_id: TurnId) -> Self {
        self.turn_id = turn_id;
        self
    }

    /// Says which refused images the turn went on without.
    #[must_use]
    pub fn with_images_left_out(mut self, left_out: Option<crate::prompt::ImagesLeftOut>) -> Self {
        self.images_left_out = left_out;
        self
    }

    /// Creates a new collected response with tool calls.
    #[must_use]
    pub fn with_tool_calls(
        text: String,
        stop_reason: StopReason,
        token_count: usize,
        tool_calls: Vec<ExecutedToolCall>,
    ) -> Self {
        Self {
            text,
            stop_reason,
            token_count,
            usage: Usage::default(),
            unreported: 0,
            tool_calls,
            plan: None,
            compactions: Vec::new(),
            turn_id: TurnId::new(),
            images_left_out: None,
            answered_by: Vec::new(),
            stood_in: Vec::new(),
        }
    }

    /// Returns true if any tools were called during the conversation.
    #[must_use]
    pub fn has_tool_calls(&self) -> bool {
        !self.tool_calls.is_empty()
    }

    /// Returns true if the response completed normally.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        matches!(self.stop_reason, StopReason::EndTurn)
    }

    /// Returns true if the response was truncated due to token limit.
    #[must_use]
    pub fn is_truncated(&self) -> bool {
        matches!(self.stop_reason, StopReason::MaxTokens)
    }

    /// Returns true if the model wants to call tools.
    #[must_use]
    pub fn needs_tool_call(&self) -> bool {
        matches!(self.stop_reason, StopReason::ToolUse)
    }
}

impl Default for CollectedResponse {
    fn default() -> Self {
        Self {
            text: String::new(),
            stop_reason: StopReason::EndTurn,
            token_count: 0,
            usage: Usage::default(),
            unreported: 0,
            tool_calls: Vec::new(),
            plan: None,
            compactions: Vec::new(),
            turn_id: TurnId::new(),
            images_left_out: None,
            answered_by: Vec::new(),
            stood_in: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_action_default_is_continue() {
        assert_eq!(StreamAction::default(), StreamAction::Continue);
    }

    #[test]
    fn stream_action_is_continue() {
        assert!(StreamAction::Continue.is_continue());
        assert!(!StreamAction::Complete.is_continue());
        assert!(!StreamAction::Stop.is_continue());
    }

    #[test]
    fn stream_action_is_complete() {
        assert!(!StreamAction::Continue.is_complete());
        assert!(StreamAction::Complete.is_complete());
        assert!(!StreamAction::Stop.is_complete());
    }

    #[test]
    fn stream_action_is_stop() {
        assert!(!StreamAction::Continue.is_stop());
        assert!(!StreamAction::Complete.is_stop());
        assert!(StreamAction::Stop.is_stop());
    }

    #[test]
    fn collected_response_new() {
        let response = CollectedResponse::new("Hello".to_string(), StopReason::EndTurn, 1);

        assert_eq!(response.text, "Hello");
        assert_eq!(response.stop_reason, StopReason::EndTurn);
        assert_eq!(response.token_count, 1);
    }

    #[test]
    fn collected_response_is_complete() {
        let complete = CollectedResponse::new("test".to_string(), StopReason::EndTurn, 1);
        assert!(complete.is_complete());

        let truncated = CollectedResponse::new("test".to_string(), StopReason::MaxTokens, 1);
        assert!(!truncated.is_complete());
    }

    #[test]
    fn collected_response_is_truncated() {
        let truncated = CollectedResponse::new("test".to_string(), StopReason::MaxTokens, 1);
        assert!(truncated.is_truncated());

        let complete = CollectedResponse::new("test".to_string(), StopReason::EndTurn, 1);
        assert!(!complete.is_truncated());
    }

    #[test]
    fn collected_response_needs_tool_call() {
        let tool_use = CollectedResponse::new("".to_string(), StopReason::ToolUse, 0);
        assert!(tool_use.needs_tool_call());

        let complete = CollectedResponse::new("test".to_string(), StopReason::EndTurn, 1);
        assert!(!complete.needs_tool_call());
    }

    #[test]
    fn collected_response_default() {
        let response = CollectedResponse::default();

        assert!(response.text.is_empty());
        assert_eq!(response.stop_reason, StopReason::EndTurn);
        assert_eq!(response.token_count, 0);
        assert_eq!(response.usage, Usage::default());
        assert!(response.tool_calls.is_empty());
    }

    #[test]
    fn collected_response_new_has_empty_tool_calls() {
        let response = CollectedResponse::new("test".to_string(), StopReason::EndTurn, 1);
        assert!(response.tool_calls.is_empty());
        assert!(!response.has_tool_calls());
    }

    #[test]
    fn collected_response_with_tool_calls() {
        let tool_call = ExecutedToolCall::success(
            "tc_1",
            "calculator",
            serde_json::json!({"expr": "2+2"}),
            serde_json::json!({"result": 4}),
        );

        let response = CollectedResponse::with_tool_calls(
            "The result is 4".to_string(),
            StopReason::EndTurn,
            5,
            vec![tool_call],
        );

        assert!(response.has_tool_calls());
        assert_eq!(response.tool_calls.len(), 1);
        assert_eq!(response.tool_calls[0].name, "calculator");
    }

    #[test]
    fn collected_response_carries_usage() {
        let usage = Usage {
            input_tokens: 12,
            output_tokens: 34,
            ..Usage::default()
        };

        let response =
            CollectedResponse::new("hi".to_string(), StopReason::EndTurn, 1).with_usage(usage);

        assert_eq!(response.usage, usage);
    }

    #[test]
    fn collected_response_carries_the_turn_it_was_given() {
        let turn_id = TurnId::new();

        let response = CollectedResponse::new("hi".to_string(), StopReason::EndTurn, 1)
            .with_turn_id(turn_id.clone());

        assert_eq!(response.turn_id, turn_id);
    }

    #[test]
    fn two_hand_built_responses_do_not_share_a_turn() {
        let first = CollectedResponse::new("a".to_string(), StopReason::EndTurn, 1);
        let second = CollectedResponse::new("b".to_string(), StopReason::EndTurn, 1);

        assert_ne!(first.turn_id, second.turn_id);
    }

    #[test]
    fn stream_context_pairs_a_turn_with_a_round() {
        let turn_id = TurnId::new();
        let correlation_id = CorrelationId::new();

        let context = StreamContext::new(turn_id.clone(), correlation_id.clone());

        assert_eq!(context.turn_id, turn_id);
        assert_eq!(context.correlation_id, correlation_id);
    }

    #[test]
    fn executed_tool_call_success() {
        let call = ExecutedToolCall::success(
            "tc_1",
            "my_tool",
            serde_json::json!({"arg": "value"}),
            serde_json::json!({"result": "ok"}),
        );

        assert!(call.is_success());
        assert!(!call.is_error());
        assert_eq!(call.id, "tc_1");
        assert_eq!(call.name, "my_tool");
    }

    #[test]
    fn executed_tool_call_error() {
        let call = ExecutedToolCall::error(
            "tc_2",
            "failing_tool",
            serde_json::json!({}),
            "Tool execution failed",
        );

        assert!(!call.is_success());
        assert!(call.is_error());
        assert_eq!(call.result.unwrap_err(), "Tool execution failed");
    }
}
