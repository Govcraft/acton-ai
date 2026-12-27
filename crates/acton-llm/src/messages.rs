//! Shared conversation, tool and usage types.

use crate::content::Content;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

// =============================================================================
// Conversation Messages
// =============================================================================

/// A message in a conversation.
///
/// The content is text, images, or both in order. A string converts into
/// it, so text-only code reads as it always has:
///
/// ```
/// use acton_llm::{Content, Image, Message};
///
/// let question = Message::user("What is Rust?");
/// assert_eq!(question.text(), "What is Rust?");
///
/// let with_image = Message::user(
///     Content::new()
///         .image(Image::from_url("https://example.com/chart.png"))
///         .text("What does this chart show?"),
/// );
/// assert!(with_image.content.has_images());
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Message {
    /// The role of the message sender
    pub role: MessageRole,
    /// The content of the message: text, images, or both in order.
    pub content: Content,
    /// Optional tool calls in this message
    pub tool_calls: Option<Vec<ToolCall>>,
    /// ID of the tool call this message responds to
    pub tool_call_id: Option<String>,
    /// Reasoning a provider wants handed back with this assistant message,
    /// in a form only that provider can read. See [`ReasoningState`].
    ///
    /// Set by whoever runs a turn, from
    /// [`LLMClientResponse::reasoning_state`](crate::LLMClientResponse::reasoning_state),
    /// on the message that holds the reply. The clients for a ChatGPT plan
    /// and for Anthropic return it and send it back, and so does the
    /// OpenAI-compatible one
    /// when its provider names a
    /// [`reasoning_field`](crate::ProviderConfig::reasoning_field); the
    /// other clients ignore it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_state: Option<ReasoningState>,
}

/// Reasoning a provider returned for an assistant message, to be handed
/// back to the same provider with the message it belongs to.
///
/// A model that reasons before it calls a tool works better when it gets
/// that reasoning back with the tool's result. A provider that keeps no
/// conversation on its side returns the reasoning as items only it can
/// read, and expects them again in the history. Others return plain text
/// and want that again, some of them for as long as the chat goes on: see
/// [`kept`](Self::kept).
///
/// The reasoning is never saved with a chat. A client must do without it
/// where it is missing.
///
/// The items are not for people and not for another provider: show them
/// nowhere, cut them from a history like any other provider-only content,
/// and leave them out of a request that goes to a provider other than
/// [`provider`](Self::provider), as one does after a failover. For a run
/// record there is [`for_record`](Self::for_record).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ReasoningState {
    /// Who the reasoning came from, and the only one it may be sent back
    /// to. The client that received it chooses the name:
    /// [`ProviderConfig::reasoning_origin`](crate::ProviderConfig::reasoning_origin)
    /// gives the one a built-in client uses.
    pub provider: String,
    /// The items, exactly as the provider sent them. Empty for a provider
    /// that wants nothing but [`text`](Self::text).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub items: Vec<serde_json::Value>,
    /// The part of the reasoning a person can read, as the client that
    /// received it sets it. Empty when there is none.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub text: String,
    /// For how long the provider wants the reasoning back.
    #[serde(default, skip_serializing_if = "ReasoningKept::is_turn")]
    pub kept: ReasoningKept,
    /// In a run record: how much was sent in items the record does not
    /// show. `None` everywhere else.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub not_shown: Option<ReasoningSize>,
    /// Where the reasoning stood, for a provider that takes it back only
    /// there. Never saved or recorded: it holds for this process alone.
    #[serde(skip)]
    pub place: Option<Box<ReasoningPlace>>,
}

/// Where a reply's reasoning stood in the conversation and in the reply.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ReasoningPlace {
    /// A fingerprint of everything the request held before the reply.
    pub after: u64,
    /// How the reply was laid out.
    pub layout: Vec<ReplyPart>,
    /// What the provider said when it refused the reasoning of earlier
    /// replies. The request was then sent without any, and only this
    /// reply's reasoning and later ones go back.
    pub earlier_refused: Option<String>,
}

/// One part of a reply that reasoned, in the order the provider sent them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReplyPart {
    /// The next of the [`items`](ReasoningState::items).
    Reasoning,
    /// This many more bytes of the reply's text.
    Text(usize),
    /// The next of the reply's tool calls, by a fingerprint of its name and
    /// arguments.
    ToolCall(u64),
}

/// For how long a provider wants a model's reasoning back.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ReasoningKept {
    /// Until the turn ends: with the tool calls it led to, and not later.
    #[default]
    Turn,
    /// For as long as the chat is open: with every later request.
    Chat,
}

impl ReasoningKept {
    // Serde hands over a reference.
    #[allow(clippy::trivially_copy_pass_by_ref)]
    fn is_turn(&self) -> bool {
        *self == Self::Turn
    }
}

/// How much reasoning there was, where it is not shown.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ReasoningSize {
    /// How many items.
    pub items: u64,
    /// Their size as JSON, in bytes.
    pub bytes: u64,
}

impl ReasoningState {
    /// Reasoning items received from `provider`.
    #[must_use]
    pub fn new(provider: impl Into<String>, items: Vec<serde_json::Value>) -> Self {
        Self {
            provider: provider.into(),
            items,
            text: String::new(),
            kept: ReasoningKept::Turn,
            not_shown: None,
            place: None,
        }
    }

    /// Sets the part of the reasoning a person can read.
    #[must_use]
    pub fn with_text(mut self, text: impl Into<String>) -> Self {
        self.text = text.into();
        self
    }

    /// Ties the reasoning to where it stood. See [`place`](Self::place).
    #[must_use]
    pub fn placed(mut self, place: ReasoningPlace) -> Self {
        self.place = Some(Box::new(place));
        self
    }

    /// What the provider said when it refused the reasoning that came
    /// before this reply, if it did.
    #[must_use]
    pub fn earlier_refused(&self) -> Option<&str> {
        self.place.as_ref()?.earlier_refused.as_deref()
    }

    /// Has the reasoning kept for as long as the chat is open, for a
    /// provider that wants it with every later request.
    #[must_use]
    pub const fn kept_for_the_chat(mut self) -> Self {
        self.kept = ReasoningKept::Chat;
        self
    }

    /// The reasoning as a run record shows it: its text, and of the items
    /// only how many there were and how large.
    #[must_use]
    pub fn for_record(&self) -> Self {
        let size = |items: &[serde_json::Value]| ReasoningSize {
            items: items.len() as u64,
            bytes: items.iter().map(|item| item.to_string().len() as u64).sum(),
        };
        Self {
            provider: self.provider.clone(),
            items: Vec::new(),
            text: self.text.clone(),
            kept: self.kept,
            not_shown: if self.items.is_empty() {
                self.not_shown
            } else {
                Some(size(&self.items))
            },
            place: None,
        }
    }
}

// The items may hold what the model reasoned about, in whatever form.
impl std::fmt::Debug for ReasoningState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReasoningState")
            .field("provider", &self.provider)
            .field("items", &self.items.len())
            .field("text_bytes", &self.text.len())
            .field("kept", &self.kept)
            .finish()
    }
}

impl Message {
    /// Creates a new user message.
    #[must_use]
    pub fn user(content: impl Into<Content>) -> Self {
        Self {
            role: MessageRole::User,
            content: content.into(),
            tool_calls: None,
            tool_call_id: None,
            reasoning_state: None,
        }
    }

    /// Creates a new assistant message.
    #[must_use]
    pub fn assistant(content: impl Into<Content>) -> Self {
        Self {
            role: MessageRole::Assistant,
            content: content.into(),
            tool_calls: None,
            tool_call_id: None,
            reasoning_state: None,
        }
    }

    /// Creates a new assistant message with tool calls.
    #[must_use]
    pub fn assistant_with_tools(content: impl Into<Content>, tool_calls: Vec<ToolCall>) -> Self {
        Self {
            role: MessageRole::Assistant,
            content: content.into(),
            tool_calls: Some(tool_calls),
            tool_call_id: None,
            reasoning_state: None,
        }
    }

    /// Creates a new tool response message.
    #[must_use]
    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<Content>) -> Self {
        Self {
            role: MessageRole::Tool,
            content: content.into(),
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
            reasoning_state: None,
        }
    }

    /// Creates a new system message.
    #[must_use]
    pub fn system(content: impl Into<Content>) -> Self {
        Self {
            role: MessageRole::System,
            content: content.into(),
            tool_calls: None,
            tool_call_id: None,
            reasoning_state: None,
        }
    }

    /// Creates a message of any role.
    ///
    /// The other constructors are shorthands for this one. Add what the
    /// message carries besides its content with
    /// [`with_tool_calls`](Self::with_tool_calls),
    /// [`with_tool_call_id`](Self::with_tool_call_id) and
    /// [`with_reasoning_state`](Self::with_reasoning_state).
    #[must_use]
    pub fn new(role: MessageRole, content: impl Into<Content>) -> Self {
        Self {
            role,
            content: content.into(),
            tool_calls: None,
            tool_call_id: None,
            reasoning_state: None,
        }
    }

    /// Sets the tool calls this message makes.
    #[must_use]
    pub fn with_tool_calls(mut self, tool_calls: Vec<ToolCall>) -> Self {
        self.tool_calls = Some(tool_calls);
        self
    }

    /// Names the tool call this message answers.
    #[must_use]
    pub fn with_tool_call_id(mut self, tool_call_id: impl Into<String>) -> Self {
        self.tool_call_id = Some(tool_call_id.into());
        self
    }

    /// Sets the reasoning to hand back to the provider with this message.
    #[must_use]
    pub fn with_reasoning_state(mut self, reasoning_state: ReasoningState) -> Self {
        self.reasoning_state = Some(reasoning_state);
        self
    }

    /// The text of the message, without any images.
    ///
    /// Shorthand for [`Content::to_text`] on [`content`](Self::content).
    #[must_use]
    pub fn text(&self) -> Cow<'_, str> {
        self.content.to_text()
    }
}

/// The role of a message sender.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MessageRole {
    /// System instructions
    System,
    /// User input
    User,
    /// Assistant response
    Assistant,
    /// Tool response
    Tool,
}

impl std::fmt::Display for MessageRole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::System => write!(f, "system"),
            Self::User => write!(f, "user"),
            Self::Assistant => write!(f, "assistant"),
            Self::Tool => write!(f, "tool"),
        }
    }
}

// =============================================================================
// LLM Messages
// =============================================================================

/// How the model should choose among the offered tools.
///
/// This is a closed protocol concept shared by the Anthropic Messages API and
/// the OpenAI chat-completions API, so it is deliberately **not**
/// `#[non_exhaustive]` — the four variants below cover the whole space both
/// wire formats express, and callers benefit from exhaustive `match`es.
///
/// Each client maps the variants onto its own wire encoding:
///
/// | Variant        | Anthropic                        | OpenAI-compatible                                    |
/// |----------------|----------------------------------|------------------------------------------------------|
/// | [`Self::Auto`] | `{"type":"auto"}`                | `"auto"`                                             |
/// | [`Self::Any`]  | `{"type":"any"}`                 | `"required"`                                         |
/// | [`Self::Tool`] | `{"type":"tool","name":…}`       | `{"type":"function","function":{"name":…}}`          |
/// | [`Self::None`] | `{"type":"none"}`                | `"none"`                                             |
///
/// When the tool choice argument is `Option::None` the key is omitted from
/// the request body entirely, leaving the provider's own default in force.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    /// Let the model decide whether to call a tool or answer directly.
    Auto,
    /// Require the model to call one of the offered tools, its choice which.
    Any,
    /// Require the model to call the named tool specifically.
    Tool(String),
    /// Forbid tool calls; the model must answer with text.
    None,
}

/// The reason the LLM stopped generating.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// Normal completion
    EndTurn,
    /// Reached maximum tokens
    MaxTokens,
    /// Model wants to call tools
    ToolUse,
    /// User-initiated stop
    StopSequence,
    /// The provider could not make the reply fit the schema it was held to.
    ///
    /// Discard the whole reply and run none of its tool calls. The same
    /// request, sent again, can succeed. Its tokens are billed.
    SchemaEnforcementFailed,
    /// The request failed terminally and will not be retried.
    ///
    /// Emitted by the provider when a request errors without a retry (or
    /// after retries are exhausted), so collectors can distinguish a failed
    /// round from an empty successful one. Details are in the provider logs.
    Error,
}

// =============================================================================
// Token Usage
// =============================================================================

/// Token counts reported by a provider for one request.
///
/// This is the framework's single canonical usage type; each client converts
/// its own wire shape into it. Fields a provider does not report stay `0` —
/// a zeroed `Usage` means "the provider told us nothing", not "no tokens were
/// spent", so never render it as a definitive figure.
///
/// `input_tokens` counts **uncached** input only, matching Anthropic's wire
/// semantics. The OpenAI client subtracts `cached_tokens` from `prompt_tokens`
/// so both providers agree, which keeps per-rate cost arithmetic uniform.
///
/// Deliberately not `#[non_exhaustive]`: tests and callers legitimately
/// construct it. New fields may still arrive in a minor bump of this 0.x
/// crate, so prefer `..Usage::default()` when constructing it literally.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    /// Uncached input (prompt) tokens.
    pub input_tokens: u64,
    /// Generated output (completion) tokens, including reasoning.
    pub output_tokens: u64,
    /// Subset of [`Self::output_tokens`] spent on reasoning, or `0` if unreported.
    /// This breakdown does not add to total tokens or cost.
    #[serde(default)]
    pub reasoning_tokens: u64,
    /// Input tokens served from a prompt cache. `0` when unreported.
    pub cache_read_tokens: u64,
    /// Input tokens written into a prompt cache. `0` when unreported.
    pub cache_creation_tokens: u64,
}

impl Usage {
    /// Returns true when every counter is zero, i.e. the provider reported
    /// nothing usable.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.input_tokens == 0
            && self.output_tokens == 0
            && self.reasoning_tokens == 0
            && self.cache_read_tokens == 0
            && self.cache_creation_tokens == 0
    }

    /// Everything the model was sent: uncached input, and what a prompt
    /// cache served or stored.
    #[must_use]
    pub const fn sent_tokens(&self) -> u64 {
        self.input_tokens
            .saturating_add(self.cache_read_tokens)
            .saturating_add(self.cache_creation_tokens)
    }

    /// Total input, cache and output tokens, counting reasoning once.
    #[must_use]
    pub const fn total_tokens(&self) -> u64 {
        self.input_tokens
            .saturating_add(self.output_tokens)
            .saturating_add(self.cache_read_tokens)
            .saturating_add(self.cache_creation_tokens)
    }
}

impl core::ops::Add for Usage {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self {
            input_tokens: self.input_tokens.saturating_add(rhs.input_tokens),
            output_tokens: self.output_tokens.saturating_add(rhs.output_tokens),
            reasoning_tokens: self.reasoning_tokens.saturating_add(rhs.reasoning_tokens),
            cache_read_tokens: self.cache_read_tokens.saturating_add(rhs.cache_read_tokens),
            cache_creation_tokens: self
                .cache_creation_tokens
                .saturating_add(rhs.cache_creation_tokens),
        }
    }
}

impl core::ops::AddAssign for Usage {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl core::iter::Sum for Usage {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::default(), |acc, usage| acc + usage)
    }
}

// =============================================================================
// Tool Messages
// =============================================================================

/// Definition of a tool that can be called by the LLM.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolDefinition {
    /// The name of the tool
    pub name: String,
    /// Description of what the tool does
    pub description: String,
    /// JSON Schema for the tool's input parameters
    pub input_schema: serde_json::Value,
    /// Whether re-running a completed invocation with the same arguments is
    /// safe.
    ///
    /// Checkpoint resume consults this after a crash: a tool that *may* have
    /// run before the process died is only re-executed when it declares
    /// itself idempotent (`read_file` trivially is; `bash` never is by
    /// default). The declaration is metadata for the loop, not for the model
    /// — providers never see it on the wire.
    ///
    /// Defaults to `false`: a tool that says nothing is assumed to have side
    /// effects, because the cost of wrongly re-running one is a double
    /// execution the checkpoint exists to prevent.
    #[serde(default)]
    pub idempotent: bool,
    /// Whether calls to this tool may overlap with calls to other tools that
    /// say the same, and with each other.
    ///
    /// Not the same as [`idempotent`](Self::idempotent): writing a file is
    /// safe to repeat, but two overlapping writes to it are not. The
    /// declaration is metadata for whoever runs the calls. Providers never see
    /// it on the wire.
    ///
    /// Defaults to `false`: a tool that says nothing runs alone.
    #[serde(default)]
    pub parallel: bool,
}

impl ToolDefinition {
    /// Describes a tool that runs alone and is not safe to re-run.
    ///
    /// # Example
    ///
    /// ```
    /// use acton_llm::ToolDefinition;
    ///
    /// let search = ToolDefinition::new(
    ///     "search",
    ///     "Searches the catalogue.",
    ///     serde_json::json!({
    ///         "type": "object",
    ///         "properties": { "query": { "type": "string" } },
    ///         "required": ["query"],
    ///     }),
    /// )
    /// .parallel();
    /// assert!(search.parallel);
    /// ```
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        input_schema: serde_json::Value,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            input_schema,
            idempotent: false,
            parallel: false,
        }
    }

    /// Declares that calls to this tool may overlap. See
    /// [`parallel`](Self::parallel).
    #[must_use]
    pub fn parallel(mut self) -> Self {
        self.parallel = true;
        self
    }

    /// Declares this tool safe to re-run after an uncertain first execution.
    #[must_use]
    pub fn idempotent(mut self) -> Self {
        self.idempotent = true;
        self
    }
}

/// A tool call requested by the LLM.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Unique ID for this tool call
    pub id: String,
    /// The name of the tool to call
    pub name: String,
    /// The arguments to pass to the tool (as JSON)
    pub arguments: serde_json::Value,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A count for each billable category.
    fn usage(input: u64, output: u64, read: u64, creation: u64) -> Usage {
        Usage {
            input_tokens: input,
            output_tokens: output,
            cache_read_tokens: read,
            cache_creation_tokens: creation,
            ..Usage::default()
        }
    }

    #[test]
    fn usage_default_is_all_zeros() {
        assert_eq!(Usage::default(), usage(0, 0, 0, 0));
        assert!(Usage::default().is_empty());
    }

    #[test]
    fn usage_add_sums_each_field_independently() {
        let total = usage(1, 2, 3, 4) + usage(10, 20, 30, 40);

        assert_eq!(total, usage(11, 22, 33, 44));
    }

    #[test]
    fn usage_add_assign_accumulates_in_place() {
        let mut total = Usage::default();

        total += usage(1, 2, 3, 4);
        total += usage(10, 20, 30, 40);

        assert_eq!(total, usage(11, 22, 33, 44));
    }

    #[test]
    fn usage_add_saturates_instead_of_overflowing() {
        let max = usage(u64::MAX, u64::MAX, u64::MAX, u64::MAX);

        assert_eq!(max + usage(1, 1, 1, 1), max);
    }

    #[test]
    fn usage_sums_over_an_iterator() {
        let rounds = vec![usage(1, 2, 0, 0), usage(3, 4, 0, 0), usage(5, 6, 0, 0)];

        let total: Usage = rounds.into_iter().sum();

        assert_eq!(total, usage(9, 12, 0, 0));
    }

    #[test]
    fn usage_total_tokens_counts_every_billable_category() {
        assert_eq!(usage(1, 2, 3, 4).total_tokens(), 10);
    }

    #[test]
    fn reasoning_sums_without_inflating_output_or_totals() {
        let round = Usage {
            reasoning_tokens: 3,
            ..usage(1, 5, 2, 0)
        };
        let total: Usage = [round, round].into_iter().sum();
        assert_eq!(total.reasoning_tokens, 6);
        assert_eq!(total.output_tokens, 10);
        assert_eq!(total.total_tokens(), 16);

        let max = Usage {
            reasoning_tokens: u64::MAX,
            ..Usage::default()
        };
        assert!(!max.is_empty());
        assert_eq!((max + round).reasoning_tokens, u64::MAX);
    }

    #[test]
    fn usage_from_older_checkpoints_defaults_to_no_reasoning_count() {
        let legacy = r#"{"input_tokens":1,"output_tokens":2,"cache_read_tokens":3,"cache_creation_tokens":4}"#;
        assert_eq!(
            serde_json::from_str::<Usage>(legacy).unwrap(),
            usage(1, 2, 3, 4)
        );
    }

    #[test]
    fn usage_is_empty_only_when_every_field_is_zero() {
        assert!(!usage(0, 0, 0, 1).is_empty());
        assert!(!usage(0, 0, 1, 0).is_empty());
        assert!(!usage(0, 1, 0, 0).is_empty());
        assert!(!usage(1, 0, 0, 0).is_empty());
    }

    #[test]
    fn usage_round_trips_through_json() {
        let original = Usage {
            reasoning_tokens: 2,
            ..usage(7, 8, 9, 10)
        };

        let json = serde_json::to_string(&original).unwrap();
        let parsed: Usage = serde_json::from_str(&json).unwrap();

        assert_eq!(original, parsed);
    }

    #[test]
    fn message_user_creation() {
        let msg = Message::user("Hello, agent!");

        assert_eq!(msg.role, MessageRole::User);
        assert_eq!(msg.content, "Hello, agent!");
        assert!(msg.tool_calls.is_none());
        assert!(msg.tool_call_id.is_none());
    }

    #[test]
    fn message_assistant_creation() {
        let msg = Message::assistant("I can help with that.");

        assert_eq!(msg.role, MessageRole::Assistant);
        assert_eq!(msg.content, "I can help with that.");
    }

    #[test]
    fn message_assistant_with_tools() {
        let tool_calls = vec![ToolCall {
            id: "tc_123".to_string(),
            name: "search".to_string(),
            arguments: serde_json::json!({"query": "Rust actors"}),
        }];

        let msg = Message::assistant_with_tools("Let me search for that.", tool_calls);

        assert_eq!(msg.role, MessageRole::Assistant);
        assert!(msg.tool_calls.is_some());
        assert_eq!(msg.tool_calls.as_ref().unwrap().len(), 1);
    }

    #[test]
    fn message_tool_response() {
        let msg = Message::tool("tc_123", "Search results: ...");

        assert_eq!(msg.role, MessageRole::Tool);
        assert_eq!(msg.tool_call_id, Some("tc_123".to_string()));
    }

    #[test]
    fn message_role_display() {
        assert_eq!(MessageRole::System.to_string(), "system");
        assert_eq!(MessageRole::User.to_string(), "user");
        assert_eq!(MessageRole::Assistant.to_string(), "assistant");
        assert_eq!(MessageRole::Tool.to_string(), "tool");
    }

    #[test]
    fn tool_definition_serialization() {
        let tool = ToolDefinition {
            idempotent: false,
            parallel: false,
            name: "calculator".to_string(),
            description: "Performs basic arithmetic".to_string(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "expression": {"type": "string"}
                },
                "required": ["expression"]
            }),
        };

        let json = serde_json::to_string(&tool).unwrap();
        let deserialized: ToolDefinition = serde_json::from_str(&json).unwrap();

        assert_eq!(tool, deserialized);
    }

    #[test]
    fn stop_reason_serialization() {
        let reasons = vec![
            StopReason::EndTurn,
            StopReason::MaxTokens,
            StopReason::ToolUse,
            StopReason::StopSequence,
        ];

        for reason in reasons {
            let json = serde_json::to_string(&reason).unwrap();
            let deserialized: StopReason = serde_json::from_str(&json).unwrap();
            assert_eq!(reason, deserialized);
        }
    }
}
