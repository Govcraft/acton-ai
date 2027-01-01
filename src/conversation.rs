//! Managed conversation abstraction for multi-turn interactions.
//!
//! This module provides the [`Conversation`] type which handles automatic history
//! management, reducing boilerplate in multi-turn conversation scenarios.
//!
//! `Conversation` is an actor-based wrapper: a `ConversationActor` owns the history
//! and applies one operation at a time, and the public [`Conversation`] handle is
//! `Clone + Send + 'static` with all methods taking `&self`.
//!
//! # Example
//!
//! ```rust,ignore
//! use acton_ai::prelude::*;
//!
//! let runtime = ActonAI::builder()
//!     .app_name("my-app")
//!     .ollama("qwen2.5:7b")
//!     .with_builtins()
//!     .launch()
//!     .await?;
//!
//! let conv = runtime.conversation()
//!     .system("You are a helpful assistant.")
//!     .build()
//!     .await;
//!
//! // History is automatically managed
//! let response = conv.send("What is Rust?").await?;
//! println!("Assistant: {}", response.text);
//!
//! let response = conv.send("How does ownership work?").await?;
//! println!("Assistant: {}", response.text);
//! ```

use crate::error::ActonAIError;
use crate::facade::ActonAI;
use crate::known_files::KnownFiles;
use crate::llm::{ExtraBody, SamplingParams};
use crate::memory::note::{FOR_THE_NEXT, NOTE_SAYS};
use crate::messages::{Content, Message, ToolDefinition};
use crate::prompt::SharedToolSpec;
use crate::record::RunRecorder;
use crate::stream::CollectedResponse;
use crate::types::{ConversationId, CorrelationId, TurnId};
use acton_reactive::prelude::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::sync::{mpsc, watch};

mod actor;
mod adding;
pub(crate) use actor::{is_tool_work, was_sent_last, TurnTaken};
use actor::{Asker, Dialogue, Operation, PersonStops, SendTurn, SentBesideNow, Settle, Settled};

pub use adding::{Added, AddedMessage, Adding, Addition, AnythingToAdd};

/// Type alias for input mapper functions used in [`ChatConfig`].
type InputMapperFn = Box<dyn FnMut(&str) -> String + Send>;

mod default_prompt;
mod tool_prompt;
pub(crate) use default_prompt::fit_to_tools;
pub use default_prompt::{default_system_prompt, DefaultPromptTools, DEFAULT_SYSTEM_PROMPT};
pub use tool_prompt::ToolPrompt;

/// Name of the conversation-exit tool the chat loop injects.
///
/// Exists for embedders (and this crate's own launch validation) that need
/// to know which tool name the framework reserves for itself:
/// [`Conversation::run_chat`] and
/// [`ConversationBuilder::with_exit_tool`] register a tool under this name,
/// so a custom tool holding it would silently intercept the model's exit
/// call and the chat could never end through the tool. Both
/// [`ConversationBuilder`] registration and
/// [`ActonAIBuilder::launch`](crate::facade::ActonAIBuilder::launch) therefore
/// refuse the name outright.
pub const EXIT_CONVERSATION_TOOL: &str = "exit_conversation";

// =========================================================================
// ChatConfig (unchanged from original)
// =========================================================================

/// Configuration for the chat loop.
///
/// Created via [`ChatConfig::new()`] and passed to
/// [`Conversation::run_chat_with()`](Conversation::run_chat_with).
///
/// For custom token handling (e.g., sending to a websocket), use the lower-level
/// [`Conversation::send_streaming()`] API in your own loop instead.
///
/// # Example
///
/// ```rust,ignore
/// use acton_ai::prelude::*;
///
/// conv.run_chat_with(
///     ChatConfig::new()
///         .user_prompt(">>> ")
///         .assistant_prompt("AI: ")
///         .map_input(|s| format!("[context] {}", s))
/// ).await?;
/// ```
pub struct ChatConfig {
    /// The prompt shown before user input (default: "You: ")
    user_prompt: String,
    /// The prefix shown before assistant responses (default: "Assistant: ")
    assistant_prompt: String,
    /// Optional function to transform user input before sending
    input_mapper: Option<InputMapperFn>,
}

impl Default for ChatConfig {
    fn default() -> Self {
        Self {
            user_prompt: "You: ".to_string(),
            assistant_prompt: "Assistant: ".to_string(),
            input_mapper: None,
        }
    }
}

impl ChatConfig {
    /// Creates a new chat configuration with default settings.
    ///
    /// Default settings:
    /// - User prompt: "You: "
    /// - Assistant prompt: "Assistant: "
    /// - Tokens printed to stdout
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let config = ChatConfig::new()
    ///     .user_prompt(">>> ");
    /// ```
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the prompt shown before user input.
    ///
    /// Default: "You: "
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// ChatConfig::new().user_prompt(">>> ")
    /// ```
    #[must_use]
    pub fn user_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.user_prompt = prompt.into();
        self
    }

    /// Sets the prefix shown before assistant responses.
    ///
    /// Default: "Assistant: "
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// ChatConfig::new().assistant_prompt("AI: ")
    /// ```
    #[must_use]
    pub fn assistant_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.assistant_prompt = prompt.into();
        self
    }

    /// Sets a function to transform user input before sending to the LLM.
    ///
    /// Use this to add context, preprocess input, or inject system information.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// ChatConfig::new()
    ///     .map_input(|s| format!("[User context: admin] {}", s))
    /// ```
    #[must_use]
    pub fn map_input<F>(mut self, f: F) -> Self
    where
        F: FnMut(&str) -> String + Send + 'static,
    {
        self.input_mapper = Some(Box::new(f));
        self
    }
}

impl std::fmt::Debug for ChatConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatConfig")
            .field("user_prompt", &self.user_prompt)
            .field("assistant_prompt", &self.assistant_prompt)
            .field("has_input_mapper", &self.input_mapper.is_some())
            .finish()
    }
}

// =========================================================================
// Exit tool definition (unchanged)
// =========================================================================

/// Creates the exit tool definition for conversation termination.
fn exit_tool_definition() -> ToolDefinition {
    ToolDefinition {
        idempotent: false,
        parallel: false,
        name: EXIT_CONVERSATION_TOOL.to_string(),
        description: "Call this tool when the user wants to end the conversation, \
                      say goodbye, or leave. Examples: 'bye', 'goodbye', 'I'm done', \
                      'quit', 'exit', 'see ya', 'thanks, that's all'."
            .to_string(),
        input_schema: serde_json::json!({
            "type": "object",
            "properties": {
                "farewell": {
                    "type": "string",
                    "description": "A friendly farewell message to the user"
                }
            },
            "required": ["farewell"]
        }),
    }
}

/// How one message of a [`Conversation`] is sent.
///
/// Empty by default, which is a plain [`Conversation::send`]. Pass it to
/// [`Conversation::send_with`].
#[derive(Clone, Debug, Default)]
pub struct TurnOptions {
    token_target: Option<ActorHandle>,
    report_to: Option<ActorHandle>,
    recorder: Option<RunRecorder>,
    files: Option<crate::kept_files::TurnFiles>,
    turn_id: Option<TurnId>,
    again: bool,
    context_sources: Vec<crate::audit::ContextSource>,
    add_from: Option<crate::config::tool::Asker>,
    leave_out_refused_images: bool,
    tell_when_taken: bool,
}

impl TurnOptions {
    /// Options that change nothing.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sends the answer's tokens to `handle` as they arrive, as
    /// [`Conversation::send_streaming`] does. The actor needs a handler for
    /// [`StreamToken`].
    #[must_use]
    pub fn stream_to(mut self, handle: &ActorHandle) -> Self {
        self.token_target = Some(handle.clone());
        self
    }

    /// Names the actor a turn begun with [`Conversation::start`] reports
    /// to. It is sent a [`StreamToken`] for each token and one
    /// [`TurnEnded`] when the turn is over, so it needs a handler for the
    /// second and, to show the answer as it grows, for the first. The rest
    /// is there for an actor that has a use for it: [`RoundStarted`],
    /// [`ToolStarted`], [`ToolEnded`], and [`TurnSettled`] when nothing of
    /// the turn runs any more.
    ///
    /// The turn is for that actor. If it has stopped by the time a token is
    /// due, the turn is cancelled rather than left to run unseen.
    #[must_use]
    pub fn report_to(mut self, handle: &ActorHandle) -> Self {
        self.report_to = Some(handle.clone());
        self
    }

    /// Writes everything the turn does into `recorder`: each request, each
    /// tool call and the decision about it, with timing and cost. A recorder
    /// given to one turn holds that turn alone; one given to several holds
    /// them all.
    #[must_use]
    pub fn record(mut self, recorder: &RunRecorder) -> Self {
        self.recorder = Some(recorder.clone());
        self
    }

    /// Keeps each file a tool of the turn is about to change, so that the
    /// person can go back. Ask a
    /// [`KeptFiles`](crate::kept_files::KeptFiles) for the turn's `files`
    /// first.
    #[must_use]
    pub fn keep_files(mut self, files: &crate::kept_files::TurnFiles) -> Self {
        self.files = Some(files.clone());
        self
    }

    /// Has the turn take this id, so the caller knows it before the turn
    /// starts and whether or not it ends well. The audit trail, the
    /// lifecycle events and the record all name the turn by it.
    #[must_use]
    pub fn turn_id(mut self, id: TurnId) -> Self {
        self.turn_id = Some(id);
        self
    }

    /// Names the instruction files that steer this turn, for its entry in
    /// the audit trail: scope, path and fingerprint, never the text.
    ///
    /// They are given for each turn, because a chat can change them on the
    /// way. Give those whose text is in the system prompt the turn is sent
    /// with, as
    /// [`AgentInstructions::context_sources`](crate::instructions::AgentInstructions::context_sources)
    /// lists them.
    #[must_use]
    pub fn context_sources(
        mut self,
        sources: impl IntoIterator<Item = crate::audit::ContextSource>,
    ) -> Self {
        self.context_sources = sources.into_iter().collect();
        self
    }

    /// Lets the person add to the turn while it runs. Each time its tool
    /// calls have returned, and before its next request, the turn asks
    /// `asker` whether there is [`AnythingToAdd`]. What the answer holds
    /// goes in as the person's next messages, so the model can change
    /// course without being stopped. The asker is told with [`Added`], and
    /// the history holds each as a user message in its place.
    ///
    /// The actor needs handlers for both. Without this nobody is asked, and
    /// a turn delegated to another agent never asks.
    ///
    /// A plain handle names one run of an actor. For one that a supervisor
    /// starts again, give its
    /// [`SupervisedChild`].
    ///
    /// ```rust,ignore
    /// session.mutate_on::<AnythingToAdd>(|actor, ctx| {
    ///     let answer = ctx.message().answer(actor.model.waiting());
    ///     let reply = ctx.reply_envelope();
    ///     Reply::pending(async move { reply.send(answer).await })
    /// });
    /// session.mutate_on_sync::<Added>(|actor, ctx| {
    ///     for message in &ctx.message().messages {
    ///         actor.model.no_longer_waits(&message.id);
    ///     }
    /// });
    /// ```
    #[must_use]
    pub fn add_from(mut self, asker: impl Into<crate::config::tool::Asker>) -> Self {
        self.add_from = Some(asker.into());
        self
    }

    /// Goes on without the images the provider refuses, for a chat with a
    /// person in it.
    ///
    /// A provider that does not take an image refuses the whole request, and
    /// so every later one, since the history still holds the image. With
    /// this the turn sends the request once more with a short text in the
    /// place of each image. If that is answered, the images were the reason:
    /// the answer says which were left out, in
    /// [`images_left_out`](CollectedResponse::images_left_out), and the
    /// conversation does not send them to that model again. If the provider
    /// said that its model takes none, it is sent none. A second refusal
    /// fails the turn with the reason of the first.
    ///
    /// The history keeps the images, so a model that takes them gets them
    /// after [`Conversation::set_provider`]. It is not tried after a rate
    /// limit, an outage, a refused key or a cap.
    ///
    /// Without this the turn fails. That is right where nobody sees that
    /// the model answered about an image it was not shown, as in a test of a
    /// model.
    #[must_use]
    pub fn leave_out_refused_images(mut self) -> Self {
        self.leave_out_refused_images = true;
        self
    }

    /// Sends a message again after its turn failed or was stopped.
    ///
    /// Such a turn leaves the message at the end of the history without an
    /// answer. Sent again in the ordinary way it would be added a second
    /// time, and the history would show it asked twice. With this, a
    /// message that is the same as the unanswered one at the end of the
    /// history takes its place: the history holds it once, and the answer
    /// follows it. Any other message is sent as usual.
    ///
    /// What the failed turn had done stays too, and what the person had
    /// added to it ([`add_from`](Self::add_from)): the model takes up where
    /// it stopped, and reads each message once.
    ///
    /// ```rust,ignore
    /// let asked = "Summarise the report.";
    /// if conv.send(asked).await.is_err() {
    ///     let answer = conv.send_with(asked, TurnOptions::new().again()).await?;
    /// }
    /// ```
    #[must_use]
    pub fn again(mut self) -> Self {
        self.again = true;
        self
    }

    /// Has the actor the turn [reports to](Self::report_to) told once the
    /// history has taken the message: see [`TurnTaken`].
    #[must_use]
    pub(crate) const fn tell_when_taken(mut self) -> Self {
        self.tell_when_taken = true;
        self
    }
}

/// Checks a message before it joins the history. An image that cannot be
/// sent would otherwise stay there and fail every later send as well.
fn sendable(content: Content) -> Result<Content, ActonAIError> {
    for image in content.images() {
        image
            .validate()
            .map_err(|error| ActonAIError::prompt_failed(error.to_string()))?;
    }
    Ok(content)
}

/// A streamed token message sent from the conversation to a user-provided actor.
///
/// Register a handler for this message type on your actor to receive
/// individual tokens as they are streamed from the LLM.
///
/// Every token names its turn. An actor that shows one turn at a time
/// compares it with the turn it is showing, so a token of a turn that was
/// cancelled a moment ago is never mistaken for the next turn's.
///
/// # Example
///
/// ```rust,ignore
/// use acton_ai::prelude::*;
///
/// actor.mutate_on::<StreamToken>(|_actor, ctx| {
///     print!("{}", ctx.message().text);
///     std::io::stdout().flush().ok();
///     Reply::ready()
/// });
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct StreamToken {
    /// The turn this token is part of.
    pub turn_id: TurnId,
    /// The token text.
    pub text: String,
}

impl StreamToken {
    /// A token of the turn `turn_id`. For an actor's own tests: the library
    /// makes the ones it sends.
    #[must_use]
    pub fn new(turn_id: TurnId, text: impl Into<String>) -> Self {
        Self {
            turn_id,
            text: text.into(),
        }
    }
}

/// A tool call began in a turn that reports to an actor.
///
/// Sent to the actor named with `report_to`, in one order with the turn's
/// [`StreamToken`]s and its [`TurnEnded`]: after the last token the model
/// streamed before asking for the tool, and before the first token that
/// follows the result. The same facts are broadcast as
/// [`TurnLifecycle::ToolStarted`](crate::messages::TurnLifecycle), which
/// travels another way and so can arrive before words spoken ahead of it.
///
/// Sent before the approval gate runs, so a call that goes on to be
/// refused is announced too and ends with a [`ToolEnded`] whose `success`
/// is false.
///
/// A call that is still running when its turn is cancelled may get no
/// [`ToolEnded`]. Close whatever is still open for a turn when its
/// [`TurnEnded`] arrives. Such a call was cut short, and has stopped by
/// the time [`TurnSettled`] arrives.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ToolStarted {
    /// The turn the call belongs to.
    pub turn_id: TurnId,
    /// The provider's id for the call. The same one is on its [`ToolEnded`].
    pub tool_call_id: String,
    /// The tool the model asked for.
    pub tool_name: String,
    /// The arguments the model proposed, with the audit trail's redaction
    /// applied when a trail is configured. An approval hook may change
    /// what actually runs.
    pub arguments: serde_json::Value,
}

/// A tool call ended in a turn that reports to an actor: it returned,
/// failed, or was refused. See [`ToolStarted`] for the order it keeps.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ToolEnded {
    /// The turn the call belongs to.
    pub turn_id: TurnId,
    /// The provider's id for the call, as on its [`ToolStarted`].
    pub tool_call_id: String,
    /// The tool that was called.
    pub tool_name: String,
    /// True when the tool ran and returned a value. False when it failed
    /// or the gate refused it.
    pub success: bool,
    /// One line about the result, the error or the refusal.
    pub summary: String,
    /// What the tool returned, or for a call that failed, its error in
    /// full as a string. `None` when the call never ran.
    ///
    /// It is whole and **not redacted**: it can hold a password the tool
    /// read. Before you store it or show it to anyone but the person at the
    /// screen, pass it through a
    /// [`Redactor`](crate::audit::Redactor), such as the one of the trail
    /// in use ([`AuditConfig::redactor`](crate::audit::AuditConfig::redactor)).
    /// A redactor goes by the names of keys, so it does not find a secret
    /// inside a text.
    pub output: Option<serde_json::Value>,
    /// Why the call did not run, when the gate refused it. `None` for a
    /// call that ran, whether or not it then failed.
    pub refused: Option<crate::policy::Refused>,
}

/// A request of a turn that reports to an actor has begun: the provider
/// took it up, and the model's words follow.
///
/// Sent to the actor named with `report_to`, in one order with the turn's
/// other messages: before the first [`StreamToken`] of the round, and after
/// the last [`ToolEnded`] of the round before. A turn has one for each
/// request it sends, so also one more when a request that broke off is sent
/// again: see [`starts_over`](Self::starts_over).
///
/// The provider broadcasts
/// [`LLMStreamStart`](crate::messages::LLMStreamStart) at the same moment,
/// for every request in the runtime and without the turn it belongs to.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct RoundStarted {
    /// The turn the request belongs to.
    pub turn_id: TurnId,
    /// The request, as named on the provider's broadcasts about it.
    pub correlation_id: CorrelationId,
    /// Whether it is in the place of a request that broke off or failed,
    /// with the same provider or with the next one of its chain. The tokens
    /// since the [`RoundStarted`] before are not part of the answer then:
    /// take them away, or say that the answer starts over.
    pub starts_over: bool,
}

/// A turn that reports to an actor is over, and this is how it went.
///
/// Sent once, to the actor named with [`TurnOptions::report_to`] or
/// [`PromptBuilder::report_to`], and to nobody else. It comes after the
/// turn's last [`StreamToken`], with none after it, whether the turn
/// answered, failed or was cancelled. A turn of a [`Conversation`] has
/// joined the history by the time this arrives.
///
/// A tool of a cancelled turn may still be letting go of its work.
/// [`TurnSettled`] follows when nothing of the turn runs any more.
///
/// A cancelled turn's `result` is an error whose
/// [`is_turn_cancelled`](ActonAIError::is_turn_cancelled) is true, and
/// `partial` holds what it had streamed.
///
/// ```rust,ignore
/// session.mutate_on_sync::<TurnEnded>(|actor, ctx| {
///     let ended = ctx.message();
///     match &ended.result {
///         Ok(response) => actor.model.show_answer(&ended.turn_id, response),
///         Err(error) if error.is_turn_cancelled() => actor.model.show_stopped(&ended.turn_id),
///         Err(error) => actor.model.show_failure(&ended.turn_id, error),
///     }
/// });
/// ```
///
/// [`PromptBuilder::report_to`]: crate::prompt::PromptBuilder::report_to
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct TurnEnded {
    /// The turn that ended.
    pub turn_id: TurnId,
    /// Its answer, or why there is none.
    pub result: Result<CollectedResponse, ActonAIError>,
    /// What a turn that did not answer had streamed before it stopped: the
    /// text of every token, in order, and at least every token the actor
    /// was sent. `None` for a turn that answered, and for one that stopped
    /// before its first token.
    ///
    /// It is for showing or keeping what the user already read. It is not
    /// in the conversation's history, which holds only whole answers.
    pub partial: Option<String>,
    /// The messages the person added while the turn ran, in order. See
    /// [`TurnOptions::add_from`]. One that was handed over and is not here
    /// was not taken, and is still to be sent.
    pub added: Vec<crate::types::MessageId>,
}

impl TurnEnded {
    /// The end of the turn `turn_id`. For an actor's own tests: the library
    /// makes the ones it sends.
    #[must_use]
    pub fn new(turn_id: TurnId, result: Result<CollectedResponse, ActonAIError>) -> Self {
        Self {
            turn_id,
            result,
            partial: None,
            added: Vec::new(),
        }
    }

    /// Says which messages the turn took in while it ran.
    #[must_use]
    pub fn with_added(mut self, added: Vec<crate::types::MessageId>) -> Self {
        self.added = added;
        self
    }

    /// Says what the turn had streamed. Kept only for a turn that did not
    /// answer and had streamed something.
    #[must_use]
    pub fn with_partial(mut self, streamed: impl Into<String>) -> Self {
        let streamed = streamed.into();
        self.partial = (self.result.is_err() && !streamed.is_empty()).then_some(streamed);
        self
    }
}

/// Nothing of a turn that reports to an actor is running any more.
///
/// [`TurnEnded`] comes the moment the outcome is known, so a stop shows at
/// once, while a call of the turn may still be on its way to stopping. This
/// follows it, once, for every turn: one that answered, failed, was
/// cancelled or died. By then the turn has accounted for itself, and it,
/// its tool calls and every turn delegated below it have stopped. It is
/// the moment to close a record of the turn, or to start work that must not
/// run beside one of its tools.
///
/// It says nothing about the outcome, and a [`ToolStarted`] that had no
/// [`ToolEnded`] gets none here either: that call was cut short, and
/// whether it had done its work is not known.
///
/// Tokens and tool events of the next turn may arrive before it. A turn whose
/// [`Conversation`] stops in the middle of it, as at a shutdown, is sent
/// neither this nor a [`TurnEnded`].
///
/// # What can outlive it
///
/// A call is stopped by dropping its future. Work the tool has handed to
/// something that does not stop with it goes on: a blocking closure, a
/// task or thread of its own, a program started without being tied to the
/// call, or an MCP server that keeps working on a request nobody waits
/// for.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TurnSettled {
    /// The turn that has stopped.
    pub turn_id: TurnId,
}

impl TurnSettled {
    /// Says that the turn `turn_id` has stopped. For an actor's own tests:
    /// the library makes the ones it sends.
    #[must_use]
    pub fn new(turn_id: TurnId) -> Self {
        Self { turn_id }
    }
}

/// Actor used internally by [`Conversation::run_chat_with`] to print tokens to stdout.
#[derive(Default, Debug)]
struct StdoutTokenPrinter;

// =========================================================================
// Conversation — thin, Clone + Send + 'static wrapper
// =========================================================================

/// A managed conversation with automatic history tracking.
///
/// `Conversation` is backed by an actor that serializes all operations through
/// its mailbox. This makes `Conversation` `Clone + Send + 'static` with all
/// methods taking `&self`, enabling safe sharing across tasks.
///
/// Each call to [`send`](Self::send) automatically:
/// 1. Adds the user message to history
/// 2. Sends the request to the LLM
/// 3. Adds the assistant response to history
/// 4. Returns the response
///
/// Create a `Conversation` using [`ActonAI::conversation()`](ActonAI::conversation)
/// and [`ConversationBuilder::build().await`](ConversationBuilder::build).
///
/// # Example
///
/// ```rust,ignore
/// let conv = runtime.conversation()
///     .system("You are a helpful assistant.")
///     .build()
///     .await;
///
/// loop {
///     let input = read_user_input();
///     let response = conv.send(&input).await?;
///     println!("{}", response.text);
/// }
/// ```
pub struct Conversation {
    /// Handle to the ConversationActor.
    handle: ActorHandle,
    /// Identifies this conversation in the audit trail.
    conversation_id: ConversationId,
    /// The ActonAI runtime (cheaply cloned via Arc).
    runtime: ActonAI,
    /// Exit flag — set when the exit tool is called.
    exit_requested: Arc<AtomicBool>,
    /// Whether the exit tool is enabled.
    exit_tool_enabled: Arc<AtomicBool>,
    /// Broadcast receiver for history changes.
    history_rx: watch::Receiver<Vec<Message>>,
    /// What the person added to the last message while the model worked on
    /// it, published by the actor.
    added_rx: watch::Receiver<Vec<AddedMessage>>,
    /// Lock-free history length.
    history_len: Arc<AtomicUsize>,
    /// Broadcast receiver for system prompt changes.
    system_prompt_rx: watch::Receiver<Option<String>>,
    /// Who its turns run as, from the next one on.
    agent_rx: watch::Receiver<Option<Arc<crate::agents::AgentFile>>>,
    /// Whether the actor keeps its turns' tool work. Decided at build.
    keeps_tool_rounds: bool,
    /// The tools that hand work to an agent, by name. Decided at build.
    agent_tools: Arc<[String]>,
    /// The names of its own tools. Decided at build.
    own_tools: Arc<[String]>,
}

// Compile-time assertion: Conversation is Clone + Send + 'static.
const _: () = {
    #[allow(dead_code)]
    fn assert_clone_send_static<T: Clone + Send + 'static>() {}
    #[allow(dead_code)]
    fn assert_conversation() {
        assert_clone_send_static::<Conversation>();
    }
};

impl Clone for Conversation {
    fn clone(&self) -> Self {
        Self {
            handle: self.handle.clone(),
            conversation_id: self.conversation_id.clone(),
            runtime: self.runtime.clone(),
            exit_requested: self.exit_requested.clone(),
            exit_tool_enabled: self.exit_tool_enabled.clone(),
            history_rx: self.history_rx.clone(),
            added_rx: self.added_rx.clone(),
            history_len: self.history_len.clone(),
            system_prompt_rx: self.system_prompt_rx.clone(),
            agent_rx: self.agent_rx.clone(),
            agent_tools: Arc::clone(&self.agent_tools),
            own_tools: Arc::clone(&self.own_tools),
            keeps_tool_rounds: self.keeps_tool_rounds,
        }
    }
}

impl Conversation {
    /// Whether the tool `name` of this conversation hands work to an agent.
    pub(crate) fn hands_to_an_agent(&self, name: &str) -> bool {
        self.agent_tools.iter().any(|tool| tool == name)
    }

    /// Whether the model is offered the tool `name` in this conversation: one
    /// of its own or a built-in, which the runtime's policy lets it call and
    /// the agent it runs as may use.
    pub(crate) fn has_tool(&self, name: &str) -> bool {
        let is_built_in = || {
            let builtins = self.runtime.builtins();
            self.runtime.is_auto_builtins()
                && builtins.is_some_and(|builtins| builtins.get_config(name).is_some())
        };
        let policy = self.runtime.tool_policy();
        (self.own_tools.iter().any(|tool| tool == name) || is_built_in())
            && policy.is_none_or(|policy| policy.permits_name(name))
            && self.agent().is_none_or(|agent| agent.may_use(name))
    }

    /// This conversation's identity.
    ///
    /// The same ID appears on every audit entry the conversation's turns
    /// produce, which is how a reviewer groups the tool calls of one exchange
    /// out of a shared trail.
    #[must_use]
    pub fn id(&self) -> &ConversationId {
        &self.conversation_id
    }

    /// Sends a message and receives a response, automatically managing history.
    ///
    /// This is the primary method for interacting with a conversation. It:
    /// 1. Adds the user message to the conversation history
    /// 2. Sends the request to the LLM with the full history
    /// 3. Adds the assistant's response to history
    /// 4. Returns the collected response
    ///
    /// If builtins were configured with [`with_builtins`](crate::facade::ActonAIBuilder::with_builtins),
    /// they are automatically available to the LLM.
    ///
    /// # Cancelling
    ///
    /// Dropping the returned future stops the turn, along with whatever
    /// request or tool call it was in the middle of. The message stays in the
    /// history without an answer. A send dropped while it was still waiting
    /// for an earlier one is never sent, and leaves no trace.
    ///
    /// # Errors
    ///
    /// Returns an error if the request fails, or if a tool panics.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let response = conv.send("What is the capital of France?").await?;
    /// println!("{}", response.text);  // "Paris"
    ///
    /// // Conversation remembers context
    /// let response = conv.send("What about Germany?").await?;
    /// println!("{}", response.text);  // "Berlin"
    /// ```
    ///
    /// To send an image with the message, pass a [`Content`]:
    ///
    /// ```rust,ignore
    /// let photo = Image::from_file("receipt.jpg")?;
    /// let response = conv
    ///     .send(Content::from("What is the total on this receipt?").image(photo))
    ///     .await?;
    /// ```
    ///
    /// The image stays in the history, so later messages can refer to it.
    pub async fn send(
        &self,
        content: impl Into<Content>,
    ) -> Result<CollectedResponse, ActonAIError> {
        self.deliver(content.into(), TurnOptions::default()).await
    }

    /// Sends a message with streaming tokens delivered to a user-provided actor.
    ///
    /// The `token_handle` actor must have a handler registered for [`StreamToken`]
    /// messages. Tokens are delivered in order as they arrive from the LLM.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // Create a token-handling actor
    /// let mut printer = runtime.runtime().clone().new_actor::<MyPrinter>();
    /// printer.mutate_on::<StreamToken>(|_actor, ctx| {
    ///     print!("{}", ctx.message().text);
    ///     Reply::ready()
    /// });
    /// let printer_handle = printer.start().await;
    ///
    /// let response = conv.send_streaming("Tell me a story", &printer_handle).await?;
    /// ```
    pub async fn send_streaming(
        &self,
        content: impl Into<Content>,
        token_handle: &ActorHandle,
    ) -> Result<CollectedResponse, ActonAIError> {
        self.deliver(content.into(), TurnOptions::new().stream_to(token_handle))
            .await
    }

    /// Sends a message with everything about its turn chosen by the caller:
    /// where its tokens go, what keeps a record of it, and the id it takes.
    ///
    /// [`send`](Self::send) and [`send_streaming`](Self::send_streaming) are
    /// this with the options they imply. Reach for it to record one turn of
    /// a conversation, or to know a turn's id before it starts:
    ///
    /// ```rust,ignore
    /// let recorder = runtime.record_run().await;
    /// let turn = TurnId::new();
    /// let answer = conv
    ///     .send_with(
    ///         "Fix the failing test.",
    ///         TurnOptions::new().record(&recorder).turn_id(turn.clone()),
    ///     )
    ///     .await;
    /// // The record is there whether the turn worked or not.
    /// let record = recorder.finish().await?;
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if the request fails, or if a tool panics.
    pub async fn send_with(
        &self,
        content: impl Into<Content>,
        options: TurnOptions,
    ) -> Result<CollectedResponse, ActonAIError> {
        self.deliver(content.into(), options).await
    }

    /// Sends a message and returns its turn's id at once, leaving the turn
    /// to report to the actor named with [`TurnOptions::report_to`].
    ///
    /// For an actor, which cannot wait for an answer inside a handler. That
    /// actor is sent a [`StreamToken`] for each token, then one
    /// [`TurnEnded`] with the answer or the error. To stop the turn,
    /// broadcast [`CancelTurn`](crate::messages::CancelTurn) with the id or
    /// call [`ActonAI::cancel_turn`].
    ///
    /// ```rust,ignore
    /// // In a handler of the `session` actor:
    /// let turn_id = conv
    ///     .start("Why does the build fail?", TurnOptions::new().report_to(&session))
    ///     .await?;
    /// // In a later one, when the user presses Esc:
    /// runtime.cancel_turn(&turn_id).await;
    /// ```
    ///
    /// What can be relied on:
    ///
    /// - **History.** The answer is in [`history`](Self::history) before
    ///   `TurnEnded` is sent, so a message sent on hearing it carries the
    ///   answer. A turn that failed or was cancelled leaves the user's
    ///   message without an answer, as a `send` whose caller stopped
    ///   waiting does, and the next message is sent as if it had not been
    ///   asked.
    /// - **One turn at a time.** A message started while another turn of
    ///   this conversation runs waits in line behind it, as with
    ///   [`send`](Self::send). It can be cancelled while it waits, and then
    ///   never touches the history.
    /// - **No lost cancel.** A cancel sent any time after this returns
    ///   reaches the turn, whether it is waiting, starting or running.
    /// - **Order.** `TurnEnded` follows the turn's last `StreamToken`, and
    ///   no token of that turn follows it, also after a cancel.
    /// - **Cost.** A cancelled turn settles what it spent and is recorded
    ///   as interrupted, as when a caller stops waiting.
    ///
    /// # Errors
    ///
    /// Returns an error if the options name no actor to report to, or an
    /// image cannot be sent. Nothing has joined the history then, and no
    /// `TurnEnded` follows.
    pub async fn start(
        &self,
        content: impl Into<Content>,
        options: TurnOptions,
    ) -> Result<TurnId, ActonAIError> {
        let Some(receiver) = options.report_to.clone() else {
            return Err(ActonAIError::configuration(
                "report_to",
                "a started turn needs an actor to report to: set TurnOptions::report_to",
            ));
        };
        let content = sendable(content.into())?;
        let turn_id = options.turn_id.clone().unwrap_or_default();
        self.handle
            .send(Operation::Send(SendTurn {
                content,
                token_target: options.token_target,
                recorder: options.recorder,
                files: options.files,
                turn_id: Some(turn_id.clone()),
                again: options.again,
                context_sources: options.context_sources,
                add_from: options.add_from,
                leave_out_refused_images: options.leave_out_refused_images,
                tell_when_taken: options.tell_when_taken,
                asker: Asker::Actor(receiver),
            }))
            .await;
        Ok(turn_id)
    }

    async fn deliver(
        &self,
        content: Content,
        options: TurnOptions,
    ) -> Result<CollectedResponse, ActonAIError> {
        let content = sendable(content)?;

        let (caller, mut answer) = mpsc::channel(1);
        self.handle
            .send(Operation::Send(SendTurn {
                content,
                token_target: options.token_target,
                recorder: options.recorder,
                files: options.files,
                turn_id: options.turn_id,
                again: options.again,
                context_sources: options.context_sources,
                add_from: options.add_from,
                leave_out_refused_images: options.leave_out_refused_images,
                tell_when_taken: options.tell_when_taken,
                asker: Asker::Waiting(caller),
            }))
            .await;

        // The actor lets go of the line without a word only when it stops.
        answer
            .recv()
            .await
            .unwrap_or_else(|| Err(ActonAIError::runtime_shutdown()))
    }

    /// Adds a user message to the history without sending it.
    ///
    /// For something the model should know and is not asked about, such as
    /// what the user did outside the conversation. No request is made. The
    /// model reads the note with the next message that is sent, ahead of
    /// it in the same user turn.
    ///
    /// The history holds the note between two marked lines, as
    /// [`memory::note`](crate::memory::note) describes. They are how
    /// trimming and compaction know it from something the user asked for:
    /// a note is never kept as a request. Nothing shortens a user message
    /// later, so a note is cut when it is added, to what
    /// [`cap_for`](crate::memory::note::cap_for) gives this conversation's
    /// window. A note is text; it cannot carry an image.
    ///
    /// Awaiting this call enqueues the note. Like [`clear`](Self::clear), it
    /// is applied after a send already in flight and before anything sent
    /// afterwards; use [`sync`](Self::sync) to observe it in
    /// [`history`](Self::history).
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// conv.note("I ran `cargo test` myself: 3 tests failed.").await;
    /// let response = conv.send("Why would they fail?").await?;
    /// ```
    pub async fn note(&self, text: impl Into<String>) {
        self.note_saying(NOTE_SAYS, text.into()).await;
    }

    /// Tells the model how the user wants the next message handled.
    pub(crate) async fn note_for_the_next(&self, text: &str) {
        self.note_saying(FOR_THE_NEXT, text.to_string()).await;
    }

    async fn note_saying(&self, says: &'static str, text: String) {
        self.handle.send(Operation::Note { text, says }).await;
    }

    /// Adds what an answer that broke off had written, as the answer it was.
    pub(crate) async fn wrote(&self, text: String) {
        self.handle.send(Operation::Wrote(text)).await;
    }

    /// Adds a question that nobody is to answer now, as if its turn had been
    /// stopped. Sent [`again`](TurnOptions::again), it is taken up there.
    pub(crate) async fn leave_unanswered(&self, content: Content) {
        self.handle.send(Operation::Unanswered(content)).await;
    }

    /// Returns a snapshot of the conversation history.
    ///
    /// This is useful for:
    /// - Serializing the conversation for persistence
    /// - Inspecting the conversation for debugging
    /// - Building custom UIs that display history
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// for message in conv.history() {
    ///     println!("{}: {}", message.role, message.content);
    /// }
    /// ```
    #[must_use]
    pub fn history(&self) -> Vec<Message> {
        self.history_rx.borrow().clone()
    }

    /// What the person added to the last message sent, while the model
    /// worked on it, in order: see [`TurnOptions::add_from`].
    ///
    /// Each is in [`history`](Self::history) as a user message of its own,
    /// so whoever looks there for the message that was sent has to look
    /// past these. A message sent [`again`](TurnOptions::again) keeps what
    /// was added to its earlier tries. The next message starts anew.
    #[must_use]
    pub fn added_while_it_worked(&self) -> Vec<Message> {
        actor::messages_of(&self.added_rx.borrow())
    }

    /// The names of the messages in
    /// [`added_while_it_worked`](Self::added_while_it_worked), in the same
    /// order.
    ///
    /// [`Added`] says the same while the turn runs, but a turn the person
    /// stops can be over for them before that has arrived. So before a
    /// queue of messages goes on, take these out of it.
    #[must_use]
    pub fn ids_added_while_it_worked(&self) -> Vec<crate::types::MessageId> {
        let added = self.added_rx.borrow();
        added.iter().map(|said| said.id.clone()).collect()
    }

    /// Clears the conversation history.
    ///
    /// This resets the conversation to a fresh state while keeping the system
    /// prompt. Use this to start a new topic without creating a new `Conversation`.
    ///
    /// Awaiting this call enqueues the clear. Mailboxes are FIFO per sender, so
    /// the clear is guaranteed to be applied before anything you send
    /// afterwards, and after any send already in flight. Use
    /// [`sync`](Self::sync) if you need to observe the cleared history rather
    /// than just order against it.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// conv.send("Topic A discussion...").await?;
    /// conv.clear().await;  // Start fresh
    /// conv.send("Topic B discussion...").await?;
    /// ```
    pub async fn clear(&self) {
        self.handle.send(Operation::Clear).await;
    }

    /// Returns the number of messages in the conversation history.
    #[must_use]
    pub fn len(&self) -> usize {
        self.history_len.load(Ordering::SeqCst)
    }

    /// Whether the conversation keeps each turn's tool calls and their
    /// results in its history. Decided when it was built: see
    /// [`ConversationBuilder::keep_tool_rounds`].
    #[must_use]
    pub fn keeps_tool_rounds(&self) -> bool {
        self.keeps_tool_rounds
    }

    /// Returns true if the conversation history is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.history_len.load(Ordering::SeqCst) == 0
    }

    /// Returns the system prompt, if set.
    #[must_use]
    pub fn system_prompt(&self) -> Option<String> {
        self.system_prompt_rx.borrow().clone()
    }

    /// Sets or updates the system prompt.
    ///
    /// This can be used to change the assistant's behavior mid-conversation.
    /// Awaiting this call enqueues the change, which then takes effect on every
    /// subsequently enqueued [`send`](Self::send).
    pub async fn set_system_prompt(&self, prompt: impl Into<String>) {
        self.handle
            .send(Operation::SetSystemPrompt(Some(prompt.into())))
            .await;
    }

    /// Clears the system prompt.
    ///
    /// Ordering behaves as described on
    /// [`set_system_prompt`](Self::set_system_prompt).
    pub async fn clear_system_prompt(&self) {
        self.handle.send(Operation::SetSystemPrompt(None)).await;
    }

    /// Replaces the sampling settings of the turns sent from here on.
    ///
    /// What [`ConversationBuilder::sampling`] set at the start, changed
    /// while the conversation is running: a person who asks for more
    /// reasoning halfway through a chat gets it from their next message.
    /// A turn already running finishes with the settings it started with.
    /// Ordering behaves as described on
    /// [`set_system_prompt`](Self::set_system_prompt).
    pub async fn set_sampling(&self, params: SamplingParams) {
        self.handle.send(Operation::SetSampling(params)).await;
    }

    /// Sends the turns from here on to another of the runtime's providers.
    ///
    /// A person who wants another model halfway through a conversation
    /// gets it from their next message, with the history as it stands. A
    /// turn already running finishes where it started. The window the
    /// history is cut to becomes the new provider's, unless
    /// [`ConversationBuilder::context_window`] gave this conversation one
    /// of its own. Ordering behaves as described on
    /// [`set_system_prompt`](Self::set_system_prompt).
    ///
    /// The whole history goes to the new provider with the next turn. A
    /// caller moving from a local model to a hosted one decides whether
    /// that is wanted before calling this.
    ///
    /// # Errors
    ///
    /// Returns a configuration error, and changes nothing, when the
    /// runtime has no provider of that name.
    pub async fn set_provider(&self, name: impl Into<String>) -> Result<(), ActonAIError> {
        let name = name.into();
        if !self.runtime.has_provider(&name) {
            let known: Vec<String> = self.runtime.provider_names().collect();
            return Err(ActonAIError::configuration(
                crate::remedy::NO_PROVIDER,
                format!(
                    "no provider is named '{name}'. The runtime has: {}",
                    known.join(", ")
                ),
            ));
        }
        self.handle.send(Operation::SetProvider(name)).await;
        Ok(())
    }

    /// Has the turns from here on run as `agent`, or as nobody in particular
    /// again.
    ///
    /// The model is told who it is after the conversation's own system
    /// prompt, and is offered only the tools that the agent names, whatever
    /// the conversation and the runtime have besides. The exit tool of a
    /// conversation that has one stays. Every rule about a tool still counts:
    /// an agent that names one gets no approval for it. A turn already
    /// running finishes as who it started. Ordering behaves as described on
    /// [`set_system_prompt`](Self::set_system_prompt).
    ///
    /// The agent's provider and effort are not part of this. Give them to
    /// [`set_provider`](Self::set_provider) and
    /// [`set_sampling`](Self::set_sampling). In a
    /// [chat session](crate::session),
    /// [`ConversationChoice::Agent`](crate::config::conversation::ConversationChoice::Agent)
    /// does all of it.
    pub async fn set_agent(&self, agent: Option<Arc<crate::agents::AgentFile>>) {
        self.handle.send(Operation::SetAgent(agent)).await;
    }

    /// Who the turns run as, as [`set_agent`](Self::set_agent) set it.
    #[must_use]
    pub fn agent(&self) -> Option<Arc<crate::agents::AgentFile>> {
        self.agent_rx.borrow().clone()
    }

    /// Whether a tool of this name is there for the model, by any way that a
    /// conversation gets its tools.
    pub(crate) fn knows_tool(&self, name: &str) -> bool {
        self.own_tools.iter().any(|tool| tool == name)
            || self
                .runtime
                .injected_tool_names()
                .iter()
                .any(|tool| tool == name)
    }

    /// The names of the tools that are there for the model, sorted, whether
    /// or not the agent it runs as may use them. One that the runtime's
    /// policy always refuses isn't.
    pub(crate) fn tools_there(&self) -> Vec<String> {
        let mut names = self.runtime.injected_tool_names();
        names.extend(self.own_tools.iter().cloned());
        let policy = self.runtime.tool_policy();
        names.retain(|name| policy.is_none_or(|policy| policy.permits_name(name)));
        names.sort_unstable();
        names.dedup();
        names
    }

    /// Waits until every operation issued before this call has been applied.
    ///
    /// [`clear`](Self::clear) and [`set_system_prompt`](Self::set_system_prompt)
    /// return once their message is enqueued, which orders them correctly
    /// against later calls but does not mean the actor has processed them yet.
    /// Call `sync` when you need to *observe* the result — for example before
    /// reading [`history`](Self::history) or [`system_prompt`](Self::system_prompt).
    ///
    /// # Errors
    ///
    /// Returns an error if the conversation actor is gone, or if the
    /// acknowledgement does not arrive in time. A turn in flight is awaited, so
    /// calling `sync` during a long generation can time out.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// conv.clear().await;
    /// conv.sync().await?;
    /// assert!(conv.is_empty());
    /// ```
    pub async fn sync(&self) -> Result<(), ActonAIError> {
        self.handle
            .ask(Settle)
            .await
            .map(|Settled| ())
            .map_err(|e| ActonAIError::prompt_failed(format!("conversation sync failed: {e}")))
    }

    /// What the next turn would be sent with besides its messages, with
    /// `system` in place of the conversation's own prompt when it is given.
    /// Ask only while no turn runs.
    pub(crate) async fn sent_beside(
        &self,
        system: Option<String>,
    ) -> Result<crate::prompt::SentBeside, AskError> {
        let said = self.handle.ask(SentBesideNow { system }).await;
        said.map(|said| said.0)
    }

    /// Stops the turn `turn_id` of this conversation because the person
    /// asked for it.
    ///
    /// It ends as with [`ActonAI::cancel_turn`]. The history then also says
    /// of a tool call that was cut short that the person stopped it, so that
    /// the model does not look for another reason. Use `cancel_turn` for a
    /// stop that has one, such as a time limit.
    pub async fn stop_for_the_person(&self, turn_id: &crate::types::TurnId) {
        // Heard before the turn can end.
        let turn = PersonStops {
            turn_id: turn_id.clone(),
        };
        self.handle.send(turn).await;
        self.runtime.cancel_turn(turn_id).await;
    }

    /// Returns `true` if the exit tool has been called.
    ///
    /// Use this to check if the conversation should end. The exit flag
    /// is set when the LLM calls the `exit_conversation` tool, which
    /// it does when the user indicates they want to leave.
    ///
    /// This method is only meaningful when the conversation was built
    /// with [`with_exit_tool`](ConversationBuilder::with_exit_tool).
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// loop {
    ///     let response = conv.send(&input).await?;
    ///
    ///     if conv.should_exit() {
    ///         println!("Goodbye!");
    ///         break;
    ///     }
    /// }
    /// ```
    #[must_use]
    pub fn should_exit(&self) -> bool {
        self.exit_requested.load(Ordering::SeqCst)
    }

    /// Clears the exit flag.
    ///
    /// Use this if you want to reset the conversation state and continue
    /// after the exit tool was called. For example, you might ask for
    /// confirmation before actually exiting.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// if conv.should_exit() {
    ///     println!("Are you sure you want to leave?");
    ///     let confirmation = read_input();
    ///     if confirmation != "yes" {
    ///         conv.clear_exit();
    ///         continue;
    ///     }
    /// }
    /// ```
    pub fn clear_exit(&self) {
        self.exit_requested.store(false, Ordering::SeqCst);
    }

    /// Returns a clone of the exit flag `Arc<AtomicBool>`.
    ///
    /// This is useful if you need to share the exit state with other
    /// components or check it from a different context.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let exit_flag = conv.exit_requested();
    ///
    /// // Check from another context
    /// if exit_flag.load(Ordering::SeqCst) {
    ///     // Handle exit
    /// }
    /// ```
    #[must_use]
    pub fn exit_requested(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.exit_requested)
    }

    /// Returns whether the exit tool is enabled for this conversation.
    #[must_use]
    pub fn is_exit_tool_enabled(&self) -> bool {
        self.exit_tool_enabled.load(Ordering::SeqCst)
    }

    /// Runs a complete terminal chat loop.
    ///
    /// This method provides a minimal API for building terminal chat applications.
    /// It handles:
    /// - Reading input from stdin with "You: " prompt
    /// - Sending to the LLM and streaming the response
    /// - Printing "Assistant: " prefix before responses
    /// - Streaming tokens to stdout
    /// - Checking `should_exit()` and breaking when true
    /// - Breaking on EOF (Ctrl+D)
    ///
    /// The exit tool is automatically enabled since the chat loop depends on it
    /// for graceful termination. If no system prompt is set, a sensible default
    /// is used (see [`DEFAULT_SYSTEM_PROMPT`]).
    ///
    /// # Errors
    ///
    /// Returns an error if an LLM request fails.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// ActonAI::builder()
    ///     .app_name("chat")
    ///     .ollama("qwen2.5:7b")
    ///     .with_builtins()
    ///     .launch()
    ///     .await?
    ///     .conversation()
    ///     .run_chat()
    ///     .await?;
    /// ```
    pub async fn run_chat(&self) -> Result<(), ActonAIError> {
        self.run_chat_with(ChatConfig::default()).await
    }

    /// Runs a complete terminal chat loop with custom configuration.
    ///
    /// Like [`run_chat`](Self::run_chat), but allows customization of prompts,
    /// input transformation, and token handling via [`ChatConfig`].
    ///
    /// The exit tool is automatically enabled since the chat loop depends on it
    /// for graceful termination. If no system prompt is set, a sensible default
    /// is used (see [`DEFAULT_SYSTEM_PROMPT`]).
    ///
    /// # Errors
    ///
    /// Returns an error if an LLM request fails.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// conv.run_chat_with(
    ///     ChatConfig::new()
    ///         .user_prompt(">>> ")
    ///         .assistant_prompt("AI: ")
    ///         .map_input(|s| format!("[context] {}", s))
    /// ).await?;
    /// ```
    pub async fn run_chat_with(&self, mut config: ChatConfig) -> Result<(), ActonAIError> {
        use std::io::{BufRead, Write};

        // Auto-enable exit tool since chat loop depends on it
        self.exit_tool_enabled.store(true, Ordering::SeqCst);

        // Use default system prompt if none is set
        if self.system_prompt_rx.borrow().is_none() {
            self.handle
                .send(Operation::SetSystemPrompt(Some(
                    DEFAULT_SYSTEM_PROMPT.to_string(),
                )))
                .await;
        }

        // Create a temporary token actor for stdout printing
        let mut actor_runtime = self.runtime.runtime().clone();
        let mut token_actor = actor_runtime.new_actor::<StdoutTokenPrinter>();
        token_actor.mutate_on::<StreamToken>(|_actor, ctx| {
            print!("{}", ctx.message().text);
            std::io::stdout().flush().ok();
            Reply::ready()
        });
        let token_handle = token_actor.start().await;

        let stdin = std::io::stdin();

        let result = loop {
            // Print user prompt and flush
            print!("{}", config.user_prompt);
            std::io::stdout().flush().ok();

            // Read input line
            let mut input = String::new();
            if stdin.lock().read_line(&mut input).unwrap_or(0) == 0 {
                break Ok(()); // EOF
            }

            let input = input.trim();
            if input.is_empty() {
                continue;
            }

            // Apply input mapper if present
            let content = match config.input_mapper.as_mut() {
                Some(mapper) => mapper(input),
                None => input.to_string(),
            };

            // Print assistant prompt
            print!("{}", config.assistant_prompt);
            std::io::stdout().flush().ok();

            // Stream response to stdout via the token actor
            match self.send_streaming(&content, &token_handle).await {
                Ok(_) => {
                    println!();
                }
                Err(e) => {
                    break Err(e);
                }
            }

            // Check for exit
            if self.should_exit() {
                break Ok(());
            }
        };

        // Stop the temporary token actor
        let _ = token_handle.stop().await;

        result
    }
}

impl std::fmt::Debug for Conversation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Conversation")
            .field("history_len", &self.history_len.load(Ordering::SeqCst))
            .field(
                "has_system_prompt",
                &self.system_prompt_rx.borrow().is_some(),
            )
            .field(
                "exit_tool_enabled",
                &self.exit_tool_enabled.load(Ordering::SeqCst),
            )
            .field(
                "exit_requested",
                &self.exit_requested.load(Ordering::SeqCst),
            )
            .finish_non_exhaustive()
    }
}

// =========================================================================
// ConversationBuilder
// =========================================================================

/// Builder for creating a [`Conversation`].
///
/// Created via [`ActonAI::conversation()`](ActonAI::conversation).
///
/// # Example
///
/// ```rust,ignore
/// let conv = runtime.conversation()
///     .system("You are a helpful assistant.")
///     .restore(saved_history)
///     .build()
///     .await;
/// ```
pub struct ConversationBuilder {
    runtime: ActonAI,
    sampling: SamplingParams,
    system_prompt: Option<String>,
    id: Option<ConversationId>,
    history: Vec<Message>,
    /// What of `history` was added to its last question.
    added: Vec<Message>,
    /// Whether to enable the built-in exit tool
    exit_tool_enabled: bool,
    keep_tool_rounds: Option<bool>,
    tool_history_tokens: Option<usize>,
    waits_for_room: bool,
    reads_first: bool,
    /// Override for the per-turn context window. `Some(None)` = explicit
    /// opt-out; `Some(Some(cw))` = explicit override; `None` = inherit
    /// from the runtime at [`build`](Self::build).
    context_window_override: Option<Option<crate::memory::ContextWindow>>,
    /// Per-conversation tools staged by [`with_tool`](Self::with_tool),
    /// [`with_tool_executor`](Self::with_tool_executor), and
    /// [`add_tool`](Self::add_tool). Name-checked at registration time.
    tools: Vec<SharedToolSpec>,
}

impl ConversationBuilder {
    /// Creates a new conversation builder.
    pub(crate) fn new(runtime: ActonAI) -> Self {
        Self {
            runtime,
            sampling: SamplingParams::default(),
            system_prompt: None,
            id: None,
            history: Vec::new(),
            added: Vec::new(),
            exit_tool_enabled: false,
            keep_tool_rounds: None,
            tool_history_tokens: None,
            waits_for_room: false,
            reads_first: false,
            context_window_override: None,
            tools: Vec::new(),
        }
    }

    /// Sets the system prompt for the conversation.
    ///
    /// The system prompt provides context and instructions to the LLM
    /// about how to respond. It's applied to every message in the conversation.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let conv = runtime.conversation()
    ///     .system("You are a concise assistant. Answer in one sentence.")
    ///     .build()
    ///     .await;
    /// ```
    #[must_use]
    pub fn system(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    /// Replace the sampling parameters, including any extra request fields,
    /// for every turn of this conversation. Unset fields inherit provider defaults.
    #[must_use]
    pub fn sampling(mut self, params: SamplingParams) -> Self {
        self.sampling = params;
        self
    }

    /// Set provider-specific JSON fields for every turn in this conversation.
    /// The fields stay with this actor and never become conversation history.
    #[must_use]
    pub fn extra_body(mut self, fields: ExtraBody) -> Self {
        self.sampling.extra_body = fields;
        self
    }

    /// Gives the conversation this ID, for one that goes on where it was
    /// left. Records, events and the audit trail name it by the ID, so they
    /// then speak of the same conversation as before. It is a new one
    /// otherwise.
    ///
    /// Have one conversation with an ID at a time.
    /// [`OpenedChat::conversation`](crate::session::open::OpenedChat::conversation)
    /// does this for a saved chat.
    #[must_use]
    pub fn with_id(mut self, id: ConversationId) -> Self {
        self.id = Some(id);
        self
    }

    /// Restores conversation history from a previous session.
    ///
    /// Use this to continue a conversation that was previously saved or
    /// to inject context from an external source.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // Load saved history
    /// let saved: Vec<Message> = load_from_database();
    ///
    /// let conv = runtime.conversation()
    ///     .system("Be helpful.")
    ///     .restore(saved)
    ///     .build()
    ///     .await;
    /// ```
    #[must_use]
    pub fn restore(mut self, messages: impl IntoIterator<Item = Message>) -> Self {
        self.history = messages.into_iter().collect();
        self
    }

    /// Says which messages of the restored history were added to its last
    /// question while the model worked on it, in order, when that question
    /// got no answer. The conversation starts with them as
    /// [`added_while_it_worked`](Conversation::added_while_it_worked), so
    /// the question can be sent [`again`](TurnOptions::again).
    ///
    /// A saved chat has them in
    /// [`OpenedChat::added`](crate::session::open::OpenedChat::added).
    #[must_use]
    pub fn restore_added(mut self, messages: impl IntoIterator<Item = Message>) -> Self {
        self.added = messages.into_iter().collect();
        self
    }

    /// Overrides the per-turn context window for this conversation.
    ///
    /// When unset, the conversation inherits
    /// [`ActonAI::context_window`](crate::facade::ActonAI::context_window).
    #[must_use]
    pub fn context_window(mut self, window: crate::memory::ContextWindow) -> Self {
        self.context_window_override = Some(Some(window));
        self
    }

    /// Disables per-turn history truncation for this conversation.
    ///
    /// Overrides any runtime-wide context window; the full history is shipped
    /// on every call.
    #[must_use]
    pub fn without_context_window(mut self) -> Self {
        self.context_window_override = Some(None);
        self
    }

    /// Enables the built-in exit tool for this conversation.
    ///
    /// When enabled, an `exit_conversation` tool is automatically available
    /// to the LLM. When the LLM calls this tool (typically when the user
    /// wants to end the conversation), the conversation's exit flag is set.
    ///
    /// Check the flag with [`Conversation::should_exit`].
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let conv = runtime.conversation()
    ///     .system("Be helpful. Use exit_conversation when the user says goodbye.")
    ///     .with_exit_tool()
    ///     .build()
    ///     .await;
    ///
    /// loop {
    ///     let input = read_input();
    ///     let response = conv.send(&input).await?;
    ///
    ///     if conv.should_exit() {
    ///         break;
    ///     }
    /// }
    /// ```
    #[must_use]
    pub fn with_exit_tool(mut self) -> Self {
        self.exit_tool_enabled = true;
        self
    }

    /// Whether the conversation keeps each turn's tool work in its history:
    /// the model's requests for tool calls and what each call returned,
    /// between the message and its answer.
    ///
    /// On unless the runtime says otherwise (see
    /// [`ActonAIBuilder::keep_tool_rounds`](crate::facade::ActonAIBuilder::keep_tool_rounds)
    /// and `keep_tool_rounds` under `[context]`). Off, a turn leaves its
    /// message and its final answer. On, a later turn can use what an earlier
    /// one read or ran, and every later request carries those results, so
    /// requests grow by what the tools returned. A turn that fails or is
    /// cancelled then leaves the tool work it had done after its message.
    /// A call that had started when the turn was stopped is kept with a
    /// result that says so, since it may have changed something.
    ///
    /// Each kept call is named with a
    /// [`ToolCallId`](crate::types::ToolCallId) in place of the provider's
    /// id, so the history can be sent to another provider as it stands.
    #[must_use]
    pub fn keep_tool_rounds(mut self, keep: bool) -> Self {
        self.keep_tool_rounds = Some(keep);
        self
    }

    /// Lets the requests of this conversation wait when others that are still
    /// on their way could use up what is left under a spending cap.
    ///
    /// Off, such a request is refused and its turn fails, though the cap is
    /// not reached. Turn it on where several conversations are at work at
    /// once, or one with several agents. It is
    /// [`PromptBuilder::wait_for_room`](crate::prompt::PromptBuilder::wait_for_room)
    /// for every turn, and for the agents that work for it. An open chat shows
    /// a wait in its view, as
    /// [`Step::WaitingForRoom`](crate::session::view::Step::WaitingForRoom) and
    /// [`agents_waiting_for_room`](crate::session::view::RunningTurn::agents_waiting_for_room).
    #[must_use]
    pub const fn wait_for_room(mut self) -> Self {
        self.waits_for_room = true;
        self
    }

    /// Has `write_file` refuse to replace a file that this conversation has
    /// not read, or that changed since.
    ///
    /// It is
    /// [`PromptBuilder::read_before_replacing`](crate::prompt::PromptBuilder::read_before_replacing),
    /// and what one turn read, the next ones know. Nothing is known yet of a
    /// conversation that is opened again, and after
    /// [`clear`](Conversation::clear).
    #[must_use]
    pub const fn read_before_replacing(mut self) -> Self {
        self.reads_first = true;
        self
    }

    /// The most tokens that the results of tool calls may take in this
    /// conversation's history.
    ///
    /// Unset, the runtime's
    /// [`tool_history_tokens`](crate::facade::ActonAI::tool_history_tokens), or
    /// else a quarter of the context window; a conversation with no
    /// context window and no number has no cap. When a turn ends with the
    /// results over the cap, the oldest are replaced by a line saying that
    /// the output was dropped, until half of the cap is left. The calls
    /// stay, so the model still sees what it did and can run one again.
    /// Trimming down to half means the history then stays as it is for a
    /// while, which is what a provider's prompt cache needs.
    #[must_use]
    pub fn tool_history_tokens(mut self, tokens: usize) -> Self {
        self.tool_history_tokens = Some(tokens);
        self
    }

    /// Explicitly disables the exit tool for this conversation.
    ///
    /// By default, [`run_chat`](Conversation::run_chat) auto-enables the exit tool.
    /// Use this method if you want to build a conversation that will be used
    /// with `run_chat` but you want to handle exit logic differently.
    ///
    /// Note: If you later call [`run_chat`](Conversation::run_chat) or
    /// [`run_chat_with`](Conversation::run_chat_with), the exit tool will
    /// still be auto-enabled since the chat loop depends on it.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let conv = runtime.conversation()
    ///     .system("You are helpful.")
    ///     .without_exit_tool()
    ///     .build()
    ///     .await;
    ///
    /// // Manual control over conversation
    /// loop {
    ///     let response = conv.send(&input).await?;
    ///     if custom_exit_condition(&response) {
    ///         break;
    ///     }
    /// }
    /// ```
    #[must_use]
    pub fn without_exit_tool(mut self) -> Self {
        self.exit_tool_enabled = false;
        self
    }

    /// Registers a tool on this conversation, available on every turn
    /// [`Conversation::send`] runs.
    ///
    /// This exists because [`Conversation`] rebuilds its prompt internally on
    /// each turn, so a tool registered on a single
    /// [`PromptBuilder`](crate::prompt::PromptBuilder) can never reach it —
    /// embedders driving multi-turn sessions (an agent daemon, a chat
    /// frontend) need this to offer session-scoped tools at all. The tool
    /// runs through the same policy gate and audit trail as the built-ins.
    ///
    /// # Errors
    ///
    /// Returns a configuration error immediately — not at
    /// [`build`](Self::build), and never as a silent shadow at send time —
    /// when `definition.name` is already taken: by an auto-enabled built-in,
    /// a skill tool, an MCP tool, a runtime-wide custom tool, the reserved
    /// `exit_conversation` tool, or a tool already registered on this
    /// builder. The runtime is fully resolved by the time a
    /// `ConversationBuilder` exists, so the check needs no deferral.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let conv = runtime.conversation()
    ///     .system("You can look up orders.")
    ///     .with_tool(lookup_order_definition(), |args| async move {
    ///         lookup_order(args).await
    ///     })?
    ///     .build()
    ///     .await;
    ///
    /// let response = conv.send("where is order 42?").await?;
    /// ```
    pub fn with_tool<F, Fut>(
        mut self,
        definition: ToolDefinition,
        executor: F,
    ) -> Result<Self, ActonAIError>
    where
        F: Fn(serde_json::Value) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = Result<serde_json::Value, crate::tools::ToolError>>
            + Send
            + 'static,
    {
        self.ensure_tool_name_free(&definition.name)?;
        self.tools
            .push(SharedToolSpec::from_closure(definition, executor));
        Ok(self)
    }

    /// Offers an agent to the model as a tool on every turn of this
    /// conversation.
    ///
    /// The model calls it with a task, the agent runs the task as a turn of
    /// its own, and its final answer is the tool's result. See
    /// [`Delegate`](crate::agent::Delegate).
    ///
    /// # Errors
    ///
    /// The same name-collision rules as [`with_tool`](Self::with_tool).
    pub fn with_delegate(mut self, delegate: crate::agent::Delegate) -> Result<Self, ActonAIError> {
        self.ensure_tool_name_free(delegate.name())?;
        self.tools.push(SharedToolSpec::from_delegate(delegate));
        Ok(self)
    }

    /// Registers a tool backed by a
    /// [`ToolExecutorTrait`](crate::tools::ToolExecutorTrait) executor on
    /// this conversation.
    ///
    /// This is [`with_tool`](Self::with_tool) for callers whose tool is an
    /// executor *object* rather than a closure. The executor's
    /// [`validate_args`](crate::tools::ToolExecutorTrait::validate_args) runs
    /// before every execution.
    ///
    /// # Errors
    ///
    /// The same name-collision rules as [`with_tool`](Self::with_tool).
    pub fn with_tool_executor<E>(
        mut self,
        definition: ToolDefinition,
        executor: E,
    ) -> Result<Self, ActonAIError>
    where
        E: crate::tools::ToolExecutorTrait + 'static,
    {
        self.ensure_tool_name_free(&definition.name)?;
        self.tools.push(SharedToolSpec::from_executor(
            definition,
            Arc::new(Box::new(executor) as crate::tools::BoxedToolExecutor),
        ));
        Ok(self)
    }

    /// Registers a value implementing the [`Tool`](crate::tools::Tool) trait
    /// — typically generated by the `#[tool]` attribute macro — on this
    /// conversation.
    ///
    /// The per-conversation counterpart of
    /// [`PromptBuilder::add_tool`](crate::prompt::PromptBuilder::add_tool).
    ///
    /// # Errors
    ///
    /// The same name-collision rules as [`with_tool`](Self::with_tool).
    pub fn add_tool<T>(mut self, tool: T) -> Result<Self, ActonAIError>
    where
        T: crate::tools::Tool,
    {
        self.ensure_tool_name_free(tool.name())?;
        self.tools.push(SharedToolSpec::from_tool_impl(tool));
        Ok(self)
    }

    /// Refuses a tool name that a turn of this conversation would already
    /// carry.
    ///
    /// `exit_conversation` is reserved unconditionally — not only when
    /// [`with_exit_tool`](Self::with_exit_tool) was already called — because
    /// [`Conversation::run_chat`] enables the exit tool after building, and a
    /// clash discovered there would be exactly the silent shadow this check
    /// exists to prevent.
    fn ensure_tool_name_free(&self, name: &str) -> Result<(), ActonAIError> {
        let collides_with = if name == EXIT_CONVERSATION_TOOL {
            Some("the reserved exit_conversation tool")
        } else if self.tools.iter().any(|tool| tool.name() == name) {
            Some("a tool already registered on this conversation")
        } else if self
            .runtime
            .injected_tool_names()
            .iter()
            .any(|taken| taken == name)
        {
            Some("a tool the runtime injects on every turn")
        } else {
            None
        };

        match collides_with {
            Some(owner) => Err(ActonAIError::configuration(
                "conversation.tools",
                format!(
                    "conversation tool '{name}' collides with {owner}; \
                     rename it or drop the conflicting registration"
                ),
            )),
            None => Ok(()),
        }
    }

    /// Builds the conversation by spawning a `ConversationActor`.
    ///
    /// After calling this, you can use [`Conversation::send`] to interact
    /// with the LLM. The returned `Conversation` is `Clone + Send + 'static`.
    pub async fn build(self) -> Conversation {
        let initial_history = self.history;

        // Resolve the context window: explicit builder override wins, else
        // inherit whatever the runtime was launched with.
        let window_is_own = self.context_window_override.is_some();
        let context_window = match self.context_window_override {
            Some(override_value) => override_value,
            None => self.runtime.context_window(),
        };

        // Create watch channels with initial values
        let (history_tx, history_rx) = watch::channel(initial_history.clone());
        let added = self.added.into_iter();
        let added =
            added.map(|said| AddedMessage::new(crate::types::MessageId::new(), said.content));
        let (added_tx, added_rx) = watch::channel(added.collect());
        let (system_prompt_tx, system_prompt_rx) = watch::channel(self.system_prompt);
        let (agent_tx, agent_rx) = watch::channel(None);

        let history_len = Arc::new(AtomicUsize::new(initial_history.len()));
        let exit_requested = Arc::new(AtomicBool::new(false));
        let exit_tool_enabled = Arc::new(AtomicBool::new(self.exit_tool_enabled));

        // Minted here rather than by the audit trail, so every turn this
        // conversation runs carries the same identity even across a restart
        // of the trail itself.
        let conversation_id = self.id.unwrap_or_default();

        let keeps_tool_rounds = self
            .keep_tool_rounds
            .unwrap_or_else(|| self.runtime.keeps_tool_rounds());
        let agent_tools = self.tools.iter().filter_map(SharedToolSpec::agent_tool);
        let agent_tools = agent_tools.map(str::to_string).collect();
        let own_tools = self.tools.iter().map(|tool| tool.name().to_string());
        let own_tools = own_tools.collect();
        let known = match self.reads_first {
            true => Some(KnownFiles::start(self.runtime.runtime()).await),
            false => None,
        };
        let handle = actor::start(Dialogue {
            known,
            runtime: self.runtime.clone(),
            sampling: self.sampling,
            conversation_id: conversation_id.clone(),
            context_window,
            window_is_own,
            provider: None,
            agent: agent_tx,
            refused_images: crate::prompt::RefusedImages::default(),
            tools: self.tools,
            history: history_tx,
            history_len: history_len.clone(),
            system_prompt: system_prompt_tx,
            exit_requested: exit_requested.clone(),
            exit_tool_enabled: exit_tool_enabled.clone(),
            keep_tool_rounds: keeps_tool_rounds,
            waits_for_room: self.waits_for_room,
            tool_history_tokens: self
                .tool_history_tokens
                .or_else(|| self.runtime.tool_history_tokens()),
            added: added_tx,
            waiting: VecDeque::new(),
            running: None,
            reports: Vec::new(),
            taken: None,
        })
        .await;

        Conversation {
            handle,
            conversation_id,
            runtime: self.runtime,
            exit_requested,
            exit_tool_enabled,
            history_rx,
            added_rx,
            history_len,
            system_prompt_rx,
            agent_rx,
            keeps_tool_rounds,
            agent_tools,
            own_tools,
        }
    }

    /// Builds the conversation and immediately runs the chat loop.
    ///
    /// This is a convenience method that combines [`build()`](Self::build)
    /// and [`Conversation::run_chat()`](Conversation::run_chat) into a single call.
    ///
    /// The exit tool is automatically enabled and a default system prompt
    /// is used if none was set.
    ///
    /// # Errors
    ///
    /// Returns an error if an LLM request fails.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // Minimal chat - all defaults
    /// ActonAI::builder()
    ///     .app_name("chat")
    ///     .ollama("qwen2.5:7b")
    ///     .with_builtins()
    ///     .launch()
    ///     .await?
    ///     .conversation()
    ///     .run_chat()
    ///     .await?;
    ///
    /// // Or with custom system prompt
    /// runtime.conversation()
    ///     .system("You are a coding assistant.")
    ///     .run_chat()
    ///     .await?;
    /// ```
    pub async fn run_chat(self) -> Result<(), ActonAIError> {
        self.build().await.run_chat().await
    }

    /// Builds the conversation and immediately runs the chat loop with custom config.
    ///
    /// This is a convenience method that combines [`build()`](Self::build)
    /// and [`Conversation::run_chat_with()`](Conversation::run_chat_with) into a single call.
    ///
    /// # Errors
    ///
    /// Returns an error if an LLM request fails.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// runtime.conversation()
    ///     .system("You are helpful.")
    ///     .run_chat_with(
    ///         ChatConfig::new()
    ///             .user_prompt(">>> ")
    ///             .assistant_prompt("AI: ")
    ///     )
    ///     .await?;
    /// ```
    pub async fn run_chat_with(self, config: ChatConfig) -> Result<(), ActonAIError> {
        self.build().await.run_chat_with(config).await
    }
}

impl std::fmt::Debug for ConversationBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConversationBuilder")
            .field("has_system_prompt", &self.system_prompt.is_some())
            .field("history_len", &self.history.len())
            .field("exit_tool_enabled", &self.exit_tool_enabled)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::actor::{fit_history_for_request, outgrew_window};
    use super::*;

    #[test]
    fn a_message_followed_only_by_its_tool_work_still_awaits_its_answer() {
        use crate::messages::ToolCall;

        let asked = Message::user("Read a.txt");
        let call = ToolCall {
            id: "call_01h455vb4pex5vsknk084sn02q".to_string(),
            name: "read_file".to_string(),
            arguments: serde_json::json!({}),
        };
        let round = [
            Message::assistant_with_tools("Reading.", vec![call.clone()]),
            Message::tool(&call.id, "contents"),
        ];

        // As a turn that failed leaves it, with and without kept rounds.
        let mut history = vec![Message::user("Earlier"), asked.clone()];
        assert!(was_sent_last(&history, &asked, &[]));
        history.extend(round.clone());
        assert!(was_sent_last(&history, &asked, &[]));

        // An answer ends the wait, and so does a different message.
        history.push(Message::assistant("It says hello."));
        assert!(!was_sent_last(&history, &asked, &[]));
        let other = [Message::user("Something else")];
        assert!(!was_sent_last(&other, &asked, &[]));
        assert!(!was_sent_last(&round, &asked, &[]));
        assert!(!was_sent_last(&[], &asked, &[]));
    }

    #[test]
    fn exit_tool_definition_has_required_fields() {
        let def = exit_tool_definition();
        assert_eq!(def.name, "exit_conversation");
        assert!(def.description.contains("goodbye"));

        // Check schema has farewell property
        let props = def.input_schema.get("properties").unwrap();
        assert!(props.get("farewell").is_some());

        // Check farewell is required
        let required = def.input_schema.get("required").unwrap();
        let required_arr = required.as_array().unwrap();
        assert!(required_arr.iter().any(|v| v.as_str() == Some("farewell")));
    }

    #[test]
    fn exit_flag_atomic_operations() {
        let flag = Arc::new(AtomicBool::new(false));
        assert!(!flag.load(Ordering::SeqCst));

        flag.store(true, Ordering::SeqCst);
        assert!(flag.load(Ordering::SeqCst));

        flag.store(false, Ordering::SeqCst);
        assert!(!flag.load(Ordering::SeqCst));
    }

    #[test]
    fn chat_config_default_values() {
        let config = ChatConfig::new();
        assert_eq!(config.user_prompt, "You: ");
        assert_eq!(config.assistant_prompt, "Assistant: ");
        assert!(config.input_mapper.is_none());
    }

    #[test]
    fn chat_config_custom_user_prompt() {
        let config = ChatConfig::new().user_prompt(">>> ");
        assert_eq!(config.user_prompt, ">>> ");
    }

    #[test]
    fn chat_config_custom_assistant_prompt() {
        let config = ChatConfig::new().assistant_prompt("AI: ");
        assert_eq!(config.assistant_prompt, "AI: ");
    }

    #[test]
    fn chat_config_with_input_mapper() {
        let mut config = ChatConfig::new().map_input(|s| format!("[test] {}", s));

        let mapper = config.input_mapper.as_mut().unwrap();
        assert_eq!(mapper("hello"), "[test] hello");
    }

    #[test]
    fn chat_config_debug_impl() {
        let config = ChatConfig::new()
            .user_prompt("test> ")
            .map_input(|s| s.to_string());

        let debug = format!("{:?}", config);
        assert!(debug.contains("test> "));
        assert!(debug.contains("has_input_mapper"));
    }

    #[test]
    fn chat_config_chaining() {
        let config = ChatConfig::new()
            .user_prompt("U> ")
            .assistant_prompt("A> ")
            .map_input(|s| s.to_uppercase());

        assert_eq!(config.user_prompt, "U> ");
        assert_eq!(config.assistant_prompt, "A> ");
        assert!(config.input_mapper.is_some());
    }

    #[test]
    fn default_system_prompt_is_sensible() {
        assert!(DEFAULT_SYSTEM_PROMPT.contains("helpful"));
        assert!(DEFAULT_SYSTEM_PROMPT.contains("exit_conversation"));
    }

    #[test]
    fn fit_history_none_passes_through_unchanged() {
        let history = vec![
            Message::user("one"),
            Message::assistant("two"),
            Message::user("three"),
        ];
        let out = fit_history_for_request(&None, history.clone());
        assert_eq!(out.len(), history.len());
    }

    #[test]
    fn fit_history_truncates_when_over_budget() {
        use crate::memory::{ContextWindow, ContextWindowConfig, TruncationStrategy};

        let cfg = ContextWindowConfig {
            max_tokens: 50,
            truncation_strategy: TruncationStrategy::KeepRecent,
            reserved_for_response: 10,
            tokens_per_char: 0.25,
        };
        let cw = Some(ContextWindow::new(cfg));

        // Three fat messages, total ~150+ tokens; budget 40.
        let history = vec![
            Message::user("a".repeat(120)),
            Message::assistant("b".repeat(120)),
            Message::user("new"),
        ];

        let out = fit_history_for_request(&cw, history);
        assert!(out.len() < 3, "expected truncation");
        assert_eq!(
            out.last().unwrap().content,
            "new",
            "newest message must survive",
        );
    }

    /// A cancelled turn leaves a question with no answer. Fitting leaves it
    /// out of the request, and that is not the window overflowing.
    #[test]
    fn a_repaired_history_under_budget_did_not_outgrow_the_window() {
        use crate::memory::ContextWindow;

        let cw = ContextWindow::default();
        let history = vec![
            Message::user("first question, cancelled before the answer"),
            Message::user("second question"),
        ];
        let tokens = cw.estimate_total_tokens(&history);

        let out = fit_history_for_request(&Some(cw.clone()), history);

        assert_eq!(out.len(), 1, "the unanswered question is left out");
        assert!(!outgrew_window(&cw, tokens));
        assert!(outgrew_window(&cw, cw.available_tokens() + 1));
    }
}
