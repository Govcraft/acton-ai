//! Fluent prompt builder for LLM requests.
//!
//! This module provides the `PromptBuilder` for constructing and sending
//! prompts to the LLM with a fluent, ergonomic API.
//!
//! # Simple Example
//!
//! ```rust,ignore
//! use acton_ai::prelude::*;
//!
//! let response = runtime
//!     .prompt("Explain Rust ownership.")
//!     .system("You are a Rust expert. Be concise.")
//!     .on_token(|token| print!("{token}"))
//!     .collect()
//!     .await?;
//! ```
//!
//! # Tool Example
//!
//! ```rust,ignore
//! use acton_ai::prelude::*;
//!
//! let response = runtime
//!     .prompt("What is 42 * 17?")
//!     .system("Use the calculator for math.")
//!     .tool(
//!         "calculator",
//!         "Computes math expressions",
//!         json!({"type": "object", "properties": {"expr": {"type": "string"}}}),
//!         |args| async move {
//!             let expr = args["expr"].as_str().unwrap();
//!             Ok(json!({"result": compute(expr)}))
//!         },
//!     )
//!     .on_token(|t| print!("{t}"))
//!     .collect()
//!     .await?;
//! ```

use crate::accounting::allowances::{CheckUnder, ReserveUnder};
use crate::accounting::{Books, BudgetDecision, CheckBudget, ReleaseBudget, ReserveBudget};
use crate::audit::{RecordTurn, RecordTurnDurably, TurnAuditOutcome, TurnRecord};
use crate::checkpoint::{
    plan_from_record, CheckpointRecord, CheckpointSink, ResumePlan, TurnFingerprint, TurnInputs,
};
use crate::conversation::TurnEnded;
use crate::error::{ActonAIError, Advice};
use crate::extract::{ensure_name_is_available, AnswerSpec, StructuredSpec};
use crate::facade::ActonAI;
use crate::known_files::{KnownFiles, ReadsFirst};
use crate::llm::{ExtraBody, SamplingParams};
use crate::messages::{
    Content, ContentPart, Image, ImageSource, LLMRequest, Message, MessageRole, StopReason,
    ToolCall, ToolDefinition, Usage,
};
use crate::stream::{CollectedResponse, StreamContext};
use crate::tell;
use crate::tools::{MayChange, PersonSaid, ToolError};
use crate::types::{AgentId, CorrelationId, TurnId};
use acton_reactive::prelude::*;
use caller::Listener;
use futures::future::BoxFuture;
use futures::FutureExt;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use std::borrow::Cow;
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::time::Duration;
use sync_wrapper::SyncWrapper;
use tracing::Instrument;

mod background;
mod caller;
mod collector;
mod driver;
mod images;
pub(crate) mod kept;
mod machine;
mod origin;
pub mod portable;
mod progress;
mod room;
pub(crate) mod today;
mod tool_call;
mod turn;
pub(crate) use background::BackgroundTurn;
use caller::{Answer, Line};
use collector::run_stream_round;
pub(crate) use collector::silence::{Unanswered, Watched};
pub(crate) use collector::{note_what_is_written, start_stream_collector};
use driver::TurnDriver;
pub(crate) use images::RefusedImages;
pub use images::{ImagesLeftOut, RequestRefused};
pub(crate) use kept::{
    rounds as kept_rounds, KeptRounds, KeptWork, STOPPED_CALL_RESULT, UNDECIDED_CALL_RESULT,
};
use machine::{CompactionPass, ToolRound, TurnConfig, TurnMachine, TurnSeed};
pub(crate) use origin::{Delegation, Origin};
use room::RoomWait;
pub(crate) use tool_call::panic_message;
use tool_call::ToolOutcome;
use turn::Prepared;
pub(crate) use turn::{
    no_turns_open, nothing_left_open, quiesce, settled, start_turns, tell_when_settled, Stopped,
};

/// Where a turn's tokens collect when it was asked to keep them.
pub(crate) type Heard = tokio::sync::mpsc::UnboundedReceiver<Arrived>;

/// What arrives of a turn's answer.
pub(crate) enum Arrived {
    /// A round starts, or starts over.
    Round {
        starts_over: bool,
    },
    Token(String),
}

/// Everything a turn streamed, in order, but for what is no part of its
/// answer. Call it once the turn's future has returned or been dropped:
/// nothing more is added after that.
pub(crate) fn streamed(heard: &mut Heard) -> String {
    let (mut text, mut round_at) = (String::new(), 0);
    while let Ok(arrived) = heard.try_recv() {
        match arrived {
            Arrived::Token(token) => text.push_str(&token),
            Arrived::Round { starts_over: true } => text.truncate(round_at),
            Arrived::Round { starts_over: false } => round_at = text.len(),
        }
    }
    text
}

/// Framework fallback for the agentic tool-call loop.
///
/// Used when neither a `[defaults]` TOML block nor a builder override
/// supplies `max_tool_rounds`. Per-prompt calls to
/// [`PromptBuilder::max_tool_rounds`] still win over this value.
pub const DEFAULT_MAX_TOOL_ROUNDS: usize = 10;

/// How many rounds of tool calls suit a turn in a chat about somebody's files.
///
/// An agent that reads, edits and tests takes dozens, and a person is there
/// to stop it. What keeps it from running on is the check for a turn that
/// [repeats itself](DEFAULT_MAX_REPEATED_ROUNDS), and a budget. The
/// `acton-ai` command gives it to its chats, and a
/// [project's](crate::projects::work) tasks and coordinator have it. Give it
/// to your own with
/// [`tool_rounds_unless_set`](crate::facade::ActonAIBuilder::tool_rounds_unless_set).
pub const CHAT_MAX_TOOL_ROUNDS: usize = 200;

/// Framework fallback for how many rounds in a row a turn may repeat itself
/// before it is stopped.
///
/// A round repeats when it makes calls the turn made a few rounds ago and
/// every result comes back the same. The model is told from the second
/// repeat in a row, in the result of the call. With this value a call made
/// seven times running, with the same result every time, ends the turn with
/// [`ActonAIErrorKind::NoProgress`](crate::error::ActonAIErrorKind::NoProgress).
///
/// Used when neither a `[defaults]` TOML block nor a builder override
/// supplies `max_repeated_rounds`. Per-prompt calls to
/// [`PromptBuilder::max_repeated_rounds`] still win over this value.
pub const DEFAULT_MAX_REPEATED_ROUNDS: usize = 6;

/// How many times a turn that ended in an empty reply is asked to answer
/// before it fails with
/// [`ActonAIErrorKind::EmptyAnswer`](crate::error::ActonAIErrorKind::EmptyAnswer).
const MAX_EMPTY_ANSWERS: u32 = 2;

/// What the model is told when it ends its turn with an empty reply.
const EMPTY_ANSWER_NUDGE: &str = "Your last reply was empty. If the task is finished, reply \
    with a short summary of what you did and what the result is. If it is not finished, \
    carry on with it.";

/// Nudge appended when an extraction round ends in prose instead of a
/// recorded answer. Sent once per extraction, immediately before the round
/// that forces the `structured_output` call.
const STRUCTURED_OUTPUT_NUDGE: &str = "Record your final answer now by calling structured_output.";

/// How many times one candidate's round is re-dispatched after a transient
/// failure before the failure stands — three requests per candidate at most.
const MAX_STREAM_RETRIES: u32 = 2;

/// Base delay before a transient-failure re-dispatch; grows linearly with
/// the attempt number. Short on purpose: the provider's own retry machinery
/// already absorbed anything with a server-stated retry-after, so what lands
/// here is a dropped connection that a fresh request usually clears.
const STREAM_RETRY_BACKOFF: std::time::Duration = std::time::Duration::from_millis(500);

/// How many provider-rejected tool calls one candidate may correct before
/// the turn stands as failed.
///
/// Deliberately roomier than [`MAX_STREAM_RETRIES`]: each corrected dispatch
/// carries new feedback, so it converges the way a tool round with an error
/// result converges — where a blind transient retry re-rolls the same dice.
const MAX_CORRECTION_ROUNDS: u32 = 5;

/// How many times one candidate is asked again after its reply was cut off in
/// the middle of a tool call. The limit stays what it is, so a model that
/// can't make its calls shorter after two hints won't after five.
const MAX_CUT_OFF_ROUNDS: u32 = 2;

/// Whether a round failed because the reply ended in the middle of a tool
/// call. Reaching the token limit does that, and the provider may say so.
fn is_cut_off_call(reason: &str) -> bool {
    // serde's words for text that ends too soon.
    crate::llm::describes_model_tool_fault(reason) && reason.contains("EOF while parsing")
}

/// A corrective note for a round the provider killed because the model
/// produced a bad tool call — a tool that does not exist, arguments that
/// violate the tool's schema, or arguments that are not valid JSON.
///
/// Hosts that validate tool calls server-side (Groq, among others) reject
/// such a round mid-stream, so the bad call never reaches the tool loop —
/// where it would normally be answered with an error result the model can
/// read and correct from. Re-dispatching the identical context just
/// reproduces the mistake; this note gives the retry the same feedback the
/// tool result would have carried, in the provider's own words.
///
/// `cut_off` is how many replies in a row were cut off before this one. It
/// changes the note, so that no request is sent twice as it was.
fn tool_call_correction(reason: &str, cut_off: u32) -> Option<String> {
    if !crate::llm::describes_model_tool_fault(reason) {
        return None;
    }

    // The provider's diagnostic, minus the transport framing this side
    // wrapped around it on the way up.
    let detail = reason.rsplit("mid-stream: ").next().unwrap_or(reason);
    let detail = detail
        .strip_prefix("failed to parse API response: ")
        .unwrap_or(detail);

    // "Send valid JSON" would only get the same long call again, cut off in
    // the same place.
    if is_cut_off_call(reason) && cut_off > 0 {
        return Some(format!(
            "Your response was cut off in the middle of a tool call again, so that \
             call did not run either: {detail}. The length limit stays the same. \
             Make one call that is much shorter, or answer in a few words \
             without a tool."
        ));
    }
    if is_cut_off_call(reason) {
        return Some(format!(
            "Your previous response was cut off in the middle of a tool call, so \
             the call did not run: {detail}. The reply probably reached its \
             length limit. Do the work in smaller steps, with a shorter call."
        ));
    }

    if detail.contains("not in request.tools") {
        // Groq's message quotes the offending name: "attempted to call tool
        // 'repo_browser.print_tree' which was not in request.tools". Absent
        // the quotes, the note still lands — the model knows what it called.
        let name = detail.split('\'').nth(1).unwrap_or("that tool");
        return Some(format!(
            "Your previous response called a tool named '{name}', which does \
             not exist. Call only the tools listed in this conversation's \
             tool definitions, exactly as they are named there."
        ));
    }

    Some(format!(
        "Your previous response produced a tool call the provider \
             rejected before it could run: {detail}. Correct the call so its \
             arguments are valid JSON that matches the tool's schema, then \
             continue."
    ))
}

/// Type alias for start callbacks.
///
/// The [`StreamContext`] names the turn and the round that is starting, so a
/// caller multiplexing several concurrent prompts can route the event without
/// inventing a correlation scheme of its own.
type StartCallback = Box<dyn FnMut(&StreamContext) + Send + 'static>;

/// Type alias for token callbacks.
type TokenCallback = Box<dyn FnMut(&str) + Send + 'static>;

/// Type alias for end callbacks.
///
/// Receives the same [`StreamContext`] the round's start callback saw,
/// alongside the reason the provider stopped.
type EndCallback = Box<dyn FnMut(&StreamContext, StopReason) + Send + 'static>;

/// Type alias for tool result callbacks.
///
/// Called after a tool executes with the result (success or error).
type ToolResultCallback = Box<dyn FnMut(Result<&serde_json::Value, &str>) + Send + 'static>;

/// Type alias for tool execution futures.
///
/// Re-exported from [`crate::tools`] so the fluent API and the [`Tool`] trait
/// speak the same future type rather than two structurally-equal aliases.
use crate::tools::ToolFuture;

/// What a chat knows of its files, as the turn hands it to a tool.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct KnownToTools(pub(crate) KnownFiles);

/// Trait for tool execution functions.
///
/// This trait allows both closures and custom executors to be used
/// as tool handlers in the fluent API.
pub trait ToolExecutorFn: Send + Sync {
    /// Executes the tool with the given arguments.
    fn call(&self, args: serde_json::Value) -> ToolFuture;

    /// The agent this tool stands for, when it is a
    /// [`Delegate`](crate::agent::Delegate).
    ///
    /// A turn sends such a call to the agent instead of running
    /// [`call`](Self::call). Every other tool leaves this as it is.
    fn delegate(&self) -> Option<&crate::agent::Delegate> {
        None
    }

    /// Whether a call with these arguments puts a question to a person
    /// and waits for their answer.
    ///
    /// Such a call is not held to the turn's time limit for tools: the
    /// limit is for an operation that hangs, and a person reading a
    /// question is not one. A question asked before a call runs, as an
    /// approval is, is outside the limit already. Every other tool leaves
    /// this as it is.
    fn waits_for_person(&self, args: &serde_json::Value) -> bool {
        let _ = args;
        false
    }

    /// Runs a call the turn has already made `sent_before` times with the
    /// same arguments.
    ///
    /// Two built-in tools answer such a repeat differently. Every other
    /// tool, and any tool an application registers itself under whatever
    /// name, runs [`call`](Self::call) with the arguments as they are.
    #[doc(hidden)]
    fn call_again(&self, args: serde_json::Value, sent_before: usize) -> ToolFuture {
        let _ = sent_before;
        self.call(args)
    }

    /// Runs a call for a chat that keeps what it knows of its files.
    ///
    /// Only the built-in file tools have to do with that. Every other tool
    /// runs as it does without.
    #[doc(hidden)]
    fn call_knowing(
        &self,
        args: serde_json::Value,
        sent_before: Option<usize>,
        known: &KnownToTools,
    ) -> ToolFuture {
        let _ = known;
        match sent_before {
            Some(before) => self.call_again(args, before),
            None => self.call(args),
        }
    }

    /// Why a call is sure to fail on its file as that is now: the chat has not
    /// read what the call replaces, or the text to replace isn't there. It is
    /// asked before a person is asked about the call.
    #[doc(hidden)]
    fn fails_on_its_file<'a>(
        &'a self,
        args: &'a serde_json::Value,
        known: &'a KnownToTools,
    ) -> BoxFuture<'a, Option<ToolError>> {
        let _ = (args, known);
        Box::pin(std::future::ready(None))
    }

    /// Why a call with these arguments, which the turn has already made
    /// `sent_before` times, is sure to be refused. It is asked before a
    /// person is asked about the call. See
    /// [`ToolExecutorTrait::cannot_work`](crate::tools::ToolExecutorTrait::cannot_work).
    fn cannot_work(
        &self,
        args: &serde_json::Value,
        sent_before: Option<usize>,
    ) -> Option<ToolError> {
        let _ = (args, sent_before);
        None
    }

    /// What a call with these arguments may change on the person's disk.
    /// See [`ToolExecutorTrait::may_change`](crate::tools::ToolExecutorTrait::may_change).
    fn may_change(&self, args: &serde_json::Value) -> MayChange {
        let _ = args;
        MayChange::Anything
    }

    /// What the person said to the question this call put to them. See
    /// [`ToolExecutorTrait::person_said`](crate::tools::ToolExecutorTrait::person_said).
    fn person_said(&self, result: &serde_json::Value) -> Option<PersonSaid> {
        let _ = result;
        None
    }

    /// The text the model reads in place of the JSON of `result`. See
    /// [`ToolExecutorTrait::in_words`](crate::tools::ToolExecutorTrait::in_words).
    fn in_words(&self, result: &serde_json::Value) -> Option<String> {
        let _ = result;
        None
    }
}

/// Adapter to wrap async closures as `ToolExecutorFn`.
struct ClosureToolExecutor<F> {
    func: F,
}

impl<F, Fut> ToolExecutorFn for ClosureToolExecutor<F>
where
    F: Fn(serde_json::Value) -> Fut + Send + Sync,
    Fut: Future<Output = Result<serde_json::Value, ToolError>> + Send + 'static,
{
    fn call(&self, args: serde_json::Value) -> ToolFuture {
        Box::pin((self.func)(args))
    }
}

/// Adapter that lets a [`Tool`](crate::tools::Tool) implementation stand in
/// wherever the prompt loop expects a `ToolExecutorFn`.
///
/// The two traits already agree on the call shape — `serde_json::Value` in,
/// [`ToolFuture`] out — so this forwards without adaptation. It exists only
/// because the loop is generic over `ToolExecutorFn`, and making `Tool` a
/// subtrait of it would leak a loop-internal trait into the public API that
/// tool authors implement.
struct TraitToolExecutor<T> {
    tool: T,
}

impl<T> ToolExecutorFn for TraitToolExecutor<T>
where
    T: crate::tools::Tool,
{
    fn call(&self, args: serde_json::Value) -> ToolFuture {
        self.tool.call(args)
    }

    fn may_change(&self, args: &serde_json::Value) -> MayChange {
        self.tool.may_change(args)
    }
}

/// Lets the public builtin execution path stand in as a `ToolExecutorFn`.
///
/// [`BuiltinExecutor`](crate::tools::builtins::BuiltinExecutor) is what
/// [`ActonAI::builtin_executor`](crate::facade::ActonAI::builtin_executor)
/// hands to embedders, and it is also what `use_builtins()` registers — one
/// construction site, one execution path, so what an embedder wraps is
/// literally what the loop runs. The sandbox-or-in-process decision lives
/// inside the executor; this impl only bridges the trait.
impl ToolExecutorFn for crate::tools::builtins::BuiltinExecutor {
    fn call(&self, args: serde_json::Value) -> ToolFuture {
        crate::tools::builtins::BuiltinExecutor::call(self, args)
    }

    fn call_again(&self, args: serde_json::Value, sent_before: usize) -> ToolFuture {
        crate::tools::builtins::BuiltinExecutor::call_again(self, args, sent_before)
    }

    fn call_knowing(
        &self,
        args: serde_json::Value,
        sent_before: Option<usize>,
        known: &KnownToTools,
    ) -> ToolFuture {
        crate::tools::builtins::BuiltinExecutor::call_knowing(self, args, sent_before, &known.0)
    }

    fn fails_on_its_file<'a>(
        &'a self,
        args: &'a serde_json::Value,
        known: &'a KnownToTools,
    ) -> BoxFuture<'a, Option<ToolError>> {
        let fails = crate::tools::builtins::BuiltinExecutor::fails_on_its_file;
        Box::pin(fails(self, args.clone(), &known.0))
    }

    fn may_change(&self, args: &serde_json::Value) -> MayChange {
        crate::tools::builtins::BuiltinExecutor::may_change(self, args)
    }

    fn cannot_work(
        &self,
        args: &serde_json::Value,
        sent_before: Option<usize>,
    ) -> Option<ToolError> {
        crate::tools::builtins::BuiltinExecutor::cannot_work(self, args, sent_before)
    }
}

/// A tool specification combining definition, executor, and optional result callback.
pub struct ToolSpec {
    /// The tool definition sent to the LLM
    pub definition: ToolDefinition,
    /// The executor for this tool
    executor: Arc<dyn ToolExecutorFn>,
    /// Optional callback invoked when the tool returns a result.
    ///
    /// Behind a `Mutex` purely so the spec — and with it [`PromptBuilder`] —
    /// is `Sync`; the loop is the only caller and uses `get_mut`, so the
    /// lock is never contended.
    on_result: Option<std::sync::Mutex<ToolResultCallback>>,
}

impl std::fmt::Debug for ToolSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolSpec")
            .field("definition", &self.definition)
            .finish_non_exhaustive()
    }
}

impl Clone for ToolSpec {
    fn clone(&self) -> Self {
        Self {
            definition: self.definition.clone(),
            executor: self.executor.clone(),
            // Callbacks cannot be cloned (FnMut is not Clone)
            on_result: None,
        }
    }
}

/// A tool staged outside any single prompt: a definition plus a shared
/// executor, with no per-prompt result callback.
///
/// A [`ToolSpec`] can carry a mutable callback that belongs to one turn.
/// Runtime-wide tools (staged with
/// [`ActonAIBuilder::with_tool`](crate::facade::ActonAIBuilder::with_tool))
/// and per-conversation tools (staged with
/// [`ConversationBuilder::with_tool`](crate::conversation::ConversationBuilder::with_tool))
/// are therefore held in this callback-free shape and converted with
/// [`to_tool_spec`](Self::to_tool_spec) at injection time — which puts them
/// in the same list the prompt loop executes, behind the same policy gate
/// and audit trail as the built-ins.
#[derive(Clone)]
pub(crate) struct SharedToolSpec {
    definition: ToolDefinition,
    executor: Arc<dyn ToolExecutorFn>,
}

impl std::fmt::Debug for SharedToolSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedToolSpec")
            .field("definition", &self.definition)
            .finish_non_exhaustive()
    }
}

impl SharedToolSpec {
    /// The tool's name, when it hands work to an agent.
    pub(crate) fn agent_tool(&self) -> Option<&str> {
        self.executor
            .delegate()
            .map(|_| self.definition.name.as_str())
    }

    /// Builds a spec from a definition and an async closure — the same
    /// wrapping [`PromptBuilder::with_tool`] performs.
    pub(crate) fn from_closure<F, Fut>(definition: ToolDefinition, executor: F) -> Self
    where
        F: Fn(serde_json::Value) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<serde_json::Value, ToolError>> + Send + 'static,
    {
        Self {
            definition,
            executor: Arc::new(ClosureToolExecutor { func: executor }),
        }
    }

    /// Builds a spec from a definition and a boxed
    /// [`ToolExecutorTrait`](crate::tools::ToolExecutorTrait) executor.
    ///
    /// Arguments are run through the executor's
    /// [`validate_args`](crate::tools::ToolExecutorTrait::validate_args)
    /// before execution — the executor declared a validator, so skipping it
    /// here would make registration through the facade quietly laxer than
    /// registration anywhere else.
    pub(crate) fn from_executor(
        definition: ToolDefinition,
        executor: Arc<crate::tools::BoxedToolExecutor>,
    ) -> Self {
        Self {
            definition,
            executor: Arc::new(ExecutorTraitAdapter { executor }),
        }
    }

    /// Builds a spec from a value implementing the [`Tool`](crate::tools::Tool)
    /// trait — the shape the `#[tool]` attribute macro generates.
    pub(crate) fn from_tool_impl<T>(tool: T) -> Self
    where
        T: crate::tools::Tool,
    {
        let definition = definition_of(&tool);
        Self {
            definition,
            executor: Arc::new(TraitToolExecutor { tool }),
        }
    }

    /// Builds the tool that offers an agent, as
    /// [`PromptBuilder::with_delegate`] does.
    pub(crate) fn from_delegate(delegate: crate::agent::Delegate) -> Self {
        Self {
            definition: delegate.definition(),
            executor: Arc::new(crate::agent::DelegateExecutor(delegate)),
        }
    }

    /// The name the model calls this tool by.
    pub(crate) fn name(&self) -> &str {
        &self.definition.name
    }

    /// Converts into the per-prompt shape the loop executes.
    ///
    /// Cheap: the definition is cloned, the executor `Arc` is shared.
    pub(crate) fn to_tool_spec(&self) -> ToolSpec {
        ToolSpec {
            definition: self.definition.clone(),
            executor: Arc::clone(&self.executor),
            on_result: None,
        }
    }
}

/// Adapter that runs an `Arc<BoxedToolExecutor>` — the executor shape
/// [`ToolExecutorTrait`](crate::tools::ToolExecutorTrait) implementors
/// produce — wherever the prompt loop expects a `ToolExecutorFn`.
///
/// The executor's own `validate_args` runs first, as it does for a built-in
/// in [`BuiltinExecutor`](crate::tools::builtins::BuiltinExecutor).
struct ExecutorTraitAdapter {
    executor: Arc<crate::tools::BoxedToolExecutor>,
}

impl ToolExecutorFn for ExecutorTraitAdapter {
    fn call(&self, args: serde_json::Value) -> ToolFuture {
        let executor = Arc::clone(&self.executor);
        Box::pin(async move {
            executor.validate_args(&args)?;
            executor.execute(args).await
        })
    }

    fn waits_for_person(&self, args: &serde_json::Value) -> bool {
        self.executor.waits_for_person(args)
    }

    fn cannot_work(
        &self,
        args: &serde_json::Value,
        _sent_before: Option<usize>,
    ) -> Option<ToolError> {
        // The validator runs first in `call` too, so its no is final.
        let refused = self.executor.validate_args(args).err();
        refused.or_else(|| self.executor.cannot_work(args))
    }

    fn may_change(&self, args: &serde_json::Value) -> MayChange {
        self.executor.may_change(args)
    }

    fn person_said(&self, result: &serde_json::Value) -> Option<PersonSaid> {
        self.executor.person_said(result)
    }

    fn in_words(&self, result: &serde_json::Value) -> Option<String> {
        self.executor.in_words(result)
    }
}

/// The caller's callbacks. Only the caller's own future runs them, so a slow
/// token target never holds up another prompt.
#[derive(Default)]
struct StreamCallbacks {
    on_start: Option<SyncWrapper<StartCallback>>,
    on_token: Option<SyncWrapper<TokenCallback>>,
    on_end: Option<SyncWrapper<EndCallback>>,
    token_target: Option<ActorHandle>,
    /// The actor the turn reports to: sent every token, and the reason to
    /// stop once it has gone.
    report_to: Option<ActorHandle>,
    /// Takes a copy of every token, for whoever will want to say what a
    /// turn had streamed when it was stopped.
    heard: Option<tokio::sync::mpsc::UnboundedSender<Arrived>>,
}

/// A fluent builder for constructing and sending LLM prompts.
///
/// Created via `ActonAI::prompt()`, this builder allows you to configure
/// the request and set up callbacks for streaming responses.
///
/// # Example
///
/// ```rust,ignore
/// runtime
///     .prompt("What is 2 + 2?")
///     .system("Be concise.")
///     .on_token(|t| print!("{t}"))
///     .collect()
///     .await?;
/// ```
///
/// # Multi-Provider Example
///
/// ```rust,ignore
/// // Use a specific provider for this prompt
/// runtime
///     .prompt("Complex reasoning task")
///     .provider("claude")  // Use the "claude" provider
///     .collect()
///     .await?;
/// ```
///
/// # Sending a turn through an actor handler
///
/// The builder and the futures returned by [`collect`](Self::collect) and
/// [`extract`](Self::extract) are `Send + Sync`. Acton Reactive 10 only
/// requires a `Send` future in `Reply::pending`. We retain the stronger
/// guarantee for embedders that store these futures in shared state.
/// An actor can await the turn directly in its handler:
///
/// ```rust,ignore
/// session.act_on::<UserTurn>(|actor, ctx| {
///     let ai = actor.model.ai.clone();
///     let reply = ctx.reply_envelope();
///     let content = ctx.message().content.clone();
///     Reply::pending(async move {
///         let response = ai.prompt(content).collect().await;
///         reply.send(TurnDone::from(response)).await;
///     })
/// });
/// ```
///
/// Each turn has exclusive access to its callbacks via `SyncWrapper`.
/// Send-only tool and approval futures are polled through `SyncFuture`.
/// The `tests/prompt_builder_sync.rs` suite checks this guarantee.
pub struct PromptBuilder {
    /// The ActonAI runtime (cheaply cloned via Arc)
    runtime: ActonAI,
    /// The user's prompt content: text, and any images attached to it
    user_content: Content,
    /// Optional system prompt
    system_prompt: Option<String>,
    /// Whether the system message ends with today's date.
    date_in_prompt: bool,
    /// Optional conversation history (replaces user_content when set)
    conversation_history: Option<Vec<Message>>,
    /// Callbacks and token target shared across this prompt's rounds.
    callbacks: StreamCallbacks,
    /// Registered tools with inline executors
    tools: Vec<ToolSpec>,
    /// Maximum tool execution rounds (default: 10)
    max_tool_rounds: usize,
    /// How long one tool call may run. Zero and `None` both mean no limit.
    tool_timeout: Option<Duration>,
    /// How many rounds in a row may repeat earlier ones. Zero is no limit.
    max_repeated_rounds: usize,
    /// Name of the provider to use (None = default provider)
    provider_name: Option<String>,
    /// Optional sampling parameters for this prompt
    sampling: Option<SamplingParams>,
    /// The answer tool or proposal list and the checks for its arguments.
    structured: Option<AnswerSpec>,
    /// The conversation this turn belongs to, when it belongs to one.
    ///
    /// Carried for the audit trail: a one-shot `prompt()` has no conversation
    /// to name, while a turn driven by [`Conversation`](crate::conversation::Conversation)
    /// does, and an auditor reading the trail needs to be able to tell which
    /// calls belonged to the same exchange.
    conversation_id: Option<crate::types::ConversationId>,
    /// What the conversation's own window did to the history, for a record.
    history_window: Option<crate::record::HistoryWindow>,
    /// Whether the conversation keeps tool work, for the record.
    keeps_tool_work: Option<bool>,
    /// Where this turn records its progress, and where a rerun looks for it.
    ///
    /// Empty unless [`PromptBuilder::checkpoint`] filled it in, and every call
    /// on an empty sink is a no-op — a prompt that did not ask for
    /// checkpointing pays nothing for the feature existing.
    checkpoint: CheckpointSink,
    /// A record handed over by [`ActonAI::resume_turn`](crate::facade::ActonAI::resume_turn),
    /// which the loop trusts in place of a fingerprint-checked lookup.
    ///
    /// The operator path holds only the record — the original inputs were
    /// never stored — so the facade, not the fingerprint, is the authority
    /// that it belongs to this turn. `None` on every other prompt.
    resume_seed: Option<Box<CheckpointRecord>>,
    /// Caller-supplied turn identity, when the caller wants to know the id
    /// before the loop runs. `None` mints a fresh one at admission.
    turn_id: Option<TurnId>,
    /// Metadata-only fingerprints of context sources that steered this turn.
    context_sources: Vec<crate::audit::ContextSource>,
    /// Where the turn writes its full record, when the caller asked for one.
    recorder: Option<crate::record::RunRecorder>,
    /// What keeps the files its tools change.
    files: Option<crate::kept_files::TurnFiles>,
    /// Whether `write_file` has to have read what it replaces.
    reads_first: ReadsFirst,
    /// Where the turn says what its tool work leaves for a history, when
    /// the caller keeps one.
    kept: Option<kept::Keeper>,
    /// Whether the turn's tool work is part of that.
    keeps_rounds: bool,
    /// Who to ask, between two rounds, what the person has said meanwhile.
    add_from: Option<crate::config::tool::Asker>,
    /// The images known to be refused, for a turn that goes on without
    /// such. `None` for one that fails instead.
    refused_images: Option<RefusedImages>,
    /// The agent running the turn and the call that delegated it, if any.
    origin: Origin,
}

/// What a turn's first request holds besides its messages.
#[derive(Clone, Debug)]
pub(crate) struct SentBeside {
    /// The provider, by its name in the runtime.
    pub(crate) provider: String,
    /// The whole system message, today's date included. `None` when there is
    /// none.
    pub(crate) system: Option<String>,
    /// The sampling settings, the provider's own among them.
    pub(crate) sampling: SamplingParams,
    /// The most tool rounds the turn may take.
    pub(crate) max_tool_rounds: usize,
}

/// What the caller wrote, for a turn that has these `tools`: where it holds
/// the default prompt or the application's own, that says of tools what is
/// true of these.
fn fitted(runtime: &ActonAI, tools: &[ToolSpec], written: &str) -> String {
    let policy = runtime.tool_policy();
    let permitted = |name: &str| policy.is_none_or(|policy| policy.permits_name(name));
    let offered = tools
        .iter()
        .map(|tool| &tool.definition)
        .filter(|tool| permitted(&tool.name));
    let names: Vec<&str> = offered.clone().map(|tool| tool.name.as_str()).collect();
    let offered = crate::conversation::DefaultPromptTools {
        propose_settings: offered
            .into_iter()
            .any(crate::config::tool::may_propose_with),
        ..crate::conversation::DefaultPromptTools::offered(names.iter().copied())
    };
    let own = runtime.tool_prompt();
    crate::conversation::fit_to_tools(written, offered, &names, own).into_owned()
}

/// The system message with `system`, and the date where it is told.
fn system_message(runtime: &ActonAI, system: Option<&str>, date_in_prompt: bool) -> Option<String> {
    if !date_in_prompt {
        return system.map(ToString::to_string);
    }
    let now = runtime.now();
    let note = today::date_note(now, today::local_offset(now));
    Some(today::with_date(system, &note))
}

impl PromptBuilder {
    /// Creates a new prompt builder with the given content.
    ///
    /// This is called internally by `ActonAI::prompt()`.
    #[must_use]
    pub(crate) fn new(runtime: ActonAI, user_content: impl Into<Content>) -> Self {
        let user_content = user_content.into();
        let max_tool_rounds = runtime.default_max_tool_rounds();
        let tool_timeout = runtime.default_tool_timeout();
        let max_repeated_rounds = runtime.default_max_repeated_rounds();
        let date_in_prompt = runtime.default_date_in_prompt();
        Self {
            runtime,
            user_content,
            system_prompt: None,
            date_in_prompt,
            conversation_history: None,
            callbacks: StreamCallbacks::default(),
            tools: Vec::new(),
            max_tool_rounds,
            tool_timeout,
            max_repeated_rounds,
            provider_name: None,
            sampling: None,
            structured: None,
            conversation_id: None,
            history_window: None,
            keeps_tool_work: None,
            checkpoint: CheckpointSink::disabled(),
            resume_seed: None,
            turn_id: None,
            context_sources: Vec::new(),
            recorder: None,
            files: None,
            reads_first: ReadsFirst::No,
            kept: None,
            keeps_rounds: false,
            add_from: None,
            refused_images: None,
            origin: Origin::default(),
        }
    }

    /// What the turn's first request would hold besides its messages, if it
    /// were sent now.
    pub(crate) fn sent_beside(&self) -> SentBeside {
        let provider = self.provider_name.as_deref();
        let provider = provider.unwrap_or_else(|| self.runtime.default_provider_name());
        let written = self.system_prompt.as_deref();
        let system = written.map(|written| fitted(&self.runtime, &self.tools, written));
        SentBeside {
            provider: provider.to_string(),
            system: system_message(&self.runtime, system.as_deref(), self.date_in_prompt),
            sampling: self
                .runtime
                .sampling_sent(provider, self.sampling.as_ref())
                .unwrap_or_default(),
            max_tool_rounds: self.max_tool_rounds,
        }
    }

    /// Returns the current `max_tool_rounds` value that will be enforced.
    #[must_use]
    pub fn current_max_tool_rounds(&self) -> usize {
        self.max_tool_rounds
    }

    /// Attaches an image to the prompt, after its text.
    ///
    /// Call it once per image; they reach the model in the order given. The
    /// provider has to accept images: the Anthropic client and the
    /// OpenAI-compatible client both send them, and a model that cannot see
    /// answers with the provider's own error.
    ///
    /// When the builder was given a history (through
    /// [`messages`](Self::messages) or
    /// [`ActonAI::continue_with`](crate::facade::ActonAI::continue_with)), the image
    /// joins the history's last user message, which is the one this turn
    /// answers.
    ///
    /// For full control over where images sit between pieces of text, build a
    /// [`Content`] and pass it to [`ActonAI::prompt`](crate::facade::ActonAI::prompt).
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use acton_ai::prelude::*;
    ///
    /// let answer = runtime
    ///     .prompt("What does this chart show?")
    ///     .image(Image::from_file("chart.png")?)
    ///     .collect()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn image(mut self, image: Image) -> Self {
        let in_history = self.conversation_history.as_mut().and_then(|history| {
            history
                .iter_mut()
                .rev()
                .find(|message| message.role == MessageRole::User)
        });
        match in_history {
            Some(message) => message.content.push_image(image),
            None => self.user_content.push_image(image),
        }
        self
    }

    /// Sets the system prompt for this request.
    ///
    /// The system prompt provides context and instructions to the LLM
    /// about how to respond.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// runtime
    ///     .prompt("What is the capital of France?")
    ///     .system("Be concise. Answer in one word if possible.")
    ///     .collect()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn system(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    /// Sets conversation history for multi-turn conversations.
    ///
    /// When set, this replaces the initial user content passed to `prompt()`.
    /// Use this for multi-turn conversations where you need to include
    /// prior exchanges between the user and assistant.
    ///
    /// The system prompt (if set via `.system()`) is automatically prepended
    /// to the conversation history.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use acton_ai::prelude::*;
    ///
    /// // Build conversation history
    /// let mut history = vec![
    ///     Message::user("What is Rust?"),
    ///     Message::assistant("Rust is a systems programming language..."),
    /// ];
    ///
    /// // Add new user message
    /// history.push(Message::user("How does ownership work?"));
    ///
    /// // Send with full history
    /// let response = runtime
    ///     .prompt("")  // Ignored when messages() is set
    ///     .system("You are a helpful Rust expert.")
    ///     .messages(history)
    ///     .on_token(|t| print!("{t}"))
    ///     .collect()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn messages(mut self, messages: impl IntoIterator<Item = Message>) -> Self {
        self.conversation_history = Some(messages.into_iter().collect());
        self
    }

    /// Sets a callback to be called when the stream starts.
    ///
    /// This is useful for displaying a "thinking" indicator or spinner. The
    /// callback receives the [`StreamContext`] naming the turn and the round
    /// that is starting, so an embedder driving several prompts at once (an
    /// ACP agent fanning turns out to client sessions, say) can route the
    /// event without keeping a side table. The callback fires once per
    /// provider round, so a turn that loops through tools fires it several
    /// times under the same [`StreamContext::turn_id`].
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// runtime
    ///     .prompt("Hello")
    ///     .on_start(|ctx| println!("Thinking... (turn {})", ctx.turn_id))
    ///     .collect()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn on_start<F>(mut self, f: F) -> Self
    where
        F: FnMut(&StreamContext) + Send + 'static,
    {
        self.callbacks.on_start = Some(SyncWrapper::new(Box::new(f)));
        self
    }

    /// Sets a callback to be called for each token.
    ///
    /// Tokens arrive in stream order. Keep the callback short. When this
    /// callback or a [`token_target`](Self::token_target) is set, the prompt
    /// queues token copies separately from the collected text. The queue
    /// has no fixed capacity, so memory grows with the number of unprocessed
    /// tokens if the consumer falls behind.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// runtime
    ///     .prompt("Tell me a story.")
    ///     .on_token(|token| print!("{token}"))
    ///     .collect()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn on_token<F>(mut self, f: F) -> Self
    where
        F: FnMut(&str) + Send + 'static,
    {
        self.callbacks.on_token = Some(SyncWrapper::new(Box::new(f)));
        self
    }

    /// Sets a callback to be called when the stream ends.
    ///
    /// The callback receives the [`StreamContext`] the round's start callback
    /// saw, plus the stop reason indicating why the LLM stopped generating.
    /// Like [`on_start`](Self::on_start) it fires once per provider round.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// runtime
    ///     .prompt("Hello")
    ///     .on_end(|_ctx, reason| println!("\n[Finished: {reason:?}]"))
    ///     .collect()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn on_end<F>(mut self, f: F) -> Self
    where
        F: FnMut(&StreamContext, StopReason) + Send + 'static,
    {
        self.callbacks.on_end = Some(SyncWrapper::new(Box::new(f)));
        self
    }

    /// Registers a tool with an inline executor closure.
    ///
    /// This is the most ergonomic way to add tools to a prompt. The closure
    /// receives the tool arguments as JSON and should return the result.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// runtime
    ///     .prompt("What is 42 * 17?")
    ///     .tool(
    ///         "calculator",
    ///         "Computes mathematical expressions",
    ///         json!({
    ///             "type": "object",
    ///             "properties": {
    ///                 "expression": {"type": "string"}
    ///             },
    ///             "required": ["expression"]
    ///         }),
    ///         |args| async move {
    ///             let expr = args["expression"].as_str().unwrap();
    ///             Ok(json!({"result": calculate(expr)}))
    ///         },
    ///     )
    ///     .collect()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn tool<F, Fut>(
        mut self,
        name: impl Into<String>,
        description: impl Into<String>,
        input_schema: serde_json::Value,
        executor: F,
    ) -> Self
    where
        F: Fn(serde_json::Value) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<serde_json::Value, ToolError>> + Send + 'static,
    {
        let definition = ToolDefinition::new(name, description, input_schema);

        let spec = ToolSpec {
            definition,
            executor: Arc::new(ClosureToolExecutor { func: executor }),
            on_result: None,
        };

        self.tools.push(spec);
        self
    }

    /// Registers a tool using a `ToolDefinition`.
    ///
    /// This is a convenience method for when you have a pre-built `ToolDefinition`.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let calculator = ToolDefinition::new(
    ///     "calculator",
    ///     "Evaluates math expressions",
    ///     json!({
    ///         "type": "object",
    ///         "properties": {
    ///             "expression": { "type": "string" }
    ///         },
    ///     }),
    /// );
    ///
    /// runtime
    ///     .prompt("What is 2 + 2?")
    ///     .with_tool(calculator, |args| async move {
    ///         let expr = args["expression"].as_str().unwrap();
    ///         Ok(json!({"result": calculate(expr)}))
    ///     })
    ///     .collect()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn with_tool<F, Fut>(mut self, definition: ToolDefinition, executor: F) -> Self
    where
        F: Fn(serde_json::Value) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<serde_json::Value, ToolError>> + Send + 'static,
    {
        let spec = ToolSpec {
            definition,
            executor: Arc::new(ClosureToolExecutor { func: executor }),
            on_result: None,
        };

        self.tools.push(spec);
        self
    }

    /// Appends pre-built tool specs to this prompt.
    ///
    /// This is how the facade injects runtime-wide custom tools (staged with
    /// [`ActonAIBuilder::with_tool`](crate::facade::ActonAIBuilder::with_tool))
    /// and how a [`Conversation`](crate::conversation::Conversation) carries
    /// its per-conversation tools into every turn. Injected specs sit in the
    /// same list as everything else, so the policy gate and the audit trail
    /// see them exactly as they see built-ins.
    #[must_use]
    pub(crate) fn with_tool_specs(mut self, specs: impl IntoIterator<Item = ToolSpec>) -> Self {
        self.tools.extend(specs);
        self
    }

    /// Limit a job's registrations, including injected skill and MCP tools.
    /// Removing each full spec keeps unlisted executors unreachable even
    /// when the provider proposes a call outside the advertised set.
    #[must_use]
    pub(crate) fn only_tools(mut self, names: &[&str]) -> Self {
        self.tools
            .retain(|tool| names.contains(&tool.definition.name.as_str()));
        self
    }

    /// Registers a value implementing the [`Tool`](crate::tools::Tool) trait.
    ///
    /// [`Tool`](crate::tools::Tool) bundles the name, description, schema, and executor that
    /// [`tool`](Self::tool) takes as four separate arguments, so a tool can be
    /// defined once and registered anywhere. The usual way to get one is the
    /// [`#[tool]`](macro@crate::tool) attribute, which generates the
    /// implementation from an `async fn`:
    ///
    /// ```rust
    /// use acton_ai::prelude::*;
    ///
    /// /// Adds two numbers.
    /// #[tool]
    /// async fn add(a: i64, b: i64) -> Result<serde_json::Value, ToolError> {
    ///     Ok(serde_json::json!({ "sum": a + b }))
    /// }
    ///
    /// # async fn run(runtime: ActonAI) -> Result<(), ActonAIError> {
    /// let response = runtime
    ///     .prompt("What is 42 + 17?")
    ///     .add_tool(Add)
    ///     .collect()
    ///     .await?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Why not `with_tool`?
    ///
    /// [`with_tool`](Self::with_tool) already means "a `ToolDefinition` plus a
    /// closure" and predates this trait. Rust cannot overload on arity, so
    /// this is a separate method rather than a second form of that one.
    #[must_use]
    pub fn add_tool<T>(mut self, tool: T) -> Self
    where
        T: crate::tools::Tool,
    {
        let definition = definition_of(&tool);

        self.tools.push(ToolSpec {
            definition,
            executor: Arc::new(TraitToolExecutor { tool }),
            on_result: None,
        });
        self
    }

    /// Offers an agent to the model as a tool.
    ///
    /// The model calls it with a task, the agent runs the task as a turn of
    /// its own, and the agent's final answer is the tool's result. See
    /// [`Delegate`](crate::agent::Delegate) for what covers the agent's work.
    ///
    /// ```rust,ignore
    /// let response = runtime
    ///     .prompt("How many people live in France, and what is 15% of that?")
    ///     .with_delegate(Delegate::new("researcher", "Finds facts on the web.", &researcher))
    ///     .collect()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn with_delegate(mut self, delegate: crate::agent::Delegate) -> Self {
        self.tools
            .push(SharedToolSpec::from_delegate(delegate).to_tool_spec());
        self
    }

    /// Says which agent runs this turn, and for which call.
    #[must_use]
    pub(crate) fn origin(mut self, origin: Origin) -> Self {
        self.origin = origin;
        self
    }

    /// Registers a tool using a `ToolDefinition` with a result callback.
    ///
    /// The callback is invoked after the tool executes, receiving either the
    /// successful result value or an error message. This is useful for logging,
    /// debugging, or updating UI state when a tool completes.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let calculator = ToolDefinition::new(
    ///     "calculator",
    ///     "Evaluates math expressions",
    ///     json!({
    ///         "type": "object",
    ///         "properties": {
    ///             "expression": { "type": "string" }
    ///         },
    ///     }),
    /// );
    ///
    /// runtime
    ///     .prompt("What is 2 + 2?")
    ///     .with_tool_callback(
    ///         calculator,
    ///         |args| async move {
    ///             let expr = args["expression"].as_str().unwrap();
    ///             Ok(json!({"result": calculate(expr)}))
    ///         },
    ///         |result| {
    ///             match result {
    ///                 Ok(value) => println!("Calculator returned: {value}"),
    ///                 Err(e) => println!("Calculator failed: {e}"),
    ///             }
    ///         },
    ///     )
    ///     .collect()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn with_tool_callback<F, Fut, C>(
        mut self,
        definition: ToolDefinition,
        executor: F,
        on_result: C,
    ) -> Self
    where
        F: Fn(serde_json::Value) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<serde_json::Value, ToolError>> + Send + 'static,
        C: FnMut(Result<&serde_json::Value, &str>) + Send + 'static,
    {
        let spec = ToolSpec {
            definition,
            executor: Arc::new(ClosureToolExecutor { func: executor }),
            on_result: Some(std::sync::Mutex::new(Box::new(on_result))),
        };

        self.tools.push(spec);
        self
    }

    /// Sets the maximum number of tool execution rounds.
    ///
    /// This prevents infinite loops if the LLM keeps requesting tools.
    /// Default is 10 rounds.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// runtime
    ///     .prompt("Complex task")
    ///     .tool(...)
    ///     .max_tool_rounds(5)
    ///     .collect()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn max_tool_rounds(mut self, max: usize) -> Self {
        self.max_tool_rounds = max;
        self
    }

    /// Sets how many rounds in a row may repeat themselves before the turn
    /// is stopped.
    ///
    /// A model that is stuck makes a call it has already made, gets the
    /// result it has already had, and makes the call again until its rounds
    /// run out. A round counts as a repeat when its calls and their
    /// arguments match a round from the last few, and every result is the
    /// same as it was then. Any round with a new call or a new result sets
    /// the count back to zero, so reading a file again after it changed,
    /// running the tests again after an edit, and checking on a build whose
    /// output moves are never repeats.
    ///
    /// From the second repeat in a row the model is told, in the result of
    /// the call, that nothing is changing and how many repeats are left. At
    /// `max` repeats the turn fails with
    /// [`ActonAIErrorKind::NoProgress`](crate::error::ActonAIErrorKind::NoProgress).
    ///
    /// Zero turns the check off, which leaves
    /// [`max_tool_rounds`](Self::max_tool_rounds) as the only bound. Turn it
    /// off, or raise it, for a tool that is meant to be called over and over
    /// with the same arguments and answers the same way each time, such as
    /// one that presses a key. The default is
    /// [`DEFAULT_MAX_REPEATED_ROUNDS`].
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// runtime
    ///     .prompt("Wait for the deploy and report its status")
    ///     .use_builtins()
    ///     .max_repeated_rounds(20)
    ///     .collect()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn max_repeated_rounds(mut self, max: usize) -> Self {
        self.max_repeated_rounds = max;
        self
    }

    /// Sets whether this prompt's system message ends with today's date.
    ///
    /// A model takes the end of its training data for the present: asked
    /// the date, it gives a year that has passed, and it doubts anything
    /// newer. With this on, one line after the system prompt names the day
    /// and says that what the model remembers may be out of date. Without a
    /// system prompt the line is the system message.
    ///
    /// The day is read from the runtime's
    /// [`TimeSource`](crate::clock::TimeSource) when the turn starts, in
    /// this machine's time zone, so a
    /// [driven](crate::clock::TimeSource::driven) time source gives the same
    /// line on every run. Only the day is named, so every turn of a day
    /// sends the same system message and a provider's prompt cache keeps
    /// hitting.
    ///
    /// Overrides the runtime's
    /// [`date_in_prompt`](crate::facade::ActonAIBuilder::date_in_prompt),
    /// which is off unless set.
    #[must_use]
    pub fn date_in_prompt(mut self, enabled: bool) -> Self {
        self.date_in_prompt = enabled;
        self
    }

    /// Lets the prompt's requests wait when others that are still on their
    /// way could use up what is left under a spending cap.
    ///
    /// What a request costs is known when it has ended. One is therefore
    /// refused at once while others on their way, together with it, could
    /// cross the cap. The error kind is
    /// [`OthersOnTheirWay`](crate::error::ActonAIErrorKind::OthersOnTheirWay),
    /// or with a [ledger](crate::accounting::Budget::ledger) the one that says
    /// it would exceed the cap, such as
    /// [`BudgetWouldBeExceeded`](crate::error::ActonAIErrorKind::BudgetWouldBeExceeded).
    /// Call this and each request waits its turn instead, first come first
    /// served, and is refused only when the cap is reached. The turns this one
    /// delegates do the same. The trials of an evaluation always do.
    ///
    /// A request that waits is announced with
    /// [`TurnLifecycle::WaitingForRoom`](crate::messages::TurnLifecycle::WaitingForRoom),
    /// so that whoever watches can be told. Dropping the turn ends the wait and
    /// gives up its place. A wait is no part of the time a tool call has that
    /// delegated the turn.
    ///
    /// For a whole conversation there is
    /// [`ConversationBuilder::wait_for_room`](crate::conversation::ConversationBuilder::wait_for_room).
    ///
    /// With a ledger a request is also refused when it does not fit under the
    /// cap on its own, at once or as soon as so much is spent. While it waits
    /// nothing is set aside for it in the file.
    #[must_use]
    pub fn wait_for_room(mut self) -> Self {
        self.origin.waits_for_room = true;
        self
    }

    /// Limits how long each tool call in this prompt may run.
    ///
    /// A tool that runs out of time is stopped, and the model is told so it
    /// can try something else. Its effects up to that point stand. Waiting for
    /// an approval hook does not count toward the limit.
    ///
    /// Overrides the runtime's
    /// [`tool_timeout`](crate::facade::ActonAIBuilder::tool_timeout).
    /// [`Duration::ZERO`] lifts it. There is no limit by default.
    #[must_use]
    pub fn tool_timeout(mut self, limit: Duration) -> Self {
        self.tool_timeout = Some(limit);
        self
    }

    /// Sets the provider to use for this prompt.
    ///
    /// When multiple providers are configured, this selects which one
    /// handles this specific prompt. If not called, the default provider
    /// is used.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // Use a specific provider for complex reasoning
    /// runtime
    ///     .prompt("Analyze this complex problem...")
    ///     .provider("claude")
    ///     .collect()
    ///     .await?;
    ///
    /// // Use a fast/cheap provider for simple tasks
    /// runtime
    ///     .prompt("Summarize this text")
    ///     .provider("fast")
    ///     .collect()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn provider(mut self, name: impl Into<String>) -> Self {
        self.provider_name = Some(name.into());
        self
    }

    /// Sets the sampling parameters for this prompt.
    ///
    /// These override any provider-level defaults.
    #[must_use]
    pub fn sampling(mut self, params: SamplingParams) -> Self {
        self.sampling = Some(params);
        self
    }

    /// Set provider-specific JSON fields for every model round of this prompt.
    /// Each key replaces the corresponding provider default. Other sampling
    /// settings on this prompt are preserved.
    #[must_use]
    pub fn extra_body(mut self, fields: ExtraBody) -> Self {
        self.sampling
            .get_or_insert_with(SamplingParams::default)
            .extra_body = fields;
        self
    }

    /// Sets the temperature for this prompt.
    ///
    /// Overrides any provider-level default temperature.
    #[must_use]
    pub fn temperature(mut self, temperature: f64) -> Self {
        self.sampling
            .get_or_insert_with(SamplingParams::default)
            .temperature = Some(temperature);
        self
    }

    /// Sets top_p (nucleus) sampling for this prompt.
    #[must_use]
    pub fn top_p(mut self, top_p: f64) -> Self {
        self.sampling
            .get_or_insert_with(SamplingParams::default)
            .top_p = Some(top_p);
        self
    }

    /// Sets top_k sampling for this prompt.
    #[must_use]
    pub fn top_k(mut self, top_k: u32) -> Self {
        self.sampling
            .get_or_insert_with(SamplingParams::default)
            .top_k = Some(top_k);
        self
    }

    /// Sets stop sequences for this prompt.
    #[must_use]
    pub fn stop_sequences(mut self, sequences: Vec<String>) -> Self {
        self.sampling
            .get_or_insert_with(SamplingParams::default)
            .stop_sequences = Some(sequences);
        self
    }

    /// Holds the answer to a JSON Schema, on a model that can.
    ///
    /// See [`SamplingParams::response_format`].
    #[must_use]
    pub fn response_format(mut self, format: crate::llm::ResponseFormat) -> Self {
        self.sampling
            .get_or_insert_with(SamplingParams::default)
            .response_format = Some(format);
        self
    }

    /// Sets how much the model reasons before it answers.
    #[must_use]
    pub fn reasoning_effort(mut self, effort: crate::llm::ReasoningEffort) -> Self {
        self.sampling
            .get_or_insert_with(SamplingParams::default)
            .reasoning_effort = Some(effort);
        self
    }

    /// Sets the frequency penalty for this prompt.
    #[must_use]
    pub fn frequency_penalty(mut self, penalty: f64) -> Self {
        self.sampling
            .get_or_insert_with(SamplingParams::default)
            .frequency_penalty = Some(penalty);
        self
    }

    /// Sets the presence penalty for this prompt.
    #[must_use]
    pub fn presence_penalty(mut self, penalty: f64) -> Self {
        self.sampling
            .get_or_insert_with(SamplingParams::default)
            .presence_penalty = Some(penalty);
        self
    }

    /// Sets the seed for deterministic generation.
    #[must_use]
    pub fn seed(mut self, seed: u64) -> Self {
        self.sampling
            .get_or_insert_with(SamplingParams::default)
            .seed = Some(seed);
        self
    }

    /// Forwards each token to the target actor in stream order.
    ///
    /// The actor must handle [`StreamToken`](crate::conversation::StreamToken).
    /// If its inbox fills, tokens wait in this prompt's queue as described
    /// in [`on_token`](Self::on_token). Other prompts can keep streaming.
    ///
    /// This is used internally by [`Conversation::send_streaming`](crate::conversation::Conversation::send_streaming).
    #[must_use]
    pub fn token_target(mut self, handle: ActorHandle) -> Self {
        self.callbacks.token_target = Some(handle);
        self
    }

    /// Names the actor this turn reports to.
    ///
    /// The actor is sent a [`StreamToken`] for each token, so give it a
    /// handler for that if it shows the answer as it grows. With
    /// [`start`](Self::start) it is also sent the [`TurnEnded`] that
    /// carries the result.
    ///
    /// The turn is for that actor. If it has stopped by the time a token is
    /// due, the turn is cancelled rather than left to run unseen. A turn
    /// that is in the middle of a tool call notices at its next token.
    ///
    /// [`StreamToken`]: crate::conversation::StreamToken
    /// [`TurnEnded`]: crate::conversation::TurnEnded
    #[must_use]
    pub fn report_to(mut self, handle: &ActorHandle) -> Self {
        self.callbacks.report_to = Some(handle.clone());
        self
    }

    /// Names the actor that has what a person says while the turn runs. The
    /// turn asks it, between two rounds, for
    /// [`AnythingToAdd`](crate::conversation::AnythingToAdd). See
    /// [`TurnOptions::add_from`](crate::conversation::TurnOptions::add_from),
    /// which does this for a turn of a conversation.
    ///
    /// A turn resumed from its checkpoint has the messages it had taken. Its
    /// [`TurnEnded`] names only those it
    /// took since.
    #[must_use]
    pub fn add_from(mut self, asker: impl Into<crate::config::tool::Asker>) -> Self {
        self.add_from = Some(asker.into());
        self
    }

    /// Goes on without the images the provider refuses. See
    /// [`TurnOptions::leave_out_refused_images`](crate::conversation::TurnOptions::leave_out_refused_images),
    /// which does this for a turn of a conversation and remembers it for the
    /// next.
    #[must_use]
    pub fn leave_out_refused_images(self) -> Self {
        self.without_images(RefusedImages::default())
    }

    /// As [`leave_out_refused_images`](Self::leave_out_refused_images), with
    /// those that are known already.
    pub(crate) fn without_images(mut self, known: RefusedImages) -> Self {
        self.refused_images = Some(known);
        self
    }

    /// Names the conversation this turn belongs to.
    ///
    /// Recorded on every audit entry the turn produces, so a reader of the
    /// trail can group the tool calls of one exchange. Set automatically by
    /// [`Conversation`](crate::conversation::Conversation); a one-shot prompt has no
    /// conversation and leaves it unset.
    #[must_use]
    pub fn conversation_id(mut self, id: crate::types::ConversationId) -> Self {
        self.conversation_id = Some(id);
        self
    }

    /// Notes for the record what the conversation's own window did to the
    /// history it hands over.
    pub(crate) fn history_window(mut self, window: crate::record::HistoryWindow) -> Self {
        self.history_window = Some(window);
        self
    }

    /// Notes for the record whether the conversation keeps a turn's tool
    /// work for the turns after it.
    pub(crate) fn keeps_tool_work(mut self, keeps: bool) -> Self {
        self.keeps_tool_work = Some(keeps);
        self
    }

    /// Makes this turn resumable, recording its progress under `id` through
    /// the given [`MemoryStore`](crate::memory::MemoryStore) handle.
    ///
    /// The turn saves a checkpoint after every round that completes, so a
    /// process that dies mid-turn leaves behind the conversation so far, the
    /// rounds already spent, and the tools already executed. Running the same
    /// prompt again with the same `id` picks up from there instead of
    /// re-dispatching and re-executing everything; running it again after the
    /// turn finished replays the stored answer without contacting a provider
    /// at all.
    ///
    /// The `id` is the caller's to keep. Persist it alongside whatever work
    /// the turn belongs to — a job row, a queue message — because a
    /// `CheckpointId` that nobody wrote down is a checkpoint nobody can
    /// resume.
    ///
    /// # Which builders carry a sink
    ///
    /// [`ActonAI::prompt`](crate::facade::ActonAI::prompt) attaches a sink under a
    /// fresh ID whenever the runtime was launched with a `[checkpoint]`
    /// section; calling this afterwards replaces it with the caller's ID.
    /// [`ActonAI::continue_with`](crate::facade::ActonAI::continue_with) never
    /// attaches one: a turn driven from a caller-owned history belongs to a
    /// session the caller is already keeping, so the caller chooses the ID
    /// — and calls this method — itself. The sink composes with
    /// [`conversation_id`](Self::conversation_id): the record carries the
    /// conversation it belongs to, and its fingerprint is taken over the
    /// history's last user message, so each turn of a session is its own
    /// checkpoint rather than one indistinguishable from the next.
    ///
    /// # What counts as the same turn
    ///
    /// A resume is refused, with
    /// [`ActonAIErrorKind::Checkpoint`](crate::error::ActonAIErrorKind::Checkpoint),
    /// when the prompt, system prompt, tool set, provider, or round ceiling
    /// differ from the ones the checkpoint was written for. That is
    /// deliberate: resuming a record written for a different question would
    /// splice two turns together. Change any of those and start a new
    /// checkpoint.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use acton_ai::types::CheckpointId;
    ///
    /// let id = CheckpointId::new();
    /// let answer = runtime
    ///     .prompt("Summarize every .rs file under src/")
    ///     .use_builtins()
    ///     .checkpoint(store.clone(), id.clone())
    ///     .collect()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn checkpoint(mut self, store: ActorHandle, id: crate::types::CheckpointId) -> Self {
        self.checkpoint = CheckpointSink::to_store(store, id);
        self
    }

    /// Seeds this turn from a record the caller vouches for.
    ///
    /// Used by [`ActonAI::resume_turn`](crate::facade::ActonAI::resume_turn): the record's own
    /// messages are the turn, so the loop skips the fingerprint check and
    /// picks up exactly where the record says the turn stopped. Progress
    /// keeps being written under the record's own ID.
    pub(crate) fn resume_from(mut self, store: ActorHandle, record: CheckpointRecord) -> Self {
        self.checkpoint = CheckpointSink::to_store(store, record.id.clone());
        self.resume_seed = Some(Box::new(record));
        self
    }

    /// Supplies the turn's identity instead of letting the loop mint one.
    ///
    /// Exists for embedders that must announce a turn to their own client
    /// before the loop starts — an ACP agent has to answer a `session/prompt`
    /// with an id it can immediately bind lifecycle events to, and minting
    /// the id itself is the only way to have it that early. Every
    /// [`TurnLifecycle`](crate::messages::TurnLifecycle) event, every
    /// [`LLMStreamToolResult`](crate::messages::LLMStreamToolResult), the
    /// audit trail, and [`CollectedResponse::turn_id`] then carry exactly
    /// this id.
    ///
    /// Callers that only need the id *after* the turn can skip this and read
    /// it from [`CollectedResponse::turn_id`] instead.
    ///
    /// # Uniqueness
    ///
    /// Nothing forces a supplied id to be unique, and the runtime's own
    /// accounting does not need it to be: the introspection actor counts
    /// starts and finishes per id, so a cancel-and-retry that reuses the id
    /// it already announced stays correct even when the cancelled turn's
    /// interrupted finish lands after the retry started. Avoid holding two
    /// turns *live* under one id all the same — lifecycle events key on the
    /// id, so your own subscribers cannot tell the two turns' events apart.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let turn_id = TurnId::new();
    /// notify_client_of_new_turn(&turn_id);
    ///
    /// let response = runtime
    ///     .prompt("Deploy the fix")
    ///     .turn_id(turn_id.clone())
    ///     .collect()
    ///     .await?;
    /// assert_eq!(response.turn_id, turn_id);
    /// ```
    #[must_use]
    pub fn turn_id(mut self, id: TurnId) -> Self {
        self.turn_id = Some(id);
        self
    }

    /// Names the instruction sources that steered this turn in its audit entry.
    ///
    /// Only source scope, path, and content hash are recorded; instruction
    /// content is never copied into the audit trail.
    #[must_use]
    pub fn context_sources(
        mut self,
        sources: impl IntoIterator<Item = crate::audit::ContextSource>,
    ) -> Self {
        self.context_sources = sources.into_iter().collect();
        self
    }

    /// Writes everything this turn does into `recorder`.
    ///
    /// Every request and its answer, every tool call and the decision made
    /// about it, with timing and cost. Start the recorder with
    /// [`ActonAI::record_run`](crate::facade::ActonAI::record_run); the same one can
    /// follow several prompts. Take the result with
    /// [`RunRecorder::finish`](crate::record::RunRecorder::finish). See
    /// [`crate::record`] for what the record contains.
    #[must_use]
    pub fn record(mut self, recorder: &crate::record::RunRecorder) -> Self {
        self.recorder = Some(recorder.clone());
        self
    }

    /// Keeps each file a tool of this turn is about to change, so that the
    /// person can go back. Agents the turn delegates to are included. See
    /// [`KeptFiles`](crate::kept_files::KeptFiles).
    #[must_use]
    pub fn keep_files(mut self, files: &crate::kept_files::TurnFiles) -> Self {
        self.files = Some(files.clone());
        self
    }

    /// Has `write_file` refuse to replace a file that the model has not read
    /// in this turn, or that changed since.
    ///
    /// The refusal tells the model what to do: to read the file first, or to
    /// change a part with `edit_file`. A file that is new or empty is written
    /// as ever, and so is one that the turn wrote itself. Agents that the turn
    /// delegates to have to read for themselves. Off, `write_file` replaces
    /// whatever is there. A command that `bash` runs is not looked at.
    ///
    /// For a whole conversation there is
    /// [`ConversationBuilder::read_before_replacing`](crate::conversation::ConversationBuilder::read_before_replacing).
    #[must_use]
    pub fn read_before_replacing(mut self) -> Self {
        self.reads_first = ReadsFirst::InThisTurn;
        self
    }

    /// What `write_file` needs to know of a file before it replaces it.
    pub(crate) fn reads_first(mut self, reads_first: ReadsFirst) -> Self {
        self.reads_first = reads_first;
        self
    }

    /// As [`read_before_replacing`](Self::read_before_replacing), where what
    /// was read is in `known`.
    pub(crate) fn knowing_files(mut self, known: &KnownFiles) -> Self {
        self.reads_first = ReadsFirst::Knowing(known.clone());
        self
    }

    /// Enables the built-in tools configured on the runtime.
    ///
    /// This method adds all tools that were configured via
    /// [`with_builtins`](crate::facade::ActonAIBuilder::with_builtins) or
    /// [`with_builtin_tools`](crate::facade::ActonAIBuilder::with_builtin_tools)
    /// to this prompt, making them available to the LLM.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .ollama("qwen2.5:7b")
    ///     .with_builtin_tools(&["bash", "read_file"])
    ///     .launch()
    ///     .await?;
    ///
    /// // The LLM can now use bash and read_file tools
    /// runtime
    ///     .prompt("List files in the current directory")
    ///     .use_builtins()  // Enable the configured built-in tools
    ///     .collect()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn use_builtins(self) -> Self {
        // A runtime launched with a workspace confines its built-ins to it
        // without each prompt having to say so again.
        match self.runtime.workspace().map(std::path::Path::to_path_buf) {
            Some(root) => self.register_builtins(Some(&root)),
            None => self.register_builtins(None),
        }
    }

    /// Registers the configured built-in tools, confined to `root`.
    ///
    /// The same set [`use_builtins`](Self::use_builtins) registers, except
    /// that every filesystem-capable one may touch `root` and nothing else —
    /// not the process working directory, not the system temp directory. A
    /// daemon serving one workspace per session scopes each prompt this way
    /// so the session's boundary is the tools' boundary.
    #[must_use]
    pub fn use_builtins_in(self, root: &std::path::Path) -> Self {
        self.register_builtins(Some(root))
    }

    /// The body of both: one registration path, so the confined and
    /// unconfined forms cannot drift.
    fn register_builtins(mut self, root: Option<&std::path::Path>) -> Self {
        if let Some(builtins) = self.runtime.builtins() {
            for (name, config) in builtins.configs() {
                // `builtin_executor` owns the sandbox-or-in-process decision:
                // only tools configured `sandboxed` route through the
                // subprocess, and only when a sandbox factory exists. Going
                // through the facade keeps this the same executor an
                // embedder gets from `ActonAI::builtin_executor`.
                let executor = match root {
                    Some(root) => self.runtime.builtin_executor_in(name, root),
                    None => self.runtime.builtin_executor(name),
                };
                if let Some(executor) = executor {
                    self.tools.push(ToolSpec {
                        definition: config.definition.clone(),
                        executor: Arc::new(executor),
                        on_result: None,
                    });
                }
            }
        }
        self
    }

    /// Sends the prompt and returns a typed, schema-validated value.
    ///
    /// Instead of handing you prose to parse, this appends a synthetic tool
    /// named `structured_output` whose input schema is the JSON Schema of
    /// `T`, and constrains the request so the model has to call it. The
    /// arguments of that call become your `T`. If they don't deserialize,
    /// the serde error is handed back to the model as a tool result and it
    /// is asked to correct itself, up to
    /// [`crate::extract::MAX_VALIDATION_REPAIRS`]
    /// times.
    ///
    /// Real tools still work: anything registered via [`Self::tool`],
    /// [`Self::use_builtins`], or MCP may run first, and extraction is the
    /// terminal step. While other tools are available the model chooses
    /// freely; if a round ends in prose with no answer recorded, it is asked
    /// once more with the choice forced.
    ///
    /// The newest Claude models refuse a forced call. They are asked for the
    /// same arguments as the reply itself, through Anthropic's structured
    /// outputs. For a `T` that those cannot describe, such as one with a map,
    /// the model decides for itself whether to call the tool.
    ///
    /// `T` must implement [`serde::Deserialize`] and
    /// [`schemars::JsonSchema`]. Add `schemars` to your own dependencies and
    /// derive it there; the crate is also re-exported as
    /// [`acton_ai::schemars`](crate::schemars).
    ///
    /// Streaming callbacks such as [`Self::on_token`] keep firing throughout.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The runtime has been shut down
    /// - A tool named `structured_output` is already registered on this
    ///   prompt (rename it; extraction will not silently shadow it)
    /// - The model never records an answer, or never records one that
    ///   deserializes into `T` within the repair budget — in which case the
    ///   error carries the serde error and a truncated dump of what the
    ///   model actually produced
    /// - Maximum tool rounds exceeded
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use acton_ai::prelude::*;
    /// use schemars::JsonSchema;
    /// use serde::Deserialize;
    ///
    /// #[derive(Debug, Deserialize, JsonSchema)]
    /// struct Invoice {
    ///     vendor: String,
    ///     total_cents: u64,
    /// }
    ///
    /// let invoice: Invoice = runtime
    ///     .prompt("Extract the invoice from this email: ...")
    ///     .extract::<Invoice>()
    ///     .await?;
    ///
    /// println!("{} owes {} cents", invoice.vendor, invoice.total_cents);
    /// ```
    pub async fn extract<T>(self) -> Result<T, ActonAIError>
    where
        T: DeserializeOwned + JsonSchema,
    {
        let (_, value) = self
            .extract_with_spec(AnswerSpec::Value(StructuredSpec::for_type::<T>()))
            .await?;

        // The loop already ran `from_value::<T>` on this exact value, so
        // reaching the error arm means something is deeply wrong rather than
        // that the model misbehaved — but it is still not an unwrap.
        serde_json::from_value::<T>(value).map_err(|e| {
            ActonAIError::extraction(format!(
                "an answer that passed validation failed to deserialize: {e}"
            ))
        })
    }

    /// Retain the turn's usage, stop reason and compactions for CLI jobs.
    pub(crate) async fn extract_with_spec(
        mut self,
        spec: AnswerSpec,
    ) -> Result<(CollectedResponse, serde_json::Value), ActonAIError> {
        if self.runtime.is_shutdown() {
            return Err(ActonAIError::runtime_shutdown());
        }
        if spec.is_proposal() {
            // Drop every executor, including injected tools and any tool
            // whose name happens to coincide with a proposal.
            self.tools.clear();
        } else {
            ensure_name_is_available(self.tools.iter().map(|t| t.definition.name.as_str()))?;
        }
        self.structured = Some(spec);
        let (response, captured) = self.run_turn().await?;
        let value = captured
            .ok_or_else(|| ActonAIError::extraction("the model never recorded its answer"))?;
        Ok((response, value))
    }

    /// Sends the prompt and collects the complete response.
    ///
    /// Each round registers with the runtime's stream collector before
    /// dispatch. If the model requests tools, their results are sent back
    /// in the next round until the model finishes.
    ///
    /// Callbacks (`on_start`, `on_token`, `on_end`) are called during streaming.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The runtime has been shut down
    /// - The stream fails to complete
    /// - Maximum tool rounds exceeded
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let response = runtime
    ///     .prompt("What is 2 + 2?")
    ///     .on_token(|t| print!("{t}"))
    ///     .collect()
    ///     .await?;
    ///
    /// println!("\nFull response: {}", response.text);
    /// ```
    pub async fn collect(self) -> Result<CollectedResponse, ActonAIError> {
        if self.runtime.is_shutdown() {
            return Err(ActonAIError::runtime_shutdown());
        }

        let (response, _) = self.run_turn().await?;
        Ok(response)
    }

    /// Runs the turn behind both [`Self::collect`] and [`Self::extract`].
    ///
    /// The turn is an actor of its own; this future runs the caller's
    /// callbacks and waits. Dropping it cancels the turn, along with whatever
    /// request or tool call it was in the middle of.
    ///
    /// Returns the collected response plus, when the builder is in
    /// extraction mode, the validated answer or proposed operation.
    /// [`AnswerSpec`] keeps the turn independent of the target Rust type.
    async fn run_turn(self) -> Result<Answer, ActonAIError> {
        self.hand_over().await?.listen().await
    }

    /// Has the turn keep a copy of every token it streams, and returns
    /// where they collect. Read it with [`streamed`] once the turn is over.
    pub(crate) fn hearing(mut self) -> (Self, Heard) {
        let (heard, tokens) = tokio::sync::mpsc::unbounded_channel();
        self.callbacks.heard = Some(heard);
        (self, tokens)
    }

    /// Has the turn say what its tool work leaves for a history, and
    /// returns where that collects. Read it with [`kept_rounds`] once the
    /// turn is over, however it ended.
    ///
    /// Such a turn names each tool call with an id of ours from the moment
    /// the call arrives, so the messages it leaves can be sent to any
    /// provider as they stand.
    pub(crate) fn keeping_rounds(self) -> (Self, KeptRounds) {
        let (mut turn, rounds) = self.keeping_what_is_said();
        turn.keeps_rounds = true;
        (turn, rounds)
    }

    /// As [`keeping_rounds`](Self::keeping_rounds), for a history that keeps
    /// no tool work: what the person says while the turn runs, and nothing
    /// else.
    pub(crate) fn keeping_what_is_said(mut self) -> (Self, KeptRounds) {
        let (keeper, rounds) = tokio::sync::mpsc::unbounded_channel();
        self.kept = Some(keeper);
        (self, rounds)
    }

    /// Gives the turn to the supervisor and returns the caller's end of it.
    ///
    /// The supervisor knows the turn by its id once this returns, so a
    /// [`CancelTurn`](crate::messages::CancelTurn) sent afterwards finds it.
    async fn hand_over(mut self) -> Result<Listener, ActonAIError> {
        let turn_id = self.turn_id.get_or_insert_with(TurnId::new).clone();
        let callbacks = std::mem::take(&mut self.callbacks);
        let (line, listener) = caller::connect(turn_id, callbacks, &mut self.tools);
        let turns = self.runtime.inner.turns.clone();
        turn::start_turn(&turns, self, line).await?;
        Ok(listener)
    }

    /// Starts the turn and returns its id at once, leaving the turn to
    /// report to the actor named with [`report_to`](Self::report_to).
    ///
    /// For an actor, which cannot wait for an answer inside a handler. The
    /// turn sends that actor a [`StreamToken`] for each token and one
    /// [`TurnEnded`] when it is over, after the last token, and
    /// [`TurnSettled`](crate::conversation::TurnSettled) once nothing of it
    /// runs any more. To stop it,
    /// broadcast [`CancelTurn`](crate::messages::CancelTurn) with the id, or
    /// call [`ActonAI::cancel_turn`]. A cancel sent any time after this
    /// returns reaches the turn, however little of it has started.
    ///
    /// Callbacks set on this builder still run, on a task of the runtime's.
    /// A panic in one, or in a tool, is reported as a failed turn.
    ///
    /// ```rust,ignore
    /// let turn_id = runtime
    ///     .prompt("Summarize the log.")
    ///     .report_to(&session)
    ///     .start()
    ///     .await?;
    /// // Later, from any handler:
    /// runtime.cancel_turn(&turn_id).await;
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if no actor was named with `report_to`, or if the
    /// runtime has been shut down. The turn has not started then, and no
    /// [`TurnEnded`] follows.
    ///
    /// [`StreamToken`]: crate::conversation::StreamToken
    /// [`TurnEnded`]: crate::conversation::TurnEnded
    pub async fn start(mut self) -> Result<TurnId, ActonAIError> {
        let Some(receiver) = self.callbacks.report_to.clone() else {
            return Err(ActonAIError::configuration(
                "report_to",
                "a started turn needs an actor to report to: call report_to before start",
            ));
        };
        if self.runtime.is_shutdown() {
            return Err(ActonAIError::runtime_shutdown());
        }
        let turn_id = self.turn_id.get_or_insert_with(TurnId::new).clone();
        let turns = self.runtime.inner.turns.clone();
        let stopped = self.runtime.inner.turns_stopped.clone();
        let (turn, mut heard) = self.hearing();
        let (turn, mut kept) = turn.keeping_what_is_said();
        let listener = turn.hand_over().await?;

        let ended = turn_id.clone();
        let supervisor = turns.clone();
        let report = async move {
            let result = AssertUnwindSafe(listener.listen())
                .catch_unwind()
                .await
                .unwrap_or_else(|payload| {
                    let message = panic_message(&payload);
                    Err(ActonAIError::prompt_failed(format!(
                        "the turn panicked: {message}"
                    )))
                })
                .map(|(response, _)| response);
            let settling = ended.clone();
            let ended = TurnEnded::new(ended, result)
                .with_partial(streamed(&mut heard))
                .with_added(kept_rounds(&mut kept).said_ids());
            receiver.send(ended).await;
            tell_when_settled(&supervisor, &stopped, settling, &receiver).await;
        };
        // Tracked by the supervisor, which ends every turn before it stops,
        // so this never outlives the runtime.
        turns.tracker().spawn(report.in_current_span());
        Ok(turn_id)
    }

    /// Resolves everything the turn needs, up to its first request.
    ///
    /// Runs once the turn holds its checkpoint's claim, because this is where
    /// the record is read.
    async fn prepare(
        self,
        line: Line,
        turn: crate::telemetry::spans::TurnSpan,
        turn_id: TurnId,
    ) -> Result<Prepared, ActonAIError> {
        // Destructure self to take ownership of all fields
        let PromptBuilder {
            runtime,
            user_content,
            system_prompt,
            date_in_prompt,
            conversation_history,
            // Still with the caller.
            callbacks: _,
            tools,
            max_tool_rounds,
            tool_timeout,
            max_repeated_rounds,
            provider_name,
            sampling,
            structured,
            conversation_id,
            history_window,
            keeps_tool_work,
            checkpoint,
            resume_seed,
            // Already resolved into the `turn_id` parameter, because the turn
            // announced itself before getting here.
            turn_id: _,
            context_sources: _,
            recorder,
            files,
            reads_first,
            kept,
            keeps_rounds,
            add_from,
            refused_images,
            origin,
        } = self;

        // Resolve the provider handle
        let provider_handle = if let Some(ref name) = provider_name {
            runtime.provider_handle_named(name).ok_or_else(|| {
                ActonAIError::configuration(
                    "provider",
                    format!(
                        "provider '{}' not found; available: {}",
                        name,
                        runtime.provider_names().collect::<Vec<_>>().join(", ")
                    ),
                )
            })?
        } else {
            runtime.provider_handle()
        };

        let billed_provider = provider_name
            .clone()
            .unwrap_or_else(|| runtime.default_provider_name().to_string());
        let books = runtime.books();
        let policy = runtime.tool_policy().cloned();

        // Images attached before the history was set would otherwise be
        // lost with the placeholder content the history replaces. They
        // belong to the message this turn answers, whichever order the
        // builder methods were called in.
        let mut conversation_history = conversation_history;
        let mut user_content = user_content;
        if let Some(question) = conversation_history.as_mut().and_then(|history| {
            history
                .iter_mut()
                .rev()
                .find(|message| message.role == MessageRole::User)
        }) {
            for part in std::mem::take(&mut user_content).into_parts() {
                if let ContentPart::Image(image) = part {
                    question.content.push_image(image);
                }
            }
        }

        // What this turn is actually about, for the checkpoint fingerprint.
        // Resolved before the history is moved into `messages`: with a
        // history, `user_content` is the empty placeholder `continue_with`
        // passed and the real question is the history's last user message.
        let fingerprint_content =
            turn_user_content(conversation_history.as_deref(), &user_content).into_owned();

        // Build the initial messages
        // The date goes on the message, not on `system_prompt`: the
        // checkpoint fingerprint below is taken from what the caller wrote,
        // so a turn retried after midnight is still the same turn.
        //
        // The default prompt and an application's own speak of tools, and
        // are fitted to those this request offers. Like the date, that is
        // done to the message and not to what the caller wrote. The same tools give the same text on every turn.
        let system_prompt = system_prompt.map(|written| fitted(&runtime, &tools, &written));
        let system = system_message(&runtime, system_prompt.as_deref(), date_in_prompt);
        let mut messages: Vec<Message> = system.into_iter().map(Message::system).collect();

        // Use conversation history if provided, otherwise use user_content
        if let Some(history) = conversation_history {
            messages.extend(history);
        } else {
            messages.push(Message::user(user_content));
        }

        // An image no provider can be sent is refused here, with the reason,
        // before anything is dispatched: the caller learns what is wrong
        // with it, and a provider's circuit breaker never hears of a
        // mistake that was not the provider's.
        acton_llm::validate_images(&messages)
            .map_err(|error| ActonAIError::prompt_failed(error.to_string()))?;

        // Filter the offer, keeping the executor list intact for the gate
        // and audit trail if the provider invents a hidden call. The synthetic
        // extraction tool carries the answer and has no executor to gate.
        let mut tool_definitions: Vec<ToolDefinition> = tools
            .iter()
            .filter(|tool| {
                policy
                    .as_ref()
                    .is_none_or(|policy| policy.permits_name(&tool.definition.name))
            })
            .map(|tool| tool.definition.clone())
            .collect();
        let has_caller_tools = !tool_definitions.is_empty();
        if let Some(ref spec) = structured {
            tool_definitions.extend(spec.definitions());
        }

        // The window of the provider this turn is sent to, less what the
        // tool definitions take: they ride on every request and count
        // against the model's window like the messages do.
        //
        // The limits are read here, once. A setting that moves a window or
        // the summaries policy while this turn runs counts from the next.
        let limits = runtime.limits();
        let window = limits
            .window_for(&billed_provider)
            .map(|window| with_tool_overhead(&window, &tool_definitions));
        // Summaries go to the provider the turn itself uses, under the same
        // budget, and are sized by the same window.
        let compaction = CompactionGate::resolve(
            &limits,
            window.clone(),
            provider_handle.clone(),
            billed_provider.clone(),
            books.clone(),
            RoomWait::of(&origin, &turn_id, &runtime),
        );

        // Checkpoint state, resolved once. `checkpoint_inputs` is what decides
        // whether a stored record describes *this* turn; the fingerprint
        // derived from it is written onto every record below. Both are built
        // even when no checkpoint is configured, because they cost a hash over
        // strings the loop already holds and building them unconditionally
        // keeps the branching flat.
        let checkpoint_tool_names: Vec<String> = tool_definitions
            .iter()
            .map(|definition| definition.name.clone())
            .collect();
        let checkpoint_schema = structured.as_ref().map(AnswerSpec::checkpoint_schema);
        let checkpoint_inputs = TurnInputs {
            system_prompt: system_prompt.as_deref(),
            user_content: &fingerprint_content,
            tool_names: &checkpoint_tool_names,
            provider: &billed_provider,
            max_tool_rounds,
            structured_schema: checkpoint_schema.as_deref(),
        };
        // A seeded resume keeps the record's own fingerprint. The seeded
        // builder's inputs are synthetic — `prompt(String::new())` plus
        // whatever tools the runtime holds today — and stamping their hash
        // onto the record would break the original caller's documented
        // retry: a later `.prompt(P).checkpoint(store, id)` must still
        // compare equal against the fingerprint the turn was started with.
        let checkpoint_fingerprint = match resume_seed {
            Some(ref record) => record.fingerprint.clone(),
            None => TurnFingerprint::of(&checkpoint_inputs),
        };

        // The seed path is the operator's authority; the sink path is the
        // fingerprint's. Exactly one of the two produces the plan.
        let plan = match resume_seed {
            Some(record) => plan_from_record(&record, max_tool_rounds)?,
            None => checkpoint.plan(&checkpoint_inputs).await?,
        };

        let mut seed = TurnSeed {
            messages,
            ..TurnSeed::default()
        };
        // Stamped onto every audit entry the turn writes, so a reader of the
        // trail can tell first-run executions from post-crash ones.
        let mut resumed = false;

        match plan {
            ResumePlan::Start => {}
            ResumePlan::Replay {
                response,
                structured_output,
            } => {
                // The turn already finished. Handing its answer straight back
                // is the whole point of having saved it: re-running finished
                // work must not cost a round, or a retry-on-restart loop pays
                // for the same answer every time it comes up.
                tracing::info!(
                    checkpoint = %DisplayId(checkpoint.id()),
                    "replaying a finished turn from its checkpoint",
                );
                return Ok(Prepared::Replayed(Box::new((*response, structured_output))));
            }
            ResumePlan::Resume {
                messages: saved,
                rounds_completed,
                tool_calls,
                token_count,
                usage,
                pending_round,
                resume_attempts,
            } => {
                // The rounds already spent are carried over, so the resumed
                // turn runs under what is left of the original budget instead
                // of a fresh one.
                tracing::info!(
                    checkpoint = %DisplayId(checkpoint.id()),
                    rounds_completed,
                    "resuming a turn from its checkpoint",
                );
                resumed = true;
                seed = TurnSeed {
                    messages: saved,
                    rounds_completed,
                    tool_calls,
                    token_count,
                    usage,
                    resume_attempts,
                    interrupted: pending_round
                        .map(|round| ToolRound::interrupted(CorrelationId::new(), round)),
                };
            }
        }

        // The providers this turn may dispatch to, in order: the caller's own,
        // then its configured failover chain.
        let mut candidates: Vec<(String, ActorHandle)> =
            vec![(billed_provider.clone(), provider_handle.clone())];
        for name in runtime
            .provider_failover(&billed_provider)
            .unwrap_or_default()
        {
            let handle = runtime.provider_handle_named(&name).ok_or_else(|| {
                ActonAIError::configuration(
                    format!("providers.{billed_provider}.failover"),
                    format!("failover target '{name}' is not a running provider"),
                )
            })?;
            candidates.push((name, handle));
        }

        // What the record says each provider's requests were held to.
        let round_limits = candidates
            .iter()
            .map(|(name, _)| {
                let mut rounds =
                    crate::record::RoundLimits::new(max_tool_rounds, max_repeated_rounds);
                rounds.history = history_window;
                rounds.keeps_tool_work = keeps_tool_work;
                let held_to = match limits.windows.get(name) {
                    Some((window, from)) => {
                        rounds.in_window(window.config().max_tokens as u64, *from)
                    }
                    None => rounds,
                };
                (name.clone(), held_to)
            })
            .collect();

        let strict_trail = runtime
            .audit()
            .is_some_and(|(_, config)| config.is_strict());
        let machine = TurnMachine::new(
            TurnConfig {
                providers: candidates.iter().map(|(name, _)| name.clone()).collect(),
                max_rounds: max_tool_rounds,
                max_repeated_rounds,
                structured,
                has_caller_tools,
                idempotent_tools: names_where(&tools, |tool| tool.idempotent),
                // A strict trail promises that each entry is stored before the
                // next tool runs, which overlapping calls could not keep.
                parallel_tools: if strict_trail {
                    std::collections::HashSet::new()
                } else {
                    names_where(&tools, |tool| tool.parallel)
                },
                window,
                failover_windows: candidates
                    .iter()
                    .skip(1)
                    .map(|(name, _)| {
                        limits
                            .window_for(name)
                            .map(|window| with_tool_overhead(&window, &tool_definitions))
                    })
                    .collect(),
                compacts: compaction.is_some(),
                checkpointed: checkpoint.is_enabled(),
                keeps_rounds,
                can_be_added_to: add_from.is_some(),
                models: candidates
                    .iter()
                    .map(|(name, _)| runtime.provider_model(name).unwrap_or_default())
                    .collect(),
                refused_images,
            },
            seed,
        );
        let root = runtime.workspace().map(std::path::Path::to_path_buf);
        let known = reads_first.known(runtime.runtime(), root.as_deref()).await;
        let is_own = origin.delegation.is_none();
        if let (Some(known), Some(recorder), true) = (&known, &recorder, is_own) {
            if let Some(files) = known.all(root.as_deref()).await {
                recorder.knew(files).await;
            }
        }
        let driver = TurnDriver {
            audit: runtime
                .audit()
                .map(|(handle, config)| (handle.clone(), config.clone())),
            time: runtime.time_source().clone(),
            runtime,
            turn,
            turn_id,
            conversation_id,
            candidates,
            books,
            policy,
            compaction,
            checkpoint,
            fingerprint: checkpoint_fingerprint,
            line,
            tools,
            tool_timeout: tool_timeout.filter(|limit| !limit.is_zero()),
            tool_definitions,
            sampling,
            // A delegated turn starts from what the turns above it have
            // used, so delegating does not reset a cap.
            counts: origin
                .delegation
                .as_ref()
                .map(|delegation| delegation.counts.clone())
                .unwrap_or_default(),
            resumed,
            recorder,
            files,
            known: known.map(KnownToTools),
            limits: round_limits,
            kept,
            keeps_rounds,
            add_from,
            origin,
        };
        Ok(Prepared::Ready(Box::new(machine), Box::new(driver)))
    }
}

/// What the model and the turn need to know about `tool`.
fn definition_of(tool: &impl crate::tools::Tool) -> ToolDefinition {
    // The trait offers no way to declare a tool idempotent, so one built from
    // it keeps the conservative default: a crash-recovery resume never re-runs
    // it blindly.
    ToolDefinition {
        parallel: tool.parallel(),
        ..ToolDefinition::new(tool.name(), tool.description(), tool.input_schema())
    }
}

/// The names of the tools whose definition satisfies `holds`.
///
/// The first tool of a name is the one that runs, so only its word counts.
fn names_where(
    tools: &[ToolSpec],
    holds: impl Fn(&ToolDefinition) -> bool,
) -> std::collections::HashSet<String> {
    let mut seen = std::collections::HashSet::new();
    tools
        .iter()
        .map(|spec| &spec.definition)
        .filter(|definition| seen.insert(definition.name.as_str()) && holds(definition))
        .map(|definition| definition.name.clone())
        .collect()
}

/// Renders an optional checkpoint ID for a tracing field.
///
/// A `None` prints as `-` rather than as `None`, so an operator grepping the
/// logs of a mixed workload can tell an unconfigured turn from a configured
/// one at a glance.
struct DisplayId<'a>(Option<&'a crate::types::CheckpointId>);

impl std::fmt::Display for DisplayId<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some(id) => write!(f, "{id}"),
            None => f.write_str("-"),
        }
    }
}

/// The user content a turn is about, for its checkpoint fingerprint.
///
/// A builder driven from a history — [`ActonAI::continue_with`] — carries
/// the empty string as its `user_content`, so fingerprinting that would make
/// every turn of a session look like the same turn. The history's last user
/// message is the question this turn answers, and it is what goes into the
/// hash instead. Without a history, or with one that holds no user message,
/// the placeholder `user_content` stands.
///
/// Images count: a turn that asks the same words about a different picture
/// is a different turn. Each image adds a digest of its bytes (or of its URL)
/// after the text, so a prompt with no image hashes exactly as it did before
/// images existed and a checkpoint written by an earlier version still
/// matches.
fn turn_user_content<'a>(
    history: Option<&'a [Message]>,
    user_content: &'a Content,
) -> Cow<'a, str> {
    fingerprint_text(turn_content(history, user_content))
}

/// The content this turn answers: the history's last user message when
/// there is one, the builder's own content otherwise.
fn turn_content<'a>(history: Option<&'a [Message]>, user_content: &'a Content) -> &'a Content {
    history
        .and_then(|messages| {
            messages
                .iter()
                .rev()
                .find(|message| message.role == MessageRole::User)
        })
        .map_or(user_content, |message| &message.content)
}

/// The string a checkpoint fingerprint hashes for `content`.
///
/// The text alone when there are no images. Otherwise the text followed by
/// one line per image holding the BLAKE3 digest of what identifies it. The
/// separator starts with a NUL, which no prompt text typed by a person
/// contains, so text cannot be written to collide with an image line.
fn fingerprint_text(content: &Content) -> Cow<'_, str> {
    if !content.has_images() {
        return content.to_text();
    }
    let mut out = content.to_text().into_owned();
    for image in content.images() {
        let mut hasher = blake3::Hasher::new();
        match &image.source {
            ImageSource::Base64 { media_type, data } => {
                hasher.update(b"base64\0");
                hasher.update(media_type.as_bytes());
                hasher.update(b"\0");
                hasher.update(data.as_bytes());
            }
            ImageSource::Url(url) => {
                hasher.update(b"url\0");
                hasher.update(url.as_bytes());
            }
            // A source this version does not know still has to change the
            // fingerprint; its debug form is stable within a build.
            other => {
                hasher.update(b"other\0");
                hasher.update(format!("{other:?}").as_bytes());
            }
        }
        out.push_str("\n\u{0}image:");
        out.push_str(hasher.finalize().to_hex().as_str());
    }
    Cow::Owned(out)
}

#[derive(Debug, Clone)]
struct TurnAuditContext {
    audit: Option<(ActorHandle, crate::audit::AuditConfig)>,
    /// Where the entry's timestamp comes from.
    time: crate::clock::TimeSource,
    correlation_id: CorrelationId,
    conversation_id: Option<crate::types::ConversationId>,
    turn_id: TurnId,
    prompt_size_bytes: u64,
    provider: String,
    model: String,
    context_sources: Vec<crate::audit::ContextSource>,
    origin: Origin,
}

impl TurnAuditContext {
    fn build_record(
        &self,
        outcome: TurnAuditOutcome,
        response_size_bytes: u64,
        usage: Usage,
    ) -> Option<TurnRecord> {
        let (_, config) = self.audit.as_ref()?;
        Some(TurnRecord {
            timestamp: self.time.now().to_rfc3339(),
            correlation_id: self.correlation_id.clone(),
            conversation_id: self.conversation_id.clone(),
            user: config.user().map(str::to_string),
            turn_id: self.turn_id.clone(),
            outcome,
            prompt_size_bytes: self.prompt_size_bytes,
            response_size_bytes,
            provider: self.provider.clone(),
            model: self.model.clone(),
            usage,
            context_sources: self.context_sources.clone(),
            agent: self.origin.agent.clone(),
            delegated_by: self.origin.delegated_by().cloned(),
        })
    }

    async fn record(&self, outcome: TurnAuditOutcome, response_size_bytes: u64, usage: Usage) {
        let Some((handle, config)) = self.audit.as_ref() else {
            return;
        };
        let Some(record) = self.build_record(outcome, response_size_bytes, usage) else {
            return;
        };
        if config.is_strict() {
            match handle.ask(RecordTurnDurably::new(record)).await {
                Ok(crate::audit::AppendReceipt::Failed { sequence, error }) => {
                    tracing::error!(sequence, %error, "the turn audit entry did not reach the disk");
                }
                Ok(_) => {}
                Err(error) => {
                    tracing::error!(%error, "audit writer did not acknowledge the turn record");
                }
            }
        } else {
            handle.send(RecordTurn::new(record)).await;
        }
    }
}

fn byte_count(value: &str) -> u64 {
    u64::try_from(value.len()).unwrap_or(u64::MAX)
}

/// The size of a prompt for the audit record: its text, plus the bytes of
/// every image sent inline. An image given by address adds the length of the
/// address, which is all of it the runtime sends.
fn content_bytes(content: &Content) -> u64 {
    let images: usize = content
        .images()
        .map(|image| image.byte_len().unwrap_or_else(|| image.to_url().len()))
        .sum();
    u64::try_from(content.text_len().saturating_add(images)).unwrap_or(u64::MAX)
}

/// A provider's window with room set aside for the turn's tool definitions.
///
/// The definitions are estimated as the JSON they are sent as, which is
/// close to how the providers count them.
fn with_tool_overhead(
    window: &crate::memory::ContextWindow,
    tools: &[ToolDefinition],
) -> crate::memory::ContextWindow {
    let overhead = tools
        .iter()
        .map(|tool| {
            window.estimate_string_tokens(&tool.name)
                + window.estimate_string_tokens(&tool.description)
                + window.estimate_string_tokens(&tool.input_schema.to_string())
        })
        .sum();
    window.clone().with_overhead(overhead)
}

/// The auto-compaction step of the prompt loop.
///
/// Resolved once per turn and only when the runtime has both a context window
/// and a policy. Runs between rounds — before a request is built, never while
/// a tool exchange is in flight — so a compaction can never split a
/// `tool_use` from its `tool_result`.
///
/// The summary is written by the **same provider** the turn dispatches to:
/// the model that will continue the conversation is the one that decides what
/// the conversation still needs. That request is a paid round like any other,
/// so it passes the same budget check, and its usage folds into the turn's
/// totals.
///
/// This is the only place a history the caller handed us is rewritten, and it
/// is deliberately loud about it: an `info` log and a lifecycle broadcast on
/// every pass, and a [`CompactionRecord`](crate::memory::CompactionRecord)
/// handed back so the caller's persistence can store what happened. A
/// framework that silently deletes context is indistinguishable, from the
/// outside, from a model that ignores it.
struct CompactionGate {
    window: crate::memory::ContextWindow,
    /// The size of the provider's whole window when the turn began, which
    /// the summary is asked for with. `window` is less what the tools take.
    whole_window: Option<usize>,
    config: crate::memory::CompactionConfig,
    /// The turn's own provider, which also writes the summaries.
    provider: ActorHandle,
    /// The name the summarization spend is billed under.
    provider_name: String,
    /// The budget gate, when one is configured: a summary costs money too.
    books: Option<Books>,
    /// How the summary waits for room under a cap, when the turn's requests
    /// do.
    room: Option<RoomWait>,
    /// Latched on the first failed or refused summarization. A provider that
    /// cannot summarize now is unlikely to summarize on the very next round,
    /// and without the latch every remaining round of the turn would pay for
    /// — and wait on — another doomed attempt.
    stalled: bool,
}

impl CompactionGate {
    /// Builds the gate, or `None` when this runtime does not compact.
    fn resolve(
        limits: &crate::facade::Limits,
        window: Option<crate::memory::ContextWindow>,
        provider: ActorHandle,
        provider_name: String,
        books: Option<Books>,
        room: Option<RoomWait>,
    ) -> Option<Self> {
        let config = limits.compaction_for(&provider_name)?;
        // No window means no budget to measure against, so a policy alone is
        // inert rather than an error: `without_context_window` is an explicit
        // choice to ship the whole history.
        let window = window?;
        let whole = limits.window_for(&provider_name);
        Some(Self {
            window,
            whole_window: whole.map(|window| window.config().max_tokens),
            config,
            provider,
            provider_name,
            books,
            room,
            stalled: false,
        })
    }

    /// Compacts `messages` if the policy calls for it, and reports what that
    /// cost and produced.
    ///
    /// Every failure leaves the history as it was: a turn whose summary fails
    /// proceeds with all of it and takes its chances at the provider, which
    /// can only be better than proceeding with a hole in it.
    async fn apply(
        &mut self,
        collector: &ActorHandle,
        turn_id: &TurnId,
        messages: &[Message],
        request: Option<&Message>,
    ) -> CompactionPass {
        let mut pass = CompactionPass::default();
        if self.stalled {
            return pass;
        }
        let Some(plan) =
            crate::memory::plan_turn_compaction(&self.window, &self.config, messages, request)
        else {
            return pass;
        };

        // The summary is a paid request, so it faces the same budget gate as
        // the rounds it exists to protect. A refusal stalls the gate rather
        // than erroring the turn: the caller's own dispatch will run the same
        // check and produce the caller-facing answer.
        if let Some(books) = &self.books {
            if let Err(error) = check_budget(books, &self.provider_name).await {
                tracing::warn!(
                    error = %error,
                    "budget refused the summarization request; \
                     continuing this turn without compaction",
                );
                self.stalled = true;
                return pass;
            }
        }

        // A fresh correlation ID: this is its own request, not part of any
        // round's stream. No line to the caller keeps its token hooks
        // quiet — the summary is framework traffic, not the model's answer.
        let request = LLMRequest {
            correlation_id: CorrelationId::new(),
            agent_id: AgentId::new(),
            messages: crate::memory::summarization_messages(&plan),
            tools: None,
            sampling: None,
            tool_choice: None,
            max_tokens: None,
            own_call_ids: false,
            context_window: self.whole_window,
        };

        // The summary is set aside for like any other request. Checking
        // alone would let it through whenever nothing is over the cap yet.
        let hold = match &self.books {
            Some(books) => {
                match reserve_budget(books, &self.provider_name, "", &request, self.room.as_ref())
                    .await
                {
                    Ok(hold) => Some(hold),
                    Err(error) => {
                        tracing::warn!(
                            error = %error,
                            "budget refused the summarization request; \
                             continuing this turn without compaction",
                        );
                        self.stalled = true;
                        return pass;
                    }
                }
            }
            None => None,
        };

        pass.dispatched = true;
        // The summary shows nothing of its own, so whoever shows the turn
        // to a person is told why it is quiet.
        self.provider
            .broadcast(crate::messages::TurnLifecycle::ContextCompacting {
                turn_id: turn_id.clone(),
            })
            .await;
        let round = match run_stream_round(
            collector,
            &self.provider,
            request,
            turn_id,
            None,
            hold,
            None,
        )
        .await
        {
            Ok(round) => round,
            Err(error) => {
                tracing::warn!(
                    error = %error,
                    "summarization request failed; continuing this turn without compaction",
                );
                self.stalled = true;
                return pass;
            }
        };

        // Spent whether or not the summary is usable.
        pass.token_count = round.token_count;
        pass.usage = round.usage;
        pass.unreported = round.is_unreported();

        let summary = round.text.trim().to_string();
        if round.stop_reason == StopReason::Error || summary.is_empty() {
            tracing::warn!(
                stop_reason = ?round.stop_reason,
                "provider returned no usable summary; \
                 continuing this turn without compaction",
            );
            self.stalled = true;
            return pass;
        }

        // Declined when the summary outweighs what it would replace. Not
        // latched, unlike a failure: the history grows on every round of a
        // tool loop, so the next plan elides a larger span and the same-sized
        // summary can succeed against it.
        let Some((compacted, outcome)) =
            crate::memory::finish_compaction(&self.window, &plan, &summary)
        else {
            tracing::debug!(
                "summary would not shrink the history; \
                 leaving it uncompacted this round",
            );
            return pass;
        };

        use crate::memory::EarlierBriefingFate as Fate;
        let earlier_summary = plan.earlier_briefing_after(&summary);
        tracing::info!(
            messages_before = outcome.messages_before,
            messages_after = outcome.messages_after,
            messages_elided = outcome.messages_elided,
            tokens_before = outcome.tokens_before,
            tokens_after = outcome.tokens_after,
            max_tokens = self.window.config().max_tokens,
            earlier_summary = earlier_summary.as_str(),
            "compacted conversation history to stay within the context window",
        );

        match earlier_summary {
            Fate::None | Fate::Kept | Fate::Rewritten => {}
            Fate::KeptBesideALossyRewrite => tracing::warn!(
                "the model was asked to fold the earlier summary into a new one and left \
                 most of its names and figures out; kept the earlier summary beside it",
            ),
            Fate::LostToALossyRewrite => tracing::warn!(
                "the earlier summary had grown past half the context window, and the one \
                 that replaced it left most of its names and figures out; some earlier \
                 findings are no longer in the conversation",
            ),
        }

        let record = crate::memory::CompactionRecord {
            summary: plan.briefing(&summary),
            outcome,
            elided_prefix_len: plan.elided_prefix_len(),
        };
        pass.compacted = Some((compacted, record));
        pass
    }
}

/// The span outcome label for an error.
///
/// These strings are what operators filter and group on, so they are a
/// deliberately small, stable vocabulary rather than rendered messages —
/// `budget_exceeded` in particular is the one a team watches once a cap is in
/// force.
fn outcome_for(error: &ActonAIError) -> &'static str {
    use crate::error::ActonAIErrorKind as Kind;
    match &error.kind {
        Kind::BudgetExceeded { .. }
        | Kind::BudgetWouldBeExceeded { .. }
        | Kind::TokenCapReached { .. }
        | Kind::TokenCapWouldBeExceeded { .. }
        | Kind::SignInTokenCapReached { .. }
        | Kind::SignInTokenCapWouldBeExceeded { .. }
        | Kind::AllowanceSpent { .. }
        | Kind::OthersOnTheirWay(_) => "budget_exceeded",
        Kind::ToolRoundsExceeded { .. } => "tool_rounds_exceeded",
        // A team watching a fleet wants these apart from the round limit:
        // one says the work was long, these say the model was lost.
        Kind::NoProgress { .. } => "no_progress",
        Kind::EmptyAnswer { .. } => "empty_answer",
        Kind::ToolCallCutOff { .. } => "tool_call_cut_off",
        Kind::Configuration { .. }
        | Kind::PricesMissing { .. }
        | Kind::AllowanceNeedsPrice { .. } => "configuration",
        Kind::LaunchFailed { .. } => "launch_failed",
        Kind::PromptFailed { .. } => "prompt_failed",
        Kind::StreamError { .. } => "stream_error",
        Kind::ProviderError { .. } => "provider_error",
        // Not a provider's failure: a person has to sign in again.
        Kind::SignInRequired { .. } => "sign_in_required",
        Kind::RuntimeShutdown => "runtime_shutdown",
        Kind::TurnCancelled => "turn_cancelled",
        Kind::Mcp { .. } => "mcp",
        Kind::Extraction { .. } => "extraction",
        Kind::AllProvidersFailed { .. } => "all_providers_failed",
        // Distinct from every failure above: nothing broke and nothing was
        // spent. A team draining for a deploy needs these separable from real
        // errors, or a clean rollout looks like an incident.
        Kind::TurnsNotAdmitted { .. } => "turns_not_admitted",
        Kind::Checkpoint { .. } => "checkpoint",
        Kind::Clock { .. } => "clock",
    }
}

/// Asks the accountant whether one more request to `provider` may go out.
///
/// Called before every provider dispatch, so a refusal costs nothing beyond
/// the round trip to a local actor. A denial names the scope that has to
/// change; unpriced usage is reported as the configuration problem it is,
/// naming the providers to price and the flag that accepts the blind spot.
async fn check_budget(books: &Books, provider: &str) -> Result<(), ActonAIError> {
    let check = CheckBudget::for_provider(provider);
    let decision = books
        .accountant
        .ask(CheckUnder(check, books.under(provider)))
        .await
        .map_err(|e| {
            ActonAIError::provider_error(format!(
                "could not reach the cost accountant to check the budget: {e}"
            ))
        })?;

    refusal(decision)
}

/// What the budget set aside for one request, kept for as long as somebody
/// waits for its answer.
///
/// Dropped before the request reaches a provider, it tells the accountant to
/// give the money back, since nothing else knows about it. Dropped later, it
/// says that the request is over: answered, cancelled, or cut short because
/// the runtime stopped, when no provider is left to say so. A ledger goes by
/// the provider's word from the hand-over on.
pub(crate) struct Hold {
    books: Books,
    key: String,
    handed_over: bool,
}

impl Hold {
    /// The request has been handed to a provider, which now answers for it.
    pub(crate) fn handed_over(&mut self) {
        self.handed_over = true;
    }
}

impl Drop for Hold {
    fn drop(&mut self) {
        let key = std::mem::take(&mut self.key);
        if self.handed_over {
            self.books.soon_over(key);
        } else {
            tell::soon_while_running(&self.books.accountant, ReleaseBudget { key });
        }
    }
}

/// Asks the accountant to let one request go and to set its estimated
/// worst-case cost aside first.
///
/// Called for every request to a provider, once the request and its
/// correlation id exist. With a ledger the answer arrives only after the
/// hold is on disk. Pass the returned [`Hold`] to the dispatch.
///
/// With `room` the request waits its turn while others on their way could
/// use up what is left under a cap. Without, it is refused then.
pub(crate) async fn reserve_budget(
    books: &Books,
    provider: &str,
    model: &str,
    request: &LLMRequest,
    room: Option<&RoomWait>,
) -> Result<Hold, ActonAIError> {
    // Made before asking, so a caller that leaves while the answer is on
    // its way still gives the hold back.
    let hold = Hold {
        books: books.clone(),
        key: request.correlation_id.to_string(),
        handed_over: false,
    };
    // The relay is this runtime's own, and stops only with it.
    let up_to_date = books.up_to_date().await;
    up_to_date.map_err(|_| ActonAIError::runtime_shutdown())?;
    let reservation = ReserveBudget {
        provider: provider.to_owned(),
        model: model.to_owned(),
        key: request.correlation_id.to_string(),
        input_tokens: input_token_estimate(request),
    };
    let under = books.under(provider);
    let answer = if let Some(room) = room {
        let answer = room.ask(&books.accountant, reservation, under).await;
        if matches!(answer, Err(AskError::NoReply)) {
            // The accountant stopped, and with it everything that waited.
            return Err(ActonAIError::runtime_shutdown());
        }
        answer
    } else {
        books.accountant.ask(ReserveUnder(reservation, under)).await
    };
    let decision = answer.map_err(|e| {
        ActonAIError::provider_error(format!(
            "could not reach the cost accountant to reserve the budget: {e}"
        ))
    })?;
    refusal(decision)?;
    Ok(hold)
}

/// Estimates a request's input tokens from its size, on the high side.
///
/// One token for every three bytes of the request as JSON: its messages,
/// its tools and its sampling settings, which is where a response schema
/// travels. Ordinary text runs nearer four bytes a token and the JSON adds
/// its own, so this overstates most requests. It is an estimate: text made
/// mostly of digits, symbols or some scripts can run to more tokens.
pub(crate) fn input_token_estimate(request: &LLMRequest) -> u64 {
    u64::try_from(request_bytes(request).div_ceil(3)).unwrap_or(u64::MAX)
}

/// Estimates the input tokens to count for a request whose provider
/// reported no usage.
///
/// The rule of [`input_token_estimate`], except for images. An image
/// travels in the request as base64, so by its bytes a picture of one
/// megabyte would count as some 450,000 tokens. That is only strict for a
/// worst case set aside and given back. Here the figure is counted for
/// good, so each image counts as
/// [`DEFAULT_IMAGE_TOKENS`](acton_llm::DEFAULT_IMAGE_TOKENS), the
/// runtime's own estimate for one.
pub(crate) fn counted_input_estimate(request: &LLMRequest) -> u64 {
    let mut image_bytes = 0usize;
    let mut images = 0u64;
    for image in request
        .messages
        .iter()
        .flat_map(|message| message.content.images())
    {
        image_bytes += serde_json::to_vec(image).map_or(0, |json| json.len());
        images += 1;
    }
    let text_bytes = request_bytes(request).saturating_sub(image_bytes);
    let per_image = u64::try_from(acton_llm::DEFAULT_IMAGE_TOKENS).unwrap_or(u64::MAX);
    u64::try_from(text_bytes.div_ceil(3))
        .unwrap_or(u64::MAX)
        .saturating_add(images.saturating_mul(per_image))
}

/// The size of a request as JSON, in bytes: its messages, its tools and its
/// sampling settings.
fn request_bytes(request: &LLMRequest) -> usize {
    let messages = serde_json::to_vec(&request.messages).map_or(0, |json| json.len());
    let tools = request
        .tools
        .as_ref()
        .and_then(|tools| serde_json::to_vec(tools).ok())
        .map_or(0, |json| json.len());
    let sampling = request
        .sampling
        .as_ref()
        .and_then(|sampling| serde_json::to_vec(sampling).ok())
        .map_or(0, |json| json.len());
    messages + tools + sampling
}

/// Turns a refusal from the accountant into the error a caller sees.
fn refusal(decision: BudgetDecision) -> Result<(), ActonAIError> {
    match decision {
        BudgetDecision::Allowed => Ok(()),
        BudgetDecision::WouldExceed {
            scope,
            limit_microusd,
            committed_microusd,
            request_microusd,
        } => Err(ActonAIError::new(
            crate::error::ActonAIErrorKind::BudgetWouldBeExceeded {
                scope,
                limit_microusd,
                committed_microusd,
                request_microusd,
            },
        )),
        BudgetDecision::Denied {
            scope,
            limit_microusd,
            spent_microusd,
        } => Err(ActonAIError::budget_exceeded(
            scope,
            limit_microusd,
            spent_microusd,
        )),
        BudgetDecision::TokensSpent {
            provider,
            limit_tokens,
            spent_tokens,
        } => Err(ActonAIError::new(
            crate::error::ActonAIErrorKind::TokenCapReached {
                provider,
                limit_tokens,
                spent_tokens,
            },
        )),
        BudgetDecision::TokensWouldExceed {
            provider,
            limit_tokens,
            committed_tokens,
            request_tokens,
        } => Err(ActonAIError::new(
            crate::error::ActonAIErrorKind::TokenCapWouldBeExceeded {
                provider,
                limit_tokens,
                committed_tokens,
                request_tokens,
            },
        )),
        // The one cap that providers share is the ChatGPT sign-in's.
        BudgetDecision::SharedTokensSpent {
            limit_tokens,
            spent_tokens,
            ..
        } => Err(ActonAIError::new(
            crate::error::ActonAIErrorKind::SignInTokenCapReached {
                limit_tokens,
                spent_tokens,
            },
        )),
        BudgetDecision::SharedTokensWouldExceed {
            limit_tokens,
            committed_tokens,
            request_tokens,
            ..
        } => Err(ActonAIError::new(
            crate::error::ActonAIErrorKind::SignInTokenCapWouldBeExceeded {
                limit_tokens,
                committed_tokens,
                request_tokens,
            },
        )),
        BudgetDecision::AllowanceSpent { cap, limit, spent } => Err(ActonAIError::new(
            crate::error::ActonAIErrorKind::AllowanceSpent { cap, limit, spent },
        )),
        BudgetDecision::AllowanceNeedsPrice {
            allowance,
            provider,
        } => Err(ActonAIError::new(
            crate::error::ActonAIErrorKind::AllowanceNeedsPrice {
                allowance,
                provider,
            },
        )),
        // Whoever closed it stopped the runtime first.
        BudgetDecision::AllowanceClosed => Err(ActonAIError::runtime_shutdown()),
        BudgetDecision::OthersOnTheirWay(taken) => Err(ActonAIError::new(
            crate::error::ActonAIErrorKind::OthersOnTheirWay(taken),
        )),
        // The launch refuses this for every provider it knows, so these are
        // ones the configuration says nothing about.
        BudgetDecision::Unpriced { providers } => Err(ActonAIError::configuration_with(
            "budget",
            format!(
                "a budget is set but provider(s) {} reported usage with no configured pricing, \
                 so the cap cannot be trusted",
                providers
                    .iter()
                    .map(|name| format!("`{name}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Advice {
                in_file: Some(
                    "Add a table [providers.NAME.pricing] for each, cap them in tokens under \
                     [budget.provider_tokens], or set `allow_unpriced = true` under [budget] to \
                     go on without counting them"
                        .to_string(),
                ),
                in_code: Some(
                    "Give each a price with ActonAIBuilder::pricing(name, ..), cap it with \
                     Budget::provider_tokens(name, tokens), or go on without counting it with \
                     Budget::allow_unpriced()"
                        .to_string(),
                ),
            },
        )),
        BudgetDecision::LedgerUnavailable { ledger, reason } => Err(ActonAIError::configuration(
            "budget.ledger",
            format!(
                "the spend ledger at {ledger} could not be written ({reason}), so spending can \
                 no longer be carried across a restart; no further requests are sent until the \
                 file is writable and the process is restarted"
            ),
        )),
        // `BudgetDecision` can grow. A decision this version does not know
        // is not permission, so the request is refused.
        other => Err(ActonAIError::configuration(
            "budget",
            format!("the accountant refused the request for a reason this version does not know: {other:?}"),
        )),
    }
}

/// What one provider dispatch produced.
///
/// A struct rather than a tuple because `model` is the sixth field and the
/// three `String`/`usize` positions were already easy to transpose.
#[derive(Debug)]
pub(crate) struct RoundResult {
    /// Text accumulated from the round's tokens.
    pub(crate) text: String,
    /// Why the provider stopped.
    pub(crate) stop_reason: StopReason,
    /// How many tokens the caller's stream saw.
    pub(crate) token_count: usize,
    /// Usage the provider reported for the round.
    pub(crate) usage: Usage,
    /// Whether it may have used more than that; see
    /// [`crate::messages::RoundOutcome::Unknown`].
    pub(crate) usage_incomplete: bool,
    /// Tool calls the round emitted.
    pub(crate) tool_calls: Vec<ToolCall>,
    /// The model that actually served the round.
    pub(crate) model: String,
    /// Why the round failed, when re-dispatching it may succeed.
    ///
    /// `Some` only alongside [`StopReason::Error`]; see
    /// [`crate::messages::LLMStreamEnd::transient_error`]. The prompt loop keys its bounded
    /// re-dispatch off this, so a permanent failure is never retried.
    pub(crate) transient_error: Option<String>,
    /// Why the round failed, in words for the caller; see
    /// [`crate::messages::LLMStreamEnd::failure_reason`].
    pub(crate) failure_reason: Option<String>,
    /// What a person can do about it; see
    /// [`crate::messages::LLMStreamEnd::remedy`].
    pub(crate) remedy: Option<crate::remedy::Remedy>,
    /// What the failure was; see
    /// [`crate::messages::LLMStreamEnd::fault`].
    pub(crate) fault: Option<crate::error::ProviderFault>,
    /// Whether the round failed for want of a sign-in; see
    /// [`crate::messages::LLMStreamEnd::sign_in_required`].
    pub(crate) sign_in_required: bool,
    /// Whether the round was refused over the order of its roles; see
    /// [`crate::messages::LLMStreamEnd::user_after_tools_refused`].
    pub(crate) user_after_tools_refused: bool,
    /// Whether the request itself was refused; see
    /// [`crate::messages::LLMStreamEnd::request_refused`].
    pub(crate) request_refused: Option<RequestRefused>,
    /// Reasoning to hand back with the round's calls; see
    /// [`crate::messages::LLMStreamEnd::reasoning_state`].
    pub(crate) reasoning_state: Option<acton_llm::ReasoningState>,
    /// The call that did not parse; see
    /// [`crate::messages::LLMStreamEnd::broken_call`].
    pub(crate) broken_call: Option<acton_llm::BrokenToolCall>,
}

impl RoundResult {
    /// Whether the round used tokens, or may have, that nobody knows of. A
    /// turn's record says the same of it.
    pub(crate) fn is_unreported(&self) -> bool {
        let was_served = self.stop_reason != StopReason::Error || self.broken_call.is_some();
        self.usage_incomplete || (was_served && self.usage.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn without_a_history_the_placeholder_content_is_the_turn() {
        assert_eq!(
            turn_user_content(None, &"what is 2 + 2?".into()),
            "what is 2 + 2?"
        );
    }

    #[test]
    fn with_a_history_the_last_user_message_is_the_turn() {
        let history = vec![
            Message::user("What is Rust?"),
            Message::assistant("A systems language."),
            Message::user("How does ownership work?"),
            Message::assistant("Each value has one owner."),
            Message::user("And borrowing?"),
        ];

        assert_eq!(
            turn_user_content(Some(&history), &Content::new()),
            "And borrowing?"
        );
    }

    #[test]
    fn a_trailing_assistant_message_does_not_hide_the_user_question() {
        let history = vec![
            Message::user("Deploy the fix"),
            Message::assistant("Deploying."),
        ];

        assert_eq!(
            turn_user_content(Some(&history), &Content::new()),
            "Deploy the fix"
        );
    }

    #[test]
    fn an_image_changes_the_fingerprint_text_and_plain_text_does_not() {
        let png = |byte: u8| Image::from_base64("image/png", format!("AAAA{byte}"));
        let text_only = Content::from("describe this");
        assert_eq!(turn_user_content(None, &text_only), "describe this");

        let first = Content::from("describe this").image(png(1));
        let second = Content::from("describe this").image(png(2));
        let first_text = turn_user_content(None, &first).into_owned();
        let second_text = turn_user_content(None, &second).into_owned();
        assert!(first_text.starts_with("describe this\n\u{0}image:"));
        assert_ne!(first_text, second_text);
        assert_eq!(first_text, turn_user_content(None, &first));

        // The history's last user message carries its images too.
        let history = vec![Message::user(first.clone())];
        assert_eq!(
            turn_user_content(Some(&history), &Content::new()),
            first_text
        );
    }

    #[test]
    fn a_history_without_a_user_message_falls_back_to_the_placeholder() {
        let history = vec![Message::system("Be brief."), Message::assistant("Hello.")];

        assert_eq!(turn_user_content(Some(&history), &"seed".into()), "seed");
        assert_eq!(turn_user_content(Some(&[]), &Content::new()), "");
    }

    #[test]
    fn a_refused_turn_gets_its_own_span_outcome() {
        let refused = outcome_for(&ActonAIError::turns_not_admitted(
            crate::introspection::AdmissionState::Paused,
        ));

        // A team draining for a deploy filters on this label. Sharing one with
        // a real failure would make every clean rollout look like an incident.
        assert_eq!(refused, "turns_not_admitted");
        assert_ne!(refused, outcome_for(&ActonAIError::prompt_failed("boom")));
        assert_ne!(
            refused,
            outcome_for(&ActonAIError::provider_error("upstream 500"))
        );
    }

    #[test]
    fn a_draining_refusal_shares_the_paused_outcome() {
        // The two differ for an operator reading `status`, not for a span:
        // both mean "we chose not to start this", and splitting the label
        // would fragment the very query the label exists for.
        assert_eq!(
            outcome_for(&ActonAIError::turns_not_admitted(
                crate::introspection::AdmissionState::Draining
            )),
            outcome_for(&ActonAIError::turns_not_admitted(
                crate::introspection::AdmissionState::Paused
            ))
        );
    }

    #[test]
    fn a_validation_failure_names_the_hallucinated_tool_in_the_correction() {
        let reason = "streaming error: provider reported an error mid-stream: \
                      Tool call validation failed: tool call validation failed: \
                      attempted to call tool 'repo_browser.print_tree' which was \
                      not in request.tools";
        let correction =
            tool_call_correction(reason, 0).expect("a validation failure must correct");
        assert!(
            correction.contains("'repo_browser.print_tree'"),
            "{correction}"
        );
    }

    #[test]
    fn a_schema_violation_carries_the_providers_diagnostic_into_the_correction() {
        let reason = "streaming error: provider reported an error mid-stream: \
                      Tool call validation failed: tool call validation failed: \
                      parameters for tool bash did not match schema: errors: \
                      [`/timeout`: must be <= 600 but found 120000]";
        let correction = tool_call_correction(reason, 0).expect("a schema violation must correct");
        assert!(
            correction.contains("must be <= 600 but found 120000"),
            "the model needs the provider's own diagnostic to fix the call: {correction}"
        );
        assert!(
            !correction.contains("streaming error:"),
            "the transport framing is this side's noise, not feedback: {correction}"
        );
    }

    #[test]
    fn unparseable_arguments_also_get_the_correction() {
        let reason = "streaming error: provider reported an error mid-stream: \
                      Failed to parse tool call arguments as JSON";
        assert!(tool_call_correction(reason, 0).is_some());
    }

    #[test]
    fn a_call_that_was_cut_off_asks_for_a_shorter_one() {
        let reason = "failed to parse API response: tool call `bash` supplied unparseable \
                      arguments: EOF while parsing a string at line 1 column 9750";
        let correction = tool_call_correction(reason, 0).expect("a cut-off call must correct");
        assert!(correction.contains("shorter call"), "{correction}");
        assert!(correction.contains("`bash`"), "{correction}");
        assert!(!correction.contains("API response"), "{correction}");

        let again = tool_call_correction(reason, 1).expect("the second one must, too");
        assert_ne!(again, correction, "the same request would end the same way");
        assert!(again.contains("much shorter"), "{again}");
        assert!(!again.contains("  "), "{again:?}");
    }

    #[test]
    fn what_the_model_is_told_has_no_runs_of_spaces() {
        // A line continuation lost in a string leaves the next line's
        // indentation in the text the model reads.
        assert!(!EMPTY_ANSWER_NUDGE.contains("  "), "{EMPTY_ANSWER_NUDGE:?}");
        assert!(!STRUCTURED_OUTPUT_NUDGE.contains("  "));
        for what in [
            progress::Repeated::Calls,
            progress::Repeated::EditsOfNothing,
        ] {
            let note = progress::repeat_note(what, 2, 4);
            assert!(!note.contains("  "), "{note:?}");
        }
    }

    #[test]
    fn ordinary_transient_failures_get_no_correction() {
        assert!(tool_call_correction("stream read error: connection reset", 0).is_none());
        assert!(
            tool_call_correction("provider reported an error mid-stream: overloaded", 0).is_none()
        );
    }

    #[test]
    fn tool_spec_debug_impl() {
        let spec = ToolSpec {
            definition: ToolDefinition {
                idempotent: false,
                parallel: false,
                name: "test".to_string(),
                description: "Test tool".to_string(),
                input_schema: serde_json::json!({}),
            },
            executor: Arc::new(ClosureToolExecutor {
                func: |_args: serde_json::Value| async { Ok(serde_json::json!({})) },
            }),
            on_result: None,
        };

        let debug = format!("{:?}", spec);
        assert!(debug.contains("test"));
    }

    #[test]
    fn tool_spec_clone() {
        let spec = ToolSpec {
            definition: ToolDefinition {
                idempotent: false,
                parallel: false,
                name: "test".to_string(),
                description: "Test tool".to_string(),
                input_schema: serde_json::json!({}),
            },
            executor: Arc::new(ClosureToolExecutor {
                func: |_args: serde_json::Value| async { Ok(serde_json::json!({})) },
            }),
            on_result: Some(std::sync::Mutex::new(Box::new(|_result| {}))),
        };

        let cloned = spec.clone();
        assert_eq!(cloned.definition.name, "test");
        // Callbacks are not cloned
        assert!(cloned.on_result.is_none());
    }

    #[test]
    fn collected_response_new_creates_correctly() {
        let response = CollectedResponse::new("Hello world".to_string(), StopReason::EndTurn, 2);

        assert_eq!(response.text, "Hello world");
        assert_eq!(response.stop_reason, StopReason::EndTurn);
        assert_eq!(response.token_count, 2);
        assert!(response.tool_calls.is_empty());
    }

    #[test]
    fn collected_response_is_complete() {
        let complete = CollectedResponse::new("test".to_string(), StopReason::EndTurn, 1);
        assert!(complete.is_complete());

        let incomplete = CollectedResponse::new("test".to_string(), StopReason::MaxTokens, 1);
        assert!(!incomplete.is_complete());
    }

    #[test]
    fn collected_response_is_truncated() {
        let truncated = CollectedResponse::new("test".to_string(), StopReason::MaxTokens, 1);
        assert!(truncated.is_truncated());

        let complete = CollectedResponse::new("test".to_string(), StopReason::EndTurn, 1);
        assert!(!complete.is_truncated());
    }
}
