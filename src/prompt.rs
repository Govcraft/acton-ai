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

use crate::accounting::{BudgetDecision, CheckBudget};
use crate::audit::{RecordTurn, RecordTurnDurably, TurnAuditOutcome, TurnRecord};
use crate::checkpoint::{
    plan_from_record, CheckpointRecord, CheckpointSink, ResumePlan, TurnFingerprint, TurnInputs,
};
use crate::error::ActonAIError;
use crate::extract::{ensure_name_is_available, AnswerSpec, StructuredSpec};
use crate::facade::ActonAI;
use crate::llm::{ExtraBody, SamplingParams};
use crate::messages::{
    LLMRequest, Message, MessageRole, StopReason, ToolCall, ToolDefinition, TurnLifecycle, Usage,
};
use crate::stream::{CollectedResponse, ExecutedToolCall, StreamContext};
use crate::tools::ToolError;
use crate::types::{AgentId, CorrelationId, TurnId};
use acton_reactive::prelude::*;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use std::future::Future;
use std::sync::Arc;
use sync_wrapper::SyncWrapper;

mod caller;
mod collector;
mod driver;
mod machine;
mod turn;
use caller::{Answer, Line};
use collector::run_stream_round;
pub(crate) use collector::start_stream_collector;
use driver::TurnDriver;
use machine::{CompactionPass, ToolRound, TurnConfig, TurnMachine, TurnSeed};
pub(crate) use turn::start_turns;
use turn::Prepared;

/// Framework fallback for the agentic tool-call loop.
///
/// Used when neither a `[defaults]` TOML block nor a builder override
/// supplies `max_tool_rounds`. Per-prompt calls to
/// [`PromptBuilder::max_tool_rounds`] still win over this value.
pub const DEFAULT_MAX_TOOL_ROUNDS: usize = 10;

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
fn tool_call_correction(reason: &str) -> Option<String> {
    if !crate::llm::describes_model_tool_fault(reason) {
        return None;
    }

    // The provider's diagnostic, minus the transport framing this side
    // wrapped around it on the way up.
    let detail = reason.rsplit("mid-stream: ").next().unwrap_or(reason);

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

/// Trait for tool execution functions.
///
/// This trait allows both closures and custom executors to be used
/// as tool handlers in the fluent API.
pub trait ToolExecutorFn: Send + Sync {
    /// Executes the tool with the given arguments.
    fn call(&self, args: serde_json::Value) -> ToolFuture;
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
        let definition = ToolDefinition {
            // The Tool trait predates the idempotency flag and offers no way
            // to declare it, so trait-built tools take the conservative
            // default: a crash-recovery resume never re-runs them blindly.
            idempotent: false,
            name: tool.name().to_string(),
            description: tool.description().to_string(),
            input_schema: tool.input_schema(),
        };
        Self {
            definition,
            executor: Arc::new(TraitToolExecutor { tool }),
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
/// Unlike [`BuiltinToolExecutorAdapter`] it honors the executor's own
/// `validate_args` hook: built-ins validate inside `execute`, but an external
/// executor was promised its validator runs first.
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
}

/// The caller's callbacks. Only the caller's own future runs them, so a slow
/// token target never holds up another prompt.
#[derive(Default)]
struct StreamCallbacks {
    on_start: Option<SyncWrapper<StartCallback>>,
    on_token: Option<SyncWrapper<TokenCallback>>,
    on_end: Option<SyncWrapper<EndCallback>>,
    token_target: Option<ActorHandle>,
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
    /// The user's prompt content
    user_content: String,
    /// Optional system prompt
    system_prompt: Option<String>,
    /// Optional conversation history (replaces user_content when set)
    conversation_history: Option<Vec<Message>>,
    /// Callbacks and token target shared across this prompt's rounds.
    callbacks: StreamCallbacks,
    /// Registered tools with inline executors
    tools: Vec<ToolSpec>,
    /// Maximum tool execution rounds (default: 10)
    max_tool_rounds: usize,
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
}

impl PromptBuilder {
    /// Creates a new prompt builder with the given content.
    ///
    /// This is called internally by `ActonAI::prompt()`.
    #[must_use]
    pub(crate) fn new(runtime: ActonAI, user_content: String) -> Self {
        let max_tool_rounds = runtime.default_max_tool_rounds();
        Self {
            runtime,
            user_content,
            system_prompt: None,
            conversation_history: None,
            callbacks: StreamCallbacks::default(),
            tools: Vec::new(),
            max_tool_rounds,
            provider_name: None,
            sampling: None,
            structured: None,
            conversation_id: None,
            checkpoint: CheckpointSink::disabled(),
            resume_seed: None,
            turn_id: None,
            context_sources: Vec::new(),
        }
    }

    /// Returns the current `max_tool_rounds` value that will be enforced.
    #[must_use]
    pub fn current_max_tool_rounds(&self) -> usize {
        self.max_tool_rounds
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
        let definition = ToolDefinition {
            idempotent: false,
            name: name.into(),
            description: description.into(),
            input_schema,
        };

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
    /// let calculator = ToolDefinition {
    ///     name: "calculator".to_string(),
    ///     description: "Evaluates math expressions".to_string(),
    ///     input_schema: json!({
    ///         "type": "object",
    ///         "properties": {
    ///             "expression": { "type": "string" }
    ///         },
    ///     }),
    /// };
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
        let definition = ToolDefinition {
            idempotent: false,
            name: tool.name().to_string(),
            description: tool.description().to_string(),
            input_schema: tool.input_schema(),
        };

        self.tools.push(ToolSpec {
            definition,
            executor: Arc::new(TraitToolExecutor { tool }),
            on_result: None,
        });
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
    /// let calculator = ToolDefinition {
    ///     name: "calculator".to_string(),
    ///     description: "Evaluates math expressions".to_string(),
    ///     input_schema: json!({
    ///         "type": "object",
    ///         "properties": {
    ///             "expression": { "type": "string" }
    ///         },
    ///     }),
    /// };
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

    /// Requests schema-constrained output from a compatible endpoint.
    #[must_use]
    pub fn response_format(mut self, format: crate::llm::ResponseFormat) -> Self {
        self.sampling
            .get_or_insert_with(SamplingParams::default)
            .response_format = Some(format);
        self
    }

    /// Sets reasoning effort for an OpenAI-compatible endpoint.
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
    /// [`TurnLifecycle`] event, every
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
        self.register_builtins(None)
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
    async fn run_turn(mut self) -> Result<Answer, ActonAIError> {
        let callbacks = std::mem::take(&mut self.callbacks);
        let (line, listener) = caller::connect(callbacks, &mut self.tools);
        let turns = self.runtime.inner.turns.clone();
        turn::start_turn(&turns, self, line).await?;
        listener.listen().await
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
            conversation_history,
            // Still with the caller.
            callbacks: _,
            tools,
            max_tool_rounds,
            provider_name,
            sampling,
            structured,
            conversation_id,
            checkpoint,
            resume_seed,
            // Already resolved into the `turn_id` parameter, because the turn
            // announced itself before getting here.
            turn_id: _,
            context_sources: _,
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
        let accountant = runtime.budget_accountant().cloned();
        let policy = runtime.tool_policy().cloned();
        // Summaries go to the provider the turn itself uses, under the same
        // budget.
        let compaction = CompactionGate::resolve(
            &runtime,
            provider_handle.clone(),
            billed_provider.clone(),
            accountant.clone(),
        );

        // What this turn is actually about, for the checkpoint fingerprint.
        // Resolved before the history is moved into `messages`: with a
        // history, `user_content` is the empty placeholder `continue_with`
        // passed and the real question is the history's last user message.
        let fingerprint_content =
            turn_user_content(conversation_history.as_deref(), &user_content).to_string();

        // Build the initial messages
        let mut messages = Vec::new();
        if let Some(ref system) = system_prompt {
            messages.push(Message::system(system));
        }

        // Use conversation history if provided, otherwise use user_content
        if let Some(history) = conversation_history {
            messages.extend(history);
        } else {
            messages.push(Message::user(&user_content));
        }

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
            let handle = runtime.provider_handle_named(name).ok_or_else(|| {
                ActonAIError::configuration(
                    format!("providers.{billed_provider}.failover"),
                    format!("failover target '{name}' is not a running provider"),
                )
            })?;
            candidates.push((name.clone(), handle));
        }

        let machine = TurnMachine::new(
            TurnConfig {
                providers: candidates.iter().map(|(name, _)| name.clone()).collect(),
                max_rounds: max_tool_rounds,
                structured,
                has_caller_tools,
                idempotent_tools: tools
                    .iter()
                    .filter(|spec| spec.definition.idempotent)
                    .map(|spec| spec.definition.name.clone())
                    .collect(),
                window: runtime.context_window().cloned(),
                compacts: compaction.is_some(),
                checkpointed: checkpoint.is_enabled(),
            },
            seed,
        );
        let driver = TurnDriver {
            audit: runtime
                .audit()
                .map(|(handle, config)| (handle.clone(), config.clone())),
            runtime,
            turn,
            turn_id,
            conversation_id,
            candidates,
            accountant,
            policy,
            compaction,
            checkpoint,
            fingerprint: checkpoint_fingerprint,
            line,
            tools,
            tool_definitions,
            sampling,
            counts: crate::policy::TurnCounts::new(),
            resumed,
        };
        Ok(Prepared::Ready(Box::new(machine), Box::new(driver)))
    }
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
fn turn_user_content<'a>(history: Option<&'a [Message]>, user_content: &'a str) -> &'a str {
    history
        .and_then(|messages| {
            messages
                .iter()
                .rev()
                .find(|message| message.role == MessageRole::User)
        })
        .map_or(user_content, |message| message.content.as_str())
}

#[derive(Debug, Clone)]
struct TurnAuditContext {
    audit: Option<(ActorHandle, crate::audit::AuditConfig)>,
    correlation_id: CorrelationId,
    conversation_id: Option<crate::types::ConversationId>,
    turn_id: TurnId,
    prompt_size_bytes: u64,
    provider: String,
    model: String,
    context_sources: Vec<crate::audit::ContextSource>,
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
            timestamp: chrono::Utc::now().to_rfc3339(),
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
    config: crate::memory::CompactionConfig,
    /// The turn's own provider, which also writes the summaries.
    provider: ActorHandle,
    /// The name the summarization spend is billed under.
    provider_name: String,
    /// The budget gate, when one is configured: a summary costs money too.
    accountant: Option<ActorHandle>,
    /// Latched on the first failed or refused summarization. A provider that
    /// cannot summarize now is unlikely to summarize on the very next round,
    /// and without the latch every remaining round of the turn would pay for
    /// — and wait on — another doomed attempt.
    stalled: bool,
}

impl CompactionGate {
    /// Builds the gate, or `None` when this runtime does not compact.
    fn resolve(
        runtime: &ActonAI,
        provider: ActorHandle,
        provider_name: String,
        accountant: Option<ActorHandle>,
    ) -> Option<Self> {
        let config = *runtime.compaction()?;
        // No window means no budget to measure against, so a policy alone is
        // inert rather than an error: `without_context_window` is an explicit
        // choice to ship the whole history.
        let window = runtime.context_window()?.clone();
        Some(Self {
            window,
            config,
            provider,
            provider_name,
            accountant,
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
    ) -> CompactionPass {
        let mut pass = CompactionPass::default();
        if self.stalled {
            return pass;
        }
        let Some(plan) = crate::memory::plan_compaction(&self.window, &self.config, messages)
        else {
            return pass;
        };

        // The summary is a paid request, so it faces the same budget gate as
        // the rounds it exists to protect. A refusal stalls the gate rather
        // than erroring the turn: the caller's own dispatch will run the same
        // check and produce the caller-facing answer.
        if let Some(ref accountant) = self.accountant {
            if let Err(error) = check_budget(accountant, &self.provider_name).await {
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
        };

        pass.dispatched = true;
        let round = match run_stream_round(collector, &self.provider, request, turn_id, None).await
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

        tracing::info!(
            messages_before = outcome.messages_before,
            messages_after = outcome.messages_after,
            messages_elided = outcome.messages_elided,
            tokens_before = outcome.tokens_before,
            tokens_after = outcome.tokens_after,
            max_tokens = self.window.config().max_tokens,
            "compacted conversation history to stay within the context window",
        );

        let record = crate::memory::CompactionRecord {
            summary,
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
        Kind::BudgetExceeded { .. } => "budget_exceeded",
        Kind::Configuration { .. } => "configuration",
        Kind::LaunchFailed { .. } => "launch_failed",
        Kind::PromptFailed { .. } => "prompt_failed",
        Kind::StreamError { .. } => "stream_error",
        Kind::ProviderError { .. } => "provider_error",
        Kind::RuntimeShutdown => "runtime_shutdown",
        Kind::Mcp { .. } => "mcp",
        Kind::Extraction { .. } => "extraction",
        Kind::AllProvidersFailed { .. } => "all_providers_failed",
        // Distinct from every failure above: nothing broke and nothing was
        // spent. A team draining for a deploy needs these separable from real
        // errors, or a clean rollout looks like an incident.
        Kind::TurnsNotAdmitted { .. } => "turns_not_admitted",
        Kind::Checkpoint { .. } => "checkpoint",
    }
}

/// Asks the accountant whether one more request to `provider` may go out.
///
/// Called before every provider dispatch, so a refusal costs nothing beyond
/// the round trip to a local actor. A denial names the scope that has to
/// change; unpriced usage is reported as the configuration problem it is,
/// naming the providers to price and the flag that accepts the blind spot.
async fn check_budget(accountant: &ActorHandle, provider: &str) -> Result<(), ActonAIError> {
    let decision = accountant
        .ask(CheckBudget::for_provider(provider))
        .await
        .map_err(|e| {
            ActonAIError::provider_error(format!(
                "could not reach the cost accountant to check the budget: {e}"
            ))
        })?;

    match decision {
        BudgetDecision::Allowed => Ok(()),
        BudgetDecision::Denied {
            scope,
            limit_microusd,
            spent_microusd,
        } => Err(ActonAIError::budget_exceeded(
            scope,
            limit_microusd,
            spent_microusd,
        )),
        BudgetDecision::Unpriced { providers } => Err(ActonAIError::configuration(
            "budget",
            format!(
                "a budget is set but provider(s) {} reported usage with no configured pricing, \
                 so the cap cannot be trusted; add [providers.<name>.pricing] for them, or \
                 accept the blind spot with Budget::allow_unpriced() / `allow_unpriced = true` \
                 under [budget]",
                providers
                    .iter()
                    .map(|name| format!("`{name}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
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
}

/// Render a successful tool result as a single-line preview for the
/// [`LLMStreamToolResult`] broadcast. Picks a salient string field when the
/// payload is a JSON object (`output`, `stdout`, `content`, `text`,
/// `result`), otherwise falls back to a compact JSON rendering. Newlines
/// are flattened so the preview stays on one line; oversized strings are
/// truncated with an ellipsis.
fn summarize_tool_value(value: &serde_json::Value, max: usize) -> String {
    if let Some(obj) = value.as_object() {
        for key in ["output", "stdout", "content", "text", "result"] {
            if let Some(v) = obj.get(key).and_then(|v| v.as_str()) {
                return flatten_and_truncate(v, max);
            }
        }
    }
    if let Some(s) = value.as_str() {
        return flatten_and_truncate(s, max);
    }
    let rendered = serde_json::to_string(value).unwrap_or_else(|_| "<result>".to_string());
    flatten_and_truncate(&rendered, max)
}

/// Render a tool error message as a compact single-line preview.
fn summarize_error(msg: &str, max: usize) -> String {
    flatten_and_truncate(msg, max)
}

fn flatten_and_truncate(s: &str, max: usize) -> String {
    let flat: String = s.chars().map(|c| if c == '\n' { ' ' } else { c }).collect();
    if flat.chars().count() <= max {
        flat
    } else {
        let cut: String = flat.chars().take(max).collect();
        format!("{cut}…")
    }
}

/// What happened to one tool call, in the form the next round needs it.
///
/// The loop cannot use a plain `Result` here because refusal is a third
/// thing: not a value the tool returned, and not a failure it suffered. The
/// model is told about all three, but in different words.
#[derive(Debug)]
enum ToolOutcome {
    /// The tool ran, successfully or not.
    Ran(Result<serde_json::Value, ToolError>),
    /// The gate refused the call, with the text the model reads.
    Refused(String),
}

impl ToolOutcome {
    /// The string that goes back to the model as this call's tool result.
    fn as_tool_result(&self) -> String {
        match self {
            Self::Ran(Ok(value)) => serde_json::to_string(value).unwrap_or_default(),
            Self::Ran(Err(error)) => format!("Error: {error}"),
            Self::Refused(feedback) => feedback.clone(),
        }
    }
}

/// Everything one tool call needs that does not change between calls.
///
/// Assembled per call from borrows the round loop already holds; nothing here
/// is cloned. It exists so [`Self::run`] can carry the whole gate → execute →
/// record sequence without adding eight more locals to a loop body that is
/// already long.
struct ToolStep<'a> {
    /// The provider actor, used only as a broadcast source.
    provider_handle: &'a ActorHandle,
    /// The turn's span, parent of this call's tool span.
    turn: &'a crate::telemetry::spans::TurnSpan,
    /// The turn being served.
    turn_id: &'a TurnId,
    /// The correlation ID of the round that asked for this call.
    correlation_id: &'a CorrelationId,
    /// The conversation this turn belongs to, when it belongs to one.
    conversation_id: Option<&'a crate::types::ConversationId>,
    /// Where the caller hears the call's result.
    line: &'a Line,
    /// The gate, when one is configured.
    policy: Option<&'a crate::policy::ToolPolicy>,
    /// The audit log and its settings, when a trail is configured.
    audit: Option<&'a (ActorHandle, crate::audit::AuditConfig)>,
    /// Whether the call runs inside a turn resumed from a checkpoint.
    ///
    /// Stamped onto the audit entry, so the trail distinguishes a first-run
    /// execution from one performed by a restarted process picking up an
    /// interrupted turn.
    resumed: bool,
}

impl ToolStep<'_> {
    /// Gates one tool call, runs it if admitted, and records what happened.
    ///
    /// Returns the outcome the round loop feeds back to the model and the
    /// record it keeps for the caller. Every path through this function
    /// produces both — a refused call and a failed call are as reportable as
    /// a successful one, and an audit trail with holes in it is not evidence
    /// of anything.
    async fn run(
        &self,
        tools: &[ToolSpec],
        counts: &mut crate::policy::TurnCounts,
        tool_call: &ToolCall,
    ) -> (ToolOutcome, ExecutedToolCall) {
        let started = std::time::Instant::now();

        // The bracket opens before the gate is consulted, so a call the gate
        // goes on to refuse is announced exactly like one that runs. This is
        // the doctrine `TurnLifecycle` documents: a consumer mapping these
        // onto a protocol where a result may only follow an announced call
        // must never have to synthesize a start it never saw. The cost is
        // that a refused tool appears in an observer's status line for as
        // long as the gate deliberates, which is the honest picture — the
        // call was proposed, and something had to decide about it.
        self.start_tool(tool_call).await;

        // The strict trail's guard comes before the policy: a call the trail
        // cannot record is refused whatever the policy would have said, and
        // the refusal itself goes through the same recording path so the
        // attempt is in the trail — or, if the trail is what failed, in the
        // failure count.
        if let Some((reason, decided_by)) = self.audit_guard(tools, tool_call).await {
            return self.refuse(tool_call, &reason, decided_by, started).await;
        }

        let gate = self.decide(tool_call, counts).await;

        let (arguments, decided_by) = match gate {
            crate::policy::GateOutcome::Deny { reason, decided_by } => {
                return self.refuse(tool_call, &reason, decided_by, started).await;
            }
            crate::policy::GateOutcome::Allow {
                arguments,
                decided_by,
            } => (arguments, decided_by),
        };

        // Recorded only once the call is admitted, so a refusal does not
        // consume the very budget it was refused against.
        counts.record(&tool_call.name);

        self.execute(tools, tool_call, arguments, decided_by, started)
            .await
    }

    /// Opens the observation bracket for one call.
    ///
    /// Carries the arguments the *model* proposed, not the ones that will
    /// run: at this point the gate has not been consulted, so a hook has had
    /// no chance to rewrite them and the proposed set is the only one that
    /// exists. What actually ran is the audit trail's business.
    ///
    /// When a trail is configured, the arguments pass through its redactor
    /// first, exactly as the trail's own entries do: this broadcast fans out
    /// to every [`TurnLifecycle`] subscriber's mailbox — the introspection
    /// actor, an embedder's lifecycle forwarder — and those mailboxes are
    /// precisely the places the redaction config promises a secret never
    /// reaches. Publishing raw here would keep the secret out of the audit
    /// file while delivering it to every UI and log downstream of the
    /// broker.
    async fn start_tool(&self, tool_call: &ToolCall) {
        let arguments = match self.audit {
            Some((_, config)) => config.redactor().redact(&tool_call.arguments),
            None => tool_call.arguments.clone(),
        };
        self.provider_handle
            .broadcast(TurnLifecycle::ToolStarted {
                turn_id: self.turn_id.clone(),
                tool_call_id: tool_call.id.clone(),
                tool_name: tool_call.name.clone(),
                arguments,
            })
            .await;
    }

    /// Closes the bracket [`Self::start_tool`] opened, however the call ended.
    ///
    /// Both events carry the same verdict and the same text, so an observer
    /// watching only one of them reaches the same conclusion. Callers settle
    /// `success` and `summary` before calling this, which is what makes that
    /// possible.
    async fn finish_tool(&self, tool_call: &ToolCall, success: bool, summary: String) {
        self.provider_handle
            .broadcast(TurnLifecycle::ToolFinished {
                turn_id: self.turn_id.clone(),
                tool_call_id: tool_call.id.clone(),
                success,
                summary: summary.clone(),
            })
            .await;

        self.provider_handle
            .broadcast(crate::messages::LLMStreamToolResult {
                correlation_id: self.correlation_id.clone(),
                turn_id: self.turn_id.clone(),
                tool_call_id: tool_call.id.clone(),
                tool_name: tool_call.name.clone(),
                success,
                summary,
            })
            .await;
    }

    /// The strict trail's guard: refuses a mutating call the trail can no
    /// longer vouch for.
    ///
    /// `None` — no opinion — unless the trail is configured strict *and* the
    /// tool is not declared idempotent. A tool the loop cannot find is
    /// treated as non-idempotent: not knowing what a call does is no reason
    /// to let it run unrecorded. Otherwise the audit actor is asked for its
    /// health, and both a degraded answer and no answer at all are refusals.
    /// Fail closed: an unreachable writer is exactly the case a strict trail
    /// exists to be strict about.
    ///
    /// This is race-free against the previous call's append because under
    /// strict durability that append was acknowledged — and its outcome
    /// folded into the health — before this call was considered.
    async fn audit_guard(
        &self,
        tools: &[ToolSpec],
        tool_call: &ToolCall,
    ) -> Option<(crate::policy::DenialReason, crate::policy::Decider)> {
        let (handle, config) = self.audit?;
        if !config.is_strict() || tool_is_idempotent(tools, &tool_call.name) {
            return None;
        }

        let reason = match handle.ask(crate::audit::GetAuditHealth).await {
            Ok(health) if health.is_degraded() => crate::policy::DenialReason::AuditDegraded {
                failures: health.failures,
                last_error: health.last_error,
            },
            Ok(_) => return None,
            Err(error) => crate::policy::DenialReason::AuditUnreachable {
                error: error.to_string(),
            },
        };

        Some((reason, crate::policy::Decider::AuditGuard))
    }

    /// Applies the policy, or admits everything when there is none.
    async fn decide(
        &self,
        tool_call: &ToolCall,
        counts: &crate::policy::TurnCounts,
    ) -> crate::policy::GateOutcome {
        let Some(policy) = self.policy else {
            return crate::policy::GateOutcome::Allow {
                arguments: tool_call.arguments.clone(),
                decided_by: crate::policy::Decider::NoPolicy,
            };
        };

        policy
            .decide(
                crate::policy::ToolInvocation {
                    tool_name: tool_call.name.clone(),
                    arguments: tool_call.arguments.clone(),
                    tool_call_id: tool_call.id.clone(),
                    correlation_id: self.correlation_id.clone(),
                    turn_id: self.turn_id.clone(),
                },
                counts,
            )
            .await
    }

    /// Handles a call the gate refused.
    async fn refuse(
        &self,
        tool_call: &ToolCall,
        reason: &crate::policy::DenialReason,
        decided_by: crate::policy::Decider,
        started: std::time::Instant,
    ) -> (ToolOutcome, ExecutedToolCall) {
        tracing::info!(
            tool = %tool_call.name,
            decided_by = %decided_by,
            %reason,
            "tool call refused by policy",
        );

        // Closes the bracket `run` opened before the gate was consulted. A
        // refusal is something an operator watching a chat session needs to
        // see, and `success: false` is exactly what the REPL already renders
        // as a failed call.
        let summary = summarize_error(&reason.to_string(), 200);
        self.finish_tool(tool_call, false, summary).await;

        self.record(
            tool_call,
            &tool_call.arguments,
            crate::audit::AuditOutcome::Denied {
                reason: reason.to_string(),
            },
            crate::audit::AuditDecision::refused(decided_by),
            None,
            started,
        )
        .await;

        // `ExecutedToolCall` has no refusal variant and public fields, so
        // adding one would break every caller that builds it by literal. The
        // caller-facing record says the call did not happen and why; the
        // structured decision lives in the audit entry, which is the artifact
        // that has to be precise about it.
        let executed = ExecutedToolCall::error(
            &tool_call.id,
            &tool_call.name,
            tool_call.arguments.clone(),
            format!("denied by policy: {reason}"),
        );

        (
            ToolOutcome::Refused(crate::policy::denial_feedback(reason)),
            executed,
        )
    }

    /// Runs a call the gate admitted, with the arguments the gate settled on.
    async fn execute(
        &self,
        tools: &[ToolSpec],
        tool_call: &ToolCall,
        arguments: serde_json::Value,
        decided_by: crate::policy::Decider,
        started: std::time::Instant,
    ) -> (ToolOutcome, ExecutedToolCall) {
        // Child of the turn, not of the round: the tool runs after its round
        // has closed, and nesting it under a finished span would misreport
        // when it ran.
        let tool_span = self.turn.tool(&tool_call.name);

        // Kept only when there is a trail to write it to: the entry must
        // describe the call that actually ran, and a hook may have rewritten
        // it into something the model never proposed.
        let recorded_arguments = self.audit.map(|_| arguments.clone());

        let result = execute_tool(tools, tool_call, arguments).await;
        self.line.tool_returned(&tool_call.name, &result).await;

        // Settled before the bracket closes, because `finish_tool` puts the
        // same verdict and the same text on both events it publishes: an
        // observer watching only one of them has to reach the same conclusion
        // as one watching the other.
        let (success, summary) = match &result {
            Ok(value) => (true, summarize_tool_value(value, 200)),
            Err(e) => (false, summarize_error(&e.to_string(), 200)),
        };
        self.finish_tool(tool_call, success, summary.clone()).await;

        let tool_outcome = if result.is_ok() {
            crate::telemetry::metrics::OUTCOME_OK
        } else {
            crate::telemetry::metrics::OUTCOME_ERROR
        };
        crate::telemetry::metrics::record_tool_duration(
            &tool_call.name,
            tool_outcome,
            started.elapsed().as_secs_f64(),
        );
        // Name and outcome only. The arguments and the result are user data
        // of unbounded size and are never recorded — see
        // `crate::telemetry::spans`.
        tool_span.finish(tool_outcome);

        let audit_outcome = match (&result, self.audit) {
            // Summarized from a redacted copy of the result, not the raw one.
            // A tool that echoes part of its input back — and plenty do —
            // would otherwise write into the file the very secret that was
            // stripped out of the arguments one field earlier.
            (Ok(value), Some((_, config))) => crate::audit::AuditOutcome::Success {
                summary: summarize_tool_value(&config.redactor().redact(value), 200),
            },
            (Ok(_), None) => crate::audit::AuditOutcome::Success { summary },
            // An error is prose, not structured data, so key-based redaction
            // has nothing to match on. It is bounded, and it is the tool's own
            // words about its own failure.
            (Err(_), _) => crate::audit::AuditOutcome::Error { message: summary },
        };
        let response_size_bytes = result
            .as_ref()
            .ok()
            .map(|value| u64::try_from(value.to_string().len()).unwrap_or(u64::MAX));
        self.record(
            tool_call,
            recorded_arguments.as_ref().unwrap_or(&tool_call.arguments),
            audit_outcome,
            crate::audit::AuditDecision::approved(decided_by),
            response_size_bytes,
            started,
        )
        .await;

        let executed = match &result {
            Ok(value) => ExecutedToolCall::success(
                &tool_call.id,
                &tool_call.name,
                tool_call.arguments.clone(),
                value.clone(),
            ),
            Err(e) => ExecutedToolCall::error(
                &tool_call.id,
                &tool_call.name,
                tool_call.arguments.clone(),
                e.to_string(),
            ),
        };

        (ToolOutcome::Ran(result), executed)
    }

    /// Writes the settlement's verdict on a call it declined to re-run.
    ///
    /// A started, non-idempotent call from an interrupted round may or may
    /// not have had its effect, and the decision not to run it again is
    /// itself an auditable event. The first attempt crashed before it could
    /// record anything, so without this entry the trail would hold no trace
    /// of a call the response's `tool_calls` reports — on the one path whose
    /// stated purpose is making crash recovery auditable.
    async fn record_uncertain(&self, tool_call: &ToolCall, feedback: &str) {
        self.record(
            tool_call,
            &tool_call.arguments,
            crate::audit::AuditOutcome::Uncertain {
                message: feedback.to_string(),
            },
            crate::audit::AuditDecision::refused(crate::policy::Decider::Settlement),
            None,
            std::time::Instant::now(),
        )
        .await;
    }

    /// Appends one entry to the trail, if a trail is configured.
    ///
    /// Best effort is fire-and-forget by design: the entry is `send`, not
    /// `ask`, so the turn is never blocked waiting on a disk. Ordering still
    /// holds — the audit actor's mailbox is FIFO and its handler is
    /// sequential — which is what the hash chain needs and all it needs.
    ///
    /// Strict is an `ask`: the loop waits for the entry's receipt, so the
    /// record of one call is durable before the next call is considered.
    async fn record(
        &self,
        tool_call: &ToolCall,
        arguments: &serde_json::Value,
        outcome: crate::audit::AuditOutcome,
        decision: crate::audit::AuditDecision,
        response_size_bytes: Option<u64>,
        started: std::time::Instant,
    ) {
        let Some((handle, config)) = self.audit else {
            return;
        };

        let record = crate::audit::InvocationRecord {
            timestamp: chrono::Utc::now().to_rfc3339(),
            correlation_id: self.correlation_id.clone(),
            conversation_id: self.conversation_id.cloned(),
            user: config.user().map(str::to_owned),
            turn_id: self.turn_id.clone(),
            tool_call_id: tool_call.id.clone(),
            tool_name: tool_call.name.clone(),
            // Redacted here, at the boundary, so a secret never reaches the
            // actor's mailbox — let alone its file.
            arguments: config.redactor().redact(arguments),
            outcome,
            decision,
            duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
            response_size_bytes,
            resumed: self.resumed,
        };

        if !config.is_strict() {
            handle
                .send(crate::audit::RecordInvocation::new(record))
                .await;
            return;
        }

        // Strict: wait for the receipt. The entry is on disk — or known not
        // to be — before the loop considers the next call, which is what
        // lets `audit_guard` read the health without racing this append.
        // Enforcement is the guard's job on the next call; here a failure
        // is only logged, because the tool already ran.
        match handle
            .ask(crate::audit::RecordInvocationDurably::new(record))
            .await
        {
            Ok(crate::audit::AppendReceipt::Failed { sequence, error }) => {
                tracing::error!(
                    tool = %tool_call.name,
                    sequence,
                    %error,
                    "the audit entry for this call did not reach the disk",
                );
            }
            Ok(_) => {}
            Err(error) => {
                tracing::error!(
                    tool = %tool_call.name,
                    %error,
                    "the audit log did not acknowledge this call's entry",
                );
            }
        }
    }
}

/// Whether `tool_name` is declared idempotent by the tools offered this
/// round.
///
/// A name the round does not know is *not* idempotent: the loop cannot vouch
/// for what it does not have a definition for.
fn tool_is_idempotent(tools: &[ToolSpec], tool_name: &str) -> bool {
    tools
        .iter()
        .any(|spec| spec.definition.name == tool_name && spec.definition.idempotent)
}

/// Executes a single tool call.
///
/// `arguments` is passed separately rather than read off `tool_call` because
/// an approval hook may rewrite them — the call the model asked for and the
/// call that runs are not always the same, and the difference is exactly what
/// the gate exists to express.
async fn execute_tool(
    tools: &[ToolSpec],
    tool_call: &ToolCall,
    arguments: serde_json::Value,
) -> Result<serde_json::Value, ToolError> {
    let spec = tools
        .iter()
        .find(|spec| spec.definition.name == tool_call.name)
        .ok_or_else(|| ToolError::not_found(&tool_call.name))?;
    spec.executor.call(arguments).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn without_a_history_the_placeholder_content_is_the_turn() {
        assert_eq!(turn_user_content(None, "what is 2 + 2?"), "what is 2 + 2?");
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

        assert_eq!(turn_user_content(Some(&history), ""), "And borrowing?");
    }

    #[test]
    fn a_trailing_assistant_message_does_not_hide_the_user_question() {
        let history = vec![
            Message::user("Deploy the fix"),
            Message::assistant("Deploying."),
        ];

        assert_eq!(turn_user_content(Some(&history), ""), "Deploy the fix");
    }

    #[test]
    fn a_history_without_a_user_message_falls_back_to_the_placeholder() {
        let history = vec![Message::system("Be brief."), Message::assistant("Hello.")];

        assert_eq!(turn_user_content(Some(&history), "seed"), "seed");
        assert_eq!(turn_user_content(Some(&[]), ""), "");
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
        let correction = tool_call_correction(reason).expect("a validation failure must correct");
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
        let correction = tool_call_correction(reason).expect("a schema violation must correct");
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
        assert!(tool_call_correction(reason).is_some());
    }

    #[test]
    fn ordinary_transient_failures_get_no_correction() {
        assert!(tool_call_correction("stream read error: connection reset").is_none());
        assert!(
            tool_call_correction("provider reported an error mid-stream: overloaded").is_none()
        );
    }

    #[test]
    fn tool_spec_debug_impl() {
        let spec = ToolSpec {
            definition: ToolDefinition {
                idempotent: false,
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
