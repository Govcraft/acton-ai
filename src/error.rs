//! Custom error types for the Acton-AI framework.
//!
//! This module contains all error types used throughout the framework.
//! Each error type implements Display, Debug, Clone, PartialEq, Eq, and std::error::Error.
//!
//! No external error crates (anyhow, thiserror, eyre) are used.

use crate::accounting::pricing::Usd;
use crate::accounting::{BudgetScope, CapOn, RoomTaken, WithoutPrice};
use crate::messages::StopReason;
use crate::remedy::Remedy;
use crate::types::AgentId;
use std::fmt;
use std::time::Duration;

/// Errors that can occur in an Agent actor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentError {
    /// The agent that encountered the error, if known
    pub agent_id: Option<AgentId>,
    /// The specific error that occurred
    pub kind: AgentErrorKind,
}

/// Specific agent error types.
///
/// Marked `#[non_exhaustive]` so new failure kinds can be added without
/// breaking downstream `match`es.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum AgentErrorKind {
    /// Agent is not in a valid state for the requested operation
    InvalidState {
        /// Current state
        current: String,
        /// Expected state(s)
        expected: String,
    },
    /// Message processing failed
    ProcessingFailed {
        /// Description of what failed
        reason: String,
    },
    /// LLM request failed
    LLMRequestFailed {
        /// Error from the LLM provider
        reason: String,
    },
    /// Tool execution failed
    ToolExecutionFailed {
        /// Name of the tool
        tool_name: String,
        /// Reason for failure
        reason: String,
    },
    /// Agent is stopping and cannot process new messages
    Stopping,
    /// Configuration error
    InvalidConfig {
        /// Description of what was invalid
        field: String,
        /// Why it was invalid
        reason: String,
    },
    /// The turn answering a prompt failed
    TurnFailed {
        /// What went wrong, as any other prompt would report it
        source: Box<ActonAIError>,
    },
    /// The prompt was cancelled before it was answered
    Cancelled,
}

impl AgentError {
    /// Creates a new AgentError with the given kind.
    #[must_use]
    pub fn new(agent_id: Option<AgentId>, kind: AgentErrorKind) -> Self {
        Self { agent_id, kind }
    }

    /// Creates an invalid state error.
    #[must_use]
    pub fn invalid_state(
        agent_id: Option<AgentId>,
        current: impl Into<String>,
        expected: impl Into<String>,
    ) -> Self {
        Self::new(
            agent_id,
            AgentErrorKind::InvalidState {
                current: current.into(),
                expected: expected.into(),
            },
        )
    }

    /// Creates a processing failed error.
    #[must_use]
    pub fn processing_failed(agent_id: Option<AgentId>, reason: impl Into<String>) -> Self {
        Self::new(
            agent_id,
            AgentErrorKind::ProcessingFailed {
                reason: reason.into(),
            },
        )
    }

    /// Creates an LLM request failed error.
    #[must_use]
    pub fn llm_request_failed(agent_id: Option<AgentId>, reason: impl Into<String>) -> Self {
        Self::new(
            agent_id,
            AgentErrorKind::LLMRequestFailed {
                reason: reason.into(),
            },
        )
    }

    /// Creates a tool execution failed error.
    #[must_use]
    pub fn tool_execution_failed(
        agent_id: Option<AgentId>,
        tool_name: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self::new(
            agent_id,
            AgentErrorKind::ToolExecutionFailed {
                tool_name: tool_name.into(),
                reason: reason.into(),
            },
        )
    }

    /// Creates a stopping error.
    #[must_use]
    pub fn stopping(agent_id: Option<AgentId>) -> Self {
        Self::new(agent_id, AgentErrorKind::Stopping)
    }

    /// Creates an invalid config error.
    #[must_use]
    pub fn invalid_config(
        agent_id: Option<AgentId>,
        field: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self::new(
            agent_id,
            AgentErrorKind::InvalidConfig {
                field: field.into(),
                reason: reason.into(),
            },
        )
    }

    /// Creates a turn failed error.
    #[must_use]
    pub fn turn_failed(agent_id: Option<AgentId>, source: ActonAIError) -> Self {
        Self::new(
            agent_id,
            AgentErrorKind::TurnFailed {
                source: Box::new(source),
            },
        )
    }

    /// Returns true if this error indicates the agent is stopping.
    #[must_use]
    pub fn is_stopping(&self) -> bool {
        matches!(self.kind, AgentErrorKind::Stopping)
    }
}

impl fmt::Display for AgentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(ref id) = self.agent_id {
            write!(f, "agent '{}': ", id)?;
        } else {
            write!(f, "agent error: ")?;
        }

        match &self.kind {
            AgentErrorKind::InvalidState { current, expected } => {
                write!(f, "invalid state '{}'; expected {}", current, expected)
            }
            AgentErrorKind::ProcessingFailed { reason } => {
                write!(f, "message processing failed: {}", reason)
            }
            AgentErrorKind::LLMRequestFailed { reason } => {
                write!(f, "LLM request failed: {}", reason)
            }
            AgentErrorKind::ToolExecutionFailed { tool_name, reason } => {
                write!(f, "tool '{}' execution failed: {}", tool_name, reason)
            }
            AgentErrorKind::Stopping => {
                write!(f, "agent is stopping and cannot process new messages")
            }
            AgentErrorKind::InvalidConfig { field, reason } => {
                write!(f, "invalid configuration for '{}': {}", field, reason)
            }
            AgentErrorKind::TurnFailed { source } => write!(f, "turn failed: {source}"),
            AgentErrorKind::Cancelled => write!(f, "the prompt was cancelled"),
        }
    }
}

impl std::error::Error for AgentError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match &self.kind {
            AgentErrorKind::TurnFailed { source } => Some(source.as_ref()),
            _ => None,
        }
    }
}

// =============================================================================
// ActonAI High-Level API Error
// =============================================================================

/// Errors that can occur when using the high-level ActonAI API.
///
/// This error type covers all operations in the simplified facade API,
/// including launch, prompt execution, and stream handling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActonAIError {
    /// The specific error that occurred
    pub kind: ActonAIErrorKind,
}

/// Specific high-level API error types.
///
/// Marked `#[non_exhaustive]`: new capabilities add new failure kinds (the
/// `Mcp` variant arrived with MCP client support), so downstream `match`es
/// must carry a wildcard arm rather than breaking on every addition.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ActonAIErrorKind {
    /// Configuration error during builder setup
    Configuration {
        /// Description of what was invalid
        field: String,
        /// Why it was invalid
        reason: String,
        /// What to do about it, where `reason` does not say. Read it with
        /// [`ActonAIError::advice`], which covers every kind.
        advice: Advice,
    },
    /// The runtime was not started: a cap in dollars is set, and models
    /// that no cap in tokens counts have no price, so the cap would not see
    /// what they cost.
    ///
    /// [`ActonAIError::is_configuration`] is true for this kind too.
    PricesMissing {
        /// The models that need a price, by the provider's name.
        unpriced: Vec<WithoutPrice>,
        /// The models on a ChatGPT plan, by the provider's name. A plan has
        /// no price, so only a cap in tokens can count them.
        on_plan: Vec<WithoutPrice>,
    },
    /// Failed to launch the runtime
    LaunchFailed {
        /// Reason for the failure
        reason: String,
    },
    /// Prompt execution failed
    PromptFailed {
        /// Reason for the failure
        reason: String,
    },
    /// Stream processing error
    StreamError {
        /// Description of the error
        reason: String,
    },
    /// LLM provider error
    ProviderError {
        /// Error from the LLM provider
        reason: String,
        /// What a person can do about it, where the failure tells. Read it
        /// with [`ActonAIError::remedies`], which covers every kind.
        remedy: Option<Remedy>,
        /// What the failure was, where that decides what to do next. Read it
        /// with [`ActonAIError::left_alone_for`],
        /// [`ActonAIError::had_no_connection`] and
        /// [`ActonAIError::was_refused`], which cover a chain of providers
        /// too.
        fault: Option<ProviderFault>,
    },
    /// The provider needs a sign-in that is missing or has ended, such as a
    /// ChatGPT plan nobody is signed in to. The provider is not failing:
    /// the person has to sign in again, and no retry helps.
    SignInRequired {
        /// The provider that needs it, by its configured name.
        provider: String,
        /// What is in the way, as a sentence.
        reason: String,
    },
    /// Runtime was shut down
    RuntimeShutdown,
    /// The turn was cancelled by a [`CancelTurn`](crate::messages::CancelTurn)
    /// message, or because the actor it reported to had stopped.
    ///
    /// Nothing failed. Whatever the turn had spent is settled, and it is
    /// recorded as interrupted, exactly as when its caller stops waiting.
    TurnCancelled,
    /// An MCP server failed to connect, discover tools, or answer a call.
    ///
    /// Produced by converting a [`McpError`](crate::mcp::McpError); `reason`
    /// carries that error's rendered message.
    Mcp {
        /// The configured name of the MCP server.
        server: String,
        /// Rendered description of the underlying MCP failure.
        reason: String,
    },
    /// Typed structured output could not be produced.
    ///
    /// Raised by [`PromptBuilder::extract`](crate::prompt::PromptBuilder::extract)
    /// when the model never records an answer, when the answers it does
    /// record never deserialize into the target type, or when the target
    /// type's schema cannot be turned into something a provider accepts.
    /// `reason` names which of those happened.
    Extraction {
        /// Rendered description of the extraction failure.
        reason: String,
    },
    /// A configured spending cap was reached, so the request was refused
    /// before it was sent.
    ///
    /// Raised pre-flight by the prompt loop, which means no money was spent
    /// on the refused request. Raise the cap with
    /// [`ActonAIBuilder::budget`](crate::facade::ActonAIBuilder::budget) or
    /// the `[budget]` section of your config file, or start a runtime without
    /// one.
    BudgetExceeded {
        /// Which ceiling was hit — the process-wide total, or one provider.
        scope: BudgetScope,
        /// The ceiling, in integer micro-USD.
        limit_microusd: u64,
        /// Spend in that scope when the request was refused, in micro-USD.
        spent_microusd: u64,
    },
    /// The request could have taken spending past a cap, so it was refused
    /// before it was sent.
    ///
    /// Only raised when the budget keeps a ledger, which sets the most a
    /// request can cost aside before sending it. Nothing is over the cap
    /// yet. [`ActonAIError::is_budget_exceeded`] is true for this kind too.
    BudgetWouldBeExceeded {
        /// Which ceiling the request could cross.
        scope: BudgetScope,
        /// The ceiling, in integer micro-USD.
        limit_microusd: u64,
        /// What is spent in that scope plus what is set aside for requests
        /// that are in flight, in micro-USD.
        committed_microusd: u64,
        /// The most the refused request could have cost, in micro-USD.
        request_microusd: u64,
    },
    /// A provider's token cap is spent, so the request was refused before
    /// it was sent.
    ///
    /// A token cap is what bounds a provider whose usage has no price, such
    /// as a ChatGPT plan. Raise it with
    /// [`Budget::provider_tokens`](crate::accounting::Budget::provider_tokens)
    /// or under `[budget.provider_tokens]` in your config file.
    /// [`ActonAIError::is_budget_exceeded`] is true for this kind too.
    TokenCapReached {
        /// The provider the cap is on.
        provider: String,
        /// The cap, in tokens.
        limit_tokens: u64,
        /// Tokens counted when the request was refused.
        spent_tokens: u64,
    },
    /// The request could have taken a provider past its token cap, so it
    /// was refused before it was sent.
    ///
    /// Only raised when the budget keeps a ledger. Nothing is over the cap
    /// yet. [`ActonAIError::is_budget_exceeded`] is true for this kind too.
    TokenCapWouldBeExceeded {
        /// The provider the cap is on.
        provider: String,
        /// The cap, in tokens.
        limit_tokens: u64,
        /// Tokens counted plus those set aside for requests in flight.
        committed_tokens: u64,
        /// The most the refused request could have used.
        request_tokens: u64,
    },
    /// The token cap on the ChatGPT sign-in is spent, by all the providers
    /// that use it together, so the request was refused before it was sent.
    ///
    /// Raise it with
    /// [`Budget::chatgpt_tokens`](crate::accounting::Budget::chatgpt_tokens)
    /// or `chatgpt_tokens` under `[budget]` in your config file.
    /// [`ActonAIError::is_budget_exceeded`] is true for this kind too.
    SignInTokenCapReached {
        /// The cap, in tokens.
        limit_tokens: u64,
        /// Tokens counted when the request was refused.
        spent_tokens: u64,
    },
    /// The request could have taken the providers that use the ChatGPT
    /// sign-in past the token cap on it, so it was refused before it was
    /// sent.
    ///
    /// Only raised when the budget keeps a ledger. Nothing is over the cap
    /// yet. [`ActonAIError::is_budget_exceeded`] is true for this kind too.
    SignInTokenCapWouldBeExceeded {
        /// The cap, in tokens.
        limit_tokens: u64,
        /// Tokens counted plus those set aside for requests in flight.
        committed_tokens: u64,
        /// The most the refused request could have used.
        request_tokens: u64,
    },
    /// Other requests on their way could use up what is left under a cap, so
    /// the request was refused before it was sent.
    ///
    /// Only raised when the budget keeps no ledger. The cap is not reached,
    /// and the request can go out once the others have ended: a request that
    /// is alone on its way is never refused for what it could cost. A program
    /// that sends several at a time can let them wait instead, with
    /// [`PromptBuilder::wait_for_room`](crate::prompt::PromptBuilder::wait_for_room).
    /// [`ActonAIError::is_budget_exceeded`] is true for this kind too.
    OthersOnTheirWay(RoomTaken),
    /// What a part of the work may use is used up, such as a task of a
    /// [project](crate::projects::work), so the request was refused before
    /// it was sent.
    ///
    /// The caps of the configuration are not the reason. Whoever has the
    /// work in hand raises the limit.
    /// [`ActonAIError::is_budget_exceeded`] is true for this kind too.
    AllowanceSpent {
        /// Whose limit it is, as a person calls it, and what it is counted
        /// in.
        cap: CapOn,
        /// The limit.
        limit: u64,
        /// What is spent of it.
        spent: u64,
    },
    /// A part of the work has a limit in dollars alone, and the provider has
    /// no price, so the limit would not see what it costs. The request was
    /// refused before it was sent.
    AllowanceNeedsPrice {
        /// Whose limit it is, as a person calls it.
        allowance: String,
        /// The provider.
        provider: String,
    },
    /// The turn used every tool round it was allowed and the model still
    /// had not finished.
    ///
    /// The model was working, so this is a result of the run rather than a
    /// fault in what it ran on. Raise the limit with
    /// [`PromptBuilder::max_tool_rounds`](crate::prompt::PromptBuilder::max_tool_rounds).
    ToolRoundsExceeded {
        /// The number of rounds the turn was allowed.
        limit: usize,
    },
    /// The turn was stopped because it kept repeating itself: the same tool
    /// calls with the same arguments, and the same results every time.
    ///
    /// With the default limit the model had been told, in the results of
    /// those calls, that nothing was changing, and carried on. Stopping here
    /// saves the rounds the turn had left, which it would have spent the
    /// same way. It is a result of the run, like
    /// [`ToolRoundsExceeded`](Self::ToolRoundsExceeded), and not a fault in
    /// what it ran on. Set the limit with
    /// [`PromptBuilder::max_repeated_rounds`](crate::prompt::PromptBuilder::max_repeated_rounds).
    NoProgress {
        /// How many rounds in a row repeated an earlier one.
        repeated_rounds: usize,
    },
    /// The model ended its turn with an empty reply, and did so again each
    /// time it was asked to answer.
    ///
    /// Nothing failed on the way: the provider answered, with no text and no
    /// tool call. A turn that says nothing has not answered, so it is not
    /// reported as one that completed.
    EmptyAnswer {
        /// Why the provider said the last empty reply stopped.
        stop_reason: StopReason,
        /// How many times the model was asked to answer after an empty reply.
        nudges: u32,
    },
    /// The model's reply ended in the middle of a tool call, and did so
    /// again each time it was asked for a shorter one.
    ///
    /// That is what a token limit does that is too low for the calls the
    /// model has to make, and then raising `max_tokens` helps. A model can
    /// also break off by itself.
    ToolCallCutOff {
        /// How many replies in a row were cut off.
        replies: u32,
        /// Whether the provider said that the last one had reached its token
        /// limit. `false` also when it did not say why the reply ended.
        reached_limit: bool,
    },
    /// Every provider in a failover chain was unusable, so the round could
    /// not be dispatched anywhere.
    ///
    /// Raised only when a chain is configured. Each attempt is recorded in
    /// order with the reason it was passed over — an open circuit, a spending
    /// cap, or the failure it returned — because with a chain in play "the
    /// request failed" is never the whole story.
    AllProvidersFailed {
        /// Each candidate in chain order, paired with why it did not serve.
        attempts: Vec<ProviderAttempt>,
    },
    /// The runtime is paused or draining, so the turn was refused before it
    /// started.
    ///
    /// Nothing was sent and nothing was spent. Turns already running are
    /// unaffected — pausing closes the door, it does not empty the room — so
    /// this is a transient condition a caller may retry after a `resume`.
    ///
    /// `Draining` is the terminal case: a draining runtime is on its way down
    /// and will not start accepting again.
    TurnsNotAdmitted {
        /// What the gate was set to when the turn was refused.
        state: crate::introspection::AdmissionState,
    },
    /// A turn's checkpoint could not be read, written, or resumed from.
    ///
    /// Raised by the prompt loop only when a checkpoint was configured. It
    /// covers both the storage failures (the memory store did not answer, the
    /// write was refused) and the planner's refusals (the turn's inputs
    /// changed, the round budget is spent, the record came from another
    /// build). A refused resume is deliberately an error rather than a silent
    /// fresh start: discarding saved progress without saying so is the outcome
    /// a checkpoint exists to prevent.
    Checkpoint {
        /// The checkpoint concerned, when one was named.
        checkpoint_id: Option<crate::types::CheckpointId>,
        /// What went wrong, already rendered.
        reason: String,
    },
    /// The clock refused a tick or a replay, or could not reach its journal.
    Clock {
        /// The clock's own error.
        error: crate::clock::ClockError,
    },
}

/// What a provider's failure was, where that decides what to do next.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ProviderFault {
    /// It was sent nothing. It had failed several times in a row and is
    /// [left alone](crate::llm::CircuitBreakerConfig) for this long still.
    LeftAlone(Duration),
    /// It was sent nothing. No connection to it could be made.
    NoConnection,
    /// It works, and refused this request: it does not know the model or the
    /// key, say, or the conversation is too long for it. Also when its
    /// settings don't fit together, so that no request could be made.
    Refused,
}

impl ProviderFault {
    /// Whether the provider was sent nothing. What was asked of it has cost
    /// nothing there and can be asked again.
    #[must_use]
    pub const fn sent_nothing(self) -> bool {
        matches!(self, Self::LeftAlone(_) | Self::NoConnection)
    }
}

/// One provider's turn in a failover chain, and how it ended.
///
/// Carried by [`ActonAIErrorKind::AllProvidersFailed`], which is only raised
/// once every entry has one of these.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ProviderAttempt {
    /// The configured provider name.
    pub provider: String,
    /// Why this provider did not serve the round.
    pub reason: String,
    /// What a person can do about it, where the failure tells.
    pub remedy: Option<Remedy>,
    /// What this provider's failure was, where that decides what to do next.
    /// One that was [sent nothing](ProviderFault::sent_nothing) is named only
    /// when the turn had sent nothing to anyone before.
    pub fault: Option<ProviderFault>,
}

impl ProviderAttempt {
    /// Records that `provider` did not serve, for `reason`.
    #[must_use]
    pub fn new(provider: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            provider: provider.into(),
            reason: reason.into(),
            remedy: None,
            fault: None,
        }
    }
}

impl fmt::Display for ProviderAttempt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "`{}`: {}", self.provider, self.reason)
    }
}

/// What kind of failure an error is, as a script needs to know it.
///
/// A harness that runs a job many times has to tell a run that failed
/// because of the agent from one that failed because of what it ran on. The
/// class decides the exit code of the `acton-ai` command, is named in its
/// `--json` error, and is the kind of a failed trial of an evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FailureClass {
    /// Not one of the others.
    Runtime,
    /// The audit trail's hash chain does not verify.
    AuditChainBroken,
    /// The configuration or the request is wrong.
    Configuration,
    /// The model provider could not be reached or failed.
    Provider,
    /// The run was stopped at a limit it was given.
    LimitReached,
    /// The model finished without an answer: an empty reply, or not the
    /// structured answer asked for.
    NoAnswer,
    /// An evaluation ran and its answers did not meet the bar.
    EvalFailed,
    /// The run was stopped because the model kept repeating itself.
    NoProgress,
    /// A person has to sign in with ChatGPT first.
    SignInRequired,
    /// A signal, such as Ctrl+C, ended the run. It holds the exit code: 128
    /// and the signal's number.
    Interrupted(i32),
}

impl FailureClass {
    /// Its name, as in `limit_reached`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Runtime => "runtime",
            Self::AuditChainBroken => "audit_chain_broken",
            Self::Configuration => "configuration",
            Self::Provider => "provider",
            Self::LimitReached => "limit_reached",
            Self::NoAnswer => "no_answer",
            Self::EvalFailed => "eval_failed",
            Self::NoProgress => "no_progress",
            Self::SignInRequired => "sign_in_required",
            Self::Interrupted(_) => "interrupted",
        }
    }
}

impl ActonAIError {
    /// Creates a new ActonAIError with the given kind.
    #[must_use]
    pub fn new(kind: ActonAIErrorKind) -> Self {
        Self { kind }
    }

    /// Creates a configuration error.
    #[must_use]
    pub fn configuration(field: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::new(ActonAIErrorKind::Configuration {
            field: field.into(),
            reason: reason.into(),
            advice: Advice::default(),
        })
    }

    /// Creates a configuration error whose `reason` says only what is
    /// wrong, with what to do about it apart.
    #[must_use]
    pub fn configuration_with(
        field: impl Into<String>,
        reason: impl Into<String>,
        advice: Advice,
    ) -> Self {
        Self::new(ActonAIErrorKind::Configuration {
            field: field.into(),
            reason: reason.into(),
            advice,
        })
    }

    /// Creates a launch failed error.
    #[must_use]
    pub fn launch_failed(reason: impl Into<String>) -> Self {
        Self::new(ActonAIErrorKind::LaunchFailed {
            reason: reason.into(),
        })
    }

    /// Creates a prompt failed error.
    #[must_use]
    pub fn prompt_failed(reason: impl Into<String>) -> Self {
        Self::new(ActonAIErrorKind::PromptFailed {
            reason: reason.into(),
        })
    }

    /// Creates a stream error.
    #[must_use]
    pub fn stream_error(reason: impl Into<String>) -> Self {
        Self::new(ActonAIErrorKind::StreamError {
            reason: reason.into(),
        })
    }

    /// Creates a provider error.
    #[must_use]
    pub fn provider_error(reason: impl Into<String>) -> Self {
        Self::new(ActonAIErrorKind::ProviderError {
            reason: reason.into(),
            remedy: None,
            fault: None,
        })
    }

    /// Says what a person can do about a provider's error. Any other kind
    /// tells that by itself, and is left as it is.
    #[must_use]
    pub(crate) fn with_remedy(mut self, step: impl Into<Option<Remedy>>) -> Self {
        if let ActonAIErrorKind::ProviderError { remedy, .. } = &mut self.kind {
            *remedy = step.into();
        }
        self
    }

    /// Says what the provider's failure was.
    #[must_use]
    pub(crate) fn with_fault(mut self, why: Option<ProviderFault>) -> Self {
        if let ActonAIErrorKind::ProviderError { fault, .. } = &mut self.kind {
            *fault = why;
        }
        self
    }

    /// Whether the turn sent nothing because no connection to its provider
    /// could be made.
    ///
    /// Like a provider that is [left alone](Self::left_alone_for), this cost
    /// nothing and ran no tool, so the turn can be made again as if it had
    /// never been. `false` for a turn that had sent a request before. In a
    /// chain no provider was reached: there was no connection to one at
    /// least, and the others were left alone.
    ///
    /// It can last: a wrong address looks the same as a server that starts
    /// again. So make such a turn again only a few times.
    #[must_use]
    pub fn had_no_connection(&self) -> bool {
        match &self.kind {
            ActonAIErrorKind::ProviderError { fault, .. } => {
                *fault == Some(ProviderFault::NoConnection)
            }
            ActonAIErrorKind::AllProvidersFailed { attempts } => {
                let mut why = attempts.iter().map(|it| it.fault);
                why.clone()
                    .all(|it| it.is_some_and(ProviderFault::sent_nothing))
                    && why.any(|it| it == Some(ProviderFault::NoConnection))
            }
            _ => false,
        }
    }

    /// Whether nothing was sent to a model, so that the turn cost nothing:
    /// its provider [was left alone](Self::left_alone_for), or
    /// [could not be connected to](Self::had_no_connection).
    #[must_use]
    pub fn sent_nothing(&self) -> bool {
        self.left_alone_for().is_some() || self.had_no_connection()
    }

    /// Whether the provider works and refused what the turn asked of it.
    ///
    /// It does not know the model, the key was refused or has no credit, a
    /// setting is not one it takes, or the conversation is too long. The same
    /// turn would be refused again, until that is changed. `false` for a
    /// server that fails, a connection that is lost and a rate limit. In a
    /// chain every provider refused.
    #[must_use]
    pub fn was_refused(&self) -> bool {
        match &self.kind {
            ActonAIErrorKind::SignInRequired { .. } => true,
            ActonAIErrorKind::ProviderError { fault, .. } => *fault == Some(ProviderFault::Refused),
            ActonAIErrorKind::AllProvidersFailed { attempts } => attempts
                .iter()
                .all(|it| it.fault == Some(ProviderFault::Refused)),
            _ => false,
        }
    }

    /// How long until a provider takes requests again, when that is all that
    /// kept the turn from beginning.
    ///
    /// A provider that failed several times in a row is left alone for a
    /// while: see [`CircuitBreakerConfig`](crate::llm::CircuitBreakerConfig).
    /// A turn that meets this with its first request has sent nothing, spent
    /// nothing and run no tool, so it can be made again as if it had never
    /// been. `None` for every other failure, and for a turn that had sent a
    /// request before. In a chain of providers all of them were left alone,
    /// and this is the shortest time.
    #[must_use]
    pub fn left_alone_for(&self) -> Option<Duration> {
        let left_alone = |why| match why {
            Some(ProviderFault::LeftAlone(time)) => Some(time),
            Some(ProviderFault::NoConnection | ProviderFault::Refused) | None => None,
        };
        match &self.kind {
            ActonAIErrorKind::ProviderError { fault, .. } => left_alone(*fault),
            ActonAIErrorKind::AllProvidersFailed { attempts } => {
                let times: Option<Vec<Duration>> =
                    attempts.iter().map(|it| left_alone(it.fault)).collect();
                times?.into_iter().min()
            }
            _ => None,
        }
    }

    /// Creates the error for a provider whose sign-in is missing or has
    /// ended.
    #[must_use]
    pub fn sign_in_required(provider: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::new(ActonAIErrorKind::SignInRequired {
            provider: provider.into(),
            reason: reason.into(),
        })
    }

    /// Whether a person has to sign in again before this can succeed.
    #[must_use]
    pub fn is_sign_in_required(&self) -> bool {
        matches!(self.kind, ActonAIErrorKind::SignInRequired { .. })
    }

    /// Creates a runtime shutdown error.
    #[must_use]
    pub fn runtime_shutdown() -> Self {
        Self::new(ActonAIErrorKind::RuntimeShutdown)
    }

    /// Creates the error a cancelled turn ends with.
    #[must_use]
    pub fn turn_cancelled() -> Self {
        Self::new(ActonAIErrorKind::TurnCancelled)
    }

    /// Creates an MCP error naming the server it concerns.
    #[must_use]
    pub fn mcp(server: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::new(ActonAIErrorKind::Mcp {
            server: server.into(),
            reason: reason.into(),
        })
    }

    /// Creates a structured-output extraction error.
    ///
    /// `reason` should name the failure class up front — validation
    /// exhausted, the model never called the tool, or schema generation —
    /// because that is what tells the caller whether to fix the prompt, the
    /// type, or the model choice.
    #[must_use]
    pub fn extraction(reason: impl Into<String>) -> Self {
        Self::new(ActonAIErrorKind::Extraction {
            reason: reason.into(),
        })
    }

    /// Creates a budget-exceeded error.
    ///
    /// ```rust
    /// use acton_ai::prelude::{ActonAIError, BudgetScope};
    ///
    /// let err = ActonAIError::budget_exceeded(BudgetScope::Total, 5_000_000, 5_200_000);
    ///
    /// assert!(err.is_budget_exceeded());
    /// assert!(err.to_string().contains("$5.0000"));
    /// ```
    #[must_use]
    pub fn budget_exceeded(scope: BudgetScope, limit_microusd: u64, spent_microusd: u64) -> Self {
        Self::new(ActonAIErrorKind::BudgetExceeded {
            scope,
            limit_microusd,
            spent_microusd,
        })
    }

    /// Creates the error for a turn that ran out of tool rounds.
    ///
    /// ```rust
    /// use acton_ai::prelude::ActonAIError;
    ///
    /// let err = ActonAIError::tool_rounds_exceeded(10);
    ///
    /// assert!(err.is_tool_rounds_exceeded());
    /// assert!(err.to_string().contains("stopped after 10 rounds of tool calls"));
    /// ```
    #[must_use]
    pub fn tool_rounds_exceeded(limit: usize) -> Self {
        Self::new(ActonAIErrorKind::ToolRoundsExceeded { limit })
    }

    /// Creates the error for a turn stopped because it kept repeating itself.
    ///
    /// ```rust
    /// use acton_ai::prelude::ActonAIError;
    ///
    /// let err = ActonAIError::no_progress(6);
    ///
    /// assert!(err.is_no_progress());
    /// assert!(err.to_string().contains("6 rounds in a row"));
    /// ```
    #[must_use]
    pub fn no_progress(repeated_rounds: usize) -> Self {
        Self::new(ActonAIErrorKind::NoProgress { repeated_rounds })
    }

    /// Creates the error for a turn that ended with an empty reply.
    ///
    /// ```rust
    /// use acton_ai::prelude::{ActonAIError, StopReason};
    ///
    /// let err = ActonAIError::empty_answer(StopReason::EndTurn, 2);
    ///
    /// assert!(err.is_empty_answer());
    /// assert!(err.to_string().contains("empty reply"));
    /// ```
    #[must_use]
    pub fn empty_answer(stop_reason: StopReason, nudges: u32) -> Self {
        Self::new(ActonAIErrorKind::EmptyAnswer {
            stop_reason,
            nudges,
        })
    }

    /// Creates the error for replies that were cut off in the middle of a
    /// tool call.
    ///
    /// ```rust
    /// use acton_ai::prelude::ActonAIError;
    ///
    /// let err = ActonAIError::tool_call_cut_off(3, true);
    ///
    /// assert!(err.is_tool_call_cut_off());
    /// assert!(err.to_string().contains("max_tokens"));
    /// ```
    #[must_use]
    pub fn tool_call_cut_off(replies: u32, reached_limit: bool) -> Self {
        Self::new(ActonAIErrorKind::ToolCallCutOff {
            replies,
            reached_limit,
        })
    }

    /// Creates an all-providers-failed error from the attempts, in chain order.
    ///
    /// ```rust
    /// use acton_ai::prelude::{ActonAIError, ProviderAttempt};
    ///
    /// let err = ActonAIError::all_providers_failed(vec![
    ///     ProviderAttempt::new("primary", "circuit open for another 27s"),
    ///     ProviderAttempt::new("backup", "HTTP 500"),
    /// ]);
    ///
    /// assert!(err.is_all_providers_failed());
    /// // Every candidate is named, so the chain can be diagnosed from the
    /// // error alone.
    /// assert!(err.to_string().contains("`primary`"));
    /// assert!(err.to_string().contains("`backup`"));
    /// ```
    #[must_use]
    pub fn all_providers_failed(attempts: Vec<ProviderAttempt>) -> Self {
        Self::new(ActonAIErrorKind::AllProvidersFailed { attempts })
    }

    /// Creates the error a paused or draining runtime refuses new turns with.
    ///
    /// ```rust
    /// use acton_ai::introspection::AdmissionState;
    /// use acton_ai::prelude::ActonAIError;
    ///
    /// let err = ActonAIError::turns_not_admitted(AdmissionState::Paused);
    ///
    /// assert!(err.is_turns_not_admitted());
    /// // The way back out is in the message, both ways of saying it.
    /// assert!(err.to_string().contains("acton-ai resume"));
    /// ```
    #[must_use]
    pub fn turns_not_admitted(state: crate::introspection::AdmissionState) -> Self {
        Self::new(ActonAIErrorKind::TurnsNotAdmitted { state })
    }

    /// Creates a checkpoint error naming the checkpoint it concerns.
    #[must_use]
    pub fn checkpoint(id: crate::types::CheckpointId, reason: impl Into<String>) -> Self {
        Self::new(ActonAIErrorKind::Checkpoint {
            checkpoint_id: Some(id),
            reason: reason.into(),
        })
    }

    /// Creates a checkpoint error raised before any particular checkpoint was
    /// identified.
    #[must_use]
    pub fn checkpoint_without_id(reason: impl Into<String>) -> Self {
        Self::new(ActonAIErrorKind::Checkpoint {
            checkpoint_id: None,
            reason: reason.into(),
        })
    }

    /// Creates a clock error.
    #[must_use]
    pub fn clock(error: crate::clock::ClockError) -> Self {
        Self::new(ActonAIErrorKind::Clock { error })
    }

    /// Returns true if the clock refused a tick or a replay.
    #[must_use]
    pub fn is_clock(&self) -> bool {
        matches!(self.kind, ActonAIErrorKind::Clock { .. })
    }

    /// Returns true if this error concerns a turn checkpoint.
    #[must_use]
    pub fn is_checkpoint(&self) -> bool {
        matches!(self.kind, ActonAIErrorKind::Checkpoint { .. })
    }

    /// Returns true if this error indicates a configuration problem.
    #[must_use]
    pub fn is_configuration(&self) -> bool {
        matches!(
            self.kind,
            ActonAIErrorKind::Configuration { .. } | ActonAIErrorKind::PricesMissing { .. }
        )
    }

    /// Returns true if this error indicates the runtime was shut down.
    #[must_use]
    pub fn is_runtime_shutdown(&self) -> bool {
        matches!(self.kind, ActonAIErrorKind::RuntimeShutdown)
    }

    /// Returns true if the turn was cancelled on request, which is not a
    /// failure and is usually not worth showing as one.
    #[must_use]
    pub fn is_turn_cancelled(&self) -> bool {
        matches!(self.kind, ActonAIErrorKind::TurnCancelled)
    }

    /// Returns true if a spending cap refused this request.
    ///
    /// The check that produces it is pre-flight, so nothing was spent on the
    /// refused request.
    #[must_use]
    pub fn is_budget_exceeded(&self) -> bool {
        matches!(
            self.kind,
            ActonAIErrorKind::BudgetExceeded { .. }
                | ActonAIErrorKind::BudgetWouldBeExceeded { .. }
                | ActonAIErrorKind::TokenCapReached { .. }
                | ActonAIErrorKind::TokenCapWouldBeExceeded { .. }
                | ActonAIErrorKind::SignInTokenCapReached { .. }
                | ActonAIErrorKind::SignInTokenCapWouldBeExceeded { .. }
                | ActonAIErrorKind::AllowanceSpent { .. }
                | ActonAIErrorKind::OthersOnTheirWay(_)
        )
    }

    /// What kind of failure this is.
    #[must_use]
    pub fn class(&self) -> FailureClass {
        use ActonAIErrorKind as Kind;
        match &self.kind {
            Kind::Configuration { .. }
            | Kind::PricesMissing { .. }
            | Kind::AllowanceNeedsPrice { .. } => FailureClass::Configuration,
            Kind::SignInRequired { .. } => FailureClass::SignInRequired,
            Kind::ProviderError { .. }
            | Kind::StreamError { .. }
            | Kind::AllProvidersFailed { .. } => FailureClass::Provider,
            Kind::BudgetExceeded { .. }
            | Kind::BudgetWouldBeExceeded { .. }
            | Kind::TokenCapReached { .. }
            | Kind::TokenCapWouldBeExceeded { .. }
            | Kind::SignInTokenCapReached { .. }
            | Kind::SignInTokenCapWouldBeExceeded { .. }
            | Kind::AllowanceSpent { .. }
            | Kind::OthersOnTheirWay(_)
            | Kind::ToolRoundsExceeded { .. }
            | Kind::ToolCallCutOff {
                reached_limit: true,
                ..
            } => FailureClass::LimitReached,
            Kind::NoProgress { .. } => FailureClass::NoProgress,
            Kind::Extraction { .. } | Kind::EmptyAnswer { .. } | Kind::ToolCallCutOff { .. } => {
                FailureClass::NoAnswer
            }
            _ => FailureClass::Runtime,
        }
    }

    /// The setting that holds the cap a refused request ran into, as the
    /// steps of its key in the configuration, or `None` for any other
    /// error. A program finds the setting in its list of settings with it
    /// and offers to change it. The amounts are in `kind`.
    ///
    /// ```rust
    /// use acton_ai::prelude::{ActonAIError, BudgetScope};
    ///
    /// let err = ActonAIError::budget_exceeded(BudgetScope::Total, 5_000_000, 5_200_000);
    /// assert_eq!(err.cap_setting().unwrap(), ["budget", "total_usd"]);
    /// assert!(ActonAIError::tool_rounds_exceeded(10).cap_setting().is_none());
    /// ```
    #[must_use]
    pub fn cap_setting(&self) -> Option<Vec<String>> {
        use ActonAIErrorKind as Kind;
        let (section, name) = match &self.kind {
            Kind::BudgetExceeded { scope, .. }
            | Kind::BudgetWouldBeExceeded { scope, .. }
            | Kind::OthersOnTheirWay(RoomTaken {
                cap: CapOn::Dollars(scope),
                ..
            }) => {
                match scope {
                    BudgetScope::Total => ("total_usd", None),
                    BudgetScope::Provider(name) => ("providers", Some(name)),
                    // No cap in dollars is shared.
                    _ => return None,
                }
            }
            Kind::TokenCapReached { provider, .. }
            | Kind::TokenCapWouldBeExceeded { provider, .. }
            | Kind::OthersOnTheirWay(RoomTaken {
                cap: CapOn::Tokens(provider),
                ..
            }) => ("provider_tokens", Some(provider)),
            Kind::SignInTokenCapReached { .. }
            | Kind::SignInTokenCapWouldBeExceeded { .. }
            | Kind::OthersOnTheirWay(RoomTaken {
                cap: CapOn::SharedTokens(_),
                ..
            }) => ("chatgpt_tokens", None),
            _ => return None,
        };
        let key = ["budget", section].map(String::from).into_iter();
        Some(key.chain(name.cloned()).collect())
    }

    /// What a person can do about a cap.
    fn about_the_cap(&self) -> Option<Advice> {
        use ActonAIErrorKind as Kind;
        let key = crate::config::written_key(&self.cap_setting()?);
        let or_lower = match &self.kind {
            Kind::BudgetWouldBeExceeded { .. } => {
                ", or lower the provider's `max_tokens` so that a request can cost less"
            }
            Kind::TokenCapWouldBeExceeded { .. } | Kind::SignInTokenCapWouldBeExceeded { .. } => {
                ", or lower the provider's `max_tokens` so that a request can use fewer"
            }
            _ => "",
        };
        if matches!(self.kind, Kind::OthersOnTheirWay(_)) {
            // Waiting is enough here, so it comes first.
            let again = "Send it again when the others have ended. To send more at once, \
                         lower the provider's `max_tokens` or raise the cap";
            return Some(Advice {
                in_file: Some(format!(
                    "{again}, which is `{key}` in the configuration file"
                )),
                in_code: Some(format!("{again} given to ActonAIBuilder::budget(..)")),
            });
        }
        Some(Advice {
            in_file: Some(format!(
                "Raise the cap, which is `{key}` in the configuration file{or_lower}"
            )),
            in_code: Some(format!(
                "Raise the cap given to ActonAIBuilder::budget(..){or_lower}"
            )),
        })
    }

    /// What went wrong, without what to do about it.
    ///
    /// The error's own text is this and the advice for the configuration
    /// file. A front end that words the advice itself, or shows a button for
    /// it, shows this and reads [`advice`](Self::advice) or
    /// [`remedies`](Self::remedies).
    #[must_use]
    pub fn problem(&self) -> String {
        struct Problem<'a>(&'a ActonAIError);
        impl fmt::Display for Problem<'_> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.0.write_problem(f)
            }
        }
        Problem(self).to_string()
    }

    /// What to do about it, for a person with a configuration file and for
    /// a program's own code, each on its own.
    ///
    /// Both are `None` for an error whose text holds all there is to say.
    ///
    /// ```rust
    /// use acton_ai::prelude::{ActonAIError, BudgetScope};
    ///
    /// let error = ActonAIError::budget_exceeded(BudgetScope::Total, 5_000_000, 5_200_000);
    /// let advice = error.advice();
    /// assert!(advice.in_file.unwrap().contains("budget.total_usd"));
    /// assert!(advice.in_code.unwrap().contains("ActonAIBuilder::budget"));
    /// assert!(!error.to_string().contains("ActonAIBuilder"));
    /// ```
    #[must_use]
    pub fn advice(&self) -> Advice {
        match &self.kind {
            ActonAIErrorKind::Configuration { advice, .. } => advice.clone(),
            ActonAIErrorKind::PricesMissing { unpriced, on_plan } => {
                crate::accounting::unpriced::advice(unpriced, on_plan)
            }
            ActonAIErrorKind::TurnsNotAdmitted { .. } => Advice {
                in_file: None,
                in_code: Some("Resume with ActonAI::resume() in the process itself".to_string()),
            },
            _ => self.about_the_cap().unwrap_or_default(),
        }
    }

    /// Returns true if the turn ran out of tool rounds before the model
    /// finished.
    #[must_use]
    pub fn is_tool_rounds_exceeded(&self) -> bool {
        matches!(self.kind, ActonAIErrorKind::ToolRoundsExceeded { .. })
    }

    /// Returns true if the turn was stopped because it kept repeating the
    /// same tool calls with the same results.
    #[must_use]
    pub fn is_no_progress(&self) -> bool {
        matches!(self.kind, ActonAIErrorKind::NoProgress { .. })
    }

    /// Returns true if the model ended its turn with an empty reply, even
    /// after being asked to answer.
    #[must_use]
    pub fn is_empty_answer(&self) -> bool {
        matches!(self.kind, ActonAIErrorKind::EmptyAnswer { .. })
    }

    /// Returns true if the model's replies kept being cut off in the middle
    /// of a tool call.
    #[must_use]
    pub fn is_tool_call_cut_off(&self) -> bool {
        matches!(self.kind, ActonAIErrorKind::ToolCallCutOff { .. })
    }

    /// Returns true if a failover chain was exhausted without a dispatch.
    ///
    /// Only ever true when a chain is configured; a single-provider runtime
    /// reports the provider's own failure instead.
    #[must_use]
    pub fn is_all_providers_failed(&self) -> bool {
        matches!(self.kind, ActonAIErrorKind::AllProvidersFailed { .. })
    }

    /// Returns true if a paused or draining runtime refused this turn.
    ///
    /// Nothing was sent and nothing was spent, so a caller that retries after
    /// a `resume` loses nothing by having tried.
    #[must_use]
    pub fn is_turns_not_admitted(&self) -> bool {
        matches!(self.kind, ActonAIErrorKind::TurnsNotAdmitted { .. })
    }

    /// The per-provider attempts behind an
    /// [`ActonAIErrorKind::AllProvidersFailed`], in chain order.
    ///
    /// `None` for every other kind, so callers can branch on it without
    /// matching the kind themselves.
    #[must_use]
    pub fn provider_attempts(&self) -> Option<&[ProviderAttempt]> {
        match &self.kind {
            ActonAIErrorKind::AllProvidersFailed { attempts } => Some(attempts),
            _ => None,
        }
    }
}

/// What to do about an error, in words, for two kinds of reader.
///
/// Read it with [`ActonAIError::advice`]. The error's own text holds the
/// advice for the file and never the one for code.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Advice {
    /// For a person whose program reads a configuration file: which keys to
    /// write there.
    pub in_file: Option<String>,
    /// For the person who writes the program: which functions to call.
    pub in_code: Option<String>,
}

impl fmt::Display for ActonAIError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write_problem(f)?;
        match self.advice().in_file {
            Some(advice) => write!(f, ". {advice}"),
            None => Ok(()),
        }
    }
}

/// What a cap is on, as a person calls it.
fn whose(cap: &CapOn) -> String {
    match cap {
        CapOn::Dollars(scope) => scope.to_string(),
        CapOn::Tokens(provider) => format!("provider `{provider}`"),
        CapOn::AllowanceDollars(name) | CapOn::AllowanceTokens(name) => name.clone(),
        // The one cap that providers share is the ChatGPT sign-in's.
        _ => "the ChatGPT sign-in".to_string(),
    }
}

const fn is_in_dollars(cap: &CapOn) -> bool {
    matches!(cap, CapOn::Dollars(_) | CapOn::AllowanceDollars(_))
}

/// Says why a request does not fit beside those on their way.
fn write_room_taken(f: &mut fmt::Formatter<'_>, taken: &RoomTaken) -> fmt::Result {
    let whose = whose(&taken.cap);
    write!(
        f,
        "other requests on their way could use up what is left under the cap for {whose}: "
    )?;
    if is_in_dollars(&taken.cap) {
        write!(
            f,
            "{} is spent, they could cost up to {} and this request up to {}, against a {} cap",
            Usd::from_microusd(taken.spent),
            Usd::from_microusd(taken.on_their_way),
            Usd::from_microusd(taken.request),
            Usd::from_microusd(taken.limit),
        )?;
    } else {
        write!(
            f,
            "{} tokens are used, they could use up to {} and this request up to {}, against a \
             cap of {}",
            taken.spent, taken.on_their_way, taken.request, taken.limit,
        )?;
    }
    write!(f, "; the request was refused before it was sent")
}

impl ActonAIError {
    fn write_problem(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            ActonAIErrorKind::Configuration { field, reason, .. } => {
                write!(f, "configuration error for '{}': {}", field, reason)
            }
            ActonAIErrorKind::PricesMissing { unpriced, on_plan } => write!(
                f,
                "configuration error for 'budget': {}",
                crate::accounting::unpriced::problem(unpriced, on_plan)
            ),
            ActonAIErrorKind::LaunchFailed { reason } => {
                write!(f, "failed to launch runtime: {}", reason)
            }
            ActonAIErrorKind::PromptFailed { reason } => {
                write!(f, "prompt execution failed: {}", reason)
            }
            ActonAIErrorKind::StreamError { reason } => {
                write!(f, "stream error: {}", reason)
            }
            ActonAIErrorKind::ProviderError { reason, .. } => {
                write!(f, "LLM provider error: {}", reason)
            }
            ActonAIErrorKind::SignInRequired { provider, reason } => {
                write!(f, "provider '{provider}': {reason}")
            }
            ActonAIErrorKind::RuntimeShutdown => {
                write!(f, "runtime has been shut down")
            }
            ActonAIErrorKind::TurnCancelled => {
                write!(f, "the turn was cancelled")
            }
            ActonAIErrorKind::Mcp { server, reason } => {
                write!(f, "MCP server '{server}': {reason}")
            }
            ActonAIErrorKind::Extraction { reason } => {
                write!(f, "structured output extraction failed: {reason}")
            }
            ActonAIErrorKind::BudgetExceeded {
                scope,
                limit_microusd,
                spent_microusd,
            } => {
                write!(
                    f,
                    "budget exceeded for {scope}: {} spent against a {} cap; the request \
                     was refused before it was sent",
                    Usd::from_microusd(*spent_microusd),
                    Usd::from_microusd(*limit_microusd),
                )
            }
            ActonAIErrorKind::BudgetWouldBeExceeded {
                scope,
                limit_microusd,
                committed_microusd,
                request_microusd,
            } => {
                write!(
                    f,
                    "budget would be exceeded for {scope}: {} is spent or set aside for \
                     requests in flight, and this request could cost up to {}, against a \
                     {} cap; the request was refused before it was sent",
                    Usd::from_microusd(*committed_microusd),
                    Usd::from_microusd(*request_microusd),
                    Usd::from_microusd(*limit_microusd),
                )
            }
            ActonAIErrorKind::TokenCapReached {
                provider,
                limit_tokens,
                spent_tokens,
            } => {
                write!(
                    f,
                    "token cap reached for provider `{provider}`: {spent_tokens} tokens used \
                     against a cap of {limit_tokens}; the request was refused before it was \
                     sent",
                )
            }
            ActonAIErrorKind::SignInTokenCapReached {
                limit_tokens,
                spent_tokens,
            } => {
                write!(
                    f,
                    "token cap reached for the ChatGPT sign-in: {spent_tokens} tokens used by \
                     the providers on it, against a cap of {limit_tokens}; the request was \
                     refused before it was sent",
                )
            }
            ActonAIErrorKind::SignInTokenCapWouldBeExceeded {
                limit_tokens,
                committed_tokens,
                request_tokens,
            } => {
                write!(
                    f,
                    "token cap would be exceeded for the ChatGPT sign-in: {committed_tokens} \
                     tokens are used or set aside for requests in flight by the providers on \
                     it, and this request could use up to {request_tokens}, against a cap of \
                     {limit_tokens}; the request was refused before it was sent",
                )
            }
            ActonAIErrorKind::TokenCapWouldBeExceeded {
                provider,
                limit_tokens,
                committed_tokens,
                request_tokens,
            } => {
                write!(
                    f,
                    "token cap would be exceeded for provider `{provider}`: {committed_tokens} \
                     tokens are used or set aside for requests in flight, and this request \
                     could use up to {request_tokens}, against a cap of {limit_tokens}; the \
                     request was refused before it was sent",
                )
            }
            ActonAIErrorKind::AllowanceSpent { cap, limit, spent } => {
                let whose = whose(cap);
                write!(f, "the spending limit of {whose} is reached: ")?;
                if is_in_dollars(cap) {
                    let (spent, limit) = (Usd::from_microusd(*spent), Usd::from_microusd(*limit));
                    write!(f, "{spent} of {limit} is spent")?;
                } else {
                    write!(f, "{spent} of {limit} tokens are used")?;
                }
                write!(f, "; the request was refused before it was sent")
            }
            ActonAIErrorKind::AllowanceNeedsPrice {
                allowance,
                provider,
            } => write!(
                f,
                "the spending limit of {allowance} is in dollars, and the provider '{provider}' has \
                 no price, so the limit would not see what it costs. Give the provider a price, \
                 or set a limit in tokens too"
            ),
            ActonAIErrorKind::OthersOnTheirWay(taken) => write_room_taken(f, taken),
            ActonAIErrorKind::ToolRoundsExceeded { limit } => {
                write!(
                    f,
                    "the run was stopped after {limit} rounds of tool calls, the most that \
                     `max_tool_rounds` lets one turn take"
                )
            }
            ActonAIErrorKind::NoProgress { repeated_rounds } => {
                write!(
                    f,
                    "the run was stopped because it was making no progress: the model \
                     repeated tool calls that changed nothing and told it nothing new, \
                     {repeated_rounds} rounds in a row"
                )
            }
            ActonAIErrorKind::EmptyAnswer {
                stop_reason,
                nudges,
            } => {
                write!(f, "the model ended its turn with an empty reply")?;
                match nudges {
                    0 => {}
                    1 => write!(f, ", and again after being asked to answer")?,
                    n => write!(
                        f,
                        ", and again each of the {n} times it was asked to answer"
                    )?,
                }
                if *stop_reason == StopReason::MaxTokens {
                    write!(
                        f,
                        "; the reply reached its length limit before any answer was \
                         written, so raise the provider's max_tokens"
                    )?;
                }
                Ok(())
            }
            ActonAIErrorKind::ToolCallCutOff {
                replies,
                reached_limit: false,
            } => write!(
                f,
                "the model's reply ended in the middle of a tool call, {replies} times in a \
                 row, so the call never ran; a low max_tokens is the usual cause"
            ),
            ActonAIErrorKind::ToolCallCutOff {
                replies,
                reached_limit: true,
            } => write!(
                f,
                "the model's reply reached its token limit in the middle of a tool call, \
                 {replies} times in a row, so the call never ran; raise max_tokens"
            ),
            ActonAIErrorKind::TurnsNotAdmitted { state } => {
                // Both routes back out are named, because whoever reads this
                // may be an operator at a shell or a developer in a debugger,
                // and neither should have to go looking for the other's door.
                write!(
                    f,
                    "the runtime is {state} and is not admitting new turns, so this one was \
                     refused before anything was sent; turns already running are unaffected. \
                     Resume with `acton-ai resume` against this process's introspection socket",
                )
            }
            ActonAIErrorKind::Checkpoint {
                checkpoint_id,
                reason,
            } => match checkpoint_id {
                Some(id) => write!(f, "checkpoint {id}: {reason}"),
                None => write!(f, "checkpoint: {reason}"),
            },
            ActonAIErrorKind::Clock { error } => write!(f, "clock: {error}"),
            ActonAIErrorKind::AllProvidersFailed { attempts } => {
                write!(
                    f,
                    "every provider in the failover chain was unusable: {}",
                    attempts
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join("; "),
                )
            }
        }
    }
}

impl std::error::Error for ActonAIError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agent_error_with_agent_id_display() {
        let agent_id = AgentId::new();
        let error =
            AgentError::invalid_state(Some(agent_id.clone()), "Idle", "Thinking or Executing");

        let message = error.to_string();
        assert!(message.contains(&agent_id.to_string()));
        assert!(message.contains("invalid state"));
    }

    #[test]
    fn agent_error_without_agent_id_display() {
        let error = AgentError::processing_failed(None, "unexpected message format");

        let message = error.to_string();
        assert!(message.starts_with("agent error:"));
        assert!(message.contains("processing failed"));
    }

    #[test]
    fn agent_error_is_stopping() {
        let error = AgentError::stopping(None);
        assert!(error.is_stopping());

        let other = AgentError::processing_failed(None, "test");
        assert!(!other.is_stopping());
    }

    #[test]
    fn agent_error_tool_execution_failed() {
        let agent_id = AgentId::new();
        let error =
            AgentError::tool_execution_failed(Some(agent_id), "web_search", "connection timeout");

        let message = error.to_string();
        assert!(message.contains("web_search"));
        assert!(message.contains("connection timeout"));
    }

    #[test]
    fn acton_ai_error_clock_carries_the_clock_error() {
        let error = ActonAIError::clock(crate::clock::ClockError::out_of_sequence(2, 4));

        assert!(error.is_clock());
        assert!(!error.is_configuration());
        let message = error.to_string();
        assert!(message.starts_with("clock: "), "{message}");
        assert!(message.contains("entry 4"), "{message}");
    }

    // ActonAIError tests
    #[test]
    fn acton_ai_error_configuration_display() {
        let error = ActonAIError::configuration("app_name", "cannot be empty");

        let message = error.to_string();
        assert!(message.contains("app_name"));
        assert!(message.contains("cannot be empty"));
    }

    #[test]
    fn acton_ai_error_launch_failed_display() {
        let error = ActonAIError::launch_failed("failed to spawn provider");

        let message = error.to_string();
        assert!(message.contains("failed to launch"));
        assert!(message.contains("provider"));
    }

    #[test]
    fn acton_ai_error_prompt_failed_display() {
        let error = ActonAIError::prompt_failed("timeout waiting for response");

        let message = error.to_string();
        assert!(message.contains("prompt execution failed"));
        assert!(message.contains("timeout"));
    }

    #[test]
    fn acton_ai_error_stream_error_display() {
        let error = ActonAIError::stream_error("connection reset");

        let message = error.to_string();
        assert!(message.contains("stream error"));
        assert!(message.contains("connection reset"));
    }

    #[test]
    fn acton_ai_error_provider_error_display() {
        let error = ActonAIError::provider_error("rate limit exceeded");

        let message = error.to_string();
        assert!(message.contains("LLM provider"));
        assert!(message.contains("rate limit"));
    }

    #[test]
    fn acton_ai_error_runtime_shutdown_display() {
        let error = ActonAIError::runtime_shutdown();

        let message = error.to_string();
        assert!(message.contains("shut down"));
    }

    /// The key of a cap is something a person writes, so a name with a
    /// slash is in quotes there.
    #[test]
    fn a_cap_is_named_as_the_file_writes_it() {
        let scope = BudgetScope::Provider("a/b".to_string());
        let error = ActonAIError::budget_exceeded(scope, 1, 2);
        let said = error.to_string();
        assert!(said.contains(r#"`budget.providers."a/b"`"#), "{said}");
        assert!(!said.contains("ActonAIBuilder"), "{said}");
        assert!(!error.problem().contains("Raise"), "{}", error.problem());
        assert!(error.advice().in_code.is_some());
    }

    /// The cap isn't reached, so waiting comes before raising it.
    #[test]
    fn a_request_without_room_beside_others_says_what_they_could_use() {
        let taken = |cap| {
            ActonAIError::new(ActonAIErrorKind::OthersOnTheirWay(RoomTaken {
                cap,
                limit: 1_000_000,
                spent: 250_000,
                on_their_way: 500_000,
                request: 400_000,
            }))
        };
        let dollars = taken(CapOn::Dollars(BudgetScope::Total));
        assert_eq!(
            dollars.problem(),
            "other requests on their way could use up what is left under the cap for total: \
             $0.2500 is spent, they could cost up to $0.5000 and this request up to $0.4000, \
             against a $1.0000 cap; the request was refused before it was sent"
        );
        let said = dollars.to_string();
        assert!(said.contains("Send it again when the others"), "{said}");
        assert!(said.contains("`budget.total_usd`"), "{said}");

        let tokens = taken(CapOn::Tokens("local".to_string()));
        assert_eq!(
            tokens.problem(),
            "other requests on their way could use up what is left under the cap for provider \
             `local`: 250000 tokens are used, they could use up to 500000 and this request up to \
             400000, against a cap of 1000000; the request was refused before it was sent"
        );
        let shared = taken(CapOn::SharedTokens("chatgpt".to_string()));
        for (error, key) in [
            (tokens, "`budget.provider_tokens.local`"),
            (shared, "`budget.chatgpt_tokens`"),
        ] {
            let said = error.to_string();
            assert!(said.contains(key), "{said}");
            assert!(error.is_budget_exceeded());
        }
    }

    /// Advice for code is there to be asked for and never in the text,
    /// which is what a command or a window shows.
    #[test]
    fn the_text_of_an_error_leaves_out_the_advice_for_code() {
        let advice = Advice {
            in_file: Some("Write it".to_string()),
            in_code: Some("Call it()".to_string()),
        };
        let error = ActonAIError::configuration_with("here", "it is missing", advice);
        assert_eq!(
            error.to_string(),
            "configuration error for 'here': it is missing. Write it"
        );
        assert_eq!(
            error.problem(),
            "configuration error for 'here': it is missing"
        );
        let plain = ActonAIError::provider_error("it failed");
        assert_eq!(plain.problem(), plain.to_string());
        assert_eq!(plain.advice(), Advice::default());
    }

    #[test]
    fn acton_ai_error_is_configuration() {
        let error = ActonAIError::configuration("field", "reason");
        assert!(error.is_configuration());

        let other = ActonAIError::runtime_shutdown();
        assert!(!other.is_configuration());
    }

    #[test]
    fn acton_ai_error_is_runtime_shutdown() {
        let error = ActonAIError::runtime_shutdown();
        assert!(error.is_runtime_shutdown());

        let other = ActonAIError::prompt_failed("test");
        assert!(!other.is_runtime_shutdown());
    }

    #[test]
    fn acton_ai_error_extraction_display_names_the_failure_class() {
        let error = ActonAIError::extraction("the model never called structured_output");

        let message = error.to_string();
        assert!(message.contains("structured output extraction failed"));
        assert!(message.contains("never called structured_output"));
    }

    #[test]
    fn acton_ai_errors_are_clone() {
        let error1 = ActonAIError::runtime_shutdown();
        let error2 = error1.clone();
        assert_eq!(error1, error2);
    }

    #[test]
    fn acton_ai_errors_are_eq() {
        let error1 = ActonAIError::runtime_shutdown();
        let error2 = ActonAIError::runtime_shutdown();
        assert_eq!(error1, error2);

        let error3 = ActonAIError::prompt_failed("test");
        assert_ne!(error1, error3);
    }

    #[test]
    fn a_refused_request_that_costs_a_fraction_of_a_cent_is_not_shown_as_free() {
        let error = ActonAIError::new(ActonAIErrorKind::BudgetWouldBeExceeded {
            scope: BudgetScope::Total,
            limit_microusd: 10_000,
            committed_microusd: 9_900,
            request_microusd: 40,
        });

        let message = error.to_string();

        assert!(message.contains("total: $0.0099 is spent"), "{message}");
        assert!(message.contains("could cost up to $0.000040"), "{message}");
        assert!(message.contains("against a $0.0100 cap"), "{message}");
    }
}
