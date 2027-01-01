//! One agent as a tool of another.
//!
//! A [`Delegate`] offers an [`Agent`](crate::agent::Agent) to a model as a
//! tool. When the model calls it, the agent runs the task as a turn of its
//! own, with its own system prompt and tools, and its final answer comes back
//! as the tool's result.
//!
//! Nothing is awaited across actors to make that happen. The tool call is an
//! actor; it sends the agent a [`RunTask`], stays free to hear its own
//! deadline and its turn letting go of it, and concludes when the
//! [`TaskAnswer`] arrives as one more message.

use crate::messages::{StopReason, ToolDefinition};
use crate::prompt::Delegation;
use crate::record::RunRecorder;
use crate::stream::CollectedResponse;
use crate::tools::{ToolError, ToolFuture};
use crate::types::TaskId;
use acton_reactive::prelude::*;
use std::time::Duration;

/// How long a delegated task may take unless its [`Delegate`] says otherwise.
pub const DEFAULT_DELEGATE_TIMEOUT: Duration = Duration::from_secs(600);

/// How many agents deep a chain of delegations may go unless a [`Delegate`]
/// says otherwise.
pub const DEFAULT_DELEGATION_DEPTH: usize = 3;

/// An agent, offered to a model as a tool.
///
/// The model sees a tool called `name` that takes one string, `task`. The
/// agent sees only its own system prompt and that task: every task starts
/// from a clean context, so the same task gives the agent the same input
/// every time, and tasks cannot leak into one another.
///
/// Everything the agent does while it works is covered exactly as the
/// caller's own turn is. Its tools pass the same [`ToolPolicy`] and approval
/// hook, its requests count against the same budget, and its turn and tool
/// calls are written to the same audit trail.
///
/// That holds when the agent was created on the caller's runtime, which is
/// the supported arrangement. An agent runs every turn on the
/// [`ActonAI`](crate::facade::ActonAI) it was created with, so an agent from another
/// runtime answers to that runtime's policy, budget and audit trail, not the
/// caller's. Nothing checks this for you.
///
/// # Example
///
/// ```rust,ignore
/// use acton_ai::prelude::*;
/// use std::time::Duration;
///
/// let researcher = Agent::create(
///     &ai,
///     AgentConfig::new("You find facts.").with_tools(&["web_fetch"]),
/// )?
/// .start()
/// .await;
///
/// let lead = AgentConfig::new("You answer questions. Use your specialists.")
///     .with_delegate(
///         Delegate::new("researcher", "Finds facts on the web.", &researcher)
///             .timeout(Duration::from_secs(120)),
///     );
/// ```
///
/// [`ToolPolicy`]: crate::policy::ToolPolicy
#[derive(Debug, Clone)]
pub struct Delegate {
    name: String,
    description: String,
    agent: ActorHandle,
    timeout: Duration,
    max_depth: usize,
    parallel: bool,
}

impl Delegate {
    /// Offers `agent` as a tool called `name`.
    ///
    /// `name` follows the rules of any tool name: letters, digits, `_` and
    /// `-`. `description` is what the calling model reads to decide when to
    /// use the agent, so say what it is good at.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        agent: &ActorHandle,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            agent: agent.clone(),
            timeout: DEFAULT_DELEGATE_TIMEOUT,
            max_depth: DEFAULT_DELEGATION_DEPTH,
            parallel: false,
        }
    }

    /// Limits how long one task may take. [`DEFAULT_DELEGATE_TIMEOUT`] by
    /// default, and [`Duration::ZERO`] lifts the limit.
    ///
    /// This replaces the caller's general tool timeout for calls to this
    /// agent. Time the agent's tools spend waiting on an approval hook does
    /// not count. When the time is up, the agent's turn and its tools stop,
    /// and the calling model is told.
    ///
    /// Keep a limit unless something else bounds the call. An agent that
    /// stops answers every task it has, but one that is torn down without
    /// the chance to, as on a forced shutdown, answers nothing, and then the
    /// limit is what ends the call.
    #[must_use]
    pub fn timeout(mut self, limit: Duration) -> Self {
        self.timeout = limit;
        self
    }

    /// Refuses a call that would run this agent more than `levels` agents
    /// below the turn a caller started. [`DEFAULT_DELEGATION_DEPTH`] by
    /// default.
    ///
    /// Agents may delegate to each other, and this is what ends a chain that
    /// would otherwise go round forever. The refusal is a tool error the
    /// calling model reads.
    #[must_use]
    pub fn max_depth(mut self, levels: usize) -> Self {
        self.max_depth = levels;
        self
    }

    /// Lets calls to this agent overlap with each other and with other
    /// parallel tools. They run one at a time otherwise.
    #[must_use]
    pub fn parallel(mut self) -> Self {
        self.parallel = true;
        self
    }

    /// The name the model calls the agent by.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The agent tasks go to.
    #[must_use]
    pub fn agent(&self) -> &ActorHandle {
        &self.agent
    }

    pub(crate) fn time_limit(&self) -> Option<Duration> {
        Some(self.timeout).filter(|limit| !limit.is_zero())
    }

    pub(crate) fn depth_limit(&self) -> usize {
        self.max_depth
    }

    /// The tool the model is shown.
    pub(crate) fn definition(&self) -> ToolDefinition {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "What the agent should do. It sees nothing but this, \
                                    so include everything it needs to know.",
                },
            },
            "required": ["task"],
        });
        let definition = ToolDefinition::new(&self.name, &self.description, schema);
        if self.parallel {
            definition.parallel()
        } else {
            definition
        }
    }

    /// The task in the arguments of a call.
    pub(crate) fn task_in(&self, arguments: &serde_json::Value) -> Result<String, ToolError> {
        arguments
            .get("task")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|task| !task.is_empty())
            .map(str::to_string)
            .ok_or_else(|| {
                ToolError::validation_failed(
                    &self.name,
                    "`task` must be a string that says what to do",
                )
            })
    }
}

/// Two delegates are the same when they offer the same agent the same way.
impl PartialEq for Delegate {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.description == other.description
            && self.agent.id() == other.agent.id()
            && self.timeout == other.timeout
            && self.max_depth == other.max_depth
            && self.parallel == other.parallel
    }
}

impl Eq for Delegate {}

/// Stands where a tool's code would. A turn sees the delegate behind it and
/// sends the agent the task, so this never runs there.
pub(crate) struct DelegateExecutor(pub(crate) Delegate);

impl crate::prompt::ToolExecutorFn for DelegateExecutor {
    fn call(&self, _args: serde_json::Value) -> ToolFuture {
        let error = ToolError::execution_failed(
            &self.0.name,
            "an agent can only be called from a turn that runs on this machine",
        );
        Box::pin(async move { Err(error) })
    }

    fn delegate(&self) -> Option<&Delegate> {
        Some(&self.0)
    }
}

/// Gives an [`Agent`](crate::agent::Agent) another agent to call, after it
/// has started.
///
/// [`AgentConfig::with_delegate`](crate::agent::AgentConfig::with_delegate)
/// is the usual way. This is for agents that call each other, where neither
/// exists yet when the other is configured.
///
/// ```rust,ignore
/// let added = writer.ask(AddDelegate::new(Delegate::new("critic", "Reviews a draft.", &critic))).await?;
/// added.result?;
/// ```
#[acton_message]
pub struct AddDelegate {
    /// The agent to offer.
    pub delegate: Delegate,
}

impl AddDelegate {
    /// Offers `delegate` to the agent this is sent to.
    #[must_use]
    pub fn new(delegate: Delegate) -> Self {
        Self { delegate }
    }
}

impl Request for AddDelegate {
    type Response = DelegateAdded;
}

/// Whether an [`AddDelegate`] took effect.
#[acton_message]
pub struct DelegateAdded {
    /// `Err` when the agent already has a tool or a delegate of that name.
    pub result: Result<(), crate::error::AgentError>,
}

/// A task for an agent, from the tool call that will wait for its answer.
///
/// The agent replies to the sender with a [`TaskAnswer`].
#[acton_message]
pub(crate) struct RunTask {
    pub(crate) task_id: TaskId,
    pub(crate) task: String,
    /// The name the caller knows the agent by.
    pub(crate) called_as: String,
    pub(crate) delegation: Delegation,
    /// The caller's record of its run, which the task's work joins.
    pub(crate) recorder: Option<RunRecorder>,
    /// What keeps the files the caller's turn changes, the task's included.
    pub(crate) files: Option<crate::kept_files::TurnFiles>,
    /// What the agent knows of the files that it may replace, when it has to
    /// have read them. Nothing yet.
    pub(crate) known: Option<crate::known_files::KnownFiles>,
}

/// How a [`RunTask`] ended.
#[acton_message]
pub(crate) struct TaskAnswer {
    pub(crate) task_id: TaskId,
    /// The agent's response, or why there is none.
    pub(crate) result: Result<CollectedResponse, String>,
}

/// The caller no longer wants the answer to a [`RunTask`].
#[acton_message]
pub(crate) struct CancelTask {
    pub(crate) task_id: TaskId,
}

/// What a calling model reads when a task is done.
pub(crate) fn task_result(response: &CollectedResponse) -> serde_json::Value {
    serde_json::json!({
        "answer": response.text,
        // The agent ran out of room, so the answer may stop mid-thought.
        "truncated": response.stop_reason == StopReason::MaxTokens,
    })
}
