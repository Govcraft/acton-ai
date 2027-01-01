//! Agent actor implementation.
//!
//! An [`Agent`] keeps a conversation and answers one prompt at a time. The
//! reasoning loop is not here: each prompt runs as a turn, in an actor of its
//! own, exactly as [`ActonAI::prompt`] does. The agent starts the turn, stays
//! free to answer other messages, and hears back when it is over.
//!
//! ```text
//! Idle ──UserPrompt──→ Thinking ⇄ Executing ──→ Idle, or Completed
//!                          │  CancelPrompt         ↑
//!                          └───────────────────────┘
//! ```
//!
//! Tasks are separate from that. Another agent's model may call this one
//! through a [`Delegate`], and each such task runs as a turn of its own, from
//! a clean context, whatever the agent's own prompt is doing. Several may run
//! at once. The agent keeps one entry per task and answers the tool call that
//! sent it when the task's turn ends.

use crate::agent::delegation::DelegationTracker;
use crate::agent::{
    task_result, AddDelegate, AgentConfig, AgentState, CancelTask, Delegate, DelegateAdded,
    RunTask, TaskAnswer,
};
use crate::error::{ActonAIError, AgentError, AgentErrorKind};
use crate::facade::ActonAI;
use crate::messages::{
    AgentAnswer, AgentStatusResponse, CancelPrompt, GetAgentStatus, GetStatus,
    IncomingAgentMessage, IncomingTask, Message, StopReason, TaskAccepted, TaskCompleted,
    TaskFailed, TurnLifecycle, UserPrompt,
};
use crate::prompt::{BackgroundTurn, Origin, PromptBuilder};
use crate::stream::CollectedResponse;
use crate::types::{AgentId, ConversationId, CorrelationId, TaskId, TurnId};
use acton_reactive::prelude::*;
use futures::future::BoxFuture;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

/// An AI agent with its own conversation, tools and state.
///
/// Send it a [`UserPrompt`] and it replies with an [`AgentAnswer`]. It takes
/// one prompt at a time and refuses another while it is busy.
///
/// # Example
///
/// ```rust,ignore
/// use acton_ai::prelude::*;
/// use std::time::Duration;
///
/// let ai = ActonAI::builder().ollama("qwen2.5:7b").with_builtins().launch().await?;
/// let config = AgentConfig::new("You read files.").with_tools(&["read_file", "glob"]);
/// let agent = Agent::create(&ai, config)?.start().await;
///
/// let answer = agent
///     .ask_with_timeout(UserPrompt::new("What is in README.md?"), Duration::from_secs(120))
///     .await?;
/// println!("{}", answer.result?.text);
/// ```
#[derive(Debug, Default)]
pub struct Agent {
    /// Always present once created: an actor's state needs a default, and an
    /// agent has none.
    setup: Option<Setup>,
    conversation: Vec<Message>,
    state: AgentState,
    running: Option<Running>,
    /// The agents this one may call.
    delegates: Vec<Delegate>,
    /// The tasks being run for others, each a turn of its own.
    tasks: HashMap<TaskId, Task>,
    /// Set once the agent has begun to stop. Messages already queued are
    /// still handled after that, and a task among them must not start.
    stopping: AtomicBool,
    /// Tracker for delegated tasks (both outgoing and incoming)
    delegation_tracker: DelegationTracker,
}

/// What an agent is made of, and never changes.
#[derive(Debug, Clone)]
struct Setup {
    id: AgentId,
    config: AgentConfig,
    runtime: ActonAI,
    /// Groups this agent's turns in the audit trail.
    conversation_id: ConversationId,
}

/// The prompt being answered.
#[derive(Debug)]
struct Running {
    turn_id: TurnId,
    correlation_id: CorrelationId,
    asker: OutboundEnvelope,
    /// How many tools the turn is running.
    tools: usize,
    /// Stops the turn if the agent goes first.
    _turn: BackgroundTurn,
}

/// The running turn is over.
#[acton_message]
struct TurnEnded {
    turn_id: TurnId,
    result: Result<CollectedResponse, ActonAIError>,
}

/// A task being run for someone else.
#[derive(Debug)]
struct Task {
    asker: Asker,
    /// Set for a task that came with a deadline of its own.
    deadline: Option<ScheduledSend>,
    /// Stops the task's turn if the task is dropped first.
    _turn: BackgroundTurn,
}

/// Who hears how a task ended.
#[derive(Debug)]
enum Asker {
    /// The tool call that sent a [`RunTask`].
    Call(OutboundEnvelope),
    /// Whoever listens on the broker, for an [`IncomingTask`].
    Everyone,
}

/// A task's turn is over.
#[acton_message]
struct TaskEnded {
    task_id: TaskId,
    result: Result<CollectedResponse, ActonAIError>,
}

/// An [`IncomingTask`] has had the time its sender gave it.
#[acton_message]
struct TaskOverdue {
    task_id: TaskId,
}

impl Agent {
    /// Creates an agent that runs its turns on `runtime`.
    ///
    /// The agent starts once you call `start()` on what this returns.
    ///
    /// [`AgentConfig::tools`] picks the agent's tools by name from those the
    /// runtime was launched with: built-in, MCP, skill and custom ones. The
    /// agent can use no others. Approval policy, budgets and the audit trail
    /// cover its turns as they do any other prompt.
    ///
    /// [`AgentConfig::delegates`] are the other agents it may call. Each is one
    /// more tool to this agent's model.
    ///
    /// # Errors
    ///
    /// Returns an error if the runtime does not have one of the tools named,
    /// or if a delegate has the name of a tool or of another delegate.
    pub fn create(
        runtime: &ActonAI,
        config: AgentConfig,
    ) -> Result<ManagedActor<Idle, Agent>, ActonAIError> {
        let available = runtime.tool_names();
        if let Some(missing) = config.tools.iter().find(|tool| !available.contains(tool)) {
            return Err(ActonAIError::configuration(
                "agent.tools",
                format!(
                    "the runtime has no tool named '{missing}'; available: {}",
                    available.join(", ")
                ),
            ));
        }

        let mut taken: Vec<&str> = config.tools.iter().map(String::as_str).collect();
        for delegate in &config.delegates {
            if taken.contains(&delegate.name()) {
                return Err(ActonAIError::configuration(
                    "agent.delegates",
                    name_taken(delegate.name()),
                ));
            }
            taken.push(delegate.name());
        }

        let mut actors = runtime.runtime().clone();
        let mut agent = actors.new_actor::<Agent>();
        agent.model.delegates.clone_from(&config.delegates);
        agent.model.setup = Some(Setup {
            id: config.agent_id(),
            config,
            runtime: runtime.clone(),
            conversation_id: ConversationId::new(),
        });
        configure_handlers(&mut agent);
        Ok(agent)
    }

    /// The conversation so far: prompts, final answers, and messages from
    /// other agents.
    #[must_use]
    pub fn conversation(&self) -> &[Message] {
        &self.conversation
    }

    /// What the agent is doing.
    #[must_use]
    pub fn state(&self) -> AgentState {
        self.state
    }

    fn id(&self) -> AgentId {
        self.setup
            .as_ref()
            .map(|setup| setup.id.clone())
            .unwrap_or_default()
    }

    /// A turn over `messages` with everything this agent may use.
    fn turn(&self, setup: &Setup, messages: Vec<Message>, origin: Origin) -> PromptBuilder {
        let mut turn = setup
            .runtime
            .continue_with_only(messages, &setup.config.tools)
            .conversation_id(setup.conversation_id.clone())
            .origin(origin);
        for delegate in &self.delegates {
            turn = turn.with_delegate(delegate.clone());
        }
        if setup.config.system_prompt.is_empty() {
            turn
        } else {
            turn.system(&setup.config.system_prompt)
        }
    }

    /// Why the agent cannot take a task now, if it cannot.
    fn refusal(&self) -> Option<String> {
        if self.stopping.load(Ordering::SeqCst) {
            return Some("the agent is stopping and takes no new tasks".to_string());
        }
        self.setup
            .is_none()
            .then(|| "the agent was not made with Agent::create and cannot run a task".to_string())
    }

    fn remember(&mut self, message: Message) {
        self.conversation.push(message);
        if let Some(setup) = &self.setup {
            keep_recent(&mut self.conversation, setup.config.max_conversation_length);
        }
    }

    /// Follows the tools of the turn this agent is waiting for. A turn may run
    /// several at once, and the agent is executing until the last one is done.
    fn note(&mut self, event: &TurnLifecycle) {
        let (turn_id, started) = match event {
            TurnLifecycle::ToolStarted { turn_id, .. } => (turn_id, true),
            TurnLifecycle::ToolFinished { turn_id, .. } => (turn_id, false),
            _ => return,
        };
        let Some(running) = self
            .running
            .as_mut()
            .filter(|running| running.turn_id == *turn_id)
        else {
            return;
        };
        running.tools = if started {
            running.tools + 1
        } else {
            running.tools.saturating_sub(1)
        };
        self.state = if running.tools == 0 {
            AgentState::Thinking
        } else {
            AgentState::Executing
        };
    }

    fn status(&self) -> AgentStatusResponse {
        AgentStatusResponse {
            agent_id: self.id(),
            state: self.state.to_string(),
            conversation_length: self.conversation.len(),
        }
    }
}

impl Setup {
    /// What the audit trail and the approval hook call this agent.
    fn name(&self) -> String {
        self.config
            .name
            .clone()
            .unwrap_or_else(|| self.id.to_string())
    }
}

fn name_taken(name: &str) -> String {
    format!("the agent already has a tool or a delegate named '{name}'")
}

/// Drops the oldest messages beyond `limit`.
fn keep_recent(conversation: &mut Vec<Message>, limit: usize) {
    let excess = conversation.len().saturating_sub(limit);
    conversation.drain(..excess);
}

/// Configures message handlers for the Agent actor.
fn configure_handlers(agent: &mut ManagedActor<Idle, Agent>) {
    agent.after_start(|actor| {
        tracing::info!(agent_id = %actor.model.id(), "Agent ready for messages");
        // How the agent learns when its turn starts and finishes a tool.
        let agent = actor.handle().clone();
        Reply::pending(async move { agent.subscribe::<TurnLifecycle>().await })
    });
    agent.before_stop(|actor| {
        tracing::info!(
            agent_id = %actor.model.id(),
            conversation_length = actor.model.conversation.len(),
            "Agent stopping"
        );
        // What is still queued is handled after this, and is refused.
        actor.model.stopping.store(true, Ordering::SeqCst);
        // Nobody who is waiting on this agent is left waiting.
        let prompt = actor.model.running.as_ref().map(|running| {
            let error = AgentError::stopping(Some(actor.model.id()));
            running.answer(Err(error))
        });
        let tasks: Vec<_> = actor
            .model
            .tasks
            .iter()
            .map(|(task_id, task)| {
                let error = "the agent stopped before it finished the task".to_string();
                task.asker.tell(actor.broker(), task_id.clone(), Err(error))
            })
            .collect();
        Reply::pending(async move {
            if let Some(prompt) = prompt {
                prompt.await;
            }
            futures::future::join_all(tasks).await;
        })
    });

    agent.mutate_on::<UserPrompt>(|actor, ctx| {
        let prompt = ctx.message().clone();
        begin(actor, prompt, ctx.reply_envelope())
    });
    agent.mutate_on::<CancelPrompt>(|actor, ctx| {
        let correlation_id = &ctx.message().correlation_id;
        let running = actor
            .model
            .running
            .take_if(|running| running.correlation_id == *correlation_id);
        let Some(running) = running else {
            return Reply::ready();
        };
        actor.model.state = AgentState::Idle;
        let error = AgentError::new(Some(actor.model.id()), AgentErrorKind::Cancelled);
        running.answer(Err(error))
    });
    agent.mutate_on::<TurnEnded>(|actor, ctx| finish(actor, ctx.message().clone()));
    agent.mutate_on_sync::<TurnLifecycle>(|actor, ctx| actor.model.note(ctx.message()));

    agent.act_on::<GetStatus>(|actor, ctx| {
        let (asker, status) = (ctx.reply_envelope(), actor.model.status());
        Reply::pending(async move { asker.send(status).await })
    });
    agent.act_on::<GetAgentStatus>(|actor, ctx| {
        let (asker, status) = (ctx.reply_envelope(), actor.model.status());
        Reply::pending(async move { asker.send(status).await })
    });

    configure_collaboration(agent);
}

/// Starts a turn for `prompt`, or refuses it.
fn begin(
    actor: &mut ManagedActor<Started, Agent>,
    prompt: UserPrompt,
    asker: OutboundEnvelope,
) -> BoxFuture<'static, ()> {
    let Some(setup) = actor.model.setup.clone() else {
        return Reply::ready();
    };
    let UserPrompt {
        correlation_id,
        content,
    } = prompt;
    let state = actor.model.state;
    if !state.can_accept_prompt() {
        tracing::warn!(agent_id = %setup.id, %state, "Refusing a prompt while busy");
        let error = AgentError::invalid_state(Some(setup.id), state.to_string(), "idle, completed");
        return answer(&asker, correlation_id, Err(error));
    }

    actor.model.state = AgentState::Thinking;
    actor.model.remember(Message::user(content));

    let turn_id = TurnId::new();
    let origin = Origin {
        agent: Some(setup.name()),
        ..Origin::default()
    };
    let turn = actor
        .model
        .turn(&setup, actor.model.conversation.clone(), origin)
        .turn_id(turn_id.clone());
    let reported_as = turn_id.clone();
    let turn = BackgroundTurn::start(actor.handle(), async move {
        TurnEnded {
            result: turn.collect_caught().await,
            turn_id: reported_as,
        }
    });
    actor.model.running = Some(Running {
        turn_id,
        correlation_id,
        asker,
        tools: 0,
        _turn: turn,
    });
    Reply::ready()
}

/// Records the answer, then passes it on.
fn finish(actor: &mut ManagedActor<Started, Agent>, ended: TurnEnded) -> BoxFuture<'static, ()> {
    let agent = &mut actor.model;
    // A turn that was cancelled may still have been about to report.
    let Some(running) = agent
        .running
        .take_if(|running| running.turn_id == ended.turn_id)
    else {
        return Reply::ready();
    };
    agent.state = match &ended.result {
        Ok(response) if response.stop_reason == StopReason::MaxTokens => AgentState::Completed,
        _ => AgentState::Idle,
    };
    if let Ok(response) = &ended.result {
        agent.remember(Message::assistant(&response.text));
    }
    let id = agent.id();
    running.answer(ended.result.map_err(|error| {
        tracing::warn!(agent_id = %id, %error, "An agent's turn failed");
        AgentError::turn_failed(Some(id), error)
    }))
}

impl Running {
    fn answer(&self, result: Result<CollectedResponse, AgentError>) -> BoxFuture<'static, ()> {
        answer(&self.asker, self.correlation_id.clone(), result)
    }
}

fn answer(
    asker: &OutboundEnvelope,
    correlation_id: CorrelationId,
    result: Result<CollectedResponse, AgentError>,
) -> BoxFuture<'static, ()> {
    let asker = asker.clone();
    Reply::pending(async move {
        asker
            .send(AgentAnswer {
                correlation_id,
                result,
            })
            .await;
    })
}

/// Handles messages and tasks from other agents.
fn configure_collaboration(builder: &mut ManagedActor<Idle, Agent>) {
    // Handle incoming messages from other agents
    builder.mutate_on::<IncomingAgentMessage>(|actor, envelope| {
        let msg = envelope.message();

        tracing::info!(
            agent_id = %actor.model.id(),
            from = %msg.from,
            content_len = msg.content.len(),
            "Received message from another agent"
        );

        // Add to conversation as a user message (from another agent)
        let content = format!("[From Agent {}]: {}", msg.from, msg.content);
        actor.model.remember(Message::user(content));

        Reply::ready()
    });

    // Run a task another actor delegated by message, and say how it went.
    builder.mutate_on::<IncomingTask>(|actor, envelope| {
        let msg = envelope.message().clone();

        tracing::info!(
            agent_id = %actor.model.id(),
            from = %msg.from,
            task_id = %msg.task_id,
            task_type = %msg.task_type,
            "Received delegated task"
        );

        // The first task of an id is the one that runs. A second would take
        // its place in the table and leave it running with nobody to tell.
        if actor.model.tasks.contains_key(&msg.task_id) {
            tracing::warn!(
                agent_id = %actor.model.id(),
                task_id = %msg.task_id,
                "Ignored a task with the id of one that is still running"
            );
            return Reply::ready();
        }
        if let Some(error) = actor.model.refusal() {
            let (broker, task_id) = (actor.broker().clone(), msg.task_id);
            return Reply::pending(async move {
                broker.broadcast(TaskFailed { task_id, error }).await;
            });
        }

        let tracker = &mut actor.model.delegation_tracker;
        tracker.track_incoming(msg.task_id.clone(), msg.from, msg.task_type.clone());
        tracker.accept_incoming(&msg.task_id);

        let origin = actor.model.setup.as_ref().map(|setup| Origin {
            agent: Some(setup.name()),
            ..Origin::default()
        });
        let deadline = msg.deadline.map(|limit| {
            let task_id = msg.task_id.clone();
            actor.handle().send_after(TaskOverdue { task_id }, limit)
        });
        start_task(
            actor,
            msg.task_id.clone(),
            task_text(&msg.task_type, &msg.payload),
            origin.unwrap_or_default(),
            Followed::default(),
            Asker::Everyone,
            deadline,
        );

        let broker = actor.broker().clone();
        let agent_id = actor.model.id();
        let task_id = msg.task_id;
        Reply::pending(async move {
            broker.broadcast(TaskAccepted { task_id, agent_id }).await;
        })
    });

    // Run a task another agent's model asked for through a `Delegate`.
    builder.mutate_on::<RunTask>(|actor, ctx| {
        let order = ctx.message().clone();
        let running = actor.model.tasks.contains_key(&order.task_id);
        let refusal = if running {
            Some("the agent is already running a task with this id".to_string())
        } else {
            actor.model.refusal()
        };
        if let Some(error) = refusal {
            let (call, task_id) = (ctx.reply_envelope(), order.task_id);
            return Reply::pending(async move {
                let result = Err(error);
                call.send(TaskAnswer { task_id, result }).await;
            });
        }
        let name = actor
            .model
            .setup
            .as_ref()
            .and_then(|setup| setup.config.name.clone())
            .unwrap_or(order.called_as);
        let origin = Origin {
            agent: Some(name),
            waits_for_room: order.delegation.waits_for_room,
            delegation: Some(order.delegation),
        };
        start_task(
            actor,
            order.task_id,
            order.task,
            origin,
            Followed {
                recorder: order.recorder,
                files: order.files,
                known: order.known,
            },
            Asker::Call(ctx.reply_envelope()),
            None,
        );
        Reply::ready()
    });
    // Dropping the task stops its turn, and the tools the turn was running.
    builder.mutate_on_sync::<CancelTask>(|actor, ctx| {
        actor.model.tasks.remove(&ctx.message().task_id);
    });
    builder.mutate_on::<TaskEnded>(|actor, ctx| {
        let TaskEnded { task_id, result } = ctx.message().clone();
        let result = result.map_err(|error| error.to_string());
        end_task(actor, task_id, result)
    });
    builder.mutate_on::<TaskOverdue>(|actor, ctx| {
        let task_id = ctx.message().task_id.clone();
        let error = "the task ran out of the time it was given".to_string();
        end_task(actor, task_id, Err(error))
    });

    builder.mutate_on::<AddDelegate>(|actor, ctx| {
        let delegate = ctx.message().delegate.clone();
        let agent = &mut actor.model;
        let taken = agent
            .delegates
            .iter()
            .any(|known| known.name() == delegate.name())
            || agent.setup.as_ref().is_some_and(|setup| {
                setup
                    .config
                    .tools
                    .iter()
                    .any(|tool| tool == delegate.name())
            });
        let result = if taken {
            let reason = name_taken(delegate.name());
            Err(AgentError::invalid_config(
                Some(agent.id()),
                "delegates",
                reason,
            ))
        } else {
            agent.delegates.push(delegate);
            Ok(())
        };
        let asker = ctx.reply_envelope();
        Reply::pending(async move { asker.send(DelegateAdded { result }).await })
    });

    // Handle task acceptance notifications
    builder.mutate_on::<TaskAccepted>(|actor, envelope| {
        let msg = envelope.message();

        if let Some(task) = actor
            .model
            .delegation_tracker
            .get_outgoing_mut(&msg.task_id)
        {
            task.accept();
            tracing::debug!(
                task_id = %msg.task_id,
                agent_id = %msg.agent_id,
                "Delegated task accepted"
            );
        }

        Reply::ready()
    });

    // Handle task completion notifications
    builder.mutate_on::<TaskCompleted>(|actor, envelope| {
        let msg = envelope.message();

        if let Some(task) = actor
            .model
            .delegation_tracker
            .get_outgoing_mut(&msg.task_id)
        {
            task.complete(msg.result.clone());
            tracing::info!(
                task_id = %msg.task_id,
                "Delegated task completed"
            );
        }

        Reply::ready()
    });

    // Handle task failure notifications
    builder.mutate_on::<TaskFailed>(|actor, envelope| {
        let msg = envelope.message();

        if let Some(task) = actor
            .model
            .delegation_tracker
            .get_outgoing_mut(&msg.task_id)
        {
            task.fail(&msg.error);
            tracing::warn!(
                task_id = %msg.task_id,
                error = %msg.error,
                "Delegated task failed"
            );
        }

        Reply::ready()
    });
}

/// What follows the turn that asked for a task, and so the task too.
#[derive(Debug, Default)]
struct Followed {
    /// The caller's record of its run.
    recorder: Option<crate::record::RunRecorder>,
    /// What keeps the files its tools change.
    files: Option<crate::kept_files::TurnFiles>,
    /// What it knows of the files that it may replace.
    known: Option<crate::known_files::KnownFiles>,
}

/// Starts a turn for `task`, from a clean context.
///
/// The agent's own conversation is not part of it: a task sees the system
/// prompt and what it was asked, so the same task is the same input however
/// many came before it and whatever else is running.
fn start_task(
    actor: &mut ManagedActor<Started, Agent>,
    task_id: TaskId,
    task: String,
    origin: Origin,
    followed: Followed,
    asker: Asker,
    deadline: Option<ScheduledSend>,
) {
    let Some(setup) = actor.model.setup.clone() else {
        return;
    };
    let mut turn = actor.model.turn(&setup, vec![Message::user(task)], origin);
    if let Some(recorder) = &followed.recorder {
        turn = turn.record(recorder);
    }
    if let Some(files) = &followed.files {
        turn = turn.keep_files(files);
    }
    if let Some(known) = &followed.known {
        turn = turn.knowing_files(known);
    }
    let reported_as = task_id.clone();
    let turn = BackgroundTurn::start(actor.handle(), async move {
        TaskEnded {
            result: turn.collect_caught().await,
            task_id: reported_as,
        }
    });
    let task = Task {
        asker,
        deadline,
        _turn: turn,
    };
    actor.model.tasks.insert(task_id, task);
}

/// Lets go of a task and tells its asker how it went.
///
/// Does nothing for a task that is already over: one that was cancelled or
/// ran out of time may still have been about to report.
fn end_task(
    actor: &mut ManagedActor<Started, Agent>,
    task_id: TaskId,
    result: Result<CollectedResponse, String>,
) -> BoxFuture<'static, ()> {
    // A stopping agent has told every asker that its task did not finish.
    // A result that was already on its way must not follow that.
    if actor.model.stopping.load(Ordering::SeqCst) {
        return Reply::ready();
    }
    let Some(task) = actor.model.tasks.remove(&task_id) else {
        return Reply::ready();
    };
    if let Some(deadline) = &task.deadline {
        deadline.cancel();
    }
    if matches!(task.asker, Asker::Everyone) {
        actor.model.delegation_tracker.remove_incoming(&task_id);
    }
    if let Err(error) = &result {
        tracing::warn!(agent_id = %actor.model.id(), %task_id, %error, "A delegated task failed");
    }
    Box::pin(task.asker.tell(actor.broker(), task_id, result))
}

impl Asker {
    fn tell(
        &self,
        broker: &BrokerRef,
        task_id: TaskId,
        result: Result<CollectedResponse, String>,
    ) -> impl std::future::Future<Output = ()> + Send + 'static {
        let (asker, broker) = (self.envelope(), broker.clone());
        async move {
            match (asker, result) {
                (Some(call), result) => call.send(TaskAnswer { task_id, result }).await,
                (None, Ok(response)) => {
                    let result = task_result(&response);
                    broker.broadcast(TaskCompleted { task_id, result }).await;
                }
                (None, Err(error)) => broker.broadcast(TaskFailed { task_id, error }).await,
            }
        }
    }

    fn envelope(&self) -> Option<OutboundEnvelope> {
        match self {
            Self::Call(envelope) => Some(envelope.clone()),
            Self::Everyone => None,
        }
    }
}

/// What an [`IncomingTask`] asks for, as the agent's model reads it.
fn task_text(task_type: &str, payload: &serde_json::Value) -> String {
    let detail = match payload {
        serde_json::Value::Null => String::new(),
        serde_json::Value::String(text) => text.clone(),
        other => other.to_string(),
    };
    if detail.is_empty() {
        task_type.to_string()
    } else {
        format!("{task_type}\n\n{detail}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_most_recent_messages_are_kept() {
        let mut conversation = Vec::new();
        for number in 0..4 {
            conversation.push(Message::user(number.to_string()));
            keep_recent(&mut conversation, 2);
        }

        let kept: Vec<_> = conversation.iter().map(Message::text).collect();
        assert_eq!(kept, ["2", "3"]);
    }

    #[derive(Debug, Default)]
    struct Caller;

    /// A graceful stop runs `before_stop` and then handles what was already
    /// queued. A task in that queue would start a turn after everyone
    /// waiting had been answered, and its caller would hear nothing.
    #[tokio::test]
    async fn a_task_that_reaches_a_stopping_agent_is_answered_and_does_not_run() {
        let ai = ActonAI::builder()
            .app_name("stopping-agent")
            .ollama("no-model")
            .launch()
            .await
            .expect("launch");
        let (heard, mut answers) = tokio::sync::mpsc::unbounded_channel();
        let mut caller = ai.runtime().clone().new_actor::<Caller>();
        caller.mutate_on_sync::<TaskAnswer>(move |_actor, ctx| {
            let _ = heard.send(ctx.message().result.clone());
        });
        let caller = caller.start().await;

        let agent = Agent::create(&ai, AgentConfig::new("You help.")).expect("an agent");
        // Where `before_stop` leaves the agent, with its mailbox still open.
        agent.model.stopping.store(true, Ordering::SeqCst);
        let agent = agent.start().await;

        let order = RunTask {
            task_id: TaskId::new(),
            task: "anything".to_string(),
            called_as: "helper".to_string(),
            delegation: crate::prompt::Delegation {
                by: TurnId::new(),
                begun_by: TurnId::new(),
                conversation: None,
                depth: 1,
                call: caller.clone(),
                keeper: None,
                counts: crate::policy::TurnCounts::new(),
                waits_for_room: false,
            },
            recorder: None,
            files: None,
            known: None,
        };
        caller
            .create_envelope(Some(agent.reply_address()))
            .send(order)
            .await;

        let answer = tokio::time::timeout(std::time::Duration::from_secs(5), answers.recv())
            .await
            .expect("the caller must be answered")
            .expect("the caller is alive");
        let error = answer.expect_err("a stopping agent runs nothing");
        assert!(error.contains("stopping"), "error = {error}");
        ai.shutdown().await.expect("shutdown");
    }

    #[test]
    fn a_short_conversation_is_kept_whole() {
        let mut conversation = vec![Message::user("only")];
        keep_recent(&mut conversation, 2);
        assert_eq!(conversation.len(), 1);
    }
}
