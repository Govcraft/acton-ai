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

use crate::agent::delegation::DelegationTracker;
use crate::agent::{AgentConfig, AgentState};
use crate::error::{ActonAIError, AgentError, AgentErrorKind};
use crate::facade::ActonAI;
use crate::messages::{
    AgentAnswer, AgentStatusResponse, CancelPrompt, GetAgentStatus, GetStatus,
    IncomingAgentMessage, IncomingTask, Message, StopReason, TaskAccepted, TaskCompleted,
    TaskFailed, TurnLifecycle, UserPrompt,
};
use crate::prompt::BackgroundTurn;
use crate::stream::CollectedResponse;
use crate::types::{AgentId, ConversationId, CorrelationId, TurnId};
use acton_reactive::prelude::*;
use futures::future::BoxFuture;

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
    /// # Errors
    ///
    /// Returns an error if the runtime does not have one of the tools named.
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

        let mut actors = runtime.runtime().clone();
        let mut agent = actors.new_actor::<Agent>();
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
        match &actor.model.running {
            Some(running) => {
                let error = AgentError::stopping(Some(actor.model.id()));
                running.answer(Err(error))
            }
            None => Reply::ready(),
        }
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
    let mut turn = setup
        .runtime
        .continue_with_only(actor.model.conversation.clone(), &setup.config.tools)
        .conversation_id(setup.conversation_id)
        .turn_id(turn_id.clone());
    if !setup.config.system_prompt.is_empty() {
        turn = turn.system(setup.config.system_prompt);
    }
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

    // Handle incoming task delegations
    builder.mutate_on::<IncomingTask>(|actor, envelope| {
        let msg = envelope.message();

        tracing::info!(
            agent_id = %actor.model.id(),
            from = %msg.from,
            task_id = %msg.task_id,
            task_type = %msg.task_type,
            "Received delegated task"
        );

        // Track the incoming task
        actor.model.delegation_tracker.track_incoming(
            msg.task_id.clone(),
            msg.from.clone(),
            msg.task_type.clone(),
        );

        // Auto-accept the task and broadcast TaskAccepted
        actor.model.delegation_tracker.accept_incoming(&msg.task_id);

        let broker = actor.broker().clone();
        let agent_id = actor.model.id();
        let task_id = msg.task_id.clone();

        Reply::pending(async move {
            broker.broadcast(TaskAccepted { task_id, agent_id }).await;
        })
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

        let kept: Vec<_> = conversation.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(kept, ["2", "3"]);
    }

    #[test]
    fn a_short_conversation_is_kept_whole() {
        let mut conversation = vec![Message::user("only")];
        keep_recent(&mut conversation, 2);
        assert_eq!(conversation.len(), 1);
    }
}
