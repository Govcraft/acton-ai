//! The actor behind a [`Conversation`](super::Conversation).
//!
//! It owns the history and applies one [`Operation`] at a time, in the order
//! they arrived. A send takes as long as its turn does, so the turn runs off
//! the mailbox and comes back as [`TurnEnded`]; whatever arrives meanwhile
//! waits in line behind it.
//!
//! ```text
//! idle ──Send──→ running ──TurnEnded──→ idle, or on to the next in line
//! ```

use super::exit_tool_definition;
use crate::error::ActonAIError;
use crate::facade::ActonAI;
use crate::llm::SamplingParams;
use crate::memory::ContextWindow;
use crate::messages::{Content, Message};
use crate::prompt::{BackgroundTurn, PromptBuilder, SharedToolSpec};
use crate::stream::CollectedResponse;
use crate::types::{ConversationId, TurnId};
use acton_reactive::prelude::*;
use futures::future::{join_all, BoxFuture};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::sync::{mpsc, watch};

/// Something to do to the conversation, in turn.
#[derive(Clone, Debug)]
pub(super) enum Operation {
    Send(SendTurn),
    Clear,
    SetSystemPrompt(Option<String>),
    /// Tell the asker that everything ahead of this has been applied.
    Acknowledge(OutboundEnvelope),
}

#[derive(Clone, Debug)]
pub(super) struct SendTurn {
    /// The user's message: text, and any images sent with it. Image data
    /// is shared, so cloning this message does not copy it.
    pub(super) content: Content,
    pub(super) token_target: Option<ActorHandle>,
    /// Where the answer goes. Closed once the caller stops waiting.
    pub(super) caller: mpsc::Sender<Result<CollectedResponse, ActonAIError>>,
}

/// Asks to hear back once every earlier operation has been applied.
#[derive(Clone, Debug)]
pub(super) struct Settle;

#[derive(Clone, Debug)]
pub(super) struct Settled;

impl Request for Settle {
    type Response = Settled;
}

/// The running turn is over.
#[derive(Clone, Debug)]
struct TurnEnded {
    turn_id: TurnId,
    /// `None` when the caller stopped waiting, which cancelled the turn.
    result: Option<Result<CollectedResponse, ActonAIError>>,
}

/// Everything a conversation is made of.
#[derive(Debug)]
pub(super) struct Dialogue {
    pub(super) runtime: ActonAI,
    pub(super) sampling: SamplingParams,
    /// Identifies this conversation on every audit entry its turns produce.
    pub(super) conversation_id: ConversationId,
    /// Applied to the history before each turn. `None` sends all of it.
    pub(super) context_window: Option<ContextWindow>,
    /// The tools of this conversation alone, registered on every turn.
    pub(super) tools: Vec<SharedToolSpec>,
    /// The history itself. The conversation's handles read it from here.
    pub(super) history: watch::Sender<Vec<Message>>,
    pub(super) history_len: Arc<AtomicUsize>,
    pub(super) system_prompt: watch::Sender<Option<String>>,
    pub(super) exit_requested: Arc<AtomicBool>,
    pub(super) exit_tool_enabled: Arc<AtomicBool>,
    /// What arrived while a turn was running.
    pub(super) waiting: VecDeque<Operation>,
    pub(super) running: Option<Running>,
}

/// The turn a send started.
#[derive(Debug)]
pub(super) struct Running {
    turn_id: TurnId,
    caller: mpsc::Sender<Result<CollectedResponse, ActonAIError>>,
    /// Stops the turn if the conversation goes first.
    _turn: BackgroundTurn,
}

#[derive(Default, Debug)]
struct ConversationActor {
    /// Always present once started: an actor's state needs a default, and a
    /// conversation has none.
    dialogue: Option<Dialogue>,
}

/// Starts the actor that runs `dialogue`.
pub(super) async fn start(dialogue: Dialogue) -> ActorHandle {
    let mut runtime = dialogue.runtime.runtime().clone();
    let mut conversation = runtime.new_actor::<ConversationActor>();
    conversation.model.dialogue = Some(dialogue);

    conversation.mutate_on::<Operation>(|actor, ctx| {
        let operation = ctx.message().clone();
        step(actor, |dialogue| dialogue.waiting.push_back(operation))
    });
    conversation.mutate_on::<Settle>(|actor, ctx| {
        let operation = Operation::Acknowledge(ctx.reply_envelope());
        step(actor, |dialogue| dialogue.waiting.push_back(operation))
    });
    conversation.mutate_on::<TurnEnded>(|actor, ctx| {
        let ended = ctx.message().clone();
        step(actor, |dialogue| dialogue.finish(ended))
    });
    conversation.start().await
}

/// Moves the dialogue on, then answers whoever was waiting for it to get there.
fn step(
    actor: &mut ManagedActor<Started, ConversationActor>,
    advance: impl FnOnce(&mut Dialogue),
) -> BoxFuture<'static, ()> {
    let handle = actor.handle().clone();
    let Some(dialogue) = actor.model.dialogue.as_mut() else {
        return Reply::ready();
    };
    advance(dialogue);
    let due = dialogue.apply_waiting(&handle);
    if due.is_empty() {
        return Reply::ready();
    }
    Reply::pending(async move {
        join_all(due.iter().map(|asker| asker.send(Settled))).await;
    })
}

impl Dialogue {
    /// Applies what is in line, up to and including the next send. Returns
    /// the askers whose place in line came up.
    fn apply_waiting(&mut self, actor: &ActorHandle) -> Vec<OutboundEnvelope> {
        let mut due = Vec::new();
        while self.running.is_none() {
            match self.waiting.pop_front() {
                Some(Operation::Send(send)) => self.start_turn(send, actor),
                Some(Operation::Clear) => self.change_history(Vec::clear),
                Some(Operation::SetSystemPrompt(prompt)) => {
                    self.system_prompt.send_replace(prompt);
                }
                Some(Operation::Acknowledge(asker)) => due.push(asker),
                None => break,
            }
        }
        due
    }

    fn start_turn(&mut self, send: SendTurn, actor: &ActorHandle) {
        let SendTurn {
            content,
            token_target,
            caller,
        } = send;
        // Gave up while waiting in line, so there is nobody to spend money for.
        if caller.is_closed() {
            return;
        }
        self.change_history(|history| history.push(Message::user(content)));

        let turn_id = TurnId::new();
        let turn = self.prompt(token_target).turn_id(turn_id.clone());
        let (hung_up, reported_as) = (caller.clone(), turn_id.clone());
        let turn = BackgroundTurn::start(actor, async move {
            let result = tokio::select! {
                result = turn.collect_caught() => Some(result),
                () = hung_up.closed() => None,
            };
            TurnEnded {
                turn_id: reported_as,
                result,
            }
        });
        self.running = Some(Running {
            turn_id,
            caller,
            _turn: turn,
        });
    }

    /// Records the answer, then hands it to the caller.
    ///
    /// In that order, so a caller that reads the history next finds it there.
    /// A turn that failed or was cancelled leaves only the user's message.
    fn finish(&mut self, ended: TurnEnded) {
        let Some(running) = self
            .running
            .take_if(|running| running.turn_id == ended.turn_id)
        else {
            return;
        };
        let Some(result) = ended.result else {
            return;
        };
        if let Ok(response) = &result {
            let answer = Message::assistant(&response.text);
            self.change_history(|history| history.push(answer));
        }
        // Fails only when the caller has just left, or has its answer.
        let _ = running.caller.try_send(result);
    }

    fn change_history(&self, change: impl FnOnce(&mut Vec<Message>)) {
        self.history.send_modify(|history| {
            change(history);
            self.history_len.store(history.len(), Ordering::SeqCst);
        });
    }

    /// The next turn, carrying the whole conversation so far.
    fn prompt(&self, token_target: Option<ActorHandle>) -> PromptBuilder {
        let history = self.history.borrow().clone();
        let history = fit_history_for_request(&self.context_window, history);
        // The conversation's tools join the injected built-in and MCP tools,
        // which keeps them behind the same policy gate and audit trail.
        let mut prompt = self
            .runtime
            .continue_with(history)
            .conversation_id(self.conversation_id.clone())
            .with_tool_specs(self.tools.iter().map(SharedToolSpec::to_tool_spec));

        if let Some(system) = self.system_prompt.borrow().as_deref() {
            prompt = prompt.system(system);
        }
        if !self.sampling.is_empty() {
            prompt = prompt.sampling(self.sampling.clone());
        }
        if self.exit_tool_enabled.load(Ordering::SeqCst) {
            let exit_requested = self.exit_requested.clone();
            prompt = prompt.with_tool(exit_tool_definition(), move |_args| {
                let exit_requested = exit_requested.clone();
                async move {
                    exit_requested.store(true, Ordering::SeqCst);
                    Ok(serde_json::json!({"status": "goodbye"}))
                }
            });
        }
        if let Some(target) = token_target {
            prompt = prompt.token_target(target);
        }
        prompt
    }
}

/// Whether a history of `tokens` is more than the window has room for.
pub(super) fn outgrew_window(cw: &ContextWindow, tokens: usize) -> bool {
    tokens > cw.available_tokens()
}

/// Applies the optional context-window truncator to `history` before the LLM
/// call. Emits a `warn!` when messages are dropped to fit, so operators can
/// see truncation happening. Returns the history to send.
///
/// Fitting also repairs the history, for instance by leaving out the
/// question of a turn that was cancelled before it was answered. That is not
/// truncation and is not reported as it: the warning is for a conversation
/// that has outgrown the window.
pub(super) fn fit_history_for_request(
    cw: &Option<ContextWindow>,
    history: Vec<Message>,
) -> Vec<Message> {
    let Some(cw) = cw else {
        return history;
    };
    let before_len = history.len();
    let before_tok = cw.estimate_total_tokens(&history);
    let fitted = cw.fit_messages(&history);
    if outgrew_window(cw, before_tok) && fitted.len() < before_len {
        let after_tok = cw.estimate_total_tokens(&fitted);
        tracing::warn!(
            dropped_messages = before_len - fitted.len(),
            dropped_tokens = before_tok.saturating_sub(after_tok),
            kept_messages = fitted.len(),
            kept_tokens = after_tok,
            max_tokens = cw.config().max_tokens,
            "truncated conversation history to fit context window",
        );
    }
    fitted
}
