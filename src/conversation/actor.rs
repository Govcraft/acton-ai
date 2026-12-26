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
use crate::memory::{CompactionRecord, ContextWindow};
use crate::messages::{Content, Message, MessageRole};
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
    /// Something the user says that asks for no answer.
    Note(String),
    Clear,
    SetSystemPrompt(Option<String>),
    /// The sampling settings of every turn sent from here on.
    SetSampling(SamplingParams),
    /// Tell the asker that everything ahead of this has been applied.
    Acknowledge(OutboundEnvelope),
}

#[derive(Clone, Debug)]
pub(super) struct SendTurn {
    /// The user's message: text, and any images sent with it. Image data
    /// is shared, so cloning this message does not copy it.
    pub(super) content: Content,
    pub(super) token_target: Option<ActorHandle>,
    /// What keeps a record of this turn, when anything does.
    pub(super) recorder: Option<crate::record::RunRecorder>,
    /// The id the caller chose for the turn, when it chose one.
    pub(super) turn_id: Option<TurnId>,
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
    /// How many messages of the history the turn was sent, counted from its
    /// end. Fewer than all of them when the history had outgrown the window.
    sent: usize,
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
                Some(Operation::Note(text)) => {
                    // Nothing cuts a user message later, so the note is
                    // sized here to the window it will be sent in.
                    let room = self
                        .context_window
                        .as_ref()
                        .map(ContextWindow::available_tokens);
                    let cap = crate::memory::note::cap_for(room);
                    let note = crate::memory::note::wrap_within(&text, cap);
                    self.change_history(|history| history.push(Message::user(note)));
                }
                Some(Operation::Clear) => self.change_history(Vec::clear),
                Some(Operation::SetSystemPrompt(prompt)) => {
                    self.system_prompt.send_replace(prompt);
                }
                Some(Operation::SetSampling(sampling)) => self.sampling = sampling,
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
            recorder,
            turn_id,
            caller,
        } = send;
        // Gave up while waiting in line, so there is nobody to spend money for.
        if caller.is_closed() {
            return;
        }
        self.change_history(|history| history.push(Message::user(content)));

        let turn_id = turn_id.unwrap_or_default();
        let (turn, sent) = self.prompt(token_target);
        let mut turn = turn.turn_id(turn_id.clone());
        if let Some(recorder) = &recorder {
            turn = turn.record(recorder);
        }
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
            sent,
            caller,
            _turn: turn,
        });
    }

    /// Records the answer, then hands it to the caller.
    ///
    /// In that order, so a caller that reads the history next finds it there.
    /// A turn that failed or was cancelled leaves only the user's message.
    ///
    /// A turn that summarized older messages to stay within its window
    /// leaves the summary in their place, so the next turn starts from the
    /// summary. Left as it was, the history would cross the same threshold
    /// on every later turn, and each of them would pay for a summary of all
    /// of it again. A summary that a failed or cancelled turn paid for is
    /// not kept: its record ends with the turn, and the next turn that needs
    /// one asks again.
    fn finish(&mut self, ended: TurnEnded) {
        let Some(running) = self
            .running
            .take_if(|running| running.turn_id == ended.turn_id)
        else {
            return;
        };
        let Some(mut result) = ended.result else {
            return;
        };
        if let Ok(response) = &mut result {
            let answer = Message::assistant(&response.text);
            self.change_history(|history| {
                fold_summaries(history, running.sent, &mut response.compactions);
                history.push(answer);
            });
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

    /// The next turn, carrying the whole conversation so far, and how many
    /// messages that came to.
    fn prompt(&self, token_target: Option<ActorHandle>) -> (PromptBuilder, usize) {
        let history = self.history.borrow().clone();
        let history = fit_history_for_request(&self.context_window, history);
        let sent = history.len();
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
        (prompt, sent)
    }
}

/// Puts each of a turn's summaries in place of the messages it covers in
/// `history`, and restates each record against `history` as it then stood.
///
/// The loop counts what a summary replaced in its own list: the `sent`
/// messages the turn started from, then the rounds the turn added. The
/// conversation holds neither the rounds nor anything else of the loop's, so
/// the count is restated here: whatever `history` held before the messages
/// that were sent had already been left out of the turn to fit the window,
/// and goes with the first summary. A caller that stores the conversation
/// can then save each record's [`elided_prefix_len`] beside its summary and
/// replay them in order to get this history back.
///
/// The last message, which is the one the turn answered, always stays a
/// message of its own. The summary carries its words too, but a stored
/// conversation should show what was asked where it was asked.
///
/// [`elided_prefix_len`]: CompactionRecord::elided_prefix_len
fn fold_summaries(history: &mut Vec<Message>, sent: usize, records: &mut [CompactionRecord]) {
    let mut unseen = history.len().saturating_sub(sent);
    for record in records {
        let system = usize::from(
            history
                .first()
                .is_some_and(|message| message.role == MessageRole::System),
        );
        let all_but_the_last = (history.len() - system).saturating_sub(1);
        record.elided_prefix_len = (unseen + record.elided_prefix_len).min(all_but_the_last);
        *history = record.adopt(history);
        unseen = 0;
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
