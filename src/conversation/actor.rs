//! The actor behind a [`Conversation`](super::Conversation).
//!
//! It owns the history and applies one [`Operation`] at a time, in the order
//! they arrived. A send takes as long as its turn does, so the turn runs off
//! the mailbox and comes back as [`TurnOver`]; whatever arrives meanwhile
//! waits in line behind it.
//!
//! ```text
//! idle ──Send──→ running ──TurnOver──→ idle, or on to the next in line
//! ```
//!
//! A [`CancelTurn`] ends the running turn early or takes a waiting one out
//! of the line. Either way the turn is answered, with an error that says it
//! was cancelled.

use super::{exit_tool_definition, AddedMessage, TurnEnded};
use crate::agents::AgentFile;
use crate::error::ActonAIError;
use crate::facade::ActonAI;
use crate::known_files::KnownFiles;
use crate::llm::SamplingParams;
use crate::memory::facts::fit_rule_to_agent;
use crate::memory::{CompactionRecord, ContextWindow};
use crate::messages::{CancelTurn, Content, Message, MessageRole};
use crate::prompt::{
    kept_rounds, streamed, BackgroundTurn, KeptWork, PromptBuilder, SentBeside, SharedToolSpec,
};
use crate::record::HistoryWindow;
use crate::stream::CollectedResponse;
use crate::types::{ConversationId, TurnId};
use acton_reactive::prelude::*;
use futures::future::{join_all, BoxFuture};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::sync::{mpsc, oneshot, watch};

/// Something to do to the conversation, in turn.
#[derive(Clone, Debug)]
pub(super) enum Operation {
    Send(SendTurn),
    /// Something the user says that asks for no answer.
    Note {
        text: String,
        /// What its opening line says.
        says: &'static str,
    },
    /// What an answer that broke off had written.
    Wrote(String),
    /// A question that was stopped before it went to the model. It stands
    /// at the end of the history, as one whose turn was stopped does.
    Unanswered(Content),
    Clear,
    SetSystemPrompt(Option<String>),
    /// The sampling settings of every turn sent from here on.
    SetSampling(SamplingParams),
    /// The provider every turn sent from here on goes to.
    SetProvider(String),
    /// Who every turn sent from here on runs as.
    SetAgent(Option<Arc<AgentFile>>),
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
    /// What keeps the files the turn's tools change, when anything does.
    pub(super) files: Option<crate::kept_files::TurnFiles>,
    /// The id the caller chose for the turn, when it chose one.
    pub(super) turn_id: Option<TurnId>,
    /// Whether this is a message sent again, which takes the place of the
    /// same message left unanswered at the end of the history.
    pub(super) again: bool,
    /// The instruction files that steer the turn, for the audit trail.
    pub(super) context_sources: Vec<crate::audit::ContextSource>,
    /// Who has what the person says while the turn runs.
    pub(super) add_from: Option<crate::config::tool::Asker>,
    /// Whether the turn goes on without images that are refused.
    pub(super) leave_out_refused_images: bool,
    /// Whether the actor that is told of the turn's end is told when the
    /// history has taken the message, too.
    pub(super) tell_when_taken: bool,
    pub(super) asker: Asker,
}

/// The history has taken a turn's message, and the turn runs. Sent to the
/// actor it reports to, ahead of its [`TurnEnded`], when
/// [asked for](super::TurnOptions::tell_when_taken).
#[acton_message]
pub(crate) struct TurnTaken {
    pub(crate) turn: TurnId,
    /// The history as the turn began, its message last.
    pub(crate) history: Vec<Message>,
}

/// Who a turn's answer goes to.
#[derive(Clone, Debug)]
pub(super) enum Asker {
    /// A caller awaiting the send. Closed once it stops waiting.
    Waiting(mpsc::Sender<Result<CollectedResponse, ActonAIError>>),
    /// An actor, which is sent a [`TurnEnded`].
    Actor(ActorHandle),
}

impl Asker {
    /// Whether nobody is waiting any more. An actor is taken to be: one
    /// that has stopped is noticed when a token cannot be delivered to it.
    fn has_left(&self) -> bool {
        match self {
            Self::Waiting(caller) => caller.is_closed(),
            Self::Actor(_) => false,
        }
    }

    /// Resolves once nobody is waiting any more.
    async fn left(&self) {
        match self {
            Self::Waiting(caller) => caller.closed().await,
            Self::Actor(_) => std::future::pending().await,
        }
    }
}

/// Asks to hear back once every earlier operation has been applied.
#[derive(Clone, Debug)]
pub(super) struct Settle;

/// The person wants this turn stopped. The [`CancelTurn`] that stops it
/// comes after this.
#[acton_message]
pub(super) struct PersonStops {
    pub(super) turn_id: TurnId,
}

#[derive(Clone, Debug)]
pub(super) struct Settled;

/// Asks what the next turn would be sent with besides its messages. Only
/// while no turn runs: what was asked for meanwhile is not in the answer.
#[acton_message]
pub(super) struct SentBesideNow {
    /// The system prompt to go by. `None` for the conversation's own.
    pub(super) system: Option<String>,
}

/// Reply to [`SentBesideNow`].
#[acton_message]
pub(super) struct SentBesideSaid(pub(super) SentBeside);

impl Request for SentBesideNow {
    type Response = SentBesideSaid;
}

impl Request for Settle {
    type Response = Settled;
}

/// The part of a context window that kept tool results may take when no
/// number was set: one in this many.
const TOOL_HISTORY_SHARE: usize = 4;

/// The running turn is over.
#[derive(Clone, Debug)]
struct TurnOver {
    turn_id: TurnId,
    /// `None` when the caller stopped waiting, which cancelled the turn.
    result: Option<Result<CollectedResponse, ActonAIError>>,
    /// What the turn streamed, when it reports to an actor.
    streamed: String,
    /// The turn's tool work, when the conversation keeps it.
    rounds: KeptWork,
}

/// Everything a conversation is made of.
#[derive(Debug)]
pub(super) struct Dialogue {
    pub(super) runtime: ActonAI,
    pub(super) sampling: SamplingParams,
    /// Identifies this conversation on every audit entry its turns produce.
    pub(super) conversation_id: ConversationId,
    /// The window this conversation's builder gave it, applied to the
    /// history before each turn when `window_is_own`. `None` sends all
    /// of it.
    pub(super) context_window: Option<ContextWindow>,
    /// Whether the window was given to this conversation by its builder.
    /// One that was stays when the provider changes. One that came from
    /// the runtime is the provider's, and changes with it.
    pub(super) window_is_own: bool,
    /// The provider the turns go to. `None` is the runtime's default.
    pub(super) provider: Option<String>,
    /// Who the turns run as: what the model is told, and which tools it has.
    pub(super) agent: watch::Sender<Option<Arc<AgentFile>>>,
    /// The tools of this conversation alone, registered on every turn.
    pub(super) tools: Vec<SharedToolSpec>,
    /// The history itself. The conversation's handles read it from here.
    pub(super) history: watch::Sender<Vec<Message>>,
    pub(super) history_len: Arc<AtomicUsize>,
    pub(super) system_prompt: watch::Sender<Option<String>>,
    pub(super) exit_requested: Arc<AtomicBool>,
    pub(super) exit_tool_enabled: Arc<AtomicBool>,
    /// Whether a turn's tool calls and their results stay in the history.
    pub(super) keep_tool_rounds: bool,
    /// Whether the turns' requests wait for room under a spending cap.
    pub(super) waits_for_room: bool,
    /// What the model knows of its files, when it has to have read those that
    /// it replaces.
    pub(super) known: Option<KnownFiles>,
    /// The cap on what tool calls returned, when one was set.
    pub(super) tool_history_tokens: Option<usize>,
    /// What the person added to the last message sent while the model worked
    /// on it, over all its tries.
    pub(super) added: watch::Sender<Vec<AddedMessage>>,
    /// The images each model has refused so far.
    pub(super) refused_images: crate::prompt::RefusedImages,
    /// What arrived while a turn was running.
    pub(super) waiting: VecDeque<Operation>,
    pub(super) running: Option<Running>,
    /// What actors are owed about turns that ended in this step, oldest
    /// first. Sent before the next message is taken.
    pub(super) reports: Vec<(ActorHandle, TurnEnded)>,
    /// The turn that has just begun, for the actor that asked to be told.
    pub(super) taken: Option<(ActorHandle, TurnTaken)>,
}

/// The turn a send started.
#[derive(Debug)]
pub(super) struct Running {
    turn_id: TurnId,
    /// How many messages of the history the turn was sent, counted from its
    /// end. Fewer than all of them when the history had outgrown the window.
    sent: usize,
    asker: Asker,
    /// Ends the turn early, as cancelled. Used once.
    cancel: Option<oneshot::Sender<()>>,
    /// Whether the person asked for that.
    by_the_person: bool,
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
    conversation.act_on::<SentBesideNow>(|actor, ctx| {
        let Some(dialogue) = &actor.model.dialogue else {
            return Reply::ready();
        };
        let (next, _) = dialogue.prompt(None, ctx.message().system.as_deref());
        let said = SentBesideSaid(next.sent_beside());
        let asker = ctx.reply_envelope();
        Reply::pending(async move { asker.send(said).await })
    });
    conversation.mutate_on::<TurnOver>(|actor, ctx| {
        let ended = ctx.message().clone();
        step(actor, |dialogue| dialogue.finish(ended))
    });
    conversation.mutate_on::<CancelTurn>(|actor, ctx| {
        let turn_id = ctx.message().turn_id.clone();
        step(actor, |dialogue| dialogue.cancel(&turn_id))
    });
    conversation.mutate_on_sync::<PersonStops>(|actor, ctx| {
        let dialogue = actor.model.dialogue.as_mut();
        let running = dialogue.and_then(|dialogue| dialogue.running.as_mut());
        if let Some(running) = running.filter(|running| running.turn_id == ctx.message().turn_id) {
            running.by_the_person = true;
        }
    });
    // Before the actor starts, so it never holds a turn it could not be
    // told to cancel.
    conversation.handle().subscribe::<CancelTurn>().await;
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
    let reports = std::mem::take(&mut dialogue.reports);
    let taken = dialogue.taken.take();
    let inner = dialogue.runtime.inner.clone();
    if due.is_empty() && reports.is_empty() && taken.is_none() {
        return Reply::ready();
    }
    Reply::pending(async move {
        // In the order the turns ended. The history already holds them.
        for (receiver, ended) in reports {
            let turn_id = ended.turn_id.clone();
            receiver.send(ended).await;
            crate::prompt::tell_when_settled(
                &inner.turns,
                &inner.turns_stopped,
                turn_id,
                &receiver,
            )
            .await;
        }
        // One turn runs at a time, so this one began after those had ended.
        if let Some((receiver, taken)) = taken {
            receiver.send(taken).await;
        }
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
                Some(Operation::Note { text, says }) => {
                    // Nothing cuts a user message later, so the note is
                    // sized here to the window it will be sent in.
                    let room = self.window().as_ref().map(ContextWindow::available_tokens);
                    let cap = crate::memory::note::cap_for(room);
                    let note = crate::memory::note::wrap_saying(says, &text, cap);
                    self.change_history(|history| history.push(Message::user(note)));
                }
                Some(Operation::Wrote(text)) => {
                    self.change_history(|history| history.push(Message::assistant(text)));
                }
                Some(Operation::Unanswered(content)) => {
                    self.added.send_replace(Vec::new());
                    self.change_history(|history| history.push(Message::user(content)));
                }
                Some(Operation::Clear) => {
                    self.added.send_replace(Vec::new());
                    self.change_history(Vec::clear);
                    self.known = self.known.as_ref().map(KnownFiles::for_another);
                }
                Some(Operation::SetSystemPrompt(prompt)) => {
                    self.system_prompt.send_replace(prompt);
                }
                Some(Operation::SetSampling(sampling)) => self.sampling = sampling,
                Some(Operation::SetProvider(name)) => {
                    // Each provider has a window sized for its model,
                    // which `window` reads for the provider in use.
                    self.provider = Some(name);
                }
                Some(Operation::SetAgent(agent)) => {
                    self.agent.send_replace(agent);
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
            recorder,
            files,
            turn_id,
            again,
            context_sources,
            add_from,
            leave_out_refused_images,
            tell_when_taken,
            asker,
        } = send;
        // Gave up while waiting in line, so there is nobody to spend money for.
        if asker.has_left() {
            return;
        }
        let asked = Message::user(content);
        if !(again && was_sent_last(&self.history.borrow(), &asked, &self.said_meanwhile())) {
            self.added.send_replace(Vec::new());
            self.change_history(|history| history.push(asked));
        }

        let turn_id = turn_id.unwrap_or_default();
        if let (true, Asker::Actor(receiver)) = (tell_when_taken, &asker) {
            let taken = TurnTaken {
                turn: turn_id.clone(),
                history: self.history.borrow().clone(),
            };
            self.taken = Some((receiver.clone(), taken));
        }
        let (turn, sent) = self.prompt(token_target, None);
        let mut turn = turn
            .turn_id(turn_id.clone())
            .context_sources(context_sources);
        if let Asker::Actor(receiver) = &asker {
            turn = turn.report_to(receiver);
        }
        if let Some(recorder) = &recorder {
            turn = turn.record(recorder);
        }
        if let Some(files) = &files {
            turn = turn.keep_files(files);
        }
        // Only an actor is told what a stopped turn had streamed.
        let (mut turn, mut heard) = match &asker {
            Asker::Actor(_) => {
                let (turn, heard) = turn.hearing();
                (turn, Some(heard))
            }
            Asker::Waiting(_) => (turn, None),
        };
        let can_be_added_to = add_from.is_some();
        if let Some(add_from) = add_from {
            turn = turn.add_from(add_from);
        }
        if leave_out_refused_images {
            turn = turn.without_images(self.refused_images.clone());
        }
        let (turn, mut kept) = if self.keep_tool_rounds {
            let (turn, kept) = turn.keeping_rounds();
            (turn, Some(kept))
        } else if can_be_added_to || leave_out_refused_images {
            let (turn, kept) = turn.keeping_what_is_said();
            (turn, Some(kept))
        } else {
            (turn, None)
        };
        let (hung_up, reported_as) = (asker.clone(), turn_id.clone());
        let (cancel, mut cancelled) = oneshot::channel();
        let turn = BackgroundTurn::start(actor, async move {
            // Whichever branch wins, the turn's future is dropped here before
            // anything is reported, so no token of it follows the report.
            let result = tokio::select! {
                result = turn.collect_caught() => Some(result),
                () = hung_up.left() => None,
                Ok(()) = &mut cancelled => Some(Err(ActonAIError::turn_cancelled())),
            };
            TurnOver {
                turn_id: reported_as,
                result,
                streamed: heard.as_mut().map(streamed).unwrap_or_default(),
                // Read after the turn's future is gone, so this is all of
                // what it will ever say.
                rounds: kept.as_mut().map(kept_rounds).unwrap_or_default(),
            }
        });
        self.running = Some(Running {
            turn_id,
            sent,
            asker,
            cancel: Some(cancel),
            by_the_person: false,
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
    fn finish(&mut self, mut ended: TurnOver) {
        let Some(running) = self
            .running
            .take_if(|running| running.turn_id == ended.turn_id)
        else {
            return;
        };
        if running.by_the_person {
            ended.rounds.stopped_by_the_person();
        }
        // Known from now on, however the turn ended.
        if let Some(known) = ended.rounds.refused_images.take() {
            self.refused_images = known;
        }
        let Some(mut result) = ended.result else {
            // The caller stopped waiting. What the turn had done by then
            // still happened.
            self.remember_added(&ended.rounds);
            self.keep(ended.rounds);
            return;
        };
        let added = ended.rounds.said_ids();
        self.remember_added(&ended.rounds);
        match &mut result {
            Ok(response) => {
                let mut answer = Message::assistant(&response.text);
                answer.reasoning_state = ended.rounds.reasoning.take();
                // A summary the turn made may hold the rounds from before
                // it, so those are left to the summary.
                let rounds = if response.compactions.is_empty() {
                    ended.rounds.all()
                } else {
                    ended.rounds.beside_the_summary()
                };
                self.change_history(|history| {
                    fold_summaries(history, running.sent, &mut response.compactions);
                    history.extend(rounds);
                    history.push(answer);
                    self.cap_tool_results(history);
                });
            }
            // No summary of a turn that did not answer is kept, so all of
            // its rounds are.
            Err(_) => self.keep(ended.rounds),
        }
        let over = TurnEnded::new(running.turn_id, result)
            .with_partial(ended.streamed)
            .with_added(added);
        self.answer(running.asker, over);
    }

    /// Adds the tool work of a turn that did not answer to the history,
    /// after the message it was working on.
    fn keep(&mut self, work: KeptWork) {
        let rounds = work.all();
        if !rounds.is_empty() {
            self.change_history(|history| {
                history.extend(rounds);
                self.cap_tool_results(history);
            });
        }
    }

    /// What the person added to the last message sent, as the history has it.
    fn said_meanwhile(&self) -> Vec<Message> {
        messages_of(&self.added.borrow())
    }

    /// Notes what the person added to a turn that is over.
    fn remember_added(&self, work: &KeptWork) {
        if !work.said.is_empty() {
            let said = work.said.iter().cloned();
            self.added.send_modify(|added| added.extend(said));
        }
    }

    /// Holds what the kept tool calls returned to the cap, once a turn has
    /// added its own: the number that was set, or a quarter of the window.
    /// Only here, at the end of a turn, so the history a turn was sent is
    /// the history the next one starts from unless the cap was passed.
    fn cap_tool_results(&self, history: &mut [Message]) {
        let Some(window) = self.window() else {
            return;
        };
        let cap = self
            .tool_history_tokens
            .unwrap_or(window.config().max_tokens / TOOL_HISTORY_SHARE);
        let replaced = window.cap_tool_results(history, cap);
        if replaced > 0 {
            tracing::debug!(replaced, cap, "older tool results left the history");
        }
    }

    /// Hands a turn's result to whoever asked for it.
    fn answer(&mut self, asker: Asker, ended: TurnEnded) {
        match asker {
            // Fails only when the caller has just left, or has its answer.
            Asker::Waiting(caller) => drop(caller.try_send(ended.result)),
            Asker::Actor(receiver) => self.reports.push((receiver, ended)),
        }
    }

    /// Stops the turn `turn_id` if it is this conversation's.
    ///
    /// The running turn is told to end, and reports back as cancelled like
    /// any other ending. It leaves the history what a caller that stopped
    /// waiting leaves: the user's message without an answer. A turn still
    /// in line is taken out before it has touched the history at all.
    fn cancel(&mut self, turn_id: &TurnId) {
        if let Some(running) = self
            .running
            .as_mut()
            .filter(|running| &running.turn_id == turn_id)
        {
            if let Some(cancel) = running.cancel.take() {
                // Fails only when the turn has just ended by itself.
                let _ = cancel.send(());
            }
            return;
        }
        let in_line = self.waiting.iter().position(|operation| {
            matches!(operation, Operation::Send(send) if send.turn_id.as_ref() == Some(turn_id))
        });
        if let Some(Operation::Send(send)) = in_line.and_then(|at| self.waiting.remove(at)) {
            self.answer(
                send.asker,
                TurnEnded::new(turn_id.clone(), Err(ActonAIError::turn_cancelled())),
            );
        }
    }

    /// The window the history is cut to now: the one this conversation's
    /// builder gave it, or else the runtime's for the provider in use,
    /// read each time because a setting can size it again while the
    /// runtime runs.
    fn window(&self) -> Option<ContextWindow> {
        if self.window_is_own {
            return self.context_window.clone();
        }
        match &self.provider {
            Some(provider) => self.runtime.context_window_for(provider),
            None => self.runtime.context_window(),
        }
    }

    fn change_history(&self, change: impl FnOnce(&mut Vec<Message>)) {
        self.history.send_modify(|history| {
            change(history);
            self.history_len.store(history.len(), Ordering::SeqCst);
        });
    }

    /// The next turn, carrying the whole conversation so far, and how many
    /// messages that came to. With a `system` prompt it goes by that one, and
    /// not by the conversation's own.
    fn prompt(
        &self,
        token_target: Option<ActorHandle>,
        system: Option<&str>,
    ) -> (PromptBuilder, usize) {
        let history = self.history.borrow().clone();
        let history = fit_history_for_request(&self.window(), history);
        let sent = history.len();
        // The conversation's tools join the injected built-in and MCP tools,
        // which keeps them behind the same policy gate and audit trail.
        let mut prompt = self
            .runtime
            .continue_with(history)
            .conversation_id(self.conversation_id.clone())
            .keeps_tool_work(self.keep_tool_rounds)
            .with_tool_specs(self.tools.iter().map(SharedToolSpec::to_tool_spec));

        if self.waits_for_room {
            prompt = prompt.wait_for_room();
        }
        if let Some(known) = &self.known {
            prompt = prompt.knowing_files(known);
        }
        if self.window_is_own {
            prompt = prompt.history_window(HistoryWindow::of(self.context_window.as_ref()));
        }
        if let Some(provider) = &self.provider {
            prompt = prompt.provider(provider.clone());
        }
        let agent = self.agent.borrow().clone();
        let own = self.system_prompt.borrow().clone();
        let system = system.map(str::to_string).or(own);
        let system = match &agent {
            Some(agent) => {
                let told = system.unwrap_or_default();
                let told = fit_rule_to_agent(told, |tool| agent.may_use(tool));
                Some(agent.after(&told))
            }
            None => system,
        };
        if let Some(system) = system {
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
        // After every tool there is, the one that ends the chat too.
        if let Some(tools) = agent.as_ref().and_then(|agent| agent.tools.as_ref()) {
            let tools: Vec<_> = tools.iter().map(String::as_str).collect();
            prompt = prompt.only_tools(&tools);
        }
        if let Some(target) = token_target {
            prompt = prompt.token_target(target);
        }
        (prompt, sent)
    }
}

/// What was `added` to a turn, as the history has it: a user message each.
pub(super) fn messages_of(added: &[AddedMessage]) -> Vec<Message> {
    let said = added.iter();
    said.map(|said| Message::user(said.content.clone()))
        .collect()
}

/// Whether `history` ends with `asked` and no answer to it: what a turn
/// that failed or was stopped leaves behind.
///
/// Tool work that such a turn left after the message is not an answer: a
/// message sent again takes up where that work stopped. Nor is what the
/// person `added` to the turn while it ran.
pub(crate) fn was_sent_last(history: &[Message], asked: &Message, added: &[Message]) -> bool {
    let mut added = added.iter().rev().peekable();
    history
        .iter()
        .rev()
        .find(|message| !is_tool_work(message) && added.next_if_eq(message).is_none())
        == Some(asked)
}

/// Whether `message` is part of a tool round: the model's request for
/// calls, or the result of one.
pub(crate) fn is_tool_work(message: &Message) -> bool {
    match message.role {
        MessageRole::Tool => true,
        MessageRole::Assistant => message
            .tool_calls
            .as_ref()
            .is_some_and(|calls| !calls.is_empty()),
        _ => false,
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
