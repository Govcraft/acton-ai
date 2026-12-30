//! What an open chat asks a person, and who is there to answer.
//!
//! A tool call that needs a yes is an [`AskedCall`] in the
//! [`View`](super::view::View) of its chat, so every front end shows it, in
//! whatever way it likes. Any of them answers with [`AnswerCall`]. The first
//! answer counts, and the next one hears that the question is not open any
//! more. A change to a setting that the model proposes is in the view too,
//! and [`AnswerSetting`] answers it.
//!
//! Somebody has to be there to ask. A front end says so with a [`Presence`],
//! which [`Session::attend`](super::sessions::Session::attend) gives it, and
//! holds it for as long as a person can answer. While nobody holds one, a
//! call that needs a yes goes to whoever staffs the
//! [desk](crate::approval::desk) for the whole runtime, and is refused when
//! nobody does.

use super::chat::{self, apply, Chat, ChatSession, Doing, Setup};
use super::choices;
use super::row::RowId;
use super::rules::Event;
use crate::approval::desk::{
    Answer, Answered, CallAnswered, Guard, GuardChanged, Question as CallQuestion,
};
use crate::config::tool::{
    AskThrough, ProposalAnswer, ProposalAnswered, ProposalStillOpen, ProposalWithdrawn,
    ProposeSetting, SaidWithNo,
};
use crate::config::KeepSetting;
use crate::policy::ToolInvocation;
use crate::prompt::BackgroundTurn;
use crate::types::{ProposalId, TurnId};
use acton_reactive::prelude::*;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::watch;

/// A tool call that waits for the person's yes.
///
/// [`call_parts`](crate::approval::call_parts) splits the tool and its
/// arguments into what a person has to read before they answer.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct AskedCall {
    /// Names the question in the answer.
    pub ticket: u64,
    /// The turn that made the call. It is not the one the chat runs when an
    /// agent asks that was given a part of it.
    pub turn: TurnId,
    /// The model's name for the call: the same as
    /// [`Tool::call`](super::note::Tool::call) in the answer of that turn.
    pub call: String,
    /// The tool.
    pub tool: String,
    /// What the model called it with. A call that changes a remembered fact
    /// also says what the fact reads now.
    pub arguments: Arc<Value>,
    /// The agent whose turn asks. `None` when it is the chat's own model.
    pub agent: Option<String>,
    /// The turn that gave the agent its part.
    pub delegated_by: Option<TurnId>,
    /// The turn of this chat that the agent works for. The same as
    /// [`delegated_by`](Self::delegated_by), unless an agent gave a part of
    /// its own to another. The question can be open when that turn is over,
    /// and then it stands alone.
    pub begun_by: Option<TurnId>,
    /// Whether the person is asked about every such call, so that an
    /// [`Answer::Always`](crate::approval::desk::Answer::Always) is a yes to
    /// this one alone. Don't offer it then, and don't let an earlier one
    /// answer: the question stays the person's, also when what the chat is
    /// [held to](super::view::View::guard) has changed since.
    pub each_time: bool,
}

impl AskedCall {
    /// The question `ticket` about `call`, as the approval desk asks it. The
    /// session makes these; a front end can for its own tests.
    #[must_use]
    pub fn new(ticket: u64, call: ToolInvocation) -> Self {
        Self {
            ticket,
            turn: call.turn_id,
            call: call.tool_call_id,
            tool: call.tool_name,
            arguments: Arc::new(call.arguments),
            agent: call.agent,
            delegated_by: call.delegated_by,
            begun_by: call.begun_by,
            each_time: false,
        }
    }
}

/// Somebody is there who can answer.
///
/// Each front end holds its own for as long as its person can. When the last
/// one is dropped, the questions that are open are refused, and the model is
/// told that nobody could be asked.
#[derive(Debug)]
#[must_use = "nobody is there any more once it is dropped"]
pub struct Presence {
    _held: watch::Receiver<()>,
}

impl Presence {
    pub(super) fn of(people: &watch::Sender<()>) -> Self {
        Self {
            _held: people.subscribe(),
        }
    }
}

/// To the session: the person's answer to an [`AskedCall`].
///
/// The answer to it is [`AnswerTaken`].
#[acton_message]
pub struct AnswerCall {
    ticket: u64,
    answer: Answer,
    words: Option<String>,
}

impl AnswerCall {
    /// This answer to the question `ticket`.
    #[must_use]
    pub const fn new(ticket: u64, answer: Answer) -> Self {
        Self {
            ticket,
            answer,
            words: None,
        }
    }

    /// Adds what the person wrote with a no, for the model to act on. See
    /// [`Answered::saying`].
    #[must_use]
    pub fn saying(mut self, words: impl Into<String>) -> Self {
        self.words = Some(words.into());
        self
    }
}

/// What a person answers to a change the model proposes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingAnswer {
    /// Leave it as it is.
    No,
    /// Use the value in this chat. It is kept with the saved chat.
    ForChat,
    /// Save it to the configuration, for every chat that has no value of its
    /// own. Where [`ProposeSetting::can_save`] is `false` it counts as
    /// [`ForChat`](Self::ForChat).
    AsDefault,
}

/// To the session: the person's answer to a proposal in
/// [`View::asked_settings`](super::view::View::asked_settings).
///
/// The session makes the change itself. The answer to it is
/// [`AnswerTaken`].
#[acton_message]
pub struct AnswerSetting {
    id: ProposalId,
    answer: SettingAnswer,
    words: Option<String>,
}

impl AnswerSetting {
    /// This answer to the proposal `id`.
    #[must_use]
    pub const fn new(id: ProposalId, answer: SettingAnswer) -> Self {
        Self {
            id,
            answer,
            words: None,
        }
    }

    /// Adds what the person wrote with a no, for the model to act on.
    #[must_use]
    pub fn saying(mut self, words: impl Into<String>) -> Self {
        self.words = Some(words.into());
        self
    }
}

impl Request for AnswerSetting {
    type Response = AnswerTaken;
}

/// To the session: hold the chat's tool calls to this from now on, also in
/// the turn that runs. [`View::guard`](super::view::View::guard) says it once
/// it is so. The answer to it is [`ChatGuarded`].
///
/// Under [`Guard::PlanFirst`] the session tells the model, with each message,
/// that the person wants a plan first. Give the conversation the tool to
/// show it with:
/// [`PresentPlan::install`](crate::tools::present_plan::PresentPlan::install).
#[acton_message]
pub struct GuardChat(pub Guard);

/// Reply to [`GuardChat`].
#[acton_message]
pub struct ChatGuarded {
    /// Whether it is so. `false` in a runtime with no approval desk, where
    /// nothing would hold a call back, and in a chat that closes.
    pub held: bool,
}

impl Request for GuardChat {
    type Response = ChatGuarded;
}

/// The desk did not take what the session had said already.
#[acton_message]
struct NotGuarded;

/// Reply to [`AnswerCall`] and [`AnswerSetting`].
#[acton_message]
pub struct AnswerTaken {
    /// Whether the question was open. `false` when somebody else answered
    /// it first, or its turn was stopped, and for a proposed value that the
    /// chat cannot take any more.
    pub taken: bool,
}

impl Request for AnswerCall {
    type Response = AnswerTaken;
}

/// To the session: there is a new [`Presence`].
#[acton_message]
pub(super) struct Attend;

/// Reply to [`Attend`]: questions go to the session now.
#[acton_message]
pub(super) struct Attended;

impl Request for Attend {
    type Response = Attended;
}

/// To itself: there was a moment with no [`Presence`].
#[acton_message]
struct NobodyLeft;

/// To itself: nobody waits for the answer to this question any more.
#[acton_message]
struct CallLetGo {
    ticket: u64,
}

/// What a run of the actor holds to have the person asked.
#[derive(Debug, Default)]
pub(super) struct Asking {
    /// While it is there, the desk puts the chat's questions to this actor.
    staffed: Option<watch::Sender<()>>,
    /// Waits for the last [`Presence`] to go.
    watching: Option<BackgroundTurn>,
    /// The questions the desk has open, by their tickets.
    calls: HashMap<u64, OpenCall>,
    /// Who waits for the answers to the model's proposals.
    proposals: HashMap<ProposalId, OutboundEnvelope>,
    /// What the desk holds the chat's calls to, as it said last.
    pub(super) guard: Guard,
}

#[derive(Debug)]
struct OpenCall {
    desk: OutboundEnvelope,
    /// Waits for the call to be let go of.
    watching: BackgroundTurn,
}

impl Asking {
    /// Has nobody asked any more. Returns what is to be ended.
    pub(super) fn wait_for_nothing(&mut self) -> Vec<BackgroundTurn> {
        let Self {
            watching, calls, ..
        } = std::mem::take(self);
        let calls = calls.into_values().map(|call| call.watching);
        watching.into_iter().chain(calls).collect()
    }

    /// Sends the person's answer to the desk.
    pub(super) fn answer(&mut self, answered: Answered, doing: &mut Doing) {
        if let Some(open) = self.calls.remove(&answered.ticket) {
            doing.then(async move { open.desk.send(answered).await });
        }
    }

    fn answer_proposal(&mut self, answered: ProposalAnswered, doing: &mut Doing) {
        if let Some(waits) = self.proposals.remove(&answered.id) {
            doing.then(async move { waits.send(answered).await });
        }
    }
}

pub(super) fn handlers(chat: &mut ManagedActor<Idle, ChatSession>) {
    chat.mutate_on::<Attend>(|actor, ctx| {
        let mut doing = Doing::default();
        staff(actor, &mut doing);
        let asker = ctx.reply_envelope();
        doing.then(async move { asker.send(Attended).await });
        doing.all()
    });
    chat.mutate_on::<NobodyLeft>(|actor, _| {
        actor.model.asking_person.watching = None;
        let mut doing = Doing::default();
        // Somebody may have come since.
        staff(actor, &mut doing);
        doing.all()
    });
    chat.mutate_on::<CallQuestion>(|actor, ctx| {
        let CallQuestion {
            ticket,
            invocation,
            each_time,
            mut leash,
            ..
        } = ctx.message().clone();
        let gone = async move {
            // It says nothing by its value, only by closing.
            while leash.changed().await.is_ok() {}
            CallLetGo { ticket }
        };
        let open = OpenCall {
            desk: ctx.reply_envelope(),
            watching: BackgroundTurn::start(actor.handle(), gone),
        };
        actor.model.asking_person.calls.insert(ticket, open);
        let asked = AskedCall {
            each_time,
            ..AskedCall::new(ticket, invocation)
        };
        apply(actor, |_| Event::CallAsked(asked)).0.all()
    });
    chat.mutate_on::<CallLetGo>(|actor, ctx| {
        let ticket = ctx.message().ticket;
        actor.model.asking_person.calls.remove(&ticket);
        apply(actor, |_| Event::CallLetGo { ticket }).0.all()
    });
    chat.mutate_on::<AnswerCall>(|actor, ctx| {
        let AnswerCall {
            ticket,
            answer,
            words,
        } = ctx.message().clone();
        let answered = |_| Event::CallAnswered {
            ticket,
            answer,
            words,
        };
        let (mut doing, heard) = apply(actor, answered);
        let asker = ctx.reply_envelope();
        let taken = !heard.not_open;
        doing.then(async move { asker.send(AnswerTaken { taken }).await });
        doing.all()
    });
    chat.mutate_on::<ProposeSetting>(|actor, ctx| {
        let proposal = ctx.message().clone();
        let proposals = &mut actor.model.asking_person.proposals;
        proposals.insert(proposal.id.clone(), ctx.reply_envelope());
        apply(actor, |_| Event::SettingAsked(proposal)).0.all()
    });
    chat.mutate_on::<ProposalWithdrawn>(|actor, ctx| {
        let id = ctx.message().id.clone();
        actor.model.asking_person.proposals.remove(&id);
        apply(actor, |_| Event::SettingLetGo { id }).0.all()
    });
    // Before the call has its answer, so the turn finds it at its next pause.
    chat.mutate_on::<SaidWithNo>(|actor, ctx| {
        let words = Arc::from(ctx.message().words.as_str());
        let row = RowId::new();
        apply(actor, |_| Event::SaidWithNo { row, words }).0.all()
    });
    chat.act_on::<ProposalStillOpen>(|_, _| Reply::ready());
    chat.mutate_on::<AnswerSetting>(|actor, ctx| {
        let AnswerSetting { id, answer, words } = ctx.message().clone();
        let answered = |_| Event::SettingAnswered { id, answer, words };
        let (mut doing, heard) = apply(actor, answered);
        let asker = ctx.reply_envelope();
        let taken = !heard.not_open;
        doing.then(async move { asker.send(AnswerTaken { taken }).await });
        doing.all()
    });
    chat.mutate_on::<GuardChat>(|actor, ctx| {
        let GuardChat(guard) = *ctx.message();
        let me = actor.handle().clone();
        let setup = actor.model.setup();
        let asker = ctx.reply_envelope();
        let there = setup.ai.approvals().is_some() && !setup.view.borrow().closing;
        if there {
            // A message that comes right behind this one is held to it.
            actor.model.asking_person.guard = guard;
            chat::publish(&mut actor.model);
        }
        Reply::pending(async move {
            let held = match setup.ai.approvals().filter(|_| there) {
                Some(desk) => desk.guard(setup.conversation.id(), guard).await,
                None => false,
            };
            if there && !held {
                me.send(NotGuarded).await;
            }
            asker.send(ChatGuarded { held }).await;
        })
    });
    chat.mutate_on_sync::<NotGuarded>(|actor, _| {
        actor.model.asking_person.guard = Guard::Nothing;
        chat::publish(&mut actor.model);
    });
    // Everybody hears of every chat's guard, and of its answers.
    chat.mutate_on::<GuardChanged>(|actor, ctx| {
        let GuardChanged {
            conversation,
            guard,
            ..
        } = ctx.message();
        if conversation != actor.model.setup().conversation.id() {
            return Reply::ready();
        }
        actor.model.asking_person.guard = *guard;
        chat::publish(&mut actor.model);
        Reply::ready()
    });
    chat.mutate_on::<CallAnswered>(|actor, ctx| {
        let decided = ctx.message();
        if decided.conversation.as_ref() != Some(actor.model.setup().conversation.id()) {
            return Reply::ready();
        }
        let decided = decided.clone();
        let decided = |_| Event::CallDecided {
            turn: decided.turn,
            call: decided.call,
            by: decided.by,
            words: decided.words,
        };
        apply(actor, decided).0.all()
    });
}

/// Does what the person said to a proposal. Returns whether it could be done.
pub(super) fn answer_setting(
    actor: &mut Chat,
    proposal: &ProposeSetting,
    answer: SettingAnswer,
    words: Option<String>,
    doing: &mut Doing,
) -> bool {
    let (answer, done) = match answer {
        SettingAnswer::No => (ProposalAnswer::Declined, true),
        SettingAnswer::AsDefault if proposal.can_save => {
            (ProposalAnswer::Keep(KeepSetting::Saved), true)
        }
        SettingAnswer::ForChat | SettingAnswer::AsDefault => {
            match choices::take_proposed(actor, proposal, doing) {
                Ok(()) => (ProposalAnswer::Done { saved: false }, true),
                Err(why) => {
                    tracing::warn!(%why, "a proposed value could not be used");
                    (ProposalAnswer::Withdrawn, false)
                }
            }
        }
    };
    let answered = ProposalAnswered::new(proposal.id.clone(), answer);
    let answered = match words {
        Some(words) => answered.saying_next(words),
        None => answered,
    };
    let asking = &mut actor.model.asking_person;
    asking.answer_proposal(answered, doing);
    done
}

/// Has the desk put the chat's questions to this actor while somebody is
/// there, and not a moment longer.
pub(super) fn staff(actor: &mut Chat, doing: &mut Doing) {
    let setup = actor.model.setup();
    let me = actor.handle().clone();
    let asking = &mut actor.model.asking_person;
    if !setup.stage.borrow().is_open() {
        return;
    }
    if setup.people.receiver_count() == 0 {
        asking.staffed = None;
        ask_through(&setup, None, doing);
        return;
    }
    if asking.watching.is_none() {
        let people = setup.people.clone();
        let gone = async move {
            people.closed().await;
            NobodyLeft
        };
        asking.watching = Some(BackgroundTurn::start(&me, gone));
    }
    if asking.staffed.is_some() {
        return;
    }
    let (staffed, leash) = watch::channel(());
    asking.staffed = Some(staffed);
    ask_through(&setup, Some(me.clone()), doing);
    if let Some(desk) = setup.ai.approvals().cloned() {
        doing.then(async move {
            desk.staff_conversation(setup.conversation.id(), &me, leash)
                .await;
        });
    }
}

/// Has the desk show what a fact of the chat's project says when a call is to
/// forget or correct it.
pub(super) fn show_facts(actor: &Chat, doing: &mut Doing) {
    let setup = actor.model.setup();
    if let (Some(desk), Some((memory, _))) = (
        setup.ai.approvals().cloned(),
        setup.companions.memory.clone(),
    ) {
        doing.then(async move {
            desk.show_facts_in(setup.conversation.id(), &memory).await;
        });
    }
}

/// Says who puts the model's proposals to the person.
fn ask_through(setup: &Setup, asker: Option<ActorHandle>, doing: &mut Doing) {
    if let Some(proposals) = setup.proposals.clone() {
        doing.then(async move { proposals.send(AskThrough(asker)).await });
    }
}
