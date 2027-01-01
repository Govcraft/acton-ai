//! The actor that runs one open chat.
//!
//! A front end sends it what the person does ([`Submit`], [`Stop`],
//! [`Clear`], [`Close`] and the rest) and draws the [`View`] it publishes.
//! Any number of front ends can do that at the same time. What happens is
//! decided by the [`Rules`]; the actor carries their effects out.
//!
//! No handler waits for a model, a command or the store. Each of them
//! answers with one more message.
//!
//! [`OpenSession`](super::sessions::OpenSession) starts one under the
//! [`Sessions`](super::sessions::Sessions) of a runtime, which starts it
//! again should it stop. It then takes the chat up from the last view: a
//! turn that ran is stopped and kept with what it had written, and what was
//! not saved is saved.

use super::asked;
use super::back::{self, Going};
use super::beside::{self, Beside};
use super::broke_off::Unfinished;
use super::choices::{self, Choices};
use super::companions::{About, Companions, FilesAsked, Prepared};
use super::errand::{Errand, ErrandOver, StopErrand, YourTurn};
use super::ledger::{self, is_missing, Held, Ledger, NotKept, Place};
use super::next;
use super::note::{self, AnsweredBy, Receipt, Returned, Sent};
use super::room;
use super::row::{self, Command, Printed, Question, RowId, What};
use super::rules::{Effect, Event, Outcome, Refusal, Rules};
use super::sessions::SessionOver;
use super::took;
use super::view::{EndedTurn, View};
use super::when_done;
use crate::accounting::UsageSnapshot;
use crate::agents::{is_told, RanAs};
use crate::approval::desk::{Answered, CallAnswered, Guard, GuardChanged};
use crate::config::conversation::Finds;
use crate::config::tool::PersonSpoke;
use crate::config::{ConfigChanged, ConfigReloaded};
use crate::conversation::{
    Added, Addition, AnythingToAdd, Conversation, RoundStarted, StreamToken, ToolEnded,
    ToolStarted, TurnEnded, TurnOptions, TurnSettled, TurnTaken,
};
use crate::error::ActonAIError;
use crate::facade::{ActonAI, ProvidersChanged};
use crate::input::Goes;
use crate::kept_files::LetGoOfFiles;
use crate::llm::StoodIn;
use crate::memory::{ConversationCleared, MemoryNews, NewsTold, ReleaseSession};
use crate::messages::{Content, Message, TurnLifecycle};
use crate::projects::work::coordinator::PersonWrote;
use crate::projects::work::news_of_the_version;
use crate::projects::work::reports::ReportsTold;
use crate::prompt::BackgroundTurn;
use crate::providers::ProviderInfo;
use crate::record::{HistoryRoom, LetGo, Recorded, TurnEnding, TurnOver};
use crate::shell::{
    command_in, note_of_a_lost, CommandEnded, CommandPrinted, Ending, OutputLine, OutputShown,
    RunCommand, StopCommand,
};
use crate::skills::{skills_noted, SkillRegistry, SkillsTold};
use crate::stream::CollectedResponse;
use crate::tools::plan::UPDATE_PLAN_TOOL;
use crate::tools::present_plan::{PLAN_NOTE, PLAN_NOTE_BESIDE_UPDATE_PLAN};
use crate::types::{CommandId, ConversationId, MessageId, TurnId};
use acton_reactive::prelude::*;
use futures::future::BoxFuture;
use runtime::sync::watch;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

/// How long closing a chat may take when nobody says: long enough for one
/// save the store does not answer.
pub const CLOSE_LIMIT: Duration =
    Duration::from_secs(super::open::STORE_REPLY.as_secs().saturating_add(10));

/// How long a chat that closes waits until what it had running has stopped.
/// Each stops at once, unless it blocks its thread.
const STOPS_WITHIN: Duration = Duration::from_secs(1);

/// How often a view is published while the model writes, at most. Each one
/// holds the whole answer so far, so one for every piece of a long answer
/// would copy it over and over. Everything else is shown at once.
const PACE: Duration = Duration::from_millis(40);

/// How long a turn that has ended waits for the last of what was decided in
/// it, and then for the count of what it used. It is over then in any case.
const HEARING: Duration = Duration::from_secs(5);

/// How long a turn that has ended waits for a tool of it to let go. The chat
/// goes on then, and the tool runs down beside it.
const LETTING_GO: Duration = Duration::from_secs(10);

/// To the session: the person sent something.
///
/// It is a question for the model, or in a chat whose person can run
/// commands, a command that begins with [`MARK`](crate::shell::MARK). It
/// waits in the queue while something else runs. **Send only what the
/// person entered.** The answer is [`Submitted`].
#[acton_message]
pub struct Submit {
    row: RowId,
    said: Question,
    goes: Goes,
    printer: Option<Printer>,
}

impl Submit {
    /// Sends `said`.
    #[must_use]
    pub fn new(said: Question) -> Self {
        Self {
            row: RowId::new(),
            said,
            goes: Goes::default(),
            printer: None,
        }
    }

    /// Lets it go when `goes` says, should a turn be running. A question
    /// goes into that turn at its next pause unless this says otherwise, so
    /// the model can change course without being stopped.
    #[must_use]
    pub const fn going(mut self, goes: Goes) -> Self {
        self.goes = goes;
        self
    }

    /// Shows what it prints, should it be a command, through `front_end`,
    /// which is sent [`CommandStarted`](crate::shell::CommandStarted),
    /// [`CommandPrinted`] and [`CommandEnded`] and sets the pace. `room` is
    /// how many columns and rows there are. The command stops when that
    /// actor does.
    #[must_use]
    pub fn printing_to(mut self, front_end: &ActorHandle, room: (u16, u16)) -> Self {
        self.printer = Some(Printer {
            to: front_end.clone(),
            room,
        });
        self
    }

    /// Names it: the row it will be, in the queue and in the chat.
    #[must_use]
    pub const fn row(&self) -> &RowId {
        &self.row
    }
}

/// Where a command's output is shown.
#[derive(Clone, Debug)]
struct Printer {
    to: ActorHandle,
    room: (u16, u16),
}

/// Reply to [`Submit`].
#[acton_message]
pub struct Submitted {
    /// The row that was named.
    pub row: RowId,
    /// Why it was not taken. `None` when it runs or waits.
    pub refused: Option<Refusal>,
}

impl Request for Submit {
    type Response = Submitted;
}

/// To the session of a project's coordinator, from the project: tasks have
/// news. It goes on by itself when nothing runs or waits.
#[acton_message]
pub(crate) struct TasksHaveNews;

/// To the same session, from the project: the person stopped everything. The
/// turn that runs stops, and no [news](TasksHaveNews) begins another until
/// they send something, also where it was on its way already.
#[acton_message]
pub(crate) struct TasksStopped;

/// To the session: stop the turn or the command that will be this row.
///
/// It does nothing to a later one. The view shows that it stops.
#[acton_message]
pub struct Stop {
    /// The row, as [`RunningTurn::row`](super::view::RunningTurn::row) or
    /// [`RunningCommand::row`](super::view::RunningCommand::row) names it.
    pub row: RowId,
}

/// To the session: the person wants a message back that waits, to change or
/// drop it. Nothing happens when it does not wait any more.
#[acton_message]
pub struct TakeBack {
    /// The message.
    pub row: RowId,
}

/// To the session: send the next message that waits, although the answer
/// before it failed. While that answer is still being saved, the message goes
/// right after.
#[acton_message]
pub struct SendNext;

/// To the session: put the last question to the model again.
/// [`View::retry`] says what that would be. It does nothing after
/// [`Pause`], when the model is about to be replaced. While a
/// [choice](super::choices::ChatSettings::choosing) waits it waits too, and
/// it is dropped when a move to another provider is refused: it was meant
/// for that one. While the last answer is still being saved it waits for
/// that.
#[acton_message]
pub struct TryAgain;

/// To the session: what waits stays where it is until [`Resume`].
#[acton_message]
pub struct Pause;

/// To the session: what waits stays until the person sends it with
/// [`SendNext`], whatever is answered meanwhile.
///
/// For messages that were meant for a model that did not take over. Send it
/// before [`Resume`]. When nothing waits it does nothing. What the person
/// sends afterwards goes at once if nothing runs, ahead of what is held. An
/// [errand](super::errand) among what is held waits with the rest, in its
/// place. Once the next one is sent, the others follow as usual.
#[acton_message]
pub struct Hold;

/// To the session: what waits may go again.
#[acton_message]
pub struct Resume;

/// To the session: begin again under the same name, with nothing said.
///
/// What was said before stays in the store. The answer is [`Cleared`].
#[acton_message]
pub struct Clear;

/// Reply to [`Clear`].
#[acton_message]
pub struct Cleared {
    /// Whether it was done. It is not while something runs, waits or is
    /// being saved, or while the chat closes.
    pub done: bool,
}

impl Request for Clear {
    type Response = Cleared;
}

/// To the session: stop what runs, save what is not saved, and let go of the
/// chat.
///
/// The answer is [`Closed`], once all of that is over. Ask with
/// [`ask_with_timeout`](ActorHandle::ask_with_timeout) and more time than
/// the limit it was given.
#[acton_message]
pub struct Close {
    within: Duration,
    /// Whether the program ends, and not only the chat.
    is_cut: bool,
}

impl Close {
    /// Closes the chat within [`CLOSE_LIMIT`].
    #[must_use]
    pub const fn new() -> Self {
        Self::within(CLOSE_LIMIT)
    }

    /// Closes the chat after `limit` at the latest, also when something has
    /// not come to its end by then.
    #[must_use]
    pub const fn within(limit: Duration) -> Self {
        Self {
            within: limit,
            is_cut: false,
        }
    }

    /// The same, because the program ends without the person having left the
    /// chat: its terminal was closed, or the system stops it. A turn that
    /// runs then ends as [`CutOff`](note::Ending::CutOff) and not as
    /// [`Left`](note::Ending::Left).
    #[must_use]
    pub const fn as_the_program_ends(mut self) -> Self {
        self.is_cut = true;
        self
    }
}

impl Default for Close {
    fn default() -> Self {
        Self::new()
    }
}

/// Reply to [`Close`].
#[acton_message]
pub struct Closed {
    /// The chat as it was left. [`View::unsaved`] names what the store does
    /// not have.
    pub view: View,
}

impl Request for Close {
    type Response = Closed;
}

/// Broadcast: the store has a turn of an open chat.
#[acton_message]
pub struct TurnSaved {
    /// The conversation.
    pub conversation: ConversationId,
    /// The turn.
    pub turn: TurnId,
}

/// Broadcast: the store has something of an open chat that is no turn: a
/// command the person ran, or that files were put back as they were.
#[acton_message]
pub struct NoteSaved {
    /// The conversation.
    pub conversation: ConversationId,
    /// The row that shows it.
    pub row: RowId,
}

/// Broadcast: a chat is not open any more.
#[acton_message]
pub struct SessionClosed {
    /// The conversation.
    pub conversation: ConversationId,
    /// The conversation the chat goes on as, under the same name, when the
    /// person [went back](super::back::GoBack) on it. Open that name again.
    pub goes_on: Option<ConversationId>,
}

/// To itself: take the chat up, if nothing else has come yet.
#[acton_message]
struct Begin;

/// A turn that was [left off](leave_off) is over.
#[acton_message]
struct Interrupted {
    turn: TurnId,
}

/// The session has heard of everything that others say about a turn.
#[acton_message]
struct AllHeard {
    turn: TurnId,
    /// What the runtime has used, this turn included. `None` when it does
    /// not count, or did not say.
    counted: Option<Box<UsageSnapshot>>,
}

/// To itself: a tool of the turn may take as long as this to let go.
#[acton_message]
struct NotSettled {
    turn: TurnId,
}

/// What the record of a turn says, or why there is none.
#[acton_message]
struct RecordMade {
    turn: TurnId,
    result: Result<Recorded, Arc<str>>,
}

/// The conversation has heard of a command that is over.
#[acton_message]
struct CommandNoted {
    row: RowId,
    ran: Command,
}

/// The store answered, or did not.
#[acton_message]
struct SaveOver {
    row: RowId,
    /// How much of what the row left the store has: see [`Ledger::sends`].
    kept: usize,
    result: Result<(), NotKept>,
}

/// The store answered about the turn that runs, or did not.
#[acton_message]
struct KeptSoFar {
    row: RowId,
    result: Result<(), NotKept>,
}

/// To itself: what the model wrote since the last view may be shown.
#[acton_message]
struct ShowWriting;

/// To itself: everything about the chat's turns is sent, so the one who
/// records them can be let go of.
#[acton_message]
struct LetGoOfRecords;

/// The last record is written, or nobody writes any.
#[acton_message]
struct RecordsLetGo;

/// Closing has taken as long as it may.
#[acton_message]
struct CloseOverdue;

/// What stays the same for as long as the chat is open, however often the
/// actor starts.
pub(super) struct Setup {
    pub(super) ai: ActonAI,
    pub(super) conversation: Conversation,
    /// Runs the person's commands. `None` when they can run none.
    pub(super) shell: Option<ActorHandle>,
    /// `None` for a chat that is not saved.
    pub(super) place: Option<Place>,
    /// How it finds what answers in it.
    pub(super) opening: Opening,
    /// Whom it asks before each question.
    pub(super) companions: Companions,
    /// Whether a turn fails when an image is refused.
    pub(super) every_image: bool,
    /// Everybody who is there to answer listens to it.
    pub(super) people: tokio::sync::watch::Sender<()>,
    /// Everybody who holds the chat open listens to it.
    pub(super) holders: tokio::sync::watch::Sender<()>,
    /// Holds the rules for the settings a model proposes. `None` when it can
    /// propose none.
    pub(super) proposals: Option<ActorHandle>,
    pub(super) sessions: ActorHandle,
    /// The chat as it is shown, which is also where a new run of the actor
    /// takes it up.
    pub(super) view: watch::Sender<View>,
    pub(super) carried: watch::Sender<Carried>,
    /// Says to whoever holds the session that the chat is over.
    pub(super) stage: watch::Sender<Stage>,
}

/// What a chat was opened with that says which provider answers in it.
#[derive(Clone, Debug, Default)]
pub(super) struct Opening {
    /// Whether nothing had been said in it when it was opened.
    pub(super) began_empty: bool,
    /// What answers in a chat with no provider of its own, when that is not
    /// the default.
    pub(super) standing_in: Option<String>,
    /// Whether a model that is not among the providers is gone.
    pub(super) every_model_listed: bool,
}

impl Opening {
    /// What there is to go on with the chat, of `providers`, while it is
    /// `empty` or not.
    pub(super) fn finds<'a>(&'a self, providers: &'a [ProviderInfo], empty: bool) -> Finds<'a> {
        let mut finds = Finds::new(providers);
        if let Some(name) = &self.standing_in {
            finds = finds.standing_in(name);
        }
        if empty {
            finds = finds.in_an_empty_chat();
        }
        if self.every_model_listed {
            finds = finds.with_every_model_listed();
        }
        finds
    }
}

/// How far a session is with letting go of its chat.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stage {
    /// Its actor answers.
    Open,
    /// Its actor is about to stop. What is sent to it now may be lost.
    Leaving,
    /// Whoever opens the chat next finds it whole.
    Left,
}

impl Stage {
    pub(super) const fn is_open(self) -> bool {
        matches!(self, Self::Open)
    }
}

impl Setup {
    /// Whether nothing was ever said in the chat. What it was opened with
    /// says that only until its first question.
    pub(super) fn is_empty(&self) -> bool {
        self.opening.began_empty && self.conversation.history().is_empty()
    }

    /// What there is to go on with the chat, of `providers`.
    pub(super) fn finds<'a>(&'a self, providers: &'a [ProviderInfo]) -> Finds<'a> {
        self.opening.finds(providers, self.is_empty())
    }
}

impl Setup {
    /// Lets go of all that is held for the chat, of the store's claim last,
    /// and says that it is closed. `goes_on` is the conversation it goes on
    /// as, if it does.
    async fn let_go(&self, broker: &BrokerRef, goes_on: Option<ConversationId>) {
        let conversation = self.conversation.id().clone();
        if let Some(kept) = &self.companions.files {
            let conversation = conversation.clone();
            kept.send(LetGoOfFiles { conversation }).await;
        }
        if let Some(records) = &self.companions.records {
            // It was let go of already, unless closing took too long.
            records.send(LetGo::new(conversation.clone())).await;
        }
        if let (Some(desk), Some(_)) = (self.ai.approvals(), &self.companions.memory) {
            desk.show_no_facts_in(&conversation).await;
        }
        if let Some(place) = &self.place {
            let name = place.session.clone();
            place.store.send(ReleaseSession { name }).await;
        }
        self.stage.send_replace(Stage::Left);
        let closed = SessionClosed {
            conversation,
            goes_on,
        };
        broker.broadcast(closed).await;
    }

    /// The same for a chat whose actor failed too often to be started again,
    /// and so cannot do it itself.
    pub(super) async fn let_go_of_failed(&self, broker: &BrokerRef) {
        if let Some(desk) = self.ai.approvals() {
            desk.guard(self.conversation.id(), Guard::Nothing).await;
        }
        if let Some(records) = &self.companions.records {
            let over = self.carried.borrow().to_record.clone();
            for over in over {
                records.send(over).await;
            }
        }
        self.let_go(broker, None).await;
    }
}

impl fmt::Debug for Setup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Setup")
            .field("conversation", self.conversation.id())
            .field("place", &self.place)
            .finish_non_exhaustive()
    }
}

/// A question on its way to the conversation.
#[derive(Debug)]
struct Asking {
    turn: TurnId,
    /// The answer before it, when that broke off.
    unfinished: Option<Unfinished>,
    /// Whether it stands in the conversation already.
    again: bool,
    content: Content,
    options: TurnOptions,
}

/// A turn that is over.
#[derive(Clone, Debug)]
struct Ended {
    turn: TurnId,
    result: Result<CollectedResponse, ActonAIError>,
    /// How long it took. `None` when nobody saw it end.
    elapsed: Option<Duration>,
    /// What it took. For one that was not answered only its record says so.
    receipt: Option<Receipt>,
    /// What it took in.
    added: Vec<MessageId>,
    /// Whether everybody was heard who says something about it.
    heard: bool,
    /// Whether nothing of it runs any more either.
    settled: bool,
    /// Whether what still runs was waited for long enough.
    waited_for: bool,
    record: Option<Result<Recorded, Arc<str>>>,
}

impl Ended {
    /// One that this actor knows to be over by itself.
    const fn known(turn: TurnId, error: ActonAIError) -> Self {
        Self {
            turn,
            result: Err(error),
            elapsed: None,
            receipt: None,
            added: Vec::new(),
            heard: true,
            settled: true,
            waited_for: false,
            record: None,
        }
    }

    fn outcome(&self) -> Outcome {
        let outcome = match &self.result {
            Ok(response) => Outcome {
                images_left_out: response.images_left_out.clone().map(Arc::new),
                cut_at_limit: response.is_truncated(),
                ..Outcome::answered(response.text.as_str())
            },
            Err(error) if error.is_turn_cancelled() => Outcome::stopped(),
            Err(error) => Outcome::failed(why_it_failed(error)),
        };
        Outcome {
            elapsed: self.elapsed,
            receipt: self.receipt,
            ..outcome
        }
    }

    /// The same, for its record.
    fn ending(&self) -> TurnEnding {
        match &self.result {
            Ok(response) => TurnEnding::answered(response),
            Err(error) if error.is_turn_cancelled() => TurnEnding::Stopped,
            Err(error) => TurnEnding::Failed {
                why: error.to_string(),
            },
        }
    }
}

/// Why a turn failed, for the person who reads the chat. One that was only
/// too long goes on from where it is, unlike in a job.
fn why_it_failed(error: &ActonAIError) -> String {
    if error.is_tool_rounds_exceeded() {
        format!("{error}. What it did is kept, and it goes on when you write to it or try again")
    } else {
        error.to_string()
    }
}

/// What a new run of the actor has to know besides the view.
#[derive(Clone, Debug, Default)]
pub(super) struct Carried {
    pub(super) ledger: Ledger,
    /// How full the chat was when a model was last asked.
    pub(super) gauge: room::Gauge,
    /// The command that runs, as the shell knows it.
    command: Option<CommandId>,
    /// The end of the turn, until everything about it is known.
    ended: Option<Ended>,
    /// Whether nothing of the turn that runs does, although its end is not
    /// heard yet.
    settled: bool,
    /// Who does the errands that wait, and the one at hand.
    errands: HashMap<RowId, ActorHandle>,
    /// Whether the turn that runs is recorded.
    recorded: bool,
    /// The last turn that ended.
    last: Option<Arc<EndedTurn>>,
    /// What answers the turn that runs.
    asked_of: Option<AnsweredBy>,
    /// The agent the turn that runs was put to, for its record.
    runs_as: Option<RanAs>,
    /// Who answered the last turn in the place of the provider that was
    /// asked, which comes first.
    stand_in: Option<(String, Arc<AnsweredBy>)>,
    /// What the person was last told of each provider that did not serve,
    /// until it answers again.
    stand_ins_told: Vec<StoodIn>,
    /// How the turns ended that may still have a tool that lets go. A record
    /// is ended once nothing of its turn runs.
    to_record: Vec<TurnOver>,
    /// The chat's own settings, as the store has them.
    pub(super) choices: Option<String>,
    /// The skills that the chat's model has or was told of. `None` before
    /// the first question: what it knows is in its history then.
    skills_told: Option<Arc<SkillRegistry>>,
    /// The going back that was asked for, until it is answered.
    pub(super) going_back: Option<Going>,
}

impl Carried {
    /// Notes who answered a turn that `asked` was to answer. `find` says
    /// where a provider is.
    fn answered(
        &mut self,
        asked: &str,
        by: Option<&crate::record::AnsweredBy>,
        find: impl FnOnce(&str) -> Option<AnsweredBy>,
    ) -> Option<Arc<AnsweredBy>> {
        let by = by?;
        self.stand_in = (by.provider != asked).then(|| {
            let stands_in = find(&by.provider).unwrap_or_else(|| {
                AnsweredBy::new(by.provider.as_str(), by.model.as_str(), Sent::Unknown)
            });
            (asked.to_string(), Arc::new(stands_in))
        });
        self.stand_in.as_ref().map(|(_, by)| Arc::clone(by))
    }

    /// Those of `stood_in` that the person was not told of, who is told now.
    fn news_of(&mut self, stood_in: &[StoodIn]) -> Vec<StoodIn> {
        let mut news = Vec::new();
        for it in stood_in {
            let told = &mut self.stand_ins_told;
            let before = told.iter_mut().find(|at| at.instead_of == it.instead_of);
            match before {
                Some(before) if it.is_known_from(before) => continue,
                Some(before) => before.clone_from(it),
                None => told.push(it.clone()),
            }
            news.push(it.clone());
        }
        news
    }

    /// Forgets what the person was told of `provider`, which gave the last
    /// answer. Should it fail again, that is news, whatever the reason.
    fn works_again(&mut self, provider: &str) {
        self.stand_ins_told.retain(|at| at.instead_of != provider);
    }

    pub(super) fn new(ledger: Ledger, choices: Option<String>) -> Self {
        Self {
            ledger,
            choices,
            ..Self::default()
        }
    }

    /// Takes in which skills the turn has that begins now, and gives what
    /// the model has to hear about them. `None` leaves them as they were.
    ///
    /// The first time, a chat that goes on from before has only its
    /// `history` to say which skills its model knows.
    fn skills_are(
        &mut self,
        now: Option<Arc<SkillRegistry>>,
        history: impl FnOnce() -> Vec<Message>,
    ) -> Option<String> {
        let now = now?;
        match self.skills_told.replace(Arc::clone(&now)) {
            Some(told) => now.news_since(&told),
            None => now.news_since_heard(&history()),
        }
    }
}

/// One open chat. See the [module documentation](self).
#[acton_actor]
pub struct ChatSession {
    setup: Option<Arc<Setup>>,
    pub(super) number: usize,
    pub(super) rules: Rules,
    pub(super) carried: Carried,
    /// Whether this run of the actor has [taken the chat up](take_up).
    taken_up: bool,
    /// Where the output goes of commands that were sent and not started.
    printers: HashMap<RowId, Printer>,
    /// Work that answers with a message. The save has a place of its own,
    /// because the next one replaces it.
    saving: Option<BackgroundTurn>,
    /// The save of what the turn that runs did so far. Never at the same
    /// time as the other, so that what is older cannot arrive later.
    keeping: Option<BackgroundTurn>,
    /// The row to save once that is over.
    saves_next: Option<RowId>,
    pub(super) working: Option<BackgroundTurn>,
    /// The question that goes once the chat's companions have answered.
    asking: Option<Asking>,
    pub(super) choices: Choices,
    records: Records,
    /// Nothing but the save of the choices or the last record keeps the chat
    /// from closing.
    pub(super) closes_once_saved: bool,
    pub(super) asking_person: asked::Asking,
    /// Waits for the last one to go who holds the chat open.
    pub(super) held_open: Option<BackgroundTurn>,
    pub(super) beside: Beside,
    closing: Vec<OutboundEnvelope>,
    overdue: Option<ScheduledSend>,
    writing: Writing,
}

/// How far the chat is with letting go of the one who records its turns.
#[derive(Debug, Default)]
enum Records {
    #[default]
    Kept,
    /// Asked for. The task waits for the last record.
    LettingGo { _asking: Option<BackgroundTurn> },
    /// Done, or not waited for any more.
    Over,
}

/// How far the view is behind what the model writes.
#[derive(Debug, Default)]
struct Writing {
    /// [`ShowWriting`] is on its way. Until it comes, nothing is shown only
    /// because the model wrote more.
    paused: bool,
    /// The model wrote something that no view has.
    behind: bool,
}

impl ChatSession {
    /// Has the chat wait for nothing any more. Its actor stops once the chat
    /// has closed, and what is told to it then finds nobody. Returns what is
    /// to be [ended](BackgroundTurn::all_over) before that.
    ///
    /// Each part of the chat is named, so that a new one is not forgotten.
    fn wait_for_nothing(&mut self) -> Vec<BackgroundTurn> {
        let Self {
            saving,
            keeping,
            working,
            choices,
            asking_person,
            held_open,
            beside,
            overdue,
            // Going back is over with the chat, and closing tells who asked
            // for it.
            carried: _,
            // The chat closes only when this is over.
            records: _,
            // These wait for nothing.
            setup: _,
            number: _,
            rules: _,
            taken_up: _,
            printers: _,
            saves_next: _,
            asking: _,
            closes_once_saved: _,
            closing: _,
            writing: _,
        } = self;
        if let Some(overdue) = overdue.take() {
            overdue.cancel();
        }
        let mut ends = asking_person.wait_for_nothing();
        ends.extend(saving.take());
        ends.extend(keeping.take());
        ends.extend(working.take());
        ends.extend(choices.wait_for_nothing());
        ends.extend(held_open.take());
        ends.extend(beside.wait_for_nothing());
        ends
    }
}

pub(super) type Chat = ManagedActor<Started, ChatSession>;
type Told = BoxFuture<'static, ()>;

/// What a handler still has to send, in order.
#[derive(Default)]
pub(super) struct Doing(Vec<Told>);

impl Doing {
    pub(super) fn then(&mut self, next: impl std::future::Future<Output = ()> + Send + 'static) {
        self.0.push(Box::pin(next));
    }

    pub(super) fn extend(&mut self, more: Self) {
        self.0.extend(more.0);
    }

    pub(super) fn all(self) -> Told {
        if self.0.is_empty() {
            return Reply::ready();
        }
        Reply::pending(async move {
            for next in self.0 {
                next.await;
            }
        })
    }
}

/// What the person hears of what they sent.
#[derive(Default)]
pub(super) struct Answer {
    refused: Option<Refusal>,
    not_cleared: bool,
    pub(super) not_open: bool,
}

/// `number` is what [`Sessions`](super::sessions::Sessions) tells the session
/// by, however often it starts.
pub(super) fn configure(
    chat: &mut ManagedActor<Idle, ChatSession>,
    setup: &Arc<Setup>,
    number: usize,
) {
    chat.model.number = number;
    let mut view = setup.view.borrow().clone();
    if view.settings.choosing {
        // They may have been meant for another model.
        view.queue.hold();
    }
    let mut rules = Rules::resumed(view);
    if setup.place.is_none() {
        rules = rules.unstored();
    }
    if setup.shell.is_none() {
        rules = rules.questions_only();
    }
    chat.model.rules = rules;
    chat.model.choices = Choices::resumed(setup.view.borrow().settings.clone());
    chat.model.carried = setup.carried.borrow().clone();
    chat.model.asking_person.guard = setup.view.borrow().guard;
    chat.model.setup = Some(Arc::clone(setup));

    from_a_front_end(chat);
    from_the_turn(chat);
    from_the_rest(chat);
    from_the_records(chat);
    asked::handlers(chat);
    choices::handlers(chat);
    next::handlers(chat);
    from_the_engine(chat);
    back::handlers(chat);
    when_done::handlers(chat);
    beside::handlers(chat);

    chat.after_start(|actor| {
        let me = actor.handle().clone();
        Reply::pending(async move {
            me.subscribe::<CallAnswered>().await;
            me.subscribe::<GuardChanged>().await;
            me.subscribe::<ConfigChanged>().await;
            me.subscribe::<ConfigReloaded>().await;
            me.subscribe::<ProvidersChanged>().await;
            me.subscribe::<TurnLifecycle>().await;
            me.send(Begin).await;
        })
    });
    // The next run of the actor goes on from the view.
    chat.before_stop(|actor| {
        if let Some(setup) = actor
            .model
            .setup
            .as_ref()
            .filter(|_| actor.model.writing.behind)
        {
            setup.view.send_replace(actor.model.view());
        }
        Reply::ready()
    });
}

fn from_a_front_end(chat: &mut ManagedActor<Idle, ChatSession>) {
    chat.mutate_on::<Submit>(|actor, ctx| {
        let Submit {
            row,
            said,
            goes,
            printer,
        } = ctx.message().clone();
        // Only a command prints anything.
        let printer = printer.filter(|_| command_in(&said.text).is_some());
        if let Some(printer) = printer {
            actor.model.printers.insert(row.clone(), printer);
        }
        let submitted = |at| Event::Submitted {
            row: row.clone(),
            said,
            goes,
            at,
        };
        // Before the message, so that the coordinator may start tasks for it.
        let mut doing = the_person_wrote(actor);
        let (more, heard) = apply(actor, submitted);
        doing.extend(more);
        if heard.refused.is_some() {
            actor.model.printers.remove(&row);
        } else if let Some(proposals) = actor.model.setup().proposals.clone() {
            // What they said no to may be proposed again.
            doing.then(async move { proposals.send(PersonSpoke).await });
        }
        let (asker, refused) = (ctx.reply_envelope(), heard.refused);
        doing.then(async move { asker.send(Submitted { row, refused }).await });
        doing.all()
    });
    chat.mutate_on::<TasksHaveNews>(|actor, _| {
        let row = RowId::new();
        apply(actor, |at| Event::TasksHaveNews { row, at }).0.all()
    });
    chat.mutate_on::<TasksStopped>(|actor, _| apply(actor, |_| Event::TasksStopped).0.all());
    chat.mutate_on::<Errand>(|actor, ctx| {
        let errand = ctx.message().clone();
        let row = errand.row.clone();
        let errands = &mut actor.model.carried.errands;
        errands.insert(row.clone(), errand.front_end);
        let sent = |at| Event::ErrandSent {
            row: errand.row,
            text: errand.text,
            alone: errand.alone,
            at,
        };
        let (mut doing, heard) = apply(actor, sent);
        let (asker, refused) = (ctx.reply_envelope(), heard.refused);
        if refused.is_some() {
            actor.model.carried.errands.remove(&row);
        }
        doing.then(async move { asker.send(Submitted { row, refused }).await });
        doing.all()
    });
    chat.mutate_on::<ErrandOver>(|actor, ctx| {
        let row = ctx.message().row.clone();
        actor.model.carried.errands.remove(&row);
        apply(actor, |at| Event::ErrandOver { row, at }).0.all()
    });
    chat.mutate_on::<Stop>(|actor, ctx| {
        let row = ctx.message().row.clone();
        apply(actor, |_| Event::StopRequested { row }).0.all()
    });
    chat.mutate_on::<TakeBack>(|actor, ctx| {
        let row = ctx.message().row.clone();
        actor.model.printers.remove(&row);
        actor.model.carried.errands.remove(&row);
        apply(actor, |_| Event::TakenBack { row }).0.all()
    });
    chat.mutate_on::<SendNext>(|actor, _| apply(actor, |at| Event::NextSent { at }).0.all());
    chat.mutate_on::<TryAgain>(|actor, _| {
        let row = RowId::new();
        let mut doing = the_person_wrote(actor);
        doing.extend(apply(actor, |at| Event::Retried { row, at }).0);
        doing.all()
    });
    chat.mutate_on::<Pause>(|actor, _| apply(actor, |_| Event::Paused).0.all());
    chat.mutate_on::<Hold>(|actor, _| apply(actor, |_| Event::Held).0.all());
    chat.mutate_on::<Resume>(|actor, _| apply(actor, |at| Event::Resumed { at }).0.all());
    chat.mutate_on::<Clear>(|actor, ctx| {
        let (mut doing, heard) = apply(actor, |_| Event::ClearRequested);
        let asker = ctx.reply_envelope();
        let done = !heard.not_cleared;
        doing.then(async move { asker.send(Cleared { done }).await });
        doing.all()
    });
    chat.mutate_on::<Close>(|actor, ctx| {
        actor.model.closing.push(ctx.reply_envelope());
        if actor.model.overdue.is_none() {
            let limit = ctx.message().within;
            actor.model.overdue = Some(actor.handle().send_after(CloseOverdue, limit));
        }
        let turn_ends = if ctx.message().is_cut {
            note::Ending::CutOff
        } else {
            note::Ending::Left
        };
        apply(actor, |_| Event::CloseRequested { turn_ends })
            .0
            .all()
    });
    chat.mutate_on::<CloseOverdue>(|actor, _| {
        actor.model.choices.give_up_saving();
        actor.model.records = Records::Over;
        let mut doing = Doing::default();
        if let Some(ended) = actor.model.carried.ended.take() {
            // What is not known of it by now does not come any more.
            doing.extend(turn_ended(actor, ended));
        }
        doing.extend(apply(actor, |_| Event::CloseOverdue).0);
        if actor.model.closes_once_saved {
            close(actor, &mut doing);
        }
        doing.all()
    });
}

/// The engine tells of every turn it runs, those of agents and other chats
/// too.
fn from_the_engine(chat: &mut ManagedActor<Idle, ChatSession>) {
    chat.mutate_on::<TurnLifecycle>(|actor, ctx| match ctx.message() {
        TurnLifecycle::ContextMeasured {
            turn_id,
            history_tokens,
            history_room,
            ..
        } => {
            let room = HistoryRoom {
                used: *history_tokens,
                available: *history_room,
            };
            room::measured(&mut actor.model, turn_id, room);
            Reply::ready()
        }
        TurnLifecycle::WaitingForRoom {
            turn_id, begun_by, ..
        } => {
            let by = turn_id.clone();
            let turn = begun_by.as_ref().unwrap_or(turn_id).clone();
            if actor.model.rules.running_turn() != Some(&turn) {
                return Reply::ready();
            }
            apply(actor, |_| Event::WaitsForRoom { turn, by }).0.all()
        }
        // One whose turn ended while it waited has no other end.
        TurnLifecycle::WaitForRoomOver { turn_id, .. }
        | TurnLifecycle::TurnFinished { turn_id, .. }
            if actor.model.rules.waits_for_room(turn_id) =>
        {
            let by = turn_id.clone();
            apply(actor, |_| Event::WaitForRoomOver { by }).0.all()
        }
        _ => Reply::ready(),
    });
}

fn from_the_turn(chat: &mut ManagedActor<Idle, ChatSession>) {
    chat.mutate_on_sync::<TurnTaken>(|actor, ctx| {
        let TurnTaken { turn, history } = ctx.message();
        let running = actor.model.rules.view().turn;
        let Some(running) = running.filter(|running| running.turn == *turn) else {
            return;
        };
        if actor.model.setup().place.is_some() {
            let ledger = &mut actor.model.carried.ledger;
            ledger.has_begun(running.row, running.turn, history);
            keep_so_far(actor);
            publish(&mut actor.model);
        }
    });
    chat.mutate_on::<RoundStarted>(|actor, ctx| {
        let started = ctx.message();
        let (turn, starts_over) = (started.turn_id.clone(), started.starts_over);
        apply(actor, |_| Event::RoundStarted { turn, starts_over })
            .0
            .all()
    });
    chat.mutate_on::<StreamToken>(|actor, ctx| {
        let StreamToken { turn_id, text } = ctx.message().clone();
        let wrote = Event::Wrote {
            turn: turn_id,
            text,
        };
        // Nothing has to be done about words. They are only shown.
        actor.model.rules.apply(wrote);
        if actor.model.writing.paused && !actor.model.begins_to_write() {
            actor.model.writing.behind = true;
        } else {
            show_writing(actor);
        }
        Reply::ready()
    });
    chat.mutate_on::<ShowWriting>(|actor, _| {
        actor.model.writing.paused = false;
        if actor.model.writing.behind {
            show_writing(actor);
        }
        Reply::ready()
    });
    chat.mutate_on::<ToolStarted>(|actor, ctx| {
        let started = ctx.message().clone();
        let started = |_| Event::ToolStarted {
            turn: started.turn_id,
            call: started.tool_call_id,
            name: started.tool_name,
            arguments: started.arguments,
        };
        apply(actor, started).0.all()
    });
    chat.mutate_on::<ToolEnded>(|actor, ctx| {
        let ended = ctx.message().clone();
        let mut returned = Returned::new(ended.success, ended.summary);
        if let Some(output) = ended.output {
            returned = returned.with_output(output);
        }
        let ended = |_| Event::ToolEnded {
            turn: ended.turn_id,
            call: ended.tool_call_id,
            returned,
            refused: ended.refused,
        };
        apply(actor, ended).0.all()
    });
    chat.mutate_on::<AnythingToAdd>(|actor, ctx| {
        let asked = ctx.message();
        // The turn stays with the provider it began with. What is sent once
        // the chat has moved to another is for that one.
        let setup = actor.model.setup();
        let has_moved = actor.model.choices.answers(&setup) != actor.model.carried.asked_of;
        // An answer to what the turn asked is for this one all the same.
        let handed = if has_moved {
            actor.model.rules.hand_in_answers(&asked.turn_id)
        } else {
            actor.model.rules.hand_in(&asked.turn_id)
        };
        let answer = asked.answer(handed.into_iter().filter_map(|waiting| {
            let id = waiting.id.as_message()?;
            Some(Addition::new(id, Question::from(waiting).content()))
        }));
        publish(&mut actor.model);
        let asker = ctx.reply_envelope();
        Reply::pending(async move { asker.send(answer).await })
    });
    chat.mutate_on::<Added>(|actor, ctx| {
        let Added { turn_id, messages } = ctx.message();
        let ids: Vec<_> = messages.iter().map(|added| added.id.clone()).collect();
        went_in(actor, turn_id, &ids);
        publish(&mut actor.model);
        Reply::ready()
    });
    chat.mutate_on::<TurnEnded>(|actor, ctx| {
        let ended = ctx.message();
        let running = actor.model.rules.view().turn;
        let Some(running) = running.filter(|running| running.turn == ended.turn_id) else {
            return Reply::ready();
        };
        let setup = actor.model.setup();
        let elapsed = took::between(running.since, setup.ai.now());
        let receipt = ended.result.as_ref().ok().map(|response| {
            let by = actor.model.carried.asked_of.as_ref();
            took::receipt(&setup.ai, by, response, elapsed)
        });
        let begins_at = actor.model.carried.ledger.begins_at();
        let stopped = matches!(&ended.result, Err(error) if error.is_turn_cancelled());
        if stopped && is_missing(begins_at, &setup.conversation.history()) {
            // It was stopped while it stood in line.
            leave_off(actor, running.turn);
            return Reply::ready();
        }
        let answered = receipt.is_some() && setup.ai.is_usage_tracking();
        let called = !running.tools.is_empty() && setup.ai.approvals().is_some();
        let heard = !called && !answered;
        let carried = &mut actor.model.carried;
        carried.ended = Some(Ended {
            turn: running.turn.clone(),
            result: ended.result.clone(),
            elapsed: Some(elapsed),
            receipt,
            added: ended.added.clone(),
            heard,
            settled: std::mem::take(&mut carried.settled),
            waited_for: false,
            record: None,
        });
        let turn = running.turn.clone();
        // It is not called off when they let go: it does nothing then.
        drop(actor.handle().send_after(NotSettled { turn }, LETTING_GO));
        if heard {
            return over_yet(actor).all();
        }
        // The desk says who decided a call, and a provider what it used, to
        // everybody at once, on another way than the turn's own messages.
        // The broker answers once all of that has reached its mailbox.
        let broker = actor.broker().clone();
        let hearing = async move {
            let flushed = broker.ask_with_timeout(FlushBroadcasts, HEARING).await;
            if let Err(error) = flushed {
                tracing::warn!(%error, "who decided the last calls of a turn may be missing");
            }
            let counted = if answered {
                counted(&setup.ai).await
            } else {
                None
            };
            AllHeard {
                turn: running.turn,
                counted,
            }
        };
        actor.model.working = Some(BackgroundTurn::start(actor.handle(), hearing));
        // A new run of the actor would have to know how it ended.
        publish(&mut actor.model);
        Reply::ready()
    });
    chat.mutate_on::<AllHeard>(|actor, ctx| {
        let AllHeard { turn, counted } = ctx.message();
        let by = actor.model.carried.asked_of.clone();
        let Some(ended) = ended(actor, turn) else {
            return Reply::ready();
        };
        ended.heard = true;
        if let (Some(receipt), Some(counted)) = (&mut ended.receipt, counted) {
            *receipt = took::against(*receipt, by.as_ref(), counted);
        }
        over_yet(actor).all()
    });
    chat.mutate_on::<TurnSettled>(|actor, ctx| {
        let turn = ctx.message().turn_id.clone();
        if let Some(ended) = ended(actor, &turn) {
            ended.settled = true;
            return over_yet(actor).all();
        }
        let running = actor.model.rules.view().turn;
        if running.is_some_and(|running| running.turn == turn) {
            actor.model.carried.settled = true;
            return Reply::ready();
        }
        settled(actor, turn).all()
    });
    chat.mutate_on::<NotSettled>(|actor, ctx| {
        // The one who records it hears of it once they have let go.
        let turn = &ctx.message().turn;
        let Some(ended) = ended(actor, turn).filter(|ended| !ended.settled) else {
            return Reply::ready();
        };
        ended.waited_for = true;
        over_yet(actor).all()
    });
    chat.mutate_on::<RecordMade>(|actor, ctx| {
        let RecordMade { turn, result } = ctx.message().clone();
        let ended = &mut actor.model.carried.ended;
        let Some(mut ended) = ended.take_if(|ended| ended.turn == turn) else {
            return Reply::ready();
        };
        if let Ok(recorded) = &result {
            let ai = &actor.model.setup().ai;
            let (receipt, rounds) = (ended.receipt, &recorded.record.rounds);
            ended.receipt = match (receipt, ended.elapsed) {
                (Some(receipt), _) => Some(took::from_the_record(ai, receipt, rounds)),
                (None, Some(elapsed)) => took::of_a_broken_turn(ai, elapsed, rounds),
                (None, None) => None,
            };
        }
        ended.record = Some(result);
        turn_ended(actor, ended).all()
    });
}

fn from_the_rest(chat: &mut ManagedActor<Idle, ChatSession>) {
    chat.mutate_on::<Begin>(|actor, _| take_up(actor).all());
    chat.mutate_on::<Interrupted>(|actor, ctx| {
        let turn = ctx.message().turn.clone();
        let mut doing = Doing::default();
        let added = actor.model.setup().conversation.ids_added_while_it_worked();
        went_in(actor, &turn, &added);
        let stopped = Ended::known(turn.clone(), ActonAIError::turn_cancelled());
        turn_over(actor, stopped, &mut doing);
        doing.extend(settled(actor, turn));
        doing.all()
    });
    chat.mutate_on::<FilesAsked>(|actor, ctx| {
        let FilesAsked { turn, files } = ctx.message().clone();
        apply(actor, |at| Event::FilesAsked { turn, files, at })
            .0
            .all()
    });
    chat.mutate_on::<Prepared>(|actor, ctx| {
        let prepared = ctx.message().clone();
        let Some(prepared) = actor.model.choices.keep_back(prepared) else {
            return Reply::ready();
        };
        let turn = prepared.turn.clone();
        let asking = actor.model.asking.take_if(|asking| asking.turn == turn);
        let Some(mut asking) = asking else {
            return Reply::ready();
        };
        asking.options = asking.options.context_sources(prepared.sources);
        if let Some(files) = &prepared.files {
            asking.options = asking.options.keep_files(files);
        }
        actor.model.carried.recorded = prepared.recorder.is_some();
        if let Some(recorder) = &prepared.recorder {
            asking.options = asking.options.record(recorder);
        }
        let conversation = actor.model.setup().conversation.clone();
        let history = move || conversation.history();
        let skills_news = actor.model.carried.skills_are(prepared.skills, history);
        let heard = Event::Prepared {
            turn,
            memory: prepared.news.as_ref().map(MemoryNews::changes),
            skills: skills_news
                .as_deref()
                .and_then(skills_noted)
                .map(SkillsTold::read)
                .map(|told| match &actor.model.carried.skills_told {
                    Some(now) => told.compared_with(now),
                    None => told,
                }),
            reports: prepared.reports.clone(),
            without: prepared.without,
        };
        let mut doing = apply(actor, |_| heard).0;
        let setup = actor.model.setup();
        // It stands right behind its question, so ahead of any news.
        tell_unfinished(&setup, asking.unfinished.take(), &mut doing);
        if let Some(prompt) = prepared.prompt {
            let conversation = setup.conversation.clone();
            doing.then(async move { conversation.set_system_prompt(prompt).await });
        }
        if let (Some(news), Some((memory, _))) = (prepared.news, setup.companions.memory.clone()) {
            let conversation = setup.conversation.clone();
            doing.then(async move {
                conversation.note(news.text.clone()).await;
                memory.send(NewsTold { news }).await;
            });
        }
        if let Some(news) = skills_news {
            let conversation = setup.conversation.clone();
            doing.then(async move { conversation.note(news).await });
        }
        if let (Some(news), Some(work)) = (prepared.reports, setup.companions.reports.clone()) {
            let conversation = setup.conversation.clone();
            doing.then(async move {
                conversation.note(news.note()).await;
                work.send(ReportsTold { news }).await;
            });
        }
        // The person may have moved the chat while it was prepared.
        actor.model.carried.asked_of = actor.model.choices.answers(&setup);
        actor.model.carried.runs_as = actor.model.choices.runs_as();
        begin(actor, &setup, asking, &mut doing);
        doing.all()
    });
    // A command nobody else shows. Its output is let through, so that the
    // command does not wait for a reader.
    chat.mutate_on::<CommandPrinted>(|_, ctx| {
        let shell = ctx.reply_envelope();
        let id = ctx.message().id.clone();
        Reply::pending(async move { shell.send(OutputShown { id }).await })
    });
    chat.mutate_on::<CommandEnded>(|actor, ctx| {
        let ended = ctx.message();
        if actor.model.carried.command.as_ref() == Some(&ended.id) {
            command_over(actor, ended);
        }
        Reply::ready()
    });
    chat.mutate_on::<CommandNoted>(|actor, ctx| {
        let CommandNoted { row, ran } = ctx.message().clone();
        let history = actor.model.setup().conversation.history();
        actor.model.carried.command = None;
        if actor.model.setup().place.is_some() {
            let ledger = &mut actor.model.carried.ledger;
            ledger.keep_note(row.clone(), &history);
        }
        apply(actor, |at| Event::CommandEnded { row, ran, at })
            .0
            .all()
    });
    chat.mutate_on::<SaveOver>(|actor, ctx| {
        let SaveOver { row, kept, result } = ctx.message().clone();
        actor.model.saving = None;
        let doing = save_over(actor, row, kept, result);
        keep_so_far(actor);
        doing.all()
    });
    chat.mutate_on_sync::<KeptSoFar>(|actor, ctx| {
        let KeptSoFar { row, result } = ctx.message();
        if let Err(NotKept::Refused(why) | NotKept::Unanswered(why)) = result {
            tracing::warn!(%why, "a turn that runs is not saved yet");
        }
        actor.model.keeping = None;
        actor.model.carried.ledger.is_kept_so_far(row, result);
        match actor.model.saves_next.take() {
            Some(row) => save(actor, row),
            None => keep_so_far(actor),
        }
        publish(&mut actor.model);
    });
}

fn from_the_records(chat: &mut ManagedActor<Idle, ChatSession>) {
    chat.mutate_on_sync::<LetGoOfRecords>(|actor, _| {
        let setup = actor.model.setup();
        if !matches!(actor.model.records, Records::LettingGo { .. }) {
            return;
        }
        let let_go = LetGo::new(setup.conversation.id().clone());
        let gone = async move {
            if let Some(records) = &setup.companions.records {
                // The chat has a limit for closing.
                if let Err(error) = records.ask_with_timeout(let_go, CLOSE_LIMIT).await {
                    tracing::warn!(%error, "the last record of a chat may not be written");
                }
            }
            RecordsLetGo
        };
        let waiting = BackgroundTurn::start(actor.handle(), gone);
        actor.model.records = Records::LettingGo {
            _asking: Some(waiting),
        };
    });
    chat.mutate_on::<RecordsLetGo>(|actor, _| {
        actor.model.records = Records::Over;
        let mut doing = Doing::default();
        if actor.model.closes_once_saved {
            close(actor, &mut doing);
        }
        doing.all()
    });
}

impl ChatSession {
    /// What the actor was started with. It is there from the first message
    /// on, because [`configure`] sets it.
    pub(super) fn setup(&self) -> Arc<Setup> {
        self.setup.clone().expect("configure gives it its setup")
    }

    /// The chat as a front end draws it.
    fn view(&self) -> View {
        View {
            settings: self.choices.view(self.rules.holds_what_waits()),
            last_turn: self.carried.last.clone(),
            guard: self.asking_person.guard,
            room: self.carried.gauge.room(),
            stand_in: self.stand_in(),
            others_at_work: Arc::clone(&self.beside.others),
            ..self.rules.view()
        }
    }

    /// Who answers in the place of the provider the chat is on.
    fn stand_in(&self) -> Option<Arc<AnsweredBy>> {
        let (asked, by) = self.carried.stand_in.as_ref()?;
        let on = self.choices.answers(self.setup.as_ref()?)?;
        (on.provider == *asked).then(|| Arc::clone(by))
    }

    /// Whether the turn that runs is shown doing something else than
    /// writing, and the model writes.
    fn begins_to_write(&self) -> bool {
        let shown = self.setup.as_ref().and_then(|setup| {
            let view = setup.view.borrow();
            view.turn.as_ref().map(|turn| turn.step)
        });
        shown != self.rules.step()
    }
}

/// Shows the chat as it is now, and keeps what a new run of the actor would
/// need.
pub(super) fn publish(model: &mut ChatSession) {
    model.writing.behind = false;
    model
        .choices
        .keep_reason_while(model.rules.holds_what_waits());
    if let Some(setup) = &model.setup {
        if let Some(running) = model.rules.view().turn {
            model.carried.gauge.runs(&running.turn);
        }
        setup.view.send_replace(model.view());
        setup.carried.send_replace(model.carried.clone());
    }
}

/// Shows what the model has written, and nothing more of it for [`PACE`].
fn show_writing(actor: &mut Chat) {
    publish(&mut actor.model);
    if !actor.model.writing.paused {
        actor.model.writing.paused = true;
        // It is not called off when the turn ends: it does nothing then.
        drop(actor.handle().send_after(ShowWriting, PACE));
    }
}

/// Takes the chat up where the view has it, once for each run of the actor:
/// ends what an earlier run had going, and saves what is not saved.
///
/// [`Begin`] sees to it when nothing else comes. Somebody can be quicker,
/// and what they begin must not be taken for the earlier run's.
fn take_up(actor: &mut Chat) -> Doing {
    if std::mem::replace(&mut actor.model.taken_up, true) {
        return Doing::default();
    }
    let mut doing = Doing::default();
    choices::take_up(actor, &mut doing);
    // Nobody says any more when these settle.
    records_over(actor, |_| true, &mut doing);
    doing.extend(interrupt(actor));
    asked::staff(actor, &mut doing);
    asked::show_facts(actor, &mut doing);
    when_done::watch(actor);
    beside::watch(actor);
    doing.0.extend(apply(actor, |_| Event::Started).0 .0);
    doing
}

/// Lets the rules decide about what happened at this moment, and begins what
/// has to be done about it.
pub(super) fn apply(
    actor: &mut Chat,
    event: impl FnOnce(crate::clock::EventTime) -> Event,
) -> (Doing, Answer) {
    let mut doing = take_up(actor);
    let event = event(actor.model.setup().ai.now());
    let is_news = matches!(
        event,
        Event::ToolStarted { .. }
            | Event::ToolEnded { .. }
            | Event::CallAsked(_)
            | Event::CallAnswered { .. }
            | Event::CallDecided { .. }
    );
    let outside = when_done::outside(&actor.model);
    actor.model.rules.outside_is(outside);
    let effects = actor.model.rules.apply(event);
    let answer = carry_out(actor, effects, &mut doing);
    if is_news {
        actor.model.carried.ledger.has_news();
        keep_so_far(actor);
    }
    publish(&mut actor.model);
    (doing, answer)
}

fn carry_out(actor: &mut Chat, effects: Vec<Effect>, doing: &mut Doing) -> Answer {
    let mut answer = Answer::default();
    // Whatever begins or ends comes by here.
    beside::tell(actor, doing);
    let setup = actor.model.setup();
    for effect in effects {
        match effect {
            Effect::Ask { turn, said, again } => ask(actor, turn, &said, again, doing),
            Effect::CancelTurn {
                turn,
                by_the_person,
            } => {
                // One that waits for the chat's companions is not started, so
                // that nothing of it is sent.
                let waits = |asking: &mut Asking| asking.turn == turn;
                if actor.model.asking.take_if(waits).is_some() {
                    leave_off(actor, turn);
                    continue;
                }
                let (ai, conversation) = (setup.ai.clone(), setup.conversation.clone());
                doing.then(async move {
                    if by_the_person {
                        conversation.stop_for_the_person(&turn).await;
                    } else {
                        ai.cancel_turn(&turn).await;
                    }
                });
            }
            Effect::RunCommand { row, command } => run(actor, &row, &command, doing),
            Effect::BeginErrand { row, text } => begin_errand(actor, row, text, doing),
            Effect::StopErrand { row } => {
                if let Some(front_end) = actor.model.carried.errands.get(&row).cloned() {
                    doing.then(async move { front_end.send(StopErrand { row }).await });
                }
            }
            Effect::StopCommand { .. } => stop_command(&actor.model, doing),
            Effect::Save { row } => save(actor, row),
            Effect::Clear => {
                actor.model.carried.ledger.cleared();
                actor.model.carried.gauge.starts_over();
                actor.model.carried.last = None;
                actor.model.carried.skills_told = None;
                let conversation = setup.conversation.clone();
                let memory = setup.companions.memory.clone();
                doing.then(async move {
                    conversation.clear().await;
                    // What the model heard since the chat opened is news to
                    // it again.
                    if let Some((memory, _)) = memory {
                        memory.send(ConversationCleared).await;
                    }
                });
            }
            Effect::Refused { because, .. } => answer.refused = Some(because),
            Effect::AnswerCall {
                ticket,
                answer,
                words,
            } => {
                let answered = Answered::new(ticket, answer);
                let answered = match words {
                    Some(words) => answered.saying(words),
                    None => answered,
                };
                actor.model.asking_person.answer(answered, doing);
            }
            Effect::AnswerSetting {
                proposal,
                answer: said,
                words,
            } => {
                let done = asked::answer_setting(actor, &proposal, said, words, doing);
                answer.not_open = !done;
            }
            Effect::NotOpen => answer.not_open = true,
            Effect::NotCleared => answer.not_cleared = true,
            Effect::GoBack => back::go(actor),
            Effect::NotBack(why) => back::refuse(actor, why, doing),
            Effect::Close => close(actor, doing),
        }
    }
    answer
}

/// The turn has these messages now, and so has the conversation's history.
fn went_in(actor: &mut Chat, turn: &TurnId, ids: &[MessageId]) {
    let waiting = actor.model.rules.view().queue;
    let rows = waiting
        .waiting()
        .iter()
        .filter(|waiting| waiting.id.as_message().is_some_and(|id| ids.contains(&id)))
        .map(|waiting| waiting.id.clone())
        .collect();
    let turn = turn.clone();
    // Nothing has to be done about it.
    actor.model.rules.apply(Event::WentIn { turn, rows });
}

/// Tells the project whose coordinator this chat is with, if it is one, that
/// the person did something.
fn the_person_wrote(actor: &Chat) -> Doing {
    let mut doing = Doing::default();
    if let Some(work) = actor.model.setup().companions.reports.clone() {
        doing.then(async move {
            if let Err(error) = work.ask(PersonWrote).await {
                tracing::warn!(%error, "the project did not hear that the person wrote");
            }
        });
    }
    doing
}

/// Puts a question to the model.
fn ask(actor: &mut Chat, turn: TurnId, said: &Question, again: bool, doing: &mut Doing) {
    let setup = actor.model.setup();
    if let Some(why) = said.unfit_image() {
        // One from a saved chat, since no new one is taken. The conversation
        // would not take it, and say nothing of how it ended.
        let failed = ActonAIError::prompt_failed(why.to_string());
        turn_over(actor, Ended::known(turn.clone(), failed), doing);
        let settled = actor.model.rules.apply(Event::TurnSettled { turn });
        carry_out(actor, settled, doing);
        return;
    }
    let history = setup.conversation.history();
    let stands = again.then(|| said.as_it_stands(&history)).flatten();
    let content = stands.unwrap_or_else(|| said.content());
    let question = Message::user(content.clone());
    let mut options = TurnOptions::new()
        .report_to(actor.handle())
        .add_from(actor.handle())
        .turn_id(turn.clone())
        .tell_when_taken();
    if !setup.every_image {
        options = options.leave_out_refused_images();
    }
    let meanwhile = setup.conversation.added_while_it_worked();
    let ledger = &mut actor.model.carried.ledger;
    let again = ledger.asks(&history, &meanwhile, &question, again);
    if again {
        options = options.again();
    }
    // One that is asked again stands at the end of the history already, so
    // no note may follow it. The model was told then, or hears it from the
    // first call that is refused.
    if actor.model.asking_person.guard == Guard::PlanFirst && !again {
        // It names no tool that the model does not have.
        let note = if setup.conversation.has_tool(UPDATE_PLAN_TOOL) {
            PLAN_NOTE_BESIDE_UPDATE_PLAN
        } else {
            PLAN_NOTE
        };
        actor.model.rules.apply(Event::Told {
            note: Arc::from(note),
        });
        let conversation = setup.conversation.clone();
        doing.then(async move { conversation.note_for_the_next(note).await });
    }
    choices::stays_with_what_answers(actor, doing);
    actor.model.carried.asked_of = actor.model.choices.answers(&setup);
    actor.model.carried.runs_as = actor.model.choices.runs_as();
    // Another try starts from the question.
    let unfinished = (!again)
        .then(|| Unfinished::of(&actor.model.rules.view().rows, &history))
        .flatten();
    let asking = Asking {
        turn: turn.clone(),
        unfinished,
        again,
        content,
        options,
    };
    if !setup.companions.are_there() {
        begin(actor, &setup, asking, doing);
        return;
    }
    actor.model.asking = Some(asking);
    let asked_of = actor.model.carried.asked_of.as_ref();
    let window = match asked_of {
        Some(by) => setup.ai.context_window_for(&by.provider),
        None => setup.ai.context_window(),
    };
    let window = window
        .as_ref()
        .map(crate::memory::ContextWindow::available_tokens);
    let about = About {
        note_holds: crate::memory::note::cap_for(window),
        conversation: setup.conversation.id().clone(),
        turn,
        message: Arc::clone(&said.text),
        provider: asked_of.map(|by| by.provider.clone()),
        agent: actor.model.carried.runs_as.clone(),
        again,
        session: actor.handle().clone(),
        people: setup.people.clone(),
    };
    let prepared = setup.companions.clone().prepare(about);
    actor.model.working = Some(BackgroundTurn::start(actor.handle(), prepared));
}

/// Ends a turn whose end nobody else will tell: one that was not started, or
/// that an earlier run of this actor had started. [`Interrupted`] says when
/// it is over.
///
/// The question is in the conversation then, whether or not it had come that
/// far, so that it is saved and can be tried again. So is what the model was
/// to be told with it of the answer before, and of who answers.
fn leave_off(actor: &mut Chat, turn: TurnId) {
    let setup = actor.model.setup();
    let begins_at = actor.model.carried.ledger.begins_at();
    let rows = actor.model.rules.view().rows;
    let question = rows
        .iter()
        .enumerate()
        .rev()
        .find_map(|(at, row)| match &row.what {
            What::Question(asked) => Some((at, asked.content())),
            _ => None,
        });
    // It has them already when the question is there.
    let history = setup.conversation.history();
    let news = is_missing(begins_at, &history)
        .then(|| choices::news_of_who_answers(actor, &history))
        .flatten();
    let ending = async move {
        let conversation = &setup.conversation;
        setup.ai.cancel_turn(&turn).await;
        // Answered once the turn has joined the history.
        let mut over = conversation.sync().await;
        let missing = over.is_ok() && is_missing(begins_at, &conversation.history());
        if let Some((at, question)) = question.filter(|_| missing) {
            // An answer that broke off before it stands behind its own
            // question, so ahead of this one.
            let before = Unfinished::of(&rows[..at], &conversation.history());
            if let Some(unfinished) = before {
                unfinished.tell(conversation).await;
            }
            let news = news.filter(|_| !is_told(&conversation.history()));
            if let Some(news) = news {
                conversation.note(news).await;
            }
            conversation.leave_unanswered(question).await;
            over = conversation.sync().await;
        }
        if let Err(error) = over {
            tracing::warn!(%error, "an interrupted turn has not ended yet");
        }
        Interrupted { turn }
    };
    actor.model.working = Some(BackgroundTurn::start(actor.handle(), ending));
}

/// Nothing of the turn runs any more.
fn settled(actor: &mut Chat, turn: TurnId) -> Doing {
    let mut doing = Doing::default();
    records_over(actor, |over| over.turn == turn, &mut doing);
    doing.extend(apply(actor, |_| Event::TurnSettled { turn }).0);
    doing
}

/// Ends the records of these turns.
fn records_over(actor: &mut Chat, which: impl Fn(&TurnOver) -> bool, doing: &mut Doing) {
    let waiting = std::mem::take(&mut actor.model.carried.to_record);
    let (over, waiting) = waiting.into_iter().partition(which);
    actor.model.carried.to_record = waiting;
    if let Some(records) = actor.model.setup().companions.records.clone() {
        doing.then(async move {
            let over: Vec<_> = over;
            for over in over {
                records.send(over).await;
            }
        });
    }
}

/// Has the front end do its errand, and waits for that no longer than its
/// actor runs.
fn begin_errand(actor: &mut Chat, row: RowId, text: Arc<str>, doing: &mut Doing) {
    let front_end = actor.model.carried.errands.get(&row).cloned();
    let over = ErrandOver { row: row.clone() };
    let watched = front_end.clone();
    let gone = async move {
        if let Some(front_end) = watched {
            // An actor's tracker is closed once the actor runs, and is empty
            // when the actor has stopped.
            front_end.tracker().wait().await;
        }
        over
    };
    actor.model.working = Some(BackgroundTurn::start(actor.handle(), gone));
    if let Some(front_end) = front_end {
        doing.then(async move { front_end.send(YourTurn { row, text }).await });
    }
}

/// Gives the conversation a question. How it ends comes back as messages.
fn begin(actor: &mut Chat, setup: &Setup, mut asking: Asking, doing: &mut Doing) {
    tell_unfinished(setup, asking.unfinished.take(), doing);
    let conversation = setup.conversation.clone();
    // Another try has what the question was first sent with. Whoever chose
    // another agent in between isn't noted: the question stands at the end of
    // the history, and a note behind it would read as the answer to it. The
    // model has the new role from its instructions, and what is kept still
    // names the agent before, so the next question brings the note.
    let news = (!asking.again)
        .then(|| choices::news_of_who_answers(actor, &conversation.history()))
        .flatten();
    let fitted = setup.companions.fitted.as_ref().filter(|_| !asking.again);
    let version = fitted.and_then(|fitted| {
        let asks = asking.content.to_text();
        news_of_the_version(&conversation.history(), &asks, fitted.borrow().as_ref())
    });
    for news in version.into_iter().chain(news) {
        let note = Arc::from(news.as_str());
        actor.model.rules.apply(Event::Told { note });
        let conversation = conversation.clone();
        doing.then(async move { conversation.note(news).await });
    }
    doing.then(async move {
        let Asking {
            content, options, ..
        } = asking;
        if let Err(error) = conversation.start(content, options).await {
            tracing::error!(%error, "a question that was checked was not taken");
        }
    });
}

/// Tells the model of the answer that broke off before the next question.
fn tell_unfinished(setup: &Setup, unfinished: Option<Unfinished>, doing: &mut Doing) {
    let Some(unfinished) = unfinished else {
        return;
    };
    let conversation = setup.conversation.clone();
    doing.then(async move { unfinished.tell(&conversation).await });
}

/// What the runtime has used so far.
async fn counted(ai: &ActonAI) -> Option<Box<UsageSnapshot>> {
    let counted = runtime::time::timeout(HEARING, ai.usage()).await;
    match counted {
        Ok(Ok(counted)) => Some(Box::new(counted)),
        Ok(Err(error)) => {
            tracing::warn!(%error, "a receipt goes without where the caps stand");
            None
        }
        Err(_) => {
            tracing::warn!("a receipt goes without where the caps stand: nobody answered");
            None
        }
    }
}

/// The end of `turn`, while something about it is not known yet.
fn ended<'a>(actor: &'a mut Chat, turn: &TurnId) -> Option<&'a mut Ended> {
    let ended = actor.model.carried.ended.as_mut();
    ended.filter(|ended| ended.turn == *turn)
}

/// Ends the turn once everybody was heard, nothing of it runs any more, and
/// its record says what it took. A tool that lets go slowly is waited for
/// until [`NotSettled`].
fn over_yet(actor: &mut Chat) -> Doing {
    let recorded = actor.model.carried.recorded;
    let over = |ended: &mut Ended| ended.heard && (ended.waited_for || ended.settled && !recorded);
    if let Some(ended) = actor.model.carried.ended.take_if(over) {
        return turn_ended(actor, ended);
    }
    let ended = actor.model.carried.ended.as_ref();
    let Some(ended) = ended.filter(|ended| ended.heard && ended.settled) else {
        // A new run of the actor has to know that it ended.
        publish(&mut actor.model);
        return Doing::default();
    };
    let (turn, ending) = (ended.turn.clone(), ended.ending());
    actor.model.carried.recorded = false;
    let setup = actor.model.setup();
    let over = TurnOver::new(setup.conversation.id().clone(), turn.clone(), ending);
    let over = over.that_ran_as(actor.model.carried.runs_as.clone());
    let making = async move {
        let result = match &setup.companions.records {
            Some(records) => match records.ask_with_timeout(over, HEARING).await {
                Ok(made) => made.result.map_err(|error| Arc::from(error.to_string())),
                Err(error) => Err(Arc::from(error.to_string())),
            },
            None => Err(Arc::from("nobody records the chat")),
        };
        RecordMade { turn, result }
    };
    actor.model.working = Some(BackgroundTurn::start(actor.handle(), making));
    publish(&mut actor.model);
    Doing::default()
}

/// The turn has ended, and the session has heard everything about it.
fn turn_ended(actor: &mut Chat, ended: Ended) -> Doing {
    let mut doing = Doing::default();
    // What an earlier message has said already does no harm.
    went_in(actor, &ended.turn, &ended.added);
    let (turn, is_settled) = (ended.turn.clone(), ended.settled);
    turn_over(actor, ended, &mut doing);
    if is_settled {
        records_over(actor, |over| over.turn == turn, &mut doing);
        let effects = actor.model.rules.apply(Event::TurnSettled { turn });
        carry_out(actor, effects, &mut doing);
    }
    publish(&mut actor.model);
    doing
}

/// The turn is over and has joined the history.
fn turn_over(actor: &mut Chat, mut ended: Ended, doing: &mut Doing) {
    let setup = actor.model.setup();
    let running = actor.model.rules.view().turn;
    let Some(running) = running.filter(|running| running.turn == ended.turn) else {
        return;
    };
    let row = running.row;
    ended.elapsed = ended
        .elapsed
        .or_else(|| Some(took::between(running.since, setup.ai.now())));
    if let Some(receipt) = &mut ended.receipt {
        took::without_a_record(receipt, &running.tools, &setup.conversation);
    }
    let turn = &ended.turn;
    let carried = &mut actor.model.carried;
    carried.settled = false;
    if std::mem::take(&mut carried.recorded) {
        let conversation = setup.conversation.id().clone();
        let over = TurnOver::new(conversation, turn.clone(), ended.ending());
        let over = over.that_ran_as(carried.runs_as.clone());
        carried.to_record.push(over);
    }
    let outcome = ended.outcome();
    let compactions = ended.result.as_ref().ok();
    let compactions = compactions.map_or(&[][..], |response| &response.compactions);
    let asked_of = actor.model.carried.asked_of.take();
    let (stand_in, news_of_stand_ins) = match &ended.result {
        Ok(response) => {
            let asked = asked_of.as_ref().map_or("", |by| by.provider.as_str());
            let find = |name: &str| setup.ai.provider_info(name).as_ref().map(AnsweredBy::of);
            let carried = &mut actor.model.carried;
            let last = response.answered_by.last();
            let news = carried.news_of(&response.stood_in);
            if let Some(by) = last {
                carried.works_again(&by.provider);
            }
            (carried.answered(asked, last, find), news)
        }
        Err(_) => (None, Vec::new()),
    };
    let outcome = Outcome {
        answered_by: asked_of.map(Arc::new),
        stand_in,
        ..outcome
    };
    let history = setup.conversation.history();
    let meanwhile = setup.conversation.added_while_it_worked();
    let ledger = &mut actor.model.carried.ledger;
    let left = ledger.turn_over(&history, &meanwhile, compactions);
    let effects = actor.model.rules.apply(Event::TurnEnded {
        turn: turn.clone(),
        outcome,
        at: setup.ai.now(),
    });
    let said_goodbye = setup.conversation.should_exit();
    setup.conversation.clear_exit();
    actor.model.carried.last = Some(Arc::new(EndedTurn {
        row: row.clone(),
        turn: ended.turn.clone(),
        result: ended.result,
        record: ended.record,
        said_goodbye,
        news_of_stand_ins,
        guard: actor.model.asking_person.guard,
    }));
    if setup.place.is_some() {
        let view = actor.model.rules.view();
        let note = view.rows.iter().rev().find_map(|held| match &held.what {
            What::Answer(answer) if held.id == row => Some(answer.note(left.answered())),
            _ => None,
        });
        if let Some(note) = note {
            let ledger = &mut actor.model.carried.ledger;
            ledger.keep_turn(row, ended.turn, left, note);
        }
    }
    carry_out(actor, effects, doing);
}

/// Runs a command as the person.
fn run(actor: &mut Chat, row: &RowId, command: &str, doing: &mut Doing) {
    let setup = actor.model.setup();
    let me = actor.handle().clone();
    let run = match actor.model.printers.remove(row) {
        Some(Printer { to, room }) => RunCommand::new(command, &to)
            .owned_by(&me)
            .room(room.0, room.1),
        None => RunCommand::new(command, &me),
    };
    let window = setup.ai.context_window();
    let run = run
        .window(
            window
                .as_ref()
                .map(crate::memory::ContextWindow::available_tokens),
        )
        .secrets(setup.ai.secret_source());
    actor.model.carried.command = Some(run.id().clone());
    if let Some(shell) = setup.shell.clone() {
        doing.then(async move { shell.send(run).await });
    }
}

fn stop_command(model: &ChatSession, doing: &mut Doing) {
    let shell = model.setup().shell.clone();
    if let (Some(shell), Some(id)) = (shell, model.carried.command.clone()) {
        doing.then(async move { shell.send(StopCommand { id }).await });
    }
}

/// The command is over. The conversation hears of it first, and the row and
/// the save come once it has.
fn command_over(actor: &mut Chat, ended: &CommandEnded) {
    let printed = ended.printed.lines();
    let printed = Printed::default().followed_by(printed.map(OutputLine::plain));
    let mut ran = Command::new(ended.command.as_str(), printed, ended.ending.clone());
    ran.left_out = ended.shared.left_out;
    note_command(actor, ran, ended.note.clone());
}

/// Tells the conversation of a command. What the model reads of it holds no
/// key or token of the runtime, as they are now.
fn note_command(actor: &mut Chat, ran: Command, note: Option<String>) {
    let Some(running) = actor.model.rules.view().command else {
        return;
    };
    let setup = actor.model.setup();
    let noting = async move {
        let conversation = &setup.conversation;
        if let Some(note) = note {
            let secrets = setup.ai.secrets().await;
            let note = secrets.taken_out_of(&note).unwrap_or(note);
            conversation.note(note).await;
            if let Err(error) = conversation.sync().await {
                tracing::warn!(%error, "a command's note may be saved with a later turn");
            }
        }
        CommandNoted {
            row: running.row,
            ran,
        }
    };
    actor.model.working = Some(BackgroundTurn::start(actor.handle(), noting));
}

/// Ends what an earlier run of this actor had started. The answers to it
/// went to that run.
fn interrupt(actor: &mut Chat) -> Doing {
    let mut doing = Doing::default();
    if let Some(ended) = actor.model.carried.ended.take() {
        // It had ended by itself. Nobody says any more when it settles.
        let settled = true;
        return turn_ended(actor, Ended { settled, ..ended });
    }
    let view = actor.model.rules.view();
    if let Some(running) = view.turn {
        leave_off(actor, running.turn);
    } else if let Some(running) = view.command {
        stop_command(&actor.model, &mut doing);
        let ran = Command::new(
            running.command.as_ref(),
            Printed::default(),
            Ending::Stopped,
        );
        note_command(actor, ran, note_of_a_lost(&running.command));
    } else if let Some(errand) = view.errand {
        // Its front end may have said that it is done, and not be heard.
        let row = errand.row;
        actor.model.carried.errands.remove(&row);
        doing.extend(apply(actor, |at| Event::ErrandOver { row, at }).0);
    }
    doing
}

/// Has the store keep the question of the turn that runs, and what the turn
/// did so far. Should the program be killed, that is what is left of it.
fn keep_so_far(actor: &mut Chat) {
    if actor.model.keeping.is_some() || actor.model.saving.is_some() {
        // It is looked at again when that is over.
        return;
    }
    let Some(place) = actor.model.setup().place.clone() else {
        return;
    };
    let model = &mut actor.model;
    let (rules, carried) = (&model.rules, &mut model.carried);
    let asked_of = carried.asked_of.as_ref();
    let entry = carried.ledger.so_far(|| {
        let answer = row::Answer {
            answered_by: asked_of.cloned().map(Arc::new),
            ..rules.so_far()?
        };
        Some(answer.note(&[]))
    });
    let Some(entry) = entry else {
        return;
    };
    let row = entry.row().clone();
    let keeping = async move {
        let result = entry.save(place).await;
        KeptSoFar { row, result }
    };
    actor.model.keeping = Some(BackgroundTurn::start(actor.handle(), keeping));
}

/// Asks the store to keep what this row is about.
fn save(actor: &mut Chat, row: RowId) {
    if actor.model.keeping.is_some() {
        actor.model.saves_next = Some(row);
        return;
    }
    // Noted before it goes, so that a new run of the actor knows of it too.
    let entries = actor.model.carried.ledger.sends(&row);
    let place = actor.model.setup().place.clone();
    let saving = async move {
        let (kept, result) = match place {
            Some(place) => ledger::save_all(entries, place).await,
            None => (entries.len(), Ok(())),
        };
        SaveOver { row, kept, result }
    };
    actor.model.saving = Some(BackgroundTurn::start(actor.handle(), saving));
}

fn save_over(actor: &mut Chat, row: RowId, kept: usize, result: Result<(), NotKept>) -> Doing {
    let ledger = &mut actor.model.carried.ledger;
    let held = ledger.is_saved(&row, kept);
    let why = match result {
        Ok(()) => {
            let (mut doing, _) = apply(actor, |at| {
                let row = row.clone();
                Event::Saved { row, at }
            });
            let conversation = actor.model.setup().conversation.id().clone();
            let broker = actor.broker().clone();
            let told: Option<Told> = match held {
                Some(Held::Turn(turn)) => {
                    let saved = TurnSaved { conversation, turn };
                    Some(Box::pin(async move { broker.broadcast(saved).await }))
                }
                Some(Held::Note) => {
                    let saved = NoteSaved { conversation, row };
                    Some(Box::pin(async move { broker.broadcast(saved).await }))
                }
                None => None,
            };
            if let Some(told) = told {
                doing.0.insert(0, told);
            }
            return doing;
        }
        Err(NotKept::Refused(why)) => {
            ledger.is_refused(&row);
            why
        }
        Err(NotKept::Unanswered(why)) => why,
    };
    apply(actor, |at| Event::NotSaved { row, why, at }).0
}

/// Lets go of the chat: of the store's claim last, so that whoever opens it
/// next finds it whole.
pub(super) fn close(actor: &mut Chat, doing: &mut Doing) {
    if actor.model.choices.are_being_saved() {
        // It is heard of as a message, and in time even when the store is
        // silent.
        actor.model.closes_once_saved = true;
        return;
    }
    let setup = actor.model.setup();
    let records = setup.companions.records.clone();
    if records.is_some() && !matches!(actor.model.records, Records::Over) {
        // So is this.
        actor.model.closes_once_saved = true;
        if matches!(actor.model.records, Records::Kept) {
            actor.model.records = Records::LettingGo { _asking: None };
            let me = actor.handle().clone();
            doing.then(async move { me.send(LetGoOfRecords).await });
        }
        return;
    }
    actor.model.closes_once_saved = false;
    // Before it can stop, so that nobody is given an actor that answers no
    // more.
    setup.stage.send_replace(Stage::Leaving);
    choices::over(actor, doing);
    // Of a turn that never settled, when closing took too long.
    records_over(actor, |_| true, doing);
    if actor.model.asking_person.guard != Guard::Nothing {
        let setup = Arc::clone(&setup);
        doing.then(async move {
            if let Some(desk) = setup.ai.approvals() {
                desk.guard(setup.conversation.id(), Guard::Nothing).await;
            }
        });
    }
    let running = actor.model.wait_for_nothing();
    let closes = setup.conversation.id().clone();
    doing.then(async move {
        if !BackgroundTurn::all_over(running, STOPS_WITHIN).await {
            tracing::warn!(conversation = %closes, limit = ?STOPS_WITHIN, "a chat closes while something it had running does not stop");
        }
    });
    let view = actor.model.view();
    let askers = std::mem::take(&mut actor.model.closing);
    let went_back = actor.model.carried.going_back.take().map(Going::over);
    let conversation = setup.conversation.id().clone();
    let broker = actor.broker().clone();
    let number = actor.model.number;
    doing.then(async move {
        // First of all, so that whoever opens the chat next, or looks for its
        // session, does not get this one.
        let over = SessionOver {
            conversation,
            number,
        };
        setup.sessions.send(over).await;
        let goes_on = went_back.as_ref().and_then(|(_, went)| went.goes_on());
        setup.let_go(&broker, goes_on.cloned()).await;
        if let Some((asker, went)) = went_back {
            asker.send(went).await;
        }
        for asker in askers {
            asker.send(Closed { view: view.clone() }).await;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::super::beside::AtWork;
    use super::super::choices::{ChatSettings, ChoiceMade, ChooseForConversation};
    use super::super::row::Row;
    use super::super::view::{RunningTurn, Step};
    use super::*;
    use crate::config::conversation::{
        ConversationChoice, ConversationSettings, NotChosen, OpensOn,
    };
    use crate::llm::ProviderConfig;
    use crate::messages::StopReason;

    /// A chat that is not saved and has nothing beside it. The supervisor
    /// here lets go of nothing, so the chat's actor runs on after the chat
    /// has closed for as long as the test does.
    async fn at_nothing(ai: &ActonAI, view: View, stage: Stage) -> Arc<Setup> {
        let mut runtime = ai.runtime().clone();
        Arc::new(Setup {
            conversation: ai.conversation().build().await,
            ai: ai.clone(),
            shell: None,
            place: None,
            opening: Opening::default(),
            companions: Companions::default(),
            every_image: false,
            proposals: None,
            people: tokio::sync::watch::Sender::new(()),
            holders: tokio::sync::watch::Sender::new(()),
            sessions: runtime.new_actor::<ChatSession>().start().await,
            view: watch::Sender::new(view),
            carried: watch::Sender::new(Carried::new(Ledger::default(), None)),
            stage: watch::Sender::new(stage),
        })
    }

    #[tokio::test]
    async fn a_chat_is_empty_only_until_something_was_said_in_it() {
        let hosted = ProviderConfig::openai_compatible("http://models.example.com/v1", "small");
        let ai = ActonAI::builder().app_name("chat-actor").provider(hosted);
        let ai = ai.launch().await.expect("it launches");
        let mut setup = at_nothing(&ai, View::default(), Stage::Open).await;
        let gone = ConversationSettings::read(Some(r#"{"provider":"gone"}"#));
        let providers = ai.providers();
        {
            let setup = Arc::get_mut(&mut setup).expect("nobody else has it");
            setup.opening.began_empty = true;
        }
        let opens_on = gone.opens_on(&setup.finds(&providers));
        assert!(matches!(opens_on, OpensOn::Instead { .. }), "{opens_on:?}");

        // Its own model goes away while it is open. What was said may not
        // go to another service without a question.
        let said = ai.conversation().restore([Message::user("hello")]);
        Arc::get_mut(&mut setup)
            .expect("nobody else has it")
            .conversation = said.build().await;
        let opens_on = gone.opens_on(&setup.finds(&providers));
        assert!(matches!(opens_on, OpensOn::AskFirst { .. }), "{opens_on:?}");
        ai.shutdown().await.expect("it shuts down");
    }

    #[tokio::test]
    async fn nobody_waits_for_a_choice_in_a_chat_that_has_closed() {
        let nowhere = ProviderConfig::openai_compatible("http://127.0.0.1:9/v1", "small");
        let ai = ActonAI::builder().app_name("chat-actor").provider(nowhere);
        let ai = ai.launch().await.expect("it launches");
        let mut runtime = ai.runtime().clone();
        let setup = at_nothing(&ai, View::default(), Stage::Open).await;
        let mut stage = setup.stage.subscribe();
        let mut chat = runtime.new_actor::<ChatSession>();
        configure(&mut chat, &setup, 1);
        let chat = chat.start().await;
        // It says nothing about what a setting takes, so a choice waits.
        let keeper = ai.config_keeper();
        keeper.stop().await.expect("the keeper stops");
        let choose = || {
            let choice = ConversationChoice::Effort(None);
            chat.ask_with_timeout(ChooseForConversation::new(choice), CLOSE_LIMIT / 10)
        };
        let closed = Ok(ChoiceMade::Refused(NotChosen::Closed));

        let close = async {
            let mut view = setup.view.subscribe();
            let waits = view.wait_for(|view| view.settings.choosing).await;
            drop(waits.expect("it runs"));
            chat.ask(Close::new()).await.expect("it closes");
        };
        let (before, ()) = tokio::join!(choose(), close);
        assert_eq!(before.map_err(|error| error.to_string()), closed);

        let left = stage.wait_for(|stage| *stage == Stage::Left).await;
        drop(left.expect("the chat is there"));
        let after = choose().await;
        assert_eq!(after.map_err(|error| error.to_string()), closed);
    }

    /// Its actor stops right after, and what comes then finds nobody.
    #[tokio::test]
    async fn a_chat_that_has_closed_listens_to_the_others_no_more() {
        let nowhere = ProviderConfig::openai_compatible("http://127.0.0.1:9/v1", "small");
        let ai = ActonAI::builder().app_name("chat-actor").provider(nowhere);
        let ai = ai.launch().await.expect("it launches");
        let setup = at_nothing(&ai, View::default(), Stage::Open).await;
        let (others_work, at_work) = tokio::sync::watch::channel(AtWork::default());
        let mut chat = ai.runtime().clone().new_actor::<ChatSession>();
        configure(&mut chat, &setup, 2);
        chat.model.beside = Beside::of(at_work);
        let chat = chat.start().await;
        assert!(!others_work.is_closed(), "it listens while it is open");

        let closed = chat.ask_with_timeout(Close::new(), CLOSE_LIMIT * 2).await;
        closed.expect("it closes");
        assert!(others_work.is_closed());
    }

    /// A program's own tool can block its thread for as long as it likes.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_chat_closes_though_something_it_runs_does_not_stop() {
        let nowhere = ProviderConfig::openai_compatible("http://127.0.0.1:9/v1", "small");
        let ai = ActonAI::builder().app_name("chat-actor").provider(nowhere);
        let ai = ai.launch().await.expect("it launches");
        let setup = at_nothing(&ai, View::default(), Stage::Open).await;
        let mut chat = ai.runtime().clone().new_actor::<ChatSession>();
        configure(&mut chat, &setup, 2);
        let owner = ai
            .runtime()
            .clone()
            .new_actor::<ChatSession>()
            .start()
            .await;
        let (begins, begun) = tokio::sync::oneshot::channel();
        let (goes_on, waits) = std::sync::mpsc::channel::<()>();
        chat.model.working = Some(BackgroundTurn::start(&owner, async move {
            let _ = begins.send(());
            let _ = waits.recv();
            CloseOverdue
        }));
        let chat = chat.start().await;
        begun.await.expect("it runs");

        let closed = chat.ask_with_timeout(Close::new(), STOPS_WITHIN * 10).await;
        closed.expect("it closes");
        // Until here it was in the way.
        drop(goes_on);
    }

    #[tokio::test]
    async fn a_run_that_starts_while_the_chat_closes_goes_on_closing() {
        let nowhere = ProviderConfig::openai_compatible("http://127.0.0.1:9/v1", "small");
        let ai = ActonAI::builder().app_name("chat-actor").provider(nowhere);
        let ai = ai.launch().await.expect("it launches");
        for choosing in [false, true] {
            // An earlier run said that the chat is over, and got no further.
            let settings = ChatSettings {
                choosing,
                ..ChatSettings::default()
            };
            let view = View {
                closing: true,
                settings,
                ..View::default()
            };
            let setup = at_nothing(&ai, view, Stage::Leaving).await;
            let mut stage = setup.stage.subscribe();
            let mut chat = ai.runtime().clone().new_actor::<ChatSession>();
            configure(&mut chat, &setup, 2);
            chat.start().await;

            let left = stage.wait_for(|stage| *stage == Stage::Left);
            let left = tokio::time::timeout(CLOSE_LIMIT, left).await;
            drop(
                left.expect("it closes by itself")
                    .expect("the chat is there"),
            );
        }
    }

    #[tokio::test]
    async fn an_answer_that_had_arrived_is_complete_after_a_restart() {
        let nowhere = ProviderConfig::openai_compatible("http://127.0.0.1:9/v1", "small");
        let ai = ActonAI::builder().app_name("chat-actor").provider(nowhere);
        let ai = ai.launch().await.expect("it launches");
        let mut runtime = ai.runtime().clone();

        // An earlier run waited for the desk's last word when it stopped.
        let asked = Row::new(What::Question(Question::new("how tall?")));
        let running = RunningTurn {
            row: RowId::new(),
            turn: TurnId::new(),
            text: Arc::from("3 m"),
            tools: Arc::default(),
            for_agents: Arc::default(),
            added: Arc::default(),
            agents_waiting_for_room: 0,
            round_at: 0,
            step: Step::Answering,
            since: ai.now(),
        };
        let mut carried = Carried::new(Ledger::default(), None);
        carried.ended = Some(Ended {
            turn: running.turn.clone(),
            result: Ok(CollectedResponse::new("3 m".into(), StopReason::EndTurn, 0)),
            elapsed: None,
            receipt: None,
            added: Vec::new(),
            heard: false,
            settled: false,
            waited_for: false,
            record: None,
        });
        let setup = Arc::new(Setup {
            conversation: ai.conversation().build().await,
            ai,
            shell: None,
            place: None,
            opening: Opening::default(),
            companions: Companions::default(),
            every_image: false,
            proposals: None,
            people: tokio::sync::watch::Sender::new(()),
            holders: tokio::sync::watch::Sender::new(()),
            sessions: runtime.new_actor::<ChatSession>().start().await,
            view: watch::Sender::new(View {
                rows: Arc::from([asked]),
                turn: Some(running),
                ..View::default()
            }),
            carried: watch::Sender::new(carried),
            stage: watch::Sender::new(Stage::Open),
        });
        let mut view = setup.view.subscribe();
        let mut chat = runtime.new_actor::<ChatSession>();
        configure(&mut chat, &setup, 1);
        chat.start().await;

        let over = view.wait_for(|view| view.turn.is_none());
        let rows = over.await.expect("it runs").rows.clone();
        let What::Answer(answer) = &rows[1].what else {
            panic!("an answer: {rows:?}");
        };
        assert_eq!(answer.ending, super::super::note::Ending::Complete);
        assert_eq!(&*answer.text, "3 m");
    }
}
