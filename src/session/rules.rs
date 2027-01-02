//! What happens in an open chat, as rules that ask nobody anything.
//!
//! [`Rules::apply`] takes one [`Event`], changes what the rules hold and
//! says with [`Effect`]s what has to be done about it. [`Rules::view`] is
//! what a front end draws. There is no actor, clock or model here, so a
//! test can play any order of events.
//!
//! One thing runs at a time, a turn or a command of the person's own. What
//! is sent meanwhile waits in the queue. A turn or a command that is over is
//! saved, and the next one starts when the store has answered. A save that
//! fails never ends the chat: what is not saved is named in the view, and
//! goes with the next save.

use super::asked::{AskedCall, SettingAnswer};
use super::back::NotBack;
use super::choices::ChatSettings;
use super::note::{AgentCall, AnsweredBy, Consent, Ending, Receipt, Returned, Tool};
use super::row::{sources, Added, Answer, Command, Question, Row, RowId, What};
use super::view::{
    Retry, RunningCommand, RunningErrand, RunningTurn, Step, StillOpen, Unsaved, View, Without,
};
use crate::agreements::FileShown;
use crate::approval::desk::{Answer as Answers, DecidedBy, Guard};
use crate::clock::EventTime;
use crate::config::tool::ProposeSetting;
use crate::input::{Goes, MessageQueue, Waiting};
use crate::memory::MemoryChanges;
use crate::policy::Refused;
use crate::projects::work::TasksReported;
use crate::prompt::ImagesLeftOut;
use crate::shell::command_in;
use crate::skills::SkillsTold;
use crate::types::{ProposalId, TurnId};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

/// Something that happened.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Event {
    /// Tasks of the project have news for its coordinator, and it is to go
    /// on by itself. Nothing comes of it unless the chat is at rest: with
    /// the next question the news comes anyway.
    TasksHaveNews {
        /// The row it will be.
        row: RowId,
        /// When.
        at: EventTime,
    },
    /// The person stopped every task. The turn that runs stops too, and no
    /// news begins another until they send something.
    TasksStopped,
    /// The person sent a question, or a command of their own: words that
    /// begin with [`MARK`](crate::shell::MARK).
    Submitted {
        /// The row it will be, and its name while it waits.
        row: RowId,
        /// What they sent.
        said: Question,
        /// When it may go, should it have to wait. A command waits for the
        /// end of the turn, whatever this says.
        goes: Goes,
        /// When.
        at: EventTime,
    },
    /// The running turn has taken these messages in, which
    /// [`Rules::hand_in`] gave it.
    WentIn {
        /// The turn.
        turn: TurnId,
        /// The messages.
        rows: Vec<RowId>,
    },
    /// The person wants a message back that waits, to change or drop it.
    TakenBack {
        /// The message.
        row: RowId,
    },
    /// The person sends the next message that waits, although the answer
    /// before it failed.
    NextSent {
        /// When.
        at: EventTime,
    },
    /// The person asked for another try at the last question.
    Retried {
        /// The row it will be, should it be asked as a question of its own.
        row: RowId,
        /// When.
        at: EventTime,
    },
    /// The person asked to stop what runs. It stops nothing that began
    /// later.
    StopRequested {
        /// The row the turn's answer, or the command, will be.
        row: RowId,
    },
    /// What waits stays until it is let go: another model is about to take
    /// over.
    Paused,
    /// What waits stays until the person sends it: it was meant for a model
    /// that did not take over.
    Held,
    /// Whether questions may be put to a model at all. They wait while the
    /// person has to say which one.
    MayAsk {
        /// Whether they may.
        may_ask: bool,
        /// When.
        at: EventTime,
    },
    /// The person chose another provider, effort or temperature, and it is
    /// not known yet whether the chat can have it. Nothing goes to a model
    /// meanwhile.
    Choosing,
    /// It is known now, for every choice that waited.
    Chosen {
        /// Whether what waits is held for the person, because the chat stays
        /// on the provider they wanted to leave.
        holds: bool,
        /// When.
        at: EventTime,
    },
    /// What waits may go again.
    Resumed {
        /// When.
        at: EventTime,
    },
    /// The model has taken a request of the turn.
    RoundStarted {
        /// The turn.
        turn: TurnId,
        /// Whether it is in the place of a request that broke off or
        /// failed, whose words are not part of the answer.
        starts_over: bool,
    },
    /// A request of the turn, or of one that works for it, waits until
    /// others on their way have ended.
    WaitsForRoom {
        /// The turn.
        turn: TurnId,
        /// The turn whose request waits: the same one, or an agent's.
        by: TurnId,
    },
    /// The request of this turn does not wait any more, or the turn is over.
    WaitForRoomOver {
        /// The turn whose request waited.
        by: TurnId,
    },
    /// The model wrote something.
    Wrote {
        /// The turn.
        turn: TurnId,
        /// What.
        text: String,
    },
    /// The model called a tool.
    ToolStarted {
        /// The turn.
        turn: TurnId,
        /// The engine's name for the call.
        call: String,
        /// The tool.
        name: String,
        /// What it was called with.
        arguments: Value,
    },
    /// A front end wants to do this itself when its turn comes.
    ErrandSent {
        /// The errand.
        row: RowId,
        /// What the queue shows.
        text: Arc<str>,
        /// Whether nothing of the chat goes on beside it.
        alone: bool,
        /// When.
        at: EventTime,
    },
    /// The front end is done with it, or gone.
    ErrandOver {
        /// The errand.
        row: RowId,
        /// When.
        at: EventTime,
    },
    /// The turn's question waits until the person has answered about these
    /// instruction files.
    FilesAsked {
        /// The turn.
        turn: TurnId,
        /// The files. With none it waits no more, and its time counts from
        /// here.
        files: Vec<FileShown>,
        /// When.
        at: EventTime,
    },
    /// The turn's question goes to the model now, with what the chat's
    /// companions had for it.
    Prepared {
        /// The turn.
        turn: TurnId,
        /// What changed in the project's memory, as the model is told it. It
        /// becomes a row before the question, where the history has it too.
        memory: Option<MemoryChanges>,
        /// Which skills changed, as the model is told it. It is a row of its
        /// own behind that one.
        skills: Option<SkillsTold>,
        /// What became of the project's tasks, in the chat of its
        /// coordinator. It is the last row before the question.
        reports: Option<TasksReported>,
        /// What it goes without.
        without: Vec<Without>,
    },
    /// The model is told something with the last question. It becomes a row
    /// before the question, where the history has it too.
    Told {
        /// What.
        note: Arc<str>,
    },
    /// A tool returned, failed, or was refused.
    ToolEnded {
        /// The turn.
        turn: TurnId,
        /// The engine's name for the call.
        call: String,
        /// What came of it.
        returned: Returned,
        /// Why it did not run, for one that was refused.
        refused: Option<Refused>,
    },
    /// A tool call waits for the person's yes.
    CallAsked(AskedCall),
    /// The call does not wait any more: its turn was stopped, or nobody was
    /// there to answer.
    CallLetGo {
        /// The ticket of the question.
        ticket: u64,
    },
    /// The person answered.
    CallAnswered {
        /// The ticket of the question.
        ticket: u64,
        /// What they said.
        answer: Answers,
        /// What they wrote with it.
        words: Option<String>,
    },
    /// The model proposes a change to a setting.
    SettingAsked(ProposeSetting),
    /// The proposal is not open any more.
    SettingLetGo {
        /// Which.
        id: ProposalId,
    },
    /// The person answered a proposal.
    SettingAnswered {
        /// Which.
        id: ProposalId,
        /// What they said.
        answer: SettingAnswer,
        /// What they wrote with it.
        words: Option<String>,
    },
    /// What the person wrote with a no to a proposal, for the running turn.
    /// It is the message of theirs that the model reads next.
    SaidWithNo {
        /// The row it gets.
        row: RowId,
        /// Their words, cleaned.
        words: Arc<str>,
    },
    /// The approval desk ruled on a call, with or without the person.
    CallDecided {
        /// The turn.
        turn: TurnId,
        /// The engine's name for the call.
        call: String,
        /// What decided it.
        by: DecidedBy,
        /// What the person wrote with a no, cleaned.
        words: Option<String>,
    },
    /// The turn is over.
    TurnEnded {
        /// The turn.
        turn: TurnId,
        /// How it went.
        outcome: Outcome,
        /// When.
        at: EventTime,
    },
    /// Nothing of the turn runs any more, its tools included.
    TurnSettled {
        /// The turn.
        turn: TurnId,
    },
    /// The person's own command is over.
    CommandEnded {
        /// The row it will be.
        row: RowId,
        /// What came of it.
        ran: Command,
        /// When.
        at: EventTime,
    },
    /// The store holds what [`Effect::Save`] asked it to keep.
    Saved {
        /// The row that was named.
        row: RowId,
        /// When.
        at: EventTime,
    },
    /// The store refused it, or did not answer in time.
    NotSaved {
        /// The row that was named.
        row: RowId,
        /// Why.
        why: Arc<str>,
        /// When.
        at: EventTime,
    },
    /// The person wants to begin again under the same name.
    ClearRequested,
    /// The person wants to go back to an earlier message.
    GoBackRequested,
    /// What [`Effect::GoBack`] asked for is over.
    WentBack {
        /// What the model was told of it, and the row that is.
        noted: Option<(RowId, Arc<str>)>,
        /// Whether the chat goes on as another conversation, so that this
        /// session is over.
        goes_on_elsewhere: bool,
        /// When.
        at: EventTime,
    },
    /// The chat is to be closed.
    CloseRequested {
        /// How the turn that runs ends for it.
        turn_ends: Ending,
    },
    /// The chat is to close by itself, once nothing keeps it open any more:
    /// see [`StillOpen`]. What the store refused is tried once more.
    CloseWhenDone,
    /// It is not to do that any more. Nothing comes of it once the chat
    /// closes.
    StayOpen,
    /// What else keeps the chat open is this now.
    Outside(Outside),
    /// Closing has taken as long as it may. The chat closes with whatever
    /// still runs, and with what is not saved named in the view.
    CloseOverdue,
    /// Whoever carries these rules out has started, with the chat as
    /// [`Rules::resumed`] gave it. What was not saved is saved now, unless
    /// something has to end first.
    Started,
}

/// What keeps a chat open that is told to [close when it is
/// done](Event::CloseWhenDone), and that its rules can't see by themselves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Outside {
    /// Whether somebody else still has work for the chat.
    pub held_open: bool,
    /// Whether the store has the chat's own model and settings.
    pub choices: Kept,
}

/// Whether the store has something that belongs to a chat.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Kept {
    /// It has, or there is nothing to keep.
    #[default]
    Yes,
    /// It is asked to.
    Soon,
    /// It refused.
    Refused,
}

/// How a turn went.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Outcome {
    /// How it ended.
    pub ending: Ending,
    /// Why, for one that failed.
    pub why: Option<Arc<str>>,
    /// The whole answer, of a turn that has one.
    pub text: Option<Arc<str>>,
    /// What answered, and where the turn was sent for it.
    pub answered_by: Option<Arc<AnsweredBy>>,
    /// Who answered in its place, when another one did.
    pub stand_in: Option<Arc<AnsweredBy>>,
    /// How long it took.
    pub elapsed: Option<Duration>,
    /// What it took, as far as that is known.
    pub receipt: Option<Receipt>,
    /// Whether the token limit for one answer ended it.
    pub cut_at_limit: bool,
    /// The images the model was not shown.
    pub images_left_out: Option<Arc<ImagesLeftOut>>,
}

impl Outcome {
    /// The model answered with `text`.
    #[must_use]
    pub fn answered(text: impl Into<Arc<str>>) -> Self {
        Self {
            ending: Ending::Complete,
            text: Some(text.into()),
            ..Self::default()
        }
    }

    /// The person stopped it.
    #[must_use]
    pub fn stopped() -> Self {
        Self {
            ending: Ending::Stopped,
            ..Self::default()
        }
    }

    /// It failed, for this reason.
    #[must_use]
    pub fn failed(why: impl Into<Arc<str>>) -> Self {
        Self {
            ending: Ending::Failed,
            why: Some(why.into()),
            ..Self::default()
        }
    }
}

/// Something that has to be done.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Effect {
    /// Put a question to the model.
    Ask {
        /// The turn it is.
        turn: TurnId,
        /// The question.
        said: Question,
        /// Whether it stands in the conversation already and had no answer.
        again: bool,
    },
    /// Stop the turn. Its end follows as [`Event::TurnEnded`].
    CancelTurn {
        /// The turn.
        turn: TurnId,
        /// Whether the person asked for just that, and not only the chat to
        /// be closed.
        by_the_person: bool,
    },
    /// Run a command as the person.
    RunCommand {
        /// The row it will be.
        row: RowId,
        /// The command.
        command: Arc<str>,
    },
    /// Tell the front end that its errand's turn has come. Its end follows
    /// as [`Event::ErrandOver`].
    BeginErrand {
        /// The errand.
        row: RowId,
        /// Its text.
        text: Arc<str>,
    },
    /// Tell the front end that the person stopped its errand. Its end follows
    /// as [`Event::ErrandOver`].
    StopErrand {
        /// The errand.
        row: RowId,
    },
    /// Stop that command. Its end follows as [`Event::CommandEnded`].
    StopCommand {
        /// The row it will be.
        row: RowId,
    },
    /// Save what this turn or command left, and answer with
    /// [`Event::Saved`] or [`Event::NotSaved`]. One is asked for at a time,
    /// the oldest first.
    Save {
        /// The row of the answer or the command.
        row: RowId,
    },
    /// Begin the conversation again, with nothing in it.
    Clear,
    /// What was sent is not taken.
    Refused {
        /// The row it would have been.
        row: RowId,
        /// Why.
        because: Refusal,
    },
    /// Give the person's answer to a tool call to whoever waits for it.
    AnswerCall {
        /// The ticket of the question.
        ticket: u64,
        /// What they said.
        answer: Answers,
        /// What they wrote with it.
        words: Option<String>,
    },
    /// Do what the person said to a proposal, and say so to whoever waits
    /// for it.
    AnswerSetting {
        /// The proposal.
        proposal: Box<ProposeSetting>,
        /// What they said.
        answer: SettingAnswer,
        /// What they wrote with it.
        words: Option<String>,
    },
    /// The question that was answered is not open any more.
    NotOpen,
    /// The chat is not cleared: something runs, waits or is being saved.
    NotCleared,
    /// Go back now: nothing runs and everything is saved. The end follows
    /// as [`Event::WentBack`]. Given out again to whoever carries on with a
    /// chat that was in the middle of it.
    GoBack,
    /// The chat does not go back, and nothing was changed.
    NotBack(NotBack),
    /// Nothing runs any more and the last save is answered, so the session
    /// can let go of the chat. Said once.
    Close,
}

/// Why something that was sent is not taken.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Refusal {
    /// There was nothing in it.
    Empty,
    /// The chat is closing.
    Closing,
    /// The chat is going back to an earlier message. What is said next
    /// depends on what comes of that.
    GoingBack,
    /// No model can be sent one of its images, for this reason.
    Image(Arc<str>),
}

/// An open chat, by its rules. See the [module documentation](self).
#[derive(Clone, Debug, Default)]
pub struct Rules {
    rows: Arc<[Row]>,
    running: Option<Running>,
    queue: MessageQueue<RowId>,
    /// Whether there is no store to save to.
    unstored: bool,
    /// Whether no model may be asked until the person has named one.
    asks_nobody: bool,
    /// Whether a choice of the person's waits, which may be for another
    /// model.
    choosing: bool,
    /// Another try at the last question, asked for while a choice waits or
    /// the store is at work: the row it would be if it is asked as a new
    /// one.
    tries_again: Option<RowId>,
    /// Tasks have news, which came while the store was at work: the row of
    /// the question that this will be.
    has_news: Option<RowId>,
    /// Whether the person stopped the tasks, so that their news waits for
    /// what they send next.
    tasks_stopped: bool,
    /// Whether nothing the person sends is a command.
    questions_only: bool,
    asked: Vec<AskedCall>,
    proposed: Vec<ProposeSetting>,
    asked_files: Arc<[FileShown]>,
    went_without: Arc<[Without]>,
    unsaved: Unsaved,
    /// The first of the unsaved, while the store is asked to keep it.
    saving: Option<RowId>,
    /// The turns that are over and may have a tool that still lets go.
    settling: Vec<TurnId>,
    going_back: GoingBack,
    when_done: WhenDone,
    outside: Outside,
    closing: Closing,
    /// How a turn ends that closing stops.
    closes_as: Ending,
}

/// What runs.
#[derive(Clone, Debug)]
enum Running {
    Turn(Box<LiveTurn>),
    Command(RunningCommand),
    Errand(RunningErrand),
}

/// How far a chat is with going back.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum GoingBack {
    #[default]
    No,
    /// Asked for. Something is still being saved, or a tool lets go.
    Asked,
    /// [`Effect::GoBack`] was given out.
    Begun,
}

/// Whether a chat closes by itself when its work is over.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum WhenDone {
    #[default]
    StaysOpen,
    /// It was told to before it was [resumed](Rules::resumed). What is still
    /// to be done is known from [`Event::Started`] on.
    OnceStarted,
    Closes,
}

/// How far a chat is with closing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Closing {
    #[default]
    Open,
    /// Asked for. Something still runs or is being saved.
    Asked,
    /// [`Effect::Close`] was given out.
    Done,
}

/// The turn that runs.
#[derive(Clone, Debug)]
struct LiveTurn {
    row: RowId,
    turn: TurnId,
    text: String,
    /// Where in `text` the words of the last request begin.
    round_at: usize,
    tools: Vec<Arc<Tool>>,
    /// Who let calls run that are not known to have started: the desk's
    /// news and the engine's come by different ways.
    early: HashMap<String, Consent>,
    /// The calls that the person was asked about and the engine has not said
    /// to have started.
    not_started: Vec<Tool>,
    /// What the person was asked for agents that work for this turn.
    for_agents: Vec<AgentCall>,
    added: Vec<Added>,
    /// The turns with a request that waits for room under a cap: this one,
    /// or those of agents that work for it.
    waits_for_room: HashSet<TurnId>,
    step: Step,
    /// How it ends when it was stopped because the chat closed.
    closed_as: Option<Ending>,
    since: EventTime,
}

impl LiveTurn {
    /// The call the engine names `call` that has not returned. A model
    /// server may use a name again in a later round, so the newest counts.
    fn calling(&mut self, call: &str) -> Option<&mut Tool> {
        self.tools
            .iter_mut()
            .rev()
            .find(|tool| tool.call == call && tool.result.is_none())
            .map(Arc::make_mut)
    }

    /// The person is asked about a call. They see it before the engine has
    /// said that it starts, and it stays when the turn ends in between.
    fn asked_about(&mut self, asked: &AskedCall) {
        self.consented(&asked.call, |_| Consent::Unanswered);
        let mut known = self.tools.iter().map(Arc::as_ref).chain(&self.not_started);
        if !known.any(|tool| *tool.call == *asked.call) {
            let (name, arguments) = (asked.tool.as_str(), (*asked.arguments).clone());
            let mut tool = Tool::new(&*asked.call, name, arguments, Consent::Unanswered);
            tool.at = self.text.len();
            self.not_started.push(tool);
        }
    }

    /// Notes who let the newest call of this name run, or did not.
    fn consented(&mut self, call: &str, consent: impl FnOnce(Consent) -> Consent) {
        let named = self.tools.iter_mut().rev().find(|tool| tool.call == call);
        let so_far = match named.map(Arc::make_mut) {
            Some(tool) => &mut tool.consent,
            None => self
                .early
                .entry(call.to_string())
                .or_insert(Consent::NotAsked),
        };
        *so_far = consent(*so_far);
    }

    /// Adds a call the engine started.
    fn started(&mut self, mut tool: Tool) {
        tool.at = self.text.len();
        if let Some(consent) = self.early.remove(&tool.call) {
            tool.consent = consent;
        }
        self.not_started.retain(|asked| asked.call != tool.call);
        self.tools.push(Arc::new(tool));
    }

    /// A request goes to the model. One that `starts_over` takes back what
    /// was written since the last one began.
    fn round_started(&mut self, starts_over: bool) {
        if starts_over {
            let end = self.round_at;
            self.text.truncate(end);
            // What a person added while it wrote stands behind what is left.
            for added in &mut self.added {
                added.at = added.at.min(end);
            }
        }
        self.round_at = self.text.len();
        self.step = Step::Thinking;
    }

    fn wrote(&mut self, text: &str) {
        self.text.push_str(text);
        self.step = Step::Answering;
        // The model writes nothing while it waits for its tools, so words
        // that arrive while a call runs were written before it, and the
        // call belongs behind them.
        let end = self.text.len();
        for tool in &mut self.tools {
            if tool.result.is_none() {
                Arc::make_mut(tool).at = end;
            }
        }
    }

    /// What it is doing, as a front end shows it.
    fn step(&self) -> Step {
        let works = self.tools.iter().any(|tool| tool.result.is_none());
        match self.step {
            Step::Stopping => Step::Stopping,
            _ if self.waits_for_room.contains(&self.turn) => Step::WaitingForRoom,
            _ if works => Step::Working,
            step => step,
        }
    }

    fn view(&self) -> RunningTurn {
        let waiting = self.waits_for_room.iter();
        let agents_waiting_for_room = waiting.filter(|by| **by != self.turn).count();
        RunningTurn {
            agents_waiting_for_room,
            row: self.row.clone(),
            turn: self.turn.clone(),
            text: Arc::from(self.text.as_str()),
            round_at: self.round_at,
            tools: self.tools.iter().cloned().collect(),
            for_agents: Arc::from(self.for_agents.as_slice()),
            added: Arc::from(self.added.as_slice()),
            step: self.step(),
            since: self.since,
        }
    }

    /// The answer the turn leaves.
    fn ended(self, outcome: Outcome) -> (RowId, Answer) {
        let started = self.tools.into_iter().map(Arc::unwrap_or_clone);
        let asked = self.not_started.into_iter().map(|mut tool| {
            if let Some(consent) = self.early.get(&tool.call) {
                tool.consent = *consent;
            }
            tool
        });
        let tools: Arc<[Tool]> = started.chain(asked).collect();
        // Each call says where in the text it was made as the text arrived,
        // so an answer with calls keeps that text.
        let text = match outcome.text {
            // Where a message went in is a place in that text too.
            Some(whole) if tools.is_empty() || self.text.is_empty() => whole,
            _ => Arc::from(self.text),
        };
        let ending = match outcome.ending {
            Ending::Stopped => self.closed_as.unwrap_or(Ending::Stopped),
            ending => ending,
        };
        let answer = Answer {
            text,
            ending,
            why: outcome.why,
            cut_at_limit: outcome.cut_at_limit,
            sources: Arc::new(sources(&tools)),
            tools,
            for_agents: Arc::from(self.for_agents),
            added: Arc::from(self.added),
            answered_by: outcome.answered_by,
            stand_in: outcome.stand_in,
            elapsed: outcome.elapsed,
            receipt: outcome.receipt,
            images_left_out: outcome.images_left_out,
            turn: Some(self.turn),
            ..Answer::default()
        };
        (self.row, answer)
    }
}

impl Rules {
    /// A chat with these rows in it, all of them saved.
    #[must_use]
    pub fn new(rows: Arc<[Row]>) -> Self {
        Self {
            rows,
            ..Self::default()
        }
    }

    /// The same chat, with no store to save it to.
    #[must_use]
    pub const fn unstored(mut self) -> Self {
        self.unstored = true;
        self
    }

    /// The same chat, for a front end whose person can run no commands.
    /// Whatever is sent is a question, also when it begins with
    /// [`MARK`](crate::shell::MARK).
    #[must_use]
    pub const fn questions_only(mut self) -> Self {
        self.questions_only = true;
        self
    }

    /// A chat as `view` last showed it, for whoever carries on with it.
    ///
    /// What the person was asked is not open any more: nobody waits for
    /// the answer. What ran is shown as stopping: whoever carries on has to
    /// stop it, and say so with [`Event::TurnEnded`] or [`Event::CommandEnded`].
    /// So does an errand, with [`Event::ErrandOver`]: nobody knows whether
    /// its front end is done.
    #[must_use]
    pub fn resumed(view: View) -> Self {
        let turn = view.turn.map(|turn| {
            Running::Turn(Box::new(LiveTurn {
                row: turn.row,
                turn: turn.turn,
                text: turn.text.to_string(),
                round_at: turn.round_at,
                tools: turn.tools.to_vec(),
                early: HashMap::new(),
                not_started: Vec::new(),
                for_agents: turn.for_agents.to_vec(),
                added: turn.added.to_vec(),
                waits_for_room: HashSet::new(),
                step: Step::Stopping,
                closed_as: view.closing.then_some(Ending::Left),
                since: turn.since,
            }))
        });
        let command = view.command.map(|command| {
            Running::Command(RunningCommand {
                stopping: true,
                ..command
            })
        });
        Self {
            rows: view.rows,
            running: turn.or(command).or(view.errand.map(Running::Errand)),
            queue: view.queue,
            unsaved: view.unsaved,
            going_back: if view.going_back {
                GoingBack::Asked
            } else {
                GoingBack::No
            },
            when_done: if view.still_open.is_some() {
                WhenDone::OnceStarted
            } else {
                WhenDone::StaysOpen
            },
            closing: if view.closing {
                Closing::Asked
            } else {
                Closing::Open
            },
            closes_as: Ending::Left,
            ..Self::default()
        }
    }

    /// The same chat, with these messages waiting. They go with
    /// [`Event::Resumed`], or [`Event::NextSent`] when they are held.
    #[must_use]
    pub fn queueing(mut self, queue: MessageQueue<RowId>) -> Self {
        self.queue = queue;
        self
    }

    /// What the turn that runs is doing, as [`Self::view`] shows it. `None`
    /// when none runs.
    #[must_use]
    pub fn step(&self) -> Option<Step> {
        match &self.running {
            Some(Running::Turn(live)) => Some(live.step()),
            _ => None,
        }
    }

    /// The turn that runs.
    pub(super) fn running_turn(&self) -> Option<&TurnId> {
        match &self.running {
            Some(Running::Turn(live)) => Some(&live.turn),
            _ => None,
        }
    }

    /// Whether a request of `turn` waits for room, for the turn that runs.
    pub(super) fn waits_for_room(&self, turn: &TurnId) -> bool {
        matches!(&self.running, Some(Running::Turn(live)) if live.waits_for_room.contains(turn))
    }

    /// Whether what waits is held until the person sends it.
    #[must_use]
    pub fn holds_what_waits(&self) -> bool {
        self.queue.is_held() && !self.queue.is_empty()
    }

    /// What a front end draws. The rules know nothing of the chat's
    /// [settings](View::settings) or its [guard](View::guard), and leave
    /// them as they are by default.
    #[must_use]
    pub fn view(&self) -> View {
        let (turn, command) = match &self.running {
            Some(Running::Errand(_)) => (None, None),
            Some(Running::Turn(live)) => (Some(live.view()), None),
            Some(Running::Command(command)) => (None, Some(command.clone())),
            None => (None, None),
        };
        View {
            rows: Arc::clone(&self.rows),
            turn,
            command,
            errand: match &self.running {
                Some(Running::Errand(errand)) => Some(errand.clone()),
                _ => None,
            },
            queue: self.queue.clone(),
            asked_calls: Arc::from(self.asked.as_slice()),
            asked_settings: Arc::from(self.proposed.as_slice()),
            asked_files: Arc::clone(&self.asked_files),
            went_without: Arc::clone(&self.went_without),
            last_turn: None,
            stand_in: None,
            unsaved: self.unsaved.clone(),
            others_at_work: Arc::default(),
            room: None,
            settings: ChatSettings::default(),
            guard: Guard::default(),
            going_back: self.going_back != GoingBack::No,
            closing: self.is_closing(),
            still_open: self.told_to_close().then(|| {
                // It has not looked yet, right after it was resumed.
                self.keeps_it_open().unwrap_or(StillOpen::Works)
            }),
        }
    }

    /// Whether the chat closes. Nothing takes that back.
    pub(super) fn is_closing(&self) -> bool {
        self.closing != Closing::Open
    }

    /// Whether it is open, and only until its work is over.
    fn told_to_close(&self) -> bool {
        self.when_done != WhenDone::StaysOpen && !self.is_closing()
    }

    /// What keeps the chat open, for one that closes when it is done. What
    /// the person can do something about comes first.
    fn keeps_it_open(&self) -> Option<StillOpen> {
        let asks =
            !(self.asked.is_empty() && self.proposed.is_empty()) || !self.asked_files.is_empty();
        let works = self.is_busy()
            || !self.settling.is_empty()
            || self.choosing
            || self.tries_again.is_some()
            || self.outside.choices == Kept::Soon;
        let has_nowhere = self.unstored && !self.rows.is_empty();
        let unsaved = !self.unsaved.rows.is_empty() || self.outside.choices == Kept::Refused;
        if asks {
            Some(StillOpen::Asks)
        } else if works {
            Some(StillOpen::Works)
        } else if !self.queue.is_empty() {
            Some(StillOpen::Waits)
        } else if unsaved || has_nowhere {
            Some(StillOpen::NotSaved)
        } else if self.outside.held_open {
            Some(StillOpen::HeldOpen)
        } else {
            None
        }
    }

    /// Takes in what the next event is judged with.
    pub(super) const fn outside_is(&mut self, outside: Outside) {
        self.outside = outside;
    }

    /// What the turn may take in now, which has asked for it between two of
    /// its requests. Nothing for a turn that is not the one at hand, or that
    /// the person has asked to stop.
    ///
    /// The messages wait on until [`Event::WentIn`] says that they are in.
    /// Those that are not when the turn ends go after it.
    pub fn hand_in(&mut self, turn: &TurnId) -> Vec<Waiting<RowId>> {
        if self.choosing {
            return self.hand_in_answers(turn);
        }
        if self.at_work(turn).is_none() {
            return Vec::new();
        }
        self.queue.hand_in()
    }

    /// The same, with nothing but what the person said to a question of the
    /// turn's own. For when the chat is on another model by now, which the
    /// other messages are for.
    pub fn hand_in_answers(&mut self, turn: &TurnId) -> Vec<Waiting<RowId>> {
        if self.at_work(turn).is_none() {
            return Vec::new();
        }
        self.queue.hand_in_answers()
    }

    /// Takes one event and says what has to be done about it, in order.
    ///
    /// An event about a turn, a command or a save that is not the one at
    /// hand changes nothing.
    pub fn apply(&mut self, event: Event) -> Vec<Effect> {
        let mut effects = self.changed_by(event);
        effects.extend(self.goes_back());
        self.closes_when_done();
        effects.extend(self.closed());
        effects
    }

    fn changed_by(&mut self, event: Event) -> Vec<Effect> {
        match event {
            Event::Submitted {
                row,
                said,
                goes,
                at,
            } => {
                self.tasks_stopped = false;
                return self.submitted(row, said, goes, at);
            }
            Event::TasksHaveNews { row, at } => {
                let may_ask =
                    !self.tasks_stopped && !self.queue.is_paused() && !self.has_nobody_to_ask();
                if self.is_at_rest() && may_ask {
                    if self.is_only_saving() {
                        self.has_news = Some(row);
                    } else {
                        return self.ask(row, Question::of_their_tasks(), at);
                    }
                }
            }
            Event::WentIn { turn, rows } => {
                if self.live(&turn).is_some() {
                    let gone = self.queue.went_in(&rows);
                    if let Some(live) = self.live(&turn) {
                        let (at, calls) = (live.text.len(), live.tools.len());
                        live.added.extend(gone.into_iter().map(|waited| {
                            let row = waited.id.clone();
                            Added::new(waited.into(), at).after_calls(calls).named(row)
                        }));
                    }
                }
            }
            Event::SaidWithNo { row, words } => {
                // A turn that was stopped meanwhile took its question along.
                if matches!(&self.running, Some(Running::Turn(_)))
                    && self.step() != Some(Step::Stopping)
                {
                    self.queue
                        .push(Waiting::new(row, words).going(Goes::IntoThisTurn));
                }
            }
            Event::TakenBack { row } => {
                self.queue.take_back(&row);
            }
            Event::ErrandSent {
                row,
                text,
                alone,
                at,
            } => return self.errand_sent(Waiting::new(row, text).as_errand().alone(alone), at),
            Event::ErrandOver { row, at } => {
                let ours = |running: &mut Running| matches!(running, Running::Errand(errand) if errand.row == row);
                if self.running.take_if(ours).is_some() {
                    return self.go_on(at);
                }
            }
            Event::NextSent { at } => {
                if self.may_begin(self.queue.waiting().first()) {
                    if !self.is_busy() {
                        let next = self.queue.send_next();
                        return self.send_waiting(next, at);
                    }
                    if self.is_only_saving() {
                        // It goes by itself once that is over.
                        self.queue.let_go();
                    }
                }
            }
            Event::TasksStopped => {
                self.tasks_stopped = true;
                self.has_news = None;
                if let Some(Running::Turn(live)) = &self.running {
                    let row = live.row.clone();
                    return self.stop(Some(&row));
                }
            }
            Event::Retried { row, at } => {
                self.tasks_stopped = false;
                return self.retried(row, at);
            }
            Event::StopRequested { row } => return self.stop(Some(&row)),
            Event::Paused => self.queue.pause(),
            Event::Held => self.queue.hold(),
            Event::MayAsk { may_ask, at } => {
                let may_go = std::mem::replace(&mut self.asks_nobody, !may_ask) && may_ask;
                if may_go {
                    return self.go_on(at);
                }
            }
            Event::Choosing => self.choosing = true,
            Event::Chosen { holds, at } => {
                self.choosing = false;
                if holds {
                    // It was meant for the model the chat did not move to.
                    self.tries_again = None;
                    self.queue.hold();
                }
                return self.go_on(at);
            }
            Event::Resumed { at } => {
                self.queue.resume();
                return self.go_on(at);
            }
            Event::RoundStarted { turn, starts_over } => {
                if let Some(live) = self.at_work(&turn) {
                    live.round_started(starts_over);
                }
            }
            Event::WaitsForRoom { turn, by } => {
                if let Some(live) = self.at_work(&turn) {
                    live.waits_for_room.insert(by);
                }
            }
            Event::WaitForRoomOver { by } => {
                if let Some(Running::Turn(live)) = &mut self.running {
                    live.waits_for_room.remove(&by);
                }
            }
            Event::Wrote { turn, text } => {
                if let Some(live) = self.at_work(&turn) {
                    live.wrote(&text);
                }
            }
            Event::ToolStarted {
                turn,
                call,
                name,
                arguments,
            } => {
                if let Some(live) = self.live(&turn) {
                    live.started(Tool::new(call, name, arguments, Consent::NotAsked));
                }
            }
            Event::ToolEnded {
                turn,
                call,
                returned,
                refused,
            } => {
                if let Some(tool) = self.live(&turn).and_then(|live| live.calling(&call)) {
                    tool.result = Some(returned);
                    if let Some(why) = refused {
                        *tool = tool.clone().refused(why);
                    }
                }
            }
            Event::Prepared {
                turn,
                memory,
                skills,
                reports,
                without,
            } => {
                if self.live(&turn).is_some() {
                    self.asked_files = Arc::default();
                    self.went_without = Arc::from(without);
                    if let Some(changes) = memory {
                        self.told(What::MemoryChanged(changes));
                    }
                    if let Some(changes) = skills {
                        self.told(What::SkillsChanged(changes));
                    }
                    if let Some(news) = reports.filter(TasksReported::is_news) {
                        self.told(What::Reported(news));
                    }
                }
            }
            Event::Told { note } => self.told(What::Noted(note)),
            Event::FilesAsked { turn, files, at } => {
                if let Some(live) = self.at_work(&turn) {
                    live.since = at;
                    self.asked_files = Arc::from(files);
                }
            }
            Event::CallAsked(asked) => self.call_asked(asked),
            Event::CallLetGo { ticket } => self.asked.retain(|asked| asked.ticket != ticket),
            Event::CallAnswered {
                ticket,
                answer,
                words,
            } => return vec![self.call_answered(ticket, answer, words)],
            Event::SettingAsked(proposal) => {
                self.proposed.retain(|open| open.id != proposal.id);
                if self.step() != Some(Step::Stopping) {
                    self.proposed.push(proposal);
                }
            }
            Event::SettingLetGo { id } => self.proposed.retain(|open| open.id != id),
            Event::SettingAnswered { id, answer, words } => {
                let at = self.proposed.iter().position(|open| open.id == id);
                return vec![at.map_or(Effect::NotOpen, |at| Effect::AnswerSetting {
                    proposal: Box::new(self.proposed.remove(at)),
                    answer,
                    words,
                })];
            }
            Event::CallDecided {
                turn,
                call,
                by,
                words,
            } => {
                if let Some(live) = self.live(&turn) {
                    live.consented(&call, |before| consent(by, before));
                } else if let Some(tool) = self.for_an_agent(&turn, &call) {
                    tool.consent = consent(by, tool.consent);
                    if by == DecidedBy::Declined {
                        tool.refused = Some(Refused::Declined { words });
                    }
                }
            }
            Event::TurnEnded { turn, outcome, at } => return self.turn_ended(&turn, outcome, at),
            Event::TurnSettled { turn } => self.settling.retain(|settling| *settling != turn),
            Event::CommandEnded { row, mut ran, at } => {
                let ours = |running: &mut Running| matches!(running, Running::Command(command) if command.row == row);
                if let Some(Running::Command(command)) = self.running.take_if(ours) {
                    let took = at.as_utc() - command.since.as_utc();
                    ran.took = ran.took.or_else(|| took.to_std().ok());
                    self.push(Row::named(row.clone(), What::Command(ran)));
                    return self.keep(row, at);
                }
            }
            Event::Saved { row, at } => {
                if self.saving.take_if(|saving| *saving == row).is_some() {
                    self.unsaved.rows = self.unsaved.rows.iter().skip(1).cloned().collect();
                    self.unsaved.why = None;
                    let next = self.save_next();
                    return if next.is_empty() {
                        self.go_on(at)
                    } else {
                        next
                    };
                }
            }
            Event::NotSaved { row, why, at } => {
                if self.saving.take_if(|saving| *saving == row).is_some() {
                    self.unsaved.why = Some(Arc::clone(&why));
                    if self.going_back == GoingBack::Asked {
                        self.going_back = GoingBack::No;
                        return vec![Effect::NotBack(NotBack::NotSaved { why })];
                    }
                    return self.go_on(at);
                }
            }
            Event::ClearRequested => return self.cleared(),
            Event::GoBackRequested => return self.asked_to_go_back(),
            Event::WentBack {
                noted,
                goes_on_elsewhere,
                at,
            } => return self.went_back(noted, goes_on_elsewhere, at),
            Event::CloseRequested { turn_ends } => {
                if self.closing == Closing::Open {
                    self.closing = Closing::Asked;
                    self.closes_as = turn_ends;
                    // Whoever does it may be who closes the chat.
                    self.running
                        .take_if(|running| matches!(running, Running::Errand(_)));
                    let mut effects = self.stop(None);
                    if self.going_back == GoingBack::Asked {
                        self.going_back = GoingBack::No;
                        effects.push(Effect::NotBack(NotBack::Closing));
                    }
                    if self.may_save() {
                        // What an earlier save could not keep gets a last
                        // try.
                        effects.extend(self.save_next());
                    }
                    return effects;
                }
            }
            Event::CloseWhenDone => {
                self.when_done = WhenDone::Closes;
                if !self.is_closing() && self.may_save() {
                    return self.save_next();
                }
            }
            Event::StayOpen => self.when_done = WhenDone::StaysOpen,
            Event::Outside(outside) => self.outside = outside,
            Event::CloseOverdue => {
                if self.closing == Closing::Asked {
                    self.closing = Closing::Done;
                    return vec![Effect::Close];
                }
            }
            Event::Started => {
                if self.when_done == WhenDone::OnceStarted {
                    self.when_done = WhenDone::Closes;
                }
                if self.may_save() {
                    return self.save_next();
                }
            }
        }
        Vec::new()
    }

    /// The turn that runs, if it is this one.
    fn live(&mut self, turn: &TurnId) -> Option<&mut LiveTurn> {
        match &mut self.running {
            Some(Running::Turn(live)) if live.turn == *turn => Some(live),
            _ => None,
        }
    }

    /// The same, unless the person asked to stop it. What the model writes
    /// after that is not part of the answer.
    fn at_work(&mut self, turn: &TurnId) -> Option<&mut LiveTurn> {
        self.live(turn).filter(|live| live.step != Step::Stopping)
    }

    /// Whether a turn or a command runs, or a tool of one still lets go.
    pub(super) fn works(&self) -> bool {
        let runs = matches!(self.running, Some(Running::Turn(_) | Running::Command(_)));
        runs || !self.settling.is_empty()
    }

    /// Whether something has to end before the next thing starts.
    fn is_busy(&self) -> bool {
        self.running.is_some() || self.saving.is_some() || self.going_back != GoingBack::No
    }

    /// Whether nothing runs, waits or closes. A row that is being saved is no
    /// such thing: nothing the person sees hangs on it.
    pub(super) fn is_at_rest(&self) -> bool {
        let nothing_waits = self.queue.is_empty() && self.tries_again.is_none();
        let nothing_runs = !self.is_busy() || self.is_only_saving();
        nothing_runs && nothing_waits && self.closing == Closing::Open
    }

    /// Whether the store is all that is in the way. A person sees a chat at
    /// rest then.
    fn is_only_saving(&self) -> bool {
        self.saving.is_some() && self.running.is_none() && self.going_back == GoingBack::No
    }

    /// Whether it is open which model a question would go to.
    const fn has_nobody_to_ask(&self) -> bool {
        self.asks_nobody || self.choosing
    }

    /// The answer of the turn that runs, as it would be if the program ended
    /// now. What the person added to it is left out, because no message of
    /// the turn is saved yet.
    pub(super) fn so_far(&self) -> Option<Answer> {
        let Some(Running::Turn(live)) = &self.running else {
            return None;
        };
        let live = LiveTurn {
            added: Vec::new(),
            ..LiveTurn::clone(live)
        };
        let cut = Outcome {
            ending: Ending::CutOff,
            ..Outcome::default()
        };
        Some(live.ended(cut).1)
    }

    /// Whether the store can be asked to keep something now.
    fn may_save(&self) -> bool {
        self.running.is_none() && self.saving.is_none() && self.going_back != GoingBack::Begun
    }

    fn submitted(
        &mut self,
        row: RowId,
        mut said: Question,
        goes: Goes,
        at: EventTime,
    ) -> Vec<Effect> {
        said.text = Arc::from(said.text.trim());
        let nothing = said.text.is_empty() || self.command_in(&said.text) == Some("");
        let because = if self.closing != Closing::Open {
            Refusal::Closing
        } else if self.going_back != GoingBack::No {
            Refusal::GoingBack
        } else if nothing && said.images.is_empty() {
            Refusal::Empty
        } else if let Some(why) = said.unfit_image() {
            Refusal::Image(why)
        } else {
            // What was sent before goes first, so nothing overtakes a
            // message that waits for its save or for another model.
            if self.is_busy() || self.queue.is_paused() || self.has_nobody_to_ask() {
                let is_command = self.command_in(&said.text).is_some() && said.images.is_empty();
                let goes = if is_command { Goes::AfterTheTurn } else { goes };
                let waiting = Waiting::new(row, said.text)
                    .with_images(said.images)
                    .with_skill(said.skill)
                    .going(goes);
                self.queue.push(waiting);
                return Vec::new();
            }
            return self.send(row, said, at);
        };
        vec![Effect::Refused { row, because }]
    }

    /// Takes what a front end wants to do when its turn comes.
    fn errand_sent(&mut self, errand: Waiting<RowId>, at: EventTime) -> Vec<Effect> {
        let row = errand.id.clone();
        let stands = |waiting: &Waiting<RowId>| waiting.errand && waiting.id == row;
        let because = if self.closing != Closing::Open {
            Refusal::Closing
        } else if self.going_back != GoingBack::No {
            Refusal::GoingBack
        } else if self.queue.waiting().iter().any(stands) {
            return Vec::new();
        } else {
            let behind = self.has_nobody_to_ask() && !self.queue.is_empty();
            if self.is_busy() || self.queue.is_paused() || behind {
                self.queue.push(errand);
                return Vec::new();
            }
            return self.begin_errand(errand, at);
        };
        vec![Effect::Refused { row, because }]
    }

    fn begin_errand(&mut self, errand: Waiting<RowId>, at: EventTime) -> Vec<Effect> {
        let (row, text) = (errand.id, errand.text);
        self.running = Some(Running::Errand(RunningErrand {
            row: row.clone(),
            text: Arc::clone(&text),
            since: at,
            alone: errand.alone,
            stopping: false,
        }));
        vec![Effect::BeginErrand { row, text }]
    }

    /// Whether there is a model for this message, or it needs none.
    fn may_begin(&self, next: Option<&Waiting<RowId>>) -> bool {
        !self.has_nobody_to_ask() || next.is_some_and(|next| next.errand)
    }

    /// Whether nothing runs but an errand, which may do more than the person
    /// can at any time. One that is alone is no such errand.
    pub(super) const fn is_on_an_errand(&self) -> bool {
        matches!(&self.running, Some(Running::Errand(errand)) if !errand.alone)
            && self.saving.is_none()
    }

    /// The command in what the person wrote, when it is one.
    fn command_in<'a>(&self, entered: &'a str) -> Option<&'a str> {
        command_in(entered).filter(|_| !self.questions_only)
    }

    /// Sends what the person wrote.
    ///
    /// This is the one place a command is looked for. Nothing that is read
    /// back from a saved chat gets here.
    fn send(&mut self, row: RowId, said: Question, at: EventTime) -> Vec<Effect> {
        match self.command_in(&said.text) {
            Some(command) if said.images.is_empty() => {
                let command: Arc<str> = Arc::from(command);
                self.running = Some(Running::Command(RunningCommand {
                    row: row.clone(),
                    command: Arc::clone(&command),
                    stopping: false,
                    since: at,
                }));
                vec![Effect::RunCommand { row, command }]
            }
            _ => self.ask(row, said, at),
        }
    }

    /// Puts a question to the model, whatever it begins with.
    fn ask(&mut self, row: RowId, said: Question, at: EventTime) -> Vec<Effect> {
        self.push(Row::named(row, What::Question(said.clone())));
        self.begin(said, false, at)
    }

    fn begin(&mut self, said: Question, again: bool, at: EventTime) -> Vec<Effect> {
        let turn = TurnId::new();
        self.running = Some(Running::Turn(Box::new(LiveTurn {
            row: RowId::new(),
            turn: turn.clone(),
            text: String::new(),
            round_at: 0,
            tools: Vec::new(),
            early: HashMap::new(),
            not_started: Vec::new(),
            for_agents: Vec::new(),
            added: Vec::new(),
            waits_for_room: HashSet::new(),
            closed_as: None,
            step: Step::Sending,
            since: at,
        })));
        vec![Effect::Ask { turn, said, again }]
    }

    /// Another try at the last question.
    ///
    /// One that was answered is asked once more. One that was not stays
    /// where it is, and so does what the earlier try left: a file it wrote
    /// is written, whatever this one does. Only a row that says no answer is
    /// on record makes way.
    fn retried(&mut self, row: RowId, at: EventTime) -> Vec<Effect> {
        let busy = self.is_busy() && !self.is_on_an_errand() && !self.is_only_saving();
        if busy || self.queue.is_paused() || self.closing != Closing::Open {
            return Vec::new();
        }
        if self.choosing || self.saving.is_some() {
            // What was sent before it goes first, and is then the last
            // question.
            if self.queue.next().is_none() {
                self.tries_again = Some(row);
            }
            return Vec::new();
        }
        if self.asks_nobody {
            return Vec::new();
        }
        let asked = self.rows.iter().rev().find_map(|row| match &row.what {
            What::Question(asked) => Some(asked.clone()),
            _ => None,
        });
        let (Some(asked), Some(retry)) = (asked, Retry::of(&self.rows)) else {
            return Vec::new();
        };
        if retry == Retry::AskAgain {
            return self.ask(row, asked, at);
        }
        if let Some((last, before)) = self.rows.split_last() {
            if matches!(&last.what, What::Answer(answer) if **answer == Answer::default()) {
                self.rows = Arc::from(before);
            }
        }
        self.begin(asked, true, at)
    }

    /// Stops what runs, if it is this one. `None` is whatever runs.
    fn stop(&mut self, named: Option<&RowId>) -> Vec<Effect> {
        let meant = |row: &RowId| named.is_none_or(|named| named == row);
        match &mut self.running {
            Some(Running::Turn(live)) if meant(&live.row) && live.step != Step::Stopping => {
                live.step = Step::Stopping;
                let closes = self.closing != Closing::Open;
                live.closed_as = closes.then_some(self.closes_as);
                // Nobody waits for an answer now.
                self.asked.clear();
                self.proposed.clear();
                self.asked_files = Arc::default();
                vec![Effect::CancelTurn {
                    turn: live.turn.clone(),
                    by_the_person: named.is_some(),
                }]
            }
            Some(Running::Command(command)) if meant(&command.row) && !command.stopping => {
                command.stopping = true;
                vec![Effect::StopCommand {
                    row: command.row.clone(),
                }]
            }
            Some(Running::Errand(errand))
                if meant(&errand.row) && errand.alone && !errand.stopping =>
            {
                errand.stopping = true;
                let row = errand.row.clone();
                vec![Effect::StopErrand { row }]
            }
            _ => Vec::new(),
        }
    }

    fn call_asked(&mut self, asked: AskedCall) {
        self.asked.retain(|open| open.ticket != asked.ticket);
        if self.step() == Some(Step::Stopping) {
            return;
        }
        // What it stays, should the turn end first.
        if let Some(live) = self.live(&asked.turn) {
            live.asked_about(&asked);
        } else if self.for_an_agent(&asked.turn, &asked.call).is_none() {
            self.asked_for_an_agent(&asked);
        }
        self.asked.push(asked);
    }

    /// Notes a question for an agent with the turn it works for, if that one
    /// still runs. One that is over is saved, and stays as it is.
    fn asked_for_an_agent(&mut self, asked: &AskedCall) {
        let (Some(agent), Some(begun_by)) = (&asked.agent, &asked.begun_by) else {
            return;
        };
        let Some(live) = self.live(begun_by) else {
            return;
        };
        let (name, arguments) = (asked.tool.as_str(), (*asked.arguments).clone());
        // What it stays until the person has answered.
        let mut tool = Tool::new(&*asked.call, name, arguments, Consent::Unanswered);
        tool.at = live.text.len();
        let call = AgentCall::new(agent, asked.turn.clone(), tool);
        live.for_agents.push(call);
    }

    /// The call of an agent's turn that works for the one that runs, if the
    /// person was asked about it.
    fn for_an_agent(&mut self, turn: &TurnId, call: &str) -> Option<&mut Tool> {
        let Some(Running::Turn(live)) = &mut self.running else {
            return None;
        };
        live.for_agents
            .iter_mut()
            .find(|asked| asked.turn == *turn && asked.tool.call == call)
            .map(|asked| &mut asked.tool)
    }

    fn call_answered(&mut self, ticket: u64, answer: Answers, words: Option<String>) -> Effect {
        let Some(at) = self.asked.iter().position(|open| open.ticket == ticket) else {
            return Effect::NotOpen;
        };
        let asked = self.asked.remove(at);
        let said = match answer {
            Answers::Yes => Consent::Allowed,
            Answers::Always => Consent::AlwaysAllowed,
            Answers::No => Consent::Declined,
        };
        if let Some(live) = self.live(&asked.turn) {
            live.consented(&asked.call, |_| said);
        } else if let Some(tool) = self.for_an_agent(&asked.turn, &asked.call) {
            tool.consent = said;
        }
        Effect::AnswerCall {
            ticket,
            answer,
            words,
        }
    }

    fn turn_ended(&mut self, turn: &TurnId, outcome: Outcome, at: EventTime) -> Vec<Effect> {
        let ours =
            |running: &mut Running| matches!(running, Running::Turn(live) if live.turn == *turn);
        let Some(Running::Turn(live)) = self.running.take_if(ours) else {
            return Vec::new();
        };
        self.settling.push(turn.clone());
        if outcome.ending == Ending::Stopped {
            self.queue.stopped();
        }
        self.queue.answered(outcome.ending == Ending::Failed);
        let (row, answer) = live.ended(outcome);
        self.push(Row::named(row.clone(), What::Answer(Arc::new(answer))));
        self.keep(row, at)
    }

    /// Has what this row is about saved, after everything older that is
    /// not. With no store, what waits goes at once.
    fn keep(&mut self, row: RowId, at: EventTime) -> Vec<Effect> {
        if self.unstored {
            return self.go_on(at);
        }
        self.unsaved.rows = self.unsaved.rows.iter().cloned().chain([row]).collect();
        self.save_next()
    }

    fn save_next(&mut self) -> Vec<Effect> {
        self.saving = self.unsaved.rows.first().cloned();
        self.saving
            .clone()
            .map(|row| Effect::Save { row })
            .into_iter()
            .collect()
    }

    /// Makes the other try that waits, or sends the next message that does,
    /// if nothing runs and it may go.
    fn go_on(&mut self, at: EventTime) -> Vec<Effect> {
        if !self.queue.is_paused() && !self.choosing {
            // With no model to ask it comes to nothing.
            if let Some(row) = self.tries_again.take() {
                let again = self.retried(row, at);
                if !again.is_empty() {
                    return again;
                }
            }
        }
        if self.is_busy() || !self.may_begin(self.queue.next()) || self.closing != Closing::Open {
            return Vec::new();
        }
        let next = self.queue.pop();
        // With a message of the person's the news comes anyway.
        let has_news = self.has_news.take();
        if let Some(row) = has_news.filter(|_| next.is_none() && !self.queue.is_paused()) {
            return self.ask(row, Question::of_their_tasks(), at);
        }
        self.send_waiting(next, at)
    }

    fn send_waiting(&mut self, next: Option<Waiting<RowId>>, at: EventTime) -> Vec<Effect> {
        next.map_or_else(Vec::new, |next| {
            if next.errand {
                return self.begin_errand(next, at);
            }
            self.send(next.id.clone(), next.into(), at)
        })
    }

    fn cleared(&mut self) -> Vec<Effect> {
        let at_rest = !self.is_busy() && self.queue.is_empty();
        if !(at_rest || self.is_on_an_errand()) || self.closing != Closing::Open {
            return vec![Effect::NotCleared];
        }
        // What is not saved yet still is to be: the store keeps what was said
        // before.
        self.rows = Arc::default();
        self.tries_again = None;
        self.has_news = None;
        vec![Effect::Clear]
    }

    /// What was just answered may still be on its way to the store, and a
    /// tool of it may still let go. Both end by themselves, so going back
    /// waits for them. It waits for nothing the person would have to end.
    fn asked_to_go_back(&mut self) -> Vec<Effect> {
        let not = if self.closing != Closing::Open {
            NotBack::Closing
        } else if self.going_back != GoingBack::No {
            NotBack::GoingBack
        } else if self.running.is_some() || self.tries_again.is_some() {
            NotBack::Busy
        } else if !self.queue.is_empty() {
            NotBack::Waiting
        } else {
            self.going_back = GoingBack::Asked;
            return if self.may_save() {
                self.save_next()
            } else {
                Vec::new()
            };
        };
        vec![Effect::NotBack(not)]
    }

    /// Says once that the chat can go back now.
    fn goes_back(&mut self) -> Option<Effect> {
        let at_rest = self.running.is_none()
            && self.saving.is_none()
            && self.unsaved.rows.is_empty()
            && self.settling.is_empty();
        if self.going_back != GoingBack::Asked || !at_rest {
            return None;
        }
        self.going_back = GoingBack::Begun;
        Some(Effect::GoBack)
    }

    fn went_back(
        &mut self,
        noted: Option<(RowId, Arc<str>)>,
        goes_on_elsewhere: bool,
        at: EventTime,
    ) -> Vec<Effect> {
        if self.going_back != GoingBack::Begun {
            return Vec::new();
        }
        self.going_back = GoingBack::No;
        if goes_on_elsewhere && self.closing == Closing::Open {
            self.closing = Closing::Asked;
            self.closes_as = Ending::Left;
        }
        match noted {
            Some((row, note)) => {
                self.push(Row::named(row.clone(), What::Noted(note)));
                self.keep(row, at)
            }
            None => self.go_on(at),
        }
    }

    /// Closes a chat that was told to close when it is done, if it is.
    fn closes_when_done(&mut self) {
        let is_done = self.when_done == WhenDone::Closes && self.keeps_it_open().is_none();
        if is_done && !self.is_closing() {
            self.closing = Closing::Asked;
            self.closes_as = Ending::Left;
        }
    }

    /// Says once that a chat which is closing is at rest.
    fn closed(&mut self) -> Option<Effect> {
        let at_rest = !self.is_busy() && self.settling.is_empty();
        if self.closing != Closing::Asked || !at_rest {
            return None;
        }
        self.closing = Closing::Done;
        Some(Effect::Close)
    }

    /// Puts what the model hears with the last question before it.
    fn told(&mut self, what: What) {
        let mut rows = self.rows.to_vec();
        let question = |row: &Row| matches!(row.what, What::Question(_));
        let at = rows.iter().rposition(question).unwrap_or(rows.len());
        rows.insert(at, Row::new(what));
        self.rows = Arc::from(rows);
    }

    fn push(&mut self, row: Row) {
        self.rows = self.rows.iter().cloned().chain([row]).collect();
    }
}

/// Who let a call run, as an answer keeps it. `before` is what it says so
/// far.
const fn consent(by: DecidedBy, before: Consent) -> Consent {
    match (by, before) {
        // The desk calls an "always" a yes to the call it was said to.
        (DecidedBy::Person, Consent::AlwaysAllowed) | (DecidedBy::PersonAlways, _) => {
            Consent::AlwaysAllowed
        }
        (DecidedBy::Person, _) => Consent::Allowed,
        (DecidedBy::Declined, _) => Consent::Declined,
        (DecidedBy::Unanswered, _) => Consent::Unanswered,
        _ => Consent::NotAsked,
    }
}

#[cfg(test)]
mod tests;
