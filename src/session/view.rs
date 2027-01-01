//! An open chat at one moment, for a front end to draw.
//!
//! A [`View`] is a whole snapshot, not a change to the one before. It is
//! data: it has no sentence for a screen, and nothing in it assumes one
//! window or one chat at a time. A front end that attaches late, or a second
//! one, draws the newest and has missed nothing.
//!
//! There is one exception: what a command of the person's own prints while
//! it runs goes only to the front end that started it. The others see that
//! it runs, and what it printed once it is over, in the row it leaves.

use super::asked::AskedCall;
use super::choices::ChatSettings;
use super::note::{AgentCall, AnsweredBy, Consent, Tool};
use super::row::{Added, Row, RowId, What};
use crate::agents::AgentFile;
use crate::agreements::FileShown;
use crate::approval::desk::Guard;
use crate::clock::EventTime;
use crate::config::tool::ProposeSetting;
use crate::error::ActonAIError;
use crate::input::{MessageQueue, Waiting};
use crate::llm::StoodIn;
use crate::providers::{ProviderInfo, ProviderLocation};
use crate::record::{HistoryRoom, Recorded};
use crate::session::note::Ending;
use crate::stream::CollectedResponse;
use crate::tools::present_plan::is_plan_note;
use crate::types::{ConversationId, TurnId};
use std::sync::Arc;

/// Everything there is to know about an open chat. Cheap to clone.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct View {
    /// What is over, oldest first.
    pub rows: Arc<[Row]>,
    /// The turn that runs. Never at the same time as a command.
    pub turn: Option<RunningTurn>,
    /// The person's own command that runs.
    pub command: Option<RunningCommand>,
    /// What a front end does itself just now, in its place in the queue.
    /// Never at the same time as a turn or a command.
    pub errand: Option<RunningErrand>,
    /// What the person sent meanwhile. Each keeps its name when it goes and
    /// becomes a row. One that goes into the running turn becomes part of
    /// its answer: see [`RunningTurn::added`].
    pub queue: MessageQueue<RowId>,
    /// The tool calls that wait for the person's yes, oldest first.
    pub asked_calls: Arc<[AskedCall]>,
    /// The changes to a setting that the model proposes and the person has
    /// not answered. [`ProposeSetting::parts`] splits one into what they
    /// have to read.
    pub asked_settings: Arc<[ProposeSetting]>,
    /// The instruction files the question waits for, while somebody
    /// [attends](super::sessions::Session::attend): the person has not
    /// answered about them. Their answer goes to the chat's
    /// [`InstructionFiles`](crate::instructions::InstructionFiles), and the
    /// question then goes by itself.
    pub asked_files: Arc<[FileShown]>,
    /// What the chat's tool calls are held to beside the approval mode.
    /// [`GuardChat`](super::asked::GuardChat) changes it, and the person's yes
    /// to a plan ends [`Guard::PlanFirst`].
    ///
    /// Under that one, a call of
    /// [`present_plan`](crate::tools::present_plan) among
    /// [`asked_calls`](Self::asked_calls) is the plan. A model can also
    /// write it as its answer: then the guard is still there when the turn is
    /// over. Offer to go ahead, which is [`Guard::Nothing`] and a message
    /// that says so.
    pub guard: Guard,
    /// What the chat is sent with.
    pub settings: ChatSettings,
    /// What the last question went without, although the chat was opened with
    /// somebody to give it. Empty when all was well.
    ///
    /// It stays as it is until the next question has been prepared, so for a
    /// moment after that one was sent it still tells of the one before.
    pub went_without: Arc<[Without]>,
    /// All that is known of the last turn that ended since the chat was
    /// opened. It is there from the moment its answer is a row.
    pub last_turn: Option<Arc<EndedTurn>>,
    /// Who answers now in the place of the chat's own provider, which could
    /// not when it was last asked. `None` once that one has answered, and
    /// when another one was chosen.
    pub stand_in: Option<Arc<AnsweredBy>>,
    /// How full the chat was when the model was last asked, in tokens as the
    /// engine estimates them. `None` before that: when the chat was just
    /// opened, [cleared](super::chat::Clear) or taken back, when another
    /// model is to answer from here on, and for a model whose window is not
    /// known.
    pub room: Option<HistoryRoom>,
    /// The other open chats of the same [`Sessions`] in which a turn or a
    /// command runs, the one that began first in front. They share the
    /// runtime's workspace, so they may be changing the same files.
    ///
    /// Say so where the person answers a call.
    /// [`FindSession::of`](super::sessions::FindSession::of) gives a chat's
    /// name.
    ///
    /// [`Sessions`]: super::sessions::Sessions
    pub others_at_work: Arc<[ConversationId]>,
    /// What is not in the store yet.
    pub unsaved: Unsaved,
    /// Whether the chat is [going back](super::back::GoBack) to an earlier
    /// message. Nothing new is taken then, and nothing waits meanwhile.
    pub going_back: bool,
    /// Whether the chat is closing. Nothing new is taken then.
    pub closing: bool,
    /// Why the chat is still open, although it was told to [close when it is
    /// done](super::when_done). `None` when it was not told, and once it
    /// closes.
    pub still_open: Option<StillOpen>,
}

/// What keeps a chat open that was told to [close when it is
/// done](super::when_done). When there are several, it is the first of
/// these.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StillOpen {
    /// It asks the person something: [`View::asked_calls`],
    /// [`View::asked_settings`] or [`View::asked_files`].
    Asks,
    /// Something runs, or the store is being asked to keep something. It
    /// ends by itself.
    Works,
    /// Messages wait in the [queue](View::queue) that do not go by
    /// themselves, as after an answer that failed.
    Waits,
    /// The store did not take everything, or the chat has no store to be
    /// kept in. Closing it would lose that.
    NotSaved,
    /// Somebody [holds it open](super::sessions::Session::hold_open).
    HeldOpen,
}

impl View {
    /// How the last question can be put to the model again. `None` while
    /// something runs, while the chat goes back or closes, while a
    /// [choice](ChatSettings::choosing) waits or [another
    /// model](super::chat::Pause) is about to take over, and when nothing was
    /// asked. An [errand](super::errand) does not count as something that
    /// runs, unless it is [`alone`](RunningErrand::alone).
    #[must_use]
    pub fn retry(&self) -> Option<Retry> {
        let alone = self.errand.as_ref().is_some_and(|errand| errand.alone);
        let busy = self.turn.is_some() || self.command.is_some() || self.queue.is_paused();
        if busy || alone || self.settings.choosing || self.going_back || self.closing {
            return None;
        }
        Retry::of(&self.rows)
    }

    /// Where the next message would take the whole chat if it ran as `agent`,
    /// or as no agent any more, when that is somewhere else than now.
    /// `providers` are those of the runtime. Ask the person before you
    /// [choose](super::choices::ChooseForConversation) it then: they may know
    /// the agent and not where it answers.
    ///
    /// `None` while there is nothing to send, and for an agent no chat can
    /// run as here, which the choice is refused for.
    #[must_use]
    pub fn sent_elsewhere_as(
        &self,
        agent: Option<&AgentFile>,
        providers: &[ProviderInfo],
    ) -> Option<ProviderLocation> {
        let has_something = !self.rows.is_empty();
        has_something
            .then(|| self.settings.sent_elsewhere_as(agent, providers))
            .flatten()
    }

    /// Whether the last answer is where the plan is: it was asked for under
    /// [`Guard::PlanFirst`], and the model wrote what it had to say instead
    /// of calling [`present_plan`](crate::tools::present_plan). It can also
    /// be a plain answer, or a question of the model's: nobody guesses which,
    /// so say what is true of each, that nothing changes until the person
    /// agrees. `false` while something runs, and before there is an answer.
    #[must_use]
    pub fn plan_in_answer(&self) -> bool {
        if self.guard != Guard::PlanFirst || self.turn.is_some() || self.command.is_some() {
            return false;
        }
        let mut rows = self.rows.iter().rev();
        let Some(Row { id, what }) = rows.next() else {
            return false;
        };
        if !matches!(what, What::Answer(answer) if answer.ending == Ending::Complete) {
            return false;
        }
        // The person can ask for a plan while the model works, and the model
        // hears of it from the first call that is refused.
        let last = self.last_turn.as_ref().filter(|last| last.row == *id);
        last.is_some_and(|last| last.guard == Guard::PlanFirst)
            || rows
                .map(|row| &row.what)
                .skip_while(|what| !matches!(what, What::Question(_)))
                .skip(1)
                .take_while(|what| {
                    matches!(
                        what,
                        What::Noted(_)
                            | What::MemoryChanged(_)
                            | What::SkillsChanged(_)
                            | What::Reported(_)
                    )
                })
                .any(|what| matches!(what, What::Noted(note) if is_plan_note(note)))
    }

    /// What closing the chat now would cut short or leave undone, so that
    /// the person can be told before they leave it. `None` when it is
    /// nothing.
    ///
    /// An [errand](super::errand) that runs is the front end's own affair
    /// and is not told of. What the store does not hold
    /// is in [`unsaved`](Self::unsaved), before the chat closes and after.
    #[must_use]
    pub fn leaving(&self) -> Option<Leaving> {
        let turn = self.turn.as_ref();
        let calls = turn.map_or_else(Vec::new, |turn| {
            let runs = |tool: &&Arc<Tool>| {
                tool.result.is_none()
                    && !matches!(tool.consent, Consent::Unanswered | Consent::Declined)
            };
            turn.tools.iter().filter(runs).cloned().collect()
        });
        let leaving = Leaving {
            turn: turn.map(|turn| turn.row.clone()),
            calls: calls.into(),
            command: self.command.as_ref().map(|ran| Arc::clone(&ran.command)),
            questions: self.asked_calls.len() + self.asked_settings.len() + self.asked_files.len(),
            waiting: Arc::from(self.queue.waiting()),
        };
        (leaving != Leaving::default()).then_some(leaving)
    }
}

/// What [closing](super::chat::Close) a chat at this moment would cut short
/// or leave undone. See [`View::leaving`].
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Leaving {
    /// The answer of the turn that would be stopped. What it has done so far
    /// is saved.
    pub turn: Option<RowId>,
    /// The tool calls of that turn that run just now. Each may have done a
    /// part of its work, which stays done.
    pub calls: Arc<[Arc<Tool>]>,
    /// The person's own command that would be stopped. It may have done a
    /// part of its work too.
    pub command: Option<Arc<str>>,
    /// How many questions the person has open: tool calls, changes to a
    /// setting and instruction files. They get no answer.
    pub questions: usize,
    /// What the person entered and would not be sent, or, for an
    /// [errand](Waiting::errand), not be done. The store does not keep it.
    pub waiting: Arc<[Waiting<RowId>]>,
}

/// Something a question went to the model without, each with why it was not
/// there in time.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Without {
    /// The files the turn changes are not kept, so nobody can go back on
    /// them.
    KeptFiles(Arc<str>),
    /// The instruction files could not be looked at. The model was given
    /// none.
    Instructions(Arc<str>),
    /// The turn is not recorded.
    Record(Arc<str>),
    /// Nobody could say whether the project's memory had changed. The next
    /// question asks again.
    MemoryNews(Arc<str>),
    /// Nobody could say whether the skills had changed. The turn has them as
    /// they were known, and the next question asks again.
    Skills(Arc<str>),
    /// Nobody could say what became of the project's tasks. The coordinator
    /// is told with the next question.
    Reports(Arc<str>),
}

/// All that is known of a turn that ended, more than is saved with it.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct EndedTurn {
    /// The row that is its answer.
    pub row: RowId,
    /// The turn.
    pub turn: TurnId,
    /// What the engine gave back: the answer with its counts, why the model
    /// stopped and [which images it was not
    /// shown](CollectedResponse::images_left_out), or the error. One that
    /// was stopped has the error of a
    /// [cancelled turn](ActonAIError::is_turn_cancelled).
    pub result: Result<CollectedResponse, ActonAIError>,
    /// What its [record](crate::record) says, or why it has no end. `None`
    /// when it is not recorded, of which [`View::went_without`] says why,
    /// and when a tool of the turn had not let go in time: the record is
    /// ended when it has.
    pub record: Option<Result<Recorded, Arc<str>>>,
    /// Whether the model ended the chat with the
    /// [exit tool](crate::conversation::ConversationBuilder::with_exit_tool).
    /// Whether that closes anything is for the front end to say.
    pub said_goodbye: bool,
    /// What the person has to hear of providers that did not serve the turn
    /// and who answered instead: `'first' refused the API key, 'second'
    /// answers instead`. Each is here once while it lasts, and again when
    /// its reason or who answers is another one, or when the provider had
    /// answered in between.
    pub news_of_stand_ins: Vec<StoodIn>,
    /// How the chat's calls were held back when it ended.
    pub guard: Guard,
}

/// The turn that runs.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct RunningTurn {
    /// The row its answer will be.
    pub row: RowId,
    /// The turn.
    pub turn: TurnId,
    /// What the model has written so far. It grows, but for one case: when a
    /// request broke off and another one is sent in its place, to the same
    /// provider or to the next, what the first one wrote is no part of the
    /// answer and is taken out. That is what comes after
    /// [`round_at`](Self::round_at).
    pub text: Arc<str>,
    /// Where in [`text`](Self::text), in bytes, the words of the last
    /// request begin. What stands before it stays. A front end that can't
    /// take back what it has shown says that the answer starts over when the
    /// text after this place is no longer what it showed.
    pub round_at: usize,
    /// The tools called so far, in order. One without a result still runs.
    pub tools: Arc<[Arc<Tool>]>,
    /// The calls the person was asked about for agents that work for it, in
    /// order. One they have not answered is open in
    /// [`View::asked_calls`] too, and is
    /// [`Unanswered`](super::note::Consent::Unanswered) here.
    pub for_agents: Arc<[AgentCall]>,
    /// What the person added while it ran, and the model has read.
    pub added: Arc<[Added]>,
    /// How many agents that work for it can't go on for now: a request of
    /// theirs waits as one of the turn's own does with
    /// [`Step::WaitingForRoom`]. The calls they answer still run.
    pub agents_waiting_for_room: usize,
    /// What the turn is doing.
    pub step: Step,
    /// When the question was sent, on the runtime's clock.
    pub since: EventTime,
}

/// What a turn is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Step {
    /// The question is on its way.
    Sending,
    /// The model has the question, or what its tools returned, and has not
    /// written since.
    Thinking,
    /// The model writes.
    Answering,
    /// The next request waits until others on their way have ended, of this
    /// chat or of others. Together they could cross a spending cap, which is
    /// not reached. It goes by itself. See
    /// [`ConversationBuilder::wait_for_room`](crate::conversation::ConversationBuilder::wait_for_room).
    WaitingForRoom,
    /// At least one tool runs.
    Working,
    /// The person asked to stop it, and it has not ended yet. A tool
    /// without a result is what it waits for, for a while.
    Stopping,
}

/// Something a front end does itself. See [`super::errand`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct RunningErrand {
    /// Its name.
    pub row: RowId,
    /// What the person wrote.
    pub text: Arc<str>,
    /// When it began, on the runtime's clock.
    pub since: EventTime,
    /// Whether nothing of the chat goes on beside it, and the person can stop
    /// it. See [`Errand::alone`](super::errand::Errand::alone).
    pub alone: bool,
    /// The person asked to stop it, and it has not ended yet.
    pub stopping: bool,
}

/// The person's own command that runs.
///
/// Its output goes straight to the front end that started it, which sets
/// the pace. The row it leaves holds what the model was given of it.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct RunningCommand {
    /// The row it will be.
    pub row: RowId,
    /// The command, without the mark it was sent with.
    pub command: Arc<str>,
    /// Whether the person asked to stop it.
    pub stopping: bool,
    /// When it was started, on the runtime's clock.
    pub since: EventTime,
}

/// What is not in the store.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Unsaved {
    /// The answers and commands that are not, oldest first. One that is
    /// being saved is among them until the store has said that it is there.
    pub rows: Arc<[RowId]>,
    /// Why the last try to save failed. The next one is made when there is
    /// more to save. `None` while there is nothing wrong.
    pub why: Option<Arc<str>>,
}

/// How the last question of a chat can be put to the model again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Retry {
    /// It got no answer: its turn was stopped or failed, or none is on
    /// record. It is tried again where it stands, and the model takes up
    /// from the tool work that is there.
    TryAgain,
    /// It was answered, or something was said to the model after it. It is
    /// asked once more, as a question of its own.
    AskAgain,
}

impl Retry {
    /// What another try at the last question among `rows` would be. `None`
    /// when nothing was asked.
    #[must_use]
    pub fn of(rows: &[Row]) -> Option<Self> {
        rows.iter()
            .any(|row| matches!(row.what, What::Question(_)))
            .then(|| match rows.last().map(|row| &row.what) {
                Some(What::Answer(answer)) if answer.ending != Ending::Complete => Self::TryAgain,
                _ => Self::AskAgain,
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::conversation::{ConversationSettings, OpensOn};
    use crate::llm::{ProviderConfig, SamplingParams};
    use crate::session::note::Returned;
    use crate::session::row::Question;
    use serde_json::Value;

    #[test]
    fn leaving_a_chat_at_rest_costs_nothing() {
        assert_eq!(View::default().leaving(), None);
    }

    #[test]
    fn an_agent_sends_a_chat_elsewhere_only_where_there_is_one_to_send() {
        let here = ProviderInfo::of("here", &ProviderConfig::ollama("gemma"));
        let far = ProviderInfo::of("far", &ProviderConfig::openai("k").with_model("gpt"));
        let place = far.location.clone();
        let providers = [here, far];
        let as_on = |provider: Option<&str>| AgentFile {
            provider: provider.map(str::to_string),
            ..AgentFile::new("reviewer", "Looks")
        };
        let on = |name: &str| {
            ConversationSettings::default()
                .asked_for(Some(name.to_string()), SamplingParams::default())
        };
        let chat = |name: &str, rows: Arc<[Row]>| {
            let mut view = View {
                rows,
                ..View::default()
            };
            view.settings.own = Arc::new(on(name));
            view.settings.provider = OpensOn::Chosen(name.to_string());
            view
        };
        let said: Arc<[Row]> = Arc::from([Row::new(What::Question(Question::new("Hello")))]);

        let full = chat("here", said.clone());
        assert_eq!(
            full.sent_elsewhere_as(Some(&as_on(Some("far"))), &providers),
            Some(place.clone())
        );
        assert_eq!(
            full.sent_elsewhere_as(Some(&as_on(Some("here"))), &providers),
            None
        );
        // It stays where the chat is.
        assert_eq!(full.sent_elsewhere_as(Some(&as_on(None)), &providers), None);
        assert_eq!(
            full.sent_elsewhere_as(Some(&as_on(Some("gone"))), &providers),
            None
        );
        let back = chat("far", said);
        assert_eq!(
            back.sent_elsewhere_as(Some(&as_on(Some("here"))), &providers),
            None
        );
        assert_eq!(back.sent_elsewhere_as(None, &providers), None);

        // The agent kept the chat here, and the person's own provider is
        // somewhere else.
        let [here, mut far] = providers;
        far.is_default = true;
        let providers = [here, far];
        let mut kept_here = chat("here", back.rows.clone());
        let own = ConversationSettings::default();
        let own = own.running_as(as_on(Some("here")), &providers);
        kept_here.settings.own = Arc::new(own.expect("it can"));
        assert_eq!(kept_here.sent_elsewhere_as(None, &providers), Some(place));

        let empty = chat("here", Arc::default());
        assert_eq!(
            empty.sent_elsewhere_as(Some(&as_on(Some("far"))), &providers),
            None
        );
    }

    #[test]
    fn what_leaving_cuts_short_is_told_apart_from_what_is_left_undone() {
        let tool = |call: &str, consent, result| {
            let mut tool = Tool::new(call, "bash", Value::Null, consent);
            tool.result = result;
            Arc::new(tool)
        };
        let returned = Returned::new(true, "done");
        let row = RowId::new();
        let mut view = View {
            turn: Some(RunningTurn {
                row: row.clone(),
                turn: TurnId::new(),
                text: Arc::default(),
                tools: Arc::from([
                    tool("over", Consent::Allowed, Some(returned)),
                    tool("runs", Consent::Allowed, None),
                    tool("asks", Consent::Unanswered, None),
                ]),
                for_agents: Arc::default(),
                added: Arc::default(),
                agents_waiting_for_room: 0,
                round_at: 0,
                step: Step::Working,
                since: EventTime::wall_clock(),
            }),
            ..View::default()
        };
        view.queue.push(Waiting::new(RowId::new(), "and then?"));

        let leaving = view.leaving().expect("a turn runs");
        assert_eq!(leaving.turn, Some(row));
        // Only this one may have done a part of its work.
        let runs: Vec<&str> = leaving.calls.iter().map(|tool| &*tool.call).collect();
        assert_eq!(runs, ["runs"]);
        assert_eq!(leaving.waiting.len(), 1);
        assert_eq!((leaving.command, leaving.questions), (None, 0));
    }
}
