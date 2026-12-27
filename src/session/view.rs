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
use super::note::Tool;
use super::row::{Added, Row, RowId, What};
use crate::agreements::FileShown;
use crate::clock::EventTime;
use crate::config::tool::ProposeSetting;
use crate::error::ActonAIError;
use crate::input::MessageQueue;
use crate::record::Recorded;
use crate::session::note::Ending;
use crate::stream::CollectedResponse;
use crate::types::TurnId;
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
    /// What is not in the store yet.
    pub unsaved: Unsaved,
    /// Whether the chat is [going back](super::back::GoBack) to an earlier
    /// message. Nothing new is taken then, and nothing waits meanwhile.
    pub going_back: bool,
    /// Whether the chat is closing. Nothing new is taken then.
    pub closing: bool,
}

impl View {
    /// How the last question can be put to the model again. `None` while
    /// something runs, while the chat goes back or closes, while a
    /// [choice](ChatSettings::choosing) waits or [another
    /// model](super::chat::Pause) is about to take over, and when nothing was
    /// asked. An [errand](super::errand) does not count as something that
    /// runs.
    #[must_use]
    pub fn retry(&self) -> Option<Retry> {
        let busy = self.turn.is_some() || self.command.is_some() || self.queue.is_paused();
        if busy || self.settings.choosing || self.going_back || self.closing {
            return None;
        }
        Retry::of(&self.rows)
    }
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
}

/// The turn that runs.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct RunningTurn {
    /// The row its answer will be.
    pub row: RowId,
    /// The turn.
    pub turn: TurnId,
    /// What the model has written so far. It only grows.
    pub text: Arc<str>,
    /// The tools called so far, in order. One without a result still runs.
    pub tools: Arc<[Arc<Tool>]>,
    /// What the person added while it ran, and the model has read.
    pub added: Arc<[Added]>,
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
