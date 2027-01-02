//! A chat as a list of rows, for a front end to draw.
//!
//! The messages of a saved chat hold what was said, in the pieces a model
//! needs them in. What a person saw besides is in the [`note`] kept with
//! each turn. [`rows`] puts the two together: one [`Row`] for each question,
//! each answer and each command the person ran, in the order they came.
//! [`Answer::note`] is the way back: the note to save for an answer.
//!
//! A row is data. It holds no sentence for a screen and says nothing about
//! how it looks: where something is missing, a field says so.
//!
//! ```rust,ignore
//! let kept: Vec<_> = stored.iter().filter_map(note::read).collect();
//! for row in rows(&messages, &kept).iter() {
//!     match &row.what {
//!         What::Question(asked) => screen.question(&asked.text),
//!         What::Answer(answer) => screen.answer(&answer.text, answer.ending),
//!         What::Command(ran) => screen.command(&ran.command, &ran.printed),
//!         _ => {}
//!     }
//! }
//! ```

mod printed;

pub use printed::{Printed, BYTES_MAX, LINES_MAX};

use super::note::{
    self, AgentCall, Agents, AnsweredBy, Ending, Kept, Note, Receipt, Tool, TurnSources,
};
use crate::input::Waiting;
use crate::memory::note::{self as said_note, Noted};
use crate::memory::MemoryChanges;
use crate::messages::{Content, Image, Message, MessageRole};
use crate::projects::work::reports::GO_ON;
use crate::projects::work::{TasksReported, BRANCH_MOVED, SENT_BACK};
use crate::prompt::ImagesLeftOut;
use crate::shell::{self, OutputLine, RanCommand};
use crate::skills::SkillsTold;
use crate::skills::StartedSkill;
use crate::stream::ExecutedToolCall;
use crate::types::{MessageId, TurnId};
use mti::prelude::*;
use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

/// Names one row of an open chat, for as long as the chat is open.
///
/// A chat that is opened again gets new ones: nothing in the store carries
/// them.
///
/// Example: `row_01h455vb4pex5vsknk084sn02q`
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RowId(MagicTypeId);

impl RowId {
    /// The TypeID prefix for rows.
    pub const PREFIX: &'static str = "row";

    /// A fresh, time-sortable identifier.
    #[must_use]
    pub fn new() -> Self {
        Self(Self::PREFIX.create_type_id::<V7>())
    }

    /// The name the engine has for a message of this row that goes into a
    /// running turn, as [`Added`](crate::conversation::Added) says it.
    /// `None` never happens: the two differ in their prefix alone.
    #[must_use]
    pub fn as_message(&self) -> Option<MessageId> {
        let own = self.0.to_string();
        let name = own.strip_prefix(Self::PREFIX)?;
        MessageId::parse(&format!("{}{name}", MessageId::PREFIX)).ok()
    }
}

impl Default for RowId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for RowId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// One row of a chat. Cheap to clone: the texts are shared.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Row {
    /// Stable for as long as the row exists.
    pub id: RowId,
    /// What it is.
    pub what: What,
}

impl Row {
    /// A row with a fresh identifier.
    #[must_use]
    pub fn new(what: What) -> Self {
        Self::named(RowId::new(), what)
    }

    /// A row with an identifier that was given out before it.
    #[must_use]
    pub const fn named(id: RowId, what: What) -> Self {
        Self { id, what }
    }
}

/// What a row is.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum What {
    /// What the person asked.
    Question(Question),
    /// What one try at a question gave. A question that was tried more than
    /// once is followed by one of these for each try.
    Answer(Arc<Answer>),
    /// A command the person ran themselves. It is neither a question nor an
    /// answer: the model reads what came of it with the next question.
    Command(Command),
    /// What changed in the project's memory outside this chat, as the model
    /// was told it. The person did not say it.
    ///
    /// It stands before the question it was told with. Another try at that
    /// question brings no more: what changes meanwhile is told with the next
    /// question.
    MemoryChanged(MemoryChanges),
    /// Which skills changed while the chat was open, as the model was told
    /// it. The person did not say it. It stands where news of memory does.
    SkillsChanged(SkillsTold),
    /// What became of a project's tasks, as its coordinator was told it. The
    /// person did not say it. It stands where news of memory does.
    Reported(TasksReported),
    /// Any other note the application added to the conversation, whole.
    Noted(Arc<str>),
}

/// Who had a turn begin.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum AskedBy {
    /// The person, with a message of theirs.
    #[default]
    ThePerson,
    /// News of the tasks that a project's coordinator handed out. The person
    /// said nothing: the question has no text. The news is the row before it.
    TheirTasks,
    /// A project's [check](crate::projects::work::TaskCheck) that failed. The
    /// text is what the agent is told of it.
    TheirCheck,
    /// The person, with a button: their branch had changed in the same places
    /// as the agent, whose change was
    /// [fitted to it](crate::projects::work::FitTask). The text is what the
    /// agent is told of that.
    TheirBranch,
}

impl AskedBy {
    /// Who wrote a question with this text.
    fn of(text: &str) -> Self {
        match text {
            check if check.starts_with(SENT_BACK) => Self::TheirCheck,
            branch if branch.starts_with(BRANCH_MOVED) => Self::TheirBranch,
            _ => Self::ThePerson,
        }
    }
}

/// What the person asked.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Question {
    /// Their words. Empty for a question that is only an image.
    pub text: Arc<str>,
    /// The images that came with them.
    pub images: Arc<[Image]>,
    /// The skill their words started. The model is given its text behind
    /// them.
    pub skill: Option<Arc<StartedSkill>>,
    /// Who asked. Show nothing for one that the person did not send.
    pub by: AskedBy,
}

impl Question {
    /// A question in words.
    #[must_use]
    pub fn new(text: impl Into<Arc<str>>) -> Self {
        Self {
            text: text.into(),
            images: Arc::default(),
            skill: None,
            by: AskedBy::ThePerson,
        }
    }

    /// What a turn begins with when tasks have news and the person has not
    /// written.
    pub(crate) fn of_their_tasks() -> Self {
        Self {
            by: AskedBy::TheirTasks,
            ..Self::default()
        }
    }

    /// What an agent is told whose work did not pass a project's check.
    pub(crate) fn of_their_check(text: String) -> Self {
        Self {
            by: AskedBy::TheirCheck,
            ..Self::new(text)
        }
    }

    /// What an agent is told whose change clashes with the branch.
    pub(crate) fn of_their_branch(text: String) -> Self {
        Self {
            by: AskedBy::TheirBranch,
            ..Self::new(text)
        }
    }

    /// The same question with these images.
    #[must_use]
    pub fn with_images(mut self, images: impl Into<Arc<[Image]>>) -> Self {
        self.images = images.into();
        self
    }

    /// The images that its text does not name with `@`, in order: those the
    /// person pasted or chose.
    ///
    /// A front end that puts a question back into the box, to be changed,
    /// puts these beside the text and sends each as
    /// [`Attached::Image`](crate::mention::Attached::Image). The others are
    /// read again by their names. One that can't be told from a pasted one,
    /// as it has no name, is here too, so that none is lost. The other way
    /// round can't be seen: when a named file could not be read, a pasted
    /// one that is called the same is taken for it.
    ///
    /// ```
    /// use acton_ai::messages::Image;
    /// use acton_ai::session::row::Question;
    ///
    /// let image = |name: &str| Image::from_bytes("image/png", b"...").with_name(name);
    /// let asked = Question::new("Is it the one in @plan.png?")
    ///     .with_images([image("copied picture"), image("plan.png")]);
    /// assert_eq!(asked.attached(), [image("copied picture")]);
    /// ```
    #[must_use]
    pub fn attached(&self) -> Vec<Image> {
        crate::mention::attached_of(&self.text, &self.images)
    }

    /// The same question, which started this skill.
    #[must_use]
    pub fn with_skill(mut self, skill: impl Into<Arc<StartedSkill>>) -> Self {
        self.skill = Some(skill.into());
        self
    }

    /// The question's text as the model is given it: the words, and the
    /// text of the skill they started.
    #[must_use]
    pub fn sent(&self) -> Cow<'_, str> {
        if self.by == AskedBy::TheirTasks {
            return Cow::Borrowed(GO_ON);
        }
        self.skill.as_ref().map_or_else(
            || Cow::Borrowed(&*self.text),
            |skill| Cow::Owned(skill.message(&self.text)),
        )
    }

    /// The question whose text was [`sent`](Self::sent) so.
    fn read(sent: &str, images: Arc<[Image]>) -> Self {
        if sent == GO_ON {
            return Self::of_their_tasks();
        }
        let (text, skill) = match StartedSkill::read(sent) {
            Some((typed, skill)) => (typed, Some(Arc::new(skill))),
            None => (sent, None),
        };
        Self {
            text: Arc::from(text),
            images,
            skill,
            by: AskedBy::of(text),
        }
    }

    /// The question as a message holds it: the images, then the words. A
    /// model reads the question knowing what it is about.
    #[must_use]
    pub fn content(&self) -> Content {
        let images = self.images.iter().cloned();
        images
            .fold(Content::new(), Content::image)
            .text(self.sent())
    }

    /// The question as it already stands in `history`, where another
    /// application may have put its words before its images.
    pub(super) fn as_it_stands(&self, history: &[Message]) -> Option<Content> {
        let mut held = history.iter().rev().map(|message| &message.content);
        held.find(|content| Self::from(*content) == *self).cloned()
    }

    /// Why one of its images cannot be sent to any model.
    pub(super) fn unfit_image(&self) -> Option<Arc<str>> {
        self.images
            .iter()
            .find_map(|image| image.validate().err())
            .map(|error| Arc::from(error.to_string()))
    }
}

impl From<&Content> for Question {
    fn from(content: &Content) -> Self {
        Self::read(&content.to_text(), content.images().cloned().collect())
    }
}

/// The question a message asks that waited until now.
impl<I> From<Waiting<I>> for Question {
    fn from(waiting: Waiting<I>) -> Self {
        Self {
            by: AskedBy::of(&waiting.text),
            text: waiting.text,
            images: waiting.images,
            skill: waiting.skill,
        }
    }
}

/// What one try at a question gave.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Answer {
    /// The text the model wrote, in all of the turn's rounds.
    pub text: Arc<str>,
    /// How long the text was, in bytes, when only its start was kept.
    pub clipped: Option<usize>,
    /// How the try ended. [`Ending::Unanswered`] when nothing is on record.
    pub ending: Ending,
    /// Why, for one that failed.
    pub why: Option<Arc<str>>,
    /// Whether the token limit for one answer (`max_tokens`) ended it, so
    /// that its text breaks off. `false` for one that was saved before this
    /// was kept.
    pub cut_at_limit: bool,
    /// The tools it called, in the order it called them. Each says where in
    /// the text it was called, always between two characters of it.
    pub tools: Arc<[Tool]>,
    /// How many more calls there were that the note had no room for.
    pub tools_dropped: Option<usize>,
    /// The calls the person was asked about for agents that worked for this
    /// turn, in the order they were asked. None of them is among
    /// [`tools`](Self::tools).
    pub for_agents: Arc<[AgentCall]>,
    /// What the person added while the model worked on it, in order.
    pub added: Arc<[Added]>,
    /// The web pages those calls drew on.
    pub sources: Arc<TurnSources>,
    /// What was asked for the answer, and where the turn was sent for it.
    pub answered_by: Option<Arc<AnsweredBy>>,
    /// Who answered in the place of [`answered_by`](Self::answered_by), when
    /// that provider could not and the next one of its failover chain did.
    /// The last of them, when there were several.
    pub stand_in: Option<Arc<AnsweredBy>>,
    /// How long it took, from the question to its end, however it ended.
    /// `None` for one that was saved before this was kept, and for one the
    /// application did not live to see the end of.
    pub elapsed: Option<Duration>,
    /// What it took. One that failed or was stopped has a receipt when it is
    /// on record and a provider reported tokens for it.
    pub receipt: Option<Receipt>,
    /// The images the model was not shown because its provider had refused
    /// them. This is not saved: `None` in a chat that was opened again, and
    /// for an answer the model saw every image for.
    pub images_left_out: Option<Arc<ImagesLeftOut>>,
    /// The turn it was. `None` for one that was saved without a note.
    pub turn: Option<TurnId>,
}

/// A message the person added to a turn that ran.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Added {
    /// What they said.
    pub said: Question,
    /// How much of the answer's text the model had written when it was
    /// given the message, in bytes. Always between two characters.
    pub at: usize,
    /// How many of the answer's calls came before it. The rest, from
    /// `tools[calls]` on, came after it, also where the model wrote nothing
    /// in between.
    pub calls: usize,
    /// The name it had while it waited. `None` in a chat that was opened
    /// again.
    pub row: Option<RowId>,
}

impl Added {
    /// `said`, given to the model `at` this many bytes into its answer,
    /// before any call.
    #[must_use]
    pub const fn new(said: Question, at: usize) -> Self {
        Self {
            said,
            at,
            calls: 0,
            row: None,
        }
    }

    /// The same, behind this many of the answer's calls.
    #[must_use]
    pub const fn after_calls(mut self, calls: usize) -> Self {
        self.calls = calls;
        self
    }

    /// The same, which waited under this name.
    #[must_use]
    pub fn named(mut self, row: RowId) -> Self {
        self.row = Some(row);
        self
    }
}

impl Answer {
    /// An answer that ran to its end and called no tool.
    #[must_use]
    pub fn complete(text: impl Into<Arc<str>>) -> Self {
        Self {
            text: text.into(),
            ending: Ending::Complete,
            ..Self::default()
        }
    }

    /// The note to save with the turn that gave this answer.
    ///
    /// `answered` are the messages the turn left after its question, as
    /// they are saved. The answer's text goes into the note only when they
    /// would not give the same text back. A turn that was stopped leaves
    /// none of it among them, and an answer that called tools is there in
    /// pieces, while each call says where in the whole text it was made. A
    /// turn that did not run to its end keeps its text either way: the
    /// question can be tried again, and the messages of both tries then
    /// read back as one answer.
    ///
    /// Nothing is cleaned or cut here. Whoever saves the note does both, in
    /// that order: [`Note::cleaned`], then [`Note::clipped`].
    #[must_use]
    pub fn note(&self, answered: &[Message]) -> Note {
        let reads_back = self.ending == Ending::Complete && *self.text == *text_of(answered);
        let mut note = Note::ended(self.ending);
        note.why = self.why.as_deref().map(str::to_string);
        note.shown = (!self.text.is_empty() && !reads_back).then(|| self.text.to_string());
        note.shown_clipped = self.clipped.filter(|_| note.shown.is_some());
        note.answered_by = self.answered_by.as_deref().cloned();
        note.stand_in = self.stand_in.as_deref().cloned();
        note.receipt = self.receipt;
        note.cut_at_limit = self.cut_at_limit;
        note.elapsed_ms = self
            .elapsed
            .filter(|_| self.receipt.is_none())
            .map(|elapsed| u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX));
        note.tools = self.tools.to_vec();
        note.tools_dropped = self.tools_dropped;
        note.for_agents = self.for_agents.to_vec();
        note.added_at = self.added.iter().map(|added| added.at).collect();
        note.added_after = self.added.iter().map(|added| added.calls).collect();
        note.sources = (*self.sources).clone();
        note
    }

    /// One more piece the model wrote, a blank line after the one before
    /// it, whatever space each ends or begins with.
    fn and(&mut self, piece: &str) {
        self.text = if self.text.is_empty() {
            Arc::from(piece)
        } else {
            Arc::from(format!(
                "{}\n\n{}",
                self.text.trim_end(),
                piece.trim_start()
            ))
        };
        self.ending = Ending::Complete;
    }

    /// The answer with what its turn's note holds. `self` is what the
    /// messages give, and `said` what the person added while it ran, at the
    /// places the messages give.
    fn noted(self, kept: &Kept, said: impl IntoIterator<Item = Added>) -> Self {
        let note = &kept.note;
        let (text, clipped) = match (&note.shown, note.shown_clipped) {
            // Only its start was kept. What the messages hold is whole, so
            // that is taken where there is any.
            (Some(_), Some(_)) if !self.text.is_empty() => (self.text, None),
            (Some(shown), clipped) => (Arc::from(shown.as_str()), clipped),
            (None, _) => (self.text, None),
        };
        let tools: Arc<[Tool]> = note
            .tools
            .iter()
            .cloned()
            .map(|mut tool| {
                tool.at = within(&text, tool.at);
                tool
            })
            .collect();
        let added = said
            .into_iter()
            .enumerate()
            .map(|(number, added)| {
                let at = note.added_at.get(number).copied();
                let at = at.unwrap_or_else(|| behind_a_call(&tools, added.at));
                let at = within(&text, at);
                // A turn that was saved before the calls were counted.
                let before = || tools.iter().filter(|tool| tool.at <= at).count();
                let calls = note.added_after.get(number).copied();
                Added::new(added.said, at).after_calls(calls.unwrap_or_else(before))
            })
            .collect();
        let mut for_agents = note.for_agents.clone();
        for call in &mut for_agents {
            call.tool.at = within(&text, call.tool.at);
        }
        // A turn that was saved before the pages were listed has no list.
        // Its calls give one, as long as all of them are there.
        let sources = if note.sources.is_empty() && note.tools_dropped.is_none() {
            sources(&tools)
        } else {
            note.sources.clone()
        };
        // The note may not say how it ended, and then the messages do: an
        // answer that is there ran to its end.
        let ending = match note.ending {
            Ending::Unanswered => self.ending,
            known => known,
        };
        // An answer that called nothing had no agent work for it, also when
        // its note is from before that was said.
        let called = !tools.is_empty() || note.tools_dropped.is_some();
        let receipt = note.receipt.map(|receipt| match receipt.agents {
            Agents::NotSaid if !called => Receipt {
                agents: Agents::NoneWorked,
                ..receipt
            },
            _ => receipt,
        });
        Self {
            text,
            clipped,
            ending,
            why: note.why.as_deref().map(Arc::from),
            cut_at_limit: note.cut_at_limit,
            tools,
            tools_dropped: note.tools_dropped,
            for_agents: for_agents.into(),
            added,
            sources: Arc::new(sources),
            answered_by: note.answered_by.clone().map(Arc::new),
            stand_in: note.stand_in.clone().map(Arc::new),
            elapsed: receipt
                .map(|receipt| receipt.elapsed_ms)
                .or(note.elapsed_ms)
                .map(Duration::from_millis),
            receipt,
            images_left_out: None,
            turn: Some(kept.turn_id.clone()),
        }
    }
}

/// A command the person ran, once it is over.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Command {
    /// The command, without the mark it was sent with.
    pub command: Arc<str>,
    /// What it printed. In a chat that was opened again this is what the
    /// model was given of it, without colors.
    pub printed: Printed,
    /// How it ended. `None` when the saved chat does not say.
    pub ending: Option<shell::Ending>,
    /// How many lines of the output the model is not given. In a chat that
    /// was opened again this is 0, and a line of the output says it.
    pub left_out: usize,
    /// How long it took. A saved chat does not say.
    pub took: Option<Duration>,
}

impl Command {
    /// A command that ended this way, having printed this.
    #[must_use]
    pub fn new(command: impl Into<Arc<str>>, printed: Printed, ending: shell::Ending) -> Self {
        Self {
            command: command.into(),
            printed,
            ending: Some(ending),
            left_out: 0,
            took: None,
        }
    }
}

impl From<&RanCommand> for Command {
    fn from(ran: &RanCommand) -> Self {
        Self {
            command: Arc::from(ran.command.as_str()),
            printed: Printed::default().followed_by(ran.printed.lines().map(OutputLine::plain)),
            ending: ran.ending.clone(),
            left_out: 0,
            took: None,
        }
    }
}

/// The web pages these calls drew on.
///
/// Nothing when only the start of one of them was kept: what a page's call
/// returned says how far it was read, and a list that is wrong about that
/// is worse than none.
#[must_use]
pub fn sources(tools: &[Tool]) -> TurnSources {
    let cut = |tool: &Tool| {
        let returned = tool.result.as_ref();
        tool.arguments_clipped.is_some()
            || returned.is_some_and(|returned| returned.output_clipped.is_some())
    };
    if tools.iter().any(cut) {
        return TurnSources::default();
    }
    let returned: Vec<_> = tools.iter().filter_map(executed).collect();
    TurnSources::of(&returned)
}

/// A call as a turn records one that returned. `None` for one that did not,
/// and for one of which nobody kept what it returned.
fn executed(tool: &Tool) -> Option<ExecutedToolCall> {
    let returned = tool.result.as_ref()?;
    Some(ExecutedToolCall {
        id: tool.call.clone(),
        name: tool.name.clone(),
        arguments: tool.arguments.clone(),
        result: if returned.success {
            Ok(returned.output.clone()?)
        } else {
            Err(returned.summary.clone())
        },
    })
}

/// The rows of a saved chat.
///
/// `said` is everything the store holds of the chat and `notes` are the
/// notes it holds, in the order they were saved. Every question is followed
/// by an answer, and one that got none by an answer that says so. A turn
/// with a note is what the person saw of it: its calls, how it ended and
/// what it took. A turn with none is what its messages hold.
///
/// A question that was tried more than once has a note for each try, and
/// gets a row for each. What its messages hold is the last try's: what an
/// earlier one showed is in its note.
///
/// What a person added while a turn ran is part of that turn's answer, as
/// [`note::began_a_turn`] finds out. Without a note it reads as a question of
/// its own.
///
/// What the engine writes for the model gets no row: the system message,
/// what tools returned, and a summary of older messages.
#[must_use]
pub fn rows(said: &[Message], notes: &[Kept]) -> Arc<[Row]> {
    let placed = note::by_question(notes.iter().cloned(), note::questions(said));
    let own = note::began_a_turn(said, notes);
    let mut asked = 0;
    let mut rows = Vec::new();
    for message in said {
        let question = note::is_question(message).then(|| {
            asked += 1;
            asked - 1
        });
        join(&mut rows, message, question.map(|question| own[question]));
    }

    let mut tries = placed.iter().zip(own).filter(|(_, own)| *own);
    let mut due: &[Kept] = &[];
    rows.into_iter()
        .flat_map(|what| match what {
            What::Question(_) => {
                due = tries.next().map_or(&[], |(tries, _)| tries.as_slice());
                vec![what]
            }
            What::Answer(answer) => tried(&answer, std::mem::take(&mut due)),
            other => vec![other],
        })
        .map(Row::new)
        .collect()
}

/// The end of a chat, to show where it stopped. See [`last_exchange`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct LastExchange {
    /// How many questions and answers come before it.
    pub earlier: usize,
    /// The last question and all that follows it: its answers, one for each
    /// try, and what was noted or run since.
    pub rows: Arc<[Row]>,
}

/// The last question of a chat with what came of it, for a front end that
/// does not draw the whole chat when it is opened again. `None` when nothing
/// was asked yet.
#[must_use]
pub fn last_exchange(rows: &[Row]) -> Option<LastExchange> {
    let last = rows
        .iter()
        .rposition(|row| matches!(row.what, What::Question(_)))?;
    let (before, since) = rows.split_at(last);
    let earlier = before
        .iter()
        .filter(|row| match &row.what {
            What::Question(_) => true,
            What::Answer(answer) => !answer.text.trim().is_empty(),
            _ => false,
        })
        .count();
    Some(LastExchange {
        earlier,
        rows: since.into(),
    })
}

/// An answer row for each try, where `answer` is what the messages of all
/// of them give and `tries` are their notes.
fn tried(answer: &Arc<Answer>, tries: &[Kept]) -> Vec<What> {
    let Some(last) = tries.len().checked_sub(1) else {
        return vec![What::Answer(Arc::clone(answer))];
    };
    let mut said = answer.added.iter().cloned();
    tries
        .iter()
        .enumerate()
        .map(|(place, kept)| {
            // What no note counts goes to the last try, which is the one
            // the messages tell of.
            let (base, taken) = if place == last {
                (Answer::clone(answer), usize::MAX)
            } else {
                (Answer::default(), kept.note.added_at.len())
            };
            base.noted(kept, said.by_ref().take(taken))
        })
        .map(|answer| What::Answer(Arc::new(answer)))
        .collect()
}

/// Where in an answer something was added that the messages have at `at`,
/// when its note does not say. That was behind one of its calls. The pieces
/// the messages hold can be put together with other spaces than the text the
/// note keeps, so the call that is nearest gives the place.
fn behind_a_call(tools: &[Tool], at: usize) -> usize {
    let places = tools.iter().map(|tool| tool.at);
    places.min_by_key(|place| place.abs_diff(at)).unwrap_or(at)
}

/// Adds what one more message holds to the rows so far. `question` says of
/// a question whether it began a turn.
fn join(rows: &mut Vec<What>, message: &Message, question: Option<bool>) {
    if message.role == MessageRole::Assistant {
        let piece = message.text();
        if piece.trim().is_empty() {
            return;
        }
        // A turn that called tools has an answer in several pieces, one for
        // each round.
        if let Some(What::Answer(answer)) = rows.last_mut() {
            Arc::make_mut(answer).and(&piece);
        } else {
            rows.push(What::Answer(Arc::new(Answer::complete(&*piece))));
        }
        return;
    }
    let Some(read) = said_note::read(message) else {
        return;
    };
    for noted in read.notes {
        rows.push(match noted {
            Noted::Command(ran) => What::Command(Command::from(&ran)),
            Noted::MemoryChanged(changes) => What::MemoryChanged(changes),
            Noted::SkillsChanged(changes) => What::SkillsChanged(changes),
            Noted::TasksReported(news) if !news.is_news() => continue,
            Noted::TasksReported(news) => What::Reported(news),
            Noted::Other(note) => What::Noted(Arc::from(note)),
            Noted::BrokeOff(_) => {
                belongs_to_its_answer(rows);
                continue;
            }
        });
    }
    let Some(began_a_turn) = question else {
        return;
    };
    let asked = Question::read(&read.words, message.content.images().cloned().collect());
    if !began_a_turn {
        let its_turn = rows.iter_mut().rev().find_map(|what| match what {
            What::Answer(answer) => Some(Arc::make_mut(answer)),
            _ => None,
        });
        if let Some(answer) = its_turn {
            let added = Added::new(asked, answer.text.len());
            answer.added = answer.added.iter().cloned().chain([added]).collect();
            return;
        }
    }
    // The answer stands there from the start, so that a question is never
    // left alone, and fills with what the messages hold of it.
    rows.extend([What::Question(asked), What::Answer(Arc::default())]);
}

/// What an answer that broke off had written is saved with the next message.
/// Where the person ran a command in between, it stands behind that. It is a
/// part of the answer all the same, and not one of its own.
fn belongs_to_its_answer(rows: &mut Vec<What>) {
    let is_answer = |row: &What| matches!(row, What::Answer(_));
    let is_alone = matches!(rows.as_slice(), [.., before, What::Answer(_)]
        if !matches!(before, What::Question(_)));
    if !is_alone {
        return;
    }
    let Some(What::Answer(rest)) = rows.pop() else {
        return;
    };
    match rows.iter_mut().rfind(|row| is_answer(row)) {
        Some(What::Answer(answer)) => Arc::make_mut(answer).and(&rest.text),
        _ => rows.push(What::Answer(rest)),
    }
}

/// The answer the messages of one turn give when they are read again.
fn text_of(answered: &[Message]) -> Arc<str> {
    let mut answer = Answer::default();
    answered
        .iter()
        .filter(|message| message.role == MessageRole::Assistant)
        .map(Message::text)
        .filter(|piece| !piece.trim().is_empty())
        .for_each(|piece| answer.and(&piece));
    answer.text
}

/// A place in `text` that is no further than `at` and lies between two
/// characters.
fn within(text: &str, at: usize) -> usize {
    (0..=at.min(text.len()))
        .rev()
        .find(|at| text.is_char_boundary(*at))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests;
