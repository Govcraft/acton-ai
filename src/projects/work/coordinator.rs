//! The coordinator: a model that hands a project's tasks to its agents.
//!
//! The person tells it what they want, and it splits that up. It has five
//! tools and no other way to the project:
//!
//! | Tool | What it does |
//! | --- | --- |
//! | [`list_team`](LIST_TEAM_TOOL) | says who there is, and who can begin now |
//! | [`list_tasks`](LIST_TASKS_TOOL) | says how each task stands |
//! | [`read_task`](READ_TASK_TOOL) | reads an agent's answer and its change |
//! | [`start_task`](START_TASK_TOOL) | hands out a task |
//! | [`tell_task`](TELL_TASK_TOOL) | goes on with one that has answered |
//!
//! [`CoordinatorTools`] gives them to a conversation. They hold an actor that
//! understands these five and nothing else, so no tool can merge a change,
//! keep it, throw it away, stop a task, or change what one may use. That is
//! the person's, and the messages for it are in the
//! [module above](super).
//!
//! # What it starts by itself
//!
//! It starts tasks without a question while the project has a
//! [budget](crate::projects::ProjectFile::budget) and that is not used up.
//! The person is asked first, and sees why in [`AskedStart::why`],
//!
//! - when the project has no budget, unless the agent's model is on this
//!   machine, where it costs nothing,
//! - after [`MOST_STARTS`] starts since they last wrote,
//! - when it wants to tell an agent something in a task that they handed out
//!   themselves,
//! - each time, when the project says
//!   [`coordinator_asks`](crate::projects::ProjectFile::coordinator_asks).
//!
//! The questions are in [`ProjectView::asks`](super::ProjectView::asks), so
//! every front end can show them where it shows the project. [`AnswerStart`]
//! answers one. Giving the project a budget answers those that are asked for
//! want of one.
//!
//! What it starts takes a place like any other task. A task that the person
//! stopped it leaves alone until they [write](PersonWrote) again.

mod desk;
mod tools;

use std::fmt;

use acton_reactive::prelude::*;

pub use tools::CoordinatorTools;

pub(super) use desk::{Wish, Wished};

use crate::types::StartQuestionId;

/// How many tasks the coordinator starts or goes on with after each message
/// of the person before it asks. It ends a round in which each answer leads
/// to the next task, also where nothing costs money.
pub const MOST_STARTS: usize = 8;

/// The tool that says who there is.
pub const LIST_TEAM_TOOL: &str = "list_team";
/// The tool that says how each task stands.
pub const LIST_TASKS_TOOL: &str = "list_tasks";
/// The tool that reads what came of a task.
pub const READ_TASK_TOOL: &str = "read_task";
/// The tool that hands out a task.
pub const START_TASK_TOOL: &str = "start_task";
/// The tool that goes on with a task.
pub const TELL_TASK_TOOL: &str = "tell_task";

/// Something that the coordinator wants to start and the person decides
/// about.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct AskedStart {
    /// Names the question in the answer.
    pub id: StartQuestionId,
    /// The task that it wants to go on with. `None` for a new one.
    pub task: Option<u32>,
    /// Who would do it. `None` for an agent without a role.
    pub agent: Option<String>,
    /// The provider whose model would answer.
    pub provider: String,
    /// What the agent would be told.
    pub words: String,
    /// Whether it may change files.
    pub writes: bool,
    /// Why the person is asked.
    pub why: WhyAsked,
}

/// Why the person is asked before something starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WhyAsked {
    /// The project has no budget, and the agent's model is not on this
    /// machine. Offer to set one: that answers the question.
    NoBudget,
    /// It started [`MOST_STARTS`] since the person last wrote.
    ManyStarts,
    /// The project says that it asks each time.
    EachTime,
    /// The person handed the task out themselves.
    PersonsTask,
}

impl fmt::Display for WhyAsked {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoBudget => f.write_str("the project has no budget"),
            Self::ManyStarts => {
                write!(f, "{MOST_STARTS} were started since the user last wrote")
            }
            Self::EachTime => f.write_str("the project's settings say to ask each time"),
            Self::PersonsTask => f.write_str("the user handed this task out themselves"),
        }
    }
}

/// The person's answer to an [`AskedStart`].
///
/// Send it when they press a button, and never for a model.
#[acton_message]
pub struct AnswerStart {
    /// The question.
    pub id: StartQuestionId,
    /// What they said.
    pub answer: StartAnswer,
}

/// What the person says to an [`AskedStart`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StartAnswer {
    /// Start it.
    Yes,
    /// Don't, with what they wrote for the coordinator to act on.
    No(Option<String>),
}

/// Reply to [`AnswerStart`].
#[acton_message]
pub struct StartAnswered {
    /// Whether the question was still open. `false` when somebody answered it
    /// first, or the coordinator was stopped.
    pub taken: bool,
}

impl Request for AnswerStart {
    type Response = StartAnswered;
}

/// The person wrote to the coordinator. It may start tasks again after
/// [`StopAll`], and [`MOST_STARTS`] of them.
///
/// Send it with each message of the person's to it, before the message.
#[acton_message]
pub struct PersonWrote;

/// Reply to [`PersonWrote`].
#[acton_message]
pub struct PersonHeard;

impl Request for PersonWrote {
    type Response = PersonHeard;
}

/// Stops every task that is at work and takes those that wait out of the
/// queue. The coordinator starts nothing from this moment on, until the
/// person [writes](PersonWrote) to it.
///
/// What the agents did stays. Tasks that the person hands out themselves
/// begin as before. Answered once all have stopped.
#[acton_message]
pub struct StopAll;

/// Reply to [`StopAll`].
#[acton_message]
pub struct AllStopped;

impl Request for StopAll {
    type Response = AllStopped;
}
