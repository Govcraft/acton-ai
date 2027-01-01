//! The project beside its coordinator's chat.
//!
//! The library's [`ProjectWork`](crate::projects::work::ProjectWork) has the
//! tasks and the questions about them. Here is what the screen is told of
//! those, and what it asks for in the person's name.

use std::sync::Arc;

use futures::future::BoxFuture;

use crate::accounting::Allowance;
use crate::approval::desk::Answer;
use crate::cli::tasks::TaskDesk;
use crate::projects::work::coordinator::StartAnswer;
use crate::projects::work::ProjectView;
use crate::projects::ProjectFile;
use crate::session::asked::AskedCall;
use crate::types::StartQuestionId;

/// The project whose coordinator the chat is with.
#[derive(Clone)]
pub(crate) struct ProjectSide {
    /// Who has its tasks.
    pub(crate) desk: Arc<TaskDesk>,
    /// Does what the `task` command does with these words, and gives what it
    /// would print.
    pub(crate) does: fn(Arc<TaskDesk>, String) -> BoxFuture<'static, TaskSaid>,
}

/// What the `task` command said.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TaskSaid {
    pub(crate) lines: Vec<String>,
    /// Why it did not do it, or not to the end.
    pub(crate) refused: Option<String>,
}

impl std::fmt::Debug for ProjectSide {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProjectSide").finish_non_exhaustive()
    }
}

/// How far the coordinator goes by itself, in a few words and in fewer.
pub(crate) const fn safety(project: &ProjectFile) -> (&'static str, &'static str) {
    if project.coordinator_asks {
        ("asks before each task", "asks")
    } else if project.budget.is_unlimited() {
        ("asks before a task that costs", "asks")
    } else {
        ("starts tasks within the limit", "starts tasks")
    }
}

/// How the project stands, with everything in it that waits for the person.
#[derive(Clone, Debug)]
pub(crate) struct ProjectNow {
    pub(crate) view: ProjectView,
    /// The calls that agents ask about in the chats of their tasks.
    pub(crate) calls: Vec<CallOfTask>,
}

/// A call that a task's agent asks about.
#[derive(Clone, Debug)]
pub(crate) struct CallOfTask {
    pub(crate) task: u32,
    /// The task's agent, if it has one.
    pub(crate) agent: Option<String>,
    pub(crate) call: AskedCall,
}

/// What the person does about the project from the chat.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ForProject {
    /// They answered whether something starts.
    AnswerStart {
        id: StartQuestionId,
        answer: StartAnswer,
    },
    /// They answered a call of a task's agent.
    AnswerCall {
        task: u32,
        /// The question, as the task's chat calls it.
        ticket: u64,
        answer: Answer,
        /// What they wrote with a no.
        words: Option<String>,
    },
    /// These tasks go on that broke off, or stay as they are.
    GoOn { tasks: Vec<u32>, go: bool },
    /// All tasks together may use so much from now on. What isn't named stays
    /// as it is.
    Limit(Allowance),
    /// Stop everything, or this task only.
    Stop(Option<u32>),
    /// Do what the `task` command does with these words.
    Task(String),
}
