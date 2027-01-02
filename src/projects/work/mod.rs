//! Tasks of a project that a person hands to agents.
//!
//! A task is one saved chat, run by one [agent](crate::agents). It can be
//! read, steered and answered like any other chat, and several work at the
//! same time. One that changes files gets a [worktree](crate::worktrees) of
//! its own, so that no task is in another's way or in the person's. When an
//! agent is done, the person looks at the change and merges it, keeps it as
//! a branch, or throws it away.
//!
//! [`ProjectWork`] is the actor that has the tasks of one project. It says
//! how everything stands in one [`ProjectView`].
//!
//! | The person wants to | Send |
//! | --- | --- |
//! | give work to an agent | [`HandOut`] |
//! | have one check what another did, or go on with it | [`HandOut::from_task`] |
//! | read a task's chat, and write in it | [`OpenTask`], then use its [`Session`] |
//! | say more to an agent, whether its task is open or not | [`FollowUp`] |
//! | begin one that waits from an earlier run, or have one go on | [`StartTask`] |
//! | stop one | [`StopTask`] |
//! | see what it changed | [`LookAtTask`], [`ReadTaskDiff`] |
//! | merge it, keep it, throw it away or close it | [`SettleTask`] |
//! | call it something else | [`RenameTask`] |
//! | let it use more | [`SetTaskBudget`] |
//! | check its work again, or agree to the command that does | [`CheckTask`], [`LookAtChecks`], [`AnswerCheck`] |
//! | see what that command says of a folder as it is | [`TryCheck`], and [`StopTrials`] ends it |
//! | know what other programs did meanwhile | [`LookAtTasks`] |
//! | work in the project | [`EnterProject`], and at the end [`LeaveProject`] |
//! | leave what broke off as it is | [`PutOffTasks`] |
//!
//! Everything here is the person's to say. No tool of a model sends any of
//! these messages, and a task's agent has none that merges or starts
//! another task. A project's [coordinator] is a model that hands
//! out tasks, through a door of its own that is narrower than this one.
//!
//! # What an agent may do
//!
//! In a worktree, `write_file` and `edit_file` change files without a
//! question. Everything else asks as in a chat, a shell command too, and the
//! question waits in the task's chat until the person answers it. Without a
//! worktree, as in a folder without git, an agent works in the person's own
//! files: then it asks for each edit, and only one task that writes is at
//! work at a time. [`FolderView::no_worktrees`] says why. A task that was
//! handed out to look only has no tool that changes a file.
//!
//! Each task has a runtime of its own
//! [beside](crate::facade::ActonAIBuilder::beside) the application's, with
//! the providers that may see the project and no other.
//!
//! # Several folders
//!
//! A project can have several folders, such as the repositories of a server
//! and of its client. A task works in [one](HandOut::folder) and changes no
//! other, so work in two of them is two tasks, each with a change of its own.
//! It reads the others as they are on the disk at that moment, without what
//! other tasks changed and nobody merged. Where commands run without a
//! sandbox, only the question before a command keeps it from writing there.
//!
//! A folder that is missing, or that overlaps with another, doesn't stop the
//! project: no task begins in it, and [`FolderView::trouble`] says why. The
//! tasks of a folder that the project no longer names stay as they are.
//!
//! # Whether the work is right
//!
//! A project can name a [command](crate::projects::ProjectFile::check) that
//! says so. It runs each time an agent has answered and has changed files, and
//! the task [hasn't answered](TaskNow::Checking) before it ends. When it
//! fails, the agent is told and works on, twice unless the project says
//! otherwise, and [`Task::check`] has what came of it at last. Only
//! [`CheckOutcome::Passed`] means that the work was found right, and that of
//! the change with the id in [`TaskCheck::of`] alone. The person decides what
//! becomes of a change, checked or not.
//!
//! The command runs in the task's worktree and in the sandbox of the agent's
//! own commands, with its limits but those on time: that is the project's. It
//! runs code that the agent wrote, and an agent can change the tests that it
//! runs.
//!
//! # What they may spend
//!
//! A project can have a [budget](crate::projects::ProjectFile::budget) for
//! all of its tasks and [one](crate::projects::ProjectFile::task_budget) for
//! each. Both are in dollars, in tokens, or in both, and hold whichever
//! providers a task uses. Every request has to fit in the task's, the
//! project's and the application's, and one that doesn't is not sent: the
//! task's answer then [fails](TaskStage::Failed) and says whose budget is used
//! up. Requests of several tasks near a budget wait for each other. When the
//! project's is used up, no further task begins.
//!
//! What a task used is in its file, so it goes on counting after the program
//! ended and for others. A program that is killed loses what its tasks used in
//! the last seconds, and two programs hear of each other's tasks when they
//! write that down. So with two at work, a project can use a little more than
//! its budget.
//!
//! A budget in dollars alone can't be held where a provider has no price. No
//! task is handed out to one then, unless it is on this machine.
//!
//! # Several programs
//!
//! The tasks are in files that all programs of a person share, and a task is
//! worked on by whoever has its chat open. For the others it is
//! [`TaskNow::Elsewhere`]: they can't stop, merge or write in it. A chat can
//! be deleted by a program that knows nothing of tasks. Its task then
//! [says so](TaskView::chat_is_gone), and its change can still be merged.
//!
//! # When a program ends
//!
//! A task is then [broken off](TaskStage::BrokenOff), and [`Task::ended_by`]
//! says whether the program died or the person left. Its chat has the message
//! and every call that had begun. An agent that goes on takes the message up
//! from there. No call is made again by the program: the agent is told which
//! ones have no result.
//!
//! When the person [comes back](EnterProject), a task whose program died goes
//! on by itself, once, where it could have been started without a question. A
//! task that they left, or that can't go on as it was, waits for their word.
//! [`ProjectView::waiting_to_go_on`] has those.
//!
//! [`Session`]: crate::session::sessions::Session

mod actor;
mod check;
mod checker;
pub mod coordinator;
mod earlier;
mod files;
mod fitted;
mod from_task;
mod messages;
mod places;
mod ready;
pub(crate) mod reports;
mod runs;
mod steps;
mod task;
mod within;

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub use actor::ProjectWork;
pub(super) use check::shown as shown_check;
pub(crate) use check::SENT_BACK;
pub use check::{
    CheckFailure, CheckOutcome, CheckStep, TaskCheck, Undecided, USUAL_MINUTES, USUAL_TRIES,
};
pub use checker::{AgentVerdict, VERDICT_TOOL};
pub use earlier::READ_EARLIER_CHANGE_TOOL;
pub(super) use files::{has_tasks, unless_unfinished};
pub use files::{UnfinishedTasks, UnreadableTask};
pub(crate) use fitted::{news as news_of_the_version, BRANCH_MOVED};
pub use from_task::NotFromTask;
pub use messages::{
    AnswerCheck, CheckAnswered, CheckCommand, CheckTask, CheckTried, ChecksLooked, EnterProject,
    FitTask, FollowUp, FollowedUp, HandOut, HandedOut, LeaveProject, LookAtChecks, LookAtTask,
    LookAtTasks, OpenTask, ProjectEntered, ProjectLeft, PutOffTasks, ReadTaskDiff, RenameTask,
    SetTaskBudget, SettleTask, StartTask, StopTask, StopTrials, SwapTaskVersions, TaskChangeLooked,
    TaskDiffRead, TaskFitted, TaskOpened, TaskSaid, TaskVersionsSwapped, TasksLooked, TasksPutOff,
    TryCheck, WatchTasks, WatchingTasks,
};
pub use ready::{FoundRight, Readiness, WhyNotReady};
pub use reports::{ReportedLimit, ReportedState, TaskReminder, TaskReport, TasksReported};
pub use runs::{RuntimeHeld, TaskInstructions, TaskRuns, WorkConfig};
pub use task::{EndedBy, HandedOutBy, Task, TaskStage};

use super::folder::FoundProject;
use super::folders::{FolderTrouble, FolderUnusable};
use crate::accounting::allowances::Used;
use crate::accounting::Allowance;
use crate::session::note::NewPlace;
use crate::types::ChangeId;
use crate::worktrees::{MergeAs, NotFitted, NotKept, NotMade, NotMerged, WorktreeError};

/// How [`TaskError::NobodyToAsk`] begins.
pub(crate) const WOULD_BE_ASKED: &str = "the user would have to be asked";

/// A project and everything that is handed out in it, at one moment.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct ProjectView {
    /// The project, as its file was last read. `None` before the actor runs.
    pub project: Option<Arc<FoundProject>>,
    /// The tasks, by number.
    pub tasks: Arc<[TaskView]>,
    /// Files of tasks that can't be read, as when a newer version wrote
    /// them. They stay as they are.
    pub unreadable: Arc<[UnreadableTask]>,
    /// The project's folders, in its order. A task works in the first where
    /// nobody says which.
    pub folders: Arc<[FolderView]>,
    /// What all tasks used together, and what they may.
    pub spending: Spending,
    /// What the [coordinator] wants to start and the person has
    /// not answered, oldest first. [`AnswerStart`](coordinator::AnswerStart)
    /// answers one.
    pub asks: Arc<[coordinator::AskedStart]>,
    /// The coordinator, once the project has one.
    /// [`OpenCoordinator`](coordinator::OpenCoordinator) begins with it.
    pub coordinator: Option<coordinator::CoordinatorView>,
    /// Whether the person [stopped everything](coordinator::StopAll), so
    /// that the coordinator starts nothing.
    pub is_stopped: bool,
}

/// A folder of a project, at one moment.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct FolderView {
    /// Its whole path.
    pub path: PathBuf,
    /// Why no task begins in it, when it was last looked at.
    pub trouble: Option<FolderTrouble>,
    /// Why agents work in the folder itself and not in worktrees, once that
    /// is known. `None` too when the project says that they do.
    pub no_worktrees: Option<NotMade>,
}

/// What a task or a project used so far, and what it may use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Spending {
    /// What it cost, in micro-USD, as far as there are prices.
    pub microusd: u64,
    /// The tokens it used, sent and received.
    pub tokens: u64,
    /// Whether some of the tokens have no price, so that the figure in
    /// dollars leaves them out.
    pub is_unpriced: bool,
    /// Whether some of it is an estimate, because a provider didn't say.
    pub is_estimated: bool,
    /// What it may use.
    pub budget: Allowance,
}

impl Spending {
    pub(super) const fn new(used: &Used, budget: Allowance) -> Self {
        Self {
            microusd: used.microusd,
            tokens: used.tokens,
            is_unpriced: used.is_unpriced,
            is_estimated: used.is_estimated,
            budget,
        }
    }

    /// Whether nothing is left of the budget.
    #[must_use]
    pub fn is_used_up(&self) -> bool {
        let is_over = |most: Option<u64>, used| most.is_some_and(|most| used >= most);
        is_over(self.budget.microusd, self.microusd) || is_over(self.budget.tokens, self.tokens)
    }
}

impl ProjectView {
    /// The task with this number.
    #[must_use]
    pub fn task(&self, number: u32) -> Option<&TaskView> {
        self.tasks.iter().find(|view| view.task.number == number)
    }

    /// The task that has to be decided about before the change of `task` can
    /// be merged, because `task` began with the change of that one. `None`
    /// for one that began with the person's files, and once the other was
    /// merged.
    #[must_use]
    pub fn comes_after(&self, task: &Task) -> Option<&TaskView> {
        let mut from = task.from_task;
        while let Some(view) = from.and_then(|from| self.task(from)) {
            match &view.task.stage {
                TaskStage::Merged { .. } => return None,
                // What it had of another one is left.
                stage if stage.is_over() => {
                    let before = |from: &u32| *from < view.task.number;
                    from = view.task.from_task.filter(before);
                }
                _ => return Some(view),
            }
        }
        None
    }

    /// The tasks whose changes [come after](Self::comes_after) that of the
    /// task with this number. When that one is thrown away or kept as a
    /// branch, each of them has its work as well from then on. Say so before
    /// the person decides.
    pub fn come_after(&self, number: u32) -> impl Iterator<Item = &TaskView> {
        let tasks = self.tasks.iter().filter(|one| one.task.is_unmerged());
        tasks.filter(move |one| {
            let first = self.comes_after(&one.task);
            first.is_some_and(|first| first.task.number == number)
        })
    }

    /// The tasks that broke off and wait for the person's word, each with
    /// why it did not go on by itself. Ask about all of them in one question.
    pub fn waiting_to_go_on(&self) -> impl Iterator<Item = (&TaskView, &WhyNot)> {
        let tasks = self.tasks.iter().filter(|one| {
            let task = &one.task;
            one.now == TaskNow::AtRest
                && task.stage == TaskStage::BrokenOff
                // One of an older version doesn't say, and is an old story.
                && (task.ended_by.is_some() || one.was_tried())
                && !task.put_off
        });
        tasks.filter_map(|one| Some((one, one.why_not.as_ref()?)))
    }

    /// The tasks that went on by themselves after their program died, and are
    /// still at it. Say so in a line.
    pub fn went_on(&self) -> impl Iterator<Item = &TaskView> {
        self.tasks.iter().filter(|one| {
            let is_busy = one.now.is_at_work() || one.task.stage == TaskStage::Working;
            one.task.went_on && is_busy && one.now != TaskNow::Elsewhere
        })
    }

    /// The folder at `path` as the project names it, or its first one. `None`
    /// for one that the project has no more.
    #[must_use]
    pub fn folder(&self, path: Option<&Path>) -> Option<&FolderView> {
        let mut folders = self.folders.iter();
        folders.find(|folder| path.is_none_or(|path| folder.path == path))
    }

    /// The tasks that something is still to become of. While there are any,
    /// the project's file [stays](crate::projects::ProjectChangeError::HasTasks).
    #[must_use]
    pub fn unfinished(&self) -> UnfinishedTasks {
        let mut unfinished = UnfinishedTasks {
            unreadable: self.unreadable.len(),
            ..UnfinishedTasks::default()
        };
        for one in self.tasks.iter() {
            unfinished.add(&one.task);
        }
        unfinished
    }

    /// Whether something goes on here without the person: an agent works or
    /// begins as soon as there is a place, or the coordinator answers, or is
    /// about to hear of an answer.
    ///
    /// What waits for the person counts too while somebody is there to
    /// answer it. A front end where nobody is, such as a script's, waits
    /// until this is over. A task that waits for the project's budget is not
    /// under way.
    #[must_use]
    pub fn is_under_way(&self) -> bool {
        let is_busy = |now: &TaskNow| {
            now.is_at_work()
                || matches!(now, TaskNow::Stopping)
                || matches!(now, TaskNow::Queued(why) if *why != QueuedFor::Budget)
        };
        // Its answer is on its way to the task's file.
        let is_ending =
            |one: &TaskView| one.now == TaskNow::Open && one.task.stage == TaskStage::Working;
        let answers = |own: &coordinator::CoordinatorView| {
            let turn = |runs: &TaskRuns| runs.session.view().turn.is_some();
            is_busy(&own.now) || own.goes_on || own.runs.as_ref().is_some_and(turn)
        };
        let mut tasks = self.tasks.iter();
        tasks.any(|one| is_busy(&one.now) || is_ending(one))
            || self.coordinator.as_ref().is_some_and(answers)
    }
}

/// A task, at one moment.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct TaskView {
    /// What is kept of it.
    pub task: Arc<Task>,
    /// What it does.
    pub now: TaskNow,
    /// Its chat and its runtime, while they are open here.
    pub runs: Option<TaskRuns>,
    /// Whether its chat was deleted. What it changed can still be looked at
    /// and merged.
    pub chat_is_gone: bool,
    /// What it used, and what it may.
    pub spending: Spending,
    /// How much of that the [second agent](TaskCheck::by_agent) used that
    /// checks its work. It has no limit of its own.
    pub spent_on_checks: Spending,
    /// Why it doesn't go on by itself, for one that broke off, and why it
    /// didn't when the person [said](StartTask) that it should.
    pub why_not: Option<WhyNot>,
}

impl TaskView {
    /// Whether it was to go on and could not.
    fn was_tried(&self) -> bool {
        matches!(self.why_not, Some(WhyNot::Trouble(_)))
    }
}

/// Why a task that broke off doesn't go on by itself.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WhyNot {
    /// The person left while it was at work.
    TheyLeft,
    /// It went on by itself before, and its program died again.
    WentOnBefore,
    /// The project says that its coordinator asks each time.
    EachTime,
    /// The project has no budget, and the agent's model is not on this
    /// machine.
    NoBudget,
    /// The budget of the task or of the project is used up. The person raises
    /// it first.
    UsedUp,
    /// It can't go on as it was.
    Trouble(Box<TaskError>),
}

impl fmt::Display for WhyNot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TheyLeft => f.write_str("the user left while it was at work"),
            Self::WentOnBefore => {
                f.write_str("it went on by itself before, and the program ended again")
            }
            Self::EachTime => f.write_str("the project's settings say to ask each time"),
            Self::NoBudget => f.write_str("the project has no budget"),
            Self::UsedUp => f.write_str("the budget is used up"),
            Self::Trouble(why) => why.fmt(f),
        }
    }
}

/// What a task does at this moment.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TaskNow {
    /// Nothing, and its chat is not open. [`Task::stage`] says how far it
    /// is.
    AtRest,
    /// It begins as soon as it can.
    Queued(QueuedFor),
    /// Its worktree is made and its runtime starts.
    Starting,
    /// Its agent works.
    Working,
    /// Its agent has answered, and its work is being checked.
    Checking(CheckStep),
    /// Its agent waits for the person's answers to so many questions. They
    /// are in the task's chat.
    Asks(usize),
    /// Its chat is open, and its agent has nothing to do.
    Open,
    /// It is being stopped, merged, or taken away.
    Stopping,
    /// Another program has it.
    Elsewhere,
}

impl TaskNow {
    /// Whether it takes one of the places for tasks at work.
    #[must_use]
    pub const fn is_at_work(&self) -> bool {
        matches!(
            self,
            Self::Starting | Self::Working | Self::Checking(_) | Self::Asks(_)
        )
    }
}

/// What a task waits for before it begins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum QueuedFor {
    /// As many tasks are at work as may be.
    Place,
    /// The model on this machine answers one task at a time, unless the
    /// project says how many tasks may be at work.
    Model,
    /// The task with this number works in the same files.
    Files(u32),
    /// The project's budget is used up.
    Budget,
}

/// What the person decided about a task.
///
/// The change is the one they looked at with [`LookAtTask`]. When the agent
/// changed something since, nothing happens, and they look again.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Settle {
    /// The change goes to their folder.
    Merge {
        /// What they looked at.
        change: ChangeId,
        /// The branch they were told it goes to.
        onto: String,
        /// Whether it is committed there.
        how: MergeAs,
    },
    /// The change becomes a branch, for later.
    KeepAsBranch {
        /// What they looked at.
        change: ChangeId,
        /// The new branch.
        branch: String,
        /// The message of its commit.
        message: String,
    },
    /// The change is gone for good.
    ThrowAway {
        /// What they looked at. `None` where [`LookAtTask`] can't tell what
        /// there is, and for a task without a worktree.
        change: Option<ChangeId>,
    },
    /// There is nothing to merge. Refused with [`TaskError::HasChange`]
    /// where there is. Files that git [ignores](crate::worktrees::Change::ignored)
    /// are no change, and go: name them to the person first.
    Close,
}

/// Why something was not done with a task.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TaskError {
    /// The project has no task with this number.
    NoSuchTask,
    /// The project names no folder.
    NoFolder,
    /// The project has no such folder.
    NotItsFolder {
        /// The one that was asked for.
        folder: PathBuf,
    },
    /// Nothing begins in this folder of the project.
    FolderUnusable(FolderUnusable),
    /// It can't begin with the change of this task.
    NotFromTask {
        /// The task's number.
        task: u32,
        /// Why not.
        why: NotFromTask,
    },
    /// There is no agent of this name that may be used, or it is not on the
    /// project's team.
    NoAgent {
        /// The name.
        name: String,
    },
    /// The configuration has no provider of this name.
    NoProvider {
        /// The name.
        name: String,
    },
    /// The provider is not among those that may see the project.
    MayNotSee {
        /// Its name.
        provider: String,
    },
    /// The provider has no price, and there is a budget in dollars alone,
    /// which would not see what it costs.
    NoPrice {
        /// Its name.
        provider: String,
    },
    /// There is a budget, and the application counts no usage.
    NobodyCounts,
    /// The chat would go to somebody new. Ask the person, and say
    /// [`agreed`](OpenTask::agreed) when they do.
    NewPlace(Box<NewPlace>),
    /// Another program has the task open.
    OpenElsewhere,
    /// Its chat is open in this program as a chat of its own.
    ChatOpenHere,
    /// Its chat was deleted.
    ChatGone,
    /// Its chat could not be opened.
    ChatNotOpened {
        /// Why.
        why: String,
    },
    /// There is nothing to begin: its chat began already. Send
    /// [`FollowUp`].
    HasBegun,
    /// It is being stopped just now.
    Stopping,
    /// The person is done with it.
    IsOver,
    /// It has no worktree, so there is no change to look at.
    NoWorktree,
    /// No worktree could be made.
    NotMade(NotMade),
    /// The agent could not be started.
    NotStarted {
        /// Why.
        why: String,
    },
    /// The worktree could not be used.
    Worktree(WorktreeError),
    /// The change was not merged.
    NotMerged(NotMerged),
    /// The change did not become a branch.
    NotABranch(NotKept),
    /// The change was not fitted to the branch, or the one before was not put
    /// back.
    NotFitted(NotFitted),
    /// It can't be closed, because it has a change that nobody decided
    /// about.
    HasChange,
    /// The chat didn't take the message.
    NotSaid {
        /// Why.
        why: String,
    },
    /// A newer version wrote the task's file.
    NotReadable {
        /// What this one can't read.
        why: String,
    },
    /// The task's file could not be written.
    NotKept {
        /// Why.
        why: String,
    },
    /// To the coordinator: the person [stopped
    /// everything](coordinator::StopAll) and has not written since.
    AllStopped,
    /// The budget of the task or of the project is used up.
    UsedUp,
    /// It doesn't go on by itself: somebody took its worktree's files away.
    LostFiles,
    /// It doesn't go on by itself: another model would answer.
    OtherModel {
        /// The one it was at work on.
        was: String,
        /// The one that would answer now.
        now: String,
    },
    /// To the coordinator: the person stopped this task and has not written
    /// since.
    PersonStoppedIt,
    /// The agent is at it, or is about to begin.
    AtWork,
    /// Nothing checks its work: the project names no command for its folder,
    /// or it changes no files.
    NoCheck,
    /// Its agent has not answered, so there is nothing to check yet.
    NotAnswered,
    /// To the coordinator: the person was asked and said no.
    SaidNo {
        /// What they wrote with it.
        words: Option<String>,
    },
    /// To the coordinator: the person would have to be asked, and nobody is
    /// there to answer.
    NobodyToAsk {
        /// Why they would.
        why: coordinator::WhyAsked,
    },
}

impl fmt::Display for TaskError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoSuchTask => f.write_str("the project has no such task"),
            Self::NoFolder => f.write_str("the project names no folder to work in"),
            Self::NotItsFolder { folder } => {
                write!(f, "{} is no folder of this project", folder.display())
            }
            Self::FolderUnusable(folder) => folder.fmt(f),
            Self::NotFromTask { task, why } => {
                write!(f, "a task can't start from task {task}: {why}")
            }
            Self::NoAgent { name } => {
                write!(f, "no agent '{name}' may work on this project")
            }
            Self::NoProvider { name } => write!(f, "no provider is named '{name}'"),
            Self::MayNotSee { provider } => write!(
                f,
                "the provider '{provider}' is not among those that may see this project"
            ),
            Self::NoPrice { provider } => write!(
                f,
                "the provider '{provider}' has no price, so a budget in dollars would not see \
                 what it costs: give it a price, or set the budget in tokens too"
            ),
            Self::NobodyCounts => {
                f.write_str("there is a budget, and this program doesn't count what is used")
            }
            Self::NewPlace(_) => {
                f.write_str("the task's chat would be sent to a provider that has not seen it")
            }
            Self::OpenElsewhere => f.write_str("another program has the task open"),
            Self::ChatOpenHere => f.write_str("the task's chat is open as a chat of its own"),
            Self::ChatGone => f.write_str("the task's chat was deleted"),
            Self::ChatNotOpened { why } => write!(f, "the task's chat was not opened: {why}"),
            Self::HasBegun => f.write_str("the task has begun already"),
            Self::Stopping => f.write_str("the task is being stopped"),
            Self::IsOver => f.write_str("the task is over"),
            Self::NoWorktree => f.write_str("the task has no worktree of its own"),
            Self::NotMade(why) => why.fmt(f),
            Self::NotStarted { why } => write!(f, "the agent could not start: {why}"),
            Self::Worktree(why) => why.fmt(f),
            Self::NotMerged(why) => why.fmt(f),
            Self::NotABranch(why) => why.fmt(f),
            Self::NotFitted(why) => why.fmt(f),
            Self::HasChange => {
                f.write_str("the task has a change that was not merged, kept or thrown away")
            }
            Self::NotSaid { why } => write!(f, "the agent was not told: {why}"),
            Self::NotReadable { why } => write!(
                f,
                "the task's file can't be read, and stays as it is: {why}"
            ),
            Self::NotKept { why } => write!(f, "the task's file was not written: {why}"),
            Self::AllStopped => f.write_str(
                "the user stopped everything in this project, and nothing starts until they \
                 write again",
            ),
            Self::UsedUp => f.write_str("the budget is used up, and only the user can raise it"),
            Self::LostFiles => f.write_str(
                "the files of its worktree were taken away, and are as they were last seen",
            ),
            Self::OtherModel { was, now } => {
                write!(f, "it worked on {was}, and now {now} would answer")
            }
            Self::PersonStoppedIt => f.write_str(
                "the user stopped this task, and it stays stopped until they write again",
            ),
            Self::AtWork => f.write_str("the task's agent is still at work"),
            Self::NoCheck => f.write_str("nothing checks the work of this task"),
            Self::NotAnswered => f.write_str("the task's agent has not answered yet"),
            Self::SaidNo { words: None } => f.write_str("the user said no to it"),
            Self::SaidNo { words: Some(words) } => {
                write!(f, "the user said no to it, and wrote: {words}")
            }
            Self::NobodyToAsk { why } => {
                write!(f, "{WOULD_BE_ASKED}, and nobody is there: {why}")
            }
        }
    }
}

impl std::error::Error for TaskError {}

/// Where tasks are kept unless somebody says otherwise: `tasks` in
/// acton-ai's data folder. `None` on a system that names no such folder.
#[must_use]
pub fn default_place() -> Option<PathBuf> {
    dirs::data_dir().map(|data| data.join("acton-ai").join("tasks"))
}

/// The file with the chats of the tasks that are kept in `tasks`, for the
/// [`MemoryStore`](crate::memory::MemoryStore) of [`WorkConfig::new`].
///
/// A task can go on in any program of the person's, so its chat can't be
/// among the chats that one of them has for itself.
#[must_use]
pub fn chats_of(tasks: &Path) -> PathBuf {
    tasks.join("chats.db")
}
