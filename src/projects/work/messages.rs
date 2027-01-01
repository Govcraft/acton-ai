//! What a front end says to a [`ProjectWork`](super::ProjectWork), and what
//! it hears.

use std::path::PathBuf;
use std::sync::Arc;

use acton_reactive::prelude::*;
use tokio::sync::watch;

use super::{ProjectView, Settle, Task, TaskCheck, TaskError, TaskRuns};
use crate::accounting::Allowance;
use crate::agreements::Answer;
use crate::types::ChangeId;
use crate::worktrees::{Change, FileDiff};

/// Asks for the tasks as their files are now, with what other programs did.
///
/// Nobody watches the files. Ask when the person comes back to the project.
/// What an agent of a program that ended was working on is then
/// [broken off](super::task::TaskStage::BrokenOff).
#[acton_message]
pub struct LookAtTasks;

/// Reply to [`LookAtTasks`].
#[acton_message]
pub struct TasksLooked {
    /// The project as it is now, or why its files could not be read.
    pub result: Result<ProjectView, TaskError>,
}

impl Request for LookAtTasks {
    type Response = TasksLooked;
}

/// Asks for the view that follows the project.
#[acton_message]
pub struct WatchTasks;

/// Reply to [`WatchTasks`].
#[acton_message]
pub struct WatchingTasks {
    /// Everything there is to draw, as it is at each moment.
    pub view: watch::Receiver<ProjectView>,
}

impl Request for WatchTasks {
    type Response = WatchingTasks;
}

/// Hands work to an agent. It begins as soon as there is a place for it.
#[acton_message]
pub struct HandOut {
    /// Who does it, by name. `None` for an agent without a role, on the
    /// configuration's default model.
    pub agent: Option<String>,
    /// What is to be done.
    pub words: String,
    /// What the task is called: what its change does, in a few words. `None`
    /// for the first line of `words`. The commit of the change begins with
    /// it.
    pub title: Option<String>,
    /// Whether it may change files.
    pub writes: bool,
    /// The folder of the project that it works in, by its path or by its
    /// name, where only one is called so. `None` for the first. It reads the
    /// others and changes nothing there.
    pub folder: Option<PathBuf>,
    /// The task whose change it begins with, by number, while nobody has
    /// merged that. So an agent can check what another one did, or go on with
    /// it.
    ///
    /// It gets a copy of the files as that task has them now, also when it
    /// only reads. That task must have a worktree and not be at work, and
    /// this one works in the same folder. Its change is what it did itself,
    /// and can be merged once the other is:
    /// [`ProjectView::comes_after`](super::ProjectView::comes_after).
    pub from_task: Option<u32>,
    /// What it may use. `None` for what the project gives each task.
    pub budget: Option<Allowance>,
}

/// Reply to [`HandOut`].
#[acton_message]
pub struct HandedOut {
    /// The task, or why there is none.
    pub result: Result<Task, TaskError>,
}

impl Request for HandOut {
    type Response = HandedOut;
}

/// Begins a task that waits since an earlier run, or that could not begin.
/// Has one that was stopped, failed or broke off go on where it was. Its agent
/// takes up what it was asked last, with the work that is there.
///
/// The task waits for its place like any other. When it can't go on,
/// [`TaskView::why_not`](super::TaskView::why_not) says so.
#[acton_message]
pub struct StartTask {
    /// Its number.
    pub number: u32,
}

/// Checks the work of a task that has answered once more, as when the person
/// [agreed](AnswerCheck) to the command since. Its chat is opened for that.
///
/// The reply is a [`TaskOpened`]. What comes of it is in [`Task::check`]. An agent goes back to work for it
/// as it does after its own answer.
#[acton_message]
pub struct CheckTask {
    /// Its number.
    pub number: u32,
}

impl Request for CheckTask {
    type Response = TaskOpened;
}

/// Has the agent of a task fit its change to the person's branch, where the
/// two [clash](crate::worktrees::NotMerged::Clashes), so that it can be merged.
///
/// The task's worktree begins at the branch's last commit then, with git's
/// marks in the files that clash, and the agent is told to put them right. It
/// costs what an agent costs, so send it when the person presses a button and
/// never for a model. What the agent makes of it is another change with
/// another id: show it before it is merged. The one before can be
/// [put back](SwapTaskVersions).
///
/// Nothing was moved when this fails. The reply comes as soon as the agent is
/// told, and what clashed is in
/// [`Change::fitted`](crate::worktrees::Change::fitted).
#[acton_message]
pub struct FitTask {
    /// Its number.
    pub number: u32,
    /// The change that the person looked at.
    pub change: ChangeId,
    /// Whether the person agreed that its chat goes to somebody new, when
    /// they had to be asked.
    pub agreed: bool,
}

/// Reply to [`FitTask`].
#[acton_message]
pub struct TaskFitted {
    /// Why the change is as it was, if it is.
    /// [`NotFitted`](TaskError::NotFitted) when nothing clashes, or when
    /// something else has to be put right first, such as another task that
    /// has to be merged before. [`UsedUp`](TaskError::UsedUp) when an agent
    /// may use no more.
    pub result: Result<(), TaskError>,
}

impl Request for FitTask {
    type Response = TaskFitted;
}

/// Puts the change from before [`FitTask`] back in the task's worktree with
/// what came of its check, or the fitted one again. The one that is there now
/// stays in git, so this can be taken back.
///
/// Say before what goes: everything that the agent did since. It is only for
/// a task that has a
/// [change before](crate::worktrees::Change::has_other_version).
#[acton_message]
pub struct SwapTaskVersions {
    /// Its number.
    pub number: u32,
    /// The change that the person looked at, which goes.
    pub change: ChangeId,
    /// As for [`FitTask`].
    pub agreed: bool,
}

/// Reply to [`SwapTaskVersions`].
#[acton_message]
pub struct TaskVersionsSwapped {
    /// Why the change is as it was, if it is.
    pub result: Result<(), TaskError>,
}

impl Request for SwapTaskVersions {
    type Response = TaskVersionsSwapped;
}

/// The command that checks the work in a folder of the project.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct CheckCommand {
    /// The folder, by its whole path.
    pub folder: PathBuf,
    /// The command.
    pub command: String,
    /// What the person answered about it. `None` when they have to be asked.
    pub answer: Option<Answer>,
}

/// Asks for the commands that check the tasks' work.
#[acton_message]
pub struct LookAtChecks;

/// Reply to [`LookAtChecks`].
#[acton_message]
pub struct ChecksLooked {
    /// One for each folder that has one. None for a project without a check.
    pub result: Result<Vec<CheckCommand>, TaskError>,
}

impl Request for LookAtChecks {
    type Response = ChecksLooked;
}

/// Says whether a command may check the tasks' work. Show the person the
/// command and the folder first. Without a sandbox it runs with all of their
/// rights: say so.
///
/// It holds for this command in this folder. Another one is asked about anew.
/// Who typed the command into a form, or gave it on a command line, has
/// agreed to it: send this once the file is saved.
#[acton_message]
pub struct AnswerCheck {
    /// The folder, as [`CheckCommand::folder`] says it.
    pub folder: PathBuf,
    /// The command that the person was shown.
    pub command: String,
    /// What they said.
    pub answer: Answer,
}

/// Reply to [`AnswerCheck`].
#[acton_message]
pub struct CheckAnswered {
    /// Why it isn't kept, if it is not. [`TaskError::NoCheck`] when the
    /// project's file has another command by now.
    pub result: Result<(), TaskError>,
}

impl Request for AnswerCheck {
    type Response = CheckAnswered;
}

/// Runs a command once in a folder of the project as it is now, as it would
/// run there to check a task's work. So the person sees what it says before a
/// task is checked with it, and that it passes without anybody's change.
///
/// Nobody is asked about it: send it when they pressed a button beside the
/// command. The project's file need not have it. What it writes stays in the
/// folder, which is the person's own. It may run as long as a check, and
/// [`StopTrials`] stops it.
#[acton_message]
pub struct TryCheck {
    /// The folder, by its whole path.
    pub folder: PathBuf,
    /// The command.
    pub command: String,
}

/// Reply to [`TryCheck`].
#[acton_message]
pub struct CheckTried {
    /// What came of it, or [`TaskError::NotItsFolder`].
    pub result: Result<TaskCheck, TaskError>,
}

impl Request for TryCheck {
    type Response = CheckTried;
}

/// Stops every command that is being [tried](TryCheck). Their replies say
/// that they were stopped.
#[acton_message]
pub struct StopTrials;

/// Says that the person comes to work in the project, as when they open its
/// page or its chat. Don't send it for who only looks at a list.
///
/// A task that [broke off](super::TaskStage::BrokenOff) because its program
/// died goes on by itself from now on, where nobody would be asked before it
/// was started either: the project has a budget, or the agent's model is on
/// this machine, and the coordinator doesn't ask each time. It does so once.
/// The view says of each other one [why not](super::TaskView::why_not). Ask
/// the person about all of these together, and send [`StartTask`] or
/// [`PutOffTasks`] for what they say.
///
/// What they allowed in the program that died is forgotten, so a call that
/// needs their word asks again.
#[acton_message]
pub struct EnterProject;

/// Reply to [`EnterProject`]. The [`ProjectView`](super::ProjectView) has what
/// came of it.
#[acton_message]
pub struct ProjectEntered;

impl Request for EnterProject {
    type Response = ProjectEntered;
}

/// Leaves tasks that broke off as they are. The person isn't asked about them
/// again, and [`StartTask`] still has one go on.
#[acton_message]
pub struct PutOffTasks {
    /// Their numbers.
    pub tasks: Vec<u32>,
}

/// Reply to [`PutOffTasks`], once it is kept.
#[acton_message]
pub struct TasksPutOff;

impl Request for PutOffTasks {
    type Response = TasksPutOff;
}

/// Opens a task's chat, for the person to read and to write in.
///
/// It stays open until you [stop](StopTask) the task. One that nobody opened
/// like this closes by itself a few seconds after its agent has answered, so
/// that another program can merge it. Whatever comes for it then opens it
/// again.
#[acton_message]
pub struct OpenTask {
    /// Its number.
    pub number: u32,
    /// Whether the person agreed that the chat goes to the place that
    /// [`TaskError::NewPlace`] named.
    pub agreed: bool,
}

/// Reply to [`OpenTask`], once it is open.
#[acton_message]
pub struct TaskOpened {
    /// Its chat and its runtime.
    pub result: Result<TaskRuns, TaskError>,
}

impl Request for OpenTask {
    type Response = TaskOpened;
}

/// Tells a task's agent something more. A task that is not open is opened
/// for it, whatever else is at work: the person asked for it now.
#[acton_message]
pub struct FollowUp {
    /// Its number.
    pub number: u32,
    /// What the person says.
    pub words: String,
    /// As [`OpenTask::agreed`].
    pub agreed: bool,
}

/// Reply to [`FollowUp`].
#[acton_message]
pub struct FollowedUp {
    /// Why the agent wasn't told, if it wasn't.
    pub result: Result<(), TaskError>,
}

impl Request for FollowUp {
    type Response = FollowedUp;
}

/// Stops a task's agent and closes the task's chat. What it did stays, and
/// the task can go on later. One that waits for a place doesn't begin.
#[acton_message]
pub struct StopTask {
    /// Its number.
    pub number: u32,
}

/// Reply to [`StopTask`], [`StartTask`], [`SettleTask`], [`RenameTask`] and
/// [`SetTaskBudget`].
#[acton_message]
pub struct TaskSaid {
    /// The task as it is now, or why nothing was done.
    pub result: Result<Task, TaskError>,
}

impl Request for StopTask {
    type Response = TaskSaid;
}

impl Request for StartTask {
    type Response = TaskSaid;
}

/// Asks what a task changed. Its agent may still be at work.
#[acton_message]
pub struct LookAtTask {
    /// Its number.
    pub number: u32,
}

/// Reply to [`LookAtTask`].
#[acton_message]
pub struct TaskChangeLooked {
    /// The change.
    pub result: Result<Arc<Change>, TaskError>,
}

impl Request for LookAtTask {
    type Response = TaskChangeLooked;
}

/// Asks for the difference in one file of a change.
#[acton_message]
pub struct ReadTaskDiff {
    /// The task's number.
    pub number: u32,
    /// The change that the person looked at.
    pub change: ChangeId,
    /// The file.
    pub path: PathBuf,
}

/// Reply to [`ReadTaskDiff`].
#[acton_message]
pub struct TaskDiffRead {
    /// The difference.
    pub result: Result<FileDiff, TaskError>,
}

impl Request for ReadTaskDiff {
    type Response = TaskDiffRead;
}

/// Does with a task what the person decided. A task that is open is stopped
/// first, and stays stopped where the decision can't be carried out.
///
/// Send it when the person presses a button, and never for a model. Stopping
/// an agent and a step of git can take minutes, so give the answer that
/// long. The [`ProjectView`] shows what became of it too.
#[acton_message]
pub struct SettleTask {
    /// Its number.
    pub number: u32,
    /// What they decided.
    pub how: Settle,
}

impl Request for SettleTask {
    type Response = TaskSaid;
}

/// Gives a task another title.
#[acton_message]
pub struct RenameTask {
    /// Its number.
    pub number: u32,
    /// The title.
    pub title: String,
}

impl Request for RenameTask {
    type Response = TaskSaid;
}

/// Lets a task use more or less than before, from its next request on. What
/// waited for room goes on at once. A turn that failed for it goes on when
/// the agent is [told](FollowUp) to.
///
/// Send it for the person, and never for a model.
#[acton_message]
pub struct SetTaskBudget {
    /// Its number.
    pub number: u32,
    /// What it may use from its first request on. `None` for what the project
    /// gives each task.
    pub budget: Option<Allowance>,
}

impl Request for SetTaskBudget {
    type Response = TaskSaid;
}

/// Stops every task, as when the program ends. Those at work are then
/// [broken off](super::task::TaskStage::BrokenOff). Answered once all have let go.
#[acton_message]
pub struct LeaveProject;

/// Reply to [`LeaveProject`].
#[acton_message]
pub struct ProjectLeft;

impl Request for LeaveProject {
    type Response = ProjectLeft;
}
