//! Tasks that begin with what another task changed, before anybody merged
//! that: to check it, or to go on with it.

use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use acton_reactive::prelude::*;

use super::actor::no_answer;
use super::earlier::READ_EARLIER_CHANGE_TOOL;
use super::files::ReadTasks;
use super::runs::GIT_LIMIT;
use super::task::{Task, TaskStage};
use super::{TaskError, WorkConfig};
use crate::projects::ProjectFile;
use crate::types::WorktreeId;
use crate::worktrees::{Change, MakeWorktreeFrom, NotFitted, NotMerged, Worktree};

/// The most files that an agent is told the names of.
const MOST_NAMED: usize = 60;

/// Why a task can't begin with the change of another one.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum NotFromTask {
    /// There is no such task.
    NoSuchTask,
    /// Its agent works on it, or another program has it open.
    AtWork,
    /// The person has decided about it.
    IsOver,
    /// It has no change in a copy of the files: it only reads, has not begun,
    /// or works in the project's folder itself.
    NoChange,
    /// It works in another folder.
    OtherFolder {
        /// That folder.
        folder: PathBuf,
    },
}

impl fmt::Display for NotFromTask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoSuchTask => f.write_str("the project has no such task"),
            Self::AtWork => f.write_str("it is still at work"),
            Self::IsOver => f.write_str("the user has decided about it already"),
            Self::NoChange => f.write_str("it has no change in a copy of its own"),
            Self::OtherFolder { folder } => {
                write!(
                    f,
                    "it works in {}, and the two have to work in the same folder",
                    folder.display()
                )
            }
        }
    }
}

/// What a task begins with from another one.
#[derive(Clone, Debug)]
pub(super) struct Source {
    number: u32,
    folder: PathBuf,
    worktree: WorktreeId,
    worktrees: ActorHandle,
}

impl Source {
    /// The task with this number, as its file says it is.
    pub(super) async fn found(
        files: &ActorHandle,
        worktrees: &ActorHandle,
        number: u32,
    ) -> Result<Self, TaskError> {
        let list = files.ask(ReadTasks).await;
        let list = list.map_err(|error| no_answer(&error))?.result?;
        let task = list.tasks.iter().find(|task| task.number == number);
        Self::of(task, worktrees).map_err(|why| TaskError::NotFromTask { task: number, why })
    }

    pub(super) fn of(task: Option<&Task>, worktrees: &ActorHandle) -> Result<Self, NotFromTask> {
        let task = task.ok_or(NotFromTask::NoSuchTask)?;
        match &task.stage {
            TaskStage::Working => return Err(NotFromTask::AtWork),
            stage if stage.is_over() => return Err(NotFromTask::IsOver),
            _ => {}
        }
        let worktree = task.worktree.clone().filter(|_| task.writes);
        Ok(Self {
            number: task.number,
            folder: task.folder.clone(),
            worktree: worktree.ok_or(NotFromTask::NoChange)?,
            worktrees: worktrees.clone(),
        })
    }

    /// Makes the worktree of `task` with what is in this one's now.
    pub(super) async fn worktree_for(&self, task: &Task) -> Result<Worktree, TaskError> {
        let make = MakeWorktreeFrom {
            made_for: task.id.to_string(),
            from: self.worktree.clone(),
            only_reads: !task.writes,
        };
        let made = self.worktrees.ask_with_timeout(make, GIT_LIMIT).await;
        let made = made.map_err(|error| no_answer(&error))?;
        made.result.map_err(TaskError::NotMade)
    }
}

impl WorkConfig {
    /// The folder of a task for which `said` was asked and that begins `from`
    /// another one.
    pub(super) async fn folder_from(
        &self,
        project: &ProjectFile,
        said: Option<PathBuf>,
        from: Option<&Source>,
    ) -> Result<PathBuf, TaskError> {
        let Some(from) = from else {
            return self.folder_for(project, said).await;
        };
        let said = said.unwrap_or_else(|| from.folder.clone());
        let folder = self.folder_for(project, Some(said)).await?;
        if folder != from.folder {
            let why = NotFromTask::OtherFolder {
                folder: from.folder.clone(),
            };
            let task = from.number;
            return Err(TaskError::NotFromTask { task, why });
        }
        Ok(folder)
    }
}

/// The numbers of the tasks by their ids. A worktree is made for an id, and a
/// person knows the number.
#[derive(Clone, Debug)]
pub(super) struct Numbers(HashMap<String, u32>);

impl Numbers {
    pub(super) fn of<'a>(tasks: impl Iterator<Item = &'a Task>) -> Self {
        Self(
            tasks
                .map(|task| (task.id.to_string(), task.number))
                .collect(),
        )
    }

    fn name(&self, made_for: &mut String) {
        if let Some(number) = self.0.get(made_for) {
            *made_for = format!("task {number}");
        }
    }

    pub(super) fn in_change(&self, mut change: Arc<Change>) -> Arc<Change> {
        if change.after.is_none() && change.brings.is_empty() {
            return change;
        }
        let told = Arc::make_mut(&mut change);
        if let Some(after) = &mut told.after {
            self.name(&mut after.made_for);
        }
        for brought in &mut told.brings {
            self.name(&mut brought.made_for);
        }
        if let Err(NotMerged::ComesAfter { made_for }) = &mut told.fits {
            self.name(made_for);
        }
        change
    }

    pub(super) fn in_error(&self, mut why: TaskError) -> TaskError {
        if let TaskError::NotMerged(NotMerged::ComesAfter { made_for })
        | TaskError::NotFitted(NotFitted::NotNow(NotMerged::ComesAfter { made_for })) = &mut why
        {
            self.name(made_for);
        }
        why
    }
}

/// What the agent of a task is told that began from the one with the number
/// `from`, in which the files `with` differ.
pub(super) fn told(from: u32, with: &[PathBuf], writes: bool) -> String {
    let mut says = format!(
        "\n\nThe files in your folder are as task {from} left them, which is another agent's. The \
         user has not merged what it changed."
    );
    if with.is_empty() {
        says.push_str(" It changed no files.");
    } else {
        says.push_str(" It changed these files:\n\n");
        // Another agent gave them their names.
        let names = with.iter().take(MOST_NAMED);
        names.for_each(|name| says.push_str(&format!("- {name:?}\n")));
        if let Some(more) = with.len().checked_sub(MOST_NAMED).filter(|more| *more > 0) {
            says.push_str(&format!("- and {more} more\n"));
        }
    }
    if !with.is_empty() {
        says.push_str(&format!(
            "\n`{READ_EARLIER_CHANGE_TOOL}` shows its change line by line."
        ));
    }
    if !writes && !with.is_empty() {
        says.push_str(
            " Look at every file that it changed, also at those that you are not asked about, and \
             name what does not belong into the change, such as a file left over from a test.",
        );
    }
    if writes {
        says.push_str(" Your change is kept apart from it, and is merged after it.");
    }
    says
}
