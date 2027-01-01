//! What is known of a task: the part that is kept in its file.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize};

use crate::accounting::{Allowance, SpendCarried};
use crate::types::{ConversationId, ProjectTaskId, WorktreeId};

/// The most characters of a title that is made of what was asked.
const MOST_IN_A_TITLE: usize = 80;

/// The most characters of the first line of a commit message.
const MOST_IN_A_SUBJECT: usize = 72;

/// What the project's coordinator has for a number. It is kept like a task,
/// and is none: tasks are counted from 1.
pub(super) const COORDINATOR: u32 = 0;

/// Work in a project that was handed to an agent.
///
/// One task is one saved chat, and a worktree when it changes files.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Task {
    /// Which one it is, wherever it is written down.
    pub id: ProjectTaskId,
    /// What a person calls it by. Each project counts its own.
    pub number: u32,
    /// What it is about, in a line.
    pub title: String,
    /// What was asked, without the keys and tokens that were in it.
    pub words: String,
    /// The agent it was handed to. `None` for one without a role.
    pub agent: Option<String>,
    /// Who handed it out.
    #[serde(default, skip_serializing_if = "HandedOutBy::is_the_person")]
    pub by: HandedOutBy,
    /// The provider that it began on.
    pub provider: String,
    /// Whether it may change files.
    pub writes: bool,
    /// The project's folder.
    pub folder: PathBuf,
    /// The task whose change it [began with](super::HandOut::from_task). A
    /// version that knows nothing of this leaves the task's file as it is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from_task: Option<u32>,
    /// The worktree it works in. `None` before it begins, where there are no
    /// worktrees, and for one that only reads, unless it began from another
    /// task.
    pub worktree: Option<WorktreeId>,
    /// The name its chat is saved under.
    pub chat: String,
    /// The chat, once it began.
    pub conversation: Option<ConversationId>,
    /// What it may use. `None` for what the project gives each task.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<Allowance>,
    /// What its agent used so far, by provider. While it works, a program
    /// adds to this every few seconds.
    #[serde(default, skip_serializing_if = "SpendCarried::is_empty")]
    pub spent: SpendCarried,
    /// When it was handed out, in seconds since 1970.
    pub(super) made_at: u64,
    /// How far it is.
    pub stage: TaskStage,
    /// How far it is once its worktree is gone. The person's decision is
    /// noted here before it is carried out, because the program can be killed
    /// between that and the note that it was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) ends_as: Option<TaskStage>,
    /// What the project's coordinator was told last of each task, by number.
    /// Only the coordinator's own file has this.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub(super) knows: BTreeMap<u32, String>,
    /// How often its file was changed.
    pub(super) revision: u32,
}

/// Who handed a task out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum HandedOutBy {
    /// The person.
    #[default]
    ThePerson,
    /// The project's [coordinator](super::coordinator), a model.
    TheCoordinator,
}

impl HandedOutBy {
    #[allow(clippy::trivially_copy_pass_by_ref)] // serde passes it so
    const fn is_the_person(&self) -> bool {
        matches!(self, Self::ThePerson)
    }
}

/// How far a task is, as its file says.
///
/// What it does at this moment is [`TaskNow`](super::TaskNow).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
#[non_exhaustive]
pub enum TaskStage {
    /// It was handed out and has not begun.
    Waiting,
    /// An agent works on it.
    Working,
    /// The person stopped it.
    Stopped,
    /// Its program ended while an agent worked on it.
    BrokenOff,
    /// It could not begin, or its last answer failed.
    Failed {
        /// Why.
        why: String,
    },
    /// The agent answered.
    Answered {
        /// The end of what it said.
        said: String,
    },
    /// The person merged its change.
    Merged {
        /// The branch it is on.
        branch: String,
        /// The commit. `None` when the change was left uncommitted, and when
        /// the program was killed before it could note which one it is.
        commit: Option<String>,
    },
    /// The person kept its change as a branch.
    Kept {
        /// The branch.
        branch: String,
    },
    /// The person threw its change away.
    ThrownAway,
    /// The person closed it, and there was no change.
    Closed,
    /// The person closed it when its worktree was gone already. What became
    /// of its change isn't known: say so.
    WorktreeGone,
}

impl Task {
    /// When it was handed out.
    #[must_use]
    pub fn made_at(&self) -> SystemTime {
        SystemTime::UNIX_EPOCH + Duration::from_secs(self.made_at)
    }

    /// Whether it has a copy of the files, and the person has not decided yet
    /// what becomes of what it changed there.
    pub(super) const fn is_unmerged(&self) -> bool {
        self.writes && self.worktree.is_some() && !self.stage.is_over()
    }

    /// Whether it works in the project's folder itself where that has no
    /// worktrees.
    pub(super) const fn may_work_in_the_folder(&self) -> bool {
        self.worktree.is_none() && self.from_task.is_none()
    }

    /// What the commit of its change says, unless the person writes something
    /// else: its title in a line of a commit's usual length, and below that
    /// what was asked, where that says more.
    #[must_use]
    pub fn commit_message(&self) -> String {
        let asked = self.words.trim();
        // One that was cut goes on below.
        let title = self.title.trim_end_matches('…').trim_end();
        let subject = cut_between_words(title, MOST_IN_A_SUBJECT);
        let rest = match asked.split_once('\n') {
            Some((first, rest)) if first.trim_end() == subject => rest.trim(),
            None if asked == subject => "",
            _ => asked,
        };
        match rest {
            "" => subject.to_string(),
            rest => format!("{subject}\n\n{rest}"),
        }
    }
}

impl TaskStage {
    /// Whether the person is done with the task. Nothing changes it any
    /// more.
    #[must_use]
    pub const fn is_over(&self) -> bool {
        matches!(
            self,
            Self::Merged { .. }
                | Self::Kept { .. }
                | Self::ThrownAway
                | Self::Closed
                | Self::WorktreeGone
        )
    }
}

/// A title for what was asked: its first line, cut between two words.
pub(super) fn title_of(words: &str) -> String {
    let line = words.lines().map(str::trim).find(|line| !line.is_empty());
    let line = line.unwrap_or_default();
    match cut_between_words(line, MOST_IN_A_TITLE) {
        whole if whole == line => whole.to_string(),
        cut => format!("{cut}…"),
    }
}

/// As much of `line` as `most` characters hold, cut between two words.
fn cut_between_words(line: &str, most: usize) -> &str {
    let Some((end, next)) = line.char_indices().nth(most) else {
        return line;
    };
    let cut = &line[..end];
    if next == ' ' {
        return cut.trim_end();
    }
    cut.rsplit_once(' ')
        .map_or(cut, |(whole, _)| whole)
        .trim_end()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_title_is_the_first_line_of_what_was_asked() {
        assert_eq!(
            title_of("\n  Add percentiles.\nMind the API."),
            "Add percentiles."
        );
        let long = title_of(&"percentiles ".repeat(20));
        assert!(long.ends_with("percentiles…") && long.chars().count() <= MOST_IN_A_TITLE + 1);
        assert_eq!(title_of(" "), "");
    }

    #[test]
    fn a_commit_says_all_that_was_asked() {
        let task = super::super::files::tests::a_task;
        let short = task("Add milk");
        assert_eq!(short.commit_message(), "Add milk");
        let more = task("Add milk\n\nMind the price.\nAsk nobody.");
        assert_eq!(
            more.commit_message(),
            "Add milk\n\nMind the price.\nAsk nobody."
        );

        let long = "Add a percentile function to the statistics module, with tests for an empty \
                    list and for one number.";
        let message = task(long).commit_message();
        let (subject, body) = message.split_once("\n\n").expect("there is more");
        assert_eq!(
            subject,
            "Add a percentile function to the statistics module, with tests for an"
        );
        assert_eq!(body, long);

        // The person's own name for it leads, and what was asked is there.
        let renamed = Task {
            title: "Percentiles".to_string(),
            ..task("Add milk")
        };
        assert_eq!(renamed.commit_message(), "Percentiles\n\nAdd milk");
    }
}
