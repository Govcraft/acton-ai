//! What is known of a task: the part that is kept in its file.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize};

use super::check::TaskCheck;
use crate::accounting::{Allowance, SpendCarried};
use crate::session::note::AnsweredBy;
use crate::types::{ConversationId, ProjectTaskId, ProjectVisitId, WorktreeId};
use crate::worktrees::Change;

/// The most characters of a title that is made of what was asked.
const MOST_IN_A_TITLE: usize = 80;

/// The most characters of the first line of a commit message.
const MOST_IN_A_SUBJECT: usize = 72;

/// The fewest characters of it, where it ends with a sentence or a clause: an
/// abbreviation ends none.
const FEWEST_IN_A_SUBJECT: usize = 20;

/// Words that a line which is cut doesn't end with.
const LEAVES_HANGING: [&str; 30] = [
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "in", "into", "is",
    "its", "no", "not", "of", "on", "or", "so", "than", "that", "the", "their", "to", "when",
    "where", "which", "with",
];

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
    /// What was said to its agent after that, in order, without keys and
    /// tokens either.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub later: Vec<String>,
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
    /// How much of that was used by the [second agent](TaskCheck::by_agent)
    /// that checks its work, all of its looks together.
    #[serde(default, skip_serializing_if = "SpendCarried::is_empty")]
    pub spent_on_checks: SpendCarried,
    /// When it was handed out, in seconds since 1970.
    pub(super) made_at: u64,
    /// How far it is.
    pub stage: TaskStage,
    /// How it came that it [broke off](TaskStage::BrokenOff). `None` for one
    /// that did not, and where that isn't known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended_by: Option<EndedBy>,
    /// Whether it [went on by itself](super::EnterProject) after its program
    /// died, and has not ended since. It does so once. After that the person
    /// is asked.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub went_on: bool,
    /// The model that took it up last. `None` before one did, and in the file
    /// of an earlier version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worked_with: Option<AnsweredBy>,
    /// Whether the person said that it stays broken off. They are not asked
    /// about it again.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub put_off: bool,
    /// What came of checking its work last. `None` while it was not checked. A
    /// version that knows nothing of this leaves the task's file as it is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check: Option<TaskCheck>,
    /// The same of the other version of its change, where it was
    /// [fitted to the branch](super::FitTask).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) other_check: Option<TaskCheck>,
    /// Why the person could not merge its change when they tried last. `None`
    /// when they did not, and once it is something else. A version that knows
    /// nothing of this leaves the task's file as it is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merge_refused: Option<String>,
    /// Which program had its chat open last. What the person allowed there
    /// counts on only for that one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) opened_in: Option<ProjectVisitId>,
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

/// How the program ended that worked on a task.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum EndedBy {
    /// It was killed, it crashed, or the machine went down.
    Died,
    /// The person [left the project](super::LeaveProject).
    ThePersonLeft,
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

    /// Whether its agent put `change` and the person's branch together, and no
    /// command of the project has tested what came of it. That both fit as
    /// text doesn't say that they work together.
    #[must_use]
    pub fn is_fitted_untested(&self, change: &Change) -> bool {
        let is_fitted = change.fitted.as_ref().is_some_and(|it| it.has_answer);
        let has_command = |check: &TaskCheck| check.command.is_some();
        is_fitted && !change.files.is_empty() && !self.check.as_ref().is_some_and(has_command)
    }

    /// Whether it works in the project's folder itself where that has no
    /// worktrees.
    pub(super) const fn may_work_in_the_folder(&self) -> bool {
        self.worktree.is_none() && self.from_task.is_none()
    }

    /// What the commit of its change says, unless the person writes something
    /// else: its title in a line of a commit's usual length, and below that
    /// what they asked for, where that says more.
    ///
    /// What the coordinator told an agent is not in it, and neither is what
    /// anybody said later: that speaks to the agent about an earlier version,
    /// which no reader of the commit knows. The task keeps all of it.
    #[must_use]
    pub fn commit_message(&self) -> String {
        let asked = self.words.trim();
        let title = if self.title == title_of(asked) {
            first_line(asked)
        } else {
            self.title.trim()
        };
        let subject = subject_of(title);
        let subject = subject.as_str();
        let rest = match asked.split_once('\n') {
            _ if !self.by.is_the_person() => "",
            Some((first, rest)) if first.trim_end() == subject => rest.trim(),
            None if asked == subject => "",
            _ => asked,
        };
        let parts = [subject, rest].into_iter();
        let parts: Vec<&str> = parts.filter(|part| !part.is_empty()).collect();
        parts.join("\n\n")
    }
}

impl TaskStage {
    /// Whether an agent had begun on the task and can take it up where it
    /// stopped.
    #[must_use]
    pub const fn can_go_on(&self) -> bool {
        matches!(self, Self::Stopped | Self::BrokenOff | Self::Failed { .. })
    }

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
    let line = first_line(words);
    match cut_between_words(line, MOST_IN_A_TITLE) {
        whole if whole == line => whole.to_string(),
        cut => format!("{cut}…"),
    }
}

fn first_line(words: &str) -> &str {
    let line = words.lines().map(str::trim).find(|line| !line.is_empty());
    line.unwrap_or_default()
}

/// The first line of a commit message that is made of `line`. One that is too
/// long ends where its first sentence does, or else between two words, and
/// shows that it goes on. It doesn't end where a clause does: what the next
/// one says can turn that round.
fn subject_of(line: &str) -> String {
    if line.chars().count() <= MOST_IN_A_SUBJECT {
        return line.to_string();
    }
    // Nothing ends within brackets and code.
    let (mut depth, mut is_code) = (0_usize, false);
    let mut letters = line.char_indices().enumerate().peekable();
    while let Some((count, (at, letter))) = letters.next() {
        if count > MOST_IN_A_SUBJECT {
            break;
        }
        let ends = letters.peek().is_some_and(|(_, (_, next))| *next == ' ');
        let ends = ends && depth == 0 && !is_code && count >= FEWEST_IN_A_SUBJECT;
        match letter {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            '`' => is_code = !is_code,
            '.' | '!' | '?' if ends => return line[..at].to_string(),
            _ => {}
        }
    }
    let whole = cut_between_words(line, MOST_IN_A_SUBJECT);
    let mut cut = whole;
    loop {
        cut = cut.trim_end_matches([' ', ',', ';', ':', '(', '-', '–', '—']);
        match cut.rsplit_once(' ') {
            Some((before, last)) if LEAVES_HANGING.contains(&last.to_lowercase().as_str()) => {
                cut = before;
            }
            _ => break,
        }
    }
    format!("{}…", if cut.is_empty() { whole } else { cut })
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
            "Add a percentile function to the statistics module, with tests…"
        );
        assert_eq!(body, long);

        // What was said later was about an earlier version.
        let later = Task {
            later: vec!["Mind the price.\n".to_string(), "And add tea.".to_string()],
            ..task("Add milk")
        };
        assert_eq!(later.commit_message(), "Add milk");

        // The person's own name for it leads, and what was asked is there.
        let renamed = Task {
            title: "Percentiles".to_string(),
            ..task("Add milk")
        };
        assert_eq!(renamed.commit_message(), "Percentiles\n\nAdd milk");

        // A model's order to an agent is nobody's reason for the change.
        let handed_out = Task {
            by: HandedOutBy::TheCoordinator,
            ..renamed
        };
        assert_eq!(handed_out.commit_message(), "Percentiles");
    }

    #[test]
    fn the_first_line_of_a_commit_does_not_break_off() {
        for (asked, subject) in [
            (
                "Add a function `title_of` to books.py that gives the title of the longest book.",
                "Add a function `title_of` to books.py that gives the title…",
            ),
            (
                "Write the functions thinner_than(books, pages), thicker_than(books, pages) and \
                 their tests.",
                "Write the functions thinner_than(books, pages), thicker_than(books…",
            ),
            (
                "Count the books by author. Use a dictionary, and write a test for an empty list.",
                "Count the books by author",
            ),
            (
                "Use e.g. a dictionary to count all the books that one author wrote in each year \
                 of their life",
                "Use e.g. a dictionary to count all the books that one author wrote…",
            ),
            (
                "The `reverse_words` implementation is correct, but the tests are not exhaustive. \
                 Please improve them.",
                "The `reverse_words` implementation is correct, but the tests…",
            ),
        ] {
            assert_eq!(subject_of(asked), subject);
        }
        let one = "ä".repeat(100);
        assert_eq!(subject_of(&one).chars().count(), MOST_IN_A_SUBJECT + 1);
    }
}
