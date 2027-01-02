//! What a front end is told about worktrees and what changed in them.

use std::fmt;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize};

use crate::types::{ChangeId, WorktreeId};

/// A worktree an agent can work in.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Worktree {
    /// Its id.
    pub id: WorktreeId,
    /// Whose it is, in the words of whoever asked for it.
    pub made_for: String,
    /// The folder to work in: what the person's folder is, in the worktree.
    pub folder: PathBuf,
    /// The top of the worktree. Above [`folder`](Self::folder) where the
    /// person's folder is one inside its repository.
    pub top: PathBuf,
    /// The person's folder that it was made from.
    pub made_from: PathBuf,
    /// The branch the person was on. `None` when they were on none.
    pub branch: Option<String>,
    /// When it was made.
    pub made_at: SystemTime,
    /// Since when nobody works in it.
    pub rests_since: Option<SystemTime>,
    /// Whether its files are there. A worktree that rested for long has only
    /// what changed in it, and gets its files back with
    /// [`UseWorktree`](super::UseWorktree).
    pub has_files: bool,
    /// Whether somebody took its files away, with a file manager for example,
    /// before git had what changed in them. They are back as the last look
    /// found them, or as they were at the start: what the agent changed after
    /// that is not known.
    pub lost_files: bool,
    /// Folders that are repositories of their own, by their way from the
    /// top. They are empty here.
    pub empty: Vec<PathBuf>,
    /// New files in the person's folder that are too large to copy, by their
    /// way from the top. They aren't here.
    pub too_large: Vec<PathBuf>,
    /// Files that `.worktreeinclude` names and that aren't here, by their
    /// way from the top: something else is in their place.
    pub not_copied: Vec<PathBuf>,
    /// The files that differed in the worktree that this one [began
    /// from](super::MakeWorktreeFrom), by their way from the top.
    pub began_with: Vec<PathBuf>,
    /// Where its change clashed with the branch, when what is there now was
    /// [fitted to it](super::FitToBranch).
    pub fitted: Option<Fitted>,
    /// The bytes its files take on disk, with those that git ignores. `None`
    /// when nobody asked.
    pub room: Option<u64>,
}

/// What an agent changed, as a look at its worktree found it.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Change {
    /// The change. A merge brings back the change with this id or none.
    pub id: ChangeId,
    /// Where it was made.
    pub worktree: WorktreeId,
    /// The files that differ, in the order of their names.
    pub files: Vec<ChangedFile>,
    /// What is new in the worktree and no part of the change.
    pub left_out: Vec<LeftOut>,
    /// Files in the worktree that git ignores. They go with it, whatever the
    /// person decides, so name them before.
    pub ignored: Option<Ignored>,
    /// Whether it could be merged now, and why not.
    pub fits: Result<MergesInto, NotMerged>,
    /// The branch the person is on now, also when the change doesn't fit as
    /// a commit: [`Edits`](MergeAs::Edits) may still. `None` when they are
    /// on none.
    pub branch: Option<String>,
    /// Whether the person's settings ask for signed commits. The commits
    /// made here aren't, so say it before they decide.
    pub wants_signing: bool,
    /// The worktree that this one [began from](super::MakeWorktreeFrom),
    /// while the person has not decided about that. Its change is merged
    /// first.
    pub after: Option<ComesAfter>,
    /// Whose work this change brings along: this one began with it, and the
    /// person did not merge it. Say so before they decide.
    pub brings: Vec<Brought>,
    /// Where it clashed with the branch, when it was
    /// [fitted to it](super::FitToBranch). `None` for one that was not.
    pub fitted: Option<Fitted>,
    /// Whether the worktree has the change from before it was fitted too, or
    /// the fitted one, where the person [went back](super::SwapVersions).
    pub has_other_version: bool,
    /// The person's folder, by its way from the top of the repository. Empty
    /// where it is the top. Every file here is named from the top: see
    /// [`as_seen_in_the_folder`](Self::as_seen_in_the_folder).
    pub inside: PathBuf,
}

/// Where a change clashed with the branch that it was fitted to.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Fitted {
    /// The commit with what the branch had, as git's marks name that side. No
    /// other clash has the same one.
    pub side: String,
    /// The commit with what the agent had.
    pub agents_side: String,
    /// The files that clashed. Tell the agent, and the person who looks at
    /// what it made of them.
    pub clashed: Vec<PathBuf>,
    /// Those of them without git's marks. Nothing in the file says that it
    /// clashed, and it is there as one side has it. So tell the agent what
    /// each side did to it, and the person too, with what the change
    /// [makes of it](Change::made_of).
    pub not_marked: Vec<NotMarked>,
    /// The first lines of the newest commits that changed them on the branch
    /// since the worktree was made.
    pub commits: Vec<String>,
    /// Whether an agent that knew of it has [answered](super::AgentAnswered)
    /// since.
    pub has_answer: bool,
    /// Tests that the branch brought or changed since the worktree was made,
    /// and from which the fitted change takes lines. An agent can have a test
    /// pass by changing what it expects, so name them to the person. Empty
    /// until an agent has answered. A test is known by its name.
    pub branch_tests: Vec<PathBuf>,
    /// The person's folder, by its way from the top of the repository. Empty
    /// where it is the top. An agent works in that folder, and every file
    /// here is named from the top: see
    /// [`as_seen_by_the_agent`](Self::as_seen_by_the_agent).
    pub inside: PathBuf,
}

impl Worktree {
    /// The folder to work in, by its way from the top. Empty where it is the
    /// top.
    #[must_use]
    pub fn inside(&self) -> PathBuf {
        let inside = self.folder.strip_prefix(&self.top);
        inside.map(Path::to_path_buf).unwrap_or_default()
    }

    /// A file that is named from the top, as an agent in the
    /// [folder](Self::folder) names it: `../menu.py` for one above.
    #[must_use]
    pub fn named_in_folder(&self, file: &Path) -> PathBuf {
        seen_from(&self.inside(), file)
    }
}

impl Fitted {
    /// The same, with every file named from the folder that the agent works
    /// in, as its tools and its shell take it.
    #[must_use]
    pub fn as_seen_by_the_agent(&self) -> Self {
        let seen = |file: &PathBuf| seen_from(&self.inside, file);
        let did = |side: &SideDid| match side {
            SideDid::RenamedTo(now) => SideDid::RenamedTo(seen(now)),
            SideDid::RenamedFrom(was) => SideDid::RenamedFrom(seen(was)),
            side => side.clone(),
        };
        let not_marked = self.not_marked.iter().map(|file| NotMarked {
            path: seen(&file.path),
            on_branch: did(&file.on_branch),
            in_change: did(&file.in_change),
            named_by: file.named_by.iter().map(seen).collect(),
            branch_diff: file.branch_diff.clone(),
        });
        Self {
            clashed: self.clashed.iter().map(seen).collect(),
            branch_tests: self.branch_tests.iter().map(seen).collect(),
            not_marked: not_marked.collect(),
            inside: PathBuf::new(),
            ..self.clone()
        }
    }
}

/// The way to `file` from the folder `from`. Both are named from the same
/// place.
pub(crate) fn seen_from(from: &Path, file: &Path) -> PathBuf {
    let shared = from.components().zip(file.components());
    let shared = shared.take_while(|(one, other)| one == other).count();
    let up = from.components().skip(shared).map(|_| Component::ParentDir);
    up.chain(file.components().skip(shared)).collect()
}

/// The other way: what somebody in the folder `from` calls `file`, named from
/// the top.
pub(crate) fn from_the_top(from: &Path, file: &Path) -> PathBuf {
    let mut named = from.to_path_buf();
    for part in file.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                named.pop();
            }
            part => named.push(part),
        }
    }
    named
}

/// A file that clashed, and in which git could not show it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct NotMarked {
    /// The file, by its way from the top of the repository.
    pub path: PathBuf,
    /// What was done to it on the branch.
    pub on_branch: SideDid,
    /// What the agent did to it.
    pub in_change: SideDid,
    /// Other files that name it, where a side has no such file any more: an
    /// import, or a mention in a text. Whoever deletes it has to look at
    /// them. It is as the files are now, and no record has it.
    #[serde(skip)]
    pub named_by: Vec<PathBuf>,
    /// What the branch changed in it since the worktree was made, where the
    /// agent's side has no such file any more. Git puts that nowhere, so it is
    /// lost unless the agent makes the same change where the code is now. No
    /// record has it.
    #[serde(skip)]
    pub branch_diff: Option<FileDiff>,
}

/// The most files that are said to name another one.
const MOST_SAID: usize = 5;

impl NotMarked {
    /// Which files [still name](Self::named_by) this one, in a sentence, as
    /// in "report.py still names it." `None` where none does.
    #[must_use]
    pub fn still_named(&self) -> Option<String> {
        let files: Vec<_> = self.named_by.iter().take(MOST_SAID).cloned().collect();
        let more = self.named_by.len() - files.len();
        Some(match (files.len(), more) {
            (0, _) => return None,
            (1, _) => format!("{} still names it.", names(&files)),
            (_, 0) => format!("{} still name it.", names(&files)),
            (_, more) => format!("{} and {more} more still name it.", names(&files)),
        })
    }
}

/// What one side of a clash did to a file since both had the same.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SideDid {
    /// Nothing.
    Nothing,
    /// There never was such a file there. The other side made it.
    NeverHadIt,
    /// It changed what is in it.
    Changed,
    /// It is new there.
    Added,
    /// It is gone there.
    Deleted,
    /// It has this name there now.
    RenamedTo(PathBuf),
    /// It had this name.
    RenamedFrom(PathBuf),
}

impl SideDid {
    /// Whether that side still has the file by this name.
    #[must_use]
    pub const fn has_it(&self) -> bool {
        !matches!(self, Self::NeverHadIt | Self::Deleted | Self::RenamedTo(_))
    }
}

/// As in "the branch deleted it".
impl fmt::Display for SideDid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nothing => f.write_str("left it as it was"),
            Self::NeverHadIt => f.write_str("never had it"),
            Self::Changed => f.write_str("changed it"),
            Self::Added => f.write_str("added it"),
            Self::Deleted => f.write_str("deleted it"),
            Self::RenamedTo(now) => write!(f, "renamed it to {}", now.display()),
            Self::RenamedFrom(was) => write!(f, "renamed {} to it", was.display()),
        }
    }
}

/// What a fitted change makes of a file that clashed. A model decided that,
/// and nothing in the file says so. So tell the person.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MadeOf {
    /// The branch has no such file, and the change brings none.
    StaysAway,
    /// The branch has no such file, and the change brings it back.
    ComesBack,
    /// The branch never had such a file, and the change adds it.
    New,
    /// It is as the branch has it. What the agent did to it is not in it.
    AsOnBranch,
    /// The change has another version of it.
    Another,
    /// The branch has it, and the change deletes it.
    Deleted,
}

/// As in "With this change it comes back".
impl fmt::Display for MadeOf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::StaysAway => "it stays away",
            Self::ComesBack => "it comes back",
            Self::New => "it is new",
            Self::AsOnBranch => "it stays as the branch has it",
            Self::Another => "it is another version than the branch has",
            Self::Deleted => "it is deleted",
        })
    }
}

impl NotMerged {
    /// The same, with each file called what `seen` says.
    fn with_names(&self, seen: impl Fn(&PathBuf) -> PathBuf) -> Self {
        let seen = |files: &[PathBuf]| files.iter().map(&seen).collect();
        match self {
            Self::Clashes(files) => Self::Clashes(seen(files)),
            Self::StillClashes(files) => Self::StillClashes(seen(files)),
            Self::NeedsEditsCommitted(files) => Self::NeedsEditsCommitted(seen(files)),
            Self::InTheWay(files) => Self::InTheWay(seen(files)),
            Self::Left(files) => Self::Left(seen(files)),
            why => why.clone(),
        }
    }
}

impl Change {
    /// One that adds so many files.
    #[cfg(test)]
    pub(crate) fn for_a_test(files: usize, fits: Result<(), NotMerged>) -> Self {
        let files = (0..files).map(|file| ChangedFile {
            path: format!("file-{file}").into(),
            how: HowChanged::Added,
            lines: Some((1, 0)),
        });
        Self {
            id: ChangeId::of(b"a test"),
            worktree: WorktreeId::new(),
            files: files.collect(),
            left_out: Vec::new(),
            ignored: None,
            fits: fits.map(|()| MergesInto {
                branch: "main".to_string(),
                moved_on: false,
                beside_edits: Vec::new(),
            }),
            branch: Some("main".to_string()),
            wants_signing: false,
            after: None,
            brings: Vec::new(),
            fitted: None,
            has_other_version: false,
            inside: PathBuf::new(),
        }
    }

    /// The same, with every file named from the person's folder, as the tools
    /// of an agent there take it. What is asked about this change, such as
    /// one file's difference, still goes by the names from the top.
    #[must_use]
    pub fn as_seen_in_the_folder(&self) -> Self {
        let seen = |file: &PathBuf| seen_from(&self.inside, file);
        let files = self.files.iter().map(|file| ChangedFile {
            path: seen(&file.path),
            how: match &file.how {
                HowChanged::Renamed(was) => HowChanged::Renamed(seen(was)),
                how => how.clone(),
            },
            ..file.clone()
        });
        let left_out = self.left_out.iter().map(|left| match left {
            LeftOut::Repository(path) => LeftOut::Repository(seen(path)),
            LeftOut::TooLarge(path) => LeftOut::TooLarge(seen(path)),
        });
        Self {
            files: files.collect(),
            left_out: left_out.collect(),
            ignored: self.ignored.as_ref().map(|ignored| Ignored {
                files: ignored.files.iter().map(seen).collect(),
                ..ignored.clone()
            }),
            fits: self.fits.clone().map_err(|why| why.with_names(seen)),
            fitted: self.fitted.as_ref().map(Fitted::as_seen_by_the_agent),
            inside: PathBuf::new(),
            ..self.clone()
        }
    }

    /// What this change makes of a file that clashed when it was
    /// [fitted](Self::fitted).
    #[must_use]
    pub fn made_of(&self, file: &NotMarked) -> MadeOf {
        let path = &file.path;
        let is_gone = |one: &ChangedFile| match &one.how {
            HowChanged::Deleted => one.path == *path,
            HowChanged::Renamed(was) => was == path,
            _ => false,
        };
        let is_there = |one: &ChangedFile| one.path == *path && one.how != HowChanged::Deleted;
        let was_there = file.on_branch.has_it();
        if self.files.iter().any(is_there) {
            return match file.on_branch {
                SideDid::NeverHadIt => MadeOf::New,
                _ if was_there => MadeOf::Another,
                _ => MadeOf::ComesBack,
            };
        }
        if self.files.iter().any(is_gone) {
            return MadeOf::Deleted;
        }
        if was_there {
            MadeOf::AsOnBranch
        } else {
            MadeOf::StaysAway
        }
    }
}

/// Why a change was not fitted to the branch. It is as it was.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum NotFitted {
    /// It can be merged as it is.
    NothingClashes,
    /// Another reason keeps it from being merged, which an agent can't put
    /// right.
    NotNow(NotMerged),
    /// There is no other version to go to.
    NoOtherVersion,
    /// The step did not work.
    Failed(WorktreeError),
}

/// A worktree whose change another one began with.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ComesAfter {
    /// Which one.
    pub worktree: WorktreeId,
    /// Whose it is.
    pub made_for: String,
    /// Whether something else is in it now than what this one began with.
    pub has_changed: bool,
}

/// Work that a change brings along from another worktree that is gone.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Brought {
    /// Whose it was.
    pub made_for: String,
    /// The branch that the person made out of it. `None` when they threw it
    /// away.
    pub kept_as: Option<String>,
}

impl Change {
    /// The branch that a merge as `how` goes to, for
    /// [`MergeChange`](super::MergeChange). `None` where it can't be merged
    /// like that: [`fits`](Self::fits) says why.
    ///
    /// A change that is no commit on the branch can still come as
    /// [`Edits`](MergeAs::Edits): when it builds on edits that the person has
    /// not committed, and when the branch has all of it and the files in the
    /// folder differ.
    #[must_use]
    pub fn goes_to(&self, how: &MergeAs) -> Option<&str> {
        match (&self.fits, how) {
            (Ok(into), _) => Some(&into.branch),
            (Err(NotMerged::NeedsEditsCommitted(_) | NotMerged::Nothing), MergeAs::Edits) => {
                self.branch.as_deref()
            }
            (Err(_), _) => None,
        }
    }
}

/// Something new in a worktree that is no part of the change, by its way from
/// the top.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum LeftOut {
    /// A folder that the agent made a repository of its own.
    Repository(PathBuf),
    /// A file that is too large to keep in git.
    TooLarge(PathBuf),
}

/// Files that git ignores and that an agent wrote, or a command that it ran.
/// What a build makes isn't counted, as far as its name tells.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Ignored {
    /// Some of them, by their way from the top. One can be a whole folder.
    pub files: Vec<PathBuf>,
    /// How many there are beside those.
    pub more: usize,
    /// The top of the worktree, where the person finds them until they
    /// decide.
    pub top: PathBuf,
}

/// The most ignored files that are named.
const MOST_IGNORED: usize = 20;

impl Ignored {
    /// What is told of `all` of them. `None` where there are none.
    pub(super) fn of(mut all: Vec<PathBuf>, top: PathBuf) -> Option<Self> {
        let more = all.len().saturating_sub(MOST_IGNORED);
        all.truncate(MOST_IGNORED);
        (!all.is_empty()).then_some(Self {
            files: all,
            more,
            top,
        })
    }
}

impl LeftOut {
    /// Its way from the top.
    #[must_use]
    pub fn path(&self) -> &Path {
        match self {
            Self::Repository(path) | Self::TooLarge(path) => path,
        }
    }
}

/// Where a change would go.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct MergesInto {
    /// The branch the person is on now. Name it in
    /// [`MergeChange`](super::MergeChange).
    pub branch: String,
    /// Whether other commits came to it since the worktree was made.
    pub moved_on: bool,
    /// Files with edits of the person's that aren't committed and that the
    /// change touches too. The merge leaves those edits uncommitted.
    pub beside_edits: Vec<PathBuf>,
}

/// One file that differs.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ChangedFile {
    /// The file, by its way from the top of the repository.
    pub path: PathBuf,
    /// What happened to it.
    pub how: HowChanged,
    /// Lines that came and lines that went. `None` for a file that isn't
    /// text.
    pub lines: Option<(u64, u64)>,
}

/// What happened to a file.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum HowChanged {
    /// It is new.
    Added,
    /// Its text changed, or whether it can be run.
    Edited,
    /// It is gone.
    Deleted,
    /// It had another name, which is given here. Its text may have changed
    /// too.
    Renamed(PathBuf),
}

/// How a change comes to the person's folder.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MergeAs {
    /// One commit on their branch, with this message, in their name.
    Commit(String),
    /// Edits in their files that they commit themselves.
    Edits,
}

/// A change that was merged.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Merged {
    /// The branch it is on now.
    pub branch: String,
    /// The commit. `None` for a change that came as edits.
    pub commit: Option<String>,
    /// The person's settings ask for signed commits, and this one isn't
    /// signed.
    pub is_unsigned: bool,
}

/// A step that git or the disk did not let through, or that found nothing to
/// work on.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WorktreeError {
    /// There is no such worktree any more: it was merged, kept as a branch
    /// or thrown away, or somebody took its folder away. One that can't be
    /// read is no reason to say so.
    NoSuchWorktree,
    /// Another program works on the worktrees of this folder.
    Busy,
    /// The worktree has changed since the look.
    ChangedSince,
    /// A merge was cut off, and what it left can't be put in order yet. Holds
    /// why. Until that works nothing is merged, made or thrown away.
    CutOffMerge(String),
    /// The agent's change is out of the worktree for a moment, because a
    /// command runs without it: [`TakeChangeOut`](super::TakeChangeOut).
    ChangeIsOut,
    /// The agent's change was taken out of the worktree and could not be put
    /// back. Nothing is done with the worktree until that works, which every
    /// step tries again. Git has the files in `commit`.
    NotPutBack {
        /// The commit with what the agent had changed. Git keeps it for as
        /// long as the worktree is there.
        commit: String,
        /// What was in the way.
        why: String,
    },
    /// A step failed. Holds what to tell the person.
    Failed(String),
}

/// Why there is no worktree.
///
/// Where the folder has none, one agent at a time can change files there.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum NotMade {
    /// There is no git on this machine.
    NoGit,
    /// The git on this machine is too old.
    GitTooOld {
        /// Its version.
        has: String,
    },
    /// The folder is in no repository.
    NotInGit,
    /// The repository has no commit yet.
    NoCommitYet,
    /// Git ignores what is new in the folder, and has no file of it.
    LeftOutByGit,
    /// Files clash from a merge that isn't finished.
    UnfinishedMerge,
    /// Files go through a filter that isn't run beside an agent's files.
    Filter {
        /// Its name in git's settings.
        name: String,
        /// The command it runs.
        command: String,
    },
    /// The worktrees take all the room they may.
    NoRoom {
        /// The bytes they take.
        takes: u64,
        /// The bytes they may take.
        may: u64,
    },
    /// The step did not work.
    Failed(WorktreeError),
}

/// Why a change did not become a branch. The worktree is as it was.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum NotKept {
    /// Nothing changed in the worktree.
    Nothing,
    /// There is a branch of that name.
    NameTaken,
    /// A branch can't have that name.
    NotAName,
    /// Git doesn't know who the person is, so there is nobody to commit as.
    NobodyToCommitAs,
    /// The step did not work.
    Failed(WorktreeError),
}

/// Why a change was not merged. The person's folder is as it was, unless
/// [`Left`](Self::Left) says otherwise.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum NotMerged {
    /// It began with a change that the person has not decided about. That one
    /// is merged first, because this one doesn't have it.
    ComesAfter {
        /// Whose change that is.
        made_for: String,
    },
    /// Nothing differs from what is there.
    Nothing,
    /// The person is on another branch than the one that was named.
    OtherBranch {
        /// The branch they are on. `None` when they are on none.
        now: Option<String>,
    },
    /// The folder is in the middle of something of git's, such as a rebase.
    Unfinished(String),
    /// These files changed on the branch in the same places. Have it
    /// [fitted to the branch](super::FitToBranch).
    Clashes(Vec<PathBuf>),
    /// It was [fitted to the branch](super::FitToBranch), and in these files
    /// an agent still has to choose between the two sides: git's marks are in
    /// them, or git could mark nothing and no agent has
    /// [answered](super::AgentAnswered) since.
    StillClashes(Vec<PathBuf>),
    /// It builds on edits in these files that the person has not committed.
    /// It fits once they have, or as [`Edits`](MergeAs::Edits).
    NeedsEditsCommitted(Vec<PathBuf>),
    /// Something of the person's is in the way in these files: edits in the
    /// same places, or a file that git ignores or doesn't know.
    InTheWay(Vec<PathBuf>),
    /// Git doesn't know who the person is (`user.name` and `user.email`), so
    /// there is nobody to commit as.
    NobodyToCommitAs,
    /// Another git command is at work in the folder.
    GitIsBusy,
    /// The branch or a file changed during the merge.
    MovedOn,
    /// It could not be written, and these files could not be put back,
    /// because somebody else changed them meanwhile.
    Left(Vec<PathBuf>),
    /// The step did not work.
    Failed(WorktreeError),
}

impl std::fmt::Display for WorktreeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoSuchWorktree => f.write_str("there is no such worktree any more"),
            Self::Busy => f.write_str("another program works on the worktrees of this folder"),
            Self::ChangedSince => f.write_str("the worktree has changed since the look"),
            Self::CutOffMerge(why) => {
                write!(f, "a merge that was cut off can't be put in order: {why}")
            }
            Self::ChangeIsOut => {
                f.write_str("a command runs in the worktree without the change at the moment")
            }
            Self::NotPutBack { commit, why } => write!(
                f,
                "the agent's files were set aside and could not be put back: {why}. Git has them \
                 in the commit {commit}"
            ),
            Self::Failed(why) => f.write_str(why),
        }
    }
}

impl std::error::Error for WorktreeError {}

impl std::fmt::Display for NotMade {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoGit => f.write_str("there is no git on this machine"),
            Self::GitTooOld { has } => {
                let (major, minor) = super::git::NEEDED;
                write!(
                    f,
                    "git {has} is too old: {major}.{minor} or later is needed"
                )
            }
            Self::NotInGit => f.write_str("the folder is in no git repository"),
            Self::NoCommitYet => f.write_str("the repository has no commit yet"),
            Self::LeftOutByGit => f.write_str("git ignores what is new in the folder"),
            Self::UnfinishedMerge => {
                f.write_str("files in the folder clash from a merge that isn't finished")
            }
            Self::Filter { name, command } => write!(
                f,
                "files go through the filter {name} (`{command}`), which isn't run beside an \
                 agent's files"
            ),
            Self::NoRoom { takes, may } => write!(
                f,
                "the worktrees take {} of the {} they may",
                gigabytes(*takes),
                gigabytes(*may)
            ),
            Self::Failed(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for NotMade {}

impl std::fmt::Display for NotMerged {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ComesAfter { made_for } => write!(
                f,
                "it builds on a change that isn't merged, which comes first: {made_for}"
            ),
            Self::Nothing => f.write_str("nothing differs from what is there"),
            Self::OtherBranch { now: Some(now) } => write!(f, "the folder is on {now} now"),
            Self::OtherBranch { now: None } => f.write_str("the folder is on no branch"),
            Self::Unfinished(what) => {
                write!(f, "the folder is in the middle of a {what}")
            }
            Self::Clashes(files) => {
                write!(f, "the branch changed in the same places: {}", names(files))
            }
            Self::StillClashes(files) => write!(
                f,
                "where it clashes with the branch is not put right yet in {}",
                names(files)
            ),
            Self::NeedsEditsCommitted(files) => write!(
                f,
                "it builds on edits that aren't committed: {}",
                names(files)
            ),
            Self::InTheWay(files) => {
                write!(f, "something of yours is in the way: {}", names(files))
            }
            Self::NobodyToCommitAs => {
                f.write_str("git doesn't know your name and email address, so it can't commit")
            }
            Self::GitIsBusy => f.write_str("another git command is at work in the folder"),
            Self::MovedOn => f.write_str("the folder changed during the merge"),
            Self::Left(files) => write!(
                f,
                "it could not be written, and these files changed meanwhile and were left as \
                 they are: {}",
                names(files)
            ),
            Self::Failed(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for NotMerged {}

impl std::fmt::Display for NotKept {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Nothing => f.write_str("nothing changed in the worktree"),
            Self::NameTaken => f.write_str("there is a branch of that name"),
            Self::NotAName => f.write_str("a branch can't have that name"),
            Self::NobodyToCommitAs => NotMerged::NobodyToCommitAs.fmt(f),
            Self::Failed(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for NotKept {}

impl std::fmt::Display for NotFitted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NothingClashes => f.write_str("it clashes with nothing on the branch"),
            Self::NotNow(why) => why.fmt(f),
            Self::NoOtherVersion => f.write_str("there is no other version of the change"),
            Self::Failed(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for NotFitted {}

impl From<WorktreeError> for NotFitted {
    fn from(error: WorktreeError) -> Self {
        Self::Failed(error)
    }
}

impl From<super::git::GitFailed> for NotFitted {
    fn from(failed: super::git::GitFailed) -> Self {
        Self::Failed(failed.into())
    }
}

impl From<std::io::Error> for NotFitted {
    fn from(error: std::io::Error) -> Self {
        Self::Failed(error.into())
    }
}

impl From<NotMerged> for NotFitted {
    fn from(why: NotMerged) -> Self {
        match why {
            NotMerged::Failed(error) => Self::Failed(error),
            why => Self::NotNow(why),
        }
    }
}

impl From<WorktreeError> for NotKept {
    fn from(error: WorktreeError) -> Self {
        Self::Failed(error)
    }
}

impl From<super::git::GitFailed> for NotKept {
    fn from(failed: super::git::GitFailed) -> Self {
        Self::Failed(failed.into())
    }
}

impl From<NotMade> for WorktreeError {
    /// What keeps a folder from having worktrees keeps every other step from
    /// working too.
    fn from(why: NotMade) -> Self {
        match why {
            NotMade::Failed(error) => error,
            why => Self::Failed(why.to_string()),
        }
    }
}

impl From<WorktreeError> for NotMade {
    fn from(error: WorktreeError) -> Self {
        Self::Failed(error)
    }
}

impl From<WorktreeError> for NotMerged {
    fn from(error: WorktreeError) -> Self {
        Self::Failed(error)
    }
}

impl From<super::git::GitFailed> for WorktreeError {
    fn from(failed: super::git::GitFailed) -> Self {
        Self::Failed(failed.to_string())
    }
}

impl From<std::io::Error> for WorktreeError {
    fn from(error: std::io::Error) -> Self {
        Self::Failed(error.to_string())
    }
}

impl From<super::git::GitFailed> for NotMade {
    fn from(failed: super::git::GitFailed) -> Self {
        Self::Failed(failed.into())
    }
}

impl From<std::io::Error> for NotMade {
    fn from(error: std::io::Error) -> Self {
        Self::Failed(error.into())
    }
}

impl From<super::git::GitFailed> for NotMerged {
    fn from(failed: super::git::GitFailed) -> Self {
        Self::Failed(failed.into())
    }
}

impl From<std::io::Error> for NotMerged {
    fn from(error: std::io::Error) -> Self {
        Self::Failed(error.into())
    }
}

/// What a worktree began with from [another one](super::MakeWorktreeFrom).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct BeganWith {
    /// The files that differed there, in the order of their names.
    pub files: Vec<ChangedFile>,
    /// What differed in them.
    pub diff: FileDiff,
}

/// The part of a file's difference that is shown, as git writes it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct FileDiff {
    /// The text, from its `diff --git` line on.
    pub text: Arc<str>,
    /// Whether there is more than that.
    pub is_cut: bool,
}

impl FileDiff {
    /// The lines themselves, from the first `@@` on, without the file's names.
    /// `None` where there are none.
    #[must_use]
    pub fn hunks(&self) -> Option<&str> {
        let text = &*self.text;
        let begins = match text.starts_with("@@") {
            true => 0,
            false => text.find("\n@@")? + 1,
        };
        text.get(begins..)
    }
}

/// The moment `seconds` after 1970 began.
pub(super) fn moment(seconds: u64) -> SystemTime {
    SystemTime::UNIX_EPOCH + Duration::from_secs(seconds)
}

fn names(files: &[PathBuf]) -> String {
    let names: Vec<_> = files.iter().map(|file| shown(file)).collect();
    names.join(", ")
}

fn shown(file: &Path) -> String {
    file.display().to_string()
}

fn gigabytes(bytes: u64) -> String {
    #[allow(clippy::cast_precision_loss)]
    let gigabytes = bytes as f64 / 1e9;
    format!("{gigabytes:.1} GB")
}
