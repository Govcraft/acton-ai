//! A folder of its own for each agent that changes files.
//!
//! Agents that work at once would write over each other's files, and over the
//! person's. A git worktree gives each a copy of the person's folder: the last
//! commit, what they haven't committed, and what is new. When an agent is
//! done, the person looks at what it changed and merges it, keeps it as a
//! branch, or throws it away.
//!
//! [`Worktrees`] is the actor that does this for one folder. An application
//! starts one for each folder that it hands work out in, and shows
//! [`WorktreesChanged`] as it likes.
//!
//! | The person or the application wants to | Send |
//! | --- | --- |
//! | have a worktree for an agent | [`MakeWorktree`] |
//! | have one that begins with what is in another one | [`MakeWorktreeFrom`] |
//! | say that nobody works in it, or somebody again | [`RestWorktree`], [`UseWorktree`] |
//! | see what changed, and whether it could be merged | [`LookAtChange`], [`ReadDiff`] |
//! | see what it began with from another one | [`ReadStart`] |
//! | bring the change to their folder | [`MergeChange`] |
//! | keep it for later | [`KeepAsBranch`] |
//! | be rid of it | [`ThrowAway`] |
//!
//! The last three are the person's to decide. Send them when they press a
//! button, and never for a model.
//!
//! # What a merge does to the person's files
//!
//! A merge brings what the *agent* changed. What the person hadn't committed
//! when the worktree was made is left out of the commit, and what they haven't
//! committed now stays uncommitted, also in a file that both changed. A change
//! that doesn't fit isn't written at all, and [`NotMerged`] names the files.
//! Files that git ignores are never written over.
//!
//! A program can be killed in the middle. The next [`Worktrees`] for the
//! folder then either puts the files back or finishes the merge, and says
//! which in [`MergeSettled`]. Where it can't yet, because another git command
//! is at work, nothing is merged, made or thrown away:
//! [`WorktreeError::CutOffMerge`]. Until it does, git's lock on the index can
//! keep the person from committing. It is held only while files are written,
//! and nobody but its owner takes it away.
//!
//! # What is no part of it
//!
//! Files that git ignores come along only when `.worktreeinclude` names them,
//! never come back, and go with the worktree's files. Where a change has
//! something else in their place, such as a link, they aren't copied, and
//! [`Worktree::not_copied`] names them. New files over 100 MB and folders
//! that are repositories of their own stay where they are: [`Worktree`] and
//! [`Change`] name them.
//!
//! # Whose programs run
//!
//! Git's settings can name programs, and an agent can write files that a
//! setting leads to. No step runs one of these:
//!
//! | In git's settings | What happens here |
//! | --- | --- |
//! | Hooks, such as `pre-commit` | None runs, neither for the commit nor after it |
//! | `commit.gpgSign` | The commit has no signature, and [`Change::wants_signing`] says so before, [`Merged::is_unsigned`] after |
//! | `filter.*`, such as Git LFS | Git LFS runs, and asks no server. A folder with files that go through another gets no worktree: [`NotMade::Filter`] |
//! | `merge.*.driver` | Git's own merge takes its place |
//! | `diff.external`, `diff.*.command`, `diff.*.textconv` | Git's own diff takes its place |
//! | `core.fsmonitor` | Git looks at the files itself |
//! | `core.editor`, `core.pager`, credential helpers | Never asked for |
//!
//! # What git is told
//!
//! A worktree has no branch, and no ref that `git push --mirror` would send.
//! `git worktree list` shows it, locked. Its commits are held by its own
//! `HEAD`, so git's tidying leaves them alone.
//!
//! It takes git 2.38 or newer.

mod actor;
mod change;
mod from;
mod git;
mod kept;
mod merge;
mod steps;
#[cfg(test)]
mod tests;

pub(crate) use kept::write_whole;

pub use actor::{
    BranchKept, ChangeLooked, ChangeMerged, DiffRead, KeepAsBranch, ListWorktrees, LookAtChange,
    MakeWorktree, MakeWorktreeFrom, MergeChange, MergeSettled, ReadDiff, ReadStart, RestWorktree,
    StartRead, ThrowAway, ThrownAway, UseWorktree, WorktreeInUse, WorktreeMade, WorktreeRests,
    Worktrees, WorktreesChanged, WorktreesConfig, WorktreesListed,
};
pub use change::{
    BeganWith, Brought, Change, ChangedFile, ComesAfter, FileDiff, HowChanged, LeftOut, MergeAs,
    Merged, MergesInto, NotKept, NotMade, NotMerged, Worktree, WorktreeError,
};
