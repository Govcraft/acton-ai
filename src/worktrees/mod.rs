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
//! | run a command once without the change | [`TakeChangeOut`], [`PutChangeBack`] |
//! | have the change fitted to a branch that it clashes with | [`FitToBranch`] |
//! | go back to the change before that, or forth again | [`SwapVersions`] |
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
//! # Running a command without the change
//!
//! A check that fails may have failed before the agent began. To find out,
//! [`TakeChangeOut`] puts the files back to how they were at the start, in
//! the same folder, so that installed packages and what was built are there.
//! [`PutChangeBack`] brings the change in again. Meanwhile git has the
//! agent's files, and a mark says so that was written before the first one
//! went. It goes when the files are back and compared with what git has. A
//! program can be killed at any point of this: the next [`Worktrees`] for the
//! folder puts the change back first. Where it can't, nothing else is done
//! with the worktree, and [`WorktreeError::NotPutBack`] names the commit.
//!
//! What the command writes is taken away with that, except in files that git
//! ignores and in what is [left out](Change::left_out): those stay as the
//! command leaves them. A command that outlives a killed program goes on
//! writing in the folder, so end it with the program.
//!
//! # Fitting a change to the branch
//!
//! Where the branch changed in the same places since, a merge writes nothing
//! and says [`NotMerged::Clashes`]. [`FitToBranch`] then has the worktree begin
//! at the branch's last commit, with the change on top. What doesn't clash is
//! merged by git, and the places that do get git's marks, with what was there
//! before between them. An agent puts them right. Until no mark is left, the
//! change can't be merged: [`NotMerged::StillClashes`].
//!
//! The result is another change with another [id](Change::id), so what the
//! person saw before can't be merged for it. The one before stays in git, and
//! [`SwapVersions`] puts it back, with the same id as it had. A program that
//! is killed meanwhile loses nothing, as with a command that runs without the
//! change.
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
//! What an agent writes to a file that git ignores, such as `.env`, is lost
//! with the worktree. [`Change::ignored`] names such files, without those
//! that a build makes. While there are any, a worktree that rests keeps its
//! files.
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
//! `HEAD`, so git's tidying leaves them alone. One that was fitted to the
//! branch is there twice: the second entry has no files, and holds the change
//! before.
//!
//! It takes git 2.38 or newer.

mod actor;
mod aside;
mod change;
mod fitted;
mod from;
mod git;
mod ignored;
mod kept;
mod merge;
mod steps;
#[cfg(test)]
mod tests;

pub(crate) use change::{from_the_top, seen_from};
pub(crate) use kept::write_whole;

pub use actor::{
    AgentAnswered, AnswerNoted, BranchKept, ChangeFitted, ChangeLooked, ChangeMerged,
    ChangePutBack, ChangeTakenOut, DiffRead, FitToBranch, KeepAsBranch, ListWorktrees,
    LookAtChange, MakeWorktree, MakeWorktreeFrom, MergeChange, MergeSettled, PutChangeBack,
    ReadDiff, ReadStart, RestWorktree, StartRead, SwapVersions, TakeChangeOut, ThrowAway,
    ThrownAway, UseWorktree, VersionsSwapped, WorktreeInUse, WorktreeMade, WorktreeRests,
    Worktrees, WorktreesChanged, WorktreesConfig, WorktreesListed,
};
pub use change::{
    BeganWith, Brought, Change, ChangedFile, ComesAfter, FileDiff, Fitted, HowChanged, Ignored,
    LeftOut, MadeOf, MergeAs, Merged, MergesInto, NotFitted, NotKept, NotMade, NotMarked,
    NotMerged, SideDid, Worktree, WorktreeError,
};
