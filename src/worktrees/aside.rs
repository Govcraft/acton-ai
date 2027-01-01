//! Taking an agent's change out of its worktree for a while, and putting it
//! back.
//!
//! It is for running a command once without the change, to see whether what is
//! wrong was wrong before. The files stay in the worktree's own folder, so
//! that what git ignores is there for the command: installed packages, and
//! what was built.
//!
//! For that time the agent's files are in git alone. So:
//!
//! - A mark in the worktree's record says so before the first file changes,
//!   and by then the worktree's `HEAD` holds the commit with them.
//! - The mark goes when the files are back and compared with that commit.
//!   Until then no other step touches the worktree.
//! - Whoever took the change out holds a lock on a file. When their program
//!   is killed the lock goes with it, and the next step puts the files back.

use std::collections::BTreeSet;
use std::fs::{File, TryLockError};
use std::path::{Path, PathBuf};
use std::process::Stdio;

use serde::{Deserialize, Serialize};

use super::change::{HowChanged, LeftOut, WorktreeError};
use super::git::{listed, Checkout};
use super::kept::About;
#[cfg(test)]
use super::steps::Cut;
use super::steps::{add_all, commit, Index, Looked, Steps};
use crate::types::WorktreeId;

/// That the change is out of a worktree, in its record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Aside {
    /// The commit it began with, whose files are there meanwhile.
    start: String,
    /// The commit with the agent's files.
    change: String,
    /// What was new beside it and in no commit. It stayed where it was.
    left_out: Vec<LeftOut>,
    /// Where the worktree's `HEAD` was.
    head: Head,
    /// Files that git would write with other bytes than they had, such as
    /// other line endings. A copy of each lies beside the worktree, named by
    /// its place in this list.
    exact: Vec<PathBuf>,
    /// Whether the agent's files are all there: none went yet, or they are
    /// back and right. Then only git's own part of the worktree is to be put
    /// back, and nothing has to hold the commit.
    files_are_there: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum Head {
    /// On a branch that the agent made, by the whole name of its ref.
    Branch(String),
    At(String),
}

/// Holds the lock that says that the change is out on purpose.
#[derive(Debug)]
pub(super) struct Out(File);

impl Out {
    /// The same lock for a git command that writes files. It may live on for
    /// a moment when this program is killed, and nobody is to put files back
    /// under it.
    pub(super) fn for_git(&self) -> std::io::Result<Stdio> {
        Ok(self.0.try_clone()?.into())
    }
}

impl Head {
    /// Has the worktree's `HEAD` be there again.
    pub(super) async fn restore(&self, files: &Checkout) -> Result<(), WorktreeError> {
        let back = match self {
            Self::Branch(name) => files.git(["symbolic-ref", "HEAD", name]),
            Self::At(commit) => files.git(["update-ref", "--no-deref", "HEAD", commit]),
        };
        back.read().await?;
        Ok(())
    }
}

impl Steps {
    /// Puts the files of a worktree back to how they were when it began.
    pub(super) async fn take_out(&self, id: &WorktreeId) -> Result<Out, WorktreeError> {
        self.in_one_piece(id).await?;
        let out = self.lock_aside(id)?;
        let looked = self.look(id).await?;
        let files = self.with_files(&looked.about)?;
        let scratch = self.place.scratch()?;
        let index = scratch.path().join("out");
        let differs = self.read_exactly(&files, &index, &looked).await?;
        let (mut about, start, change) = (looked.about, looked.start, looked.change);

        let beside = self.place.fresh_aside(id)?;
        let drafts = scratch.path().join("as-git-writes");
        let exact = keep_exact(&files, &index, &differs, &drafts, &beside).await?;
        if let Some(own) = Index::read(&files.own.join("index"))? {
            own.write(&beside.join("index"))?;
        }
        let head = head_of(&files).await?;
        // Git's tidying goes by the `HEAD` of each worktree. To a command that
        // asks git, this is the start with nothing changed.
        let mut parents = vec![start.as_str(), change.as_str()];
        let was = files.git(["rev-parse", "-q", "--verify", "HEAD^{commit}"]);
        let was = was.said().await?;
        let was = String::from_utf8_lossy(&was.out).trim().to_string();
        if !was.is_empty() {
            parents.push(&was);
        }
        let from = self.tree_of(&start).await?;
        let holds = commit(&files, &from, &parents, "An agent's change is set aside").await?;

        about.aside = Some(Aside {
            start: start.clone(),
            change: change.clone(),
            left_out: looked.left_out,
            head,
            exact,
            files_are_there: true,
        });
        self.place.save(&about)?;
        let gone = self.files_go(&mut about, &files, &index, [&holds, &change, &start], &out);
        if let Err(why) = gone.await {
            self.bring_back(id, &out).await?;
            return Err(why);
        }
        Ok(out)
    }

    /// Reads the files of a worktree into `index` in the way in which they
    /// are read when they are back, and returns the paths of the change. Fails
    /// where that isn't the change that `looked` found: it wouldn't come back
    /// right.
    pub(super) async fn read_exactly(
        &self,
        files: &Checkout,
        index: &Path,
        looked: &Looked,
    ) -> Result<BTreeSet<PathBuf>, WorktreeError> {
        let change = looked.change.as_str();
        let differs = self.differs(&looked.start, change).await?;
        let now = files_now(files, index, &looked.about, change, &differs).await?;
        let is_under = |path: &PathBuf| {
            let mut left = looked.left_out.iter().map(LeftOut::path);
            left.any(|left| path.starts_with(left) || left.starts_with(path))
        };
        let is_told_apart = now.tree == self.tree_of(change).await?
            && now.left_out == looked.left_out
            && !differs.iter().any(is_under);
        if !is_told_apart {
            let why = "what the agent changed can't be taken out and put back exactly";
            return Err(WorktreeError::Failed(why.to_string()));
        }
        Ok(differs)
    }

    async fn files_go(
        &self,
        about: &mut About,
        files: &Checkout,
        index: &Path,
        [holds, change, start]: [&str; 3],
        out: &Out,
    ) -> Result<(), WorktreeError> {
        #[cfg(test)]
        self.killed_at(Cut::AsideNoted, files, start).await;
        let hold = ["update-ref", "--no-deref", "HEAD", holds];
        files.git(hold).read().await?;
        if let Some(aside) = &mut about.aside {
            aside.files_are_there = false;
        }
        self.place.save(about)?;
        #[cfg(test)]
        self.killed_at(Cut::AsideGoing, files, start).await;
        let swap = ["read-tree", "-m", "-u", change, start];
        let swap = files.git(swap).index(index).holding(out.for_git()?);
        swap.read().await?;
        if let Some(index) = Index::read(index)? {
            index.write(&files.own.join("index"))?;
        }
        Ok(())
    }

    /// Puts the agent's files back, and takes away what came meanwhile. What
    /// git ignores stays as it is now. Returns what was in no commit and is
    /// gone.
    ///
    /// Fails where the files are not those that git holds. The mark stays
    /// then, and nothing else touches the worktree.
    pub(super) async fn bring_back(
        &self,
        id: &WorktreeId,
        out: &Out,
    ) -> Result<Vec<LeftOut>, WorktreeError> {
        let mut about = self.about(id)?;
        let Some(mut aside) = about.aside.clone() else {
            return Ok(Vec::new());
        };
        let commit = aside.change.clone();
        let back = self.all_comes_back(&mut about, &mut aside, out).await;
        back.map_err(|why| WorktreeError::NotPutBack {
            commit,
            why: why.to_string(),
        })
    }

    async fn all_comes_back(
        &self,
        about: &mut About,
        aside: &mut Aside,
        out: &Out,
    ) -> Result<Vec<LeftOut>, WorktreeError> {
        let files = self.with_files(about)?;
        let beside = self.place.aside(&about.id);
        let mut gone = Vec::new();
        if !aside.files_are_there {
            gone = self.files_come_back(&files, about, aside, out).await?;
            aside.files_are_there = true;
            about.aside = Some(aside.clone());
            self.place.save(about)?;
        }
        let own = files.own.join("index");
        match Index::read(&beside.join("index"))? {
            Some(index) => index.write(&own)?,
            None if own.exists() => std::fs::remove_file(&own)?,
            None => {}
        }
        aside.head.restore(&files).await?;
        about.aside = None;
        self.place.save(about)?;
        // Whoever comes next makes it anew.
        let _ = std::fs::remove_dir_all(beside);
        Ok(gone)
    }

    async fn files_come_back(
        &self,
        files: &Checkout,
        about: &About,
        aside: &Aside,
        out: &Out,
    ) -> Result<Vec<LeftOut>, WorktreeError> {
        let change = aside.change.as_str();
        let differs = self.differs(&aside.start, change).await?;
        let scratch = self.place.scratch()?;
        let bring = |index: &Path| -> Result<_, WorktreeError> {
            let back = files.git(["read-tree", "--reset", "-u", change]);
            Ok(back.index(index).holding(out.for_git()?).read())
        };
        #[cfg(test)]
        self.killed_at(Cut::AsideComing, files, change).await;

        // First what the agent had, and with it what it told git to ignore.
        let index = scratch.path().join("back");
        known_by_name(files, &index, change, &differs).await?;
        let refresh = ["update-index", "-q", "--refresh"];
        files.git(refresh).index(&index).said().await?;
        bring(&index)?.await?;

        // Only then it shows what came meanwhile.
        let index = scratch.path().join("new");
        let now = files_now(files, &index, about, change, &differs).await?;
        for new in &now.left_out {
            if !aside.left_out.contains(new) {
                remove(&files.top, new, &aside.left_out)?;
            }
        }
        bring(&index)?.await?;
        let beside = self.place.aside(&about.id);
        for (at, path) in aside.exact.iter().enumerate() {
            if is_file_at(&files.top, path) {
                let bytes = std::fs::read(beside.join(at.to_string()))?;
                std::fs::write(files.top.join(path), bytes)?;
            }
        }

        let index = scratch.path().join("compared");
        let now = files_now(files, &index, about, change, &differs).await?;
        let is_new = |one: &LeftOut| !aside.left_out.contains(one);
        if now.tree != self.tree_of(change).await? || now.left_out.iter().any(is_new) {
            let why = "the files are not the ones that git has";
            return Err(WorktreeError::Failed(why.to_string()));
        }
        let mut gone = aside.left_out.clone();
        gone.retain(|one| !now.left_out.contains(one));
        Ok(gone)
    }

    /// Puts the change back where a program that took it out was killed, and
    /// writes the files that were on their way where that happened then.
    pub(super) async fn in_one_piece(
        &self,
        id: &WorktreeId,
    ) -> Result<Vec<LeftOut>, WorktreeError> {
        let about = self.about(id)?;
        if about.is_in_one_piece() {
            return Ok(Vec::new());
        }
        let out = self.lock_aside(id)?;
        self.arrives(id, &out).await?;
        self.bring_back(id, &out).await
    }

    pub(super) fn lock_aside(&self, id: &WorktreeId) -> Result<Out, WorktreeError> {
        self.about(id)?;
        let file = crate::owner_only::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(self.place.aside_lock(id))?;
        match file.try_lock() {
            Ok(()) => Ok(Out(file)),
            Err(TryLockError::WouldBlock) => Err(WorktreeError::ChangeIsOut),
            Err(TryLockError::Error(error)) => Err(error.into()),
        }
    }

    /// The worktree for git, which has its files and its own part of git.
    pub(super) fn with_files(&self, about: &About) -> Result<Checkout, WorktreeError> {
        let own = about.own.clone().filter(|own| own.is_dir());
        match own {
            Some(own) if self.has_files(about) => {
                Ok(self.theirs.beside(self.place.files(&about.id), own))
            }
            _ => {
                let why = "the worktree's folder isn't there";
                Err(WorktreeError::Failed(why.to_string()))
            }
        }
    }

    /// Every path that is in one of two commits and not the same in both.
    pub(super) async fn differs(
        &self,
        start: &str,
        change: &str,
    ) -> Result<BTreeSet<PathBuf>, WorktreeError> {
        let mut paths = BTreeSet::new();
        for file in self.files_between(start, change).await? {
            if let HowChanged::Renamed(was) = file.how {
                paths.insert(was);
            }
            paths.insert(file.path);
        }
        Ok(paths)
    }

    /// Waits here to be killed where a test asks for it. Halfway through the
    /// files means that one of those of `commit` is there already.
    #[cfg(test)]
    pub(super) async fn killed_at(&self, at: Cut, files: &Checkout, commit: &str) {
        if self.cut != Some(at) {
            return;
        }
        if !matches!(at, Cut::AsideNoted | Cut::VersionNoted) {
            let scratch = self.place.scratch().expect("a folder");
            let index = scratch.path().join("halfway");
            let one = ["checkout", commit, "--", "short.txt"];
            let put = files.git(one).index(&index).read().await;
            put.expect("one file is written");
        }
        super::tests::aside::waits_to_be_killed().await;
    }
}

/// What is in a worktree.
struct Now {
    tree: String,
    left_out: Vec<LeftOut>,
}

/// Fills the new `index` with the files as they are now.
async fn files_now(
    files: &Checkout,
    index: &Path,
    about: &About,
    change: &str,
    differs: &BTreeSet<PathBuf>,
) -> Result<Now, WorktreeError> {
    known_by_name(files, index, change, differs).await?;
    let left_out = add_all(files, index, &about.empty).await?;
    let tree = files.git(["write-tree"]).index(index).line().await?;
    Ok(Now { tree, left_out })
}

/// Fills the new `index` with the files of `change`, and with those of
/// `differs` as they are now. They are looked at by name, because git may
/// ignore one of them.
pub(super) async fn known_by_name(
    files: &Checkout,
    index: &Path,
    change: &str,
    differs: &BTreeSet<PathBuf>,
) -> Result<(), WorktreeError> {
    let fill = files.git(["read-tree", change]).index(index);
    fill.read().await?;
    let (there, gone): (Vec<_>, Vec<_>) = differs
        .iter()
        .map(PathBuf::as_path)
        .partition(|path| is_file_at(&files.top, path));
    for (how, paths) in [("--force-remove", gone), ("--add", there)] {
        let said = ["update-index", how, "-z", "--stdin"];
        let said = files.git(said).index(index).input(listed(paths));
        said.read().await?;
    }
    Ok(())
}

/// Whether there is a file or a link at `path` itself, and not behind a link.
fn is_file_at(top: &Path, path: &Path) -> bool {
    let kind = |path: &Path| std::fs::symlink_metadata(top.join(path)).map(|it| it.file_type());
    let mut folders = path.ancestors().skip(1);
    folders.all(|folder| kind(folder).is_ok_and(|kind| kind.is_dir()))
        && kind(path).is_ok_and(|kind| kind.is_file() || kind.is_symlink())
}

/// Copies the files to `beside` that git would write with other bytes than
/// they have, and returns which they are. `drafts` is where git writes them
/// for that.
async fn keep_exact(
    files: &Checkout,
    index: &Path,
    differs: &BTreeSet<PathBuf>,
    drafts: &Path,
    beside: &Path,
) -> Result<Vec<PathBuf>, WorktreeError> {
    let is_plain = |path: &Path| is_file_at(&files.top, path) && !files.top.join(path).is_symlink();
    let plain: Vec<&Path> = differs
        .iter()
        .map(PathBuf::as_path)
        .filter(|path| is_plain(path))
        .collect();
    std::fs::create_dir_all(drafts)?;
    let mut prefix = std::ffi::OsString::from("--prefix=");
    prefix.push(drafts);
    prefix.push("/");
    let write = files.git(["checkout-index", "-z", "--stdin"]);
    let write = write.arg(prefix).index(index);
    write.input(listed(plain.iter().copied())).read().await?;
    let mut exact = Vec::new();
    for path in plain {
        let bytes = std::fs::read(files.top.join(path))?;
        if std::fs::read(drafts.join(path))? != bytes {
            super::kept::write_whole(&beside.join(exact.len().to_string()), &bytes)?;
            exact.push(path.to_path_buf());
        }
    }
    Ok(exact)
}

pub(super) async fn head_of(files: &Checkout) -> Result<Head, WorktreeError> {
    let branch = files.git(["symbolic-ref", "-q", "HEAD"]).said().await?;
    if branch.code == Some(0) {
        let name = String::from_utf8_lossy(&branch.out).trim().to_string();
        return Ok(Head::Branch(name));
    }
    let at = files.git(["rev-parse", "-q", "--verify", "HEAD"]);
    Ok(Head::At(at.line().await?))
}

/// Takes away something new that is in no index. `kept` was there before.
fn remove(top: &Path, new: &LeftOut, kept: &[LeftOut]) -> Result<(), WorktreeError> {
    let path = new.path();
    if kept.iter().any(|one| one.path().starts_with(path)) {
        let why = format!("{} became a repository of its own", path.display());
        return Err(WorktreeError::Failed(why));
    }
    match new {
        LeftOut::TooLarge(path) => std::fs::remove_file(top.join(path))?,
        LeftOut::Repository(path) => std::fs::remove_dir_all(top.join(path))?,
    }
    Ok(())
}
