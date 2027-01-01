//! Bringing a change to the person's folder.
//!
//! The person may have edits that they haven't committed, also in a file the
//! change touches. So a change is applied to three things, each by itself:
//! to the last commit of their branch, to their index, and to the files in
//! their folder. The first becomes the new commit. The other two keep what
//! the person had there, and the difference between them and the commit is
//! what it was before. All three are worked out by git without a file
//! written. When one of them clashes, nothing happened.
//!
//! # A program that is killed
//!
//! What is about to be written is noted down first, and git's own lock on
//! the index is held until the end, so that no other git command switches
//! the branch or commits meanwhile. The files come first, then the branch,
//! then the index. The branch decides. Until it has moved, the next start
//! puts the files back, and the change can be merged again. Once it has, the
//! next start writes the index and is done.

use std::collections::{HashMap, HashSet};
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::change::{MergeAs, Merged, MergesInto, NotKept, NotMerged, WorktreeError};
use super::from::Gone;
use super::git::{listed, parts, path_of, GitFailed};
use super::kept::write_whole;
use super::steps::{commit, Cut, Index, Looked, Steps};
use crate::types::WorktreeId;

/// How often a step looks for the lock on the index, and how long it waits
/// in between: three seconds in all, and less in a test that waits in vain.
const LOOKS_AT_LOCK: u32 = if cfg!(test) { 20 } else { 60 };
const BETWEEN_LOOKS: Duration = Duration::from_millis(50);

/// What a merge has written down about itself.
const PLAN: &str = "plan.json";
/// The person's index before it.
const INDEX_BEFORE: &str = "index.before";
/// Their index after it.
const INDEX_AFTER: &str = "index.after";

/// How a change would come to the person's folder.
pub(super) struct Fit {
    branch: Option<String>,
    head: String,
    /// The branch's files with the change, or the files that clash.
    commit: Result<String, Vec<PathBuf>>,
    /// The same of the index: its files before, and with the change.
    index_before: String,
    index: Result<String, Vec<PathBuf>>,
    /// The same of the folder.
    folder_before: String,
    folder: Result<String, Vec<PathBuf>>,
    /// An index that knows the files in the folder.
    knows_folder: PathBuf,
    /// The index as it was read.
    index_was: Option<Index>,
}

impl Fit {
    /// The branch's last commit.
    pub(super) fn head(&self) -> &str {
        &self.head
    }
}

/// What is written down before the first file is.
#[derive(Debug, Serialize, Deserialize)]
struct Plan {
    /// The files in the folder before and after, as trees of git's.
    before: String,
    after: String,
    /// The branch, where it was, and the new commit. `None` for a change
    /// that comes as edits.
    commit: Option<NewCommit>,
    /// Whether the files are all written, for a change that comes as edits.
    is_written: bool,
}

/// How a merge that was cut off ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Settled {
    /// The person has the change.
    Merged,
    /// The folder is as it was, but for these files. Somebody else changed
    /// them meanwhile, and they stay as they are.
    PutBack(Vec<PathBuf>),
}

#[derive(Debug, Serialize, Deserialize)]
struct NewCommit {
    branch: String,
    was: String,
    is: String,
}

impl Steps {
    /// Tries the change on what the person has now. Writes nothing.
    pub(super) async fn try_on(&self, looked: &Looked, scratch: &Path) -> Result<Fit, NotMerged> {
        let marked = self.still_clashes(looked).await?;
        if !marked.is_empty() {
            return Err(NotMerged::StillClashes(marked));
        }
        if let Some(after) = &looked.began.after {
            // Its files would clash, or, worse, half of the other change
            // would be missing without a clash.
            return Err(NotMerged::ComesAfter {
                made_for: after.made_for.clone(),
            });
        }
        if let Some(what) = self.unfinished() {
            return Err(NotMerged::Unfinished(what.to_string()));
        }
        let git = |asked: &[&str]| self.theirs.git(asked);
        let unmerged = git(&["ls-files", "-z", "--unmerged"]).read().await?;
        if !unmerged.is_empty() {
            return Err(NotMerged::Unfinished("merge".to_string()));
        }
        let branch = self.branch().await?;
        let head = git(&["rev-parse", "-q", "--verify", "HEAD^{commit}"]);
        let head = head.line().await?;
        let index_was = self.their_index()?;

        let index = scratch.join("index");
        if let Some(was) = &index_was {
            was.write(&index)?;
        }
        let index_before = git(&["write-tree"]).index(&index).line().await?;
        let folder = self.files_now(&self.theirs, scratch, "folder").await?;
        let (knows_folder, folder_before) = (folder.index, folder.tree);
        let head_tree = self.tree_of(&head).await?;
        let (start, change) = (&looked.start, &looked.change);
        Ok(Fit {
            commit: self.applied(start, change, &head_tree).await?,
            index: self.applied(start, change, &index_before).await?,
            folder: self.applied(start, change, &folder_before).await?,
            branch,
            head,
            index_before,
            folder_before,
            knows_folder,
            index_was,
        })
    }

    /// `files` with what changed from `start` to `change` on top, or the files
    /// in which the two clash.
    pub(super) async fn applied(
        &self,
        start: &str,
        change: &str,
        files: &str,
    ) -> Result<Result<String, Vec<PathBuf>>, GitFailed> {
        if self.tree_of(start).await? == files {
            return Ok(Ok(self.tree_of(change).await?));
        }
        // Both come from the commit the worktree started with, so git takes
        // that for what they have in common, whatever the branch looks like.
        let ours = commit(&self.theirs, files, &[start], "What is there").await?;
        let asked = [
            "merge-tree",
            "--write-tree",
            "-z",
            "--name-only",
            "--no-messages",
        ];
        let said = self.theirs.git(asked).arg(ours).arg(change);
        let said = said.said().await?;
        let mut named = parts(&said.out)
            .map(<[u8]>::to_vec)
            .collect::<Vec<_>>()
            .into_iter();
        let tree = named
            .next()
            .map(|tree| String::from_utf8_lossy(&tree).into_owned());
        match (said.code, tree) {
            (Some(0), Some(tree)) => Ok(Ok(tree)),
            (Some(1), Some(_)) => {
                let mut files: Vec<PathBuf> = named.map(|name| path_of(&name)).collect();
                files.sort();
                files.dedup();
                Ok(Err(files))
            }
            _ => Err(said.failed("merge-tree")),
        }
    }

    /// Whether what `try_on` found can be merged as a commit, and into what.
    pub(super) async fn judge(&self, looked: &Looked, fit: &Fit) -> Result<MergesInto, NotMerged> {
        let head_tree = self.tree_of(&fit.head).await?;
        let edited = self.names_between(&head_tree, &fit.folder_before).await?;
        let edited: HashSet<PathBuf> = edited.into_iter().map(|(_, path)| path).collect();
        // What it began with came as edits. A commit of this one alone would
        // be half of the two.
        let waits = looked.began.edits.iter();
        let waits: Vec<_> = waits.filter(|path| edited.contains(*path)).collect();
        if !waits.is_empty() {
            let waits = waits.into_iter().cloned().collect();
            return Err(NotMerged::NeedsEditsCommitted(waits));
        }
        let (merged, folder) = match (&fit.commit, &fit.folder) {
            (Ok(merged), Ok(folder)) => (merged, folder),
            (Err(files), Ok(_)) if fit.folder_before != head_tree => {
                return Err(NotMerged::NeedsEditsCommitted(files.clone()));
            }
            (Err(files), _) => return Err(NotMerged::Clashes(files.clone())),
            (Ok(_), Err(files)) => return Err(NotMerged::InTheWay(files.clone())),
        };
        if *merged == head_tree {
            return Err(NotMerged::Nothing);
        }
        if let Err(files) = &fit.index {
            return Err(NotMerged::InTheWay(files.clone()));
        }
        self.way_is_clear(&fit.folder_before, folder).await?;
        let Some(branch) = fit.branch.clone() else {
            return Err(NotMerged::OtherBranch { now: None });
        };
        let touched = self.names_between(&head_tree, merged).await?;
        let touched = touched.into_iter().map(|(_, path)| path);
        Ok(MergesInto {
            branch,
            moved_on: fit.head != looked.about.head,
            beside_edits: touched.filter(|path| edited.contains(path)).collect(),
        })
    }

    /// Merges what `looked` found.
    pub(super) async fn merge(
        &self,
        looked: &mut Looked,
        onto: &str,
        how: MergeAs,
    ) -> Result<Merged, NotMerged> {
        let scratch = self.place.scratch()?;
        let fit = self.try_on(looked, scratch.path()).await?;
        self.write_tried(looked, fit, onto, how).await
    }

    /// Merges what was tried on.
    pub(super) async fn write_tried(
        &self,
        looked: &mut Looked,
        fit: Fit,
        onto: &str,
        how: MergeAs,
    ) -> Result<Merged, NotMerged> {
        if fit.branch.as_deref() != Some(onto) {
            return Err(NotMerged::OtherBranch { now: fit.branch });
        }
        let (after, commit) = match &how {
            MergeAs::Edits => {
                let after = match &fit.folder {
                    Ok(after) => after.clone(),
                    Err(files) => return Err(NotMerged::InTheWay(files.clone())),
                };
                if after == fit.folder_before {
                    return Err(NotMerged::Nothing);
                }
                self.way_is_clear(&fit.folder_before, &after).await?;
                (after, None)
            }
            MergeAs::Commit(message) => {
                self.judge(looked, &fit).await?;
                let (Ok(merged), Ok(after)) = (&fit.commit, &fit.folder) else {
                    return Err(NotMerged::Nothing);
                };
                let is = self.commit_theirs(merged, &fit.head, message).await?;
                let is = is.ok_or(NotMerged::NobodyToCommitAs)?;
                let commit = NewCommit {
                    branch: format!("refs/heads/{onto}"),
                    was: fit.head.clone(),
                    is,
                };
                (after.clone(), Some(commit))
            }
        };
        let plan = Plan {
            before: fit.folder_before.clone(),
            after,
            commit,
            is_written: false,
        };
        self.write(&looked.about.id, &fit, &plan).await?;
        let merged = Merged {
            branch: onto.to_string(),
            is_unsigned: plan.commit.is_some() && self.wants_signing().await,
            commit: plan.commit.map(|commit| commit.is),
        };
        let gone = match &merged.commit {
            Some(_) => Gone::Merged,
            None => Gone::AsEdits,
        };
        if let Err(error) = self.hand_on(&looked.about, gone).await {
            tracing::warn!(%error, "a worktree that began from a merged one was not told");
        }
        // The person has the change. What is left of the worktree goes at
        // the next start if it doesn't now.
        if let Err(error) = self.away(&mut looked.about).await {
            tracing::warn!(%error, "part of a merged worktree was left behind");
        }
        Ok(merged)
    }

    /// Makes a commit in the person's name. `None` when git doesn't know it.
    async fn commit_theirs(
        &self,
        tree: &str,
        parent: &str,
        message: &str,
    ) -> Result<Option<String>, GitFailed> {
        let who = self.theirs.git(["var", "GIT_AUTHOR_IDENT"]);
        if who.said().await?.code != Some(0) {
            return Ok(None);
        }
        let git = self.theirs.git(["commit-tree", tree, "-p", parent]);
        let commit = git.input(format!("{}\n", message.trim())).line().await?;
        Ok(Some(commit))
    }

    /// Makes the branch `name` out of what `looked` found, and takes the
    /// worktree away.
    pub(super) async fn keep(
        &self,
        looked: &mut Looked,
        name: &str,
        message: &str,
    ) -> Result<(), NotKept> {
        let tree = self.tree_of(&looked.change).await?;
        if tree == self.tree_of(&looked.start).await? {
            return Err(NotKept::Nothing);
        }
        let asked = ["check-ref-format", "--branch", name];
        let said = self.theirs.git(asked).said().await?;
        // It says another name for `@{-1}`, the branch they were on before.
        if said.code != Some(0) || said.out.trim_ascii_end() != name.as_bytes() {
            return Err(NotKept::NotAName);
        }
        let commit = self.commit_theirs(&tree, &looked.start, message).await?;
        let commit = commit.ok_or(NotKept::NobodyToCommitAs)?;
        let branch = format!("refs/heads/{name}");
        let asked = ["show-ref", "--verify", "--quiet", &branch];
        if self.theirs.git(asked).said().await?.code == Some(0) {
            return Err(NotKept::NameTaken);
        }
        // Nothing may be there, also not one made in this moment.
        let nothing = "0".repeat(commit.len());
        let asked = ["update-ref", &branch, &commit, &nothing];
        self.theirs.git(asked).read().await?;
        let gone = Gone::Away {
            kept_as: Some(name.to_string()),
        };
        if let Err(error) = self.hand_on(&looked.about, gone).await {
            tracing::warn!(%error, "a worktree that began from a kept one was not told");
        }
        if let Err(error) = self.away(&mut looked.about).await {
            tracing::warn!(%error, "part of a worktree that became a branch was left behind");
        }
        Ok(())
    }

    pub(super) async fn wants_signing(&self) -> bool {
        let asked = ["config", "--type=bool", "--get", "commit.gpgsign"];
        let said = self.theirs.git(asked).line().await;
        said.is_ok_and(|said| said == "true")
    }

    /// Writes the change. When something stops it, the folder is put back.
    async fn write(&self, id: &WorktreeId, fit: &Fit, plan: &Plan) -> Result<(), NotMerged> {
        let notes = self.place.merge(id);
        crate::owner_only::create_dir_all(&notes)?;
        if let Some(was) = &fit.index_was {
            was.write(&notes.join(INDEX_BEFORE))?;
        }
        note(&notes, plan)?;
        self.stop_at(Cut::Noted)?;
        if !self.wait_for_index(id).await? {
            std::fs::remove_dir_all(&notes)?;
            return Err(NotMerged::GitIsBusy);
        }
        // From here on nobody else commits or switches. What they did since
        // the change was tried shows now.
        let written = match self.is_still_free(&notes, fit, plan).await {
            Ok(false) => {
                // Not a file was written.
                self.unlock_index(&notes)?;
                std::fs::remove_dir_all(&notes)?;
                return Err(NotMerged::MovedOn);
            }
            Ok(true) => self.write_all(&notes, fit, plan).await,
            Err(error) => Err(error.into()),
        };
        let Err(why) = written else {
            return Ok(());
        };
        #[cfg(test)]
        if self.cut.is_some() {
            return Err(why);
        }
        match self.settle(id).await? {
            Settled::Merged => Ok(()),
            Settled::PutBack(left) if left.is_empty() => Err(why),
            Settled::PutBack(left) => Err(NotMerged::Left(left)),
        }
    }

    /// Ends a merge where a test has the program killed.
    #[cfg_attr(not(test), allow(clippy::unused_self, clippy::unnecessary_wraps))]
    fn stop_at(&self, at: Cut) -> Result<(), NotMerged> {
        #[cfg(test)]
        if self.cut == Some(at) {
            return Err(NotMerged::Failed(WorktreeError::Failed("cut off".into())));
        }
        let _ = at;
        Ok(())
    }

    async fn write_all(&self, notes: &Path, fit: &Fit, plan: &Plan) -> Result<(), NotMerged> {
        self.stop_at(Cut::Locked)?;
        let asked = ["read-tree", "-m", "-u", &plan.before, &plan.after];
        self.theirs
            .git(asked)
            .index(&fit.knows_folder)
            .read()
            .await?;
        self.stop_at(Cut::FilesWritten)?;
        let Some(commit) = &plan.commit else {
            let is_written = true;
            let plan = Plan {
                before: plan.before.clone(),
                after: plan.after.clone(),
                commit: None,
                is_written,
            };
            note(notes, &plan)?;
            self.unlock_index(notes)?;
            std::fs::remove_dir_all(notes)?;
            return Ok(());
        };
        let Ok(index) = &fit.index else {
            return Err(NotMerged::InTheWay(Vec::new()));
        };
        self.make_index(notes, &fit.index_before, index).await?;
        self.stop_at(Cut::IndexMade)?;
        let why = "merge: what an agent changed, by acton-ai";
        let asked = [
            "update-ref",
            "-m",
            why,
            &commit.branch,
            &commit.is,
            &commit.was,
        ];
        if self.theirs.git(asked).said().await?.code != Some(0) {
            return Err(NotMerged::MovedOn);
        }
        // The branch has moved: from here on it only goes forward.
        self.stop_at(Cut::BranchMoved)?;
        self.install_index(notes)?;
        std::fs::remove_dir_all(notes)?;
        Ok(())
    }

    /// Makes the person's index as it is after the merge, beside the notes.
    async fn make_index(&self, notes: &Path, before: &str, after: &str) -> Result<(), NotMerged> {
        let draft = notes.join("index.draft");
        if let Some(was) = Index::read(&notes.join(INDEX_BEFORE))? {
            was.write(&draft)?;
        }
        // Entries that stay keep what git knows of their files.
        let asked = ["read-tree", "-m", "-i", before, after];
        self.theirs.git(asked).index(&draft).read().await?;
        // It says no when a file differs from the index, as the person's
        // edits do.
        let refresh = self.theirs.git(["update-index", "-q", "--refresh"]);
        refresh.index(&draft).said().await?;
        std::fs::rename(draft, notes.join(INDEX_AFTER))?;
        Ok(())
    }

    /// Whether the branch, the index and every file that will be written are
    /// still what the change was tried on.
    async fn is_still_free(
        &self,
        notes: &Path,
        fit: &Fit,
        plan: &Plan,
    ) -> Result<bool, WorktreeError> {
        if !self.is_as_it_was(notes, fit).await? {
            return Ok(false);
        }
        let asked = ["read-tree", "-n", "-m", "-u", &plan.before, &plan.after];
        let tried = self.theirs.git(asked).index(&fit.knows_folder);
        Ok(tried.said().await?.code == Some(0))
    }

    /// Whether the branch and the index are still what the change was tried
    /// on.
    async fn is_as_it_was(&self, notes: &Path, fit: &Fit) -> Result<bool, WorktreeError> {
        let head = self.theirs.git(["rev-parse", "HEAD"]).line().await?;
        if head != fit.head || self.branch().await? != fit.branch {
            return Ok(false);
        }
        let now = self.their_index()?;
        if now == fit.index_was {
            return Ok(true);
        }
        // Looking is enough for git to write the index anew, and editors
        // have it look all the time. What counts is what it says.
        let Some(now) = now else {
            return Ok(false);
        };
        let before = notes.join(INDEX_BEFORE);
        now.write(&before)?;
        let tree = self
            .theirs
            .git(["write-tree"])
            .index(&before)
            .said()
            .await?;
        let tree = String::from_utf8_lossy(&tree.out).trim().to_string();
        // Working that out can write to it.
        now.write(&before)?;
        Ok(tree == fit.index_before)
    }

    /// Finishes or undoes a merge that was cut off, as far as it got.
    pub(super) async fn settle(&self, id: &WorktreeId) -> Result<Settled, WorktreeError> {
        let notes = self.place.merge(id);
        let plan: Plan = match std::fs::read(notes.join(PLAN)) {
            Ok(text) => serde_json::from_slice(&text).map_err(io::Error::from)?,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                // Nothing was written yet.
                match std::fs::remove_dir_all(&notes) {
                    Err(error) if error.kind() != io::ErrorKind::NotFound => {
                        return Err(error.into());
                    }
                    _ => return Ok(Settled::PutBack(Vec::new())),
                }
            }
            Err(error) => return Err(error.into()),
        };
        let mut looks = 0;
        while !self.is_ours_to_lock(&notes)? {
            if looks == LOOKS_AT_LOCK {
                return Err(WorktreeError::Failed(NotMerged::GitIsBusy.to_string()));
            }
            looks += 1;
            tokio::time::sleep(BETWEEN_LOOKS).await;
        }
        let is_merged = match &plan.commit {
            Some(commit) => {
                let asked = ["merge-base", "--is-ancestor", &commit.is, &commit.branch];
                self.theirs.git(asked).said().await?.code == Some(0)
            }
            None => plan.is_written,
        };
        let settled = if is_merged {
            let was = Index::read(&notes.join(INDEX_BEFORE))?.map(|was| was.bytes);
            let is = self.their_index()?.map(|is| is.bytes);
            if plan.commit.is_some() && is == was {
                self.install_index(&notes)?;
            }
            Settled::Merged
        } else {
            Settled::PutBack(self.put_back(&plan).await?)
        };
        self.unlock_index(&notes)?;
        std::fs::remove_dir_all(&notes)?;
        if is_merged {
            let mut about = self.place.read(id)?;
            let gone = match &plan.commit {
                Some(_) => Gone::Merged,
                None => Gone::AsEdits,
            };
            self.hand_on(&about, gone).await?;
            self.away(&mut about).await?;
        }
        Ok(settled)
    }

    /// Puts the files back that a merge wrote.
    async fn put_back(&self, plan: &Plan) -> Result<Vec<PathBuf>, WorktreeError> {
        let scratch = self.place.scratch()?;
        let (now, was) = (scratch.path().join("now"), scratch.path().join("was"));
        let git = |asked: &[&str]| self.theirs.git(asked);
        for index in [&now, &was] {
            git(&["read-tree", &plan.before])
                .index(index)
                .read()
                .await?;
        }
        let touched = self.names_between(&plan.before, &plan.after).await?;
        let touched: Vec<PathBuf> = touched.into_iter().map(|(_, path)| path).collect();
        let names = listed(touched.iter().map(PathBuf::as_path));
        let asked = [
            "update-index",
            "--add",
            "--remove",
            "--replace",
            "-z",
            "--stdin",
        ];
        git(&asked).index(&now).input(names).read().await?;

        let there = git(&["ls-files", "-z", "--stage"])
            .index(&now)
            .read()
            .await?;
        let there = entries(&there);
        let list = ["ls-tree", "-r", "-z", "--full-tree"];
        let before = git(&list).arg(&plan.before).read().await?;
        let after = git(&list).arg(&plan.after).read().await?;
        let (before, after) = (entries(&before), entries(&after));

        let (mut gone, mut back, mut left) = (Vec::new(), Vec::new(), Vec::new());
        for path in touched {
            let (is, was, came) = (there.get(&path), before.get(&path), after.get(&path));
            if is == was {
                continue;
            }
            let is_ours = match (is, came) {
                // Git takes a file away before it writes the new one.
                (None, _) => true,
                (Some(is), Some(came)) if is == came => true,
                (Some(_), Some(came)) => self.is_begun(&path, came).await?,
                (Some(_), None) => false,
            };
            match (is_ours, was) {
                (false, _) => left.push(path),
                (true, Some(_)) => back.push(path),
                (true, None) => gone.push(path),
            }
        }
        for path in &gone {
            self.take_away(path)?;
        }
        if !back.is_empty() {
            let names = listed(back.iter().map(PathBuf::as_path));
            let asked = ["checkout-index", "-f", "-q", "-z", "--stdin"];
            git(&asked).index(&was).input(names).read().await?;
        }
        Ok(left)
    }

    /// Whether the file at `path` is the beginning of the one git was
    /// writing there.
    async fn is_begun(&self, path: &Path, entry: &Entry) -> Result<bool, WorktreeError> {
        let at = self.theirs.top.join(path);
        if !std::fs::symlink_metadata(&at).is_ok_and(|about| about.is_file()) {
            return Ok(false);
        }
        let mut asked = std::ffi::OsString::from("--path=");
        asked.push(path);
        let git = self.theirs.git(["cat-file", "--filters"]).arg(asked);
        let whole = git.arg(&entry.blob).read().await?;
        Ok(whole.starts_with(&std::fs::read(at)?))
    }

    /// Removes a file that came with a merge, and the folders it was alone
    /// in.
    fn take_away(&self, path: &Path) -> io::Result<()> {
        match std::fs::remove_file(self.theirs.top.join(path)) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
            _ => {}
        }
        let above = path.ancestors().skip(1);
        for folder in above.take_while(|folder| !folder.as_os_str().is_empty()) {
            if std::fs::remove_dir(self.theirs.top.join(folder)).is_err() {
                break;
            }
        }
        Ok(())
    }

    /// Says so when a file of the person's that git doesn't know lies where
    /// the merge would write. Git itself writes over one that it ignores.
    async fn way_is_clear(&self, before: &str, after: &str) -> Result<(), NotMerged> {
        let changes = self.names_between(before, after).await?;
        let goes: HashSet<&Path> = changes
            .iter()
            .filter(|(how, _)| *how == b'D')
            .map(|(_, path)| path.as_path())
            .collect();
        let mut in_the_way: Vec<PathBuf> = Vec::new();
        for (how, path) in &changes {
            let is_closed = self.closed.iter().any(|closed| path.starts_with(closed));
            if is_closed || (*how == b'A' && is_taken(&self.theirs.top, path, &goes)) {
                in_the_way.push(path.clone());
            }
        }
        match in_the_way.is_empty() {
            true => Ok(()),
            false => Err(NotMerged::InTheWay(in_the_way)),
        }
    }

    /// The files that differ between two trees, each with git's letter for
    /// how. A file with a new name is one that went and one that came.
    pub(super) async fn names_between(
        &self,
        from: &str,
        to: &str,
    ) -> Result<Vec<(u8, PathBuf)>, GitFailed> {
        let asked = [
            "diff-tree",
            "-r",
            "-z",
            "--name-status",
            "--no-renames",
            from,
            to,
        ];
        let said = self.theirs.git(asked).read().await?;
        let words: Vec<&[u8]> = parts(&said).collect();
        let (pairs, _) = words.as_chunks::<2>();
        Ok(pairs
            .iter()
            .map(|[how, path]| (how.first().copied().unwrap_or(b'M'), path_of(path)))
            .collect())
    }

    /// What the folder is in the middle of, in git's word for it.
    fn unfinished(&self) -> Option<&'static str> {
        let marks = [
            ("MERGE_HEAD", "merge"),
            ("rebase-merge", "rebase"),
            ("rebase-apply", "rebase"),
            ("CHERRY_PICK_HEAD", "cherry-pick"),
            ("REVERT_HEAD", "revert"),
        ];
        let is_there = |mark: &str| self.theirs.own.join(mark).exists();
        marks
            .into_iter()
            .find_map(|(mark, what)| is_there(mark).then_some(what))
    }

    fn their_index(&self) -> io::Result<Option<Index>> {
        Index::read(&self.theirs.own.join("index"))
    }

    fn index_lock(&self) -> PathBuf {
        self.theirs.own.join("index.lock")
    }

    /// Takes the lock on the index. An editor that asks git for the state of
    /// the folder has it for a moment, again and again. `false` when a git
    /// command keeps it.
    async fn wait_for_index(&self, id: &WorktreeId) -> io::Result<bool> {
        for _ in 0..LOOKS_AT_LOCK {
            if self.lock_index(id)? {
                return Ok(true);
            }
            tokio::time::sleep(BETWEEN_LOOKS).await;
        }
        self.lock_index(id)
    }

    /// Takes the lock that git commands take before they change the index.
    /// `false` when one of them has it.
    fn lock_index(&self, id: &WorktreeId) -> io::Result<bool> {
        // The lock is there with its owner's name in it or not at all.
        let mut draft = tempfile::NamedTempFile::new_in(&self.theirs.own)?;
        draft.write_all(mark_of(&id.to_string()).as_bytes())?;
        draft.as_file().sync_all()?;
        match draft.persist_noclobber(self.index_lock()) {
            Ok(_) => Ok(true),
            Err(error) if error.error.kind() == io::ErrorKind::AlreadyExists => Ok(false),
            Err(error) => Err(error.error),
        }
    }

    /// Whether the lock on the index is free or the one that the merge noted
    /// down in `notes` took.
    fn is_ours_to_lock(&self, notes: &Path) -> io::Result<bool> {
        let Some(holds) = read(&self.index_lock())? else {
            return Ok(true);
        };
        let id = notes.parent().and_then(Path::file_name);
        let is_marked = id.is_some_and(|id| holds == mark_of(&id.to_string_lossy()).into_bytes());
        Ok(is_marked || read(&notes.join(INDEX_AFTER))?.is_some_and(|after| after == holds))
    }

    /// Gives the lock back.
    fn unlock_index(&self, notes: &Path) -> io::Result<()> {
        if !self.is_ours_to_lock(notes)? {
            return Ok(());
        }
        match std::fs::remove_file(self.index_lock()) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
            _ => Ok(()),
        }
    }

    /// Puts the index in place that the merge made. Git's way: it is written
    /// where the lock is, and takes the index's name.
    fn install_index(&self, notes: &Path) -> io::Result<()> {
        let index = self.theirs.own.join("index");
        let made = Index::read(&notes.join(INDEX_AFTER))?;
        let made = made.ok_or_else(|| io::Error::other("the new index is gone"))?;
        let mut draft = tempfile::NamedTempFile::new_in(&self.theirs.own)?;
        made.write_in(draft.as_file_mut())?;
        if let Ok(about) = std::fs::metadata(&index) {
            std::fs::set_permissions(draft.path(), about.permissions())?;
        }
        draft
            .persist(self.index_lock())
            .map_err(|error| error.error)?;
        std::fs::rename(self.index_lock(), index)
    }
}

/// What a lock of ours says.
const MARK: &str = "held by acton-ai for ";

fn mark_of(id: &str) -> String {
    format!("{MARK}{id}\n")
}

fn note(notes: &Path, plan: &Plan) -> io::Result<()> {
    write_whole(&notes.join(PLAN), &serde_json::to_vec(plan)?)
}

fn read(path: &Path) -> io::Result<Option<Vec<u8>>> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

/// A file as git knows it.
#[derive(Debug, PartialEq, Eq)]
struct Entry {
    mode: String,
    blob: String,
}

/// The files in a list of `ls-tree` or `ls-files --stage`.
fn entries(list: &[u8]) -> HashMap<PathBuf, Entry> {
    let entries = parts(list).filter_map(|entry| {
        let mut halves = entry.splitn(2, |byte| *byte == b'\t');
        let about = String::from_utf8_lossy(halves.next()?).into_owned();
        let path = path_of(halves.next()?);
        let mut words = about.split(' ');
        let mode = words.next()?.to_string();
        // `ls-tree` names the kind before the id, `ls-files` the stage
        // after it.
        let blob = words.find(|word| word.len() >= 40)?.to_string();
        Some((path, Entry { mode, blob }))
    });
    entries.collect()
}

/// Whether something lies at `path` in `top`, or in the place of a folder
/// on the way to it, that isn't among what `goes`.
pub(super) fn is_taken(top: &Path, path: &Path, goes: &HashSet<&Path>) -> bool {
    let folders: Vec<&Path> = path.ancestors().skip(1).collect();
    for folder in folders.into_iter().rev() {
        match std::fs::symlink_metadata(top.join(folder)) {
            Err(_) => return false,
            Ok(about) if about.is_dir() => {}
            Ok(_) => return !goes.contains(folder),
        }
    }
    match std::fs::symlink_metadata(top.join(path)) {
        Err(_) => false,
        Ok(about) if about.is_dir() => !all_go(top, path, goes),
        // A disk that doesn't tell `a` from `A` shows the file that is
        // about to get the other name.
        Ok(_) => {
            let same = |gone: &&&Path| {
                let (gone, path) = (gone.to_string_lossy(), path.to_string_lossy());
                gone.to_lowercase() == path.to_lowercase()
            };
            !goes.iter().any(|gone| same(&gone))
        }
    }
}

/// Whether every file in `folder` of `top` is among what `goes`.
fn all_go(top: &Path, folder: &Path, goes: &HashSet<&Path>) -> bool {
    let Ok(entries) = std::fs::read_dir(top.join(folder)) else {
        return false;
    };
    entries.flatten().all(|entry| {
        let path = folder.join(entry.file_name());
        match entry.file_type() {
            Ok(kind) if kind.is_dir() => all_go(top, &path, goes),
            _ => goes.contains(path.as_path()),
        }
    })
}
