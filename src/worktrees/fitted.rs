//! Fitting a change to the branch where both changed the same places.
//!
//! The worktree begins anew at the branch's last commit, with what the agent
//! had changed on top. Where the two clash, its files get git's marks, and the
//! agent puts that right.
//!
//! What was there before stays as a [`Version`], so that the person can go
//! back to it. There are two at most, and a step back or forth swaps them.
//! Git alone has the other one. An entry of git's own for a worktree without
//! files holds its commits: the `HEAD` of the agent's worktree can't, because
//! it is the agent's, and a ref would go along with `git push --mirror`.
//!
//! All commits are made before the first file is written, and a mark in the
//! worktree's record says where the files go. The next step with a worktree
//! whose files are on their way writes them anew.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::aside::{head_of, known_by_name, Head, Out};
use super::change::{
    ChangedFile, Fitted, HowChanged, LeftOut, NotFitted, NotMarked, NotMerged, SideDid,
    WorktreeError,
};
use super::git::{parts, path_of, Checkout, GitFailed};
use super::kept::About;
use super::merge::is_taken;
#[cfg(test)]
use super::steps::Cut;
use super::steps::{commit, literally, Index, Looked, Steps};
use crate::types::WorktreeId;

/// The most commits that are named.
const MOST_COMMITS: usize = 10;

/// What a worktree began with and what the agent made of it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Version {
    /// The branch the person was on, and its last commit then.
    branch: Option<String>,
    head: String,
    start: String,
    change: String,
    /// Where the worktree's own `HEAD` was.
    on: Head,
    clash: Option<Clash>,
}

/// Where a change clashed when it was fitted to the branch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Clash {
    /// The names of the two sides in git's marks. Both are ids of commits
    /// that only this step made, so no file has one of them by chance.
    sides: [String; 2],
    files: Vec<PathBuf>,
    /// Those of them in which git could mark nothing.
    not_marked: Vec<PathBuf>,
    /// What each side did to those. An older program noted none of it.
    #[serde(default)]
    by_side: Vec<NotMarked>,
    /// What the commits say that changed these files on the branch since.
    commits: Vec<String>,
    /// Whether an agent that knew of it has answered since. Where git marked
    /// nothing, that is all there is to say that somebody looked.
    #[serde(default)]
    has_answer: bool,
}

/// That the files of a worktree are on their way from one version to another.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Move {
    from: Version,
    to: Version,
}

/// The most files that are found to name another one.
const MOST_NAMING: usize = 20;

/// Names without their ending that many files have.
const COMMON: [&str; 5] = ["__init__", "index", "main", "README", "test"];

impl Clash {
    /// As a front end is told of it, where the person's folder is `inside` the
    /// repository.
    pub(super) fn shown(&self, inside: &Path) -> Fitted {
        Fitted {
            clashed: self.files.clone(),
            not_marked: self.by_side.iter().map(told).collect(),
            commits: self.commits.clone(),
            side: self.sides[0].clone(),
            agents_side: self.sides[1].clone(),
            has_answer: self.has_answer,
            branch_tests: Vec::new(),
            inside: inside.to_path_buf(),
        }
    }

    /// Notes the answer of an agent that knew of the clash with this `side`.
    /// Says whether that is this one and was not noted yet.
    pub(super) fn has_answer(&mut self, side: &str) -> bool {
        let is_new = self.sides[0] == side && !self.has_answer;
        self.has_answer |= is_new;
        is_new
    }
}

/// What each side did to a file. Where one side made it, the other never had
/// it. The record says only that it did nothing, which older programs read.
fn told(file: &NotMarked) -> NotMarked {
    let is_made = |side: &SideDid| matches!(side, SideDid::Added | SideDid::RenamedFrom(_));
    let beside = |side: &SideDid, other: &SideDid| match side {
        SideDid::Nothing if is_made(other) => SideDid::NeverHadIt,
        side => side.clone(),
    };
    NotMarked {
        path: file.path.clone(),
        on_branch: beside(&file.on_branch, &file.in_change),
        in_change: beside(&file.in_change, &file.on_branch),
        named_by: Vec::new(),
        branch_diff: None,
    }
}

/// What other files call this one: its name, and that without its ending as
/// an import has it, unless many have that one.
fn names_of(file: &Path) -> Option<Vec<&str>> {
    let name = file.file_name()?.to_str()?;
    let stem = file.file_stem()?.to_str()?;
    let says_which = stem != name && stem.len() > 3 && !COMMON.contains(&stem);
    Some(match says_which {
        true => vec![name, stem],
        false => vec![name],
    })
}

/// Whether a file is a test, by what most languages call theirs:
/// `test_cart.py`, `cart_test.go`, `cart.spec.ts`, `CartTest.java`, and
/// whatever is in a folder of tests.
pub(super) fn is_test(file: &Path) -> bool {
    const FOLDERS: [&str; 5] = ["test", "tests", "__tests__", "spec", "specs"];
    let folders = file.parent().into_iter().flat_map(Path::components);
    let mut folders = folders.filter_map(|one| one.as_os_str().to_str());
    if folders.any(|one| FOLDERS.contains(&one)) {
        return true;
    }
    let Some(stem) = file.file_stem().and_then(|stem| stem.to_str()) else {
        return false;
    };
    let mut words = stem.split(|it: char| !it.is_alphanumeric());
    words.any(|one| FOLDERS.contains(&one))
        || ["Test", "Tests", "Spec"]
            .iter()
            .any(|end| stem.ends_with(end))
}

impl Steps {
    /// Has the worktree begin at the branch's last commit, with the change
    /// that `looked` found on top.
    pub(super) async fn fit_to_branch(&self, looked: &Looked) -> Result<Fitted, NotFitted> {
        let scratch = self.place.scratch()?;
        let fit = self.try_on(looked, scratch.path()).await?;
        match self.judge(looked, &fit).await {
            Err(NotMerged::Clashes(_)) => {}
            Ok(_) => return Err(NotFitted::NothingClashes),
            Err(why) => return Err(why.into()),
        }
        let head = fit.head().to_string();
        let tree = self.tree_of(&head).await?;
        let (tree, mut clash) = self.marked(looked, &tree).await?;
        clash.commits = self.commits_since(looked, &head, &clash.files).await?;
        let change = commit(&self.theirs, &tree, &[&head], "What an agent changed").await?;
        let fitted = self.told_of(&clash, &looked.about.inside, &change).await;
        let to = Version {
            branch: self.branch().await?,
            start: head.clone(),
            change,
            on: Head::At(head.clone()),
            head,
            clash: Some(clash),
        };
        self.go_to(looked, to).await?;
        Ok(fitted)
    }

    /// Puts the other version in the worktree, and keeps the one that
    /// `looked` found as the other.
    /// Returns where the one that is there now clashed.
    pub(super) async fn swap_versions(&self, looked: &Looked) -> Result<Option<Fitted>, NotFitted> {
        let other = looked.about.other.clone();
        let other = other.ok_or(NotFitted::NoOtherVersion)?;
        let fitted = match &other.clash {
            Some(clash) => Some(
                self.told_of(clash, &looked.about.inside, &other.change)
                    .await,
            ),
            None => None,
        };
        self.go_to(looked, other).await?;
        Ok(fitted)
    }

    /// The files of the branch, whose tree is `branch`, with the change on
    /// top and git's marks where they clash.
    async fn marked(
        &self,
        looked: &Looked,
        branch: &str,
    ) -> Result<(String, Clash), WorktreeError> {
        // As when the change is tried on, and with what was there before
        // between the marks too.
        let message = "What the branch has";
        let ours = commit(&self.theirs, branch, &[&looked.start], message).await?;
        let asked = [
            "-c",
            "merge.conflictStyle=zdiff3",
            "merge-tree",
            "--write-tree",
            "-z",
            "--name-only",
            "--no-messages",
        ];
        let said = self.theirs.git(asked).arg(&ours).arg(&looked.change);
        let said = said.said().await?;
        if said.code != Some(1) {
            return Err(said.failed("merge-tree").into());
        }
        let mut named = parts(&said.out);
        let tree = named.next().unwrap_or_default();
        let tree = String::from_utf8_lossy(tree).into_owned();
        let mut files: Vec<PathBuf> = named.map(path_of).collect();
        files.sort();
        files.dedup();
        let mut clash = Clash {
            sides: [ours, looked.change.clone()],
            files,
            not_marked: Vec::new(),
            by_side: Vec::new(),
            commits: Vec::new(),
            has_answer: false,
        };
        let marked = self.with_marks(&clash, &tree).await?;
        let not_marked = clash.files.iter().filter(|file| !marked.contains(file));
        clash.not_marked = not_marked.cloned().collect();
        clash.by_side = self.by_side(looked, branch, &clash.not_marked).await?;
        Ok((tree, clash))
    }

    /// What each side did to each of `files`, where the branch has the tree
    /// `branch`. Git names a file that one side renamed by its new name only.
    /// So the old one is there too where the other side did something to it.
    async fn by_side(
        &self,
        looked: &Looked,
        branch: &str,
        files: &[PathBuf],
    ) -> Result<Vec<NotMarked>, GitFailed> {
        if files.is_empty() {
            return Ok(Vec::new());
        }
        let on_branch = self.did(&looked.start, branch).await?;
        let in_change = self.did(&looked.start, &looked.change).await?;
        let mut all: BTreeSet<&Path> = files.iter().map(PathBuf::as_path).collect();
        for file in files {
            for (one, other) in [(&on_branch, &in_change), (&in_change, &on_branch)] {
                if let Some(SideDid::RenamedFrom(was)) = one.get(file) {
                    all.extend(other.contains_key(was).then_some(was.as_path()));
                }
            }
        }
        let did = |side: &HashMap<PathBuf, SideDid>, file: &Path| {
            side.get(file).cloned().unwrap_or(SideDid::Nothing)
        };
        let all = all.into_iter().map(|file| NotMarked {
            path: file.to_path_buf(),
            on_branch: did(&on_branch, file),
            in_change: did(&in_change, file),
            named_by: Vec::new(),
            branch_diff: None,
        });
        Ok(all.collect())
    }

    /// What was done to each file from `before` to `now`.
    async fn did(&self, before: &str, now: &str) -> Result<HashMap<PathBuf, SideDid>, GitFailed> {
        let asked = ["diff-tree", "-r", "-z", "-M", "--name-status", before, now];
        let listed = self.theirs.git(asked).read().await?;
        let mut listed = parts(&listed);
        let mut did = HashMap::new();
        while let (Some(how), Some(file)) = (listed.next(), listed.next()) {
            let file = path_of(file);
            match how.first() {
                Some(b'R') => {
                    let Some(to) = listed.next().map(path_of) else {
                        break;
                    };
                    did.insert(file.clone(), SideDid::RenamedTo(to.clone()));
                    did.insert(to, SideDid::RenamedFrom(file));
                }
                Some(b'A') => drop(did.insert(file, SideDid::Added)),
                Some(b'D') => drop(did.insert(file, SideDid::Deleted)),
                _ => drop(did.insert(file, SideDid::Changed)),
            }
        }
        Ok(did)
    }

    /// The first lines of the newest commits up to `head` that changed one of
    /// `files` since the worktree was made.
    async fn commits_since(
        &self,
        looked: &Looked,
        head: &str,
        files: &[PathBuf],
    ) -> Result<Vec<String>, GitFailed> {
        let most = format!("--max-count={MOST_COMMITS}");
        let since = format!("{}..{head}", looked.about.head);
        let asked = ["log", "-z", "--format=%s", &most, &since, "--"];
        let asked = self
            .theirs
            .git(asked)
            .args(files.iter().map(|file| literally(file)));
        // Where the branch was written anew, they have nothing in common.
        let said = asked.said().await?;
        let said = parts(&said.out).map(|line| String::from_utf8_lossy(line).into_owned());
        Ok(said.collect())
    }

    /// A clash as a front end is told of it, where the files are now as in
    /// `tree`.
    pub(super) async fn told_of(&self, clash: &Clash, inside: &Path, tree: &str) -> Fitted {
        let fitted = self.with_names(clash.shown(inside), tree).await;
        self.with_diffs(fitted).await
    }

    /// The same, with what the branch changed in each file that the agent's
    /// side has no more. What git can't tell is left out.
    async fn with_diffs(&self, mut fitted: Fitted) -> Fitted {
        // This commit has what the branch had, on what the worktree began with.
        let (before, now) = (format!("{}~1", fitted.side), &fitted.side);
        for file in &mut fitted.not_marked {
            let how = match &file.on_branch {
                SideDid::Changed => HowChanged::Edited,
                SideDid::RenamedFrom(was) => HowChanged::Renamed(was.clone()),
                _ => continue,
            };
            if file.in_change.has_it() {
                continue;
            }
            let of = ChangedFile {
                path: file.path.clone(),
                how,
                lines: None,
            };
            let diff = self.diff_between(&before, now, Some(&of)).await;
            // A file with another name alone has no lines to show, and a
            // picture none that anybody can read.
            file.branch_diff = diff.ok().filter(|diff| diff.hunks().is_some());
        }
        fitted
    }

    /// The same, with the tests of the branch that the change, which has
    /// `files`, takes lines from.
    pub(super) async fn with_tests(&self, mut fitted: Fitted, files: &[ChangedFile]) -> Fitted {
        let was = |file: &ChangedFile| match &file.how {
            HowChanged::Renamed(was) => was.clone(),
            _ => file.path.clone(),
        };
        let takes = |file: &&ChangedFile| file.lines.is_some_and(|(_, went)| went > 0);
        let tests = files.iter().filter(takes).map(was);
        let mut tests: Vec<_> = tests.filter(|file| is_test(file)).collect();
        if !fitted.has_answer || tests.is_empty() {
            return fitted;
        }
        let before = format!("{}~1", fitted.side);
        let on_branch = self.did(&before, &fitted.side).await.unwrap_or_default();
        tests.retain(|file| on_branch.contains_key(file));
        fitted.branch_tests = tests;
        fitted
    }

    /// The same, with the files of `tree` that name one that a side deleted
    /// or renamed. What git can't search is left out: nothing rests on this.
    async fn with_names(&self, mut fitted: Fitted, tree: &str) -> Fitted {
        for file in &mut fitted.not_marked {
            let is_missed = !file.on_branch.has_it() || !file.in_change.has_it();
            if let (true, Some(names)) = (is_missed, names_of(&file.path)) {
                let mut asked = vec!["grep", "-l", "-z", "-w", "-I", "-F"];
                asked.extend(names.iter().flat_map(|name| ["-e", name]));
                let said = self.theirs.git(asked).arg(tree).said().await;
                let out = said.map(|said| said.out).unwrap_or_default();
                let before = format!("{tree}:");
                let found = parts(&out).filter_map(|one| one.strip_prefix(before.as_bytes()));
                let found = found.map(path_of).filter(|one| *one != file.path);
                file.named_by = found.take(MOST_NAMING).collect();
            }
        }
        fitted
    }

    /// The files in `tree` in which a mark of this clash is left.
    async fn with_marks(&self, clash: &Clash, tree: &str) -> Result<Vec<PathBuf>, GitFailed> {
        let [ours, theirs] = &clash.sides;
        let asked = ["grep", "-l", "-z", "-F", "-e", ours, "-e", theirs, tree];
        let said = self.theirs.git(asked).said().await?;
        // It ends with 1 when it finds none.
        if !matches!(said.code, Some(0 | 1)) {
            return Err(said.failed("grep"));
        }
        let before = tree.len() + 1;
        let files = parts(&said.out).filter_map(|name| name.get(before..));
        Ok(files.map(path_of).collect())
    }

    /// The files in which the agent left marks, and those without marks while
    /// no agent that knew of them has answered: until then they undo what the
    /// branch has, and nobody chose that.
    pub(super) async fn still_clashes(&self, looked: &Looked) -> Result<Vec<PathBuf>, GitFailed> {
        let Some(clash) = &looked.about.clash else {
            return Ok(Vec::new());
        };
        let tree = self.tree_of(&looked.change).await?;
        let mut files = self.with_marks(clash, &tree).await?;
        if !clash.has_answer {
            files.extend(clash.not_marked.iter().cloned());
            files.sort();
            files.dedup();
        }
        Ok(files)
    }

    async fn go_to(&self, looked: &Looked, to: Version) -> Result<(), WorktreeError> {
        let mut about = looked.about.clone();
        let out = self.lock_aside(&about.id)?;
        let files = self.with_files(&about)?;
        let scratch = self.place.scratch()?;
        let index = scratch.path().join("leaves");
        self.read_exactly(&files, &index, looked).await?;
        self.way_is_free(&files, looked, &to.change).await?;
        let from = Version {
            branch: about.branch.clone(),
            head: about.head.clone(),
            start: looked.start.clone(),
            change: looked.change.clone(),
            on: head_of(&files).await?,
            clash: about.clash.clone(),
        };
        self.hold(&about.id, &files, [&from, &to]).await?;
        for path in self.repositories_in(&to.start).await? {
            if !about.empty.contains(&path) {
                about.empty.push(path);
            }
        }
        about.moves = Some(Move { from, to });
        self.place.save(&about)?;
        self.arrives(&about.id, &out).await
    }

    /// Writes the files of the version that the worktree is on its way to,
    /// however many of them are there. A worktree that isn't on its way is as
    /// it should be.
    pub(super) async fn arrives(&self, id: &WorktreeId, out: &Out) -> Result<(), WorktreeError> {
        let mut about = self.about(id)?;
        let Some(moves) = about.moves.take() else {
            return Ok(());
        };
        let Move { from, to } = moves;
        let written = self.write_version(&about, &from, &to, out).await;
        written.map_err(|why| WorktreeError::NotPutBack {
            commit: from.change.clone(),
            why: why.to_string(),
        })?;
        about.branch = to.branch;
        about.head = to.head;
        about.start = Some(to.start);
        about.change = Some(to.change);
        about.clash = to.clash;
        about.other = Some(from);
        self.place.save(&about)?;
        Ok(())
    }

    async fn write_version(
        &self,
        about: &About,
        from: &Version,
        to: &Version,
        out: &Out,
    ) -> Result<(), WorktreeError> {
        let files = self.with_files(about)?;
        let scratch = self.place.scratch()?;
        let index = scratch.path().join("arrives");
        let differs = self.differs(&from.change, &to.change).await?;
        #[cfg(test)]
        self.killed_at(Cut::VersionNoted, &files, &to.change).await;
        known_by_name(&files, &index, &from.change, &differs).await?;
        let refresh = ["update-index", "-q", "--refresh"];
        files.git(refresh).index(&index).said().await?;
        #[cfg(test)]
        self.killed_at(Cut::VersionComing, &files, &to.change).await;
        let write = files.git(["read-tree", "--reset", "-u", &to.change]);
        let write = write.index(&index).holding(out.for_git()?);
        write.read().await?;
        if let Some(index) = Index::read(&index)? {
            index.write(&files.own.join("index"))?;
        }
        to.on.restore(&files).await?;

        // What the agent had git ignore may show now, and is the agent's. So
        // only what was written is compared.
        let index = scratch.path().join("compared");
        known_by_name(&files, &index, &to.change, &differs).await?;
        let now = files.git(["write-tree"]).index(&index).line().await?;
        if now != self.tree_of(&to.change).await? {
            let why = "the files are not the ones that git has";
            return Err(WorktreeError::Failed(why.to_string()));
        }
        Ok(())
    }

    /// Has git keep both versions, with what the agent committed itself, for
    /// as long as the worktree is there.
    async fn hold(
        &self,
        id: &WorktreeId,
        files: &Checkout,
        versions: [&Version; 2],
    ) -> Result<(), WorktreeError> {
        let holder = self.place.holder(id);
        let held = match holder.join(".git").exists() {
            true => Some(self.git_of(&holder)?),
            false => None,
        };
        let mut commits = Vec::new();
        for version in versions {
            commits.extend([version.start.clone(), version.change.clone()]);
            let on = match &version.on {
                Head::At(commit) => commit.clone(),
                Head::Branch(name) => {
                    let at = files.git(["rev-parse", "-q", "--verify", name]);
                    String::from_utf8_lossy(&at.said().await?.out)
                        .trim()
                        .to_string()
                }
            };
            commits.push(on);
        }
        if let Some(held) = &held {
            let before = held.git(["rev-parse", "HEAD"]).line().await?;
            commits.push(before);
        }
        let mut seen = HashSet::new();
        commits.retain(|commit| !commit.is_empty() && seen.insert(commit.clone()));
        let commits: Vec<&str> = commits.iter().map(String::as_str).collect();
        let tree = self.tree_of(commits[0]).await?;
        let message = "What an agent changed before and after it was fitted to the branch";
        let holds = commit(files, &tree, &commits, message).await?;
        match held {
            Some(held) => {
                let hold = ["update-ref", "--no-deref", "HEAD", &holds];
                held.git(hold).read().await?;
            }
            None => {
                let asked = ["worktree", "add", "--quiet", "--detach", "--no-checkout"];
                let git = self.theirs.git(asked);
                // Twice, for what is left of one that a killed program began.
                let git = git.args(["--force", "--force", "--lock"]).arg(&holder);
                git.arg(&holds).read().await?;
            }
        }
        Ok(())
    }

    /// The worktree with its folder at `top`, whose `.git` file is ours.
    fn git_of(&self, top: &Path) -> Result<Checkout, WorktreeError> {
        let mark = std::fs::read(top.join(".git"))?;
        let own = mark.strip_prefix(b"gitdir: ").unwrap_or(&mark);
        let own = dunce::canonicalize(path_of(own.trim_ascii_end()))?;
        Ok(self.theirs.beside(top.to_path_buf(), own))
    }

    /// Says so when something of the agent's that is in no commit lies where
    /// the version with `change` has a file.
    async fn way_is_free(
        &self,
        files: &Checkout,
        looked: &Looked,
        change: &str,
    ) -> Result<(), WorktreeError> {
        let changes = self.names_between(&looked.change, change).await?;
        let goes = changes.iter().filter(|(how, _)| *how == b'D');
        let goes: HashSet<&Path> = goes.map(|(_, path)| path.as_path()).collect();
        let comes = changes.iter().filter(|(how, _)| *how == b'A');
        let mut left = looked.left_out.iter().map(LeftOut::path);
        let in_the_way = comes
            .map(|(_, path)| path.as_path())
            .find(|path| is_taken(&files.top, path, &goes))
            .or_else(|| left.find(|left| goes.iter().any(|path| left.starts_with(path))));
        match in_the_way {
            None => Ok(()),
            Some(path) => Err(WorktreeError::Failed(format!(
                "{} is in the way in the agent's copy, and in none of its commits",
                path.display()
            ))),
        }
    }
}
