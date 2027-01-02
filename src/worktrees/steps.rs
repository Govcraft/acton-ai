//! Making a worktree, looking at what changed in it, and taking it away.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use super::change::{
    moment, Change, ChangedFile, ComesAfter, FileDiff, HowChanged, LeftOut, NotMade, NotMerged,
    Worktree, WorktreeError,
};
use super::git::{as_git_reads, is_too_old, parts, path_of, Checkout, GitFailed};
use super::ignored::{in_short, is_made_again, MOST_KNOWN};
use super::kept::{write_whole, About, Began, Place};
use crate::types::{ChangeId, WorktreeId};

/// The file that names what git ignores and a worktree gets all the same.
const INCLUDED: &str = ".worktreeinclude";

/// The most of a difference that is read at once.
const LONGEST_DIFF: usize = 512 * 1024;

/// The largest new file, in bytes, that is copied to a worktree or taken from
/// one. What git keeps once, it keeps for good, and hosts refuse larger ones.
const LARGEST_NEW: u64 = 100_000_000;

/// How a link to a repository is written in a list of files.
const REPOSITORY: &[u8] = b"160000";

/// Works on the worktrees of one repository, one step at a time.
#[derive(Clone, Debug)]
pub(super) struct Steps {
    pub(super) place: Place,
    /// The person's checkout.
    pub(super) theirs: Checkout,
    /// The way from its top to the person's folder.
    pub(super) inside: PathBuf,
    /// Files and folders of the person's that no worktree gets.
    pub(super) closed: Vec<PathBuf>,
    /// Where a test has a merge end as if the program were killed.
    #[cfg(test)]
    pub(super) cut: Option<Cut>,
}

/// A point in a merge at which a program can be killed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Cut {
    Noted,
    Locked,
    FilesWritten,
    IndexMade,
    BranchMoved,
    FilesGoing,
    FilesComing,
    #[cfg(test)]
    AsideNoted,
    #[cfg(test)]
    AsideGoing,
    #[cfg(test)]
    AsideComing,
    #[cfg(test)]
    VersionNoted,
    #[cfg(test)]
    VersionComing,
}

/// What a look found, by git's names for it.
pub(super) struct Looked {
    pub(super) about: About,
    /// The commit the worktree started from.
    pub(super) start: String,
    /// The commit with what is in it now.
    pub(super) change: String,
    pub(super) id: ChangeId,
    pub(super) left_out: Vec<LeftOut>,
    /// What it has of others.
    pub(super) began: Began,
}

/// The name of a file that nobody has, to ask git about.
const NO_FILE: &str = "acton-ai-asks-whether-git-sees-this";

impl Steps {
    /// The steps for the repository that `folder` is in, with its worktrees
    /// in `all`.
    pub(super) async fn over(
        folder: &Path,
        all: &Path,
        closed: &[PathBuf],
    ) -> Result<Self, NotMade> {
        let Ok(old) = is_too_old(folder).await else {
            return Err(NotMade::NoGit);
        };
        if let Some(has) = old {
            return Err(NotMade::GitTooOld { has });
        }
        // Hooks are looked for here, and there are none.
        let empty = all.join("no-hooks");
        crate::owner_only::create_dir_all(&empty)?;
        let Some((theirs, inside)) = Checkout::around(folder, &empty).await? else {
            return Err(NotMade::NotInGit);
        };
        let place = Place::of(all, &theirs.own)?;
        let mut closed = closed.to_vec();
        // Where the home folder is a repository, the worktrees lie in it.
        closed.push(dunce::canonicalize(all)?);
        let closed = closed.iter().filter_map(|path| {
            let path = dunce::canonicalize(path).unwrap_or_else(|_| path.clone());
            let inside = path.strip_prefix(&theirs.top).ok()?;
            (!inside.as_os_str().is_empty()).then(|| inside.to_path_buf())
        });
        Ok(Self {
            closed: closed.collect(),
            place,
            theirs,
            inside,
            #[cfg(test)]
            cut: None,
        })
    }

    /// Makes a worktree with the person's files as they are now.
    pub(super) async fn begin(&self, made_for: String, now: u64) -> Result<Worktree, NotMade> {
        let git = |asked: &[&str]| self.theirs.git(asked);
        let head = git(&["rev-parse", "-q", "--verify", "HEAD^{commit}"]);
        let head = head.said().await?;
        if head.code != Some(0) {
            return Err(NotMade::NoCommitYet);
        }
        let head = String::from_utf8_lossy(&head.out).trim().to_string();
        if !git(&["ls-files", "-z", "--unmerged"])
            .read()
            .await?
            .is_empty()
        {
            return Err(NotMade::UnfinishedMerge);
        }
        self.no_filter_is_missed().await?;

        let branch = self.branch().await?;
        let mut about = self.new_one(made_for, branch, head.clone(), now);
        self.place.save(&about)?;
        let filled = self.fill(&mut about, &head).await;
        self.is_made(about, filled).await
    }

    /// Hands a new worktree out, or takes away what there is of it.
    pub(super) async fn is_made(
        &self,
        mut about: About,
        filled: Result<(), NotMade>,
    ) -> Result<Worktree, NotMade> {
        let Err(why) = filled else {
            self.has_its_folder(&about)?;
            return Ok(self.shown(&about));
        };
        if let Err(error) = self.away(&mut about).await {
            tracing::warn!(id = %about.id, %error, "part of a worktree was left behind");
        }
        Err(why)
    }

    /// Makes the folder to work in where it is missing: git keeps no folder
    /// without files. Nothing is made where something else is on the way.
    fn has_its_folder(&self, about: &About) -> std::io::Result<()> {
        make_folders(&self.place.files(&about.id), &about.inside).map(drop)
    }

    /// What is known of a worktree that is about to be made.
    pub(super) fn new_one(
        &self,
        made_for: String,
        branch: Option<String>,
        head: String,
        now: u64,
    ) -> About {
        About {
            id: WorktreeId::new(),
            made_for,
            top: self.theirs.top.clone(),
            inside: self.inside.clone(),
            branch,
            head,
            made_at: now,
            start: None,
            change: None,
            own: None,
            empty: Vec::new(),
            too_large: Vec::new(),
            not_copied: Vec::new(),
            copied: BTreeMap::new(),
            is_partial: false,
            is_folded: false,
            lost_files: false,
            rests_since: None,
            goes: false,
            aside: None,
            clash: None,
            other: None,
            moves: None,
        }
    }

    /// Whether git ignores what an agent would write in the person's folder:
    /// nobody would see it in the change, and it would go with the worktree.
    /// A folder that is only empty is in no `tree` either, and an agent can
    /// well begin there.
    ///
    /// Git is asked about a file in it. `build/*` ignores each of those, and
    /// not the folder.
    pub(super) async fn is_left_out(&self, tree: &str) -> Result<bool, GitFailed> {
        if self.inside.as_os_str().is_empty() || self.has(tree, &self.inside).await? {
            return Ok(false);
        }
        let asked = self.theirs.git(["check-ignore", "-q", "--"]);
        let said = asked.arg(self.inside.join(NO_FILE)).said().await?;
        match said.code {
            Some(0) => Ok(true),
            Some(1) => Ok(false),
            _ => Err(said.failed("check-ignore")),
        }
    }

    async fn fill(&self, about: &mut About, head: &str) -> Result<(), NotMade> {
        let scratch = self.place.scratch()?;
        let now = self.files_now(&self.theirs, scratch.path(), "theirs");
        let Files { tree, left_out, .. } = now.await?;
        if self.is_left_out(&tree).await? {
            return Err(NotMade::LeftOutByGit);
        }
        let start = if self.tree_of(head).await? == tree {
            head.to_string()
        } else {
            let message = "Uncommitted files, as an agent found them";
            commit(&self.theirs, &tree, &[head], message).await?
        };
        self.fill_with(about, start, left_out).await
    }

    /// Puts the files of `start` in a new worktree. `left_out` was beside
    /// them and isn't among them.
    pub(super) async fn fill_with(
        &self,
        about: &mut About,
        start: String,
        left_out: Vec<LeftOut>,
    ) -> Result<(), NotMade> {
        let mut empty = self.repositories_in(&start).await?;
        for path in std::mem::take(&mut about.empty) {
            if !empty.contains(&path) {
                empty.push(path);
            }
        }
        self.check_out(about, &start).await?;
        self.copy_included(about).await?;
        for left in left_out {
            match left {
                LeftOut::Repository(path) => empty.push(path),
                LeftOut::TooLarge(path) => about.too_large.push(path),
            }
        }
        about.empty = empty;
        about.start = Some(start);
        self.place.save(about)?;
        Ok(())
    }

    /// Has git put the files of `commit` in the worktree's folder.
    ///
    /// What git knows of a worktree holds its commits against git's own
    /// tidying, by the worktree's `HEAD`. No ref does: `git push --mirror`
    /// would send it, with what the person hasn't committed. The lock keeps
    /// `git worktree prune` away while the files are gone.
    async fn check_out(&self, about: &mut About, commit: &str) -> Result<(), WorktreeError> {
        let files = self.place.files(&about.id);
        let git = self.theirs.git(["worktree", "add", "--quiet", "--detach"]);
        // Twice, for one that git still knows by its locked entry.
        let git = git.args(["--force", "--force", "--lock"]).arg(&files);
        git.arg(commit).read().await?;
        let mark = std::fs::read(files.join(".git"))?;
        let own = mark.strip_prefix(b"gitdir: ").unwrap_or(&mark);
        let own = dunce::canonicalize(path_of(own.trim_ascii_end()))?;
        if !own.starts_with(self.theirs.shared.join("worktrees")) {
            return Err(WorktreeError::Failed(format!(
                "git keeps the worktree at an unexpected place, {}",
                own.display()
            )));
        }
        let why = "acton-ai: an agent's work, which goes when it is merged or thrown away\n";
        std::fs::write(own.join("locked"), why)?;
        about.own = Some(own);
        self.place.save(about)?;
        Ok(())
    }

    /// Gives a worktree that lost its files its files back, and has it in
    /// use.
    pub(super) async fn take_up(&self, id: &WorktreeId) -> Result<Worktree, WorktreeError> {
        self.in_one_piece(id).await?;
        let mut about = self.about(id)?;
        let start = about.start.clone().ok_or(WorktreeError::NoSuchWorktree)?;
        if !self.has_files(&about) {
            let commit = about.change.clone().unwrap_or_else(|| start.clone());
            about.lost_files |= self.has_lost_files(&about);
            self.partly(&mut about, true)?;
            self.drop_files(id).await?;
            match about.own.clone().filter(|own| own.is_dir()) {
                Some(own) => self.put_files(&about, own, &commit).await?,
                None => self.check_out(&mut about, &commit).await?,
            }
            self.stop_halfway(Cut::FilesComing, id)?;
            self.copy_included(&mut about).await?;
            about.is_folded = false;
            self.partly(&mut about, false)?;
        }
        self.has_its_folder(&about)?;
        self.begin_at(&about, &start).await?;
        about.rests_since = None;
        self.place.save(&about)?;
        Ok(self.shown(&about))
    }

    /// Puts the files of `commit` in the empty folder of a worktree that git
    /// knows. Its `HEAD` goes on holding the change.
    async fn put_files(
        &self,
        about: &About,
        own: PathBuf,
        commit: &str,
    ) -> Result<(), WorktreeError> {
        let top = self.place.files(&about.id);
        crate::owner_only::create_dir_all(&top)?;
        let mut mark = b"gitdir: ".to_vec();
        mark.extend(as_git_reads(&own));
        mark.push(b'\n');
        std::fs::write(top.join(".git"), mark)?;
        // What an index says of files that are gone is in the way.
        match std::fs::remove_file(own.join("index")) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                return Err(error.into());
            }
            _ => {}
        }
        let files = self.theirs.beside(top, own);
        let asked = ["read-tree", "--reset", "-u", commit];
        files.git(asked).read().await?;
        Ok(())
    }

    /// Has the worktree say that it begins at `start`, so that to the agent
    /// its changes are changes. They are in the index: a file that git
    /// ignores is part of them only there. A `HEAD` that the agent moved
    /// stays where it is.
    async fn begin_at(&self, about: &About, start: &str) -> Result<(), WorktreeError> {
        let own = about.own.clone().filter(|own| own.is_dir());
        let (Some(own), Some(change)) = (own, &about.change) else {
            return Ok(());
        };
        let files = self.theirs.beside(self.place.files(&about.id), own);
        let head = files.git(["rev-parse", "-q", "--verify", "HEAD"]);
        if String::from_utf8_lossy(&head.said().await?.out).trim() == change {
            let back = ["update-ref", "--no-deref", "HEAD", start];
            files.git(back).read().await?;
        }
        Ok(())
    }

    /// Whether the worktree has its files, all of them.
    pub(super) fn has_files(&self, about: &About) -> bool {
        !about.is_partial && self.place.files(&about.id).is_dir()
    }

    /// Whether somebody else took the files away.
    fn has_lost_files(&self, about: &About) -> bool {
        !about.is_folded && !about.is_partial && !self.has_files(about)
    }

    /// Writes down whether the files are on their way in or out.
    fn partly(&self, about: &mut About, is_partial: bool) -> Result<(), WorktreeError> {
        about.is_partial = is_partial;
        // Only files that git has go or come.
        about.is_folded |= is_partial;
        self.place.save(about)?;
        Ok(())
    }

    /// Takes away what is left of files that were on their way in or out
    /// when a program was killed. The change has them.
    pub(super) async fn drop_partial(&self, about: &mut About) -> Result<(), WorktreeError> {
        self.drop_files(&about.id).await?;
        self.partly(about, false)
    }

    /// Finds what is in the worktree now, and has git hold on to it.
    pub(super) async fn look(&self, id: &WorktreeId) -> Result<Looked, WorktreeError> {
        self.in_one_piece(id).await?;
        let (mut about, began) = self.in_order(id).await?;
        let Some(start) = about.start.clone() else {
            return Err(WorktreeError::NoSuchWorktree);
        };
        let from = self.tree_of(&start).await?;
        let was = match &about.change {
            // One that nobody held can be gone. It is made again then.
            Some(change) => self.tree_of(change).await.ok(),
            None => None,
        };
        let (tree, left_out) = if self.has_files(&about) {
            self.agents_files(&about, &start).await?
        } else {
            let was = was.clone().ok_or_else(|| {
                let why = "git has nothing any more of what was in the worktree";
                WorktreeError::Failed(why.to_string())
            })?;
            (was, Vec::new())
        };
        let change = match (&about.change, was) {
            (Some(change), Some(was)) if was == tree => change.clone(),
            _ => {
                let message = "What an agent changed";
                let change = commit(&self.theirs, &tree, &[&start], message).await?;
                about.change = Some(change.clone());
                self.place.save(&about)?;
                change
            }
        };
        // What is left out goes with the worktree, so it is part of what the
        // person decides about.
        let seen = left_out
            .iter()
            .fold(format!("{from}\n{tree}\n"), |seen, one| {
                format!("{seen}{one:?}\n")
            });
        Ok(Looked {
            id: ChangeId::of(seen.as_bytes()),
            about,
            start,
            change,
            left_out,
            began,
        })
    }

    /// The files in the worktree as a tree of git's, and what is new there
    /// and not in it.
    pub(super) async fn agents_files(
        &self,
        about: &About,
        start: &str,
    ) -> Result<(String, Vec<LeftOut>), WorktreeError> {
        let own = about.own.clone().filter(|own| own.is_dir());
        let own = own.unwrap_or_else(|| self.theirs.shared.clone());
        let files = self.theirs.beside(self.place.files(&about.id), own);
        let scratch = self.place.scratch()?;
        let index = match files.own == files.shared {
            // Somebody took git's part of the worktree away. That of the
            // person's checkout says nothing about these files.
            true => scratch.path().join("agents"),
            false => copy_index(&files, scratch.path(), "agents")?,
        };
        if !index.exists() {
            // Without one, a file that git tracks and ignores is ignored.
            let fill = ["read-tree", start];
            files.git(fill).index(&index).read().await?;
        }
        // A repository of the person's inside theirs is an empty folder
        // here, and stays what it is.
        let left_out = add_all(&files, &index, &about.empty).await?;
        let tree = files.git(["write-tree"]).index(&index).line().await?;
        Ok((tree, left_out))
    }

    /// What changed from `start` to `change`, file by file.
    pub(super) async fn files_between(
        &self,
        start: &str,
        change: &str,
    ) -> Result<Vec<ChangedFile>, GitFailed> {
        let asked = |how| {
            let asked = [
                "diff-tree",
                "-r",
                "-z",
                "-M",
                "--no-ext-diff",
                "--no-textconv",
            ];
            let git = self.theirs.git(asked);
            git.arg(how).arg(start).arg(change)
        };
        let raw = asked("--raw").read().await?;
        let counted = asked("--numstat").read().await?;
        let mut lines = counts(&counted).into_iter();
        let mut raw = parts(&raw);
        let mut files = Vec::new();
        while let Some(entry) = raw.next() {
            let how = entry.rsplit(|byte| *byte == b' ').next();
            let how = how.and_then(<[u8]>::first).copied();
            let Some(path) = raw.next().map(path_of) else {
                break;
            };
            let (path, how) = match how {
                Some(b'A') => (path, HowChanged::Added),
                Some(b'D') => (path, HowChanged::Deleted),
                Some(b'R') => match raw.next().map(path_of) {
                    Some(now) => (now, HowChanged::Renamed(path)),
                    None => break,
                },
                _ => (path, HowChanged::Edited),
            };
            let lines = lines.next().flatten();
            files.push(ChangedFile { path, how, lines });
        }
        Ok(files)
    }

    /// The difference in the file `path` of a change.
    pub(super) async fn diff_of(
        &self,
        looked: &Looked,
        path: &Path,
    ) -> Result<FileDiff, WorktreeError> {
        let files = self.files_between(&looked.start, &looked.change).await?;
        let file = files.into_iter().find(|file| file.path == path);
        let file = file.unwrap_or_else(|| ChangedFile {
            path: path.to_path_buf(),
            how: HowChanged::Edited,
            lines: None,
        });
        let (start, change) = (&looked.start, &looked.change);
        Ok(self.diff_between(start, change, Some(&file)).await?)
    }

    /// What differs between two commits as text, in all files or in `of`.
    pub(super) async fn diff_between(
        &self,
        start: &str,
        change: &str,
        of: Option<&ChangedFile>,
    ) -> Result<FileDiff, GitFailed> {
        let asked = [
            "diff-tree",
            "-r",
            "-p",
            "-M",
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            "--src-prefix=a/",
            "--dst-prefix=b/",
        ];
        let mut git = self.theirs.git(asked);
        git = git.arg(start).arg(change).arg("--");
        if let Some(file) = of {
            git = git.arg(literally(&file.path));
            if let HowChanged::Renamed(was) = &file.how {
                git = git.arg(literally(was));
            }
        }
        let text = git.read().await?;
        let is_cut = text.len() > LONGEST_DIFF;
        let text = &text[..text.len().min(LONGEST_DIFF)];
        // A cut line would look like another change than the one made.
        let whole = match (is_cut, text.iter().rposition(|byte| *byte == b'\n')) {
            (true, Some(end)) => &text[..=end],
            _ => text,
        };
        Ok(FileDiff {
            text: String::from_utf8_lossy(whole).into(),
            is_cut,
        })
    }

    /// A change as a front end is told of it.
    pub(super) async fn change_of(
        &self,
        looked: &Looked,
        fits: Result<super::change::MergesInto, NotMerged>,
    ) -> Result<Change, WorktreeError> {
        // The branch it was found to fit on, if they left it just now.
        let branch = match &fits {
            Ok(into) => Some(into.branch.clone()),
            Err(_) => self.branch().await?,
        };
        let after = match &looked.began.after {
            Some(after) => Some(ComesAfter {
                worktree: after.id.clone(),
                made_for: after.made_for.clone(),
                has_changed: self.has_changed(after).await,
            }),
            None => None,
        };
        let files = self.files_between(&looked.start, &looked.change).await?;
        let fitted = match &looked.about.clash {
            Some(clash) => {
                let fitted = self.told_of(clash, &looked.about.inside, &looked.change);
                Some(self.with_tests(fitted.await, &files).await)
            }
            None => None,
        };
        Ok(Change {
            id: looked.id.clone(),
            worktree: looked.about.id.clone(),
            files,
            left_out: looked.left_out.clone(),
            ignored: self.ignored(&looked.about).await?,
            fits,
            branch,
            wants_signing: self.wants_signing().await,
            after,
            brings: looked.began.brings.clone(),
            fitted,
            has_other_version: looked.about.other.is_some(),
            inside: looked.about.inside.clone(),
        })
    }

    /// Says that nobody works in the worktree from `now` on.
    pub(super) fn rest(&self, id: &WorktreeId, now: u64) -> Result<(), WorktreeError> {
        let mut about = self.about(id)?;
        about.rests_since.get_or_insert(now);
        self.place.save(&about)?;
        Ok(())
    }

    /// Notes that an agent which knew of the clash with this `side` has
    /// answered. Where the worktree has another version by now, nothing is
    /// noted.
    pub(super) fn has_answer(&self, id: &WorktreeId, side: &str) -> Result<(), WorktreeError> {
        let mut about = self.about(id)?;
        if about.clash.as_mut().is_some_and(|it| it.has_answer(side)) {
            self.place.save(&about)?;
        }
        Ok(())
    }

    /// Takes the files of a worktree that rests away, once git holds what
    /// changed in them. Returns whether they are gone: they stay when some
    /// of them are no part of the change.
    pub(super) async fn fold(&self, id: &WorktreeId) -> Result<bool, WorktreeError> {
        let looked = self.look(id).await?;
        // Git has no copy of what it ignores either.
        if !looked.left_out.is_empty() || self.ignored(&looked.about).await?.is_some() {
            return Ok(false);
        }
        let own = looked.about.own.as_ref().filter(|own| own.is_dir());
        let Some(own) = own else {
            // Nothing would hold the commit.
            return Ok(false);
        };
        let files = self.theirs.beside(self.place.files(id), own.clone());
        let hold = ["update-ref", "--no-deref", "HEAD", &looked.change];
        files.git(hold).read().await?;
        let mut about = looked.about;
        self.partly(&mut about, true)?;
        self.drop_partial(&mut about).await?;
        Ok(true)
    }

    /// Takes a worktree away with everything that belongs to it.
    pub(super) async fn away(&self, about: &mut About) -> Result<(), WorktreeError> {
        about.goes = true;
        self.place.save(about)?;
        self.drop_files(&about.id).await?;
        self.drop_own(about)?;
        self.place.forget(&about.id)?;
        Ok(())
    }

    /// Ends a step in the middle of the files where a test asks for it.
    #[cfg_attr(not(test), allow(clippy::unused_self, clippy::unnecessary_wraps))]
    fn stop_halfway(&self, at: Cut, id: &WorktreeId) -> Result<(), WorktreeError> {
        #[cfg(test)]
        if self.cut == Some(at) {
            std::fs::remove_file(self.place.files(id).join("long.txt"))?;
            return Err(WorktreeError::Failed("cut off".to_string()));
        }
        let _ = (at, id);
        Ok(())
    }

    async fn drop_files(&self, id: &WorktreeId) -> Result<(), WorktreeError> {
        self.stop_halfway(Cut::FilesGoing, id)?;
        let (place, id) = (self.place.clone(), id.clone());
        let dropped = tokio::task::spawn_blocking(move || place.drop_files(&id)).await;
        dropped.map_err(std::io::Error::other)??;
        Ok(())
    }

    /// Takes away what git keeps of a worktree. Git's own command for it
    /// reads the worktree's `.git` file, which an agent can have changed.
    fn drop_own(&self, about: &About) -> Result<(), WorktreeError> {
        let folders = [self.place.files(&about.id), self.place.holder(&about.id)];
        let files = folders.map(|folder| folder.join(".git"));
        let Ok(entries) = std::fs::read_dir(self.theirs.shared.join("worktrees")) else {
            return Ok(());
        };
        for entry in entries.flatten() {
            let leads_to = std::fs::read(entry.path().join("gitdir"));
            let is_it = leads_to.is_ok_and(|to| files.contains(&path_of(to.trim_ascii_end())));
            if is_it {
                self.drop_own_at(&entry.path())?;
            }
        }
        Ok(())
    }

    fn drop_own_at(&self, own: &Path) -> Result<(), WorktreeError> {
        if own.starts_with(self.theirs.shared.join("worktrees")) && own.is_dir() {
            std::fs::remove_dir_all(own)?;
        }
        Ok(())
    }

    /// What is known of `id`.
    pub(super) fn about(&self, id: &WorktreeId) -> Result<About, WorktreeError> {
        let about = self.place.read(id);
        let about = about.map_err(|error| match error.kind() {
            std::io::ErrorKind::NotFound => WorktreeError::NoSuchWorktree,
            // It is there, and a newer program may have written about it.
            _ => error.into(),
        })?;
        match about.goes || about.start.is_none() {
            true => Err(WorktreeError::NoSuchWorktree),
            false => Ok(about),
        }
    }

    pub(super) fn shown(&self, about: &About) -> Worktree {
        let top = self.place.files(&about.id);
        Worktree {
            id: about.id.clone(),
            made_for: about.made_for.clone(),
            folder: match about.inside.as_os_str().is_empty() {
                true => top.clone(),
                false => top.join(&about.inside),
            },
            has_files: self.has_files(about),
            lost_files: about.lost_files,
            top,
            made_from: about.top.join(&about.inside),
            branch: about.branch.clone(),
            made_at: moment(about.made_at),
            rests_since: about.rests_since.map(moment),
            empty: about.empty.clone(),
            too_large: about.too_large.clone(),
            not_copied: about.not_copied.clone(),
            began_with: self.place.began(&about.id).unwrap_or_default().with,
            fitted: about.clash.as_ref().map(|clash| clash.shown(&about.inside)),
            room: None,
        }
    }

    /// The branch the person is on, or `None`.
    pub(super) async fn branch(&self) -> Result<Option<String>, GitFailed> {
        let asked = ["symbolic-ref", "-q", "--short", "HEAD"];
        let said = self.theirs.git(asked).said().await?;
        let name = String::from_utf8_lossy(&said.out).trim().to_string();
        Ok((said.code == Some(0) && !name.is_empty()).then_some(name))
    }

    pub(super) async fn tree_of(&self, commit: &str) -> Result<String, GitFailed> {
        let tree = format!("{commit}^{{tree}}");
        let asked = ["rev-parse", "-q", "--verify", &tree];
        self.theirs.git(asked).line().await
    }

    /// The files of `checkout` as they are now: with what isn't committed and
    /// what is new, without what git ignores.
    pub(super) async fn files_now(
        &self,
        checkout: &Checkout,
        scratch: &Path,
        name: &str,
    ) -> Result<Files, WorktreeError> {
        let index = copy_index(checkout, scratch, name)?;
        let left_out = add_all(checkout, &index, &self.closed).await?;
        let tree = checkout.git(["write-tree"]).index(&index).line().await?;
        Ok(Files {
            index,
            tree,
            left_out,
        })
    }

    /// Whether `tree` has something at `path`.
    pub(super) async fn has(&self, tree: &str, path: &Path) -> Result<bool, GitFailed> {
        let git = self
            .theirs
            .git(["ls-tree", "-z", "--full-tree", tree, "--"]);
        Ok(!git.arg(path).read().await?.is_empty())
    }

    /// Says so when a file of the person's goes through a filter that isn't
    /// run.
    pub(super) async fn no_filter_is_missed(&self) -> Result<(), NotMade> {
        if self.theirs.not_run.is_empty() {
            return Ok(());
        }
        let asked = [
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
        ];
        let files = self.theirs.git(asked).read().await?;
        let asked = ["check-attr", "-z", "--stdin", "filter"];
        let said = self.theirs.git(asked).input(files).read().await?;
        let words: Vec<&[u8]> = parts(&said).collect();
        for [_, _, filter] in words.as_chunks::<3>().0 {
            let used = String::from_utf8_lossy(filter);
            let missed = self.theirs.not_run.iter().find(|one| one.name == used);
            if let Some(filter) = missed {
                return Err(NotMade::Filter {
                    name: filter.name.clone(),
                    command: filter.command.clone(),
                });
            }
        }
        Ok(())
    }

    /// The folders in `commit` that are repositories of their own.
    pub(super) async fn repositories_in(&self, commit: &str) -> Result<Vec<PathBuf>, GitFailed> {
        let asked = ["ls-tree", "-r", "-z", "--full-tree", commit];
        let entries = self.theirs.git(asked).read().await?;
        let entries = parts(&entries).filter(|entry| entry.starts_with(REPOSITORY));
        let paths = entries.filter_map(|entry| entry.splitn(2, |byte| *byte == b'\t').nth(1));
        Ok(paths.map(path_of).collect())
    }

    /// Copies the files that git ignores and the person wants in every
    /// worktree, and notes what is in them, and which have something else in
    /// their place.
    async fn copy_included(&self, about: &mut About) -> Result<(), WorktreeError> {
        about.not_copied.clear();
        about.copied.clear();
        let top = &self.theirs.top;
        let list = top.join(INCLUDED);
        if !std::fs::symlink_metadata(&list).is_ok_and(|about| about.is_file()) {
            return Ok(());
        }
        let ignored = ["ls-files", "-z", "--others", "--ignored"];
        let named = self.theirs.git(ignored).arg("--exclude-from").arg(&list);
        let named = named.read().await?;
        let ignored = self.theirs.git(ignored).arg("--exclude-standard");
        let ignored = ignored.read().await?;
        let ignored: std::collections::HashSet<&[u8]> = parts(&ignored).collect();
        let both = parts(&named).filter(|name| ignored.contains(name));
        let is_open = |path: &PathBuf| !is_in(&self.closed, path);
        let paths: Vec<PathBuf> = both.map(path_of).filter(is_open).collect();
        let (from, to) = (top.clone(), self.place.files(&about.id));
        let copying = tokio::task::spawn_blocking(move || {
            let (mut not_copied, mut has) = (Vec::new(), BTreeMap::new());
            for path in paths {
                let copied = copy_one(&from.join(&path), &to, &path).map_err(|error| {
                    std::io::Error::new(
                        error.kind(),
                        format!("{} was not copied: {error}", path.display()),
                    )
                })?;
                if !copied {
                    not_copied.push(path);
                } else if has.len() < MOST_KNOWN && !is_made_again(&path) {
                    if let Some(what) = in_short(&to.join(&path))? {
                        has.insert(path, what);
                    }
                }
            }
            Ok::<_, std::io::Error>((not_copied, has))
        });
        (about.not_copied, about.copied) = copying.await.map_err(std::io::Error::other)??;
        Ok(())
    }
}

/// Makes the folders that are missing of `path` below `top`. `false` when
/// something that isn't a folder is on the way: a link there can lead
/// anywhere.
fn make_folders(top: &Path, path: &Path) -> std::io::Result<bool> {
    let mut to = top.to_path_buf();
    for folder in path.components() {
        to.push(folder);
        if let Err(error) = std::fs::create_dir(&to) {
            if error.kind() != std::io::ErrorKind::AlreadyExists {
                return Err(error);
            }
            if !std::fs::symlink_metadata(&to)?.is_dir() {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Copies one file, or one link as the link it is, to `path` below `top`.
/// `false` when something is there already, or something that isn't a folder
/// is on the way: a link there can lead anywhere.
fn copy_one(from: &Path, top: &Path, path: &Path) -> std::io::Result<bool> {
    let taken = |error: std::io::Error| match error.kind() {
        std::io::ErrorKind::AlreadyExists => Ok(false),
        _ => Err(error),
    };
    if !make_folders(top, path.parent().unwrap_or(path))? {
        return Ok(false);
    }
    let to = top.join(path);
    let about = std::fs::symlink_metadata(from)?;
    if about.is_symlink() {
        #[cfg(unix)]
        let copied = std::os::unix::fs::symlink(std::fs::read_link(from)?, to);
        #[cfg(not(unix))]
        let copied = Err(std::io::ErrorKind::AlreadyExists.into());
        return copied.map_or_else(taken, |()| Ok(true));
    }
    if !about.is_file() {
        return Ok(false);
    }
    // Only a file that isn't there is made, also not one a link leads to.
    let made = std::fs::File::options()
        .write(true)
        .create_new(true)
        .open(to);
    let mut made = match made {
        Ok(made) => made,
        Err(error) => return taken(error),
    };
    std::io::copy(&mut std::fs::File::open(from)?, &mut made)?;
    made.set_permissions(about.permissions())?;
    Ok(true)
}

/// A copy of the index of `checkout` to work with, so that its own stays as
/// it is.
fn copy_index(checkout: &Checkout, scratch: &Path, name: &str) -> std::io::Result<PathBuf> {
    let copy = scratch.join(name);
    if let Some(index) = Index::read(&checkout.own.join("index"))? {
        index.write(&copy)?;
    }
    Ok(copy)
}

/// An index, byte for byte, with the time it was written.
///
/// Git goes by that time: a file that changed in the same moment as its
/// index was written may have changed after it, and is read again. A copy
/// with a later time would hide such a change.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Index {
    pub(super) bytes: Vec<u8>,
    written: SystemTime,
}

impl Index {
    /// The one at `path`. `None` when there is none.
    pub(super) fn read(path: &Path) -> std::io::Result<Option<Self>> {
        match std::fs::read(path) {
            Ok(bytes) => Ok(Some(Self {
                bytes,
                written: std::fs::metadata(path)?.modified()?,
            })),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        }
    }

    pub(super) fn write(&self, path: &Path) -> std::io::Result<()> {
        write_whole(path, &self.bytes)?;
        let file = std::fs::File::options().write(true).open(path)?;
        file.set_modified(self.written)
    }

    /// Writes it in an open file.
    pub(super) fn write_in(&self, file: &mut std::fs::File) -> std::io::Result<()> {
        std::io::Write::write_all(file, &self.bytes)?;
        file.set_modified(self.written)?;
        file.sync_all()
    }
}

/// Makes a commit of ours, in nobody's name.
pub(super) async fn commit(
    checkout: &Checkout,
    tree: &str,
    parents: &[&str],
    message: &str,
) -> Result<String, GitFailed> {
    let mut git = checkout.git(["commit-tree", tree]);
    for parent in parents {
        git = git.arg("-p").arg(parent);
    }
    for who in ["AUTHOR", "COMMITTER"] {
        git = git
            .env(&format!("GIT_{who}_NAME"), "acton-ai")
            .env(&format!("GIT_{who}_EMAIL"), "acton-ai@localhost");
    }
    git.input(message).line().await
}

/// Files as git has them in its store.
pub(super) struct Files {
    /// An index that knows them.
    pub(super) index: PathBuf,
    /// The tree of them.
    pub(super) tree: String,
    /// What is new and not in it.
    pub(super) left_out: Vec<LeftOut>,
}

/// Adds what is new and changed in `checkout` to the index at `index`,
/// without what is `closed` and what can't be added, which it returns.
pub(super) async fn add_all(
    checkout: &Checkout,
    index: &Path,
    closed: &[PathBuf],
) -> Result<Vec<LeftOut>, WorktreeError> {
    let new = ["ls-files", "-z", "--others", "--exclude-standard"];
    let new = checkout.git(new).index(index).read().await?;
    let mut left_out = Vec::new();
    for name in parts(&new) {
        // Git names a folder only where it is a repository of its own.
        if let Some(folder) = name.strip_suffix(b"/") {
            let folder = path_of(folder);
            if !is_in(closed, &folder) {
                left_out.push(LeftOut::Repository(folder));
            }
            continue;
        }
        let path = path_of(name);
        let about = std::fs::symlink_metadata(checkout.top.join(&path));
        let is_large = about.is_ok_and(|about| about.is_file() && about.len() > LARGEST_NEW);
        if is_large && !is_in(closed, &path) {
            left_out.push(LeftOut::TooLarge(path));
        }
    }
    let mut wanted = b":(top)\0".to_vec();
    let not_added = left_out.iter().map(|left| match left {
        LeftOut::Repository(path) | LeftOut::TooLarge(path) => path,
    });
    for path in closed.iter().chain(not_added) {
        wanted.extend(b":(exclude,top,literal)");
        wanted.extend(as_git_reads(path));
        wanted.push(0);
    }
    let asked = ["add", "-A", "--pathspec-from-file=-", "--pathspec-file-nul"];
    let add = checkout.git(asked).index(index).input(wanted);
    add.read().await?;
    Ok(left_out)
}

/// Whether `path` is one of `folders` or in one of them.
fn is_in(folders: &[PathBuf], path: &Path) -> bool {
    folders.iter().any(|folder| path.starts_with(folder))
}

/// `path` for git, where no character in it means anything else.
pub(super) fn literally(path: &Path) -> std::ffi::OsString {
    let mut said = std::ffi::OsString::from(":(top,literal)");
    said.push(path);
    said
}

/// The lines that came and went in each file of a `--numstat -z` list.
fn counts(list: &[u8]) -> Vec<Option<(u64, u64)>> {
    let mut counts = Vec::new();
    let mut entries = list.split(|byte| *byte == 0);
    while let Some(entry) = entries.next().filter(|entry| !entry.is_empty()) {
        let mut fields = entry.splitn(3, |byte| *byte == b'\t');
        let mut number = || {
            let field = fields.next()?;
            std::str::from_utf8(field).ok()?.parse().ok()
        };
        let (came, went) = (number(), number());
        if fields.next().is_some_and(<[u8]>::is_empty) {
            // A file with a new name: both names follow by themselves.
            entries.next();
            entries.next();
        }
        counts.push(came.zip(went));
    }
    counts
}
