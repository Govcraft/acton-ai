//! The git steps, on real repositories.

pub(super) mod aside;
mod fitted;
mod from;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use acton_reactive::prelude::*;

use super::actor::*;
use super::change::{
    Change, HowChanged, LeftOut, MergeAs, Merged, MergesInto, NotMade, NotMerged, Worktree,
};
use super::change::{NotKept, WorktreeError};
use super::merge::Settled;
use super::steps::{Cut, Steps};
use crate::actor_host::ActorHost;
use crate::clock::{EventTime, TimeSource};
use crate::types::{ChangeId, WorktreeId};

/// A repository of a person's, and a place for its worktrees.
struct Repository {
    dir: tempfile::TempDir,
}

fn lines(range: std::ops::RangeInclusive<u32>) -> String {
    range.map(|line| format!("line {line}\n")).collect()
}

impl Repository {
    /// One with a commit of `long.txt` with twenty lines, `short.txt`, and a
    /// list of what git ignores.
    fn new() -> Self {
        let dir = tempfile::tempdir().expect("a folder");
        let this = Self { dir };
        std::fs::create_dir(this.top()).expect("made");
        this.git(&["init", "--quiet", "--initial-branch=main"]);
        this.git(&["config", "user.name", "A Person"]);
        // Git for Windows would write other line endings than these files
        // have. Tests of their own do that on every system.
        this.git(&["config", "core.autocrlf", "false"]);
        this.git(&["config", "user.email", "person@example.invalid"]);
        this.write("long.txt", &lines(1..=20));
        this.write("short.txt", "short\n");
        this.write(".gitignore", ".env\ntarget/\n");
        this.commit("first");
        this
    }

    fn top(&self) -> PathBuf {
        let dir = dunce::canonicalize(self.dir.path()).expect("it is there");
        dir.join("shop")
    }

    fn all(&self) -> PathBuf {
        self.dir.path().join("worktrees")
    }

    fn git(&self, asked: &[&str]) -> String {
        git_in(&self.top(), asked)
    }

    fn commit(&self, message: &str) -> String {
        self.git(&["add", "-A"]);
        self.git(&["commit", "--quiet", "-m", message]);
        self.git(&["rev-parse", "HEAD"])
    }

    fn write(&self, name: &str, text: &str) {
        write(&self.top(), name, text);
    }

    fn read(&self, name: &str) -> String {
        std::fs::read_to_string(self.top().join(name)).expect("it can be read")
    }

    fn has(&self, name: &str) -> bool {
        std::fs::symlink_metadata(self.top().join(name)).is_ok()
    }

    fn status(&self) -> String {
        self.git(&["status", "--porcelain"])
    }

    /// Everything the person has: the commit, the branch, the index and each
    /// file with its text.
    fn whole(&self) -> (String, String, Vec<(PathBuf, Vec<u8>)>) {
        let mut files = Vec::new();
        collect(&self.top(), &self.top(), &mut files);
        files.sort();
        let head = self.git(&["log", "--format=%H %D", "-1"]);
        (head, self.git(&["ls-files", "--stage"]), files)
    }

    async fn steps(&self) -> Steps {
        self.steps_from("").await.expect("the steps can be taken")
    }

    async fn steps_from(&self, inside: &str) -> Result<Steps, NotMade> {
        std::fs::create_dir_all(self.all()).expect("made");
        Steps::over(&self.top().join(inside), &self.all(), &[]).await
    }

    async fn begin(&self) -> Worktree {
        let begun = self.steps().await.begin("a task".into(), 1).await;
        begun.expect("a worktree is made")
    }

    /// What a front end is told of the change.
    async fn told(&self, tree: &Worktree) -> Change {
        let steps = self.steps().await;
        let looked = steps.look(&tree.id).await.expect("it can be looked at");
        let fits = self.fits(tree).await;
        steps.change_of(&looked, fits).await.expect("it is told")
    }

    async fn fits(&self, tree: &Worktree) -> Result<MergesInto, NotMerged> {
        let steps = self.steps().await;
        let looked = steps.look(&tree.id).await.expect("it can be looked at");
        let scratch = steps.place.scratch().expect("a folder");
        let fit = steps.try_on(&looked, scratch.path()).await?;
        steps.judge(&looked, &fit).await
    }

    async fn merge(&self, tree: &Worktree, how: MergeAs) -> Result<Merged, NotMerged> {
        let steps = self.steps().await;
        let mut looked = steps.look(&tree.id).await.expect("it can be looked at");
        steps.merge(&mut looked, "main", how).await
    }
}

fn collect(top: &Path, folder: &Path, files: &mut Vec<(PathBuf, Vec<u8>)>) {
    for entry in std::fs::read_dir(folder).expect("a folder").flatten() {
        let path = entry.path();
        let name = path.strip_prefix(top).expect("inside").to_path_buf();
        if name == Path::new(".git") {
            // What git keeps for itself changes with every look.
        } else if entry.file_type().expect("known").is_dir() {
            collect(top, &path, files);
        } else {
            files.push((name, std::fs::read(&path).unwrap_or_default()));
        }
    }
}

fn git_in(at: &Path, asked: &[&str]) -> String {
    let mut git = Command::new("git");
    git.current_dir(at).args(asked);
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("GIT_") {
            git.env_remove(key);
        }
    }
    let said = git.output().expect("git runs");
    let why = String::from_utf8_lossy(&said.stderr);
    assert!(said.status.success(), "git {asked:?}: {why}");
    String::from_utf8_lossy(&said.stdout).trim_end().to_string()
}

fn write(top: &Path, name: &str, text: &str) {
    let path = top.join(name);
    std::fs::create_dir_all(path.parent().expect("a folder")).expect("made");
    std::fs::write(path, text).expect("written");
}

fn as_commit() -> MergeAs {
    MergeAs::Commit("Do the thing".to_string())
}

fn paths(names: &[&str]) -> Vec<PathBuf> {
    names.iter().map(PathBuf::from).collect()
}

// Making one.

#[tokio::test]
async fn a_worktree_has_the_files_as_they_are_now_and_the_folder_stays_as_it_was() {
    let shop = Repository::new();
    shop.write("long.txt", &lines(1..=21));
    shop.git(&["add", "long.txt"]);
    shop.write("short.txt", "shorter, not committed\n");
    shop.write("notes/new.txt", "new\n");
    shop.write(".env", "KEY=secret\n");
    shop.write("target/debug/app", "built\n");
    let before = (shop.whole(), shop.status());

    let tree = shop.begin().await;

    let read = |name: &str| std::fs::read_to_string(tree.folder.join(name));
    assert_eq!(read("long.txt").expect("there"), lines(1..=21));
    assert_eq!(
        read("short.txt").expect("there"),
        "shorter, not committed\n"
    );
    assert_eq!(read("notes/new.txt").expect("there"), "new\n");
    assert!(read(".env").is_err(), "git ignores it");
    assert!(read("target/debug/app").is_err(), "git ignores it");
    assert_eq!((shop.whole(), shop.status()), before);
    assert_eq!(shop.git(&["branch", "--list"]), "* main");
    assert_eq!(tree.branch.as_deref(), Some("main"));
    assert_eq!(tree.made_from, shop.top());
}

#[tokio::test]
async fn an_edit_right_after_a_commit_is_seen_though_the_file_has_the_same_size() {
    // Git tells such an edit by the time its index was written.
    for _ in 0..5 {
        let shop = Repository::new();
        shop.write("short.txt", "SHORT\n");
        let tree = shop.begin().await;
        let text = std::fs::read_to_string(tree.folder.join("short.txt"));
        assert_eq!(text.expect("there"), "SHORT\n");
        write(&tree.folder, "short.txt", "shOrt\n");
        shop.merge(&tree, MergeAs::Edits).await.expect("merged");
        assert_eq!(shop.read("short.txt"), "shOrt\n");
    }
}

#[tokio::test]
async fn ignored_files_come_along_only_when_the_list_names_them() {
    let shop = Repository::new();
    shop.write(".gitignore", ".env*\ntarget/\nlocal/\n");
    shop.write(".worktreeinclude", ".env\nlocal/*.toml\nshort.txt\n");
    shop.write(".env", "KEY=secret\n");
    shop.write(".env.production", "KEY=more\n");
    shop.write("local/dev.toml", "port = 1\n");
    shop.write("local/cache", "big\n");
    shop.commit("a list");

    let tree = shop.begin().await;

    let there = |name: &str| tree.folder.join(name).exists();
    assert!(there(".env") && there("local/dev.toml"));
    assert!(!there(".env.production") && !there("local/cache"));
    // They are no part of the change.
    let steps = shop.steps().await;
    let looked = steps.look(&tree.id).await.expect("looked at");
    let files = steps.files_between(&looked.start, &looked.change).await;
    assert_eq!(files.expect("listed"), []);
}

#[tokio::test]
async fn a_folder_inside_the_repository_is_the_folder_in_the_worktree() {
    let shop = Repository::new();
    shop.write("web/page.html", "<p>\n");
    shop.commit("a page");
    shop.write("target/x", "built\n");

    let steps = shop.steps_from("web").await.expect("steps");
    let tree = steps.begin("a task".into(), 1).await.expect("made");
    assert_eq!(tree.folder, tree.top.join("web"));
    assert_eq!(tree.made_from, shop.top().join("web"));

    let ignored = shop.steps_from("target").await.expect("steps");
    let none = ignored.begin("a task".into(), 1).await;
    assert_eq!(none, Err(NotMade::LeftOutByGit));
    let (known, unknown) = steps.place.all().expect("listed");
    assert_eq!(
        (known.len(), unknown.len()),
        (1, 0),
        "nothing is left of it"
    );
    assert_eq!(shop.git(&["worktree", "list"]).lines().count(), 2);
}

/// Git knows nothing of a folder without files.
#[tokio::test]
async fn an_empty_folder_is_there_to_work_in() {
    let shop = Repository::new();
    std::fs::create_dir_all(shop.top().join("web/new")).expect("made");
    let steps = shop.steps_from("web/new").await.expect("steps");
    let tree = steps.begin("a task".into(), 1).await.expect("made");
    assert_eq!(tree.folder, tree.top.join("web/new"));
    assert!(tree.folder.is_dir());
    write(&tree.folder, "page.html", "<p>\n");
    steps.look(&tree.id).await.expect("looked at");

    // The agent takes all of it away again, and goes on another day.
    std::fs::remove_dir_all(tree.top.join("web")).expect("removed");
    let looked = steps.look(&tree.id).await.expect("looked at");
    assert!(steps
        .take_up(&tree.id)
        .await
        .expect("taken up")
        .folder
        .is_dir());
    let again = steps.look(&tree.id).await.expect("looked at");
    assert_eq!(looked.id, again.id, "an empty folder is no change");
    let make = MakeWorktreeFrom {
        made_for: "a look".into(),
        from: tree.id.clone(),
        only_reads: true,
    };
    let copy = steps.begin_from(make, 2).await.expect("made");
    assert!(copy.folder.is_dir());
}

/// What an agent wrote there would be in no change, and go with the worktree.
#[tokio::test]
async fn an_empty_folder_whose_files_git_ignores_has_no_worktree() {
    let shop = Repository::new();
    shop.write(".gitignore", "build/*\n/out/\n");
    shop.commit("what to ignore");
    for folder in ["build", "out/new", "own"] {
        std::fs::create_dir_all(shop.top().join(folder)).expect("made");
    }
    shop.write("own/.gitignore", "*\n");
    for folder in ["build", "out/new", "own"] {
        let steps = shop.steps_from(folder).await.expect("steps");
        let none = steps.begin("a task".into(), 1).await;
        assert_eq!(none, Err(NotMade::LeftOutByGit), "{folder}");
    }
}

/// What a link there leads to is somebody else's.
#[cfg(unix)]
#[tokio::test]
async fn a_missing_folder_is_not_made_through_a_link() {
    let shop = Repository::new();
    std::fs::create_dir_all(shop.top().join("web/new")).expect("made");
    let steps = shop.steps_from("web/new").await.expect("steps");
    let tree = steps.begin("a task".into(), 1).await.expect("made");
    std::fs::remove_dir_all(tree.top.join("web")).expect("removed");
    let elsewhere = tempfile::tempdir().expect("a folder");
    std::os::unix::fs::symlink(elsewhere.path(), tree.top.join("web")).expect("linked");
    steps.take_up(&tree.id).await.expect("taken up");
    let made = std::fs::read_dir(elsewhere.path()).expect("read").count();
    assert_eq!(made, 0);
}

#[tokio::test]
async fn a_folder_that_can_have_none_says_why() {
    let outside = tempfile::tempdir().expect("a folder");
    let all = outside.path().join("all");
    std::fs::create_dir(&all).expect("made");
    let none = Steps::over(outside.path(), &all, &[]).await;
    assert_eq!(none.err(), Some(NotMade::NotInGit));

    git_in(outside.path(), &["init", "--quiet"]);
    let steps = Steps::over(outside.path(), &all, &[]).await.expect("steps");
    let none = steps.begin("a task".into(), 1).await;
    assert_eq!(none, Err(NotMade::NoCommitYet));

    let shop = Repository::new();
    shop.git(&["checkout", "--quiet", "-b", "other"]);
    shop.write("short.txt", "theirs\n");
    shop.commit("theirs");
    shop.git(&["checkout", "--quiet", "main"]);
    shop.write("short.txt", "ours\n");
    shop.commit("ours");
    let merge = Command::new("git")
        .current_dir(shop.top())
        .args(["merge", "other"])
        .output();
    assert!(!merge.expect("git runs").status.success(), "it clashes");
    let none = shop.steps().await.begin("a task".into(), 1).await;
    assert_eq!(none, Err(NotMade::UnfinishedMerge));
}

// Looking.

#[tokio::test]
async fn a_look_finds_what_the_agent_changed_and_the_same_change_has_the_same_id() {
    let shop = Repository::new();
    shop.write("short.txt", "mine, not committed\n");
    let tree = shop.begin().await;
    let long = lines(1..=20).replace("line 3\n", "line three\n");
    write(&tree.folder, "long.txt", &long);
    std::fs::rename(tree.folder.join("short.txt"), tree.folder.join("brief.txt")).expect("moved");
    // Git quotes such a name, which Windows doesn't have.
    let odd = if cfg!(windows) {
        "new/ä b.txt"
    } else {
        "new/ä \"b\".txt"
    };
    write(&tree.folder, odd, "new\n");
    write(&tree.folder, "target/built", "built\n");

    let steps = shop.steps().await;
    let looked = steps.look(&tree.id).await.expect("looked at");
    let files = steps.files_between(&looked.start, &looked.change).await;
    let files: Vec<_> = files
        .expect("listed")
        .into_iter()
        .map(|f| (f.path, f.how, f.lines))
        .collect();
    let was = HowChanged::Renamed("short.txt".into());
    assert_eq!(
        files,
        [
            ("brief.txt".into(), was, Some((0, 0))),
            ("long.txt".into(), HowChanged::Edited, Some((1, 1))),
            (odd.into(), HowChanged::Added, Some((1, 0))),
        ]
    );
    let diff = steps
        .diff_of(&looked, Path::new("long.txt"))
        .await
        .expect("a diff");
    assert!(diff.text.contains("-line 3\n+line three\n") && !diff.is_cut);

    let again = steps.look(&tree.id).await.expect("looked at");
    assert_eq!((&again.id, &again.change), (&looked.id, &looked.change));
    write(&tree.folder, "long.txt", "one more edit\n");
    let later = steps.look(&tree.id).await.expect("looked at");
    assert_ne!(later.id, looked.id);
}

// Merging.

#[tokio::test]
async fn a_change_becomes_one_commit_in_the_persons_name_and_the_worktree_goes() {
    let shop = Repository::new();
    let was = shop.git(&["rev-parse", "HEAD"]);
    let tree = shop.begin().await;
    write(&tree.folder, "short.txt", "by the agent\n");
    write(&tree.folder, "deep/er/new.txt", "new\n");
    std::fs::remove_file(tree.folder.join("long.txt")).expect("removed");
    write(&tree.folder, "target/built", "a lot\n");

    let merged = shop.merge(&tree, as_commit()).await.expect("merged");

    let about = shop.git(&["log", "-1", "--format=%H %P %an <%ae> %s"]);
    let commit = merged.commit.expect("a commit");
    let expected = format!("{commit} {was} A Person <person@example.invalid> Do the thing");
    assert_eq!(about, expected);
    assert_eq!(shop.status(), "", "nothing is left over");
    assert_eq!(shop.read("short.txt"), "by the agent\n");
    assert_eq!(shop.read("deep/er/new.txt"), "new\n");
    assert!(!shop.has("long.txt"));
    assert!(!tree.top.exists(), "the build output goes too");
    assert_eq!(shop.git(&["for-each-ref", "refs/acton-ai"]), "");
    assert_eq!(shop.git(&["worktree", "list"]).lines().count(), 1);
    assert!(!shop.top().join(".git/index.lock").exists());
}

#[tokio::test]
async fn uncommitted_edits_stay_uncommitted_also_in_the_same_file() {
    let shop = Repository::new();
    // One edit in the index, one beside it, and a file git doesn't know.
    let staged = lines(1..=20).replace("line 2\n", "line 2, staged\n");
    shop.write("long.txt", &staged);
    shop.git(&["add", "long.txt"]);
    let edited = staged.replace("line 10\n", "line 10, edited\n");
    shop.write("long.txt", &edited);
    shop.write("mine.txt", "mine\n");
    let tree = shop.begin().await;
    let theirs = edited.replace("line 18\n", "line 18, by the agent\n");
    write(&tree.folder, "long.txt", &theirs);
    write(&tree.folder, "short.txt", "by the agent\n");
    // And one more after the agent began.
    let edited = edited.replace("line 14\n", "line 14, later\n");
    shop.write("long.txt", &edited);

    let fits = shop.fits(&tree).await.expect("it fits");
    assert_eq!(fits.beside_edits, paths(&["long.txt"]));
    shop.merge(&tree, as_commit()).await.expect("merged");

    let by_agent = |text: &str| text.replace("line 18\n", "line 18, by the agent\n");
    assert_eq!(
        shop.git(&["show", "HEAD:long.txt"]) + "\n",
        by_agent(&lines(1..=20))
    );
    assert_eq!(shop.git(&["show", ":long.txt"]) + "\n", by_agent(&staged));
    assert_eq!(shop.read("long.txt"), by_agent(&edited));
    assert_eq!(shop.status(), "MM long.txt\n?? mine.txt");
    assert_eq!(
        shop.git(&["show", "--format=", "--name-only", "HEAD"]),
        "long.txt\nshort.txt"
    );
}

#[tokio::test]
async fn a_merge_that_clashes_leaves_everything_as_it_was() {
    let by_agent = lines(1..=20).replace("line 5\n", "line 5, by the agent\n");
    let by_person = lines(1..=20).replace("line 5\n", "line 5, by the person\n");

    // The person committed another edit there.
    let shop = Repository::new();
    let tree = shop.begin().await;
    write(&tree.folder, "long.txt", &by_agent);
    write(&tree.folder, "short.txt", "by the agent\n");
    shop.write("long.txt", &by_person);
    shop.commit("mine");
    let before = (shop.whole(), shop.status());
    let clash = Err(NotMerged::Clashes(paths(&["long.txt"])));
    assert_eq!(
        shop.fits(&tree).await,
        clash.clone().map(|()| unreachable!())
    );
    assert_eq!(shop.merge(&tree, as_commit()).await.map(|_| ()), clash);
    assert_eq!((shop.whole(), shop.status()), before);
    assert!(tree.top.exists(), "the agent can go on");

    // They have it in the file, uncommitted.
    let shop = Repository::new();
    let tree = shop.begin().await;
    write(&tree.folder, "long.txt", &by_agent);
    write(&tree.folder, "short.txt", "by the agent\n");
    shop.write("long.txt", &by_person);
    let before = (shop.whole(), shop.status());
    let in_the_way = Err(NotMerged::InTheWay(paths(&["long.txt"])));
    for how in [as_commit(), MergeAs::Edits] {
        assert_eq!(shop.merge(&tree, how).await.map(|_| ()), in_the_way);
        assert_eq!((shop.whole(), shop.status()), before);
    }
}

#[tokio::test]
async fn a_change_on_top_of_uncommitted_edits_waits_for_them_or_comes_as_edits() {
    let shop = Repository::new();
    let edited = lines(1..=20).replace("line 5\n", "line 5, by the person\n");
    shop.write("long.txt", &edited);
    shop.write("mine.txt", "mine\n");
    let tree = shop.begin().await;
    let on_top = edited.replace("by the person", "by both");
    write(&tree.folder, "long.txt", &on_top);
    write(&tree.folder, "mine.txt", "ours\n");

    let waits = NotMerged::NeedsEditsCommitted(paths(&["long.txt", "mine.txt"]));
    // Whatever the settings of the machine say.
    shop.git(&["config", "commit.gpgSign", "false"]);
    let told = shop.told(&tree).await;
    assert_eq!(told.fits, Err(waits));
    // As edits it still goes to the branch they are on, which is named.
    assert_eq!(told.branch.as_deref(), Some("main"));
    assert!(!told.wants_signing);
    shop.git(&["checkout", "--quiet", "--detach"]);
    assert_eq!(shop.told(&tree).await.branch, None);
    shop.git(&["checkout", "--quiet", "main"]);

    // Committed, it fits.
    let copy = Repository::new();
    copy.write("long.txt", &edited);
    let other = copy.begin().await;
    write(&other.folder, "long.txt", &on_top);
    copy.commit("my edits");
    copy.merge(&other, as_commit()).await.expect("merged");
    assert_eq!(copy.read("long.txt"), on_top);
    assert_eq!(copy.status(), "");

    let head = shop.git(&["rev-parse", "HEAD"]);
    let merged = shop.merge(&tree, MergeAs::Edits).await.expect("merged");
    assert_eq!(merged.commit, None);
    assert_eq!(shop.git(&["rev-parse", "HEAD"]), head);
    assert_eq!(shop.read("long.txt"), on_top);
    assert_eq!(shop.read("mine.txt"), "ours\n");
    assert_eq!(shop.status(), " M long.txt\n?? mine.txt");
}

#[tokio::test]
async fn a_file_git_ignores_is_never_written_over() {
    let shop = Repository::new();
    shop.write(".env", "KEY=mine\n");
    shop.write("target/built", "mine\n");
    let tree = shop.begin().await;
    // The agent has git know files that it ignores in the person's folder.
    write(&tree.folder, ".gitignore", "\n");
    write(&tree.folder, ".env", "KEY=other\n");
    write(&tree.folder, "target", "a file where a folder is\n");
    let before = shop.whole();

    for how in [as_commit(), MergeAs::Edits] {
        let not = shop.merge(&tree, how).await.map(|_| ());
        assert_eq!(not, Err(NotMerged::InTheWay(paths(&[".env", "target"]))));
        assert_eq!(shop.whole(), before);
    }
}

#[cfg(unix)]
#[tokio::test]
async fn nothing_is_written_through_a_link() {
    let shop = Repository::new();
    let outside = shop.dir.path().join("outside");
    std::fs::create_dir(&outside).expect("made");
    shop.write(".gitignore", "logs\n");
    shop.commit("ignored");
    std::os::unix::fs::symlink(&outside, shop.top().join("logs")).expect("linked");
    let tree = shop.begin().await;
    write(&tree.folder, ".gitignore", "\n");
    write(&tree.folder, "logs/today", "by the agent\n");

    let not = shop.merge(&tree, as_commit()).await.map(|_| ());
    assert_eq!(not, Err(NotMerged::InTheWay(paths(&["logs/today"]))));
    assert_eq!(std::fs::read_dir(&outside).expect("there").count(), 0);
}

#[tokio::test]
async fn a_branch_that_moved_on_takes_the_change_and_another_branch_does_not() {
    let shop = Repository::new();
    let tree = shop.begin().await;
    write(&tree.folder, "short.txt", "by the agent\n");
    shop.write("more.txt", "more\n");
    shop.commit("more");

    shop.git(&["checkout", "--quiet", "-b", "other"]);
    let before = shop.whole();
    let steps = shop.steps().await;
    let mut looked = steps.look(&tree.id).await.expect("looked at");
    let not = steps.merge(&mut looked, "main", as_commit()).await;
    let now = Some("other".to_string());
    assert_eq!(not, Err(NotMerged::OtherBranch { now }));
    shop.git(&["checkout", "--quiet", "--detach"]);
    let not = steps.merge(&mut looked, "main", as_commit()).await;
    assert_eq!(not, Err(NotMerged::OtherBranch { now: None }));
    assert_eq!(shop.whole().2, before.2);

    shop.git(&["checkout", "--quiet", "main"]);
    assert!(shop.fits(&tree).await.expect("it fits").moved_on);
    shop.merge(&tree, as_commit()).await.expect("merged");
    assert_eq!(
        shop.git(&["log", "--format=%s"]),
        "Do the thing\nmore\nfirst"
    );
    assert_eq!(shop.status(), "");
}

#[tokio::test]
async fn a_folder_in_the_middle_of_something_waits() {
    let shop = Repository::new();
    let tree = shop.begin().await;
    write(&tree.folder, "short.txt", "by the agent\n");
    let head = shop.git(&["rev-parse", "HEAD"]);
    let mark = shop.top().join(".git/CHERRY_PICK_HEAD");
    std::fs::write(&mark, &head).expect("written");
    let not = shop.merge(&tree, as_commit()).await;
    assert_eq!(not, Err(NotMerged::Unfinished("cherry-pick".to_string())));
    std::fs::remove_file(mark).expect("removed");

    // Another git command is at work.
    let lock = shop.top().join(".git/index.lock");
    std::fs::write(&lock, "").expect("written");
    let before = shop.whole();
    let not = shop.merge(&tree, as_commit()).await;
    assert_eq!(not, Err(NotMerged::GitIsBusy));
    assert!(lock.exists(), "it isn't ours to take away");
    assert_eq!(shop.whole(), before);
    std::fs::remove_file(lock).expect("removed");
    shop.merge(&tree, as_commit()).await.expect("merged");
}

#[tokio::test]
async fn nobody_commits_without_a_name() {
    let shop = Repository::new();
    let tree = shop.begin().await;
    write(&tree.folder, "short.txt", "by the agent\n");
    // Whatever the machine's own settings say.
    shop.git(&["config", "user.name", ""]);
    shop.git(&["config", "user.email", ""]);
    let not = shop.merge(&tree, as_commit()).await;
    assert_eq!(not, Err(NotMerged::NobodyToCommitAs));
    shop.merge(&tree, MergeAs::Edits)
        .await
        .expect("as edits it can");
}

#[tokio::test]
async fn an_edit_during_the_merge_is_never_lost() {
    let shop = Repository::new();
    let tree = shop.begin().await;
    write(&tree.folder, "short.txt", "by the agent\n");
    write(&tree.folder, "long.txt", "by the agent\n");
    let steps = shop.steps().await;
    let mut looked = steps.look(&tree.id).await.expect("looked at");
    let scratch = steps.place.scratch().expect("a folder");
    let fit = steps.try_on(&looked, scratch.path()).await.expect("tried");
    steps.judge(&looked, &fit).await.expect("it fits");
    // Now, before the first file is written.
    shop.write("short.txt", "typed meanwhile\n");
    let not = steps
        .write_tried(&mut looked, fit, "main", as_commit())
        .await;
    assert_eq!(not, Err(NotMerged::MovedOn));
    assert_eq!(shop.read("short.txt"), "typed meanwhile\n");
    assert_eq!(shop.status(), " M short.txt");
    assert!(!shop.top().join(".git/index.lock").exists());
}

/// Cuts a merge off at `at` and has the next start settle it. Returns the
/// repository, and what it was before.
async fn cut_off(at: Cut) -> (Repository, Worktree, String) {
    let shop = Repository::new();
    let edited = lines(1..=20).replace("line 2\n", "line 2, mine\n");
    shop.write("long.txt", &edited);
    shop.git(&["add", "long.txt"]);
    shop.write("mine.txt", "mine\n");
    let tree = shop.begin().await;
    let by_agent = edited.replace("line 18\n", "line 18, by the agent\n");
    write(&tree.folder, "long.txt", &by_agent);
    write(&tree.folder, "deep/new.txt", &lines(1..=500));
    std::fs::remove_file(tree.folder.join("short.txt")).expect("removed");
    let before = shop.status();

    let mut steps = shop.steps().await;
    steps.cut = Some(at);
    let mut looked = steps.look(&tree.id).await.expect("looked at");
    let not = steps.merge(&mut looked, "main", as_commit()).await;
    assert!(not.is_err(), "it was cut off");
    (shop, tree, before)
}

#[tokio::test]
async fn a_program_killed_before_the_branch_moved_leaves_the_folder_as_it_was() {
    for at in [Cut::Noted, Cut::Locked, Cut::FilesWritten, Cut::IndexMade] {
        let (shop, tree, before) = cut_off(at).await;
        let steps = shop.steps().await;
        let left = steps.settle(&tree.id).await.expect("settled");
        assert_eq!(left, Settled::PutBack(Vec::new()), "{at:?}");
        assert_eq!(shop.status(), before, "{at:?}");
        assert!(!shop.has("deep") && shop.read("short.txt") == "short\n");
        assert!(!shop.top().join(".git/index.lock").exists(), "{at:?}");
        assert_eq!(shop.git(&["log", "--format=%s"]), "first");
        shop.merge(&tree, as_commit()).await.expect("it merges now");
        assert_eq!(shop.status(), "M  long.txt\n?? mine.txt", "{at:?}");
    }
}

#[tokio::test]
async fn a_file_that_was_half_written_is_put_back_and_one_edited_since_stays() {
    let (shop, tree, before) = cut_off(Cut::FilesWritten).await;
    shop.write("deep/new.txt", &lines(1..=20));
    let steps = shop.steps().await;
    let left = steps.settle(&tree.id).await.expect("settled");
    assert_eq!(
        (left, shop.status()),
        (Settled::PutBack(Vec::new()), before)
    );

    let (shop, tree, _) = cut_off(Cut::FilesWritten).await;
    shop.write("long.txt", "typed since\n");
    let steps = shop.steps().await;
    let left = steps.settle(&tree.id).await.expect("settled");
    assert_eq!(left, Settled::PutBack(paths(&["long.txt"])));
    assert_eq!(shop.read("long.txt"), "typed since\n");
    assert!(!shop.has("deep") && shop.has("short.txt"));
}

#[tokio::test]
async fn a_program_killed_after_the_branch_moved_finishes_at_the_next_start() {
    let (shop, tree, _) = cut_off(Cut::BranchMoved).await;
    assert!(shop.top().join(".git/index.lock").exists());
    let steps = shop.steps().await;
    let left = steps.settle(&tree.id).await.expect("settled");
    assert_eq!(left, Settled::Merged);
    assert_eq!(shop.git(&["log", "--format=%s"]), "Do the thing\nfirst");
    assert_eq!(shop.status(), "M  long.txt\n?? mine.txt");
    assert!(!shop.top().join(".git/index.lock").exists());
    assert!(!tree.top.exists());
}

// What differs from one system to the next.

#[tokio::test]
async fn line_endings_that_git_changes_are_no_change() {
    let shop = Repository::new();
    shop.git(&["config", "core.autocrlf", "true"]);
    shop.write("windows.txt", "one\r\ntwo\r\nthree\r\n");
    shop.commit("a file with their line endings");
    let tree = shop.begin().await;
    let there = || std::fs::read_to_string(tree.folder.join("windows.txt")).expect("there");
    assert_eq!(there(), "one\r\ntwo\r\nthree\r\n");
    let not = shop.fits(&tree).await;
    assert_eq!(not, Err(NotMerged::Nothing));

    write(&tree.folder, "windows.txt", &there().replace("two", "2"));
    write(&tree.folder, "new.txt", "new\r\n");
    shop.merge(&tree, as_commit()).await.expect("merged");
    assert_eq!(shop.read("windows.txt"), "one\r\n2\r\nthree\r\n");
    assert_eq!(shop.read("new.txt"), "new\r\n");
    assert_eq!(shop.git(&["show", "HEAD:windows.txt"]), "one\n2\nthree");
    assert_eq!(shop.status(), "");
}

#[tokio::test]
async fn a_cut_off_merge_puts_files_back_with_the_line_endings_they_had() {
    let shop = Repository::new();
    shop.git(&["config", "core.autocrlf", "true"]);
    for name in ["long.txt", "short.txt"] {
        std::fs::remove_file(shop.top().join(name)).expect("removed");
        shop.git(&["checkout", "--", name]);
    }
    assert_eq!(shop.read("short.txt"), "short\r\n");
    let edited = shop.read("long.txt").replace("line 2\r", "line 2, mine\r");
    shop.write("long.txt", &edited);
    shop.git(&["add", "long.txt"]);
    let tree = shop.begin().await;
    let by_agent = edited.replace("line 18\r", "line 18, by the agent\r");
    write(&tree.folder, "long.txt", &by_agent);
    write(&tree.folder, "deep/new.txt", "one\r\ntwo\r\n");
    std::fs::remove_file(tree.folder.join("short.txt")).expect("removed");
    let before = (shop.whole(), shop.status());

    let mut steps = shop.steps().await;
    steps.cut = Some(Cut::FilesWritten);
    let mut looked = steps.look(&tree.id).await.expect("looked at");
    let not = steps.merge(&mut looked, "main", as_commit()).await;
    assert!(not.is_err(), "it was cut off");
    assert_eq!(shop.read("long.txt"), by_agent);
    // As if git had come to the middle of it.
    shop.write("deep/new.txt", "one\r\nt");

    let left = shop.steps().await.settle(&tree.id).await;
    assert_eq!(left, Ok(Settled::PutBack(Vec::new())));
    assert_eq!((shop.whole(), shop.status()), before);
    shop.merge(&tree, as_commit()).await.expect("merged");
    assert_eq!(shop.read("long.txt"), by_agent);
    assert_eq!(shop.status(), "M  long.txt");
}

#[cfg(unix)]
#[tokio::test]
async fn files_that_run_and_links_come_back_as_they_are() {
    use std::os::unix::fs::{symlink, PermissionsExt as _};
    let runs = |path: PathBuf| {
        let about = std::fs::metadata(path).expect("there");
        about.permissions().mode() & 0o111 != 0
    };
    let shop = Repository::new();
    symlink("short.txt", shop.top().join("link")).expect("linked");
    shop.commit("a link");
    let tree = shop.begin().await;
    let leads_to = |top: &Path, name: &str| std::fs::read_link(top.join(name)).expect("a link");
    assert_eq!(leads_to(&tree.top, "link"), Path::new("short.txt"));

    write(&tree.folder, "run.sh", "#!/bin/sh\n");
    for name in ["run.sh", "short.txt"] {
        let may_run = std::fs::Permissions::from_mode(0o755);
        std::fs::set_permissions(tree.top.join(name), may_run).expect("set");
    }
    std::fs::remove_file(tree.top.join("link")).expect("removed");
    symlink("long.txt", tree.top.join("link")).expect("linked");
    symlink("/nowhere/at all", tree.top.join("broken")).expect("linked");
    shop.merge(&tree, as_commit()).await.expect("merged");

    assert!(runs(shop.top().join("run.sh")) && runs(shop.top().join("short.txt")));
    assert_eq!(leads_to(&shop.top(), "link"), Path::new("long.txt"));
    assert_eq!(
        leads_to(&shop.top(), "broken"),
        Path::new("/nowhere/at all")
    );
    assert_eq!(shop.status(), "");
}

#[tokio::test]
async fn a_name_that_changes_only_in_its_case_changes() {
    let shop = Repository::new();
    let tree = shop.begin().await;
    std::fs::rename(tree.top.join("short.txt"), tree.top.join("Short.txt")).expect("moved");
    write(&tree.folder, "long.txt", "by the agent\n");
    let merged = shop.merge(&tree, as_commit()).await;
    merged.expect("merged");
    // Git doesn't see the new name on a disk that takes both for one.
    let is_one = shop.git(&["config", "--default=false", "core.ignorecase"]) == "true";
    let name = if is_one { "short.txt" } else { "Short.txt" };
    assert_eq!(shop.git(&["ls-files"]), {
        let mut names = [".gitignore", "long.txt", name];
        names.sort_unstable();
        names.join("\n")
    });
    assert_eq!(shop.read("Short.txt"), "short\n");
    assert_eq!(shop.status(), "");
}

#[tokio::test]
async fn a_large_new_file_stays_where_it_is_and_is_named() {
    let shop = Repository::new();
    // It takes no room on the disk: only its length says so.
    let large = |path: PathBuf| {
        let file = std::fs::File::create(path).expect("made");
        file.set_len(100_000_001).expect("long");
    };
    large(shop.top().join("dump.sql"));
    let tree = shop.begin().await;
    assert_eq!(tree.too_large, paths(&["dump.sql"]));
    assert!(!tree.folder.join("dump.sql").exists());

    large(tree.folder.join("core"));
    write(&tree.folder, "short.txt", "by the agent\n");
    let looked = shop.steps().await.look(&tree.id).await.expect("looked at");
    assert_eq!(looked.left_out, [LeftOut::TooLarge("core".into())]);
    shop.merge(&tree, as_commit()).await.expect("merged");
    assert!(shop.has("dump.sql") && !shop.has("core"));
    assert_eq!(shop.status(), "?? dump.sql");
}

// Resting, and going.

#[tokio::test]
async fn a_worktree_that_rests_keeps_its_change_without_its_files() {
    let shop = Repository::new();
    shop.write("mine.txt", "mine, not committed\n");
    let tree = shop.begin().await;
    write(&tree.folder, "short.txt", "by the agent\n");
    write(&tree.folder, "target/built", "a lot\n");
    let steps = shop.steps().await;
    let looked = steps.look(&tree.id).await.expect("looked at");
    steps.fold(&tree.id).await.expect("folded");
    assert!(!tree.top.exists());

    // Git keeps it through its own tidying, and a push of every ref that
    // there is sends none of it.
    shop.git(&["worktree", "prune", "--expire=now"]);
    shop.git(&["reflog", "expire", "--expire=now", "--all"]);
    shop.git(&["gc", "--quiet", "--prune=now"]);
    assert_eq!(
        shop.git(&["for-each-ref", "--format=%(refname)"]),
        "refs/heads/main"
    );
    let still = steps.look(&tree.id).await.expect("looked at");
    assert_eq!((still.id, &still.change), (looked.id, &looked.change));
    let files = steps.files_between(&still.start, &still.change).await;
    assert_eq!(files.expect("listed").len(), 1);

    let again = steps.take_up(&tree.id).await.expect("taken up");
    assert_eq!(again.folder, tree.folder);
    let text = std::fs::read_to_string(again.folder.join("short.txt"));
    assert_eq!(text.expect("there"), "by the agent\n");
    assert_eq!(
        git_in(&again.folder, &["status", "--porcelain"]),
        "M  short.txt"
    );
    shop.merge(&again, as_commit()).await.expect("merged");
    assert_eq!(shop.git(&["worktree", "list"]).lines().count(), 1);
}

#[tokio::test]
async fn files_that_somebody_took_away_are_said_to_be_lost() {
    let shop = Repository::new();
    let tree = shop.begin().await;
    write(&tree.folder, "short.txt", "by the agent\n");
    let steps = shop.steps().await;
    steps.look(&tree.id).await.expect("looked at");
    // This takes them away itself, and git has the change.
    steps.rest(&tree.id, 1).expect("it rests");
    steps.fold(&tree.id).await.expect("folded");
    let back = steps.take_up(&tree.id).await.expect("taken up");
    assert!(!back.lost_files);

    write(&tree.folder, "short.txt", "by the agent, later\n");
    std::fs::remove_dir_all(&tree.top).expect("taken away");
    let back = steps.take_up(&tree.id).await.expect("taken up");
    assert!(back.lost_files);
    let text = std::fs::read_to_string(back.folder.join("short.txt"));
    assert_eq!(text.expect("there"), "by the agent\n");
    // It stays true: nobody can bring them back.
    steps.look(&tree.id).await.expect("looked at");
    steps.fold(&tree.id).await.expect("folded");
    let back = steps.take_up(&tree.id).await.expect("taken up");
    assert!(back.lost_files);

    // Also from one that nobody works in any more.
    let tree = shop.begin().await;
    steps.rest(&tree.id, 2).expect("it rests");
    std::fs::remove_dir_all(&tree.top).expect("taken away");
    let back = steps.take_up(&tree.id).await.expect("taken up");
    assert!(back.lost_files);
}

/// A worktree with a change, whose step was cut off in the middle of its
/// files. Returns the change too.
async fn half_there(at: Cut) -> (Repository, Worktree, ChangeId) {
    let shop = Repository::new();
    let tree = shop.begin().await;
    write(&tree.folder, "short.txt", "by the agent\n");
    let mut steps = shop.steps().await;
    let looked = steps.look(&tree.id).await.expect("looked at");
    if at == Cut::FilesComing {
        steps.fold(&tree.id).await.expect("folded");
    }
    steps.cut = Some(at);
    let cut = match at {
        Cut::FilesComing => steps.take_up(&tree.id).await.map(|_| ()),
        _ => steps.fold(&tree.id).await.map(|_| ()),
    };
    assert_eq!(cut, Err(WorktreeError::Failed("cut off".to_string())));
    assert!(tree.top.join("short.txt").exists());
    assert!(!tree.top.join("long.txt").exists());
    (shop, tree, looked.id)
}

#[tokio::test]
async fn files_that_are_half_gone_or_half_back_are_no_change() {
    for at in [Cut::FilesGoing, Cut::FilesComing] {
        // The same program looks again.
        let (shop, tree, change) = half_there(at).await;
        let steps = shop.steps().await;
        let looked = steps.look(&tree.id).await.expect("looked at");
        assert_eq!(looked.id, change, "{at:?}");
        assert!(!steps.shown(&looked.about).has_files);
        let back = steps.take_up(&tree.id).await.expect("they come back");
        assert!(back.has_files && back.folder.join("long.txt").exists());
        let looked = steps.look(&tree.id).await.expect("looked at");
        assert_eq!(looked.id, change, "{at:?}");

        // Another one starts.
        let (shop, tree, change) = half_there(at).await;
        let running = Running::over(shop.config()).await;
        let looked = running.look(&tree).await.expect("looked at");
        assert_eq!(looked.id, change, "{at:?}");
        assert!(!tree.top.exists());
        running.merge(&tree, &change).await.expect("merged");
        assert_eq!(shop.read("short.txt"), "by the agent\n");
        assert_eq!(shop.read("long.txt"), lines(1..=20));
    }
}

#[tokio::test]
async fn an_ignored_file_that_the_agent_added_stays_in_the_change() {
    let shop = Repository::new();
    let tree = shop.begin().await;
    write(&tree.folder, "target/keep", "wanted\n");
    git_in(&tree.top, &["add", "--force", "target/keep"]);
    let steps = shop.steps().await;
    let looked = steps.look(&tree.id).await.expect("looked at");
    steps.fold(&tree.id).await.expect("folded");
    steps.take_up(&tree.id).await.expect("taken up");
    let again = steps.look(&tree.id).await.expect("looked at");
    assert_eq!(again.id, looked.id);
    shop.merge(&tree, as_commit()).await.expect("merged");
    assert_eq!(shop.read("target/keep"), "wanted\n");
}

#[tokio::test]
async fn a_tracked_file_that_git_ignores_is_not_deleted_without_an_index() {
    let shop = Repository::new();
    shop.write("target/keep", "tracked\n");
    shop.git(&["add", "--force", "target/keep"]);
    shop.git(&["commit", "--quiet", "-m", "tracked and ignored"]);
    for is_whole in [true, false] {
        let tree = shop.begin().await;
        write(&tree.folder, "short.txt", "by the agent\n");
        let steps = shop.steps().await;
        let about = steps.about(&tree.id).expect("known");
        let own = about.own.expect("git knows it");
        match is_whole {
            true => std::fs::remove_dir_all(&own).expect("gone"),
            false => std::fs::remove_file(own.join("index")).expect("gone"),
        }
        let looked = steps.look(&tree.id).await.expect("looked at");
        let files = steps.files_between(&looked.start, &looked.change).await;
        let names: Vec<_> = files.expect("listed").into_iter().collect();
        let names: Vec<_> = names.into_iter().map(|file| file.path).collect();
        assert_eq!(names, paths(&["short.txt"]));
    }
}

/// Nothing brings them back, so the person hears of them, and a worktree that
/// rests keeps them.
#[tokio::test]
async fn files_that_git_ignores_are_named_and_kept() {
    let shop = Repository::new();
    shop.write(".gitignore", ".env\n/notes/\n*.log\ntarget/\nlocal/\n");
    shop.write(".worktreeinclude", ".env\nlocal/\n");
    shop.commit("a list");
    shop.write(".env", "KEY=secret\n");
    shop.write("local/a.toml", "port = 1\n");
    let tree = shop.begin().await;
    write(&tree.top, "target/debug/shop", "a program\n");
    assert_eq!(shop.told(&tree).await.ignored, None, "the person has them");

    write(&tree.top, "notes/plan/a.md", "first\n");
    write(&tree.top, "web/run.log", "it ran\n");
    write(&tree.top, "local/a.toml", "port = 2\n");
    let change = shop.told(&tree).await;
    assert!(change.files.is_empty(), "{change:?}");
    let ignored = change.ignored.as_ref().expect("there are some");
    assert_eq!(ignored.files, paths(&["local", "notes", "web/run.log"]));
    assert_eq!((ignored.more, &ignored.top), (0, &tree.top));
    let steps = shop.steps().await;
    assert!(!steps.fold(&tree.id).await.expect("looked at"));
    assert!(tree.top.join("notes/plan/a.md").exists());

    for written in ["notes", "web", "local"] {
        std::fs::remove_dir_all(tree.top.join(written)).expect("removed");
    }
    write(&tree.top, ".env", "KEY=another\n");
    let ignored = shop.told(&tree).await.ignored.expect("it is another one");
    assert_eq!(ignored.files, paths(&[".env"]));
    write(&tree.top, ".env", "KEY=secret\n");
    // The person's own may be another by now.
    shop.write(".env", "KEY=newer\n");
    assert_eq!(shop.told(&tree).await.ignored, None);
    assert!(steps.fold(&tree.id).await.expect("folded"));
    let again = steps.take_up(&tree.id).await.expect("taken up");
    let now = std::fs::read_to_string(again.top.join(".env"));
    assert_eq!(now.expect("it is there"), "KEY=newer\n");
    assert_eq!(shop.told(&tree).await.ignored, None);
}

#[cfg(unix)]
#[tokio::test]
async fn an_included_file_is_never_written_through_a_link() {
    use std::os::unix::fs::symlink;
    let shop = Repository::new();
    shop.write(".gitignore", ".env\nconfig/.env\n");
    shop.write(".worktreeinclude", ".env\n");
    shop.write("config/app.toml", "port = 1\n");
    shop.commit("a list");
    shop.write(".env", "KEY=secret\n");
    shop.write("config/.env", "KEY=other\n");
    let outside = shop.all().with_file_name("outside");
    std::fs::create_dir(&outside).expect("made");
    write(&outside, "target", "somebody's\n");

    let tree = shop.begin().await;
    assert_eq!(tree.not_copied, paths(&[]));
    // Git has a link by a name that it ignores when somebody adds it.
    std::fs::remove_file(tree.top.join(".env")).expect("removed");
    symlink(outside.join("target"), tree.top.join(".env")).expect("linked");
    git_in(&tree.top, &["add", "--force", ".env"]);
    std::fs::remove_dir_all(tree.top.join("config")).expect("removed");
    symlink(&outside, tree.top.join("config")).expect("linked");
    let steps = shop.steps().await;
    steps.fold(&tree.id).await.expect("folded");
    let again = steps.take_up(&tree.id).await.expect("taken up");

    let kept = std::fs::read_to_string(outside.join("target"));
    assert_eq!(kept.expect("there"), "somebody's\n");
    assert!(!outside.join(".env").exists());
    assert!(std::fs::symlink_metadata(tree.top.join(".env")).is_ok_and(|at| at.is_symlink()));
    let mut not = again.not_copied;
    not.sort();
    assert_eq!(not, paths(&[".env", "config/.env"]));
}

#[tokio::test]
async fn nothing_new_begins_while_a_cut_off_merge_cannot_be_settled() {
    let (shop, tree, before) = cut_off(Cut::FilesWritten).await;
    // Somebody else's lock has taken the place of ours.
    let lock = shop.top().join(".git/index.lock");
    std::fs::write(&lock, "another git command").expect("written");
    let running = Running::over(shop.config()).await;
    let none = running.make().await;
    let is_cut = |error: &WorktreeError| matches!(error, WorktreeError::CutOffMerge(_));
    assert!(
        matches!(&none, Err(NotMade::Failed(why)) if is_cut(why)),
        "{none:?}"
    );
    let change = running.look(&tree).await.expect("looked at");
    assert!(
        matches!(&change.fits, Err(NotMerged::Failed(why)) if is_cut(why)),
        "{change:?}"
    );
    let not = running.merge(&tree, &change.id).await;
    assert!(
        matches!(&not, Err(NotMerged::Failed(why)) if is_cut(why)),
        "{not:?}"
    );
    for named in [Some(&change.id), None] {
        let not = running.throw_away(&tree, named).await;
        assert!(not.as_ref().is_err_and(is_cut), "{not:?}");
    }

    std::fs::remove_file(&lock).expect("the other one is done");
    running.make().await.expect("made");
    assert_eq!(running.heard_settled().await, [(tree.id.clone(), false)]);
    assert_eq!(shop.status(), before);
    running.merge(&tree, &change.id).await.expect("merged");
}

#[tokio::test]
async fn a_worktree_goes_whatever_the_agent_did_to_it() {
    let shop = Repository::new();
    let tree = shop.begin().await;
    let outside = shop.dir.path().join("outside");
    write(&outside, "kept", "kept\n");
    write(&tree.top, "cache/file", "read-only\n");
    // On Unix a closed folder keeps its files, on Windows a closed file
    // stays.
    let shut = tree
        .top
        .join(if cfg!(unix) { "cache" } else { "cache/file" });
    let mut closed = std::fs::metadata(&shut).expect("there").permissions();
    closed.set_readonly(true);
    std::fs::set_permissions(&shut, closed).expect("closed");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&outside, tree.top.join("link")).expect("linked");
    std::fs::remove_file(tree.top.join(".git")).expect("removed");
    write(&tree.top, ".git/HEAD", "nonsense\n");

    let steps = shop.steps().await;
    let mut about = steps.about(&tree.id).expect("known");
    steps.away(&mut about).await.expect("gone");
    assert!(!tree.top.exists());
    assert!(outside.join("kept").exists());
    assert_eq!(shop.git(&["worktree", "list"]).lines().count(), 1);
}

// What git is told to run.

#[cfg(unix)]
#[tokio::test]
async fn no_program_that_git_is_told_to_run_runs() {
    let shop = Repository::new();
    let ran = shop.dir.path().join("ran");
    let note = |what: &str| format!("echo {what} >> '{}'; cat 2>/dev/null; true", ran.display());
    let script = |name: &str| {
        use std::os::unix::fs::PermissionsExt as _;
        shop.write(name, &format!("#!/bin/sh\n{}\n", note(name)));
        let runs = std::fs::Permissions::from_mode(0o755);
        std::fs::set_permissions(shop.top().join(name), runs).expect("set");
    };
    for hook in [
        "pre-commit",
        "post-checkout",
        "post-index-change",
        "reference-transaction",
    ] {
        script(&format!("hooks/{hook}"));
    }
    script("tools/monitor");
    shop.commit("tools");
    let before: &[(&str, &str)] = &[
        ("core.hooksPath", "hooks"),
        ("core.fsmonitor", "tools/monitor"),
        ("diff.external", "tools/monitor"),
        ("diff.own.textconv", "tools/monitor"),
        ("merge.own.driver", "tools/monitor %A"),
        ("filter.own.clean", "tools/monitor"),
        ("filter.own.smudge", "tools/monitor"),
        ("filter.own.required", "true"),
        ("commit.gpgSign", "true"),
        ("gpg.program", "tools/monitor"),
    ];
    for (key, value) in before {
        shop.git(&["config", key, value]);
    }
    let _ = std::fs::remove_file(&ran);

    let tree = shop.begin().await;
    // The agent names all of it, and makes a repository with hooks too.
    write(
        &tree.folder,
        ".gitattributes",
        "* filter=own merge=own diff=own\n",
    );
    write(&tree.folder, "short.txt", "by the agent\n");
    write(&tree.folder, "nested/file", "x\n");
    git_in(&tree.folder.join("nested"), &["init", "--quiet"]);
    git_in(
        &tree.folder.join("nested"),
        &["config", "core.fsmonitor", "../tools/monitor"],
    );
    // The branch moves, so that git has something to merge.
    write(&shop.top(), "long.txt", &lines(0..=20));
    git_in(
        &shop.top(),
        &[
            "-c",
            "core.hooksPath=/",
            "-c",
            "core.fsmonitor=false",
            "-c",
            "commit.gpgSign=false",
            "commit",
            "--quiet",
            "-am",
            "more",
        ],
    );
    let _ = std::fs::remove_file(&ran);
    let long = lines(1..=20).replace("line 18\n", "line 18, by the agent\n");
    write(&tree.folder, "long.txt", &long);

    let steps = shop.steps().await;
    let mut looked = steps.look(&tree.id).await.expect("looked at");
    steps
        .diff_of(&looked, Path::new("short.txt"))
        .await
        .expect("a diff");
    assert!(shop.told(&tree).await.wants_signing, "said beforehand");
    let merged = steps.merge(&mut looked, "main", as_commit()).await;
    assert!(merged.expect("merged").is_unsigned);
    let ran = std::fs::read_to_string(&ran).unwrap_or_default();
    assert_eq!(ran, "", "nothing ran");
    let nested = LeftOut::Repository("nested".into());
    assert_eq!(looked.left_out, [nested], "it is no part of the change");
}

#[tokio::test]
async fn a_folder_whose_files_go_through_an_unknown_filter_gets_no_worktree() {
    let shop = Repository::new();
    shop.git(&["config", "filter.own.clean", "tools/clean %f"]);
    shop.begin().await;

    shop.write(".gitattributes", "*.nb filter=own\n");
    shop.begin().await;
    shop.write("a.nb", "x\n");
    let none = shop.steps().await.begin("a task".into(), 1).await;
    let (name, command) = ("own".to_string(), "tools/clean %f".to_string());
    assert_eq!(none, Err(NotMade::Filter { name, command }));
}

#[cfg(unix)]
#[tokio::test]
async fn git_lfs_runs_and_asks_no_server() {
    use std::os::unix::fs::PermissionsExt as _;
    let shop = Repository::new();
    // It keeps a file with a word in front, and writes down who it asks. The
    // filter's name isn't `lfs`: this machine's settings can have that one.
    let tools = shop.all().with_file_name("tools");
    write(
        &tools,
        "git-lfs",
        "#!/bin/sh\ngit config lfs.url >> \"$(dirname \"$0\")/asked\"\n\
         case $1 in clean) sed 's/^/kept /' ;; *) sed 's/^kept //' ;; esac\n",
    );
    let lfs = tools.join("git-lfs");
    std::fs::set_permissions(&lfs, std::fs::Permissions::from_mode(0o755)).expect("set");
    for way in ["clean", "smudge"] {
        let command = format!("{} {way} -- %f", lfs.display());
        shop.git(&["config", &format!("filter.large.{way}"), &command]);
    }
    shop.git(&["config", "filter.large.required", "true"]);
    shop.write(".gitattributes", "*.png filter=large\n");
    shop.write("logo.png", "a picture\n");
    shop.commit("a picture");
    assert_eq!(shop.git(&["show", "HEAD:logo.png"]), "kept a picture");
    std::fs::remove_file(tools.join("asked")).expect("it ran");

    let tree = shop.begin().await;
    let there = std::fs::read_to_string(tree.top.join("logo.png"));
    assert_eq!(there.expect("there"), "a picture\n");
    write(&tree.top, "logo.png", "a better picture\n");
    shop.merge(&tree, as_commit()).await.expect("merged");
    assert_eq!(shop.read("logo.png"), "a better picture\n");
    let kept = shop.git(&["show", "HEAD:logo.png"]);
    assert_eq!(kept, "kept a better picture");
    let asked = std::fs::read_to_string(tools.join("asked")).expect("it ran");
    assert!(asked.lines().all(|url| url.ends_with("/fetches-nothing")));
    shop.git(&["add", "-A"]);
    let staged = shop.git(&["write-tree"]);
    let committed = shop.git(&["rev-parse", "HEAD^{tree}"]);
    assert_eq!(staged, committed, "nothing differs from the commit");
}

#[tokio::test]
async fn an_editor_that_looks_all_the_time_is_in_nobodys_way() {
    let shop = Repository::new();
    let trees = [shop.begin().await, shop.begin().await, shop.begin().await];
    for (number, tree) in trees.iter().enumerate() {
        write(&tree.folder, &format!("{number}.txt"), &lines(1..=50));
    }
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (top, is_done) = (shop.top(), done.clone());
    let editor = std::thread::spawn(move || {
        while !is_done.load(std::sync::atomic::Ordering::Relaxed) {
            git_in(&top, &["status", "--porcelain"]);
        }
    });
    let mut merged = Vec::new();
    for tree in &trees {
        merged.push(shop.merge(tree, as_commit()).await);
    }
    done.store(true, std::sync::atomic::Ordering::Relaxed);
    editor.join().expect("every look worked");
    assert!(merged.iter().all(Result::is_ok), "{merged:?}");
    assert_eq!(shop.status(), "");
    assert_eq!(shop.git(&["log", "--format=%s"]).lines().count(), 4);
}

// The actor.

/// What was broadcast, as others hear it.
#[derive(Clone, Debug, Default)]
struct Heard {
    changed: Arc<Mutex<Vec<usize>>>,
    settled: Arc<Mutex<Vec<(WorktreeId, bool)>>>,
}

struct Running {
    _host: ActorHost,
    runtime: ActorRuntime,
    worktrees: ActorHandle,
    heard: Heard,
}

impl Running {
    async fn over(config: WorktreesConfig) -> Self {
        let (host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let heard = Heard::default();
        let mut listener = runtime.new_actor::<Listener>();
        let (changed, settled) = (heard.changed.clone(), heard.settled.clone());
        listener
            .mutate_on_sync::<WorktreesChanged>(move |_, ctx| {
                let now = ctx.message().now.len();
                changed.lock().expect("whole").push(now);
            })
            .mutate_on_sync::<MergeSettled>(move |_, ctx| {
                let one = (ctx.message().worktree.clone(), ctx.message().is_merged);
                settled.lock().expect("whole").push(one);
            });
        let listener = listener.start().await;
        listener.subscribe::<WorktreesChanged>().await;
        listener.subscribe::<MergeSettled>().await;
        let worktrees = Worktrees::spawn(&mut runtime, config).await;
        Self {
            _host: host,
            runtime,
            worktrees,
            heard,
        }
    }

    async fn make(&self) -> Result<Worktree, NotMade> {
        let made_for = "a task".to_string();
        let made = self.worktrees.ask(MakeWorktree { made_for }).await;
        made.expect("an answer").result
    }

    async fn rest(&self, tree: &Worktree) {
        let worktree = tree.id.clone();
        let rests = self.worktrees.ask(RestWorktree { worktree }).await;
        rests.expect("an answer").result.expect("it rests");
    }

    async fn look(&self, tree: &Worktree) -> Result<Arc<super::Change>, WorktreeError> {
        let worktree = tree.id.clone();
        let looked = self.worktrees.ask(LookAtChange { worktree }).await;
        looked.expect("an answer").result
    }

    async fn merge(&self, tree: &Worktree, change: &ChangeId) -> Result<Merged, NotMerged> {
        let merge = MergeChange {
            worktree: tree.id.clone(),
            change: change.clone(),
            onto: "main".to_string(),
            how: as_commit(),
        };
        let merged = self.worktrees.ask(merge).await;
        merged.expect("an answer").result
    }

    async fn throw_away(
        &self,
        tree: &Worktree,
        change: Option<&ChangeId>,
    ) -> Result<(), WorktreeError> {
        let throw = ThrowAway {
            worktree: tree.id.clone(),
            change: change.cloned(),
        };
        let thrown = self.worktrees.ask(throw).await;
        thrown.expect("an answer").result
    }

    async fn list(&self) -> Vec<Worktree> {
        let listed = self.worktrees.ask(ListWorktrees { with_room: true }).await;
        listed.expect("an answer").result.expect("listed")
    }

    async fn heard_settled(&self) -> Vec<(WorktreeId, bool)> {
        for _ in 0..200 {
            let settled = self.heard.settled.lock().expect("whole").clone();
            if !settled.is_empty() {
                return settled;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        Vec::new()
    }
}

#[acton_actor]
struct Listener;

fn at(hour: i64) -> EventTime {
    let start = EventTime::parse_rfc3339("2026-12-31T00:00:00Z").expect("a time");
    EventTime::from_utc(start.as_utc() + chrono::Duration::hours(hour))
}

impl Repository {
    fn config(&self) -> WorktreesConfig {
        WorktreesConfig::new(self.top(), self.all())
    }
}

#[tokio::test]
async fn two_agents_work_at_once_and_the_person_merges_one_and_throws_the_other_away() {
    let shop = Repository::new();
    let running = Running::over(shop.config()).await;
    let (one, other) = tokio::join!(running.make(), running.make());
    let (one, other) = (one.expect("made"), other.expect("made"));
    assert_ne!(one.folder, other.folder);
    write(&one.folder, "short.txt", "by one\n");
    write(&other.folder, "short.txt", "by the other\n");

    let change = running.look(&one).await.expect("looked at");
    assert_eq!(change.fits.as_ref().expect("it fits").branch, "main");
    let read = ReadDiff {
        worktree: one.id.clone(),
        change: change.id.clone(),
        path: "short.txt".into(),
    };
    let read = running.worktrees.ask(read).await.expect("an answer");
    let diff = read.result.expect("read");
    assert!(format!("{diff:?}").contains("+by one"), "{diff:?}");

    // It changes once more, and nobody has seen that.
    write(&one.folder, "short.txt", "by one, again\n");
    let since = running.merge(&one, &change.id).await;
    let since_look = NotMerged::Failed(WorktreeError::ChangedSince);
    assert_eq!(since, Err(since_look));
    assert_eq!(shop.read("short.txt"), "short\n");

    let change = running.look(&one).await.expect("looked at");
    running.merge(&one, &change.id).await.expect("merged");
    assert_eq!(shop.read("short.txt"), "by one, again\n");
    let gone = running.look(&one).await;
    assert_eq!(gone.map(|_| ()), Err(WorktreeError::NoSuchWorktree));

    let change = running.look(&other).await.expect("looked at");
    let clash = change.fits.clone();
    assert_eq!(clash, Err(NotMerged::Clashes(paths(&["short.txt"]))));
    write(&other.folder, "short.txt", "by two, again\n");
    for seen in [Some(&change.id), None] {
        let not = running.throw_away(&other, seen).await;
        assert_eq!(not, Err(WorktreeError::ChangedSince));
    }
    assert!(other.folder.exists());
    let change = running.look(&other).await.expect("looked at");
    // What is no part of the change goes as well, so it counts too.
    shop.git(&["init", "-q", &other.folder.join("own").to_string_lossy()]);
    let not = running.throw_away(&other, Some(&change.id)).await;
    assert_eq!(not, Err(WorktreeError::ChangedSince));
    let change = running.look(&other).await.expect("looked at");
    let thrown = running.throw_away(&other, Some(&change.id)).await;
    thrown.expect("gone");
    assert_eq!(running.list().await, []);
    assert!(!other.folder.exists());
    // Git may keep the folder they were in, and nothing in it.
    let known = std::fs::read_dir(shop.top().join(".git/worktrees"));
    assert_eq!(known.map_or(0, |known| known.count()), 0);

    let heard = running.heard.changed.lock().expect("whole").clone();
    assert_eq!(heard, [1, 2, 1, 0]);
}

#[tokio::test]
async fn a_worktree_that_nobody_can_look_into_can_still_be_thrown_away() {
    let shop = Repository::new();
    let running = Running::over(shop.config()).await;
    let tree = running.make().await.expect("made");
    write(&tree.folder, "short.txt", "by one\n");
    // Somebody deletes the files before git has them.
    std::fs::remove_dir_all(&tree.folder).expect("deleted");
    let not = running.look(&tree).await;
    let is_failed = |not: &WorktreeError| matches!(not, WorktreeError::Failed(_));
    assert!(not.as_ref().is_err_and(is_failed), "{not:?}");

    let seen = ChangeId::of(b"seen before");
    let not = running.throw_away(&tree, Some(&seen)).await;
    assert!(not.as_ref().is_err_and(is_failed), "{not:?}");
    running.throw_away(&tree, None).await.expect("gone");
    assert_eq!(running.list().await, []);
}

#[tokio::test]
async fn a_change_becomes_a_branch_and_the_folder_stays_as_it_is() {
    let shop = Repository::new();
    shop.write("long.txt", "not committed\n");
    let before = shop.whole();
    let running = Running::over(shop.config()).await;
    let tree = running.make().await.expect("made");
    let keep = |change: &ChangeId, branch: &str| KeepAsBranch {
        worktree: tree.id.clone(),
        change: change.clone(),
        branch: branch.to_string(),
        message: "Say it louder".to_string(),
    };
    let ask = async |keep: KeepAsBranch| {
        let kept = running.worktrees.ask(keep).await;
        kept.expect("an answer").result
    };
    let change = running.look(&tree).await.expect("looked at").id.clone();
    assert_eq!(ask(keep(&change, "louder")).await, Err(NotKept::Nothing));

    write(&tree.folder, "short.txt", "SHORT\n");
    let change = running.look(&tree).await.expect("looked at").id.clone();
    assert_eq!(ask(keep(&change, "main")).await, Err(NotKept::NameTaken));
    assert_eq!(ask(keep(&change, "a..b")).await, Err(NotKept::NotAName));
    assert_eq!(ask(keep(&change, "-f")).await, Err(NotKept::NotAName));
    assert_eq!(ask(keep(&change, "@{-1}")).await, Err(NotKept::NotAName));
    assert_eq!(running.list().await.len(), 1);
    ask(keep(&change, "louder")).await.expect("kept");

    assert_eq!(shop.whole(), before);
    assert_eq!(shop.git(&["show", "louder:short.txt"]), "SHORT");
    assert_eq!(shop.git(&["show", "louder:long.txt"]), "not committed");
    let commits = shop.git(&["log", "--format=%an: %s", "main..louder"]);
    assert_eq!(commits.lines().next(), Some("A Person: Say it louder"));
    assert_eq!(commits.lines().count(), 2);
    assert_eq!(running.list().await, []);
}

#[tokio::test]
async fn files_go_after_a_day_of_rest_and_come_back() {
    let shop = Repository::new();
    let time = TimeSource::driven(at(0));
    let running = Running::over(shop.config().time_source(time.clone())).await;
    let tree = running.make().await.expect("made");
    write(&tree.folder, "short.txt", "by the agent\n");
    write(&tree.folder, "target/large", "built\n");
    running.rest(&tree).await;

    time.advance_to(at(23)).expect("later");
    running.make().await.expect("made");
    assert!(tree.folder.join("target/large").exists());
    time.advance_to(at(24)).expect("later");
    let other = running.make().await.expect("made");
    assert!(!tree.folder.exists());
    assert!(other.folder.exists(), "somebody works in it");
    let change = running.look(&tree).await.expect("looked at");
    assert_eq!(change.files.len(), 1);

    let worktree = tree.id.clone();
    let again = running.worktrees.ask(UseWorktree { worktree }).await;
    let again = again.expect("an answer").result.expect("it is back");
    assert_eq!(again.folder, tree.folder);
    let back = std::fs::read_to_string(tree.folder.join("short.txt"));
    assert_eq!(back.expect("there"), "by the agent\n");
}

#[tokio::test]
async fn when_room_is_short_those_that_rest_make_some_and_then_none_is_made() {
    let shop = Repository::new();
    let running = Running::over(shop.config().room(50_000)).await;
    let tree = running.make().await.expect("made");
    write(&tree.folder, "target/large", &"built ".repeat(10_000));
    let none = running.make().await;
    assert!(
        matches!(none, Err(NotMade::NoRoom { takes, may: 50_000 }) if takes > 60_000),
        "{none:?}"
    );
    running.rest(&tree).await;
    assert!(!tree.folder.exists());
    running.make().await.expect("there is room again");

    // What no change could bring back stays, however short the room is.
    let clone = running.make().await.expect("made");
    git_in(&clone.folder, &["init", "--quiet", "library"]);
    write(&clone.folder, "library/work", &"work ".repeat(12_000));
    running.rest(&clone).await;
    assert!(clone.folder.join("library/work").exists());
    let none = running.make().await;
    assert!(matches!(none, Err(NotMade::NoRoom { .. })), "{none:?}");
}

#[tokio::test]
async fn a_start_puts_in_order_what_a_killed_program_left() {
    let (shop, tree, before) = cut_off(Cut::BranchMoved).await;
    let steps = shop.steps().await;
    let half = steps.begin("a task".into(), 1).await.expect("made");
    let mut about = steps.about(&half.id).expect("known");
    about.start = None;
    steps.place.save(&about).expect("saved");
    let place = tree.top.parent().and_then(Path::parent).expect("a place");
    let left = place.join("step-left");
    std::fs::create_dir(&left).expect("made");
    let empty = place.join(WorktreeId::new().to_string());
    std::fs::create_dir(&empty).expect("made");
    // A later version of this program can have written it.
    let newer = place.join(WorktreeId::new().to_string());
    std::fs::create_dir(&newer).expect("made");
    write(&newer, "about.json", "{\"in\": \"other words\"}");

    let running = Running::over(shop.config()).await;
    assert_eq!(running.list().await, []);
    assert_eq!(running.heard_settled().await, [(tree.id.clone(), true)]);
    assert!(!half.top.exists() && !left.exists() && !empty.exists());
    assert!(newer.join("about.json").exists());
    assert_eq!(shop.status(), before);
    assert_eq!(shop.git(&["worktree", "list"]).lines().count(), 1);
}

#[tokio::test]
async fn a_step_waits_for_another_program_and_goes_on_when_that_is_gone() {
    let shop = Repository::new();
    let mut running = Running::over(shop.config()).await;
    running.make().await.expect("made");
    let place = shop.steps().await.place.lock();
    let file = std::fs::File::open(place).expect("the lock is there");
    file.lock().expect("locked");
    {
        let made = running.make();
        tokio::pin!(made);
        let soon = tokio::time::timeout(Duration::from_millis(400), &mut made).await;
        assert!(soon.is_err(), "it waits");
        drop(file);
        made.await.expect("made");
    }
    assert_eq!(running.list().await.len(), 2);
    running.runtime.shutdown_all().await.expect("it stops");
}

#[tokio::test]
async fn a_second_checkout_has_worktrees_of_its_own() {
    let shop = Repository::new();
    let beside = shop.all().with_file_name("beside");
    let added = beside.to_string_lossy().into_owned();
    shop.git(&["worktree", "add", "--quiet", "-b", "side", &added]);
    let tree = shop.begin().await;
    let config = WorktreesConfig::new(&beside, shop.all());
    let running = Running::over(config).await;
    assert_eq!(running.list().await, []);
    let own = running.make().await.expect("made");
    write(&own.folder, "short.txt", "on the side\n");
    let change = running.look(&own).await.expect("looked at");
    let onto = change.fits.clone().expect("it fits");
    assert_eq!(onto.branch, "side");
    let merge = MergeChange {
        worktree: own.id.clone(),
        change: change.id.clone(),
        onto: onto.branch,
        how: MergeAs::Edits,
    };
    let merged = running.worktrees.ask(merge).await.expect("an answer");
    merged.result.expect("merged");
    assert_eq!(git_in(&beside, &["status", "--porcelain"]), " M short.txt");
    assert_eq!(shop.status(), "");
    assert!(tree.folder.exists());
}

#[tokio::test]
async fn a_folder_without_git_has_no_worktrees_and_gets_none() {
    let dir = tempfile::tempdir().expect("a folder");
    let folder = dir.path().join("notes");
    std::fs::create_dir(&folder).expect("made");
    let config = WorktreesConfig::new(&folder, dir.path().join("worktrees"));
    let running = Running::over(config).await;
    assert_eq!(running.list().await, []);
    assert_eq!(running.make().await, Err(NotMade::NotInGit));
}
