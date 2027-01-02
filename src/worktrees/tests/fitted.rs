//! A change that clashes with the branch and is fitted to it.

use super::aside::{is_same, program_at, said_by_git, seen};
use super::*;
use crate::worktrees::{Fitted, MadeOf, NotFitted, NotMarked, SideDid};

/// What the person's branch has of `short.txt` by then.
const THEIRS: &str = "by the person\n";

impl Running {
    async fn fit(&self, tree: &Worktree) -> Result<Fitted, NotFitted> {
        let fit = FitToBranch {
            worktree: tree.id.clone(),
            change: self.look(tree).await.expect("looked at").id.clone(),
        };
        let fitted = self.worktrees.ask(fit).await;
        fitted.expect("an answer").result
    }

    /// An agent that was told of the clash with this side answers.
    async fn hears_of(&self, tree: &Worktree, side: &str) {
        let answered = AgentAnswered {
            worktree: tree.id.clone(),
            side: side.to_string(),
        };
        let noted = self.worktrees.ask(answered).await;
        noted.expect("an answer").result.expect("noted");
    }

    async fn swap(&self, tree: &Worktree) -> Result<Option<Fitted>, NotFitted> {
        let swap = SwapVersions {
            worktree: tree.id.clone(),
            change: self.look(tree).await.expect("looked at").id.clone(),
        };
        let swapped = self.worktrees.ask(swap).await;
        swapped.expect("an answer").result
    }
}

impl Repository {
    /// The person's branch goes on, in the places where the agent is too and
    /// in others.
    fn goes_on(&self) -> String {
        self.write("short.txt", THEIRS);
        let long = lines(1..=20).replace("line 2\n", "line two\n");
        self.write("long.txt", &long);
        self.write("theirs.txt", "new on the branch\n");
        self.commit("the person's")
    }

    fn tidied(&self) {
        self.git(&["reflog", "expire", "--expire=now", "--all"]);
        self.git(&["gc", "--quiet", "--prune=now"]);
    }
}

fn text(tree: &Worktree, name: &str) -> String {
    std::fs::read_to_string(tree.top.join(name)).expect("it is there")
}

/// What the agent changes: one place that clashes, one that doesn't, and what
/// is its own.
fn works(tree: &Worktree) {
    write(&tree.top, "short.txt", "by the agent\n");
    let long = lines(1..=20).replace("line 19\n", "line nineteen\n");
    write(&tree.top, "long.txt", &long);
    write(&tree.top, "new/one.txt", "new\n");
    write(&tree.top, "target/app", "built\n");
}

#[tokio::test]
async fn a_change_that_clashes_is_fitted_and_put_right_and_merged() {
    let shop = Repository::new();
    let running = Running::over(shop.config()).await;
    let tree = running.make().await.expect("made");
    git_in(&tree.top, &["checkout", "-q", "-b", "agents/own"]);
    works(&tree);
    git_in(&tree.top, &["commit", "-qam", "one of the agent's"]);
    write(&tree.top, "new/two.txt", "new too\n");
    let agents = git_in(&tree.top, &["rev-parse", "HEAD"]);
    let head = shop.goes_on();
    let folder = shop.whole();
    let before = running.look(&tree).await.expect("looked at");
    assert!(!before.has_other_version && before.fitted.is_none());
    let (was, was_git) = (seen(&tree.top), said_by_git(&tree.top));

    let fitted = running.fit(&tree).await.expect("fitted");
    assert_eq!(fitted.clashed, [Path::new("short.txt")]);
    assert!(fitted.not_marked.is_empty(), "{:?}", fitted.not_marked);
    let marked = text(&tree, "short.txt");
    for part in ["<<<<<<<", THEIRS, "|||||||", "short\n", "by the agent\n"] {
        assert!(marked.contains(part), "{part}: {marked}");
    }
    let long = text(&tree, "long.txt");
    assert!(long.contains("line two\n") && long.contains("line nineteen\n"));
    assert_eq!(text(&tree, "theirs.txt"), "new on the branch\n");
    assert_eq!(text(&tree, "target/app"), "built\n");
    // To git it begins at the branch, and the agent's own branch stays.
    assert_eq!(git_in(&tree.top, &["rev-parse", "HEAD"]), head);
    assert_eq!(shop.git(&["rev-parse", "agents/own"]), agents);
    let status = git_in(&tree.top, &["status", "--porcelain"]);
    assert_eq!(
        status,
        "M  long.txt\nA  new/one.txt\nA  new/two.txt\nM  short.txt"
    );
    assert_eq!(shop.whole(), folder, "the person's files are not touched");

    // Nobody merges git's marks.
    let now = running.look(&tree).await.expect("looked at");
    assert_eq!(now.fitted, Some(fitted));
    assert!(now.has_other_version && now.id != before.id);
    let marked = NotMerged::StillClashes(vec!["short.txt".into()]);
    assert_eq!(now.fits, Err(marked.clone()));
    assert_eq!(running.merge(&tree, &now.id).await, Err(marked.clone()));
    assert_eq!(running.fit(&tree).await, Err(NotFitted::NotNow(marked)));
    assert_eq!(now.goes_to(&MergeAs::Edits), None);
    // What they saw before is not merged for it either.
    let old = running.merge(&tree, &before.id).await;
    let since = WorktreeError::ChangedSince;
    assert_eq!(old, Err(NotMerged::Failed(since)));
    write(&tree.top, "short.txt", "by both\n");
    let right = running.look(&tree).await.expect("looked at");
    assert!(right.fits.is_ok(), "{:?}", right.fits);

    // Back to what was there, and forth again.
    shop.tidied();
    let fitted = (seen(&tree.top), right.id.clone());
    running.swap(&tree).await.expect("gone back");
    is_same(&seen(&tree.top), &was, "back");
    let git = said_by_git(&tree.top);
    assert_eq!(git.0, was_git.0);
    assert_eq!(
        git_in(&tree.top, &["branch", "--show-current"]),
        "agents/own"
    );
    let back = running.look(&tree).await.expect("looked at");
    assert_eq!(back.id, before.id);
    assert!(back.has_other_version && back.fitted.is_none());
    assert!(matches!(back.fits, Err(NotMerged::Clashes(_))));
    shop.tidied();
    running.swap(&tree).await.expect("gone forth");
    is_same(&seen(&tree.top), &fitted.0, "forth");
    assert_eq!(running.look(&tree).await.expect("looked at").id, fitted.1);

    running.merge(&tree, &fitted.1).await.expect("merged");
    assert_eq!(shop.read("short.txt"), "by both\n");
    assert_eq!(shop.git(&["rev-parse", "HEAD~1"]), head);
    assert_eq!(shop.git(&["rev-parse", "agents/own"]), agents);
    assert_eq!(shop.git(&["worktree", "list"]).lines().count(), 1);
}

#[tokio::test]
async fn a_clash_without_marks_is_named() {
    let shop = Repository::new();
    let running = Running::over(shop.config()).await;
    let tree = running.make().await.expect("made");
    write(&tree.top, "short.txt", "by the agent\n");
    std::fs::remove_file(shop.top().join("short.txt")).expect("removed");
    shop.commit("it goes");
    let fitted = running.fit(&tree).await.expect("fitted");
    assert_eq!(fitted.clashed, [Path::new("short.txt")]);
    let gone = NotMarked {
        path: "short.txt".into(),
        on_branch: SideDid::Deleted,
        in_change: SideDid::Changed,
        named_by: Vec::new(),
        branch_diff: None,
    };
    assert_eq!(fitted.not_marked, [gone]);
    assert_eq!(text(&tree, "short.txt"), "by the agent\n");
    let clashes = Err(NotMerged::StillClashes(fitted.clashed.clone()));
    let now = running.look(&tree).await.expect("looked at");
    assert_eq!(now.fits, clashes, "it undoes what the branch has");
    running.hears_of(&tree, "0123").await;
    let now = running.look(&tree).await.expect("looked at");
    assert_eq!(now.fits, clashes, "that was another clash");
    running.hears_of(&tree, &fitted.side).await;
    let now = running.look(&tree).await.expect("looked at");
    assert!(now.fits.is_ok(), "{:?}", now.fits);
    // Going back and forth changes nothing about that.
    assert_eq!(running.swap(&tree).await.expect("gone back"), None);
    let forth = running.swap(&tree).await.expect("gone forth");
    assert!(forth.expect("it clashed").has_answer);
    let now = running.look(&tree).await.expect("looked at");
    assert!(now.fits.is_ok(), "{:?}", now.fits);
}

/// The branch began to use what the agent deletes.
#[tokio::test]
async fn what_still_names_a_deleted_file_is_said() {
    let shop = Repository::new();
    shop.write("src/old_export.py", "x = 1\n");
    shop.commit("an export");
    let running = Running::over(shop.config()).await;
    let tree = running.make().await.expect("made");
    std::fs::remove_file(tree.top.join("src/old_export.py")).expect("removed");
    shop.write("src/old_export.py", "x = 2\n");
    shop.write("report.py", "from src.old_export import x\n");
    shop.write("other.py", "my_old_exports = 1\n");
    shop.commit("a report");

    let fitted = running.fit(&tree).await.expect("fitted");
    let named = |fitted: &Fitted| fitted.not_marked[0].named_by.clone();
    assert_eq!(named(&fitted), [Path::new("report.py")]);
    std::fs::remove_file(tree.top.join("src/old_export.py")).expect("removed");
    let now = running.look(&tree).await.expect("looked at");
    let clash = now.fitted.as_ref().expect("it was fitted");
    assert_eq!(now.made_of(&clash.not_marked[0]), MadeOf::Deleted);
    let says = clash.not_marked[0].still_named();
    assert_eq!(says.as_deref(), Some("report.py still names it."));
    // It is about the files as they are.
    write(&tree.top, "report.py", "x = 2\n");
    let now = running.look(&tree).await.expect("looked at");
    assert!(named(now.fitted.as_ref().expect("it was")).is_empty());
}

/// An agent that moves the code of a file knows it as it was. What the branch
/// changed there is in no file of its copy, and was lost.
#[tokio::test]
async fn what_the_branch_changed_in_a_deleted_file_is_shown() {
    let shop = Repository::new();
    shop.write("old_export.py", &lines(1..=30));
    shop.write("test_report.py", "expects 1\n");
    shop.write("sign.png", "\0old");
    shop.commit("an export");
    let running = Running::over(shop.config()).await;
    let tree = running.make().await.expect("made");
    for file in ["old_export.py", "sign.png"] {
        std::fs::remove_file(tree.top.join(file)).expect("removed");
    }
    write(&tree.top, "test_own.py", "expects 1\n");
    let fixed = lines(1..=30).replace("line 9\n", "line nine\n");
    shop.write("old_export.py", &fixed);
    shop.write("test_report.py", "expects 2\nand 3\n");
    shop.write("sign.png", "\0new");
    shop.commit("rows without a price are left out");

    let fitted = running.fit(&tree).await.expect("fitted");
    let of = |fitted: &Fitted, name: &str| {
        let mut files = fitted.not_marked.iter();
        let file = files.find(|file| file.path == Path::new(name));
        file.expect("it clashed").branch_diff.clone()
    };
    let diff = of(&fitted, "old_export.py").expect("the branch changed it");
    let hunks = diff.hunks().expect("there are lines");
    assert!(hunks.starts_with("@@ "), "{hunks}");
    assert!(hunks.contains("\n-line 9\n+line nine\n"), "{hunks}");
    assert_eq!(of(&fitted, "sign.png"), None, "nobody can read that");
    // What the agent is told to run shows the same.
    let side = [&format!("{}~1", fitted.side), &fitted.side];
    let shown = ["diff", side[0], side[1], "--", "old_export.py"];
    assert!(git_in(&tree.top, &shown).contains("+line nine"));

    // Only the branch's test, once the agent is done and takes lines from it.
    write(&tree.top, "test_report.py", "expects 1\nand 3\n");
    write(&tree.top, "test_own.py", "expects 3\n");
    let tests = |now: &Change| now.fitted.clone().expect("it was fitted").branch_tests;
    let now = running.look(&tree).await.expect("looked at");
    assert!(tests(&now).is_empty(), "nobody has answered");
    running.hears_of(&tree, &fitted.side).await;
    let now = running.look(&tree).await.expect("looked at");
    assert_eq!(tests(&now), [Path::new("test_report.py")]);
    write(&tree.top, "test_report.py", "expects 2\nand 3\nand 4\n");
    let now = running.look(&tree).await.expect("looked at");
    assert!(tests(&now).is_empty(), "one that only grew is as it was");
}

#[test]
fn a_test_is_known_by_its_name() {
    for name in [
        "test_cart.py",
        "cart_test.go",
        "src/cart.spec.ts",
        "src/CartTest.java",
        "tests/shop.rs",
        "web/__tests__/cart.js",
        "tests.py",
    ] {
        assert!(super::super::fitted::is_test(Path::new(name)), "{name}");
    }
    for name in [
        "latest.py",
        "src/contest.rs",
        "attestation/a.rs",
        "shop.txt",
    ] {
        assert!(!super::super::fitted::is_test(Path::new(name)), "{name}");
    }
}

/// Git and the agent's shell name a file the same way there, whatever is above.
#[tokio::test]
async fn an_agent_in_a_lower_folder_reaches_the_files_that_it_is_told_of() {
    let shop = Repository::new();
    shop.write("web/shop/export.py", "x = 1\n");
    shop.commit("a shop");
    let inside = shop.top().join("web/shop");
    let running = Running::over(WorktreesConfig::new(&inside, shop.all())).await;
    let tree = running.make().await.expect("made");
    assert_eq!(tree.folder, tree.top.join("web/shop"));
    write(&tree.folder, "export.py", "x = 2\n");
    std::fs::remove_file(inside.join("export.py")).expect("removed");
    shop.write("web/menu.py", "import export\n");
    shop.commit("a menu");

    let fitted = running.fit(&tree).await.expect("fitted");
    assert_eq!(fitted.clashed, [Path::new("web/shop/export.py")]);
    let seen = fitted.as_seen_by_the_agent();
    assert_eq!(seen.clashed, [Path::new("export.py")]);
    let file = &seen.not_marked[0];
    assert_eq!(file.named_by, [Path::new("../menu.py")]);
    for one in [&file.path, &file.named_by[0]] {
        assert!(tree.folder.join(one).exists(), "{}", one.display());
    }
    let own = format!("{}:./{}", seen.agents_side, file.path.display());
    assert!(git_in(&tree.folder, &["show", &own]).contains("x = 2"));
}

#[tokio::test]
async fn whose_file_is_there_is_said_where_git_marks_nothing() {
    let shop = Repository::new();
    shop.write("sign.png", "\0old");
    shop.write("moved.txt", &lines(1..=9));
    shop.commit("a sign");
    let running = Running::over(shop.config()).await;
    let tree = running.make().await.expect("made");
    std::fs::remove_file(tree.top.join("short.txt")).expect("removed");
    write(&tree.top, "sign.png", "\0by the agent");
    let moves = |top: &Path, to: &str| std::fs::rename(top.join("moved.txt"), top.join(to));
    moves(&tree.top, "agents.txt").expect("moved");
    shop.write("short.txt", THEIRS);
    shop.write("sign.png", "\0by the person");
    moves(&shop.top(), "persons.txt").expect("moved");
    shop.commit("the person's");

    let fitted = running.fit(&tree).await.expect("fitted");
    let of = |name: &str| {
        let mut files = fitted.not_marked.iter();
        let found = files.find(|file| file.path == Path::new(name));
        found.cloned().expect("it is named")
    };
    let did = |name: &str| (of(name).on_branch, of(name).in_change);
    assert_eq!(did("short.txt"), (SideDid::Changed, SideDid::Deleted));
    assert_eq!(text(&tree, "short.txt"), THEIRS, "the branch's is there");
    assert_eq!(did("sign.png"), (SideDid::Changed, SideDid::Changed));
    assert_eq!(text(&tree, "sign.png"), "\0by the person");
    let agents = format!("{}:sign.png", fitted.agents_side);
    let agents = git_in(&tree.top, &["show", &agents]);
    assert!(agents.contains("by the agent"), "{agents}");
    let to = |name: &str| SideDid::RenamedTo(name.into());
    assert_eq!(did("moved.txt"), (to("persons.txt"), to("agents.txt")));
    let from = || SideDid::RenamedFrom("moved.txt".into());
    assert_eq!(did("agents.txt"), (SideDid::NeverHadIt, from()));
    assert_eq!(did("persons.txt"), (from(), SideDid::NeverHadIt));

    // What the agent makes of them is told against the branch.
    let now = running.look(&tree).await.expect("looked at");
    let made = |now: &Change, name: &str| now.made_of(&of(name));
    assert_eq!(made(&now, "short.txt"), MadeOf::AsOnBranch);
    assert_eq!(made(&now, "sign.png"), MadeOf::AsOnBranch);
    assert_eq!(made(&now, "moved.txt"), MadeOf::StaysAway);
    assert_eq!(made(&now, "agents.txt"), MadeOf::New);
    assert_eq!(made(&now, "persons.txt"), MadeOf::AsOnBranch);
    std::fs::remove_file(tree.top.join("short.txt")).expect("removed");
    write(&tree.top, "sign.png", "\0by both");
    write(&tree.top, "moved.txt", "here again\n");
    let now = running.look(&tree).await.expect("looked at");
    assert_eq!(made(&now, "short.txt"), MadeOf::Deleted);
    assert_eq!(made(&now, "sign.png"), MadeOf::Another);
    assert_eq!(made(&now, "moved.txt"), MadeOf::ComesBack);
}

/// Git names only the new name of a file that one side renamed.
#[tokio::test]
async fn a_file_that_one_side_renamed_and_the_other_deleted_is_named_by_both_names() {
    let shop = Repository::new();
    shop.write("moved.txt", &lines(1..=9));
    shop.commit("a list");
    let running = Running::over(shop.config()).await;
    let tree = running.make().await.expect("made");
    std::fs::remove_file(tree.top.join("moved.txt")).expect("removed");
    let moved = std::fs::rename(shop.top().join("moved.txt"), shop.top().join("now.txt"));
    moved.expect("moved");
    shop.commit("another name");

    let fitted = running.fit(&tree).await.expect("fitted");
    assert_eq!(fitted.clashed, [Path::new("now.txt")]);
    let was = NotMarked {
        path: "moved.txt".into(),
        on_branch: SideDid::RenamedTo("now.txt".into()),
        in_change: SideDid::Deleted,
        named_by: Vec::new(),
        branch_diff: None,
    };
    let now = NotMarked {
        path: "now.txt".into(),
        on_branch: SideDid::RenamedFrom("moved.txt".into()),
        in_change: SideDid::NeverHadIt,
        named_by: Vec::new(),
        branch_diff: None,
    };
    assert_eq!(fitted.not_marked, [was, now]);
}

#[tokio::test]
async fn a_clash_without_marks_is_not_merged_when_the_agent_never_heard_of_it() {
    let shop = Repository::new();
    let tree = shop.begin().await;
    write(&tree.top, "short.txt", "by the agent\n");
    std::fs::remove_file(shop.top().join("short.txt")).expect("removed");
    shop.commit("it goes");
    let mut program = program_at(&shop, &tree, "version coming");
    // On Unix this is `kill -9`.
    program.kill().expect("killed");
    program.wait().expect("gone");
    let running = Running::over(shop.config()).await;
    let now = running.look(&tree).await.expect("looked at");
    let clashes = NotMerged::StillClashes(vec!["short.txt".into()]);
    assert_eq!(now.fits, Err(clashes));
    let fitted = now.fitted.as_ref().expect("it was fitted");
    assert!(!fitted.has_answer);
    running.hears_of(&tree, &fitted.side).await;
    let now = running.look(&tree).await.expect("looked at");
    assert!(now.fits.is_ok(), "{:?}", now.fits);
}

#[tokio::test]
async fn only_what_clashes_is_fitted() {
    let shop = Repository::new();
    let running = Running::over(shop.config()).await;
    let tree = running.make().await.expect("made");
    write(&tree.top, "short.txt", "by the agent\n");
    assert_eq!(running.fit(&tree).await, Err(NotFitted::NothingClashes));
    assert_eq!(running.swap(&tree).await, Err(NotFitted::NoOtherVersion));

    // One that began with that change waits until the person has decided.
    let from = MakeWorktreeFrom {
        made_for: "another task".to_string(),
        from: tree.id.clone(),
        only_reads: false,
    };
    let made = running.worktrees.ask(from).await.expect("an answer");
    let next = made.result.expect("made");
    write(&next.top, "short.txt", "by the next agent\n");
    let why = running.fit(&next).await;
    let waits = |why: &Result<_, NotFitted>| {
        matches!(why, Err(NotFitted::NotNow(NotMerged::ComesAfter { .. })))
    };
    assert!(waits(&why), "{why:?}");
    let change = running.look(&tree).await.expect("looked at").id.clone();
    running.merge(&tree, &change).await.expect("merged");
    // By then the branch went on in the same place.
    shop.write("short.txt", THEIRS);
    let head = shop.commit("the person's");
    let fitted = running.fit(&next).await.expect("fitted");
    assert_eq!(fitted.clashed, [Path::new("short.txt")]);
    write(&next.top, "short.txt", "by all\n");
    let change = running.look(&next).await.expect("looked at").id.clone();
    running.merge(&next, &change).await.expect("merged");
    assert_eq!(shop.git(&["rev-parse", "HEAD~1"]), head);
    assert_eq!(shop.git(&["show", "HEAD:short.txt"]), "by all");
}

#[tokio::test]
async fn what_is_in_no_commit_of_the_agents_is_not_written_over() {
    let shop = Repository::new();
    let running = Running::over(shop.config()).await;
    let tree = running.make().await.expect("made");
    works(&tree);
    write(&tree.top, ".env", "KEY=agent\n");
    shop.write(".env", "KEY=branch\n");
    shop.git(&["add", "--force", ".env"]);
    shop.goes_on();
    let before = (seen(&tree.top), said_by_git(&tree.top));
    let why = running.fit(&tree).await.expect_err("it is in the way");
    assert!(why.to_string().starts_with(".env is in the way"), "{why}");
    is_same(&seen(&tree.top), &before.0, "not fitted");
    assert_eq!(said_by_git(&tree.top), before.1);
}

#[tokio::test]
async fn a_fitted_change_rests_and_comes_back() {
    let shop = Repository::new();
    let config = shop.config().rest(Duration::ZERO);
    let running = Running::over(config).await;
    let tree = running.make().await.expect("made");
    works(&tree);
    let first = running.look(&tree).await.expect("looked at").id.clone();
    shop.goes_on();
    running.fit(&tree).await.expect("fitted");
    let fitted = running.look(&tree).await.expect("looked at").id.clone();
    running.rest(&tree).await;
    assert!(!tree.top.exists());
    shop.tidied();
    let worktree = tree.id.clone();
    let used = running.worktrees.ask(UseWorktree { worktree }).await;
    used.expect("an answer").result.expect("in use");
    assert_eq!(running.look(&tree).await.expect("looked at").id, fitted);
    running.swap(&tree).await.expect("gone back");
    assert_eq!(running.look(&tree).await.expect("looked at").id, first);
    running
        .throw_away(&tree, None)
        .await
        .expect_err("it has one");
    running
        .throw_away(&tree, Some(&first))
        .await
        .expect("thrown away");
    assert_eq!(shop.git(&["worktree", "list"]).lines().count(), 1);
}

#[tokio::test]
async fn a_program_killed_while_it_fits_a_change_loses_nothing() {
    for point in ["version noted", "version coming"] {
        let shop = Repository::new();
        let tree = shop.begin().await;
        works(&tree);
        let before = shop.steps().await.look(&tree.id).await;
        let before = (before.expect("looked at").id, seen(&tree.top));
        let head = shop.goes_on();
        let mut program = program_at(&shop, &tree, point);
        let running = Running::over(shop.config()).await;
        let looked = running.look(&tree).await.map(|_| ());
        assert_eq!(looked, Err(WorktreeError::ChangeIsOut), "{point}");
        // On Unix this is `kill -9`.
        program.kill().expect("killed");
        program.wait().expect("gone");
        shop.tidied();

        let now = running.look(&tree).await.expect("looked at");
        assert_eq!(
            now.fits,
            Err(NotMerged::StillClashes(vec!["short.txt".into()])),
            "{point}"
        );
        assert_eq!(git_in(&tree.top, &["rev-parse", "HEAD"]), head);
        assert_eq!(text(&tree, "theirs.txt"), "new on the branch\n");
        running.swap(&tree).await.expect("gone back");
        is_same(&seen(&tree.top), &before.1, point);
        assert_eq!(running.look(&tree).await.expect("looked at").id, before.0);
    }
}
