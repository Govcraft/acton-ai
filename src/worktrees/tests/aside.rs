//! A change that goes out of its worktree for a while and comes back.

use std::collections::BTreeMap;
use std::process::{Child, Command, Stdio};
use std::time::{Instant, SystemTime};

use super::*;

/// What tells this program's own tests, started once more, to be the program
/// that is killed: the person's folder, the worktrees, the one to work in,
/// the point, and the file that says that it came there. One in each line.
const PART: &str = "ACTON_AI_TEST_KILLED_PROGRAM";

/// Something in a folder, as far as it can be seen: what it is and how it may
/// be used, and what is in it.
pub(super) type Seen = BTreeMap<PathBuf, (String, Vec<u8>)>;

pub(super) fn seen(top: &Path) -> Seen {
    let mut all = Seen::new();
    let mut folders = vec![top.to_path_buf()];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(&folder).expect("a folder").flatten() {
            let path = entry.path();
            let about = entry.metadata().expect("known");
            #[cfg(unix)]
            let mode = std::os::unix::fs::PermissionsExt::mode(&about.permissions()) & 0o111;
            #[cfg(not(unix))]
            let mode = 0;
            let (kind, has) = if about.is_dir() {
                folders.push(path.clone());
                ("folder".to_string(), Vec::new())
            } else if about.is_symlink() {
                let to = std::fs::read_link(&path).expect("a link");
                ("link".to_string(), to.as_os_str().as_encoded_bytes().into())
            } else if about.len() > 1_000_000 {
                (format!("{} bytes", about.len()), Vec::new())
            } else {
                let text = std::fs::read(&path).expect("it can be read");
                (format!("file {mode:o}"), text)
            };
            let name = path.strip_prefix(top).expect("inside").to_path_buf();
            all.insert(name, (kind, has));
        }
    }
    all
}

/// Says which names differ, where any do.
pub(super) fn is_same(now: &Seen, before: &Seen, at: &str) {
    let names = now.keys().chain(before.keys());
    let differ = names.filter(|name| now.get(*name) != before.get(*name));
    let differ: Vec<_> = differ.collect();
    assert!(differ.is_empty(), "{at}: {differ:?}");
}

fn written(path: &Path) -> SystemTime {
    let about = std::fs::symlink_metadata(path).expect("there");
    about.modified().expect("known")
}

fn large(path: &Path) {
    let file = std::fs::File::create(path).expect("made");
    file.set_len(100_000_001).expect("long");
}

impl Repository {
    /// A worktree in which an agent did every kind of thing.
    async fn with_work(&self) -> Worktree {
        self.write(".gitattributes", "*.crlf text\n");
        self.write("goes.txt", &lines(30..=50));
        self.write("old/name.txt", &lines(60..=80));
        self.write("was/a/folder.txt", "in it\n");
        self.commit("more files");
        self.write("uncommitted.txt", "by the person\n");
        let tree = self.begin().await;
        let top = &tree.top;
        write(top, "short.txt", "by the agent\n");
        std::fs::remove_file(top.join("goes.txt")).expect("removed");
        std::fs::create_dir(top.join("new")).expect("made");
        std::fs::rename(top.join("old/name.txt"), top.join("new/name.txt")).expect("moved");
        // Git keeps no folder without a file in it.
        std::fs::remove_dir(top.join("old")).expect("removed");
        std::fs::remove_dir_all(top.join("was")).expect("removed");
        write(top, "was", "a file now\n");
        write(top, "new/deep/one.txt", "new\n");
        // Git writes it with other line endings than it has.
        write(top, "new/lines.crlf", "one\r\ntwo\r\n");
        // It is ignored from now on, and not at the start.
        write(top, ".gitignore", ".env\ntarget/\ndist/\n");
        write(top, "dist/bundle.js", "built by the agent\n");
        write(top, "target/debug/app", "built\n");
        // Ignored, and part of the change all the same.
        write(top, ".env", "KEY=agent\n");
        git_in(top, &["add", "--force", ".env"]);
        git_in(top, &["add", "short.txt"]);
        write(top, "inner/file.txt", "in a repository of its own\n");
        git_in(&top.join("inner"), &["init", "--quiet"]);
        large(&top.join("core"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::{symlink, PermissionsExt as _};
            write(top, "new/run.sh", "#!/bin/sh\n");
            let may_run = std::fs::Permissions::from_mode(0o755);
            std::fs::set_permissions(top.join("new/run.sh"), may_run).expect("set");
            symlink("/nowhere/at all", top.join("new/link")).expect("linked");
        }
        tree
    }
}

/// What git says of a worktree, in the words of a command that asks it.
pub(super) fn said_by_git(top: &Path) -> (String, String, String) {
    let asked = |words: &[&str]| git_in(top, words);
    (
        asked(&["rev-parse", "HEAD"]),
        asked(&["ls-files", "--stage"]),
        asked(&["status", "--porcelain"]),
    )
}

/// The files at the start, and what stays beside them.
fn is_at_the_start(top: &Path) {
    let read = |name: &str| std::fs::read_to_string(top.join(name));
    assert_eq!(read("short.txt").expect("there"), "short\n");
    assert_eq!(read("goes.txt").expect("there"), lines(30..=50));
    assert_eq!(read("old/name.txt").expect("there"), lines(60..=80));
    assert_eq!(read("was/a/folder.txt").expect("there"), "in it\n");
    assert_eq!(read("uncommitted.txt").expect("there"), "by the person\n");
    for gone in ["new", ".env"] {
        assert!(!top.join(gone).exists(), "{gone} is the agent's");
    }
    let built = read("target/debug/app").expect("there");
    assert!(built == "built\n" || built == "built again\n");
    assert_eq!(
        read("dist/bundle.js").expect("there"),
        "built by the agent\n"
    );
    assert!(top.join("inner/.git").exists() && top.join("core").exists());
}

#[tokio::test]
async fn a_change_goes_and_comes_back_as_it_was() {
    let shop = Repository::new();
    let tree = shop.with_work().await;
    let steps = shop.steps().await;
    let id = steps.look(&tree.id).await.expect("looked at").id;
    let before = (seen(&tree.top), said_by_git(&tree.top));
    let folder = shop.whole();

    let out = steps.take_out(&tree.id).await.expect("taken out");
    is_at_the_start(&tree.top);
    let went = written(&tree.top.join("short.txt"));
    // To git too, it is the start. What the start doesn't ignore is there.
    let (_, _, status) = said_by_git(&tree.top);
    assert_eq!(status, "?? core\n?? dist/\n?? inner/");
    // A program from before this can't read it, and leaves it alone.
    let about = tree.top.parent().expect("a folder").join("about.json");
    let about = std::fs::read_to_string(about).expect("read");
    let about: serde_json::Value = serde_json::from_str(&about).expect("json");
    assert_eq!(about.get("id"), None);
    // Nobody's tidying takes the agent's files away.
    shop.git(&["reflog", "expire", "--expire=now", "--all"]);
    shop.git(&["gc", "--quiet", "--prune=now"]);

    let gone = steps.bring_back(&tree.id, &out).await.expect("put back");
    assert_eq!(gone, []);
    is_same(&seen(&tree.top), &before.0, "back");
    assert_eq!(said_by_git(&tree.top), before.1);
    assert!(written(&tree.top.join("short.txt")) > went, "built again");
    drop(out);
    let looked = steps.look(&tree.id).await.expect("looked at");
    assert_eq!(looked.id, id);
    assert_eq!(shop.whole(), folder);
    let beside = tree.top.parent().expect("a folder").join("aside");
    assert!(!beside.exists());
}

#[tokio::test]
async fn what_a_command_writes_meanwhile_goes_and_what_git_ignores_stays() {
    let shop = Repository::new();
    let tree = shop.with_work().await;
    let top = &tree.top;
    let steps = shop.steps().await;
    let mut before = seen(top);
    let git = said_by_git(top);

    let out = steps.take_out(&tree.id).await.expect("taken out");
    write(top, "report.xml", "by the command\n");
    write(top, "new/deep/one.txt", "in the way\n");
    write(top, "long.txt", "by the command\n");
    std::fs::remove_file(top.join(".gitattributes")).expect("removed");
    std::fs::remove_file(top.join("goes.txt")).expect("removed");
    std::fs::remove_file(top.join("short.txt")).expect("removed");
    write(top, "short.txt/is/a/folder", "by the command\n");
    write(top, "cloned/file.txt", "by the command\n");
    git_in(&top.join("cloned"), &["init", "--quiet"]);
    large(&top.join("heap.dump"));
    std::fs::remove_file(top.join("core")).expect("removed");
    git_in(top, &["add", "long.txt", "dist"]);
    let who = ["-c", "user.name=x", "-c", "user.email=x@example.invalid"];
    git_in(top, &[&who[..], &["commit", "-qm", "by it"]].concat());
    write(top, "target/debug/app", "built again\n");

    let gone = steps.bring_back(&tree.id, &out).await.expect("put back");
    assert_eq!(gone, [LeftOut::TooLarge("core".into())]);
    before.remove(Path::new("core"));
    let app = before.get_mut(Path::new("target/debug/app"));
    app.expect("there").1 = b"built again\n".to_vec();
    is_same(&seen(top), &before, "back");
    let now = said_by_git(top);
    assert_eq!((now.0, now.1), (git.0, git.1));
    assert_eq!(now.2, git.2.replace("?? core\n", ""));
}

#[tokio::test]
async fn commits_and_a_branch_of_the_agents_are_there_afterwards() {
    for branch in [Some("agents/own"), None] {
        let shop = Repository::new();
        let tree = shop.begin().await;
        if let Some(branch) = branch {
            git_in(&tree.top, &["checkout", "-q", "-b", branch]);
        }
        write(&tree.top, "short.txt", "by the agent\n");
        git_in(&tree.top, &["commit", "-qam", "one of the agent's"]);
        write(&tree.top, "short.txt", "by the agent, later\n");
        let steps = shop.steps().await;
        let log = || git_in(&tree.top, &["log", "--format=%H %D %s"]);
        let before = log();

        let out = steps.take_out(&tree.id).await.expect("taken out");
        assert_eq!(git_in(&tree.top, &["status", "--porcelain"]), "");
        shop.git(&["reflog", "expire", "--expire=now", "--all"]);
        shop.git(&["gc", "--quiet", "--prune=now"]);
        steps.bring_back(&tree.id, &out).await.expect("put back");
        assert_eq!(log(), before);
        let text = std::fs::read_to_string(tree.top.join("short.txt"));
        assert_eq!(text.expect("there"), "by the agent, later\n");
    }
}

#[tokio::test]
async fn a_change_that_would_not_come_back_right_stays() {
    // Git no longer follows a file that is still there, and ignores it.
    let shop = Repository::new();
    shop.write("keys.toml", "key = 1\n");
    shop.commit("keys");
    let tree = shop.begin().await;
    git_in(&tree.top, &["rm", "-q", "--cached", "keys.toml"]);
    write(&tree.top, ".gitignore", "keys.toml\n");
    // A file is now in a repository of its own.
    let other = Repository::new();
    other.write("lib/one.txt", "one\n");
    other.commit("a folder");
    let inner = other.begin().await;
    std::fs::remove_file(inner.top.join("lib/one.txt")).expect("removed");
    write(&inner.top, "lib/two.txt", "two\n");
    git_in(&inner.top, &["rm", "-q", "--cached", "lib/one.txt"]);
    git_in(&inner.top.join("lib"), &["init", "--quiet"]);

    for (shop, tree) in [(&shop, &tree), (&other, &inner)] {
        let steps = shop.steps().await;
        let before = (seen(&tree.top), said_by_git(&tree.top));
        let why = steps.take_out(&tree.id).await.expect_err("it stays");
        assert!(matches!(why, WorktreeError::Failed(_)), "{why:?}");
        is_same(&seen(&tree.top), &before.0, "not taken out");
        assert_eq!(said_by_git(&tree.top), before.1);
        steps.look(&tree.id).await.expect("nothing is marked");
    }
}

impl Running {
    async fn take_out(&self, tree: &Worktree) -> Result<(), WorktreeError> {
        let worktree = tree.id.clone();
        let taken = self.worktrees.ask(TakeChangeOut { worktree }).await;
        taken.expect("an answer").result
    }

    async fn put_back(&self, tree: &Worktree) -> Result<Vec<LeftOut>, WorktreeError> {
        let worktree = tree.id.clone();
        let back = self.worktrees.ask(PutChangeBack { worktree }).await;
        back.expect("an answer").result
    }
}

#[tokio::test]
async fn nobody_else_uses_a_worktree_while_its_change_is_out() {
    let shop = Repository::new();
    // Everything that rests loses its files at once.
    let config = || shop.config().rest(Duration::ZERO);
    let running = Running::over(config()).await;
    let tree = running.make().await.expect("made");
    write(&tree.top, "short.txt", "by the agent\n");
    let change = running.look(&tree).await.expect("looked at").id.clone();
    assert_eq!(
        running.put_back(&tree).await,
        Ok(Vec::new()),
        "nothing to do"
    );
    running.take_out(&tree).await.expect("taken out");

    let is_out = WorktreeError::ChangeIsOut;
    let other = Running::over(config()).await;
    for program in [&running, &other] {
        program.rest(&tree).await;
        let looked = program.look(&tree).await;
        assert_eq!(looked.map(|_| ()), Err(is_out.clone()));
        let merged = program.merge(&tree, &change).await;
        assert_eq!(merged, Err(NotMerged::Failed(is_out.clone())));
        for seen in [Some(&change), None] {
            let thrown = program.throw_away(&tree, seen).await;
            assert_eq!(thrown, Err(is_out.clone()));
        }
        let worktree = tree.id.clone();
        let used = program.worktrees.ask(UseWorktree { worktree }).await;
        let used = used.expect("an answer").result;
        assert_eq!(used.map(|_| ()), Err(is_out.clone()));
        let from = MakeWorktreeFrom {
            made_for: "another task".to_string(),
            from: tree.id.clone(),
            only_reads: false,
        };
        let made = program.worktrees.ask(from).await;
        let made = made.expect("an answer").result;
        assert_eq!(made.map(|_| ()), Err(NotMade::Failed(is_out.clone())));
        assert_eq!(program.take_out(&tree).await, Err(is_out.clone()));
    }
    assert_eq!(other.put_back(&tree).await, Err(is_out));
    let text = || std::fs::read_to_string(tree.top.join("short.txt"));
    assert_eq!(text().expect("there"), "short\n");

    assert_eq!(running.put_back(&tree).await, Ok(Vec::new()));
    assert_eq!(text().expect("there"), "by the agent\n");
    other.merge(&tree, &change).await.expect("merged");
    assert_eq!(shop.read("short.txt"), "by the agent\n");
}

#[tokio::test]
async fn what_cannot_be_put_back_is_left_alone_and_named() {
    let shop = Repository::new();
    let running = Running::over(shop.config()).await;
    let tree = running.make().await.expect("made");
    write(&tree.top, "short.txt", "by the agent\n");
    write(&tree.top, "deep/inner/file.txt", "not in git\n");
    git_in(&tree.top.join("deep/inner"), &["init", "--quiet"]);
    let change = running.look(&tree).await.expect("looked at").id.clone();
    running.take_out(&tree).await.expect("taken out");
    // To take this away would take away what the agent has in it.
    git_in(&tree.top.join("deep"), &["init", "--quiet"]);

    let why = running.put_back(&tree).await.expect_err("not back");
    let WorktreeError::NotPutBack { commit, .. } = &why else {
        panic!("{why:?}");
    };
    let has = shop.git(&["show", &format!("{commit}:short.txt")]);
    assert_eq!(has, "by the agent");
    assert!(why.to_string().contains(commit.as_str()));
    for _ in 0..2 {
        let looked = running.look(&tree).await;
        assert_eq!(looked.map(|_| ()), Err(why.clone()));
    }
    let thrown = running.throw_away(&tree, Some(&change)).await;
    assert_eq!(thrown, Err(why));
    assert!(tree.top.join("deep/inner/file.txt").exists());

    // The next step tries again.
    std::fs::remove_dir_all(tree.top.join("deep/.git")).expect("removed");
    let looked = running.look(&tree).await.expect("looked at");
    assert_eq!(looked.id, change);

    // And the person can be rid of one where it never works.
    running.take_out(&tree).await.expect("taken out");
    std::fs::remove_dir_all(&tree.top).expect("removed");
    running.put_back(&tree).await.expect_err("not back");
    running.throw_away(&tree, None).await.expect("gone");
    assert_eq!(running.list().await, []);
}

// Programs that are killed.

/// Says that the program came to the point where it is killed, and waits for
/// that.
pub(in crate::worktrees) async fn waits_to_be_killed() {
    let part = std::env::var(PART).expect("the part");
    std::fs::write(part.lines().last().expect("a file"), "").expect("written");
    tokio::time::sleep(Duration::from_secs(60)).await;
    panic!("nobody came");
}

/// Not a test by itself: the program that the others kill.
#[tokio::test]
async fn the_program_that_is_killed() {
    let Ok(part) = std::env::var(PART) else {
        return;
    };
    let part: Vec<&str> = part.lines().collect();
    let [top, all, id, point, _] = part[..] else {
        panic!("{part:?}");
    };
    let steps = Steps::over(Path::new(top), Path::new(all), &[]).await;
    let mut steps = steps.expect("the steps can be taken");
    let id = WorktreeId::parse(id).expect("an id");
    steps.cut = match point {
        "noted" => Some(Cut::AsideNoted),
        "going" => Some(Cut::AsideGoing),
        "coming" => Some(Cut::AsideComing),
        "version noted" => Some(Cut::VersionNoted),
        "version coming" => Some(Cut::VersionComing),
        _ => None,
    };
    if point.starts_with("version") {
        let looked = steps.look(&id).await.expect("looked at");
        let fitted = steps.fit_to_branch(&looked).await;
        fitted.expect("fitted");
    }
    let out = steps.take_out(&id).await.expect("taken out");
    let files = steps.place.files(&id);
    write(&files, "report.xml", "by the command\n");
    write(&files, "long.txt", "by the command\n");
    write(&files, "target/debug/app", "built again\n");
    if point == "command" {
        waits_to_be_killed().await;
    }
    steps.bring_back(&id, &out).await.expect("put back");
}

/// A program that came to `point` with the change of `tree`.
pub(super) fn program_at(shop: &Repository, tree: &Worktree, point: &str) -> Child {
    let came = shop.dir.path().join(format!("came-to-{point}"));
    let part = [
        shop.top().display().to_string(),
        shop.all().display().to_string(),
        tree.id.to_string(),
        point.to_string(),
        came.display().to_string(),
    ];
    let mut program = Command::new(std::env::current_exe().expect("this program"));
    program
        .args([
            "--exact",
            "worktrees::tests::aside::the_program_that_is_killed",
        ])
        .env(PART, part.join("\n"))
        .stdout(Stdio::null());
    let mut program = program.spawn().expect("started");
    let since = Instant::now();
    while !came.exists() {
        let ended = program.try_wait().expect("known");
        assert_eq!(ended, None, "it ended before {point}");
        assert!(
            since.elapsed() < Duration::from_secs(30),
            "never at {point}"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    program
}

#[tokio::test]
async fn a_program_killed_at_any_point_loses_nothing_of_the_agents() {
    for point in ["noted", "going", "command", "coming"] {
        let shop = Repository::new();
        let tree = shop.with_work().await;
        let change = shop.steps().await.look(&tree.id).await;
        let change = change.expect("looked at").id;
        let mut before = (seen(&tree.top), said_by_git(&tree.top));
        let mut program = program_at(&shop, &tree, point);

        // While it lives, nobody else touches the files.
        let running = Running::over(shop.config()).await;
        let now = seen(&tree.top);
        assert!(point == "noted" || now != before.0, "{point}");
        let looked = running.look(&tree).await;
        assert_eq!(
            looked.map(|_| ()),
            Err(WorktreeError::ChangeIsOut),
            "{point}"
        );
        is_same(&seen(&tree.top), &now, point);

        // On Unix this is `kill -9`.
        program.kill().expect("killed");
        program.wait().expect("gone");
        shop.git(&["reflog", "expire", "--expire=now", "--all"]);
        shop.git(&["gc", "--quiet", "--prune=now"]);

        let looked = running.look(&tree).await.expect("looked at");
        assert_eq!(looked.id, change, "{point}");
        if matches!(point, "command" | "coming") {
            let app = before.0.get_mut(Path::new("target/debug/app"));
            app.expect("there").1 = b"built again\n".to_vec();
        }
        is_same(&seen(&tree.top), &before.0, point);
        assert_eq!(said_by_git(&tree.top), before.1, "{point}");
        // And it can be done again.
        running.take_out(&tree).await.expect("taken out");
        is_at_the_start(&tree.top);
        running.put_back(&tree).await.expect("put back");
        is_same(&seen(&tree.top), &before.0, point);
    }
}
