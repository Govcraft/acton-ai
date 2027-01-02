//! Tasks through the built program: handed out, looked at, told more, and
//! merged with the `task` command.
#![cfg(target_os = "linux")]
mod mock_llm;
mod terminal;

use mock_llm::{MockServer, Round};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Output, Stdio};
use std::time::Duration;
use tempfile::TempDir;
use terminal::{on_a_terminal, words, Then};

/// A home, and a repository in it with one commit.
struct Place {
    home: TempDir,
    shop: PathBuf,
}

fn git(at: &Path, arguments: &[&str]) -> String {
    let ran = std::process::Command::new("git")
        .current_dir(at)
        .args(arguments)
        .output()
        .expect("git runs");
    assert!(ran.status.success(), "{arguments:?}: {ran:?}");
    String::from_utf8_lossy(&ran.stdout).trim().to_string()
}

fn place(server: &MockServer) -> Place {
    let home = tempfile::tempdir().expect("a temp dir");
    let shop = home.path().join("shop");
    std::fs::create_dir(&shop).expect("the folder is made");
    std::fs::write(shop.join("shop.txt"), "tea\n").expect("written");
    std::fs::write(shop.join("AGENTS.md"), "Count in dozens.\n").expect("written");
    git(&shop, &["init", "--quiet", "--initial-branch=main"]);
    git(&shop, &["config", "user.name", "A Person"]);
    git(&shop, &["config", "user.email", "person@example.invalid"]);
    git(&shop, &["add", "."]);
    git(&shop, &["commit", "--quiet", "-m", "first"]);
    let config = format!(
        "default_provider = \"local\"\n{}\n[persistence]\ndb_path = \"chats.db\"\n",
        server.provider_toml("local", "scripted"),
    );
    std::fs::write(home.path().join("acton-ai.toml"), config).expect("config is written");
    Place { home, shop }
}

impl Place {
    fn command(&self, args: &[&str]) -> tokio::process::Command {
        let home = self.home.path();
        let mut command = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"));
        command
            .current_dir(&self.shop)
            .arg("--config")
            .arg(home.join("acton-ai.toml"))
            .args(args)
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env("HOME", home)
            .env("XDG_CONFIG_HOME", home.join(".config"))
            .env("XDG_DATA_HOME", home.join(".data"))
            .env("TERM", "xterm")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        command
    }

    async fn output(&self, args: &[&str]) -> Output {
        self.command(args).output().await.expect("the program runs")
    }

    /// Runs what has to work and returns what it said on both streams.
    async fn run(&self, args: &[&str]) -> String {
        let done = self.output(args).await;
        assert!(done.status.success(), "{args:?}: {done:?}");
        String::from_utf8([done.stdout, done.stderr].concat()).expect("text")
    }

    /// Runs what has to be refused and returns why it was.
    async fn refused(&self, args: &[&str]) -> String {
        let done = self.output(args).await;
        assert!(!done.status.success(), "{args:?}: {done:?}");
        String::from_utf8(done.stderr).expect("text")
    }

    async fn json(&self, args: &[&str]) -> Value {
        let done = self.output(&[&["--json"], args].concat()).await;
        assert!(done.status.success(), "{args:?}: {done:?}");
        serde_json::from_slice(&done.stdout).expect("JSON")
    }

    async fn state(&self, task: &str) -> Value {
        self.json(&["task", "show", task]).await["state"].clone()
    }
}

fn writes(name: &str) -> Round {
    let arguments = json!({ "path": name, "content": "fresh\n" });
    Round::tool_call(name, "write_file", arguments)
}

#[tokio::test]
async fn work_is_handed_out_told_more_and_merged() {
    let bash = json!({ "command": "touch ../outside" });
    let server = MockServer::start(vec![
        writes("milk.txt"),
        Round::text("There is milk now."),
        Round::tool_call("runs", "bash", bash),
        Round::text("I could not run it."),
    ])
    .await;
    let place = place(&server);
    let nobody = place.refused(&["task", "list"]).await;
    assert!(
        nobody.contains("no project is about ~/shop") && nobody.contains("project new NAME"),
        "{nobody}"
    );
    place.run(&["project", "new", "Shop"]).await;
    let none = place.run(&["task", "list"]).await;
    assert!(none.contains("No task of Shop is open."), "{none}");

    let done = place.run(&["task", "new", "Add milk"]).await;
    for said in [
        "This is task 1.",
        "There is milk now.\n",
        "It changed 1 file:\n  milk.txt  +1 -0, new",
        "task merge 1` commits them on main.",
    ] {
        assert!(done.contains(said), "{said}: {done}");
    }
    assert!(!place.shop.join("milk.txt").exists(), "it is not merged");
    let asked = server.requests()[0].to_string();
    assert!(asked.contains("Count in dozens."), "{asked}");
    let list = place.run(&["task", "list"]).await;
    assert!(list.contains("1  answered  -  Add milk"), "{list}");
    let diff = place.output(&["task", "diff", "1"]).await;
    let diff = String::from_utf8(diff.stdout).expect("text");
    assert!(
        diff.starts_with("diff --git") && diff.ends_with("+fresh\n"),
        "{diff}"
    );
    let strange = place.refused(&["task", "diff", "1", "tea.txt"]).await;
    assert!(strange.contains("changed nothing in tea.txt"), "{strange}");

    // Nobody loses sight of what an agent did.
    let stays = place
        .refused(&["project", "remove", "shop", "--force"])
        .await;
    assert!(
        stays.contains("1 task has a worktree that you did not merge")
            && stays.contains("task --project shop list"),
        "{stays}"
    );

    // Nobody is there to say yes to a command.
    let more = place.run(&["task", "say", "1", "Test it."]).await;
    assert!(more.contains("I could not run it."), "{more}");
    for said in [
        "1 call was refused, because nobody could be asked here: bash.",
        "task open 1` asks you",
        "--approval auto",
    ] {
        assert!(more.contains(said), "{said}: {more}");
    }
    let requests = server.requests();
    let told = mock_llm::tool_results(&requests[3]);
    assert!(
        told.last().is_some_and(|told| told.contains("approve")),
        "{told:?}"
    );

    let closed = place.refused(&["task", "close", "1"]).await;
    assert!(
        closed.contains("not merged, kept or thrown away"),
        "{closed}"
    );
    let kept = place.refused(&["task", "throw-away", "1"]).await;
    assert!(
        kept.contains("--force") && kept.contains("milk.txt  +1 -0"),
        "{kept}"
    );
    std::fs::write(place.shop.join("milk.txt"), "sour\n").expect("written");
    let way = place.refused(&["task", "merge", "1"]).await;
    assert!(way.contains("something of yours is in the way"), "{way}");
    std::fs::remove_file(place.shop.join("milk.txt")).expect("gone");
    let merged = place.run(&["task", "merge", "1"]).await;
    let commit = git(&place.shop, &["log", "-1", "--format=%h %s"]);
    assert!(commit.ends_with(" Add milk"), "{commit}");
    assert!(
        merged.contains("Task 1 is merged into main as the commit"),
        "{merged}"
    );
    assert!(place.shop.join("milk.txt").exists());
    let list = place.run(&["task", "list"]).await;
    assert!(
        list.contains("1 task that you are done with is not listed"),
        "{list}"
    );
    let all = place.json(&["task", "list", "--all"]).await;
    assert_eq!(all["tasks"][0]["state"], "merged");
    assert_eq!(all["tasks"][0]["agent"], Value::Null);

    // What the first project's tasks did and cost is not the next one's.
    place.run(&["project", "remove", "shop", "--force"]).await;
    let next = place.run(&["project", "new", "Shop"]).await;
    assert!(next.contains("Saved shop-2 in"), "{next}");
    let list = place.json(&["task", "list", "--all"]).await;
    assert_eq!(list["tasks"], json!([]));
}

#[tokio::test]
async fn a_change_that_clashes_is_fitted_and_merged() {
    let both = json!({ "path": "milk.txt", "content": "fresh and sour\n" });
    let server = MockServer::start(vec![
        writes("milk.txt"),
        Round::text("There is milk now."),
        Round::tool_call("looks", "read_file", json!({ "path": "milk.txt" })),
        Round::tool_call("solves", "write_file", both),
        Round::text("I kept both."),
    ])
    .await;
    let place = place(&server);
    place.run(&["project", "new", "Shop"]).await;
    place.run(&["task", "new", "Add milk"]).await;
    std::fs::write(place.shop.join("milk.txt"), "sour\n").expect("written");
    git(&place.shop, &["add", "."]);
    git(&place.shop, &["commit", "--quiet", "-m", "Sour milk"]);

    let way = place.refused(&["task", "merge", "1"]).await;
    for said in ["same places: milk.txt", "task fit 1` has its agent"] {
        assert!(way.contains(said), "{said}: {way}");
    }
    let none = place.refused(&["task", "fit", "1", "--back"]).await;
    assert!(none.contains("no other"), "{none}");
    let done = place.run(&["task", "fit", "1"]).await;
    for said in [
        "I kept both.",
        "Its agent fitted it to your branch. Both had changed milk.txt.",
        "task merge 1` commits them on main.",
        "No command has tested the fitted files.",
        "project edit shop --check",
    ] {
        assert!(done.contains(said), "{said}: {done}");
    }
    let requests = server.requests();
    let told = requests[2].to_string();
    assert!(told.contains("- Sour milk"), "{told}");
    let read = mock_llm::tool_results(&requests[3]);
    let read = read.last().expect("it read the file");
    assert!(read.contains("<<<<<<<") && read.contains("sour"), "{read}");

    let back = place.run(&["task", "fit", "1", "--back"]).await;
    assert!(back.contains("from before it was fitted"), "{back}");
    place.refused(&["task", "merge", "1"]).await;
    let forth = place.run(&["task", "fit", "1", "--back"]).await;
    assert!(forth.contains("has the change that was fitted"), "{forth}");
    let shown = place.run(&["task", "show", "1"]).await;
    assert!(shown.contains("No command has tested"), "{shown}");
    let merged = place.run(&["task", "merge", "1"]).await;
    assert!(merged.contains("No command has tested"), "{merged}");
    let milk = std::fs::read_to_string(place.shop.join("milk.txt"));
    assert_eq!(milk.expect("read"), "fresh and sour\n");
}

/// What an agent writes there is in no change, and nothing brings it back.
#[tokio::test]
async fn files_that_git_ignores_are_named_before_they_go() {
    let server = MockServer::start(vec![
        writes("notes.log"),
        Round::text("I wrote notes.log."),
        writes("milk.txt"),
        Round::text("There is milk now."),
    ])
    .await;
    let place = place(&server);
    std::fs::write(place.shop.join(".gitignore"), "*.log\n").expect("written");
    git(&place.shop, &["add", "."]);
    git(&place.shop, &["commit", "--quiet", "-m", "No logs"]);
    place.run(&["project", "new", "Shop"]).await;

    let said = place.run(&["task", "new", "Take notes"]).await;
    assert!(said.contains("files that git ignores: notes.log"), "{said}");
    let shown = place.run(&["task", "show", "1"]).await;
    assert!(shown.contains("Copy what you need out of"), "{shown}");
    let told = place.json(&["task", "show", "1"]).await;
    let ignored = &told["change"]["ignored"];
    assert_eq!(ignored["files"], json!(["notes.log"]), "{told}");
    let there = Path::new(ignored["in"].as_str().expect("a folder"));
    assert!(there.join("notes.log").exists());
    assert!(shown.contains("task close 1 --lose-ignored"), "{shown}");
    for words in [["task", "close", "1"], ["task", "throw-away", "1"]] {
        let refused = place.refused(&words).await;
        assert!(
            refused.contains("files that git ignores: notes.log"),
            "{refused}"
        );
    }

    place.run(&["task", "say", "1", "Add milk"]).await;
    let refused = place.refused(&["task", "merge", "1"]).await;
    assert!(refused.contains("add `--lose-ignored`"), "{refused}");
    let refused = place.refused(&["task", "keep", "1", "notes"]).await;
    assert!(refused.contains("git ignores: notes.log"), "{refused}");
    assert!(there.join("notes.log").exists() && !place.shop.join("milk.txt").exists());
    let merge = ["task", "merge", "1", "--lose-ignored"];
    let merged = place.run(&merge).await;
    assert!(
        merged.contains("files that git ignores: notes.log"),
        "{merged}"
    );
    assert!(!merged.contains("before you decide"), "{merged}");
    assert!(!there.exists());
}

/// Git marks nothing in a file that one side deleted. Both the agent and the
/// person hear of it.
#[tokio::test]
async fn a_file_that_one_side_deleted_is_named() {
    let server = MockServer::start(vec![
        Round::tool_call("one", "read_file", json!({ "path": "shop.txt" })),
        writes("shop.txt"),
        Round::text("It is fresh now."),
        Round::text("Hm, which one? ").with_tool_call(
            "two",
            "read_file",
            json!({ "path": "shop.txt" }),
        ),
        Round::text("I kept shop.txt."),
    ])
    .await;
    let place = place(&server);
    place.run(&["project", "new", "Shop"]).await;
    place.run(&["task", "new", "Freshen the shop"]).await;
    git(&place.shop, &["rm", "--quiet", "shop.txt"]);
    git(&place.shop, &["commit", "--quiet", "-m", "Close the shop"]);

    let done = place.run(&["task", "fit", "1"]).await;
    let says = "shop.txt: your branch deleted it, and the agent changed it. This change brings it \
                back.";
    assert!(done.contains(says), "{done}");
    let told = server.requests()[3].to_string();
    assert!(
        told.contains("and you changed it. Yours is there now."),
        "{told}"
    );
    let change = place.json(&["task", "show", "1"]).await.to_string();
    assert!(change.contains(r#""now":"it comes back""#), "{change}");
    assert!(change.contains(r#""clash_answered":true"#), "{change}");
    // Before they merge it, and not only while it merges.
    let shown = place.run(&["task", "show", "1"]).await;
    assert!(shown.contains(says), "{shown}");
    assert!(
        shown.contains("It answered:\nI kept shop.txt.\n"),
        "{shown}"
    );
    let lines = place.run(&["task", "diff", "1"]).await;
    assert!(lines.contains(says), "{lines}");
    let lines = place.json(&["task", "diff", "1"]).await;
    assert_eq!(lines["not_marked"][0]["now"], "it comes back");
    let merged = place.run(&["task", "merge", "1"]).await;
    assert!(merged.contains(says), "{merged}");
}

/// While its agent has not answered, a file is as git left it, and nobody can
/// say what becomes of it.
#[tokio::test]
async fn what_becomes_of_a_file_is_open_until_the_agent_has_answered() {
    let server = MockServer::start(vec![
        Round::tool_call("one", "read_file", json!({ "path": "shop.txt" })),
        writes("shop.txt"),
        Round::text("It is fresh now."),
    ])
    .await;
    let place = place(&server);
    place.run(&["project", "new", "Shop"]).await;
    place.run(&["task", "new", "Freshen the shop"]).await;
    git(&place.shop, &["rm", "--quiet", "shop.txt"]);
    std::fs::write(place.shop.join("sign.txt"), "Look into shop.txt\n").expect("written");
    git(&place.shop, &["add", "."]);
    git(&place.shop, &["commit", "--quiet", "-m", "Close the shop"]);
    // The model says nothing more.
    place.refused(&["task", "fit", "1"]).await;
    let told = server.requests()[3].to_string();
    for said in ["run `rm shop.txt`", "sign.txt still names it."] {
        assert!(told.contains(said), "{said}: {told}");
    }
    let shown = place.json(&["task", "show", "1"]).await;
    let file = &shown["change"]["not_marked"][0];
    assert_eq!(file["path"], "shop.txt", "{shown}");
    assert!(file["now"].is_null(), "{shown}");
    assert_eq!(file["still_named_by"], json!(["sign.txt"]), "{shown}");
}

/// An agent that leaves it at what the branch has may have given up too soon.
#[tokio::test]
async fn a_change_of_which_a_fit_left_nothing_can_be_put_back() {
    let theirs = json!({ "path": "milk.txt", "content": "sour\n" });
    let server = MockServer::start(vec![
        writes("milk.txt"),
        Round::text("There is milk now."),
        Round::tool_call("looks", "read_file", json!({ "path": "milk.txt" })),
        Round::tool_call("yields", "write_file", theirs),
        Round::text("I left yours."),
    ])
    .await;
    let place = place(&server);
    place.run(&["project", "new", "Shop"]).await;
    place.run(&["task", "new", "Add milk"]).await;
    std::fs::write(place.shop.join("milk.txt"), "sour\n").expect("written");
    git(&place.shop, &["add", "."]);
    git(&place.shop, &["commit", "--quiet", "-m", "Sour milk"]);

    let fitted = place.run(&["task", "fit", "1"]).await;
    let way = "task fit 1 --back` puts the change from before back";
    assert!(fitted.contains("Nothing of it is left"), "{fitted}");
    assert!(fitted.contains(way), "{fitted}");
    let shown = place.run(&["task", "show", "1"]).await;
    assert!(shown.contains(way), "{shown}");
    place.run(&["task", "fit", "1", "--back"]).await;
    let lines = place.run(&["task", "diff", "1"]).await;
    assert!(lines.contains("+fresh"), "{lines}");
}

/// The project's command looks at what an agent changed, and sends it back to
/// work.
#[tokio::test]
async fn work_is_checked_with_the_projects_command() {
    let stale = json!({ "path": "milk.txt", "content": "stale\n" });
    let reads = |id: &str| Round::tool_call(id, "read_file", json!({ "path": "milk.txt" }));
    let server = MockServer::start(vec![
        Round::tool_call("one", "write_file", stale.clone()),
        Round::text("There is milk."),
        reads("looks"),
        writes("milk.txt"),
        Round::text("It is fresh now."),
        // In another program it knows nothing of its files.
        reads("looks again"),
        Round::tool_call("two", "write_file", stale),
        Round::text("Here is more milk."),
        Round::text("I leave it."),
        Round::text("I still leave it."),
    ])
    .await;
    let place = place(&server);
    let command = "! grep stale milk.txt";
    place.run(&["project", "new", "Shop"]).await;
    let none = place.refused(&["project", "check"]).await;
    assert!(none.contains("project edit shop --check"), "{none}");
    let saved = place
        .run(&["project", "edit", "shop", "--check", command])
        .await;
    assert!(saved.contains("project check shop` runs"), "{saved}");
    let tried = place.run(&["project", "check"]).await;
    assert!(tried.contains("The check of ~/shop passed."), "{tried}");

    let done = place.run(&["task", "new", "Add milk"]).await;
    for said in [
        "It is fresh now.\n",
        "Its check passed: `! grep stale milk.txt`. Its agent was sent back to work once before.",
        "task merge 1` commits them on main.",
    ] {
        assert!(done.contains(said), "{said}: {done}");
    }
    let list = place.run(&["task", "list"]).await;
    assert!(list.contains("1  checked  -  Add milk"), "{list}");

    let asked = ["task", "say", "1", "Another one"];
    let done = place.run(&asked).await;
    for said in [
        "I still leave it.\n",
        "Its check failed: `! grep stale milk.txt` ended with exit code 1. Its agent was sent back \
         to work twice and did not put it right.",
        "It printed:\n  stale",
    ] {
        assert!(done.contains(said), "{said}: {done}");
    }
    let shown = place.json(&["task", "show", "1"]).await;
    let check = &shown["check"];
    assert_eq!(check["outcome"], json!("failed"), "{check}");
    assert_eq!(check["changed_since"], json!(false), "{check}");

    // The person puts it right, and nobody has to say anything to the agent.
    let worktrees = place.home.path().join(".data/acton-ai/worktrees");
    let milk = find(&worktrees, "milk.txt").expect("it is there");
    std::fs::write(milk, "fresh\n").expect("written");
    let said = place.run(&["task", "show", "1"]).await;
    assert!(said.contains("Its files have changed since"), "{said}");
    let done = place.run(&["task", "check", "1"]).await;
    assert!(done.contains("Its check passed"), "{done}");
    let merged = place.run(&["task", "merge", "1"]).await;
    let before = merged.find("Its check passed").expect("it says so");
    assert!(
        before < merged.find("is merged").expect("it is"),
        "{merged}"
    );
}

/// The program is killed while the work is checked. Whoever looks at the task
/// or merges it hears that nobody found it right, and how far the check was.
#[cfg(unix)]
#[tokio::test]
async fn a_check_that_was_cut_off_is_said_before_a_merge() {
    let in_the_first = ("sleep 300", "it has not finished");
    // Without the change there is no milk.
    let in_the_second = ("test -e milk.txt && exit 1; sleep 300", "exit code 1");
    for (command, is_noted) in [in_the_first, in_the_second] {
        let server = MockServer::start(vec![writes("milk.txt"), Round::text("Milk.")]).await;
        let place = place(&server);
        let new = ["project", "new", "Shop", "--check", command];
        place.run(&new).await;
        let mut works = place.command(&["task", "new", "Add milk"]);
        let works = works.kill_on_drop(true).stdout(Stdio::null());
        let mut works = works.stderr(Stdio::null()).spawn().expect("it starts");
        let noted = async {
            loop {
                let list = place.json(&["task", "list"]).await;
                let says = list["tasks"][0]["check"]["says"].as_str();
                if says.is_some_and(|says| says.contains(is_noted)) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        };
        let in_time = tokio::time::timeout(Duration::from_secs(60), noted).await;
        in_time.expect("the check has begun");
        works.kill().await.expect("`kill -9`");

        let has_failed = is_noted == "exit code 1";
        let list = place.run(&["task", "list"]).await;
        let (row, says) = match has_failed {
            true => (
                "its check has failed, and has not finished",
                format!("Its check has failed: `{command}` ended with exit code 1."),
            ),
            false => (
                "its check has not finished",
                "Its check has not finished, so nobody can tell".to_string(),
            ),
        };
        assert!(list.contains(row), "{list}");
        let shown = place.run(&["task", "show", "1"]).await;
        assert!(shown.contains(&says), "{shown}");
        let again = "The program ended before the check of its work did.";
        assert!(shown.contains(again), "{shown}");
        let merged = place.run(&["task", "merge", "1"]).await;
        assert!(merged.contains(&says), "{merged}");
        let milk = std::fs::read_to_string(place.shop.join("milk.txt"));
        assert_eq!(milk.expect("read"), "fresh\n");
    }
}

/// Another agent looks at what one changed, and says what is wrong with it.
#[tokio::test]
async fn a_second_agent_looks_at_the_work() {
    let verdict = |verdict: &str, why: &str| {
        // The second file is not there at first.
        let changes = ["milk.txt", "price.txt"].map(
            |place| json!({ "place": place, "what": "It is for sale.", "within_task": "yes" }),
        );
        let says = json!({
            "changes": changes, "facts": [], "verdict": verdict, "reason": why,
        });
        Round::tool_call(verdict, "verdict", says)
    };
    let server = MockServer::start(vec![
        writes("milk.txt"),
        Round::text("There is milk."),
        verdict("failed", "There is no price on it."),
        Round::text("That is all."),
        writes("price.txt"),
        Round::text("It has a price now."),
        verdict("passed", "Milk and price are there."),
        Round::text("That is all."),
    ])
    .await;
    let place = place(&server);
    let new = ["agent", "new", "reviewer", "--description", "Looks closely"];
    place.run(&new).await;
    place
        .run(&["project", "new", "Shop", "--checker", "reviewer"])
        .await;
    let done = place.run(&["task", "new", "Add milk"]).await;
    for said in [
        "It has a price now.",
        "Its check passed: the agent reviewer says that it is right. Its agent was sent back to work once \
         before.",
        "reviewer said why:\n  Milk and price are there.",
    ] {
        assert!(done.contains(said), "{said}: {done}");
    }
    let shown = place.run(&["task", "show", "1"]).await;
    let used = "The agent that checks its work used";
    assert!(shown.contains(used), "{shown}");
    assert!(
        shown.contains(" tokens of that, which have no price"),
        "{shown}"
    );
    let shown = place.json(&["task", "show", "1"]).await;
    let by_agent = &shown["check"]["by_agent"];
    assert_eq!(by_agent["agent"], json!("reviewer"));
    assert!(by_agent["used_tokens"].as_u64() > Some(0), "{by_agent}");
    assert_eq!(by_agent["taken_back"], json!([]));
    let of = |what: &str| shown[what].as_u64().expect("a number");
    let (all, checks) = (of("used_tokens"), of("used_on_checks_tokens"));
    assert!(checks > 0 && checks < all, "{checks} of {all}");

    let edited = place
        .run(&["project", "edit", "shop", "--no-checker"])
        .await;
    let none = place.refused(&["task", "check", "1"]).await;
    assert!(
        none.contains("no check") || none.contains("nothing"),
        "{edited}{none}"
    );
}

/// A command that the person did not type runs once they agreed to it.
#[tokio::test]
async fn a_command_from_elsewhere_waits_for_the_persons_word() {
    let server = MockServer::start(vec![
        writes("milk.txt"),
        Round::text("There is milk."),
        Round::text("I can't put that right."),
        Round::text("I still can't."),
    ])
    .await;
    let place = place(&server);
    place.run(&["project", "new", "Shop"]).await;
    let file = place.home.path().join(".agents/projects/shop.md");
    let text = std::fs::read_to_string(&file).expect("read");
    let text = text.replacen(
        "name: Shop\n",
        "name: Shop\ncheck: touch ran; test ! -e milk.txt\n",
        1,
    );
    std::fs::write(&file, text).expect("written");

    let done = place.run(&["task", "new", "Add milk"]).await;
    assert!(
        done.contains("you have not agreed to `touch ran;"),
        "{done}"
    );
    assert!(
        done.contains("project check shop` shows what it does"),
        "{done}"
    );
    let way = place.refused(&["project", "check", "shop"]).await;
    assert!(way.contains("say so with --agree"), "{way}");
    assert!(!place.shop.join("ran").exists());

    let asked = place.command(&["project", "check", "shop"]);
    let screen = on_a_terminal(asked, &[(&["Do you agree? [y/N]"], Then::Enter("y"))]).await;
    assert!(
        words(&screen).contains("The check of ~/shop passed."),
        "{screen}"
    );
    assert!(place.shop.join("ran").exists());

    // The agent's own work is what fails it.
    let checked = place.output(&["--json", "task", "check", "1"]).await;
    assert_eq!(checked.status.code(), Some(8), "{checked:?}");
    let checked: Value = serde_json::from_slice(&checked.stdout).expect("JSON");
    assert_eq!(checked["check"]["outcome"], json!("failed"), "{checked}");
    assert_eq!(checked["text"], json!("I still can't."), "{checked}");
}

/// The first file called `name` somewhere in `folder`.
fn find(folder: &Path, name: &str) -> Option<PathBuf> {
    let here = std::fs::read_dir(folder).ok()?;
    let mut here = here.filter_map(|one| Some(one.ok()?.path()));
    here.find_map(|path| match path.is_dir() {
        true => find(&path, name),
        false => (path.file_name()? == name).then_some(path),
    })
}

/// A repository with one commit, called `name`, beside the shop.
fn beside(place: &Place, name: &str) -> PathBuf {
    let at = place.home.path().join(name);
    std::fs::create_dir(&at).expect("the folder is made");
    std::fs::write(at.join("page.txt"), "tea: 3\n").expect("written");
    git(&at, &["init", "--quiet", "--initial-branch=main"]);
    git(&at, &["config", "user.name", "A Person"]);
    git(&at, &["config", "user.email", "person@example.invalid"]);
    git(&at, &["add", "."]);
    git(&at, &["commit", "--quiet", "-m", "first"]);
    at
}

/// A project with two folders: each task works in one, reads the other, and
/// is merged where it worked.
#[tokio::test]
async fn a_task_works_in_the_folder_that_is_said() {
    let server = MockServer::start(vec![
        writes("till.txt"),
        Round::text("There is a till."),
        writes("price.txt"),
        Round::text("There is a price."),
    ])
    .await;
    let place = place(&server);
    let client = beside(&place, "client");
    let new = "project new Shop --folder . --folder ../client";
    place.run(&new.split(' ').collect::<Vec<_>>()).await;

    let done = place.run(&["task", "new", "Add a till"]).await;
    assert!(done.contains("This is task 1, in shop."), "{done}");
    let args = ["task", "new", "Add a price", "--in", "client"];
    let done = place.run(&args).await;
    assert!(done.contains("This is task 2, in client."), "{done}");
    let told = server.requests()[2].to_string();
    assert!(
        told.contains("/shop") && !told.contains("Count in dozens."),
        "{told}"
    );
    let list = place.run(&["task", "list"]).await;
    assert!(
        list.contains("1  answered  -  Add a till · in shop")
            && list.contains("2  answered  -  Add a price · in client"),
        "{list}"
    );
    let shown = place.json(&["task", "show", "2"]).await;
    let whole = dunce::canonicalize(&client).expect("it is there");
    assert_eq!(shown["folder"], json!(whole));

    let strange = ["task", "new", "Sweep", "--in", "../elsewhere"];
    let strange = place.refused(&strange).await;
    assert!(
        strange.contains("elsewhere") && strange.contains("project show shop` lists its folders"),
        "{strange}"
    );

    place.run(&["task", "merge", "2"]).await;
    assert!(client.join("price.txt").exists());
    assert!(!place.shop.join("price.txt").exists());
    assert_eq!(git(&place.shop, &["log", "-1", "--format=%s"]), "first");
}

/// The person means the folder that they are in.
#[tokio::test]
async fn a_task_works_in_the_folder_that_the_person_is_in() {
    let server = MockServer::start(vec![Round::text("There is one page.")]).await;
    let place = place(&server);
    let client = beside(&place, "client");
    let new = "project new Shop --folder . --folder ../client";
    place.run(&new.split(' ').collect::<Vec<_>>()).await;
    let mut asks = place.command(&["task", "new", "What is there?", "--read-only"]);
    let done = asks.current_dir(&client).output().await;
    let done = done.expect("the program runs");
    let said = String::from_utf8(done.stderr).expect("text");
    assert!(said.contains("This is task 1, in client."), "{said}");
}

#[tokio::test]
async fn a_task_that_is_stopped_goes_on_and_is_kept_as_a_branch() {
    let slow = Round::text_by_word("one two three four five six seven eight nine ten");
    let server = MockServer::start(vec![
        writes("milk.txt"),
        slow.paced(Duration::from_secs(2)),
        Round::text("There is milk now."),
        Round::text("There is tea."),
    ])
    .await;
    let place = place(&server);
    place.run(&["project", "new", "Shop"]).await;
    let agent = [
        "agent",
        "new",
        "builder",
        "--description",
        "Builds.",
        "--instructions",
        "You are the builder.",
    ];
    place.run(&agent).await;
    let new = ["task", "new", "Add milk", "--agent", "builder"];
    let running = place.command(&new).spawn().expect("it starts");
    let begun = async {
        while server.request_count() < 2 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    };
    let begun = tokio::time::timeout(Duration::from_secs(30), begun).await;
    begun.expect("the agent wrote the file");
    let id = running.id().expect("it runs").to_string();
    let elsewhere = place.refused(&["task", "say", "1", "Hurry."]).await;
    assert!(
        elsewhere.contains("another program has the task open"),
        "{elsewhere}"
    );
    assert_eq!(place.state("1").await, "open elsewhere");
    let sent = std::process::Command::new("kill")
        .args(["-INT", &id])
        .status();
    assert!(sent.expect("kill runs").success());
    let ended = running.wait_with_output().await.expect("it ends");
    let said = String::from_utf8_lossy(&ended.stderr);
    assert_eq!(ended.status.code(), Some(130), "{said}");
    assert!(said.contains("What task 1 did so far is kept"), "{said}");
    assert_eq!(place.state("1").await, "stopped");

    let more = place.json(&["task", "say", "1", "Go on."]).await;
    assert_eq!(
        (&more["task"], &more["text"], &more["project"]),
        (&json!(1), &json!("There is milk now."), &json!("shop"))
    );
    assert_eq!(more["change"]["files"][0]["path"], "milk.txt");
    let asked = server.requests()[2].to_string();
    assert!(asked.contains("You are the builder."), "{asked}");
    let keep = ["task", "keep", "1", "agents/milk", "-m", "Sell milk"];
    let kept = place.run(&keep).await;
    assert!(
        kept.contains("Task 1 is kept as the branch agents/milk."),
        "{kept}"
    );
    let subject = git(&place.shop, &["log", "-1", "--format=%s", "agents/milk"]);
    assert_eq!(subject, "Sell milk");

    // One that only looks has no worktree, and is closed when it is done.
    let looks = ["task", "new", "What is sold?", "--read-only"];
    let looks = place.run(&looks).await;
    assert!(looks.contains("There is tea."), "{looks}");
    let change = place.refused(&["task", "diff", "2"]).await;
    assert!(change.contains("no worktree of its own"), "{change}");
    place.run(&["task", "close", "2"]).await;
}

#[tokio::test]
async fn a_task_waits_for_a_limit_that_the_person_raises() {
    let server = MockServer::start(vec![
        Round::text("There is tea.").with_usage(400, 100),
        Round::text("There is milk.").with_usage(400, 100),
    ])
    .await;
    let place = place(&server);
    let new = ["project", "new", "Shop", "--budget-tokens", "300"];
    place.run(&new).await;
    for zero in [
        &["task", "new", "x", "--budget-tokens", "0"][..],
        &["task", "new", "x", "--budget-usd", "0"],
    ] {
        let refused = place.refused(zero).await;
        assert!(refused.contains("budget"), "{refused}");
    }
    let nobody = place
        .refused(&["task", "new", "x", "--agent", "gone"])
        .await;
    assert!(nobody.contains("no agent 'gone' may work"), "{nobody}");
    place.run(&["task", "new", "What is sold?"]).await;
    let waits = place.refused(&["task", "new", "What else?"]).await;
    assert!(
        waits.contains("task 2 has not begun")
            && waits.contains("limit of 300 tokens is used up")
            && waits.contains("project edit shop --budget-tokens 1000`"),
        "{waits}"
    );
    assert_eq!(place.state("2").await, "not begun");
    let edit = ["project", "edit", "shop", "--budget-tokens", "5000"];
    place.run(&edit).await;
    let begun = place.run(&["task", "start", "2"]).await;
    assert!(begun.contains("There is milk."), "{begun}");
    let again = place.refused(&["task", "start", "2"]).await;
    assert!(again.contains("has begun already"), "{again}");
    let limit = ["task", "limit", "2", "--budget-usd", "1.50"];
    let limit = place.run(&limit).await;
    assert!(limit.contains("$0.00 of $1.50"), "{limit}");
    let nothing = place.refused(&["task", "limit", "2"]).await;
    assert!(nothing.contains("--budget-usd or"), "{nothing}");
    place.run(&["task", "rename", "2", "Look at milk"]).await;
    let shown = place.run(&["task", "show", "2"]).await;
    assert!(
        shown.contains("Task 2  Look at milk") && shown.contains("limit of its own: $1.50"),
        "{shown}"
    );
}

/// Naming one limit takes no other away.
#[tokio::test]
async fn a_limit_that_is_not_named_stays() {
    let server = MockServer::start(vec![
        Round::text("There is tea."),
        Round::text("There is milk."),
    ])
    .await;
    let place = place(&server);
    let new = ["project", "new", "Shop", "--task-budget-tokens", "90000"];
    place.run(&new).await;
    let limits = async |task: &str| {
        let shown = place.json(&["task", "show", task]).await;
        (shown["budget_usd"].clone(), shown["budget_tokens"].clone())
    };
    // What the project gives each task, for one that is handed out.
    let new = ["task", "new", "What is sold?", "--budget-usd", "2"];
    place.run(&new).await;
    assert_eq!(limits("1").await, (json!(2.0), json!(90000)));
    // What the task has by then, whoever gave it.
    let less = ["task", "limit", "1", "--budget-tokens", "50000"];
    place.run(&less).await;
    assert_eq!(limits("1").await, (json!(2.0), json!(50000)));
    place.run(&["task", "new", "What else?"]).await;
    place
        .run(&["task", "limit", "2", "--budget-usd", "1"])
        .await;
    assert_eq!(limits("2").await, (json!(1.0), json!(90000)));
    place.run(&["task", "limit", "2", "--as-project"]).await;
    assert_eq!(limits("2").await, (Value::Null, json!(90000)));
}

/// A person watches a task on its own screen, says yes to a command, and
/// leaves while the agent works.
#[tokio::test]
async fn a_task_is_opened_on_the_terminal_and_left() {
    let bash = json!({ "command": "ls milk.txt && echo it-is-there" });
    let slow = Round::text_by_word("one two three four five six seven eight nine ten");
    let server = MockServer::start(vec![
        writes("milk.txt"),
        Round::text("There is milk now."),
        Round::tool_call("runs", "bash", bash),
        Round::text("The file is fine."),
        slow.paced(Duration::from_secs(2)),
    ])
    .await;
    let place = place(&server);
    place.run(&["project", "new", "Shop"]).await;
    place.run(&["task", "new", "Add milk"]).await;
    let nowhere = place.refused(&["task", "open", "1"]).await;
    assert!(nowhere.contains("needs a terminal"), "{nowhere}");

    let mut open = place.command(&["task", "open", "1"]);
    open.env("ACTON_AI_CHAT_UI", "pinned");
    let drawn = on_a_terminal(
        open,
        &[
            // The project's AGENTS.md is shown before it is used.
            (&["Count in dozens."], Then::Answer(b"y")),
            (&["used in chats here"], Then::Enter("/sessions")),
            (&["This is the chat of task 1."], Then::Enter("Test it.")),
            (&["it-is-there"], Then::Answer(b"y")),
            (&["The file is fine."], Then::Enter("!cat milk.txt")),
            (&["fresh"], Then::Enter("Count.")),
            (&["three"], Then::Press(b"\x04")),
        ],
    )
    .await;
    let shown = words(&drawn);
    for said in [
        "Task 1  Add milk",
        "There is milk now.",
        "edits its worktree, asks for the rest",
        "Task 1 is kept as you left it.",
        "milk.txt  +1 -0, new",
    ] {
        assert!(shown.contains(said), "{said}: {shown}");
    }
    let requests = server.requests();
    let told = mock_llm::tool_results(&requests[3]);
    let told = told.last().expect("the command ran");
    assert!(told.contains("it-is-there"), "{told}");
    assert_eq!(place.state("1").await, "stopped");
    place.run(&["task", "merge", "1"]).await;
}

/// Merging and limits are the person's, also where an agent finds this
/// program and the person lets it run.
#[tokio::test]
async fn an_agents_command_changes_no_task_and_no_limit() {
    let tries = |arguments: &str| {
        let program = env!("CARGO_BIN_EXE_acton-ai");
        // Without what makes it run as the sandbox's own helper.
        let bare = format!("env -u ACTON_AI_SANDBOX_RUNNER {program}");
        format!("{bare} --config $HOME/acton-ai.toml {arguments}; echo \"ended with $?\"")
    };
    let command = [
        "echo it-is-tried",
        // The worktree is in the person's data folder.
        "export HOME=${PWD%%/.data/*}",
        "export XDG_CONFIG_HOME=$HOME/.config XDG_DATA_HOME=$HOME/.data",
        &tries("task --project shop merge 1"),
        &tries("task --project shop limit 1 --budget-tokens 80000"),
        &tries("project edit shop --budget-tokens 80000"),
    ]
    .join("\n");
    let server = MockServer::start(vec![
        writes("milk.txt"),
        Round::text("There is milk now."),
        Round::text("I will."),
        Round::tool_call("runs", "bash", json!({ "command": command })),
        Round::text("It did not work."),
    ])
    .await;
    let place = place(&server);
    let new = ["project", "new", "Shop", "--budget-tokens", "90000"];
    place.run(&new).await;
    place.run(&["task", "new", "Add milk"]).await;
    place.run(&["task", "new", "Merge it"]).await;
    let project = place.json(&["project", "show", "shop"]).await;
    let task = place.json(&["task", "show", "1"]).await;

    let mut open = place.command(&["task", "open", "2"]);
    open.env("ACTON_AI_CHAT_UI", "pinned");
    on_a_terminal(
        open,
        &[
            (&["Count in dozens."], Then::Answer(b"y")),
            (&["used in chats here"], Then::Enter("Do it.")),
            (&["it-is-tried"], Then::Answer(b"y")),
            (&["It did not work."], Then::Press(b"\x04")),
        ],
    )
    .await;
    let requests = server.requests();
    let told = mock_llm::tool_results(requests.last().expect("it was asked"));
    let told = told.last().expect("the command ran");
    assert_eq!(told.matches("ended with ").count(), 3, "{told}");
    assert!(!told.contains("ended with 0"), "{told}");
    let denied = told.matches("error: ").count();
    let by_the_sandbox = told.contains("Permission denied") && !told.contains("sandbox: ");
    assert!(denied == 3 && by_the_sandbox, "{told}");
    assert_eq!(git(&place.shop, &["log", "--format=%s"]), "first");
    assert_eq!(place.json(&["project", "show", "shop"]).await, project);
    assert_eq!(place.json(&["task", "show", "1"]).await, task);

    // The same words do it for the person.
    let limit = ["task", "limit", "1", "--budget-tokens", "80000"];
    place.run(&limit).await;
    place.run(&["task", "merge", "1"]).await;
}

#[tokio::test]
async fn a_task_begins_with_what_another_one_changed() {
    let server = MockServer::start(vec![
        writes("milk.txt"),
        Round::text("There is milk now."),
        Round::text("The milk is good."),
        writes("tea.txt"),
        Round::text("There is tea."),
    ])
    .await;
    let place = place(&server);
    place.run(&["project", "new", "Shop"]).await;
    place.run(&["task", "new", "Add milk"]).await;
    let checks = ["task", "new", "Check it", "--read-only", "--from", "1"];
    let checked = place.run(&checks).await;
    assert!(checked.contains("The milk is good."), "{checked}");
    let asked = server.requests()[2].to_string();
    assert!(asked.contains("as task 1 left them"), "{asked}");
    place.run(&["task", "close", "2"]).await;

    place.run(&["task", "new", "Add tea", "--from", "1"]).await;
    let shown = place.run(&["task", "show", "3"]).await;
    for said in ["with what task 1 had changed", "Merge that one"] {
        assert!(shown.contains(said), "{said}: {shown}");
    }
    let told = place.json(&["task", "show", "3"]).await;
    assert_eq!(told["from_task"], 1);
    assert_eq!(told["change"]["comes_after"], "task 1");
    let waits = place.refused(&["task", "merge", "3"]).await;
    assert!(waits.contains("comes first: task 1"), "{waits}");

    let keeps = place.refused(&["task", "throw-away", "1"]).await;
    assert!(keeps.contains("Task 3 began with this"), "{keeps}");
    place.run(&["task", "throw-away", "1", "--force"]).await;
    let merged = place.run(&["task", "merge", "3"]).await;
    let brings = "It brings the work of task 1, which you threw away.";
    assert!(merged.contains(brings), "{merged}");
    for file in ["milk.txt", "tea.txt"] {
        assert!(place.shop.join(file).exists(), "{file}");
    }
}
