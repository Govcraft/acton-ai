//! The chat with a project's coordinator, through the built program.
#![cfg(target_os = "linux")]
mod mock_llm;
mod terminal;

use mock_llm::{MockServer, Round};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Output, Stdio};
use tempfile::TempDir;
use terminal::{at_a_prompt, on_a_terminal, words, Then};

/// A home with an agent that coordinates, a repository with one commit, and
/// the project about it.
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

/// The coordinator's model is `leads`, and the agents' is `works`.
async fn place(leads: &MockServer, works: &MockServer) -> Place {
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
        "default_provider = \"works\"\n{}\n{}\n[persistence]\ndb_path = \"chats.db\"\n",
        works.provider_toml("works", "scripted"),
        leads.provider_toml("leads", "scripted"),
    );
    std::fs::write(home.path().join("acton-ai.toml"), config).expect("config is written");
    let agents = home.path().join(".agents/agents");
    std::fs::create_dir_all(&agents).expect("the folder is made");
    let boss = "---\nname: boss\ndescription: Hands it out.\nprovider: leads\n---\nHand it out.\n";
    std::fs::write(agents.join("boss.md"), boss).expect("written");
    let place = Place { home, shop };
    place
        .run(&["project", "new", "Shop", "--coordinator", "boss"])
        .await;
    place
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

    /// Runs what has to work and returns what it wrote to each stream.
    async fn run(&self, args: &[&str]) -> (String, String) {
        let done = self.output(args).await;
        assert!(done.status.success(), "{args:?}: {done:?}");
        let text = |stream| String::from_utf8(stream).expect("text");
        (text(done.stdout), text(done.stderr))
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
}

fn starts(words: &str) -> Round {
    let arguments = json!({ "words": words, "changes_files": true, "from_task": 0 });
    Round::tool_call("starts", "start_task", arguments)
}

fn writes(name: &str) -> Round {
    let arguments = json!({ "path": name, "content": "fresh\n" });
    Round::tool_call(name, "write_file", arguments)
}

/// A person says what they want, answers what is asked in the project,
/// merges what came of it, and never leaves the chat.
#[tokio::test]
async fn work_is_told_to_the_coordinator_and_merged_in_its_chat() {
    let bash = json!({ "command": "ls milk.txt && echo it-is-there" });
    let leads = MockServer::start(vec![
        starts("Add milk"),
        Round::text("The milk is handed out."),
        Round::text("The milk can be merged."),
        Round::text("It is merged, as I see."),
    ])
    .await;
    let works = MockServer::start(vec![
        writes("milk.txt"),
        Round::tool_call("runs", "bash", bash),
        Round::text("There is milk now."),
    ])
    .await;
    let place = place(&leads, &works).await;
    let edit = ["project", "edit", "shop", "--coordinator-asks", "true"];
    place.run(&edit).await;

    let mut chat = place.command(&["project", "chat"]);
    chat.env("ACTON_AI_CHAT_UI", "pinned");
    let drawn = on_a_terminal(
        chat,
        &[
            (&["Count in dozens."], Then::Answer(b"y")),
            (&["used in chats here"], Then::Enter("We need milk.")),
            (
                &["The coordinator wants to start a task"],
                Then::Answer(b"y"),
            ),
            (&["it-is-there", "needs your OK"], Then::Answer(b"y")),
            (&["The milk can be merged."], Then::Enter("/task merge 1")),
            (&["Task 1 is merged into main"], Then::Enter("/stop")),
            (&["Everything has stopped"], Then::Enter("Good.")),
            (&["It is merged, as I see."], Then::Press(b"\x04")),
        ],
    )
    .await;
    let shown = words(&drawn);
    for said in [
        "You are asked about each task before it starts.",
        "asks each time, as the project says",
        "The coordinator is told of tasks: 1 answered.",
        "The coordinator is told of tasks: 1 merged.",
        "project chat shop` goes on.",
    ] {
        assert!(shown.contains(said), "{said}: {shown}");
    }
    assert!(place.shop.join("milk.txt").exists());
    assert_eq!(git(&place.shop, &["log", "-1", "--format=%s"]), "Add milk");
    // What was agreed to in the coordinator's chat holds for its agents.
    let asked = works.requests()[0].to_string();
    assert!(asked.contains("Count in dozens."), "{asked}");
}

/// The question says in which folder the task would work.
#[tokio::test]
async fn the_folder_of_a_task_stands_in_its_question() {
    let elsewhere = json!({ "words": "Add a price", "changes_files": true, "folder": "client" });
    let leads = MockServer::start(vec![
        Round::tool_call("starts", "start_task", elsewhere),
        Round::text("As you like."),
    ])
    .await;
    let works = MockServer::start(vec![Round::text("There is a till.")]).await;
    let place = place(&leads, &works).await;
    let client = place.home.path().join("client");
    std::fs::create_dir(&client).expect("the folder is made");
    let edit = "project edit shop --coordinator-asks true --folder . --folder ../client";
    place.run(&edit.split(' ').collect::<Vec<_>>()).await;

    let mut chat = place.command(&["project", "chat"]);
    chat.env("ACTON_AI_CHAT_UI", "pinned");
    let drawn = on_a_terminal(
        chat,
        &[
            (&["Count in dozens."], Then::Answer(b"y")),
            (&["used in chats here"], Then::Enter("We need a price.")),
            (
                &[
                    "The coordinator wants to start a task",
                    "Add a price",
                    "in client",
                ],
                Then::Answer(b"n"),
            ),
            (
                &["As you like."],
                Then::Enter("/task new \"Look at it\" --in client --read-only"),
            ),
            (&["1 answered"], Then::Press(b"\x04")),
        ],
    )
    .await;
    let shown = words(&drawn);
    assert!(shown.contains("~/shop, ~/client"), "{shown}");
    let task = place.json(&["task", "show", "1"]).await;
    let whole = dunce::canonicalize(&client).expect("it is there");
    assert_eq!(task["folder"], json!(whole));
}

#[tokio::test]
async fn a_message_waits_until_nothing_is_under_way() {
    let leads = MockServer::start(vec![
        starts("Add milk"),
        Round::text("The milk is handed out."),
        Round::text("There is milk to merge."),
        starts("Add tea"),
        Round::text("I could not start it."),
    ])
    .await;
    let works = MockServer::start(vec![writes("milk.txt"), Round::text("There is milk now.")]);
    let works = works.await;
    let place = place(&leads, &works).await;
    let nowhere = place.refused(&["project", "chat", "shop"]).await;
    assert!(nowhere.contains("needs a terminal"), "{nowhere}");

    let (answers, beside) = place
        .run(&["project", "chat", "shop", "-m", "We need milk."])
        .await;
    assert_eq!(
        answers,
        "The milk is handed out.\nThere is milk to merge.\n"
    );
    assert!(
        beside.contains("told of tasks: 1 answered.")
            && beside.contains("1  answered  -  Add milk"),
        "{beside}"
    );

    // Nobody is there to say yes.
    let edit = ["project", "edit", "shop", "--coordinator-asks", "true"];
    place.run(&edit).await;
    let said = place.json(&["project", "chat", "-m", "And tea."]).await;
    assert_eq!(said["answers"], json!(["I could not start it."]));
    assert_eq!(said["tasks"][0]["state"], "answered");
    assert_eq!(said["tasks"].as_array().map(Vec::len), Some(1));
    let requests = leads.requests();
    let told = mock_llm::tool_results(requests.last().expect("it was asked"));
    let told = told.last().expect("it called a tool");
    assert!(told.contains("would have to be asked"), "{told}");
}

#[tokio::test]
async fn a_message_whose_answer_fails_ends_with_an_error() {
    let leads = MockServer::start(vec![Round::refused(400, "no such model")]).await;
    let works = MockServer::start(vec![]).await;
    let place = place(&leads, &works).await;
    let why = place
        .refused(&["project", "chat", "shop", "-m", "We need milk."])
        .await;
    assert!(why.contains("no such model"), "{why}");
}

/// What another program changes in the project while the chat is open counts
/// there too.
#[tokio::test]
async fn a_chat_hears_what_was_changed_elsewhere() {
    let waits = json!({ "command": "until [ -e it-is-new ]; do sleep 0.05; done" });
    let leads = MockServer::start(vec![
        Round::text("Fine."),
        starts("Add milk"),
        Round::text("As you like."),
    ])
    .await;
    let works = MockServer::start(vec![
        Round::tool_call("runs", "bash", waits),
        Round::text("It is new."),
        Round::text("There is tea."),
    ])
    .await;
    let place = place(&leads, &works).await;
    let edit = ["project", "edit", "shop", "--worktrees", "false"];
    place.run(&edit).await;

    let mut chat = place.command(&["project", "chat"]);
    chat.env("ACTON_AI_CHAT_UI", "pinned");
    let played = on_a_terminal(
        chat,
        &[
            (&["Count in dozens."], Then::Answer(b"y")),
            (
                &["used in chats here"],
                Then::Enter("/task new \"Wait here\""),
            ),
            (&["it-is-new", "needs your OK"], Then::Answer(b"y")),
            (&["1 answered"], Then::Enter("Is all well?")),
            (&["Fine."], Then::Enter("We need milk.")),
            (&["asks each time, as the project says"], Then::Answer(b"n")),
            (
                &["As you like."],
                Then::Enter("/task new \"What is sold?\" --budget-tokens 50000"),
            ),
            (&["2 answered"], Then::Press(b"\x04")),
        ],
    );
    let changed = async {
        while works.request_count() == 0 {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        let edit = "project edit shop --task-budget-usd 2 --coordinator-asks true";
        place.run(&edit.split(' ').collect::<Vec<_>>()).await;
        std::fs::write(place.shop.join("it-is-new"), "").expect("written");
    };
    tokio::join!(played, changed);
    let shown = place.json(&["task", "show", "2"]).await;
    let limits = (&shown["budget_usd"], &shown["budget_tokens"]);
    assert_eq!(limits, (&json!(2.0), &json!(50000)));
}

/// Runs for longer than anybody waits for it, and says in a file that it ran.
fn runs_long() -> Round {
    let bash = json!({ "command": "echo ran >> ran.txt && sleep 25" });
    Round::tool_call("runs", "bash", bash)
}

/// A file with this name, anywhere under `folder`.
fn found(folder: &Path, name: &str) -> Option<PathBuf> {
    let inside = std::fs::read_dir(folder).ok()?.flatten();
    inside.map(|one| one.path()).find_map(|one| {
        if one.is_dir() && !one.is_symlink() {
            return found(&one, name);
        }
        one.file_name().is_some_and(|is| is == name).then_some(one)
    })
}

/// Ends the program in `place` that was started with `words`, as the system
/// does when memory runs out: it hears nothing of it.
fn kill_at_once(place: &Place, words: &str) {
    let config = place.home.path().join("acton-ai.toml");
    let config = config.to_string_lossy().into_owned();
    let processes = std::fs::read_dir("/proc").expect("the processes are listed");
    let ours = processes.flatten().filter(|one| {
        let line = std::fs::read(one.path().join("cmdline")).unwrap_or_default();
        let line = String::from_utf8_lossy(&line).replace('\0', " ");
        line.contains(&config) && line.contains(words)
    });
    let ours: Vec<String> = ours
        .map(|one| one.file_name().to_string_lossy().into_owned())
        .collect();
    assert!(!ours.is_empty(), "`{words}` does not run");
    let killed = std::process::Command::new("kill")
        .arg("-9")
        .args(&ours)
        .status();
    assert!(killed.expect("kill runs").success());
}

async fn until(what: &str, is: impl Fn() -> bool) {
    let waits = async {
        while !is() {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    };
    let waited = tokio::time::timeout(std::time::Duration::from_secs(40), waits).await;
    waited.unwrap_or_else(|_| panic!("{what}"));
}

/// The program is killed while an agent's command runs. The next time that
/// the person opens the chat, the agent goes on, and nothing runs again.
#[tokio::test]
async fn a_task_goes_on_after_its_program_was_killed() {
    let leads = MockServer::start(vec![
        starts("Add milk"),
        Round::text("The milk is handed out."),
        Round::text("The milk can be merged."),
    ])
    .await;
    let works = MockServer::start(vec![
        writes("milk.txt"),
        runs_long(),
        Round::text("There is milk now."),
    ])
    .await;
    let place = place(&leads, &works).await;
    let mut chat = place.command(&["project", "chat"]);
    chat.env("ACTON_AI_CHAT_UI", "pinned");
    let data = place.home.path().join(".data");
    let killed = on_a_terminal(
        chat,
        &[
            (&["Count in dozens."], Then::Answer(b"y")),
            (&["used in chats here"], Then::Enter("We need milk.")),
            (
                &["The milk is handed out.", "ran.txt", "needs your OK"],
                Then::Answer(b"y"),
            ),
        ],
    );
    let kills = async {
        until("the command runs", || found(&data, "ran.txt").is_some()).await;
        kill_at_once(&place, "project chat");
    };
    tokio::join!(killed, kills);
    let state = place.json(&["task", "show", "1"]).await;
    assert_eq!(state["state"], "broken off");
    let (shown, _) = place.run(&["task", "show", "1"]).await;
    assert!(shown.contains("task start 1` has it go on"), "{shown}");
    // Nobody came to work in the project, so nothing went on.
    assert_eq!(works.request_count(), 2);

    let mut chat = place.command(&["project", "chat"]);
    chat.env("ACTON_AI_CHAT_UI", "pinned");
    let drawn = on_a_terminal(
        chat,
        &[
            (
                &["Task 1 goes on where it was when the program ended."],
                Then::Press(b""),
            ),
            (&["The milk can be merged."], Then::Enter("/task merge 1")),
            (&["Task 1 is merged into main"], Then::Press(b"\x04")),
        ],
    )
    .await;
    let shown = words(&drawn);
    assert!(!shown.contains("broke off"), "{shown}");
    let ran = std::fs::read_to_string(place.shop.join("ran.txt")).expect("it was merged");
    assert_eq!(ran, "ran\n");
    assert!(place.shop.join("milk.txt").exists());
    let told = works.requests();
    let told = mock_llm::tool_results(told.last().expect("it was asked"));
    let told = told.last().expect("it called a tool");
    assert!(told.contains("stopped before it finished"), "{told}");
}

/// Who left while an agent worked is asked when they come back, and a shell
/// has the task go on too.
#[tokio::test]
async fn whoever_left_is_asked_whether_the_tasks_go_on() {
    let leads = MockServer::start(vec![
        starts("Add milk"),
        Round::text("The milk is handed out."),
        Round::text("The milk can be merged."),
    ])
    .await;
    let works = MockServer::start(vec![
        runs_long(),
        runs_long(),
        Round::text("There is milk now."),
    ])
    .await;
    let place = place(&leads, &works).await;
    let mut chat = place.command(&["project", "chat"]);
    chat.env("ACTON_AI_CHAT_UI", "pinned");
    let data = place.home.path().join(".data");
    at_a_prompt(
        chat,
        &[
            (&["Count in dozens."], Then::Answer(b"y")),
            (&["used in chats here"], Then::Enter("We need milk.")),
            (&["needs your OK"], Then::Answer(b"y")),
            // Not the row of the tasks: it can be late, and a key right behind
            // an answer takes that back.
            (&["Task 1, bash:", "allowed"], Then::Press(b"\x04")),
            (&["when you leave"], Then::Press(b"\x04")),
        ],
    )
    .await;
    assert!(found(&data, "ran.txt").is_some());

    let mut chat = place.command(&["project", "chat"]);
    chat.env("ACTON_AI_CHAT_UI", "pinned");
    let drawn = at_a_prompt(
        chat,
        &[
            (
                &["1 task broke off", "stopped when you left"],
                Then::Answer(b"y"),
            ),
            (&["it goes on", "needs your OK"], Then::Answer(b"n")),
            (&["The milk can be merged."], Then::Press(b"\x04")),
        ],
    )
    .await;
    let shown = words(&drawn);
    assert!(shown.contains("Add milk"), "{shown}");
    assert_eq!(works.request_count(), 3);
    let state = place.json(&["task", "show", "1"]).await;
    assert_eq!(state["state"], "answered");
}

/// A command that was killed is taken up from a shell.
#[tokio::test]
async fn a_command_that_was_killed_goes_on_with_task_start() {
    let leads = MockServer::start(vec![]).await;
    let works = MockServer::start(vec![
        writes("milk.txt"),
        runs_long(),
        Round::text("There is milk now."),
    ])
    .await;
    let place = place(&leads, &works).await;
    let new = ["--approval", "auto", "task", "new", "Add milk"];
    let mut running = place.command(&new).spawn().expect("it starts");
    let data = place.home.path().join(".data");
    until("the command runs", || found(&data, "ran.txt").is_some()).await;
    running.start_kill().expect("it is killed");
    running.wait().await.expect("it ended");

    let (answer, _) = place.run(&["task", "start", "1"]).await;
    assert!(answer.contains("There is milk now."), "{answer}");
    let (diff, _) = place.run(&["task", "diff", "1"]).await;
    assert_eq!(diff.matches("+ran").count(), 1, "{diff}");
}
