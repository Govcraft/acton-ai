//! `/name` starts a skill, through the real binary: on both screens of the
//! chat, with `chat -m`, and in a chat that is opened again.
#![cfg(target_os = "linux")]
mod mock_llm;
mod terminal;

use mock_llm::{MockServer, Round};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tempfile::TempDir;
use terminal::{at_a_prompt, on_a_terminal, words, Then};

const CTRL_D: Then = Then::Press(b"\x04");
const CTRL_O: Then = Then::Press(b"\x0f");
const ENTER: Then = Then::Press(b"\r");

/// A folder with two skills, one of them called like a command of the chat.
fn project(server: &MockServer) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let skills = [
        (
            "release-notes",
            "Write the notes of $0.\n\nKeep them brief.",
        ),
        ("clear", "Clear the desk of !`date`."),
    ];
    for (name, text) in skills {
        let folder = dir.path().join("skills").join(name);
        std::fs::create_dir_all(&folder).expect("the folder is made");
        let file = format!("---\nname: {name}\ndescription: About {name}\n---\n{text}\n");
        std::fs::write(folder.join("SKILL.md"), file).expect("the skill is written");
    }
    let config = format!(
        "default_provider = \"local\"\n{}\n[skills]\npaths = [\"skills\"]\n\
         [persistence]\ndb_path = \"chats.db\"\n",
        server.provider_toml("local", "scripted")
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    dir
}

/// A home with a skill of the person's, and a project with one of its own.
fn home_and_project(server: &MockServer, more: &str) -> (TempDir, PathBuf) {
    let home = tempfile::tempdir().expect("a temp dir");
    let shop = home.path().join("shop");
    let skills = [
        (home.path(), "notes", "Take notes of $ARGUMENTS."),
        (shop.as_path(), "deploy", "Ship $ARGUMENTS to the shelf."),
        (shop.as_path(), "notes", "Take the project's notes."),
    ];
    for (whose, name, text) in skills {
        let folder = whose.join(".agents/skills").join(name);
        std::fs::create_dir_all(&folder).expect("the folder is made");
        let file = format!("---\nname: {name}\ndescription: About {name}\n---\n{text}\n");
        std::fs::write(folder.join("SKILL.md"), file).expect("the skill is written");
    }
    let config = format!(
        "default_provider = \"local\"\n{}\n{more}\n[persistence]\ndb_path = \"chats.db\"\n",
        server.provider_toml("local", "scripted")
    );
    std::fs::write(shop.join("acton-ai.toml"), config).expect("config is written");
    (home, shop)
}

/// The names of the tools the model was offered in the request sent `at`
/// that place.
fn offered(server: &MockServer, at: usize) -> String {
    server.requests()[at]["tools"].to_string()
}

fn chat(dir: &Path, args: &[&str]) -> tokio::process::Command {
    let mut command = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"));
    command
        .current_dir(dir)
        .arg("--config")
        .arg(dir.join("acton-ai.toml"))
        .args(["chat", "--create", "--session", "saved"])
        .args(args)
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .env("TERM", "xterm")
        .stdin(Stdio::null())
        .kill_on_drop(true);
    command
}

fn on(dir: &Path, screen: &str) -> tokio::process::Command {
    let mut command = chat(dir, &[]);
    command.env("ACTON_AI_CHAT_UI", screen);
    command
}

/// What the person's last message was in the request sent `at` that place.
fn asked(server: &MockServer, at: usize) -> String {
    let requests = server.requests();
    let messages = requests[at]["messages"].as_array().expect("messages");
    let last = messages.iter().rev().find(|said| said["role"] == "user");
    let last = last.expect("a message of the person");
    last["content"].as_str().expect("text").to_string()
}

#[tokio::test]
async fn a_skill_is_offered_sent_shown_and_shown_again_when_the_chat_is_reopened() {
    let server = MockServer::start(vec![
        Round::text("Notes are written."),
        Round::text("The desk is clear."),
    ])
    .await;
    let dir = project(&server);
    let drawn = on_a_terminal(
        on(dir.path(), "pinned"),
        &[
            (&["Message the model"], Then::Press(b"/rel")),
            // Tab completes the name.
            (&["About release-notes"], Then::Press(b"\t v1.2")),
            (&["/release-notes v1.2"], ENTER),
            (&["Notes are written.", "recorded"], CTRL_O),
            // Esc right before a `/` would be read as one key with it.
            (&["Keep them brief."], Then::Press(b"q")),
            (&["Message the model"], Then::Enter("/skill:clear")),
            (&["The desk is clear."], Then::Enter("/skill:nothing")),
            (&["There is no skill nothing."], CTRL_D),
        ],
    )
    .await;
    let shown = words(&drawn);
    assert!(shown.contains("skill release-notes · 3 lines"), "{shown}");
    assert!(shown.contains("the model reads them as text"), "{shown}");
    assert_eq!(server.requests().len(), 2, "{shown}");
    let first = asked(&server, 0);
    assert!(
        first.contains("Write the notes of v1.2.\n\nKeep them brief."),
        "{first}"
    );
    assert!(first.contains("/release-notes v1.2"), "{first}");
    assert!(asked(&server, 1).contains("Clear the desk of !`date`."));

    let drawn = on_a_terminal(on(dir.path(), "pinned"), &[(&["resumed"], CTRL_D)]).await;
    let shown = words(&drawn);
    assert!(shown.contains("/skill:clear"), "{shown}");
    assert!(shown.contains("skill clear · 1 line"), "{shown}");
    assert!(!shown.contains("Clear the desk"), "{shown}");
}

#[tokio::test]
async fn the_line_prompt_starts_a_skill_too() {
    let server = MockServer::start(vec![Round::text("Notes are written.")]).await;
    let dir = project(&server);
    let drawn = at_a_prompt(
        on(dir.path(), "classic"),
        &[
            (&["You"], Then::Enter("/release-notes v2")),
            (&["Notes are written.", "You"], Then::Enter("/exit")),
        ],
    )
    .await;
    assert_eq!(server.requests().len(), 1, "{}", words(&drawn));
    assert!(asked(&server, 0).contains("Write the notes of v2."));
}

#[tokio::test]
async fn one_message_starts_a_skill_and_leaves_any_other_path_alone() {
    let server = MockServer::start(vec![Round::text("One."), Round::text("Two.")]).await;
    let dir = project(&server);
    for message in ["/release-notes v3", "/etc/hosts holds what?"] {
        let mut command = chat(dir.path(), &["-m", message]);
        let done = command.output().await.expect("the program runs");
        assert!(done.status.success(), "{done:?}");
    }
    assert!(asked(&server, 0).contains("Write the notes of v3."));
    assert_eq!(asked(&server, 1), "/etc/hosts holds what?");
}

#[tokio::test]
async fn a_projects_skill_starts_once_the_person_has_read_it_and_said_yes() {
    let server = MockServer::start(vec![
        Round::text("Shipped."),
        Round::text("Noted."),
        Round::text("Shipped again."),
    ])
    .await;
    let (home, shop) = home_and_project(&server, "");
    let at_home = |screen: &str, args: &[&str]| {
        let mut command = chat(&shop, args);
        command
            .env("HOME", home.path())
            .env("XDG_CONFIG_HOME", home.path().join(".config"))
            .env("XDG_DATA_HOME", home.path().join(".data"))
            .env("ACTON_AI_CHAT_UI", screen);
        command
    };

    // With nobody to ask, it is refused and nothing is sent.
    let early = at_home("", &["-m", "/deploy v1"]).output().await;
    let early = early.expect("the program runs");
    let said = String::from_utf8_lossy(&early.stderr).into_owned();
    assert!(!early.status.success(), "{early:?}");
    assert!(said.contains("you have not agreed to use it"), "{said}");
    assert_eq!(server.requests().len(), 0);

    let drawn = on_a_terminal(
        at_home("pinned", &[]),
        &[
            (&["Message the model"], Then::Press(b"/de")),
            (&["project, asks first"], Then::Press(b"\t v1\r")),
            (
                &["Ship $ARGUMENTS to the shelf.", "leave it out"],
                Then::Answer(b"n"),
            ),
            (
                &["Not sent, because the skill deploy"],
                Then::Enter("/deploy v2"),
            ),
            (
                &["was left out when you were last asked"],
                Then::Answer(b"y"),
            ),
            (&["Shipped.", "recorded"], Then::Enter("/help")),
            (&["has the same name"], Then::Enter("/notes milk")),
            (&["Noted."], CTRL_D),
        ],
    )
    .await;
    let shown = words(&drawn);
    assert_eq!(server.requests().len(), 2, "{shown}");
    assert!(asked(&server, 0).contains("Ship v2 to the shelf."));
    assert!(asked(&server, 1).contains("Take notes of milk."), "{shown}");
    assert!(shown.contains("yours · About notes"), "{shown}");

    // The answer holds for the next start, with nobody at the terminal.
    let later = at_home("", &["-m", "/deploy v3"]).output().await;
    let later = later.expect("the program runs");
    assert!(later.status.success(), "{later:?}");
    assert!(asked(&server, 2).contains("Ship v3 to the shelf."));
    assert!(offered(&server, 2).contains("list_skills"));
}

#[tokio::test]
async fn one_key_keeps_the_two_folders_out() {
    let server = MockServer::start(vec![Round::text("One.")]).await;
    let (home, shop) = home_and_project(&server, "[skills]\nfolders = false");
    let mut command = chat(&shop, &["-m", "/deploy v1"]);
    let done = command.env("HOME", home.path()).output().await;
    let done = done.expect("the program runs");
    assert!(done.status.success(), "{done:?}");
    // It names no skill, so it is a message like any other.
    assert_eq!(asked(&server, 0), "/deploy v1");
    assert!(!offered(&server, 0).contains("list_skills"));
}

#[tokio::test]
async fn the_line_prompt_asks_about_a_projects_skill_too() {
    let server = MockServer::start(vec![Round::text("Shipped.")]).await;
    let (home, shop) = home_and_project(&server, "");
    let mut command = on(&shop, "classic");
    command.env("HOME", home.path());
    let drawn = at_a_prompt(
        command,
        &[
            (&["You"], Then::Enter("/deploy v1")),
            (&["the skill deploy", "[esc] later"], Then::Answer(b"n")),
            (&["not sent", "You"], Then::Enter("/deploy v2")),
            (
                &["when you were last asked", "[esc] later"],
                Then::Answer(b"y"),
            ),
            (&["Shipped.", "You"], Then::Enter("/exit")),
        ],
    )
    .await;
    assert_eq!(server.requests().len(), 1, "{}", words(&drawn));
    assert!(asked(&server, 0).contains("Ship v2 to the shelf."));
}

/// The folders are looked at again as the person types a `/`.
#[tokio::test]
async fn a_skill_that_comes_while_the_chat_is_open_can_be_started() {
    for screen in ["pinned", "classic"] {
        let server = MockServer::start(vec![Round::text("Hello."), Round::text("Tidied.")]).await;
        let dir = project(&server);
        let folder = dir.path().join(".agents/skills/tidy");
        let written = async {
            while server.request_count() == 0 {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
            std::fs::create_dir_all(&folder).expect("a folder");
            let file = "---\nname: tidy\ndescription: Tidies up\n---\nSort the $0.\n";
            std::fs::write(folder.join("SKILL.md"), file).expect("the skill is written");
        };
        // The second answer waits for the first, so the skill is there.
        let drawn = if screen == "pinned" {
            let chat = on_a_terminal(
                on(dir.path(), screen),
                &[
                    (&["Message the model"], Then::Enter("hello")),
                    (&["Hello.", "recorded"], Then::Press(b"/ti")),
                    (&["yours · Tidies up"], Then::Press(b"\t shelf\r")),
                    (&["Tidied.", "recorded"], CTRL_D),
                ],
            );
            futures::join!(chat, written).0
        } else {
            let chat = at_a_prompt(
                on(dir.path(), screen),
                &[
                    (&["You"], Then::Enter("hello")),
                    (&["Hello.", "You"], Then::Enter("/tidy shelf")),
                    (&["Tidied.", "You"], Then::Enter("/exit")),
                ],
            );
            futures::join!(chat, written).0
        };
        assert_eq!(server.requests().len(), 2, "{}", words(&drawn));
        assert!(!offered(&server, 0).contains("tidy"));
        assert!(asked(&server, 1).contains("Sort the shelf."), "{screen}");
        // The model hears of it, and the person that it does.
        let said = "Skills have changed (new: tidy). The model is told with your message.";
        assert!(words(&drawn).contains(said), "{}", words(&drawn));
        let request = server.requests()[1].to_string();
        assert!(request.contains("- new: `tidy` (Tidies up)"), "{request}");
    }
}
