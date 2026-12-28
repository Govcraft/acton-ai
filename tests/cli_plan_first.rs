//! A plan first, through the real binary on a real terminal: Shift+Tab, the
//! plan above its question, and the yes that lets the work begin.
#![cfg(target_os = "linux")]
mod mock_llm;
mod terminal;

use mock_llm::{MockServer, Round};
use serde_json::json;
use std::path::Path;
use std::time::Duration;
use tempfile::TempDir;
use terminal::{at_a_prompt, on_a_terminal, words, Then};

const CTRL_D: Then = Then::Press(b"\x04");
const SHIFT_TAB: Then = Then::Press(b"\x1b[Z");

fn project(server: &MockServer) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let config = format!(
        "default_provider = \"local\"\n{}\n[persistence]\ndb_path = \"chats.db\"\n[cli]\napproval = \"auto\"\n",
        server.provider_toml("local", "scripted")
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    dir
}

/// A chat that lets every change through unasked.
fn chat(dir: &Path, screen: &str) -> tokio::process::Command {
    let mut command = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"));
    command
        .current_dir(dir)
        .arg("--config")
        .arg(dir.join("acton-ai.toml"))
        .args(["chat"])
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .env("TERM", "xterm")
        .env("ACTON_AI_CHAT_UI", screen)
        .kill_on_drop(true);
    command
}

fn writes(id: &str) -> Round {
    let arguments = json!({ "path": "cache.txt", "content": "warm" });
    Round::tool_call(id, "write_file", arguments)
}

#[tokio::test]
async fn nothing_is_changed_before_the_yes_to_the_plan() {
    let plan = json!({ "plan": "## Cache\n\n- write **cache.txt**" });
    let server = MockServer::start(vec![
        writes("early"),
        Round::tool_call("plan", "present_plan", plan),
        writes("late"),
        Round::text("The cache is there."),
    ])
    .await;
    let dir = project(&server);
    let drawn = on_a_terminal(
        chat(dir.path(), "pinned"),
        &[
            (&["Message the model"], SHIFT_TAB),
            (&["plan first"], Then::Enter("add a cache")),
            (&["Go ahead?"], Then::Answer(b"y")),
            (&["The cache is there.", "recorded"], CTRL_D),
        ],
    )
    .await;
    let shown = words(&drawn);
    let requests = server.requests();
    assert_eq!(requests.len(), 4, "{shown}");
    assert!(shown.contains("write cache.txt"), "{shown}");
    assert!(shown.contains("go ahead"), "{shown}");
    assert!(shown.contains("waits for the plan"), "{shown}");
    // The plan and the answer say it all.
    assert!(!shown.contains("✓ present_plan"), "{shown}");
    let after_the_first = requests[1]["messages"].to_string();
    assert!(after_the_first.contains("plan"), "{after_the_first}");
    assert!(!after_the_first.contains("bytes"), "{after_the_first}");
    let written = std::fs::read_to_string(dir.path().join("cache.txt"));
    assert_eq!(written.expect("the work was done"), "warm");
}

/// A small model takes `update_plan` for the way to show its plan, so the
/// note says that it is not. A model without that tool hears nothing of it.
#[tokio::test]
async fn the_note_names_update_plan_only_to_a_model_that_has_it() {
    for (policy, has_it) in [
        ("", true),
        ("[tool_policy]\ndeny = [\"update_plan\"]\n", false),
    ] {
        let server = MockServer::start(vec![Round::text("Nothing to change.")]).await;
        let dir = project(&server);
        let file = dir.path().join("acton-ai.toml");
        let config = std::fs::read_to_string(&file).expect("the config is there");
        std::fs::write(&file, format!("{config}{policy}")).expect("config is written");
        on_a_terminal(
            chat(dir.path(), "pinned"),
            &[
                (&["Message the model"], SHIFT_TAB),
                (&["plan first"], Then::Enter("what is here?")),
                (&["Nothing to change.", "recorded"], CTRL_D),
            ],
        )
        .await;
        let request = &server.requests()[0];
        let told = request["messages"].to_string();
        assert!(
            told.contains("wants to read a plan before anything"),
            "{told}"
        );
        let named = told.contains("do not send it to `update_plan`");
        assert_eq!(named, has_it, "{told}");
        let offered = request["tools"].to_string();
        assert_eq!(offered.contains("\"update_plan\""), has_it, "{offered}");
    }
}

#[tokio::test]
async fn a_plan_that_is_the_answer_is_agreed_to_with_go() {
    for (screen, awaited) in [
        ("pinned", "nothing changes until /go"),
        ("classic", "I would write it."),
    ] {
        let server = MockServer::start(vec![
            Round::text("I would write it."),
            writes("late"),
            Round::text("It is written."),
        ])
        .await;
        let dir = project(&server);
        let steps: &'static [(&'static [&'static str], Then)] = if screen == "pinned" {
            &[
                (&["Message the model"], Then::Enter("/plan add a cache")),
                (&["nothing changes until /go"], Then::Press(b"\t")),
                (&["enter: go ahead"], Then::Enter("")),
                (&["It is written.", "recorded"], CTRL_D),
            ]
        } else {
            &[
                (&["You"], Then::Enter("/plan")),
                (&["until /go", "You"], Then::Enter("/go")),
                (&["no plan yet", "You"], Then::Enter("add a cache")),
                (
                    &["I would write it.", "until /go", "You"],
                    Then::Enter("/go"),
                ),
                (&["It is written.", "You"], Then::Enter("/go")),
                (&["no plan to go ahead"], CTRL_D),
            ]
        };
        let drawn = if screen == "pinned" {
            on_a_terminal(chat(dir.path(), screen), steps).await
        } else {
            at_a_prompt(chat(dir.path(), screen), steps).await
        };
        let shown = words(&drawn);
        assert!(shown.contains(awaited), "{shown}");
        assert_eq!(server.requests().len(), 3, "{shown}");
        let first = server.requests()[0]["messages"].to_string();
        assert!(
            first.contains("This is how the user wants the next message handled."),
            "{first}"
        );
        assert!(!first.contains("It asks nothing of you"), "{first}");
        let second = server.requests()[1]["messages"].to_string();
        assert!(second.contains("Go ahead with the plan."), "{second}");
        assert!(dir.path().join("cache.txt").exists(), "{shown}");
    }
}

/// The chat that goes on is a new conversation, and the mode is `auto`.
#[tokio::test]
async fn a_plan_still_comes_first_after_going_back() {
    let server = MockServer::start(vec![
        Round::text("I would write it."),
        writes("early"),
        Round::text("Then I plan."),
    ])
    .await;
    let dir = project(&server);
    let drawn = on_a_terminal(
        chat(dir.path(), "pinned"),
        &[
            (&["Message the model"], Then::Enter("/plan add a cache")),
            (&["nothing changes until /go"], Then::Enter("/back")),
            (&["Go back to before", "add a cache"], Then::Enter("")),
            (&["comes back into the box"], Then::Enter("")),
            // The message is in the box again.
            (&["The conversation went back."], Then::Enter(" now")),
            (&["Then I plan."], CTRL_D),
        ],
    )
    .await;
    let shown = words(&drawn);
    let (_, after) = shown
        .rsplit_once("The conversation went back.")
        .expect("it says so");
    assert!(after.contains("plan first"), "{after}");
    assert!(after.contains("waits for the plan"), "{after}");
    assert!(!dir.path().join("cache.txt").exists(), "{shown}");
}

/// The model was not told of it with the message. Its call is refused, and
/// what it writes then is the plan.
#[tokio::test]
async fn a_plan_asked_for_while_the_model_works_is_agreed_to_with_go_too() {
    let arguments = json!({ "path": "cache.txt", "content": "warm" });
    let server = MockServer::start(vec![
        Round::text_by_word("Starting now with the cache, one moment, here it comes.")
            .paced(Duration::from_millis(300))
            .with_tool_call("early", "write_file", arguments),
        Round::text("I would write it."),
    ])
    .await;
    let dir = project(&server);
    let drawn = on_a_terminal(
        chat(dir.path(), "pinned"),
        &[
            (&["Message the model"], Then::Enter("add a cache")),
            (&["Starting"], SHIFT_TAB),
            (&["nothing changes until /go"], CTRL_D),
        ],
    )
    .await;
    let shown = words(&drawn);
    assert!(shown.contains("waits for the plan"), "{shown}");
    assert!(!dir.path().join("cache.txt").exists(), "{shown}");
}
