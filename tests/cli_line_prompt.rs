//! The chat at its line prompt, which a terminal gets that cannot show the
//! pinned input box, through the real binary.
#![cfg(target_os = "linux")]
mod mock_llm;
mod terminal;

use mock_llm::{tool_results, MockServer, Round};
use serde_json::json;
use std::path::Path;
use std::time::{Duration, Instant};
use tempfile::TempDir;
use terminal::{at_a_prompt, fill_the_disk, on_a_terminal, words, Then};

/// What a read line is asked for with.
const PROMPT: &str = "You";
const LEAVE: Then = Then::Press(b"\x04");

fn project(server: &MockServer) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let config =
        server.provider_toml("local", "scripted") + "\n[persistence]\ndb_path = \"chats.db\"\n";
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    dir
}

fn chat(dir: &Path) -> tokio::process::Command {
    let mut chat = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"));
    chat.current_dir(dir)
        .arg("--config")
        .arg(dir.join("acton-ai.toml"))
        .args(["chat", "--session", "line", "--create", "--workspace"])
        .arg(dir)
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .env("TERM", "xterm")
        .env("ACTON_AI_CHAT_UI", "classic")
        .kill_on_drop(true);
    chat
}

/// The rows of `drawn` that hold something, without what surrounds it.
fn rows(drawn: &str) -> Vec<String> {
    let words = words(drawn);
    let rows = words.split(['\n', '\r']).map(str::trim);
    rows.filter(|row| !row.is_empty())
        .map(str::to_string)
        .collect()
}

/// Where each of `wanted` is found in `text`, each after the one before it.
fn in_order(text: &str, wanted: &[&str]) {
    let mut rest = text;
    for one in wanted {
        let Some((_, after)) = rest.split_once(one) else {
            panic!("no {one:?} where it belongs in:\n{text}");
        };
        rest = after;
    }
}

#[tokio::test]
async fn a_turn_is_printed_in_order_and_its_call_is_asked_about() {
    let write = json!({ "path": "made.txt", "content": "made" });
    let mut asks = Round::tool_call("call_1", "write_file", write);
    asks = asks.with_usage(10, 5);
    let server = MockServer::start(vec![
        asks,
        Round::text_by_word("It is written now.").paced(Duration::from_millis(120)),
    ])
    .await;
    let dir = project(&server);
    let drawn = at_a_prompt(
        chat(dir.path()),
        &[
            (&[PROMPT], Then::Enter("make a file")),
            (&["Allow write_file?", "say why"], Then::Press(b"y")),
            (&["written now.", PROMPT], LEAVE),
        ],
    )
    .await;
    let shown = words(&drawn);
    in_order(
        &shown,
        &["[write_file]", "Allow write_file?", "yes", "\u{21b3} ok"],
    );
    assert!(
        rows(&drawn)
            .iter()
            .any(|row| row.ends_with("It is written now.")),
        "the answer stays on one row: {shown}"
    );
    assert_eq!(shown.matches("[write_file]").count(), 1, "{shown}");
    let made = std::fs::read_to_string(dir.path().join("made.txt"));
    assert_eq!(made.expect("it was written"), "made");
}

/// At both prompts, and only under the answer that was cut off.
#[tokio::test]
async fn an_answer_that_was_cut_off_says_so_under_it() {
    for screen in ["classic", "pinned"] {
        let server = MockServer::start(vec![
            Round::text("Half a").with_finish_reason("length"),
            Round::text("All of it."),
        ])
        .await;
        let dir = project(&server);
        let mut command = chat(dir.path());
        command.env("ACTON_AI_CHAT_UI", screen);
        let drawn = if screen == "classic" {
            let steps: &[(&[&str], Then)] = &[
                (&[PROMPT], Then::Enter("go")),
                (&["is not complete", PROMPT], Then::Enter("again")),
                (&["All of it.", PROMPT], LEAVE),
            ];
            at_a_prompt(command, steps).await
        } else {
            let steps: &[(&[&str], Then)] = &[
                (&["Message the model"], Then::Enter("go")),
                (&["is not complete", "recorded"], Then::Enter("again")),
                (&["All of it.", "recorded"], LEAVE),
            ];
            on_a_terminal(command, steps).await
        };
        let shown = words(&drawn);
        in_order(&shown, &["Half a", "token limit", "All of it."]);
        assert_eq!(shown.matches("token limit").count(), 1, "{shown}");
    }
}

/// At both prompts, once and not under each answer. The log keeps out of it.
#[tokio::test]
async fn who_answers_for_a_provider_that_refuses_is_said_once() {
    for screen in ["classic", "pinned"] {
        let refused = || Round::refused(401, "no such key");
        let first = MockServer::start(vec![refused(), refused()]).await;
        let answers = ["One it is.", "Two it is."].map(Round::text);
        let gemma = MockServer::start(answers.to_vec()).await;
        let dir = project(&first);
        let config = format!(
            "default_provider = \"first\"\n{}\nfailover = [\"gemma\"]\n{}\n\
             [persistence]\ndb_path = \"chats.db\"\n",
            first.provider_toml("first", "large"),
            gemma.provider_toml("gemma", "small"),
        );
        std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
        let mut command = chat(dir.path());
        command.env("ACTON_AI_CHAT_UI", screen);
        let drawn = if screen == "classic" {
            let steps: &[(&[&str], Then)] = &[
                (&[PROMPT], Then::Enter("one")),
                (&["answers instead", PROMPT], Then::Enter("two")),
                (&["Two it is.", PROMPT], LEAVE),
            ];
            at_a_prompt(command, steps).await
        } else {
            let steps: &[(&[&str], Then)] = &[
                (&["Message the model"], Then::Enter("one")),
                (&["answers instead", "recorded"], Then::Enter("two")),
                (&["Two it is.", "recorded"], LEAVE),
            ];
            on_a_terminal(command, steps).await
        };
        let shown = words(&drawn);
        let line = "'first' refused the API key; 'gemma' answers instead";
        in_order(&shown, &["One it is.", line, "Two it is."]);
        assert_eq!(shown.matches(line).count(), 1, "{shown}");
        for other in ["ERROR", "answered part", "setup changed"] {
            assert!(!shown.contains(other), "{other}: {shown}");
        }
    }
}

/// What the first provider wrote before its connection closed is told apart
/// from the answer, and who answers for it is said for as long as it does.
#[tokio::test]
async fn an_answer_that_breaks_off_does_not_run_into_the_one_in_its_place() {
    for screen in ["classic", "pinned"] {
        let first = MockServer::start(vec![Round::breaks_off("The salt"); 3]).await;
        let gemma = MockServer::start(vec![Round::text("Elias was a man.")]).await;
        let dir = project(&first);
        let config = format!(
            "default_provider = \"first\"\n{}\nfailover = [\"gemma\"]\n{}\n\
             [persistence]\ndb_path = \"chats.db\"\n",
            first.provider_toml("first", "large"),
            gemma.provider_toml("gemma", "small"),
        );
        std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
        let mut command = chat(dir.path());
        command.env("ACTON_AI_CHAT_UI", screen);
        let drawn = if screen == "classic" {
            let steps: &[(&[&str], Then)] = &[
                (&[PROMPT], Then::Enter("one")),
                (&["answers instead", PROMPT], Then::Enter("/model")),
                (&["gemma answers instead of first", PROMPT], LEAVE),
            ];
            at_a_prompt(command, steps).await
        } else {
            let steps: &[(&[&str], Then)] = &[
                (&["Message the model"], Then::Enter("one")),
                (&["recorded", "small, for first"], Then::Enter("/model")),
                (
                    &["gemma answers instead", "answers for first"],
                    Then::Press(b"\x1b"),
                ),
                (&["saved in"], Then::Press(b"\x1b")),
                (&["Message the model"], LEAVE),
            ];
            on_a_terminal(command, steps).await
        };
        let shown = words(&drawn);
        in_order(&shown, &["The salt", "starts over", "Elias was a man."]);
        assert!(!shown.contains("saltElias"), "{shown}");
        assert!(!shown.contains("saltThe"), "{shown}");
    }
}

/// The box says who answers instead. That the same one answered a part of the
/// turn is no more than that.
#[tokio::test]
async fn who_takes_over_after_a_tool_call_is_named_once() {
    let sum = json!({ "expression": "20 + 22" });
    let first = MockServer::start(vec![
        Round::tool_call("call_1", "calculate", sum),
        Round::refused(401, "no such key"),
    ])
    .await;
    let gemma = MockServer::start(vec![Round::text("It is 42.")]).await;
    let dir = project(&first);
    let config = format!(
        "default_provider = \"first\"\n{}\nfailover = [\"gemma\"]\n{}\n\
         [persistence]\ndb_path = \"chats.db\"\n",
        first.provider_toml("first", "large"),
        gemma.provider_toml("gemma", "small"),
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    let mut command = chat(dir.path());
    command.env("ACTON_AI_CHAT_UI", "pinned");
    let steps: &[(&[&str], Then)] = &[
        (&["Message the model"], Then::Enter("one")),
        (&["It is 42.", "recorded"], LEAVE),
    ];
    let shown = words(&on_a_terminal(command, steps).await);
    assert!(shown.contains("answers instead"), "{shown}");
    assert!(!shown.contains("answered part"), "{shown}");
}

/// Three attempts that break off the same way are one fault. What a service
/// said to `/model` before is another matter.
#[tokio::test]
async fn a_failed_turn_shows_its_log_once_and_nothing_of_a_list_asked_for_before() {
    let server = MockServer::start(vec![Round::breaks_off("The salt"); 3]).await;
    let nobody = mock_llm::RefusedAddress::hold();
    let dir = project(&server);
    let config = format!(
        "default_provider = \"local\"\n{}\n[providers.away]\ntype = \"openai\"\n\
         base_url = \"http://{}/v1\"\nmodel = \"m\"\ncontext_window_tokens = 8000\n\
         [persistence]\ndb_path = \"chats.db\"\n",
        server.provider_toml("local", "scripted"),
        nobody.address(),
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    let drawn = at_a_prompt(
        chat(dir.path()),
        &[
            (&[PROMPT], Then::Enter("/model")),
            (&["Move this session", PROMPT], Then::Enter("one")),
            (&["still in the chat", PROMPT], LEAVE),
        ],
    )
    .await;
    let shown = words(&drawn);
    assert!(shown.contains("'away' gave no list of models"), "{shown}");
    assert!(!shown.contains("the service gave no list"), "{shown}");
    let of_the_log = shown.matches("acton_ai::llm").count();
    assert_eq!(of_the_log, 1, "{shown}");
}

/// What the log kept of a turn that was stopped is not shown under a later
/// one that fails.
#[tokio::test]
async fn a_stopped_turn_leaves_none_of_its_log_for_a_later_failure() {
    let first = MockServer::start(vec![
        Round::refused(401, "the early word"),
        Round::refused(401, "the later word"),
    ])
    .await;
    let slow = Round::text_by_word("alpha beta gamma delta epsilon zeta eta theta");
    let gemma = MockServer::start(vec![
        slow.paced(Duration::from_millis(400)),
        Round::refused(401, "no key either"),
    ])
    .await;
    let dir = project(&first);
    let config = format!(
        "default_provider = \"first\"\n{}\nfailover = [\"gemma\"]\n{}",
        first.provider_toml("first", "large"),
        gemma.provider_toml("gemma", "small"),
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    let steps: &[(&[&str], Then)] = &[
        (&[PROMPT], Then::Enter("one")),
        (&["beta"], Then::Interrupt),
        (&["canceled", PROMPT], Then::Enter("two")),
        (&["still in the chat", PROMPT], LEAVE),
    ];
    let shown = words(&at_a_prompt(chat(dir.path()), steps).await);
    assert!(shown.contains("the later word"), "{shown}");
    assert!(!shown.contains("the early word"), "{shown}");
}

#[tokio::test]
async fn a_turn_that_reached_nobody_says_that_it_cost_nothing() {
    let server = MockServer::start(vec![]).await;
    let dir = project(&server);
    let gone = mock_llm::RefusedAddress::hold().address();
    let config = server.provider_toml("local", "scripted");
    let config = config.replace(server.base_url(), &format!("http://{gone}/v1"));
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    let steps: &[(&[&str], Then)] = &[
        (&[PROMPT], Then::Enter("one")),
        (&["this cost nothing", PROMPT], LEAVE),
    ];
    let shown = words(&at_a_prompt(chat(dir.path()), steps).await);
    in_order(
        &shown,
        &["could not be reached", "Nothing was sent", "/retry"],
    );
}

#[tokio::test]
async fn ctrl_c_stops_the_turn_and_retry_takes_it_up_after_the_chat_was_left() {
    let server = MockServer::start(vec![
        Round::text_by_word("alpha beta gamma delta epsilon zeta eta theta")
            .paced(Duration::from_millis(400)),
        Round::text("The whole answer."),
    ])
    .await;
    let dir = project(&server);
    let drawn = at_a_prompt(
        chat(dir.path()),
        &[
            (&[PROMPT], Then::Enter("count for me")),
            (&["gamma"], Then::Interrupt),
            (&["canceled", PROMPT], Then::Enter("/exit")),
        ],
    )
    .await;
    assert!(!words(&drawn).contains("theta"), "{drawn}");

    let drawn = at_a_prompt(
        chat(dir.path()),
        &[
            (&["alpha beta gamma", PROMPT], Then::Enter("/retry")),
            (&["The whole answer.", PROMPT], LEAVE),
        ],
    )
    .await;
    in_order(&words(&drawn), &["count for me", "The whole answer."]);
    let requests = server.requests();
    assert_eq!(requests.len(), 2, "opening the chat sends nothing");
    let sent = requests[1]["messages"].to_string();
    assert_eq!(sent.matches("count for me").count(), 1, "{sent}");
}

/// The signal can come while a question is up. The question goes, its call
/// is not made, and the person has the prompt again.
#[tokio::test]
async fn ctrl_c_at_a_question_takes_it_down_and_stops_the_turn() {
    let write = json!({ "path": "made.txt", "content": "made" });
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "write_file", write),
        Round::text("Not for anyone."),
    ])
    .await;
    let dir = project(&server);
    let began = Instant::now();
    let drawn = at_a_prompt(
        chat(dir.path()),
        &[
            (&[PROMPT], Then::Enter("make a file")),
            (&["Allow write_file?", "say why"], Then::Interrupt),
            (&["canceled", PROMPT], Then::Enter("/exit")),
        ],
    )
    .await;
    assert!(!words(&drawn).contains("Not for anyone."), "{drawn}");
    assert!(!dir.path().join("made.txt").exists());
    // A question that stays up is waited for until a request gives up,
    // which is after half a minute.
    let took = began.elapsed();
    assert!(took < Duration::from_secs(25), "it took {took:?}");
}

#[tokio::test]
async fn a_failed_turn_leaves_the_chat_open_and_a_goodbye_ends_it() {
    let bye = json!({ "farewell": "See you." });
    let server = MockServer::start(vec![
        Round::refused(400, "it does not want to"),
        Round::text("One."),
        Round::text("Two."),
        Round::tool_call("call_1", "exit_conversation", bye),
        Round::text("Goodbye."),
    ])
    .await;
    let dir = project(&server);
    let drawn = at_a_prompt(
        chat(dir.path()),
        &[
            (&[PROMPT], Then::Enter("one")),
            (&["still in the chat", PROMPT], Then::Enter("/retry")),
            (&["One.", PROMPT], Then::Enter("/clear")),
            (&["history cleared", PROMPT], Then::Enter("two")),
            (&["Two.", PROMPT], Then::Enter("bye")),
        ],
    )
    .await;
    assert!(words(&drawn).contains("it does not want to"), "{drawn}");
    let requests = server.requests();
    assert_eq!(requests.len(), 5, "{drawn}");
    let tools = requests[0]["tools"].to_string();
    assert!(tools.contains("exit_conversation"), "{tools}");
    let after_clear = requests[2]["messages"].to_string();
    assert!(!after_clear.contains("One."), "{after_clear}");
    assert_eq!(tool_results(&requests[4]).len(), 1);
}

#[tokio::test]
async fn a_chat_that_cannot_be_saved_stays_open_and_says_what_is_lost_on_leaving() {
    let server = MockServer::start(vec![
        Round::text("One."),
        Round::text("Two."),
        Round::text("Three."),
    ])
    .await;
    let dir = project(&server);
    const ONE: &[(&[&str], Then)] = &[
        (&[PROMPT], Then::Enter("first question")),
        (&["One.", PROMPT], Then::Enter("/exit")),
    ];
    at_a_prompt(chat(dir.path()), ONE).await;
    fill_the_disk(&dir.path().join("chats.db")).await;
    let drawn = at_a_prompt(
        chat(dir.path()),
        &[
            (&["One.", PROMPT], Then::Enter("second question")),
            (&["not saved yet", PROMPT], Then::Enter("third question")),
            (&["Three.", PROMPT], Then::Enter("/exit")),
        ],
    )
    .await;
    let shown = words(&drawn);
    let left = shown.rsplit("failed to save the turn").next().unwrap();
    assert!(shown.contains("failed to save the turn"), "{shown}");
    for said in ["the disk is full", "second question", "third question"] {
        assert!(left.contains(said), "{left}");
    }
}

fn proposes(id: &str, value: &str) -> Round {
    let propose = json!({ "setting": "effort", "value": value, "reason": "It is hard." });
    Round::tool_call(id, "acton_settings", json!({ "propose": propose }))
}

#[tokio::test]
async fn ctrl_c_at_a_proposed_setting_takes_it_down_and_stops_the_turn() {
    let server = MockServer::start(vec![
        proposes("call_1", "high"),
        Round::text("Not for anyone."),
    ])
    .await;
    let dir = project(&server);
    let began = Instant::now();
    let drawn = at_a_prompt(
        chat(dir.path()),
        &[
            (&[PROMPT], Then::Enter("think")),
            (&["change reasoning effort", "It is hard."], Then::Interrupt),
            (&["canceled", PROMPT], Then::Enter("/exit")),
        ],
    )
    .await;
    assert!(!words(&drawn).contains("Not for anyone."), "{drawn}");
    let requests = server.requests();
    assert_eq!(requests.len(), 1, "the turn is stopped: {drawn}");
    let took = began.elapsed();
    assert!(took < Duration::from_secs(25), "it took {took:?}");
}

#[tokio::test]
async fn a_setting_the_model_proposes_is_changed_by_the_persons_key() {
    let server = MockServer::start(vec![
        proposes("call_1", "high"),
        Round::text("As you were."),
        proposes("call_2", "medium"),
        Round::text("Changed."),
        Round::text("With care."),
    ])
    .await;
    let dir = project(&server);
    let before = std::fs::read_to_string(dir.path().join("acton-ai.toml")).expect("a file");
    let drawn = at_a_prompt(
        chat(dir.path()),
        &[
            (&[PROMPT], Then::Enter("think")),
            (
                &["change reasoning effort", "It is hard."],
                Then::Press(b"n"),
            ),
            (&["As you were.", PROMPT], Then::Enter("a little, then")),
            (&["change reasoning effort"], Then::Press(b"y")),
            (&["Changed.", PROMPT], Then::Enter("and now")),
            (&["With care.", PROMPT], LEAVE),
        ],
    )
    .await;
    let requests = server.requests();
    assert_eq!(requests.len(), 5, "{drawn}");
    let effort = |request: usize| requests[request]["reasoning_effort"].as_str();
    assert_eq!(effort(2), None, "a no changes nothing");
    assert_eq!(effort(4), Some("medium"), "{drawn}");
    let after = std::fs::read_to_string(dir.path().join("acton-ai.toml"));
    assert_eq!(after.expect("a file"), before, "only this chat");
}

/// Tab says no with words, at both prompts. The model reads them as the
/// person's next message, in the turn that asked.
#[tokio::test]
async fn a_no_to_a_proposed_setting_can_say_what_to_do_instead() {
    let medium = json!({ "setting": "effort", "value": "medium", "reason": "As you said." });
    for screen in ["classic", "pinned"] {
        let server = MockServer::start(vec![
            proposes("call_1", "high"),
            Round::tool_call("call_2", "acton_settings", json!({ "propose": medium })),
            Round::text("Medium it is."),
        ])
        .await;
        let dir = project(&server);
        let mut command = chat(dir.path());
        command.env("ACTON_AI_CHAT_UI", screen);
        let drawn = if screen == "classic" {
            let steps: &[(&[&str], Then)] = &[
                (&[PROMPT], Then::Enter("think")),
                (&["change reasoning effort", "say why"], Then::Press(b"\t")),
                (&["do instead?"], Then::Enter("medium is enough")),
                (&["change reasoning effort", "medium"], Then::Press(b"y")),
                (&["Medium it is.", PROMPT], LEAVE),
            ];
            at_a_prompt(command, steps).await
        } else {
            let steps: &[(&[&str], Then)] = &[
                (&["Message the model"], Then::Enter("think")),
                (&["It is hard."], Then::Answer(b"\t")),
                (&["do instead?"], Then::Enter("medium is enough")),
                (&["As you said."], Then::Answer(b"y")),
                (&["Medium it is.", "recorded"], LEAVE),
            ];
            on_a_terminal(command, steps).await
        };
        let shown = words(&drawn);
        let requests = server.requests();
        assert_eq!(requests.len(), 3, "{shown}");
        let sent = requests[1]["messages"].as_array().expect("messages");
        let last = sent.last().expect("one was sent");
        assert_eq!(last["role"], "user", "{last}");
        assert!(last.to_string().contains("medium is enough"), "{last}");
        let said = serde_json::to_string(sent).expect("it is JSON");
        assert_eq!(said.matches("medium is enough").count(), 1, "{said}");
        if screen == "pinned" {
            assert!(shown.contains("✗ no, nothing changes"), "{shown}");
            assert!(shown.contains("› medium is enough"), "{shown}");
        }
    }
}

/// A message typed ahead of the answer to `/model` was meant for the model
/// it names. When the chat does not move it is not sent, and is one key
/// away for the person to send.
#[tokio::test]
async fn a_message_typed_behind_a_move_that_is_not_made_is_not_sent() {
    let server = MockServer::start(vec![Round::text("sent by hand")]).await;
    let dir = project(&server);
    let drawn = at_a_prompt(
        chat(dir.path()),
        &[
            (
                &[PROMPT],
                Then::Press(b"/model mistyped\rfor the other one\r"),
            ),
            (
                &["Nothing was changed.", "not sent, the chat is on local"],
                Then::Press(b"\x1b[A"),
            ),
            (&["for the other one"], Then::Press(b"\r")),
            (&["sent by hand", PROMPT], LEAVE),
        ],
    )
    .await;
    let requests = server.requests();
    assert_eq!(requests.len(), 1, "{drawn}");
    let sent = requests[0]["messages"].to_string();
    assert_eq!(sent.matches("for the other one").count(), 1, "{sent}");
}

/// Enter before the prompt is back arrives as a line break. It sends the
/// message all the same, and the one behind it waits for the person's key.
#[tokio::test]
async fn a_message_typed_while_the_model_answers_is_sent() {
    let slow = Round::text_by_word("one two three four").paced(Duration::from_millis(300));
    let server = MockServer::start(vec![
        slow,
        Round::text("to the second"),
        Round::text("to the third"),
    ])
    .await;
    let dir = project(&server);
    let drawn = at_a_prompt(
        chat(dir.path()),
        &[
            (&[PROMPT], Then::Press(b"first\r")),
            (&["one"], Then::Press(b"second\rthird\r")),
            (&["to the second", PROMPT, "third"], Then::Press(b"\r")),
            (&["to the third", PROMPT], LEAVE),
        ],
    )
    .await;
    let requests = server.requests();
    assert_eq!(requests.len(), 3, "{drawn}");
    let said: Vec<_> = requests
        .iter()
        .map(|request| {
            let messages = request["messages"].as_array().expect("messages");
            messages.last().expect("one")["content"].clone()
        })
        .collect();
    assert_eq!(said, ["first", "second", "third"], "{drawn}");
}

/// Two lines, as a terminal hands on what is pasted.
const PASTED: &[u8] = b"\x1b[200~line a\rline b\r\x1b[201~";

/// A paste is not sent line by line, whenever it arrives.
#[tokio::test]
async fn a_paste_while_the_model_answers_stays_whole_and_waits() {
    let slow = Round::text_by_word("one two three four").paced(Duration::from_millis(300));
    let server = MockServer::start(vec![slow, Round::text("to the paste")]).await;
    let dir = project(&server);
    let drawn = at_a_prompt(
        chat(dir.path()),
        &[
            (&[PROMPT], Then::Press(b"first\r")),
            (&["one"], Then::Press(PASTED)),
            (&["four", PROMPT, "line b"], Then::Press(b"\r")),
            (&["to the paste", PROMPT], LEAVE),
        ],
    )
    .await;
    let requests = server.requests();
    assert_eq!(requests.len(), 2, "{drawn}");
    let messages = requests[1]["messages"].as_array().expect("messages");
    let said = &messages.last().expect("one")["content"];
    assert_eq!(said, "line a\nline b", "{drawn}");
    let asked_for = drawn.rfind("\x1b[?2004h").expect("asked for");
    assert!(drawn[asked_for..].contains("\x1b[?2004l"), "{drawn}");
}

/// A letter in a paste is not the person's answer, and neither is its line
/// break. The question goes on waiting, and takes a paste as their words.
#[tokio::test]
async fn a_pasted_yes_does_not_allow_a_call() {
    let write = json!({ "path": "made.txt", "content": "made" });
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "write_file", write),
        Round::text("As you say."),
    ])
    .await;
    let dir = project(&server);
    let drawn = at_a_prompt(
        chat(dir.path()),
        &[
            (&[PROMPT], Then::Enter("make a file")),
            (
                &["Allow write_file?", "say why"],
                Then::Press(b"\x1b[200~y\ra\r\x1b[201~\t"),
            ),
            (
                &["do instead?"],
                Then::Press(b"\x1b[200~use\ranother\r\x1b[201~"),
            ),
            (&["use another"], Then::Press(b" name\r")),
            (&["As you say.", PROMPT], LEAVE),
        ],
    )
    .await;
    assert!(!dir.path().join("made.txt").exists(), "{drawn}");
    let requests = server.requests();
    assert_eq!(requests.len(), 2, "{drawn}");
    let sent = requests[1]["messages"].to_string();
    assert!(sent.contains("use another  name"), "{sent}");
}
