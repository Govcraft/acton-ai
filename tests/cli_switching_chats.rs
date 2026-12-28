//! `/sessions` and `/new` through the real binary on a real terminal: the
//! person changes to another chat without leaving the program.
#![cfg(target_os = "linux")]
mod mock_llm;
mod terminal;

use acton_ai::clock::EventTime;
use acton_ai::memory::persistence::{
    connect, create_heartbeat_entry, create_session, update_session_settings,
};
use acton_ai::memory::{
    ClaimSession, InitMemoryStore, MemoryStore, PersistenceConfig, SessionClaim,
};
use acton_ai::prelude::*;
use mock_llm::{MockServer, Round};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tempfile::TempDir;
use terminal::{at_a_prompt, on_a_terminal, words, Then};

const CTRL_D: Then = Then::Press(b"\x04");
const ENTER: Then = Then::Press(b"\r");
const ESC: Then = Then::Press(b"\x1b");
const UP: Then = Then::Press(b"\x1b[A");

/// A provider that is somewhere else. Nothing is ever sent to it.
const FAR: &str = "\n[providers.far]\ntype = \"openai-compatible\"\nmodel = \"far-model\"\n\
                   base_url = \"http://far.example.com/v1\"\napi_key = \"not-a-key\"\n";

/// The folder the chats are in, and what removes it. A new chat of the
/// project is called after it.
fn project(server: &MockServer) -> (TempDir, PathBuf) {
    let scratch = tempfile::tempdir().expect("a temp dir");
    let dir = scratch.path().join("shop");
    std::fs::create_dir(&dir).expect("the folder is made");
    configure(server, &dir, "local", "");
    (scratch, dir)
}

fn configure(server: &MockServer, dir: &Path, default: &str, more: &str) {
    let config = format!(
        "default_provider = \"{default}\"\n{}{more}\n[persistence]\ndb_path = \"chats.db\"\n",
        server.provider_toml("local", "scripted")
    );
    std::fs::write(dir.join("acton-ai.toml"), config).expect("config is written");
}

fn chat(dir: &Path, screen: &str, session: &str) -> tokio::process::Command {
    let mut command = acton(dir, &["chat", "--create", "--session", session]);
    command.env("ACTON_AI_CHAT_UI", screen);
    command
}

fn acton(dir: &Path, args: &[&str]) -> tokio::process::Command {
    let mut command = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"));
    command
        .current_dir(dir)
        .arg("--config")
        .arg(dir.join("acton-ai.toml"))
        .args(args)
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .env("TERM", "xterm")
        .kill_on_drop(true);
    command
}

/// What was said in the request that was sent `at` that place.
fn sent(server: &MockServer, at: usize) -> String {
    server.requests()[at]["messages"].to_string()
}

#[tokio::test]
async fn a_chat_goes_on_where_it_was_left_with_what_was_chosen_for_it() {
    let server = MockServer::start(vec![
        Round::text("First answer."),
        Round::text("Answer elsewhere."),
        Round::text("Second answer."),
    ])
    .await;
    let (_scratch, dir) = project(&server);
    let drawn = on_a_terminal(
        chat(&dir, "pinned", "saved"),
        &[
            (&["Message the model"], Then::Enter("the first question")),
            (
                &["First answer.", "recorded"],
                Then::Enter("/settings temperature 0.3 --session"),
            ),
            (&["0.3"], Then::Enter("/settings approval deny --session")),
            (&["refuses changes"], Then::Enter("/new")),
            (&["shop · scripted"], Then::Enter("something else")),
            (&["Answer elsewhere."], Then::Enter("/sessions")),
            (
                &["Chats of", "session list"],
                // Typing finds it by what was said in it.
                Then::Press(b"first question"),
            ),
            (&["enter opens it"], ENTER),
            (&["resumed"], Then::Enter("the second question")),
            (&["Second answer."], CTRL_D),
        ],
    )
    .await;
    let shown = words(&drawn);
    assert_eq!(server.requests().len(), 3, "{shown}");

    // The new chat knows nothing of the one before it, and has none of its
    // settings.
    let elsewhere = sent(&server, 1);
    assert!(!elsewhere.contains("the first question"), "{elsewhere}");
    assert!(server.requests()[1].get("temperature").is_none());
    let (_, after) = shown.rsplit_once("Answer elsewhere.").expect("it came");
    assert!(after.contains("asks before changes"), "{after}");
    assert!(!after.contains("refuses changes"), "{after}");

    let back = sent(&server, 2);
    assert!(back.contains("First answer."), "{back}");
    assert!(!back.contains("something else"), "{back}");
    assert_eq!(server.requests()[2]["temperature"].to_string(), "0.3");
}

#[tokio::test]
async fn what_leaving_cuts_short_is_said_first_and_nothing_typed_is_lost() {
    let words_of_it = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda omega";
    let server = MockServer::start(vec![
        Round::text_by_word(words_of_it).paced(Duration::from_millis(1500))
    ])
    .await;
    let (_scratch, dir) = project(&server);
    let drawn = on_a_terminal(
        chat(&dir, "pinned", "saved"),
        &[
            (&["Message the model"], Then::Enter("count for me")),
            (&["alpha"], Then::Enter("and backwards")),
            (&["queued ·"], Then::Enter("/new")),
            (&["Leave saved?", "still working", "1 message"], ESC),
            (&["beta"], Then::Enter("/new")),
            (&["gamma"], ENTER),
            (&["shop · scripted"], Then::Enter("/sessions saved")),
            (&["resumed", "count for me"], UP),
            // It is in the box again. Ctrl+C takes it out.
            (&["and backwards"], Then::Press(b"\x03")),
            (&["and backwards"], CTRL_D),
        ],
    )
    .await;
    let shown = words(&drawn);
    assert!(!shown.contains("omega"), "the turn was stopped: {shown}");
    let (_, after) = shown.rsplit_once("resumed").expect("it was opened again");
    assert!(after.contains("and backwards"), "{after}");
    assert_eq!(server.requests().len(), 1, "what waited was not sent");
}

#[tokio::test]
async fn a_chat_that_is_open_elsewhere_leaves_the_person_where_they_are() {
    let server = MockServer::start(vec![Round::text("Still here.")]).await;
    let (_scratch, dir) = project(&server);
    // It is made, and then held by another program.
    on_a_terminal(
        chat(&dir, "pinned", "taken"),
        &[(&["Message the model"], CTRL_D)],
    )
    .await;
    let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let store = MemoryStore::spawn(&mut runtime).await;
    let database = dir.join("chats.db");
    let config = PersistenceConfig::new(database.to_string_lossy());
    let opened = store.ask(InitMemoryStore { config }).await;
    opened.expect("it answers").result.expect("it opens");
    let name = "taken".to_string();
    let claimed = store.ask(ClaimSession { name }).await;
    let claimed = claimed.expect("it answers").result.expect("it is ready");
    assert!(matches!(claimed, SessionClaim::Held), "{claimed:?}");

    let drawn = on_a_terminal(
        chat(&dir, "pinned", "saved"),
        &[
            (&["Message the model"], Then::Enter("/sessions taken")),
            (&["open in another terminal"], Then::Enter("are you there?")),
            (&["Still here."], CTRL_D),
        ],
    )
    .await;
    assert_eq!(server.requests().len(), 1, "{}", words(&drawn));
    runtime.shutdown_all().await.expect("a clean shutdown");
}

#[tokio::test]
async fn a_chat_that_would_go_to_somebody_new_is_asked_about() {
    let server = MockServer::start(vec![Round::text("Near answer.")]).await;
    let (_scratch, dir) = project(&server);
    on_a_terminal(
        chat(&dir, "pinned", "saved"),
        &[
            (&["Message the model"], Then::Enter("a secret")),
            (&["Near answer.", "recorded"], CTRL_D),
        ],
    )
    .await;
    // Another provider answers by now, in a chat that has none of its own.
    as_0_44_left_it(&dir).await;
    configure(&server, &dir, "far", FAR);
    let drawn = at_a_prompt(
        chat(&dir, "pinned", "other"),
        &[
            (&["Message the model"], Then::Enter("/sessions saved")),
            (
                &["was last answered on this machine", "far.example.com"],
                ESC,
            ),
            // The question is gone. It takes the keys as long as it is there.
            (&["Message the model"], Then::Enter("/sessions saved ")),
            (&["enter opens it"], ENTER),
            (&["resumed", "Near answer."], CTRL_D),
        ],
    )
    .await;
    let shown = words(&drawn);
    assert!(shown.contains("resumed"), "{shown}");
    assert_eq!(server.requests().len(), 1, "opening it sends nothing");
}

/// A provider that is the same server under another name.
fn second(server: &MockServer, more: &str) -> String {
    let second = server.provider_toml("second", "larger");
    format!("\n{second}{more}")
}

#[tokio::test]
async fn a_new_chat_is_on_the_default_that_was_saved_meanwhile() {
    let server = MockServer::start(vec![
        Round::text("First answer."),
        Round::text("Second answer."),
    ])
    .await;
    let (_scratch, dir) = project(&server);
    configure(&server, &dir, "local", &second(&server, ""));
    let drawn = on_a_terminal(
        chat(&dir, "pinned", "saved"),
        &[
            (&["Message the model"], Then::Enter("one")),
            (
                &["First answer.", "recorded"],
                Then::Enter("/model second --save"),
            ),
            (&["saved · larger"], Then::Enter("/new")),
            (&["shop · larger"], Then::Enter("two")),
            (&["Second answer."], Then::Enter("/settings session")),
            (&["you changed to it"], ESC),
            (&["you changed to it"], CTRL_D),
        ],
    )
    .await;
    let requests = server.requests();
    assert_eq!(requests.len(), 2, "{}", words(&drawn));
    assert_eq!(requests[0]["model"], "scripted");
    assert_eq!(requests[1]["model"], "larger");
}

/// The chat they want opens and reads, and what it needs besides cannot be
/// made. The one they were in is closed by then, and is opened again.
#[tokio::test]
async fn a_change_that_fails_halfway_puts_the_person_back() {
    let server = MockServer::start(vec![
        Round::text("From the larger."),
        Round::text("Still here."),
    ])
    .await;
    let (_scratch, dir) = project(&server);
    // Only a chat with the second model has room for the project's memory.
    let providers = second(&server, "context_window_tokens = 64000\n");
    configure(&server, &dir, "local", &providers);
    let config = std::fs::read_to_string(dir.join("acton-ai.toml")).expect("it reads");
    let config = config
        .replace(
            "model = \"scripted\"\n",
            "model = \"scripted\"\ncontext_window_tokens = 7000\n",
        )
        .replace(
            "[persistence]\n",
            "[persistence]\nmemory_path = \"facts.db\"\n",
        );
    std::fs::write(dir.join("acton-ai.toml"), config).expect("config is written");
    on_a_terminal(
        chat(&dir, "pinned", "roomy"),
        &[
            (&["Message the model"], Then::Enter("/model second")),
            (&["roomy · larger"], Then::Enter("one")),
            (&["From the larger.", "recorded"], CTRL_D),
        ],
    )
    .await;
    // Nothing can be kept in a folder.
    std::fs::create_dir(dir.join("facts.db")).expect("it is made");
    let drawn = on_a_terminal(
        chat(&dir, "pinned", "saved"),
        &[
            (&["Message the model"], Then::Enter("/sessions roomy")),
            (&["You are still in 'saved'"], Then::Enter("hello?")),
            (&["Still here."], CTRL_D),
        ],
    )
    .await;
    let requests = server.requests();
    assert_eq!(requests.len(), 2, "{}", words(&drawn));
    assert_eq!(requests[1]["model"], "scripted");
}

#[tokio::test]
async fn the_line_prompt_lists_the_chats_and_changes_to_one() {
    let server = MockServer::start(vec![
        Round::text("First answer."),
        Round::text("Answer elsewhere."),
        Round::text("Second answer."),
    ])
    .await;
    let (_scratch, dir) = project(&server);
    let drawn = at_a_prompt(
        chat(&dir, "classic", "saved"),
        &[
            (&["You"], Then::Enter("the first question")),
            (&["First answer.", "You"], Then::Enter("/new")),
            (&["created", "You"], Then::Enter("something else")),
            (&["Answer elsewhere.", "You"], Then::Enter("/sessions nope")),
            (&["no chat 'nope'", "You"], Then::Enter("/sessions")),
            (
                &["Chats of", "saved", "You"],
                Then::Enter("/sessions saved"),
            ),
            (&["resumed", "You"], Then::Enter("the second question")),
            (&["Second answer.", "You"], CTRL_D),
        ],
    )
    .await;
    assert_eq!(server.requests().len(), 3, "{}", words(&drawn));
    assert!(!sent(&server, 1).contains("the first question"));
    let back = sent(&server, 2);
    assert!(back.contains("First answer."), "{back}");
    assert!(!back.contains("something else"), "{back}");
}

/// Leaves the chat "saved" as 0.44 did, which kept no model with a chat.
async fn as_0_44_left_it(dir: &Path) {
    keep_with_the_chat(dir, None).await;
}

/// Has the chat "saved" keep these settings.
async fn keep_with_the_chat(dir: &Path, settings: Option<&str>) {
    let database = PersistenceConfig::new(dir.join("chats.db").to_string_lossy());
    let (_db, conn) = connect(&database).await.expect("it opens");
    let kept = update_session_settings(&conn, "saved", settings).await;
    kept.expect("the chat is there");
}

/// Has the chat "saved" answered on this machine, and then another provider
/// take the place of the one that did.
async fn moved_away(server: &MockServer) -> (TempDir, PathBuf) {
    let (scratch, dir) = project(server);
    on_a_terminal(
        chat(&dir, "pinned", "saved"),
        &[
            (&["Message the model"], Then::Enter("a secret")),
            (&["Near answer.", "recorded"], CTRL_D),
        ],
    )
    .await;
    as_0_44_left_it(&dir).await;
    configure(server, &dir, "far", FAR);
    (scratch, dir)
}

#[tokio::test]
async fn at_the_start_the_person_says_whether_a_chat_may_go_to_somebody_new() {
    let server = MockServer::start(vec![Round::text("Near answer.")]).await;
    let (_scratch, dir) = moved_away(&server).await;
    let drawn = on_a_terminal(
        chat(&dir, "pinned", "saved"),
        &[(
            &["far.example.com (far-model)", "Open it? [y/N]"],
            Then::Enter(""),
        )],
    )
    .await;
    let shown = words(&drawn);
    assert!(
        shown.contains("saved was last answered on this machine."),
        "{shown}"
    );
    assert!(shown.contains("Nothing was sent."), "{shown}");
    assert!(!shown.contains("Message the model"), "{shown}");

    let drawn = on_a_terminal(
        chat(&dir, "pinned", "saved"),
        &[
            (&["Open it? [y/N]"], Then::Enter("y")),
            (&["resumed", "Message the model"], CTRL_D),
        ],
    )
    .await;
    assert!(words(&drawn).contains("Near answer."));
    assert_eq!(server.requests().len(), 1);
}

/// The model a chat was moved to is gone, and what answers now is somewhere
/// else. A yes is kept with the chat, so it is asked once.
#[tokio::test]
async fn a_yes_to_what_stands_in_for_a_model_that_is_gone_is_asked_for_once() {
    let server = MockServer::start(vec![Round::text("Near answer.")]).await;
    let (_scratch, dir) = project(&server);
    let second = format!("\n{}", server.provider_toml("second", "other"));
    configure(&server, &dir, "local", &second);
    on_a_terminal(
        chat(&dir, "pinned", "saved"),
        &[
            (&["Message the model"], Then::Enter("/model second")),
            (&["local → second"], Then::Enter("a secret")),
            (&["Near answer.", "recorded"], CTRL_D),
        ],
    )
    .await;
    configure(&server, &dir, "far", FAR);

    let mut alone = chat(&dir, "pinned", "saved");
    alone
        .args(["-m", "and more"])
        .stdin(std::process::Stdio::null());
    let refused = alone.output().await.expect("it runs");
    assert_eq!(refused.status.code(), Some(4));
    let why = String::from_utf8_lossy(&refused.stderr);
    for wanted in ["'second'", "far.example.com", "--provider NAME"] {
        assert!(why.contains(wanted), "{wanted}: {why}");
    }

    let drawn = on_a_terminal(
        chat(&dir, "pinned", "saved"),
        &[
            (
                &[
                    "was on 'second', which is not there any more",
                    "Open it? [y/N]",
                ],
                Then::Enter("y"),
            ),
            (&["Message the model"], CTRL_D),
        ],
    )
    .await;
    // A long line is broken between words.
    let shown = words(&drawn);
    let shown = shown.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(shown.contains("It is on 'far' now."), "{shown}");

    // The next default is not the chat's either.
    configure(&server, &dir, "local", FAR);
    let drawn = on_a_terminal(
        chat(&dir, "pinned", "saved"),
        &[(&["Message the model"], CTRL_D)],
    )
    .await;
    let shown = words(&drawn);
    assert!(!shown.contains("Open it?"), "{shown}");
    assert!(
        shown.contains("This session is on 'far' (far-model)"),
        "{shown}"
    );
    assert_eq!(server.requests().len(), 1);
}

#[tokio::test]
async fn a_single_message_does_not_take_a_chat_to_somebody_new() {
    let server = MockServer::start(vec![
        Round::text("Near answer."),
        Round::text("Near again."),
    ])
    .await;
    let (_scratch, dir) = moved_away(&server).await;
    let send = |more: &[&str]| {
        let mut command = chat(&dir, "pinned", "saved");
        command.args(["-m", "and more"]).args(more);
        command.stdin(std::process::Stdio::null());
        command
    };
    let refused = send(&[]).output().await.expect("it runs");
    assert_eq!(refused.status.code(), Some(4));
    let why = String::from_utf8_lossy(&refused.stderr);
    for wanted in ["this machine", "far.example.com", "--provider NAME"] {
        assert!(why.contains(wanted), "{wanted}: {why}");
    }
    assert_eq!(server.requests().len(), 1);

    // Naming a provider is a yes.
    let sent = send(&["--provider", "local"]).output().await;
    let sent = sent.expect("it runs");
    assert!(sent.status.success(), "{sent:?}");
    assert_eq!(server.requests().len(), 2);
}

#[tokio::test]
async fn a_job_kept_in_a_chat_does_not_open_the_way_to_somebody_new() {
    let server =
        MockServer::start(vec![Round::text("Near answer."), Round::text("Job done.")]).await;
    let (_scratch, dir) = moved_away(&server).await;
    let job = "\n[jobs.tidy]\nsystem_prompt = \"Tidy.\"\nmessage_template = \"Go.\"\ntools = []\n";
    configure(&server, &dir, "far", &format!("{FAR}{job}"));
    // The job's exchange does not say where it went.
    let run = [
        "--provider",
        "local",
        "run-job",
        "tidy",
        "--session",
        "saved",
    ];
    let mut run = acton(&dir, &run);
    let ran = run.stdin(std::process::Stdio::null()).output().await;
    let ran = ran.expect("it runs");
    assert!(ran.status.success(), "{ran:?}");

    let mut send = chat(&dir, "pinned", "saved");
    send.args(["-m", "and more"]);
    let refused = send.stdin(std::process::Stdio::null()).output().await;
    let refused = refused.expect("it runs");
    let why = String::from_utf8_lossy(&refused.stderr);
    assert_eq!(refused.status.code(), Some(4), "{why}");
    for wanted in ["this machine", "far.example.com", "Nothing was sent"] {
        assert!(why.contains(wanted), "{wanted}: {why}");
    }
}

#[tokio::test]
async fn a_heartbeat_does_not_take_a_chat_to_somebody_new() {
    let server = MockServer::start(vec![
        Round::text("Near answer."),
        Round::text("All is well."),
    ])
    .await;
    let (_scratch, dir) = moved_away(&server).await;
    let database = PersistenceConfig::new(dir.join("chats.db").to_string_lossy());
    let (_db, conn) = connect(&database).await.expect("it opens");
    let agent = acton_ai::types::AgentId::new();
    let made = create_session(&conn, "empty", &agent, None, None).await;
    made.expect("a session with nothing in it");
    let due = EventTime::parse_rfc3339("2026-01-01T00:00:00Z").expect("a time");
    for session in ["saved", "empty"] {
        let entry = create_heartbeat_entry(&conn, session, "Look", Some("daily"), None, due);
        entry.await.expect("an entry");
    }
    let beat = |args: &'static [&'static str]| {
        let dir = dir.clone();
        async move {
            let ran = acton(&dir, args).output().await.expect("it runs");
            let report: serde_json::Value = serde_json::from_slice(&ran.stdout).expect("a report");
            let of = |session: &str| {
                let results = report["results"].as_array().expect("a list");
                let one = results.iter().find(|one| one["session_name"] == session);
                one.map(|one| one["error"].as_str().unwrap_or("none").to_string())
            };
            (of("saved"), of("empty"))
        }
    };

    let (saved, empty) = beat(&["heartbeat"]).await;
    let saved = saved.expect("it was due");
    for wanted in [
        "this machine",
        "far.example.com",
        "Nothing was sent",
        "--provider",
    ] {
        assert!(saved.contains(wanted), "{wanted}: {saved}");
    }
    // The other goes on: it has nothing to take anywhere, and only fails to
    // reach a service that is not there.
    let empty = empty.expect("it was due");
    assert!(!empty.contains("Nothing was sent"), "{empty}");
    assert_eq!(server.requests().len(), 1);

    // Naming a provider is a yes.
    let (saved, _) = beat(&["--provider", "local", "heartbeat", "--session", "saved"]).await;
    assert_eq!(saved.as_deref(), Some("none"));
    assert_eq!(server.requests().len(), 2);
}

#[tokio::test]
async fn a_message_of_another_chat_is_found_by_its_letters_and_sent_on_a_second_enter() {
    let server = MockServer::start(vec![
        Round::text("First answer."),
        Round::text("Answer elsewhere."),
    ])
    .await;
    let (_scratch, dir) = project(&server);
    let drawn = on_a_terminal(
        chat(&dir, "pinned", "saved"),
        &[
            (&["Message the model"], Then::Enter("ship the blue boat")),
            (&["First answer.", "recorded"], Then::Enter("/new")),
            (&["shop · scripted"], Then::Press(b"\x12")),
            (&["Type some letters"], Then::Press(b"BLUE")),
            (&["from saved"], ENTER),
            // It stands in the box now, and nothing was sent.
            (&["from saved"], ENTER),
            (&["Answer elsewhere."], CTRL_D),
        ],
    )
    .await;
    assert_eq!(server.requests().len(), 2, "{}", words(&drawn));
    assert!(sent(&server, 1).contains("ship the blue boat"));
    assert!(!sent(&server, 1).contains("First answer."));
}

/// A chat from before anything typed was kept, or one that was only used
/// with `chat -m`: what was sent in it is found all the same.
#[tokio::test]
async fn a_message_of_a_chat_with_nothing_typed_in_it_is_found() {
    let server = MockServer::start(vec![
        Round::text("First answer."),
        Round::text("Answer again."),
    ])
    .await;
    let (_scratch, dir) = project(&server);
    let args = [
        "chat",
        "-m",
        "ship the blue boat",
        "--create",
        "--session",
        "saved",
    ];
    let said = acton(&dir, &args).output().await.expect("it runs");
    assert!(said.status.success(), "{said:?}");
    let drawn = on_a_terminal(
        chat(&dir, "pinned", "saved"),
        &[
            (&["Message the model"], Then::Press(b"\x12")),
            (&["Type some letters"], Then::Press(b"BLUE")),
            (&["enter takes it"], ENTER),
            (&["boat"], ENTER),
            (&["Answer again."], CTRL_D),
        ],
    )
    .await;
    assert_eq!(server.requests().len(), 2, "{}", words(&drawn));
    assert_eq!(sent(&server, 1).matches("ship the blue boat").count(), 2);
}

#[tokio::test]
async fn the_bottom_row_names_the_provider_when_two_serve_the_same_model() {
    let server = MockServer::start(Vec::new()).await;
    let (_scratch, dir) = project(&server);
    let twin = format!("\n{}", server.provider_toml("twin", "scripted"));
    configure(&server, &dir, "local", &twin);
    let drawn = on_a_terminal(
        chat(&dir, "pinned", "saved"),
        &[
            (&["scripted from local"], Then::Enter("/model twin")),
            (&["scripted from twin"], CTRL_D),
        ],
    )
    .await;
    assert!(words(&drawn).contains("from twin"));
}

/// A chat was moved to a further model that nobody saved, and that model is
/// what its provider answers with by now. It is there, and it was agreed to.
#[tokio::test]
async fn a_chat_finds_its_model_when_that_became_its_providers_own() {
    let rounds = ["Near answer.", "Second answer."].map(Round::text);
    let server = MockServer::start(rounds.to_vec()).await;
    let (_scratch, dir) = project(&server);
    let providers = format!("\n{}{FAR}", server.provider_toml("second", "huge"));
    configure(&server, &dir, "local", &providers);
    on_a_terminal(
        chat(&dir, "pinned", "saved"),
        &[
            (&["Message the model"], Then::Enter("a secret")),
            (&["Near answer.", "recorded"], CTRL_D),
        ],
    )
    .await;

    keep_with_the_chat(&dir, Some(r#"{"provider":"second/huge"}"#)).await;
    let drawn = on_a_terminal(
        chat(&dir, "pinned", "saved"),
        &[
            (
                &["This session is on 'second' (huge)", "Message the model"],
                Then::Enter("and more"),
            ),
            (&["Second answer.", "recorded"], CTRL_D),
        ],
    )
    .await;
    let shown = words(&drawn);
    assert!(!shown.contains("This session was on"), "{shown}");
    assert_eq!(server.requests()[1]["model"], "huge");

    let far = r#"{"provider":"far/far-model","provider_hosted_at":"far.example.com"}"#;
    keep_with_the_chat(&dir, Some(far)).await;
    let drawn = on_a_terminal(
        chat(&dir, "pinned", "saved"),
        &[(
            &["This session is on 'far' (far-model)", "Message the model"],
            CTRL_D,
        )],
    )
    .await;
    assert!(!words(&drawn).contains("Open it?"));
    assert_eq!(server.requests().len(), 2);
}
