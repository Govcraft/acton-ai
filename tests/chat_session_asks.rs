//! What an open chat asks its person before a tool runs, as an application
//! outside the CLI sees it.

mod mock_llm;

use std::time::Duration;

use acton_ai::approval::desk::{Answer, Approvals};
use acton_ai::config::ActonAIConfig;
use acton_ai::memory::{InitMemoryStore, MemoryStore, PersistenceConfig};
use acton_ai::policy::Refused;
use acton_ai::prelude::*;
use acton_ai::safe_defaults::SafeDefaults;
use acton_ai::session::asked::{AnswerCall, AskedCall};
use acton_ai::session::chat::{Stop, Submit, CLOSE_LIMIT};
use acton_ai::session::note::{Consent, Ending};
use acton_ai::session::open::OpenChat;
use acton_ai::session::row::{Answer as Answered, Question, What};
use acton_ai::session::sessions::{OpenSession, Session, Sessions};
use acton_ai::session::view::View;
use mock_llm::{provider_toml, MockServer, Round};
use serde_json::json;
use tokio::time::timeout;

/// Long enough for anything that is going to happen.
const PATIENCE: Duration = Duration::from_secs(30);

/// A runtime that asks before a tool changes anything.
struct App {
    ai: ActonAI,
    store: ActorHandle,
    sessions: ActorHandle,
    server: MockServer,
    _dir: tempfile::TempDir,
}

impl App {
    async fn new(script: Vec<Round>) -> Self {
        acton_ai::tools::sandbox::process::runner::run_if_sandbox_child();
        let server = MockServer::start(script).await;
        let config: ActonAIConfig =
            toml::from_str(&provider_toml("local", &server, "small")).expect("it parses");
        let dir = tempfile::tempdir().expect("a folder");
        let defaults = SafeDefaults::new(dir.path()).ask_through(&Approvals::as_configured());
        let ai = ActonAI::builder()
            .app_name("chat-session-asks")
            .with_safe_defaults(config, defaults)
            .expect("the defaults apply")
            .launch()
            .await
            .expect("it launches");
        let store = MemoryStore::spawn(&mut ai.runtime().clone()).await;
        let path = dir.path().join("sessions.db");
        let config = PersistenceConfig::new(path.to_string_lossy());
        let ready = store.ask(InitMemoryStore { config }).await;
        ready.expect("it answers").result.expect("it opens");
        let sessions = Sessions::start(&ai).await;
        Self {
            ai,
            store,
            sessions,
            server,
            _dir: dir,
        }
    }

    /// Opens a chat whose model can call `change`.
    async fn open(&self, name: &str) -> Session {
        let opened = OpenChat::named(name).or_create().ask(&self.store).await;
        let opened = opened.expect("it opens");
        let conversation = opened
            .conversation(&self.ai)
            .with_tool(change(), |_| async { Ok(json!("changed")) })
            .expect("the name is free")
            .build()
            .await;
        let rows = opened.rows(&self.store).await.expect("it is read");
        OpenSession::new(&self.ai, &conversation)
            .saved_as(&opened, &self.store)
            .with_rows(rows)
            .ask(&self.sessions)
            .await
            .expect("the session starts")
    }

    fn last_request(&self) -> String {
        let requests = self.server.requests();
        requests.last().map(ToString::to_string).unwrap_or_default()
    }
}

fn change() -> ToolDefinition {
    ToolDefinition {
        name: "change".to_string(),
        description: "For this test".to_string(),
        input_schema: json!({"type": "object", "properties": {"to": {"type": "string"}}}),
        idempotent: false,
        parallel: false,
    }
}

fn calls(id: &str, to: &str) -> Round {
    Round::tool_call(id, "change", json!({ "to": to }))
}

async fn say(session: &Session, text: &str) {
    let chat = session.running().await.expect("it runs");
    let submitted = chat.ask(Submit::new(Question::new(text))).await;
    assert_eq!(submitted.expect("it answers").refused, None);
}

async fn once(session: &Session, wanted: impl Fn(&View) -> bool + Sync) -> View {
    let mut watch = session.watch();
    let seen = timeout(PATIENCE, watch.wait_for(|view| wanted(view))).await;
    match seen {
        Ok(view) => view.expect("the session is there").clone(),
        Err(_) => panic!("it did not come to that: {:#?}", session.view()),
    }
}

/// The question that is open next.
async fn asked(session: &Session) -> AskedCall {
    let view = once(session, |view| !view.asked_calls.is_empty()).await;
    assert_eq!(view.asked_calls.len(), 1);
    view.asked_calls[0].clone()
}

/// Whether the answer was taken.
async fn answer(session: &Session, answer: AnswerCall) -> bool {
    let chat = session.running().await.expect("it runs");
    chat.ask(answer).await.expect("it answers").taken
}

/// The answer that ends the chat, once there are so many rows and all are
/// saved.
async fn answered(session: &Session, rows: usize) -> Answered {
    let there = |view: &View| view.rows.len() == rows && view.unsaved.rows.is_empty();
    last_answer(&once(session, there).await)
}

fn last_answer(view: &View) -> Answered {
    match view.rows.last().map(|row| &row.what) {
        Some(What::Answer(answer)) => (**answer).clone(),
        other => panic!("no answer: {other:?}"),
    }
}

#[tokio::test]
async fn a_call_waits_for_a_yes_and_the_first_answer_counts() {
    let script = vec![
        calls("call_1", "blue"),
        Round::text("It is blue."),
        calls("call_2", "red"),
        Round::text("It is red."),
    ];
    let app = App::new(script).await;
    let session = app.open("main").await;
    let (_window, other) = (session.attend().await, session.attend().await);
    say(&session, "make it blue").await;

    let open = asked(&session).await;
    // It is one of the calls the running answer shows.
    let started = |view: &View| {
        view.turn
            .as_ref()
            .is_some_and(|turn| !turn.tools.is_empty())
    };
    let shown = once(&session, started).await.turn.expect("it runs").tools[0]
        .call
        .clone();
    assert_eq!((open.tool.as_str(), &open.call), ("change", &shown));
    assert_eq!(*open.arguments, json!({"to": "blue"}));
    assert_eq!(open.agent, None);
    // It stays open: there is somebody else.
    drop(other);
    let ticket = open.ticket;
    assert!(answer(&session, AnswerCall::new(ticket, Answer::Always)).await);
    assert!(!answer(&session, AnswerCall::new(ticket, Answer::No)).await);
    let first = answered(&session, 2).await;
    assert_eq!(first.ending, Ending::Complete);
    assert_eq!(first.tools[0].consent, Consent::AlwaysAllowed);
    assert!(first.tools[0].result.as_ref().expect("it ran").success);

    // "Always" covers the next one, and nobody is asked.
    say(&session, "now red").await;
    let second = answered(&session, 4).await;
    assert_eq!(second.tools[0].consent, Consent::AlwaysAllowed);

    session.close(CLOSE_LIMIT).await;
    let again = app.open("main").await;
    assert_eq!(last_answer(&again.view()).tools, second.tools);
}

#[tokio::test]
async fn a_no_reaches_the_model_with_the_persons_words() {
    let app = App::new(vec![calls("call_1", "blue"), Round::text("Green, then.")]).await;
    let session = app.open("main").await;
    let _here = session.attend().await;
    say(&session, "change it").await;

    let ticket = asked(&session).await.ticket;
    let no = AnswerCall::new(ticket, Answer::No).saying("not blue, green");
    assert!(answer(&session, no).await);

    let last = answered(&session, 2).await;
    assert_eq!(last.tools[0].consent, Consent::Declined);
    let words = Some("not blue, green".to_string());
    assert_eq!(last.tools[0].refused, Some(Refused::Declined { words }));
    assert!(app.last_request().contains("not blue, green"));
}

#[tokio::test]
async fn nobody_is_asked_when_nobody_is_there() {
    let script = vec![
        calls("call_1", "blue"),
        Round::text("I could not."),
        calls("call_2", "red"),
        Round::text("Nor this."),
    ];
    let app = App::new(script).await;
    let session = app.open("main").await;

    // There never was anybody.
    say(&session, "change it").await;
    let first = answered(&session, 2).await;
    assert_eq!(first.text.as_ref(), "I could not.");
    assert_eq!(first.tools[0].consent, Consent::Unanswered);

    // They leave with the question open.
    let here = session.attend().await;
    say(&session, "again").await;
    asked(&session).await;
    drop(here);
    let second = answered(&session, 4).await;
    assert_eq!(second.text.as_ref(), "Nor this.");
    assert_eq!(second.tools[0].consent, Consent::Unanswered);
    assert!(!second.tools[0].result.as_ref().expect("a refusal").success);
}

#[tokio::test]
async fn a_stop_takes_the_question_away_and_the_next_one_comes() {
    let script = vec![
        calls("call_1", "blue"),
        calls("call_2", "red"),
        Round::text("It is red."),
    ];
    let app = App::new(script).await;
    let session = app.open("main").await;
    let _here = session.attend().await;
    say(&session, "change it").await;
    let ticket = asked(&session).await.ticket;

    let row = session.view().turn.expect("it runs").row;
    let chat = session.running().await.expect("it runs");
    chat.send(Stop { row }).await;
    assert!(!answer(&session, AnswerCall::new(ticket, Answer::Yes)).await);

    let last = answered(&session, 2).await;
    assert_eq!(last.ending, Ending::Stopped);
    assert_eq!(last.tools[0].consent, Consent::Unanswered);
    assert!(session.view().asked_calls.is_empty());

    // The desk went on without an answer to the one that came down.
    say(&session, "red then").await;
    let next = asked(&session).await.ticket;
    assert_ne!(next, ticket);
    let told = "the person stopped this before it began; it did not run";
    assert!(app.last_request().contains(told), "{}", app.last_request());
    assert!(answer(&session, AnswerCall::new(next, Answer::Yes)).await);
    let last = answered(&session, 4).await;
    assert_eq!(last.tools[0].consent, Consent::Allowed);
}

#[tokio::test]
async fn a_session_that_starts_again_still_asks_whoever_is_there() {
    let script = vec![
        calls("call_1", "blue"),
        calls("call_2", "red"),
        Round::text("It is red."),
    ];
    let app = App::new(script).await;
    let session = app.open("main").await;
    let _here = session.attend().await;
    say(&session, "change it").await;
    let before = asked(&session).await.ticket;

    let chat = session.running().await.expect("it runs");
    chat.stop().await.expect("it stops");
    let last = answered(&session, 2).await;
    assert_eq!(last.ending, Ending::Stopped);
    assert!(session.view().asked_calls.is_empty());
    assert!(!answer(&session, AnswerCall::new(before, Answer::Yes)).await);

    say(&session, "red then").await;
    let ticket = asked(&session).await.ticket;
    assert!(answer(&session, AnswerCall::new(ticket, Answer::Yes)).await);
    let last = answered(&session, 4).await;
    assert_eq!(last.tools[0].consent, Consent::Allowed);
}

#[tokio::test]
async fn each_chat_asks_its_own_person() {
    let script = vec![calls("call_1", "blue"), Round::text("It is blue.")];
    let app = App::new(script).await;
    let (one, two) = (app.open("one").await, app.open("two").await);
    let (_one, _two) = (one.attend().await, two.attend().await);

    say(&two, "change it").await;
    let ticket = asked(&two).await.ticket;
    assert!(one.view().asked_calls.is_empty());
    assert!(!answer(&one, AnswerCall::new(ticket, Answer::Yes)).await);
    assert!(answer(&two, AnswerCall::new(ticket, Answer::Yes)).await);
    answered(&two, 2).await;
}
