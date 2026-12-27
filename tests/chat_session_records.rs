//! The turns of an open chat on record, as an application outside the CLI
//! sees them.

mod mock_llm;

use std::time::Duration;

use acton_ai::audit::ContextSource;
use acton_ai::instructions::InstructionScope;
use acton_ai::memory::{InitMemoryStore, MemoryStore, PersistenceConfig};
use acton_ai::messages::StopReason;
use acton_ai::prelude::*;
use acton_ai::record::{
    KeepConversation, LetGo, ListRecords, ReadRecord, RecordsConfig, StoredRecord, TurnRecords,
};
use acton_ai::session::chat::{Stop, Submit, CLOSE_LIMIT};
use acton_ai::session::note::Ending;
use acton_ai::session::open::OpenChat;
use acton_ai::session::row::{Question, What};
use acton_ai::session::sessions::{OpenSession, Session, Sessions};
use acton_ai::session::view::{View, Without};
use acton_ai::types::TurnId;
use mock_llm::{runtime_pointed_at, MockServer, Round};
use serde_json::json;
use tokio::time::timeout;

/// Long enough for anything that is going to happen.
const PATIENCE: Duration = Duration::from_secs(30);

struct App {
    ai: ActonAI,
    store: ActorHandle,
    records: ActorHandle,
    sessions: ActorHandle,
    _server: MockServer,
    folder: tempfile::TempDir,
}

impl App {
    async fn new(script: Vec<Round>) -> Self {
        let server = MockServer::start(script).await;
        let ai = runtime_pointed_at(&server, "chat-session-records").await;
        let folder = tempfile::tempdir().expect("a folder");
        let store = MemoryStore::spawn(&mut ai.runtime().clone()).await;
        let path = folder.path().join("sessions.db");
        let config = PersistenceConfig::new(path.to_string_lossy());
        let ready = store.ask(InitMemoryStore { config }).await;
        ready.expect("it answers").result.expect("it opens");
        let turns = RecordsConfig::new(folder.path().join("turns"));
        let records = TurnRecords::start(&ai, turns).await;
        let sessions = Sessions::start(&ai).await;
        Self {
            ai,
            store,
            records,
            sessions,
            _server: server,
            folder,
        }
    }

    /// Opens the chat `main`, its turns recorded by `records`.
    async fn open(&self, records: &ActorHandle) -> Session {
        let opened = OpenChat::named("main").or_create().ask(&self.store).await;
        let opened = opened.expect("it opens");
        let conversation = opened.conversation(&self.ai).build().await;
        OpenSession::new(&self.ai, &conversation)
            .saved_as(&opened, &self.store)
            .with_rows(opened.rows(&self.store).await.expect("it is read"))
            .with_records(records)
            .ask(&self.sessions)
            .await
            .expect("the session starts")
    }

    async fn keep(&self, session: &Session) {
        let conversation = session.conversation().clone();
        let keep = KeepConversation::new(conversation, self.folder.path()).in_session("main");
        self.records.ask(keep).await.expect("it answers");
    }

    async fn record(&self, session: &Session, turn: &TurnId) -> StoredRecord {
        let which = ReadRecord::of(session.conversation().clone(), turn.clone());
        let read = self.records.ask(which).await.expect("it answers");
        read.result.expect("it can be read").expect("it is there")
    }
}

async fn chat(session: &Session) -> ActorHandle {
    session.running().await.expect("it runs")
}

async fn say(session: &Session, text: &str) {
    let submitted = chat(session)
        .await
        .ask(Submit::new(Question::new(text)))
        .await;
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

/// The chat once it has so many rows and all are saved.
async fn at_rest(session: &Session, rows: usize) -> View {
    let there = |view: &View| view.rows.len() == rows && view.unsaved.rows.is_empty();
    once(session, there).await
}

/// The turn of the answer that is this row, and how it ended.
fn turn_at(view: &View, row: usize) -> (TurnId, Ending) {
    match &view.rows[row].what {
        What::Answer(answer) => (answer.turn.clone().expect("a turn"), answer.ending),
        other => panic!("not an answer: {other:?}"),
    }
}

#[tokio::test]
async fn every_turn_is_on_record_when_the_chat_has_closed() {
    let refused = Round::refused(400, "no such model");
    let slow = Round::text_by_word("This answer takes its time and is never read to its end")
        .paced(Duration::from_millis(150));
    let app = App::new(vec![Round::text("One."), refused, slow]).await;
    let session = app.open(&app.records).await;
    app.keep(&session).await;

    say(&session, "first").await;
    let view = at_rest(&session, 2).await;
    assert!(view.went_without.is_empty(), "{:?}", view.went_without);
    let last = view.last_turn.expect("a turn ended");
    assert_eq!(last.row, view.rows[1].id);
    let answered = last.result.as_ref().expect("an answer");
    assert_eq!(answered.stop_reason, StopReason::EndTurn);
    let recorded = last.record.as_ref().expect("it is recorded");
    let recorded = recorded.as_ref().expect("it has an end");
    assert_eq!(recorded.record.meta["status"], "completed");
    say(&session, "second").await;
    let mut watch = session.watch();
    let ended = watch.wait_for(|view| view.rows.len() == 4);
    let view = timeout(PATIENCE, ended).await.expect("in time");
    let last = view.expect("it runs").last_turn.clone();
    // All of it is there with the row itself.
    let last = last.expect("a turn ended");
    let error = last.result.as_ref().expect_err("it was refused");
    assert!(error.to_string().contains("HTTP 400"), "{error}");
    assert!(matches!(&last.record, Some(Ok(_))), "{:?}", last.record);
    assert!(!last.said_goodbye);
    at_rest(&session, 4).await;
    say(&session, "third").await;
    let begun = |view: &View| view.turn.as_ref().is_some_and(|turn| !turn.text.is_empty());
    let row = once(&session, begun).await.turn.expect("it runs").row;
    chat(&session).await.send(Stop { row }).await;

    // It stops first, and its record is ended before the chat is let go of.
    let left = session.close(CLOSE_LIMIT).await;
    let ends = ["completed", "failed", "stopped"];
    for (at, wanted) in ends.iter().enumerate() {
        let (turn, ending) = turn_at(&left, at * 2 + 1);
        let stored = app.record(&session, &turn).await;
        assert_eq!(stored.record.meta["status"], **wanted, "{ending:?}");
    }
    let listed = app
        .records
        .ask(ListRecords::new(session.conversation().clone()));
    let records = listed.await.expect("it answers").records;
    assert_eq!(records.len(), 3);
    assert!(records.iter().all(|record| !record.running));

    // It is let go of: nothing more is recorded until it is kept again.
    let again = app.open(&app.records).await;
    say(&again, "fourth").await;
    let view = at_rest(&again, 8).await;
    assert!(matches!(&*view.went_without, [Without::Record(_)]));
}

#[tokio::test]
async fn a_chat_goes_on_and_closes_when_nobody_records() {
    let app = App::new(vec![Round::text("One.")]).await;
    let session = app.open(&app.records).await;
    app.records.stop().await.expect("it stops");
    say(&session, "first").await;
    let view = at_rest(&session, 2).await;
    assert!(matches!(&*view.went_without, [Without::Record(_)]));
    assert_eq!(turn_at(&view, 1).1, Ending::Complete);
    let closing = session.close(CLOSE_LIMIT);
    let left = timeout(Duration::from_secs(10), closing).await;
    assert!(left.expect("at once").unsaved.rows.is_empty());
}

/// An application that puts files into the chat's own prompt can name them.
#[tokio::test]
async fn the_files_the_chats_own_prompt_was_made_from_are_on_record() {
    let app = App::new(vec![Round::text("One.")]).await;
    let opened = OpenChat::named("main").or_create().ask(&app.store).await;
    let opened = opened.expect("it opens");
    let conversation = opened.conversation(&app.ai).build().await;
    let rules = json!({ "scope": InstructionScope::Project, "path": "/project/rules.md",
        "content_hash": "0".repeat(64) });
    let rules: ContextSource = serde_json::from_value(rules).expect("a source");
    let session = OpenSession::new(&app.ai, &conversation)
        .with_records(&app.records)
        .with_sources(vec![rules])
        .ask(&app.sessions)
        .await
        .expect("the session starts");
    app.keep(&session).await;

    say(&session, "first").await;

    let view = at_rest(&session, 2).await;
    let stored = app.record(&session, &turn_at(&view, 1).0).await;
    let meta = serde_json::to_string(&stored.record.meta).expect("it is JSON");
    assert!(meta.contains("rules.md"), "{meta}");
}

#[tokio::test]
async fn the_models_goodbye_is_told_once() {
    let leave = Round::tool_call("call_1", "exit_conversation", json!({}));
    let script = vec![leave, Round::text("Goodbye."), Round::text("Still here.")];
    let server = MockServer::start(script).await;
    let ai = runtime_pointed_at(&server, "chat-session-goodbye").await;
    let conversation = ai.conversation().with_exit_tool().build().await;
    let sessions = Sessions::start(&ai).await;
    let session = OpenSession::new(&ai, &conversation).ask(&sessions).await;
    let session = session.expect("the session starts");
    for (at, (text, bye)) in [("bye", true), ("wait", false)].into_iter().enumerate() {
        say(&session, text).await;
        let view = at_rest(&session, (at + 1) * 2).await;
        let last = view.last_turn.expect("a turn ended");
        assert_eq!(last.said_goodbye, bye, "{text}");
        assert_eq!(last.record, None);
    }
}

/// Keeps whoever asks to be let go of waiting.
#[acton_actor]
struct Slow;

#[tokio::test]
async fn a_chat_is_let_go_of_only_once_its_last_record_is_written() {
    let app = App::new(Vec::new()).await;
    let mut slow = app.ai.runtime().clone().new_actor::<Slow>();
    let (hears, mut heard) = tokio::sync::mpsc::unbounded_channel();
    slow.mutate_on::<LetGo>(move |_, ctx| {
        let _ = hears.send(ctx.reply_envelope());
        Reply::ready()
    });
    let slow = slow.start().await;
    let session = app.open(&slow).await;
    let closing = tokio::spawn({
        let session = session.clone();
        async move { session.close(CLOSE_LIMIT).await }
    });
    let asked = heard.recv().await.expect("it is asked");
    // Nobody else can open the chat yet.
    let other = MemoryStore::spawn(&mut app.ai.runtime().clone()).await;
    let config = PersistenceConfig::new(app.folder.path().join("sessions.db").to_string_lossy());
    let ready = other.ask(InitMemoryStore { config }).await;
    ready.expect("it answers").result.expect("it opens");
    let refused = OpenChat::named("main").ask(&other).await;
    assert!(refused.is_err(), "{refused:?}");
    assert!(!closing.is_finished());

    let let_go = LetGo::new(session.conversation().clone());
    let gone = app.records.ask(let_go).await.expect("it answers");
    asked.send(gone).await;
    closing.await.expect("it closes");
    let opened = OpenChat::named("main").ask(&other).await;
    opened.expect("the chat is free");
}
