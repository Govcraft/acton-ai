//! An application of its own, outside the CLI, that keeps a chat open: it
//! uses only what `acton_ai::session` makes public.

mod mock_llm;

use std::sync::Arc;
use std::time::Duration;

use acton_ai::input::Goes;
use acton_ai::kept_files::{KeepFilesOf, KeepTurnFiles, KeptFiles, KeptFilesConfig, ListChanges};
use acton_ai::memory::{
    InitMemoryStore, LoadConversation, MemoryStore, PersistenceConfig, PersistenceError,
    PersistenceErrorKind, ReleaseSession, SaveSessionTurn, SessionTurn, SessionTurnSaved,
};
use acton_ai::mention::Attached;
use acton_ai::messages::{Content, ContentPart, Image, ImageSource, Message, MessageRole};
use acton_ai::prelude::*;
use acton_ai::session::chat::{
    Clear, Hold, NoteSaved, Pause, Resume, SendNext, Stop, Submit, TakeBack, TryAgain, TurnSaved,
    CLOSE_LIMIT,
};
use acton_ai::session::note::Ending;
use acton_ai::session::open::OpenChat;
use acton_ai::session::row::{Question, Row, RowId, What};
use acton_ai::session::sessions::{FindSession, OpenSession, Session, SessionError, Sessions};
use acton_ai::session::view::{Retry, Step, Unsaved, View};
use acton_ai::shell::{self, CommandEnded, CommandPrinted, OutputShown, ShellOptions};
use acton_ai::skills::{LoadedSkill, SkillInfo, StartedSkill};
use acton_ai::tools::builtins::WriteFileTool;
use mock_llm::{MockServer, Round};
use serde_json::json;
use tokio::sync::{mpsc, Notify};
use tokio::time::{sleep, timeout};

/// Long enough for anything that is going to happen.
const PATIENCE: Duration = Duration::from_secs(30);

/// The key of the provider the chats ask.
const KEY: &str = "sk-made-up-0123456789abcdef";

/// A runtime with a session store and its open chats.
struct Place {
    ai: ActonAI,
    store: ActorHandle,
    sessions: ActorHandle,
    server: MockServer,
    /// Lets the tool `look` return, once each time.
    look: Arc<Notify>,
    /// Told by `look` that it runs, once each time.
    looks: Arc<Notify>,
    _dir: tempfile::TempDir,
}

impl Place {
    async fn new(script: Vec<Round>) -> Self {
        let server = MockServer::start(script).await;
        let mut provider = ProviderConfig::openai_compatible(server.base_url(), "mock-model");
        provider.api_key = KEY.to_string();
        let ai = ActonAI::builder().app_name("chat-session");
        let ai = ai.provider(provider).launch().await.expect("it launches");
        let dir = tempfile::tempdir().expect("a folder");
        let path = dir.path().join("sessions.db");
        let store = MemoryStore::spawn(&mut ai.runtime().clone()).await;
        let config = PersistenceConfig::new(path.to_string_lossy());
        let ready = store.ask(InitMemoryStore { config }).await;
        ready.expect("it answers").result.expect("it opens");
        let sessions = Sessions::start(&ai).await;
        Self {
            ai,
            store,
            sessions,
            server,
            look: Arc::default(),
            looks: Arc::default(),
            _dir: dir,
        }
    }

    /// Opens the chat `main`, as an application does.
    async fn open(&self) -> Session {
        self.open_named("main").await
    }

    async fn open_named(&self, name: &str) -> Session {
        let opened = OpenChat::named(name)
            .or_create()
            .ask(&self.store)
            .await
            .expect("it opens");
        let (look, looks) = (Arc::clone(&self.look), Arc::clone(&self.looks));
        let conversation = opened
            .conversation(&self.ai)
            .with_tool(look_definition(), move |_| {
                let (look, looks) = (Arc::clone(&look), Arc::clone(&looks));
                async move {
                    looks.notify_one();
                    look.notified().await;
                    Ok(json!("seen"))
                }
            })
            .expect("the name is free")
            .build()
            .await;
        let rows = opened.rows(&self.store).await.expect("it is read");
        OpenSession::new(&self.ai, &conversation)
            .saved_as(&opened, &self.store)
            .with_rows(rows)
            .with_commands(ShellOptions::new())
            .ask(&self.sessions)
            .await
            .expect("the session starts")
    }

    /// What the model was sent last, as text.
    fn last_request(&self) -> String {
        self.server
            .requests()
            .last()
            .map(ToString::to_string)
            .unwrap_or_default()
    }
}

fn look_definition() -> ToolDefinition {
    ToolDefinition {
        name: "look".to_string(),
        description: "For this test".to_string(),
        input_schema: json!({"type": "object", "properties": {}}),
        idempotent: false,
        parallel: false,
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

/// The first view that is as `wanted`.
async fn once(session: &Session, wanted: impl Fn(&View) -> bool + Sync) -> View {
    let mut watch = session.watch();
    let seen = timeout(PATIENCE, watch.wait_for(|view| wanted(view))).await;
    match seen {
        Ok(view) => view.expect("the session is there").clone(),
        Err(_) => panic!("it did not come to that: {:#?}", session.view()),
    }
}

/// Nothing runs, waits or is being saved.
fn at_rest(view: &View) -> bool {
    view.turn.is_none()
        && view.command.is_none()
        && view.queue.is_empty()
        && (view.unsaved.rows.is_empty() || view.unsaved.why.is_some())
}

async fn close(session: &Session) -> View {
    session.close(CLOSE_LIMIT).await
}

/// The rows, one line each.
fn read(rows: &[Row]) -> Vec<String> {
    rows.iter()
        .map(|row| match &row.what {
            What::Question(asked) => format!("> {}", asked.text),
            What::Answer(answer) => format!("{:?}: {}", answer.ending, answer.text),
            What::Command(ran) => format!("$ {}: {}", ran.command, ran.printed.text().trim()),
            other => format!("{other:?}"),
        })
        .collect()
}

#[tokio::test]
async fn a_chat_is_answered_saved_and_opened_again() {
    let place = Place::new(vec![Round::text("First."), Round::text("Second.")]).await;
    let session = place.open().await;

    // The second message waits for the first.
    say(&session, "one").await;
    say(&session, "two").await;
    let view = once(&session, |view| at_rest(view) && view.rows.len() == 4).await;
    let said = ["> one", "Complete: First.", "> two", "Complete: Second."];
    assert_eq!(read(&view.rows), said);

    let left = close(&session).await;
    assert_eq!(read(&left.rows), said);
    assert!(left.unsaved.rows.is_empty());
    let again = place.open().await;
    assert_eq!(read(&again.view().rows), said);
    assert_eq!(again.view().retry(), Some(Retry::AskAgain));
}

#[tokio::test]
async fn a_chat_says_which_others_work_while_it_is_open() {
    let place = Place::new(vec![Round::tool_call("call_1", "look", json!({}))]).await;
    let (main, other) = (place.open().await, place.open_named("other").await);
    assert!(main.view().others_at_work.is_empty());

    let at_work = |who: &[&Session]| {
        let ids: Vec<_> = who.iter().map(|chat| chat.conversation().clone()).collect();
        move |view: &View| *view.others_at_work == *ids
    };
    say(&other, "one").await;
    timeout(PATIENCE, place.looks.notified())
        .await
        .expect("the tool is called");
    once(&main, at_work(&[&other])).await;
    // Nobody hears of their own work.
    assert!(other.view().others_at_work.is_empty());

    // One that is opened later knows it from the start on.
    let late = place.open_named("late").await;
    once(&late, at_work(&[&other])).await;
    // A command counts as work too.
    say(&main, "!sleep 60").await;
    once(&late, at_work(&[&other, &main])).await;
    once(&other, at_work(&[&main])).await;

    // A session that starts again finds the others as they are, and its own
    // turn is over.
    chat(&other).await.stop().await.expect("it stops");
    once(&main, at_work(&[])).await;
    once(&late, at_work(&[&main])).await;
    once(&other, at_work(&[&main])).await;

    // One that closes in the middle of its work is gone from the list.
    close(&main).await;
    once(&late, at_work(&[])).await;
    once(&other, at_work(&[])).await;
}

/// The runtime starts a chat's actor again a few times, and then gives up.
#[tokio::test]
async fn a_chat_that_cannot_go_on_says_so_and_does_not_count_as_working() {
    let place = Place::new(Vec::new()).await;
    let (main, other) = (place.open().await, place.open_named("other").await);
    let ends = |chat: &Session| {
        let chat = chat.clone();
        tokio::spawn(async move { chat.gave_up().await })
    };
    let (main_gave_up, other_gave_up) = (ends(&main), ends(&other));
    let works = |view: &View| *view.others_at_work == [other.conversation().clone()];
    while let Some(chat) = other.running().await {
        let command = Submit::new(Question::new("!sleep 60"));
        chat.ask(command).await.expect("it answers");
        once(&main, works).await;
        chat.stop().await.expect("it stops");
        once(&main, |view| view.others_at_work.is_empty()).await;
    }
    let gave_up = timeout(PATIENCE, other_gave_up).await;
    assert!(gave_up.expect("it is told").expect("no panic"));

    // The other one goes on as before, and one that is closed did not fail.
    say(&main, "!echo here").await;
    let view = once(&main, |view| at_rest(view) && !view.rows.is_empty()).await;
    assert_eq!(read(&view.rows), ["$ echo here: here"]);
    assert!(!main_gave_up.is_finished());
    close(&main).await;
    let gave_up = timeout(PATIENCE, main_gave_up).await;
    assert!(!gave_up.expect("it is told").expect("no panic"));
}

/// A program may end without closing its chats. None of them failed then.
#[tokio::test]
async fn a_chat_that_ends_with_the_runtime_did_not_give_up() {
    let place = Place::new(Vec::new()).await;
    let chat = place.open().await;
    let ends = tokio::spawn({
        let chat = chat.clone();
        async move { chat.gave_up().await }
    });
    // It waits to be started again by then, and nobody does that any more.
    for _ in 0..4 {
        let running = chat.running().await.expect("it starts again");
        running.stop().await.expect("it stops");
    }
    place.ai.shutdown().await.expect("it stops");
    let gave_up = timeout(PATIENCE, ends).await;
    assert!(!gave_up.expect("it is told").expect("no panic"));
    assert!(!chat.gave_up().await, "nor does it say so later");
}

/// Whoever held it open, or opens it again, has no use for a session that
/// answers nothing.
#[tokio::test]
async fn a_chat_that_could_not_go_on_can_be_opened_again() {
    let script = vec![Round::text("Before."), Round::text("After.")];
    let place = Place::new(script).await;
    let failed = place.open().await;
    say(&failed, "one").await;
    once(&failed, |view| at_rest(view) && view.rows.len() == 2).await;
    while let Some(chat) = failed.running().await {
        chat.stop().await.expect("it stops");
    }
    assert!(failed.gave_up().await);
    let claimed = || async { OpenChat::named("main").ask(&place.store).await.is_err() };
    assert!(claimed().await, "nobody has let go of it yet");

    // Two at once, as two front ends would.
    let (closed, stays) = tokio::join!(failed.close(CLOSE_LIMIT), failed.stay_open());
    assert_eq!(read(&closed.rows), ["> one", "Complete: Before."]);
    assert!(!stays);
    let find = FindSession::of(failed.conversation().clone());
    let found = place.sessions.ask(find).await.expect("they answer");
    assert!(found.session.is_none());

    let again = place.open().await;
    assert_eq!(again.conversation(), failed.conversation());
    assert_eq!(read(&again.view().rows), ["> one", "Complete: Before."]);
    say(&again, "two").await;
    let view = once(&again, |view| at_rest(view) && view.rows.len() == 4).await;
    assert_eq!(read(&view.rows)[2..], ["> two", "Complete: After."]);

    // Closing the old one once more does nothing to the new one.
    failed.close(CLOSE_LIMIT).await;
    assert!(again.running().await.is_some());
    assert!(claimed().await, "the new session has it");
    close(&again).await;
}

#[tokio::test]
async fn a_stopped_answer_is_kept_and_its_question_is_tried_again_in_place() {
    let slow = Round::text_by_word("This answer takes its time and is never read to its end")
        .paced(Duration::from_millis(150));
    let place = Place::new(vec![slow, Round::text("Short.")]).await;
    let session = place.open().await;
    say(&session, "go on").await;
    let begun = |view: &View| view.turn.as_ref().is_some_and(|turn| !turn.text.is_empty());
    let row = once(&session, begun).await.turn.expect("it runs").row;

    chat(&session).await.send(Stop { row: row.clone() }).await;
    let view = once(&session, |view| at_rest(view) && view.rows.len() == 2).await;
    assert_eq!(view.rows[1].id, row);
    let shown = read(&view.rows)[1].clone();
    assert!(shown.starts_with("Stopped: This"), "{shown}");
    assert_eq!(view.retry(), Some(Retry::TryAgain));

    chat(&session).await.send(TryAgain).await;
    let answered = |view: &View| at_rest(view) && view.rows.len() == 3;
    let said = ["> go on".to_string(), shown, "Complete: Short.".to_string()];
    assert_eq!(read(&once(&session, answered).await.rows), said);
    assert_eq!(place.last_request().matches("go on").count(), 1);

    close(&session).await;
    assert_eq!(read(&place.open().await.view().rows), said);
}

/// The messages the model was sent last, without the system prompt: whose
/// each is, and its text.
fn last_messages(place: &Place) -> Vec<(String, String)> {
    let requests = place.server.requests();
    let messages = requests.last().and_then(|last| last["messages"].as_array());
    let messages = messages.expect("the model was asked").iter();
    let text = |value: &serde_json::Value| value.as_str().unwrap_or_default().to_string();
    messages
        .map(|message| (text(&message["role"]), text(&message["content"])))
        .filter(|(role, _)| role != "system")
        .collect()
}

/// An answer that is still being written when it is to break off.
fn slow() -> Round {
    Round::text_by_word("This answer takes its time and is never read to its end")
        .paced(Duration::from_millis(150))
}

async fn writes(session: &Session) -> RowId {
    let begun = |view: &View| view.turn.as_ref().is_some_and(|turn| !turn.text.is_empty());
    once(session, begun).await.turn.expect("it runs").row
}

#[tokio::test]
async fn the_next_message_tells_the_model_of_the_answer_the_person_stopped() {
    let script = vec![slow(), Round::text("Anna."), Round::text("Bye.")];
    let place = Place::new(script).await;
    let session = place.open().await;
    say(&session, "write a story").await;
    let row = writes(&session).await;
    chat(&session).await.send(Stop { row }).await;
    let view = once(&session, |view| at_rest(view) && view.rows.len() == 2).await;
    let What::Answer(stopped) = &view.rows[1].what else {
        panic!("an answer: {:?}", view.rows);
    };
    // The person looks something up first.
    say(&session, "!echo looked").await;
    once(&session, |view| at_rest(view) && view.rows.len() == 3).await;

    say(&session, "what is her name?").await;
    let view = once(&session, |view| at_rest(view) && view.rows.len() == 5).await;

    let sent = last_messages(&place);
    let roles: Vec<&str> = sent.iter().map(|(role, _)| role.as_str()).collect();
    assert_eq!(roles, ["user", "assistant", "user"], "{sent:#?}");
    assert!(sent[0].1.starts_with("write a story"), "{sent:#?}");
    assert_eq!(sent[1].1, stopped.text.trim());
    let (note, asked) = sent[2].1.rsplit_once(']').expect("a note goes ahead");
    assert!(
        note.contains("The person stopped your last answer"),
        "{note}"
    );
    assert_eq!(asked.trim(), "what is her name?");

    // It is told once.
    say(&session, "bye").await;
    let told = once(&session, |view| at_rest(view) && view.rows.len() == 7).await;
    assert_eq!(read(&told.rows)[..5], read(&view.rows));
    let request = place.last_request();
    assert_eq!(request.matches("The person stopped").count(), 1);

    // The chat shows the stopped answer once, now and later.
    close(&session).await;
    assert_eq!(read(&place.open().await.view().rows), read(&told.rows));
}

#[tokio::test]
async fn an_answer_the_person_left_is_told_of_when_the_chat_is_opened_again() {
    let place = Place::new(vec![slow(), Round::text("Going on.")]).await;
    let session = place.open().await;
    say(&session, "write a story").await;
    writes(&session).await;
    close(&session).await;

    let session = place.open().await;
    let shown = read(&session.view().rows);
    assert!(shown[1].starts_with("Left: This"), "{shown:?}");
    assert_eq!(session.view().retry(), Some(Retry::TryAgain));
    say(&session, "go on").await;
    let view = once(&session, |view| at_rest(view) && view.rows.len() == 4).await;
    assert_eq!(read(&view.rows)[..2], shown);

    let sent = last_messages(&place);
    assert_eq!(sent.len(), 3, "{sent:#?}");
    assert_eq!(format!("Left: {}", sent[1].1), shown[1].trim_end());
    assert!(sent[2].1.contains("The person left this chat"), "{sent:#?}");
    close(&session).await;
    assert_eq!(read(&place.open().await.view().rows), read(&view.rows));
}

#[tokio::test]
async fn a_stop_before_the_first_word_is_told_too() {
    // The first piece comes at once, so it has to be an empty one.
    let late = Round::text_chunks(["", "Never seen."]).paced(PATIENCE);
    let place = Place::new(vec![late, Round::text("Four.")]).await;
    let session = place.open().await;
    say(&session, "write a story").await;
    let asked = |view: &View| {
        let turn = view.turn.as_ref();
        turn.is_some_and(|turn| turn.step == Step::Thinking)
    };
    let row = once(&session, asked).await.turn.expect("it runs").row;
    // Until the question has left, the slow answer would go to the next one.
    let left = async {
        while place.server.request_count() == 0 {
            sleep(Duration::from_millis(5)).await;
        }
    };
    timeout(PATIENCE, left).await.expect("the question leaves");
    chat(&session).await.send(Stop { row }).await;
    once(&session, |view| at_rest(view) && view.rows.len() == 2).await;

    say(&session, "2 + 2?").await;
    let view = once(&session, |view| at_rest(view) && view.rows.len() == 4).await;

    let sent = last_messages(&place);
    assert_eq!(sent.len(), 1, "{sent:#?}");
    assert!(sent[0].1.starts_with("write a story"), "{sent:#?}");
    assert!(sent[0].1.contains("You had not written any of it yet."));
    assert!(sent[0].1.ends_with("2 + 2?"));
    close(&session).await;
    assert_eq!(read(&place.open().await.view().rows), read(&view.rows));
}

#[tokio::test]
async fn an_answer_names_the_images_its_model_was_not_shown() {
    let refused = Round::refused(500, "this model does not support image input");
    let place = Place::new(vec![refused, Round::text("I see none.")]).await;
    let session = place.open().await;
    let mut shot = Image::from_bytes("image/png", b"not looked at");
    shot.name = Some("shot.png".to_string());
    let asked = Question::new("what is this?").with_images([shot]);
    let submitted = chat(&session).await.ask(Submit::new(asked)).await;
    assert_eq!(submitted.expect("it answers").refused, None);
    let answered = |view: &View| view.last_turn.is_some() && at_rest(view);
    let view = once(&session, answered).await;
    let What::Answer(answer) = &view.rows[1].what else {
        panic!("an answer: {:?}", view.rows);
    };
    let left_out = answer.images_left_out.as_ref().expect("it says so");
    assert_eq!(left_out.images[0].name.as_deref(), Some("shot.png"));
    close(&session).await;
}

#[tokio::test]
async fn a_copied_picture_waits_is_taken_back_tried_again_and_opened_again() {
    let slow = Round::text_by_word("This answer takes its time and is never read to its end")
        .paced(Duration::from_millis(150));
    let place = Place::new(vec![
        Round::tool_call("call_1", "look", json!({})),
        Round::text("Seen."),
        slow,
        Round::text("A cat."),
    ])
    .await;
    let session = place.open().await;
    say(&session, "one").await;
    let picture = |end: &[u8]| {
        let data = [b"\x89PNG\r\n\x1a\n", end].concat();
        let read = Attached::bytes("copied picture", data).read();
        read.expect("a picture")
    };
    let ask = |image: &Image| {
        // A message that starts a skill keeps its pictures too.
        let asked = Question::new("/notes v1").with_skill(notes("v1"));
        let asked = asked.with_images([image.clone()]);
        Submit::new(asked).going(Goes::AfterTheTurn)
    };

    // It waits behind a turn, and is taken back with its words.
    let (dog, cat) = (picture(b"dog"), picture(b"cat"));
    let sent = chat(&session).await.ask(ask(&dog)).await;
    let row = sent.expect("it answers").row;
    chat(&session).await.send(TakeBack { row }).await;
    let taken = |view: &View| view.queue.taken().is_some();
    let queue = once(&session, taken).await.queue;
    let back = queue.taken().expect("it is there");
    let back = Question::from(back.clone());
    assert_eq!(back.attached(), [dog]);

    let sent = chat(&session).await.ask(ask(&cat)).await;
    assert_eq!(sent.expect("it answers").refused, None);
    place.look.notify_one();
    let begun = |view: &View| {
        let turn = view.turn.as_ref();
        view.rows.len() == 3 && turn.is_some_and(|turn| !turn.text.is_empty())
    };
    let row = once(&session, begun).await.turn.expect("it runs").row;
    chat(&session).await.send(Stop { row }).await;
    let stopped = |view: &View| at_rest(view) && view.retry() == Some(Retry::TryAgain);
    once(&session, stopped).await;
    close(&session).await;

    // It was saved with the question, and another try finds it there.
    let session = place.open().await;
    let asked = |view: &View| match &view.rows[2].what {
        What::Question(asked) => asked.attached(),
        other => panic!("a question, not {other:?}"),
    };
    let cats = std::slice::from_ref(&cat);
    assert_eq!(asked(&session.view()), cats);
    chat(&session).await.send(TryAgain).await;
    let answered = |view: &View| {
        let last = read(&view.rows).pop();
        at_rest(view) && last.is_some_and(|row| row.ends_with("A cat."))
    };
    assert_eq!(asked(&once(&session, answered).await), cats);
    let ImageSource::Base64 { data, .. } = &cat.source else {
        panic!("it has its bytes");
    };
    assert_eq!(place.last_request().matches(&**data).count(), 1);
    close(&session).await;
}

#[tokio::test]
async fn images_go_before_the_words_and_an_older_question_is_known_again_the_other_way_round() {
    let place = Place::new(vec![Round::text("Two bars."), Round::text("Red.")]).await;
    let image = Image::from_bytes("image/png", b"not looked at");
    let opened = OpenChat::named("main").or_create().ask(&place.store).await;
    let conversation = opened.expect("it opens").session.conversation_id;
    // As it was saved when the words went first, by a turn that failed.
    let older = Message::user(Content::from("what is this?").image(image.clone()));
    let turn = SessionTurn::new(
        "main",
        conversation.clone(),
        vec![older.clone()],
        Vec::new(),
    );
    let saved = place.store.ask(SaveSessionTurn { turn }).await;
    saved.expect("it answers").result.expect("it is saved");
    let name = "main".to_string();
    place.store.send(ReleaseSession { name }).await;

    let session = place.open().await;
    assert_eq!(session.view().retry(), Some(Retry::TryAgain));
    chat(&session).await.send(TryAgain).await;
    once(&session, |view| view.last_turn.is_some() && at_rest(view)).await;
    let color = Question::new("which color?").with_images([image]);
    let submitted = chat(&session).await.ask(Submit::new(color)).await;
    assert_eq!(submitted.expect("it answers").refused, None);
    once(&session, |view| {
        read(&view.rows)
            .last()
            .is_some_and(|row| row.ends_with("Red."))
            && at_rest(view)
    })
    .await;
    close(&session).await;

    let store = &place.store;
    let held = store
        .ask(LoadConversation {
            conversation_id: conversation,
        })
        .await;
    let held = held.expect("it answers").result.expect("it is read");
    let asked: Vec<_> = held
        .iter()
        .filter(|held| held.role == MessageRole::User)
        .collect();
    assert_eq!(asked.len(), 2, "one of them was asked twice: {asked:?}");
    assert_eq!(asked[0].content, older.content);
    let last = asked[1].content.parts().last();
    assert_eq!(last, Some(&ContentPart::Text("which color?".to_string())));
}

#[tokio::test]
async fn a_long_answer_is_shown_at_a_steady_pace() {
    let words: Vec<String> = (0..600).map(|n| format!("{n} ")).collect();
    let whole = words.concat();
    let long = Round::text_chunks(words).paced(Duration::from_millis(1));
    let place = Place::new(vec![long]).await;
    let session = place.open().await;
    let mut watch = session.watch();
    say(&session, "count").await;

    let (mut lengths, mut begun) = (Vec::new(), None);
    let writes = async {
        loop {
            watch.changed().await.expect("the session is there");
            let view = watch.borrow_and_update().clone();
            match view.turn {
                Some(turn) if !turn.text.is_empty() => {
                    begun.get_or_insert_with(std::time::Instant::now);
                    assert!(whole.starts_with(&*turn.text));
                    lengths.push(turn.text.len());
                }
                None if !lengths.is_empty() => break,
                _ => {}
            }
        }
    };
    timeout(PATIENCE, writes).await.expect("it ends");
    let took = begun.expect("it was shown").elapsed();

    // It grows while it is written, and not once for each of its words. A
    // few views come beside the pace: the first words, the last ones, and
    // what is told of the turn and shows the words so far with it.
    lengths.dedup();
    let most = took.as_millis() / 40 + 10;
    let shown = lengths.len();
    assert!(
        shown > 3 && shown as u128 <= most,
        "{shown} views in {took:?}"
    );
    let view = once(&session, at_rest).await;
    let kept = read(&view.rows)[1].clone();
    assert!(kept.trim_end().ends_with(whole.trim_end()), "{kept}");
}

#[tokio::test]
async fn a_command_runs_and_the_model_reads_it_with_the_next_question() {
    let place = Place::new(vec![Round::text("It says hello.")]).await;
    let session = place.open().await;

    // Nobody shows its output, and it ends all the same.
    say(&session, "!echo hello").await;
    say(&session, "what does it say?").await;
    let view = once(&session, |view| at_rest(view) && view.rows.len() == 3).await;
    let said = [
        "$ echo hello: hello",
        "> what does it say?",
        "Complete: It says hello.",
    ];
    assert_eq!(read(&view.rows), said);
    assert!(place.last_request().contains("$ echo hello"));

    close(&session).await;
    assert_eq!(read(&place.open().await.view().rows), said);
}

/// What a list of chats beside the window hears.
#[acton_actor]
struct Listing {
    heard: Option<mpsc::UnboundedSender<&'static str>>,
}

#[tokio::test]
async fn a_saved_command_is_told_of_as_a_saved_turn_is() {
    let place = Place::new(vec![Round::text("Hello.")]).await;
    let mut list = place.ai.runtime().clone().new_actor::<Listing>();
    let (heard, mut said) = mpsc::unbounded_channel();
    list.model.heard = Some(heard);
    list.mutate_on_sync::<NoteSaved>(|actor, _| {
        let _ = actor.model.heard.as_ref().map(|heard| heard.send("a note"));
    });
    list.mutate_on_sync::<TurnSaved>(|actor, _| {
        let _ = actor.model.heard.as_ref().map(|heard| heard.send("a turn"));
    });
    list.handle().subscribe::<NoteSaved>().await;
    list.handle().subscribe::<TurnSaved>().await;
    list.start().await;
    let session = place.open().await;

    say(&session, "!echo hello").await;
    let first = timeout(PATIENCE, said.recv()).await.expect("it is told");
    assert_eq!(first, Some("a note"));
    say(&session, "hello").await;
    let next = timeout(PATIENCE, said.recv()).await.expect("it is told");
    assert_eq!(next, Some("a turn"));
}

/// What stands between two commands on one line in the shell of the system.
const THEN: &str = if cfg!(windows) { "&" } else { ";" };

#[tokio::test]
async fn a_key_in_a_command_or_its_output_is_not_sent_to_the_model() {
    let place = Place::new(vec![Round::text("Seen."), Round::text("Lost.")]).await;
    let session = place.open().await;

    say(&session, &format!("!printf 'KEY=%s' {KEY}")).await;
    say(&session, "what does it say?").await;
    once(&session, |view| at_rest(view) && view.rows.len() == 3).await;
    let request = place.last_request();
    assert!(request.contains("KEY=[redacted]"), "{request}");
    assert!(!request.contains(KEY), "{request}");

    // Nor is the part of it that is left where a long line is cut, and the
    // person sees what the command printed.
    say(&session, &format!("!echo {}", KEY.repeat(50))).await;
    let view = once(&session, |view| at_rest(view) && view.rows.len() == 4).await;
    let shown = &read(&view.rows)[3];
    let (_, printed) = shown.split_once(": ").expect("what it printed");
    assert!(printed.starts_with(&KEY.repeat(3)), "{shown}");

    // So is one whose output nobody has, because the chat started again.
    say(&session, &format!("!sleep 60{THEN} echo {KEY}")).await;
    once(&session, |view| view.command.is_some()).await;
    chat(&session).await.stop().await.expect("it stops");
    once(&session, |view| at_rest(view) && view.rows.len() == 5).await;
    say(&session, "and now?").await;
    once(&session, |view| at_rest(view) && view.rows.len() == 7).await;
    let request = place.last_request();
    let command = format!("sleep 60{THEN} echo [redacted]");
    assert!(request.contains(&command), "{request}");
    assert!(request.contains("[redacted] [... line cut"), "{request}");
    assert!(!request.contains("sk-made-up"), "{request}");
}

/// Stands in for a window that shows commands.
#[acton_actor]
struct Window {
    printed: Option<mpsc::UnboundedSender<String>>,
}

#[tokio::test]
async fn a_command_prints_to_the_front_end_that_sent_it_and_stops_with_it() {
    let place = Place::new(Vec::new()).await;
    let session = place.open().await;
    let (printed, mut shown) = mpsc::unbounded_channel();
    let mut window = place.ai.runtime().clone().new_actor::<Window>();
    window.model.printed = Some(printed);
    window.mutate_on::<CommandPrinted>(|actor, ctx| {
        for line in &ctx.message().lines {
            let printed = actor.model.printed.as_ref().expect("a line");
            let _ = printed.send(line.text().trim().to_string());
        }
        let (shell, id) = (ctx.reply_envelope(), ctx.message().id.clone());
        Reply::pending(async move { shell.send(OutputShown { id }).await })
    });
    window.mutate_on_sync::<CommandEnded>(|_, _| {});
    let window = window.start().await;

    let command = format!("!echo ready{THEN} sleep 60");
    let run = Submit::new(Question::new(command)).printing_to(&window, (80, 24));
    let row = run.row().clone();
    chat(&session).await.ask(run).await.expect("it answers");
    let line = timeout(PATIENCE, shown.recv()).await.expect("it prints");
    assert_eq!(line.as_deref(), Some("ready"));

    window.stop().await.expect("the window closes");
    let view = once(&session, |view| at_rest(view) && view.rows.len() == 1).await;
    assert_eq!(view.rows[0].id, row);
    let What::Command(ran) = &view.rows[0].what else {
        panic!("a command");
    };
    assert_eq!(ran.ending, Some(shell::Ending::Stopped));
}

#[tokio::test]
async fn a_session_that_starts_again_takes_the_chat_up_where_it_was() {
    let slow = Round::text_by_word("This answer takes its time and is never read to its end")
        .paced(Duration::from_millis(150));
    let place = Place::new(vec![slow, Round::text("Still here.")]).await;
    let session = place.open().await;
    say(&session, "one").await;
    say(&session, "two").await;
    let begun = |view: &View| view.turn.as_ref().is_some_and(|turn| !turn.text.is_empty());
    once(&session, begun).await;

    chat(&session).await.stop().await.expect("it stops");

    let view = once(&session, |view| at_rest(view) && view.rows.len() == 4).await;
    let shown = read(&view.rows);
    assert!(shown[1].starts_with("Stopped: This"), "{shown:?}");
    assert_eq!(shown[2..], ["> two", "Complete: Still here."]);
    assert!(view.unsaved.rows.is_empty());
    let left = close(&session).await;
    assert_eq!(read(&place.open().await.view().rows), read(&left.rows));
}

#[tokio::test]
async fn a_command_that_runs_when_the_session_starts_again_is_stopped() {
    let place = Place::new(Vec::new()).await;
    let session = place.open().await;
    say(&session, "!sleep 60").await;
    once(&session, |view| view.command.is_some()).await;

    chat(&session).await.stop().await.expect("it stops");

    let view = once(&session, |view| at_rest(view) && view.rows.len() == 1).await;
    let What::Command(ran) = &view.rows[0].what else {
        panic!("a command");
    };
    assert_eq!(ran.ending, Some(shell::Ending::Stopped));
    // The shell is free for the next.
    say(&session, "!echo free").await;
    let view = once(&session, |view| at_rest(view) && view.rows.len() == 2).await;
    assert_eq!(read(&view.rows)[1], "$ echo free: free");
}

#[tokio::test]
async fn a_store_that_is_gone_does_not_end_the_chat() {
    let place = Place::new(vec![Round::text("First."), Round::text("Second.")]).await;
    let session = place.open().await;
    place.store.stop().await.expect("the store stops");

    say(&session, "one").await;
    let view = once(&session, |view| at_rest(view) && view.rows.len() == 2).await;
    assert_eq!(view.unsaved.rows.len(), 1);
    assert!(view.unsaved.why.is_some());
    say(&session, "two").await;
    once(&session, |view| {
        at_rest(view) && view.unsaved.rows.len() == 2
    })
    .await;

    let left = close(&session).await;
    assert_eq!(left.unsaved.rows.len(), 2);
}

#[tokio::test]
async fn whoever_closes_a_chat_finds_it_closed_and_free_to_open() {
    let place = Place::new(Vec::new()).await;
    for _ in 0..20 {
        let session = place.open().await;
        let closers = [(); 3].map(|()| async {
            close(&session).await;
            // Its actor may still run for a moment, and nobody is given it.
            assert!(session.handle().is_none());
            assert!(session.running().await.is_none());
        });
        futures::future::join_all(closers).await;
    }
    close(&place.open().await).await;
}

#[tokio::test]
async fn everybody_who_opens_a_chat_gets_the_session_that_runs() {
    let place = Place::new(vec![Round::text("First.")]).await;
    let session = place.open().await;
    let find = || async {
        let found = place.sessions.ask(FindSession::named("main")).await;
        found.expect("it answers").session
    };

    let second = find().await.expect("it is open");
    assert_eq!(second.conversation(), session.conversation());
    say(&second, "one").await;
    let view = once(&session, |view| at_rest(view) && view.rows.len() == 2).await;
    assert_eq!(read(&view.rows), ["> one", "Complete: First."]);

    // Both ask it to close, and both hear that it has.
    let (one, other) = tokio::join!(close(&session), close(&second));
    assert_eq!(one.rows, other.rows);
    assert!(one.closing && other.closing);
    assert!(find().await.is_none());
}

#[tokio::test]
async fn a_chat_is_the_same_conversation_each_time_and_can_be_opened_again_at_once() {
    let place = Place::new(vec![Round::text("First.")]).await;
    let session = place.open().await;
    let stored = session.conversation().clone();
    let named = || async {
        let found = place.sessions.ask(FindSession::named("main")).await;
        found.expect("it answers").session
    };
    let of_it = || async {
        let found = place.sessions.ask(FindSession::of(stored.clone())).await;
        found.expect("it answers").session
    };
    say(&session, "one").await;
    once(&session, |view| at_rest(view) && view.rows.len() == 2).await;
    close(&session).await;

    for _ in 0..20 {
        assert!(named().await.is_none() && of_it().await.is_none());
        let again = place.open().await;
        // It is saved under the ID it goes by, and it is not the one that
        // has just closed.
        assert_eq!(*again.conversation(), stored);
        assert!(!again.view().closing);
        assert_eq!(read(&again.view().rows), ["> one", "Complete: First."]);
        assert!(named().await.is_some() && of_it().await.is_some());
        assert_eq!(close(&again).await.rows.len(), 2);
    }
}

#[tokio::test]
async fn a_chat_is_not_run_as_another_conversation() {
    let place = Place::new(Vec::new()).await;
    let opened = OpenChat::named("main").or_create().ask(&place.store).await;
    let opened = opened.expect("it opens");
    let other = place.ai.conversation().build().await;

    let session = OpenSession::new(&place.ai, &other)
        .saved_as(&opened, &place.store)
        .ask(&place.sessions)
        .await;

    let Err(SessionError::AnotherConversation { saved, given }) = session else {
        panic!("it was opened: {session:?}");
    };
    assert_eq!(
        (&*saved, &*given),
        (&opened.session.conversation_id, other.id())
    );
}

#[tokio::test]
async fn a_cleared_chat_begins_again_and_the_store_keeps_what_was_said() {
    let place = Place::new(vec![Round::text("First."), Round::text("Second.")]).await;
    let session = place.open().await;
    say(&session, "one").await;
    once(&session, |view| at_rest(view) && view.rows.len() == 2).await;

    let cleared = chat(&session).await.ask(Clear).await.expect("it answers");
    assert!(cleared.done);
    assert_eq!(session.view().rows, Arc::default());
    say(&session, "two").await;
    let view = once(&session, |view| at_rest(view) && view.rows.len() == 2).await;
    assert_eq!(read(&view.rows), ["> two", "Complete: Second."]);
    assert!(!place.last_request().contains("one"));

    close(&session).await;
    let said = ["> one", "Complete: First.", "> two", "Complete: Second."];
    assert_eq!(read(&place.open().await.view().rows), said);
}

#[tokio::test]
async fn what_waits_goes_when_it_is_let_go_and_an_unsaved_chat_needs_no_store() {
    let place = Place::new(vec![Round::text("First.")]).await;
    let conversation = place.ai.conversation().build().await;
    let session = OpenSession::new(&place.ai, &conversation)
        .ask(&place.sessions)
        .await
        .expect("the session starts");
    assert_eq!(session.name(), None);

    chat(&session).await.send(Pause).await;
    // With no commands allowed, this is a question.
    say(&session, "!one").await;
    assert_eq!(session.view().queue.waiting().len(), 1);
    // The other model did not take over, so the person sends it.
    chat(&session).await.send(Hold).await;
    chat(&session).await.send(Resume).await;
    let view = once(&session, |view| !view.queue.is_paused()).await;
    assert!(view.queue.is_held() && view.turn.is_none());
    chat(&session).await.send(SendNext).await;
    let view = once(&session, |view| at_rest(view) && view.rows.len() == 2).await;
    assert_eq!(read(&view.rows), ["> !one", "Complete: First."]);
    let What::Answer(answer) = &view.rows[1].what else {
        panic!("an answer");
    };
    assert_eq!(answer.ending, Ending::Complete);
    close(&session).await;
}

/// Stands in for a store that hangs.
#[acton_actor]
struct Silent;

#[tokio::test]
async fn a_store_that_hangs_does_not_keep_a_chat_from_closing() {
    let place = Place::new(vec![Round::text("First.")]).await;
    let opened = OpenChat::named("main")
        .or_create()
        .ask(&place.store)
        .await
        .expect("it opens");
    let silent = place.ai.runtime().clone().new_actor::<Silent>();
    let silent = silent.start().await;
    let conversation = opened.conversation(&place.ai).build().await;
    let session = OpenSession::new(&place.ai, &conversation)
        .saved_as(&opened, &silent)
        .ask(&place.sessions)
        .await
        .expect("the session starts");
    say(&session, "one").await;
    let answered = |view: &View| view.turn.is_none() && view.rows.len() == 2;
    once(&session, answered).await;

    let left = session.close(Duration::from_millis(200)).await;

    assert_eq!(read(&left.rows), ["> one", "Complete: First."]);
    assert_eq!(left.unsaved.rows.len(), 1);
}

/// What a [`Between`] does with one thing that is to be saved.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum First {
    /// Has the first that is over saved, and lets nobody hear of it.
    #[default]
    Unheard,
    /// The same with the first of all, which is how a turn begins.
    BeginningUnheard,
    /// Says that the first that is over cannot be saved.
    Refused,
}

/// Whether this tells of a turn that still runs.
fn still_runs(turn: &SessionTurn) -> bool {
    let note = turn.note.as_ref();
    note.is_some_and(|note| note.text.contains("cut_off"))
}

/// Stands between a session and its store.
#[acton_actor]
struct Between {
    store: Option<ActorHandle>,
    first: First,
    is_done: bool,
    /// The answer nobody hears. Whoever waits for it goes on waiting as long
    /// as it is here.
    kept_back: Option<OutboundEnvelope>,
    /// Told once the first is saved and nobody heard.
    unheard: Arc<Notify>,
}

/// A session whose first save goes wrong, what stands between it and the
/// store, and the word that the first is saved.
async fn open_behind(place: &Place, first: First) -> (Session, ActorHandle, Arc<Notify>) {
    let opened = OpenChat::named("main").or_create().ask(&place.store).await;
    let opened = opened.expect("it opens");
    let unheard = Arc::new(Notify::new());
    let mut between = place.ai.runtime().clone().new_actor::<Between>();
    between.model = Between {
        store: Some(place.store.clone()),
        first,
        is_done: false,
        kept_back: None,
        unheard: Arc::clone(&unheard),
    };
    between
        .mutate_on::<SaveSessionTurn>(|actor, ctx| {
            let any = actor.model.first == First::BeginningUnheard;
            let is_it = !actor.model.is_done && (any || !still_runs(&ctx.message().turn));
            actor.model.is_done |= is_it;
            let first = is_it.then_some(actor.model.first);
            let unheard_of = is_it && first != Some(First::Refused);
            let store = actor.model.store.clone().expect("a store");
            let (save, unheard) = (ctx.message().clone(), Arc::clone(&actor.model.unheard));
            let reply = ctx.reply_envelope();
            if unheard_of {
                actor.model.kept_back = Some(reply.clone());
            }
            Reply::pending(async move {
                if first == Some(First::Refused) {
                    let kind = PersistenceErrorKind::QueryFailed {
                        operation: "save_session_turn".to_string(),
                        message: "the disk is full".to_string(),
                    };
                    let result = Err(PersistenceError::new(kind));
                    return reply.send(SessionTurnSaved { result }).await;
                }
                let saved = store.ask(save).await.expect("the store answers");
                if unheard_of {
                    unheard.notify_one();
                } else {
                    reply.send(saved).await;
                }
            })
        })
        .act_on::<ReleaseSession>(|actor, ctx| {
            let store = actor.model.store.clone().expect("a store");
            let (release, reply) = (ctx.message().clone(), ctx.reply_envelope());
            Reply::pending(async move {
                let released = store.ask(release).await.expect("the store answers");
                reply.send(released).await;
            })
        });
    let between = between.start().await;
    let conversation = opened.conversation(&place.ai).build().await;
    let session = OpenSession::new(&place.ai, &conversation)
        .saved_as(&opened, &between)
        .with_commands(ShellOptions::new())
        .ask(&place.sessions)
        .await
        .expect("the session starts");
    (session, between, unheard)
}

#[tokio::test]
async fn what_the_store_took_as_the_session_stopped_is_saved_once() {
    let answered = ["> one", "Complete: First."];
    for (first, sent, shown) in [
        (First::Unheard, "one", answered.to_vec()),
        (First::BeginningUnheard, "one", answered.to_vec()),
        (First::Unheard, "!echo one", vec!["$ echo one: one"]),
    ] {
        let place = Place::new(vec![Round::text("First."), Round::text("Second.")]).await;
        let (session, between, unheard) = open_behind(&place, first).await;
        say(&session, sent).await;
        let heard = timeout(PATIENCE, unheard.notified()).await;
        heard.expect("the store took it");
        once(&session, |view| view.unsaved.rows.len() == 1).await;

        chat(&session).await.stop().await.expect("it stops");
        let view = once(&session, at_rest).await;
        assert_eq!(view.unsaved, Unsaved::default());
        // What comes next takes the place behind it.
        let rows = view.rows.len();
        say(&session, "two").await;
        once(&session, |view| {
            at_rest(view) && view.rows.len() == rows + 2
        })
        .await;
        let left = close(&session).await;
        assert_eq!(left.unsaved, Unsaved::default());

        between.stop().await.expect("all of it is passed on");
        let again = place.open().await.view();
        assert_eq!(read(&again.rows)[..shown.len()], shown);
        assert_eq!(again.rows.len(), shown.len() + 2);
    }
}

#[tokio::test]
async fn what_was_not_saved_before_the_chat_was_cleared_is_saved_after_a_restart() {
    let place = Place::new(vec![Round::text("First.")]).await;
    let (session, between, _) = open_behind(&place, First::Refused).await;
    say(&session, "one").await;
    let view = once(&session, |view| view.unsaved.why.is_some()).await;
    assert!(at_rest(&view));
    let cleared = chat(&session).await.ask(Clear).await.expect("it answers");
    assert!(cleared.done);
    let view = session.view();
    assert!(view.rows.is_empty() && view.unsaved.rows.len() == 1);

    chat(&session).await.stop().await.expect("it stops");
    once(&session, |view| view.unsaved.rows.is_empty()).await;
    close(&session).await;
    between.stop().await.expect("all of it is passed on");
    let said = ["> one", "Complete: First."];
    assert_eq!(read(&place.open().await.view().rows), said);
}

#[tokio::test]
async fn the_model_is_told_that_the_person_stopped_its_tool() {
    let place = Place::new(vec![
        Round::tool_call("call_1", "look", json!({})),
        Round::text("You stopped me."),
    ])
    .await;
    let session = place.open().await;
    say(&session, "one").await;
    let works = |view: &View| {
        let turn = view.turn.as_ref();
        turn.is_some_and(|turn| turn.step == Step::Working)
    };
    let row = once(&session, works).await.turn.expect("it runs").row;
    // The call shows before the tool runs, and a stop in between is told as
    // one before it began.
    let runs = timeout(PATIENCE, place.looks.notified()).await;
    runs.expect("the tool runs");
    chat(&session).await.send(Stop { row }).await;
    once(&session, |view| at_rest(view) && view.rows.len() == 2).await;

    say(&session, "what happened?").await;
    once(&session, |view| at_rest(view) && view.rows.len() == 4).await;
    let sent = place.last_request();
    let told = "the person stopped this before it finished; it may have partly run";
    assert!(sent.contains(told), "{sent}");
    close(&session).await;
}

#[tokio::test]
async fn what_is_sent_while_a_tool_runs_goes_into_the_turn() {
    let place = Place::new(vec![
        Round::tool_call("call_1", "look", json!({})),
        Round::text("Tabs it is."),
        Round::text("Second."),
    ])
    .await;
    let session = place.open().await;
    say(&session, "one").await;
    let works = |view: &View| {
        let turn = view.turn.as_ref();
        turn.is_some_and(|turn| turn.step == Step::Working)
    };
    once(&session, works).await;

    let tabs = Submit::new(Question::new("use tabs"));
    let name = tabs.row().clone();
    let submitted = chat(&session).await.ask(tabs).await;
    assert_eq!(submitted.expect("it answers").refused, None);
    let later = Submit::new(Question::new("two")).going(Goes::AfterTheTurn);
    chat(&session).await.ask(later).await.expect("it answers");
    place.look.notify_one();

    let view = once(&session, |view| at_rest(view) && view.rows.len() == 4).await;
    let said = [
        "> one",
        "Complete: Tabs it is.",
        "> two",
        "Complete: Second.",
    ];
    assert_eq!(read(&view.rows), said);
    let added = |view: &View| match &view.rows[1].what {
        What::Answer(answer) => {
            assert_eq!(answer.tools.len(), 1);
            let added = answer.added.iter();
            let added = added.map(|one| (one.said.text.to_string(), one.calls, one.row.clone()));
            added.collect::<Vec<_>>()
        }
        other => panic!("an answer, not {other:?}"),
    };
    let text = || "use tabs".to_string();
    assert_eq!(added(&view), [(text(), 1, Some(name))]);

    close(&session).await;
    let again = place.open().await.view();
    assert_eq!(read(&again.rows), said);
    assert_eq!(added(&again), [(text(), 1, None)]);
}

/// The skill `notes`, started with `arguments`.
fn notes(arguments: &str) -> StartedSkill {
    let skill = LoadedSkill {
        info: SkillInfo {
            name: "notes".to_string(),
            description: "Writes release notes".to_string(),
            path: "/skills/notes/SKILL.md".into(),
            tags: Vec::new(),
        },
        content: "Write the notes since $0.".to_string(),
        triggers: Vec::new(),
        enabled_by_default: false,
    };
    StartedSkill::new(&skill, arguments)
}

#[tokio::test]
async fn a_started_skill_goes_to_the_model_whole_and_reads_back_as_what_was_typed() {
    let place = Place::new(vec![
        Round::tool_call("call_1", "look", json!({})),
        Round::text("Done."),
        Round::text("Again."),
        Round::text("Once more."),
    ])
    .await;
    let session = place.open().await;
    let started = [notes("v1"), notes("v2"), notes("v3")];
    let ask = |number: usize| {
        let typed = format!("/notes v{}", number + 1);
        Submit::new(Question::new(typed).with_skill(started[number].clone()))
    };
    let chat = chat(&session).await;
    let works = |view: &View| {
        let turn = view.turn.as_ref();
        turn.is_some_and(|turn| turn.step == Step::Working)
    };

    // One begins a turn, one goes into it, and one waits until it is over.
    chat.ask(ask(0)).await.expect("it answers");
    once(&session, works).await;
    chat.ask(ask(1)).await.expect("it answers");
    let last = ask(2).going(Goes::AfterTheTurn);
    chat.ask(last).await.expect("it answers");
    place.look.notify_one();

    let view = once(&session, |view| at_rest(view) && view.rows.len() == 4).await;
    let said = |view: &View| {
        let of = |asked: &Question| (asked.text.to_string(), asked.skill.as_deref().cloned());
        let rows = view.rows.iter().flat_map(|row| match &row.what {
            What::Question(asked) => vec![of(asked)],
            What::Answer(answer) => answer.added.iter().map(|added| of(&added.said)).collect(),
            _ => Vec::new(),
        });
        rows.collect::<Vec<_>>()
    };
    let expected = [0, 1, 2].map(|number| {
        let typed = format!("/notes v{}", number + 1);
        (typed, Some(started[number].clone()))
    });
    assert_eq!(said(&view), expected);
    let sent = place.last_request();
    for number in 1..=3 {
        assert!(sent.contains(&format!("/notes v{number}")), "{sent}");
        assert!(sent.contains(&format!("Write the notes since v{number}.")));
    }

    close(&session).await;
    let again = place.open().await;
    assert_eq!(said(&again.view()), expected);

    // Asked again, it is the same text, whatever the file says by now.
    self::chat(&again).await.send(TryAgain).await;
    once(&again, |view| at_rest(view) && view.rows.len() == 6).await;
    let sent = place.last_request();
    assert_eq!(sent.matches("Write the notes since v3.").count(), 2);
}

/// A chat whose model writes `a.txt`, and whose files `kept` keeps.
struct Writes {
    session: Session,
    work: tempfile::TempDir,
}

impl Writes {
    async fn new(place: &Place, kept: &ActorHandle) -> Self {
        let work = tempfile::tempdir().expect("a folder");
        std::fs::write(work.path().join("a.txt"), "old").expect("a file");
        let tool = WriteFileTool::new().with_root(work.path().to_path_buf());
        let opened = OpenChat::named("main").or_create().ask(&place.store).await;
        let opened = opened.expect("it opens");
        let conversation = opened
            .conversation(&place.ai)
            .with_tool_executor(WriteFileTool::config().definition, tool)
            .expect("the name is free")
            .build()
            .await;
        let session = OpenSession::new(&place.ai, &conversation)
            .saved_as(&opened, &place.store)
            .keeping_files(kept)
            .ask(&place.sessions)
            .await
            .expect("the session starts");
        Self { session, work }
    }

    fn a(&self) -> String {
        std::fs::read_to_string(self.work.path().join("a.txt")).expect("it is there")
    }
}

fn write_a() -> Round {
    let arguments = json!({"path": "a.txt", "content": "new"});
    Round::tool_call("call_1", "write_file", arguments)
}

#[tokio::test]
async fn what_each_turn_changes_is_kept_and_let_go_of_when_the_chat_closes() {
    let place = Place::new(vec![write_a(), Round::text("Done.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    let config = KeptFilesConfig::new(folder.path());
    let kept = KeptFiles::start(place.ai.runtime(), config.clone()).await;
    let chat = Writes::new(&place, &kept).await;

    say(&chat.session, "one").await;
    let view = once(&chat.session, |view| at_rest(view) && view.rows.len() == 2).await;
    assert_eq!(chat.a(), "new");
    let What::Answer(answer) = &view.rows[1].what else {
        panic!("an answer");
    };
    let listed = kept
        .ask(ListChanges::new(chat.session.conversation().clone()))
        .await;
    let changes = listed.expect("it answers").result.expect("a list");
    // The list names the turn as the answer does.
    assert_eq!(changes.len(), 1);
    assert_eq!(Some(&changes[0].turn), answer.turn.as_ref());
    assert_eq!(changes[0].files.len(), 1);

    let other = KeptFiles::start(place.ai.runtime(), config).await;
    let theirs = || async {
        let asked = other
            .ask(KeepFilesOf::new(chat.session.conversation().clone()))
            .await;
        asked.expect("it answers").result
    };
    assert!(theirs().await.is_err());
    close(&chat.session).await;
    // It has heard of the closing before it answers this.
    let asked = kept
        .ask(ListChanges::new(chat.session.conversation().clone()))
        .await;
    asked.expect("it answers").result.expect("a list");
    assert_eq!(theirs().await, Ok(()));
}

#[tokio::test]
async fn a_chat_goes_on_when_nobody_can_keep_its_files() {
    let place = Place::new(vec![write_a(), Round::text("Done.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    let config = KeptFilesConfig::new(folder.path());
    let kept = KeptFiles::start(place.ai.runtime(), config).await;
    let chat = Writes::new(&place, &kept).await;
    kept.stop().await.expect("it stops");

    say(&chat.session, "one").await;
    let view = once(&chat.session, |view| at_rest(view) && view.rows.len() == 2).await;

    assert_eq!(read(&view.rows)[1], "Complete: Done.");
    assert_eq!(chat.a(), "new");
    close(&chat.session).await;
}

/// Asks its [`KeptFiles`] about a turn only once it is let.
#[acton_actor]
struct Slow {
    kept: Option<ActorHandle>,
    let_it: Arc<Notify>,
}

/// Keeps files as `kept` does, and lets a turn go only when told to.
async fn slow_to_keep(place: &Place, let_it: &Arc<Notify>) -> (ActorHandle, tempfile::TempDir) {
    let folder = tempfile::tempdir().expect("a folder");
    let config = KeptFilesConfig::new(folder.path());
    let kept = KeptFiles::start(place.ai.runtime(), config).await;
    let mut slow = place.ai.runtime().clone().new_actor::<Slow>();
    slow.model = Slow {
        kept: Some(kept),
        let_it: Arc::clone(let_it),
    };
    slow.act_on::<KeepFilesOf>(|actor, ctx| {
        let kept = actor.model.kept.clone().expect("somebody keeps them");
        let (asked, reply) = (ctx.message().clone(), ctx.reply_envelope());
        Reply::pending(async move { reply.send(kept.ask(asked).await.expect("an answer")).await })
    })
    .act_on::<KeepTurnFiles>(|actor, ctx| {
        let kept = actor.model.kept.clone().expect("somebody keeps them");
        let let_it = Arc::clone(&actor.model.let_it);
        let (asked, reply) = (ctx.message().clone(), ctx.reply_envelope());
        Reply::pending(async move {
            let_it.notified().await;
            reply.send(kept.ask(asked).await.expect("an answer")).await;
        })
    });
    (slow.start().await, folder)
}

#[tokio::test]
async fn a_turn_that_waits_for_its_files_is_stopped_at_once() {
    let place = Place::new(vec![write_a(), Round::text("Done.")]).await;
    let let_it = Arc::new(Notify::new());
    let (slow, _folder) = slow_to_keep(&place, &let_it).await;
    let writes = Writes::new(&place, &slow).await;

    say(&writes.session, "one").await;
    let row = writes.session.view().turn.expect("it runs").row;
    chat(&writes.session).await.send(Stop { row }).await;

    let view = once(&writes.session, |view| {
        at_rest(view) && view.rows.len() == 2
    })
    .await;
    assert_eq!(read(&view.rows), ["> one", "Stopped: "]);
    assert_eq!(writes.a(), "old");
    close(&writes.session).await;

    // The question is not lost with the turn.
    let again = place.open().await;
    let view = again.view();
    assert_eq!(read(&view.rows), ["> one", "Stopped: "]);
    assert_eq!(view.retry(), Some(Retry::TryAgain));
    assert!(place.server.requests().is_empty());
    close(&again).await;
}

#[tokio::test]
async fn a_question_that_never_reached_the_model_is_asked_again_and_saved_once() {
    let place = Place::new(vec![Round::text("Here.")]).await;
    let let_it = Arc::new(Notify::new());
    let (slow, _folder) = slow_to_keep(&place, &let_it).await;
    let writes = Writes::new(&place, &slow).await;
    say(&writes.session, "one").await;

    // It still waits for its files.
    chat(&writes.session).await.stop().await.expect("it stops");
    let stopped = |view: &View| at_rest(view) && view.rows.len() == 2;
    let view = once(&writes.session, stopped).await;
    assert_eq!(read(&view.rows), ["> one", "Stopped: "]);
    assert_eq!(view.retry(), Some(Retry::TryAgain));

    // Once for the turn that nobody waits for any more, and once for this.
    let_it.notify_one();
    chat(&writes.session).await.send(TryAgain).await;
    let_it.notify_one();
    let answered = |view: &View| at_rest(view) && view.rows.len() == 3;
    let view = once(&writes.session, answered).await;
    assert_eq!(read(&view.rows)[2], "Complete: Here.");
    assert_eq!(place.last_request().matches("one").count(), 1);
    close(&writes.session).await;

    let said = read(&place.open().await.view().rows);
    let asked = said.iter().filter(|row| *row == "> one").count();
    assert_eq!(asked, 1, "{said:?}");
    assert_eq!(said.last().map(String::as_str), Some("Complete: Here."));
}
