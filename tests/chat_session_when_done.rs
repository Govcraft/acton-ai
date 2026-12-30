//! A chat that goes on after its person left it, and closes once its work is
//! over, as an application outside the CLI sees it.

mod mock_llm;

use std::sync::Arc;
use std::time::Duration;

use acton_ai::config::conversation::ConversationChoice;
use acton_ai::config::from_str;
use acton_ai::input::Goes;
use acton_ai::memory::{
    InitMemoryStore, MemoryStore, OperationCompleted, PersistenceConfig, PersistenceError,
    PersistenceErrorKind, ReleaseSession, SaveSessionSettings, SaveSessionTurn, SessionTurnSaved,
};
use acton_ai::prelude::*;
use acton_ai::session::chat::{Submit, CLOSE_LIMIT};
use acton_ai::session::choices::{ChoiceMade, ChooseForConversation};
use acton_ai::session::open::OpenChat;
use acton_ai::session::row::{Question, Row, What};
use acton_ai::session::sessions::{FindSession, OpenSession, Session, Sessions};
use acton_ai::session::view::{StillOpen, View};
use mock_llm::{provider_toml, MockServer, Round};
use serde_json::json;
use tokio::sync::Notify;
use tokio::time::timeout;

/// Long enough for anything that is going to happen.
const PATIENCE: Duration = Duration::from_secs(30);

/// Stands before the store, and refuses to save while it is told to.
#[acton_actor]
struct Gate {
    store: Option<ActorHandle>,
    is_shut: bool,
}

/// To a [`Gate`]. It has done so when it answers.
#[acton_message]
struct Shut(bool);

#[acton_message]
struct IsShut;

impl Request for Shut {
    type Response = IsShut;
}

fn full() -> PersistenceError {
    PersistenceError::new(PersistenceErrorKind::QueryFailed {
        operation: "save".to_string(),
        message: "the disk is full".to_string(),
    })
}

/// Passes `M` on, and what comes back. While the gate is shut the answer is
/// `refused` instead, if there is one.
fn passes<M>(gate: &mut ManagedActor<Idle, Gate>, refused: fn() -> Option<M::Response>)
where
    M: Request + Clone + Send + Sync + 'static,
{
    gate.act_on::<M>(move |actor, ctx| {
        let store = actor.model.store.clone().expect("a store");
        let refused = refused().filter(|_| actor.model.is_shut);
        let (request, reply) = (ctx.message().clone(), ctx.reply_envelope());
        Reply::pending(async move {
            let answer = match refused {
                Some(refused) => refused,
                None => store.ask(request).await.expect("the store answers"),
            };
            reply.send(answer).await;
        })
    });
}

/// A runtime with a session store and its open chats.
struct Place {
    ai: ActonAI,
    store: ActorHandle,
    gate: ActorHandle,
    sessions: ActorHandle,
    _server: MockServer,
    /// Lets the tool `look` return, once each time.
    look: Arc<Notify>,
    /// Told by `look` that it runs, once each time.
    looks: Arc<Notify>,
    _dir: tempfile::TempDir,
}

impl Place {
    async fn new(script: Vec<Round>) -> Self {
        let server = MockServer::start(script).await;
        let dir = tempfile::tempdir().expect("a folder");
        let config = provider_toml("local", &server, "small");
        let file = dir.path().join("config.toml");
        std::fs::write(&file, &config).expect("a file");
        let ai = ActonAI::builder()
            .app_name("chat-session-when-done")
            .config_file(&file)
            .config_records_in(dir.path().join("records"))
            .apply_config(from_str(&config).expect("a configuration"));
        let ai = ai.expect("it applies").launch().await;
        let ai = ai.expect("it launches");
        let mut runtime = ai.runtime().clone();
        let path = dir.path().join("sessions.db");
        let store = MemoryStore::spawn(&mut runtime).await;
        let config = PersistenceConfig::new(path.to_string_lossy());
        let ready = store.ask(InitMemoryStore { config }).await;
        ready.expect("it answers").result.expect("it opens");
        let mut gate = runtime.new_actor::<Gate>();
        gate.model.store = Some(store.clone());
        gate.mutate_on::<Shut>(|actor, ctx| {
            actor.model.is_shut = ctx.message().0;
            let reply = ctx.reply_envelope();
            Reply::pending(async move { reply.send(IsShut).await })
        });
        passes::<SaveSessionTurn>(&mut gate, || {
            Some(SessionTurnSaved {
                result: Err(full()),
            })
        });
        passes::<SaveSessionSettings>(&mut gate, || {
            Some(OperationCompleted {
                operation: "save",
                result: Err(full()),
            })
        });
        passes::<ReleaseSession>(&mut gate, || None);
        Self {
            gate: gate.start().await,
            sessions: Sessions::start(&ai).await,
            ai,
            store,
            _server: server,
            look: Arc::default(),
            looks: Arc::default(),
            _dir: dir,
        }
    }

    /// Opens the chat `main`, as an application does. Nobody else may have
    /// it open.
    async fn open(&self) -> Session {
        // Whatever the gate had to pass on has arrived then.
        self.shut(false).await;
        let opened = OpenChat::named("main")
            .or_create()
            .ask(&self.store)
            .await
            .expect("it opens");
        let definition = ToolDefinition {
            name: "look".to_string(),
            description: "For this test".to_string(),
            input_schema: json!({"type": "object", "properties": {}}),
            idempotent: false,
            parallel: false,
        };
        let (look, looks) = (Arc::clone(&self.look), Arc::clone(&self.looks));
        let conversation = opened
            .conversation(&self.ai)
            .with_tool(definition, move |_| {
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
            .saved_as(&opened, &self.gate)
            .with_rows(rows)
            .ask(&self.sessions)
            .await
            .expect("the session starts")
    }

    /// Opens it with a turn that waits in the tool `look`.
    async fn open_at_work(&self) -> Session {
        let session = self.open().await;
        say(&session, "one").await;
        let looks = timeout(PATIENCE, self.looks.notified()).await;
        looks.expect("the tool is called");
        session
    }

    async fn shut(&self, is_shut: bool) {
        self.gate.ask(Shut(is_shut)).await.expect("it answers");
    }

    async fn is_open(&self) -> bool {
        let found = self.sessions.ask(FindSession::named("main")).await;
        found.expect("it answers").session.is_some()
    }
}

fn looks() -> Round {
    Round::tool_call("call_1", "look", json!({}))
}

async fn say(session: &Session, text: &str) {
    let chat = session.running().await.expect("it runs");
    let submitted = chat.ask(Submit::new(Question::new(text))).await;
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

/// Nothing runs, and all is saved.
fn at_rest(view: &View) -> bool {
    view.turn.is_none() && view.queue.is_empty() && view.unsaved.rows.is_empty()
}

/// Waits until the chat has closed by itself, and nothing is left of it.
async fn closed_by_itself(session: &Session) -> View {
    let view = once(session, |view| view.closing).await;
    assert!(!session.stay_open().await, "it is too late for that");
    view
}

/// The rows, one line each.
fn read(rows: &[Row]) -> Vec<String> {
    rows.iter()
        .map(|row| match &row.what {
            What::Question(asked) => format!("> {}", asked.text),
            What::Answer(answer) => format!("{:?}: {}", answer.ending, answer.text),
            other => format!("{other:?}"),
        })
        .collect()
}

#[tokio::test]
async fn a_chat_that_is_left_ends_its_work_and_closes() {
    let place = Place::new(vec![looks(), Round::text("First."), Round::text("Second.")]).await;
    let session = place.open_at_work().await;
    assert_eq!(session.close_when_done().await, Some(StillOpen::Works));
    assert_eq!(session.view().still_open, Some(StillOpen::Works));
    // The one who left may still think of something.
    let two = Submit::new(Question::new("two")).going(Goes::AfterTheTurn);
    let chat = session.running().await.expect("it runs");
    let submitted = chat.ask(two).await.expect("it answers");
    assert_eq!(submitted.refused, None);
    place.look.notify_one();

    let left = closed_by_itself(&session).await;
    assert_eq!(left.still_open, None);
    assert!(!place.is_open().await);
    let again = place.open().await;
    let said = ["> one", "Complete: First.", "> two", "Complete: Second."];
    assert_eq!(read(&again.view().rows), said);
    // With nothing to do, it closes at once.
    assert_eq!(again.close_when_done().await, None);
    assert!(!again.stay_open().await);
    assert!(!place.is_open().await);
}

#[tokio::test]
async fn a_person_who_comes_back_in_time_finds_the_chat_open() {
    let place = Place::new(vec![looks(), Round::text("First."), Round::text("Second.")]).await;
    let session = place.open_at_work().await;
    session.close_when_done().await;

    assert!(session.stay_open().await);
    assert_eq!(session.view().still_open, None);
    place.look.notify_one();
    once(&session, |view| at_rest(view) && view.rows.len() == 2).await;
    // It would have closed by now.
    say(&session, "two").await;
    once(&session, |view| at_rest(view) && view.rows.len() == 4).await;
    assert!(place.is_open().await);
}

#[tokio::test]
async fn whoever_comes_as_the_chat_closes_can_open_it_again_or_has_it() {
    let place = Place::new(Vec::new()).await;
    for _ in 0..20 {
        let session = place.open().await;
        let (still_open, stays) = tokio::join!(session.close_when_done(), session.stay_open());
        if stays {
            // It heard that first, or never began to close.
            session.close(CLOSE_LIMIT).await;
        } else {
            assert_eq!(still_open, None);
        }
        assert!(session.handle().is_none());
        assert_eq!(session.close_when_done().await, None);
        assert!(session.hold_open().await.is_none());
    }
    // A chat that closed is free to open.
    place.open().await.close(CLOSE_LIMIT).await;
}

#[tokio::test]
async fn a_message_that_crosses_with_the_close_is_answered_or_not_taken() {
    let script = (0..20).map(|_| Round::text("Here.")).collect();
    let place = Place::new(script).await;
    let mut taken = 0;
    for _ in 0..20 {
        let session = place.open().await;
        let chat = session.running().await.expect("it runs");
        let submit = Submit::new(Question::new("there?"));
        let (_, submitted) = tokio::join!(session.close_when_done(), chat.ask(submit));
        // An actor that has stopped takes nothing.
        let is_taken = submitted.is_ok_and(|submitted| submitted.refused.is_none());
        taken += usize::from(is_taken);
        closed_by_itself(&session).await;
    }
    let rows = read(&place.open().await.view().rows);
    assert_eq!(rows.len(), 2 * taken, "{rows:?}");
}

#[tokio::test]
async fn a_chat_stays_open_with_an_answer_the_store_refused() {
    let place = Place::new(vec![Round::text("First.")]).await;
    let session = place.open().await;
    place.shut(true).await;
    say(&session, "one").await;
    session.close_when_done().await;
    let not_saved = |view: &View| view.still_open == Some(StillOpen::NotSaved);
    let view = once(&session, not_saved).await;
    assert_eq!(view.unsaved.rows.len(), 1);
    assert!(view.unsaved.why.is_some());

    // Told again, it tries again.
    assert_eq!(session.close_when_done().await, Some(StillOpen::Works));
    once(&session, not_saved).await;
    place.shut(false).await;
    session.close_when_done().await;
    closed_by_itself(&session).await;
    let said = ["> one", "Complete: First."];
    assert_eq!(read(&place.open().await.view().rows), said);
}

#[tokio::test]
async fn a_chat_stays_open_with_a_setting_the_store_refused() {
    let place = Place::new(Vec::new()).await;
    let session = place.open().await;
    place.shut(true).await;
    let chat = session.running().await.expect("it runs");
    let choice = ConversationChoice::Temperature(Some(0.5));
    let made = chat.ask(ChooseForConversation::new(choice)).await;
    let made = made.expect("it answers");
    assert!(
        matches!(made, ChoiceMade::UntilClosed { why: Some(_) }),
        "{made:?}"
    );

    assert_eq!(session.close_when_done().await, Some(StillOpen::Works));
    let not_saved = |view: &View| view.still_open == Some(StillOpen::NotSaved);
    once(&session, not_saved).await;
    place.shut(false).await;
    assert_eq!(session.close_when_done().await, Some(StillOpen::Works));
    closed_by_itself(&session).await;
    let settings = place.open().await.view().settings;
    assert!(settings.unsaved.is_none());
    assert!(format!("{settings:?}").contains("0.5"), "{settings:?}");
}

#[tokio::test]
async fn a_chat_that_is_not_saved_closes_only_when_it_is_told_to() {
    let place = Place::new(vec![Round::text("First.")]).await;
    let conversation = place.ai.conversation().build().await;
    let session = OpenSession::new(&place.ai, &conversation)
        .ask(&place.sessions)
        .await
        .expect("the session starts");
    say(&session, "one").await;
    once(&session, |view| at_rest(view) && view.rows.len() == 2).await;
    assert_eq!(session.close_when_done().await, Some(StillOpen::NotSaved));
    assert!(session.close(CLOSE_LIMIT).await.closing);
}

#[tokio::test]
async fn a_chat_stays_open_while_somebody_holds_it() {
    let place = Place::new(Vec::new()).await;
    let session = place.open().await;
    let one = session.hold_open().await.expect("it is open");
    let other = session.hold_open().await.expect("it is open");
    assert_eq!(session.close_when_done().await, Some(StillOpen::HeldOpen));

    drop(one);
    // Also when the actor that counts them is another one.
    let chat = session.running().await.expect("it runs");
    chat.stop().await.expect("it stops");
    assert_eq!(session.close_when_done().await, Some(StillOpen::HeldOpen));
    drop(other);
    closed_by_itself(&session).await;
}

#[tokio::test]
async fn a_chat_that_was_left_closes_also_when_its_actor_starts_again() {
    let place = Place::new(vec![looks()]).await;
    let session = place.open_at_work().await;
    session.close_when_done().await;

    let chat = session.running().await.expect("it runs");
    chat.stop().await.expect("it stops");

    closed_by_itself(&session).await;
    let rows = read(&place.open().await.view().rows);
    assert_eq!(rows, ["> one", "Stopped: "]);
}
