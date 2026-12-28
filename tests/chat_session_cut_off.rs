//! A chat whose program ends in the middle of a turn, and what the next one
//! to open it finds. The program that is killed is this one, started again.

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;

use acton_ai::approval::desk::{ApprovalRules, Approvals, Guard};
use acton_ai::config::conversation::Finds;
use acton_ai::config::{ActonAIConfig, ApprovalMode};
use acton_ai::llm::{ClientRequest, LLMClient, LLMClientResponse, LLMError, ProviderConfig};
use acton_ai::memory::persistence::connect;
use acton_ai::memory::{
    note, InitMemoryStore, ListSessions, LoadTurnNotes, MemoryStore, PersistenceConfig,
    PersistenceError, PersistenceErrorKind, ReleaseSession, SaveSessionTurn, SessionTurnSaved,
};
use acton_ai::messages::{Message, MessageRole, StopReason, ToolCall};
use acton_ai::prelude::*;
use acton_ai::safe_defaults::SafeDefaults;
use acton_ai::session::asked::GuardChat;
use acton_ai::session::chat::{Stop, Submit, TryAgain, CLOSE_LIMIT};
use acton_ai::session::note::{Consent, Ending};
use acton_ai::session::open::{OpenChat, OpenErrorKind, OpenedChat};
use acton_ai::session::row::{Answer, Question, Row, What};
use acton_ai::session::sessions::{OpenSession, Session, Sessions};
use acton_ai::session::view::{Retry, View};
use acton_ai::tools::present_plan::PLAN_NOTE_BESIDE_UPDATE_PLAN;
use serde_json::json;
use tokio::sync::mpsc;
use tokio::time::timeout;

const PATIENCE: Duration = Duration::from_secs(30);

/// The key of the provider, which the tool prints.
const KEY: &str = "sk-live-0123456789abcdef";

/// Where the provider is, which is not on this machine.
const HOST: &str = "models.example.com";

/// Tells the program that is to be killed where its chat is, and what to
/// ask.
const PLACE: &str = "ACTON_AI_TEST_CUT_OFF_PLACE";
const ASKS: &str = "ACTON_AI_TEST_CUT_OFF_ASKS";

/// Tells it, when it is there, to hold the chat to a plan first.
const PLANS: &str = "ACTON_AI_TEST_CUT_OFF_PLANS";

/// What the program that is to be killed says once the store has something.
const SAVED: &str = "the store has: ";

/// Never answers `wait`. For `look` it calls the tool `look` until that has
/// come back twice.
#[derive(Debug)]
struct Model {
    asked: mpsc::UnboundedSender<Vec<Message>>,
}

#[async_trait::async_trait]
impl LLMClient for Model {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        let messages = request.messages;
        // A test that does not look at it has let go of the other end.
        let _ = self.asked.send(messages.to_vec());
        let of_the_person = |message: &&Message| message.role == MessageRole::User;
        let words = messages.iter().rfind(of_the_person).and_then(note::read);
        let words = words.map(|said| said.words).unwrap_or_default();
        let is_result = |message: &&Message| message.role == MessageRole::Tool;
        let looked = messages.iter().filter(is_result).count();
        // What it was asked and never answered stands above it.
        let words = words.lines().last().unwrap_or_default();
        match words {
            "wait" => std::future::pending().await,
            "look" if looked < 2 => {
                let mut asks = LLMClientResponse::new("Looking.", StopReason::ToolUse);
                asks.tool_calls = vec![ToolCall {
                    id: format!("call_{looked}"),
                    name: "look".to_string(),
                    arguments: json!({ "time": looked }),
                }];
                Ok(asks)
            }
            _ => Ok(LLMClientResponse::new(
                format!("That was {words}."),
                StopReason::EndTurn,
            )),
        }
    }

    fn provider_name(&self) -> &'static str {
        "scripted"
    }
}

/// What a [`Between`] does with the first thing that is to be saved.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum First {
    #[default]
    Kept,
    Refused,
}

/// Stands between a session and its store, and says what the store has.
#[acton_actor]
struct Between {
    store: Option<ActorHandle>,
    first: First,
    says: Option<mpsc::UnboundedSender<String>>,
}

/// A program that keeps the chat `main`.
struct App {
    ai: ActonAI,
    store: ActorHandle,
    sessions: ActorHandle,
    /// What the model was sent.
    asked: mpsc::UnboundedReceiver<Vec<Message>>,
    /// The notes the store was given and has.
    saved: mpsc::UnboundedReceiver<String>,
    between: ActorHandle,
}

impl App {
    async fn start(folder: &Path, first: First) -> Self {
        acton_ai::tools::sandbox::process::runner::run_if_sandbox_child();
        let (asks, asked) = mpsc::unbounded_channel();
        let mut provider =
            ProviderConfig::custom("a-model").with_base_url(format!("https://{HOST}"));
        provider.api_key = KEY.to_string();
        // Nobody is asked, and a chat can still be held to a plan.
        let approvals = Approvals::new(ApprovalRules::new(ApprovalMode::Auto));
        let defaults = SafeDefaults::new(folder).ask_through(&approvals);
        let ai = ActonAI::builder()
            .app_name("chat-session-cut-off")
            .with_safe_defaults(ActonAIConfig::default(), defaults)
            .expect("the defaults apply")
            .provider_client("far", provider, std::sync::Arc::new(Model { asked: asks }))
            .launch()
            .await
            .expect("it launches");
        let store = store(&ai, folder).await;
        let (says, saved) = mpsc::unbounded_channel();
        let mut between = ai.runtime().clone().new_actor::<Between>();
        between.model = Between {
            store: Some(store.clone()),
            first,
            says: Some(says),
        };
        between
            .mutate_on::<SaveSessionTurn>(|actor, ctx| {
                let first = std::mem::take(&mut actor.model.first);
                let store = actor.model.store.clone().expect("a store");
                let says = actor.model.says.clone().expect("somebody listens");
                let (save, reply) = (ctx.message().clone(), ctx.reply_envelope());
                Reply::pending(async move {
                    if first == First::Refused {
                        let kind = PersistenceErrorKind::QueryFailed {
                            operation: "save_session_turn".to_string(),
                            message: "the disk is full".to_string(),
                        };
                        let result = Err(PersistenceError::new(kind));
                        return reply.send(SessionTurnSaved { result }).await;
                    }
                    let note = save.turn.note.as_ref().map(|note| note.text.clone());
                    let saved = store.ask(save).await.expect("the store answers");
                    if saved.result.is_ok() {
                        let _ = says.send(note.unwrap_or_default());
                    }
                    reply.send(saved).await;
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
        let sessions = Sessions::start(&ai).await;
        Self {
            ai,
            store,
            sessions,
            asked,
            saved,
            between,
        }
    }

    async fn opened(&self) -> OpenedChat {
        let opened = OpenChat::named("main").or_create().ask(&self.store).await;
        opened.expect("it opens")
    }

    /// The chat, with a tool that comes back at once the first time it is
    /// called and never after that.
    async fn session(&self, opened: &OpenedChat) -> Session {
        let look = ToolDefinition {
            name: "look".to_string(),
            description: "For this test".to_string(),
            input_schema: json!({"type": "object", "properties": {}}),
            idempotent: false,
            parallel: false,
        };
        let conversation = opened
            .conversation(&self.ai)
            .keep_tool_rounds(true)
            .with_tool(look, |asked| async move {
                if asked["time"] != 0 {
                    std::future::pending::<()>().await;
                }
                Ok(json!(format!("a clock and {KEY}")))
            })
            .expect("the name is free")
            .build()
            .await;
        let rows = opened.rows(&self.store).await.expect("it is read");
        OpenSession::new(&self.ai, &conversation)
            .saved_as(opened, &self.between)
            .with_rows(rows)
            .ask(&self.sessions)
            .await
            .expect("the session starts")
    }

    async fn open(&self) -> Session {
        self.session(&self.opened().await).await
    }

    /// Closes the chat. It is free once all of it is passed on.
    async fn close(&self, session: Session) {
        session.close(CLOSE_LIMIT).await;
        self.between.stop().await.expect("it stops");
    }

    /// What the store was given for the chat's turns, as text.
    async fn notes(&self, opened: &OpenedChat) -> Vec<String> {
        let conversation_id = opened.session.conversation_id.clone();
        let notes = self.store.ask(LoadTurnNotes { conversation_id }).await;
        let notes = notes.expect("it answers").result.expect("it is read");
        notes.into_iter().map(|note| note.text).collect()
    }

    /// Waits until the store has a note with this in it.
    async fn has(&mut self, wanted: &str) {
        let has = async {
            while let Some(note) = self.saved.recv().await {
                if note.contains(wanted) {
                    return;
                }
            }
            panic!("the store is gone");
        };
        timeout(PATIENCE, has).await.expect("it is saved");
    }

    /// The request the model was sent last, without the system prompt: who
    /// said it, and what.
    fn last_request(&mut self) -> Vec<(MessageRole, String)> {
        let mut last = None;
        while let Ok(messages) = self.asked.try_recv() {
            last = Some(messages);
        }
        let last = last.expect("the model was asked");
        last.iter()
            .filter(|message| message.role != MessageRole::System)
            .map(|message| (message.role, message.text().into_owned()))
            .collect()
    }
}

async fn store(ai: &ActonAI, folder: &Path) -> ActorHandle {
    let store = MemoryStore::spawn(&mut ai.runtime().clone()).await;
    let config = config(folder);
    let ready = store.ask(InitMemoryStore { config }).await;
    ready.expect("it answers").result.expect("it opens");
    store
}

fn config(folder: &Path) -> PersistenceConfig {
    PersistenceConfig::new(folder.join("sessions.db").to_string_lossy())
}

async fn tell(session: &Session, message: impl ActonMessage) {
    session
        .running()
        .await
        .expect("it runs")
        .send(message)
        .await;
}

async fn say(session: &Session, text: &str) {
    tell(session, Submit::new(Question::new(text))).await;
}

async fn plan_first(session: &Session) {
    let chat = session.running().await.expect("it runs");
    let guarded = chat.ask(GuardChat(Guard::PlanFirst)).await;
    assert!(guarded.expect("it answers").held);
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
    once(session, |view| {
        view.rows.len() == rows && view.turn.is_none() && view.unsaved.rows.is_empty()
    })
    .await
}

fn answer(row: &Row) -> &Answer {
    match &row.what {
        What::Answer(answer) => answer,
        other => panic!("an answer: {other:?}"),
    }
}

/// The program that is killed. It does nothing in an ordinary run.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_program_that_is_killed() {
    let (Ok(place), Ok(asks)) = (std::env::var(PLACE), std::env::var(ASKS)) else {
        return;
    };
    let mut app = App::start(Path::new(&place), First::Kept).await;
    let session = app.open().await;
    if std::env::var_os(PLANS).is_some() {
        plan_first(&session).await;
    }
    say(&session, &asks).await;
    // It is killed long before it gives up.
    while let Ok(Some(note)) = timeout(PATIENCE, app.saved.recv()).await {
        let mut out = std::io::stdout().lock();
        writeln!(out, "\n{SAVED}{note}").expect("somebody reads");
        out.flush().expect("somebody reads");
    }
}

/// Has another program ask this in the chat of `folder`, and kills it once
/// the store has a note with `wanted` in it.
fn cut_off(folder: &Path, asks: &str, wanted: &str) {
    cut_off_with(folder, asks, wanted, &[]);
}

/// The same, with these variables in its environment too.
fn cut_off_with(folder: &Path, asks: &str, wanted: &str, variables: &[(&str, &str)]) {
    let this = std::env::current_exe().expect("this program");
    let mut program = Command::new(this)
        .args(["the_program_that_is_killed", "--exact", "--nocapture"])
        .env(PLACE, folder)
        .env(ASKS, asks)
        .envs(variables.iter().copied())
        .stdout(Stdio::piped())
        .spawn()
        .expect("a process");
    let out = BufReader::new(program.stdout.take().expect("its output"));
    let mut lines = out.lines().map_while(Result::ok);
    let has_it = lines.any(|line| line.starts_with(SAVED) && line.contains(wanted));
    program.kill().expect("it ran");
    program.wait().expect("it is over");
    assert!(has_it, "the program never saved {wanted}");
}

#[tokio::test]
async fn a_chat_that_was_cut_off_before_a_word_comes_back_with_the_message() {
    let folder = tempfile::tempdir().expect("a folder");
    let mut app = App::start(folder.path(), First::Kept).await;
    // An older chat, used after this one was made.
    let main = app.opened().await;
    let name = main.session.name.clone();
    app.store
        .ask(ReleaseSession { name })
        .await
        .expect("it answers");
    let other = OpenChat::named("other").or_create().ask(&app.store).await;
    other.expect("it opens");
    let (_database, conn) = connect(&config(folder.path())).await.expect("it opens");
    let earlier = "UPDATE sessions SET last_active = datetime('now', '-1 hour')
         WHERE name = 'other'";
    conn.execute(earlier, ()).await.expect("a chat");
    let much_earlier = "UPDATE sessions SET last_active = datetime('now', '-2 hours')
         WHERE name = 'main'";
    conn.execute(much_earlier, ()).await.expect("a chat");

    cut_off(folder.path(), "wait", "cut_off");

    // It is the chat used last.
    let listed = app.store.ask(ListSessions).await.expect("it answers");
    assert_eq!(listed.result.expect("it is read")[0].name, "main");
    let opened = app.opened().await;
    assert_eq!(opened.unsaved, 0);
    let session = app.session(&opened).await;
    let view = session.view();
    assert_eq!(view.rows.len(), 2);
    assert_eq!(answer(&view.rows[1]).ending, Ending::CutOff);
    assert_eq!(view.retry(), Some(Retry::TryAgain));

    // The question went to this place, so the chat reaches nobody new.
    let sent = answer(&view.rows[1]).answered_by.clone();
    let settings = &opened.settings;
    let providers = app.ai.providers();
    assert_eq!(sent.expect("it was sent").provider, "far");
    let new = opened
        .new_place(&app.store, settings, &Finds::new(&providers))
        .await;
    assert_eq!(new.expect("it is read"), None);

    // Opening it wrote nothing, and a new message says what happened.
    assert_eq!(app.notes(&opened).await.len(), 1);
    say(&session, "hello").await;
    let view = at_rest(&session, 4).await;
    assert_eq!(&*answer(&view.rows[3]).text, "That was hello.");
    let request = app.last_request();
    assert_eq!(request.len(), 1, "{request:?}");
    let said = &request[0].1;
    assert!(
        said.starts_with("wait") && said.ends_with("hello"),
        "{said}"
    );
    assert!(
        said.contains("was cut off, because the program ended"),
        "{said}"
    );
    app.close(session).await;
}

/// What the model hears of the plan goes in ahead of the question, and both
/// are saved with the turn's beginning.
#[tokio::test]
async fn a_chat_held_to_a_plan_comes_back_with_the_note_before_the_message() {
    let folder = tempfile::tempdir().expect("a folder");
    let mut app = App::start(folder.path(), First::Kept).await;
    cut_off_with(folder.path(), "wait", "cut_off", &[(PLANS, "1")]);

    let opened = app.opened().await;
    assert_eq!(opened.unsaved, 0);
    let session = app.session(&opened).await;
    let view = session.view();
    let [note, question, cut] = &*view.rows else {
        panic!("a note, a question and an answer: {:#?}", view.rows);
    };
    assert!(matches!(&note.what, What::Noted(told) if **told == *PLAN_NOTE_BESIDE_UPDATE_PLAN));
    assert!(matches!(&question.what, What::Question(asked) if &*asked.text == "wait"));
    assert_eq!(answer(cut).ending, Ending::CutOff);
    assert_eq!(view.retry(), Some(Retry::TryAgain));

    // Another message finds both where they were, once.
    say(&session, "hello").await;
    let view = at_rest(&session, 5).await;
    assert_eq!(&*answer(&view.rows[4]).text, "That was hello.");
    let request = app.last_request();
    assert_eq!(request.len(), 1, "{request:?}");
    let said = &request[0].1;
    let place = |wanted: &str| {
        assert_eq!(said.matches(wanted).count(), 1, "{wanted}: {said}");
        said.find(wanted)
    };
    let places = [
        PLAN_NOTE_BESIDE_UPDATE_PLAN,
        "\nwait",
        "because the program ended",
        "\nhello",
    ]
    .map(place);
    assert!(places.is_sorted(), "{said}");
    app.close(session).await;
    let rows = app.opened().await.rows(&app.store).await;
    assert_eq!(rows.expect("it is read").len(), 5);
}

#[tokio::test]
async fn a_chat_that_was_cut_off_during_a_call_knows_its_calls() {
    for tries_again in [true, false] {
        let folder = tempfile::tempdir().expect("a folder");
        let mut app = App::start(folder.path(), First::Kept).await;
        cut_off(folder.path(), "look", "\"time\":1");

        let opened = app.opened().await;
        assert_eq!(opened.unsaved, 4);
        let session = app.session(&opened).await;
        let view = session.view();
        let cut = answer(&view.rows[1]);
        assert_eq!((view.rows.len(), cut.ending), (2, Ending::CutOff));
        assert_eq!(cut.tools.len(), 2);
        assert!(cut.tools[0].result.is_some() && cut.tools[1].result.is_none());
        let notes = app.notes(&opened).await;
        assert!(notes.len() == 1 && !notes[0].contains(KEY), "{notes:?}");

        let rows = if tries_again {
            tell(&session, TryAgain).await;
            3
        } else {
            say(&session, "hello").await;
            4
        };
        let view = at_rest(&session, rows).await;
        let request = app.last_request();
        let roles: Vec<MessageRole> = request.iter().map(|(role, _)| *role).collect();
        let (user, assistant, tool) =
            (MessageRole::User, MessageRole::Assistant, MessageRole::Tool);
        let mut expected = vec![user, assistant, tool, assistant, tool];
        assert!(request[2].1.contains("a clock"), "{request:?}");
        assert!(request[4].1.contains("may have partly run"), "{request:?}");
        if !tries_again {
            expected.push(user);
            let said = &request[5].1;
            assert!(said.contains("because the program ended"), "{said}");
            assert!(
                said.contains("stands above") && said.ends_with("hello"),
                "{said}"
            );
        }
        assert_eq!(roles, expected);

        // All of it is saved now, once.
        app.close(session).await;
        let again = app.opened().await;
        assert_eq!(again.unsaved, 0);
        let shown = again.rows(&app.store).await.expect("it is read");
        let texts = |rows: &[Row]| -> Vec<String> {
            let text = |row: &Row| match &row.what {
                What::Question(asked) => format!("> {}", asked.text),
                What::Answer(answer) => {
                    let calls = answer.tools.len();
                    format!("{:?} {calls} {}", answer.ending, answer.text)
                }
                other => format!("{other:?}"),
            };
            rows.iter().map(text).collect()
        };
        assert_eq!(texts(&shown), texts(&view.rows));
        let calls = again.history.iter();
        let calls = calls.filter(|message| message.role == MessageRole::Tool);
        assert_eq!(calls.count(), 2);
    }
}

#[tokio::test]
async fn a_turn_whose_beginning_was_not_saved_is_saved_when_it_is_over() {
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::start(folder.path(), First::Refused).await;
    let session = app.open().await;
    say(&session, "hello").await;
    let view = at_rest(&session, 2).await;
    assert_eq!(view.unsaved.why, None);
    app.close(session).await;

    let opened = app.opened().await;
    let rows = opened.rows(&app.store).await.expect("it is read");
    assert_eq!(rows.len(), 2);
    assert_eq!(answer(&rows[1]).ending, Ending::Complete);
    let notes = app.notes(&opened).await;
    assert!(
        notes.len() == 1 && !notes[0].contains("cut_off"),
        "{notes:?}"
    );
}

#[tokio::test]
async fn a_second_window_cannot_open_a_chat_whose_turn_runs() {
    let folder = tempfile::tempdir().expect("a folder");
    let mut app = App::start(folder.path(), First::Kept).await;
    let session = app.open().await;
    say(&session, "look").await;
    app.has("\"time\":1").await;

    let second = App::start(folder.path(), First::Kept).await;
    let refused = OpenChat::named("main").ask(&second.store).await;
    let refused = refused.expect_err("it is open");
    let elsewhere = matches!(*refused.kind, OpenErrorKind::Open { here: false, .. });
    assert!(elsewhere, "{refused}");

    // The turn goes on as if nobody had looked, and ends as what it was.
    let row = session.view().turn.expect("it runs").row;
    tell(&session, Stop { row }).await;
    let view = at_rest(&session, 2).await;
    let stopped = answer(&view.rows[1]);
    assert_eq!(stopped.ending, Ending::Stopped);
    assert_eq!(stopped.tools[1].consent, Consent::NotAsked);
    app.close(session).await;
    let rows = OpenChat::named("main").ask(&second.store).await;
    let rows = rows.expect("it is free").rows(&second.store).await;
    let rows = rows.expect("it is read");
    assert_eq!(answer(&rows[1]).ending, Ending::Stopped);
    assert_eq!(answer(&rows[1]).tools.len(), 2);
}
