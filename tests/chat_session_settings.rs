//! The provider, effort and temperature a person picks in an open chat, as
//! an application outside the CLI sees it.

mod mock_llm;

use std::time::Duration;

use acton_ai::config::conversation::{
    ConversationChoice, ConversationSettings, NotChosen, OpensOn,
};
use acton_ai::config::{from_str, SettingSource};
use acton_ai::llm::{ReasoningEffort, SamplingParams};
use acton_ai::memory::{InitMemoryStore, MemoryStore, PersistenceConfig};
use acton_ai::prelude::*;
use acton_ai::session::chat::{Submit, CLOSE_LIMIT};
use acton_ai::session::choices::{ChoiceMade, ChooseForConversation};
use acton_ai::session::note::Sent;
use acton_ai::session::open::OpenChat;
use acton_ai::session::row::{Answer, Question, What};
use acton_ai::session::sessions::{OpenSession, Session, SessionError, Sessions};
use acton_ai::session::view::View;
use mock_llm::{provider_toml, MockServer, Round};
use tokio::time::timeout;

/// Long enough for anything that is going to happen.
const PATIENCE: Duration = Duration::from_secs(30);

/// A runtime with this configuration, over a store that outlives it.
struct App {
    ai: ActonAI,
    store: ActorHandle,
    sessions: ActorHandle,
}

impl App {
    async fn new(config: &str, folder: &tempfile::TempDir) -> Self {
        let ai = ActonAI::builder().app_name("chat-session-settings");
        let ai = ai.apply_config(from_str(config).expect("a configuration"));
        let ai = ai.expect("it applies").launch().await.expect("it launches");
        let store = MemoryStore::spawn(&mut ai.runtime().clone()).await;
        let path = folder.path().join("sessions.db");
        let config = PersistenceConfig::new(path.to_string_lossy());
        let ready = store.ask(InitMemoryStore { config }).await;
        ready.expect("it answers").result.expect("it opens");
        let sessions = Sessions::start(&ai).await;
        Self {
            ai,
            store,
            sessions,
        }
    }

    async fn open(&self) -> Session {
        self.try_open(None).await.expect("the session starts")
    }

    /// Opens the chat `main`, where the front end was asked for `provider`.
    async fn try_open(&self, provider: Option<&str>) -> Result<Session, SessionError> {
        let opened = OpenChat::named("main").or_create().ask(&self.store).await;
        let opened = opened.expect("it opens");
        let conversation = opened.conversation(&self.ai).build().await;
        let rows = opened.rows(&self.store).await.expect("it is read");
        let mut open = OpenSession::new(&self.ai, &conversation)
            .saved_as(&opened, &self.store)
            .with_rows(rows);
        if provider.is_some() {
            let provider = provider.map(ToString::to_string);
            let settings = opened.settings.clone();
            open = open.with_settings(settings.asked_for(provider, SamplingParams::default()));
        }
        open.ask(&self.sessions).await
    }
}

/// Two providers on this machine, `one` by default.
fn two(one: &MockServer, other: &MockServer) -> String {
    format!(
        "default_provider = \"one\"\n{}{}",
        provider_toml("one", one, "small"),
        provider_toml("other", other, "large")
    )
}

async fn say(session: &Session, text: &str) {
    let chat = session.running().await.expect("it runs");
    let submitted = chat.ask(Submit::new(Question::new(text))).await;
    assert_eq!(submitted.expect("it answers").refused, None);
}

async fn choose(session: &Session, choice: ConversationChoice) -> ChoiceMade {
    let chat = session.running().await.expect("it runs");
    let chosen = chat.ask(ChooseForConversation::new(choice)).await;
    chosen.expect("it answers")
}

/// The same just after its actor stopped, which may still be named as the one
/// that runs.
async fn ask_again(session: &Session, choose: ChooseForConversation) -> ChoiceMade {
    let made = async {
        loop {
            let chat = session.running().await.expect("it runs again");
            if let Ok(made) = chat.ask(choose.clone()).await {
                break made;
            }
            tokio::task::yield_now().await;
        }
    };
    timeout(PATIENCE, made).await.expect("it answers")
}

fn provider(ai: &ActonAI, name: &str) -> ConversationChoice {
    ConversationChoice::provider(&ai.provider_info(name).expect("it is there"))
}

async fn once(session: &Session, wanted: impl Fn(&View) -> bool + Sync) -> View {
    let mut watch = session.watch();
    let seen = timeout(PATIENCE, watch.wait_for(|view| wanted(view))).await;
    match seen {
        Ok(view) => view.expect("the session is there").clone(),
        Err(_) => panic!("it did not come to that: {:#?}", session.view()),
    }
}

/// The answer that ends the chat, once there are so many rows and all are
/// saved.
async fn answered(session: &Session, rows: usize) -> Answer {
    let there = |view: &View| view.rows.len() == rows && view.unsaved.rows.is_empty();
    match once(session, there).await.rows.last().map(|row| &row.what) {
        Some(What::Answer(answer)) => (**answer).clone(),
        other => panic!("no answer: {other:?}"),
    }
}

#[tokio::test]
async fn a_chat_moves_to_another_model_and_is_there_when_it_is_opened_again() {
    let one = MockServer::start(vec![Round::text("I am small.")]).await;
    let other = MockServer::start(vec![Round::text("I am large."), Round::text("Still.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&one, &other), &folder).await;
    let session = app.open().await;
    say(&session, "who are you?").await;
    let by = answered(&session, 2).await.answered_by.expect("it says so");
    assert_eq!((by.model.as_str(), &by.place), ("small", &Sent::Here));

    assert_eq!(
        choose(&session, provider(&app.ai, "other")).await,
        ChoiceMade::Kept
    );
    let high = ConversationChoice::Effort(Some(ReasoningEffort::High));
    assert_eq!(choose(&session, high).await, ChoiceMade::Kept);
    let settings = session.view().settings;
    assert_eq!(settings.provider, OpensOn::Chosen("other".to_string()));
    let list = settings.list.expect("the configuration has answered");
    let effort = list.get("providers.other.reasoning_effort");
    let effort = effort.expect("it is listed");
    assert_eq!(effort.shown, "high");
    assert_eq!(effort.source, SettingSource::Conversation);

    say(&session, "and now?").await;
    let by = answered(&session, 4).await.answered_by.expect("it says so");
    assert_eq!(
        (by.provider.as_str(), by.model.as_str()),
        ("other", "large")
    );
    let sent = other.requests()[0].to_string();
    assert!(
        sent.contains("who are you?") && sent.contains("high"),
        "{sent}"
    );

    session.close(CLOSE_LIMIT).await;
    let again = app.open().await;
    assert_eq!(again.view().settings.own, settings.own);
    say(&again, "still?").await;
    assert_eq!(answered(&again, 6).await.text.as_ref(), "Still.");
}

#[tokio::test]
async fn a_value_a_setting_does_not_take_changes_nothing() {
    let server = MockServer::start(Vec::new()).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&server, &server), &folder).await;
    let session = app.open().await;

    let hot = choose(&session, ConversationChoice::Temperature(Some(9.0))).await;
    assert!(
        matches!(hot, ChoiceMade::Refused(NotChosen::Takes { .. })),
        "{hot:?}"
    );
    assert_eq!(
        *session.view().settings.own,
        ConversationSettings::default()
    );

    session.close(CLOSE_LIMIT).await;
    let missing = app.try_open(Some("gone")).await.map(|_| ());
    let name = "gone".to_string();
    assert_eq!(missing, Err(SessionError::NoProvider { name }));
}

#[tokio::test]
async fn a_chat_that_never_left_this_machine_waits_to_be_told_where_to_go() {
    let server = MockServer::start(vec![Round::text("Here I am.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&server, &server), &folder).await;
    let session = app.open().await;
    assert_eq!(
        choose(&session, provider(&app.ai, "other")).await,
        ChoiceMade::Kept
    );
    session.close(CLOSE_LIMIT).await;
    app.ai.shutdown().await.expect("it shuts down");

    // `other` is gone, and the default would send the chat away.
    let away = "default_provider = \"away\"\n[providers.away]\ntype = \"openai-compatible\"\n\
                base_url = \"http://api.example.com/v1\"\nmodel = \"theirs\"\n";
    let config = format!("{away}{}", provider_toml("one", &server, "small"));
    let app = App::new(&config, &folder).await;
    let session = app.open().await;
    let settings = session.view().settings;
    assert!(
        matches!(settings.provider, OpensOn::AskFirst { .. }),
        "{settings:?}"
    );
    say(&session, "hello?").await;
    let view = once(&session, |view| !view.queue.is_empty()).await;
    assert!(view.turn.is_none() && view.rows.is_empty());

    // It starts again and still waits.
    let chat = session.running().await.expect("it runs");
    chat.stop().await.expect("it stops");
    let moved = ChooseForConversation::new(provider(&app.ai, "one"));
    assert_eq!(ask_again(&session, moved).await, ChoiceMade::Kept);
    let answer = answered(&session, 2).await;
    assert_eq!(answer.text.as_ref(), "Here I am.");
    assert_eq!(answer.answered_by.expect("it says so").provider, "one");
}

#[tokio::test]
async fn a_chat_whose_model_is_added_goes_on_with_it() {
    let server = MockServer::start(vec![Round::text("Large.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&server, &server), &folder).await;
    let added = app.ai.add_model("other", "huge").await;
    let huge = ConversationChoice::provider(&added.expect("it is added"));
    let session = app.open().await;
    assert_eq!(choose(&session, huge).await, ChoiceMade::Kept);
    session.close(CLOSE_LIMIT).await;
    app.ai.shutdown().await.expect("it shuts down");

    let app = App::new(&two(&server, &server), &folder).await;
    let session = app.open().await;
    let chosen = OpensOn::Chosen("other/huge".to_string());
    assert_ne!(session.view().settings.provider, chosen);
    let added = app.ai.add_model("other", "huge").await;
    added.expect("it is added");
    once(&session, |view| view.settings.provider == chosen).await;
    say(&session, "hello").await;
    let answer = answered(&session, 2).await;
    assert_eq!(answer.answered_by.expect("it says so").model, "huge");
}

#[tokio::test]
async fn a_choice_the_store_does_not_keep_counts_until_the_chat_closes() {
    let one = MockServer::start(Vec::new()).await;
    let other = MockServer::start(vec![Round::text("Large.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&one, &other), &folder).await;
    let session = app.open().await;
    app.store.stop().await.expect("it stops");

    let made = choose(&session, provider(&app.ai, "other")).await;
    assert!(
        matches!(made, ChoiceMade::UntilClosed { why: Some(_) }),
        "{made:?}"
    );
    assert!(session.view().settings.unsaved.is_some());
    say(&session, "who are you?").await;
    let there = |view: &View| view.turn.is_none() && view.rows.len() == 2;
    once(&session, there).await;
    assert_eq!(other.requests().len(), 1);
    session.close(CLOSE_LIMIT).await;
}

#[tokio::test]
async fn a_value_saved_as_the_default_is_followed_and_not_kept() {
    let server = MockServer::start(Vec::new()).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&server, &server), &folder).await;
    let session = app.open().await;
    let low = ConversationChoice::Effort(Some(ReasoningEffort::Low));
    assert_eq!(choose(&session, low.clone()).await, ChoiceMade::Kept);
    assert!(session.view().settings.own.written().is_some());

    let chat = session.running().await.expect("it runs");
    let followed = chat.ask(ChooseForConversation::as_configured(low)).await;
    assert_eq!(followed.expect("it answers"), ChoiceMade::Kept);
    let own = session.view().settings.own;
    assert_eq!(own.written(), None);
    assert_eq!(own.sampling().reasoning_effort, Some(ReasoningEffort::Low));
}
