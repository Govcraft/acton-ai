//! The provider, effort and temperature a person picks in an open chat, as
//! an application outside the CLI sees it.

mod mock_llm;

use std::time::Duration;

use acton_ai::agents::AgentFile;
use acton_ai::approval::SETTINGS_TOOL;
use acton_ai::config::conversation::{
    ConversationChoice, ConversationSettings, NotChosen, OpensOn,
};
use acton_ai::config::tool::{Asker, Proposable, ProposeSetting, SettingsTool};
use acton_ai::config::{
    from_str, Caller, ChangeSettings, SettingChange, SettingSource, SettingsOutcome,
};
use acton_ai::llm::{ReasoningEffort, SamplingParams};
use acton_ai::memory::persistence::connect;
use acton_ai::memory::{
    ContextWindow, ContextWindowConfig, InitMemoryStore, MemoryStore, PersistenceConfig,
    ReleaseSession,
};
use acton_ai::prelude::*;
use acton_ai::providers::ProviderLocation;
use acton_ai::session::asked::{AnswerSetting, SettingAnswer};
use acton_ai::session::back::GoBack;
use acton_ai::session::chat::{Clear, SendNext, Submit, CLOSE_LIMIT};
use acton_ai::session::choices::{ChoiceMade, ChooseForConversation};
use acton_ai::session::next::{NextIsSentWith, NotSaid};
use acton_ai::session::note::Sent;
use acton_ai::session::open::OpenChat;
use acton_ai::session::row::{Answer, Question, What};
use acton_ai::session::sessions::{OpenSession, Session, SessionError, Sessions};
use acton_ai::session::view::View;
use mock_llm::{provider_toml, MockServer, Round};
use serde_json::json;
use tokio::sync::watch;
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
        Self::with(config, folder, |ai| ai).await
    }

    /// The same, with what `code` adds to the configuration.
    async fn with(
        config: &str,
        folder: &tempfile::TempDir,
        code: impl FnOnce(ActonAIBuilder) -> ActonAIBuilder,
    ) -> Self {
        let file = folder.path().join("config.toml");
        std::fs::write(&file, config).expect("a file");
        let ai = ActonAI::builder()
            .app_name("chat-session-settings")
            .config_file(&file)
            .config_records_in(folder.path().join("records"));
        let ai = ai.apply_config(from_str(config).expect("a configuration"));
        let ai = code(ai.expect("it applies"));
        let ai = ai.launch().await.expect("it launches");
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
        self.open_with(provider, |conversation| conversation).await
    }

    /// The same, with a tool named `wait` that returns once `gone` says so.
    async fn open_waiting(&self, gone: watch::Receiver<bool>) -> Session {
        let definition = ToolDefinition {
            name: "wait".to_string(),
            description: "For this test".to_string(),
            input_schema: json!({"type": "object", "properties": {}}),
            idempotent: false,
            parallel: false,
        };
        let wait = move |_| {
            let mut gone = gone.clone();
            async move {
                gone.wait_for(|gone| *gone).await.expect("it is told");
                Ok(json!("Done."))
            }
        };
        let with = |conversation: ConversationBuilder| {
            let conversation = conversation.with_tool(definition, wait);
            conversation.expect("the name is free")
        };
        let opened = self.open_with(None, with).await;
        opened.expect("the session starts")
    }

    async fn open_with(
        &self,
        provider: Option<&str>,
        with: impl FnOnce(ConversationBuilder) -> ConversationBuilder,
    ) -> Result<Session, SessionError> {
        let opened = OpenChat::named("main").or_create().ask(&self.store).await;
        let opened = opened.expect("it opens");
        let tool = SettingsTool::for_runtime(&self.ai)
            .asker(Asker::of_the_chat())
            .may_propose([Proposable::Effort, Proposable::Provider])
            .start()
            .await;
        let conversation = tool.install(opened.conversation(&self.ai));
        let conversation = with(conversation.expect("the name is free"));
        let conversation = conversation.build().await;
        let rows = opened.rows(&self.store).await.expect("it is read");
        let mut open = OpenSession::new(&self.ai, &conversation)
            .saved_as(&opened, &self.store)
            .with_settings_tool(&tool)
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

/// Sends a choice and a message right behind it, and waits for neither.
async fn choose_and_say(session: &Session, choice: ConversationChoice, text: &str) {
    let chat = session.running().await.expect("it runs");
    chat.send(ChooseForConversation::new(choice)).await;
    chat.send(Submit::new(Question::new(text))).await;
}

fn texts(view: &View) -> Vec<String> {
    let waiting = view.queue.waiting().iter();
    waiting.map(|waiting| waiting.text.to_string()).collect()
}

#[tokio::test]
async fn a_message_right_behind_a_move_goes_to_the_new_provider() {
    let one = MockServer::start(Vec::new()).await;
    let other = MockServer::start(vec![Round::text("Large.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&one, &other), &folder).await;
    let session = app.open().await;

    choose_and_say(&session, provider(&app.ai, "other"), "for you alone").await;
    let answer = answered(&session, 2).await;
    assert_eq!(answer.answered_by.expect("it says so").provider, "other");
    assert_eq!(one.requests().len(), 0);
}

#[tokio::test]
async fn a_message_right_behind_a_refused_move_waits_for_the_person() {
    let one = MockServer::start(vec![Round::text("Small.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&one, &one), &folder).await;
    let session = app.open().await;

    // One that this runtime does not have.
    let folder = tempfile::tempdir().expect("a folder");
    let elsewhere = App::new(&provider_toml("gone", &one, "none"), &folder).await;
    let gone = provider(&elsewhere.ai, "gone");
    // The chat hears of both before the configuration can answer.
    let gate = hold_the_chat(&app.ai, &session).await;
    choose_and_say(&session, gone, "for you alone").await;
    gate.send_replace(true);
    let view = once(&session, |view| view.settings.not_made.is_some()).await;
    assert!(!view.settings.choosing && view.queue.is_held());
    assert_eq!(texts(&view), ["for you alone"]);
    assert!(view.rows.is_empty() && view.turn.is_none());
    assert_eq!(one.requests().len(), 0);

    // The person sends it to the old one after all.
    let chat = session.running().await.expect("it runs");
    chat.send(SendNext).await;
    assert_eq!(answered(&session, 2).await.text.as_ref(), "Small.");
    assert_eq!(session.view().settings.not_made, None);
}

#[tokio::test]
async fn a_configuration_that_does_not_answer_holds_a_chat_only_for_a_while() {
    let one = MockServer::start(vec![Round::text("Small.")]).await;
    let other = MockServer::start(Vec::new()).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&one, &other), &folder).await;
    let session = app.open().await;
    once(&session, |view| view.settings.list.is_some()).await;
    app.ai.config_keeper().stop().await.expect("it stops");

    let to = provider(&app.ai, "other");
    choose_and_say(&session, to.clone(), "for you alone").await;
    let view = once(&session, |view| !view.queue.is_empty()).await;
    assert!(view.settings.choosing && view.settings.not_made.is_none());
    assert_eq!(view.retry(), None);

    let view = once(&session, |view| !view.settings.choosing).await;
    let why = view.settings.not_made.as_deref();
    assert_eq!(why, Some(&NotChosen::NoAnswer));
    assert_eq!(texts(&view), ["for you alone"]);
    assert_eq!(view.settings.own.provider(), None);
    assert_eq!((one.requests().len(), other.requests().len()), (0, 0));

    // The next one is told the same, and the chat goes on.
    let refused = ChoiceMade::Refused(NotChosen::NoAnswer);
    assert_eq!(choose(&session, to).await, refused);
    let chat = session.running().await.expect("it runs");
    chat.send(SendNext).await;
    assert_eq!(answered(&session, 2).await.text.as_ref(), "Small.");
}

#[tokio::test]
async fn a_chat_that_starts_again_sends_nothing_that_waited_for_a_choice() {
    let one = MockServer::start(vec![Round::text("Small.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&one, &one), &folder).await;
    let session = app.open().await;
    once(&session, |view| view.settings.list.is_some()).await;
    app.ai.config_keeper().stop().await.expect("it stops");
    choose_and_say(&session, provider(&app.ai, "other"), "for you alone").await;
    once(&session, |view| !view.queue.is_empty()).await;

    let chat = session.running().await.expect("it runs");
    chat.stop().await.expect("it stops");
    let view = once(&session, |view| view.settings.not_made.is_some()).await;
    assert!(!view.settings.choosing && view.queue.is_held());
    assert_eq!(texts(&view), ["for you alone"]);
    assert_eq!(one.requests().len(), 0);
}

#[tokio::test]
async fn a_running_turn_takes_in_nothing_that_was_sent_after_a_move() {
    let first = Round::tool_call("call_1", "wait", json!({}));
    let one = MockServer::start(vec![first, Round::text("Small.")]).await;
    let other = MockServer::start(vec![Round::text("Large.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&one, &other), &folder).await;
    let (go, gone) = watch::channel(false);
    let session = app.open_waiting(gone).await;
    say(&session, "begin").await;
    once(&session, |view| {
        view.turn
            .as_ref()
            .is_some_and(|turn| !turn.tools.is_empty())
    })
    .await;

    let to = provider(&app.ai, "other");
    assert_eq!(choose(&session, to).await, ChoiceMade::Kept);
    say(&session, "for you alone").await;
    go.send(true).expect("it waits");
    let answer = answered(&session, 4).await;
    assert_eq!(answer.answered_by.expect("it says so").provider, "other");
    let sent = one.requests();
    assert_eq!(sent.len(), 2);
    assert!(sent.iter().all(|sent| !sent.to_string().contains("alone")));
}

#[tokio::test]
async fn a_chat_moves_to_a_provider_that_is_only_in_the_code() {
    let one = MockServer::start(Vec::new()).await;
    let mine = MockServer::start(vec![Round::text("I am yours.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    let address = mine.base_url().to_string();
    let config = ProviderConfig::openai_compatible(address, "own");
    let one = provider_toml("one", &one, "small");
    let in_the_file = format!("default_provider = \"one\"\n{one}");
    let app = App::with(&in_the_file, &folder, |ai| {
        ai.provider_named("mine", config)
            .provider_named("away", ProviderConfig::anthropic("a-key"))
    })
    .await;
    let session = app.open().await;

    // By its name alone, the chat still knows that it leaves the machine.
    let moved = choose(&session, ConversationChoice::provider_named("away")).await;
    assert_eq!(moved, ChoiceMade::Kept);
    let own = session.view().settings.own.written();
    assert!(own.expect("it is kept").contains("api.anthropic.com"));

    let moved = choose(&session, provider(&app.ai, "mine")).await;
    assert_eq!(moved, ChoiceMade::Kept);
    say(&session, "who are you?").await;
    let by = answered(&session, 2).await.answered_by.expect("it says so");
    assert_eq!((by.provider.as_str(), by.model.as_str()), ("mine", "own"));

    // It is there again with the chat.
    session.close(CLOSE_LIMIT).await;
    let settings = app.open().await.view().settings;
    assert_eq!(settings.provider, OpensOn::Chosen("mine".to_string()));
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

    // Nor does a provider that nobody has, and the refusal is about that one.
    let gone = || ConversationChoice::provider_named("gone");
    let picked = choose(&session, gone()).await;
    assert!(
        matches!(picked, ChoiceMade::Refused(NotChosen::Takes { .. })),
        "{picked:?}"
    );
    let name = "gone".to_string();
    let refused = ChoiceMade::Refused(NotChosen::NoProvider { name });
    let saved = ChooseForConversation::as_configured(gone());
    assert_eq!(ask_again(&session, saved).await, refused);

    session.close(CLOSE_LIMIT).await;
    let missing = app.try_open(Some("gone")).await.map(|_| ());
    let name = "gone".to_string();
    assert_eq!(missing, Err(SessionError::NoProvider { name }));
}

#[tokio::test]
async fn a_chat_whose_model_is_gone_waits_to_be_told_where_to_go() {
    let server = MockServer::start(vec![Round::text("Hello."), Round::text("Here I am.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&server, &server), &folder).await;
    let session = app.open().await;
    assert_eq!(
        choose(&session, provider(&app.ai, "other")).await,
        ChoiceMade::Kept
    );
    say(&session, "hi").await;
    answered(&session, 2).await;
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
        matches!(&settings.provider, OpensOn::AskFirst { by, at, .. } if by == "away" && at.host() == Some("api.example.com")),
        "{settings:?}"
    );
    say(&session, "hello?").await;
    let view = once(&session, |view| !view.queue.is_empty()).await;
    assert!(view.turn.is_none() && view.rows.len() == 2);

    // It starts again and still waits.
    let chat = session.running().await.expect("it runs");
    chat.stop().await.expect("it stops");
    let moved = ChooseForConversation::new(provider(&app.ai, "one"));
    assert_eq!(ask_again(&session, moved).await, ChoiceMade::Kept);
    let answer = answered(&session, 4).await;
    assert_eq!(answer.text.as_ref(), "Here I am.");
    assert_eq!(answer.answered_by.expect("it says so").provider, "one");
}

/// Has the chat `main` on `other/huge`, which nobody saved, with one answer
/// in it.
async fn on_a_model_nobody_saved(server: &MockServer, folder: &tempfile::TempDir) {
    let app = App::new(&two(server, server), folder).await;
    let added = app.ai.add_model("other", "huge").await;
    let huge = ConversationChoice::provider(&added.expect("it is added"));
    let session = app.open().await;
    assert_eq!(choose(&session, huge).await, ChoiceMade::Kept);
    say(&session, "hi").await;
    answered(&session, 2).await;
    session.close(CLOSE_LIMIT).await;
    app.ai.shutdown().await.expect("it shuts down");
}

#[tokio::test]
async fn a_chat_adds_the_model_it_was_on_again_and_goes_on_with_it() {
    let server = MockServer::start(vec![Round::text("Hello."), Round::text("Large.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    on_a_model_nobody_saved(&server, &folder).await;

    let app = App::new(&two(&server, &server), &folder).await;
    let session = app.open().await;
    // At once, whether or not the model is there by now.
    say(&session, "hello").await;
    let answer = answered(&session, 4).await;
    assert_eq!(answer.answered_by.expect("it says so").model, "huge");
    let settings = session.view().settings;
    assert_eq!(settings.provider, OpensOn::Chosen("other/huge".to_string()));
    assert_eq!(settings.not_added, None);
}

/// `huge` became what `other` answers with, so there is nothing to add.
#[tokio::test]
async fn a_chat_finds_its_model_when_that_became_its_providers_own() {
    let rounds = ["Hello.", "Large.", "Still."].map(Round::text);
    let server = MockServer::start(rounds.to_vec()).await;
    let folder = tempfile::tempdir().expect("a folder");
    on_a_model_nobody_saved(&server, &folder).await;

    let config = two(&server, &server).replace("\"large\"", "\"huge\"");
    assert_ne!(config, two(&server, &server));
    let app = App::new(&config, &folder).await;
    let session = app.open().await;
    assert_eq!(
        session.view().settings.provider,
        OpensOn::Chosen("other".to_string())
    );
    say(&session, "hello").await;
    let by = answered(&session, 4).await.answered_by;
    let by = by.expect("it says so");
    assert_eq!((by.provider.as_str(), by.model.as_str()), ("other", "huge"));

    // What is chosen in the chat is for that provider.
    let high = ConversationChoice::Effort(Some(ReasoningEffort::High));
    assert_eq!(choose(&session, high).await, ChoiceMade::Kept);
    let list = session.view().settings.list;
    let list = list.expect("the configuration has answered");
    let effort = list.get("providers.other.reasoning_effort");
    assert_eq!(effort.expect("it is listed").shown, "high");
    say(&session, "and now?").await;
    answered(&session, 6).await;
    assert!(last_request(&server).contains("high"));
    // A later change of `other` does not move the chat: it asks for `huge`.
    let own = session.view().settings.own;
    assert_eq!(own.provider(), Some("other/huge"));
}

/// Under a cap in dollars a model without a price is refused.
#[tokio::test]
async fn a_model_that_cannot_be_added_again_is_gone_and_the_chat_says_why() {
    let server = MockServer::start(vec![Round::text("Hello."), Round::text("Small.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    on_a_model_nobody_saved(&server, &folder).await;

    let price = |name: &str| {
        format!("\n[providers.{name}.pricing]\ninput_per_mtok = 1.0\noutput_per_mtok = 1.0\n")
    };
    let config = format!(
        "{}{}{}\n[budget]\ntotal_usd = 5.0\n",
        two(&server, &server),
        price("one"),
        price("other")
    );
    let app = App::new(&config, &folder).await;
    let session = app.open().await;
    say(&session, "hello").await;
    let answer = answered(&session, 4).await;
    assert_eq!(answer.answered_by.expect("it says so").provider, "one");
    let settings = session.view().settings;
    let instead = OpensOn::Instead {
        gone: "other/huge".to_string(),
        by: "one".to_string(),
    };
    assert_eq!(settings.provider, instead);
    assert!(settings.not_added.is_some());
    // The chat goes back to its model when that can be had again.
    let own = settings.own;
    assert_eq!(own.provider(), Some("other/huge"));
}

/// What is kept with the chat `main`, which nobody has open.
async fn kept(app: &App) -> Option<String> {
    let chat = OpenChat::named("main").ask(&app.store).await;
    chat.expect("it is there").settings.written()
}

/// The next default moves only chats that are still to begin.
#[tokio::test]
async fn a_chat_keeps_the_model_that_answers_its_first_question() {
    let one = MockServer::start(vec![Round::text("I am small."), Round::text("Still.")]).await;
    let other = MockServer::start(Vec::new()).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&one, &other), &folder).await;
    let session = app.open().await;
    assert_eq!(session.view().settings.own.written(), None);
    session.close(CLOSE_LIMIT).await;
    assert_eq!(kept(&app).await, None, "nothing was said");
    let release = ReleaseSession {
        name: "main".to_string(),
    };
    app.store.ask(release).await.expect("it answers");

    let session = app.open().await;
    say(&session, "who are you?").await;
    answered(&session, 2).await;
    session.close(CLOSE_LIMIT).await;
    app.ai.shutdown().await.expect("it shuts down");

    let config = two(&one, &other).replace("= \"one\"\n", "= \"other\"\n");
    assert_ne!(config, two(&one, &other));
    let app = App::new(&config, &folder).await;
    let session = app.open().await;
    say(&session, "and now?").await;
    let answer = answered(&session, 4).await;
    assert_eq!(answer.answered_by.expect("it says so").provider, "one");
    let own = session.view().settings.own;
    assert_eq!(own.written().as_deref(), Some(r#"{"provider":"one"}"#));

    // Saving another as the default is a choice for this chat as well.
    let chat = session.running().await.expect("it runs");
    let to_other = ChooseForConversation::as_configured(provider(&app.ai, "other"));
    let made = chat.ask(to_other).await.expect("it answers");
    assert_eq!(made, ChoiceMade::Kept);
    session.close(CLOSE_LIMIT).await;
    let kept = kept(&app).await;
    assert_eq!(kept.as_deref(), Some(r#"{"provider":"other"}"#));
}

/// Closing does not wait for an answer that never comes.
#[tokio::test]
async fn a_chat_that_waits_to_be_told_where_to_go_closes_and_keeps_its_model() {
    let server = MockServer::start(vec![Round::text("Hello.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    on_a_model_nobody_saved(&server, &folder).await;
    let away = "default_provider = \"away\"\n[providers.away]\ntype = \"openai-compatible\"\n\
                base_url = \"http://api.example.com/v1\"\nmodel = \"theirs\"\n";
    let app = App::new(away, &folder).await;
    let session = app.open().await;
    say(&session, "hello?").await;
    let view = once(&session, |view| !view.queue.is_empty()).await;
    assert!(matches!(view.settings.provider, OpensOn::AskFirst { .. }));
    timeout(PATIENCE, session.close(CLOSE_LIMIT))
        .await
        .expect("it closes");
    let chat = OpenChat::named("main").ask(&app.store).await;
    let chat = chat.expect("nobody has it open");
    assert_eq!(chat.settings.provider(), Some("other/huge"));
    assert_eq!(server.requests().len(), 1);
}

#[tokio::test]
async fn a_front_end_says_what_answers_in_a_chat_without_a_model() {
    let one = MockServer::start(Vec::new()).await;
    let other = MockServer::start(vec![Round::text("I am large.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&one, &other), &folder).await;
    let conversation = app.ai.conversation().build().await;
    let open = |name: &str| {
        let open = OpenSession::new(&app.ai, &conversation);
        open.standing_in(name).ask(&app.sessions)
    };
    let refused = open("nobody").await.map(|_| ());
    let nobody = SessionError::NoProvider {
        name: "nobody".to_string(),
    };
    assert_eq!(refused, Err(nobody));
    let session = open("other").await.expect("it starts");
    assert_eq!(session.view().settings.provider, OpensOn::Default);
    say(&session, "who are you?").await;
    once(&session, |view| view.turn.is_none() && view.rows.len() == 2).await;
    assert_eq!(other.requests().len(), 1);
    let chosen = OpensOn::Chosen("other".to_string());
    assert_eq!(session.view().settings.provider, chosen);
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

/// A person sees the chat at rest then, and what is saved is not part of
/// what the next question is sent with.
#[tokio::test]
async fn a_chat_that_is_only_being_saved_says_what_comes_next() {
    let slow = Round::text_by_word("This answer takes its time").paced(Duration::from_millis(100));
    let one = MockServer::start(vec![slow]).await;
    let other = MockServer::start(Vec::new()).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&one, &other), &folder).await;
    let session = app.open().await;
    let chat = session.running().await.expect("it runs");
    let said = async || chat.ask(NextIsSentWith).await.expect("it answers").result;
    say(&session, "who are you?").await;
    once(&session, |view| view.turn.is_some()).await;
    assert_eq!(said().await, Err(NotSaid::Busy));

    // Another program writes to the file, and the store waits for it.
    let file = folder.path().join("sessions.db");
    let file = PersistenceConfig::new(file.to_string_lossy());
    let (_db, writes) = connect(&file).await.expect("it opens");
    writes
        .execute("BEGIN IMMEDIATE", ())
        .await
        .expect("it is free");
    let saving = |view: &View| view.turn.is_none() && !view.unsaved.rows.is_empty();
    once(&session, saving).await;
    let next = said().await.expect("nothing is in the way");
    assert_eq!(next.provider, "one");
    assert!(saving(&session.view()), "the store is held up");
    writes.execute("ROLLBACK", ()).await.expect("it ends");
    answered(&session, 2).await;

    // It is what it says once everything is saved.
    assert_eq!(said().await, Ok(next));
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

fn proposes(id: &str, setting: &str, value: &str) -> Round {
    let reason = "It is a hard one.";
    let propose = json!({"setting": setting, "value": value, "reason": reason});
    Round::tool_call(id, SETTINGS_TOOL, json!({ "propose": propose }))
}

/// The proposal that is open next.
async fn proposed(session: &Session) -> ProposeSetting {
    let view = once(session, |view| !view.asked_settings.is_empty()).await;
    assert_eq!(view.asked_settings.len(), 1);
    view.asked_settings[0].clone()
}

/// Whether the answer was taken.
async fn answer(session: &Session, answer: AnswerSetting) -> bool {
    let chat = session.running().await.expect("it runs");
    chat.ask(answer).await.expect("it answers").taken
}

fn last_request(server: &MockServer) -> String {
    let requests = server.requests();
    requests.last().map(ToString::to_string).unwrap_or_default()
}

#[tokio::test]
async fn a_value_the_model_proposes_is_used_in_the_chat_once_the_person_agrees() {
    let one = MockServer::start(vec![
        proposes("call_1", "effort", "high"),
        proposes("call_2", "provider", "other"),
        Round::text("Done."),
    ])
    .await;
    let other = MockServer::start(vec![Round::text("I am large.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&one, &other), &folder).await;
    let session = app.open().await;
    let _here = session.attend().await;
    say(&session, "think harder").await;

    let effort = proposed(&session).await;
    assert_eq!(
        (effort.name, effort.shown.as_str()),
        ("reasoning effort", "high")
    );
    assert_eq!(effort.reason, "It is a hard one.");
    let id = effort.id;
    assert!(
        answer(
            &session,
            AnswerSetting::new(id.clone(), SettingAnswer::ForChat)
        )
        .await
    );
    assert!(!answer(&session, AnswerSetting::new(id, SettingAnswer::No)).await);
    let provider = once(&session, |view| {
        let next = view.asked_settings.first();
        next.is_some_and(|open| open.setting == Proposable::Provider)
    });
    let id = provider.await.asked_settings[0].id.clone();
    assert!(answer(&session, AnswerSetting::new(id, SettingAnswer::ForChat)).await);

    assert_eq!(answered(&session, 2).await.text.as_ref(), "Done.");
    assert!(last_request(&one).contains("The person agreed"));
    let own = session.view().settings.own;
    assert_eq!(own.sampling().reasoning_effort, Some(ReasoningEffort::High));
    say(&session, "and now?").await;
    assert_eq!(answered(&session, 4).await.text.as_ref(), "I am large.");
    session.close(CLOSE_LIMIT).await;
    assert_eq!(app.open().await.view().settings.own, own);
}

#[tokio::test]
async fn a_no_to_a_proposal_reaches_the_model_and_holds_until_the_person_speaks() {
    let script = vec![
        proposes("call_1", "effort", "high"),
        proposes("call_2", "effort", "high"),
        Round::text("As you like."),
        proposes("call_3", "effort", "high"),
        Round::text("Saved."),
    ];
    let server = MockServer::start(script).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&server, &server), &folder).await;
    let session = app.open().await;
    let _here = session.attend().await;
    say(&session, "think").await;

    let id = proposed(&session).await.id;
    let no = AnswerSetting::new(id, SettingAnswer::No).saying("it is too slow");
    assert!(answer(&session, no).await);
    // The second one is not put to them.
    assert_eq!(answered(&session, 2).await.text.as_ref(), "As you like.");
    let sent = last_request(&server);
    assert!(
        sent.contains("it is too slow") && sent.contains("a moment ago"),
        "{sent}"
    );

    // They have spoken. This time they want it for every chat.
    say(&session, "all right then").await;
    let proposal = proposed(&session).await;
    assert!(proposal.can_save);
    assert!(
        answer(
            &session,
            AnswerSetting::new(proposal.id, SettingAnswer::AsDefault)
        )
        .await
    );
    assert_eq!(answered(&session, 4).await.text.as_ref(), "Saved.");
    let file = std::fs::read_to_string(folder.path().join("config.toml")).expect("a file");
    assert!(file.contains("reasoning_effort = \"high\""), "{file}");
    // The chat keeps its model, and no effort of its own.
    let own = session.view().settings.own.written();
    assert_eq!(own.as_deref(), Some(r#"{"provider":"one"}"#));
    let shown = |view: &View| {
        let list = view.settings.list.as_ref();
        let effort = list.and_then(|list| list.get("providers.one.reasoning_effort"));
        effort.is_some_and(|effort| effort.shown == "high")
    };
    once(&session, shown).await;
}

/// What they write with a no is their next message. The model reads it
/// behind the result, once, and acts on it.
#[tokio::test]
async fn words_with_a_no_to_a_proposal_are_the_persons_next_message() {
    let script = vec![
        proposes("call_1", "effort", "high"),
        proposes("call_2", "effort", "medium"),
        proposes("call_3", "effort", "none"),
        Round::text("As you like."),
        Round::text("Later, then."),
    ];
    let server = MockServer::start(script).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&server, &server), &folder).await;
    let session = app.open().await;
    let _here = session.attend().await;
    say(&session, "think").await;
    let read = |request: usize| -> Vec<(String, String)> {
        let messages = server.requests()[request]["messages"].clone();
        let messages = messages.as_array().expect("messages").iter();
        let text = |message: &serde_json::Value, key: &str| {
            message[key].as_str().unwrap_or_default().to_string()
        };
        messages
            .map(|message| (text(message, "role"), text(message, "content")))
            .collect()
    };

    let id = proposed(&session).await.id;
    let no = AnswerSetting::new(id, SettingAnswer::No).saying(" medium is enough ");
    assert!(answer(&session, no).await);
    // A no with words asks for another value as often as not, so two of
    // them do not close the setting.
    let second = proposed(&session).await;
    assert_eq!(second.shown, "medium");
    let sent = read(1);
    let [.., (tool, result), (user, words)] = &sent[..] else {
        panic!("{sent:?}");
    };
    assert_eq!((tool.as_str(), user.as_str()), ("tool", "user"));
    assert!(
        result.starts_with("The person said no") && !result.contains("medium"),
        "{result}"
    );
    assert_eq!(words, "medium is enough");

    let no = AnswerSetting::new(second.id, SettingAnswer::No).saying("or none at all");
    assert!(answer(&session, no).await);
    let third = proposed(&session).await;
    assert_eq!(third.shown, "none");
    let no = AnswerSetting::new(third.id, SettingAnswer::No);
    assert!(answer(&session, no).await);

    let last = answered(&session, 2).await;
    assert_eq!(last.text.as_ref(), "As you like.");
    let said = |answer: &Answer| -> Vec<String> {
        let added = answer.added.iter();
        added.map(|added| added.said.text.to_string()).collect()
    };
    assert_eq!(said(&last), ["medium is enough", "or none at all"]);
    assert!(session.view().queue.is_empty());

    // It is saved as theirs, and is there once.
    session.close(CLOSE_LIMIT).await;
    let again = app.open().await;
    assert_eq!(said(&answered(&again, 2).await), said(&last));
    say(&again, "not today").await;
    answered(&again, 4).await;
    let sent = read(4);
    let words = sent.iter().filter(|(role, _)| role == "user");
    let words: Vec<_> = words.map(|(_, text)| text.as_str()).collect();
    assert_eq!(
        words,
        ["think", "medium is enough", "or none at all", "not today"]
    );
}

#[tokio::test]
async fn a_proposal_is_put_to_nobody_when_nobody_is_there() {
    let script = vec![
        proposes("call_1", "effort", "high"),
        Round::text("I could not ask."),
        proposes("call_2", "effort", "high"),
        Round::text("They left."),
        proposes("call_3", "effort", "high"),
        proposes("call_4", "effort", "high"),
        Round::text("Thank you."),
    ];
    let server = MockServer::start(script).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&server, &server), &folder).await;
    let session = app.open().await;
    say(&session, "think").await;
    assert_eq!(
        answered(&session, 2).await.text.as_ref(),
        "I could not ask."
    );

    let here = session.attend().await;
    say(&session, "again").await;
    proposed(&session).await;
    drop(here);
    assert_eq!(answered(&session, 4).await.text.as_ref(), "They left.");
    assert!(session.view().asked_settings.is_empty());

    // A session that starts again asks whoever is there.
    let _here = session.attend().await;
    say(&session, "once more").await;
    let before = proposed(&session).await.id;
    let chat = session.running().await.expect("it runs");
    chat.stop().await.expect("it stops");
    answered(&session, 6).await;
    assert!(!answer(&session, AnswerSetting::new(before, SettingAnswer::ForChat)).await);
    say(&session, "please").await;
    let id = proposed(&session).await.id;
    assert!(answer(&session, AnswerSetting::new(id, SettingAnswer::ForChat)).await);
    assert_eq!(answered(&session, 8).await.text.as_ref(), "Thank you.");
}

#[tokio::test]
async fn a_chat_that_goes_back_keeps_what_was_chosen_for_it() {
    let one = MockServer::start(vec![Round::text("First.")]).await;
    let other = MockServer::start(Vec::new()).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&one, &other), &folder).await;
    let session = app.open().await;
    say(&session, "one").await;
    answered(&session, 2).await;
    let at = session.view().rows[0].id.clone();
    let chat = session.running().await.expect("it runs");

    // The choice may still be on its way to the store.
    let choose = ChooseForConversation::new(provider(&app.ai, "other"));
    let back = GoBack::conversation(at, "main-before");
    let (made, went) = tokio::join!(
        chat.ask_with_timeout(choose, PATIENCE),
        chat.ask_with_timeout(back, PATIENCE),
    );

    assert_eq!(made.expect("it answers"), ChoiceMade::Kept);
    assert!(went.expect("it answers").goes_on().is_some());
    let settings = app.open().await.view().settings;
    assert_eq!(settings.provider, OpensOn::Chosen("other".to_string()));
}

/// Keeps whoever sends to it waiting until the gate opens.
#[acton_actor]
struct Slow {
    gate: Option<watch::Receiver<bool>>,
}

#[acton_message]
struct Stone;

/// Holds back every broadcast from here on, and returns what lets them go.
async fn hold_the_broker(ai: &ActonAI) -> watch::Sender<bool> {
    let (slow, open) = slow(ai).await;
    slow.subscribe::<Stone>().await;
    // One is in hand, one is in the mailbox, and the broker waits with the
    // third.
    for _ in 0..3 {
        ai.runtime().broker().broadcast(Stone).await;
    }
    open
}

/// Keeps the chat from hearing anything more until the gate opens: it waits
/// to hand over an answer.
async fn hold_the_chat(ai: &ActonAI, session: &Session) -> watch::Sender<bool> {
    let (slow, open) = slow(ai).await;
    // One is in hand, and one is in the mailbox.
    slow.send(Stone).await;
    slow.send(Stone).await;
    let chat = session.running().await.expect("it runs");
    let asks = slow.create_envelope(Some(chat.reply_address()));
    asks.send(Clear).await;
    open
}

/// An actor with room for one message, which stops at each [`Stone`] until
/// the gate opens.
async fn slow(ai: &ActonAI) -> (ActorHandle, watch::Sender<bool>) {
    let (open, gate) = watch::channel(false);
    let mut runtime = ai.runtime().clone();
    let config = ActorConfig::new_with_name("slow")
        .expect("a name")
        .with_inbox_capacity(1);
    let mut slow = runtime.new_actor_with_config::<Slow>(config);
    slow.model.gate = Some(gate);
    slow.mutate_on::<Stone>(|actor, _| {
        let gate = actor.model.gate.clone();
        Reply::pending(async move {
            if let Some(mut gate) = gate {
                let _ = gate.wait_for(|open| *open).await;
            }
        })
    });
    (slow.start().await, open)
}

/// The keeper of the settings waits for the runtime to take a change. A
/// choice for the chat goes by the list it can give meanwhile, and does not
/// wait for the change.
#[tokio::test]
async fn a_choice_is_made_while_a_changed_setting_is_being_taken() {
    let one = MockServer::start(vec![]).await;
    let other = MockServer::start(vec![Round::text("I am large.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&one, &other), &folder).await;
    let session = app.open().await;
    let _here = session.attend().await;
    let gate = hold_the_broker(&app.ai).await;
    let cooler = SettingChange::set(["providers", "one", "temperature"], 0.2);
    let cooler = ChangeSettings::for_this_run([cooler], Caller::Person);
    let mut changing = Box::pin(app.ai.change_settings(cooler));
    assert!(futures::poll!(&mut changing).is_pending());
    while app.ai.settings().await.expect("answered").revision == 0 {}

    assert_eq!(
        choose(&session, provider(&app.ai, "other")).await,
        ChoiceMade::Kept
    );
    assert!(futures::poll!(&mut changing).is_pending(), "still waiting");

    gate.send_replace(true);
    let changed = changing.await.expect("answered");
    assert!(
        matches!(changed, SettingsOutcome::Changed { .. }),
        "{changed:?}"
    );
    say(&session, "who are you?").await;
    assert_eq!(answered(&session, 2).await.text.as_ref(), "I am large.");
}

/// How full the chat is, is said of the model that was asked, of nothing
/// before it is asked, and of no other one.
#[tokio::test]
async fn a_chat_says_how_full_it_is_for_the_model_that_answers() {
    let one = MockServer::start(vec![Round::text("I am small.")]).await;
    let other = MockServer::start(vec![Round::text("I am large.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    let window = ContextWindow::new(ContextWindowConfig {
        max_tokens: 40_000,
        ..ContextWindowConfig::default()
    });
    let app = App::with(&two(&one, &other), &folder, |ai| ai.context_window(window)).await;
    let session = app.open().await;
    assert_eq!(session.view().room, None);

    say(&session, "who are you?").await;
    answered(&session, 2).await;
    let first = once(&session, |view| view.room.is_some()).await.room;
    let first = first.expect("it was measured");
    assert!(first.used > 0 && first.available > first.used, "{first:?}");
    assert_eq!(first.percent(), Some(0));

    let made = choose(&session, provider(&app.ai, "other")).await;
    assert_eq!(made, ChoiceMade::Kept);
    assert_eq!(session.view().room, None);
    say(&session, "and now?").await;
    answered(&session, 4).await;
    let then = once(&session, |view| view.room.is_some()).await.room;
    let then = then.expect("it was measured");
    assert!(then.used > first.used, "{then:?} after {first:?}");

    let chat = session.running().await.expect("it runs");
    chat.ask(Clear).await.expect("it answers");
    once(&session, |view| view.rows.is_empty() && view.room.is_none()).await;
}

/// Looks for faults, with two tools and a model of its own.
fn reviewer(provider: &str) -> AgentFile {
    let mut agent = AgentFile::new("reviewer", "Looks for faults.");
    agent.provider = Some(provider.to_string());
    agent.effort = Some(ReasoningEffort::High);
    agent.tools = Some(vec!["read_file".to_string(), "no_such_tool".to_string()]);
    agent.instructions = "Name the line that is wrong.".to_string();
    agent
}

/// The names of the tools that a request offers.
fn offered(request: &serde_json::Value) -> Vec<String> {
    let tools = request["tools"].as_array().cloned().unwrap_or_default();
    let names = tools.iter().map(|tool| tool["function"]["name"].as_str());
    names
        .map(|name| name.expect("a name").to_string())
        .collect()
}

fn told(request: &serde_json::Value) -> String {
    let first = &request["messages"][0];
    assert_eq!(first["role"], "system", "{request}");
    first["content"].to_string()
}

#[tokio::test]
async fn a_chat_runs_as_an_agent_with_its_model_tools_and_instructions() {
    let one = MockServer::start(vec![Round::text("Small."), Round::text("Small again.")]).await;
    let other = MockServer::start(vec![Round::text("Line 3."), Round::text("Line 4.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    let config = two(&one, &other);
    let app = App::with(&config, &folder, ActonAIBuilder::with_builtins).await;
    let session = app.open().await;
    say(&session, "hi").await;
    let by = answered(&session, 2).await.answered_by.expect("it says so");
    assert_eq!(by.agent, None);
    let everything = offered(&one.requests()[0]);
    assert!(everything.len() > 2, "{everything:?}");

    let agent = reviewer("other");
    let chosen = choose(&session, ConversationChoice::agent(&agent)).await;
    assert_eq!(chosen, ChoiceMade::Kept);
    let settings = session.view().settings;
    assert_eq!(settings.own.agent(), Some(&agent));
    assert_eq!(*settings.tools_not_there, ["no_such_tool".to_string()]);
    // All the chat has, and not only those the agent is held to.
    let mut has = everything.clone();
    has.sort_unstable();
    assert_eq!(*settings.tools, has);
    say(&session, "is it right?").await;
    // A note tells the model of it, ahead of the question.
    let by = answered(&session, 5).await.answered_by.expect("it says so");
    assert_eq!(by.provider, "other");
    assert_eq!(by.agent.as_deref(), Some("reviewer"));
    let request = &other.requests()[0];
    assert_eq!(offered(request), ["read_file"]);
    let system = told(request);
    for says in ["`reviewer`", "Looks for faults.", "Name the line"] {
        assert!(system.contains(says), "{system}");
    }
    assert_eq!(request["reasoning_effort"], "high");

    // It is who it was when it is opened again, whatever became of its file.
    session.close(CLOSE_LIMIT).await;
    let session = app.open().await;
    assert_eq!(session.view().settings.own.agent(), Some(&agent));
    say(&session, "and there?").await;
    answered(&session, 7).await;
    let requests = other.requests();
    assert_eq!(offered(&requests[1]), ["read_file"]);
    assert_eq!(told(&requests[1]), system);

    // And it is nobody in particular again.
    let nobody = choose(&session, ConversationChoice::Agent(None)).await;
    assert_eq!(nobody, ChoiceMade::Kept);
    say(&session, "thanks").await;
    let by = answered(&session, 10)
        .await
        .answered_by
        .expect("it says so");
    assert_eq!((by.provider.as_str(), by.agent.as_deref()), ("one", None));
    let request = &one.requests()[1];
    assert_eq!(offered(request), everything);
    assert!(!request.to_string().contains("Name the line"), "{request}");
    assert_eq!(request["reasoning_effort"], serde_json::Value::Null);
}

/// The person moved the chat, and an agent that says nothing about a model is
/// no reason to send it back to the default.
#[tokio::test]
async fn an_agent_that_names_no_provider_leaves_the_chat_where_the_person_moved_it() {
    let one = MockServer::start(vec![Round::text("Small.")]).await;
    let other = MockServer::start(vec![Round::text("Noted."), Round::text("Again.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&one, &other), &folder).await;
    let session = app.open().await;
    let moved = choose(&session, provider(&app.ai, "other")).await;
    assert_eq!(moved, ChoiceMade::Kept);

    let notes = AgentFile::new("notes", "Keeps notes.");
    let reviewer = ConversationChoice::agent(reviewer("one"));
    for (choices, says) in [
        (vec![ConversationChoice::agent(&notes)], 2),
        (vec![reviewer, ConversationChoice::agent(&notes)], 4),
    ] {
        for choice in choices {
            assert_eq!(choose(&session, choice).await, ChoiceMade::Kept);
        }
        say(&session, "write this down").await;
        let by = answered(&session, says).await.answered_by;
        let by = by.expect("it says so");
        assert_eq!(by.provider, "other");
        assert_eq!(by.agent.as_deref(), Some("notes"));
    }
    assert_eq!(one.requests().len(), 0);
}

/// Nothing goes to another model than the agent's unasked.
#[tokio::test]
async fn an_agent_whose_provider_is_not_there_is_not_run_on_another() {
    let one = MockServer::start(vec![Round::text("Small.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&one, &one), &folder).await;
    let session = app.open().await;

    let gone = ConversationChoice::agent(reviewer("gone"));
    let name = "gone".to_string();
    let refused = ChoiceMade::Refused(NotChosen::NoProvider { name });
    assert_eq!(choose(&session, gone.clone()).await, refused);
    assert_eq!(session.view().settings.own.agent(), None);
    let gate = hold_the_chat(&app.ai, &session).await;
    choose_and_say(&session, gone, "for the reviewer alone").await;
    gate.send_replace(true);
    let view = once(&session, |view| view.settings.not_made.is_some()).await;
    assert_eq!(texts(&view), ["for the reviewer alone"]);

    // The same before a chat is open.
    let providers = app.ai.providers();
    let opened = ConversationSettings::default().running_as(reviewer("gone"), &providers);
    assert!(matches!(opened, Err(NotChosen::NoProvider { .. })));
    session.close(CLOSE_LIMIT).await;
    app.ai.shutdown().await.expect("it shuts down");

    // Its provider was there and is gone later. The one that is left is on
    // this machine, and is asked about all the same.
    let app = App::new(&two(&one, &one), &folder).await;
    let session = app.open().await;
    let there = ConversationChoice::agent(reviewer("other"));
    assert_eq!(choose(&session, there).await, ChoiceMade::Kept);
    session.close(CLOSE_LIMIT).await;
    app.ai.shutdown().await.expect("it shuts down");
    let app = App::new(&provider_toml("one", &one, "small"), &folder).await;
    let session = app.open().await;
    let on = session.view().settings.provider;
    assert!(matches!(on, OpensOn::AskFirst { .. }), "{on:?}");
    say(&session, "hello?").await;
    once(&session, |view| !view.queue.is_empty()).await;
    assert_eq!(one.requests().len(), 0);

    // The person says who answers for it.
    let made = choose(&session, provider(&app.ai, "one")).await;
    assert_eq!(made, ChoiceMade::Kept);
    let by = answered(&session, 2).await.answered_by.expect("it says so");
    assert_eq!(by.provider, "one");
    assert_eq!(by.agent.as_deref(), Some("reviewer"));
}

#[tokio::test]
async fn a_further_model_that_an_agent_names_is_added_for_it() {
    let server = MockServer::start(vec![Round::text("Line 3."), Round::text("Four.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&two(&server, &server), &folder).await;
    let session = app.open().await;
    // Two in a row, so that the second comes while the first is added.
    let chat = session.running().await.expect("it runs");
    for model in ["other/vast", "other/huge"] {
        let choice = ConversationChoice::agent(reviewer(model));
        chat.send(ChooseForConversation::new(choice)).await;
    }
    say(&session, "is it right?").await;
    let by = answered(&session, 2).await.answered_by.expect("it says so");
    assert_eq!(
        (by.provider.as_str(), by.model.as_str()),
        ("other/huge", "huge")
    );
    let settings = session.view().settings;
    assert_eq!(settings.not_added, None);

    // A chat that is not open yet begins as one.
    session.close(CLOSE_LIMIT).await;
    let providers = app.ai.providers();
    let settings = ConversationSettings::default().running_as(reviewer("one/tiny"), &providers);
    let settings = settings.expect("it can be asked for");
    assert_eq!(settings.provider(), Some("one/tiny"));
}

/// Two providers on this machine, and one that is somewhere else.
fn with_one_away(one: &MockServer, other: &MockServer) -> String {
    let away = "[providers.away]\ntype = \"openai-compatible\"\n\
                base_url = \"http://api.example.com/v1\"\nmodel = \"theirs\"\n";
    format!("{}{away}", two(one, other))
}

fn away() -> ProviderLocation {
    let host = "api.example.com".to_string();
    ProviderLocation::Hosted { host }
}

fn not_agreed() -> ChoiceMade {
    ChoiceMade::Refused(NotChosen::SentElsewhere { to: away() })
}

async fn choose_agreed(session: &Session, choice: ConversationChoice) -> ChoiceMade {
    let chat = session.running().await.expect("it runs");
    let choose = ChooseForConversation::new(choice).agreed_to(away());
    chat.ask(choose).await.expect("it answers")
}

#[tokio::test]
async fn a_chat_goes_to_a_new_place_only_where_the_person_agreed_to_it() {
    let one = MockServer::start(vec![Round::text("Hello.")]).await;
    let other = MockServer::start(Vec::new()).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&with_one_away(&one, &other), &folder).await;
    let session = app.open().await;

    // With nothing said there is nothing to send.
    let to_away = || provider(&app.ai, "away");
    assert_eq!(choose(&session, to_away()).await, ChoiceMade::Kept);
    let home = choose(&session, provider(&app.ai, "one")).await;
    assert_eq!(home, ChoiceMade::Kept);
    say(&session, "a secret").await;
    answered(&session, 2).await;

    let runs = |agent: Option<AgentFile>| {
        ConversationChoice::Agent(agent.map(|agent| Box::new(agent.into())))
    };
    for choice in [to_away(), runs(Some(reviewer("away")))] {
        assert_eq!(choose(&session, choice).await, not_agreed());
    }
    let chat = session.running().await.expect("it runs");
    let configured = ChooseForConversation::as_configured(to_away());
    let made = chat.ask(configured).await.expect("it answers");
    assert_eq!(made, not_agreed());
    // A yes to another place is none to this one.
    let host = "api.example.org".to_string();
    let elsewhere = ProviderLocation::Hosted { host };
    let choose_it = ChooseForConversation::new(to_away()).agreed_to(elsewhere);
    let made = chat.ask(choose_it).await.expect("it answers");
    assert_eq!(made, not_agreed());
    let on = |name: &str| OpensOn::Chosen(name.to_string());
    assert_eq!(session.view().settings.provider, on("one"));

    // On this machine nobody has to agree.
    let made = choose(&session, runs(Some(reviewer("other")))).await;
    assert_eq!(made, ChoiceMade::Kept);
    let made = choose_agreed(&session, runs(Some(reviewer("away")))).await;
    assert_eq!(made, ChoiceMade::Kept);
    assert_eq!(session.view().settings.provider, on("away"));
}

/// A front end decides whether to ask from the last view it had, which can
/// be older than what the chat has been told since.
#[tokio::test]
async fn a_choice_right_behind_another_is_held_to_where_the_chat_is_by_then() {
    let one = MockServer::start(vec![Round::text("Hello.")]).await;
    let other = MockServer::start(Vec::new()).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&with_one_away(&one, &other), &folder).await;
    let session = app.open().await;
    let chat = session.running().await.expect("it runs");
    let to = |name: &str| ChooseForConversation::new(provider(&app.ai, name));

    // The first message is on its way, and no view has it yet.
    chat.send(Submit::new(Question::new("a secret"))).await;
    let made = chat.ask(to("away")).await.expect("it answers");
    assert_eq!(made, not_agreed());
    answered(&session, 2).await;

    // The view still says that the chat is there, and it has gone back.
    chat.send(to("away").agreed_to(away())).await;
    chat.send(to("other")).await;
    let made = chat.ask(to("away")).await.expect("it answers");
    assert_eq!(made, not_agreed());
    let settings = session.view().settings;
    assert_eq!(settings.provider, OpensOn::Chosen("other".to_string()));
}

#[tokio::test]
async fn a_chat_that_was_just_opened_again_is_not_sent_away_unasked() {
    let one = MockServer::start(vec![Round::text("Hello.")]).await;
    let other = MockServer::start(Vec::new()).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&with_one_away(&one, &other), &folder).await;
    let session = app.open().await;
    say(&session, "a secret").await;
    answered(&session, 2).await;
    session.close(CLOSE_LIMIT).await;

    let session = app.open().await;
    let to_away = || provider(&app.ai, "away");
    assert_eq!(choose(&session, to_away()).await, not_agreed());
    assert_eq!(choose_agreed(&session, to_away()).await, ChoiceMade::Kept);
}

/// The chat's own model is gone, and nothing is sent to the one that would
/// stand in before the person has said so. An agent there is no yes.
#[tokio::test]
async fn an_agent_does_not_send_a_chat_where_the_person_was_still_to_be_asked() {
    let server = MockServer::start(vec![Round::text("Hello.")]).await;
    let folder = tempfile::tempdir().expect("a folder");
    on_a_model_nobody_saved(&server, &folder).await;
    let config = "default_provider = \"away\"\n[providers.away]\ntype = \"openai-compatible\"\n\
                  base_url = \"http://api.example.com/v1\"\nmodel = \"theirs\"\n";
    let app = App::new(config, &folder).await;
    let session = app.open().await;
    let settings = session.view().settings;
    assert!(matches!(settings.provider, OpensOn::AskFirst { .. }));

    let agent = reviewer("away");
    let providers = app.ai.providers();
    assert_eq!(
        session.view().sent_elsewhere_as(Some(&agent), &providers),
        Some(away())
    );
    let choice = ConversationChoice::agent(&agent);
    assert_eq!(choose(&session, choice.clone()).await, not_agreed());
    let made = choose_agreed(&session, choice).await;
    assert_eq!(made, ChoiceMade::Kept);
}

/// What was meant for the new place waits, and goes when the person says.
#[tokio::test]
async fn a_message_behind_a_choice_nobody_agreed_to_is_held() {
    let one = MockServer::start(vec![Round::text("Hello.")]).await;
    let other = MockServer::start(Vec::new()).await;
    let folder = tempfile::tempdir().expect("a folder");
    let app = App::new(&with_one_away(&one, &other), &folder).await;
    let session = app.open().await;
    say(&session, "a secret").await;
    answered(&session, 2).await;

    choose_and_say(&session, provider(&app.ai, "away"), "and more").await;
    let view = once(&session, |view| view.settings.not_made.is_some()).await;
    let why = NotChosen::SentElsewhere { to: away() };
    assert_eq!(view.settings.not_made.as_deref(), Some(&why));
    assert_eq!(view.queue.waiting().len(), 1);
    assert!(view.turn.is_none());
    assert_eq!(one.requests().len(), 1);
}

/// The model may propose a provider on the person's own network. That is
/// another machine than this one, so the question says so, and a yes to it is
/// a yes to that place.
#[tokio::test]
async fn a_yes_to_a_proposed_provider_on_the_network_sends_the_chat_there() {
    let script = vec![
        proposes("call_1", "provider", "near"),
        Round::text("Say more."),
    ];
    let one = MockServer::start(script).await;
    let other = MockServer::start(Vec::new()).await;
    let folder = tempfile::tempdir().expect("a folder");
    let near = "[providers.near]\ntype = \"openai-compatible\"\n\
                base_url = \"http://10.0.0.5:8000/v1\"\nmodel = \"larger\"\n";
    let config = format!("{}{near}", two(&one, &other));
    let app = App::new(&config, &folder).await;
    let session = app.open().await;
    let _here = session.attend().await;
    say(&session, "a secret").await;

    let asked = proposed(&session).await;
    let host = "10.0.0.5".to_string();
    assert_eq!(
        asked.goes_to,
        Some(ProviderLocation::PrivateNetwork { host })
    );
    let yes = AnswerSetting::new(asked.id, SettingAnswer::ForChat);
    assert!(answer(&session, yes).await, "the answer is taken");
    answered(&session, 2).await;
    let settings = session.view().settings;
    assert_eq!(settings.provider, OpensOn::Chosen("near".to_string()));
}
