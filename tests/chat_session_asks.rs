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
use acton_ai::tools::ToolExecutionFuture;
use mock_llm::{provider_toml, MockServer, Round};
use serde_json::{json, Value};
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
            .with_tool(edit(), |_| async { Ok(json!("edited")) })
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
        self.open_with(name, |conversation| conversation).await
    }

    /// The same, with an agent `lead` that hands on what it is given to
    /// `scout`, which can call `edit`.
    async fn open_with_agents(&self, name: &str) -> Session {
        let scout = AgentConfig::new("You are the scout.").with_name("scout");
        let scout = Agent::create(&self.ai, scout.with_tools(&["edit"]));
        let scout = scout.expect("its tools are there").start().await;
        let to_scout = Delegate::new("ask_scout", "Ask the scout.", &scout);
        let lead = AgentConfig::new("You are the lead.").with_name("lead");
        let lead = Agent::create(&self.ai, lead.with_delegate(to_scout));
        let lead = lead.expect("its delegate is in order").start().await;
        let to_lead = Delegate::new("ask_lead", "Ask the lead.", &lead);
        self.open_with(name, |conversation| {
            let conversation = conversation.with_delegate(to_lead);
            conversation.expect("the name is free")
        })
        .await
    }

    async fn open_with(
        &self,
        name: &str,
        with: impl FnOnce(ConversationBuilder) -> ConversationBuilder,
    ) -> Session {
        let opened = OpenChat::named(name).or_create().ask(&self.store).await;
        let opened = opened.expect("it opens");
        let conversation = opened
            .conversation(&self.ai)
            .with_tool(change(), |_| async { Ok(json!("changed")) });
        let conversation = with(conversation.expect("the name is free")).build().await;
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

/// The same as `change`, for an agent.
fn edit() -> ToolDefinition {
    ToolDefinition {
        name: "edit".to_string(),
        ..change()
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
async fn an_answer_keeps_what_its_agents_asked_the_person() {
    let edits = |id, to| Round::tool_call(id, "edit", json!({ "to": to }));
    let script = vec![
        Round::tool_call("call_1", "ask_lead", json!({"task": "make it blue"})),
        Round::tool_call("call_2", "ask_scout", json!({"task": "make it blue"})),
        edits("call_3", "blue"),
        edits("call_4", "red"),
        Round::text("Blue, and not red."),
        Round::text("The scout made it blue."),
        Round::text("It is blue."),
    ];
    let app = App::new(script).await;
    let session = app.open_with_agents("main").await;
    let _here = session.attend().await;
    say(&session, "make it blue").await;

    // The chat asks to hand the work on, then the lead, and then the scout
    // asks for each edit.
    let mut open = Vec::new();
    for (agent, tool) in [
        (None, "ask_lead"),
        (Some("lead"), "ask_scout"),
        (Some("scout"), "edit"),
        (Some("scout"), "edit"),
    ] {
        let last = open.last().map(|open: &AskedCall| open.ticket);
        let next = |view: &View| view.asked_calls.iter().any(|open| Some(open.ticket) > last);
        let view = once(&session, next).await;
        let call = view.asked_calls[0].clone();
        assert_eq!((call.agent.as_deref(), call.tool.as_str()), (agent, tool));
        let turn = view.turn.expect("it runs");
        assert_eq!(turn.for_agents.len(), open.len());
        if agent.is_some() {
            assert_eq!(call.begun_by.as_ref(), Some(&turn.turn));
            let asked = turn.for_agents.last().expect("it is there");
            assert_eq!(asked.tool.consent, Consent::Unanswered);
        }
        open.push(call);
        let ticket = open.last().expect("it was added").ticket;
        let answers = match open.len() {
            4 => AnswerCall::new(ticket, Answer::No).saying("not red"),
            _ => AnswerCall::new(ticket, Answer::Yes),
        };
        assert!(answer(&session, answers).await);
    }
    // The scout's part came from the lead's turn, and that from the chat's.
    assert_eq!(open[1].delegated_by, open[1].begun_by);
    assert_eq!(open[2].delegated_by.as_ref(), Some(&open[1].turn));

    let kept = answered(&session, 2).await;
    assert_eq!(kept.tools.len(), 1);
    let [lead, yes, no] = &*kept.for_agents else {
        panic!("three calls: {:?}", kept.for_agents);
    };
    assert_eq!((lead.agent.as_str(), &lead.turn), ("lead", &open[1].turn));
    assert_eq!((yes.agent.as_str(), &yes.turn), ("scout", &open[2].turn));
    assert_eq!(yes.tool.arguments, json!({"to": "blue"}));
    assert_eq!(yes.tool.consent, Consent::Allowed);
    assert_eq!(no.tool.consent, Consent::Declined);
    let words = Some("not red".to_string());
    assert_eq!(no.tool.refused, Some(Refused::Declined { words }));

    session.close(CLOSE_LIMIT).await;
    let again = app.open("main").await;
    assert_eq!(last_answer(&again.view()).for_agents, kept.for_agents);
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

/// Asks the person itself, who says no, and has plain words for the model.
#[derive(Debug)]
struct Asks;

impl ToolExecutorTrait for Asks {
    fn execute(&self, _args: Value) -> ToolExecutionFuture {
        Box::pin(async { Ok(json!({"changed": false, "answer": "They said no."})) })
    }

    fn in_words(&self, result: &Value) -> Option<String> {
        result["answer"].as_str().map(ToString::to_string)
    }
}

/// A front end reads the tool's result, live and in a chat opened again. The
/// model reads the same words both times.
#[tokio::test]
async fn a_chat_opened_again_has_the_result_and_the_model_the_words() {
    let app = App::new(vec![
        Round::tool_call("call_1", "ask", json!({})),
        Round::text("I leave it."),
        Round::text("As I said."),
    ])
    .await;
    let with = |conversation: ConversationBuilder| {
        let ask = ToolDefinition {
            name: "ask".to_string(),
            idempotent: true,
            ..change()
        };
        let conversation = conversation.with_tool_executor(ask, Asks);
        conversation.expect("the name is free")
    };
    let model_read = |request: String| {
        let request: Value = serde_json::from_str(&request).expect("JSON");
        let messages = request["messages"].as_array().expect("messages").clone();
        let results = messages.into_iter().filter(|said| said["role"] == "tool");
        results
            .map(|said| said["content"].clone())
            .collect::<Vec<_>>()
    };

    let session = app.open_with("main", with).await;
    let _here = session.attend().await;
    say(&session, "change it").await;
    let ticket = asked(&session).await.ticket;
    assert!(answer(&session, AnswerCall::new(ticket, Answer::Yes)).await);
    let live = answered(&session, 2).await;
    let returned = live.tools[0].result.as_ref().expect("it returned");
    assert_eq!(
        returned.output,
        Some(json!({"changed": false, "answer": "They said no."}))
    );
    assert_eq!(model_read(app.last_request()), [json!("They said no.")]);
    session.close(PATIENCE).await;

    let again = app.open_with("main", with).await;
    assert_eq!(last_answer(&again.view()).tools, live.tools);
    say(&again, "why?").await;
    answered(&again, 4).await;
    assert_eq!(model_read(app.last_request()), [json!("They said no.")]);
}
