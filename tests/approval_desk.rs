//! The approval desk, as an application uses it.
//!
//! Under test here: the mode follows the configuration while the runtime
//! runs, an application can be stricter than it, a question says which
//! conversation it is for, a call nobody can answer is refused, and the
//! desk says who decided each call.
//!
//! Nothing sleeps. The person hands each question to the test, which
//! decides when it is answered.

mod mock_llm;

use acton_ai::approval::desk::{
    Answer, Answered, ApprovalRules, Approvals, CallAnswered, DecidedBy, Question,
};
use acton_ai::config::{
    ActonAIConfig, ApprovalMode, Caller, ChangeSettings, SettingChange, SettingSource,
    SettingsOutcome,
};
use acton_ai::policy::{ApprovalDecision, ToolInvocation};
use acton_ai::prelude::*;
use acton_ai::safe_defaults::{ApprovalInForce, SafeDefaults};
use acton_ai::types::{ConversationId, CorrelationId, TurnId};
use mock_llm::{MockServer, Round};
use serde_json::json;
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;

/// A front end's window: hands each question to the test, with the way to
/// answer it.
#[acton_actor]
struct Window {
    asked: Option<mpsc::UnboundedSender<Asked>>,
}

struct Asked {
    question: Question,
    reply: OutboundEnvelope,
}

impl Asked {
    async fn answer(&self, answer: Answer) {
        let ticket = self.question.ticket;
        self.reply.send(Answered { ticket, answer }).await;
    }
}

/// Collects what the desk announces.
#[acton_actor]
struct Record {
    heard: Vec<CallAnswered>,
}

#[acton_message]
struct WhatWasHeard;

#[acton_message]
struct Heard(Vec<CallAnswered>);

impl Request for WhatWasHeard {
    type Response = Heard;
}

struct App {
    ai: ActonAI,
    approvals: Approvals,
    window: ActorHandle,
    record: ActorHandle,
    asked: mpsc::UnboundedReceiver<Asked>,
    folder: tempfile::TempDir,
}

const PROVIDER: &str = "[providers.local]\ntype = \"openai-compatible\"\n\
                        base_url = \"http://127.0.0.1:9/v1\"\nmodel = \"small\"\n\
                        context_window_tokens = 8192\n";

impl App {
    async fn launch(extra: &str, approvals: Approvals) -> Self {
        Self::on(&format!("{PROVIDER}{extra}"), approvals).await
    }

    /// Nobody staffs the desk yet.
    async fn on(config: &str, approvals: Approvals) -> Self {
        acton_ai::tools::sandbox::process::runner::run_if_sandbox_child();
        let folder = tempfile::tempdir().expect("a folder");
        let config: ActonAIConfig = toml::from_str(config).expect("it parses");
        let defaults = SafeDefaults::new(folder.path()).ask_through(&approvals);
        let ai = ActonAI::builder()
            .app_name("approval-desk")
            .with_safe_defaults(config, defaults)
            .expect("the defaults apply")
            .launch()
            .await
            .expect("launches");
        let mut runtime = ai.runtime().clone();

        let (sender, asked) = mpsc::unbounded_channel();
        let mut window = runtime.new_actor::<Window>();
        window.model.asked = Some(sender);
        window.mutate_on_sync::<Question>(|actor, ctx| {
            if let Some(asked) = &actor.model.asked {
                let _ = asked.send(Asked {
                    question: ctx.message().clone(),
                    reply: ctx.reply_envelope(),
                });
            }
        });

        let mut record = runtime.new_actor::<Record>();
        record.mutate_on_sync::<CallAnswered>(|actor, ctx| {
            actor.model.heard.push(ctx.message().clone());
        });
        record.mutate_on::<WhatWasHeard>(|actor, ctx| {
            let heard = Heard(actor.model.heard.clone());
            let reply = ctx.reply_envelope();
            Reply::pending(async move { reply.send(heard).await })
        });
        record.handle().subscribe::<CallAnswered>().await;

        Self {
            ai,
            approvals,
            window: window.start().await,
            record: record.start().await,
            asked,
            folder,
        }
    }

    /// A tool call on its way, which waits as long as the desk does.
    fn call(&self, tool: &str) -> JoinHandle<ApprovalDecision> {
        let approvals = self.approvals.clone();
        let call = invocation(tool);
        tokio::spawn(async move { approvals.decide(call).await })
    }

    async fn asked(&mut self) -> Asked {
        self.asked.recv().await.expect("a question")
    }

    /// Who decided each call so far, and whether it may run.
    async fn decided(&self) -> Vec<(DecidedBy, bool)> {
        self.flushed().await;
        let Heard(heard) = self.record.ask(WhatWasHeard).await.expect("answered");
        heard.iter().map(|one| (one.by, one.ran)).collect()
    }

    async fn flushed(&self) {
        let broker = self.ai.runtime().broker();
        broker.ask(FlushBroadcasts).await.expect("flushed");
    }

    async fn set_mode(&self, mode: &str) -> SettingsOutcome {
        let change = SettingChange::set(["cli", "approval"], mode);
        let outcome = self
            .ai
            .change_settings(ChangeSettings::for_this_run([change], Caller::Person))
            .await
            .expect("answered");
        self.flushed().await;
        outcome
    }

    async fn done(self) {
        self.ai.shutdown().await.expect("a clean shutdown");
    }
}

fn invocation(tool: &str) -> ToolInvocation {
    ToolInvocation::new(
        tool,
        json!({"command": "make"}),
        "call_1",
        CorrelationId::new(),
        TurnId::new(),
    )
}

async fn refusal(call: JoinHandle<ApprovalDecision>) -> String {
    match call.await.expect("decided") {
        ApprovalDecision::Deny { reason } => reason,
        other => panic!("a refusal, not {other:?}"),
    }
}

/// A person tightens the mode while the runtime runs, and the next call is
/// refused by it. A loosening waits for its word, and until then nothing
/// is different.
#[tokio::test]
async fn the_mode_follows_the_configuration_while_the_runtime_runs() {
    let mut app = App::launch("[cli]\napproval = \"ask\"\n", Approvals::as_configured()).await;
    app.approvals.staff(&app.window).await;
    assert_eq!(app.ai.approval_in_force(), ApprovalInForce::Asked);

    let call = app.call("bash");
    app.asked().await.answer(Answer::Yes).await;
    assert_eq!(call.await.expect("decided"), ApprovalDecision::Approve);

    let tightened = app.set_mode("deny").await;
    assert!(matches!(tightened, SettingsOutcome::Changed { .. }));
    assert_eq!(app.approvals.mode().await, Some(ApprovalMode::Deny));
    let told = refusal(app.call("bash")).await;
    assert!(told.contains("the approval mode refuses"), "{told}");

    let SettingsOutcome::Held { ticket, word, .. } = app.set_mode("auto").await else {
        panic!("a loosening waits for its word");
    };
    assert_eq!(app.approvals.mode().await, Some(ApprovalMode::Deny));
    app.ai.confirm_change(ticket, word).await.expect("answered");
    app.flushed().await;
    assert_eq!(app.approvals.mode().await, Some(ApprovalMode::Auto));
    assert_eq!(
        app.call("bash").await.expect("decided"),
        ApprovalDecision::Approve
    );

    assert_eq!(
        app.decided().await,
        [
            (DecidedBy::Person, true),
            (DecidedBy::Mode, false),
            (DecidedBy::Mode, true),
        ]
    );
    app.done().await;
}

/// An application that never changes anything without asking follows a
/// stricter mode and not a looser one.
#[tokio::test]
async fn an_application_can_be_stricter_than_the_mode_and_not_looser() {
    let approvals = Approvals::as_configured().never_unasked();
    let mut app = App::launch("[cli]\napproval = \"auto\"\n", approvals).await;
    app.approvals.staff(&app.window).await;
    assert_eq!(app.approvals.mode().await, Some(ApprovalMode::Ask));

    let call = app.call("bash");
    app.asked().await.answer(Answer::No).await;
    let told = refusal(call).await;
    assert!(told.contains("declined"), "{told}");

    app.set_mode("deny").await;
    assert_eq!(app.approvals.mode().await, Some(ApprovalMode::Deny));
    refusal(app.call("bash")).await;

    assert_eq!(
        app.decided().await,
        [(DecidedBy::Declined, false), (DecidedBy::Mode, false)]
    );
    app.done().await;
}

/// The window closes with one question open and another call waiting. Both
/// are refused, and the model is not told that the person said no. So is a
/// later call, until somebody is there again.
#[tokio::test]
async fn a_call_nobody_can_answer_is_refused_and_says_so() {
    let mut app = App::launch("", Approvals::as_configured()).await;
    let (open, leash) = watch::channel(());
    app.approvals.staff_while(&app.window, leash).await;

    let first = app.call("bash");
    let _on_the_screen = app.asked().await;
    let second = app.call("write_file");
    drop(open);

    for told in [
        refusal(first).await,
        refusal(second).await,
        refusal(app.call("bash")).await,
    ] {
        assert!(told.contains("nobody is there"), "{told}");
        assert!(told.contains("did not decline"), "{told}");
    }

    app.approvals.staff(&app.window).await;
    let call = app.call("bash");
    app.asked().await.answer(Answer::Yes).await;
    assert_eq!(call.await.expect("decided"), ApprovalDecision::Approve);

    let unanswered = (DecidedBy::Unanswered, false);
    assert_eq!(
        app.decided().await,
        [
            unanswered,
            unanswered,
            unanswered,
            (DecidedBy::Person, true)
        ]
    );
    app.done().await;
}

/// A call nobody could read all of never reaches the window, and the
/// record says why it did not run.
#[tokio::test]
async fn a_call_too_long_to_read_is_refused_without_a_question() {
    let mut app = App::launch("", Approvals::as_configured()).await;
    app.approvals.staff(&app.window).await;
    let mut long = invocation("write_file");
    long.arguments = json!({"path": "a", "content": "x".repeat(250_000)});

    let approvals = app.approvals.clone();
    let told = refusal(tokio::spawn(async move { approvals.decide(long).await })).await;
    assert!(told.contains("smaller calls"), "{told}");
    assert!(app.asked.try_recv().is_err());
    assert_eq!(app.decided().await, [(DecidedBy::TooLong, false)]);
    app.done().await;
}

/// Another window takes over while a question is open: it is put to the
/// new one, and the old one closing takes nothing down.
#[tokio::test]
async fn an_open_question_goes_to_whoever_takes_over() {
    let mut app = App::launch("", Approvals::as_configured()).await;
    let (old, leash) = watch::channel(());
    app.approvals.staff_while(&app.window, leash).await;
    let call = app.call("bash");
    let first = app.asked().await;

    app.approvals.staff(&app.window).await;
    let again = app.asked().await;
    assert_eq!(again.question.ticket, first.question.ticket);
    drop(old);
    again.answer(Answer::Yes).await;
    assert_eq!(call.await.expect("decided"), ApprovalDecision::Approve);
    app.done().await;
}

/// A runtime that closes with somebody at the desk does not wait for them
/// to leave.
#[tokio::test]
async fn the_runtime_stops_while_the_window_is_open() {
    let app = App::launch("", Approvals::as_configured()).await;
    let (_open, leash) = watch::channel(());
    app.approvals.staff_while(&app.window, leash).await;
    app.done().await;
}

/// A mode the program fixes is listed as the program's, and one from the
/// configuration as the file's or the default. What is listed is what the
/// desk rules by.
#[tokio::test]
async fn the_settings_list_says_the_mode_in_force_and_who_gave_it() {
    let listed = |app: &App| {
        let ai = app.ai.clone();
        async move {
            let list = ai.list_settings().await.expect("listed");
            let entry = list.get("cli.approval").expect("on the list");
            (entry.value.clone(), entry.source.clone())
        }
    };
    let app = App::launch("", Approvals::new(ApprovalRules::new(ApprovalMode::Deny))).await;
    let (value, _) = listed(&app).await;
    assert_eq!(value, Some("deny".into()));
    assert_eq!(app.approvals.mode().await, Some(ApprovalMode::Deny));
    app.done().await;

    let app = App::launch("", Approvals::as_configured()).await;
    let (_, source) = listed(&app).await;
    assert_eq!(source, SettingSource::Default);
    assert_eq!(app.approvals.mode().await, Some(ApprovalMode::Ask));
    app.done().await;
}

/// Two conversations of one runtime ask for a tool. Each question names
/// its own.
#[tokio::test]
async fn a_question_names_the_conversation_it_is_for() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "write_file", json!({"path": "a", "content": "a"})),
        Round::text("done"),
        Round::tool_call("call_2", "write_file", json!({"path": "b", "content": "b"})),
        Round::text("done"),
    ])
    .await;
    let config = format!(
        "default_provider = \"mock\"\n{}\n[sandbox]\nenabled = false\n",
        server.provider_toml("mock", "mock-model")
    );
    let mut app = App::on(&config, Approvals::as_configured()).await;
    app.approvals.staff(&app.window).await;

    let mut conversations: Vec<ConversationId> = Vec::new();
    let mut calls = Vec::new();
    for file in ["a", "b"] {
        let conversation = app.ai.conversation().build().await;
        conversations.push(conversation.id().clone());
        let turn = tokio::spawn(async move { conversation.send("please").await });
        let asked = app.asked().await;
        assert_eq!(
            asked.question.invocation.conversation.as_ref(),
            conversations.last()
        );
        calls.push(asked.question.invocation.tool_call_id.clone());
        asked.answer(Answer::Yes).await;
        turn.await.expect("no panic").expect("the turn ends");
        assert!(app.folder.path().join(file).exists());
    }
    assert_ne!(conversations[0], conversations[1]);

    app.flushed().await;
    let Heard(heard) = app.record.ask(WhatWasHeard).await.expect("answered");
    let named: Vec<_> = heard.iter().map(|one| one.conversation.clone()).collect();
    assert_eq!(
        named,
        conversations.into_iter().map(Some).collect::<Vec<_>>()
    );
    let heard_calls: Vec<_> = heard.iter().map(|one| one.call.clone()).collect();
    assert_eq!(heard_calls, calls);
    assert_eq!(heard[1].tool, "write_file");
    app.done().await;
}
