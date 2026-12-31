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
        self.reply.send(Answered::new(ticket, answer)).await;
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

    /// The same from a conversation.
    fn call_from(&self, from: &ConversationId, tool: &str) -> JoinHandle<ApprovalDecision> {
        let approvals = self.approvals.clone();
        let mut call = invocation(tool);
        call.conversation = Some(from.clone());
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
        ApprovalDecision::Declined { words: None } => "the person declined".to_string(),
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

/// The config's list of tools lets a call run with nobody asked, until the
/// mode becomes `deny`. That comes first, and both ways round the desk says
/// what decided.
#[tokio::test]
async fn a_deny_comes_before_the_allow_list_while_the_runtime_runs() {
    let list = "[tool_policy]\nallow = [\"bash\"]\n";
    let app = App::launch(list, Approvals::as_configured()).await;
    assert_eq!(app.ai.approval_in_force(), ApprovalInForce::Allowlist);
    let ran = app.call("bash").await.expect("decided");
    assert_eq!(ran, ApprovalDecision::AsListed);

    app.set_mode("deny").await;
    let told = refusal(app.call("bash")).await;
    assert!(told.contains("the approval mode refuses"), "{told}");
    assert_eq!(
        app.decided().await,
        [(DecidedBy::Listed, true), (DecidedBy::Mode, false)]
    );
    app.done().await;
}

/// A runtime with nobody to ask refuses by default, which is not a word
/// against the tools that were approved in writing. The settings list
/// shows the refusal, and as a default.
#[tokio::test]
async fn refusing_by_default_leaves_the_listed_tools_running() {
    let app = App::launch("", Approvals::refusing_by_default(["bash"])).await;
    let ran = app.call("bash").await.expect("decided");
    assert_eq!(ran, ApprovalDecision::Approve);
    refusal(app.call("write_file")).await;
    let settings = app.ai.list_settings().await.expect("listed");
    let entry = settings
        .entries
        .iter()
        .find(|entry| entry.key == ["cli", "approval"])
        .expect("the approval mode");
    assert_eq!(entry.value, Some("deny".into()));
    assert_eq!(entry.source, SettingSource::Default);
    app.done().await;

    let written = "[cli]\napproval = \"deny\"\n";
    let app = App::launch(written, Approvals::refusing_by_default(["bash"])).await;
    refusal(app.call("bash")).await;
    app.done().await;
}

/// An application that asks through its own function gets the same rule
/// from the configuration, and so does one that asks nobody.
#[tokio::test]
async fn a_written_deny_comes_before_the_list_without_a_desk_too() {
    acton_ai::tools::sandbox::process::runner::run_if_sandbox_child();
    for written in [true, false] {
        for asks in [true, false] {
            let server = MockServer::start(vec![
                Round::tool_call("call_1", "write_file", json!({"path": "a", "content": "a"})),
                Round::text("done"),
            ])
            .await;
            let mode = if written { "approval = \"deny\"" } else { "" };
            let config: ActonAIConfig = toml::from_str(&format!(
                "default_provider = \"mock\"\n{}\n[sandbox]\nenabled = false\n\
                 [tool_policy]\nallow = [\"write_file\"]\n[cli]\n{mode}\n",
                server.provider_toml("mock", "mock-model")
            ))
            .expect("it parses");
            let folder = tempfile::tempdir().expect("a folder");
            let mut defaults = SafeDefaults::new(folder.path());
            if asks {
                defaults = defaults.ask(|_| async { ApprovalDecision::Approve });
            }
            let ai = ActonAI::builder()
                .app_name("approval-list")
                .with_safe_defaults(config, defaults)
                .expect("the defaults apply")
                .launch()
                .await
                .expect("launches");
            let in_force = if written {
                ApprovalInForce::ChangesRefused
            } else {
                ApprovalInForce::Allowlist
            };
            assert_eq!(ai.approval_in_force(), in_force);
            let conversation = ai.conversation().build().await;
            conversation.send("please").await.expect("the turn ends");
            assert_eq!(folder.path().join("a").exists(), !written, "asks: {asks}");
            ai.shutdown().await.expect("a clean shutdown");
        }
    }
}

/// Each conversation has somebody of its own. Both have a question open at
/// once, and when one of them leaves, only that one's questions are refused.
#[tokio::test]
async fn each_conversation_asks_its_own_person() {
    let mut app = App::launch("", Approvals::as_configured()).await;
    let mut elsewhere = App::launch("", Approvals::as_configured()).await;
    let (first, second) = (ConversationId::new(), ConversationId::new());
    let (here, leash) = watch::channel(());
    let approvals = app.approvals.clone();
    approvals
        .staff_conversation(&first, &app.window, leash)
        .await;
    let (_there, leash) = watch::channel(());
    approvals
        .staff_conversation(&second, &elsewhere.window, leash)
        .await;

    let from_first = app.call_from(&first, "bash");
    let of_first = app.asked().await;
    let from_second = app.call_from(&second, "bash");
    let of_second = elsewhere.asked().await;
    let conversation = |asked: &Asked| asked.question.invocation.conversation.clone();
    assert_eq!(conversation(&of_first), Some(first.clone()));
    assert_eq!(conversation(&of_second), Some(second.clone()));

    drop(here);
    let told = refusal(from_first).await;
    assert!(told.contains("nobody"), "{told}");
    // Nobody is left for it, and the other person is not asked instead.
    refusal(app.call_from(&first, "bash")).await;
    refusal(app.call("bash")).await;

    of_second.answer(Answer::Yes).await;
    let ran = from_second.await.expect("decided");
    assert_eq!(ran, ApprovalDecision::Approve);
    assert!(elsewhere.asked.try_recv().is_err(), "asked once");
    elsewhere.done().await;
    app.done().await;
}

/// "Always" in one conversation says nothing about another, also where one
/// person answers for both.
#[tokio::test]
async fn always_counts_for_the_conversation_it_was_said_in() {
    let mut app = App::launch("", Approvals::as_configured()).await;
    app.approvals.staff(&app.window).await;
    let (first, second) = (ConversationId::new(), ConversationId::new());

    let call = app.call_from(&first, "bash");
    app.asked().await.answer(Answer::Always).await;
    call.await.expect("decided");
    let again = app.call_from(&first, "bash").await.expect("decided");
    assert_eq!(again, ApprovalDecision::Approve);

    let other = app.call_from(&second, "bash");
    app.asked().await.answer(Answer::No).await;
    refusal(other).await;
    assert_eq!(
        app.decided().await,
        [
            (DecidedBy::Person, true),
            (DecidedBy::PersonAlways, true),
            (DecidedBy::Declined, false)
        ]
    );
    app.done().await;
}

/// A question in front of the runtime's staff moves to the conversation's
/// own when somebody opens it, and the next one behind it goes up.
#[tokio::test]
async fn open_questions_move_to_a_conversation_that_gets_its_own_person() {
    let mut app = App::launch("", Approvals::as_configured()).await;
    let mut elsewhere = App::launch("", Approvals::as_configured()).await;
    app.approvals.staff(&app.window).await;
    let (first, second) = (ConversationId::new(), ConversationId::new());

    let from_first = app.call_from(&first, "bash");
    let before = app.asked().await;
    let from_second = app.call_from(&second, "bash");
    // Lets the second call get in line behind the first. Should it come
    // later instead, what follows holds all the same.
    app.approvals.mode().await;

    let (_here, leash) = watch::channel(());
    app.approvals
        .staff_conversation(&first, &elsewhere.window, leash)
        .await;
    let moved = elsewhere.asked().await;
    assert_eq!(moved.question.ticket, before.question.ticket);
    let next = app.asked().await;
    assert_eq!(next.question.invocation.conversation, Some(second));

    moved.answer(Answer::Yes).await;
    next.answer(Answer::Yes).await;
    for call in [from_first, from_second] {
        assert_eq!(call.await.expect("decided"), ApprovalDecision::Approve);
    }
    elsewhere.done().await;
    app.done().await;
}

/// What a person writes with a no reaches the program that asked and
/// whoever listens. With any other answer it reaches nobody.
#[tokio::test]
async fn words_go_with_a_no_and_with_nothing_else() {
    let mut app = App::launch("", Approvals::as_configured()).await;
    let (_open, leash) = watch::channel(());
    app.approvals.staff_while(&app.window, leash).await;

    for answer in [Answer::No, Answer::Yes, Answer::Always] {
        let call = app.call("bash");
        let asked = app.asked().await;
        let ticket = asked.question.ticket;
        let said = Answered::new(ticket, answer).saying(" use spaces ");
        asked.reply.send(said).await;
        let decision = call.await.expect("decided");
        let (expected, words) = match answer {
            Answer::No => {
                let words = Some("use spaces".to_string());
                (
                    ApprovalDecision::Declined {
                        words: words.clone(),
                    },
                    words,
                )
            }
            _ => (ApprovalDecision::Approve, None),
        };
        assert_eq!(decision, expected);
        app.flushed().await;
        let heard = app.record.ask(WhatWasHeard).await.expect("answered").0;
        assert_eq!(heard.last().expect("announced").words, words);
    }
    app.ai.shutdown().await.expect("a clean shutdown");
}

#[tokio::test]
async fn an_agents_own_folder_is_its_own_for_tools_that_work_there_alone() {
    let calls = |id| {
        let content = json!({"path": "src/lib.rs", "content": "new"});
        Round::tool_call(id, "write_file", content)
    };
    let (one, two) = (calls("call_1"), calls("call_2"));
    let rounds = vec![one, Round::text("done"), two, Round::text("done")];
    let server = MockServer::start(rounds).await;
    let config = format!(
        "default_provider = \"mock\"\n{}\n[sandbox]\nenabled = false\n",
        server.provider_toml("mock", "mock-model")
    );
    let config: ActonAIConfig = toml::from_str(&config).expect("it parses");
    let (own, persons) = (tempfile::tempdir(), tempfile::tempdir());
    let (own, persons) = (own.expect("a folder"), persons.expect("a folder"));
    let launch = async |workspace: &std::path::Path| {
        let approvals = Approvals::as_configured().edits_freely_in(own.path());
        let defaults = SafeDefaults::new(workspace).ask_through(&approvals);
        let ai = ActonAI::builder().app_name("own-folder");
        let ai = ai.with_safe_defaults(config.clone(), defaults);
        ai.expect("the defaults apply").launch().await
    };

    let refused = launch(persons.path()).await.expect_err("another folder");
    assert!(refused.to_string().contains("own folder"), "{refused}");

    let ai = launch(own.path()).await.expect("launches");
    let turn = ai.prompt("please").use_builtins();
    turn.collect().await.expect("the turn ends");
    assert!(own.path().join("src/lib.rs").exists());

    // The same call by an agent that works in the person's folder. Nobody
    // is there to ask, so it is refused.
    let turn = ai.prompt("please").use_builtins_in(persons.path());
    turn.collect().await.expect("the turn ends");
    assert!(!persons.path().join("src").exists());
    assert_eq!(server.remaining_rounds(), 0);
    ai.shutdown().await.expect("a clean shutdown");
}
