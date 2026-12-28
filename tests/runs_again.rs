//! Running a turn of a conversation again, as an application asks for it.
//!
//! Under test here: runs of two conversations go on at once and each front
//! end hears its own, runs that cost money wait for a yes, a plan starts
//! once, and stopping ends every run with nobody left waiting.
//!
//! Nothing sleeps. The model says when it was asked and waits to be let go.
//! What a run may do to the person's files is tested through the command
//! line, in `cli_chat_receipt`, which has a sandbox to try.

use std::path::Path;
use std::sync::Arc;

use acton_ai::again::{
    AgainErrorKind, Difference, Doubt, NeedsYes, NotOnRecord, PlanRuns, PlanTurn, PromptFrom, Run,
    RunEnding, RunFinished, RunPlan, RunSet, RunsAgain, RunsConfig, RunsFinished, SentWith,
    StartRuns, StopRuns, ToolsRun, MOST_RUNS,
};
use acton_ai::agreements::FileShown;
use acton_ai::case::{Cases, CasesConfig, Expect, KeepWritten};
use acton_ai::config::{ActonAIConfig, SandboxFileConfig};
use acton_ai::memory::{
    CreateSession, DeleteSession, InitMemoryStore, MemoryStore, PersistenceConfig,
};
use acton_ai::prelude::*;
use acton_ai::record::{
    KeepConversation, RecordsConfig, RecordsRemoved, RecordsRemover, RunRecord, TurnBegan,
    TurnEnding, TurnOver, TurnRecords, WhenKept,
};
use serde_json::{json, Value};
use tokio::sync::{mpsc, Semaphore};

/// The key a model is called with, which no record may hold.
const KEY: &str = "sk-a-key-that-is-nobodys-0123456789";

/// A model that says what it was asked, waits to be let go, and answers
/// with the question's last word and the key it was called with.
#[derive(Debug)]
struct Echo {
    asked: mpsc::UnboundedSender<Vec<Message>>,
    go: Arc<Semaphore>,
}

#[async_trait]
impl LLMClient for Echo {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        let _ = self.asked.send(request.messages.to_vec());
        let _go = self.go.acquire().await.expect("the test holds it open");
        let said = request.messages.last().expect("a message");
        let question = said.content.to_string();
        let last = question.split_whitespace().last().unwrap_or_default();
        Ok(
            LLMClientResponse::new(format!("It is {last}. {KEY}"), StopReason::EndTurn).with_usage(
                Usage {
                    input_tokens: 1_000,
                    output_tokens: 10,
                    ..Usage::default()
                },
            ),
        )
    }

    fn provider_name(&self) -> &'static str {
        "echo"
    }
}

/// An application with one model, a folder for records and a workspace
/// that is in no repository.
struct App {
    ai: ActonAI,
    runs: ActorHandle,
    records: ActorHandle,
    cases: ActorHandle,
    asked: mpsc::UnboundedReceiver<Vec<Message>>,
    go: Arc<Semaphore>,
    dir: tempfile::TempDir,
}

/// The sandbox needs a second copy of this program, which a test is not.
fn unsandboxed() -> ActonAIConfig {
    ActonAIConfig {
        sandbox: Some(SandboxFileConfig {
            enabled: Some(false),
            ..SandboxFileConfig::default()
        }),
        ..ActonAIConfig::default()
    }
}

async fn app(priced: bool) -> App {
    let dir = tempfile::tempdir().expect("a folder");
    std::fs::create_dir(dir.path().join("work")).expect("a workspace");
    let (asks, asked) = mpsc::unbounded_channel();
    let go = Arc::new(Semaphore::new(0));
    let model = Arc::new(Echo {
        asked: asks,
        go: Arc::clone(&go),
    });
    // What the configuration cannot hold, for the application's own runtime
    // and for each run's.
    let adds = move |builder: ActonAIBuilder| {
        // Nothing is sent there: the client answers. It says that a run
        // stays on this machine.
        let provider = ProviderConfig::custom("scripted-model");
        let mut provider = provider.with_base_url("http://127.0.0.1:1");
        provider.api_key = KEY.to_string();
        builder
            .provider_client("mine", provider, model.clone())
            .default_provider("mine")
    };
    let mut builder = adds(ActonAI::builder().app_name("runs-again"));
    if priced {
        // An audit trail as well: it has one writer, and a run is another.
        builder = builder
            .pricing("mine", ModelPricing::from_dollars_per_mtok(3.0, 15.0))
            .audit_to(dir.path().join("audit.jsonl"));
    }
    let ai = builder.launch().await.expect("the runtime launches");
    let how = RunsConfig::new(dir.path().join("again"), unsandboxed())
        .building(adds)
        .with_limit_mb(1);
    let turns = RecordsConfig::new(dir.path().join("turns"));
    let records = TurnRecords::start(&ai, turns).await;
    let dataset = CasesConfig::new(dir.path().join("cases.jsonl"));
    let cases = Cases::start(&ai, &records, dataset.without_suggestions()).await;
    let runs = RunsAgain::start(&ai, how.reading(&records, &cases)).await;
    App {
        ai,
        runs,
        records,
        cases,
        asked,
        go,
        dir,
    }
}

/// What a front end hears of its runs.
#[derive(Debug)]
enum Heard {
    Ran(RunFinished),
    Over(RunsFinished),
}

#[acton_actor]
struct FrontEnd {
    tell: Option<mpsc::UnboundedSender<Heard>>,
}

async fn front_end(ai: &ActonAI) -> (ActorHandle, mpsc::UnboundedReceiver<Heard>) {
    let (tell, heard) = mpsc::unbounded_channel();
    let mut front_end = ai.runtime().clone().new_actor::<FrontEnd>();
    front_end.model.tell = Some(tell);
    front_end.act_on_sync::<RunFinished>(|actor, ctx| {
        let tell = actor.model.tell.as_ref().expect("set before the start");
        let _ = tell.send(Heard::Ran(ctx.message().clone()));
    });
    front_end.act_on_sync::<RunsFinished>(|actor, ctx| {
        let tell = actor.model.tell.as_ref().expect("set before the start");
        let _ = tell.send(Heard::Over(ctx.message().clone()));
    });
    (front_end.start().await, heard)
}

/// Every run as it was reported, and what they came to.
async fn all_of(heard: &mut mpsc::UnboundedReceiver<Heard>) -> (Vec<RunFinished>, RunsFinished) {
    let mut ran = Vec::new();
    loop {
        match heard.recv().await.expect("the front end is there") {
            Heard::Ran(run) => ran.push(run),
            Heard::Over(over) => return (ran, over),
        }
    }
}

/// The record of a turn that was asked `question`, as `TurnRecords` keeps
/// one.
fn turn(question: &str) -> (TurnId, Arc<RunRecord>) {
    let id = TurnId::new();
    let record = json!({
        "schemaVersion": 1,
        "started_at": "2026-12-26T00:00:00Z",
        "finished_at": "2026-12-26T00:00:01Z",
        "duration_ms": 1000,
        "meta": {
            "id": id.to_string(),
            "command": "chat",
            "job": "chat",
            "input": { "stdin": question },
        },
        "usage": Usage::default(),
        "cost": null,
        "tools": [],
        "sampling": null,
        "messages": [
            { "role": "user", "content": "Hello" },
            { "role": "assistant", "content": "Hello!" },
            { "role": "user", "content": question },
        ],
        "rounds": [],
        "tool_calls": [],
    });
    let record = serde_json::from_value(record).expect("it is a record");
    (id, Arc::new(record))
}

fn asked_of(app: &App, conversation: &ConversationId, question: &str, times: usize) -> PlanRuns {
    let (id, record) = turn(question);
    PlanRuns::new(
        conversation.clone(),
        id,
        record,
        app.dir.path().join("work"),
        times,
    )
    .system_if_missing("Be brief.")
}

async fn planned(app: &App, asked: PlanRuns) -> RunPlan {
    let planned = app.runs.ask(asked).await.expect("it is answered");
    planned.result.expect("the runs can be made")
}

fn contains(text: &str) -> Option<Expect> {
    Some(Expect::from_json(&json!({ "contains": text })).expect("a check"))
}

/// Every file under `folder`, read.
fn everything_in(folder: &Path) -> String {
    let mut held = String::new();
    for entry in std::fs::read_dir(folder).expect("the folder is there") {
        let path = entry.expect("an entry").path();
        if path.is_dir() {
            held.push_str(&everything_in(&path));
        } else {
            held.push_str(&std::fs::read_to_string(&path).expect("it is text"));
        }
    }
    held
}

#[tokio::test]
async fn two_conversations_run_a_turn_again_at_once_and_each_hears_its_own() {
    let mut app = app(false).await;
    let (one, other) = (ConversationId::new(), ConversationId::new());
    let first = asked_of(&app, &one, "What is fifteen", 2).checking(contains("fifteen"));
    let second = asked_of(&app, &other, "What is twelve", 1).checking(contains("thirteen"));

    let first = planned(&app, first).await;
    let second = planned(&app, second).await;
    // Outside a repository there is no copy, and nothing needs a yes: no
    // command runs unasked, and the model has no price.
    assert!(!first.copies);
    assert_eq!(first.tools, ToolsRun::NoSandbox);
    assert_eq!(first.needs_yes, []);
    assert_eq!((first.times, first.at_once), (2, 1));
    // This turn reached no model.
    assert_eq!(
        first.not_on_record,
        [
            NotOnRecord::SystemPrompt,
            NotOnRecord::ModelSettings,
            NotOnRecord::ToolRounds
        ]
    );

    let (screen, mut heard) = front_end(&app.ai).await;
    let (window, mut heard_there) = front_end(&app.ai).await;
    for (plan, front_end) in [(&first, &screen), (&second, &window)] {
        let started = app
            .runs
            .ask(StartRuns::new(plan.batch.clone(), front_end))
            .await
            .expect("it is answered");
        assert_eq!(started.result, Ok(()));
    }
    // One run of each is asking the model before either has an answer.
    let mut asked = Vec::new();
    for _ in 0..2 {
        let messages = app.asked.recv().await.expect("a run asks");
        asked.push(messages.last().expect("a message").content.to_string());
        // The turn's conversation goes with it, under the given prompt.
        assert_eq!(messages[0].content.to_string(), "Be brief.");
        assert_eq!(messages.len(), 4);
    }
    asked.sort();
    assert_eq!(asked, ["What is fifteen", "What is twelve"]);
    app.go.add_permits(8);

    let (ran, over) = all_of(&mut heard).await;
    assert!(ran.iter().all(|run| run.batch == first.batch));
    assert_eq!(over.batch, first.batch);
    assert_eq!(over.runs.len(), 2);
    let run = &over.runs[0];
    assert_eq!((run.number, &run.ending), (1, &RunEnding::Passed));
    assert_eq!(run.usage.input_tokens, 1_000);
    let rate = over.rate.expect("both answered");
    assert_eq!((rate.passed, rate.of), (2, 2));
    assert!(matches!(rate.doubt, Doubt::AsLowAs(_)), "{rate:?}");

    let (ran, over) = all_of(&mut heard_there).await;
    assert_eq!(ran.len(), 1);
    let RunEnding::Failed(why) = &over.runs[0].ending else {
        panic!("{:?}", over.runs[0]);
    };
    assert_eq!(
        why[0].to_string(),
        "the answer does not contain \"thirteen\""
    );

    // Each has its records under its own conversation, without the key the
    // model was called with, which it gave away in its answer.
    let records = app.dir.path().join("again").join(one.to_string());
    assert!(first.folder.starts_with(&records));
    let held = everything_in(&records);
    assert!(held.contains("It is fifteen."), "{held}");
    assert!(!held.contains("twelve"), "{held}");
    assert!(!held.contains(KEY), "a key was written");
    // Every request is on the application's own books.
    let usage = app.ai.usage().await.expect("usage is tracked");
    assert_eq!(usage.totals.input_tokens, 3_000);
}

#[tokio::test]
async fn runs_that_cost_money_wait_for_a_yes_and_a_plan_starts_once() {
    let app = app(true).await;
    app.go.add_permits(8);
    let conversation = ConversationId::new();
    let plan = planned(&app, asked_of(&app, &conversation, "What is ten", 1)).await;
    assert!(plan.priced);
    assert_eq!(plan.needs_yes, [NeedsYes::Cost]);

    let (screen, mut heard) = front_end(&app.ai).await;
    let start = StartRuns::new(plan.batch.clone(), &screen);
    // A yes to something else is no yes to this.
    for agreed in [vec![], vec![NeedsYes::UnaskedCommands]] {
        let refused = app
            .runs
            .ask(start.clone().agreeing_to(agreed))
            .await
            .expect("it is answered");
        let missing = vec![NeedsYes::Cost];
        assert_eq!(
            refused.result.expect_err("nobody agreed").kind,
            AgainErrorKind::NotAgreed { missing }
        );
    }

    let agreed = start.agreeing_to([NeedsYes::Cost]);
    let started = app.runs.ask(agreed.clone()).await.expect("answered");
    assert_eq!(started.result, Ok(()));
    let (_, over) = all_of(&mut heard).await;
    // Without a check there is an answer to compare, and no rate.
    assert_eq!(over.runs[0].ending, RunEnding::Answered);
    assert_eq!(over.rate, None);
    assert_eq!(over.runs[0].cost_microusd, Some(3_150));

    // The application's calls and the run's are in trails of their own.
    assert!(plan.folder.join("audit").join("t1.jsonl").exists());

    // The same yes does not run it twice.
    let twice = app.runs.ask(agreed).await.expect("answered");
    assert_eq!(
        twice.result.expect_err("it was started").kind,
        AgainErrorKind::NoPlan
    );
}

#[tokio::test]
async fn a_newer_plan_of_a_conversation_takes_the_place_of_the_last() {
    let app = app(false).await;
    let (one, other) = (ConversationId::new(), ConversationId::new());
    let old = planned(&app, asked_of(&app, &one, "What is ten", 1)).await;
    let elsewhere = planned(&app, asked_of(&app, &other, "What is ten", 1)).await;
    let new = planned(&app, asked_of(&app, &one, "What is ten", 2)).await;
    app.go.add_permits(8);

    let (screen, mut heard) = front_end(&app.ai).await;
    let mut started = Vec::new();
    for plan in [old, elsewhere, new] {
        let answer = app.runs.ask(StartRuns::new(plan.batch, &screen)).await;
        started.push(answer.expect("answered").result.is_ok());
    }
    assert_eq!(started, [false, true, true]);
    for _ in 0..2 {
        all_of(&mut heard).await;
    }

    // A number of runs that cannot be is refused, by the figures.
    let many = asked_of(&app, &one, "What is ten", MOST_RUNS + 1);
    let refused = app.runs.ask(many).await.expect("answered");
    assert_eq!(
        refused.result.expect_err("too many").kind,
        AgainErrorKind::HowMany {
            asked: MOST_RUNS + 1,
            most: MOST_RUNS
        }
    );
}

#[tokio::test]
async fn stopping_ends_every_run_of_the_batch_and_says_so() {
    let mut app = app(false).await;
    let conversation = ConversationId::new();
    let plan = planned(&app, asked_of(&app, &conversation, "What is ten", 3)).await;
    let (screen, mut heard) = front_end(&app.ai).await;
    let start = StartRuns::new(plan.batch.clone(), &screen);
    app.runs.ask(start).await.expect("it is answered");

    // The first is waiting for the model, and the others for the first.
    app.asked.recv().await.expect("a run asks");
    app.runs.send(StopRuns::new(plan.batch)).await;

    let (ran, over) = all_of(&mut heard).await;
    assert_eq!(ran.len(), 3);
    let stopped = |run: &Run| run.ending == RunEnding::Stopped;
    assert!(over.runs.iter().all(stopped), "{:?}", over.runs);
    assert_eq!(over.rate, None);
    // The one that had begun left a record that says how it ended.
    let record = over.runs[0].record.as_ref().expect("it was recorded");
    let record = std::fs::read_to_string(record).expect("it is there");
    let record: serde_json::Value = serde_json::from_str(&record).expect("it is JSON");
    assert_eq!(record["meta"]["status"], "stopped");
}

#[tokio::test]
async fn an_actor_that_stops_leaves_no_run_going_and_nobody_waiting() {
    let mut app = app(false).await;
    let conversation = ConversationId::new();
    let plan = planned(&app, asked_of(&app, &conversation, "What is ten", 2)).await;
    let (screen, mut heard) = front_end(&app.ai).await;
    let start = StartRuns::new(plan.batch, &screen);
    app.runs.ask(start).await.expect("it is answered");
    app.asked.recv().await.expect("a run asks");

    app.runs.stop().await.expect("it stops");

    let (_, over) = all_of(&mut heard).await;
    assert_eq!(over.runs.len(), 2);
    assert!(over.runs.iter().all(|run| run.ending == RunEnding::Stopped));
}

/// What a remover of records says is heard here.
#[acton_actor]
struct Removals {
    tell: Option<mpsc::UnboundedSender<RecordsRemoved>>,
}

/// The records of runs are removed with the session, and one that is out is
/// stopped first, so that it leaves nothing behind.
#[tokio::test]
async fn deleting_a_session_stops_its_runs_and_removes_what_they_wrote() {
    let mut app = app(false).await;
    let mut runtime = app.ai.runtime().clone();
    let store = MemoryStore::spawn(&mut runtime).await;
    let config = PersistenceConfig::in_memory();
    let ready = store.ask(InitMemoryStore { config }).await;
    ready.expect("answered").result.expect("the store opens");
    let create = CreateSession::named("gone", AgentId::new());
    let created = store.ask(create).await.expect("answered");
    let conversation = created.result.expect("created");

    let root = app.dir.path().join("again");
    let config = RecordsConfig::new(app.dir.path().join("turns")).with_runs(&root);
    RecordsRemover::start(&runtime, config).await;
    let (tell, mut removed) = mpsc::unbounded_channel();
    let mut removals = runtime.new_actor::<Removals>();
    removals.model.tell = Some(tell);
    removals.act_on_sync::<RecordsRemoved>(|actor, ctx| {
        let tell = actor.model.tell.as_ref().expect("set before the start");
        let _ = tell.send(ctx.message().clone());
    });
    removals.handle().subscribe::<RecordsRemoved>().await;
    removals.start().await;

    let other = planned(&app, asked_of(&app, &ConversationId::new(), "Else", 1)).await;
    let waiting = planned(&app, asked_of(&app, &conversation, "What is ten", 1)).await;
    let (screen, mut heard) = front_end(&app.ai).await;
    let start = StartRuns::new(waiting.batch, &screen);
    app.runs.ask(start).await.expect("it is answered");
    app.asked.recv().await.expect("a run asks");
    let left = planned(&app, asked_of(&app, &conversation, "What is one", 1)).await;

    let name = "gone".to_string();
    let deleted = store.ask(DeleteSession { name }).await.expect("answered");
    deleted.result.expect("deleted");

    let (_, over) = all_of(&mut heard).await;
    assert_eq!(over.runs[0].ending, RunEnding::Stopped);
    // The application's own `TurnRecords` was not told of the runs' folder,
    // and says that it removed nothing.
    let mut gone = [
        removed.recv().await.expect("told"),
        removed.recv().await.expect("told"),
    ];
    gone.sort_by_key(|gone| gone.runs);
    let [_, gone] = gone;
    assert_eq!(gone.conversation, conversation);
    assert_eq!((gone.runs, gone.result), (1, Ok(0)));
    assert!(!root.join(conversation.to_string()).exists());
    // Its plan went too, and that of another conversation did not.
    for (plan, starts) in [(left, false), (other, true)] {
        let answer = app.runs.ask(StartRuns::new(plan.batch, &screen)).await;
        assert_eq!(answer.expect("answered").result.is_ok(), starts);
    }
}

#[tokio::test]
async fn older_runs_make_room_for_new_ones() {
    let app = app(false).await;
    // Kept by its turn alone, as before 0.44.
    let old = app
        .dir
        .path()
        .join("again")
        .join("turn_01")
        .join("again_01");
    std::fs::create_dir_all(old.join("records")).expect("a folder");
    let record = old.join("records").join("0001-turn-t1.json");
    std::fs::write(record, vec![b'x'; 2 * 1024 * 1024]).expect("written");

    let conversation = ConversationId::new();
    let plan = planned(&app, asked_of(&app, &conversation, "What is ten", 1)).await;
    app.go.add_permits(8);
    let (screen, mut heard) = front_end(&app.ai).await;
    let start = StartRuns::new(plan.batch, &screen);
    app.runs.ask(start).await.expect("it is answered");

    let (_, over) = all_of(&mut heard).await;
    assert_eq!((over.removed, over.removed_bytes), (1, 2 * 1024 * 1024));
    assert!(!old.exists() && over.folder.exists());
    // What marked the folder while the run was out is gone.
    let mut held: Vec<_> = std::fs::read_dir(&over.folder)
        .expect("the folder is there")
        .map(|entry| entry.expect("an entry").file_name())
        .collect();
    held.sort();
    assert_eq!(held, ["records"]);
}

/// The turn was sent a seed, and the provider that would run it again has
/// no field for one. That is said when the runs are asked for, and nobody
/// is asked to agree to anything first.
#[tokio::test]
async fn a_setting_the_provider_cannot_be_sent_is_refused_when_the_runs_are_planned() {
    let dir = tempfile::tempdir().expect("a folder");
    std::fs::create_dir(dir.path().join("work")).expect("a workspace");
    // Nothing listens there, and nothing is sent.
    let provider = ProviderConfig::openai("sk-test")
        .with_base_url("http://127.0.0.1:1/v1")
        .with_api(acton_ai::llm::OpenAiApi::Responses);
    let ai = ActonAI::builder()
        .app_name("runs-again-seed")
        .provider_named("mine", provider)
        .default_provider("mine")
        .launch()
        .await
        .expect("the runtime launches");
    let how = RunsConfig::new(dir.path().join("again"), ActonAIConfig::default());
    let runs = RunsAgain::start(&ai, how).await;

    let (id, record) = turn("What now?");
    let mut record = serde_json::to_value(&*record).expect("it is written");
    record["rounds"] = json!([{
        "index": 0, "turn_id": id.to_string(), "correlation_id": "request_0",
        "provider": "mine", "model": "gpt-4o", "dispatch": 1,
        "started_at": "2026-12-26T00:00:00Z", "duration_ms": 1000,
        "messages_carried": 0, "messages_added": record["messages"], "tools": [],
        "tool_choice": null, "sampling": { "seed": 7 }, "text": "Now.", "tool_calls": [],
        "stop_reason": "end_turn", "usage": Usage::default(), "cost": null, "error": null,
    }]);
    let record = Arc::new(serde_json::from_value(record).expect("it is a record"));
    let asked = PlanRuns::new(
        ConversationId::new(),
        id,
        record,
        dir.path().join("work"),
        2,
    );
    let refused = runs
        .ask(asked)
        .await
        .expect("it is answered")
        .result
        .expect_err("a seed has no field");
    assert!(
        matches!(refused.kind, AgainErrorKind::SettingRefused(_)),
        "{refused:?}"
    );
    assert!(refused.to_string().contains("`seed`"), "{refused}");
}

/// Has a turn recorded, as a front end does.
async fn recorded(app: &mut App, chat: &Conversation, text: &str) -> TurnId {
    let turn = TurnId::new();
    let began = TurnBegan::new(chat.id().clone(), turn.clone(), text);
    let ready = app.records.ask(began).await.expect("answered");
    let options = TurnOptions::new()
        .turn_id(turn.clone())
        .record(&ready.recorder.expect("a recorder"));
    app.go.add_permits(1);
    let answer = chat.send_with(text, options).await.expect("it answers");
    app.go.forget_permits(1);
    app.asked.recv().await.expect("the turn asked");
    let ending = TurnEnding::answered(&answer);
    let over = TurnOver::new(chat.id().clone(), turn.clone(), ending);
    app.records.ask(over).await.expect("answered");
    let when = WhenKept::new(chat.id().clone(), turn.clone());
    let kept = app.records.ask(when).await.expect("answered");
    kept.result.expect("written");
    turn
}

/// A front end names a turn. Its record, its folder and its check are read
/// where they are kept, and the runs hold to the check as it is when they
/// start.
#[tokio::test]
async fn a_turn_is_planned_by_its_name_and_held_to_its_check() {
    let mut app = app(false).await;
    let chat = app.ai.conversation().system("Be brief.").build().await;
    let ask = || PlanTurn::last(chat.id().clone());
    let refused = app.runs.ask(ask()).await.expect("answered").result;
    assert_eq!(
        refused.expect_err("no turn yet").kind,
        AgainErrorKind::NotOnRecord
    );
    let work = app.dir.path().join("work");
    let keep = KeepConversation::new(chat.id().clone(), work);
    app.records.ask(keep).await.expect("answered");
    let first = recorded(&mut app, &chat, "What is ten").await;
    let last = recorded(&mut app, &chat, "What is twelve").await;

    let of_first = PlanTurn::of(chat.id().clone(), first.clone());
    let plan = app.runs.ask(of_first).await.expect("answered").result;
    assert_eq!(plan.expect("it can be run").turn, first);
    let plan = app.runs.ask(ask()).await.expect("answered").result;
    let plan = plan.expect("it can be run");
    assert_eq!((&plan.turn, plan.times, &plan.expect), (&last, 3, &None));

    // The person writes a check before the runs start.
    let written = KeepWritten::for_last(chat.id().clone(), json!({ "contains": "twelve" }));
    let kept = app.cases.ask(written).await.expect("answered").result;
    kept.expect("it is kept");
    let (screen, mut heard) = front_end(&app.ai).await;
    for why in [AgainErrorKind::CheckChanged, AgainErrorKind::NoPlan] {
        let start = StartRuns::new(plan.batch.clone(), &screen);
        let started = app.runs.ask(start).await.expect("answered").result;
        assert_eq!(started.expect_err("it is refused").kind, why);
    }

    let plan = app.runs.ask(ask().times(1)).await.expect("answered").result;
    let plan = plan.expect("it can be run");
    assert_eq!((plan.times, &plan.expect), (1, &contains("twelve")));
    // A plan that brings its own check is not held against the turn's.
    let own = asked_of(&app, &ConversationId::new(), "What is six", 1).checking(contains("six"));
    let own = planned(&app, own).await;
    for plan in [plan, own] {
        let start = StartRuns::new(plan.batch, &screen);
        let started = app.runs.ask(start).await.expect("answered").result;
        assert_eq!(started, Ok(()));
        app.go.add_permits(1);
        let (_, over) = all_of(&mut heard).await;
        assert_eq!(over.runs[0].ending, RunEnding::Passed);
    }
}

/// A folder that was removed is named, before anything runs.
#[tokio::test]
async fn a_turn_whose_folder_is_gone_is_not_planned() {
    let mut app = app(false).await;
    let chat = app.ai.conversation().build().await;
    let work = app.dir.path().join("elsewhere");
    std::fs::create_dir(&work).expect("a folder");
    let keep = KeepConversation::new(chat.id().clone(), work.clone());
    app.records.ask(keep).await.expect("answered");
    recorded(&mut app, &chat, "What is ten").await;
    let ask = || PlanTurn::last(chat.id().clone());
    let plan = app.runs.ask(ask()).await.expect("answered").result;
    assert_eq!(plan.expect("it can be run").workspace, work);

    std::fs::remove_dir(&work).expect("it goes");
    let plan = app.runs.ask(ask()).await.expect("answered").result;
    assert_eq!(
        plan.expect_err("nowhere to run").kind,
        AgainErrorKind::WorkspaceGone { workspace: work }
    );
}

/// A model that answers at once, or never can.
#[derive(Debug)]
struct Plain {
    answers: bool,
    asked: Arc<std::sync::atomic::AtomicUsize>,
}

#[async_trait]
impl LLMClient for Plain {
    async fn send_request(&self, _: ClientRequest<'_>) -> Result<LLMClientResponse, LLMError> {
        self.asked.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if !self.answers {
            return Err(LLMError::authentication_failed("no"));
        }
        Ok(LLMClientResponse::new("Yes.", StopReason::EndTurn))
    }

    fn provider_name(&self) -> &'static str {
        "plain"
    }
}

const HERE: &str = "http://127.0.0.1:1";
const HOSTED: &str = "https://api.example.com/v1";

/// The providers of a runtime: name, model and address. The first is the
/// default.
type Has<'a> = &'a [(&'a str, &'a str, &'a str)];

/// What a case is about, the providers there are, the turn's one request, the
/// configuration in its record, whom the runs ask, and the reasons for a yes.
type Case<'a> = (&'a str, Has<'a>, Value, Value, &'a str, &'a [NeedsYes]);

/// Whom the runs of a turn ask, in a runtime with the providers `has`. The
/// turn's record names what `round` says and was written by `config`.
async fn whom(has: Has<'_>, round: Value, config: Value) -> RunPlan {
    let has: Vec<_> = has
        .iter()
        .map(|(name, model, url)| (name.to_string(), model.to_string(), url.to_string()))
        .collect();
    let mut builder = ActonAI::builder()
        .app_name("runs-again-whom")
        .default_provider(&has[0].0);
    for (name, model, url) in has {
        let client = Arc::new(Plain {
            answers: true,
            asked: Arc::default(),
        });
        let config = ProviderConfig::custom(model).with_base_url(url);
        builder = builder.provider_client(name, config, client);
    }
    let ai = builder.launch().await.expect("it launches");
    let dir = tempfile::tempdir().expect("a folder");
    let how = RunsConfig::new(dir.path().join("again"), unsandboxed());
    let runs = RunsAgain::start(&ai, how).await;
    let (id, record) = asked_by(round, config);
    let asked = PlanRuns::new(ConversationId::new(), id, record, dir.path(), 1);
    let planned = runs.ask(asked).await.expect("it is answered");
    planned.result.expect("the runs can be made")
}

/// The record of a turn whose one request was `round`.
fn asked_by(round: Value, config: Value) -> (TurnId, Arc<RunRecord>) {
    let (id, record) = turn("What is ten");
    let mut record = serde_json::to_value(&*record).expect("it is a record");
    record["meta"]["config"] = json!({ "effective": config });
    if !round.is_null() {
        let mut whole = json!({
            "index": 0, "turn_id": id.to_string(), "correlation_id": "request-0",
            "dispatch": 1, "started_at": "2026-12-26T00:00:00Z", "duration_ms": 5,
            "messages_carried": 0, "messages_added": record["messages"].clone(), "tools": [], "tool_choice": null,
            "text": "", "tool_calls": [], "stop_reason": "end_turn",
            "usage": Usage::default(), "cost": null, "error": null,
        });
        for (key, value) in round.as_object().expect("an object") {
            whole[key] = value.clone();
        }
        record["rounds"] = json!([whole]);
    }
    let record = serde_json::from_value(record).expect("it is a record");
    (id, Arc::new(record))
}

/// A turn that stayed on this machine does not reach a service without a
/// word, and one that was answered by a model is not run with another
/// without one.
#[tokio::test]
async fn whom_the_runs_ask_is_said_and_agreed_to_where_the_turn_asked_another() {
    use NeedsYes::{AnotherModel, GoesElsewhere};
    let small = json!({ "provider": "local", "model": "small", "location": "this_machine" });
    let there = json!({ "hosted": { "host": "api.example.com" } });
    let large = json!({ "provider": "big", "model": "large", "location": there });
    let unsaid = json!({ "provider": "big", "model": "large" });
    let written = |url: &str| json!({ "providers": { "big": { "type": "openai", "model": "large", "base_url": url } } });
    let none = || json!({});

    let cases: [Case<'_>; 12] = [
        (
            "as it was",
            &[("local", "small", HERE)],
            small.clone(),
            none(),
            "local",
            &[],
        ),
        (
            "the entry is gone",
            &[("big", "large", HOSTED)],
            small.clone(),
            none(),
            "big",
            &[GoesElsewhere, AnotherModel],
        ),
        (
            "the entry has another model",
            &[("local", "medium", HERE)],
            small.clone(),
            none(),
            "local",
            &[AnotherModel],
        ),
        (
            "the entry has another address",
            &[("local", "small", HOSTED)],
            small.clone(),
            none(),
            "local",
            &[GoesElsewhere],
        ),
        (
            "the entry has another address and its place has another name",
            &[("local", "small", HOSTED), ("mine", "small", HERE)],
            small,
            none(),
            "mine",
            &[],
        ),
        (
            "a service, as it was",
            &[("big", "large", HOSTED)],
            large.clone(),
            none(),
            "big",
            &[],
        ),
        (
            "another service",
            &[("big", "large", "https://api.example.org/v1")],
            large.clone(),
            none(),
            "big",
            &[GoesElsewhere],
        ),
        (
            "back to this machine",
            &[("big", "large", HERE)],
            large,
            none(),
            "big",
            &[],
        ),
        (
            "an older record whose configuration says where",
            &[("big", "large", HOSTED)],
            unsaid.clone(),
            written(HOSTED),
            "big",
            &[],
        ),
        (
            "an older record that names another address",
            &[("big", "large", HOSTED)],
            unsaid.clone(),
            written(HERE),
            "big",
            &[GoesElsewhere],
        ),
        (
            "an older record that doesn't say",
            &[("big", "large", HOSTED)],
            unsaid,
            none(),
            "big",
            &[GoesElsewhere],
        ),
        (
            "a turn that reached no model",
            &[("big", "large", HOSTED)],
            Value::Null,
            none(),
            "big",
            &[GoesElsewhere],
        ),
    ];
    for (what, has, round, config, asks, needs) in cases {
        let plan = whom(has, round, config).await;
        assert_eq!(plan.provider, asks, "{what}");
        assert_eq!(plan.needs_yes, needs, "{what}");
        let model = has.iter().find(|one| one.0 == asks).expect("it has it").1;
        assert_eq!(plan.model, model, "{what}");
    }
}

/// Runs that the plan says are sent to one provider are sent to no other,
/// and one yes does not cover another.
#[tokio::test]
async fn no_backup_stands_in_for_the_provider_of_the_plan() {
    let (first, backup) = (Arc::default(), Arc::default());
    let mine = Arc::new(Plain {
        answers: false,
        asked: Arc::clone(&first),
    });
    let theirs = Arc::new(Plain {
        answers: true,
        asked: Arc::clone(&backup),
    });
    let adds = move |builder: ActonAIBuilder| {
        let own = ProviderConfig::custom("small").with_base_url(HERE);
        let backup = ProviderConfig::custom("large").with_base_url(HOSTED);
        builder
            .provider_client("mine", own.with_failover(["backup"]), mine.clone())
            .provider_client("backup", backup, theirs.clone())
            .default_provider("mine")
    };
    let ai = adds(ActonAI::builder().app_name("runs-again-backup"));
    let ai = ai.launch().await.expect("it launches");
    // The chat's own turns do go on with the backup.
    ai.prompt("hi").collect().await.expect("the backup answers");
    let count =
        |of: &Arc<std::sync::atomic::AtomicUsize>| of.load(std::sync::atomic::Ordering::SeqCst);
    assert!(count(&first) > 0);
    assert_eq!(count(&backup), 1);

    let dir = tempfile::tempdir().expect("a folder");
    let how = RunsConfig::new(dir.path().join("again"), unsandboxed()).building(adds);
    let runs = RunsAgain::start(&ai, how).await;
    let round = json!({ "provider": "mine", "model": "older", "location": "this_machine" });
    let (id, record) = asked_by(round, json!({}));
    let ask = PlanRuns::new(ConversationId::new(), id, record, dir.path(), 1);
    let plan = runs.ask(ask).await.expect("it is answered").result;
    let plan = plan.expect("the runs can be made");
    assert_eq!(plan.needs_yes, [NeedsYes::AnotherModel]);

    let (screen, mut heard) = front_end(&ai).await;
    let start = |agreed| StartRuns::new(plan.batch.clone(), &screen).agreeing_to([agreed]);
    let refused = runs.ask(start(NeedsYes::Cost)).await.expect("answered");
    assert_eq!(
        refused.result.expect_err("another yes is needed").kind,
        AgainErrorKind::NotAgreed {
            missing: vec![NeedsYes::AnotherModel]
        }
    );
    let started = runs.ask(start(NeedsYes::AnotherModel)).await;
    assert_eq!(started.expect("answered").result, Ok(()));
    let (_, over) = all_of(&mut heard).await;
    let ending = &over.runs[0].ending;
    assert!(matches!(ending, RunEnding::Broke { .. }), "{ending:?}");
    assert_eq!(count(&backup), 1, "the backup was asked");
}

/// A model that answers with its own name, and tells what it was sent.
#[derive(Debug)]
struct Named {
    name: &'static str,
    asked: mpsc::UnboundedSender<(&'static str, String, Option<SamplingParams>)>,
}

#[async_trait]
impl LLMClient for Named {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        let system = request.messages[0].content.to_string();
        let _ = self
            .asked
            .send((self.name, system, request.sampling.cloned()));
        let usage = Usage {
            input_tokens: 1_000,
            output_tokens: 10,
            ..Usage::default()
        };
        let answer = LLMClientResponse::new(format!("I am {}.", self.name), StopReason::EndTurn);
        Ok(answer.with_usage(usage))
    }

    fn provider_name(&self) -> &'static str {
        self.name
    }
}

/// The record of a turn that the model `small` on this machine was asked
/// with the system message `system`, a temperature and a limit on rounds.
fn sent_with(system: &str, more: Value) -> (TurnId, Arc<RunRecord>) {
    let mut round = json!({
        "provider": "small", "model": "small", "location": "this_machine",
        "sampling": { "temperature": 0.5 },
        "messages_added": [
            { "role": "system", "content": system },
            { "role": "user", "content": "What is ten" },
        ],
    });
    for (key, value) in more.as_object().expect("an object") {
        round[key] = value.clone();
    }
    let (id, record) = asked_by(round, json!({}));
    let mut record = serde_json::to_value(&*record).expect("it is a record");
    record["meta"]["settings"] = json!({ "max_tool_rounds": 10 });
    record["usage"]["input_tokens"] = json!(2_000);
    let record = serde_json::from_value(record).expect("it is a record");
    (id, Arc::new(record))
}

/// A temperature of a half, as [`sent_with`] has it.
fn half() -> SamplingParams {
    SamplingParams::new().with_temperature(0.5)
}

/// One yes covers both sets, each is sent its own, in turns, and their
/// rates are told apart. The chat's settings changing in between starts
/// nothing.
#[tokio::test]
async fn a_turn_runs_as_recorded_and_as_the_chat_is_set_now() {
    let (asks, mut asked) = mpsc::unbounded_channel();
    let adds = move |mut builder: ActonAIBuilder| {
        for (name, url) in [("small", HERE), ("large", HOSTED)] {
            let asked = asks.clone();
            let config = ProviderConfig::custom(name).with_base_url(url);
            builder = builder.provider_client(name, config, Arc::new(Named { name, asked }));
        }
        builder.default_provider("small")
    };
    let ai = adds(ActonAI::builder().app_name("runs-again-now"))
        .pricing("large", ModelPricing::from_dollars_per_mtok(3.0, 15.0))
        .launch()
        .await
        .expect("it launches");
    let dir = tempfile::tempdir().expect("a folder");
    let how = RunsConfig::new(dir.path().join("again"), unsandboxed()).building(adds);
    let runs = RunsAgain::start(&ai, how).await;
    let chat = ConversationId::new();
    let was = "Be brief.\n\nToday's date is Friday, 2026-12-25. It is late.";
    let set = |system: &str| SentWith::new("large", half(), 5).with_system(system);
    let now = set("Be kind.\n\nToday's date is Friday, 2026-12-25. It is late.");
    let plan = || async {
        let (id, record) = sent_with(was, json!({}));
        let ask = PlanRuns::new(chat.clone(), id, record, dir.path(), 2)
            .checking(contains("large"))
            .compared_with(now.clone());
        let planned = runs.ask(ask).await.expect("it is answered").result;
        planned.expect("the runs can be made")
    };
    let shown = plan().await;
    assert_eq!(
        (shown.times, shown.runs(), &*shown.provider),
        (2, 4, "small")
    );
    assert_eq!(shown.needs_yes, [NeedsYes::GoesElsewhere, NeedsYes::Cost]);
    // A model of this machine answers one at a time.
    assert_eq!(shown.at_once, 1);
    let compared = shown.compared.as_ref().expect("it compares");
    assert_eq!((&*compared.model, compared.priced), ("large", true));
    assert_eq!(compared.location.host(), Some("api.example.com"));
    // 2,000 tokens at 3 dollars a million.
    assert_eq!(compared.cost_microusd, Some(6_000));
    let [Difference::Provider { .. }, Difference::Model { from, to }, Difference::Prompt(prompt), Difference::ToolRounds { from: 10, to: 5 }] =
        &compared.differs[..]
    else {
        panic!("{:?}", compared.differs);
    };
    assert_eq!((&**from, &**to), ("small", "large"));
    assert_eq!(prompt.part, PromptFrom::Prompt);
    assert_eq!((&*prompt.from, &*prompt.to), ("Be brief.", "Be kind."));

    let (screen, mut heard) = front_end(&ai).await;
    let both = [NeedsYes::GoesElsewhere, NeedsYes::Cost];
    let start = |plan: &RunPlan| StartRuns::new(plan.batch.clone(), &screen).agreeing_to(both);
    for start in [start(&shown), start(&plan().await).set_as(set("Be quick."))] {
        let batch = start.batch.clone();
        // The first was replaced by the plan after it.
        let expected = if batch == shown.batch {
            AgainErrorKind::NoPlan
        } else {
            AgainErrorKind::SetupChanged
        };
        let refused = runs.ask(start).await.expect("answered").result;
        assert_eq!(refused.expect_err("nothing starts").kind, expected);
    }
    // Not to say how the chat is set is no yes, and drops the plan.
    let unsaid = plan().await;
    for why in [AgainErrorKind::SetupChanged, AgainErrorKind::NoPlan] {
        let refused = runs.ask(start(&unsaid)).await.expect("answered").result;
        assert_eq!(refused.expect_err("nothing starts").kind, why);
    }
    assert!(asked.try_recv().is_err(), "a model was asked");

    let good = plan().await;
    let start = start(&good).set_as(now.clone());
    assert_eq!(runs.ask(start).await.expect("answered").result, Ok(()));
    let (ran, over) = all_of(&mut heard).await;
    let each = |run: &Run| (run.set, run.number);
    use RunSet::{Now, Recorded};
    assert_eq!(
        ran.iter().map(|ran| each(&ran.run)).collect::<Vec<_>>(),
        [(Recorded, 1), (Now, 1), (Recorded, 2), (Now, 2)]
    );
    assert_eq!(
        over.runs.iter().map(each).collect::<Vec<_>>(),
        [(Recorded, 1), (Recorded, 2), (Now, 1), (Now, 2)]
    );
    for _ in 0..2 {
        for (name, system) in [
            ("small", was),
            ("large", now.system.as_deref().expect("one")),
        ] {
            let sent = asked.recv().await.expect("a run asked");
            assert_eq!(sent, (name, system.to_string(), Some(half())));
        }
    }
    let rate = |rate: Option<acton_ai::again::PassRate>| rate.map(|rate| (rate.passed, rate.of));
    assert_eq!(
        (rate(over.rate), rate(over.rate_now)),
        (Some((0, 2)), Some((2, 2)))
    );
    let change = over.change.expect("both have a rate");
    assert!((change.change - 1.0).abs() < 1e-12, "{change:?}");
    assert_eq!(over.tally().answered, 4);
    assert_eq!(over.tally_in(Now).cost_microusd, Some(2 * 3_150));
    for (run, folder) in over
        .runs
        .iter()
        .zip(["records", "records", "now/records", "now/records"])
    {
        let record = run.record.as_ref().expect("it is recorded");
        assert_eq!(record.parent(), Some(&*good.folder.join(folder)));
    }
}

/// Where a comparison would say nothing, no plan is made and the answer says
/// why.
#[tokio::test]
async fn nothing_is_compared_with_a_turn_that_cannot_run_as_it_was() {
    let client = Arc::new(Plain {
        answers: true,
        asked: Arc::default(),
    });
    let config = ProviderConfig::custom("small").with_base_url(HERE);
    let ai = ActonAI::builder()
        .app_name("runs-again-not")
        .provider_client("small", config, client)
        .default_provider("small");
    let ai = ai.launch().await.expect("it launches");
    let dir = tempfile::tempdir().expect("a folder");
    let how = RunsConfig::new(dir.path().join("again"), unsandboxed());
    let runs = RunsAgain::start(&ai, how).await;
    let same = || SentWith::new("small", half(), 10).with_system("Be brief.");
    let other = || same().with_system("Be kind.");
    let model = "older".to_string();
    let prompt = vec![NotOnRecord::SystemPrompt];
    let file = std::path::PathBuf::from("/project/AGENTS.md");
    let mut unanswered = other();
    unanswered.waiting = vec![FileShown::new(&file, "Be kind.")];
    for (more, now, times, why) in [
        (json!({}), same(), 1, AgainErrorKind::NothingDiffers),
        // What it would be sent is not known before the person answers.
        (
            json!({}),
            unanswered,
            1,
            AgainErrorKind::FilesWait { files: vec![file] },
        ),
        (
            json!({ "model": "older" }),
            other(),
            1,
            AgainErrorKind::ModelGone { model },
        ),
        (
            json!({ "messages_carried": 1 }),
            other(),
            1,
            AgainErrorKind::NotComparable { missing: prompt },
        ),
        (
            json!({}),
            other(),
            11,
            AgainErrorKind::HowMany {
                asked: 11,
                most: 10,
            },
        ),
    ] {
        let (id, record) = sent_with("Be brief.", more);
        let ask = PlanRuns::new(ConversationId::new(), id, record, dir.path(), times);
        let planned = runs.ask(ask.compared_with(now)).await.expect("answered");
        assert_eq!(planned.result.expect_err("no plan").kind, why);
    }
}

/// A model that thinks until its token limit and never answers. It is asked
/// twice more before a run gives up.
#[derive(Debug)]
struct OnlyThinks;

#[async_trait]
impl LLMClient for OnlyThinks {
    async fn send_request(&self, _: ClientRequest<'_>) -> Result<LLMClientResponse, LLMError> {
        let usage = Usage {
            input_tokens: 1_000,
            output_tokens: 100,
            ..Usage::default()
        };
        Ok(LLMClientResponse::new("", StopReason::MaxTokens).with_usage(usage))
    }

    fn provider_name(&self) -> &'static str {
        "small"
    }
}

/// A run that did not finish was paid for like any other, so its tokens and
/// its cost are in the sum, and on the chat's books.
#[tokio::test]
async fn what_runs_without_an_answer_used_is_in_the_sum_and_on_the_books() {
    let adds = |builder: ActonAIBuilder| {
        let config = ProviderConfig::custom("small").with_base_url(HERE);
        builder
            .provider_client("small", config, Arc::new(OnlyThinks))
            .default_provider("small")
    };
    let ai = adds(ActonAI::builder().app_name("runs-again-unanswered"))
        .pricing("small", ModelPricing::from_dollars_per_mtok(3.0, 15.0))
        .launch()
        .await
        .expect("it launches");
    let dir = tempfile::tempdir().expect("a folder");
    let how = RunsConfig::new(dir.path().join("again"), unsandboxed()).building(adds);
    let runs = RunsAgain::start(&ai, how).await;
    let set = SentWith::new("small", half(), 10).with_system("Be kind.");
    let (id, record) = sent_with("Be brief.", json!({}));
    let ask = PlanRuns::new(ConversationId::new(), id, record, dir.path(), 2)
        .checking(contains("ten"))
        .compared_with(set.clone());
    let plan = runs.ask(ask).await.expect("it is answered").result;
    let plan = plan.expect("the runs can be made");

    let (screen, mut heard) = front_end(&ai).await;
    let start = StartRuns::new(plan.batch, &screen).agreeing_to(plan.needs_yes);
    let started = runs.ask(start.set_as(set)).await.expect("answered");
    assert_eq!(started.result, Ok(()));
    let (_, over) = all_of(&mut heard).await;

    for set in [RunSet::Recorded, RunSet::Now] {
        let sum = over.tally_in(set);
        assert_eq!((sum.answered, sum.broke), (0, 2), "{:?}", over.runs);
        assert_eq!(
            (sum.usage.input_tokens, sum.usage.output_tokens),
            (6_000, 600)
        );
        assert_eq!((sum.cost_microusd, sum.unreported), (Some(27_000), 0));
    }
    assert_eq!(over.tally().cost_microusd, Some(54_000));
    let books = ai.usage().await.expect("the books");
    assert_eq!(books.requests, 12);
    assert_eq!(books.cost.map(|cost| cost.total_microusd), Some(54_000));
}
