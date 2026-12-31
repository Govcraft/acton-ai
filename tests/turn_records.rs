//! The actor that keeps a record of every turn, as an application uses it.
//!
//! Under test here: conversations that run at the same time are recorded
//! apart, a record says who decided each call, a front end hears of each
//! record without asking, older records make room, and a turn goes on
//! whatever becomes of its record.
//!
//! Nothing sleeps. A tool that has to be caught while it runs tells the
//! test that it began and waits to be let go.

mod mock_llm;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use acton_ai::again::{AgainErrorKind, PlanTurn, RunsAgain, RunsConfig};
use acton_ai::agents::{AgentFile, RanAs};
use acton_ai::approval::desk::{Answer, Answered, Approvals, DecidedBy, Question};
use acton_ai::case::{Cases, CasesConfig, CasesErrorKind, KeepWritten};
use acton_ai::config::{ActonAIConfig, Caller, ChangeSettings, SettingChange, SettingsOutcome};
use acton_ai::memory::{
    ContextWindow, ContextWindowConfig, CreateSession, DeleteSession, InitMemoryStore, MemoryStore,
    PersistenceConfig,
};
use acton_ai::messages::LLMStreamToolResult;
use acton_ai::policy::{Refused, ToolPolicy};
use acton_ai::prelude::*;
use acton_ai::record::{
    ContextAt, ContextFigures, ContextSent, HistoryWindow, KeepConversation, LetGo, ListRecords,
    ReadContext, ReadRecord, RecordKept, Recorded, RecordsConfig, RecordsError, RecordsErrorKind,
    RecordsRemoved, RecordsRemover, RunRecord, SetupPart, TurnBegan, TurnEnding, TurnOver,
    TurnRecorded, TurnRecords, WhenKept,
};
use acton_ai::safe_defaults::SafeDefaults;
use mock_llm::{MockServer, Round};
use serde_json::json;
use tokio::sync::{mpsc, Semaphore};

/// Calls the tool the message names, and answers when its result is back.
#[derive(Debug)]
struct ToolCaller;

#[async_trait]
impl LLMClient for ToolCaller {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        let said = request.messages.last().expect("a request has a message");
        Ok(match said.role {
            MessageRole::User => {
                LLMClientResponse::new("", StopReason::ToolUse).with_tool_calls(vec![ToolCall {
                    id: "same in every turn".to_string(),
                    name: said.content.to_string(),
                    arguments: json!({}),
                }])
            }
            _ => LLMClientResponse::new("done", StopReason::EndTurn),
        })
    }

    fn provider_name(&self) -> &'static str {
        "scripted"
    }
}

/// A tool that says when it began and ends when it is let go.
#[derive(Clone)]
struct Gate {
    began: mpsc::UnboundedSender<()>,
    go: Arc<Semaphore>,
}

impl Gate {
    fn new() -> (Self, mpsc::UnboundedReceiver<()>) {
        let (began, begins) = mpsc::unbounded_channel();
        let go = Arc::new(Semaphore::new(0));
        (Self { began, go }, begins)
    }

    fn open(&self) {
        self.go.add_permits(8);
    }
}

fn tool(name: &str) -> ToolDefinition {
    ToolDefinition::new(name, "A tool.", json!({ "type": "object" }))
}

fn builder(app: &str, gate: &Gate) -> ActonAIBuilder {
    let gate = gate.clone();
    ActonAI::builder()
        .app_name(app)
        .provider_client(
            "mine",
            ProviderConfig::custom("scripted-model"),
            Arc::new(ToolCaller),
        )
        .with_tool(tool("quick"), |_| async move { Ok(json!("quick")) })
        .with_tool(tool("slow"), move |_| {
            let gate = gate.clone();
            async move {
                let _ = gate.began.send(());
                let _go = gate.go.acquire().await;
                Ok(json!("slow"))
            }
        })
}

/// One turn from beginning to end, as a front end runs it.
async fn turn(records: &ActorHandle, chat: &Conversation, text: &str) -> (TurnId, Recorded) {
    turn_of(records, chat, chat.id(), text).await
}

/// The same for a conversation that is kept under the ID of its session.
async fn turn_of(
    records: &ActorHandle,
    chat: &Conversation,
    id: &ConversationId,
    text: &str,
) -> (TurnId, Recorded) {
    run(records, chat, id, TurnId::new(), text).await
}

/// The same for a turn whose ID is known before it runs.
async fn run(
    records: &ActorHandle,
    chat: &Conversation,
    id: &ConversationId,
    turn: TurnId,
    text: &str,
) -> (TurnId, Recorded) {
    let ready = records
        .ask(TurnBegan::new(id.clone(), turn.clone(), text))
        .await
        .expect("answered");
    let options = TurnOptions::new()
        .turn_id(turn.clone())
        .record(&ready.recorder.expect("a recorder"));
    let ending = match chat.send_with(text, options).await {
        Ok(response) => TurnEnding::answered(&response),
        Err(error) => TurnEnding::Failed {
            why: error.to_string(),
        },
    };
    let over = TurnOver::new(id.clone(), turn.clone(), ending);
    let recorded = records.ask(over).await.expect("answered");
    assert_eq!(recorded.turn, turn);
    (turn, recorded.result.expect("a record"))
}

async fn keep(records: &ActorHandle, chat: &Conversation) {
    records
        .ask(KeepConversation::new(chat.id().clone(), "work"))
        .await
        .expect("answered");
}

async fn kept(records: &ActorHandle, chat: &Conversation, turn: &TurnId) -> RecordKept {
    records
        .ask(WhenKept::new(chat.id().clone(), turn.clone()))
        .await
        .expect("answered")
}

fn file_of(recorded: &Recorded) -> &Path {
    recorded.file.as_deref().expect("it is written to a file")
}

/// The file a kept record is in.
fn file_in(result: Result<Option<PathBuf>, RecordsError>) -> PathBuf {
    let written = result.expect("it was written");
    written.expect("it is written to a file")
}

fn stored(file: &Path) -> RunRecord {
    let text = std::fs::read(file).expect("the record is on disk");
    serde_json::from_slice(&text).expect("and reads back")
}

/// Hands the test each word on removed records.
#[acton_actor]
struct Removals {
    seen: Option<mpsc::UnboundedSender<RecordsRemoved>>,
}

/// Collects what a front end is told.
#[acton_actor]
struct FrontEnd {
    heard: Vec<(ConversationId, &'static str)>,
}

#[acton_message]
struct WhatWasHeard;

#[acton_message]
struct Heard(Vec<(ConversationId, &'static str)>);

impl Request for WhatWasHeard {
    type Response = Heard;
}

async fn front_end(ai: &ActonAI) -> ActorHandle {
    let mut front_end = ai.runtime().clone().new_actor::<FrontEnd>();
    front_end.mutate_on_sync::<TurnRecorded>(|actor, ctx| {
        let of = ctx.message().conversation.clone();
        actor.model.heard.push((of, "recorded"));
    });
    front_end.mutate_on_sync::<RecordKept>(|actor, ctx| {
        let of = ctx.message().conversation.clone();
        actor.model.heard.push((of, "kept"));
    });
    front_end.mutate_on::<WhatWasHeard>(|actor, ctx| {
        let heard = Heard(actor.model.heard.clone());
        let reply = ctx.reply_envelope();
        Reply::pending(async move { reply.send(heard).await })
    });
    front_end.start().await
}

/// One conversation runs a turn from beginning to end while another is in
/// the middle of a tool call. Neither waits for the other, and each record
/// holds its own turn only.
#[tokio::test]
async fn two_conversations_at_once_are_recorded_apart() {
    let (gate, mut begins) = Gate::new();
    let ai = builder("records-two", &gate).launch().await.expect("up");
    let folder = tempfile::tempdir().expect("a folder");
    let records = TurnRecords::start(&ai, RecordsConfig::new(folder.path())).await;
    let screen = front_end(&ai).await;

    let one = ai.conversation().system("You are brief.").build().await;
    let two = ai.conversation().system("You are thorough.").build().await;
    for chat in [&one, &two] {
        let about = KeepConversation::new(chat.id().clone(), "work").report_to(&screen);
        let kept = records.ask(about).await.expect("answered");
        assert_eq!(kept.folder, Some(folder.path().join(chat.id().to_string())));
        assert_eq!(kept.last_setup, None);
    }

    let slow = tokio::spawn({
        let (records, one) = (records.clone(), one.clone());
        async move { turn(&records, &one, "slow").await }
    });
    begins.recv().await.expect("the slow tool began");
    let (second, second_recorded) = turn(&records, &two, "quick").await;
    assert!(!slow.is_finished());
    assert!(kept(&records, &two, &second).await.result.is_ok());

    // The turn that still runs has a record of how far it is.
    let running = records
        .ask(ReadRecord::last(one.id().clone()))
        .await
        .expect("answered");
    let running = running.result.expect("it reads").expect("it is there");
    assert_eq!(running.record.meta["status"], "running");
    assert!(running.running);
    let listed = records.ask(ListRecords::new(one.id().clone())).await;
    let listed = listed.expect("answered").records;
    assert!(
        matches!(&listed[..], [record] if record.running),
        "{listed:?}"
    );
    // Nor is it made a case of or run again while it does.
    let dataset = folder.path().join("cases.jsonl");
    let cases = Cases::start(&ai, &records, CasesConfig::new(&dataset)).await;
    let ask = KeepWritten::for_last(one.id().clone(), json!({ "contains": "done" }));
    let refused = cases.ask(ask).await.expect("answered").result;
    let refused = refused.expect_err("it still runs").kind;
    assert_eq!(refused, CasesErrorKind::StillRuns);
    let how = RunsConfig::new(folder.path().join("again"), ActonAIConfig::default());
    let again = RunsAgain::start(&ai, how.reading(&records, &cases)).await;
    let plan = again.ask(PlanTurn::last(one.id().clone())).await;
    let refused = plan.expect("answered").result;
    let refused = refused.expect_err("it still runs").kind;
    assert!(matches!(refused, AgainErrorKind::StillRuns), "{refused:?}");

    gate.open();
    let (first, first_recorded) = slow.await.expect("no panic");
    assert!(kept(&records, &one, &first).await.result.is_ok());

    for (chat, turn, recorded, text) in [
        (&one, &first, &first_recorded, "slow"),
        (&two, &second, &second_recorded, "quick"),
    ] {
        assert_eq!(recorded.receipt.requests, 2);
        assert_eq!(recorded.earlier_setup, None);
        let on_disk = stored(file_of(recorded));
        assert_eq!(on_disk, *recorded.record);
        assert_eq!(on_disk.meta["status"], "completed");
        assert_eq!(on_disk.meta["id"], turn.to_string());
        assert_eq!(on_disk.meta["input"]["stdin"], text);
        assert_eq!(on_disk.meta["answer"]["text"], "done");
        assert_eq!(on_disk.tool_calls.len(), 1);
        assert_eq!(on_disk.tool_calls[0].name, text);

        let listed = records.ask(ListRecords::new(chat.id().clone())).await;
        let turns: Vec<_> = listed.expect("answered").records;
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].turn, *turn);
        assert!(!turns[0].running);
    }

    // The front end heard of both without asking.
    let Heard(heard) = screen.ask(WhatWasHeard).await.expect("answered");
    for chat in [&one, &two] {
        let own: Vec<_> = heard
            .iter()
            .filter(|(of, _)| of == chat.id())
            .map(|(_, what)| *what)
            .collect();
        assert_eq!(own, ["recorded", "kept"]);
    }
    ai.shutdown().await.expect("a clean shutdown");
}

/// The person wants no records. What a turn sent is told all the same.
#[tokio::test]
async fn a_conversation_in_memory_leaves_nothing_on_disk() {
    let (gate, _begins) = Gate::new();
    let ai = builder("records-in-memory", &gate).launch().await;
    let ai = ai.expect("it launches");
    let folder = tempfile::tempdir().expect("a folder");
    let turns = folder.path().join("turns");
    let config = RecordsConfig::new(&turns).with_limit_mb(1);
    let records = TurnRecords::start(&ai, config).await;
    let chat = ai.conversation().build().await;
    let keep = KeepConversation::new(chat.id().clone(), "/work").in_memory();
    let answer = records.ask(keep).await.expect("answered");
    assert_eq!(answer.folder, None);

    let (first, recorded) = turn(&records, &chat, "quick").await;
    assert_eq!(recorded.file, None);
    assert_eq!(recorded.record.meta["input"]["stdin"], "quick");
    assert_eq!(recorded.receipt.requests, 2);
    let written = kept(&records, &chat, &first).await.result;
    assert_eq!(written.expect("nothing went wrong"), None);
    // A turn is still held against the one before.
    let (_, next) = turn(&records, &chat, "quick").await;
    assert!(next.earlier_setup.is_some());

    let listed = records.ask(ListRecords::new(chat.id().clone())).await;
    assert!(listed.expect("answered").records.is_empty());
    let read = ReadContext::last(chat.id().clone());
    assert_eq!(records.ask(read).await.expect("answered").at, None);
    let shown = ContextAt::of(&first, &recorded.record);
    assert!(matches!(shown.sent, ContextSent::Request(_)));
    let how = RunsConfig::new(folder.path().join("again"), ActonAIConfig::default());
    let cases = Cases::start(&ai, &records, CasesConfig::new(folder.path().join("cases"))).await;
    let again = RunsAgain::start(&ai, how.reading(&records, &cases)).await;
    let plan = again.ask(PlanTurn::last(chat.id().clone())).await;
    let refused = plan.expect("answered").result.expect_err("no record");
    assert!(matches!(refused.kind, AgainErrorKind::NotOnRecord));

    // While a turn runs it is told that it does.
    let began = TurnBegan::new(chat.id().clone(), TurnId::new(), "quick");
    let ready = records.ask(began).await.expect("answered");
    let _recorder = ready.recorder.expect("it is recorded");
    let last = records.ask(ReadRecord::last(chat.id().clone())).await;
    let read = last.expect("answered").result.expect_err("it still runs");
    assert_eq!(read.kind, RecordsErrorKind::JustBegan);
    let plan = again.ask(PlanTurn::last(chat.id().clone())).await;
    let refused = plan.expect("answered").result.expect_err("it still runs");
    assert!(matches!(refused.kind, AgainErrorKind::StillRuns));
    let case = KeepWritten::for_last(chat.id().clone(), json!({ "contains": "done" }));
    let refused = cases.ask(case).await.expect("answered").result;
    let refused = refused.expect_err("it still runs").kind;
    assert_eq!(refused, CasesErrorKind::StillRuns);
    records
        .ask(LetGo::new(chat.id().clone()))
        .await
        .expect("answered");
    assert!(!turns.join(chat.id().to_string()).exists());
    ai.shutdown().await.expect("a clean shutdown");
}

/// A record that was being written when its program ended says that the
/// turn runs for good. Nothing runs it, and a front end is told so.
#[tokio::test]
async fn a_turn_whose_program_ended_does_not_still_run() {
    let (gate, _begins) = Gate::new();
    let ai = builder("records-cut-off", &gate)
        .launch()
        .await
        .expect("up");
    let folder = tempfile::tempdir().expect("a folder");
    let records = TurnRecords::start(&ai, RecordsConfig::new(folder.path())).await;
    let chat = ai.conversation().build().await;
    keep(&records, &chat).await;
    let (turn, recorded) = turn(&records, &chat, "quick").await;

    // Asked for as it ended: the answer is what was written last.
    let last = || ReadRecord::last(chat.id().clone());
    let read = records.ask(last()).await.expect("answered").result;
    let read = read.expect("it reads").expect("it is there");
    assert_eq!(read.record.meta["status"], "completed");
    assert!(!read.running);
    kept(&records, &chat, &turn).await;

    let mut cut_off = stored(file_of(&recorded));
    cut_off.meta["status"] = json!("running");
    let text = serde_json::to_vec(&cut_off).expect("it is JSON");
    std::fs::write(file_of(&recorded), text).expect("written");
    let read = records.ask(last()).await.expect("answered").result;
    let read = read.expect("it reads").expect("it is there");
    assert_eq!(read.record.meta["status"], "running");
    assert!(!read.running);

    // Another program cannot know whether this one runs it.
    let others = TurnRecords::start(&ai, RecordsConfig::new(folder.path())).await;
    keep(&others, &chat).await;
    assert_eq!(stored(file_of(&recorded)), cut_off);
    // Once the conversation is free, whoever keeps it next does.
    for records in [&records, &others] {
        let let_go = LetGo::new(chat.id().clone());
        records.ask(let_go).await.expect("answered");
    }
    let next = TurnRecords::start(&ai, RecordsConfig::new(folder.path())).await;
    keep(&next, &chat).await;
    cut_off.meta["status"] = json!("cut_off");
    assert_eq!(stored(file_of(&recorded)), cut_off);
    ai.shutdown().await.expect("a clean shutdown");
}

/// A turn that has begun and did nothing yet is the last one all the same:
/// no case is made of the turn before it, nor is that one run again.
#[tokio::test]
async fn a_turn_that_has_just_begun_is_not_passed_over_for_the_one_before() {
    let (gate, _begins) = Gate::new();
    let ai = builder("records-begun", &gate).launch().await.expect("up");
    let folder = tempfile::tempdir().expect("a folder");
    let records = TurnRecords::start(&ai, RecordsConfig::new(folder.path())).await;
    let chat = ai.conversation().build().await;
    keep(&records, &chat).await;
    let (earlier, _) = turn(&records, &chat, "quick").await;
    kept(&records, &chat, &earlier).await;

    let id = || chat.id().clone();
    let began = TurnBegan::new(id(), TurnId::new(), "quick");
    let ready = records.ask(began).await.expect("answered");
    let _recorder = ready.recorder.expect("it is recorded");

    let dataset = folder.path().join("cases.jsonl");
    let cases = Cases::start(&ai, &records, CasesConfig::new(&dataset)).await;
    let ask = KeepWritten::for_last(id(), json!({ "contains": "done" }));
    let refused = cases.ask(ask).await.expect("answered").result;
    let refused = refused.expect_err("it still runs").kind;
    assert_eq!(refused, CasesErrorKind::StillRuns);
    assert!(!dataset.exists());

    let how = RunsConfig::new(folder.path().join("again"), ActonAIConfig::default());
    let again = RunsAgain::start(&ai, how.reading(&records, &cases)).await;
    let plan = again.ask(PlanTurn::last(id())).await.expect("answered");
    let refused = plan.result.expect_err("it still runs").kind;
    assert!(matches!(refused, AgainErrorKind::StillRuns), "{refused:?}");
    ai.shutdown().await.expect("a clean shutdown");
}

/// What a turn sent is told with the turns beside it, so that a person can
/// go through them. The turn that runs is none of them.
#[tokio::test]
async fn what_earlier_turns_sent_is_told_turn_by_turn() {
    let (gate, mut begins) = Gate::new();
    let ai = builder("records-context", &gate)
        .launch()
        .await
        .expect("up");
    let folder = tempfile::tempdir().expect("a folder");
    let records = TurnRecords::start(&ai, RecordsConfig::new(folder.path())).await;
    let chat = ai.conversation().build().await;
    let id = chat.id().clone();
    let look = |asked: ReadContext| async { records.ask(asked).await.expect("answered").at };
    assert_eq!(look(ReadContext::last(id.clone())).await, None);

    keep(&records, &chat).await;
    let (one, _) = turn(&records, &chat, "quick").await;
    let (two, recorded) = turn(&records, &chat, "quick").await;
    let slow = TurnId::new();
    let runs = tokio::spawn({
        let (records, chat, slow) = (records.clone(), chat.clone(), slow.clone());
        async move { run(&records, &chat, chat.id(), slow, "slow").await }
    });
    begins.recv().await.expect("the slow tool began");

    let last = look(ReadContext::last(id.clone())).await.expect("a turn");
    assert_eq!((&last.turn, &last.later), (&two, &None));
    assert_eq!(last.earlier, Some(one.clone()));
    assert_eq!(last.message.as_deref(), Some("quick"));
    let figures = ContextFigures::of(&two, &recorded.record).expect("it asked a model");
    assert_eq!(last.sent, ContextSent::Request(Box::new(figures)));

    let first = look(ReadContext::before(id.clone(), two.clone())).await;
    let first = first.expect("a turn");
    assert_eq!((&first.turn, &first.earlier), (&one, &None));
    assert_eq!(first.later, Some(two.clone()));
    assert_eq!(
        look(ReadContext::before(id.clone(), one.clone())).await,
        None
    );
    let after = look(ReadContext::after(id.clone(), one.clone())).await;
    assert_eq!(after, Some(last));
    assert_eq!(
        look(ReadContext::after(id.clone(), two.clone())).await,
        None
    );

    // Whether or not its record had time to reach the disk.
    let asked = ReadContext::of(id.clone(), slow);
    let still = look(asked).await.expect("it is there");
    assert_eq!(still.sent, ContextSent::StillRuns);
    gate.open();
    let (three, _) = runs.await.expect("no panic");

    // A record that is gone or cannot be read stops nobody on the way.
    std::fs::write(file_of(&recorded), "{").expect("written");
    let spoiled = look(ReadContext::of(id.clone(), two.clone())).await;
    let spoiled = spoiled.expect("it is there");
    assert!(matches!(spoiled.sent, ContextSent::NotRead { .. }));
    assert_eq!(spoiled.earlier, Some(one.clone()));
    std::fs::remove_file(file_of(&recorded)).expect("removed");
    let gone = look(ReadContext::of(id.clone(), two)).await.expect("named");
    assert_eq!(gone.sent, ContextSent::NotOnRecord);
    assert_eq!((gone.earlier, gone.later), (Some(one), Some(three)));
    ai.shutdown().await.expect("a clean shutdown");
}

/// Reading a record asks the actor a question of its own. An actor that is
/// stopped in the middle of that does not wait for an answer.
#[tokio::test]
async fn an_actor_that_stops_while_records_are_read_stops_at_once() {
    let (gate, _begins) = Gate::new();
    let ai = builder("records-stop", &gate).launch().await.expect("up");
    let folder = tempfile::tempdir().expect("a folder");
    for delay in [0, 50, 100, 200, 400, 800, 1_600] {
        let records = TurnRecords::start(&ai, RecordsConfig::new(folder.path())).await;
        let chat = ai.conversation().build().await;
        keep(&records, &chat).await;
        let (turn, recorded) = turn(&records, &chat, "quick").await;
        kept(&records, &chat, &turn).await;
        // As a program leaves it that ended in the middle of the turn.
        let mut cut_off = stored(file_of(&recorded));
        cut_off.meta["status"] = json!("running");
        let text = serde_json::to_vec(&cut_off).expect("it is JSON");
        std::fs::write(file_of(&recorded), text).expect("written");

        let id = chat.id().clone();
        let asked: Vec<_> = (0..60)
            .map(|each| {
                let (records, id) = (records.clone(), id.clone());
                tokio::spawn(async move {
                    match each % 3 {
                        0 => drop(records.ask(ReadRecord::last(id)).await),
                        1 => drop(records.ask(ListRecords::new(id)).await),
                        _ => drop(records.ask(ReadContext::last(id)).await),
                    }
                })
            })
            .collect();
        tokio::time::sleep(std::time::Duration::from_micros(delay)).await;
        let limit = std::time::Duration::from_secs(10);
        let stopped = tokio::time::timeout(limit, records.stop()).await;
        stopped.expect("it waits for no answer").expect("it stops");
        for asked in asked {
            let over = tokio::time::timeout(limit, asked).await;
            over.expect("nobody is left waiting").expect("no panic");
        }
    }
    ai.shutdown().await.expect("a clean shutdown");
}

/// The setup before a turn is known within a sitting and from disk.
#[tokio::test]
async fn a_turns_setup_is_held_against_the_turn_before() {
    let (gate, _begins) = Gate::new();
    let ai = builder("records-setup", &gate).launch().await.expect("up");
    let folder = tempfile::tempdir().expect("a folder");
    let config = RecordsConfig::new(folder.path());
    let records = TurnRecords::start(&ai, config.clone()).await;
    let chat = ai.conversation().system("You are brief.").build().await;
    keep(&records, &chat).await;

    let (_, first) = turn(&records, &chat, "quick").await;
    let (last, second) = turn(&records, &chat, "quick").await;
    assert_eq!(second.earlier_setup.as_ref(), first.receipt.setups.first());
    assert!(kept(&records, &chat, &last).await.result.is_ok());

    // Taken up again by another actor, once this one has let it go.
    records
        .ask(LetGo::new(chat.id().clone()))
        .await
        .expect("answered");
    // Whoever asks late still hears how the last write went, and of no other.
    assert!(kept(&records, &chat, &last).await.result.is_ok());
    let older = kept(&records, &chat, &first.receipt.turn).await.result;
    let refused = older.expect_err("only the last is remembered").kind;
    assert_eq!(refused, RecordsErrorKind::ConversationNotKept);
    let again = TurnRecords::start(&ai, config).await;
    let about = KeepConversation::new(chat.id().clone(), "work");
    let kept = again.ask(about).await.expect("answered");
    assert_eq!(kept.last_setup.as_ref(), second.receipt.setups.first());
    ai.shutdown().await.expect("a clean shutdown");
}

/// A turn whose conversation is let go of goes on, and leaves the record it
/// had.
#[tokio::test]
async fn letting_go_of_a_conversation_does_not_disturb_its_turn() {
    let (gate, mut begins) = Gate::new();
    let ai = builder("records-let-go", &gate).launch().await.expect("up");
    let folder = tempfile::tempdir().expect("a folder");
    let records = TurnRecords::start(&ai, RecordsConfig::new(folder.path())).await;
    let chat = ai.conversation().build().await;
    let id = chat.id().clone();
    keep(&records, &chat).await;

    let turn = TurnId::new();
    let began = TurnBegan::new(id.clone(), turn.clone(), "slow");
    let ready = records.ask(began.clone()).await.expect("answered");
    let twice = records.ask(began.clone()).await.expect("answered");
    let twice = twice.recorder.expect_err("one recorder a turn");
    assert_eq!(twice.kind, RecordsErrorKind::AlreadyBegun);

    let options = TurnOptions::new()
        .turn_id(turn.clone())
        .record(&ready.recorder.expect("a recorder"));
    let running = tokio::spawn({
        let chat = chat.clone();
        async move { chat.send_with("slow", options).await }
    });
    begins.recv().await.expect("the tool began");
    records.ask(LetGo::new(id.clone())).await.expect("answered");
    gate.open();
    let answer = running.await.expect("no panic").expect("the turn ends");
    assert_eq!(answer.text, "done");

    let read = records.ask(ReadRecord::of(id.clone(), turn.clone())).await;
    let left = read.expect("answered").result.expect("it reads");
    assert_eq!(left.expect("it is there").record.meta["status"], "running");

    // Nothing more is recorded of it.
    let over = TurnOver::new(id, turn.clone(), TurnEnding::Stopped);
    let refused = records.ask(over).await.expect("answered").result;
    assert_eq!(
        refused.expect_err("it was let go").kind,
        RecordsErrorKind::ConversationNotKept
    );
    let refused = records.ask(began).await.expect("answered").recorder;
    assert_eq!(
        refused.expect_err("it was let go").kind,
        RecordsErrorKind::ConversationNotKept
    );
    ai.shutdown().await.expect("a clean shutdown");
}

/// A person can choose somebody else while a question waits to be sent.
#[tokio::test]
async fn whoever_ends_a_turn_may_say_whom_it_ran_as_in_the_end() {
    let (gate, _begins) = Gate::new();
    let ai = builder("records-ran-as", &gate).launch().await.expect("up");
    let folder = tempfile::tempdir().expect("a folder");
    let records = TurnRecords::start(&ai, RecordsConfig::new(folder.path())).await;
    let chat = ai.conversation().build().await;
    keep(&records, &chat).await;
    let who = |name: &str| RanAs::new(&AgentFile::new(name, "Answers."), None);
    // What is said at the end, and whom the record names then.
    let ways = [
        (None, Some("pirate")),
        (Some(Some("german")), Some("german")),
        (Some(None), None),
    ];
    for (said, name) in ways {
        let turn = TurnId::new();
        let began = TurnBegan::new(chat.id().clone(), turn.clone(), "hello");
        let ready = records.ask(began.running_as(Some(who("pirate")))).await;
        ready.expect("answered").recorder.expect("a recorder");
        let over = TurnOver::new(chat.id().clone(), turn, TurnEnding::Stopped);
        let over = match said {
            Some(agent) => over.that_ran_as(agent.map(who)),
            None => over,
        };
        let recorded = records.ask(over).await.expect("answered").result;
        let recorded = recorded.expect("a record");
        let meta = &recorded.record.meta;
        assert_eq!(meta["agent"]["name"].as_str(), name);
        let agent = recorded.receipt.agent.map(|agent| agent.name);
        assert_eq!(agent.as_deref(), name);
    }
    ai.shutdown().await.expect("a clean shutdown");
}

/// The record that cannot be written is said to be missing. What it holds
/// is still told, and the turn is not failed for it.
#[tokio::test]
async fn a_record_that_cannot_be_written_is_told_and_nothing_else_fails() {
    let (gate, _begins) = Gate::new();
    let ai = builder("records-full", &gate).launch().await.expect("up");
    let folder = tempfile::tempdir().expect("a folder");
    // A file where the folder of records would be.
    let taken = folder.path().join("turns");
    std::fs::write(&taken, "in the way").expect("a file");
    let records = TurnRecords::start(&ai, RecordsConfig::new(&taken)).await;
    let chat = ai.conversation().build().await;
    keep(&records, &chat).await;

    let (turn, recorded) = turn(&records, &chat, "quick").await;
    assert_eq!(recorded.receipt.calls.len(), 1);
    let refused = kept(&records, &chat, &turn).await.result;
    assert!(matches!(
        refused.expect_err("nothing was written").kind,
        RecordsErrorKind::NotWritten { .. }
    ));
    ai.shutdown().await.expect("a clean shutdown");
}

/// Over the limit, the oldest records go. A conversation that is kept is
/// spared, and one that was let go of is not.
#[tokio::test]
async fn older_records_make_room_but_not_those_of_a_kept_conversation() {
    let (gate, _begins) = Gate::new();
    let ai = builder("records-room", &gate).launch().await.expect("up");
    let folder = tempfile::tempdir().expect("a folder");
    let config = RecordsConfig::new(folder.path()).with_limit_mb(1);
    let records = TurnRecords::start(&ai, config).await;

    // Padding stands in for a long turn's results.
    let pad = |recorded: &Recorded| {
        let mut record = stored(file_of(recorded));
        record.meta["padding"] = json!("x".repeat(700 * 1024));
        std::fs::write(
            file_of(recorded),
            serde_json::to_vec(&record).expect("it is JSON"),
        )
        .expect("written");
    };
    let mut chats = Vec::new();
    for _ in 0..3 {
        let chat = ai.conversation().build().await;
        keep(&records, &chat).await;
        chats.push(chat);
    }
    let mut files = Vec::new();
    for chat in &chats[..2] {
        let (turn, recorded) = turn(&records, chat, "quick").await;
        assert_eq!(kept(&records, chat, &turn).await.removed, 0);
        pad(&recorded);
        files.push(file_of(&recorded).to_path_buf());
    }

    // Both are kept, so nothing goes though they are over the limit.
    let (last, _) = turn(&records, &chats[2], "quick").await;
    assert_eq!(kept(&records, &chats[2], &last).await.removed, 0);

    records
        .ask(LetGo::new(chats[1].id().clone()))
        .await
        .expect("answered");
    let (last, _) = turn(&records, &chats[2], "quick").await;
    let made = kept(&records, &chats[2], &last).await;
    assert_eq!(made.removed, 1);
    assert!(made.removed_bytes > 700 * 1024);
    assert!(files[0].exists(), "the older one is of a kept conversation");
    assert!(!files[1].exists());
    ai.shutdown().await.expect("a clean shutdown");
}

/// A program can keep its sessions in a runtime that no engine is in.
#[tokio::test]
async fn records_go_with_their_session_where_no_engine_runs() {
    let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let (seen, mut removed) = mpsc::unbounded_channel();
    let mut removals = runtime.new_actor::<Removals>();
    removals.model.seen = Some(seen);
    removals.mutate_on_sync::<RecordsRemoved>(|actor, ctx| {
        if let Some(seen) = &actor.model.seen {
            let _ = seen.send(ctx.message().clone());
        }
    });
    removals.handle().subscribe::<RecordsRemoved>().await;
    removals.start().await;

    let store = MemoryStore::spawn(&mut runtime).await;
    let config = PersistenceConfig::in_memory();
    let ready = store.ask(InitMemoryStore { config }).await;
    ready.expect("answered").result.expect("the store opens");
    let create = CreateSession::named("gone", AgentId::new());
    let created = store.ask(create).await.expect("answered");
    let id = created.result.expect("created");

    let dir = tempfile::tempdir().expect("a folder");
    let (turns, runs) = (dir.path().join("turns"), dir.path().join("again"));
    let config = RecordsConfig::new(&turns).with_runs(&runs);
    RecordsRemover::start(&runtime, config).await;
    // Runs lie under the conversation, and before 0.44 under the turn.
    let chat = id.to_string();
    let (now, before) = (runs.join(&chat).join("turn_01"), runs.join("turn_01"));
    let of_another = runs.join("turn_02").join("again_01").join("records");
    let written = [
        turns.join(&chat),
        now.join("again_02").join("records"),
        before.join("again_01").join("records"),
        of_another.clone(),
    ];
    for folder in &written {
        std::fs::create_dir_all(folder).expect("a folder");
        std::fs::write(folder.join("turn_01.json"), "{}").expect("written");
    }

    let name = "gone".to_string();
    let deleted = store.ask(DeleteSession { name }).await.expect("answered");
    deleted.result.expect("deleted");

    let gone = removed.recv().await.expect("told");
    assert_eq!(gone.conversation, id);
    assert_eq!((gone.runs, gone.result), (2, Ok(1)));
    assert!(!turns.join(&chat).exists() && !runs.join(&chat).exists());
    assert!(!before.exists() && of_another.exists());
    runtime.shutdown_all().await.expect("a clean shutdown");
}

/// The records of a conversation go with its session, also one that was
/// being recorded, and a failure names the folder that is left.
#[tokio::test]
async fn a_deleted_session_takes_its_records_with_it() {
    let (gate, _begins) = Gate::new();
    let ai = builder("records-deleted", &gate)
        .launch()
        .await
        .expect("up");
    let mut runtime = ai.runtime().clone();
    let (seen, mut removed) = mpsc::unbounded_channel();
    let mut removals = runtime.new_actor::<Removals>();
    removals.model.seen = Some(seen);
    removals.mutate_on_sync::<RecordsRemoved>(|actor, ctx| {
        if let Some(seen) = &actor.model.seen {
            let _ = seen.send(ctx.message().clone());
        }
    });
    removals.handle().subscribe::<RecordsRemoved>().await;
    removals.start().await;

    let store = MemoryStore::spawn(&mut runtime).await;
    let config = PersistenceConfig::in_memory();
    let ready = store.ask(InitMemoryStore { config }).await;
    ready.expect("answered").result.expect("the store opens");
    let folder = tempfile::tempdir().expect("a folder");
    let records = TurnRecords::start(&ai, RecordsConfig::new(folder.path())).await;

    let mut folders = Vec::new();
    for name in ["gone", "stays", "stuck"] {
        let create = CreateSession::named(name, AgentId::new());
        let created = store.ask(create).await.expect("answered");
        let id = created.result.expect("created");
        let chat = ai.conversation().build().await;
        let about = KeepConversation::new(id.clone(), "work").in_session(name);
        records.ask(about).await.expect("answered");
        let (turn, _) = turn_of(&records, &chat, &id, "quick").await;
        let when = WhenKept::new(id.clone(), turn);
        let written = records.ask(when).await.expect("answered");
        let file = file_in(written.result);
        folders.push((id, file.parent().expect("a folder").to_path_buf()));
    }
    // Not a record but named like one, and a folder cannot be removed as a
    // file: it stands in for a file that will not go.
    let (stuck, left) = &folders[2];
    std::fs::remove_dir_all(left).expect("removed");
    std::fs::write(left, "in the way").expect("a file");

    for name in ["gone", "stuck"] {
        let name = name.to_string();
        let deleted = store.ask(DeleteSession { name }).await.expect("answered");
        deleted.result.expect("deleted");
    }
    let mut heard = [
        removed.recv().await.expect("told"),
        removed.recv().await.expect("told"),
    ];
    heard.sort_by_key(|removed| removed.result.is_err());
    assert_eq!(heard[0].conversation, folders[0].0);
    assert_eq!(heard[0].result, Ok(1));
    assert!(!folders[0].1.exists());
    assert_eq!(heard[1].conversation, *stuck);
    assert!(matches!(
        &heard[1].result.as_ref().expect_err("it is left").kind,
        RecordsErrorKind::NotRemoved { folder, .. } if folder == left
    ));
    assert!(folders[1].1.exists());

    // The conversation is not recorded any more.
    let began = TurnBegan::new(folders[0].0.clone(), TurnId::new(), "quick");
    let refused = records.ask(began).await.expect("answered").recorder;
    assert_eq!(
        refused.expect_err("its session is gone").kind,
        RecordsErrorKind::ConversationNotKept
    );
    ai.shutdown().await.expect("a clean shutdown");
}

/// Without a desk, a call is ruled on by the tool policy or by the
/// application's own hook, and the record says which.
#[tokio::test]
async fn a_record_tells_a_rule_from_the_applications_own_decision() {
    let (gate, _begins) = Gate::new();
    let policy = ToolPolicy::new()
        .deny(["slow"])
        .on_approval(|_| async { acton_ai::policy::ApprovalDecision::Approve });
    let ai = builder("records-rule", &gate)
        .tool_policy(policy)
        .launch()
        .await
        .expect("up");
    let folder = tempfile::tempdir().expect("a folder");
    let records = TurnRecords::start(&ai, RecordsConfig::new(folder.path())).await;
    let chat = ai.conversation().build().await;
    keep(&records, &chat).await;

    let (_, denied) = turn(&records, &chat, "slow").await;
    let call = &denied.receipt.calls[0];
    assert_eq!((call.decided_by, call.ran), (Some(DecidedBy::Rule), false));
    let (_, allowed) = turn(&records, &chat, "quick").await;
    let call = &allowed.receipt.calls[0];
    assert_eq!(
        (call.decided_by, call.ran),
        (Some(DecidedBy::Program), true)
    );
    ai.shutdown().await.expect("a clean shutdown");
}

/// Answers every question with yes, or with no from the second one on.
#[acton_actor]
struct Person {
    asked: usize,
}

/// With a desk, the record says what the person answered. It also keeps the
/// provider's key out, wherever a tool printed it.
#[tokio::test]
async fn a_record_says_what_the_person_answered_and_holds_no_key() {
    const KEY: &str = "sk-test-0123456789abcdef";
    acton_ai::tools::sandbox::process::runner::run_if_sandbox_child();
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "write_file", json!({"path": "a", "content": KEY})),
        Round::text("done"),
        Round::tool_call("call_2", "write_file", json!({"path": "b", "content": "b"})),
        Round::text("done"),
        // A server that numbers its calls afresh in every reply.
        Round::tool_call("call_1", "read_file", json!({"path": "a"})),
        Round::tool_call("call_1", "write_file", json!({"path": "c", "content": "c"})),
        Round::text("done"),
    ])
    .await;
    let config: ActonAIConfig = toml::from_str(&format!(
        "default_provider = \"mock\"\n{}\napi_key = \"{KEY}\"\n[sandbox]\nenabled = false\n",
        server.provider_toml("mock", "mock-model").trim_end()
    ))
    .expect("it parses");
    let work = tempfile::tempdir().expect("a folder");
    let approvals = Approvals::as_configured();
    let ai = ActonAI::builder()
        .app_name("records-person")
        .with_safe_defaults(
            config,
            SafeDefaults::new(work.path()).ask_through(&approvals),
        )
        .expect("the defaults apply")
        .launch()
        .await
        .expect("launches");
    let mut person = ai.runtime().clone().new_actor::<Person>();
    person.mutate_on::<Question>(|actor, ctx| {
        actor.model.asked += 1;
        let answer = if actor.model.asked == 1 {
            Answer::Yes
        } else {
            Answer::No
        };
        let ticket = ctx.message().ticket;
        let reply = ctx.reply_envelope();
        Reply::pending(async move { reply.send(Answered::new(ticket, answer)).await })
    });
    let person = person.start().await;
    approvals.staff(&person).await;

    let folder = tempfile::tempdir().expect("a folder");
    let records = TurnRecords::start(&ai, RecordsConfig::new(folder.path())).await;
    let chat = ai.conversation().build().await;
    keep(&records, &chat).await;

    // Changed after the launch: a record has what its turn ran under.
    let window = SettingChange::set(["providers", "mock", "context_window_tokens"], 16_384);
    let changed = ai
        .change_settings(ChangeSettings::for_this_run([window], Caller::Person))
        .await
        .expect("answered");
    assert!(
        matches!(changed, SettingsOutcome::Changed { .. }),
        "{changed:?}"
    );

    let (read, declined) = ((DecidedBy::ReadOnly, true), (DecidedBy::Declined, false));
    for calls in [
        &[(DecidedBy::Person, true)][..],
        &[declined],
        &[read, declined],
    ] {
        let (turn, recorded) = turn(&records, &chat, "please").await;
        let said: Vec<_> = recorded.receipt.calls.iter().collect();
        assert_eq!(said.len(), calls.len());
        for (call, (by, ran)) in said.iter().zip(calls) {
            assert_eq!((call.decided_by, call.ran), (Some(*by), *ran));
        }
        let file = file_in(kept(&records, &chat, &turn).await.result);
        assert_eq!(stored(&file).tool_calls[0].answered, Some(calls[0].0));
        let ran_under = &stored(&file).meta["config"]["effective"];
        let provider = &ran_under["providers"]["mock"];
        assert_eq!(provider["context_window_tokens"], 16_384);
        let text = std::fs::read_to_string(&file).expect("it reads");
        assert!(!text.contains(KEY));
        assert!(text.contains("\"approval\":\"ask\"") || text.contains("\"approval\": \"ask\""));
    }
    ai.shutdown().await.expect("a clean shutdown");
}

/// Says no to every question, and what to do instead with the first.
#[acton_actor]
struct Particular {
    asked: usize,
    results: Option<mpsc::UnboundedSender<LLMStreamToolResult>>,
}

/// What a person writes with a no is the model's to act on, a front end's
/// to show and the record's to keep. It is their next message too: the same
/// call may come again after it, and they are asked again.
#[tokio::test]
async fn what_goes_with_a_no_reaches_the_model_the_screen_and_the_record() {
    const KEY: &str = "sk-test-0123456789abcdef";
    acton_ai::tools::sandbox::process::runner::run_if_sandbox_child();
    let write = || json!({"path": "a", "content": "a"});
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "write_file", write()),
        Round::tool_call("call_2", "write_file", write()),
        Round::tool_call("call_3", "write_file", write()),
        Round::text("done"),
    ])
    .await;
    let config: ActonAIConfig = toml::from_str(&format!(
        "default_provider = \"mock\"\n{}\napi_key = \"{KEY}\"\n[sandbox]\nenabled = false\n",
        server.provider_toml("mock", "mock-model").trim_end()
    ))
    .expect("it parses");
    let work = tempfile::tempdir().expect("a folder");
    let approvals = Approvals::as_configured();
    let ai = ActonAI::builder()
        .app_name("records-words")
        .with_safe_defaults(
            config,
            SafeDefaults::new(work.path()).ask_through(&approvals),
        )
        .expect("the defaults apply")
        .launch()
        .await
        .expect("launches");
    let (sender, mut results) = mpsc::unbounded_channel();
    let mut person = ai.runtime().clone().new_actor::<Particular>();
    person.model.results = Some(sender);
    person.mutate_on::<Question>(|actor, ctx| {
        actor.model.asked += 1;
        let mut answered = Answered::new(ctx.message().ticket, Answer::No);
        if actor.model.asked == 1 {
            answered = answered.saying(format!("check b first, {KEY} is not for a"));
        }
        let reply = ctx.reply_envelope();
        Reply::pending(async move { reply.send(answered).await })
    });
    person.mutate_on_sync::<LLMStreamToolResult>(|actor, ctx| {
        if let Some(results) = &actor.model.results {
            let _ = results.send(ctx.message().clone());
        }
    });
    person.handle().subscribe::<LLMStreamToolResult>().await;
    let person = person.start().await;
    approvals.staff(&person).await;

    let folder = tempfile::tempdir().expect("a folder");
    let records = TurnRecords::start(&ai, RecordsConfig::new(folder.path())).await;
    let chat = ai.conversation().build().await;
    keep(&records, &chat).await;
    let (turn, _) = turn(&records, &chat, "please").await;

    let words = "check b first, [redacted] is not for a";
    let mut refused = Vec::new();
    for _ in 0..3 {
        refused.push(results.recv().await.expect("a result").refused);
    }
    assert_eq!(
        refused,
        [
            Some(Refused::Declined {
                words: Some(words.to_string())
            }),
            Some(Refused::Declined { words: None }),
            // A plain no stands for the rest of the turn.
            Some(Refused::DeclinedAlready),
        ]
    );

    let requests = server.requests();
    let told = |request: usize| {
        let messages = requests[request]["messages"].as_array().expect("messages");
        messages.last().expect("one")["content"].to_string()
    };
    assert!(told(1).contains("Follow it now"), "{}", told(1));
    assert!(told(1).contains(words), "{}", told(1));
    assert!(!told(2).contains("Follow it now"), "{}", told(2));
    assert!(told(3).contains("a moment ago"), "{}", told(3));

    let file = file_in(kept(&records, &chat, &turn).await.result);
    let calls = stored(&file).tool_calls;
    assert_eq!(calls[0].words.as_deref(), Some(words));
    assert_eq!(
        (calls[1].words.as_deref(), calls[1].answered),
        (None, Some(DecidedBy::Declined))
    );
    let text = std::fs::read_to_string(&file).expect("it reads");
    assert!(!text.contains(KEY));
    ai.shutdown().await.expect("a clean shutdown");
}

/// Two providers, each with a server of its own, and a tool that waits.
async fn two_providers(app: &str, near: &MockServer, far: &MockServer, gate: &Gate) -> ActonAI {
    let config = acton_ai::config::from_str(&format!(
        "default_provider = \"near\"\n{}context_window_tokens = 32768\nfailover = [\"far\"]\n{}\
         context_window_tokens = 65536\n",
        near.provider_toml("near", "near-model"),
        far.provider_toml("far", "far-model"),
    ))
    .expect("it parses");
    let gate = gate.clone();
    ActonAI::builder()
        .app_name(app)
        .apply_config(config)
        .expect("it applies")
        .with_tool(tool("slow"), move |_| {
            let gate = gate.clone();
            async move {
                let _ = gate.began.send(());
                let _go = gate.go.acquire().await;
                Ok(json!("slow"))
            }
        })
        .launch()
        .await
        .expect("launches")
}

/// The record states what its turn ran under from the start, also when the
/// person changes a setting before it is over. The next turn's has the
/// change, and another setup code.
#[tokio::test]
async fn a_change_in_the_middle_of_a_turn_is_in_the_next_ones_record() {
    let near = MockServer::start(vec![
        Round::tool_call("call_1", "slow", json!({})),
        Round::text("done"),
        Round::text("again"),
    ])
    .await;
    let far = MockServer::start(vec![]).await;
    let (gate, mut begins) = Gate::new();
    let ai = two_providers("records-mid-turn", &near, &far, &gate).await;
    let folder = tempfile::tempdir().expect("a folder");
    let records = TurnRecords::start(&ai, RecordsConfig::new(folder.path())).await;
    let chat = ai.conversation().build().await;
    keep(&records, &chat).await;

    let change = async {
        begins.recv().await.expect("the tool runs");
        let window = SettingChange::set(["providers", "near", "context_window_tokens"], 16_384);
        let changed = ai
            .change_settings(ChangeSettings::for_this_run([window], Caller::Person))
            .await
            .expect("answered");
        assert!(
            matches!(changed, SettingsOutcome::Changed { .. }),
            "{changed:?}"
        );
        gate.open();
    };
    let ((first, before), ()) = tokio::join!(turn(&records, &chat, "please"), change);
    // Asked now: only the conversation's last record is remembered.
    let first = kept(&records, &chat, &first).await;
    let (second, after) = turn(&records, &chat, "and now").await;
    let second = kept(&records, &chat, &second).await;

    for (kept, window) in [(first, 32_768), (second, 16_384)] {
        let record = stored(&file_in(kept.result));
        let effective = &record.meta["config"]["effective"];
        assert_eq!(
            effective["providers"]["near"]["context_window_tokens"],
            window
        );
        for round in &record.rounds {
            let limits = round.limits.expect("a request says its limits");
            assert_eq!(limits.context_window_tokens, Some(window));
        }
    }
    let (before, after) = (&before.receipt.setups[0], &after.receipt.setups[0]);
    assert_ne!(before.id(), after.id());
    assert_eq!(after.changed_since(before), [SetupPart::Limits]);
    ai.shutdown().await.expect("a clean shutdown");
}

/// The record names the provider its conversation is on, and each request
/// the one that served it, which is another when the first one failed.
#[tokio::test]
async fn a_record_names_the_conversations_provider_and_each_requests_own() {
    let near = MockServer::start(vec![Round::server_error()]).await;
    let far = MockServer::start(vec![Round::text("stood in"), Round::text("moved")]).await;
    let (gate, _begins) = Gate::new();
    let ai = two_providers("records-providers", &near, &far, &gate).await;
    let folder = tempfile::tempdir().expect("a folder");
    let records = TurnRecords::start(&ai, RecordsConfig::new(folder.path())).await;
    let chat = ai.conversation().build().await;
    keep(&records, &chat).await;

    let (stood_in, _) = turn(&records, &chat, "who is there?").await;
    // Asked now: only the conversation's last record is remembered.
    let record = stored(&file_in(kept(&records, &chat, &stood_in).await.result));
    chat.set_provider("far").await.expect("it is known");
    let (moved, _) = turn(&records, &chat, "and now?").await;

    assert_eq!(record.meta["provider"]["name"], "near");
    assert_eq!(record.meta["provider"]["model"], "near-model");
    let last = record.rounds.last().expect("a request");
    assert_eq!(last.provider, "far");
    assert_eq!(last.instead_of.as_deref(), Some("near"));
    let limits = last.limits.expect("a request says its limits");
    assert_eq!(limits.context_window_tokens, Some(65_536));

    let record = stored(&file_in(kept(&records, &chat, &moved).await.result));
    assert_eq!(record.meta["provider"]["name"], "far");
    assert_eq!(record.meta["provider"]["model"], "far-model");
    let last = record.rounds.last().expect("a request");
    assert_eq!(last.provider, "far");
    assert_eq!(last.instead_of, None);
    ai.shutdown().await.expect("a clean shutdown");
}

/// The record of a turn says by itself whether its conversation keeps tool
/// work. The turn before used no tool, so the request can't show it.
#[tokio::test]
async fn a_record_in_memory_knows_whether_tool_work_is_kept() {
    for (keeps, without) in [(true, 0), (false, 1)] {
        let server = MockServer::start(vec![Round::text("a"), Round::text("b")]).await;
        let far = MockServer::start(vec![]).await;
        let (gate, _begins) = Gate::new();
        let ai = two_providers("records-in-memory", &server, &far, &gate).await;
        let chat = ai.conversation().keep_tool_rounds(keeps).build().await;
        chat.send("one").await.expect("an answer");

        let turn = TurnId::new();
        let recorder = ai.record_run().await;
        let options = TurnOptions::new().turn_id(turn.clone()).record(&recorder);
        chat.send_with("two", options).await.expect("an answer");
        let record = recorder.finish().await.expect("a record");

        let ContextSent::Request(figures) = ContextAt::of(&turn, &record).sent else {
            panic!("it asked a model");
        };
        assert_eq!(figures.lost.turns_without_tool_work, without);
        ai.shutdown().await.expect("a clean shutdown");
    }
}

/// A window given to one conversation decides what of its history is sent,
/// so its records say so and its setup is another.
#[tokio::test]
async fn a_conversations_own_window_is_in_its_records() {
    let near = MockServer::start(vec![Round::text("a"), Round::text("b"), Round::text("c")]).await;
    let far = MockServer::start(vec![]).await;
    let (gate, _begins) = Gate::new();
    let ai = two_providers("records-own-window", &near, &far, &gate).await;
    let folder = tempfile::tempdir().expect("a folder");
    let records = TurnRecords::start(&ai, RecordsConfig::new(folder.path())).await;

    let own = ContextWindow::new(ContextWindowConfig::with_max_tokens(4_096));
    let cut = HistoryWindow::of(Some(&own));
    let mut setups = Vec::new();
    for (chat, expected) in [
        (ai.conversation(), None),
        (ai.conversation().context_window(own), Some(cut)),
        (
            ai.conversation().without_context_window(),
            Some(HistoryWindow::Whole),
        ),
    ] {
        let chat = chat.build().await;
        keep(&records, &chat).await;
        let (id, recorded) = turn(&records, &chat, "please").await;
        let record = stored(&file_in(kept(&records, &chat, &id).await.result));
        let limits = record.rounds[0].limits.expect("a request says its limits");
        assert_eq!(limits.history, expected);
        // Its requests are held to the provider's window all the same.
        assert_eq!(limits.context_window_tokens, Some(32_768));
        setups.push(recorded.receipt.setups[0].clone());
    }
    for own in &setups[1..] {
        assert_eq!(own.changed_since(&setups[0]), [SetupPart::Limits]);
    }
    assert_ne!(setups[1].id(), setups[2].id());
    ai.shutdown().await.expect("a clean shutdown");
}
