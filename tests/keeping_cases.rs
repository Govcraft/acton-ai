//! Keeping recorded turns as cases through [`Cases`], as an application
//! does it.
//!
//! Under test here: conversations are served at the same time, a proposal
//! outlives the next turn but not its session, nobody is left waiting, a
//! case is kept once, and no key gets into a dataset.
//!
//! Nothing sleeps. The model says when it is asked for a check and waits
//! to be let go.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use acton_ai::case::suggest::SuggestionErrorKind;
use acton_ai::case::{
    CaseErrorKind, CaseKept, Cases, CasesConfig, CasesError, CasesErrorKind, Dataset, EarlierCalls,
    Expect, KeepCheck, KeepWritten, Kept, Proposal, ProposeCheck, ReadCheck, SkipCheck,
};
use acton_ai::memory::{
    CreateSession, DeleteSession, InitMemoryStore, MemoryStore, PersistenceConfig,
};
use acton_ai::prelude::*;
use acton_ai::record::{
    KeepConversation, RecordsConfig, TurnBegan, TurnEnding, TurnOver, TurnRecords, WhenKept,
};
use acton_ai::types::{CheckId, CheckRequestId};
use serde_json::{json, Value};
use tokio::sync::{mpsc, Semaphore};

const KEY: &str = "sk-test-0123456789abcdef";

/// Answers a turn at once with the number in its message. Asked for a
/// check, it says so, waits to be let go and proposes that number.
#[derive(Debug)]
struct Checker {
    asked: mpsc::UnboundedSender<String>,
    go: Arc<Semaphore>,
}

#[async_trait]
impl LLMClient for Checker {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        let said = request.messages.last().expect("a message");
        let said = said.content.to_string();
        let number: String = said.chars().filter(char::is_ascii_digit).take(2).collect();
        let text = if said.contains("\"a-short-name\"") {
            let _ = self.asked.send(number.clone());
            self.go.acquire().await.expect("it stays open").forget();
            if said.contains("leak") {
                json!({ "id": "leaky", "expect": { "contains": KEY } }).to_string()
            } else {
                json!({ "id": format!("has {number}"), "expect": { "contains": number } })
                    .to_string()
            }
        } else if said.contains("leak") {
            format!("It is {KEY}.")
        } else {
            format!("There are {number}.")
        };
        Ok(LLMClientResponse::new(text, StopReason::EndTurn))
    }

    fn provider_name(&self) -> &'static str {
        "checker"
    }
}

/// An application that keeps cases.
struct App {
    ai: ActonAI,
    records: ActorHandle,
    cases: ActorHandle,
    folder: tempfile::TempDir,
    asked: mpsc::UnboundedReceiver<String>,
    go: Arc<Semaphore>,
}

impl App {
    async fn start() -> Self {
        Self::with(|config| config).await
    }

    async fn with(configured: impl FnOnce(CasesConfig) -> CasesConfig) -> Self {
        let (says, asked) = mpsc::unbounded_channel();
        let go = Arc::new(Semaphore::new(0));
        let model = Arc::new(Checker {
            asked: says,
            go: Arc::clone(&go),
        });
        let provider = ProviderConfig::custom("a-model").with_api_key(KEY);
        let ai = ActonAI::builder()
            .app_name("keeping-cases")
            .provider_client("mine", provider, model)
            .launch()
            .await
            .expect("the runtime launches");
        let folder = tempfile::tempdir().expect("a folder");
        let turns = RecordsConfig::new(folder.path().join("turns"));
        let records = TurnRecords::start(&ai, turns).await;
        let config = configured(CasesConfig::new(folder.path().join("cases.jsonl")));
        let cases = Cases::start(&ai, &records, config).await;
        Self {
            ai,
            records,
            cases,
            folder,
            asked,
            go,
        }
    }

    fn dataset(&self) -> PathBuf {
        self.folder.path().join("cases.jsonl")
    }

    async fn chat(&self) -> Conversation {
        let chat = self.ai.conversation().build().await;
        self.record(chat.id()).await;
        chat
    }

    /// A conversation that read a file with a key in it before.
    async fn chat_after_a_call(&self) -> Conversation {
        let call = ToolCall {
            id: "call_1".to_string(),
            name: "read_file".to_string(),
            arguments: json!({ "path": "notes.txt" }),
        };
        let earlier = [
            Message::user("Read my notes."),
            Message::assistant("").with_tool_calls(vec![call]),
            Message::tool("call_1", format!("buy milk, key {KEY}")),
            Message::assistant("Milk."),
        ];
        let chat = self.ai.conversation().restore(earlier).build().await;
        self.record(chat.id()).await;
        chat
    }

    async fn record(&self, conversation: &ConversationId) {
        let keep = KeepConversation::new(conversation.clone(), "work");
        self.records.ask(keep).await.expect("answered");
    }

    /// Has a turn and its record, under the conversation's own ID.
    async fn turn(&self, chat: &Conversation, text: &str) -> TurnId {
        self.turn_of(chat, chat.id(), text).await
    }

    async fn turn_of(&self, chat: &Conversation, of: &ConversationId, text: &str) -> TurnId {
        let turn = TurnId::new();
        let began = TurnBegan::new(of.clone(), turn.clone(), text);
        let ready = self.records.ask(began).await.expect("answered");
        let options = TurnOptions::new()
            .turn_id(turn.clone())
            .record(&ready.recorder.expect("a recorder"));
        let answer = chat.send_with(text, options).await.expect("it answers");
        let over = TurnOver::new(of.clone(), turn.clone(), TurnEnding::answered(&answer));
        self.records.ask(over).await.expect("answered");
        let when = WhenKept::new(of.clone(), turn.clone());
        let kept = self.records.ask(when).await.expect("answered");
        kept.result.expect("written");
        turn
    }

    /// Asks for a check without waiting for it.
    fn propose(
        &self,
        asked: ProposeCheck,
    ) -> tokio::task::JoinHandle<Result<Proposal, CasesError>> {
        let cases = self.cases.clone();
        tokio::spawn(async move { cases.ask(asked).await.expect("answered").result })
    }

    async fn keep(&self, check: CheckId) -> Result<Kept, CasesError> {
        let kept = self.cases.ask(KeepCheck::new(check)).await;
        kept.expect("answered").result
    }

    async fn keep_written(&self, asked: KeepWritten) -> Result<Kept, CasesError> {
        self.cases.ask(asked).await.expect("answered").result
    }

    async fn check_of(&self, conversation: &ConversationId, turn: &TurnId) -> Option<Expect> {
        let asked = ReadCheck::new(conversation.clone(), turn.clone());
        self.cases.ask(asked).await.expect("answered").expect
    }

    async fn stop(self) {
        self.ai.shutdown().await.expect("a clean shutdown");
    }
}

fn contains(text: &str) -> Expect {
    Expect::from_json(&json!({ "contains": text })).expect("a check")
}

/// The proposal a refusal for earlier tool calls carries.
fn carrying(result: Result<Kept, CasesError>) -> Proposal {
    match why(result) {
        CasesErrorKind::CarriesCalls(proposal) => *proposal,
        other => panic!("{other:?}"),
    }
}

fn names_in(dataset: &Path) -> Vec<String> {
    let text = std::fs::read_to_string(dataset).expect("the dataset is there");
    let dataset = Dataset::parse(&text).expect("and reads back");
    dataset.cases.into_iter().map(|case| case.id).collect()
}

fn why<T: std::fmt::Debug>(result: Result<T, CasesError>) -> CasesErrorKind {
    result.expect_err("it is refused").kind
}

/// Two conversations wait for the model at the same time, and a third one
/// keeps a case while they do.
#[tokio::test]
async fn conversations_do_not_wait_for_each_other() {
    let mut app = App::start().await;
    let (one, other, third) = (app.chat().await, app.chat().await, app.chat().await);
    let first = app.turn(&one, "Say 15.").await;
    let second = app.turn(&other, "Say 42.").await;
    app.turn(&third, "Say 77.").await;

    let one_waits = app.propose(ProposeCheck::for_last(one.id().clone()));
    let other_waits = app.propose(ProposeCheck::for_last(other.id().clone()));
    let mut asked = [app.asked.recv().await, app.asked.recv().await];
    asked.sort();
    assert_eq!(asked, [Some("15".to_string()), Some("42".to_string())]);

    let written = KeepWritten::for_last(third.id().clone(), json!({ "contains": "77" }));
    let kept = app.keep_written(written).await.expect("it is kept");
    assert_eq!(kept.case.id, kept.turn.to_string());

    app.go.add_permits(2);
    let one = one_waits.await.expect("it ends").expect("a proposal");
    let other = other_waits.await.expect("it ends").expect("a proposal");
    assert_eq!((one.turn, one.name.as_str()), (first, "has-15"));
    assert_eq!((other.turn, other.name.as_str()), (second, "has-42"));
    assert_eq!(one.expect, contains("15"));
    assert!(one.failures.is_empty(), "{:?}", one.failures);

    // Both at once, and still one line each.
    let (one, other) = tokio::join!(app.keep(one.check), app.keep(other.check));
    let cases = [
        one.expect("kept").case.cases,
        other.expect("kept").case.cases,
    ];
    assert_eq!(cases.iter().sum::<usize>(), 5, "{cases:?}");
    assert_eq!(names_in(&app.dataset()).len(), 3);
    app.stop().await;
}

/// The person looks at a check while the conversation goes on. It is kept
/// for the turn it was proposed for, once.
#[tokio::test]
async fn a_proposal_outlives_the_next_turn_and_is_kept_once() {
    let app = App::start().await;
    app.go.add_permits(1);
    let chat = app.chat().await;
    let turn = app.turn(&chat, "Say 15.").await;
    let asked = ProposeCheck::for_last(chat.id().clone());
    let proposal = app.propose(asked).await.expect("it ends").expect("one");
    let later = app.turn(&chat, "Say 42.").await;

    assert_eq!(
        app.check_of(chat.id(), &turn).await,
        Some(proposal.expect.clone())
    );
    assert_eq!(app.check_of(chat.id(), &later).await, None);

    // Kept from two places at once.
    let twice = tokio::join!(
        app.keep(proposal.check.clone()),
        app.keep(proposal.check.clone())
    );
    let (Ok(kept), Err(refused)) = twice else {
        panic!("{twice:?}");
    };
    assert_eq!(refused.kind, CasesErrorKind::NotOpen);
    assert_eq!((kept.turn, kept.check), (turn, proposal.check.clone()));
    assert_eq!(kept.made.case.input.as_deref(), Some("Say 15."));
    assert_eq!(why(app.keep(proposal.check).await), CasesErrorKind::NotOpen);
    assert_eq!(names_in(&app.dataset()), ["has-15"]);
    app.stop().await;
}

/// A case that cannot be written leaves the proposal open, so nothing the
/// model was paid for is lost.
#[tokio::test]
async fn a_proposal_stays_open_until_it_is_kept() {
    let app = App::start().await;
    app.go.add_permits(1);
    let chat = app.chat().await;
    app.turn(&chat, "Say 15.").await;
    let asked = ProposeCheck::for_last(chat.id().clone());
    let proposal = app.propose(asked).await.expect("it ends").expect("one");

    let broken = app.folder.path().join("broken.jsonl");
    std::fs::write(&broken, "no case\n").expect("written");
    let keep = KeepCheck::new(proposal.check.clone()).in_dataset(&broken);
    let CaseKept { result, .. } = app.cases.ask(keep).await.expect("answered");
    let CasesErrorKind::NotAdded { dataset, why } = why(result) else {
        panic!("another reason");
    };
    assert_eq!(dataset, broken);
    assert_eq!(why.line, Some(1));

    let other = app.folder.path().join("other.jsonl");
    let keep = KeepCheck::new(proposal.check).in_dataset(&other);
    let kept = app.cases.ask(keep).await.expect("answered").result;
    assert_eq!(kept.expect("it is kept").dataset, other);
    assert_eq!(names_in(&other), ["has-15"]);
    assert!(!app.dataset().exists());
    app.stop().await;
}

/// A check the person writes instead takes the name the model gave, and
/// the proposal is over.
#[tokio::test]
async fn a_written_check_takes_the_proposals_name() {
    let app = App::start().await;
    app.go.add_permits(1);
    let chat = app.chat().await;
    let turn = app.turn(&chat, "Say 15.").await;
    let asked = ProposeCheck::for_last(chat.id().clone());
    let proposal = app.propose(asked).await.expect("it ends").expect("one");

    // One that is no check leaves everything as it was.
    let written = |expect: Value| KeepWritten::for_last(chat.id().clone(), expect);
    let refused = why(app.keep_written(written(json!({ "contain": "x" }))).await);
    assert!(
        matches!(refused, CasesErrorKind::BadCheck(_)),
        "{refused:?}"
    );
    assert_eq!(
        app.check_of(chat.id(), &turn).await,
        Some(proposal.expect.clone())
    );

    let expect = json!({ "contains": "There are 15" });
    let kept = app.keep_written(written(expect)).await.expect("kept");
    assert_eq!((kept.case.id.as_str(), &kept.turn), ("has-15", &turn));
    assert_eq!(
        app.check_of(chat.id(), &turn).await,
        Some(contains("There are 15"))
    );
    assert_eq!(why(app.keep(proposal.check).await), CasesErrorKind::NotOpen);
    app.stop().await;
}

#[tokio::test]
async fn whoever_waits_is_told_when_it_is_skipped_or_replaced() {
    let mut app = App::start().await;
    let (chat, quiet) = (app.chat().await, app.chat().await);
    app.turn(&chat, "Say 15.").await;
    app.turn(&quiet, "Say 42.").await;
    let ask = || ProposeCheck::for_last(chat.id().clone());

    let left_alone = app.propose(ProposeCheck::for_last(quiet.id().clone()));
    app.asked.recv().await.expect("asked");
    let older = app.propose(ask());
    app.asked.recv().await.expect("asked");
    let newer = app.propose(ask());
    assert_eq!(why(older.await.expect("it ends")), CasesErrorKind::Replaced);
    app.asked.recv().await.expect("asked");
    app.cases.send(SkipCheck::new(chat.id().clone())).await;
    assert_eq!(why(newer.await.expect("it ends")), CasesErrorKind::Skipped);

    app.go.add_permits(1);
    let proposal = left_alone.await.expect("it ends").expect("a proposal");
    assert_eq!(proposal.name, "has-42");

    // And when the actor stops.
    let last = app.propose(ask());
    app.asked.recv().await.expect("asked");
    app.cases.stop().await.expect("it stops");
    assert_eq!(why(last.await.expect("it ends")), CasesErrorKind::Skipped);
    app.stop().await;
}

/// A skip is on its way while the proposal it was meant for comes, or a newer
/// one takes its place. The next request does not pay for it.
#[tokio::test]
async fn a_late_skip_leaves_the_next_request_alone() {
    let mut app = App::start().await;
    let (chat, quiet) = (app.chat().await, app.chat().await);
    app.turn(&chat, "Say 15.").await;
    app.turn(&quiet, "Say 42.").await;
    let ask = || ProposeCheck::for_last(chat.id().clone());
    let skip = |request: &CheckRequestId| SkipCheck::new(chat.id().clone()).only(request.clone());

    let (came, replaced, last) = (ask(), ask(), ask());
    app.go.add_permits(1);
    let answer = app.cases.ask(came.clone()).await.expect("answered");
    assert_eq!(answer.request, came.request);
    answer.result.expect("a proposal");
    app.asked.recv().await.expect("asked");

    let waits = |asked: &ProposeCheck| {
        let (cases, asked) = (app.cases.clone(), asked.clone());
        tokio::spawn(async move { cases.ask(asked).await.expect("answered") })
    };
    let elsewhere = ProposeCheck::for_last(quiet.id().clone());
    let stopped = waits(&elsewhere);
    app.asked.recv().await.expect("asked");
    let older = waits(&replaced);
    app.asked.recv().await.expect("asked");
    let newer = waits(&last);
    app.asked.recv().await.expect("asked");
    let older = older.await.expect("it ends");
    assert_eq!(older.request, replaced.request);
    assert_eq!(why(older.result), CasesErrorKind::Replaced);

    app.cases.send(skip(&came.request)).await;
    app.cases.send(skip(&replaced.request)).await;
    // One that names what its conversation waits for stops that. It was sent
    // after them, so they have had their effect.
    let own = SkipCheck::new(quiet.id().clone()).only(elsewhere.request.clone());
    app.cases.send(own).await;
    let stopped = stopped.await.expect("it ends");
    assert_eq!(stopped.request, elsewhere.request);
    assert_eq!(why(stopped.result), CasesErrorKind::Skipped);
    // Enough for the ones that were stopped too: the model may still be at
    // them for a moment.
    app.go.add_permits(3);
    let answer = newer.await.expect("it ends");
    assert_eq!(answer.request, last.request);
    answer
        .result
        .expect("a proposal, though two others were skipped");
    app.stop().await;
}

#[tokio::test]
async fn a_deleted_session_takes_its_proposals_with_it() {
    let mut app = App::start().await;
    let store = MemoryStore::spawn(&mut app.ai.runtime().clone()).await;
    let config = PersistenceConfig::in_memory();
    let ready = store.ask(InitMemoryStore { config }).await;
    ready.expect("answered").result.expect("the store opens");
    let mut sessions = Vec::new();
    for (name, text) in [
        ("open", "Say 15."),
        ("coming", "Say 42."),
        ("stays", "Say 77."),
    ] {
        let create = CreateSession::named(name, AgentId::new());
        let id = store.ask(create).await.expect("answered").result;
        let id = id.expect("created");
        app.record(&id).await;
        let chat = app.ai.conversation().build().await;
        let turn = app.turn_of(&chat, &id, text).await;
        sessions.push((id, turn));
    }
    let [(open, turn), (coming, _), (stays, _)] = &sessions[..] else {
        panic!("three sessions");
    };
    app.go.add_permits(2);
    let ask = |of: &ConversationId| ProposeCheck::for_last(of.clone());
    let gone = app.propose(ask(open)).await.expect("it ends").expect("one");
    let kept = app
        .propose(ask(stays))
        .await
        .expect("it ends")
        .expect("one");
    app.asked.recv().await.expect("asked");
    app.asked.recv().await.expect("asked");
    let waits = app.propose(ask(coming));
    app.asked.recv().await.expect("asked");

    for name in ["open", "coming"] {
        let name = name.to_string();
        let deleted = store.ask(DeleteSession { name }).await.expect("answered");
        deleted.result.expect("deleted");
    }
    // Its answer says that the actor has heard of both.
    assert_eq!(why(waits.await.expect("it ends")), CasesErrorKind::Skipped);
    assert_eq!(why(app.keep(gone.check).await), CasesErrorKind::NotOpen);
    assert_eq!(app.check_of(open, turn).await, None);
    assert_eq!(app.keep(kept.check).await.expect("kept").case.id, "has-77");
    app.stop().await;
}

#[tokio::test]
async fn what_makes_no_case_is_said_before_a_model_is_asked() {
    let mut app = App::with(CasesConfig::without_suggestions).await;
    let chat = app.chat().await;
    app.turn(&chat, "Say 15.").await;
    let ask = ProposeCheck::for_last(chat.id().clone());
    let refused = app.propose(ask).await.expect("it ends");
    assert_eq!(why(refused), CasesErrorKind::SuggestionsOff);
    app.stop().await;

    app = App::start().await;
    let chat = app.chat().await;
    let ask = || ProposeCheck::for_last(chat.id().clone());
    let written = || KeepWritten::for_last(chat.id().clone(), json!({ "contains": "x" }));
    let refused = app.propose(ask()).await.expect("it ends");
    assert_eq!(why(refused), CasesErrorKind::NotOnRecord);
    let refused = app.keep_written(written()).await;
    assert_eq!(why(refused), CasesErrorKind::NotOnRecord);
    assert_eq!(why(app.keep(CheckId::new()).await), CasesErrorKind::NotOpen);
    assert!(app.asked.try_recv().is_err(), "no model was asked");
    app.stop().await;
}

/// The key a turn was sent, was answered with and is to be held to gets
/// into no dataset, and nothing that is said about it repeats it.
#[tokio::test]
async fn no_key_gets_into_a_dataset() {
    let app = App::start().await;
    app.go.add_permits(1);
    let chat = app.chat().await;
    app.turn(&chat, &format!("Does 15 leak {KEY}?")).await;
    app.turn(&chat, &format!("And does 42 leak {KEY}?")).await;

    let ask = ProposeCheck::for_last(chat.id().clone());
    let refused = why(app.propose(ask).await.expect("it ends"));
    assert!(
        matches!(&refused, CasesErrorKind::NoCheck(error)
            if error.kind == SuggestionErrorKind::HoldsASecret),
        "{refused:?}"
    );

    for expect in [
        json!({ "contains": KEY }),
        // No check either, and the reason would say its name.
        json!({ KEY: "x" }),
    ] {
        let written = KeepWritten::for_last(chat.id().clone(), expect);
        assert!(!format!("{written:?}").contains(KEY));
        let refused = why(app.keep_written(written).await);
        assert!(
            matches!(&refused, CasesErrorKind::BadCheck(error)
                if error.kind == CaseErrorKind::SecretInTheCheck),
            "{refused:?}"
        );
        assert!(!format!("{refused:?} {refused}").contains(KEY));
    }
    assert!(!app.dataset().exists());

    let written = KeepWritten::for_last(chat.id().clone(), json!({ "contains": "42" }));
    let kept = app.keep_written(written).await.expect("kept");
    assert!(!format!("{kept:?}").contains(KEY));
    assert_eq!(kept.made.case.history.len(), 2);
    let text = std::fs::read_to_string(app.dataset()).expect("the dataset");
    assert!(!text.contains(KEY), "{text}");
    assert!(text.contains("[redacted]"), "{text}");
    app.stop().await;
}

/// What tools were given and returned before a turn gets into a dataset
/// only when somebody said so, and the person sees it first.
#[tokio::test]
async fn earlier_tool_calls_go_along_only_when_somebody_says_so() {
    let app = App::start().await;
    app.go.add_permits(1);
    let chat = app.chat_after_a_call().await;
    app.turn(&chat, "Say 15.").await;

    let ask = ProposeCheck::for_last(chat.id().clone());
    let proposal = app.propose(ask).await.expect("it ends").expect("one");
    let [carried] = &proposal.carries[..] else {
        panic!("{proposal:?}");
    };
    assert_eq!(carried.tool, "read_file");
    assert_eq!(carried.headline.text, "notes.txt");
    let given = json!({ "path": "notes.txt" }).to_string().len();
    let returned = "buy milk, key [redacted]".len();
    assert_eq!(carried.bytes, given + returned);
    assert_eq!(proposal.results_replaced, 0);

    let refused = carrying(app.keep(proposal.check.clone()).await);
    assert_eq!(refused, proposal);
    assert!(!app.dataset().exists());

    let keep = KeepCheck::new(proposal.check).earlier_calls(EarlierCalls::Keep);
    let kept = app.cases.ask(keep).await.expect("answered").result;
    assert_eq!(kept.expect("kept").made.case.history.len(), 4);
    let text = std::fs::read_to_string(app.dataset()).expect("the dataset");
    assert!(text.contains("buy milk, key [redacted]"), "{text}");
    app.stop().await;
}

/// A check of the person's own is answered the same way, stays open until
/// they choose, and needs no second request when they chose beforehand.
#[tokio::test]
async fn a_written_check_waits_for_what_becomes_of_earlier_tool_calls() {
    let app = App::start().await;
    let chat = app.chat_after_a_call().await;
    let turn = app.turn(&chat, "Say 15.").await;
    let written = || KeepWritten::for_last(chat.id().clone(), json!({ "contains": "15" }));

    let proposal = carrying(app.keep_written(written()).await);
    assert_eq!(proposal.expect, contains("15"));
    assert_eq!(proposal.carries.len(), 1);
    assert_eq!(proposal.usage, Usage::default());
    assert!(!app.dataset().exists());
    let check = app.check_of(chat.id(), &turn).await;
    assert_eq!(check, Some(contains("15")));

    let without =
        KeepCheck::new(proposal.check.clone()).earlier_calls(EarlierCalls::WithoutResults);
    let kept = app.cases.ask(without).await.expect("answered").result;
    assert_eq!(kept.expect("kept").made.case.history.len(), 4);
    let text = std::fs::read_to_string(app.dataset()).expect("the dataset");
    assert!(text.contains("notes.txt"), "{text}");
    assert!(!text.contains("buy milk"), "{text}");
    assert_eq!(why(app.keep(proposal.check).await), CasesErrorKind::NotOpen);

    let at_once = written().earlier_calls(EarlierCalls::Keep);
    app.keep_written(at_once).await.expect("kept");
    let names = names_in(&app.dataset());
    assert_eq!(names.len(), 2);
    assert_eq!(names[1], format!("{}-2", names[0]));
    app.stop().await;
}

/// A session that is deleted takes a written check that still waits along.
#[tokio::test]
async fn a_deleted_session_takes_a_written_check_that_waits_with_it() {
    let app = App::start().await;
    let store = MemoryStore::spawn(&mut app.ai.runtime().clone()).await;
    let config = PersistenceConfig::in_memory();
    let ready = store.ask(InitMemoryStore { config }).await;
    ready.expect("answered").result.expect("the store opens");
    let create = CreateSession::named("work", AgentId::new());
    let id = store.ask(create).await.expect("answered").result;
    let id = id.expect("created");
    app.record(&id).await;
    let chat = app.chat_after_a_call().await;
    app.turn_of(&chat, &id, "Say 15.").await;
    let written = KeepWritten::for_last(id, json!({ "contains": "15" }));
    let proposal = carrying(app.keep_written(written).await);

    let name = "work".to_string();
    let deleted = store.ask(DeleteSession { name }).await.expect("answered");
    deleted.result.expect("deleted");
    // The store tells of it before it answers, so everyone has it by then.
    let broker = app.ai.runtime().broker();
    broker.ask(FlushBroadcasts).await.expect("the broker runs");
    let keep = KeepCheck::new(proposal.check).earlier_calls(EarlierCalls::Keep);
    let kept = app.cases.ask(keep).await.expect("answered").result;
    assert_eq!(why(kept), CasesErrorKind::NotOpen);
    assert!(!app.dataset().exists());
    app.stop().await;
}
