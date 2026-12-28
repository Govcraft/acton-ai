//! The settings tool for front ends, through its public interface.
//!
//! A model's proposal changes nothing until the front end's own actor, the
//! asker, sends back what a person decided. Under test here: what each
//! answer does, and what happens when no answer can come: the turn was
//! cancelled, the asker has stopped, or the setting moved meanwhile.
//!
//! Nothing sleeps and nothing touches the network. The asker hands each
//! question to the test, which decides when it is answered.

mod mock_llm;

use acton_ai::approval::desk::DecidedBy;
use acton_ai::config::tool::{
    ConversationOn, PersonSpoke, Proposable, ProposalAnswer, ProposalAnswered, ProposalWithdrawn,
    ProposeSetting, SaidWithNo, SettingsTool, StartedSettingsTool,
};
use acton_ai::config::{Caller, ChangeSettings, KeepSetting, SettingChange, SettingsOutcome};
use acton_ai::prelude::*;
use acton_ai::record::{ToolDecision, ToolResult};
use acton_ai::tools::{PersonSaid, ToolExecutorTrait};
use axum::routing::{get, post};
use mock_llm::{MockServer, Round};
use serde_json::{json, Value};
use std::path::Path;
use tokio::sync::mpsc;

/// A front end's asker: hands what it receives to the test.
#[acton_actor]
struct Card {
    asked: Option<mpsc::UnboundedSender<ProposeSetting>>,
    withdrawn: Option<mpsc::UnboundedSender<ProposalWithdrawn>>,
    next: Option<mpsc::UnboundedSender<SaidWithNo>>,
}

/// Asks a [`Card`] to answer once it has handed on all it received before.
#[acton_message]
struct HandedOn;

#[acton_message]
struct AllHandedOn;

impl Request for HandedOn {
    type Response = AllHandedOn;
}

struct Desk {
    ai: ActonAI,
    tool: StartedSettingsTool,
    card: ActorHandle,
    asked: mpsc::UnboundedReceiver<ProposeSetting>,
    withdrawn: mpsc::UnboundedReceiver<ProposalWithdrawn>,
    next: mpsc::UnboundedReceiver<SaidWithNo>,
    file: tempfile::TempDir,
}

const CONFIG: &str = r#"
default_provider = "local"

[providers.local]
type = "openai-compatible"
base_url = "http://127.0.0.1:9/v1"
model = "small"
context_window_tokens = 8192
temperature = 0.7

[providers.other]
type = "openai-compatible"
base_url = "http://127.0.0.1:9/v1"
model = "large"
context_window_tokens = 8192

[providers.cloud]
type = "openai-compatible"
base_url = "https://models.example.com/v1"
model = "far"
api_key = "sk-not-to-be-told"
context_window_tokens = 8192
"#;

async fn desk() -> Desk {
    desk_that(|tool| tool).await
}

async fn desk_that(with: impl FnOnce(SettingsTool) -> SettingsTool) -> Desk {
    desk_on(CONFIG, with).await
}

async fn desk_on(config: &str, with: impl FnOnce(SettingsTool) -> SettingsTool) -> Desk {
    let file = tempfile::tempdir().expect("a folder");
    let path = file.path().join("config.toml");
    std::fs::write(&path, config).expect("written");
    let ai = ActonAI::builder()
        .app_name("settings-tool")
        .from_config_file(&path)
        .expect("the settings apply")
        .config_records_in(file.path().join("records"))
        .launch()
        .await
        .expect("launch");
    let (asked, hears_asked) = mpsc::unbounded_channel();
    let (withdrawn, hears_withdrawn) = mpsc::unbounded_channel();
    let (next, hears_next) = mpsc::unbounded_channel();
    let mut runtime = ai.runtime().clone();
    let mut card = runtime.new_actor::<Card>();
    card.model.asked = Some(asked);
    card.model.withdrawn = Some(withdrawn);
    card.model.next = Some(next);
    card.mutate_on_sync::<ProposeSetting>(|actor, ctx| {
        if let Some(asked) = &actor.model.asked {
            let _ = asked.send(ctx.message().clone());
        }
    });
    card.mutate_on_sync::<ProposalWithdrawn>(|actor, ctx| {
        if let Some(withdrawn) = &actor.model.withdrawn {
            let _ = withdrawn.send(ctx.message().clone());
        }
    });
    card.mutate_on_sync::<SaidWithNo>(|actor, ctx| {
        if let Some(next) = &actor.model.next {
            let _ = next.send(ctx.message().clone());
        }
    });
    card.mutate_on::<HandedOn>(|_, ctx| {
        let reply = ctx.reply_envelope();
        Reply::pending(async move { reply.send(AllHandedOn).await })
    });
    let card = card.start().await;
    let tool = with(SettingsTool::for_runtime(&ai).asker(card.clone()))
        .start()
        .await;
    Desk {
        ai,
        tool,
        card,
        asked: hears_asked,
        withdrawn: hears_withdrawn,
        next: hears_next,
        file,
    }
}

impl Desk {
    /// The model calls the tool. The task ends with the call's answer, and
    /// aborting it is what a cancelled turn does.
    fn propose(&self, setting: &str, value: &str) -> tokio::task::JoinHandle<Value> {
        let call = self.tool.executor().execute(json!({"propose": {
            "setting": setting, "value": value, "reason": "steadier\nwords"
        }}));
        tokio::spawn(async move { call.await.expect("the tool answers") })
    }

    async fn question(&mut self) -> ProposeSetting {
        self.asked.recv().await.expect("a question")
    }

    async fn answer(&self, question: &ProposeSetting, answer: ProposalAnswer) {
        self.tool
            .proposals()
            .send(ProposalAnswered::new(question.id.clone(), answer))
            .await;
    }

    async fn shown(&self, key: &str) -> String {
        let list = self.ai.list_settings().await.expect("listed");
        list.get(key).expect("in the list").shown.clone()
    }

    fn written(&self) -> String {
        std::fs::read_to_string(self.file.path().join("config.toml")).expect("read")
    }

    async fn close(self) {
        self.tool.stop().await;
        self.card.stop().await.expect("stopped");
        self.ai.shutdown().await.expect("shut down");
    }
}

const TEMPERATURE: &str = "providers.local.temperature";

fn said(answer: &Value) -> (bool, &str) {
    (
        answer["changed"].as_bool().expect("a yes or no"),
        answer["answer"].as_str().expect("text"),
    )
}

#[tokio::test]
async fn a_yes_changes_the_setting_and_only_a_yes_to_save_writes_it() {
    let mut desk = desk().await;

    let call = desk.propose("temperature", "0.2");
    let question = desk.question().await;
    assert_eq!(question.setting, Proposable::Temperature);
    assert_eq!(question.provider.as_deref(), Some("local"));
    assert_eq!(question.key, ["providers", "local", "temperature"]);
    assert_eq!(question.value_now, Some(0.7.into()));
    assert_eq!(question.value, 0.2.into());
    assert_eq!((&*question.shown_now, &*question.shown), ("0.7", "0.2"));
    assert_eq!(question.reason, "steadier words", "one line");
    assert!(question.can_save);
    // Nothing changes for having been asked.
    assert_eq!(desk.shown(TEMPERATURE).await, "0.7");

    desk.answer(&question, ProposalAnswer::Keep(KeepSetting::ThisRun))
        .await;
    let answer = call.await.unwrap();
    let (changed, text) = said(&answer);
    assert!(changed, "{text}");
    assert!(text.contains("is now 0.2 (it was 0.7), for now"), "{text}");
    assert_eq!(desk.shown(TEMPERATURE).await, "0.2");
    assert_eq!(desk.written(), CONFIG, "the file is as it was");

    let call = desk.propose("temperature", "0.3");
    let question = desk.question().await;
    desk.answer(&question, ProposalAnswer::Keep(KeepSetting::Saved))
        .await;
    let answer = call.await.unwrap();
    assert!(said(&answer).1.contains("saved as the default"), "{answer}");
    assert!(desk.written().contains("temperature = 0.3"));
    desk.close().await;
}

#[tokio::test]
async fn a_no_holds_until_the_person_speaks_and_two_noes_close_the_setting() {
    let mut desk = desk().await;
    for value in ["0.2", "0.3"] {
        let call = desk.propose("temperature", value);
        let question = desk.question().await;
        desk.answer(&question, ProposalAnswer::Declined).await;
        let answer = call.await.unwrap();
        assert!(!said(&answer).0);
        assert!(said(&answer).1.starts_with("The person said no to this"));
        assert!(said(&answer).1.ends_with("Say no more about it."));
        let again = desk.propose("temperature", value).await.unwrap();
        assert!(said(&again).1.contains("a moment ago") || said(&again).1.contains("two values"));
    }
    let third = desk.propose("temperature", "0.4").await.unwrap();
    assert!(said(&third).1.contains("no to two values"), "{third}");
    assert!(desk.asked.try_recv().is_err(), "nobody was asked again");
    assert_eq!(desk.shown(TEMPERATURE).await, "0.7");

    desk.tool.proposals().send(PersonSpoke).await;
    let call = desk.propose("temperature", "0.2");
    let question = desk.question().await;
    desk.answer(&question, ProposalAnswer::Withdrawn).await;
    assert!(said(&call.await.unwrap()).1.contains("withdrawn"));
    // A question taken away is not a no.
    let call = desk.propose("temperature", "0.2");
    let question = desk.question().await;
    desk.answer(&question, ProposalAnswer::Declined).await;
    call.await.unwrap();
    desk.close().await;
}

#[tokio::test]
async fn a_cancelled_call_withdraws_its_question_and_a_late_yes_changes_nothing() {
    let mut desk = desk().await;
    let call = desk.propose("temperature", "0.2");
    let question = desk.question().await;
    call.abort();
    let withdrawn = desk.withdrawn.recv().await.expect("withdrawn");
    assert_eq!(withdrawn.id, question.id);

    desk.answer(&question, ProposalAnswer::Keep(KeepSetting::Saved))
        .await;
    // The next question is asked after the late answer was handled.
    let call = desk.propose("temperature", "0.3");
    let next = desk.question().await;
    assert_eq!(next.shown_now, "0.7");
    assert_eq!(desk.written(), CONFIG);
    desk.answer(&next, ProposalAnswer::Declined).await;
    call.await.unwrap();
    desk.close().await;
}

#[tokio::test]
async fn an_asker_that_has_stopped_is_not_waited_for() {
    let desk = desk().await;
    desk.card.stop().await.expect("stopped");
    let answer = desk.propose("temperature", "0.2").await.unwrap();
    let (changed, text) = said(&answer);
    assert!(!changed);
    assert!(
        text.contains("Nobody could be asked, so nothing changed"),
        "{text}"
    );
    assert_eq!(desk.shown(TEMPERATURE).await, "0.7");
    desk.tool.stop().await;
    desk.ai.shutdown().await.expect("shut down");
}

#[tokio::test]
async fn a_yes_to_a_value_the_setting_has_left_is_out_of_date() {
    let mut desk = desk().await;
    let call = desk.propose("temperature", "0.2");
    let question = desk.question().await;
    let outcome = desk
        .ai
        .change_settings(ChangeSettings::for_this_run(
            [SettingChange::set(
                ["providers", "local", "temperature"],
                1.1,
            )],
            Caller::Person,
        ))
        .await
        .expect("answered");
    assert!(matches!(outcome, SettingsOutcome::Changed { .. }));

    desk.answer(&question, ProposalAnswer::Keep(KeepSetting::Saved))
        .await;
    let answer = call.await.unwrap();
    let (changed, text) = said(&answer);
    assert!(!changed);
    assert!(text.contains("out of date"), "{text}");
    assert_eq!(desk.shown(TEMPERATURE).await, "1.1");
    assert_eq!(desk.written(), CONFIG);
    desk.close().await;
}

#[tokio::test]
async fn what_is_the_persons_own_is_never_asked_about() {
    let mut desk = desk_that(|tool| {
        tool.may_propose([
            Proposable::Effort,
            Proposable::Temperature,
            Proposable::Provider,
        ])
        .for_the_person(|unasked| format!("Tell them to open Settings for {}.", unasked.setting))
    })
    .await;
    for (setting, value) in [("approval", "auto"), ("provider", "cloud")] {
        let answer = desk.propose(setting, value).await.unwrap();
        let (changed, text) = said(&answer);
        assert!(!changed);
        assert!(
            text.contains(&format!("open Settings for {setting}")),
            "{text}"
        );
    }
    for (setting, value, why) in [
        ("temperature", "9", "takes a number from 0 to 2"),
        ("temperature", "0.70", "already 0.7"),
        ("volume", "11", "No setting is called"),
    ] {
        let answer = desk.propose(setting, value).await.unwrap();
        assert!(said(&answer).1.contains(why), "{answer}");
    }
    assert!(desk.asked.try_recv().is_err(), "nobody was asked");
    desk.close().await;
}

#[tokio::test]
async fn the_front_end_moves_its_own_conversation() {
    let mut desk = desk_that(|tool| tool.may_propose([Proposable::Provider])).await;
    let call = desk.propose("provider", "other");
    let question = desk.question().await;
    assert_eq!((&*question.shown_now, &*question.shown), ("local", "other"));
    assert!(!question.can_save);
    desk.answer(&question, ProposalAnswer::Done { saved: false })
        .await;
    assert!(said(&call.await.unwrap()).0);
    // The conversation is there now.
    let again = desk.propose("provider", "other").await.unwrap();
    assert!(said(&again).1.contains("already other"), "{again}");
    // A front end that moved it by itself says so.
    desk.tool
        .proposals()
        .send(ConversationOn::provider("local"))
        .await;
    let call = desk.propose("provider", "other");
    let question = desk.question().await;
    assert_eq!(question.shown_now, "local");
    desk.answer(&question, ProposalAnswer::Declined).await;
    call.await.unwrap();
    desk.close().await;
}

#[tokio::test]
async fn a_read_names_the_file_and_tells_no_key() {
    let desk = desk_that(|tool| {
        tool.also_tell("chat", "Tuesday")
            .of_app("notes")
            .how_to_change("The person changes one under Settings.")
    })
    .await;
    let description = desk.tool.definition().description;
    assert!(
        description.contains("notes, the application you run in"),
        "{description}"
    );
    let told = desk.tool.executor().execute(json!({})).await.expect("read");
    let path = desk.file.path().join("config.toml");
    let named = told["config_file"]["path"].as_str().expect("a path");
    assert_eq!(Path::new(named), path);
    let text = told.to_string();
    assert!(!text.contains("sk-not-to-be-told"), "{text}");
    assert!(text.contains("under Settings."), "{text}");
    let rows = told["settings"].as_array().expect("rows");
    let row = |name: &str| rows.iter().find(|row| row["name"] == name);
    assert_eq!(row("temperature").expect("listed")["value"], "0.7");
    assert_eq!(row("chat").expect("listed")["value"], "Tuesday");
    desk.close().await;
}

#[tokio::test]
async fn the_description_names_what_may_be_proposed_and_reads_only_without_an_asker() {
    let desk = desk().await;
    let definition = desk.tool.definition();
    for named in ["reasoning effort", "temperature"] {
        assert!(definition.description.contains(named), "{named}");
    }
    // The model is told what each takes, and only of those it may propose.
    let fields = &definition.input_schema["properties"]["propose"]["properties"];
    let said = |field: &str| fields[field]["description"].as_str().expect("said");
    for level in ReasoningEffort::ALL {
        assert!(said("value").contains(level.as_str()), "{level:?}");
    }
    assert!(said("value").contains("0 to 2"), "{}", said("value"));
    assert!(said("setting").contains("`temperature`"));
    assert!(!said("value").contains("provider"), "{}", said("value"));
    assert!(!said("setting").contains("provider"));
    let read_only = SettingsTool::for_runtime(&desk.ai).start().await;
    let definition = read_only.definition();
    assert!(!definition.description.contains("propose"));
    assert!(definition.input_schema["properties"]
        .as_object()
        .is_some_and(serde_json::Map::is_empty));
    read_only.stop().await;
    desk.close().await;
}

/// The whole way: a model on a server proposes, the person cancels the
/// turn while the question is open, and in the next turn says yes.
#[tokio::test]
async fn a_conversations_model_proposes_and_a_cancelled_turn_takes_its_question_down() {
    let proposal = |id: &str| {
        Round::tool_call(
            id,
            "acton_settings",
            json!({"propose": {"setting": "temperature", "value": 0.2, "reason": "asked to"}}),
        )
    };
    let server = MockServer::start(vec![
        proposal("call_1"),
        proposal("call_2"),
        Round::text("It is 0.2 now."),
    ])
    .await;
    let config = CONFIG.replacen("http://127.0.0.1:9/v1", server.base_url(), 1);
    let mut desk = desk_on(&config, |tool| tool).await;
    let conversation = desk
        .tool
        .install(desk.ai.conversation())
        .expect("installed")
        .build()
        .await;

    let turn = conversation
        .start(
            "Lower your temperature.",
            TurnOptions::new().report_to(&desk.card),
        )
        .await
        .expect("started");
    let question = desk.question().await;
    desk.ai.cancel_turn(&turn).await;
    let withdrawn = desk.withdrawn.recv().await.expect("withdrawn");
    assert_eq!(withdrawn.id, question.id);

    let asking = conversation.clone();
    let turn = tokio::spawn(async move { asking.send("Do it after all.").await });
    let question = desk.question().await;
    desk.answer(&question, ProposalAnswer::Keep(KeepSetting::ThisRun))
        .await;
    let answer = turn.await.unwrap().expect("answered");
    assert_eq!(answer.text, "It is 0.2 now.");
    assert_eq!(desk.shown(TEMPERATURE).await, "0.2");
    drop(conversation);
    desk.close().await;
}

/// A front end that adds the words to the turn itself gets them back before
/// the call has its answer, without the keys in them.
#[tokio::test]
async fn words_for_the_next_message_come_back_cleaned() {
    let mut desk = desk().await;
    let call = desk.propose("temperature", "0.2");
    let question = desk.question().await;
    let no = ProposalAnswered::new(question.id.clone(), ProposalAnswer::Declined)
        .saying_next("not with sk-not-to-be-told");
    desk.tool.proposals().send(no).await;

    let result = call.await.unwrap();
    // Asked after the result, so what is there by its turn was sent before.
    desk.card.ask(HandedOn).await.expect("it answers");
    let next = desk.next.try_recv().expect("it came before the result");
    assert_eq!(next.id, question.id);
    assert_eq!(next.words, "not with [redacted]");
    let told = said(&result).1;
    assert!(!told.contains("not with"), "{result}");
    // It is to answer them, so it isn't told to say no more.
    assert!(told.ends_with("say why you proposed the change."), "{told}");
    // It is the person's no all the same, and is read as words.
    let tool = desk.tool.executor();
    let words = Some(next.words.clone());
    assert_eq!(tool.person_said(&result), Some(PersonSaid::No { words }));
    assert_eq!(tool.in_words(&result).as_deref(), Some(told));
    assert_eq!(result["words"], next.words);
    desk.close().await;
}

/// A record of the turn says what the person answered, and not that the
/// tool was allowed to ask. A call that asked nobody stays as it was.
#[tokio::test]
async fn the_record_of_a_turn_holds_the_persons_answer() {
    let proposal = |id: &str, value: f64| {
        Round::tool_call(
            id,
            "acton_settings",
            json!({"propose": {"setting": "temperature", "value": value, "reason": "asked to"}}),
        )
    };
    let server = MockServer::start(vec![
        // Nobody knows whether this makes the model quicker, so the tool stops
        // it.
        Round::tool_call(
            "stopped",
            "acton_settings",
            json!({"propose": {"setting": "effort", "value": "low", "reason": "quicker"}}),
        ),
        proposal("no", 0.2),
        proposal("asked_nobody", 0.2),
        proposal("no_again", 0.3),
        proposal("no_twice", 0.5),
        proposal("closed", 0.6),
        Round::tool_call("read", "acton_settings", json!({})),
        Round::text("As you like."),
        proposal("yes", 0.4),
        Round::text("It is 0.4 now."),
    ])
    .await;
    let config = CONFIG.replacen("http://127.0.0.1:9/v1", server.base_url(), 1);
    let mut desk = desk_on(&config, |tool| tool).await;
    let conversation = desk
        .tool
        .install(desk.ai.conversation())
        .expect("installed")
        .build()
        .await;
    let recorder = desk.ai.record_run().await;

    let (asking, options) = (conversation.clone(), TurnOptions::new().record(&recorder));
    let turn = tokio::spawn(async move { asking.send_with("Vary less.", options).await });
    let question = desk.question().await;
    let no = ProposalAnswered::new(question.id, ProposalAnswer::Declined).saying("I like it so");
    desk.tool.proposals().send(no).await;
    // Two noes without a word close the setting. The first had words.
    for _ in 0..2 {
        let question = desk.question().await;
        desk.answer(&question, ProposalAnswer::Declined).await;
    }
    turn.await.unwrap().expect("answered");

    let (asking, options) = (conversation.clone(), TurnOptions::new().record(&recorder));
    desk.tool.proposals().send(PersonSpoke).await;
    let turn = tokio::spawn(async move { asking.send_with("All right.", options).await });
    let question = desk.question().await;
    desk.answer(&question, ProposalAnswer::Keep(KeepSetting::ThisRun))
        .await;
    turn.await.unwrap().expect("answered");

    // The no reaches the model as plain words, theirs last.
    let requests = server.requests();
    let messages = requests[2]["messages"].as_array().expect("messages");
    let told = messages.last().expect("the result")["content"].as_str();
    let told = told.expect("text");
    assert!(told.starts_with("The person said no to this"), "{told}");
    assert!(
        told.ends_with("because they said no. They wrote: I like it so"),
        "{told}"
    );

    let record = recorder.snapshot().await.expect("a record");
    // The record has the tool's own result, and what the model read.
    let declined = &record.tool_calls[1];
    let ToolResult::Ok(result) = &declined.result else {
        panic!("{:?}", declined.result);
    };
    assert_eq!(said(result), (false, told));
    assert_eq!(declined.in_words.as_deref(), Some(told));
    assert_eq!(record.tool_calls[6].in_words, None);
    let calls = record.tool_calls.iter();
    let held: Vec<_> = calls
        .map(|call| {
            let words = call.words.as_deref();
            (call.decision, call.answered, words)
        })
        .collect();
    let (ran, not) = (ToolDecision::Approved, ToolDecision::Refused);
    let (yes, no) = (Some(DecidedBy::Person), Some(DecidedBy::Declined));
    assert_eq!(
        held,
        [
            (not, Some(DecidedBy::Tool), None),
            (not, no, Some("I like it so")),
            // The same value again, which is not put to them: their no stands.
            (not, no, None),
            (not, no, None),
            (not, no, None),
            // Nor is another value after two they said no to.
            (not, no, None),
            // Only looked.
            (ran, None, None),
            (ran, yes, None),
        ]
    );
    drop(conversation);
    desk.close().await;
}

/// A server that runs one model without letting it think unasked, and says
/// so the way LM Studio does.
async fn a_server_that_keeps_its_model_from_thinking() -> String {
    let models = json!({"object": "list", "data": [{"id": "small", "object": "model"}]});
    let described = json!({"models": [{
        "key": "small",
        "loaded_instances": [{"id": "small", "config": {"context_length": 8192}}],
        "capabilities": {"reasoning": {"allowed_options": ["off", "on"], "default": "off"}},
    }]});
    let app = axum::Router::new()
        .route("/v1/models", get(|| async { axum::Json(models) }))
        .route("/api/v1/models", get(|| async { axum::Json(described) }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let address = listener.local_addr().expect("an address");
    // Ends with the test's runtime.
    tokio::spawn(async move { axum::serve(listener, app).await });
    format!("http://{address}/v1")
}

/// "Keep it quick" makes a model propose a low effort. Where it does not
/// think as it is, that would slow it down, so nobody is asked.
#[tokio::test]
async fn a_model_that_does_not_think_is_not_made_to_for_speed() {
    let server = a_server_that_keeps_its_model_from_thinking().await;
    let config = CONFIG
        .replacen("http://127.0.0.1:9/v1", &server, 1)
        .replacen("context_window_tokens = 8192\n", "", 1);
    let every = [
        Proposable::Effort,
        Proposable::Temperature,
        Proposable::Provider,
    ];
    let mut desk = desk_on(&config, |tool| tool.may_propose(every)).await;

    let read = desk.tool.executor().execute(json!({})).await.expect("read");
    let rows = read["settings"].as_array().expect("rows");
    let effort = rows.iter().find(|row| row["name"] == "reasoning effort");
    let unset = &effort.expect("listed")["when_not_set"];
    assert_eq!(unset, "the model does not think");

    for level in ["none", "minimal", "low"] {
        let answer = desk.propose("effort", level).await.unwrap();
        let (changed, told) = said(&answer);
        assert!(!changed && told.contains("does not think"), "{told}");
        assert!(told.contains("No setting makes"), "{told}");
        // What is left to propose, without a word on how fast it is. The
        // provider that sends the chat elsewhere is not named.
        assert!(
            told.contains("`other`") && told.contains("not known"),
            "{told}"
        );
        assert!(!told.contains("cloud"), "{told}");
    }
    assert!(desk.asked.try_recv().is_err(), "nobody is asked");

    let call = desk.propose("effort", "high");
    let question = desk.question().await;
    desk.answer(&question, ProposalAnswer::Keep(KeepSetting::ThisRun))
        .await;
    assert!(said(&call.await.unwrap()).0);
    // Now that it thinks, there is something to turn off.
    let call = desk.propose("effort", "none");
    let question = desk.question().await;
    desk.answer(&question, ProposalAnswer::Declined).await;
    call.await.unwrap();
    desk.close().await;
}

/// llama.cpp with a model that thinks or does not, started so that it does
/// not. It says so only in the prompts it renders.
async fn a_llama_cpp_started_without_reasoning() -> String {
    let props = json!({
        "default_generation_settings": {"n_ctx": 8192},
        "chat_template": "{{ messages }}",
    });
    let render = |axum::Json(body): axum::Json<Value>| async move {
        assert_eq!(body["messages"][0]["content"], "Hello.");
        let thinks = body["reasoning_effort"]
            .as_str()
            .is_some_and(|effort| effort != "none");
        axum::Json(json!({"prompt": if thinks { "<think>" } else { "" }}))
    };
    let app = axum::Router::new()
        .route("/props", get(|| async { axum::Json(props) }))
        .route("/apply-template", post(render));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let address = listener.local_addr().expect("an address");
    // Ends with the test's runtime.
    tokio::spawn(async move { axum::serve(listener, app).await });
    format!("http://{address}/v1")
}

/// The size of the window is configured, so the launch asks this server
/// nothing. The tool does, beside the chat.
#[tokio::test]
async fn a_llama_cpp_is_asked_beside_the_chat_what_its_model_does() {
    let server = a_llama_cpp_started_without_reasoning().await;
    let config = CONFIG.replacen("http://127.0.0.1:9/v1", &server, 1);
    let mut desk = desk_on(&config, |tool| tool).await;

    // Until the answer is in, the list says nothing of it.
    let learned = async {
        loop {
            let read = desk.tool.executor().execute(json!({})).await.expect("read");
            let rows = read["settings"].as_array().expect("rows").clone();
            let known = rows.iter().find_map(|row| row.get("when_not_set").cloned());
            if let Some(known) = known {
                break known;
            }
        }
    };
    let learned = tokio::time::timeout(std::time::Duration::from_secs(20), learned).await;
    assert_eq!(learned.expect("asked"), "the model does not think");

    let answer = desk.propose("effort", "minimal").await.unwrap();
    let (changed, told) = said(&answer);
    assert!(!changed && told.contains("propose `high`"), "{told}");
    assert!(desk.asked.try_recv().is_err(), "nobody is asked");

    let call = desk.propose("effort", "high");
    let question = desk.question().await;
    desk.answer(&question, ProposalAnswer::Keep(KeepSetting::ThisRun))
        .await;
    assert!(said(&call.await.unwrap()).0);
    // Thinking is on now, and there is only on and off.
    let answer = desk.propose("effort", "low").await.unwrap();
    assert!(said(&answer).1.contains("propose `none`"), "{answer}");
    desk.close().await;
}

/// The default instructions tell of the tool where a model can propose
/// with it, and only there.
#[tokio::test]
async fn the_default_instructions_name_the_tool_when_it_can_propose() {
    for with_tool in [true, false] {
        let server = MockServer::start(vec![Round::text("Hello.")]).await;
        let config = CONFIG.replacen("http://127.0.0.1:9/v1", server.base_url(), 1);
        let desk = desk_on(&config, |tool| tool).await;
        let chat = desk
            .ai
            .conversation()
            .system(acton_ai::conversation::DEFAULT_SYSTEM_PROMPT);
        let chat = if with_tool {
            desk.tool.install(chat).expect("installed")
        } else {
            chat
        };
        let chat = chat.build().await;
        chat.send("Hello.").await.expect("answered");
        let sent = &server.requests()[0]["messages"][0]["content"];
        let told = sent.as_str().expect("text").contains("acton_settings");
        assert_eq!(told, with_tool, "{sent}");
        drop(chat);
        desk.close().await;
    }
}

/// Hears that a provider sends another temperature now.
#[acton_actor]
struct Followed {
    heard: Option<mpsc::UnboundedSender<LimitsChanged>>,
}

async fn follow(ai: &ActonAI) -> (ActorHandle, mpsc::UnboundedReceiver<LimitsChanged>) {
    let (heard, hears) = mpsc::unbounded_channel();
    let mut runtime = ai.runtime().clone();
    let mut actor = runtime.new_actor::<Followed>();
    actor.model.heard = Some(heard);
    actor.mutate_on_sync::<LimitsChanged>(|actor, ctx| {
        if let Some(heard) = &actor.model.heard {
            let _ = heard.send(ctx.message().clone());
        }
    });
    actor.handle().subscribe::<LimitsChanged>().await;
    (actor.start().await, hears)
}

/// What the person agreed to is what the server is sent. A turn in flight
/// sends it from its next round, and a conversation's own value comes
/// first.
#[tokio::test]
async fn the_agreed_temperature_is_the_one_on_the_wire() {
    let server = MockServer::start(vec![
        Round::tool_call(
            "call_1",
            "acton_settings",
            json!({"propose": {"setting": "effort", "value": "high", "reason": "harder"}}),
        ),
        Round::text("one"),
        Round::text("two"),
        Round::text("three"),
        Round::text("four"),
    ])
    .await;
    let config = CONFIG.replacen("http://127.0.0.1:9/v1", server.base_url(), 1);
    let mut desk = desk_on(&config, |tool| tool).await;
    assert!(desk.ai.sampling_follows_configuration());
    let (followed, mut moved) = follow(&desk.ai).await;
    let conversation = desk
        .tool
        .install(desk.ai.conversation())
        .expect("installed")
        .build()
        .await;

    // The turn's first round went out at 0.7 and waits for the person.
    let asking = conversation.clone();
    let turn = tokio::spawn(async move { asking.send("Think harder.").await });
    let effort = desk.question().await;
    let call = desk.propose("temperature", "0.2");
    let waiting = call.await.unwrap();
    assert!(
        said(&waiting).1.contains("Another proposal"),
        "one at a time"
    );
    set(&desk.ai, SettingChange::set(TEMPERATURE.split('.'), 0.2)).await;
    assert_eq!(moved.recv().await.expect("moved").sampling, ["local"]);
    desk.answer(&effort, ProposalAnswer::Keep(KeepSetting::ThisRun))
        .await;
    assert_eq!(turn.await.unwrap().expect("answered").text, "one");
    assert_eq!(moved.recv().await.expect("moved").sampling, ["local"]);
    conversation.send("Again.").await.expect("answered");

    // The conversation's own comes first, and taken out of the
    // configuration the provider names none.
    conversation
        .set_sampling(SamplingParams::new().with_temperature(1.5))
        .await;
    conversation.send("Again.").await.expect("answered");
    conversation.set_sampling(SamplingParams::new()).await;
    set(&desk.ai, SettingChange::unset(TEMPERATURE.split('.'))).await;
    assert_eq!(moved.recv().await.expect("moved").sampling, ["local"]);
    conversation.send("Again.").await.expect("answered");

    let sent: Vec<Value> = server
        .requests()
        .iter()
        .map(|request| request["temperature"].clone())
        .collect();
    assert_eq!(
        sent,
        [json!(0.7), json!(0.2), json!(0.2), json!(1.5), Value::Null]
    );
    assert_eq!(server.requests()[2]["reasoning_effort"], "high");
    drop(conversation);
    followed.stop().await.expect("stopped");
    desk.close().await;
}

async fn set(ai: &ActonAI, change: SettingChange) {
    let outcome = ai
        .change_settings(ChangeSettings::for_this_run([change], Caller::Person))
        .await
        .expect("answered");
    assert!(
        matches!(outcome, SettingsOutcome::Changed { .. }),
        "{outcome:?}"
    );
}

#[tokio::test]
async fn stopping_the_tool_withdraws_the_open_question() {
    let mut desk = desk().await;
    let call = desk.propose("temperature", "0.2");
    let question = desk.question().await;
    desk.tool.stop().await;
    assert!(said(&call.await.unwrap()).1.contains("withdrawn"));
    let withdrawn = desk.withdrawn.recv().await.expect("withdrawn");
    assert_eq!(withdrawn.id, question.id);
    desk.card.stop().await.expect("stopped");
    desk.ai.shutdown().await.expect("shut down");
}

#[tokio::test]
async fn shutting_the_runtime_down_does_not_wait_for_the_person() {
    let mut desk = desk().await;
    let call = desk.propose("temperature", "0.2");
    let question = desk.question().await;
    desk.ai.shutdown().await.expect("shut down");
    assert!(said(&call.await.unwrap()).1.contains("withdrawn"));
    // The asker is told unless the runtime stopped it first. Either way
    // its channel ends here: nothing else can come.
    if let Some(withdrawn) = desk.withdrawn.recv().await {
        assert_eq!(withdrawn.id, question.id);
    }
}

/// A front end that sends an effort of the conversation's own with each
/// message says so, and is then asked about that one.
#[tokio::test]
async fn a_value_the_conversation_holds_itself_is_the_one_in_force() {
    let mut desk = desk().await;
    let on = |effort| ConversationOn::provider("local").effort(effort);
    desk.tool.proposals().send(on(Some("high"))).await;

    let told = desk.tool.executor().execute(json!({})).await.expect("read");
    let rows = told["settings"].as_array().expect("rows");
    let row = rows
        .iter()
        .find(|row| row["name"] == "reasoning effort")
        .expect("listed");
    assert_eq!(row["value"], "high");
    assert_eq!(row["from"], "this conversation");
    let same = desk.propose("effort", "high").await.unwrap();
    assert!(said(&same).1.contains("already high"), "{same}");

    // Kept as a setting it would change nothing here, and that is said.
    let call = desk.propose("effort", "low");
    let question = desk.question().await;
    assert_eq!((&*question.shown_now, &*question.shown), ("high", "low"));
    assert_eq!(question.value_now, Some("high".into()));
    assert!(question.conversations_own && !question.can_save);
    desk.answer(&question, ProposalAnswer::Keep(KeepSetting::ThisRun))
        .await;
    let answer = call.await.unwrap();
    assert!(!said(&answer).0);
    assert!(said(&answer).1.contains("comes first"), "{answer}");

    // The front end changes its own pick.
    let call = desk.propose("effort", "low");
    let question = desk.question().await;
    desk.answer(&question, ProposalAnswer::Done { saved: false })
        .await;
    assert!(said(&call.await.unwrap()).0);
    let same = desk.propose("effort", "low").await.unwrap();
    assert!(said(&same).1.contains("already low"), "{same}");

    // A pick made while the person was asked counts too.
    desk.tool.proposals().send(on(None)).await;
    let call = desk.propose("effort", "medium");
    let question = desk.question().await;
    assert!(!question.conversations_own);
    desk.tool.proposals().send(on(Some("minimal"))).await;
    desk.answer(&question, ProposalAnswer::Keep(KeepSetting::Saved))
        .await;
    assert!(!said(&call.await.unwrap()).0);
    assert_eq!(desk.written(), CONFIG);
    desk.close().await;
}
