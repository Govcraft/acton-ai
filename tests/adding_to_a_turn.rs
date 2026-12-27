//! What a person says while the model works goes into the turn at its next
//! pause, once, and stays in the conversation whatever becomes of the turn.

mod mock_llm;

use acton_ai::prelude::*;
use acton_ai::types::MessageId;
use mock_llm::{runtime_pointed_at, MockServer, Round};
use serde_json::{json, Value};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio::time::timeout;

/// The longest any wait here may take. Nothing waits this long unless it is
/// stuck.
const PATIENCE: Duration = Duration::from_secs(30);

/// Someone who has messages waiting and says what they hear.
#[acton_actor(no_default)]
struct Person {
    waiting: Vec<Addition>,
    /// Whether they answer when asked.
    answers: bool,
    heard: mpsc::UnboundedSender<Heard>,
}

impl Default for Person {
    fn default() -> Self {
        Self {
            waiting: Vec::new(),
            answers: true,
            heard: mpsc::unbounded_channel().0,
        }
    }
}

#[derive(Debug)]
enum Heard {
    Asked(u64),
    Added(Vec<MessageId>),
    Ended(Box<TurnEnded>),
}

type Hears = mpsc::UnboundedReceiver<Heard>;

async fn person(ai: &ActonAI, waiting: &[Addition], answers: bool) -> (ActorHandle, Hears) {
    let (heard, hears) = mpsc::unbounded_channel();
    let mut runtime = ai.runtime().clone();
    let mut person = runtime.new_actor::<Person>();
    person.model = Person {
        waiting: waiting.to_vec(),
        answers,
        heard,
    };
    person
        .mutate_on::<AnythingToAdd>(|actor, ctx| {
            let question = ctx.message();
            let _ = actor.model.heard.send(Heard::Asked(question.ask));
            if !actor.model.answers {
                return Reply::ready();
            }
            let answer = question.answer(actor.model.waiting.clone());
            let reply = ctx.reply_envelope();
            Reply::pending(async move { reply.send(answer).await })
        })
        .mutate_on_sync::<Added>(|actor, ctx| {
            let ids: Vec<_> = ctx
                .message()
                .messages
                .iter()
                .map(|m| m.id.clone())
                .collect();
            actor.model.waiting.retain(|m| !ids.contains(&m.id));
            let _ = actor.model.heard.send(Heard::Added(ids));
        })
        .mutate_on_sync::<TurnEnded>(|actor, ctx| {
            let _ = actor
                .model
                .heard
                .send(Heard::Ended(Box::new(ctx.message().clone())));
        });
    (person.start().await, hears)
}

async fn next(hears: &mut Hears) -> Heard {
    timeout(PATIENCE, hears.recv())
        .await
        .expect("something is said in time")
        .expect("the person is there")
}

fn saying(text: &str) -> Addition {
    Addition::new(MessageId::new(), text)
}

fn look() -> ToolDefinition {
    ToolDefinition {
        name: "look".to_string(),
        description: "For this test".to_string(),
        input_schema: json!({"type": "object", "properties": {}}),
        idempotent: false,
        parallel: false,
    }
}

async fn chat(ai: &ActonAI, keep_tool_rounds: bool) -> Conversation {
    ai.conversation()
        .keep_tool_rounds(keep_tool_rounds)
        .with_tool(look(), |_args| async { Ok(json!("seen")) })
        .expect("the name is free")
        .build()
        .await
}

/// Each message of `request` as `role: text`.
fn sent(request: &Value) -> Vec<String> {
    let messages = request["messages"].as_array().expect("messages");
    messages
        .iter()
        .map(|message| {
            let text = |key: &str| message[key].as_str().unwrap_or_default().to_string();
            format!("{}: {}", text("role"), text("content"))
        })
        .collect()
}

/// Each message of the history as `role: text`.
fn held(conversation: &Conversation) -> Vec<String> {
    let history = conversation.history();
    let line = |message: &Message| format!("{}: {}", message.role, message.text());
    history.iter().map(line).collect()
}

#[tokio::test]
async fn a_message_goes_in_after_the_results_and_is_in_the_history_and_the_record() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "look", json!({})).with_reasoning("I should look", 3),
        Round::text("done"),
    ])
    .await;
    let ai = runtime_pointed_at(&server, "adding-goes-in").await;
    let messages = [saying("use tabs"), saying("and say why")];
    let ids: Vec<MessageId> = messages.iter().map(|m| m.id.clone()).collect();
    let (person, mut hears) = person(&ai, &messages, true).await;
    let conversation = chat(&ai, true).await;
    let recorder = ai.record_run().await;

    let options = TurnOptions::new()
        .report_to(&person)
        .add_from(person.clone())
        .record(&recorder);
    conversation
        .start("look", options)
        .await
        .expect("it starts");

    assert!(matches!(next(&mut hears).await, Heard::Asked(1)));
    assert!(matches!(next(&mut hears).await, Heard::Added(added) if added == ids));
    let Heard::Ended(ended) = next(&mut hears).await else {
        panic!("the turn asks once: no round follows the answer");
    };
    assert_eq!(ended.added, ids);
    assert_eq!(ended.result.expect("an answer").text, "done");

    let requests = server.requests();
    assert_eq!(
        sent(&requests[1])[1..],
        [
            "assistant: ",
            "tool: \"seen\"",
            // Neighbours of one role are sent as one message.
            "user: use tabs\n\nand say why"
        ]
    );
    assert_eq!(
        held(&conversation),
        [
            "user: look",
            "assistant: ",
            "tool: \"seen\"",
            "user: use tabs",
            "user: and say why",
            "assistant: done"
        ]
    );
    let record = recorder.finish().await.expect("a record");
    assert!(record.rounds[0].said_meanwhile.is_empty());
    assert_eq!(record.rounds[1].said_meanwhile, ["use tabs", "and say why"]);
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_turn_goes_on_without_an_answer_and_a_stop_does_not_wait_for_one() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "look", json!({})),
        Round::text("done"),
        Round::tool_call("call_2", "look", json!({})),
    ])
    .await;
    let ai = runtime_pointed_at(&server, "adding-no-answer").await;
    let (person, mut hears) = person(&ai, &[saying("never handed over")], false).await;
    let conversation = chat(&ai, true).await;
    let options = || {
        TurnOptions::new()
            .report_to(&person)
            .add_from(person.clone())
    };

    conversation
        .start("first", options())
        .await
        .expect("it starts");
    assert!(matches!(next(&mut hears).await, Heard::Asked(1)));
    let Heard::Ended(ended) = next(&mut hears).await else {
        panic!("nothing was added");
    };
    assert_eq!(ended.result.expect("an answer").text, "done");
    assert!(ended.added.is_empty());

    let turn = conversation
        .start("second", options())
        .await
        .expect("it starts");
    assert!(matches!(next(&mut hears).await, Heard::Asked(1)));
    let stopped = Instant::now();
    ai.cancel_turn(&turn).await;
    let Heard::Ended(ended) = next(&mut hears).await else {
        panic!("nothing was added");
    };
    assert!(ended.result.expect_err("stopped").is_turn_cancelled());
    assert!(stopped.elapsed() < Duration::from_millis(900));
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_turn_that_fails_keeps_what_was_added_and_sent_again_reads_it_once() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "look", json!({})),
        Round::server_error(),
        Round::text("done"),
    ])
    .await;
    let ai = runtime_pointed_at(&server, "adding-again").await;
    let message = saying("use tabs");
    let (person, mut hears) = person(&ai, std::slice::from_ref(&message), true).await;
    let conversation = chat(&ai, true).await;
    let options = || {
        TurnOptions::new()
            .report_to(&person)
            .add_from(person.clone())
    };

    conversation
        .start("look", options())
        .await
        .expect("it starts");
    assert!(matches!(next(&mut hears).await, Heard::Asked(1)));
    assert!(matches!(next(&mut hears).await, Heard::Added(_)));
    let Heard::Ended(ended) = next(&mut hears).await else {
        panic!("it asks once");
    };
    assert!(ended.result.is_err());
    assert_eq!(ended.added, [message.id]);
    let after = [
        "user: look",
        "assistant: ",
        "tool: \"seen\"",
        "user: use tabs",
    ];
    assert_eq!(held(&conversation), after);
    assert_eq!(
        conversation.added_while_it_worked(),
        [Message::user("use tabs")]
    );

    let again = options().again();
    conversation.start("look", again).await.expect("it starts");
    let Heard::Ended(ended) = next(&mut hears).await else {
        panic!("no tool is called");
    };
    assert_eq!(ended.result.expect("an answer").text, "done");
    let requests = server.requests();
    assert_eq!(sent(requests.last().expect("a request"))[..], after);
    assert_eq!(held(&conversation).len(), 5);
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_chat_that_keeps_no_tool_work_still_keeps_what_the_person_said() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "look", json!({})),
        Round::text("done"),
    ])
    .await;
    let ai = runtime_pointed_at(&server, "adding-no-tool-history").await;
    let (person, _hears) = person(&ai, &[saying("use tabs")], true).await;
    let conversation = chat(&ai, false).await;

    let options = TurnOptions::new().add_from(person);
    conversation
        .send_with("look", options)
        .await
        .expect("an answer");
    assert_eq!(
        held(&conversation),
        ["user: look", "user: use tabs", "assistant: done"]
    );
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_turn_with_no_round_left_leaves_the_message_where_it_is() {
    let server = MockServer::start(vec![Round::tool_call("call_1", "look", json!({}))]).await;
    let ai = runtime_pointed_at(&server, "adding-last-round").await;
    let (person, mut hears) = person(&ai, &[saying("too late")], true).await;

    ai.prompt("look")
        .with_tool(look(), |_args| async { Ok(json!("seen")) })
        .max_tool_rounds(1)
        .report_to(&person)
        .add_from(person.clone())
        .start()
        .await
        .expect("it starts");
    let Heard::Ended(ended) = next(&mut hears).await else {
        panic!("no request would carry it, so nobody is asked");
    };
    assert!(ended.result.is_err());
    assert!(ended.added.is_empty());
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_model_that_wants_the_roles_in_turn_gets_them_and_the_history_stays_as_said() {
    let refusal = "conversation roles must alternate user/assistant/user/assistant";
    for streaming in [true, false] {
        let server = MockServer::start(vec![
            Round::tool_call("call_1", "look", json!({})),
            Round::mid_stream_error("", refusal),
            Round::text("done"),
        ])
        .await;
        let mut provider = ProviderConfig::openai_compatible(server.base_url(), "strict");
        provider.streaming = streaming;
        let ai = ActonAI::builder()
            .app_name("adding-roles-in-turn")
            .provider(provider)
            .launch()
            .await
            .expect("the runtime launches");
        let (person, _hears) = person(&ai, &[saying("use tabs")], true).await;
        let conversation = chat(&ai, true).await;

        let options = TurnOptions::new().add_from(person);
        let answer = conversation.send_with("look", options).await;
        assert_eq!(answer.expect("an answer").text, "done", "{streaming}");
        let requests = server.requests();
        assert_eq!(requests.len(), 3, "streaming: {streaming}");
        assert_eq!(
            sent(&requests[2])[2..],
            [
                "tool: \"seen\"",
                "assistant: I have the results.",
                "user: use tabs"
            ]
        );
        assert_eq!(
            held(&conversation)[2..],
            ["tool: \"seen\"", "user: use tabs", "assistant: done"]
        );
        ai.shutdown().await.expect("shutdown");
    }
}

#[tokio::test]
async fn a_restored_question_is_sent_again_in_its_place_with_what_was_added_to_it() {
    let server = MockServer::start(vec![Round::text("done")]).await;
    let ai = runtime_pointed_at(&server, "adding-restored").await;
    let added = Message::user("use tabs");
    let conversation = ai
        .conversation()
        .restore([Message::user("look"), added.clone()])
        .restore_added([added.clone()])
        .build()
        .await;
    assert_eq!(conversation.added_while_it_worked(), [added]);

    let again = TurnOptions::new().again();
    let answer = conversation.send_with("look", again).await;

    assert_eq!(answer.expect("an answer").text, "done");
    let said = ["user: look", "user: use tabs", "assistant: done"];
    assert_eq!(held(&conversation), said);
    ai.shutdown().await.expect("shutdown");
}
