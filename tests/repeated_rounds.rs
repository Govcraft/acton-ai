//! A turn that goes nowhere, through a real runtime and the scripted model.
//!
//! Two things a model does when it is lost, both seen in live benchmark
//! runs. It makes the call it just made, gets the result it just got, and
//! makes the call again until its rounds run out. Or it ends its turn
//! without saying anything, and the run looks like one that worked.
//!
//! The first is stopped: the model is told in the result of the call, and a
//! turn that carries on ends with `NoProgress`. The second is not an answer:
//! the model is asked to give one, and a turn that stays silent ends with
//! `EmptyAnswer`. The other half of each test matters as much: work that
//! only looks like a repeat is left alone.
//!
//! Nothing sleeps. A returned `collect()` proves the whole turn ran, and
//! `FlushBroadcasts` proves every event it published has been delivered.

mod mock_llm;

use acton_ai::prelude::*;
use acton_ai::prompt::{PromptBuilder, DEFAULT_MAX_REPEATED_ROUNDS};
use mock_llm::{runtime_pointed_at, tool_results, MockServer, Round};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

const NOTE: &str = "Note from the harness";

fn tool(name: &str) -> ToolDefinition {
    ToolDefinition::new(
        name,
        "A tool the scripted model calls.",
        json!({ "type": "object", "properties": {} }),
    )
}

/// The edit a stuck model sent 51 times in one live run: the old text and
/// the new text are the same, so it is refused the same way every time.
fn the_same_edit(times: usize) -> Vec<Round> {
    (0..times)
        .map(|n| {
            Round::tool_call(
                &format!("call_{n}"),
                "edit_file",
                json!({ "path": "main.tex", "old_string": "\\hbox", "new_string": "\\hbox" }),
            )
        })
        .collect()
}

/// A prompt with an `edit_file` that refuses every call the same way and
/// counts how often it ran.
fn with_refusing_edit(prompt: PromptBuilder, ran: &Arc<AtomicUsize>) -> PromptBuilder {
    let ran = Arc::clone(ran);
    prompt.with_tool(tool("edit_file"), move |_args| {
        ran.fetch_add(1, Ordering::SeqCst);
        async {
            Err(ToolError::validation_failed(
                "edit_file",
                "old_string and new_string must be different",
            ))
        }
    })
}

/// How many of a request's tool results carry the note to the model.
fn notes_in(request: &Value) -> usize {
    tool_results(request)
        .iter()
        .filter(|result| result.contains(NOTE))
        .count()
}

/// Collects what the runtime says about turns that repeat themselves.
#[acton_actor]
struct Listener {
    /// `(repeated_rounds, left)` of each announcement, in order.
    heard: Vec<(u64, u64)>,
}

#[acton_message]
struct WhatWasHeard;

impl Request for WhatWasHeard {
    type Response = Heard;
}

#[acton_message]
struct Heard(Vec<(u64, u64)>);

async fn listen(ai: &mut ActonAI) -> ActorHandle {
    let mut listener = ai
        .runtime_mut()
        .new_actor_with_name::<Listener>("repeat_listener".to_string());
    listener.mutate_on::<TurnLifecycle>(|actor, envelope| {
        if let TurnLifecycle::RoundsRepeating {
            repeated_rounds,
            left,
            ..
        } = envelope.message()
        {
            actor.model.heard.push((*repeated_rounds, *left));
        }
        Reply::ready()
    });
    listener.mutate_on::<WhatWasHeard>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let heard = Heard(actor.model.heard.clone());
        Reply::pending(async move { reply.send(heard).await })
    });
    // On the builder: a subscription made after `start()` is ignored.
    listener.handle().subscribe::<TurnLifecycle>().await;
    listener.start().await
}

async fn heard(ai: &ActonAI, listener: &ActorHandle) -> Vec<(u64, u64)> {
    ai.runtime()
        .broker()
        .ask(FlushBroadcasts)
        .await
        .expect("the broker answers a flush");
    listener
        .ask(WhatWasHeard)
        .await
        .expect("the listener answers")
        .0
}

#[tokio::test]
async fn a_model_that_keeps_making_the_same_refused_edit_is_told_and_then_stopped() {
    // Far more rounds scripted, and allowed, than the turn should use.
    let server = MockServer::start(the_same_edit(40)).await;
    let mut ai = runtime_pointed_at(&server, "repeat-stopped").await;
    let listener = listen(&mut ai).await;
    let ran = Arc::new(AtomicUsize::new(0));

    let error = with_refusing_edit(ai.prompt("Fix the overfull hbox."), &ran)
        .max_tool_rounds(100)
        .collect()
        .await
        .expect_err("a turn that only repeats itself must not run to its round limit");

    // Stopped for what it was doing, not for how long it took.
    assert!(error.is_no_progress(), "{error}");
    assert!(!error.is_tool_rounds_exceeded());
    assert!(
        matches!(
            error.kind,
            ActonAIErrorKind::NoProgress { repeated_rounds } if repeated_rounds == DEFAULT_MAX_REPEATED_ROUNDS
        ),
        "{error:?}"
    );

    // The first call and six repeats of it: seven requests out of a hundred.
    let requests = server.requests();
    assert_eq!(requests.len(), DEFAULT_MAX_REPEATED_ROUNDS + 1);
    assert_eq!(ran.load(Ordering::SeqCst), DEFAULT_MAX_REPEATED_ROUNDS + 1);

    // Nothing is said about the first repeat. From the second on, the model
    // reads about it in the result of the call it repeated, and the result
    // the tool gave is still there in front of the note.
    let noted: Vec<usize> = requests.iter().map(notes_in).collect();
    assert_eq!(noted, [0, 0, 0, 1, 2, 3, 4]);
    let last = tool_results(&requests[6])
        .last()
        .copied()
        .expect("a tool result");
    assert!(
        last.starts_with("Error:") && last.contains("must be different"),
        "{last}"
    );
    assert!(last.contains("Do not make the same call again"), "{last}");
    assert!(last.contains("after 1 more repeated round."), "{last}");

    // Anyone listening heard each note as it was given.
    assert_eq!(
        heard(&ai, &listener).await,
        [(2, 4), (3, 3), (4, 2), (5, 1)]
    );

    listener.stop().await.expect("the listener stops");
    ai.shutdown().await.expect("the runtime shuts down");
}

#[tokio::test]
async fn a_model_that_changes_course_after_the_note_finishes_its_turn() {
    let mut rounds = the_same_edit(4);
    rounds.push(Round::tool_call(
        "call_read",
        "read_file",
        json!({ "path": "main.tex" }),
    ));
    rounds.push(Round::text("The line is fixed."));
    let server = MockServer::start(rounds).await;
    let ai = runtime_pointed_at(&server, "repeat-recovered").await;
    let ran = Arc::new(AtomicUsize::new(0));

    let response = with_refusing_edit(ai.prompt("Fix the overfull hbox."), &ran)
        .with_tool(tool("read_file"), |_args| async {
            Ok(json!("\\hbox{a very long line}"))
        })
        .max_tool_rounds(100)
        .max_repeated_rounds(4)
        .collect()
        .await
        .expect("a model that stops repeating itself is not stopped");

    assert_eq!(response.text, "The line is fixed.");
    assert_eq!(server.remaining_rounds(), 0);
    // The read was something new, so its result carries no note.
    let requests = server.requests();
    let last = requests.last().expect("a request");
    assert_eq!(notes_in(last), 2);
    assert!(!tool_results(last)
        .last()
        .is_some_and(|result| result.contains(NOTE)));

    ai.shutdown().await.expect("the runtime shuts down");
}

#[tokio::test]
async fn checking_on_a_build_whose_output_moves_is_never_a_repeat() {
    // Twelve identical calls. The limit is two.
    let polls: Vec<Round> = (0..12)
        .map(|n| {
            Round::tool_call(
                &format!("call_{n}"),
                "bash",
                json!({ "command": "tail -1 build.log" }),
            )
        })
        .chain([Round::text("The build passed.")])
        .collect();
    let server = MockServer::start(polls).await;
    let mut ai = runtime_pointed_at(&server, "repeat-polling").await;
    let listener = listen(&mut ai).await;
    let step = Arc::new(AtomicUsize::new(0));

    let response = ai
        .prompt("Wait for the build.")
        .with_tool(tool("bash"), move |_args| {
            let step = step.fetch_add(1, Ordering::SeqCst) + 1;
            async move { Ok(json!(format!("compiling {step}/12"))) }
        })
        .max_tool_rounds(100)
        .max_repeated_rounds(2)
        .collect()
        .await
        .expect("a call whose result keeps changing is progress");

    assert_eq!(response.text, "The build passed.");
    assert_eq!(response.tool_calls.len(), 12);
    let requests = server.requests();
    assert_eq!(notes_in(requests.last().expect("a request")), 0);
    assert!(heard(&ai, &listener).await.is_empty());

    listener.stop().await.expect("the listener stops");
    ai.shutdown().await.expect("the runtime shuts down");
}

#[tokio::test]
async fn running_the_same_failing_test_after_each_new_edit_is_never_a_repeat() {
    // The test call and its failure are the same six times over. Every edit
    // between them is a different one.
    let mut rounds = Vec::new();
    for attempt in 0..6 {
        rounds.push(Round::tool_call(
            &format!("edit_{attempt}"),
            "edit_file",
            json!({ "path": "lib.rs", "new_string": format!("attempt {attempt}") }),
        ));
        rounds.push(Round::tool_call(
            &format!("test_{attempt}"),
            "bash",
            json!({ "command": "cargo test" }),
        ));
    }
    rounds.push(Round::text("Still failing: the bug is elsewhere."));
    let server = MockServer::start(rounds).await;
    let ai = runtime_pointed_at(&server, "repeat-edit-test").await;

    let response = ai
        .prompt("Make the test pass.")
        .with_tool(tool("edit_file"), |_args| async { Ok(json!("edited")) })
        .with_tool(tool("bash"), |_args| async {
            Ok(json!("test result: FAILED. 0 passed; 1 failed"))
        })
        .max_tool_rounds(100)
        .max_repeated_rounds(2)
        .collect()
        .await
        .expect("a new edit between two runs of the tests is progress");

    assert_eq!(response.tool_calls.len(), 12);
    assert_eq!(notes_in(server.requests().last().expect("a request")), 0);

    ai.shutdown().await.expect("the runtime shuts down");
}

#[tokio::test]
async fn with_the_check_off_only_the_round_limit_stops_a_repeating_turn() {
    let server = MockServer::start(the_same_edit(12)).await;
    let ai = ActonAI::builder()
        .app_name("repeat-off")
        .provider(ProviderConfig::openai_compatible(
            server.base_url(),
            "mock-model",
        ))
        .max_repeated_rounds(0)
        .launch()
        .await
        .expect("the runtime launches");
    assert_eq!(ai.default_max_repeated_rounds(), 0);
    let ran = Arc::new(AtomicUsize::new(0));

    let error = with_refusing_edit(ai.prompt("Fix the overfull hbox."), &ran)
        .max_tool_rounds(12)
        .collect()
        .await
        .expect_err("the round limit still holds");

    assert!(error.is_tool_rounds_exceeded(), "{error}");
    assert_eq!(server.request_count(), 12);
    assert_eq!(notes_in(server.requests().last().expect("a request")), 0);

    ai.shutdown().await.expect("the runtime shuts down");
}

#[tokio::test]
async fn an_empty_reply_is_asked_about_and_the_answer_that_follows_is_the_turns() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "write_file", json!({ "path": "out.txt" })),
        Round::text(""),
        Round::text("I wrote out.txt."),
    ])
    .await;
    let ai = runtime_pointed_at(&server, "empty-then-answer").await;

    let response = ai
        .prompt("Write the file.")
        .with_tool(tool("write_file"), |_args| async { Ok(json!("written")) })
        .collect()
        .await
        .expect("a model that answers when asked has answered");

    assert_eq!(response.text, "I wrote out.txt.");
    let requests = server.requests();
    assert_eq!(requests.len(), 3);
    let asked = requests[2]["messages"]
        .as_array()
        .and_then(|messages| messages.last())
        .cloned()
        .expect("a last message");
    assert_eq!(asked["role"], "user");
    assert!(
        asked["content"]
            .as_str()
            .is_some_and(|text| text.starts_with("Your last reply was empty.")),
        "{asked}"
    );

    ai.shutdown().await.expect("the runtime shuts down");
}

#[tokio::test]
async fn a_turn_that_never_says_anything_fails_instead_of_completing() {
    let server =
        MockServer::start(vec![Round::text(""), Round::text("  "), Round::text("\n")]).await;
    let ai = runtime_pointed_at(&server, "empty-forever").await;

    let error = ai
        .prompt("Write the file.")
        .collect()
        .await
        .expect_err("an empty reply is not an answer");

    assert!(error.is_empty_answer(), "{error}");
    assert!(
        matches!(
            error.kind,
            ActonAIErrorKind::EmptyAnswer {
                stop_reason: StopReason::EndTurn,
                nudges: 2
            }
        ),
        "{error:?}"
    );
    assert_eq!(server.request_count(), 3);

    ai.shutdown().await.expect("the runtime shuts down");
}
