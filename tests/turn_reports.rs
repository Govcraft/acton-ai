//! Turns that report to an actor, and cancelling a turn by its id.
//!
//! An actor cannot wait for an answer inside a handler, so it starts a turn
//! and is told how it went. What it may rely on is tested here:
//!
//! - the answer is in the conversation's history before `TurnEnded` arrives;
//! - a `CancelTurn` sent any time after `start` returns is never lost;
//! - `TurnEnded` follows the turn's last `StreamToken`, and none follows it.
//!
//! The model is a scripted server that sends its answer a word at a time,
//! slowly, so there is a middle of an answer to act in.

mod mock_llm;

use acton_ai::prelude::*;
use mock_llm::{runtime_pointed_at, MockServer, Round};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio::time::timeout;

/// Long enough for anything that is going to happen.
const PATIENCE: Duration = Duration::from_secs(20);
/// Long enough for a token that should not come to have come.
const QUIET: Duration = Duration::from_millis(400);

/// What the session actor was sent, in the order it handled it.
// One of each is made per message, in a test: their sizes do not matter.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
enum Seen {
    Token(TurnId, String),
    Ended {
        turn_id: TurnId,
        result: Result<CollectedResponse, ActonAIError>,
        partial: Option<String>,
        /// The conversation's history as the handler found it.
        history: Vec<Message>,
    },
    Finished(TurnId, TurnOutcome),
    ToolStarted(ToolStarted),
    ToolEnded(ToolEnded),
    RoundStarted(RoundStarted),
}

/// Stands in for an application's actor: it is sent tokens and endings.
#[derive(Default)]
struct Session {
    seen: Option<mpsc::UnboundedSender<Seen>>,
    conversation: Option<Conversation>,
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Session")
    }
}

impl Session {
    fn saw(&self, seen: Seen) {
        if let Some(log) = &self.seen {
            let _ = log.send(seen);
        }
    }
}

/// Starts a session actor. `conversation` is the one whose history it reads
/// when a turn ends.
async fn session(
    ai: &ActonAI,
    conversation: Option<&Conversation>,
) -> (ActorHandle, mpsc::UnboundedReceiver<Seen>) {
    let (seen, log) = mpsc::unbounded_channel();
    let mut actor = ai.runtime().clone().new_actor::<Session>();
    actor.model.seen = Some(seen);
    actor.model.conversation = conversation.cloned();

    actor.mutate_on_sync::<StreamToken>(|actor, ctx| {
        let token = ctx.message();
        actor
            .model
            .saw(Seen::Token(token.turn_id.clone(), token.text.clone()));
    });
    actor.mutate_on_sync::<TurnEnded>(|actor, ctx| {
        let ended = ctx.message();
        let history = actor
            .model
            .conversation
            .as_ref()
            .map(Conversation::history)
            .unwrap_or_default();
        actor.model.saw(Seen::Ended {
            turn_id: ended.turn_id.clone(),
            result: ended.result.clone(),
            partial: ended.partial.clone(),
            history,
        });
    });
    actor.mutate_on_sync::<ToolStarted>(|actor, ctx| {
        actor.model.saw(Seen::ToolStarted(ctx.message().clone()));
    });
    actor.mutate_on_sync::<ToolEnded>(|actor, ctx| {
        actor.model.saw(Seen::ToolEnded(ctx.message().clone()));
    });
    actor.mutate_on_sync::<RoundStarted>(|actor, ctx| {
        actor.model.saw(Seen::RoundStarted(ctx.message().clone()));
    });
    actor.mutate_on_sync::<TurnLifecycle>(|actor, ctx| {
        if let TurnLifecycle::TurnFinished {
            turn_id, outcome, ..
        } = ctx.message()
        {
            actor.model.saw(Seen::Finished(turn_id.clone(), *outcome));
        }
    });
    actor.handle().subscribe::<TurnLifecycle>().await;
    (actor.start().await, log)
}

async fn next(log: &mut mpsc::UnboundedReceiver<Seen>) -> Seen {
    timeout(PATIENCE, log.recv())
        .await
        .expect("the session hears something in time")
        .expect("the session is still there")
}

/// Reads on until `turn` has ended. Returns its tokens joined, its result
/// and the history its ending found.
async fn until_ended(
    log: &mut mpsc::UnboundedReceiver<Seen>,
    turn: &TurnId,
) -> (
    String,
    Result<CollectedResponse, ActonAIError>,
    Vec<Message>,
) {
    let mut text = String::new();
    loop {
        match next(log).await {
            Seen::Token(turn_id, token) if &turn_id == turn => text.push_str(&token),
            Seen::Ended {
                turn_id,
                result,
                history,
                ..
            } if &turn_id == turn => return (text, result, history),
            _ => {}
        }
    }
}

/// Whatever of `turn` arrives in the next little while.
async fn stragglers(log: &mut mpsc::UnboundedReceiver<Seen>, turn: &TurnId) -> Vec<Seen> {
    let mut late = Vec::new();
    while let Ok(Some(seen)) = timeout(QUIET, log.recv()).await {
        let about = match &seen {
            Seen::Token(turn_id, _) | Seen::Ended { turn_id, .. } => Some(turn_id),
            Seen::ToolStarted(started) => Some(&started.turn_id),
            Seen::ToolEnded(ended) => Some(&ended.turn_id),
            Seen::RoundStarted(started) => Some(&started.turn_id),
            Seen::Finished(..) => None,
        };
        if about == Some(turn) {
            late.push(seen);
        }
    }
    late
}

/// An answer that takes about two seconds to arrive in full.
fn slow_answer() -> Round {
    let text = (1..=40).map(|n| format!("word{n}")).collect::<Vec<_>>();
    Round::text_by_word(&text.join(" ")).paced(Duration::from_millis(50))
}

fn roles(history: &[Message]) -> Vec<MessageRole> {
    history.iter().map(|message| message.role).collect()
}

fn was_cancelled(result: &Result<CollectedResponse, ActonAIError>) -> bool {
    result.as_ref().is_err_and(ActonAIError::is_turn_cancelled)
}

#[tokio::test]
async fn the_answer_is_in_the_history_before_the_turn_is_reported() {
    let server = MockServer::start(vec![
        Round::text_chunks(["The first ", "answer."]),
        Round::text("The second answer."),
    ])
    .await;
    let ai = runtime_pointed_at(&server, "turn-reports-history").await;
    let conv = ai.conversation().build().await;
    let (session, mut log) = session(&ai, Some(&conv)).await;
    let options = || TurnOptions::new().report_to(&session);

    let first = conv
        .start("First question.", options())
        .await
        .expect("started");
    let (streamed, result, history) = until_ended(&mut log, &first).await;

    let response = result.expect("the turn answered");
    assert_eq!(response.text, "The first answer.");
    assert_eq!(response.turn_id, first);
    assert_eq!(streamed, "The first answer.", "every token named its turn");
    assert_eq!(
        roles(&history),
        [MessageRole::User, MessageRole::Assistant],
        "the handler of TurnEnded already finds the answer in the history"
    );

    // So a question asked on hearing of the end goes out with the answer.
    let second = conv
        .start("Second question.", options())
        .await
        .expect("started");
    let (_, result, _) = until_ended(&mut log, &second).await;
    assert_eq!(result.expect("answered").text, "The second answer.");
    let sent = &server.requests()[1]["messages"];
    assert!(
        sent.to_string().contains("The first answer."),
        "the second request carries the first answer: {sent}"
    );

    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_cancel_sent_the_moment_start_returns_is_never_lost() {
    let server = MockServer::start_looping(vec![slow_answer()]).await;
    let ai = runtime_pointed_at(&server, "turn-reports-no-lost-cancel").await;
    let conv = ai.conversation().build().await;
    let (session, mut log) = session(&ai, Some(&conv)).await;

    // Often enough to land before the turn's actor exists, while it starts
    // and after it has begun.
    for round in 0..30 {
        let started = std::time::Instant::now();
        let turn = if round % 2 == 0 {
            conv.start("Go on.", TurnOptions::new().report_to(&session))
                .await
                .expect("started")
        } else {
            ai.prompt("Go on.")
                .report_to(&session)
                .start()
                .await
                .expect("started")
        };
        ai.cancel_turn(&turn).await;

        let (_, result, _) = until_ended(&mut log, &turn).await;
        assert!(was_cancelled(&result), "round {round}: {result:?}");
        assert!(
            started.elapsed() < Duration::from_millis(1500),
            "round {round}: the turn ran on for {:?}, as if nobody had cancelled it",
            started.elapsed()
        );
    }

    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn the_end_follows_the_last_token_and_no_token_follows_it() {
    let server = MockServer::start_looping(vec![
        Round::text_by_word("one two three four five").paced(Duration::from_millis(20)),
        slow_answer(),
    ])
    .await;
    let ai = runtime_pointed_at(&server, "turn-reports-order").await;
    let conv = ai.conversation().build().await;
    let (session, mut log) = session(&ai, Some(&conv)).await;
    let options = || TurnOptions::new().report_to(&session);

    // A turn that answers: every token, then the end.
    let answered = conv.start("Count.", options()).await.expect("started");
    let (streamed, result, _) = until_ended(&mut log, &answered).await;
    assert_eq!(streamed, "one two three four five");
    assert_eq!(result.expect("answered").text, streamed);
    assert!(stragglers(&mut log, &answered).await.is_empty());

    // A turn cancelled in the middle of its answer: some tokens, the end,
    // and then nothing, though the model had more to say.
    let cancelled = conv
        .start("Count slowly.", options())
        .await
        .expect("started");
    let mut heard = 0;
    while heard < 3 {
        if matches!(next(&mut log).await, Seen::Token(turn, _) if turn == cancelled) {
            heard += 1;
        }
    }
    ai.cancel_turn(&cancelled).await;
    let (_, result, _) = until_ended(&mut log, &cancelled).await;
    assert!(was_cancelled(&result), "{result:?}");
    let late = stragglers(&mut log, &cancelled).await;
    assert!(late.is_empty(), "after the end came {late:?}");

    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_cancelled_turn_leaves_the_history_a_send_that_was_dropped_leaves() {
    let server = MockServer::start_looping(vec![slow_answer()]).await;
    let ai = runtime_pointed_at(&server, "turn-reports-cancel-history").await;

    // Cancelled by id.
    let cancelled = ai.conversation().build().await;
    let (session, mut log) = session(&ai, Some(&cancelled)).await;
    let turn = cancelled
        .start("A question.", TurnOptions::new().report_to(&session))
        .await
        .expect("started");
    while !matches!(next(&mut log).await, Seen::Token(..)) {}
    ai.cancel_turn(&turn).await;
    let (_, result, history) = until_ended(&mut log, &turn).await;
    assert!(was_cancelled(&result));

    // Cancelled the old way: the caller stops waiting.
    let dropped = ai.conversation().build().await;
    let _ = timeout(Duration::from_millis(300), dropped.send("A question.")).await;
    dropped.sync().await.expect("synced");

    assert_eq!(roles(&history), [MessageRole::User]);
    assert_eq!(roles(&history), roles(&dropped.history()));

    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_turn_waiting_in_line_is_cancelled_without_touching_the_history() {
    let server = MockServer::start_looping(vec![
        Round::text_by_word("the first answer in full").paced(Duration::from_millis(60)),
        Round::text("never asked for"),
    ])
    .await;
    let ai = runtime_pointed_at(&server, "turn-reports-in-line").await;
    let conv = ai.conversation().build().await;
    let (session, mut log) = session(&ai, Some(&conv)).await;
    let options = || TurnOptions::new().report_to(&session);

    let running = conv.start("First.", options()).await.expect("started");
    let waiting = conv.start("Second.", options()).await.expect("started");
    ai.cancel_turn(&waiting).await;

    // The one in line is answered at once, ahead of the one still running.
    let (_, result, _) = until_ended(&mut log, &waiting).await;
    assert!(was_cancelled(&result), "{result:?}");
    let (_, result, history) = until_ended(&mut log, &running).await;
    assert_eq!(result.expect("answered").text, "the first answer in full");
    assert_eq!(roles(&history), [MessageRole::User, MessageRole::Assistant]);

    conv.sync().await.expect("synced");
    assert_eq!(conv.len(), 2, "the cancelled question never joined");
    assert_eq!(server.request_count(), 1, "and was never sent");

    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_cancelled_turn_is_finished_as_an_interrupted_one() {
    let server = MockServer::start_looping(vec![slow_answer()]).await;
    let ai = runtime_pointed_at(&server, "turn-reports-interrupted").await;
    let conv = ai.conversation().build().await;
    let (session, mut log) = session(&ai, Some(&conv)).await;

    let turn = conv
        .start("A question.", TurnOptions::new().report_to(&session))
        .await
        .expect("started");
    while !matches!(next(&mut log).await, Seen::Token(..)) {}
    ai.cancel_turn(&turn).await;

    let outcome = loop {
        if let Seen::Finished(turn_id, outcome) = next(&mut log).await {
            assert_eq!(turn_id, turn);
            break outcome;
        }
    };
    assert!(
        matches!(outcome, TurnOutcome::Interrupted),
        "finished as {outcome:?}"
    );

    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_turn_whose_actor_has_stopped_does_not_run_on_unseen() {
    let server = MockServer::start_looping(vec![slow_answer()]).await;
    let ai = runtime_pointed_at(&server, "turn-reports-receiver-gone").await;
    let conv = ai.conversation().build().await;
    let (watcher, mut watched) = session(&ai, None).await;
    let (receiver, mut log) = session(&ai, Some(&conv)).await;

    let started = std::time::Instant::now();
    let turn = conv
        .start("A question.", TurnOptions::new().report_to(&receiver))
        .await
        .expect("started");
    while !matches!(next(&mut log).await, Seen::Token(..)) {}
    receiver.stop().await.expect("the receiver stops");

    // Nobody is told, since nobody is there. The turn itself shows it.
    let outcome = loop {
        if let Seen::Finished(turn_id, outcome) = next(&mut watched).await {
            assert_eq!(turn_id, turn);
            break outcome;
        }
    };
    assert!(matches!(outcome, TurnOutcome::Interrupted), "{outcome:?}");
    assert!(
        started.elapsed() < Duration::from_millis(1500),
        "the turn ran to its end, {:?}",
        started.elapsed()
    );

    drop(watcher);
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_send_someone_is_waiting_on_can_be_cancelled_by_its_id() {
    let server = MockServer::start_looping(vec![slow_answer()]).await;
    let ai = runtime_pointed_at(&server, "turn-reports-awaited").await;
    let conv = ai.conversation().build().await;

    let turn = TurnId::new();
    let waiting = tokio::spawn({
        let (conv, turn) = (conv.clone(), turn.clone());
        async move {
            conv.send_with("A question.", TurnOptions::new().turn_id(turn))
                .await
        }
    });
    tokio::time::sleep(Duration::from_millis(200)).await;
    ai.cancel_turn(&turn).await;

    let result = timeout(PATIENCE, waiting)
        .await
        .expect("the send returns")
        .expect("no panic");
    assert!(was_cancelled(&result), "{result:?}");

    // And a prompt of its own, outside any conversation.
    let turn = TurnId::new();
    let waiting = tokio::spawn(ai.prompt("A question.").turn_id(turn.clone()).collect());
    tokio::time::sleep(Duration::from_millis(200)).await;
    ai.cancel_turn(&turn).await;
    let result = timeout(PATIENCE, waiting)
        .await
        .expect("collect returns")
        .expect("no panic");
    assert!(was_cancelled(&result), "{result:?}");

    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_prompt_started_for_an_actor_reports_its_tokens_then_its_end() {
    let server = MockServer::start(vec![Round::text_chunks(["Just ", "this."])]).await;
    let ai = runtime_pointed_at(&server, "turn-reports-prompt").await;
    let (session, mut log) = session(&ai, None).await;

    let chosen = TurnId::new();
    let turn = ai
        .prompt("Say it.")
        .turn_id(chosen.clone())
        .report_to(&session)
        .start()
        .await
        .expect("started");
    assert_eq!(turn, chosen, "a turn keeps the id it was given");

    let (streamed, result, _) = until_ended(&mut log, &turn).await;
    assert_eq!(streamed, "Just this.");
    assert_eq!(result.expect("answered").text, "Just this.");
    assert!(stragglers(&mut log, &turn).await.is_empty());

    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_turn_cannot_be_started_with_nobody_to_report_to() {
    let server = MockServer::start(vec![]).await;
    let ai = runtime_pointed_at(&server, "turn-reports-nobody").await;
    let conv = ai.conversation().build().await;

    let refused = conv.start("A question.", TurnOptions::new()).await;
    assert!(refused.is_err_and(|error| error.is_configuration()));
    let refused = ai.prompt("A question.").start().await;
    assert!(refused.is_err_and(|error| error.is_configuration()));

    conv.sync().await.expect("synced");
    assert!(conv.is_empty(), "nothing joined the history");
    assert_eq!(server.request_count(), 0);

    ai.shutdown().await.expect("shutdown");
}

/// Reads on until `turn` has ended. Returns the tokens the session was sent
/// and the ending's `partial`.
async fn tokens_and_partial(
    log: &mut mpsc::UnboundedReceiver<Seen>,
    turn: &TurnId,
) -> (String, Option<String>) {
    let mut text = String::new();
    loop {
        match next(log).await {
            Seen::Token(turn_id, token) if &turn_id == turn => text.push_str(&token),
            Seen::Ended {
                turn_id, partial, ..
            } if &turn_id == turn => return (text, partial),
            _ => {}
        }
    }
}

#[tokio::test]
async fn a_stopped_turn_says_what_it_had_streamed() {
    let server = MockServer::start_looping(vec![slow_answer()]).await;
    let ai = runtime_pointed_at(&server, "turn-reports-partial").await;
    let conv = ai.conversation().build().await;
    let (session, mut log) = session(&ai, Some(&conv)).await;

    for round in 0..2 {
        let turn = if round == 0 {
            conv.start("Go on.", TurnOptions::new().report_to(&session))
                .await
                .expect("started")
        } else {
            ai.prompt("Go on.")
                .report_to(&session)
                .start()
                .await
                .expect("started")
        };
        let mut shown = String::new();
        while shown.matches("word").count() < 3 {
            if let Seen::Token(turn_id, token) = next(&mut log).await {
                assert_eq!(turn_id, turn);
                shown.push_str(&token);
            }
        }
        ai.cancel_turn(&turn).await;
        let (more, partial) = tokens_and_partial(&mut log, &turn).await;
        shown.push_str(&more);

        let partial = partial.expect("a turn stopped mid-answer says what it streamed");
        assert!(
            partial.starts_with(&shown),
            "round {round}: every token shown is in it: shown {shown:?}, partial {partial:?}"
        );
        assert!(partial.starts_with("word1 word2 word3"), "{partial:?}");
        assert!(!partial.contains("word40"), "it was stopped before the end");
    }

    // The history holds whole answers only.
    conv.sync().await.expect("synced");
    assert_eq!(roles(&conv.history()), [MessageRole::User]);

    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_turn_that_answers_and_one_stopped_before_a_token_have_no_partial() {
    let server = MockServer::start_looping(vec![Round::text("Whole."), slow_answer()]).await;
    let ai = runtime_pointed_at(&server, "turn-reports-no-partial").await;
    let conv = ai.conversation().build().await;
    let (session, mut log) = session(&ai, Some(&conv)).await;
    let options = || TurnOptions::new().report_to(&session);

    let answered = conv.start("One.", options()).await.expect("started");
    assert_eq!(tokens_and_partial(&mut log, &answered).await.1, None);

    let running = conv.start("Two.", options()).await.expect("started");
    let waiting = conv.start("Three.", options()).await.expect("started");
    ai.cancel_turn(&waiting).await;
    assert_eq!(tokens_and_partial(&mut log, &waiting).await.1, None);
    ai.cancel_turn(&running).await;
    let _ = tokens_and_partial(&mut log, &running).await;

    ai.shutdown().await.expect("shutdown");
}

/// A front end draws a turn from what its actor is sent. The words the
/// model said before it called a tool must be there before the call is
/// announced, and the call must be closed before the words after it: one
/// order, on one line, for tokens, tool events and the end.
#[tokio::test]
async fn a_tool_call_is_reported_between_the_words_around_it() {
    let server = MockServer::start(vec![
        Round::text_chunks(["Let me ", "work it out."]).with_tool_call(
            "call_1",
            "calculate",
            serde_json::json!({ "expression": "2 + 2" }),
        ),
        Round::text_chunks(["It is ", "4."]),
    ])
    .await;
    let ai = ActonAI::builder()
        .app_name("turn-reports-tools")
        .provider(ProviderConfig::openai_compatible(
            server.base_url(),
            "mock-model",
        ))
        .with_builtin_tools(&["calculate"])
        .launch()
        .await
        .expect("launching the runtime must succeed");
    let (session, mut log) = session(&ai, None).await;

    let turn = ai
        .prompt("What is two and two?")
        .use_builtins()
        .report_to(&session)
        .start()
        .await
        .expect("started");

    // What the actor was sent about the turn, in the order it came, with
    // runs of tokens joined.
    let mut order: Vec<String> = Vec::new();
    let mut requests = Vec::new();
    loop {
        let entry = match next(&mut log).await {
            Seen::Token(turn_id, text) => {
                assert_eq!(turn_id, turn);
                if let Some(words) = order
                    .last_mut()
                    .and_then(|last| last.strip_prefix("said ").map(str::to_string))
                {
                    let last = order.last_mut().expect("there is one");
                    *last = format!("said {words}{text}");
                    continue;
                }
                format!("said {text}")
            }
            Seen::ToolStarted(started) => {
                assert_eq!(started.turn_id, turn);
                assert_eq!(started.arguments["expression"], "2 + 2");
                format!("started {} {}", started.tool_name, started.tool_call_id)
            }
            Seen::RoundStarted(started) => {
                assert_eq!(started.turn_id, turn);
                requests.push(started.correlation_id);
                "a round".to_string()
            }
            Seen::ToolEnded(ended) => {
                assert_eq!(ended.turn_id, turn);
                assert!(ended.success, "{ended:?}");
                assert!(ended.summary.contains('4'), "{ended:?}");
                let output = ended.output.expect("a call that ran has an output");
                assert_eq!(output["result"], 4.0, "the tool's value: {output}");
                format!("ended {} {}", ended.tool_name, ended.tool_call_id)
            }
            Seen::Ended {
                turn_id, result, ..
            } => {
                assert_eq!(turn_id, turn);
                assert_eq!(result.expect("answered").text, "It is 4.");
                order.push("the end".to_string());
                break;
            }
            Seen::Finished(..) => continue,
        };
        order.push(entry);
    }
    assert_eq!(
        order,
        [
            "a round",
            "said Let me work it out.",
            "started calculate call_1",
            "ended calculate call_1",
            "a round",
            "said It is 4.",
            "the end",
        ]
    );
    assert_ne!(
        requests[0], requests[1],
        "each round is a request of its own"
    );
    assert!(stragglers(&mut log, &turn).await.is_empty());

    ai.shutdown().await.expect("shutdown");
}

/// A call the gate refuses is announced and closed like any other, as a
/// failure, so a row drawn for it does not stay open.
#[tokio::test]
async fn a_refused_tool_call_is_reported_as_started_and_ended_without_success() {
    let server = MockServer::start(vec![
        Round::tool_call(
            "call_1",
            "calculate",
            serde_json::json!({ "expression": "2 + 2" }),
        ),
        Round::text("Not allowed."),
    ])
    .await;
    let ai = ActonAI::builder()
        .app_name("turn-reports-refused-tool")
        .provider(ProviderConfig::openai_compatible(
            server.base_url(),
            "mock-model",
        ))
        .with_builtin_tools(&["calculate"])
        .tool_policy(ToolPolicy::new().deny(["calculate"]))
        .launch()
        .await
        .expect("launching the runtime must succeed");
    let (session, mut log) = session(&ai, None).await;

    let turn = ai
        .prompt("What is two and two?")
        .use_builtins()
        .report_to(&session)
        .start()
        .await
        .expect("started");

    let mut tools = Vec::new();
    loop {
        match next(&mut log).await {
            Seen::ToolStarted(started) => tools.push(format!("started {}", started.tool_call_id)),
            Seen::ToolEnded(ended) => {
                assert!(!ended.success, "{ended:?}");
                assert_eq!(ended.output, None, "it never ran");
                tools.push(format!("ended {}", ended.tool_call_id));
            }
            Seen::Ended { turn_id, .. } if turn_id == turn => break,
            _ => {}
        }
    }
    assert_eq!(tools, ["started call_1", "ended call_1"]);

    ai.shutdown().await.expect("shutdown");
}

/// The summary is cut to a line. The output says all of it.
#[tokio::test]
async fn a_tool_call_that_failed_is_reported_with_its_whole_error() {
    let error = "no such file, and more about it than fits on one line. ".repeat(20);
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "look", serde_json::json!({})),
        Round::text("It is not there."),
    ])
    .await;
    let look = ToolDefinition::new("look", "Looks", serde_json::json!({"type": "object"}));
    let ai = ActonAI::builder()
        .app_name("turn-reports-failed-tool")
        .provider(ProviderConfig::openai_compatible(
            server.base_url(),
            "mock-model",
        ))
        .with_tool(look, {
            let error = error.clone();
            move |_args| {
                let error = error.clone();
                async move { Err(ToolError::execution_failed("look", error)) }
            }
        })
        .launch()
        .await
        .expect("launching the runtime must succeed");
    let (session, mut log) = session(&ai, None).await;

    ai.prompt("Is it there?")
        .report_to(&session)
        .start()
        .await
        .expect("started");

    let ended = loop {
        if let Seen::ToolEnded(ended) = next(&mut log).await {
            break ended;
        }
    };
    assert!(!ended.success, "{ended:?}");
    let output = ended.output.expect("it ran");
    let output = output.as_str().expect("the error is a string");
    assert!(output.contains(error.trim_end()), "{output}");

    ai.shutdown().await.expect("shutdown");
}

/// A turn of a conversation keeps the same order: it reports on the same
/// line a single prompt does.
#[tokio::test]
async fn a_conversations_turn_reports_its_tool_call_in_place_too() {
    let server = MockServer::start(vec![
        Round::text_chunks(["One ", "moment."]).with_tool_call(
            "call_1",
            "calculate",
            serde_json::json!({ "expression": "3 * 3" }),
        ),
        Round::text_chunks(["It is ", "9."]),
    ])
    .await;
    let ai = ActonAI::builder()
        .app_name("turn-reports-conversation-tools")
        .provider(ProviderConfig::openai_compatible(
            server.base_url(),
            "mock-model",
        ))
        .with_builtin_tools(&["calculate"])
        .launch()
        .await
        .expect("launching the runtime must succeed");
    let conv = ai.conversation().build().await;
    let (session, mut log) = session(&ai, Some(&conv)).await;

    let turn = conv
        .start(
            "What is three times three?",
            TurnOptions::new().report_to(&session),
        )
        .await
        .expect("started");

    let mut order = Vec::new();
    loop {
        let kind = match next(&mut log).await {
            Seen::Token(turn_id, _) if turn_id == turn => "words",
            Seen::ToolStarted(started) if started.turn_id == turn => "tool started",
            Seen::ToolEnded(ended) if ended.turn_id == turn => "tool ended",
            Seen::Ended {
                turn_id, result, ..
            } if turn_id == turn => {
                assert_eq!(result.expect("answered").text, "It is 9.");
                order.push("the end");
                break;
            }
            _ => continue,
        };
        if order.last() != Some(&kind) {
            order.push(kind);
        }
    }
    assert_eq!(
        order,
        ["words", "tool started", "tool ended", "words", "the end"]
    );

    ai.shutdown().await.expect("shutdown");
}

/// What a request wrote before it broke off is told apart from the answer,
/// and is not among what a stopped turn had written.
#[tokio::test]
async fn a_request_in_the_place_of_one_that_broke_off_says_so() {
    let server = MockServer::start(vec![Round::breaks_off("The salt"), slow_answer()]).await;
    let ai = runtime_pointed_at(&server, "turn-reports-starts-over").await;
    let conv = ai.conversation().build().await;
    let (session, mut log) = session(&ai, Some(&conv)).await;
    let turn = conv
        .start("Go on.", TurnOptions::new().report_to(&session))
        .await
        .expect("started");

    let mut starts = Vec::new();
    loop {
        match next(&mut log).await {
            Seen::RoundStarted(started) => starts.push(started.starts_over),
            Seen::Token(_, token) if token.contains("word3") => break,
            _ => {}
        }
    }
    assert_eq!(starts, [false, true]);
    ai.cancel_turn(&turn).await;
    let partial = loop {
        if let Seen::Ended { partial, .. } = next(&mut log).await {
            break partial.expect("it had begun");
        }
    };
    assert!(partial.starts_with("word1 word2 word3"), "{partial}");
}
