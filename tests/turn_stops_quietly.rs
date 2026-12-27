//! A turn that ends as it should logs no error.
//!
//! A file of its own, because the turn's actors run on other threads than the
//! test, so what they log is only seen by a logger for the whole process.

mod logged_errors;
mod mock_llm;

use acton_ai::prelude::*;
use logged_errors::Errors;
use mock_llm::{runtime_pointed_at, MockServer, Round};
use serde_json::json;
use tracing_subscriber::layer::SubscriberExt;

/// Runs a turn whose only round is spent on a tool call, so that it is stopped
/// on that call's answer.
async fn stopped_turn(ai: &ActonAI) {
    let look = ToolDefinition::new("look", "Looks.", json!({ "type": "object" }));
    ai.prompt("Go.")
        .with_tool(look, |_| async { Ok(json!("nothing new")) })
        .max_tool_rounds(1)
        .collect()
        .await
        .expect_err("the only round is spent on a tool call");
}

/// What was logged, without the one case that is the framework's.
///
/// A tool call that ends before its turn has read that it started is stopped
/// once more by acton-reactive when the turn stops, and is not there to hear
/// it. That takes a machine under heavy load: twice in some 17,000 turns.
/// More than one such line in this test is something else.
fn unexpected(errors: &Errors) -> Vec<String> {
    let (calls, others): (Vec<_>, Vec<_>) = errors
        .seen()
        .into_iter()
        .partition(|error| error.contains("/tool-call-"));
    if calls.len() > 1 {
        return [calls, others].concat();
    }
    others
}

async fn server_for(turns: usize) -> MockServer {
    let call = |n| Round::tool_call(&format!("call_{n}"), "look", json!({}));
    MockServer::start((0..turns).map(call).collect()).await
}

/// The last tool call's actor stops while the turn does. The turn used to ask
/// itself to forget the call, or to stop before the call had, and either word
/// could find a mailbox closed. The run had ended as it should, and still
/// logged "Message delivery failed" as an error.
///
/// Whether it showed depended on which thread was first, in about one turn in
/// ten. Hence the number of turns.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_turn_stopped_after_a_tool_call_leaves_no_failed_delivery() {
    let errors = Errors::default();
    tracing::subscriber::set_global_default(tracing_subscriber::registry().with(errors.clone()))
        .expect("the only logger of this process");

    let server = server_for(150).await;
    let ai = runtime_pointed_at(&server, "stops-quietly").await;
    for _ in 0..150 {
        stopped_turn(&ai).await;
    }
    ai.shutdown().await.expect("the runtime shuts down");
    assert_eq!(unexpected(&errors), Vec::<String>::new(), "one runtime");

    // Stopped as soon as the caller has its answer, as a command does.
    for _ in 0..30 {
        let server = server_for(1).await;
        let ai = runtime_pointed_at(&server, "stops-at-once").await;
        stopped_turn(&ai).await;
        ai.shutdown().await.expect("the runtime shuts down");
    }
    assert_eq!(unexpected(&errors), Vec::<String>::new(), "stopped at once");
}
