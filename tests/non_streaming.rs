//! A provider told not to stream still has to finish a turn.
//!
//! The answer arrives as one message where a stream sends many, and every
//! promise `collect()` makes about a turn has to hold either way.

mod mock_llm;

use acton_ai::prelude::*;
use mock_llm::{runtime_pointed_at, MockServer, Round};
use serde_json::json;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::time::timeout;

/// The longest any wait here may take. Nothing waits this long unless it
/// is stuck: a loaded CI runner has taken more than five seconds to print
/// the backtrace of a tool's panic, so the limit leaves room for that.
const PATIENCE: Duration = Duration::from_secs(30);

async fn runtime(server: &MockServer, app_name: &str) -> ActonAI {
    ActonAI::builder()
        .app_name(app_name)
        .provider(
            ProviderConfig::openai_compatible(server.base_url(), "mock-model").without_streaming(),
        )
        .launch()
        .await
        .expect("launching the runtime must succeed")
}

#[tokio::test]
async fn a_whole_response_completes_the_turn() {
    let server = MockServer::start(vec![Round::text("all at once").with_usage(7, 3)]).await;
    let ai = runtime(&server, "non-streaming").await;
    let shown = Arc::new(Mutex::new(Vec::new()));
    let events = Arc::new(Mutex::new(Vec::new()));

    let (tokens, started, ended) = (shown.clone(), events.clone(), events.clone());
    let turn = ai
        .prompt("go")
        .on_start(move |_context| started.lock().unwrap().push("start"))
        .on_token(move |token: &str| tokens.lock().unwrap().push(token.to_string()))
        .on_end(move |_context, _reason| ended.lock().unwrap().push("end"))
        .collect();
    let response = timeout(PATIENCE, turn)
        .await
        .expect("a provider that does not stream must not hang the turn")
        .expect("the turn");

    assert_eq!(server.requests()[0]["stream"], json!(false));
    assert_eq!(response.text, "all at once");
    assert_eq!(response.token_count, 0, "nothing was streamed");
    assert_eq!(response.usage.input_tokens, 7);
    assert_eq!(*events.lock().unwrap(), ["start", "end"]);
    assert_eq!(
        *shown.lock().unwrap(),
        ["all at once"],
        "whoever displays the answer as it arrives still has to see it"
    );
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_whole_response_can_call_tools() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "look", json!({"at": "it"})),
        Round::text("seen"),
    ])
    .await;
    let ai = runtime(&server, "non-streaming-tools").await;

    let turn = ai
        .prompt("go")
        .tool(
            "look",
            "Looks",
            json!({"type": "object"}),
            |args| async move { Ok(args) },
        )
        .collect();
    let response = timeout(PATIENCE, turn)
        .await
        .expect("the turn must not hang")
        .expect("the turn");

    assert_eq!(response.text, "seen");
    assert_eq!(response.tool_calls.len(), 1);
    assert_eq!(server.request_count(), 2);
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_failed_request_fails_the_turn() {
    let server = MockServer::start(vec![Round::server_error()]).await;
    let ai = runtime(&server, "non-streaming-failure").await;

    let outcome = timeout(PATIENCE, ai.prompt("go").collect())
        .await
        .expect("a failed request must not hang the turn");

    assert!(outcome.is_err(), "{outcome:?}");
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_streamed_answer_is_not_delivered_twice() {
    // A streaming provider follows its tokens with the same answer in one
    // piece, which is all a provider that does not stream ever sends.
    let server = MockServer::start(vec![Round::text("once"), Round::text("again")]).await;
    let ai = runtime_pointed_at(&server, "streaming-copy").await;

    for expected in ["once", "again"] {
        let shown = Arc::new(Mutex::new(Vec::new()));
        let tokens = shown.clone();
        let response = ai
            .prompt("go")
            .on_token(move |token: &str| tokens.lock().unwrap().push(token.to_string()))
            .collect()
            .await
            .expect("the turn");
        assert_eq!(response.text, expected);
        assert_eq!(*shown.lock().unwrap(), [expected]);
    }
    ai.shutdown().await.expect("shutdown");
}
