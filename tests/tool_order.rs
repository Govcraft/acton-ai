//! The tools reach the model in the same order on every run.
//!
//! A model reads its tool list as part of the prompt, so two runs that offer
//! the same tools in a different order are two different prompts: a fixed
//! seed no longer reproduces a run, and a provider's prompt cache misses.
//! These drive the real stack against the scripted server in [`mock_llm`] and
//! assert on the request that travelled the wire.

mod mock_llm;

use acton_ai::prelude::*;
use mock_llm::{MockServer, Round};
use serde_json::Value;

/// The names of the tools one request offered, in the order it offered them.
fn tools_offered(request: &Value) -> Vec<String> {
    request["tools"]
        .as_array()
        .expect("the request offers tools")
        .iter()
        .map(|tool| {
            tool["function"]["name"]
                .as_str()
                .expect("every tool is named")
                .to_string()
        })
        .collect()
}

/// Launches a fresh runtime with every built-in tool and reports the tools
/// its first request offered.
async fn tools_of_a_fresh_runtime(app_name: &str) -> Vec<String> {
    let server = MockServer::start(vec![Round::text("done")]).await;
    let ai = ActonAI::builder()
        .app_name(app_name)
        .provider(ProviderConfig::openai_compatible(
            server.base_url().to_string(),
            "mock-model",
        ))
        .with_builtins()
        .launch()
        .await
        .expect("launching the runtime must succeed");

    ai.prompt("hello")
        .collect()
        .await
        .expect("the turn completes");

    let requests = server.requests();
    ai.shutdown().await.expect("the runtime shuts down");
    tools_offered(&requests[0])
}

#[tokio::test]
async fn builtin_tools_are_offered_in_name_order() {
    let offered = tools_of_a_fresh_runtime("tool-order-sorted").await;

    let mut sorted = offered.clone();
    sorted.sort();
    assert_eq!(offered, sorted, "tools must be offered in name order");
    assert!(
        offered.len() > 5,
        "every built-in tool is offered: {offered:?}"
    );
}

#[tokio::test]
async fn two_runtimes_offer_the_same_tools_in_the_same_order() {
    let first = tools_of_a_fresh_runtime("tool-order-first").await;
    let second = tools_of_a_fresh_runtime("tool-order-second").await;

    assert_eq!(first, second);
}
