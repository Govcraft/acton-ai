//! The examples from the testing guide, `docs/src/app/docs/testing/page.md`.
//!
//! They use `acton-ai-testkit` the way a downstream crate does. Keep the two
//! files the same, so the guide never shows a test that does not pass.

use acton_ai::prelude::*;
use acton_ai_testkit::{tool_named, tool_results, MockServer, Round};
use serde_json::json;

/// The agent under test. Production passes a real provider; tests pass the
/// scripted one.
async fn weather_agent(provider: ProviderConfig) -> Result<ActonAI, ActonAIError> {
    let weather = ToolDefinition::new(
        "weather",
        "Gets the current weather for a city",
        json!({
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        }),
    );
    ActonAI::builder()
        .app_name("weather")
        .provider(provider)
        .with_tool(weather, |args| async move {
            Ok(json!({"city": args["city"], "sky": "sunny"}))
        })
        .launch()
        .await
}

fn scripted(server: &MockServer) -> ProviderConfig {
    ProviderConfig::openai_compatible(server.base_url(), "test-model")
}

#[tokio::test]
async fn the_agent_looks_up_the_weather_before_it_answers() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "weather", json!({"city": "Paris"})),
        Round::text("It is sunny in Paris."),
    ])
    .await;
    let agent = weather_agent(scripted(&server)).await.unwrap();

    let answer = agent.prompt("Weather in Paris?").collect().await.unwrap();

    assert_eq!(answer.text, "It is sunny in Paris.");
    assert_eq!(answer.tool_calls[0].name, "weather");

    // The model was offered the tool, then told what it returned.
    let requests = server.requests();
    assert!(tool_named(&requests[0], "weather").is_some());
    assert!(tool_results(&requests[1])[0].contains("sunny"));

    // The agent used the whole script and asked for nothing more.
    assert_eq!(server.request_count(), 2);
    agent.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_conversation_sends_its_history() {
    let server = MockServer::start(vec![Round::text("8"), Round::text("16")]).await;
    let agent = weather_agent(scripted(&server)).await.unwrap();
    let chat = agent.conversation().system("Be concise.").build().await;

    chat.send("What is 5 + 3?").await.unwrap();
    chat.send("Now double it.").await.unwrap();

    let second = &server.requests()[1];
    let roles: Vec<_> = second["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|message| message["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, ["system", "user", "assistant", "user"]);
    agent.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_provider_outage_reaches_the_caller() {
    let server = MockServer::start(vec![Round::server_error()]).await;
    let agent = weather_agent(scripted(&server)).await.unwrap();

    let outcome = agent.prompt("Weather in Paris?").collect().await;

    assert!(outcome.is_err());
    agent.shutdown().await.unwrap();
}

/// Not in the guide: the TOML block the kit renders has to survive the real
/// config parser and lead back to the server.
#[tokio::test]
async fn rendered_provider_toml_round_trips_through_the_config_parser() {
    let server = MockServer::start(vec![]).await;

    let toml = server.provider_toml("claude", "sonnet-mock");
    let config = acton_ai::config::from_str(&toml).expect("the rendered TOML must parse");

    let provider = &config.providers["claude"];
    assert_eq!(provider.model, "sonnet-mock");
    assert_eq!(provider.base_url.as_deref(), Some(server.base_url()));
}
