//! A model's reasoning goes back to an OpenAI-compatible provider that is
//! set to get it, for as long as a chat is open, and to nobody else.

mod mock_llm;

use acton_ai::prelude::*;
use mock_llm::{MockServer, Round};
use serde_json::{json, Value};

async fn launch(name: &str, toml: String) -> ActonAI {
    let config = acton_ai::config::from_str(&toml).expect("the configuration parses");
    ActonAI::builder()
        .app_name(name)
        .apply_config(config)
        .expect("the providers are valid")
        .launch()
        .await
        .expect("the runtime launches")
}

fn provider(name: &str, server: &MockServer, more: &str) -> String {
    format!(
        "[providers.{name}]\ntype = \"openai-compatible\"\nbase_url = \"{}\"\nmodel = \"{name}\"\n{more}\n",
        server.base_url()
    )
}

async fn chat(ai: &ActonAI, history: Vec<Message>) -> Conversation {
    let look = ToolDefinition {
        name: "look".to_string(),
        description: "For this test".to_string(),
        input_schema: json!({"type": "object", "properties": {}}),
        idempotent: false,
        parallel: false,
    };
    ai.conversation()
        .restore(history)
        .keep_tool_rounds(true)
        .with_tool(look, |_args| async { Ok(json!("seen")) })
        .expect("the name is free")
        .build()
        .await
}

/// The reasoning field of each assistant message of a request.
fn sent_back(request: &Value) -> Vec<Option<&str>> {
    request["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .filter(|message| message["role"] == "assistant")
        .map(|message| message.get("reasoning_content").and_then(Value::as_str))
        .collect()
}

#[tokio::test]
async fn reasoning_stays_with_an_open_chat_and_is_recorded_as_it_was_sent() {
    for streaming in [true, false] {
        let server = MockServer::start(vec![
            Round::tool_call("call-1", "look", json!({})).with_reasoning("I should look", 3),
            Round::text("one").with_reasoning("I have looked", 3),
            Round::text("two").with_reasoning("easy", 1),
            Round::text("three"),
        ])
        .await;
        let mut config = acton_ai::config::from_str(&provider(
            "thinker",
            &server,
            "reasoning_field = \"reasoning_content\"",
        ))
        .unwrap()
        .providers["thinker"]
            .to_provider_config();
        config.streaming = streaming;
        let ai = ActonAI::builder()
            .app_name("reasoning-open-chat")
            .provider(config)
            .launch()
            .await
            .unwrap();
        let conversation = chat(&ai, Vec::new()).await;

        conversation.send("first").await.unwrap();
        let recorder = ai.record_run().await;
        conversation
            .send_with("second", TurnOptions::new().record(&recorder))
            .await
            .unwrap();
        let record = recorder.finish().await.unwrap();

        let requests = server.requests();
        assert_eq!(requests.len(), 3, "streaming: {streaming}");
        assert_eq!(sent_back(&requests[1]), [Some("I should look")]);
        assert_eq!(
            sent_back(&requests[2]),
            [Some("I should look"), Some("I have looked")]
        );

        // The record of the second turn has what its request had.
        let recorded: Vec<String> = record
            .request_messages(0)
            .expect("a round")
            .into_iter()
            .filter_map(|message| Some(message.reasoning_state?.text))
            .collect();
        assert_eq!(recorded, ["I should look", "I have looked"]);

        // A chat that is saved and opened again has the words and not the
        // reasoning. Its first request is still one the provider takes.
        let reopened: Vec<Message> = conversation
            .history()
            .into_iter()
            .map(|mut message| {
                message.reasoning_state = None;
                message
            })
            .collect();
        chat(&ai, reopened).await.send("third").await.unwrap();
        assert_eq!(
            sent_back(&server.requests()[3]),
            [Some(""), Some(""), Some("")]
        );
        ai.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn reasoning_does_not_follow_a_chat_to_another_provider() {
    let thinker = MockServer::start(vec![
        Round::text("one").with_reasoning("only for the thinker", 3),
        Round::text("three"),
    ])
    .await;
    let other = MockServer::start(vec![Round::text("two").with_reasoning("other", 1)]).await;
    let toml = format!(
        "default_provider = \"thinker\"\n{}{}",
        provider(
            "thinker",
            &thinker,
            "reasoning_field = \"reasoning_content\""
        ),
        provider("other", &other, "")
    );
    let ai = launch("reasoning-other-provider", toml).await;
    let conversation = chat(&ai, Vec::new()).await;
    conversation.send("first").await.unwrap();
    conversation.set_provider("other").await.unwrap();
    let recorder = ai.record_run().await;
    conversation
        .send_with("second", TurnOptions::new().record(&recorder))
        .await
        .unwrap();
    let record = serde_json::to_string(&recorder.finish().await.unwrap()).unwrap();
    // Neither the request nor its record has it.
    assert_eq!(sent_back(&other.requests()[0]), [None]);
    assert!(!record.contains("only for the thinker"), "{record}");

    // Back with the first, its own reasoning is there again.
    conversation.set_provider("thinker").await.unwrap();
    conversation.send("third").await.unwrap();
    assert_eq!(
        sent_back(&thinker.requests()[1]),
        [Some("only for the thinker"), Some("")]
    );
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_record_holds_what_the_fallback_model_was_sent() {
    // The second request is refused for a rate limit and goes to the
    // fallback model, and so does the third.
    let server = MockServer::start(vec![
        Round::tool_call("call-1", "look", json!({})).with_reasoning("from the main model", 3),
        Round::rate_limited(60),
        Round::tool_call("call-2", "look", json!({})).with_reasoning("from the fallback", 3),
        Round::text("done"),
    ])
    .await;
    let ai = launch(
        "reasoning-fallback",
        provider(
            "main",
            &server,
            "reasoning_field = \"reasoning_content\"\nfallback_model = \"cheap\"",
        ),
    )
    .await;

    let look = ToolDefinition {
        name: "look".to_string(),
        description: "For this test".to_string(),
        input_schema: json!({"type": "object", "properties": {}}),
        idempotent: false,
        parallel: false,
    };
    let recorder = ai.record_run().await;
    ai.prompt("go")
        .with_tool(look, |_args| async { Ok(json!("seen")) })
        .record(&recorder)
        .collect()
        .await
        .expect("an answer");
    let record = recorder.finish().await.expect("a record");

    let models: Vec<_> = record.rounds.iter().map(|round| &*round.model).collect();
    assert_eq!(models, ["main", "cheap", "cheap"]);

    let sent = server.requests();
    assert_eq!(sent[1]["model"], "main", "refused");
    // The refused try is not a request of its own in the record.
    let served = [&sent[0], &sent[2], &sent[3]];
    for (index, request) in served.into_iter().enumerate() {
        let recorded: Vec<_> = record
            .request_messages(index)
            .expect("the request is recorded")
            .into_iter()
            .filter(|message| message.role == MessageRole::Assistant)
            .map(|message| message.reasoning_state.map(|state| state.text))
            .collect();
        // A field with nothing in it stands for reasoning that is missing.
        let sent: Vec<_> = sent_back(request)
            .into_iter()
            .map(|text| {
                text.filter(|text| !text.is_empty())
                    .map(ToString::to_string)
            })
            .collect();
        assert_eq!(recorded, sent, "request {index}");
    }
    assert_eq!(
        sent_back(&sent[3])[1],
        Some("from the fallback"),
        "the fallback model gets back what it wrote itself"
    );
    assert_eq!(record.messages.len(), 6, "the whole conversation is there");
}

#[tokio::test]
async fn a_request_that_comes_back_to_the_main_model_is_recorded_as_that_model_got_it() {
    // The second request goes to the main model, to the fallback, and to the
    // main model again, because the fallback's limit is over at once.
    let server = MockServer::start(vec![
        Round::tool_call("call-1", "look", json!({})).with_reasoning("from the main model", 3),
        Round::rate_limited(60),
        Round::rate_limited(0),
        Round::text("done"),
    ])
    .await;
    let ai = launch(
        "reasoning-fallback-and-back",
        provider(
            "main",
            &server,
            "reasoning_field = \"reasoning_content\"\nfallback_model = \"cheap\"",
        ),
    )
    .await;

    let conversation = chat(&ai, Vec::new()).await;
    let recorder = ai.record_run().await;
    conversation
        .send_with("go", TurnOptions::new().record(&recorder))
        .await
        .expect("an answer");
    let record = recorder.finish().await.expect("a record");

    assert_eq!(server.models_requested(), ["main", "main", "cheap", "main"]);
    assert_eq!(
        sent_back(&server.requests()[3]),
        [Some("from the main model")]
    );
    assert_eq!(record.rounds[1].model, "main");
    let recorded: Vec<_> = record
        .request_messages(1)
        .expect("the request is recorded")
        .into_iter()
        .filter_map(|message| Some(message.reasoning_state?.text))
        .collect();
    assert_eq!(recorded, ["from the main model"]);
}

#[tokio::test]
async fn a_record_names_the_model_while_the_request_is_still_running() {
    let server = MockServer::start(vec![
        Round::text_by_word(&"word ".repeat(400)).paced(std::time::Duration::from_millis(50))
    ])
    .await;
    let ai = launch("record-running", provider("main", &server, "")).await;

    let recorder = ai.record_run().await;
    let (asking, noting) = (ai.clone(), recorder.clone());
    let turn = tokio::spawn(async move { asking.prompt("go").record(&noting).collect().await });
    // The provider says where the request goes before it sends it, and the
    // turn passes that on.
    let named = async {
        loop {
            let record = recorder.snapshot().await.expect("a record");
            if record
                .rounds
                .first()
                .is_some_and(|round| !round.model.is_empty())
            {
                break record;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    };
    let record = tokio::time::timeout(std::time::Duration::from_secs(10), named)
        .await
        .expect("the record names the model");
    assert_eq!(record.rounds[0].model, "main");
    assert_eq!(record.rounds[0].stop_reason, None, "still running");
    turn.abort();
    let _ = turn.await;
}
