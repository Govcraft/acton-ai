//! What a front end can show of a turn, taken from the turn's record.
//!
//! Everything here goes through the public interface, as another app would:
//! two conversations of one runtime run at the same time, each records its
//! own turn, and the receipt, the setup and the context figures are read
//! from the two records.

use acton_ai::accounting::PlanUse;
use acton_ai::prelude::*;
use acton_ai::record::{ContextFigures, RunRecord, Setup, SetupPart, TurnReceipt};
use serde_json::json;
use std::collections::BTreeMap;

/// Calls `echo` when the last message is the user's, and answers when it
/// is the tool's result. It keeps no state, so two conversations can ask it
/// at once.
#[derive(Debug)]
struct EchoOnce;

#[async_trait]
impl LLMClient for EchoOnce {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        let usage = Usage {
            input_tokens: 10,
            output_tokens: 5,
            ..Usage::default()
        };
        let said = request.messages.last().expect("a request has a message");
        let reply = match said.role {
            MessageRole::User => {
                LLMClientResponse::new("", StopReason::ToolUse).with_tool_calls(vec![ToolCall {
                    id: format!("call for {}", said.content),
                    name: "echo".to_string(),
                    arguments: json!({ "value": said.content }),
                }])
            }
            _ => LLMClientResponse::new("done", StopReason::EndTurn),
        };
        Ok(reply.with_usage(usage))
    }

    fn provider_name(&self) -> &'static str {
        "scripted"
    }
}

async fn runtime(app: &str) -> ActonAI {
    ActonAI::builder()
        .app_name(app)
        .provider_client(
            "mine",
            ProviderConfig::custom("scripted-model"),
            std::sync::Arc::new(EchoOnce),
        )
        .with_tool(
            ToolDefinition::new(
                "echo",
                "Returns its input.",
                json!({
                    "type": "object",
                    "properties": { "value": { "type": "string" } }
                }),
            ),
            |arguments| async move { Ok(arguments) },
        )
        .launch()
        .await
        .expect("the runtime launches")
}

/// One recorded turn of a new conversation with this system prompt.
async fn turn(ai: &ActonAI, system: &str, content: &str) -> (TurnId, RunRecord) {
    let conversation = ai.conversation().system(system).build().await;
    let recorder = ai.record_run().await;
    let turn = TurnId::new();
    conversation
        .send_with(
            content,
            TurnOptions::new().record(&recorder).turn_id(turn.clone()),
        )
        .await
        .expect("the turn completes");
    let record = recorder.finish().await.expect("the recorder answers");
    (turn, record)
}

#[tokio::test]
async fn two_conversations_at_once_each_have_a_receipt_of_their_own() {
    let ai = runtime("turn-receipts-two").await;
    let (first, second) = tokio::join!(
        turn(&ai, "You are brief.", "one"),
        turn(&ai, "You are thorough.", "two"),
    );

    for ((turn, record), content) in [(&first, "one"), (&second, "two")] {
        let receipt = TurnReceipt::of(turn, record);
        assert_eq!(receipt.turn, *turn);
        assert_eq!(receipt.requests, 2);
        assert_eq!(receipt.usage.input_tokens, 20);
        assert_eq!(receipt.usage.output_tokens, 10);
        // The provider has no price, so no cost is claimed.
        assert_eq!(receipt.cost_microusd, None);

        assert_eq!(receipt.answered_by.len(), 1);
        assert_eq!(receipt.answered_by[0].model, "scripted-model");
        assert_eq!(receipt.answered_by[0].provider, "mine");

        assert_eq!(receipt.calls.len(), 1);
        assert_eq!(receipt.calls[0].id, record.tool_calls[0].id);
        assert_eq!(record.tool_calls[0].arguments, json!({ "value": content }));
        assert_eq!(receipt.calls[0].name, "echo");
        assert!(receipt.calls[0].ran);
        assert!(receipt.sources.is_empty());

        // The last request held the prompt, the question, the call and
        // its result.
        let context = ContextFigures::of(turn, record).expect("the turn asked a model");
        assert_eq!(context.turn, *turn);
        assert_eq!(context.request, 2);
        assert_eq!(context.carried.instructions.count, 1);
        assert_eq!(context.carried.tool_results.count, 1);
        assert_eq!(context.carried.counted, Some(10));
        assert_eq!(context.summary, None);
    }

    // They differ in one thing, and the setups say which.
    let (one, two) = (Setup::of_record(&first.1), Setup::of_record(&second.1));
    assert_eq!(TurnReceipt::of(&first.0, &first.1).setups, one);
    assert_ne!(one[0].id(), two[0].id());
    assert_eq!(two[0].changed_since(&one[0]), [SetupPart::SystemPrompt]);
    assert_eq!(SetupPart::SystemPrompt.to_string(), "system prompt");
    assert_eq!(one[0].provider(), "mine");
    assert_eq!(one[0].part(SetupPart::Model), Some("scripted-model"));
}

#[tokio::test]
async fn the_same_setup_keeps_its_code_from_turn_to_turn_and_through_json() {
    let ai = runtime("turn-receipts-same").await;
    let (_, first) = turn(&ai, "You are brief.", "one").await;
    let (_, second) = turn(&ai, "You are brief.", "something else").await;
    let setups = Setup::of_record(&first);
    assert_eq!(setups, Setup::of_record(&second));

    let stored = serde_json::to_string(&first).expect("a record is JSON");
    let read: RunRecord = serde_json::from_str(&stored).expect("and reads back");
    assert_eq!(Setup::of_record(&read), setups);
}

#[tokio::test]
async fn a_provider_that_is_no_plan_is_never_counted_as_one() {
    let ai = runtime("turn-receipts-plan").await;
    let (turn, record) = turn(&ai, "You are brief.", "one").await;
    let receipt = TurnReceipt::of(&turn, &record);

    let plans = ai
        .provider_names()
        .filter(|name| ai.uses_chatgpt_plan(name))
        .collect::<Vec<_>>();
    let usage = ai.usage().await.expect("the books are open");
    let none: BTreeMap<String, PlanUse> = usage.plan_use(plans.iter().map(String::as_str));
    assert!(none.is_empty());
    assert_eq!(receipt.on_plan(&none), None);

    // Were it one, its tokens would stand where a cost does.
    let plan = receipt
        .on_plan(&usage.plan_use(["mine"]))
        .expect("the only provider that answered");
    assert_eq!(plan.used_tokens, 30);
    assert_eq!(plan.cap_tokens, None);
    assert!(!plan.at_cap());
}
