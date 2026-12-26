//! Cases made from recorded turns, as an application makes them.
//!
//! Everything here goes through the public interface: two conversations of
//! one runtime are recorded side by side, a turn of each becomes a case, a
//! check is held against what the turn answered, and both cases go into
//! one dataset.

use std::sync::Arc;

use acton_ai::case::{
    Case, CaseErrorKind, CaseOptions, CheckFailure, Dataset, Expect, Observed, Said, Speaker,
    TakenId,
};
use acton_ai::prelude::*;
use acton_ai::record::{
    KeepConversation, RecordsConfig, RunRecord, TurnBegan, TurnEnding, TurnOver, TurnRecords,
};
use serde_json::json;

/// Asks for a command and then says how many lines there are, which is how
/// many messages it was sent.
#[derive(Debug)]
struct Counter;

#[async_trait]
impl LLMClient for Counter {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        let said = request.messages.last().expect("a request has a message");
        Ok(match said.role {
            MessageRole::User if said.content.to_string().contains("run") => {
                LLMClientResponse::new("", StopReason::ToolUse).with_tool_calls(vec![ToolCall {
                    id: "call".to_string(),
                    name: "bash".to_string(),
                    arguments: json!({}),
                }])
            }
            _ => LLMClientResponse::new("15 lines.", StopReason::EndTurn),
        })
    }

    fn provider_name(&self) -> &'static str {
        "scripted"
    }
}

async fn runtime() -> ActonAI {
    ActonAI::builder()
        .app_name("cases")
        .provider_client(
            "mine",
            ProviderConfig::custom("scripted-model"),
            Arc::new(Counter),
        )
        .with_tool(
            ToolDefinition::new("bash", "Runs a command.", json!({ "type": "object" })),
            |_| async move { Ok(json!("15")) },
        )
        .launch()
        .await
        .expect("the runtime launches")
}

/// One recorded turn.
async fn turn(records: &ActorHandle, chat: &Conversation, text: &str) -> Arc<RunRecord> {
    let turn = TurnId::new();
    let began = records
        .ask(TurnBegan::new(chat.id().clone(), turn.clone(), text))
        .await
        .expect("answered");
    let options = TurnOptions::new()
        .turn_id(turn.clone())
        .record(&began.recorder.expect("a recorder"));
    let response = chat.send_with(text, options).await.expect("it answers");
    let over = TurnOver::new(chat.id().clone(), turn, TurnEnding::answered(&response));
    let recorded = records.ask(over).await.expect("answered");
    recorded.result.expect("a record").record
}

fn checks(checks: serde_json::Value) -> Expect {
    Expect::from_json(&checks).expect("the checks read")
}

#[tokio::test]
async fn a_turn_of_each_of_two_conversations_becomes_a_case_of_one_dataset() {
    let folder = tempfile::tempdir().expect("a folder");
    let ai = runtime().await;
    let records = TurnRecords::start(&ai, RecordsConfig::new(folder.path().join("records"))).await;
    let system = "Internal note: be brief.";
    let one = ai.conversation().system(system).build().await;
    let two = ai.conversation().system(system).build().await;
    for chat in [&one, &two] {
        records
            .ask(KeepConversation::new(chat.id().clone(), "work"))
            .await
            .expect("answered");
    }

    tokio::join!(
        turn(&records, &one, "Count the lines of a.rs."),
        turn(&records, &two, "Count the lines of b.rs."),
    );
    let (one, two) = tokio::join!(
        turn(
            &records,
            &one,
            "And the comments? Authorization: Bearer abc123def456ghi789"
        ),
        turn(&records, &two, "Now run the tests."),
    );

    // The check is held against the turn before the case is kept.
    let expect = checks(json!({ "contains": "3 comments", "tools_not_called": "bash" }));
    assert_eq!(
        expect.failures(&Observed::of(&one)),
        [CheckFailure::Missing("3 comments".to_string())]
    );
    assert_eq!(
        checks(json!({ "equals": "15 lines.", "tools_called": "bash" }))
            .failures(&Observed::of(&two)),
        []
    );

    let options = CaseOptions::new().without_secrets(ai.secrets().await);
    let first = Case::from_record(&one, options.clone().named("comments").checking(expect))
        .expect("a case of the first chat");
    let second = Case::from_record(&two, options).expect("a case of the second chat");

    // Each has its own conversation, and nothing of the setup.
    let said = |text: &str| {
        [
            Said::new(Speaker::User, text),
            Said::new(Speaker::Assistant, "15 lines."),
        ]
    };
    assert_eq!(first.case.history, said("Count the lines of a.rs."));
    assert_eq!(second.case.history, said("Count the lines of b.rs."));
    assert_eq!(first.origin.job, "chat");
    assert_eq!(first.origin.model.as_deref(), Some("scripted-model"));
    assert_eq!(first.removed, 1);
    assert!(first.asks_first.is_empty());
    assert_eq!(second.asks_first, ["bash"]);

    let dataset = folder.path().join("cases.jsonl");
    let kept = Dataset::keep(&dataset, &first, TakenId::Number).expect("it is kept");
    assert_eq!((kept.id.as_str(), kept.cases), ("comments", 1));
    let kept = Dataset::keep(&dataset, &second, TakenId::Number).expect("it is kept");
    assert_eq!((&kept.id, kept.cases), (&second.origin.from_run, 2));

    let text = std::fs::read_to_string(&dataset).expect("the dataset is there");
    for left_behind in ["Internal note", "abc123def456ghi789"] {
        assert!(!text.contains(left_behind), "{text}");
    }
    let read = Dataset::parse(&text).expect("it reads back").cases;
    assert_eq!(read, [first.case, second.case]);

    ai.shutdown().await.expect("it stops");
}

#[tokio::test]
async fn a_taken_name_gets_a_number_or_is_refused_and_a_broken_file_is_left_alone() {
    let folder = tempfile::tempdir().expect("a folder");
    let dataset = folder.path().join("cases.jsonl");
    let record = json!({
        "meta": { "id": "turn_1", "job": "support", "input": { "stdin": "Where is it?" } }
    });
    let made = Case::from_json(&record, CaseOptions::new().named("refund")).expect("a case");

    let keep = |taken| Dataset::keep(&dataset, &made, taken);
    assert_eq!(keep(TakenId::Refuse).expect("it is free").id, "refund");
    assert_eq!(keep(TakenId::Number).expect("it is kept").id, "refund-2");
    let refused = keep(TakenId::Refuse).expect_err("the name is taken");
    assert_eq!(refused.line, Some(3));
    assert_eq!(
        refused.kind,
        CaseErrorKind::IdTaken {
            id: "refund".to_string()
        }
    );

    std::fs::write(&dataset, "not a dataset").expect("written");
    let refused = keep(TakenId::Number).expect_err("it cannot be added to");
    assert_eq!(refused.line, Some(1));
    assert!(matches!(refused.kind, CaseErrorKind::NotJson { .. }));
    assert_eq!(
        std::fs::read_to_string(&dataset).expect("readable"),
        "not a dataset"
    );
}
