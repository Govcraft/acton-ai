//! Checks a model proposes for test cases, as an application asks for them.
//!
//! Under test here: several conversations wait for a suggestion at once,
//! each is answered with its own, one can be skipped without touching the
//! others, and nobody is left waiting when the actor stops.
//!
//! Nothing sleeps. The model says when it was asked and waits to be let go.

use std::sync::Arc;

use acton_ai::case::suggest::{
    About, SkipSuggestion, Suggest, SuggestionErrorKind, SuggestionOutcome, Suggestions,
};
use acton_ai::case::{Expect, Speaker};
use acton_ai::prelude::*;
use serde_json::json;
use tokio::sync::{mpsc, Semaphore};

/// A model that says what it was asked and answers when it is let go, with
/// a check for the number in the question.
#[derive(Debug)]
struct Checker {
    name: &'static str,
    asked: mpsc::UnboundedSender<(&'static str, String)>,
    go: Arc<Semaphore>,
}

#[async_trait]
impl LLMClient for Checker {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        assert!(
            request.tools.is_none_or(<[_]>::is_empty),
            "a suggestion is offered no tools"
        );
        let said = request.messages.last().expect("a message");
        let question = said.content.to_string();
        let _ = self.asked.send((self.name, question.clone()));
        let _go = self.go.acquire().await.expect("the test holds it open");
        let text = if question.contains("nothing") {
            "I cannot tell.".to_string()
        } else {
            let number: String = question
                .chars()
                .filter(char::is_ascii_digit)
                .take(2)
                .collect();
            format!(r#"{{"id": "Has {number}", "expect": {{"contains": "{number}"}}}}"#)
        };
        Ok(LLMClientResponse::new(text, StopReason::EndTurn))
    }

    fn provider_name(&self) -> &'static str {
        self.name
    }
}

struct Models {
    ai: ActonAI,
    asked: mpsc::UnboundedReceiver<(&'static str, String)>,
    go: Arc<Semaphore>,
}

/// A runtime with two providers, whose models wait to be let go.
async fn models() -> Models {
    let (says, asked) = mpsc::unbounded_channel();
    let go = Arc::new(Semaphore::new(0));
    let model = |name| {
        Arc::new(Checker {
            name,
            asked: says.clone(),
            go: Arc::clone(&go),
        })
    };
    let ai = ActonAI::builder()
        .app_name("suggestions")
        .provider_client("first", ProviderConfig::custom("one"), model("first"))
        .provider_client("second", ProviderConfig::custom("two"), model("second"))
        .default_provider("first")
        .launch()
        .await
        .expect("the runtime launches");
    Models { ai, asked, go }
}

fn answered(input: &str, answer: &str) -> About {
    let mut about = About::new(input);
    about.answer = Some(answer.to_string());
    about
}

#[tokio::test]
async fn two_conversations_wait_at_once_and_each_hears_its_own() {
    let Models { ai, mut asked, go } = models().await;
    let suggestions = Suggestions::start(&ai).await;
    let (one, other) = (ConversationId::new(), ConversationId::new());

    let first = Suggest::new(one.clone(), answered("How many lines?", "15 lines."));
    let second =
        Suggest::new(other.clone(), answered("How many words?", "42 words.")).of_provider("second");
    let ids = (first.turn.clone(), second.turn.clone());
    let waiting = tokio::spawn({
        let suggestions = suggestions.clone();
        async move { tokio::join!(suggestions.ask(first), suggestions.ask(second)) }
    });

    // Both models were asked before either answered.
    let mut seen = vec![
        asked.recv().await.expect("asked").0,
        asked.recv().await.expect("asked").0,
    ];
    seen.sort_unstable();
    assert_eq!(seen, ["first", "second"]);
    go.add_permits(2);

    let (first, second) = waiting.await.expect("the task ends");
    let (first, second) = (first.expect("answered"), second.expect("answered"));
    assert_eq!((first.conversation, first.turn), (one, ids.0));
    assert_eq!((second.conversation, second.turn), (other, ids.1));
    for (outcome, id, number) in [
        (first.outcome, "has-15", "15"),
        (second.outcome, "has-42", "42"),
    ] {
        let SuggestionOutcome::Check(check) = outcome else {
            panic!("no check: {outcome:?}");
        };
        assert_eq!(check.id.as_deref(), Some(id));
        let expect = Expect::from_json(&json!({ "contains": number })).expect("a check");
        assert_eq!(check.expect, expect);
    }
    ai.shutdown().await.expect("it stops");
}

#[tokio::test]
async fn skipping_one_leaves_the_other() {
    let Models { ai, mut asked, go } = models().await;
    let suggestions = Suggestions::start(&ai).await;
    let skipped = Suggest::new(ConversationId::new(), About::new("How many lines?"));
    let kept = Suggest::new(ConversationId::new(), answered("How many words?", "42"));
    let turn = skipped.turn.clone();

    let kept = tokio::spawn({
        let suggestions = suggestions.clone();
        async move { suggestions.ask(kept).await }
    });
    asked.recv().await.expect("asked");
    let (outcome, ()) = tokio::join!(suggestions.ask(skipped), async {
        asked.recv().await.expect("asked");
        suggestions.send(SkipSuggestion::new(turn)).await;
    });
    assert_eq!(
        outcome.expect("answered").outcome,
        SuggestionOutcome::Skipped
    );

    go.add_permits(1);
    let kept = kept.await.expect("the task ends").expect("answered");
    assert!(
        matches!(kept.outcome, SuggestionOutcome::Check(_)),
        "{kept:?}"
    );
    ai.shutdown().await.expect("it stops");
}

#[tokio::test]
async fn a_stopped_actor_leaves_nobody_waiting() {
    let Models { ai, mut asked, .. } = models().await;
    let suggestions = Suggestions::start(&ai).await;
    let suggest = Suggest::new(ConversationId::new(), About::new("How many lines?"));

    let (suggested, ()) = tokio::join!(suggestions.ask(suggest), async {
        asked.recv().await.expect("asked");
        suggestions.stop().await.expect("it stops");
    });

    assert_eq!(
        suggested.expect("answered").outcome,
        SuggestionOutcome::Skipped
    );
    ai.shutdown().await.expect("it stops");
}

#[tokio::test]
async fn an_answer_without_a_check_says_so_as_data() {
    let Models { ai, go, .. } = models().await;
    go.add_permits(1);
    let suggestions = Suggestions::start(&ai).await;

    let suggested = suggestions
        .ask(Suggest::new(
            ConversationId::new(),
            About::new("nothing to check"),
        ))
        .await
        .expect("answered");

    let SuggestionOutcome::Failed(error) = suggested.outcome else {
        panic!("{:?}", suggested.outcome);
    };
    assert_eq!(error.kind, SuggestionErrorKind::NoJson);
    ai.shutdown().await.expect("it stops");
}

#[tokio::test]
async fn a_recorded_turn_is_asked_about_where_it_was_answered() {
    let Models { ai, mut asked, go } = models().await;
    go.add_permits(2);
    let recorder = ai.record_run().await;
    ai.continue_with(vec![
        Message::user("Count the lines."),
        Message::assistant("15 lines."),
        Message::user("And the 42 comments?"),
    ])
    .provider("second")
    .record(&recorder)
    .collect()
    .await
    .expect("it answers");
    let mut record = recorder.finish().await.expect("a record");
    asked.recv().await.expect("asked");

    let conversation = ConversationId::new();
    let suggest = Suggest::of(conversation.clone(), &record).expect("a turn");
    assert_eq!(suggest.provider.as_deref(), Some("second"));
    assert_eq!(suggest.about.input, "And the 42 comments?");
    assert_eq!(suggest.about.earlier.len(), 2);
    assert_eq!(suggest.about.earlier[1].role, Speaker::Assistant);
    assert!(suggest.about.answer.is_some());

    let suggestions = Suggestions::start(&ai).await;
    suggestions.ask(suggest).await.expect("answered");
    let (provider, question) = asked.recv().await.expect("asked");
    assert_eq!(provider, "second");
    assert!(question.contains("assistant: 15 lines."), "{question}");
    assert!(question.contains("And the 42 comments?"), "{question}");

    // A provider this runtime does not have cannot be asked.
    record.rounds[0].provider = "gone".to_string();
    go.add_permits(1);
    let suggest = Suggest::of(conversation, &record).expect("a turn");
    suggestions.ask(suggest).await.expect("answered");
    assert_eq!(asked.recv().await.expect("asked").0, "first");
    ai.shutdown().await.expect("it stops");
}
