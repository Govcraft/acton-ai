//! A conversation that outgrows its window is summarized once, not on
//! every turn after.
//!
//! The prompt loop summarizes the older part of a history that reaches the
//! compaction threshold, and reports what it did on the response. The
//! conversation owns the history between turns, so it has to take the
//! summary in place of what it covers. When it did not, every turn after the
//! first compaction started from the whole history again, crossed the
//! threshold again and paid for a summary of all of it again, each one
//! longer than the last.
//!
//! Everything is asserted on what the model was sent and on what a stored
//! session reads back as, through the real runtime.
//!
//! # Determinism
//!
//! The model is a client the test supplies. It answers at once, and `send`
//! returns only when its turn is over, so nothing waits on time. The
//! database is in memory.
//!
//! # The arithmetic
//!
//! The estimator prices a message at a quarter of its characters plus four.
//! Each turn adds a question of about 250 tokens and an answer of about 100
//! to a window of 4,000 with nothing held back, so the history reaches the
//! threshold of 3,200 on about the ninth turn, and a summary has well over
//! a quarter of the window to fold.

use acton_ai::memory::persistence::{
    connect, create_conversation, initialize_schema, load_conversation_history,
    load_conversation_messages, save_compaction, save_message,
};
use acton_ai::memory::{
    CompactionConfig, ContextWindow, ContextWindowConfig, PersistenceConfig, TruncationStrategy,
    BRIEFING_CONTINUES, COMPACTION_CONTINUES_PROMPT, COMPACTION_NOTICE, COMPACTION_PROMPT,
};
use acton_ai::prelude::*;
use acton_ai::types::AgentId;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const WINDOW_TOKENS: usize = 4_000;
const TURNS: usize = 30;

/// A model that answers every question with a line that names the question,
/// and writes a short summary when asked for one. It keeps what it was sent.
#[derive(Debug, Default)]
struct Talker {
    /// The text of each summarization request, in order.
    summarized: Mutex<Vec<String>>,
    /// What each other request carried.
    asked: Mutex<Vec<Vec<Message>>>,
    /// Fails, once, the answer that follows this many summaries.
    fails_after: Option<usize>,
    failed: AtomicBool,
}

impl Talker {
    fn summaries(&self) -> Vec<String> {
        self.summarized.lock().unwrap().clone()
    }

    fn asked(&self) -> Vec<Vec<Message>> {
        self.asked.lock().unwrap().clone()
    }
}

fn text_of(messages: &[Message]) -> String {
    messages
        .iter()
        .map(|message| message.content.to_text().into_owned())
        .collect::<Vec<_>>()
        .join("\n")
}

#[async_trait]
impl LLMClient for Talker {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        let text = text_of(request.messages);
        if text.contains(COMPACTION_PROMPT) {
            let mut summarized = self.summarized.lock().unwrap();
            summarized.push(text);
            return Ok(LLMClientResponse::new(
                format!("SUMMARY-{:02}: they talked.", summarized.len()),
                StopReason::EndTurn,
            ));
        }
        self.asked.lock().unwrap().push(request.messages.to_vec());
        let question = request
            .messages
            .last()
            .map(|message| message.content.to_text().into_owned())
            .unwrap_or_default();
        let summaries = self.summarized.lock().unwrap().len();
        if self.fails_after == Some(summaries) && !self.failed.swap(true, Ordering::SeqCst) {
            return Err(LLMError::api_error(500, "the model fell over", None));
        }
        let number = question
            .split_whitespace()
            .next()
            .and_then(|word| word.strip_prefix("ASK-"))
            .unwrap_or("??")
            .to_string();
        Ok(LLMClientResponse::new(
            format!("ANSWER-{number} {}", "reply ".repeat(60)),
            StopReason::EndTurn,
        ))
    }

    fn provider_name(&self) -> &'static str {
        "talker"
    }
}

fn question(turn: usize) -> String {
    format!("ASK-{turn:02} {}", "question ".repeat(110))
}

fn window() -> ContextWindow {
    ContextWindow::new(ContextWindowConfig {
        max_tokens: WINDOW_TOKENS,
        truncation_strategy: TruncationStrategy::KeepSystemAndRecent,
        reserved_for_response: 0,
        tokens_per_char: 0.25,
    })
}

async fn runtime_with(client: Arc<Talker>, app: &str) -> ActonAI {
    ActonAI::builder()
        .app_name(app)
        .provider_client("mine", ProviderConfig::custom("talker-model"), client)
        .context_window(window())
        .compaction(CompactionConfig::default())
        .launch()
        .await
        .expect("a runtime with a supplied client must launch")
}

#[tokio::test]
async fn a_long_conversation_pays_for_each_summary_once() {
    let client = Arc::new(Talker::default());
    let ai = runtime_with(client.clone(), "conversation-compaction").await;
    let conv = ai.conversation().system("You are terse.").build().await;

    let mut compacted_on: Vec<usize> = Vec::new();
    for turn in 1..=TURNS {
        let response = conv.send(question(turn)).await.expect("the turn answers");
        assert!(response.text.starts_with(&format!("ANSWER-{turn:02}")));
        if response.was_compacted() {
            compacted_on.push(turn);
        }
    }

    // It did outgrow the window, more than once.
    let summaries = client.summaries();
    assert!(summaries.len() >= 2, "{} summaries", summaries.len());
    assert_eq!(summaries.len(), compacted_on.len());

    // A turn that follows a summary starts from the summary, so it is under
    // the threshold again and needs none of its own. Every turn after the
    // first summary used to pay for another.
    let first = compacted_on[0];
    assert!(
        compacted_on.windows(2).all(|pair| pair[1] > pair[0] + 1),
        "summaries on back-to-back turns: {compacted_on:?}"
    );
    assert!(
        summaries.len() * 3 <= TURNS - first + 1,
        "{} summaries in the {} turns from the first one: {compacted_on:?}",
        summaries.len(),
        TURNS - first + 1,
    );

    // Nothing is summarized twice: an answer that one summary folded is not
    // in what the next one is asked to fold.
    for turn in 1..=TURNS {
        let marker = format!("ANSWER-{turn:02}");
        let folded = summaries.iter().filter(|s| s.contains(&marker)).count();
        assert!(folded <= 1, "{marker} was summarized {folded} times");
    }
    // And a summary's input does not grow with the conversation.
    let longest = summaries.iter().map(String::len).max().unwrap_or(0);
    assert!(
        window().estimate_string_tokens(&"x".repeat(longest)) <= WINDOW_TOKENS * 2,
        "a summary request of {longest} characters"
    );

    // The history the conversation holds is the summary and what came
    // after it, and it fits the window.
    let history = conv.history();
    assert!(history.len() < TURNS, "{} messages", history.len());
    assert!(history[0].content.to_text().contains(COMPACTION_NOTICE));
    assert!(window().estimate_total_tokens(&history) <= WINDOW_TOKENS);
    // What was asked first is still there, word for word.
    assert!(text_of(&history).contains(question(1).trim()));
    // The last exchange is a message and its answer, as always.
    let last_two = &history[history.len() - 2..];
    assert_eq!(last_two[0], Message::user(question(TURNS)));
    assert!(last_two[1].content.to_text().starts_with("ANSWER-30"));

    // The model was sent the whole of that on the last turn, and no more.
    let last_request = client.asked().pop().expect("a request");
    assert!(!text_of(&last_request).contains("ANSWER-01"));

    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_later_summary_does_not_lose_what_an_earlier_one_held() {
    // The model here writes each summary about what it was just shown and
    // repeats nothing of the summary before it, as a small model does. A
    // later summary used to take the earlier one's place, so all but the
    // last were gone, and with them whatever only they held.
    let client = Arc::new(Talker::default());
    let ai = runtime_with(client.clone(), "conversation-compaction-carried").await;
    let conv = ai.conversation().build().await;

    for turn in 1..=TURNS {
        conv.send(question(turn)).await.expect("the turn answers");
    }
    let requests = client.summaries();
    assert!(requests.len() >= 3, "{} summaries", requests.len());

    // Every summary is still in the conversation, word for word and in the
    // order they were written.
    let history = conv.history();
    let briefing = history[0].content.to_text().into_owned();
    let mut from = 0;
    for nth in 1..=requests.len() {
        let summary = format!("SUMMARY-{nth:02}: they talked.");
        let at = briefing[from..]
            .find(&summary)
            .unwrap_or_else(|| panic!("{summary} is gone from: {briefing}"));
        from += at + summary.len();
    }
    assert_eq!(briefing.matches(COMPACTION_NOTICE).count(), 1);
    assert_eq!(
        briefing.matches(BRIEFING_CONTINUES).count(),
        requests.len() - 1
    );

    // The first summary was asked for as before. Each later one was shown
    // the earlier ones whole and told that they stay.
    assert!(!requests[0].contains(COMPACTION_CONTINUES_PROMPT));
    for (nth, request) in requests.iter().enumerate().skip(1) {
        assert!(request.contains(COMPACTION_CONTINUES_PROMPT), "{nth}");
        for earlier in 1..=nth {
            assert_eq!(
                request
                    .matches(&format!("SUMMARY-{earlier:02}: they talked."))
                    .count(),
                1,
                "request {nth} holds summary {earlier} once"
            );
        }
        // It is handed over as a briefing, not as something the user said.
        assert!(!request.contains(COMPACTION_NOTICE), "{nth}");
    }

    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_session_saved_turn_by_turn_reads_back_as_the_conversation_held_it() {
    let client = Arc::new(Talker::default());
    let ai = runtime_with(client.clone(), "conversation-compaction-resume").await;
    let conv = ai.conversation().build().await;

    let (_db, conn) = connect(&PersistenceConfig::in_memory())
        .await
        .expect("an in-memory database opens");
    initialize_schema(&conn)
        .await
        .expect("the schema is set up");
    let id = create_conversation(&conn, &AgentId::new())
        .await
        .expect("a conversation row");

    // Saved the way a chat saves it: the message, the summaries the turn
    // made, the answer.
    let mut summaries = 0;
    for turn in 1..=TURNS {
        let asked = question(turn);
        let response = conv.send(asked.clone()).await.expect("the turn answers");
        save_message(&conn, &id, &Message::user(asked))
            .await
            .expect("the message is saved");
        for record in &response.compactions {
            save_compaction(&conn, &id, record)
                .await
                .expect("the summary is saved");
            summaries += 1;
        }
        save_message(&conn, &id, &Message::assistant(&response.text))
            .await
            .expect("the answer is saved");

        // At every turn, not only the last: a session can be left anywhere.
        assert_eq!(
            load_conversation_history(&conn, &id).await.expect("loads"),
            conv.history(),
            "after turn {turn}"
        );
    }
    assert!(summaries >= 2, "{summaries} summaries");

    // Nothing was thrown away to get there: the record of what was said
    // holds every message and every summary.
    let everything = load_conversation_messages(&conn, &id).await.expect("loads");
    assert_eq!(everything.len(), 2 * TURNS + summaries);

    // A session that is resumed goes on where it stopped. Its next turn is
    // sent the summary and what followed, and pays for no summary of its own.
    let before = client.summaries().len();
    let resumed = ai
        .conversation()
        .restore(load_conversation_history(&conn, &id).await.expect("loads"))
        .build()
        .await;
    let response = resumed
        .send(question(TURNS + 1))
        .await
        .expect("the resumed turn answers");
    assert!(!response.was_compacted());
    assert_eq!(client.summaries().len(), before);
    let sent = client.asked().pop().expect("a request");
    assert!(text_of(&sent).contains(COMPACTION_NOTICE));
    assert!(!text_of(&sent).contains("ANSWER-01"));

    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_turn_that_fails_after_its_summary_leaves_the_history_whole() {
    // The summary is on the response, and a failed turn has none. So the
    // history stays as it was, with the message that was sent, and the next
    // turn asks for the summary again: that one is paid for twice.
    let client = Arc::new(Talker {
        fails_after: Some(2),
        ..Talker::default()
    });
    let ai = runtime_with(client.clone(), "conversation-compaction-failure").await;
    let conv = ai.conversation().build().await;

    let mut turn = 0;
    let before = loop {
        turn += 1;
        assert!(turn <= TURNS, "no turn failed");
        let mut before = conv.history();
        if conv.send(question(turn)).await.is_err() {
            before.push(Message::user(question(turn)));
            break before;
        }
    };
    assert_eq!(client.summaries().len(), 2, "the failed turn paid for one");
    assert_eq!(conv.history(), before, "it adds only its message");

    // The next turn needs the same summary and pays for it again. From
    // there the conversation goes on as any other.
    let response = conv.send(question(turn + 1)).await.expect("it answers");
    assert!(response.was_compacted());
    assert_eq!(client.summaries().len(), 3);
    let history = conv.history();
    assert!(history[0].content.to_text().contains(COMPACTION_NOTICE));
    assert!(window().estimate_total_tokens(&history) <= WINDOW_TOKENS);
    let response = conv.send(question(turn + 2)).await.expect("it answers");
    assert!(!response.was_compacted());

    ai.shutdown().await.expect("clean shutdown");
}
