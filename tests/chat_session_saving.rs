//! What an open chat has the store keep of its turns: everything once, as
//! the conversation holds it, and without the runtime's keys. Through
//! summaries, tool work, stopped turns and turns that fail.

use std::collections::HashSet;
use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use acton_ai::conversation::Conversation;
use acton_ai::llm::{ClientRequest, LLMClient, LLMClientResponse, LLMError, ProviderConfig};
use acton_ai::memory::{
    note, CompactionConfig, ContextWindow, ContextWindowConfig, InitMemoryStore, LoadConversation,
    LoadConversationHistory, MemoryStore, PersistenceConfig, COMPACTION_NOTICE, COMPACTION_PROMPT,
};
use acton_ai::messages::{Message, MessageRole, StopReason, ToolCall};
use acton_ai::prelude::*;
use acton_ai::session::chat::{Stop, Submit, TryAgain, CLOSE_LIMIT};
use acton_ai::session::open::OpenChat;
use acton_ai::session::row::Question;
use acton_ai::session::sessions::{OpenSession, Session, Sessions};
use acton_ai::session::view::{Retry, View};
use serde_json::json;
use tokio::sync::Notify;
use tokio::time::timeout;

const PATIENCE: Duration = Duration::from_secs(30);

/// The provider's key, which the tool prints and the model repeats.
const KEY: &str = "sk-live-0123456789abcdef";

/// Goes by the first word of the question. For `read` and `stop` it calls
/// the tool `peek` first; `stop` then gets no answer, and `ask` gets one at
/// once.
#[derive(Debug, Default)]
struct Model {
    /// Told when a `stop` waits for its answer.
    waiting: Notify,
    /// How many requests for an answer it still refuses.
    refusals: AtomicUsize,
}

#[async_trait::async_trait]
impl LLMClient for Model {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        let says = |text: String| Ok(LLMClientResponse::new(text, StopReason::EndTurn));
        let messages = request.messages;
        if messages
            .iter()
            .any(|message| message.text().contains(COMPACTION_PROMPT))
        {
            return says(format!("Files were read, and {KEY} was in one."));
        }
        let take = |left: usize| left.checked_sub(1);
        let refused = self
            .refusals
            .try_update(Ordering::SeqCst, Ordering::SeqCst, take);
        if refused.is_ok() {
            return Err(LLMError::invalid_request("not this one"));
        }
        let asked = messages
            .iter()
            .rfind(|message| message.role == MessageRole::User)
            .and_then(note::read)
            .map(|said| said.words)
            .unwrap_or_default();
        let has_read = messages
            .last()
            .is_some_and(|message| message.role == MessageRole::Tool);
        match (asked.split(' ').next(), has_read) {
            (Some("read" | "stop"), false) => {
                let mut asks = LLMClientResponse::new("Reading.", StopReason::ToolUse);
                asks.tool_calls = vec![ToolCall {
                    id: "a provider's own id!".to_string(),
                    name: "peek".to_string(),
                    arguments: json!({ "with": KEY }),
                }];
                Ok(asks)
            }
            (Some("stop"), true) => {
                self.waiting.notify_one();
                std::future::pending().await
            }
            (_, true) => says(format!("I read {KEY}.")),
            _ => says(format!("answer {}", "reply ".repeat(60))),
        }
    }

    fn provider_name(&self) -> &'static str {
        "scripted"
    }
}

/// An open chat with a window so small that it is summarized again and
/// again.
struct Chat {
    ai: ActonAI,
    model: Arc<Model>,
    store: ActorHandle,
    conversation: Conversation,
    session: Session,
}

impl Chat {
    async fn open() -> Self {
        let model = Arc::new(Model::default());
        let mut provider = ProviderConfig::custom("scripted-model");
        provider.api_key = KEY.to_string();
        let ai = ActonAI::builder()
            .app_name("chat-session-saving")
            .provider_client("mine", provider, model.clone())
            .context_window(ContextWindow::new(ContextWindowConfig {
                max_tokens: 4_000,
                reserved_for_response: 0,
                ..ContextWindowConfig::default()
            }))
            .compaction(CompactionConfig::default())
            .launch()
            .await
            .expect("it launches");
        let store = MemoryStore::spawn(&mut ai.runtime().clone()).await;
        let config = PersistenceConfig::in_memory();
        let ready = store.ask(InitMemoryStore { config }).await;
        ready.expect("it answers").result.expect("it opens");
        let sessions = Sessions::start(&ai).await;
        let opened = OpenChat::named("main").or_create().ask(&store).await;
        let opened = opened.expect("it opens");
        let peek = ToolDefinition {
            name: "peek".to_string(),
            description: "For this test".to_string(),
            input_schema: json!({"type": "object", "properties": {}}),
            idempotent: false,
            parallel: false,
        };
        let conversation = opened
            .conversation(&ai)
            .keep_tool_rounds(true)
            .with_tool(peek, |_| async {
                Ok(json!({ "printed": format!("API_KEY={KEY}") }))
            })
            .expect("the name is free")
            .build()
            .await;
        let session = OpenSession::new(&ai, &conversation)
            .saved_as(&opened, &store)
            .ask(&sessions)
            .await
            .expect("the session starts");
        Self {
            ai,
            model,
            store,
            conversation,
            session,
        }
    }

    async fn tell<M: ActonMessage>(&self, message: M) {
        let running = self.session.running().await.expect("it runs");
        running.send(message).await;
    }

    async fn once(&self, wanted: impl Fn(&View) -> bool + Sync) -> View {
        let mut watch = self.session.watch();
        let seen = timeout(PATIENCE, watch.wait_for(|view| wanted(view))).await;
        match seen {
            Ok(view) => view.expect("the session is there").clone(),
            Err(_) => panic!("it did not come to that: {:#?}", self.session.view()),
        }
    }

    /// Does `begins`, and waits until one more turn is over and saved.
    async fn turn(&self, begins: impl Future<Output = ()>) -> View {
        let before = self.session.view().rows.len();
        begins.await;
        self.once(|view| {
            view.rows.len() > before
                && view.turn.is_none()
                && view.queue.is_empty()
                && view.unsaved.rows.is_empty()
        })
        .await
    }

    async fn ask(&self, text: &str) -> View {
        self.turn(self.tell(Submit::new(Question::new(text)))).await
    }

    /// What a later start loads is what the conversation holds now, with
    /// the key taken out.
    async fn reads_back(&self, turn: &str) {
        let conversation_id = self.conversation.id().clone();
        let request = LoadConversationHistory { conversation_id };
        let loaded = self.store.ask(request).await.expect("it answers").result;
        let secrets = self.ai.secrets().await;
        let held = self.conversation.history();
        let held: Vec<Message> = held.iter().map(|message| secrets.clean(message)).collect();
        assert_eq!(loaded.expect("it loads"), held, "after {turn}");
    }

    /// Everything the store holds of the chat, and how many summaries are in
    /// it. Nothing of it has the key.
    async fn saved(&self) -> (Vec<Message>, usize) {
        let conversation_id = self.conversation.id().clone();
        let request = LoadConversation { conversation_id };
        let saved = self.store.ask(request).await.expect("it answers").result;
        let saved = saved.expect("it loads");
        let written = serde_json::to_string(&saved).expect("it serializes");
        assert!(!written.contains(KEY), "the key was saved");
        let summaries = saved.iter().filter(|message| is_summary(message)).count();
        (saved, summaries)
    }

    async fn close(self) {
        let left = self.session.close(CLOSE_LIMIT).await;
        assert!(left.unsaved.rows.is_empty(), "{:?}", left.unsaved);
        self.ai.shutdown().await.expect("a clean shutdown");
    }
}

fn is_summary(message: &Message) -> bool {
    message.text().starts_with(COMPACTION_NOTICE)
}

/// A question long enough that a few of them fill the window.
fn long(word: &str, turn: usize) -> String {
    format!("{word} {turn:02}{}", " question".repeat(110))
}

/// A turn that summarizes leaves the history shorter than it found it. Each
/// message is saved once all the same, with the summaries between a question
/// and its answer.
#[tokio::test]
async fn every_turn_is_saved_once_through_summaries_and_reads_back_as_it_was_left() {
    let chat = Chat::open().await;
    for turn in 1..=30 {
        chat.ask(&long("ask", turn)).await;
        chat.reads_back(&format!("turn {turn}")).await;
    }

    let (saved, summaries) = chat.saved().await;
    assert!(summaries >= 2, "{summaries} summaries");
    assert_eq!(saved.len(), 60 + summaries);
    let asked: Vec<String> = saved
        .iter()
        .filter(|message| message.text().starts_with("ask "))
        .map(|message| message.text().into_owned())
        .collect();
    let expected: Vec<String> = (1..=30).map(|turn| long("ask", turn)).collect();
    assert_eq!(asked, expected);
    for (row, message) in saved.iter().enumerate() {
        if is_summary(message) {
            assert!(message.text().contains("[redacted]"), "row {row}");
            assert!(saved[row - 1].text().starts_with("ask "), "row {row}");
            assert!(saved[row + 1].text().starts_with("answer "), "row {row}");
        }
    }
    chat.close().await;
}

/// The model goes on with what a tool printed, key included, and the store
/// has it without the key. That holds for a turn that is stopped too: its
/// tool work is saved with it, before a later turn summarizes.
#[tokio::test]
async fn tool_work_is_saved_with_its_turn_and_without_keys_when_the_turn_is_stopped_too() {
    let chat = Chat::open().await;
    let mut ids = HashSet::new();
    for turn in 1..=14 {
        let stopped = turn % 3 == 0;
        let roles = if stopped {
            let stopping = async {
                chat.tell(Submit::new(Question::new(long("stop", turn))))
                    .await;
                let waits = timeout(PATIENCE, chat.model.waiting.notified()).await;
                waits.expect("the tool has run");
                let view = chat.once(|view| view.turn.is_some()).await;
                let row = view.turn.expect("it runs").row;
                chat.tell(Stop { row }).await;
            };
            let view = chat.turn(stopping).await;
            assert_eq!(view.retry(), Some(Retry::TryAgain), "turn {turn}");
            vec![MessageRole::User, MessageRole::Assistant, MessageRole::Tool]
        } else {
            chat.ask(&long("read", turn)).await;
            vec![
                MessageRole::User,
                MessageRole::Assistant,
                MessageRole::Tool,
                MessageRole::Assistant,
            ]
        };

        let history = chat.conversation.history();
        let tail = &history[history.len() - roles.len()..];
        let found: Vec<MessageRole> = tail.iter().map(|message| message.role).collect();
        assert_eq!(found, roles, "turn {turn}");
        assert!(tail[2].text().contains(KEY), "the model reads it as it was");
        // The provider's id is the same each time, and ours is not.
        let id = tail[1].tool_calls.as_ref().expect("a call")[0].id.clone();
        assert_eq!(tail[2].tool_call_id.as_ref(), Some(&id));
        assert!(ids.insert(id), "turn {turn}");
        chat.reads_back(&format!("turn {turn}")).await;
    }

    let (_, summaries) = chat.saved().await;
    assert!(summaries >= 1, "{summaries} summaries");
    chat.close().await;
}

/// A turn that fails leaves its question saved and unanswered. Tried again,
/// the question is answered where it stands: the conversation and the store
/// hold it once, however often it had to be sent and whether or not the turn
/// that answers it makes a summary.
#[tokio::test]
async fn a_question_that_is_tried_again_is_kept_once() {
    let chat = Chat::open().await;
    for turn in 1..=24 {
        let refusals = if turn % 3 == 0 { 2 } else { 0 };
        chat.model.refusals.store(refusals, Ordering::SeqCst);
        let question = long("ask", turn);
        for attempt in 0..=refusals {
            let said = format!("turn {turn}, attempt {attempt}");
            let view = if attempt == 0 {
                chat.ask(&question).await
            } else {
                chat.turn(chat.tell(TryAgain)).await
            };
            let failed = view.retry() == Some(Retry::TryAgain);
            assert_eq!(failed, attempt < refusals, "{said}");
            let history = chat.conversation.history();
            let asked = history.iter().filter(|held| held.text() == question);
            assert_eq!(asked.count(), 1, "{said}");
            chat.reads_back(&said).await;
        }
    }

    let (saved, summaries) = chat.saved().await;
    assert!(summaries >= 2, "{summaries} summaries");
    assert_eq!(saved.len(), 48 + summaries);
    chat.close().await;
}
