//! The context window a runtime gives each provider, and what a turn keeps
//! when it fills.
//!
//! Two things are under test, end to end through the real runtime.
//!
//! **Where the size comes from.** A runtime that is told nothing learns a
//! provider's window from the built-in table or from the provider's server,
//! and a setting of the user's wins over both. The model here is a client
//! the test supplies, so "the server" is that client's
//! [`LLMClient::model_limits`] and the question reaches it the way it
//! reaches a real one: through the provider actor.
//!
//! **What survives a full window.** A turn that works through tools stacks
//! every round on top of the question it was asked. When the stack outgrows
//! the window, the old rounds go and the system prompt and the question
//! stay. Asserted on the messages the client was actually sent.
//!
//! # Determinism
//!
//! Nothing waits on real time and nothing touches the network. The client
//! answers at once, and `collect()` returns only when every round has been
//! served. The one slow server runs on a paused clock.

use acton_ai::memory::{
    ContextWindow, ContextWindowConfig, TruncationStrategy, COMPACTION_NOTICE, COMPACTION_PROMPT,
    KEPT_REQUESTS_NOTICE,
};
use acton_ai::prelude::*;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const SYSTEM: &str = "SYSTEM-MARKER: you are a coding agent.";
const TASK: &str = "TASK-MARKER: fix the failing test in src/lib.rs.";

/// A model that asks for one more file read on each of `rounds` requests
/// and then answers, turn after turn. It keeps what it was sent, and says
/// what its window is when it has been given one to say.
#[derive(Debug)]
struct Reader {
    rounds: usize,
    limits: Option<ModelLimits>,
    asked_for_limits: AtomicUsize,
    seen: Mutex<Vec<Vec<Message>>>,
}

impl Reader {
    fn new(rounds: usize, limits: Option<ModelLimits>) -> Arc<Self> {
        Arc::new(Self {
            rounds,
            limits,
            asked_for_limits: AtomicUsize::new(0),
            seen: Mutex::new(Vec::new()),
        })
    }

    fn seen(&self) -> Vec<Vec<Message>> {
        self.seen.lock().unwrap().clone()
    }
}

#[async_trait]
impl LLMClient for Reader {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        let round = {
            let mut seen = self.seen.lock().unwrap();
            seen.push(request.messages.to_vec());
            seen.len() - 1
        };
        if round % (self.rounds + 1) == self.rounds {
            return Ok(LLMClientResponse::new("done", StopReason::EndTurn));
        }
        Ok(
            LLMClientResponse::new("", StopReason::ToolUse).with_tool_calls(vec![ToolCall {
                id: format!("call-{round}"),
                name: "read".to_string(),
                arguments: json!({ "which": round }),
            }]),
        )
    }

    async fn model_limits(&self) -> Option<ModelLimits> {
        self.asked_for_limits.fetch_add(1, Ordering::SeqCst);
        self.limits
    }

    fn provider_name(&self) -> &'static str {
        "reader"
    }
}

/// About 500 tokens of source: one modest file read.
fn file_contents() -> String {
    "fn handle(request: &Request) -> Result<Response, Error> { \
     let body = request.body()?; Ok(Response::new(body)) }\n"
        .repeat(18)
}

/// Runs the task to its end with a tool that returns a file each time.
async fn read_files(ai: &ActonAI) -> CollectedResponse {
    ai.prompt(TASK)
        .system(SYSTEM)
        .tool(
            "read",
            "Reads a file",
            json!({
                "type": "object",
                "properties": {"which": {"type": "integer"}},
                "required": ["which"],
            }),
            |args: Value| async move { Ok(json!({ "n": args["which"], "text": file_contents() })) },
        )
        .max_tool_rounds(40)
        .collect()
        .await
        .expect("the turn must finish")
}

async fn runtime_with(client: Arc<Reader>, app: &str) -> ActonAI {
    ActonAI::builder()
        .app_name(app)
        .provider_client("mine", ProviderConfig::custom("reader-model"), client)
        .launch()
        .await
        .expect("a runtime with a supplied client must launch")
}

fn holds(messages: &[Message], marker: &str) -> bool {
    messages
        .iter()
        .any(|message| message.content.to_text().contains(marker))
}

/// How many tool results a request carries with the file still in them.
fn files_in(messages: &[Message]) -> usize {
    messages
        .iter()
        .filter(|message| message.role == MessageRole::Tool)
        .filter(|message| message.content.to_text().contains("fn handle"))
        .count()
}

// =============================================================================
// Where the size comes from
// =============================================================================

#[tokio::test]
async fn a_runtime_told_nothing_asks_the_provider_what_its_model_takes() {
    let client = Reader::new(0, Some(ModelLimits::new(50_000)));
    let ai = runtime_with(client.clone(), "window-from-server").await;

    let window = ai.context_window_for("mine").expect("a window");
    assert_eq!(window.config().max_tokens, 50_000);
    assert_eq!(
        ai.context_window_source("mine"),
        Some(ContextWindowSource::Server)
    );
    // The default provider's window is the one conversations inherit.
    assert_eq!(
        ai.context_window().map(|window| window.config().max_tokens),
        Some(50_000)
    );
    assert_eq!(client.asked_for_limits.load(Ordering::SeqCst), 1);

    ai.shutdown().await.expect("clean shutdown");
}

/// A server that takes its time to say what its model holds, as Ollama does
/// while it loads one.
#[derive(Debug)]
struct SlowToSay(Duration);

#[async_trait]
impl LLMClient for SlowToSay {
    async fn send_request(
        &self,
        _request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        Ok(LLMClientResponse::new("done", StopReason::EndTurn))
    }

    async fn model_limits(&self) -> Option<ModelLimits> {
        tokio::time::sleep(self.0).await;
        Some(ModelLimits::new(32_768))
    }

    fn provider_name(&self) -> &'static str {
        "slow"
    }
}

// The clock is the test's: the half minute passes as soon as nothing else
// can run, so this waits for the answer and not for the time.
#[tokio::test(start_paused = true)]
async fn a_server_that_is_slow_to_say_is_waited_for() {
    // Long past the point where the wait is announced. The launch says it
    // is waiting and goes on waiting: the answer must not be lost to the
    // announcement.
    let ai = ActonAI::builder()
        .app_name("window-slow-server")
        .provider_client(
            "mine",
            ProviderConfig::custom("slow-model"),
            Arc::new(SlowToSay(Duration::from_secs(30))),
        )
        .launch()
        .await
        .expect("a runtime with a supplied client must launch");

    let window = ai.context_window_for("mine").expect("a window");
    assert_eq!(window.config().max_tokens, 32_768);
    assert_eq!(
        ai.context_window_source("mine"),
        Some(ContextWindowSource::Server)
    );

    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_model_nothing_is_known_about_gets_the_small_default_and_says_so() {
    let client = Reader::new(0, None);
    let ai = runtime_with(client.clone(), "window-unknown").await;

    assert_eq!(
        ai.context_window_for("mine")
            .map(|window| window.config().max_tokens),
        Some(ContextWindowConfig::default().max_tokens),
    );
    assert_eq!(
        ai.context_window_source("mine"),
        Some(ContextWindowSource::Default)
    );

    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_window_set_in_code_wins_and_the_server_is_never_asked() {
    let client = Reader::new(0, Some(ModelLimits::new(1_000_000)));
    let ai = ActonAI::builder()
        .app_name("window-set-in-code")
        .provider_client(
            "mine",
            ProviderConfig::custom("reader-model"),
            client.clone(),
        )
        .context_window(ContextWindow::new(ContextWindowConfig {
            max_tokens: 12_345,
            truncation_strategy: TruncationStrategy::KeepSystemAndRecent,
            reserved_for_response: 0,
            tokens_per_char: 0.25,
        }))
        .launch()
        .await
        .expect("launch");

    assert_eq!(
        ai.context_window_for("mine")
            .map(|window| window.config().max_tokens),
        Some(12_345),
    );
    assert_eq!(
        ai.context_window_source("mine"),
        Some(ContextWindowSource::Builder)
    );
    assert_eq!(client.asked_for_limits.load(Ordering::SeqCst), 0);

    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_window_set_in_the_config_file_wins_over_what_is_known_of_the_model() {
    // A hosted model the table knows to take 128,000, at its vendor's own
    // endpoint. Nothing is sent there: launch only reads the table.
    let known = "[providers.openai]\ntype = \"openai\"\nmodel = \"gpt-4o\"\napi_key = \"k\"\n";

    let launch = |toml: String, app: &'static str| async move {
        ActonAI::builder()
            .app_name(app)
            .apply_config(acton_ai::config::from_str(&toml).expect("the config must parse"))
            .expect("the config must apply")
            .launch()
            .await
            .expect("launch")
    };
    let sized = |ai: &ActonAI| {
        (
            ai.context_window_for("openai")
                .map(|window| window.config().max_tokens),
            ai.context_window_source("openai"),
        )
    };

    let ai = launch(known.to_string(), "window-catalog").await;
    assert_eq!(
        sized(&ai),
        (Some(128_000), Some(ContextWindowSource::Catalog))
    );
    ai.shutdown().await.expect("clean shutdown");

    let ai = launch(
        format!("{known}\n[context]\nmax_tokens = 20000\n"),
        "window-context-setting",
    )
    .await;
    assert_eq!(
        sized(&ai),
        (Some(20_000), Some(ContextWindowSource::ContextSetting))
    );
    ai.shutdown().await.expect("clean shutdown");

    let ai = launch(
        format!("{known}context_window_tokens = 64000\n\n[context]\nmax_tokens = 20000\n"),
        "window-provider-setting",
    )
    .await;
    assert_eq!(
        sized(&ai),
        (Some(64_000), Some(ContextWindowSource::ProviderSetting))
    );
    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn each_provider_is_bounded_by_its_own_models_window() {
    let large = Reader::new(0, Some(ModelLimits::new(200_000)));
    let small = Reader::new(0, Some(ModelLimits::new(16_000)));
    let ai = ActonAI::builder()
        .app_name("window-per-provider")
        .provider_client("large", ProviderConfig::custom("large-model"), large)
        .provider_client("small", ProviderConfig::custom("small-model"), small)
        .default_provider("large")
        .launch()
        .await
        .expect("launch");

    let tokens = |name: &str| {
        ai.context_window_for(name)
            .map(|window| window.config().max_tokens)
    };
    assert_eq!(tokens("large"), Some(200_000));
    assert_eq!(tokens("small"), Some(16_000));
    assert_eq!(tokens("neither"), None);

    ai.shutdown().await.expect("clean shutdown");
}

// =============================================================================
// What survives a full window
// =============================================================================

#[tokio::test]
async fn a_tool_loop_that_fills_a_small_window_keeps_its_system_prompt_and_its_task() {
    // Thirty file reads of about 500 tokens each against the default for an
    // unknown model: a window of 8192 with 4096 held back for the answer.
    // The reads outgrow it by the eighth round.
    let client = Reader::new(30, None);
    let ai = runtime_with(client.clone(), "window-fills").await;

    read_files(&ai).await;

    let requests = client.seen();
    assert_eq!(requests.len(), 31);
    for (round, messages) in requests.iter().enumerate() {
        assert_eq!(
            messages[0].role,
            MessageRole::System,
            "round {round} lost its system prompt",
        );
        assert!(
            holds(messages, SYSTEM),
            "round {round} lost its system prompt"
        );
        assert!(holds(messages, TASK), "round {round} lost its task");
        // The results the model asked for last are the ones it needs most.
        if round > 0 {
            let last = messages.last().expect("a message");
            assert_eq!(last.role, MessageRole::Tool, "round {round}");
            assert!(
                last.content.to_text().contains("fn handle"),
                "round {round}"
            );
        }
    }
    // It did fill: the last request no longer carries every file.
    let last = requests.last().expect("a request");
    assert!(files_in(last) < 30, "{} files", files_in(last));

    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn the_same_loop_loses_nothing_once_the_models_real_window_is_known() {
    let client = Reader::new(30, Some(ModelLimits::new(200_000)));
    let ai = runtime_with(client.clone(), "window-real").await;

    read_files(&ai).await;

    let requests = client.seen();
    let last = requests.last().expect("a request");
    assert_eq!(
        files_in(last),
        30,
        "every file read is still in front of the model"
    );
    assert!(holds(last, SYSTEM) && holds(last, TASK));

    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_session_that_goes_on_with_a_short_follow_up_keeps_what_it_was_first_asked() {
    // Two turns of forty file reads each, the second asked for with one
    // word. By then the task is the oldest message of the session, and the
    // default window is long full.
    let client = Reader::new(40, None);
    let ai = ActonAI::builder()
        .app_name("window-session")
        .provider_client(
            "mine",
            ProviderConfig::custom("reader-model"),
            client.clone(),
        )
        .max_tool_rounds(50)
        .launch()
        .await
        .expect("a runtime with a supplied client must launch");
    let conversation = ai
        .conversation()
        .system(SYSTEM)
        .with_tool(
            ToolDefinition {
                name: "read".to_string(),
                description: "Reads a file".to_string(),
                input_schema: json!({
                    "type": "object",
                    "properties": {"which": {"type": "integer"}},
                    "required": ["which"],
                }),
                idempotent: false,
                parallel: false,
            },
            |args: Value| async move { Ok(json!({ "n": args["which"], "text": file_contents() })) },
        )
        .expect("the name is free")
        .build()
        .await;

    conversation.send(TASK).await.expect("the first turn");
    conversation
        .send("continue")
        .await
        .expect("the second turn");

    let requests = client.seen();
    assert_eq!(requests.len(), 82);
    for (round, messages) in requests.iter().enumerate().skip(41) {
        assert!(
            holds(messages, SYSTEM),
            "round {round} lost its system prompt"
        );
        assert!(holds(messages, TASK), "round {round} lost the task");
        assert!(
            holds(messages, "continue"),
            "round {round} lost the follow-up"
        );
    }
    // It did fill: the last request no longer carries every file.
    let last = requests.last().expect("a request");
    assert!(files_in(last) < 80, "{} files", files_in(last));

    ai.shutdown().await.expect("clean shutdown");
}

// =============================================================================
// What survives a summary
// =============================================================================

/// What a careless summary keeps of [`TASK`]: none of its particulars.
const VAGUE_SUMMARY: &str = "The user wants something fixed. Several files were read.";

/// A model that works like [`Reader`] and also writes the summaries it is
/// asked for, badly.
#[derive(Debug)]
struct Forgetful {
    rounds: usize,
    limits: ModelLimits,
    work: Mutex<Vec<Vec<Message>>>,
    summaries: AtomicUsize,
}

#[async_trait]
impl LLMClient for Forgetful {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        if holds(request.messages, COMPACTION_PROMPT) {
            self.summaries.fetch_add(1, Ordering::SeqCst);
            return Ok(LLMClientResponse::new(VAGUE_SUMMARY, StopReason::EndTurn));
        }
        let round = {
            let mut work = self.work.lock().unwrap();
            work.push(request.messages.to_vec());
            work.len() - 1
        };
        if round == self.rounds {
            return Ok(LLMClientResponse::new("done", StopReason::EndTurn));
        }
        Ok(
            LLMClientResponse::new("", StopReason::ToolUse).with_tool_calls(vec![ToolCall {
                id: format!("call-{round}"),
                name: "read".to_string(),
                arguments: json!({ "which": round }),
            }]),
        )
    }

    async fn model_limits(&self) -> Option<ModelLimits> {
        Some(self.limits)
    }

    fn provider_name(&self) -> &'static str {
        "forgetful"
    }
}

/// How often `marker` occurs across a request's messages.
fn occurrences(messages: &[Message], marker: &str) -> usize {
    messages
        .iter()
        .map(|message| message.content.to_text().matches(marker).count())
        .sum()
}

#[tokio::test]
async fn a_long_run_summarized_again_and_again_keeps_its_task_word_for_word() {
    // One request and 45 file reads of about 2,000 tokens against a window
    // of 32,000 the server stated, with nothing set: the default. About
    // 22,000 tokens of history bring a summary due, so the run is summarized
    // several times. The summaries say nothing of the task's particulars, so
    // only the request itself, carried word for word, can hold them. And a
    // summary says nothing of the one before it, so only keeping that one
    // word for word can hold what it said.
    let client = Arc::new(Forgetful {
        rounds: 45,
        limits: ModelLimits::new(32_000),
        work: Mutex::new(Vec::new()),
        summaries: AtomicUsize::new(0),
    });
    let ai = ActonAI::builder()
        .app_name("window-summarized")
        .provider_client(
            "mine",
            ProviderConfig::custom("reader-model"),
            client.clone(),
        )
        .launch()
        .await
        .expect("a runtime with a supplied client must launch");
    assert_eq!(
        ai.context_window_source("mine"),
        Some(ContextWindowSource::Server)
    );
    assert!(ai.compaction_for("mine").is_some(), "on by default here");

    let response = ai
        .prompt(TASK)
        .system(SYSTEM)
        .tool(
            "read",
            "Reads a file",
            json!({
                "type": "object",
                "properties": {"which": {"type": "integer"}},
                "required": ["which"],
            }),
            |args: Value| async move {
                Ok(json!({ "n": args["which"], "text": file_contents().repeat(4) }))
            },
        )
        .max_tool_rounds(60)
        .collect()
        .await
        .expect("the turn must finish");

    let summaries = client.summaries.load(Ordering::SeqCst);
    assert!(summaries >= 3, "summarized {summaries} times");
    assert_eq!(response.compactions.len(), summaries);

    let requests = client.work.lock().unwrap().clone();
    assert_eq!(requests.len(), 46);
    let mut summarized = 0;
    let mut briefings = 0;
    for (round, messages) in requests.iter().enumerate() {
        assert!(
            holds(messages, SYSTEM),
            "round {round} lost its system prompt"
        );
        assert_eq!(
            occurrences(messages, TASK),
            1,
            "round {round} must hold the task once, as it was written",
        );
        if holds(messages, COMPACTION_NOTICE) {
            summarized += 1;
            assert_eq!(occurrences(messages, COMPACTION_NOTICE), 1, "round {round}");
            // Every summary so far is there, and none is ever dropped.
            let held = occurrences(messages, VAGUE_SUMMARY);
            assert!(
                held == briefings || held == briefings + 1,
                "round {round} holds {held} summaries after {briefings}"
            );
            briefings = held;
            assert_eq!(
                occurrences(messages, KEPT_REQUESTS_NOTICE),
                1,
                "round {round}"
            );
        }
        // The results the model asked for last are still the last thing in
        // front of it.
        if round > 0 {
            let last = messages.last().expect("a message");
            assert_eq!(last.role, MessageRole::Tool, "round {round}");
            assert!(
                last.content.to_text().contains("fn handle"),
                "round {round}"
            );
        }
    }
    assert!(summarized > 30, "{summarized} rounds ran on a summary");
    assert_eq!(briefings, summaries, "the last round holds every summary");

    ai.shutdown().await.expect("clean shutdown");
}

// =============================================================================
// A window too small for the work
// =============================================================================

/// A model that reads one file and then answers. It keeps what it was sent
/// and the reply limit each request carried.
#[derive(Debug)]
struct OneRead {
    limits: ModelLimits,
    seen: Mutex<Vec<(Vec<Message>, Option<u32>)>>,
}

#[async_trait]
impl LLMClient for OneRead {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        let round = {
            let mut seen = self.seen.lock().unwrap();
            seen.push((request.messages.to_vec(), request.max_tokens));
            seen.len() - 1
        };
        if round == 1 {
            return Ok(LLMClientResponse::new("done", StopReason::EndTurn));
        }
        Ok(
            LLMClientResponse::new("", StopReason::ToolUse).with_tool_calls(vec![ToolCall {
                id: "call-0".to_string(),
                name: "read_file".to_string(),
                arguments: json!({ "path": "Cargo.toml" }),
            }]),
        )
    }

    async fn model_limits(&self) -> Option<ModelLimits> {
        Some(self.limits)
    }

    fn provider_name(&self) -> &'static str {
        "one-read"
    }
}

/// A local model loaded with 8,192 tokens reads a file of about 15,000.
///
/// This is the first thing many people try: a small model on their own
/// machine, asked about a file. The result used to be replaced whole with a
/// line saying it was dropped, so the model read the file again, round after
/// round, and half the window sat reserved for a reply it never wrote.
#[tokio::test]
async fn a_file_too_large_for_a_small_window_is_read_in_part_and_the_model_is_told() {
    let client = Arc::new(OneRead {
        limits: ModelLimits::new(8_192),
        seen: Mutex::new(Vec::new()),
    });
    let ai = ActonAI::builder()
        .app_name("small-window")
        .provider_client(
            "local",
            ProviderConfig::custom("small-model"),
            client.clone(),
        )
        .launch()
        .await
        .expect("a runtime with a supplied client must launch");

    // A quarter of the window is kept for the reply, where half used to be.
    let window = ai.context_window_for("local").expect("a window");
    assert_eq!(window.config().max_tokens, 8_192);
    assert_eq!(window.config().reserved_for_response, 2_048);

    // The person running it is told the window is small, and what to raise.
    let notice = ai
        .small_window_notice("local")
        .expect("6,144 tokens for a prompt is worth a warning");
    assert!(notice.contains("8192 tokens"), "{notice}");
    assert!(notice.contains("OLLAMA_CONTEXT_LENGTH"), "{notice}");

    let file: String = (1..=1_500)
        .map(|n| format!("{n:>5}: let value_{n} = compute({n});\n"))
        .collect();
    let file = format!("FILE-START\n{file}FILE-END");
    ai.prompt(TASK)
        .system(SYSTEM)
        .tool(
            "read_file",
            "Reads a file",
            json!({
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            }),
            move |_args: Value| {
                let file = file.clone();
                async move { Ok(Value::String(file)) }
            },
        )
        .collect()
        .await
        .expect("the turn must finish");

    let seen = client.seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 2);
    let configured = ProviderConfig::custom("small-model").max_tokens;

    // Before the read the prompt is short, so the reply may be as long as
    // the provider allows: long enough to write a file in one call.
    let (_, first_limit) = &seen[0];
    assert!(
        first_limit.is_some_and(|limit| limit >= configured),
        "{first_limit:?}"
    );

    // After it, the model has the start and the end of the file, is told
    // what is missing and how to read it, and the request fits its window.
    let (messages, second_limit) = &seen[1];
    assert!(holds(messages, SYSTEM) && holds(messages, TASK));
    let result = messages.last().expect("a message");
    assert_eq!(result.role, MessageRole::Tool);
    let text = result.content.to_text();
    assert!(text.contains("FILE-START"), "the start is gone: {text}");
    assert!(text.contains("FILE-END"), "the end is gone: {text}");
    assert!(text.contains("characters left out here"), "{text}");
    assert!(text.contains("`offset` and `limit`"), "{text}");
    assert!(
        window.estimate_tokens(result) > 3_000,
        "most of the room should go to the file, not {} tokens",
        window.estimate_tokens(result)
    );

    // The reply is asked to fit in what that prompt leaves: its reserve, and
    // not the provider's full limit, which the window no longer has.
    let limit = second_limit.expect("a turn with a window sets the limit") as usize;
    assert!((2_048..configured as usize).contains(&limit), "{limit}");
    assert!(
        window.estimate_total_tokens(messages) + limit <= 8_192,
        "prompt and reply must fit the window together"
    );

    ai.shutdown().await.expect("clean shutdown");
}
