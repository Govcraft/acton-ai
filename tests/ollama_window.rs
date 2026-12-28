//! An Ollama provider's context window, from launch to the requests on the
//! wire.
//!
//! Ollama takes the window on each request, and loads the model again when a
//! request names another size. So the window is settled once, when the
//! runtime starts, and these tests read it back out of every request the
//! server received: a turn, a tool round and a summary alike.
//!
//! The server here is a pretend Ollama that remembers what it was asked to
//! load, which is the only way a real one says whether a window fits.
//!
//! Nothing sleeps. A launch returns once the window is settled, and a prompt
//! blocks on the collector, so every request it drove has been served by
//! the time `collect()` returns.

use acton_ai::config::{Caller, ChangeSettings, SettingChange, SettingsOutcome};
use acton_ai::memory::{
    CompactionConfig, ContextWindow, ContextWindowConfig, ContextWindowSource, KeepRecentTurns,
    TruncationStrategy, COMPACTION_PROMPT,
};
use acton_ai::prelude::*;
use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;

const MODEL: &str = "qwen3:4b";

/// Another model the server has, which no configuration names.
const SECOND_MODEL: &str = "qwen3:8b";

/// What the pretend server knows and remembers.
struct Machine {
    /// The window a load that names none gets.
    default_window: usize,
    /// The largest window the model can be loaded with.
    fits_memory: usize,
    /// The window the model is loaded with now.
    loaded: Option<usize>,
    /// Every load that was asked for: the window named, if one was.
    loads: Vec<Option<usize>>,
    /// The body of every chat request.
    chats: Vec<Value>,
    /// What each chat request in turn is answered with.
    script: VecDeque<Value>,
    /// When set, a load waits here for a permit before it is answered, as
    /// a server does while it loads a model.
    gate: Option<Arc<tokio::sync::Semaphore>>,
    /// Gains a permit for every load that has reached the server.
    arrived: Arc<tokio::sync::Semaphore>,
}

type Shared = Arc<Mutex<Machine>>;

/// A reply of plain text.
fn says(text: &str) -> Value {
    json!({"role": "assistant", "content": text})
}

/// A reply that calls the `dump` tool.
fn calls_dump(id: &str, which: u64) -> Value {
    json!({"role": "assistant", "content": "", "tool_calls": [
        {"id": id, "function": {"index": 0, "name": "dump", "arguments": {"which": which}}},
    ]})
}

async fn show(Json(body): Json<Value>) -> Response {
    assert!([MODEL, SECOND_MODEL]
        .map(Value::from)
        .contains(&body["model"]));
    Json(json!({
        "parameters": "stop \"<|im_end|>\"",
        "model_info": {"qwen3.context_length": 262_144},
        "capabilities": ["completion", "tools", "thinking"],
    }))
    .into_response()
}

async fn ps(State(machine): State<Shared>) -> Response {
    let machine = machine.lock().unwrap();
    let models: Vec<Value> = machine
        .loaded
        .iter()
        .map(|window| {
            json!({"name": MODEL, "model": MODEL, "size": 3_000_000_000_u64, "size_vram": 0,
                   "context_length": window})
        })
        .collect();
    Json(json!({ "models": models })).into_response()
}

async fn generate(State(machine): State<Shared>, Json(body): Json<Value>) -> Response {
    let named = body["options"]["num_ctx"].as_u64().map(|n| n as usize);
    let gate = {
        let mut machine = machine.lock().unwrap();
        machine.loads.push(named);
        machine.arrived.add_permits(1);
        machine.gate.clone()
    };
    if let Some(gate) = gate {
        gate.acquire().await.expect("the gate stays open").forget();
    }
    let mut machine = machine.lock().unwrap();
    let window = named.unwrap_or(machine.default_window);
    if window > machine.fits_memory {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": "llama-server process has terminated: insufficient memory"})),
        )
            .into_response();
    }
    machine.loaded = Some(window);
    Json(json!({"model": MODEL, "response": "", "done": true, "done_reason": "load"}))
        .into_response()
}

async fn chat(State(machine): State<Shared>, Json(body): Json<Value>) -> Response {
    let mut machine = machine.lock().unwrap();
    machine.chats.push(body);
    let message = machine
        .script
        .pop_front()
        .expect("a reply for every request");
    let reply = json!({"model": MODEL, "message": message, "done": false});
    let done = json!({"model": MODEL, "message": {"role": "assistant", "content": ""},
        "done": true, "done_reason": "stop", "prompt_eval_count": 20, "eval_count": 5});
    format!("{reply}\n{done}\n").into_response()
}

/// Serves a pretend Ollama that answers chats from `script`.
async fn ollama(default_window: usize, fits_memory: usize, script: Vec<Value>) -> (String, Shared) {
    let machine = Arc::new(Mutex::new(Machine {
        default_window,
        fits_memory,
        loaded: None,
        loads: Vec::new(),
        chats: Vec::new(),
        script: script.into(),
        gate: None,
        arrived: Arc::new(tokio::sync::Semaphore::new(0)),
    }));
    let router = Router::new()
        .route(
            "/api/version",
            get(|| async { Json(json!({"version": "0.40.26"})) }),
        )
        .route("/api/show", post(show))
        .route("/api/ps", get(ps))
        .route("/api/generate", post(generate))
        .route("/api/chat", post(chat))
        .with_state(machine.clone());
    let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let root = format!("http://{}", socket.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(socket, router).await });
    (root, machine)
}

/// A runtime whose one provider is written in a configuration file.
async fn launch(provider: &str, context: &str) -> Result<ActonAI, ActonAIError> {
    let config = acton_ai::config::from_str(&format!(
        "default_provider = \"local\"\n\n{context}\n\n[providers.local]\n{provider}\n"
    ))
    .unwrap();
    ActonAI::builder()
        .app_name("ollama-window")
        .apply_config(config)
        .unwrap()
        .launch()
        .await
}

/// The window each chat request named.
fn windows_named(machine: &Shared) -> Vec<Value> {
    machine
        .lock()
        .unwrap()
        .chats
        .iter()
        .map(|chat| chat["options"]["num_ctx"].clone())
        .collect()
}

fn loads(machine: &Shared) -> Vec<Option<usize>> {
    machine.lock().unwrap().loads.clone()
}

#[tokio::test]
async fn an_ollama_provider_is_given_a_window_to_work_in_and_every_request_names_it() {
    // A machine as most are: the server gives a model 4096 tokens.
    let (root, machine) = ollama(4_096, usize::MAX, vec![says("one"), says("two")]).await;
    // The address in the form every earlier release wanted it.
    let ai = launch(
        &format!("type = \"ollama\"\nbase_url = \"{root}/v1\"\nmodel = \"{MODEL}\""),
        "",
    )
    .await
    .expect("launch");

    let window = ai.context_window_for("local").expect("a window");
    assert_eq!(window.config().max_tokens, 16_384);
    assert_eq!(
        ai.context_window_source("local"),
        Some(ContextWindowSource::Server)
    );
    assert_eq!(ai.small_window_notice("local"), None);
    assert_eq!(loads(&machine), [None, Some(16_384)]);

    assert_eq!(ai.prompt("first").collect().await.unwrap().text, "one");
    assert_eq!(ai.prompt("second").collect().await.unwrap().text, "two");
    ai.shutdown().await.unwrap();

    assert_eq!(windows_named(&machine), [json!(16_384), json!(16_384)]);
    assert_eq!(
        loads(&machine),
        [None, Some(16_384)],
        "nothing is loaded again after the launch"
    );
}

#[tokio::test]
async fn a_summary_is_asked_for_with_the_same_window_as_the_turn_it_serves() {
    // Two tool results of 8000 characters outgrow a 4000-token window, so
    // the third round is preceded by a request for a summary.
    let script = vec![
        calls_dump("call-0", 0),
        calls_dump("call-1", 1),
        says("SUMMARY: two blobs of filler were read."),
        says("done"),
    ];
    let (root, machine) = ollama(4_096, usize::MAX, script).await;
    let ai = ActonAI::builder()
        .app_name("ollama-window-summary")
        .provider(ProviderConfig::ollama(MODEL).with_base_url(&root))
        .context_window(ContextWindow::new(ContextWindowConfig {
            max_tokens: 4_000,
            truncation_strategy: TruncationStrategy::KeepRecent,
            reserved_for_response: 0,
            tokens_per_char: 0.25,
        }))
        .compaction(
            CompactionConfig::default().with_keep_recent_turns(KeepRecentTurns::new(1).unwrap()),
        )
        .launch()
        .await
        .expect("launch");
    // A window handed over in code is the one the model is loaded with.
    assert_eq!(loads(&machine), [Some(4_000)]);

    let response = ai
        .prompt("dump everything")
        .system("You are terse.")
        .tool(
            "dump",
            "Returns a large blob of text",
            json!({
                "type": "object",
                "properties": {"which": {"type": "integer"}},
                "required": ["which"],
            }),
            |args: Value| async move {
                let which = args["which"].as_i64().unwrap_or_default();
                Ok(json!({ "blob": format!("{which}:{}", "z".repeat(8_000)) }))
            },
        )
        .max_tool_rounds(12)
        .collect()
        .await
        .expect("the loop finishes");
    ai.shutdown().await.unwrap();
    assert_eq!(response.text, "done");

    let chats = machine.lock().unwrap().chats.clone();
    assert_eq!(chats.len(), 4, "two tool rounds, a summary and the answer");
    let summaries: Vec<bool> = chats
        .iter()
        .map(|chat| {
            chat["messages"][0]["content"]
                .as_str()
                .is_some_and(|system| system.starts_with(COMPACTION_PROMPT))
        })
        .collect();
    assert_eq!(summaries, [false, false, true, false]);
    assert_eq!(windows_named(&machine), vec![json!(4_000); 4]);
    assert_eq!(loads(&machine), [Some(4_000)]);

    // The tool rounds went out and came back in Ollama's own shapes.
    assert_eq!(chats[0]["tools"][0]["function"]["name"], "dump");
    let answered = &chats[1]["messages"];
    let result = answered
        .as_array()
        .unwrap()
        .iter()
        .find(|message| message["role"] == "tool")
        .expect("the tool's result");
    assert_eq!(result["tool_call_id"], "call-0");
    assert_eq!(result["tool_name"], "dump");
}

#[tokio::test]
async fn a_window_set_for_the_provider_or_for_every_provider_is_the_one_loaded() {
    let (root, machine) = ollama(4_096, usize::MAX, vec![says("ok")]).await;
    let ai = launch(
        &format!(
            "type = \"ollama\"\nbase_url = \"{root}\"\nmodel = \"{MODEL}\"\n\
             context_window_tokens = 12000"
        ),
        "[context]\nmax_tokens = 24000",
    )
    .await
    .expect("launch");
    // The provider's own setting wins over the one for every provider.
    assert_eq!(loads(&machine), [Some(12_000)]);
    assert_eq!(
        ai.context_window_for("local").unwrap().config().max_tokens,
        12_000
    );
    assert_eq!(
        ai.context_window_source("local"),
        Some(ContextWindowSource::ProviderSetting)
    );
    ai.prompt("hi").collect().await.unwrap();
    ai.shutdown().await.unwrap();
    assert_eq!(windows_named(&machine), [json!(12_000)]);

    let (root, machine) = ollama(4_096, usize::MAX, vec![]).await;
    let ai = launch(
        &format!("type = \"ollama\"\nbase_url = \"{root}\"\nmodel = \"{MODEL}\""),
        "[context]\nmax_tokens = 24000",
    )
    .await
    .expect("launch");
    ai.shutdown().await.unwrap();
    assert_eq!(loads(&machine), [Some(24_000)]);
}

#[tokio::test]
async fn a_window_the_user_set_that_does_not_fit_stops_the_launch() {
    let (root, machine) = ollama(4_096, 16_384, vec![]).await;
    let error = launch(
        &format!(
            "type = \"ollama\"\nbase_url = \"{root}\"\nmodel = \"{MODEL}\"\n\
             context_window_tokens = 65536"
        ),
        "",
    )
    .await
    .expect_err("a model that cannot have the window it was given");

    let said = error.to_string();
    assert!(said.contains("providers.local"), "{said}");
    assert!(said.contains("65536"), "{said}");
    assert!(
        said.contains("insufficient memory"),
        "the server's words: {said}"
    );
    assert!(said.contains("context_window_tokens"), "{said}");
    assert_eq!(
        loads(&machine),
        [Some(65_536)],
        "a number the user chose is not made smaller for them"
    );
}

#[tokio::test]
async fn a_window_that_does_not_fit_when_none_was_set_is_made_smaller_and_the_launch_goes_on() {
    let (root, machine) = ollama(4_096, 10_000, vec![says("ok")]).await;
    let ai = launch(
        &format!("type = \"ollama\"\nbase_url = \"{root}\"\nmodel = \"{MODEL}\""),
        "",
    )
    .await
    .expect("launch");

    assert_eq!(loads(&machine), [None, Some(16_384), Some(8_192)]);
    assert_eq!(
        ai.context_window_for("local").unwrap().config().max_tokens,
        8_192
    );
    ai.prompt("hi").collect().await.unwrap();
    ai.shutdown().await.unwrap();
    assert_eq!(windows_named(&machine), [json!(8_192)]);
}

#[tokio::test]
async fn an_ollama_provider_pointed_at_another_server_stops_the_launch_and_says_what_to_set() {
    // llama.cpp, LM Studio and vLLM serve `/v1` and none of Ollama's API.
    let router = Router::new().route(
        "/v1/models",
        get(|| async { Json(json!({"object": "list", "data": [{"id": MODEL}]})) }),
    );
    let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let root = format!("http://{}", socket.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(socket, router).await });

    let error = launch(
        &format!("type = \"ollama\"\nbase_url = \"{root}/v1\"\nmodel = \"{MODEL}\""),
        "",
    )
    .await
    .expect_err("not an Ollama server");

    let said = error.to_string();
    assert!(said.contains("providers.local"), "{said}");
    assert!(said.contains("type = \"openai-compatible\""), "{said}");
    assert!(
        said.contains(&format!("base_url = \"{root}/v1\"")),
        "{said}"
    );
}

#[tokio::test]
async fn a_runtime_that_manages_no_window_asks_the_server_for_none() {
    let (root, machine) = ollama(4_096, usize::MAX, vec![says("ok")]).await;
    let ai = ActonAI::builder()
        .app_name("ollama-window-off")
        .provider(ProviderConfig::ollama(MODEL).with_base_url(&root))
        .without_context_window()
        .launch()
        .await
        .expect("launch");
    ai.prompt("hi").collect().await.unwrap();
    ai.shutdown().await.unwrap();

    assert!(loads(&machine).is_empty());
    assert_eq!(windows_named(&machine), [Value::Null]);
}

// =============================================================================
// A window settled after the runtime stopped waiting
// =============================================================================

/// A client whose server takes its time to settle a window, and which
/// records the window each request named.
#[derive(Debug)]
struct SlowToSettle {
    /// Opened when the server is done.
    settled: tokio::sync::Semaphore,
    named: Mutex<Vec<Option<usize>>>,
}

#[acton_ai::llm::async_trait]
impl acton_ai::llm::LLMClient for SlowToSettle {
    async fn send_request(
        &self,
        request: acton_ai::llm::ClientRequest<'_>,
    ) -> Result<acton_ai::llm::LLMClientResponse, acton_ai::llm::LLMError> {
        self.named.lock().unwrap().push(request.context_window);
        Ok(acton_ai::llm::LLMClientResponse::new(
            "ok",
            StopReason::EndTurn,
        ))
    }

    async fn settle_window(
        &self,
        _wanted: Option<usize>,
    ) -> Result<Option<acton_llm::WindowSettlement>, acton_ai::llm::LLMError> {
        let _done = self.settled.acquire().await.unwrap();
        Ok(Some(acton_llm::WindowSettlement::per_request(16_384)))
    }

    fn provider_name(&self) -> &'static str {
        "slow"
    }
}

async fn slow_runtime(app: &str) -> (ActonAI, Arc<SlowToSettle>) {
    let client = Arc::new(SlowToSettle {
        settled: tokio::sync::Semaphore::new(0),
        named: Mutex::new(Vec::new()),
    });
    // A window in code, so the launch itself asks the client nothing.
    let ai = ActonAI::builder()
        .app_name(app)
        .provider_client("slow", ProviderConfig::custom("model"), client.clone())
        .context_window(ContextWindow::new(ContextWindowConfig::default()))
        .launch()
        .await
        .expect("launch");
    (ai, client)
}

#[tokio::test]
async fn a_window_settled_after_the_runtime_stopped_waiting_does_not_replace_the_one_in_use() {
    use acton_ai::llm::{DescribeModel, HoldWindow};

    let (ai, client) = slow_runtime("ollama-window-late").await;
    let provider = ai.provider_handle();

    // The question is out and the server has not answered.
    let asking = provider.clone();
    let answer = tokio::spawn(async move { asking.ask(DescribeModel::default()).await });
    // The runtime stops waiting and starts with 8192.
    provider.send(HoldWindow { tokens: 8_192 }).await;
    // Now the server settles 16,384. The answer comes from the handler that
    // took the settlement, so it has run by the time the answer is here.
    client.settled.add_permits(1);
    let described = answer.await.unwrap().expect("the provider answers");
    assert_eq!(
        described.limits.map(|limits| limits.context_tokens),
        Some(16_384)
    );

    ai.prompt("hi").collect().await.unwrap();
    ai.shutdown().await.unwrap();
    assert_eq!(
        *client.named.lock().unwrap(),
        [Some(8_192)],
        "the history is trimmed to 8192, so that is what the model is asked for"
    );
}

#[tokio::test]
async fn a_window_settled_in_time_is_the_one_named() {
    use acton_ai::llm::DescribeModel;

    let (ai, client) = slow_runtime("ollama-window-in-time").await;
    client.settled.add_permits(1);
    ai.provider_handle()
        .ask(DescribeModel::default())
        .await
        .expect("the provider answers");
    ai.prompt("hi").collect().await.unwrap();
    ai.shutdown().await.unwrap();
    assert_eq!(*client.named.lock().unwrap(), [Some(16_384)]);
}

#[tokio::test]
async fn a_size_the_model_cannot_have_leaves_a_running_provider_its_window() {
    // An application may ask a running provider for another size. One the
    // model cannot be loaded with is refused, and the size in use stays.
    let (root, machine) = ollama(4_096, 16_384, vec![says("one"), says("two")]).await;
    let ai = launch(
        &format!("type = \"ollama\"\nbase_url = \"{root}\"\nmodel = \"{MODEL}\""),
        "",
    )
    .await
    .expect("launch");
    assert_eq!(ai.prompt("first").collect().await.unwrap().text, "one");

    let provider = ai.provider_handle_named("local").expect("the provider");
    let described = provider
        .ask(DescribeModel::wanting(Some(65_536)))
        .await
        .expect("answered");
    let refusal = described.refusal.expect("it does not fit");
    assert!(refusal.contains("insufficient memory"), "{refusal}");

    // The next request names the window the history is still trimmed to.
    // Naming none would leave the server to load its own default and cut
    // what does not fit without a word.
    assert_eq!(ai.prompt("second").collect().await.unwrap().text, "two");
    assert_eq!(windows_named(&machine), [json!(16_384), json!(16_384)]);
    ai.shutdown().await.unwrap();
}

// =============================================================================
// A window set while the runtime runs
// =============================================================================

/// Hears what the limits keeper says about a window and hands it to the
/// test: that it changed, or that the provider keeps the one it had.
#[acton_actor]
struct Listener {
    changed: Option<tokio::sync::mpsc::UnboundedSender<LimitsChanged>>,
    kept: Option<tokio::sync::mpsc::UnboundedSender<WindowKept>>,
}

type Hears<T> = tokio::sync::mpsc::UnboundedReceiver<T>;

async fn listen(ai: &ActonAI) -> (ActorHandle, Hears<LimitsChanged>, Hears<WindowKept>) {
    let (changed, hears_changed) = tokio::sync::mpsc::unbounded_channel();
    let (kept, hears_kept) = tokio::sync::mpsc::unbounded_channel();
    let mut runtime = ai.runtime().clone();
    let mut listener = runtime.new_actor::<Listener>();
    listener.model.changed = Some(changed);
    listener.model.kept = Some(kept);
    listener.mutate_on_sync::<LimitsChanged>(|actor, envelope| {
        if let Some(changed) = &actor.model.changed {
            let _ = changed.send(envelope.message().clone());
        }
    });
    listener.mutate_on_sync::<WindowKept>(|actor, envelope| {
        if let Some(kept) = &actor.model.kept {
            let _ = kept.send(envelope.message().clone());
        }
    });
    listener.handle().subscribe::<LimitsChanged>().await;
    listener.handle().subscribe::<WindowKept>().await;
    (listener.start().await, hears_changed, hears_kept)
}

async fn set_window(ai: &ActonAI, tokens: i64) {
    set(ai, [window_of(tokens)]).await;
}

fn window_of(tokens: i64) -> SettingChange {
    SettingChange::set(["providers", "local", "context_window_tokens"], tokens)
}

async fn set(ai: &ActonAI, changes: impl IntoIterator<Item = SettingChange>) {
    let outcome = ai
        .change_settings(ChangeSettings::for_this_run(changes, Caller::Person))
        .await
        .expect("answered");
    assert!(
        matches!(outcome, SettingsOutcome::Changed { .. }),
        "{outcome:?}"
    );
}

#[tokio::test]
async fn a_window_set_while_running_is_loaded_and_named_from_the_next_request() {
    let (root, machine) = ollama(4_096, usize::MAX, vec![says("one"), says("two")]).await;
    let ai = launch(
        &format!("type = \"ollama\"\nbase_url = \"{root}\"\nmodel = \"{MODEL}\""),
        "",
    )
    .await
    .expect("launch");
    assert!(ai.windows_follow_configuration());
    assert_eq!(ai.prompt("first").collect().await.unwrap().text, "one");
    let (listener, mut changed, _kept) = listen(&ai).await;

    set_window(&ai, 32_768).await;
    // The server is asked from a task. The window moves when it has
    // loaded the model with the new one.
    let heard = changed.recv().await.expect("the limits changed");
    assert_eq!(heard.windows, ["local"]);
    let window = ai.context_window_for("local").expect("a window");
    assert_eq!(window.config().max_tokens, 32_768);
    assert_eq!(
        ai.context_window_source("local"),
        Some(ContextWindowSource::ProviderSetting)
    );
    assert_eq!(loads(&machine), [None, Some(16_384), Some(32_768)]);

    assert_eq!(ai.prompt("second").collect().await.unwrap().text, "two");
    assert_eq!(windows_named(&machine), [json!(16_384), json!(32_768)]);

    listener.stop().await.unwrap();
    ai.shutdown().await.unwrap();
}

/// A turn cuts its history to the window it began with. Its later requests
/// name that size too, or a server given a smaller one would cut them again.
#[tokio::test]
async fn a_turn_names_the_window_it_began_with_until_it_ends() {
    let script = vec![calls_dump("call-0", 0), says("done"), says("next")];
    let (root, machine) = ollama(4_096, usize::MAX, script).await;
    let ai = launch(
        &format!(
            "type = \"ollama\"\nbase_url = \"{root}\"\nmodel = \"{MODEL}\"\n\
             context_window_tokens = 32000"
        ),
        "",
    )
    .await
    .expect("launch");
    let (listener, mut changed, _) = listen(&ai).await;
    let changed_meanwhile = Arc::new(tokio::sync::Semaphore::new(0));
    let running = Arc::new(tokio::sync::Semaphore::new(0));

    let (go_on, runs) = (changed_meanwhile.clone(), running.clone());
    let turn = ai
        .prompt("look")
        .tool(
            "dump",
            "Waits for the test",
            json!({"type": "object", "properties": {"which": {"type": "integer"}}}),
            move |_args: Value| {
                let (go_on, runs) = (go_on.clone(), runs.clone());
                async move {
                    runs.add_permits(1);
                    go_on.acquire().await.expect("it stays open").forget();
                    Ok(json!("looked"))
                }
            },
        )
        .collect();
    let change = async {
        running.acquire().await.expect("it stays open").forget();
        set_window_and_be_heard(&ai, &mut changed, 16_000).await;
        // The window moves once the server has loaded the model with it.
        // The turn asks again only after that, and so does the next one.
        let heard = changed.recv().await.expect("the window changed");
        assert_eq!(heard.windows, ["local"]);
        changed_meanwhile.add_permits(1);
    };
    let (answer, ()) = tokio::join!(turn, change);
    assert_eq!(answer.expect("the turn ends").text, "done");
    ai.prompt("next").collect().await.expect("the next turn");

    listener.stop().await.expect("the listener stops");
    ai.shutdown().await.unwrap();
    assert_eq!(
        windows_named(&machine),
        [json!(32_000), json!(32_000), json!(16_000)]
    );
}

/// A model that joins while the runtime runs is loaded with a window before
/// anyone can use it, and one that can't have the window set for it doesn't
/// join.
#[tokio::test]
async fn a_model_added_while_running_has_its_window_first_or_is_refused() {
    let (root, machine) = ollama(4_096, 16_384, vec![says("from the second")]).await;
    let ai = launch(
        &format!("type = \"ollama\"\nbase_url = \"{root}\"\nmodel = \"{MODEL}\""),
        "",
    )
    .await
    .expect("launch");
    let before = loads(&machine).len();

    let too_large = [
        "providers",
        "local",
        "models",
        SECOND_MODEL,
        "context_window_tokens",
    ];
    set(&ai, [SettingChange::set(too_large, 65_536)]).await;
    let error = ai
        .add_model("local", SECOND_MODEL)
        .await
        .expect_err("it does not fit")
        .to_string();
    assert!(error.contains("insufficient memory"), "{error}");
    let name = format!("local/{SECOND_MODEL}");
    assert!(!ai.has_provider(&name));
    assert!(ai.context_window_for(&name).is_none());

    set(&ai, [SettingChange::set(too_large, 8_192)]).await;
    let added = ai
        .add_model("local", SECOND_MODEL)
        .await
        .expect("it fits now");
    assert_eq!(added.name, name);
    let window = ai.context_window_for(&name).expect("a window");
    assert_eq!(window.config().max_tokens, 8_192);
    assert_eq!(loads(&machine)[before..], [Some(65_536), Some(8_192)]);

    let answer = ai.prompt("hello").provider(&name).collect().await;
    assert_eq!(answer.expect("it answers").text, "from the second");
    assert_eq!(windows_named(&machine), [json!(8_192)]);
    assert_eq!(
        machine.lock().unwrap().chats[0]["model"],
        json!(SECOND_MODEL)
    );
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_window_set_while_running_that_does_not_fit_leaves_the_one_in_use() {
    let (root, machine) = ollama(4_096, 16_384, vec![says("one")]).await;
    let ai = launch(
        &format!("type = \"ollama\"\nbase_url = \"{root}\"\nmodel = \"{MODEL}\""),
        "",
    )
    .await
    .expect("launch");
    let (listener, _changed, mut kept) = listen(&ai).await;

    set_window(&ai, 65_536).await;
    let heard = kept.recv().await.expect("the window was kept");
    assert_eq!(heard.provider, "local");
    assert!(
        heard.reason.contains("insufficient memory"),
        "the server's words: {}",
        heard.reason
    );
    let window = ai.context_window_for("local").expect("a window");
    assert_eq!(window.config().max_tokens, 16_384);
    assert_eq!(
        ai.context_window_source("local"),
        Some(ContextWindowSource::Server)
    );

    // The model still answers, in the window it was loaded with.
    assert_eq!(ai.prompt("first").collect().await.unwrap().text, "one");
    assert_eq!(windows_named(&machine), [json!(16_384)]);

    listener.stop().await.unwrap();
    ai.shutdown().await.unwrap();
}

// =============================================================================
// A window set again while the server is still being asked
// =============================================================================

/// Makes every load from here on wait for [`answer_one`], and returns the
/// count of loads that reach the server.
fn hold_loads(machine: &Shared) -> (Arc<tokio::sync::Semaphore>, Arc<tokio::sync::Semaphore>) {
    let mut machine = machine.lock().unwrap();
    let gate = Arc::new(tokio::sync::Semaphore::new(0));
    machine.gate = Some(gate.clone());
    // The loads of the launch are not waited for.
    let arrived = Arc::new(tokio::sync::Semaphore::new(0));
    machine.arrived = arrived.clone();
    (gate, arrived)
}

/// Sets the window and waits until the limits keeper has heard of it.
///
/// A change is answered by the configuration keeper, and the limits keeper
/// hears of it a moment later. An answer the server gives in between is to
/// the size still wanted as far as the limits keeper knows, and is taken.
/// The round limit is changed with the window because it counts at once:
/// its event says that the change has arrived, while the server is held.
async fn set_window_and_be_heard(ai: &ActonAI, changed: &mut Hears<LimitsChanged>, tokens: i64) {
    let rounds = SettingChange::set(["defaults", "max_tool_rounds"], 7);
    set(ai, [window_of(tokens), rounds]).await;
    let heard = changed.recv().await.expect("the round limit changed");
    assert!(heard.rounds, "{heard:?}");
    assert!(heard.windows.is_empty(), "{heard:?}");
}

/// Waits until one more load has reached the server.
async fn a_load_arrives(arrived: &tokio::sync::Semaphore) {
    arrived.acquire().await.expect("counted").forget();
}

#[tokio::test]
async fn a_size_wanted_again_while_another_is_asked_for_is_asked_for_again() {
    let (root, machine) = ollama(4_096, usize::MAX, vec![says("one")]).await;
    let ai = launch(
        &format!("type = \"ollama\"\nbase_url = \"{root}\"\nmodel = \"{MODEL}\""),
        "",
    )
    .await
    .expect("launch");
    let (listener, mut changed, _kept) = listen(&ai).await;
    let (gate, arrived) = hold_loads(&machine);

    set_window(&ai, 32_768).await;
    a_load_arrives(&arrived).await;
    gate.add_permits(1);
    assert_eq!(changed.recv().await.expect("changed").windows, ["local"]);

    // The server is asked for 8,192 and takes its time. Meanwhile 32,768
    // is wanted again, a size the server has answered for.
    set_window(&ai, 8_192).await;
    a_load_arrives(&arrived).await;
    set_window_and_be_heard(&ai, &mut changed, 32_768).await;
    gate.add_permits(1);
    // The answer for 8,192 moved the provider, so the server is asked for
    // 32,768 once more: only its answer moves the provider back.
    a_load_arrives(&arrived).await;
    assert_eq!(
        loads(&machine)[2..],
        [Some(32_768), Some(8_192), Some(32_768)]
    );
    // The runtime never trimmed to 8,192.
    let window = ai.context_window_for("local").expect("a window");
    assert_eq!(window.config().max_tokens, 32_768);

    // One more size while that question is open: it is asked for when the
    // open one is answered, and it is the one both sides end on.
    set_window(&ai, 65_536).await;
    gate.add_permits(2);
    assert_eq!(changed.recv().await.expect("changed").windows, ["local"]);
    let window = ai.context_window_for("local").expect("a window");
    assert_eq!(window.config().max_tokens, 65_536);
    assert_eq!(loads(&machine).last(), Some(&Some(65_536)));

    assert_eq!(ai.prompt("first").collect().await.unwrap().text, "one");
    assert_eq!(windows_named(&machine), [json!(65_536)]);
    assert!(changed.try_recv().is_err(), "nothing else moved");

    listener.stop().await.unwrap();
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_refusal_for_a_size_no_longer_wanted_is_followed_by_the_size_that_is() {
    let (root, machine) = ollama(4_096, 40_000, vec![says("one")]).await;
    let ai = launch(
        &format!("type = \"ollama\"\nbase_url = \"{root}\"\nmodel = \"{MODEL}\""),
        "",
    )
    .await
    .expect("launch");
    let (listener, mut changed, mut kept) = listen(&ai).await;
    let (gate, arrived) = hold_loads(&machine);

    // More than the model can have, and while the server finds that out
    // a size it can have is set.
    set_window(&ai, 65_536).await;
    a_load_arrives(&arrived).await;
    set_window_and_be_heard(&ai, &mut changed, 32_768).await;
    gate.add_permits(1);
    a_load_arrives(&arrived).await;
    gate.add_permits(1);

    assert_eq!(changed.recv().await.expect("changed").windows, ["local"]);
    let window = ai.context_window_for("local").expect("a window");
    assert_eq!(window.config().max_tokens, 32_768);
    assert_eq!(loads(&machine)[2..], [Some(65_536), Some(32_768)]);
    // Nobody wanted 65,536 any more when it was refused.
    assert!(kept.try_recv().is_err(), "no size was kept");

    assert_eq!(ai.prompt("first").collect().await.unwrap().text, "one");
    assert_eq!(windows_named(&machine), [json!(32_768)]);

    listener.stop().await.unwrap();
    ai.shutdown().await.unwrap();
}
