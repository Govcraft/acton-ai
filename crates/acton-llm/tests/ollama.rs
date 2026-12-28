#![cfg(feature = "transport")]
//! The client for Ollama's own API, against a server that behaves the way
//! Ollama 0.40 was seen to.
//!
//! The server here keeps what a real one keeps: the window the model is
//! loaded with, how much memory there is, and whether there is a video
//! card. Each test sets those and asserts on what the client asked for and
//! what it settled on.
//!
//! Nothing waits on time. A load answers at once.

use acton_llm::{
    build_client, ClientRequest, LLMClient, LLMError, LLMStreamEvent, Message, ModelLimits,
    ProviderConfig, StopReason, ToolCall, ToolDefinition, WindowSettlement, OLLAMA_DEFAULT_WINDOW,
    OLLAMA_WORKABLE_WINDOW,
};
use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use futures::TryStreamExt;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;

const MODEL: &str = "qwen3:4b";

/// What a pretend Ollama server knows and remembers.
#[derive(Debug, Clone)]
struct Machine {
    /// The most the model was trained to take.
    trained: usize,
    /// The window a load that names none gets.
    default_window: usize,
    /// The largest window the model can be loaded with at all.
    fits_memory: usize,
    /// The largest window that keeps the model in video memory. `None` for a
    /// machine with no video card.
    fits_video_memory: Option<usize>,
    /// The window the model is loaded with now.
    loaded: Option<usize>,
    /// A `num_ctx` the model's Modelfile pins.
    pinned: Option<usize>,
    /// Whether Ollama runs the model on another machine.
    remote: bool,
    /// Whether the server has the model.
    has_model: bool,
    /// What `/api/chat` answers with.
    reply: Reply,
    /// Every load that was asked for: the window named, if one was.
    loads: Vec<Option<usize>>,
    /// Every chat request's body and authorization header.
    chats: Vec<(Value, Option<String>)>,
}

#[derive(Debug, Clone)]
enum Reply {
    /// These lines, as the body.
    Lines(Vec<Value>),
    /// This status and body.
    Refusal(u16, String),
}

impl Default for Machine {
    fn default() -> Self {
        Self {
            trained: 262_144,
            default_window: 4_096,
            fits_memory: usize::MAX,
            fits_video_memory: None,
            loaded: None,
            pinned: None,
            remote: false,
            has_model: true,
            reply: Reply::Lines(vec![json!({
                "model": MODEL,
                "message": {"role": "assistant", "content": "Hi."},
                "done": true,
                "done_reason": "stop",
                "prompt_eval_count": 11,
                "eval_count": 3,
            })]),
            loads: Vec::new(),
            chats: Vec::new(),
        }
    }
}

type Shared = Arc<Mutex<Machine>>;

fn refused(status: u16, error: &str) -> Response {
    (
        StatusCode::from_u16(status).unwrap(),
        Json(json!({ "error": error })),
    )
        .into_response()
}

async fn show(State(machine): State<Shared>, Json(body): Json<Value>) -> Response {
    let machine = machine.lock().unwrap();
    assert_eq!(body["model"], MODEL);
    if !machine.has_model {
        return refused(404, &format!("model '{MODEL}' not found"));
    }
    let mut shown = json!({
        "parameters": match machine.pinned {
            Some(pinned) => format!("num_ctx {pinned}\nstop \"<|im_end|>\""),
            None => "stop \"<|im_end|>\"".to_string(),
        },
        "model_info": {"qwen3.context_length": machine.trained, "qwen3.block_count": 36},
        "capabilities": ["completion", "tools", "thinking"],
    });
    if machine.remote {
        shown["remote_model"] = json!("qwen3:4b");
        shown["remote_host"] = json!("https://ollama.com:443");
    }
    Json(shown).into_response()
}

async fn ps(State(machine): State<Shared>) -> Response {
    let machine = machine.lock().unwrap();
    let models: Vec<Value> = machine
        .loaded
        .iter()
        .map(|&window| {
            let size = 3_000_000_000_u64 + window as u64 * 100_000;
            let in_video_memory = match machine.fits_video_memory {
                None => 0,
                Some(fits) if window <= fits => size,
                Some(_) => size / 2,
            };
            json!({
                "name": MODEL,
                "model": MODEL,
                "size": size,
                "size_vram": in_video_memory,
                "context_length": window,
            })
        })
        .collect();
    Json(json!({ "models": models })).into_response()
}

async fn generate(State(machine): State<Shared>, Json(body): Json<Value>) -> Response {
    let mut machine = machine.lock().unwrap();
    assert_eq!(body["model"], MODEL);
    assert!(body.get("prompt").is_none(), "a load sends no prompt");
    let named = body["options"]["num_ctx"].as_u64().map(|n| n as usize);
    machine.loads.push(named);
    // A window past what the model was trained for is cut to it, silently.
    let window = named.unwrap_or(machine.default_window).min(machine.trained);
    if window > machine.fits_memory {
        return refused(
            500,
            "llama-server process has terminated: exit status 1: ggml_aligned_malloc: \
             insufficient memory (attempted to allocate 36864.00 MB)\n\
             ggml_backend_cpu_buffer_type_alloc_buffer: failed to allocate buffer of size 9\n\
             llama_init_from_model: failed to initialize the context",
        );
    }
    machine.loaded = Some(window);
    Json(json!({"model": MODEL, "response": "", "done": true, "done_reason": "load"}))
        .into_response()
}

async fn chat(
    State(machine): State<Shared>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let mut machine = machine.lock().unwrap();
    let key = headers
        .get("authorization")
        .and_then(|value| value.to_str().ok())
        .map(str::to_string);
    machine.chats.push((body, key));
    match machine.reply.clone() {
        Reply::Lines(lines) => lines
            .iter()
            .map(|line| format!("{line}\n"))
            .collect::<String>()
            .into_response(),
        Reply::Refusal(status, body) => {
            (StatusCode::from_u16(status).unwrap(), body).into_response()
        }
    }
}

/// Serves a pretend Ollama and returns its address and its state.
async fn ollama(machine: Machine) -> (String, Shared) {
    let machine = Arc::new(Mutex::new(machine));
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
    (serve(router).await, machine)
}

async fn serve(router: Router) -> String {
    let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let root = format!("http://{}", socket.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(socket, router).await });
    root
}

fn client_at(root: &str) -> Arc<dyn LLMClient> {
    build_client(&ProviderConfig::ollama(MODEL).with_base_url(root)).unwrap()
}

/// What the client settles with a machine, and the loads it asked for.
async fn settled(
    machine: Machine,
    wanted: Option<usize>,
) -> (
    Result<Option<WindowSettlement>, LLMError>,
    Vec<Option<usize>>,
) {
    let (root, machine) = ollama(machine).await;
    let settlement = client_at(&root).settle_window(wanted).await;
    let loads = machine.lock().unwrap().loads.clone();
    (settlement, loads)
}

fn window(settlement: Result<Option<WindowSettlement>, LLMError>) -> WindowSettlement {
    settlement
        .expect("the window settles")
        .expect("the server answered")
}

// =============================================================================
// Choosing a window when none is set
// =============================================================================

#[tokio::test]
async fn a_small_default_is_raised_to_a_window_an_agent_can_work_in() {
    // What most machines give: 4096 tokens, and room for more.
    let (settlement, loads) = settled(Machine::default(), None).await;
    let settlement = window(settlement);

    assert_eq!(settlement.limits, ModelLimits::new(OLLAMA_DEFAULT_WINDOW));
    assert_eq!(settlement.per_request, Some(16_384));
    assert!(settlement.notices.is_empty(), "{:?}", settlement.notices);
    // The server's default is only known once the model is loaded with it.
    assert_eq!(loads, [None, Some(16_384)]);
}

#[tokio::test]
async fn a_server_that_already_gives_a_large_window_is_left_alone() {
    // A machine with 24 GiB of video memory or more, or one whose owner set
    // OLLAMA_CONTEXT_LENGTH.
    for given in [8_192, 32_768, 262_144] {
        let machine = Machine {
            default_window: given,
            ..Machine::default()
        };
        let (settlement, loads) = settled(machine, None).await;
        let settlement = window(settlement);
        assert_eq!(settlement.per_request, Some(given));
        assert!(settlement.notices.is_empty());
        assert_eq!(loads, [None], "a window of {given} is not asked to change");
    }
}

#[tokio::test]
async fn a_model_another_program_holds_with_a_workable_window_is_not_loaded_again() {
    let machine = Machine {
        loaded: Some(OLLAMA_WORKABLE_WINDOW),
        ..Machine::default()
    };
    let (settlement, loads) = settled(machine, None).await;
    assert_eq!(window(settlement).per_request, Some(8_192));
    assert!(loads.is_empty(), "{loads:?}");
}

#[tokio::test]
async fn a_model_running_with_the_small_default_is_loaded_with_more() {
    let machine = Machine {
        loaded: Some(4_096),
        ..Machine::default()
    };
    let (settlement, loads) = settled(machine, None).await;
    assert_eq!(window(settlement).per_request, Some(16_384));
    // It is running, so what the server gives it is already known.
    assert_eq!(loads, [Some(16_384)]);
}

#[tokio::test]
async fn a_window_that_does_not_fit_in_memory_gives_way_to_a_smaller_one() {
    let machine = Machine {
        fits_memory: 10_000,
        ..Machine::default()
    };
    let (settlement, loads) = settled(machine, None).await;
    let settlement = window(settlement);

    assert_eq!(settlement.per_request, Some(OLLAMA_WORKABLE_WINDOW));
    assert_eq!(loads, [None, Some(16_384), Some(8_192)]);
    assert_eq!(settlement.notices.len(), 1);
    let notice = &settlement.notices[0];
    assert!(
        notice.contains("could not be loaded with a 16384-token"),
        "{notice}"
    );
    assert!(
        notice.contains("insufficient memory"),
        "the server's words: {notice}"
    );
    assert!(notice.contains("loaded with 8192"), "{notice}");
    assert!(notice.contains("context_window_tokens"), "{notice}");
}

#[tokio::test]
async fn when_nothing_larger_fits_the_servers_window_stands_and_the_user_is_told_why() {
    let machine = Machine {
        fits_memory: 5_000,
        ..Machine::default()
    };
    let (settlement, loads) = settled(machine, None).await;
    let settlement = window(settlement);

    assert_eq!(settlement.per_request, Some(4_096));
    assert_eq!(loads, [None, Some(16_384), Some(8_192)]);
    let notice = &settlement.notices[0];
    assert!(
        notice.contains("larger than the server's 4096 tokens"),
        "{notice}"
    );
    assert!(
        notice.contains("insufficient memory"),
        "the server's words: {notice}"
    );
}

#[tokio::test]
async fn a_model_trained_for_less_is_asked_for_no_more_than_it_takes() {
    let machine = Machine {
        trained: 6_000,
        ..Machine::default()
    };
    let (settlement, loads) = settled(machine, None).await;
    assert_eq!(window(settlement).per_request, Some(6_000));
    assert_eq!(loads, [None, Some(6_000)]);
}

#[tokio::test]
async fn a_window_the_modelfile_pins_is_kept_without_loading_anything() {
    let machine = Machine {
        pinned: Some(6_000),
        ..Machine::default()
    };
    let (settlement, loads) = settled(machine, None).await;
    assert_eq!(window(settlement).per_request, Some(6_000));
    assert!(loads.is_empty(), "{loads:?}");
}

// -- a model that spills out of video memory -------------------------------

#[tokio::test]
async fn a_window_that_pushes_the_model_out_of_video_memory_gives_way_to_one_that_does_not() {
    let machine = Machine {
        fits_video_memory: Some(10_000),
        ..Machine::default()
    };
    let (settlement, loads) = settled(machine, None).await;
    let settlement = window(settlement);

    assert_eq!(settlement.per_request, Some(8_192));
    assert_eq!(loads, [None, Some(16_384), Some(8_192)]);
    let notice = &settlement.notices[0];
    assert!(notice.contains("does not fit in video memory"), "{notice}");
    assert!(notice.contains("loaded with 8192"), "{notice}");
}

#[tokio::test]
async fn a_model_that_spills_at_any_window_keeps_the_larger_one() {
    // A model too large for the card spills at the server's default too.
    // A smaller window would not undo that, so none is tried.
    let machine = Machine {
        fits_video_memory: Some(1_000),
        ..Machine::default()
    };
    let (settlement, loads) = settled(machine, None).await;
    let settlement = window(settlement);

    assert_eq!(settlement.per_request, Some(16_384));
    assert_eq!(loads, [None, Some(16_384)]);
    assert!(settlement.notices.is_empty(), "{:?}", settlement.notices);
}

#[tokio::test]
async fn a_spill_alone_never_takes_the_window_below_a_workable_one() {
    // In video memory at 4096 and at nothing an agent can work in.
    let machine = Machine {
        fits_video_memory: Some(5_000),
        ..Machine::default()
    };
    let (settlement, loads) = settled(machine, None).await;
    let settlement = window(settlement);

    assert_eq!(
        settlement.per_request,
        Some(16_384),
        "slow with room to work"
    );
    assert_eq!(loads, [None, Some(16_384), Some(8_192)]);
    let notice = &settlement.notices[0];
    assert!(notice.contains("part of it runs on the CPU"), "{notice}");
}

#[tokio::test]
async fn a_machine_with_no_video_card_has_nothing_to_spill_out_of() {
    let (settlement, _) = settled(Machine::default(), None).await;
    assert!(window(settlement).notices.is_empty());
}

// =============================================================================
// A window the user set
// =============================================================================

#[tokio::test]
async fn a_window_the_user_set_is_asked_for_as_it_is() {
    for wanted in [2_048, 12_000, 65_536] {
        let (settlement, loads) = settled(Machine::default(), Some(wanted)).await;
        let settlement = window(settlement);
        assert_eq!(settlement.per_request, Some(wanted));
        assert_eq!(settlement.limits, ModelLimits::new(wanted));
        assert_eq!(loads, [Some(wanted)]);
    }
}

#[tokio::test]
async fn a_model_already_loaded_with_the_users_window_is_not_loaded_again() {
    let machine = Machine {
        loaded: Some(12_000),
        ..Machine::default()
    };
    let (settlement, loads) = settled(machine, Some(12_000)).await;
    assert_eq!(window(settlement).per_request, Some(12_000));
    assert!(loads.is_empty(), "{loads:?}");
}

#[tokio::test]
async fn a_users_window_that_does_not_fit_is_an_error_and_nothing_smaller_is_tried() {
    let machine = Machine {
        fits_memory: 16_384,
        ..Machine::default()
    };
    let (settlement, loads) = settled(machine, Some(65_536)).await;
    let error = settlement.expect_err("a window that does not fit");

    assert_eq!(
        loads,
        [Some(65_536)],
        "a number the user chose is not shrunk"
    );
    let said = error.to_string();
    assert!(said.contains("context_window_tokens"), "{said}");
    assert!(said.contains("65536"), "{said}");
    assert!(
        said.contains("insufficient memory"),
        "the server's words: {said}"
    );
    assert!(said.contains("takes more memory"), "{said}");
    assert!(
        !said.contains("llama_init_from_model"),
        "only the first line of the runner's output: {said}"
    );
}

#[tokio::test]
async fn a_users_window_past_what_the_model_takes_is_refused_before_any_load() {
    let machine = Machine {
        trained: 40_960,
        ..Machine::default()
    };
    let (settlement, loads) = settled(machine, Some(2_097_152)).await;
    let said = settlement
        .expect_err("more than the model takes")
        .to_string();

    assert!(loads.is_empty(), "{loads:?}");
    assert!(said.contains("at most 40960 tokens"), "{said}");
    assert!(said.contains("2097152"), "{said}");
}

#[tokio::test]
async fn a_window_written_by_hand_in_extra_body_is_a_window_the_user_set() {
    let by_hand = |tokens: usize| {
        ProviderConfig::ollama(MODEL)
            .with_extra_body(json!({"options": {"num_ctx": tokens}, "keep_alive": "10m"}))
            .unwrap()
    };

    let (root, machine) = ollama(Machine::default()).await;
    let client = build_client(&by_hand(12_000).with_base_url(&root)).unwrap();
    let settlement = window(client.settle_window(None).await);
    assert_eq!(settlement.per_request, Some(12_000));
    assert_eq!(machine.lock().unwrap().loads, [Some(12_000)]);
    // The same size set both ways is one setting.
    let settlement = window(client.settle_window(Some(12_000)).await);
    assert_eq!(settlement.per_request, Some(12_000));

    // Two sizes cannot both be honoured, and neither is chosen silently.
    let said = client
        .settle_window(Some(32_768))
        .await
        .expect_err("two windows")
        .to_string();
    assert!(said.contains("`options.num_ctx` is 12000"), "{said}");
    assert!(said.contains("set to 32768"), "{said}");
    assert!(said.contains("context_window_tokens"), "{said}");

    // The rest of what was written by hand goes out as written.
    let messages = [Message::user("hi")];
    client
        .send_request(ClientRequest::new(&messages).context_window(12_000))
        .await
        .unwrap();
    let (body, _) = machine.lock().unwrap().chats[0].clone();
    assert_eq!(body["keep_alive"], "10m");
    assert_eq!(body["options"]["num_ctx"], 12_000);
}

#[tokio::test]
async fn a_users_window_that_spills_is_kept_and_the_user_is_told() {
    let machine = Machine {
        fits_video_memory: Some(10_000),
        ..Machine::default()
    };
    let (settlement, loads) = settled(machine, Some(32_768)).await;
    let settlement = window(settlement);

    assert_eq!(settlement.per_request, Some(32_768));
    assert_eq!(loads, [Some(32_768)]);
    let notice = &settlement.notices[0];
    assert!(notice.contains("runs on the CPU"), "{notice}");
}

// =============================================================================
// Servers that are not a local Ollama with the model
// =============================================================================

#[tokio::test]
async fn a_model_ollama_runs_elsewhere_has_the_window_it_has_there() {
    let machine = Machine {
        remote: true,
        trained: 131_072,
        ..Machine::default()
    };
    for wanted in [None, Some(32_768)] {
        let (settlement, loads) = settled(machine.clone(), wanted).await;
        let settlement = window(settlement);
        assert_eq!(settlement.limits, ModelLimits::new(131_072));
        assert_eq!(settlement.per_request, None, "nothing to name on a request");
        assert!(loads.is_empty(), "nothing is loaded here: {loads:?}");
    }
}

#[tokio::test]
async fn a_server_that_is_not_ollama_is_named_with_the_setting_that_reaches_it() {
    // llama.cpp, LM Studio and vLLM serve `/v1` and none of Ollama's own API.
    let router = Router::new().route(
        "/v1/models",
        get(|| async { Json(json!({"object": "list", "data": [{"id": MODEL}]})) }),
    );
    let root = serve(router).await;

    // The address as someone wrote it for the OpenAI-compatible endpoint.
    let config = ProviderConfig::ollama(MODEL).with_base_url(format!("{root}/v1"));
    let client = build_client(&config).unwrap();
    let said = client
        .settle_window(None)
        .await
        .expect_err("not an Ollama server")
        .to_string();
    assert!(said.contains("does not answer Ollama's own API"), "{said}");
    assert!(said.contains("type = \"openai-compatible\""), "{said}");
    assert!(
        said.contains(&format!("base_url = \"{root}/v1\"")),
        "{said}"
    );

    // A request says the same, for a caller that never settled a window.
    let messages = [Message::user("hi")];
    let said = client
        .send_request(ClientRequest::new(&messages))
        .await
        .expect_err("no /api/chat here")
        .to_string();
    assert!(said.contains("type = \"openai-compatible\""), "{said}");
}

#[tokio::test]
async fn a_server_that_is_not_there_settles_nothing_and_is_no_error() {
    let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let root = format!("http://{}", socket.local_addr().unwrap());
    drop(socket);

    assert_eq!(client_at(&root).settle_window(None).await.unwrap(), None);
    assert_eq!(
        client_at(&root).settle_window(Some(16_384)).await.unwrap(),
        None
    );
    assert_eq!(client_at(&root).model_limits().await, None);
}

#[tokio::test]
async fn a_model_the_server_does_not_have_is_left_for_the_first_request_to_report() {
    let machine = Machine {
        has_model: false,
        reply: Reply::Refusal(
            404,
            json!({"error": "model 'qwen3:4b' not found"}).to_string(),
        ),
        ..Machine::default()
    };
    let (root, machine) = ollama(machine).await;
    let client = client_at(&root);

    assert_eq!(client.settle_window(None).await.unwrap(), None);
    assert!(machine.lock().unwrap().loads.is_empty());

    let messages = [Message::user("hi")];
    let said = client
        .send_request(ClientRequest::new(&messages))
        .await
        .expect_err("the model is missing")
        .to_string();
    assert!(said.contains("model 'qwen3:4b' not found"), "{said}");
    assert!(
        !said.contains("type = \"openai-compatible\""),
        "it is Ollama: {said}"
    );
}

#[tokio::test]
async fn looking_at_the_window_does_not_change_it() {
    let machine = Machine {
        loaded: Some(4_096),
        ..Machine::default()
    };
    let (root, machine) = ollama(machine).await;
    assert_eq!(
        client_at(&root).model_limits().await,
        Some(ModelLimits::new(4_096))
    );
    assert!(machine.lock().unwrap().loads.is_empty());
}

// =============================================================================
// Requests
// =============================================================================

fn read_file() -> ToolDefinition {
    ToolDefinition::new(
        "read_file",
        "Reads a file",
        json!({"type": "object", "properties": {"path": {"type": "string"}}}),
    )
}

#[tokio::test]
async fn a_streamed_reply_arrives_as_thinking_text_calls_and_an_end_with_real_counts() {
    // The lines a real server sent for a tool call, with a thought before it.
    let machine = Machine {
        reply: Reply::Lines(vec![
            json!({"model": MODEL, "message": {"role": "assistant", "content": "", "thinking": "The file. "}, "done": false}),
            json!({"model": MODEL, "message": {"role": "assistant", "content": "Reading"}, "done": false}),
            json!({"model": MODEL, "message": {"role": "assistant", "content": " it."}, "done": false}),
            json!({"model": MODEL, "message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_z85la5ut", "function": {"index": 0, "name": "read_file", "arguments": {"path": "/etc/hostname"}}},
            ]}, "done": false}),
            json!({"model": MODEL, "message": {"role": "assistant", "content": ""}, "done": true,
                "done_reason": "stop", "prompt_eval_count": 147, "eval_count": 22}),
        ]),
        ..Machine::default()
    };
    let (root, machine) = ollama(machine).await;
    let messages = [Message::system("Use tools."), Message::user("Read it.")];
    let tools = [read_file()];
    let events: Vec<LLMStreamEvent> = client_at(&root)
        .send_streaming_request(
            ClientRequest::new(&messages)
                .tools(&tools)
                .context_window(16_384)
                .max_tokens(900),
        )
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    let mut thinking = String::new();
    let mut text = String::new();
    let mut calls: Vec<ToolCall> = Vec::new();
    let mut end = None;
    for event in events {
        match event {
            LLMStreamEvent::Reasoning { text } => thinking.push_str(&text),
            LLMStreamEvent::Token { text: token } => text.push_str(&token),
            LLMStreamEvent::ToolCall { tool_call } => calls.push(tool_call),
            LLMStreamEvent::End { stop_reason, usage } => end = Some((stop_reason, usage)),
            _ => {}
        }
    }
    assert_eq!(thinking, "The file. ");
    assert_eq!(text, "Reading it.");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "call_z85la5ut");
    assert_eq!(calls[0].name, "read_file");
    assert_eq!(calls[0].arguments, json!({"path": "/etc/hostname"}));
    let (stop_reason, usage) = end.expect("the stream ends");
    // The server said "stop". A call was made, so the turn goes on.
    assert_eq!(stop_reason, StopReason::ToolUse);
    assert_eq!(usage.input_tokens, 147);
    assert_eq!(usage.output_tokens, 22);

    let (body, key) = machine.lock().unwrap().chats[0].clone();
    assert_eq!(key, None, "no key is set, so none is sent");
    assert_eq!(body["model"], MODEL);
    assert_eq!(body["stream"], true);
    assert_eq!(body["options"]["num_ctx"], 16_384);
    assert_eq!(body["options"]["num_predict"], 900);
    assert_eq!(body["tools"][0]["function"]["name"], "read_file");
    assert_eq!(body["messages"][0]["role"], "system");
}

#[tokio::test]
async fn a_whole_reply_is_read_the_same_way_and_a_key_is_sent_when_one_is_set() {
    let machine = Machine {
        reply: Reply::Lines(vec![json!({
            "model": MODEL,
            "message": {"role": "assistant", "content": "Hello! What can I", "thinking": "Greet."},
            "done": true, "done_reason": "length", "prompt_eval_count": 17, "eval_count": 5,
        })]),
        ..Machine::default()
    };
    let (root, machine) = ollama(machine).await;
    let config = ProviderConfig::ollama(MODEL)
        .with_base_url(&root)
        .with_api_key("secret-key")
        .with_max_tokens(5);
    let messages = [Message::user("hi")];
    let response = build_client(&config)
        .unwrap()
        .send_request(ClientRequest::new(&messages))
        .await
        .unwrap();

    assert_eq!(response.content, "Hello! What can I");
    assert_eq!(response.reasoning.as_deref(), Some("Greet."));
    assert_eq!(response.stop_reason, StopReason::MaxTokens);
    assert_eq!(response.usage.input_tokens, 17);
    assert_eq!(response.usage.output_tokens, 5);
    assert!(response.tool_calls.is_empty());

    let (body, key) = machine.lock().unwrap().chats[0].clone();
    assert_eq!(key.as_deref(), Some("Bearer secret-key"));
    assert_eq!(body["stream"], false);
    assert_eq!(body["options"]["num_predict"], 5);
    assert!(body["options"].get("num_ctx").is_none());
}

async fn refusal(status: u16, body: &str) -> LLMError {
    let machine = Machine {
        reply: Reply::Refusal(status, body.to_string()),
        ..Machine::default()
    };
    let (root, _machine) = ollama(machine).await;
    let config = ProviderConfig::ollama(MODEL)
        .with_base_url(&root)
        .with_api_key("secret-key");
    let messages = [Message::user("hi")];
    build_client(&config)
        .unwrap()
        .send_request(ClientRequest::new(&messages))
        .await
        .expect_err("the server refused")
}

#[tokio::test]
async fn what_the_server_refuses_is_reported_in_its_words_and_by_its_kind() {
    use acton_llm::LLMErrorKind as Kind;

    // An image sent to a model that takes none.
    let error = refusal(
        400,
        r#"{"error":"Multimodal data provided, but model does not support multimodal requests."}"#,
    )
    .await;
    assert!(
        matches!(error.kind, Kind::InvalidRequest { .. }),
        "{error:?}"
    );
    assert!(error.to_string().contains("does not support multimodal"));

    // A window the machine has no memory for, on a request.
    let error = refusal(
        500,
        r#"{"error":"insufficient memory (attempted to allocate 36864.00 MB)"}"#,
    )
    .await;
    assert!(
        matches!(
            error.kind,
            Kind::ApiError {
                status_code: 500,
                ..
            }
        ),
        "{error:?}"
    );
    assert!(error.to_string().contains("insufficient memory"));

    // A key a proxy in front of the server refuses, quoted back.
    let error = refusal(401, r#"{"error":"the key secret-key is not valid"}"#).await;
    assert!(
        matches!(error.kind, Kind::AuthenticationFailed { .. }),
        "{error:?}"
    );
    assert!(!error.to_string().contains("secret-key"), "{error}");

    let error = refusal(429, "").await;
    assert!(matches!(error.kind, Kind::RateLimited { .. }), "{error:?}");
}

async fn stream_of(lines: Vec<Value>) -> Result<Vec<LLMStreamEvent>, LLMError> {
    let machine = Machine {
        reply: Reply::Lines(lines),
        ..Machine::default()
    };
    let (root, _machine) = ollama(machine).await;
    let messages = [Message::user("hi")];
    client_at(&root)
        .send_streaming_request(ClientRequest::new(&messages))
        .await?
        .try_collect()
        .await
}

#[tokio::test]
async fn a_failure_in_the_middle_of_a_stream_ends_it_as_an_error() {
    let error = stream_of(vec![
        json!({"message": {"content": "So"}, "done": false}),
        json!({"error": "model runner has unexpectedly stopped"}),
    ])
    .await
    .expect_err("the runner died");
    assert!(
        error.to_string().contains("unexpectedly stopped"),
        "{error}"
    );
}

#[tokio::test]
async fn a_stream_that_stops_without_saying_it_is_done_was_cut_off() {
    let error = stream_of(vec![json!({"message": {"content": "So"}, "done": false})])
        .await
        .expect_err("no last line");
    assert!(
        error
            .to_string()
            .contains("ended before the reply was complete"),
        "{error}"
    );
}

#[tokio::test]
async fn a_call_that_was_cut_off_comes_with_what_the_reply_used() {
    let error = stream_of(vec![
        json!({"message": {"content": "", "tool_calls": [
            {"function": {"name": "bash", "arguments": "{\"cmd\": "}}]}, "done": false}),
        json!({"done": true, "done_reason": "length", "prompt_eval_count": 17, "eval_count": 5}),
    ])
    .await
    .expect_err("half a call is no call");
    let acton_llm::LLMErrorKind::BrokenToolCall {
        call,
        reached_limit: true,
        usage: Some(usage),
        ..
    } = &error.kind
    else {
        panic!("{error:?}");
    };
    assert_eq!(call.arguments, "{\"cmd\": ");
    assert_eq!((usage.input_tokens, usage.output_tokens), (17, 5));
}

#[tokio::test]
async fn a_call_that_was_cut_off_with_the_stream_has_no_known_cost() {
    let error = stream_of(vec![json!({"message": {"content": "", "tool_calls": [
        {"function": {"name": "bash", "arguments": "{\"cmd\": "}}]}, "done": false})])
    .await
    .expect_err("half a call is no call");
    assert!(
        matches!(
            error.kind,
            acton_llm::LLMErrorKind::BrokenToolCall { usage: None, .. }
        ),
        "{error:?}"
    );
}
