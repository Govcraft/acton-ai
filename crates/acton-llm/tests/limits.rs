#![cfg(feature = "transport")]
//! What the built-in clients learn about a model from the server itself.
//!
//! Each test stands up a server that answers the way one kind of real server
//! does, and nothing else, so a client that asked in the wrong dialect or
//! read the wrong field gets no answer.

use acton_llm::{build_client, ModelLimits, ProviderConfig};
use axum::{
    extract::{Path, State},
    http::{HeaderMap, StatusCode, Uri},
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;

/// Serves `router` on a free port and returns the address of its root.
async fn serve(router: Router) -> String {
    let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let root = format!("http://{}", socket.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(socket, router).await });
    root
}

/// What a client built for `model` at `{root}/v1` learns.
async fn limits_at(root: &str, model: &str) -> Option<ModelLimits> {
    let config = ProviderConfig::openai_compatible(format!("{root}/v1"), model);
    build_client(&config).unwrap().model_limits().await
}

#[tokio::test]
async fn a_llamacpp_server_is_asked_for_the_window_it_loaded() {
    let router = Router::new()
        .route(
            "/v1/models",
            get(|| async {
                Json(json!({"object": "list", "data": [{
                    "id": "qwen.gguf",
                    "object": "model",
                    "owned_by": "llamacpp",
                    "meta": {"n_ctx_train": 131_072},
                }]}))
            }),
        )
        .route(
            "/props",
            get(|uri: Uri| async move {
                // A router needs to be told which model is meant.
                assert_eq!(uri.query(), Some("model=qwen.gguf"));
                Json(json!({
                    "default_generation_settings": {"n_ctx": 16_384},
                    "total_slots": 1,
                }))
            }),
        );
    let root = serve(router).await;

    // 16384 as loaded, not the 131072 the model was trained with.
    assert_eq!(
        limits_at(&root, "qwen.gguf").await,
        Some(ModelLimits::new(16_384))
    );
}

#[tokio::test]
async fn a_running_ollama_model_reports_its_window() {
    let router = Router::new().route(
        "/api/ps",
        get(|| async {
            Json(json!({"models": [{
                "name": "qwen2.5:7b",
                "model": "qwen2.5:7b",
                "context_length": 32_768,
            }]}))
        }),
    );
    let root = serve(router).await;

    assert_eq!(
        limits_at(&root, "qwen2.5:7b").await,
        Some(ModelLimits::new(32_768))
    );
}

#[tokio::test]
async fn an_ollama_model_that_is_not_running_is_loaded_to_learn_its_window() {
    let loaded = Arc::new(AtomicBool::new(false));
    let router = Router::new()
        .route(
            "/api/ps",
            get(|State(loaded): State<Arc<AtomicBool>>| async move {
                if loaded.load(Ordering::SeqCst) {
                    Json(json!({"models": [{"name": "llama3.2:latest", "context_length": 4_096}]}))
                } else {
                    Json(json!({"models": []}))
                }
            }),
        )
        .route(
            "/api/show",
            post(|Json(body): Json<Value>| async move {
                assert_eq!(body["model"], "llama3.2");
                // Trained for far more than the server will give it.
                Json(json!({
                    "parameters": "stop \"<|eot_id|>\"",
                    "model_info": {"llama.context_length": 131_072},
                }))
            }),
        )
        .route(
            "/api/generate",
            post(
                |State(loaded): State<Arc<AtomicBool>>, Json(body): Json<Value>| async move {
                    assert_eq!(body["model"], "llama3.2");
                    assert!(body.get("prompt").is_none(), "a load sends no prompt");
                    loaded.store(true, Ordering::SeqCst);
                    Json(json!({"model": "llama3.2", "done": true, "done_reason": "load"}))
                },
            ),
        )
        .with_state(loaded.clone());
    let root = serve(router).await;

    assert_eq!(
        limits_at(&root, "llama3.2").await,
        Some(ModelLimits::new(4_096))
    );
    assert!(loaded.load(Ordering::SeqCst));
}

#[tokio::test]
async fn a_modelfile_window_is_known_without_loading_the_model() {
    let router = Router::new()
        .route("/api/ps", get(|| async { Json(json!({"models": []})) }))
        .route(
            "/api/show",
            post(|| async { Json(json!({"parameters": "num_ctx 8192\ntemperature 0.2"})) }),
        )
        .route(
            "/api/generate",
            post(|| async {
                panic!("the Modelfile already said; the model must not be loaded to ask")
            }),
        );
    let root = serve(router).await;

    assert_eq!(
        limits_at(&root, "pinned").await,
        Some(ModelLimits::new(8_192))
    );
}

#[tokio::test]
async fn a_model_list_that_states_the_size_is_enough() {
    let router = Router::new()
        .route(
            "/v1/models",
            get(|headers: HeaderMap| async move {
                assert_eq!(headers["authorization"], "Bearer the-key");
                Json(json!({"data": [
                    {"id": "other", "max_model_len": 4_096},
                    {"id": "served", "owned_by": "vllm", "max_model_len": 65_536},
                ]}))
            }),
        )
        .route(
            "/props",
            get(|| async { panic!("the list answered; nothing else is asked") }),
        );
    let root = serve(router).await;

    let config =
        ProviderConfig::openai_compatible(format!("{root}/v1"), "served").with_api_key("the-key");
    assert_eq!(
        build_client(&config).unwrap().model_limits().await,
        Some(ModelLimits::new(65_536)),
    );
}

#[tokio::test]
async fn a_loaded_lm_studio_model_reports_its_window() {
    let router = Router::new().route(
        "/api/v1/models",
        get(|| async {
            Json(json!({"models": [{
                "key": "example/model-7b",
                "loaded_instances": [{"id": "example/model-7b", "config": {"context_length": 8_192}}],
                "max_context_length": 32_768,
            }]}))
        }),
    );
    let root = serve(router).await;

    assert_eq!(
        limits_at(&root, "example/model-7b").await,
        Some(ModelLimits::new(8_192))
    );
}

#[tokio::test]
async fn a_server_that_says_nothing_gives_no_answer() {
    // The model list of a plain OpenAI-compatible gateway, and nothing else.
    let router = Router::new().route(
        "/v1/models",
        get(|| async { Json(json!({"data": [{"id": "m", "object": "model", "owned_by": "me"}]})) }),
    );
    let root = serve(router).await;
    assert_eq!(limits_at(&root, "m").await, None);

    // And a server that is not there at all. The port is bound, never
    // listened on, and held to the end of the test: a port that was freed
    // could be given to another test's server, which would answer.
    let closed = tokio::net::TcpSocket::new_v4().unwrap();
    closed.bind(([127, 0, 0, 1], 0).into()).unwrap();
    let gone = format!("http://{}", closed.local_addr().unwrap());
    assert_eq!(limits_at(&gone, "m").await, None);
    drop(closed);
}

#[tokio::test]
async fn a_server_that_never_answers_is_asked_once_and_given_up_on() {
    // It takes the connection and says nothing. One probe's wait is the
    // whole cost: the other dialects are not tried against it.
    let asked = Arc::new(AtomicUsize::new(0));
    let hang = |asked: Arc<AtomicUsize>| {
        get(move || {
            asked.fetch_add(1, Ordering::SeqCst);
            std::future::pending::<StatusCode>()
        })
    };
    let router = Router::new()
        .route("/v1/models", hang(asked.clone()))
        .route("/props", hang(asked.clone()))
        .route("/api/ps", hang(asked.clone()))
        .route("/api/v1/models", hang(asked.clone()));
    let root = serve(router).await;

    let started = std::time::Instant::now();
    assert_eq!(limits_at(&root, "m").await, None);
    assert_eq!(asked.load(Ordering::SeqCst), 1);
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "{:?}",
        started.elapsed()
    );
}

#[tokio::test]
async fn anthropic_is_asked_through_its_models_api() {
    let router = Router::new().route(
        "/v1/models/{model}",
        get(|Path(model): Path<String>, headers: HeaderMap| async move {
            if headers.get("x-api-key").map(|key| key.as_bytes()) != Some(b"the-key") {
                return (StatusCode::UNAUTHORIZED, Json(json!({"type": "error"})));
            }
            assert!(headers.contains_key("anthropic-version"));
            (
                StatusCode::OK,
                Json(json!({
                    "id": model,
                    "type": "model",
                    "max_input_tokens": 1_000_000,
                    "max_tokens": 128_000,
                })),
            )
        }),
    );
    let root = serve(router).await;

    let config = ProviderConfig::anthropic("the-key")
        .with_model("claude-next")
        .with_base_url(&root);
    assert_eq!(
        build_client(&config).unwrap().model_limits().await,
        Some(ModelLimits::new(1_000_000).with_output_tokens(128_000)),
    );

    // A refused key is an unknown size, not an error.
    let refused = ProviderConfig::anthropic("wrong")
        .with_model("claude-next")
        .with_base_url(&root);
    assert_eq!(build_client(&refused).unwrap().model_limits().await, None);
}
