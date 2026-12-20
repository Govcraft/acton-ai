//! Exercise the provider's admission and HTTP handlers with one stalled stream.

use acton_ai::prelude::*;
use axum::{routing::post, Json, Router};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Notify;

struct Fixture {
    ai: ActonAI,
    started: Arc<Notify>,
    release: Arc<Notify>,
    server: tokio::task::JoinHandle<std::io::Result<()>>,
}

async fn stalled_server() -> Fixture {
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let serve = {
        let started = started.clone();
        let release = release.clone();
        move |Json(body): Json<Value>| async move {
            let last = body["messages"].as_array().unwrap().last().unwrap();
            let text = last["content"].as_str().unwrap();
            if text == "slow" {
                started.notify_one();
                release.notified().await;
            }
            let chunk = json!({
                "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": "stop"}]
            });
            format!("data: {chunk}\n\ndata: [DONE]\n\n")
        }
    };
    let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", socket.local_addr().unwrap());
    let router = Router::new().route("/v1/chat/completions", post(serve));
    let server = tokio::spawn(async move { axum::serve(socket, router).await });
    let ai = ActonAI::builder()
        .app_name("provider-concurrency")
        .provider(ProviderConfig::openai_compatible(url, "local"))
        .launch()
        .await
        .unwrap();
    Fixture {
        ai,
        started,
        release,
        server,
    }
}

#[tokio::test]
async fn a_stalled_stream_leaves_the_provider_and_other_streams_responsive() {
    let Fixture {
        ai,
        started,
        release,
        server,
    } = stalled_server().await;
    let tracker = ai.provider_handle().tracker();
    let baseline_tasks = tracker.len();

    let slow = ai.prompt("slow").collect();
    let fast = async {
        started.notified().await;
        assert!(
            tracker.len() > baseline_tasks,
            "the provider must track the active stream"
        );
        let health = ai.provider_handle().ask(CheckHealth).await.unwrap();
        assert_eq!(
            health,
            ProviderHealth::Closed {
                consecutive_failures: 0
            }
        );
        let reply = ai.prompt("fast").collect().await.unwrap();
        release.notify_one();
        reply
    };
    let (slow, fast) =
        tokio::time::timeout(Duration::from_secs(10), async { tokio::join!(slow, fast) })
            .await
            .expect("the second request must finish before the first one is released");
    assert_eq!(fast.text, "fast");
    assert_eq!(slow.unwrap().text, "slow");
    ai.shutdown().await.unwrap();
    assert!(tracker.is_empty());
    server.abort();
}

#[tokio::test]
async fn stopping_the_provider_cancels_http_without_waiting_for_the_server() {
    let Fixture {
        ai,
        started,
        server,
        ..
    } = stalled_server().await;
    let provider = ai.provider_handle();
    let tracker = provider.tracker();
    tokio::time::timeout(Duration::from_secs(5), async {
        provider.send(LLMRequest::simple("slow")).await;
        started.notified().await;
        provider.stop().await.unwrap();
    })
    .await
    .expect("stopping the provider must cancel in-flight HTTP");
    assert!(tracker.is_empty());
    ai.shutdown().await.unwrap();
    server.abort();
}
