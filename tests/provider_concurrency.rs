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
    /// Told when the server's handler for a slow request goes away.
    finished: Arc<Notify>,
    server: tokio::task::JoinHandle<std::io::Result<()>>,
}

/// Reports the end of a slow request, including the client hanging up: the
/// server drops the handler when its connection closes.
struct NotifyOnDrop(Arc<Notify>);

impl Drop for NotifyOnDrop {
    fn drop(&mut self) {
        self.0.notify_one();
    }
}

async fn stalled_server() -> Fixture {
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let finished = Arc::new(Notify::new());
    let serve = {
        let started = started.clone();
        let release = release.clone();
        let finished = finished.clone();
        move |Json(body): Json<Value>| async move {
            let last = body["messages"].as_array().unwrap().last().unwrap();
            let text = last["content"].as_str().unwrap();
            if text == "slow" {
                let _finished = NotifyOnDrop(finished);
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
        finished,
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
        ..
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

#[tokio::test]
async fn dropping_a_turn_closes_its_request_without_blaming_the_provider() {
    let Fixture {
        ai,
        started,
        finished,
        server,
        ..
    } = stalled_server().await;

    tokio::select! {
        outcome = ai.prompt("slow").collect() => panic!("the server never answers: {outcome:?}"),
        () = started.notified() => {}
    }

    // Nothing releases the server, so only the client hanging up ends this.
    tokio::time::timeout(Duration::from_secs(5), finished.notified())
        .await
        .expect("a dropped turn must stop the request it was waiting on");

    let reply = ai.prompt("fast").collect().await.unwrap();
    assert_eq!(reply.text, "fast");
    let health = ai.provider_handle().ask(CheckHealth).await.unwrap();
    assert_eq!(
        health,
        ProviderHealth::Closed {
            consecutive_failures: 0
        }
    );
    ai.shutdown().await.unwrap();
    server.abort();
}

#[tokio::test]
async fn cancelling_a_request_closes_its_connection() {
    let Fixture {
        ai,
        started,
        finished,
        server,
        ..
    } = stalled_server().await;
    let request = LLMRequest::simple("slow");
    let correlation_id = request.correlation_id.clone();
    let provider = ai.provider_handle();

    provider.send(request).await;
    started.notified().await;
    provider.send(CancelRequest { correlation_id }).await;

    tokio::time::timeout(Duration::from_secs(5), finished.notified())
        .await
        .expect("a cancelled request must close its connection");
    ai.shutdown().await.unwrap();
    server.abort();
}
