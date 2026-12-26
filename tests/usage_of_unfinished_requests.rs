//! A request that was sent and never finished still used tokens, as far as
//! anybody can tell: it is counted by estimate and marked as one. A request
//! that surely never left, or that the provider refused, is not counted.
//!
//! The servers here do exactly one thing with a request and then hold still,
//! so nothing depends on how fast the machine is.

mod mock_llm;

use acton_ai::accounting::UsageSnapshot;
use acton_ai::prelude::*;
use mock_llm::{runtime_pointed_at, MockServer, RefusedAddress, Round};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;

const LIMIT: Duration = Duration::from_secs(20);

/// What a server does once it has read a request in full.
enum Then {
    /// Sends nothing, not even the headers, and keeps the connection open.
    HoldTheHeaders,
    /// Sends the headers and one piece of reasoning, then nothing more.
    OnlyReason,
    /// Closes the connection.
    HangUp,
}

/// Starts a server for one request to the model. The receiver hears when the request has
/// been read and what the server does about it has been done.
async fn server_that(then: Then) -> (String, oneshot::Receiver<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let address = listener.local_addr().expect("an address");
    let (done, served) = oneshot::channel();
    tokio::spawn(async move {
        // The runtime may first ask what the model can do. It is told that
        // there is nothing to know, on a connection of its own.
        let mut socket = loop {
            let (mut socket, _) = listener.accept().await.expect("a connection");
            if read_request(&mut socket).await.starts_with("post ") {
                break socket;
            }
            let nothing = "HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\n\
                 connection: close\r\n\r\n";
            socket
                .write_all(nothing.as_bytes())
                .await
                .expect("the refusal is sent");
        };
        match then {
            Then::HangUp => {
                drop(socket);
                let _ = done.send(());
            }
            Then::HoldTheHeaders => {
                let _ = done.send(());
                until_closed(&mut socket).await;
            }
            Then::OnlyReason => {
                let piece = "data: {\"id\":\"1\",\"choices\":[{\"index\":0,\
                     \"delta\":{\"reasoning_content\":\"thinking about it\"}}]}\n\n";
                let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\
                     connection: close\r\n\r\n";
                socket
                    .write_all(format!("{head}{piece}").as_bytes())
                    .await
                    .expect("the piece is sent");
                let _ = done.send(());
                until_closed(&mut socket).await;
            }
        }
    });
    (format!("http://{address}/v1"), served)
}

/// Reads one HTTP request, its headers and the body they announce, and
/// returns the headers in lower case.
async fn read_request(socket: &mut TcpStream) -> String {
    let mut seen = Vec::new();
    let mut part = [0u8; 4096];
    loop {
        if let Some(end) = seen.windows(4).position(|four| four == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&seen[..end]).to_ascii_lowercase();
            let length: usize = head
                .lines()
                .find_map(|line| line.strip_prefix("content-length:"))
                .map_or(0, |value| value.trim().parse().expect("a length"));
            if seen.len() >= end + 4 + length {
                return head;
            }
        }
        let read = socket.read(&mut part).await.expect("the request arrives");
        assert!(read > 0, "the request arrives in full");
        seen.extend_from_slice(&part[..read]);
    }
}

/// Waits until the other side lets go of the connection.
async fn until_closed(socket: &mut TcpStream) {
    let mut part = [0u8; 64];
    while matches!(socket.read(&mut part).await, Ok(read) if read > 0) {}
}

async fn runtime_at(base_url: &str, name: &str, timeout: Duration) -> ActonAI {
    ActonAI::builder()
        .app_name(name)
        .provider(ProviderConfig::openai_compatible(base_url, "mock-model").with_timeout(timeout))
        .launch()
        .await
        .expect("the runtime starts")
}

async fn last_usage(ai: &ActonAI) -> UsageSnapshot {
    let last = ai.clone().shutdown_with_usage(LIMIT).await;
    last.stopped.clone().expect("clean shutdown");
    assert!(last.settled, "the request ended inside the limit");
    last.usage.expect("usage is tracked")
}

/// Asks, waits until the server has done its part, then walks away.
async fn ask_and_leave(ai: &ActonAI, served: oneshot::Receiver<()>) {
    let asking = ai.clone();
    let turn = tokio::spawn(async move { asking.prompt("go").collect().await });
    served.await.expect("the server got the request");
    turn.abort();
    let _ = turn.await;
}

fn assert_one_by_estimate(usage: &UsageSnapshot) {
    assert_eq!(usage.requests, 1, "the request it sent is on the books");
    assert_eq!(usage.estimated_requests, 1, "and it is marked as one");
    assert!(usage.totals.input_tokens > 0, "what was sent is counted");
}

#[tokio::test]
async fn a_request_cancelled_before_the_headers_is_counted() {
    let (url, served) = server_that(Then::HoldTheHeaders).await;
    let ai = runtime_at(&url, "unfinished-headers", LIMIT).await;

    ask_and_leave(&ai, served).await;

    let usage = last_usage(&ai).await;
    assert_one_by_estimate(&usage);
    assert_eq!(usage.totals.output_tokens, 0, "nothing came back");
}

#[tokio::test]
async fn a_request_stopped_while_the_model_only_reasoned_is_counted() {
    let (url, served) = server_that(Then::OnlyReason).await;
    let ai = runtime_at(&url, "unfinished-reasoning", LIMIT).await;

    ask_and_leave(&ai, served).await;

    // Whether the piece of reasoning was read before the caller left is up
    // to the scheduler, so its own size is checked in the provider's tests.
    assert_one_by_estimate(&last_usage(&ai).await);
}

#[tokio::test]
async fn a_request_that_timed_out_is_counted() {
    let (url, _served) = server_that(Then::HoldTheHeaders).await;
    let ai = runtime_at(&url, "unfinished-timeout", Duration::from_secs(1)).await;

    let answer = ai.prompt("go").collect().await;
    assert!(answer.is_err(), "nothing was answered: {answer:?}");

    assert_one_by_estimate(&last_usage(&ai).await);
}

#[tokio::test]
async fn a_request_whose_connection_was_lost_is_counted() {
    let (url, _served) = server_that(Then::HangUp).await;
    let ai = runtime_at(&url, "unfinished-hang-up", LIMIT).await;

    let answer = ai.prompt("go").collect().await;
    assert!(answer.is_err(), "nothing was answered: {answer:?}");

    assert_one_by_estimate(&last_usage(&ai).await);
}

#[tokio::test]
async fn a_request_that_never_left_is_not_counted() {
    let nobody = RefusedAddress::hold();
    let url = format!("http://{}/v1", nobody.address());
    let ai = runtime_at(&url, "unfinished-refused", LIMIT).await;

    assert!(ai.prompt("go").collect().await.is_err());

    let usage = last_usage(&ai).await;
    assert_eq!((usage.requests, usage.estimated_requests), (0, 0));
    assert_eq!(usage.totals, Usage::default());
}

#[tokio::test]
async fn a_request_the_provider_refused_is_not_counted() {
    let server = MockServer::start(vec![Round::server_error()]).await;
    let ai = runtime_pointed_at(&server, "unfinished-error").await;

    assert!(ai.prompt("go").collect().await.is_err());

    let usage = last_usage(&ai).await;
    assert_eq!((usage.requests, usage.estimated_requests), (0, 0));
}
