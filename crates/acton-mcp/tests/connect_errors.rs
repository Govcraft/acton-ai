//! What is said and logged when an HTTP server does not get ready, with an
//! address that holds a password and keys.

use std::io::Write;
use std::sync::{Arc, Mutex};

use acton_mcp::{ConfigConnector, McpConnector, McpServerConfig};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};

const SECRETS: [&str; 4] = ["hunter2pass", "pathkey", "querykey", "WorkerTransport"];

#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl Write for Log {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Connects to `port` and returns the error, after a look at the log.
async fn failure(port: u16) -> String {
    let log = Log::default();
    let writer = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing_subscriber::filter::LevelFilter::DEBUG)
        .with_writer(move || writer.clone())
        .finish();
    let guard = tracing_subscriber::util::SubscriberInitExt::set_default(subscriber);
    let address = format!("http://someone:hunter2pass@127.0.0.1:{port}/mcp/pathkey?k=querykey");
    let connector = ConfigConnector::new("docs", McpServerConfig::http(address));
    let error = connector.connect().await.unwrap_err().to_string();
    drop(guard);

    let log = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
    assert!(log.contains("rmcp"), "the client logs: {log}");
    for secret in SECRETS {
        assert!(!error.contains(secret), "{error}");
        assert!(
            secret == "WorkerTransport" || !log.contains(secret),
            "{log}"
        );
    }
    let start = format!("MCP server 'docs' failed to connect: http://127.0.0.1:{port}: ");
    error
        .strip_prefix(&start)
        .unwrap_or_else(|| panic!("{error}"))
        .to_string()
}

/// A server that gives `answer` to every request.
async fn answering(answer: impl Fn() -> Response + Clone + Send + Sync + 'static) -> u16 {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let app = axum::Router::new().fallback(move || {
        let answer = answer();
        async move { answer }
    });
    tokio::spawn(async move { axum::serve(listener, app).await });
    port
}

#[tokio::test]
async fn an_address_where_nothing_listens() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let said = failure(port).await;
    assert!(said.starts_with("no connection: "), "{said}");
    assert!(said.contains("refused"), "{said}");
}

#[tokio::test]
async fn a_server_that_answers_with_a_page() {
    let port = answering(|| axum::response::Html("<p>hello").into_response()).await;
    let said = failure(port).await;
    assert!(said.contains("text/html"), "{said}");
}

#[tokio::test]
async fn a_server_that_repeats_the_address() {
    let port = answering(|| {
        let body = "no page /mcp/pathkey?k=querykey for someone";
        (StatusCode::NOT_FOUND, body).into_response()
    })
    .await;
    let said = failure(port).await;
    assert!(said.contains("404"), "{said}");
    assert!(said.contains("no page [redacted]"), "{said}");
}

#[tokio::test]
async fn a_server_that_is_broken() {
    let port = answering(|| StatusCode::BAD_GATEWAY.into_response()).await;
    assert_eq!(failure(port).await, "the server answered HTTP 502");
}
