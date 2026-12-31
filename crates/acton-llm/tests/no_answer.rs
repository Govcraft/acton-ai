//! What a client says of a server that takes a request and then falls silent.

#![cfg(feature = "transport")]

use acton_llm::{
    build_client, ClientRequest, LLMError, LLMErrorKind, Message, OpenAiApi, ProviderConfig,
};
use futures::StreamExt;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

const ALLOWED: Duration = Duration::from_millis(300);

/// A server that answers every connection with `begins` and nothing more. It
/// keeps the connections open.
async fn silent(begins: &'static str) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let address = listener.local_addr().expect("its address");
    tokio::spawn(async move {
        let mut open = Vec::new();
        while let Ok((mut connection, _)) = listener.accept().await {
            let mut request = [0; 1024];
            let _ = connection.read(&mut request).await;
            let _ = connection.write_all(begins.as_bytes()).await;
            open.push(connection);
        }
    });
    format!("http://{address}")
}

/// A client of each kind for the server at `address`.
fn clients(address: &str) -> Vec<ProviderConfig> {
    vec![
        ProviderConfig::openai_compatible(address, "m"),
        ProviderConfig::openai("key")
            .with_base_url(address)
            .with_api(OpenAiApi::Responses),
        ProviderConfig::ollama("m").with_base_url(address),
        ProviderConfig::anthropic("key").with_base_url(address),
    ]
}

/// How a request goes wrong for each client, asked for as a whole and as a
/// stream.
async fn failures(begins: &'static str) -> Vec<(String, LLMError)> {
    let address = silent(begins).await;
    let messages = [Message::user("Hello")];
    let mut failures = Vec::new();
    for config in clients(&address) {
        let client = build_client(&config.with_timeout(ALLOWED)).expect("a client");
        let request = || ClientRequest::new(&messages);
        let whole = client.send_request(request()).await;
        let name = client.provider_name();
        failures.push((format!("{name}, whole"), whole.expect_err("no answer")));
        let streamed = match client.send_streaming_request(request()).await {
            Err(error) => error,
            Ok(mut events) => loop {
                match events.next().await.expect("it says how it ended") {
                    Ok(_) => {}
                    Err(error) => break error,
                }
            },
        };
        failures.push((format!("{name}, streamed"), streamed));
    }
    failures
}

fn all_ran_out_of_time(failures: Vec<(String, LLMError)>) {
    assert_eq!(failures.len(), 8);
    for (client, error) in failures {
        assert_eq!(
            error.kind,
            LLMErrorKind::Timeout { duration: ALLOWED },
            "{client}"
        );
    }
}

#[tokio::test]
async fn a_server_that_never_answers_ran_out_of_time() {
    all_ran_out_of_time(failures("").await);
}

#[tokio::test]
async fn a_server_that_falls_silent_in_its_answer_ran_out_of_time() {
    let begins = "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
                  transfer-encoding: chunked\r\n\r\n1\r\n \r\n";
    all_ran_out_of_time(failures(begins).await);
}

#[tokio::test]
async fn a_server_that_is_not_there_was_not_reached() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let address = format!("http://{}", listener.local_addr().expect("its address"));
    drop(listener);
    // Windows tries for two seconds before it says that nobody is there.
    let enough = Duration::from_secs(60);
    for config in clients(&address) {
        let client = build_client(&config.with_timeout(enough)).expect("a client");
        let asked = client
            .send_request(ClientRequest::new(&[Message::user("Hello")]))
            .await;
        let error = asked.expect_err("nobody is there");
        assert!(error.never_sent(), "{}: {error}", client.provider_name());
    }
}
