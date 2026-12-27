//! The words for a connection or a call that failed, for a person to read.
//!
//! An address in the configuration can hold a password or a key, in its
//! user part, its path or its query. So no address is named beyond its
//! scheme, host and port, and no other text may repeat the rest of it.

use std::error::Error;

use rmcp::service::{ClientInitializeError, ServiceError};
use rmcp::transport::streamable_http_client::StreamableHttpError;
use rmcp::transport::DynamicTransportError;

/// The shortest value of an address that is looked for in other text. A
/// shorter one, such as a version, is as likely to be there by chance.
const SHORTEST: usize = 6;

/// What stands where a value of the address was.
const HIDDEN: &str = "[redacted]";

/// The part of an address that may be shown: its scheme, host and port.
pub(crate) fn place(address: &str) -> String {
    reqwest::Url::parse(address)
        .ok()
        .filter(reqwest::Url::has_host)
        .map_or_else(
            || "an address that is not valid".to_string(),
            |url| url.origin().ascii_serialization(),
        )
}

/// Takes `address`, what it holds and `token` out of `text`, which can come
/// from the server and repeat what it was sent.
pub(crate) fn without_keys(text: String, address: &str, token: Option<&str>) -> String {
    let mut hidden: Vec<String> = token.map(str::to_string).into_iter().collect();
    if let Ok(url) = reqwest::Url::parse(address) {
        hidden.push(url.username().to_string());
        hidden.extend(url.password().map(str::to_string));
        for pair in url.query().unwrap_or_default().split('&') {
            hidden.push(pair.split_once('=').map_or(pair, |(_, v)| v).to_string());
        }
        hidden.extend(url.query_pairs().map(|(_, value)| value.into_owned()));
        if url.path() != "/" {
            hidden.push(url.path().to_string());
        }
    }
    hidden.retain(|value| value.len() >= SHORTEST);
    // The longest first, so that no part of a value is left beside another.
    hidden.sort_by_key(|value| std::cmp::Reverse(value.len()));
    let mut text = text.replace(address, &place(address));
    for value in hidden {
        text = text.replace(&value, HIDDEN);
    }
    text
}

/// Says why a server that was reached for did not get ready.
pub(crate) fn not_ready(error: &ClientInitializeError) -> String {
    match error {
        ClientInitializeError::TransportError { error, .. } => transport(error),
        ClientInitializeError::ConnectionClosed(_) => {
            "the server closed the connection before it was ready".to_string()
        }
        ClientInitializeError::JsonRpcError(error) => {
            format!("the server answered with an error: {error}")
        }
        ClientInitializeError::ExpectedInitResponse(_)
        | ClientInitializeError::ExpectedInitResult(_) => {
            "the server's first answer is not one that MCP allows".to_string()
        }
        other => other.to_string(),
    }
}

/// Says why a request to a connected server failed, in a plain sentence.
///
/// Without the names of Rust types and without an address, which
/// [`ServiceError`]'s own text can both have.
#[must_use]
pub fn why_request_failed(error: &ServiceError) -> String {
    match error {
        ServiceError::McpError(error) => format!("the server answered with an error: {error}"),
        ServiceError::TransportSend(error) => transport(error),
        ServiceError::TransportClosed => "the connection to the server is closed".to_string(),
        other => other.to_string(),
    }
}

/// Says what went wrong on the way to the server.
fn transport(error: &DynamicTransportError) -> String {
    match error
        .error
        .downcast_ref::<StreamableHttpError<reqwest::Error>>()
    {
        Some(error) => http(error),
        None => error.error.to_string(),
    }
}

fn http(error: &StreamableHttpError<reqwest::Error>) -> String {
    match error {
        StreamableHttpError::Client(error) if error.is_timeout() => {
            "the server took too long to answer".to_string()
        }
        StreamableHttpError::Client(error) if error.is_connect() => {
            format!("no connection: {}", first_cause(error))
        }
        StreamableHttpError::Client(error) => first_cause(error),
        StreamableHttpError::HttpStatus(status) => {
            format!("the server answered HTTP {}", status.status)
        }
        StreamableHttpError::AuthRequired(_) => {
            "the server needs a token, or refused the one it got (HTTP 401)".to_string()
        }
        StreamableHttpError::InsufficientScope(_) => {
            "the token does not allow this (HTTP 403)".to_string()
        }
        StreamableHttpError::UnexpectedServerResponse(answer) => {
            format!("the server's answer is not one that MCP allows: {answer}")
        }
        StreamableHttpError::UnexpectedContentType(kind) => format!(
            "the server answered with {} and not with MCP",
            kind.as_deref().unwrap_or("no content type")
        ),
        StreamableHttpError::TransportChannelClosed => {
            "the connection to the server is closed".to_string()
        }
        other => other.to_string(),
    }
}

/// The cause under all the others, which is the one that says something:
/// "Connection refused" and not "error sending request".
fn first_cause(error: &dyn Error) -> String {
    let mut cause = error;
    while let Some(under) = cause.source() {
        cause = under;
    }
    cause.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_address_is_shown_as_its_scheme_host_and_port() {
        for (address, shown) in [
            (
                "https://me:pass@example.test/mcp/key?api_key=k#x",
                "https://example.test",
            ),
            ("http://127.0.0.1:9/mcp", "http://127.0.0.1:9"),
            ("http://[::1]:9/mcp", "http://[::1]:9"),
            ("not an address, key=abc", "an address that is not valid"),
        ] {
            assert_eq!(place(address), shown);
        }
    }

    #[test]
    fn what_an_address_holds_is_taken_out_of_a_servers_words() {
        let address = "https://someone:pass%2Fword@example.test/mcp/pathkey?k=quite%20secret&v=2";
        let said = format!(
            "no such page {address}: /mcp/pathkey for someone with quite secret, \
             quite%20secret, pass%2Fword, bearer-1 and v 2"
        );
        assert_eq!(
            without_keys(said, address, Some("bearer-1")),
            "no such page https://example.test: [redacted] for [redacted] with [redacted], \
             [redacted], [redacted], [redacted] and v 2"
        );
    }
}
