//! What the suites share on top of the published `acton-ai-testkit`.
//!
//! The scripted server lives in `crates/acton-ai-testkit` so that anyone can
//! use it. That crate does not depend on `acton-ai`, so the one helper that
//! launches a runtime stays here.
//!
//! Lives under `tests/mock_llm/` rather than as `tests/mock_llm.rs` because
//! Cargo compiles every `tests/*.rs` file as its own test binary, but leaves
//! subdirectories alone for exactly this purpose.

// Each suite compiles its own copy of this module and uses part of it.
#![allow(dead_code, unused_imports)]

use acton_ai::prelude::*;
pub use acton_ai_testkit::{tool_named, tool_results, MockServer, Round};
use serde_json::Value;

/// Launches a runtime whose only provider is `server`.
pub async fn runtime_pointed_at(server: &MockServer, app_name: &str) -> ActonAI {
    ActonAI::builder()
        .app_name(app_name)
        .provider(ProviderConfig::openai_compatible(
            server.base_url(),
            "mock-model",
        ))
        .launch()
        .await
        .expect("launching the runtime must succeed")
}

/// A local address that refuses every connection.
///
/// Stands in for a server that is down, for tests that need the request to
/// fail before it is sent. It is port 1 on the loopback address: nothing
/// listens there, and the system never gives it to a server that asks for
/// a free port, because free ports come from a range far above it.
///
/// Three other ways do not do the same job:
///
/// - Binding a free port and letting it go again. Tests run side by side,
///   and the system hands a port that was just freed to the next server
///   that asks for one. The test that expected a refusal then talks to
///   another test's scripted server and uses up its script, and both fail.
/// - Binding a free port and never listening on it. Linux and Windows
///   refuse a connection to such a port. macOS does not answer it at all,
///   and the client waits out its whole connect timeout, 75 seconds.
/// - Listening and closing each connection at once. The client fails fast
///   everywhere, but the request may have left, and a request that may
///   have reached a provider is accounted for differently from one that
///   never did.
pub struct RefusedAddress {
    address: std::net::SocketAddr,
}

impl RefusedAddress {
    /// The port nothing listens on and no server is given.
    const PORT: u16 = 1;

    /// The address that refuses connections.
    pub fn hold() -> Self {
        Self {
            address: std::net::SocketAddr::from(([127, 0, 0, 1], Self::PORT)),
        }
    }

    /// The address, as `127.0.0.1:port`.
    pub fn address(&self) -> std::net::SocketAddr {
        self.address
    }
}

/// Renders a `[providers.<name>]` TOML block pointing at `server`.
pub fn provider_toml(name: &str, server: &MockServer, model: &str) -> String {
    server.provider_toml(name, model)
}

/// Recursively reports whether any `$ref` appears in a JSON value.
///
/// Provider support for `$ref`/`$defs` inside a tool's `input_schema` is
/// inconsistent, so the suites assert their schemas are self-contained.
pub fn contains_ref(value: &Value) -> bool {
    match value {
        Value::Object(map) => map.contains_key("$ref") || map.values().any(contains_ref),
        Value::Array(items) => items.iter().any(contains_ref),
        _ => false,
    }
}

/// Whether a failed `--json` run printed its error on stdout and nothing else.
///
/// A failure is one line holding one JSON object with `schemaVersion` and
/// `error`. Anything more would be part of an answer, which a script could
/// take for a result.
pub fn only_an_error(stdout: &[u8]) -> bool {
    let text = String::from_utf8_lossy(stdout);
    let mut lines = text.lines();
    let (Some(line), None) = (lines.next(), lines.next()) else {
        return false;
    };
    match serde_json::from_str::<Value>(line) {
        Ok(Value::Object(fields)) => {
            fields.len() == 2
                && fields.contains_key("schemaVersion")
                && fields.get("error").is_some_and(Value::is_object)
        }
        _ => false,
    }
}
