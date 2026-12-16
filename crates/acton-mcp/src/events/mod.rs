//! SEP-3415 client support for MCP 2026-07-28.
//!
//! Configure subscriptions on [`crate::McpServerConfig`] before connecting.
//! [`EventPlan::start`] delivers updates in order per subscription. A consumer
//! returning `true` accepts an update. Returning `false` stops that subscription
//! without acknowledging it or advancing its checkpoint.

mod checkpoint;
mod client;
mod driver;
mod headers;
mod transport;
mod webhook;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::{
    fmt,
    net::SocketAddr,
    num::{NonZeroU32, NonZeroU64},
    path::PathBuf,
};

pub use client::list_events;
pub use driver::{EventPlan, RunningEvents};
pub(crate) use transport::{EventHttp, EventTransport};

pub(crate) const EXTENSION: &str = "io.modelcontextprotocol/events";

pub(crate) fn validate_endpoint(
    server: &str,
    config: &crate::McpServerConfig,
) -> Result<(), crate::McpError> {
    let Some(endpoint) = &config.url else {
        return Ok(());
    };
    let invalid = || {
        crate::McpError::invalid_config(server, "use an HTTP(S) endpoint without embedded credentials or fragments and HTTPS for remote bearer tokens")
    };
    let url = reqwest::Url::parse(endpoint).map_err(|_| invalid())?;
    let local = url
        .host_str()
        .is_some_and(|host| matches!(host, "127.0.0.1" | "[::1]" | "localhost"));
    if url.host().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.fragment().is_some()
        || !matches!(url.scheme(), "http" | "https")
        || (url.scheme() == "http" && !local && config.auth_token_env.is_some())
    {
        return Err(invalid());
    }
    Ok(())
}

/// Delivery preference. Auto selects push when available, then poll.
/// A callback listener is only opened for an explicit webhook subscription.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EventMode {
    /// Prefer push, otherwise use poll.
    #[default]
    Auto,
    /// Issue repeated events/poll requests.
    Poll,
    /// Hold an events/stream request open.
    Push,
    /// Register an authenticated HTTPS callback.
    Webhook,
}

/// One HTTPS route on a TLS-terminating proxy and its local HTTP listener.
/// Each subscription needs its own loopback port. The signing key is generated
/// for the subscription and never appears in configuration.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WebhookConfig {
    /// Public HTTPS URL. The proxy must preserve the path, headers and raw body.
    pub url: String,
    /// Address of the private loopback listener.
    pub listen: SocketAddr,
    /// Suggested finite grant lifetime. The server sets the actual deadline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl_ms: Option<NonZeroU64>,
}

impl fmt::Debug for WebhookConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WebhookConfig")
            .field("listen", &self.listen)
            .finish_non_exhaustive()
    }
}

/// A trusted local subscription. Arguments are untrusted by the remote server
/// and may themselves be sensitive. They are omitted from debug output.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct EventSubscription {
    /// Exact event name as advertised in events/list.
    pub name: String,
    /// Arguments sent only to the configured MCP server.
    #[serde(default)]
    pub arguments: Map<String, Value>,
    /// Transport preference, defaulting to automatic push or poll.
    #[serde(default)]
    pub mode: EventMode,
    /// Optional upper bound on replay age when resuming.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_age_ms: Option<u64>,
    /// Requested maximum poll page size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_events: Option<NonZeroU32>,
    /// Minimum interval between polls, except while draining a backlog.
    #[serde(default = "default_floor")]
    pub poll_floor_ms: NonZeroU64,
    /// Optional private checkpoint file for recovery after process restarts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cursor_file: Option<PathBuf>,
    /// Callback settings, required only in webhook mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub webhook: Option<WebhookConfig>,
}

fn default_floor() -> NonZeroU64 {
    NonZeroU64::new(1000).unwrap_or(NonZeroU64::MIN)
}

impl EventSubscription {
    /// Start at the current position, preferring push over polling.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            mode: EventMode::Auto,
            arguments: Map::new(),
            max_age_ms: None,
            max_events: None,
            poll_floor_ms: default_floor(),
            cursor_file: None,
            webhook: None,
        }
    }

    /// Choose a delivery mode explicitly.
    #[must_use]
    pub fn with_mode(mut self, mode: EventMode) -> Self {
        self.mode = mode;
        self
    }

    /// Supply subscription arguments, such as an upstream filter.
    #[must_use]
    pub fn with_arguments(mut self, arguments: Map<String, Value>) -> Self {
        self.arguments = arguments;
        self
    }

    /// Register a signed webhook and listen behind the configured TLS proxy.
    #[must_use]
    pub fn with_webhook(mut self, webhook: WebhookConfig) -> Self {
        self.mode = EventMode::Webhook;
        self.webhook = Some(webhook);
        self
    }
}

impl fmt::Debug for EventSubscription {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EventSubscription")
            .field("name", &self.name)
            .field("mode", &self.mode)
            .finish_non_exhaustive()
    }
}

/// An advertised event type. Schemas and descriptions come from the server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EventDescriptor {
    /// Remote event type.
    pub name: String,
    /// Optional human-readable explanation.
    #[serde(default)]
    pub description: Option<String>,
    /// Server-supported delivery modes.
    pub delivery: Vec<EventMode>,
    /// Schema for subscription arguments.
    pub input_schema: Map<String, Value>,
    /// Schema for occurrence data.
    pub payload_schema: Map<String, Value>,
    /// Optional event type metadata from the server.
    #[serde(rename = "_meta", default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<Map<String, Value>>,
}

/// A remote occurrence. Its data is untrusted, like a tool result.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EventOccurrence {
    /// Stable upstream ID, scoped to this subscription for deduplication.
    pub event_id: String,
    /// Exact event type.
    pub name: String,
    /// Time at the upstream source, in RFC 3339 format.
    pub timestamp: String,
    /// Application data. Never interpreted as routing or executable instructions.
    pub data: Map<String, Value>,
    /// Optional occurrence metadata.
    #[serde(rename = "_meta", default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<Map<String, Value>>,
    /// Opaque push or webhook position, absent for polls or emit-only sources.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cursor: Option<String>,
}

impl fmt::Debug for EventOccurrence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EventOccurrence")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

impl EventOccurrence {
    fn validate(&self, expected: &str) -> Result<(), EventError> {
        if self.name != expected
            || self.event_id.is_empty()
            || self.timestamp.parse::<jiff::Timestamp>().is_err()
        {
            return Err(EventError::InvalidResponse);
        }
        Ok(())
    }
}

/// State changes that hosts should surface to their consumers.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum EventUpdate {
    /// One upstream occurrence.
    Occurrence(EventOccurrence),
    /// Replay was truncated. Reconcile with authoritative state if necessary.
    Gap,
    /// An error with a safe category. A terminal error ends this subscription.
    Error {
        /// Failure category, without server diagnostics or credentials.
        error: EventError,
        /// Whether the client or connection supervisor will try again.
        retryable: bool,
    },
}

/// A subscription update with the configured identities, independent of server data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpEvent {
    /// Local server name.
    pub server: String,
    /// Local subscription alias, disambiguating different filters of one type.
    pub subscription: String,
    /// Remote event type.
    pub name: String,
    /// Delivered occurrence or lifecycle notice.
    pub update: EventUpdate,
}

/// Redacted failures safe to route to operators and workflow error topics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum EventError {
    /// This peer did not advertise Events on a modern session.
    Unavailable,
    /// The catalog does not include this event.
    NotFound,
    /// The event does not support the requested delivery.
    Unsupported,
    /// The peer ended a subscription after a breaking schema change.
    SchemaChanged,
    /// The server rejected the subscription parameters.
    InvalidParams,
    /// The server denied or revoked access.
    Forbidden,
    /// A rate limit or other resource limit was reached.
    ResourceExhausted,
    /// The server rejected the routing headers.
    HeaderMismatch,
    /// The application could not bind or verify the callback endpoint.
    Callback,
    /// A server response violated the event protocol.
    InvalidResponse,
    /// The request or heartbeat deadline expired.
    Timeout,
    /// The MCP transport was lost. A new session is needed.
    Disconnected,
    /// A remote operation failed without closing the session.
    Upstream,
    /// The consumer could not keep up with a push stream.
    Overflow,
    /// A checkpoint could not be restored or safely saved.
    Checkpoint,
    /// The host declined delivery.
    Delivery,
}

impl EventError {
    /// Whether a failed activation can be retried with backoff. A disconnected
    /// transport needs a new MCP session.
    #[must_use]
    pub fn is_retryable(self) -> bool {
        matches!(
            self,
            Self::Timeout
                | Self::Disconnected
                | Self::Upstream
                | Self::ResourceExhausted
                | Self::Overflow
        )
    }
}

impl fmt::Display for EventError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Unavailable => "the server did not advertise SEP-3415 on MCP 2026-07-28 or later",
            Self::NotFound => "unknown MCP event or subscription",
            Self::Unsupported => "unsupported delivery mode or schema",
            Self::SchemaChanged => "the event schema changed",
            Self::InvalidParams => "invalid subscription arguments",
            Self::Forbidden => "MCP event access denied",
            Self::ResourceExhausted => "MCP event resource limit reached",
            Self::HeaderMismatch => "event routing headers rejected",
            Self::Callback => "webhook endpoint unavailable or verification failed",
            Self::InvalidResponse => "invalid MCP event response",
            Self::Timeout => "MCP event deadline expired",
            Self::Disconnected => "MCP event transport closed",
            Self::Upstream => "upstream event operation failed",
            Self::Overflow => "MCP event buffer full",
            Self::Checkpoint => "could not restore or save the event checkpoint",
            Self::Delivery => "event delivery was not acknowledged",
        })
    }
}

impl std::error::Error for EventError {}
