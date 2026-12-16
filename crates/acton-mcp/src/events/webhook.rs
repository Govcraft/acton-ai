//! One client-generated signing key and one loopback listener per subscription.
//! A TLS proxy exposes the public URL. Only verified messages reach the driver.
use super::{client::Client, EventError, EventOccurrence, WebhookConfig};
use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, StatusCode, Uri},
    response::{IntoResponse, Response},
    routing::post,
    Json, Router,
};
use base64::{prelude::BASE64_STANDARD, Engine};
use hmac::{Hmac, KeyInit, Mac};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::Sha256;
use std::{
    sync::{Arc, OnceLock},
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::{
    net::TcpListener,
    sync::{mpsc, oneshot},
    time::Instant,
};
use zeroize::Zeroizing;

const MAX_BODY: usize = 256 * 1024;
const SKEW_SECS: u64 = 300;
/// Keep key bytes out of rmcp's request tracing. The transport inserts the
/// Standard Webhooks encoding immediately before handing off to the wire.
#[derive(Clone)]
pub(super) struct SigningKey(Arc<Zeroizing<[u8; 32]>>);

impl SigningKey {
    pub(super) fn encoded(&self) -> String {
        format!("whsec_{}", BASE64_STANDARD.encode(self.0.as_slice()))
    }
}

impl WebhookConfig {
    pub(super) fn endpoint(&self) -> Result<reqwest::Url, EventError> {
        let url = reqwest::Url::parse(&self.url).map_err(|_| EventError::InvalidParams)?;
        if url.scheme() != "https"
            || url.host().is_none()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.fragment().is_some()
            || !self.listen.ip().is_loopback()
            || self.listen.port() == 0
        {
            return Err(EventError::InvalidParams);
        }
        Ok(url)
    }
}

pub(super) enum Body {
    Event(EventOccurrence),
    Gap(Option<String>),
    Terminated(EventError),
}

pub(super) struct Delivery {
    pub id: String,
    pub body: Body,
    pub accepted: oneshot::Sender<()>,
}

struct Endpoint {
    path: String,
    name: String,
    key: SigningKey,
    subscription: OnceLock<String>,
    tx: mpsc::Sender<Delivery>,
}

fn unique<'a>(headers: &'a HeaderMap, name: &'static str) -> Option<&'a str> {
    let mut values = headers.get_all(name).iter();
    let value = values.next()?.to_str().ok()?;
    (!value.is_empty() && values.next().is_none()).then_some(value)
}

// Standard Webhooks v1. Verify the original bytes before even parsing JSON.
fn authenticate<'a>(
    key: &[u8],
    headers: &'a HeaderMap,
    body: &[u8],
    now: u64,
) -> Option<(&'a str, &'a str)> {
    let id = unique(headers, "webhook-id")?;
    let timestamp = unique(headers, "webhook-timestamp")?;
    let signatures = unique(headers, "webhook-signature")?;
    let grant = unique(headers, "x-mcp-subscription-id")?;
    if !id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        || !timestamp.bytes().all(|b| b.is_ascii_digit())
        || now.abs_diff(timestamp.parse().ok()?) > SKEW_SECS
    {
        return None;
    }
    let mut mac = Hmac::<Sha256>::new_from_slice(key).ok()?;
    mac.update(format!("{id}.{timestamp}.").as_bytes());
    mac.update(body);
    let valid = signatures
        .split_ascii_whitespace()
        .filter_map(|part| part.strip_prefix("v1,"))
        .filter_map(|encoded| BASE64_STANDARD.decode(encoded).ok())
        .any(|tag| mac.clone().verify_slice(&tag).is_ok());
    valid.then_some((id, grant))
}

async fn receive(
    State(state): State<Arc<Endpoint>>,
    uri: Uri,
    headers: HeaderMap,
    bytes: Bytes,
) -> Response {
    if uri.path() != state.path {
        return StatusCode::NOT_FOUND.into_response();
    }
    let media = unique(&headers, "content-type").and_then(|s| s.split(';').next());
    if !media.is_some_and(|s| s.trim().eq_ignore_ascii_case("application/json")) {
        return StatusCode::UNSUPPORTED_MEDIA_TYPE.into_response();
    }
    let Ok(now) = SystemTime::now().duration_since(UNIX_EPOCH) else {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    };
    let Some((id, grant)) = authenticate(state.key.0.as_slice(), &headers, &bytes, now.as_secs())
    else {
        return StatusCode::UNAUTHORIZED.into_response();
    };
    // The routing header is not signed. Bind it to this endpoint's key as
    // soon as events/subscribe returns. Verification precedes that response.
    let registered = state.subscription.get();
    if registered.is_some_and(|expected| expected != grant) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let Ok(value) = serde_json::from_slice::<Value>(&bytes) else {
        return StatusCode::BAD_REQUEST.into_response();
    };
    if value.get("type").and_then(Value::as_str) == Some("verification") {
        return match value
            .get("challenge")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            Some(challenge) => Json(json!({"challenge":challenge})).into_response(),
            None => StatusCode::BAD_REQUEST.into_response(),
        };
    }
    if registered.is_none() {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    let body = match value.get("type") {
        None => {
            let Ok(event) = serde_json::from_value::<EventOccurrence>(value) else {
                return StatusCode::BAD_REQUEST.into_response();
            };
            if event.validate(&state.name).is_err() {
                return StatusCode::BAD_REQUEST.into_response();
            }
            Body::Event(event)
        }
        Some(Value::String(kind)) if kind == "gap" => {
            let Ok(cursor) = serde_json::from_value(value["cursor"].clone()) else {
                return StatusCode::BAD_REQUEST.into_response();
            };
            Body::Gap(cursor)
        }
        Some(Value::String(kind)) if kind == "terminated" => {
            let Ok(error) = serde_json::from_value::<rmcp::ErrorData>(value["error"].clone())
            else {
                return StatusCode::BAD_REQUEST.into_response();
            };
            Body::Terminated(EventError::from_rpc(error))
        }
        Some(Value::String(_)) => return StatusCode::NO_CONTENT.into_response(),
        _ => return StatusCode::BAD_REQUEST.into_response(),
    };
    let (accepted, ack) = oneshot::channel();
    if state
        .tx
        .try_send(Delivery {
            id: id.into(),
            body,
            accepted,
        })
        .is_err()
    {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    match tokio::time::timeout(Duration::from_secs(30), ack).await {
        Ok(Ok(())) => StatusCode::NO_CONTENT.into_response(),
        _ => StatusCode::SERVICE_UNAVAILABLE.into_response(),
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Grant {
    id: String,
    refresh_before: Value,
    pub cursor: Option<String>,
    #[serde(default)]
    pub truncated: bool,
    delivery_status: Option<DeliveryStatus>,
}

#[derive(Deserialize)]
struct DeliveryStatus {
    active: bool,
}

impl Grant {
    pub fn suspended(&self) -> bool {
        self.delivery_status
            .as_ref()
            .is_some_and(|status| !status.active)
    }
}

pub(super) struct Webhook {
    endpoint: Arc<Endpoint>,
    config: WebhookConfig,
    pub messages: mpsc::Receiver<Delivery>,
    pub refresh: Option<Instant>,
    stop: Option<oneshot::Sender<()>>,
    server: tokio::task::JoinHandle<std::io::Result<()>>,
}

impl Webhook {
    pub async fn bind(name: &str, config: &WebhookConfig) -> Result<Self, EventError> {
        let url = config.endpoint()?;
        let mut key = Zeroizing::new([0u8; 32]);
        getrandom::fill(key.as_mut_slice()).map_err(|_| EventError::Callback)?;
        let (tx, messages) = mpsc::channel(32);
        let endpoint = Arc::new(Endpoint {
            path: url.path().to_owned(),
            name: name.to_owned(),
            key: SigningKey(Arc::new(key)),
            subscription: OnceLock::new(),
            tx,
        });
        let listener = TcpListener::bind(config.listen)
            .await
            .map_err(|_| EventError::Callback)?;
        let router = Router::new()
            .fallback(post(receive))
            .layer(DefaultBodyLimit::max(MAX_BODY))
            .with_state(endpoint.clone());
        let (stop, stopped) = oneshot::channel();
        let server = tokio::spawn(async move {
            axum::serve(listener, router)
                .with_graceful_shutdown(async {
                    let _ = stopped.await;
                })
                .await
        });
        Ok(Self {
            endpoint,
            config: config.clone(),
            messages,
            refresh: None,
            stop: Some(stop),
            server,
        })
    }

    pub async fn subscribe(
        &mut self,
        client: &mut Client,
        cursor: Option<&str>,
    ) -> Result<Grant, EventError> {
        let mut params = client.params(cursor);
        params["delivery"] = json!({"mode":"webhook", "url":self.config.url});
        if let Some(ttl) = self.config.ttl_ms {
            params["ttlMs"] = json!(ttl);
        }
        let grant: Grant = client
            .call("events/subscribe", params, Some(&self.endpoint.key))
            .await?;
        if grant.id.is_empty()
            || self.endpoint.subscription.get_or_init(|| grant.id.clone()) != &grant.id
        {
            return Err(EventError::InvalidResponse);
        }
        self.refresh = refresh_at(&grant.refresh_before, SystemTime::now())?;
        Ok(grant)
    }

    pub async fn close(&mut self, client: &mut Client, unsubscribe: bool) {
        if unsubscribe && self.endpoint.subscription.get().is_some() {
            let params = json!({"name":client.subscription.name, "arguments":client.subscription.arguments,
                "delivery":{"url":self.config.url}});
            let _ = tokio::time::timeout(
                Duration::from_secs(2),
                client.call::<Value>("events/unsubscribe", params, None),
            )
            .await;
        }
        self.messages.close();
        drop(self.stop.take());
        if tokio::time::timeout(Duration::from_secs(1), &mut self.server)
            .await
            .is_err()
        {
            self.server.abort();
        }
    }
}

fn refresh_at(value: &Value, now: SystemTime) -> Result<Option<Instant>, EventError> {
    // Even an indefinite registration needs an occasional health check to
    // surface delivery suspension and advance a quiet subscription's cursor.
    if value.is_null() {
        return Ok(Some(Instant::now() + Duration::from_secs(3600)));
    }
    let invalid = EventError::InvalidResponse;
    let expiry: jiff::Timestamp = value
        .as_str()
        .ok_or(invalid)?
        .parse()
        .map_err(|_| invalid)?;
    let expiry = SystemTime::try_from(expiry).map_err(|_| invalid)?;
    let remaining = expiry.duration_since(now).map_err(|_| invalid)?;
    if remaining < Duration::from_millis(100) {
        return Err(invalid);
    }
    // Schedule against the granted absolute expiry, never the suggested TTL.
    Instant::now()
        .checked_add(remaining - remaining / 4)
        .map(Some)
        .ok_or(invalid)
}
