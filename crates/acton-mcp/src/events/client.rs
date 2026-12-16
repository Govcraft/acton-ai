//! Typed client operations on the same rmcp peer used for tools.
use super::{
    headers::RoutingHeaders, transport::Frame, webhook::SigningKey, EventDescriptor, EventError,
    EventMode, EventSubscription, EXTENSION,
};
use rmcp::{
    model::{
        ClientRequest, CustomRequest, ProtocolVersion, ServerResult, DEFAULT_LIST_ALL_MAX_PAGES,
    },
    service::{PeerRequestOptions, RequestHandle},
    transport::{streamable_http_client::StreamableHttpError, DynamicTransportError},
    Peer, RoleClient, ServiceError,
};
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{json, Value};
use std::{collections::HashSet, time::Duration};
use tokio::sync::mpsc;

pub(super) const REQUEST_TIMEOUT: Duration = Duration::from_secs(15);
type ClientPeer = Peer<RoleClient>;

impl EventError {
    pub(crate) fn from_transport(error: &DynamicTransportError) -> Self {
        let Some(http) = error
            .error
            .downcast_ref::<StreamableHttpError<reqwest::Error>>()
        else {
            return Self::Disconnected;
        };
        match http {
            StreamableHttpError::AuthRequired(_) | StreamableHttpError::InsufficientScope(_) => {
                Self::Forbidden
            }
            StreamableHttpError::HttpStatus(status) if status.status == 429 => {
                Self::ResourceExhausted
            }
            StreamableHttpError::HttpStatus(_) => Self::Upstream,
            // Without a WWW-Authenticate challenge rmcp reports only a
            // status line plus a diagnostic body. Never expose that body.
            StreamableHttpError::UnexpectedServerResponse(status)
                if status.starts_with("HTTP 401 ") || status.starts_with("HTTP 403 ") =>
            {
                Self::Forbidden
            }
            StreamableHttpError::UnexpectedServerResponse(_)
            | StreamableHttpError::UnexpectedContentType(_)
            | StreamableHttpError::ResponseBodyTooLarge { .. }
            | StreamableHttpError::Deserialize(_) => Self::InvalidResponse,
            _ => Self::Disconnected,
        }
    }

    pub(crate) fn from_rpc(error: rmcp::ErrorData) -> Self {
        if error.code.0 == -32026
            && error.data.as_ref().is_some_and(|data| {
                data["reason"] == "schema_changed"
                    && matches!(
                        data["feature"].as_str(),
                        Some("payloadSchema" | "inputSchema")
                    )
            })
        {
            return Self::SchemaChanged;
        }
        Self::from_code(error.code.0)
    }

    pub(super) fn needs_catalog(self) -> bool {
        matches!(self, Self::NotFound | Self::SchemaChanged)
    }

    pub(crate) fn from_code(code: i32) -> Self {
        match code {
            -32601 => Self::Unavailable,
            -32602 => Self::InvalidParams,
            -32020 => Self::HeaderMismatch,
            -32023 => Self::NotFound,
            -32024 => Self::Forbidden,
            -32025 => Self::ResourceExhausted,
            -32026 => Self::Unsupported,
            -32027 => Self::Callback,
            _ => Self::Upstream,
        }
    }
}

impl From<ServiceError> for EventError {
    fn from(error: ServiceError) -> Self {
        match error {
            e if e.is_authorization_required() || e.auth_challenge().is_some() => Self::Forbidden,
            ServiceError::McpError(e) => Self::from_rpc(e),
            ServiceError::TransportClosed => Self::Disconnected,
            ServiceError::TransportSend(e) => Self::from_transport(&e),
            ServiceError::Timeout { .. } => Self::Timeout,
            _ => Self::InvalidResponse,
        }
    }
}

async fn request(peer: &ClientPeer, request: CustomRequest) -> Result<Value, EventError> {
    let reply = peer
        .send_request_with_option(
            ClientRequest::CustomRequest(request),
            PeerRequestOptions::with_timeout(REQUEST_TIMEOUT),
        )
        .await?
        .await_response()
        .await?;
    let result = match reply {
        ServerResult::CustomResult(custom) => custom.0,
        ServerResult::TaskAckResult(ack) => {
            serde_json::to_value(ack).map_err(|_| EventError::InvalidResponse)?
        }
        _ => return Err(EventError::InvalidResponse),
    };
    if result.get("resultType").and_then(Value::as_str) != Some("complete") {
        return Err(EventError::InvalidResponse);
    }
    Ok(result)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CatalogPage {
    events: Vec<Value>,
    next_cursor: Option<String>,
}

/// Fetch and validate the complete advertised catalog. An unsupported peer
/// receives no Events requests. Invalid routing annotations exclude an entry.
///
/// # Errors
/// Returns an error on missing capabilities, protocol errors, or ambiguous
/// catalogs (duplicate names, repeated cursors, excessive page count).
pub async fn list_events(peer: &ClientPeer) -> Result<Vec<EventDescriptor>, EventError> {
    let supported = peer.peer_info().is_some_and(|info| {
        info.protocol_version >= ProtocolVersion::V_2026_07_28
            && info
                .capabilities
                .extensions
                .as_ref()
                .is_some_and(|ex| ex.contains_key(EXTENSION))
    });
    if !supported {
        return Err(EventError::Unavailable);
    }
    let mut result = Vec::new();
    let mut names = HashSet::new();
    let mut cursors = HashSet::new();
    let mut params = None;
    for _ in 0..DEFAULT_LIST_ALL_MAX_PAGES {
        let value = request(peer, CustomRequest::new("events/list", params)).await?;
        let page: CatalogPage =
            serde_json::from_value(value).map_err(|_| EventError::InvalidResponse)?;
        for raw in page.events {
            let Ok(item) = serde_json::from_value::<EventDescriptor>(raw) else {
                continue;
            };
            if item.name.trim().is_empty()
                || item.delivery.is_empty()
                || item.delivery.contains(&EventMode::Auto)
                || item.headers(None).is_err()
            {
                continue;
            }
            if !names.insert(item.name.clone()) {
                return Err(EventError::InvalidResponse);
            }
            result.push(item);
        }
        let Some(cursor) = page.next_cursor else {
            return Ok(result);
        };
        if !cursors.insert(cursor.clone()) {
            return Err(EventError::InvalidResponse);
        }
        params = Some(json!({"cursor": cursor}));
    }
    Err(EventError::InvalidResponse)
}

pub(super) struct Client {
    pub peer: ClientPeer,
    pub subscription: EventSubscription,
    pub mode: EventMode,
    headers: RoutingHeaders,
}

impl Client {
    pub fn for_subscription(
        peer: &ClientPeer,
        subscription: &EventSubscription,
        catalog: &[EventDescriptor],
    ) -> Result<Self, EventError> {
        let descriptor = catalog
            .iter()
            .find(|d| d.name == subscription.name)
            .ok_or(EventError::NotFound)?;
        let mode = match subscription.mode {
            EventMode::Auto if descriptor.delivery.contains(&EventMode::Push) => EventMode::Push,
            EventMode::Auto => EventMode::Poll,
            mode => mode,
        };
        if !descriptor.delivery.contains(&mode) {
            return Err(EventError::Unsupported);
        }
        let headers = descriptor.headers(Some(&subscription.arguments))?;
        Ok(Self {
            peer: peer.clone(),
            subscription: subscription.clone(),
            mode,
            headers,
        })
    }

    pub async fn refresh_catalog(&mut self) -> Result<(), EventError> {
        let catalog = list_events(&self.peer).await?;
        *self = Self::for_subscription(&self.peer, &self.subscription, &catalog)?;
        Ok(())
    }

    pub fn params(&self, cursor: Option<&str>) -> Value {
        let mut params = json!({
            "name":self.subscription.name, "arguments":self.subscription.arguments, "cursor":cursor
        });
        if let Some(ms) = self.subscription.max_age_ms {
            params["maxAgeMs"] = json!(ms);
        }
        params
    }

    fn message(&self, method: &'static str, params: Value) -> CustomRequest {
        let mut request = CustomRequest::new(method, Some(params));
        request.extensions.insert(self.headers.clone());
        request
    }

    pub async fn call<T: DeserializeOwned>(
        &mut self,
        method: &'static str,
        params: Value,
        key: Option<&SigningKey>,
    ) -> Result<T, EventError> {
        let message = |client: &Self, params| {
            let mut message = client.message(method, params);
            if let Some(key) = key {
                message.extensions.insert(key.clone());
            }
            message
        };
        let result = request(&self.peer, message(self, params.clone())).await;
        let refresh = result.as_ref().is_err_and(|e| {
            *e == EventError::HeaderMismatch
                || (method != "events/unsubscribe" && e.needs_catalog())
        });
        let value = if refresh {
            let original_mode = self.mode;
            self.refresh_catalog().await?;
            if original_mode != self.mode {
                return Err(EventError::Unsupported);
            }
            request(&self.peer, message(self, params)).await?
        } else {
            result?
        };
        serde_json::from_value(value).map_err(|_| EventError::InvalidResponse)
    }

    pub async fn stream(&self, cursor: Option<&str>) -> Result<Push, EventError> {
        let (tx, frames) = mpsc::channel::<Frame>(65);
        let mut message = self.message("events/stream", self.params(cursor));
        // The transport registers this channel with the allocated JSON-RPC id
        // before writing any bytes, including for a synchronous first frame.
        message.extensions.insert(tx);
        let request = self
            .peer
            .send_request_with_option(message.into(), PeerRequestOptions::no_options())
            .await?;
        Ok(Push { frames, request })
    }
}

pub(super) struct Push {
    frames: mpsc::Receiver<Frame>,
    request: RequestHandle<RoleClient>,
}

impl Push {
    pub async fn next(
        &mut self,
        deadline: Duration,
    ) -> Result<rmcp::model::CustomNotification, EventError> {
        tokio::select! {
            biased;
            Some(frame) = self.frames.recv() => frame,
            result = &mut self.request.rx => Err(match result {
                Ok(Err(e)) => e.into(),
                Ok(Ok(_)) => EventError::Upstream,
                Err(_) => EventError::Disconnected,
            }),
            _ = tokio::time::sleep(deadline) => Err(EventError::Timeout),
        }
    }

    pub async fn close(self) {
        let _ = tokio::time::timeout(Duration::from_secs(2), self.request.cancel(None)).await;
    }
}
