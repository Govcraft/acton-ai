//! Retain rmcp's service, codec, cancellation and transport limits. Only a
//! named Events request gets extra HTTP headers. Route push frames before the
//! service spawns independent notification handlers, which can reorder them.

use super::{headers::RoutingHeaders, webhook::SigningKey, EventError};
use reqwest::header::{HeaderName, HeaderValue};
use rmcp::{
    model::{
        ClientJsonRpcMessage, ClientNotification, ClientRequest, CustomNotification, GetMeta,
        RequestId, ServerJsonRpcMessage, ServerNotification,
    },
    transport::{
        common::client_side_sse::BoxedSseResponse,
        streamable_http_client::{
            StreamableHttpClient, StreamableHttpError, StreamableHttpPostResponse,
            StreamableHttpResponseLimits,
        },
        Transport,
    },
    RoleClient,
};
use std::{collections::HashMap, future::Future, sync::Arc};
use tokio::sync::mpsc;

pub(super) type Frame = Result<CustomNotification, EventError>;
pub(super) type Frames = mpsc::Sender<Frame>;

pub(crate) struct EventTransport<T> {
    inner: T,
    streams: HashMap<RequestId, Frames>,
}

impl<T> EventTransport<T> {
    pub(crate) fn new(inner: T) -> Self {
        Self {
            inner,
            streams: HashMap::new(),
        }
    }

    fn route(&mut self, frame: CustomNotification) {
        let Some(id) = frame.get_meta().subscription_id() else {
            return;
        };
        let Some(tx) = self.streams.get(&id) else {
            return;
        };
        // Reserve the last slot to surface overflow. Waiting here would block
        // other subscriptions, tool results, and cancellation on the same peer.
        if tx.capacity() <= 1 {
            let _ = tx.try_send(Err(EventError::Overflow));
            self.streams.remove(&id);
        } else if tx.try_send(Ok(frame)).is_err() {
            self.streams.remove(&id);
        }
    }
}

impl<T: Transport<RoleClient>> Transport<RoleClient> for EventTransport<T> {
    type Error = T::Error;

    fn send(
        &mut self,
        mut message: ClientJsonRpcMessage,
    ) -> impl Future<Output = Result<(), Self::Error>> + Send + 'static {
        match &mut message {
            ClientJsonRpcMessage::Request(r) => {
                if let ClientRequest::CustomRequest(request) = &mut r.request {
                    if let Some(key) = request.extensions.remove::<SigningKey>() {
                        if let Some(params) = request.params.as_mut() {
                            params["delivery"]["secret"] = key.encoded().into();
                        }
                    }
                    if let Some(tx) = request.extensions.remove::<Frames>() {
                        self.streams.insert(r.id.clone(), tx);
                    }
                }
            }
            ClientJsonRpcMessage::Notification(n) => {
                if let ClientNotification::CancelledNotification(cancel) = &n.notification {
                    if let Some(id) = &cancel.params.request_id {
                        self.streams.remove(id);
                    }
                }
            }
            _ => {}
        }
        self.inner.send(message)
    }

    async fn receive(&mut self) -> Option<ServerJsonRpcMessage> {
        loop {
            let message = self.inner.receive().await?;
            match message {
                ServerJsonRpcMessage::Notification(n) => match n.notification {
                    ServerNotification::CustomNotification(frame)
                        if frame.method.starts_with("notifications/events/") =>
                    {
                        self.route(frame)
                    }
                    other => return Some(ServerJsonRpcMessage::notification(other)),
                },
                other => {
                    match &other {
                        ServerJsonRpcMessage::Response(r) => {
                            self.streams.remove(&r.id);
                        }
                        ServerJsonRpcMessage::Error(e) => {
                            if let Some(id) = &e.id {
                                self.streams.remove(id);
                            }
                        }
                        _ => {}
                    }
                    return Some(other);
                }
            }
        }
    }

    async fn close(&mut self) -> Result<(), Self::Error> {
        self.streams.clear();
        self.inner.close().await
    }
}

type Headers = HashMap<HeaderName, HeaderValue>;
type HttpResult<T> = Result<T, StreamableHttpError<reqwest::Error>>;

/// The HTTP client for a server: reqwest's, with the headers an Events
/// request asks for, and with errors that do not name the address. rmcp logs
/// these errors, and an address can hold a password or a key.
#[derive(Clone)]
pub(crate) struct EventHttp(pub reqwest::Client);

impl EventHttp {
    /// Takes the address, what it holds and the token out of an error.
    fn unnamed<T>(uri: &str, auth: Option<&str>, result: HttpResult<T>) -> HttpResult<T> {
        result.map_err(|error| match error {
            StreamableHttpError::Client(error) => StreamableHttpError::Client(error.without_url()),
            // It repeats some of what the server answered.
            StreamableHttpError::UnexpectedServerResponse(answer) => {
                let answer = crate::reason::without_keys(answer.into_owned(), uri, auth);
                StreamableHttpError::UnexpectedServerResponse(answer.into())
            }
            other => other,
        })
    }
}

impl StreamableHttpClient for EventHttp {
    type Error = reqwest::Error;

    async fn post_message(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session: Option<Arc<str>>,
        auth: Option<String>,
        headers: Headers,
    ) -> HttpResult<StreamableHttpPostResponse> {
        self.post_message_with_response_limits(
            uri,
            message,
            session,
            auth,
            headers,
            Default::default(),
        )
        .await
    }

    async fn post_message_with_response_limits(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session: Option<Arc<str>>,
        auth: Option<String>,
        mut headers: Headers,
        limits: StreamableHttpResponseLimits,
    ) -> HttpResult<StreamableHttpPostResponse> {
        if let ClientJsonRpcMessage::Request(r) = &message {
            if let ClientRequest::CustomRequest(request) = &r.request {
                if let Some(extra) = request.extensions.get::<RoutingHeaders>() {
                    headers.extend(extra.0.clone());
                }
            }
        }
        let result = self
            .0
            .post_message_with_response_limits(
                uri.clone(),
                message,
                session,
                auth.clone(),
                headers,
                limits,
            )
            .await;
        Self::unnamed(&uri, auth.as_deref(), result)
    }

    async fn delete_session(
        &self,
        uri: Arc<str>,
        session: Arc<str>,
        auth: Option<String>,
        headers: Headers,
    ) -> HttpResult<()> {
        let result = self
            .0
            .delete_session(uri.clone(), session, auth.clone(), headers)
            .await;
        Self::unnamed(&uri, auth.as_deref(), result)
    }

    async fn get_stream(
        &self,
        uri: Arc<str>,
        session: Option<Arc<str>>,
        last: Option<String>,
        auth: Option<String>,
        headers: Headers,
    ) -> HttpResult<BoxedSseResponse> {
        let result = self
            .0
            .get_stream(uri.clone(), session, last, auth.clone(), headers)
            .await;
        Self::unnamed(&uri, auth.as_deref(), result)
    }

    async fn get_stream_with_max_sse_event_size(
        &self,
        uri: Arc<str>,
        session: Option<Arc<str>>,
        last: Option<String>,
        auth: Option<String>,
        headers: Headers,
        limit: usize,
    ) -> HttpResult<BoxedSseResponse> {
        let result = self
            .0
            .get_stream_with_max_sse_event_size(
                uri.clone(),
                session,
                last,
                auth.clone(),
                headers,
                limit,
            )
            .await;
        Self::unnamed(&uri, auth.as_deref(), result)
    }
}
