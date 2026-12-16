//! A real Streamable HTTP peer. The mock sees only serialized JSON-RPC and
//! headers, preserving the same lifecycle and transport as a remote service.
use acton_mcp::{
    ConfigConnector, EventError, EventMode, EventSubscription, EventUpdate, McpConnector, McpEvent,
    McpServerConfig, WebhookConfig,
};
use axum::{
    body::Body,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::post,
    Json, Router,
};
use base64::{prelude::BASE64_STANDARD, Engine};
use futures::{stream, StreamExt};
use hmac::{Hmac, KeyInit, Mac};
use serde_json::{json, Value};
use sha2::Sha256;
use std::{
    convert::Infallible,
    net::SocketAddr,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::{
    net::TcpListener,
    sync::{mpsc, oneshot},
    task::JoinHandle,
    time::timeout,
};

const LIMIT: Duration = Duration::from_secs(5);

struct Call {
    headers: HeaderMap,
    request: Value,
    reply: oneshot::Sender<Response>,
}

impl Call {
    fn respond(self, result: Value) {
        let body = Json(json!({"jsonrpc":"2.0","id":self.request["id"],"result":result}));
        assert!(self.reply.send(body.into_response()).is_ok());
    }
    fn fail(self, code: i32) {
        let body = Json(
            json!({"jsonrpc":"2.0","id":self.request["id"],"error":{"code":code,"message":"private diagnostic"}}),
        );
        assert!(self.reply.send(body.into_response()).is_ok());
    }
    fn sse(self, frames: Vec<Value>) {
        let frames = frames
            .into_iter()
            .map(|frame| Ok::<_, Infallible>(format!("data: {frame}\n\n")));
        let body = Body::from_stream(stream::iter(frames).chain(stream::pending()));
        assert!(self
            .reply
            .send(([("content-type", "text/event-stream")], body).into_response())
            .is_ok());
    }
}

async fn receive(
    State(tx): State<mpsc::UnboundedSender<Call>>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> Response {
    let (reply, rx) = oneshot::channel();
    if tx
        .send(Call {
            headers,
            request,
            reply,
        })
        .is_err()
    {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    rx.await
        .unwrap_or_else(|_| StatusCode::BAD_REQUEST.into_response())
}

struct Mock {
    url: String,
    requests: mpsc::UnboundedReceiver<Call>,
    server: JoinHandle<()>,
}

impl Drop for Mock {
    fn drop(&mut self) {
        self.server.abort();
    }
}

impl Mock {
    async fn new() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/mcp", listener.local_addr().unwrap());
        let (tx, requests) = mpsc::unbounded_channel();
        let router = Router::new().route("/mcp", post(receive)).with_state(tx);
        let server = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        Self {
            url,
            requests,
            server,
        }
    }

    async fn call(&mut self, method: &str) -> Call {
        let call = timeout(LIMIT, self.requests.recv())
            .await
            .unwrap_or_else(|_| panic!("missing {method}"))
            .unwrap();
        assert_eq!(call.request["method"], method);
        assert_eq!(call.headers["mcp-method"], method);
        assert_eq!(call.headers["mcp-protocol-version"], "2026-07-28");
        assert_eq!(
            call.request["params"]["_meta"]["io.modelcontextprotocol/clientCapabilities"]
                ["extensions"]["io.modelcontextprotocol/events"],
            json!({})
        );
        call
    }

    async fn discover(&mut self, enabled: bool) {
        let capabilities = if enabled {
            json!({"extensions":{"io.modelcontextprotocol/events":{}}})
        } else {
            json!({"tools":{}})
        };
        self.call("server/discover").await.respond(
            json!({"resultType":"complete","supportedVersions":["2026-07-28"],
            "capabilities":capabilities,"ttlMs":0,"cacheScope":"private"}),
        );
    }

    async fn catalog(&mut self, modes: &[&str]) {
        self.discover(true).await;
        let call = self.call("events/list").await;
        assert!(!call.headers.contains_key("mcp-name"));
        call.respond(json!({"resultType":"complete","events":[descriptor(modes)]}));
    }

    fn connector(&self, sub: EventSubscription) -> ConfigConnector {
        ConfigConnector::new(
            "test",
            McpServerConfig::http(&self.url).with_event("watch", sub),
        )
    }
}

fn descriptor(modes: &[&str]) -> Value {
    json!({"name":"task.ready","delivery":modes, "inputSchema":{"type":"object","properties":{
        "filter":{"type":"object","properties":{"region":{"type":"string","x-mcp-header":"Region"}}}}},
        "payloadSchema":{"type":"object"}})
}

fn event(id: &str) -> Value {
    json!({"eventId":id, "name":"task.ready","timestamp":"2026-12-16T00:00:00Z","data":{"task":"A","topic":"cannot.reroute"}})
}

fn observer() -> (
    impl Fn(McpEvent) -> std::future::Ready<bool>,
    mpsc::UnboundedReceiver<McpEvent>,
) {
    let (tx, rx) = mpsc::unbounded_channel();
    (move |event| std::future::ready(tx.send(event).is_ok()), rx)
}

async fn next(rx: &mut mpsc::UnboundedReceiver<McpEvent>) -> EventUpdate {
    let event = timeout(LIMIT, rx.recv()).await.unwrap().unwrap();
    assert_eq!(event.name, "task.ready");
    assert_eq!(event.server, "test");
    assert_eq!(event.subscription, "watch");
    event.update
}

#[tokio::test]
async fn absent_extension_sends_no_events_requests() {
    let mut mock = Mock::new().await;
    let connector = mock.connector(EventSubscription::new("task.ready"));
    let (service, ()) = tokio::join!(connector.connect(), mock.discover(false));
    let service = service.unwrap();
    let err = connector
        .events()
        .unwrap()
        .start(&service, observer().0)
        .await
        .unwrap_err();
    assert_eq!(err, EventError::Unavailable);
    assert!(mock.requests.try_recv().is_err());
    service.cancel().await.unwrap();
}

#[tokio::test]
async fn poll_discovers_pages_routes_headers_and_advances_only_after_delivery() {
    let mut mock = Mock::new().await;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("cursor");
    let mut sub = EventSubscription::new("task.ready").with_mode(EventMode::Poll);
    sub.cursor_file = Some(file.clone());
    sub.arguments
        .insert("filter".into(), json!({"region":"Mérida"}));
    sub.max_events = 2.try_into().ok();
    sub.max_age_ms = Some(60000);
    let connector = mock.connector(sub);
    let (tx, mut rx) = observer();
    let app = async {
        let service = connector.connect().await.unwrap();
        let running = connector
            .events()
            .unwrap()
            .start(&service, tx)
            .await
            .unwrap();
        (service, running)
    };
    let server = async {
        mock.discover(true).await;
        mock.call("events/list")
            .await
            .respond(json!({"resultType":"complete","events":[],"nextCursor":"next"}));
        let page = mock.call("events/list").await;
        assert_eq!(page.request["params"]["cursor"], "next");
        page.respond(json!({"resultType":"complete","events":[descriptor(&["push","poll"])]}));
        let first = mock.call("events/poll").await;
        assert_eq!(first.headers["mcp-name"], "task.ready");
        assert_eq!(first.headers["mcp-param-region"], "=?base64?TcOpcmlkYQ==?=");
        assert_eq!(first.request["params"]["maxEvents"], 2);
        assert_eq!(first.request["params"]["maxAgeMs"], 60000);
        assert_eq!(first.request["params"].get("cursor"), Some(&Value::Null));
        first.respond(json!({"resultType":"complete","events":[],"cursor":"head","truncated":false,"hasMore":true,"nextPollMs":999999}));
    };
    let ((service, running), ()) = tokio::join!(app, server);
    let second = mock.call("events/poll").await;
    assert_eq!(second.request["params"]["cursor"], "head");
    second.respond(
        json!({"resultType":"complete","events":[event("one"),event("one"),event("two")],
        "cursor":"new","truncated":true,"hasMore":true,"nextPollMs":999999}),
    );
    let third = mock.call("events/poll").await;
    assert_eq!(third.request["params"]["cursor"], "new");
    assert_eq!(next(&mut rx).await, EventUpdate::Gap);
    for id in ["one", "two"] {
        let EventUpdate::Occurrence(actual) = next(&mut rx).await else {
            panic!("expected occurrence");
        };
        assert_eq!(actual.event_id, id);
        assert_eq!(actual.data["task"], "A");
    }
    let checkpoint: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    assert_eq!(checkpoint["cursor"], "new");
    assert!(!checkpoint.to_string().contains("Mérida"));
    third.fail(-32024);
    assert_eq!(
        next(&mut rx).await,
        EventUpdate::Error {
            error: EventError::Forbidden,
            retryable: false
        }
    );
    running.shutdown().await;
    service.cancel().await.unwrap();
}

fn frame(id: &Value, name: &str, mut params: Value) -> Value {
    params["_meta"] = json!({"io.modelcontextprotocol/subscriptionId":id});
    json!({"jsonrpc":"2.0","method":format!("notifications/events/{name}"),"params":params})
}

#[tokio::test]
async fn stream_enforces_correlation_preserves_order_and_forwards_terminal_errors() {
    let mut mock = Mock::new().await;
    let connector = mock.connector(EventSubscription::new("task.ready"));
    let (sink, mut rx) = observer();
    let app = async {
        let service = connector.connect().await.unwrap();
        let running = connector
            .events()
            .unwrap()
            .start(&service, sink)
            .await
            .unwrap();
        (service, running)
    };
    let server = async {
        mock.catalog(&["poll", "push"]).await;
        let open = mock.call("events/stream").await;
        assert_eq!(open.headers["mcp-name"], "task.ready");
        let id = open.request["id"].clone();
        open.sse(vec![
            frame(&json!("wrong"), "event", event("other")),
            frame(
                &id,
                "active",
                json!({"heartbeatMs":30000,"cursor":"a","truncated":true}),
            ),
            frame(&id, "event", event("one")),
            frame(&id, "heartbeat", json!({"cursor":"b"})),
            frame(&id, "active", json!({"cursor":"gap","truncated":true})),
            frame(
                &id,
                "error",
                json!({"error":{"code":-32603,"message":"private"}}),
            ),
            frame(&id, "event", event("two")),
            frame(
                &id,
                "terminated",
                json!({"error":{"code":-32024,"message":"private"}}),
            ),
        ]);
    };
    let ((service, mut running), ()) = tokio::join!(app, server);
    assert_eq!(next(&mut rx).await, EventUpdate::Gap);
    assert!(matches!(next(&mut rx).await,EventUpdate::Occurrence(e) if e.event_id=="one"));
    // A new watermark can arrive on the same stream after a replay gap.
    assert_eq!(next(&mut rx).await, EventUpdate::Gap);
    assert_eq!(
        next(&mut rx).await,
        EventUpdate::Error {
            error: EventError::Upstream,
            retryable: true
        }
    );
    assert!(matches!(next(&mut rx).await,EventUpdate::Occurrence(e) if e.event_id=="two"));
    assert_eq!(
        next(&mut rx).await,
        EventUpdate::Error {
            error: EventError::Forbidden,
            retryable: false
        }
    );
    assert_eq!(
        timeout(LIMIT, running.failure()).await.unwrap(),
        Some(EventError::Forbidden)
    );
    running.shutdown().await;
    service.cancel().await.unwrap();
}

const CALLBACK: &str = "https://hooks.example.com/ready";
const GRANT: &str = "sub_example";

async fn webhook() -> (WebhookConfig, SocketAddr) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let listen = listener.local_addr().unwrap();
    (
        WebhookConfig {
            url: CALLBACK.into(),
            listen,
            ttl_ms: 60_000.try_into().ok(),
        },
        listen,
    )
}

struct Sender {
    client: reqwest::Client,
    endpoint: String,
    key: Vec<u8>,
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

impl Sender {
    fn from_subscribe(call: &Call, listen: SocketAddr) -> Self {
        assert_eq!(call.headers["mcp-name"], "task.ready");
        assert!(call.headers["authorization"]
            .to_str()
            .unwrap()
            .starts_with("Bearer "));
        let params = &call.request["params"];
        assert!(params.get("id").is_none());
        assert_eq!(params["delivery"]["url"], CALLBACK);
        assert_eq!(params["delivery"]["mode"], "webhook");
        assert_eq!(params["ttlMs"], 60000);
        let secret = params["delivery"]["secret"].as_str().unwrap();
        let key = BASE64_STANDARD
            .decode(secret.strip_prefix("whsec_").unwrap())
            .unwrap();
        assert_eq!(key.len(), 32);
        Self {
            client: reqwest::Client::new(),
            endpoint: format!("http://{listen}/ready"),
            key,
        }
    }

    fn signed(&self, id: &str, body: &Value, epoch: u64, grant: &str) -> reqwest::RequestBuilder {
        // Keep whitespace so re-serializing parsed JSON would fail verification.
        let bytes = serde_json::to_vec_pretty(body).unwrap();
        let mut mac = Hmac::<Sha256>::new_from_slice(&self.key).unwrap();
        mac.update(format!("{id}.{epoch}.").as_bytes());
        mac.update(&bytes);
        let signature = BASE64_STANDARD.encode(mac.finalize().into_bytes());
        self.client
            .post(&self.endpoint)
            .timeout(LIMIT)
            .header("content-type", "application/json; charset=utf-8")
            .header("webhook-id", id)
            .header("webhook-timestamp", epoch)
            .header("webhook-signature", format!("v1,ZmFrZQ== v1,{signature}"))
            .header("X-MCP-Subscription-Id", grant)
            .body(bytes)
    }

    async fn post(&self, id: &str, body: &Value) -> StatusCode {
        self.signed(id, body, now(), GRANT)
            .send()
            .await
            .unwrap()
            .status()
    }
}

fn grant(seconds: u64) -> Value {
    let expiry =
        jiff::Timestamp::try_from(SystemTime::now() + Duration::from_secs(seconds)).unwrap();
    json!({"resultType":"complete","id":GRANT, "refreshBefore":expiry.to_string(),"cursor":"base","truncated":false})
}

fn authenticated(mock: &Mock, hook: WebhookConfig) -> McpServerConfig {
    McpServerConfig::http(&mock.url)
        .with_auth_token_env("CARGO_PKG_NAME")
        .with_event(
            "watch",
            EventSubscription::new("task.ready").with_webhook(hook),
        )
}

#[tokio::test]
async fn webhook_authenticates_before_parsing_binds_grant_and_refreshes_from_watermark() {
    use std::io::{Read, Seek};
    use tracing_subscriber::util::SubscriberInitExt;
    let mut trace = tempfile::tempfile().unwrap();
    let guard = tracing_subscriber::fmt()
        .with_max_level(tracing_subscriber::filter::LevelFilter::TRACE)
        .with_writer(std::sync::Arc::new(trace.try_clone().unwrap()))
        .finish()
        .set_default();
    let mut mock = Mock::new().await;
    let (hook, addr) = webhook().await;
    let connector = ConfigConnector::new("test", authenticated(&mock, hook));
    let (sink, mut rx) = observer();
    let app = async {
        let service = connector.connect().await.unwrap();
        let running = connector
            .events()
            .unwrap()
            .start(&service, sink)
            .await
            .unwrap();
        (service, running)
    };
    let server = async {
        mock.catalog(&["webhook"]).await;
        let open = mock.call("events/subscribe").await;
        let sender = Sender::from_subscribe(&open, addr);
        let verify = json!({"type":"verification","challenge":"nonce"});
        let bad = sender
            .signed("msg_one", &verify, now(), GRANT)
            .body("corrupt")
            .send()
            .await
            .unwrap();
        assert_eq!(bad.status(), StatusCode::UNAUTHORIZED);
        let stale = sender
            .signed("msg_two", &verify, now() - 301, GRANT)
            .send()
            .await
            .unwrap();
        assert_eq!(stale.status(), StatusCode::UNAUTHORIZED);
        let response = sender
            .signed("msg_three", &verify, now(), GRANT)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let answer: Value = serde_json::from_slice(&response.bytes().await.unwrap()).unwrap();
        assert_eq!(answer, json!({"challenge":"nonce"}));
        assert_eq!(
            sender.post("msg_delivery", &event("one")).await,
            StatusCode::SERVICE_UNAVAILABLE
        );
        open.respond(grant(2));
        sender
    };
    let ((service, running), sender) = tokio::join!(app, server);
    let mut body = event("one");
    body["cursor"] = json!("next");
    let wrong = sender
        .signed("msg_delivery", &body, now(), "other")
        .send()
        .await
        .unwrap();
    assert_eq!(wrong.status(), StatusCode::FORBIDDEN);
    for id in ["msg_delivery", "msg_delivery", "msg_retry"] {
        assert_eq!(sender.post(id, &body).await, StatusCode::NO_CONTENT);
    }
    assert!(
        matches!(next(&mut rx).await,EventUpdate::Occurrence(e) if e.event_id=="one" && e.cursor.as_deref()==Some("next"))
    );
    assert_eq!(
        sender
            .post("msg_gap_a", &json!({"type":"gap","cursor":"gap_mark"}))
            .await,
        StatusCode::NO_CONTENT
    );
    assert_eq!(next(&mut rx).await, EventUpdate::Gap);
    let refresh = mock.call("events/subscribe").await;
    assert_eq!(refresh.request["params"]["cursor"], "gap_mark");
    assert_eq!(Sender::from_subscribe(&refresh, addr).key, sender.key);
    let mut response = grant(60);
    response["deliveryStatus"] = json!({"active":false});
    refresh.respond(response);
    assert_eq!(
        next(&mut rx).await,
        EventUpdate::Error {
            error: EventError::Callback,
            retryable: true
        }
    );
    let close = async {
        let cancel = mock.call("events/unsubscribe").await;
        assert_eq!(cancel.headers["mcp-name"], "task.ready");
        assert_eq!(
            cancel.request["params"]["delivery"],
            json!({"url":CALLBACK})
        );
        assert!(cancel.request["params"].get("id").is_none());
        cancel.respond(json!({"resultType":"complete"}));
    };
    tokio::join!(running.shutdown(), close);
    assert!(TcpListener::bind(addr).await.is_ok());
    service.cancel().await.unwrap();
    drop(guard);
    trace.rewind().unwrap();
    let mut log = String::new();
    trace.read_to_string(&mut log).unwrap();
    assert!(log.contains("events/subscribe"));
    assert!(!log.contains("whsec_"));
    assert!(!log.contains(&BASE64_STANDARD.encode(&sender.key)));
}

#[tokio::test]
async fn webhook_consumer_failure_returns_retryable_response_and_does_not_advance() {
    let mut mock = Mock::new().await;
    let (hook, addr) = webhook().await;
    let mut config = authenticated(&mock, hook);
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("position");
    config.events.get_mut("watch").unwrap().cursor_file = Some(file.clone());
    let connector = ConfigConnector::new("test", config);
    let app = async {
        let service = connector.connect().await.unwrap();
        let running = connector
            .events()
            .unwrap()
            .start(&service, |_| std::future::ready(false))
            .await
            .unwrap();
        (service, running)
    };
    let server = async {
        mock.catalog(&["webhook"]).await;
        let open = mock.call("events/subscribe").await;
        let sender = Sender::from_subscribe(&open, addr);
        open.respond(grant(60));
        sender
    };
    let ((service, mut running), sender) = tokio::join!(app, server);
    let mut body = event("declined");
    body["cursor"] = json!("do_not_save");
    assert_eq!(
        sender.post("msg_attempt", &body).await,
        StatusCode::SERVICE_UNAVAILABLE
    );
    mock.call("events/unsubscribe")
        .await
        .respond(json!({"resultType":"complete"}));
    assert_eq!(
        timeout(LIMIT, running.failure()).await.unwrap(),
        Some(EventError::Delivery)
    );
    let checkpoint: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    assert_eq!(checkpoint["cursor"], "base");
    running.shutdown().await;
    service.cancel().await.unwrap();
}

#[tokio::test]
async fn registration_is_rolled_back_when_a_sibling_subscription_fails() {
    let mut mock = Mock::new().await;
    let (hook, addr) = webhook().await;
    let config =
        authenticated(&mock, hook).with_event("missing", EventSubscription::new("missing"));
    let connector = ConfigConnector::new("test", config);
    let app = async {
        let service = connector.connect().await.unwrap();
        let error = connector
            .events()
            .unwrap()
            .start(&service, observer().0)
            .await
            .unwrap_err();
        assert_eq!(error, EventError::NotFound);
        service.cancel().await.unwrap();
    };
    let server = async {
        mock.catalog(&["webhook"]).await;
        mock.call("events/subscribe").await.respond(grant(60));
        mock.call("events/unsubscribe")
            .await
            .respond(json!({"resultType":"complete"}));
    };
    tokio::join!(app, server);
    assert!(TcpListener::bind(addr).await.is_ok());
}

#[tokio::test]
async fn discovery_only_skips_unsafe_annotations_without_opening_subscriptions() {
    let mut mock = Mock::new().await;
    let connector =
        ConfigConnector::new("test", McpServerConfig::http(&mock.url)).with_event_discovery();
    assert!(connector.events().is_none());
    let app = async {
        let service = connector.connect().await.unwrap();
        let entries = acton_mcp::events::list_events(service.peer())
            .await
            .unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].name, "task.ready");
        service.cancel().await.unwrap();
    };
    let server = async {
        mock.discover(true).await;
        let mut bad = descriptor(&["poll"]);
        bad["name"] = json!("injection");
        bad["inputSchema"]["properties"]["evil"] =
            json!({"type":"string","x-mcp-header":"bad header"});
        let mut duplicate = descriptor(&["push"]);
        duplicate["name"] = json!("ambiguous");
        duplicate["inputSchema"]["properties"]["again"] =
            json!({"type":"string","x-mcp-header":"REGION"});
        mock.call("events/list").await.respond(
            json!({"resultType":"complete","events":[bad,duplicate,descriptor(&["poll"])]}),
        );
    };
    tokio::join!(app, server);
    assert!(mock.requests.try_recv().is_err());
}

#[tokio::test]
async fn header_mismatch_refreshes_the_schema_and_retries_the_original_poll_once() {
    let mut mock = Mock::new().await;
    let mut sub = EventSubscription::new("task.ready");
    sub.arguments
        .insert("filter".into(), json!({"region":"west"}));
    let connector = mock.connector(sub);
    let app = async {
        let service = connector.connect().await.unwrap();
        let running = connector
            .events()
            .unwrap()
            .start(&service, observer().0)
            .await
            .unwrap();
        running.shutdown().await;
        service.cancel().await.unwrap();
    };
    let server = async {
        mock.catalog(&["poll"]).await;
        let old = mock.call("events/poll").await;
        assert_eq!(old.headers["mcp-param-region"], "west");
        let fail = Json(
            json!({"jsonrpc":"2.0","id":old.request["id"],"error":{"code":-32020,"message":"HeaderMismatch"}}),
        );
        assert!(old
            .reply
            .send((StatusCode::BAD_REQUEST, fail).into_response())
            .is_ok());
        let mut new = descriptor(&["poll"]);
        new["inputSchema"]["properties"]["filter"]["properties"]["region"]["x-mcp-header"] =
            json!("Zone");
        mock.call("events/list")
            .await
            .respond(json!({"resultType":"complete","events":[new]}));
        let retry = mock.call("events/poll").await;
        assert_eq!(retry.headers["mcp-param-zone"], "west");
        assert!(!retry.headers.contains_key("mcp-param-region"));
        assert_eq!(
            retry.request["params"]["arguments"],
            old.request["params"]["arguments"]
        );
        retry.respond(
            json!({"resultType":"complete","events":[],"hasMore":false,"nextPollMs":100000}),
        );
    };
    tokio::join!(app, server);
}

#[tokio::test]
async fn file_resume_is_scoped_by_arguments_and_cleared_on_no_replay() {
    let mut mock = Mock::new().await;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("position");
    let mut sub = EventSubscription::new("task.ready");
    sub.cursor_file = Some(file.clone());
    sub.poll_floor_ms = 10.try_into().unwrap();
    for attempt in 0..3 {
        let mut settings = sub.clone();
        if attempt == 1 {
            settings.arguments.insert("changed".into(), json!(true));
        }
        let connector = mock.connector(settings);
        let (sink, mut rx) = observer();
        let app = async {
            let service = connector.connect().await.unwrap();
            let start = connector.events().unwrap().start(&service, sink).await;
            if attempt == 1 {
                assert_eq!(start.unwrap_err(), EventError::Checkpoint);
            } else {
                let mut running = start.unwrap();
                assert_eq!(
                    timeout(LIMIT, running.failure()).await.unwrap(),
                    Some(EventError::Forbidden)
                );
                assert!(matches!(
                    next(&mut rx).await,
                    EventUpdate::Error {
                        error: EventError::Forbidden,
                        ..
                    }
                ));
                running.shutdown().await;
            }
            service.cancel().await.unwrap();
        };
        let server = async {
            mock.catalog(&["poll"]).await;
            if attempt == 1 {
                return;
            }
            let first = mock.call("events/poll").await;
            if attempt == 0 {
                assert!(first.request["params"]["cursor"].is_null());
                first.respond(json!({"resultType":"complete","events":[],"hasMore":true,"cursor":"resume","nextPollMs":1000}));
            } else {
                assert_eq!(first.request["params"]["cursor"], "resume");
                first.respond(json!({"resultType":"complete","events":[],"hasMore":false,"truncated":true,"nextPollMs":1}));
            }
            let second = mock.call("events/poll").await;
            assert_eq!(file.exists(), attempt == 0);
            assert_eq!(second.request["params"]["cursor"].is_null(), attempt == 2);
            second.fail(-32024);
        };
        tokio::join!(app, server);
    }
}

#[tokio::test]
async fn stream_resumes_from_heartbeat_and_refreshes_changed_contract() {
    let mut mock = Mock::new().await;
    let connector = mock.connector(EventSubscription::new("task.ready").with_mode(EventMode::Push));
    let (sink, mut rx) = observer();
    let app = async {
        let service = connector.connect().await.unwrap();
        let running = connector
            .events()
            .unwrap()
            .start(&service, sink)
            .await
            .unwrap();
        (service, running)
    };
    let server = async {
        mock.catalog(&["push"]).await;
        let stream = mock.call("events/stream").await;
        let id = stream.request["id"].clone();
        stream.sse(vec![
            frame(&id, "active", json!({"heartbeatMs":30,"cursor":"a"})),
            frame(&id, "heartbeat", json!({"cursor":"quiet"})),
        ]);
    };
    let ((service, running), ()) = tokio::join!(app, server);
    assert_eq!(
        next(&mut rx).await,
        EventUpdate::Error {
            error: EventError::Timeout,
            retryable: true
        }
    );
    let reopened = mock.call("events/stream").await;
    assert_eq!(reopened.request["params"]["cursor"], "quiet");
    let id = reopened.request["id"].clone();
    reopened.sse(vec![
        frame(&id, "active", json!({"heartbeatMs":9000,"cursor":"b"})),
        frame(
            &id,
            "terminated",
            json!({"error":{"code":-32026,"message":"contract changed",
            "data":{"reason":"schema_changed","feature":"payloadSchema"}}}),
        ),
    ]);
    assert_eq!(
        next(&mut rx).await,
        EventUpdate::Error {
            error: EventError::SchemaChanged,
            retryable: true
        }
    );
    mock.call("events/list")
        .await
        .respond(json!({"resultType":"complete","events":[descriptor(&["push"])]}));
    let replaced = mock.call("events/stream").await;
    assert_eq!(replaced.request["params"]["cursor"], "b");
    let id = replaced.request["id"].clone();
    let mut item = frame(&id, "event", event("after-change"));
    item["params"]["_meta"]["org.example/custom"] = json!(1);
    replaced.sse(vec![
        frame(&id, "active", json!({"heartbeatMs":9000})),
        item,
    ]);
    let EventUpdate::Occurrence(event) = next(&mut rx).await else {
        panic!("expected event");
    };
    assert_eq!(event.event_id, "after-change");
    assert_eq!(
        event.meta.unwrap(),
        json!({"org.example/custom":1}).as_object().unwrap().clone()
    );
    running.shutdown().await;
    service.cancel().await.unwrap();
}

#[tokio::test]
async fn unchallenged_access_denial_is_terminal_and_diagnostics_are_private() {
    for discovering in [true, false] {
        let mut mock = Mock::new().await;
        let connector = mock.connector(EventSubscription::new("task.ready"));
        let app = async {
            match connector.connect().await {
                Err(error) => {
                    assert!(discovering);
                    assert!(
                        matches!(
                            error.kind(),
                            acton_mcp::McpErrorKind::EventDiscovery {
                                error: EventError::Forbidden,
                                ..
                            }
                        ),
                        "{error:?}"
                    );
                    assert!(!error.to_string().contains("diagnostic"));
                }
                Ok(service) => {
                    assert!(!discovering);
                    let result = connector
                        .events()
                        .unwrap()
                        .start(&service, observer().0)
                        .await;
                    assert_eq!(result.unwrap_err(), EventError::Forbidden);
                    service.cancel().await.unwrap();
                }
            }
        };
        let server = async {
            let call = if discovering {
                mock.call("server/discover").await
            } else {
                mock.catalog(&["poll"]).await;
                mock.call("events/poll").await
            };
            assert!(call
                .reply
                .send((StatusCode::FORBIDDEN, "private diagnostic").into_response())
                .is_ok());
        };
        tokio::join!(app, server);
    }
}

#[tokio::test]
async fn configuration_rejects_insecure_credentials_and_ambiguous_routes() {
    let event = EventSubscription::new("task.ready");
    for endpoint in [
        "http://remote.example.org/mcp",
        "https://bad:secret@example.org/mcp",
        "https://example.org/mcp#fragment",
    ] {
        let config = McpServerConfig::http(endpoint)
            .with_auth_token_env("CARGO_PKG_NAME")
            .with_event("issues", event.clone());
        assert!(acton_mcp::EventPlan::new("test", &config).is_err());
    }
    let (a, _) = webhook().await;
    let (b, _) = webhook().await;
    let config = McpServerConfig::stdio("local")
        .with_event("first", event.clone().with_webhook(a))
        .with_event("second", event.with_webhook(b));
    assert!(acton_mcp::EventPlan::new("test", &config).is_err());
}

#[tokio::test]
async fn shutdown_drains_an_in_flight_acknowledgement_before_saving_the_cursor() {
    use std::sync::Arc;
    use tokio::sync::Notify;
    let mut mock = Mock::new().await;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("position");
    let mut sub = EventSubscription::new("task.ready");
    sub.cursor_file = Some(file.clone());
    let connector = mock.connector(sub);
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let app = async {
        let service = connector.connect().await.unwrap();
        let entered = entered.clone();
        let release = release.clone();
        let running = connector
            .events()
            .unwrap()
            .start(&service, move |_| {
                let release = release.clone();
                entered.notify_one();
                async move {
                    release.notified().await;
                    true
                }
            })
            .await
            .unwrap();
        (service, running)
    };
    let server = async {
        mock.catalog(&["poll"]).await;
        mock.call("events/poll").await.respond(json!({
            "resultType":"complete", "events":[event("first")], "cursor":"accepted",
            "hasMore":false, "nextPollMs":60000
        }));
    };
    let ((service, running), ()) = tokio::join!(app, server);
    timeout(LIMIT, entered.notified()).await.unwrap();
    tokio::join!(biased; running.shutdown(), async {
        tokio::task::yield_now().await;
        assert!(!file.exists());
        release.notify_one();
    });
    let checkpoint: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    assert_eq!(checkpoint["cursor"], "accepted");
    service.cancel().await.unwrap();
}

#[tokio::test]
async fn concurrent_push_filters_each_receive_the_same_event_id_once() {
    let mut mock = Mock::new().await;
    let mut config = McpServerConfig::http(&mock.url);
    for region in ["north", "south"] {
        let mut sub = EventSubscription::new("task.ready");
        sub.arguments
            .insert("filter".into(), json!({"region":region}));
        config = config.with_event(region, sub);
    }
    let connector = ConfigConnector::new("test", config);
    let (sink, mut rx) = observer();
    let app = async {
        let service = connector.connect().await.unwrap();
        let running = connector
            .events()
            .unwrap()
            .start(&service, sink)
            .await
            .unwrap();
        (service, running)
    };
    let server = async {
        mock.catalog(&["push"]).await;
        for _ in 0..2 {
            let call = mock.call("events/stream").await;
            let id = &call.request["id"];
            let region = call.headers["mcp-param-region"].to_str().unwrap();
            let mut body = event("shared");
            body["data"]["region"] = json!(region);
            let frames = vec![
                frame(id, "active", json!({"heartbeatMs":30000,"cursor":"base"})),
                frame(id, "event", body.clone()),
                frame(id, "event", body),
                frame(
                    id,
                    "terminated",
                    json!({"error":{"code":-32024,"message":"private"}}),
                ),
            ];
            call.sse(frames);
        }
    };
    let ((service, mut running), ()) = tokio::join!(app, server);
    let mut observed = Vec::new();
    for _ in 0..2 {
        assert_eq!(
            timeout(LIMIT, running.failure()).await.unwrap(),
            Some(EventError::Forbidden)
        );
    }
    while let Ok(msg) = rx.try_recv() {
        if let EventUpdate::Occurrence(event) = msg.update {
            assert_eq!(event.event_id, "shared");
            assert_eq!(event.data["region"], msg.subscription);
            observed.push(msg.subscription);
        }
    }
    observed.sort();
    assert_eq!(observed, ["north", "south"]);
    running.shutdown().await;
    service.cancel().await.unwrap();
}

#[tokio::test]
async fn signed_revocation_is_acknowledged_once_without_recreating_the_subscription() {
    let mut mock = Mock::new().await;
    let (hook, addr) = webhook().await;
    let connector = ConfigConnector::new("test", authenticated(&mock, hook));
    let (sink, mut rx) = observer();
    let app = async {
        let service = connector.connect().await.unwrap();
        let running = connector
            .events()
            .unwrap()
            .start(&service, sink)
            .await
            .unwrap();
        (service, running)
    };
    let server = async {
        mock.catalog(&["webhook"]).await;
        let open = mock.call("events/subscribe").await;
        let sender = Sender::from_subscribe(&open, addr);
        open.respond(grant(60));
        sender
    };
    let ((service, mut running), sender) = tokio::join!(app, server);
    let body = json!({"type":"terminated","error":{"code":-32024,"message":"private"}});
    assert_eq!(
        sender.post("msg_revoke", &body).await,
        StatusCode::NO_CONTENT
    );
    assert_eq!(
        next(&mut rx).await,
        EventUpdate::Error {
            error: EventError::Forbidden,
            retryable: false
        }
    );
    assert_eq!(
        timeout(LIMIT, running.failure()).await.unwrap(),
        Some(EventError::Forbidden)
    );
    running.shutdown().await;
    assert!(mock.requests.try_recv().is_err());
    assert!(rx.try_recv().is_err());
    service.cancel().await.unwrap();
}
