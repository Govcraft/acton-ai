//! Keep the model on the gateway machine. A worker's OpenAI client talks
//! to a private loopback adapter. Only the completion body goes over Acton.
//! The adapter buffers one bounded SSE round. No provider port is published.

use crate::LocalModel;
use acton_ai::prelude::ProviderConfig;
use acton_reactive::{
    distributed::{AgentUri, Export, Node, PeerId, RemoteActor},
    prelude::*,
};
use anyhow::Result;
use axum::{
    extract::DefaultBodyLimit,
    http::{header, HeaderMap, StatusCode},
    routing::post,
    Json, Router,
};
use base64::prelude::{Engine as _, BASE64_URL_SAFE_NO_PAD};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    net::Ipv4Addr,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};
use tokio::{net::TcpListener, task::JoinHandle};
use zeroize::Zeroizing;

const URI: &str = "agent://lab.example/ai/model_01h455vb4pex5vsknk084sn02q";
const TIMEOUT: Duration = Duration::from_secs(40);
const MAX_BODY: usize = 64 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Complete(Value);
impl Request for Complete {
    type Response = Option<String>;
}
impl RemoteRequest for Complete {
    const MESSAGE_TYPE: &'static str = "demo.model.complete.v1";
}

#[derive(Clone)]
pub struct Model {
    client: reqwest::Client,
    target: LocalModel,
    calls: Arc<AtomicUsize>,
}

impl Model {
    pub fn new(target: LocalModel) -> Result<Self> {
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .timeout(TIMEOUT)
            .build()?;
        Ok(Self {
            client,
            target,
            calls: Arc::default(),
        })
    }

    pub fn name(&self) -> &str {
        &self.target.name
    }

    pub fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    async fn complete(&self, body: Value) -> Option<String> {
        if body["model"] != self.name()
            || body["stream"] != true
            || serde_json::to_vec(&body).ok()?.len() > MAX_BODY
            || self.calls.fetch_add(1, Ordering::SeqCst) >= 3
        {
            return None;
        }
        let url = format!("http://127.0.0.1:{}/v1/chat/completions", self.target.port);
        let mut response = self.client.post(url).json(&body).send().await.ok()?;
        if !response.status().is_success() {
            return None;
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = response.chunk().await.ok()? {
            if bytes.len() + chunk.len() > MAX_BODY {
                return None;
            }
            bytes.extend_from_slice(&chunk);
        }
        String::from_utf8(bytes).ok()
    }

    pub async fn export(&self, app: &ActorRuntime, hub: &Node, voters: [PeerId; 3]) -> Result<()> {
        let mut actor = app.clone().new_actor::<()>();
        let io = tokio::runtime::Handle::current();
        let model = self.clone();
        actor.mutate_on::<Complete>(move |_, ctx| {
            let reply = ctx.reply_envelope();
            let body = ctx.message().0.clone();
            let model = model.clone();
            let task = io.spawn(async move { model.complete(body).await });
            Reply::pending(async move {
                reply.send(task.await.ok().flatten()).await;
            })
        });
        let mut export =
            Export::actor(&AgentUri::parse(URI)?, actor.start().await).request::<Complete>()?;
        for id in voters {
            export = export.allow(id);
        }
        hub.export(export)?;
        Ok(())
    }
}

pub struct Adapter {
    listener: TcpListener,
    key: Zeroizing<String>,
}

impl Adapter {
    pub async fn bind() -> Result<Self> {
        let mut secret = Zeroizing::new([0; 32]);
        getrandom::fill(&mut secret[..])?;
        Ok(Self {
            listener: TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await?,
            key: Zeroizing::new(BASE64_URL_SAFE_NO_PAD.encode(&secret[..])),
        })
    }

    pub fn provider(&self, model: &str) -> Result<ProviderConfig> {
        let address = self.listener.local_addr()?;
        Ok(
            ProviderConfig::openai_compatible(format!("http://{address}/v1"), model)
                .with_api_key(self.key.as_str()),
        )
    }

    pub fn serve(self, node: &Node, hub: PeerId) -> Result<JoinHandle<std::io::Result<()>>> {
        let remote = node.actor_at(hub, &AgentUri::parse(URI)?);
        let expected = Arc::new(Zeroizing::new(format!("Bearer {}", self.key.as_str())));
        let router = Router::new()
            .route(
                "/v1/chat/completions",
                post(move |headers: HeaderMap, Json(body): Json<Value>| {
                    forward(headers, expected.clone(), remote.clone(), body)
                }),
            )
            .layer(DefaultBodyLimit::max(MAX_BODY));
        Ok(tokio::spawn(async move {
            axum::serve(self.listener, router).await
        }))
    }
}

async fn forward(
    headers: HeaderMap,
    expected: Arc<Zeroizing<String>>,
    remote: RemoteActor,
    body: Value,
) -> Result<([(header::HeaderName, &'static str); 1], String), StatusCode> {
    if headers.get(header::AUTHORIZATION).map(|h| h.as_bytes()) != Some(expected.as_bytes()) {
        return Err(StatusCode::UNAUTHORIZED);
    }
    let sse = remote
        .ask_with_timeout(Complete(body), TIMEOUT + Duration::from_secs(2))
        .await
        .ok()
        .flatten()
        .ok_or(StatusCode::BAD_GATEWAY)?;
    Ok(([(header::CONTENT_TYPE, "text/event-stream")], sse))
}
