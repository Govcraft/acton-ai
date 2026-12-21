//! The gateway resolves a single turn URI. The worker at that address
//! uses supervised Acton AI provider and tool actors on the primary.

use crate::{
    quorum::{Cluster, Store, WAIT},
    scenario::URI,
};
use acton_ai::{
    messages::{Message, ToolDefinition},
    portable::{Binding, HostError, RoundHost, ToolCode, TurnKey},
    prelude::ActonAI,
};
use acton_ai_device::{Answer, Step};
use acton_core::routing::{Error, Payload, Rpc};
use acton_reactive::{
    distributed::{AgentUri, DeliveryError, DeviceGateway, Export},
    prelude::*,
};
use anyhow::ensure;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::sync::Mutex;

pub fn definition(name: &str) -> ToolDefinition {
    ToolDefinition::new(
        name,
        "Temperature tool",
        json!({
            "type":"object","properties":{"value":{"type":"integer"}},
            "required":["value"],"additionalProperties":false
        }),
    )
}

pub fn project(args: &Value) -> Option<i32> {
    if args.as_object()?.len() != 1 {
        return None;
    }
    args["value"].as_i64()?.try_into().ok()
}

fn bindings() -> anyhow::Result<Vec<Binding>> {
    Ok(vec![
        Binding::local(ToolCode::new(1)?, definition("sample"), project),
        Binding::host(ToolCode::new(2)?, "fahrenheit", project),
    ])
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Execute(Vec<u8>);
impl Request for Execute {
    type Response = Result<Vec<u8>, DeliveryError>;
}
impl RemoteRequest for Execute {
    const MESSAGE_TYPE: &'static str = Step::NAME;
}

fn failure(error: HostError) -> DeliveryError {
    eprintln!("Host step failed ({error})");
    match error {
        HostError::NotAdmitted => DeliveryError::Busy,
        HostError::UnexpectedRequest | HostError::InvalidCheckpoint | HostError::Protocol(_) => {
            DeliveryError::InvalidMessage
        }
        _ => DeliveryError::NoReply,
    }
}

async fn worker(ai: &ActonAI, host: RoundHost, cluster: &Cluster) -> anyhow::Result<ActorHandle> {
    let state = Arc::new(Mutex::new(host));
    let mut actor = ai.runtime().clone().new_actor::<()>();
    let store = cluster.store();
    actor.mutate_on::<Execute>(move |_, ctx| {
        let reply = ctx.reply_envelope();
        let bytes = ctx.message().0.clone();
        let state = state.clone();
        let store = store.clone();
        Reply::pending(async move {
            let result = execute(&state, store, &bytes).await;
            reply.send(result).await;
        })
    });
    let handle = actor.start().await;
    let uri = AgentUri::parse(URI)?;
    cluster.owner().export(
        Export::actor(&uri, handle.clone())
            .allow(cluster.hub.id())
            .request::<Execute>()?,
    )?;
    ensure!(cluster.hub.actor(&uri).wait_available(WAIT).await? == cluster.owner().id());
    Ok(handle)
}

async fn execute(
    state: &Mutex<RoundHost>,
    store: Store,
    bytes: &[u8],
) -> Result<Vec<u8>, DeliveryError> {
    let Step(request) = Step::decode(bytes).map_err(|_| DeliveryError::InvalidMessage)?;
    let response = state
        .lock()
        .await
        .handle_durable(request, |image| store.clone().save(image))
        .await
        .map_err(failure)?;
    let mut out = [0; acton_ai_device::Response::LEN];
    response
        .encode(&mut out)
        .map_err(|_| DeliveryError::UnexpectedReply)?;
    Ok(out.to_vec())
}

fn register(gateway: &mut DeviceGateway<64>, cluster: &Cluster) -> anyhow::Result<()> {
    // Install this grant exactly once. The URI follows its authenticated owner.
    let remote = cluster.hub.actor(&AgentUri::parse(URI)?);
    gateway.register::<Step, _, _>(URI, move |step| {
        let remote = remote.clone();
        async move {
            let mut buf = [0; acton_ai_device::Request::LEN];
            step.encode(&mut buf)?;
            let answer = remote
                .ask_with_timeout(Execute(buf.to_vec()), WAIT)
                .await
                .map_err(|_| Error::Uncertain)?
                .map_err(|_| Error::Uncertain)?;
            Answer::decode(&answer)
        }
    })?;
    Ok(())
}

pub struct Service<'a> {
    ai: &'a ActonAI,
    key: TurnKey,
    cluster: Cluster,
    actor: ActorHandle,
    pub gateway: DeviceGateway<64>,
}

impl<'a> Service<'a> {
    pub async fn start(ai: &'a ActonAI, key: TurnKey) -> anyhow::Result<Self> {
        let cluster = Cluster::start(ai.runtime()).await?;
        let history = vec![Message::user(
            "Read sensor zero, then convert its Celsius reading to Fahrenheit.",
        )];
        let host = RoundHost::new(ai, key, history, bindings()?)?;
        cluster.store().save(host.checkpoint()?).await?;
        let actor = worker(ai, host, &cluster).await?;
        let mut gateway = DeviceGateway::new();
        register(&mut gateway, &cluster)?;
        Ok(Self {
            ai,
            key,
            cluster,
            actor,
            gateway,
        })
    }

    pub async fn restart(&mut self) -> anyhow::Result<()> {
        self.actor.stop().await?;
        self.cluster.fail_primary().await?;
        let host = RoundHost::restore(
            self.ai,
            self.key,
            bindings()?,
            &self.cluster.store().load()?,
        )?;
        self.actor = worker(self.ai, host, &self.cluster).await?;
        Ok(())
    }

    pub async fn finish(self) -> anyhow::Result<String> {
        self.actor.stop().await?;
        let host = RoundHost::restore(
            self.ai,
            self.key,
            bindings()?,
            &self.cluster.store().load()?,
        )?;
        self.cluster.shutdown().await?;
        host.answer()
            .map(str::to_owned)
            .ok_or_else(|| anyhow::anyhow!("missing committed answer"))
    }
}
