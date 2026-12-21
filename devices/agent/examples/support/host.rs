//! A fresh, private host directory for the scripted turn. The actor saves
//! the complete history before replying and can restart on the same disk.

use std::{
    fs::File,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use acton_ai::{
    messages::{Message, ToolDefinition},
    portable::{Binding, HostError, RoundHost, ToolCode, TurnKey},
    prelude::ActonAI,
};
use acton_ai_device::{Answer, Step};
use acton_core::routing::Error;
use acton_reactive::{distributed::DeviceGateway, prelude::*};
use serde_json::{json, Value};
use tokio::sync::Mutex;

use crate::scenario::URI;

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

fn commit(path: &Path, image: &[u8]) -> io::Result<()> {
    let dir = path.parent().ok_or(io::ErrorKind::InvalidInput)?;
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    file.write_all(image)?;
    file.as_file().sync_all()?;
    file.persist(path)?;
    #[cfg(unix)]
    File::open(dir)?.sync_all()?;
    Ok(())
}

fn load(ai: &ActonAI, key: TurnKey, path: &Path) -> anyhow::Result<RoundHost> {
    Ok(RoundHost::restore(
        ai,
        key,
        bindings()?,
        &std::fs::read(path)?,
    )?)
}

#[derive(Clone, Copy, Debug)]
struct Execute(Step);
impl Request for Execute {
    type Response = Result<Answer, Error>;
}

fn failure(error: HostError) -> Error {
    eprintln!("Host step failed ({error})");
    match error {
        HostError::NotAdmitted => Error::Busy,
        HostError::UnexpectedRequest | HostError::InvalidCheckpoint | HostError::Protocol(_) => {
            Error::Invalid
        }
        _ => Error::Uncertain,
    }
}

async fn worker(ai: &ActonAI, host: RoundHost, path: PathBuf) -> ActorHandle {
    let state = Arc::new(Mutex::new(host));
    let mut actor = ai.runtime().clone().new_actor::<()>();
    let runtime = tokio::runtime::Handle::current();
    actor.mutate_on::<Execute>(move |_, ctx| {
        let reply = ctx.reply_envelope();
        let Execute(Step(request)) = *ctx.message();
        let state = state.clone();
        let path = path.clone();
        let runtime = runtime.clone();
        Reply::pending(async move {
            let result = state
                .lock()
                .await
                .handle_durable(request, |image| {
                    let path = path.clone();
                    let job = runtime.spawn_blocking(move || commit(&path, &image));
                    async move { job.await.map_err(io::Error::other)? }
                })
                .await
                .map(Answer)
                .map_err(failure);
            reply.send(result).await;
        })
    });
    actor.start().await
}

fn register(gateway: &mut DeviceGateway<64>, actor: ActorHandle) -> Result<(), Error> {
    gateway.register::<Step, _, _>(URI, move |step| {
        let actor = actor.clone();
        async move {
            actor
                .ask_with_timeout(Execute(step), Duration::from_secs(6))
                .await
                .map_err(|_| Error::Uncertain)?
        }
    })
}

pub struct Service<'a> {
    ai: &'a ActonAI,
    key: TurnKey,
    folder: tempfile::TempDir,
    actor: ActorHandle,
    pub gateway: DeviceGateway<64>,
}

impl<'a> Service<'a> {
    pub async fn start(ai: &'a ActonAI, key: TurnKey) -> anyhow::Result<Self> {
        let folder = tempfile::tempdir()?;
        let path = folder.path().join("turn");
        let history = vec![Message::user(
            "Read sensor zero, then convert its Celsius reading to Fahrenheit.",
        )];
        let host = RoundHost::new(ai, key, history, bindings()?)?;
        commit(&path, &host.checkpoint()?)?;
        let actor = worker(ai, host, path).await;
        let mut gateway = DeviceGateway::new();
        register(&mut gateway, actor.clone())?;
        Ok(Self {
            ai,
            key,
            folder,
            actor,
            gateway,
        })
    }

    pub async fn restart(&mut self) -> anyhow::Result<()> {
        self.gateway.withdraw::<Step>(URI)?;
        self.actor.stop().await?;
        let path = self.folder.path().join("turn");
        let host = load(self.ai, self.key, &path)?;
        self.actor = worker(self.ai, host, path).await;
        register(&mut self.gateway, self.actor.clone())?;
        Ok(())
    }

    pub async fn finish(self) -> anyhow::Result<String> {
        self.actor.stop().await?;
        let host = load(self.ai, self.key, &self.folder.path().join("turn"))?;
        host.answer()
            .map(str::to_owned)
            .ok_or_else(|| anyhow::anyhow!("missing committed answer"))
    }
}
