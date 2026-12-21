//! A local journal replica. Only a primary with a quorum may publish work.
use crate::{host, scenario::URI};
use acton_ai::{portable::TurnKey, prelude::ActonAI};
use acton_reactive::{
    distributed::{AgentUri, Node, PeerId},
    durable::{
        DurableActor, DurableRequest, RecordedInput, ReplicaConfig, ReplicaHandle, ReplicaRole,
    },
    prelude::{RemoteRequest, Request},
};
use anyhow::{ensure, Result};
use base64::prelude::{Engine as _, BASE64_STANDARD_NO_PAD as BASE64};
use serde::{Deserialize, Serialize};
use std::{
    io,
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::Duration,
};

const JOURNAL: &str = "agent://lab.example/ai/journal_01h455vb4pex5vsknk084sn02q";
pub const WAIT: Duration = Duration::from_secs(12);

pub async fn create(
    node: &Node,
    voters: [PeerId; 3],
    path: PathBuf,
) -> Result<ReplicaHandle<Image>> {
    let storage = ReplicaConfig::new(AgentUri::parse(JOURNAL)?, voters, path)
        .with_pulse(Duration::from_millis(150))
        .local_only();
    Ok(node.create_replica(storage).await?)
}

#[derive(Default, Serialize, Deserialize)]
pub struct Image {
    revision: u64,
    encoded: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Save {
    prior: u64,
    encoded: String,
}
impl Request for Save {
    type Response = bool;
}
impl RemoteRequest for Save {
    const MESSAGE_TYPE: &'static str = "demo.turn.save.v1";
}

impl DurableActor for Image {
    const SCHEMA: &'static str = "demo.turn.image.v1";
    type Command = Save;
    type Reply = bool;
    fn apply(&mut self, save: Save, _: RecordedInput) -> bool {
        if self.revision != save.prior || save.prior == u64::MAX {
            return false;
        }
        self.encoded = save.encoded;
        self.revision += 1;
        true
    }
}

#[derive(Clone)]
pub struct Store(Arc<Writer>);

// A writer is tied to the exact view and image from which its actor started.
// A stale actor must never adopt a newer revision just because it can read it.
struct Writer {
    replica: ReplicaHandle<Image>,
    view: u64,
    revision: AtomicU64,
}

impl Store {
    pub fn acquire(replica: ReplicaHandle<Image>) -> Result<Self> {
        let image = replica.checkpoint()?;
        ensure!(image.status.role == ReplicaRole::Primary, "no primary");
        Ok(Self(Arc::new(Writer {
            replica,
            view: image.status.view,
            revision: AtomicU64::new(image.state.revision),
        })))
    }

    fn current(&self) -> io::Result<acton_reactive::durable::Checkpoint<Image>> {
        let image = self.0.replica.checkpoint().map_err(io::Error::other)?;
        if image.status.role != ReplicaRole::Primary
            || image.status.view != self.0.view
            || image.state.revision != self.0.revision.load(Ordering::Acquire)
        {
            return Err(io::Error::other("stale turn writer"));
        }
        Ok(image)
    }

    pub fn is_new(&self) -> bool {
        self.0.revision.load(Ordering::Acquire) == 0
    }

    pub fn load(&self) -> Result<Vec<u8>> {
        let image = self.current()?;
        ensure!(image.state.revision > 0, "no committed turn");
        Ok(BASE64.decode(image.state.encoded)?)
    }

    pub async fn save(self, bytes: Vec<u8>) -> io::Result<()> {
        // A single writer owns this bounded example. Larger deployments
        // can replicate a reference to private, immutable content instead.
        if bytes.len() > 5500 {
            return Err(io::Error::other("demo checkpoint exceeds 5500 bytes"));
        }
        let prior = self.current()?;
        let sequence = prior
            .local_sequence
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| io::Error::other("invalid writer"))?;
        let save = Save {
            prior: prior.state.revision,
            encoded: BASE64.encode(bytes),
        };
        if !self
            .0
            .replica
            .submit(DurableRequest::new(sequence, save), WAIT)
            .await
            .map_err(io::Error::other)?
        {
            return Err(io::Error::other("writer lost its revision"));
        }
        self.0
            .revision
            .store(prior.state.revision + 1, Ordering::Release);
        self.current()?;
        Ok(())
    }
}

// Every voter observes its own journal. Nothing at the gateway selects
// a winner, copies a checkpoint, or tells a replacement to start.
pub async fn supervise(
    ai: ActonAI,
    key: TurnKey,
    node: Node,
    hub: PeerId,
    replica: ReplicaHandle<Image>,
) -> Result<()> {
    use acton_reactive::prelude::ActorHandleInterface;
    let uri = AgentUri::parse(URI)?;
    let lifetime = Duration::from_secs(210);
    loop {
        let entered = replica
            .wait_for(lifetime, |s| match s.role {
                ReplicaRole::Stopped | ReplicaRole::Failed => true,
                ReplicaRole::Primary => s.prepared == s.committed,
                _ => false,
            })
            .await?;
        match entered.role {
            ReplicaRole::Stopped => return Ok(()),
            ReplicaRole::Failed => anyhow::bail!("replica failed"),
            _ => {}
        }
        let store = Store::acquire(replica.clone())?;
        let actor = host::worker(&ai, key, store, &node, hub).await?;
        let changed = replica
            .wait_for(lifetime, |s| {
                s.view != entered.view || s.role != ReplicaRole::Primary
            })
            .await;
        node.withdraw(&uri);
        actor.stop().await?;
        changed?;
    }
}

#[test]
fn stale_writer_cannot_overwrite_a_newer_turn_or_survive_promotion() -> Result<()> {
    use crate::control::{identities, Credentials, Setup};
    use acton_reactive::prelude::{runtime, ActonApp};
    let mut app = ActonApp::launch();
    runtime::block_on(async {
        let dir = tempfile::tempdir()?;
        let [a, b, c, hub] = identities()?;
        let credentials = [a, b, c];
        let voters = credentials.each_ref().map(Credentials::id);
        let mut seeds = Vec::new();
        let mut cluster = Vec::new();
        for identity in credentials {
            let setup = Setup {
                identity,
                voters,
                hub: hub.id(),
                seeds: seeds.clone(),
                turn: String::new(),
                model: String::new(),
            };
            let node = app.start_node(setup.config("127.0.0.1:0".parse()?)?)?;
            seeds.push(node.local_addr());
            let replica = create(&node, voters, dir.path().join(node.id().to_string())).await?;
            cluster.push((node, replica));
        }
        let index = cluster
            .iter()
            .position(|(_, r)| r.status().role == ReplicaRole::Primary)
            .ok_or_else(|| anyhow::anyhow!("missing primary"))?;
        let (owner, replica) = cluster.remove(index);
        let stale = Store::acquire(replica.clone())?;
        let writer = Store::acquire(replica)?;
        writer.clone().save(vec![1]).await?;
        ensure!(stale.save(vec![2]).await.is_err());
        ensure!(writer.load()? == [1]);
        owner.shutdown().await;
        let next = cluster[0]
            .1
            .wait_for(WAIT, |s| {
                s.primary.is_some() && s.primary != Some(owner.id()) && s.committed >= 1
            })
            .await?;
        let (_, new) = cluster
            .iter()
            .find(|(n, _)| Some(n.id()) == next.primary)
            .unwrap();
        new.wait_for(WAIT, |s| s.role == ReplicaRole::Primary && s.committed >= 1)
            .await?;
        ensure!(writer.save(vec![3]).await.is_err());
        ensure!(Store::acquire(new.clone())?.load()? == [1]);
        app.shutdown_all().await
    })
}
