//! A private three-voter history and a separate gateway, all on loopback.
//! Each node gets a different certificate and a different storage file.

use acton_reactive::{
    distributed::{
        AgentUri, Identity, Node, NodeConfig, PeerId, PrivateKeyDer, RootCertStore, ServerName,
    },
    durable::{
        DurableActor, DurableRequest, RecordedInput, ReplicaConfig, ReplicaHandle, ReplicaRole,
    },
    prelude::{ActorRuntime, RemoteRequest, Request},
};
use anyhow::{ensure, Result};
use base64::prelude::{Engine as _, BASE64_STANDARD_NO_PAD as BASE64};
use rcgen::{BasicConstraints, CertificateParams, IsCa, Issuer, KeyPair};
use serde::{Deserialize, Serialize};
use std::{
    io,
    net::{Ipv4Addr, SocketAddr},
    time::Duration,
};

const JOURNAL: &str = "agent://lab.example/ai/journal_01h455vb4pex5vsknk084sn02q";
pub const WAIT: Duration = Duration::from_secs(6);

#[derive(Default, Serialize, Deserialize)]
struct Image {
    revision: u64,
    encoded: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Save {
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
pub struct Store(ReplicaHandle<Image>);

impl Store {
    pub fn load(&self) -> Result<Vec<u8>> {
        let image = self.0.checkpoint()?;
        ensure!(
            image.status.role == ReplicaRole::Primary && image.state.revision > 0,
            "no committed primary"
        );
        Ok(BASE64.decode(image.state.encoded)?)
    }

    pub async fn save(self, bytes: Vec<u8>) -> io::Result<()> {
        // A single writer owns this bounded example. Larger deployments
        // can replicate a reference to private, immutable content instead.
        if bytes.len() > 5500 {
            return Err(io::Error::other("demo checkpoint exceeds 5500 bytes"));
        }
        let prior = self.0.checkpoint().map_err(io::Error::other)?;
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
            .submit(DurableRequest::new(sequence, save), WAIT)
            .await
            .map_err(io::Error::other)?
        {
            return Err(io::Error::other("writer lost its revision"));
        }
        Ok(())
    }
}

fn identities() -> Result<[Identity; 4]> {
    let mut root = CertificateParams::default();
    root.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    let signer = KeyPair::generate()?;
    let ca = root.self_signed(&signer)?;
    let issuer = Issuer::new(root, signer);
    let issue = || -> Result<Identity> {
        let key = KeyPair::generate()?;
        let leaf =
            CertificateParams::new(vec!["localhost".to_owned()])?.signed_by(&key, &issuer)?;
        let mut trust = RootCertStore::empty();
        trust.add(ca.der().clone())?;
        Ok(Identity::new(
            vec![leaf.der().clone()],
            PrivateKeyDer::try_from(key.serialize_der()).map_err(io::Error::other)?,
            trust,
        )?)
    };
    Ok([issue()?, issue()?, issue()?, issue()?])
}

pub struct Cluster {
    nodes: Vec<Node>,
    pub hub: Node,
    replicas: Vec<ReplicaHandle<Image>>,
    active: usize,
    _dir: tempfile::TempDir,
}

impl Cluster {
    pub async fn start(app: &ActorRuntime) -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let [a, b, c, edge] = identities()?;
        let keys = [a, b, c];
        let members = keys.each_ref().map(Identity::id);
        let loopback = SocketAddr::from((Ipv4Addr::LOCALHOST, 0));
        let name = ServerName::try_from("localhost")?;
        let mut nodes = Vec::<Node>::new();
        let mut replicas = Vec::new();
        let mut gateway = NodeConfig::new(loopback, edge.clone());
        for (index, key) in keys.into_iter().enumerate() {
            let mut config = NodeConfig::new(loopback, key).allow(edge.id());
            for &id in &members[index + 1..] {
                config = config.allow(id);
            }
            for node in &nodes {
                config = config.seed(node.id(), node.local_addr(), name.clone());
            }
            let node = app.start_node(config)?;
            gateway = gateway.seed(node.id(), node.local_addr(), name.clone());
            let storage = ReplicaConfig::new(
                AgentUri::parse(JOURNAL)?,
                members,
                dir.path().join(format!("history-{index}")),
            )
            .local_only();
            replicas.push(node.create_replica::<Image>(storage).await?);
            nodes.push(node);
        }
        let hub = app.start_node(gateway)?;
        for peer in members {
            hub.wait_connected(peer, WAIT).await?;
        }
        let mut cluster = Self {
            nodes,
            hub,
            replicas,
            active: 0,
            _dir: dir,
        };
        cluster.select(None, 0).await?;
        Ok(cluster)
    }

    async fn select(&mut self, old: Option<PeerId>, through: u64) -> Result<()> {
        let survivor = self.nodes.iter().position(|n| Some(n.id()) != old).unwrap();
        let status = self.replicas[survivor]
            .wait_for(WAIT, |s| {
                s.primary.is_some() && s.primary != old && s.committed >= through
            })
            .await?;
        let next = self
            .nodes
            .iter()
            .position(|n| Some(n.id()) == status.primary)
            .unwrap();
        self.replicas[next]
            .wait_for(WAIT, |s| {
                s.role == ReplicaRole::Primary && s.committed >= through
            })
            .await?;
        self.active = next;
        Ok(())
    }

    pub fn owner(&self) -> &Node {
        &self.nodes[self.active]
    }
    pub fn store(&self) -> Store {
        Store(self.replicas[self.active].clone())
    }

    pub async fn fail_primary(&mut self) -> Result<()> {
        let old = self.owner().id();
        let through = self.replicas[self.active].status().committed;
        self.owner().shutdown().await;
        self.hub.wait_disconnected(old, WAIT).await?;
        self.select(Some(old), through).await?;
        ensure!(old != self.owner().id());
        println!("Restored history through commit {through} on another voter");
        Ok(())
    }

    pub async fn shutdown(self) -> Result<()> {
        let head = self.replicas[self.active].status();
        for replica in &self.replicas {
            if replica.status().role != ReplicaRole::Stopped {
                let status = replica
                    .wait_for(WAIT, |s| s.committed == head.committed)
                    .await?;
                ensure!(status.state_root == head.state_root, "voters differ");
            }
        }
        self.hub.shutdown().await;
        for node in self.nodes {
            node.shutdown().await;
        }
        Ok(())
    }
}
