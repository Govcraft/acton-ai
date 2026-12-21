//! Run three independent voters. The gateway knows a stable turn URI and
//! one grant. Only the test driver observes which process owns that URI.

use crate::{
    control::{self, read, send, Begin, Command, Credentials, Proof, Setup},
    host::{self, Report},
    inference::Model,
    quorum::WAIT,
    scenario::URI,
};
use acton_ai_device::TurnKey;
use acton_reactive::{
    distributed::{AgentUri, DeviceGateway, Node, NodeConfig, PeerId, ServerName},
    prelude::ActorRuntime,
};
use anyhow::{ensure, Context, Result};
use std::{
    net::{Ipv4Addr, SocketAddr},
    path::PathBuf,
    process::Stdio,
};
use tokio::{
    io::{AsyncRead, AsyncWrite},
    process::Child,
};

pub enum Launch {
    Local,
    External(PathBuf),
    #[cfg(test)]
    Task,
}

trait Pipe: AsyncRead + AsyncWrite + Unpin + Send {}
impl<T: AsyncRead + AsyncWrite + Unpin + Send> Pipe for T {}

enum Job {
    Process(Child),
    #[cfg(test)]
    Task(tokio::task::JoinHandle<Result<crate::voter::Exit>>),
}

struct Peer {
    id: PeerId,
    pipe: Box<dyn Pipe>,
    job: Job,
    _directory: Option<tempfile::TempDir>,
}

impl Peer {
    fn spawn(launch: &Launch, slot: usize, id: PeerId) -> Result<Self> {
        use tokio::process::Command as Process;
        let mut directory = None;
        let mut cmd = match launch {
            Launch::Local => {
                let dir = tempfile::tempdir()?;
                let mut cmd = Process::new(std::env::current_exe()?);
                cmd.args(["--voter", "127.0.0.1"]).arg(dir.path());
                directory = Some(dir);
                cmd
            }
            Launch::External(path) => {
                let mut cmd = Process::new(path);
                cmd.arg((slot + 1).to_string())
                    .env("ACTON_AGENT_BINARY", std::env::current_exe()?);
                cmd
            }
            #[cfg(test)]
            Launch::Task => {
                let dir = tempfile::tempdir()?;
                let (pipe, voter) = tokio::io::duplex(8192);
                let task = tokio::spawn(async move {
                    crate::voter::serve(voter, (Ipv4Addr::LOCALHOST, 0).into(), dir.path(), || {
                        crate::voter::Exit::Crash
                    })
                    .await
                });
                return Ok(Self {
                    id,
                    pipe: Box::new(pipe),
                    job: Job::Task(task),
                    _directory: None,
                });
            }
        };
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()?;
        let pipe = tokio::io::join(
            child.stdout.take().context("missing stdout")?,
            child.stdin.take().context("missing stdin")?,
        );
        Ok(Self {
            id,
            pipe: Box::new(pipe),
            job: Job::Process(child),
            _directory: directory,
        })
    }

    async fn inspect(&mut self, through: u64) -> Result<Proof> {
        send(&mut self.pipe, &Command::Inspect { through }).await?;
        read(&mut self.pipe).await
    }

    async fn exit(mut self, crash: bool) -> Result<()> {
        let command = if crash { Command::Crash } else { Command::Stop };
        send(&mut self.pipe, &command).await?;
        let code = match self.job {
            Job::Process(mut child) => child
                .wait()
                .await?
                .code()
                .context("voter killed by signal")?,
            #[cfg(test)]
            Job::Task(handle) => match handle.await?? {
                crate::voter::Exit::Clean => 0,
                crate::voter::Exit::Crash => control::CRASH,
            },
        };
        ensure!(
            code == if crash { control::CRASH } else { 0 },
            "unexpected voter exit {code}"
        );
        Ok(())
    }
}

pub struct Service {
    hub: Node,
    peers: Vec<Option<Peer>>,
    failed: Option<Proof>,
    model: Model,
    pub gateway: DeviceGateway<64>,
}

impl Service {
    pub async fn start(
        app: &ActorRuntime,
        key: TurnKey,
        model: Model,
        launch: Launch,
    ) -> Result<Self> {
        let [a, b, c, edge] = control::identities()?;
        // Keep host slots reproducible across runs with fresh certificates.
        // Acton determines the primary from the journal URI and membership.
        let mut keys = [a, b, c];
        keys.sort_by_key(Credentials::id);
        let voters = keys.each_ref().map(Credentials::id);
        let hub_id = edge.id();
        let mut config = NodeConfig::new((Ipv4Addr::LOCALHOST, 0).into(), edge.identity()?);
        let pending = voters
            .into_iter()
            .enumerate()
            .map(|(slot, id)| Peer::spawn(&launch, slot, id))
            .collect::<Result<Vec<_>>>()?;
        let mut peers = Vec::new();
        let mut seeds = Vec::new();
        for (slot, (identity, mut peer)) in keys.into_iter().zip(pending).enumerate() {
            let setup = Setup {
                identity,
                voters,
                hub: hub_id,
                seeds: seeds.clone(),
                turn: key.to_string(),
                model: model.name().to_owned(),
            };
            send(&mut peer.pipe, &setup).await?;
            let address: SocketAddr = read(&mut peer.pipe)
                .await
                .with_context(|| format!("voter {} startup", slot + 1))?;
            ensure!(
                address.is_ipv4() && address.port() != 0 && !seeds.contains(&address),
                "invalid voter endpoint"
            );
            config = config.seed(peer.id, address, ServerName::try_from("localhost")?);
            seeds.push(address);
            peers.push(Some(peer));
        }
        let hub = app.start_node(config)?;
        model.export(app, &hub, voters).await?;
        for peer in voters {
            hub.wait_connected(peer, WAIT)
                .await
                .context("voter unavailable")?;
        }
        // Start replication only after every launcher has staged its binary
        // and the gateway has authenticated all three peers.
        for peer in peers.iter_mut().flatten() {
            send(&mut peer.pipe, &Begin).await?;
        }
        let mut gateway = DeviceGateway::new();
        host::register(&mut gateway, &hub)?;
        let service = Self {
            hub,
            peers,
            failed: None,
            model,
            gateway,
        };
        let slot = service.owner().await?;
        println!(
            "Three TLS voters connected. Voter {} owns the turn.",
            slot + 1
        );
        Ok(service)
    }

    async fn owner(&self) -> Result<usize> {
        let owner = self
            .hub
            .actor(&AgentUri::parse(URI)?)
            .wait_available(WAIT)
            .await
            .context("turn not advertised")?;
        self.peers
            .iter()
            .position(|p| p.as_ref().is_some_and(|p| p.id == owner))
            .context("turn advertised by a non-voter")
    }

    pub async fn crash_primary(&mut self) -> Result<()> {
        let slot = self.owner().await?;
        let mut old = self.peers[slot].take().context("missing voter")?;
        let proof = old.inspect(0).await?;
        ensure!(
            proof.primary == Some(old.id) && proof.conversions == 1 && self.model.calls() == 2,
            "unexpected primary or work count before fault"
        );
        let id = old.id;
        old.exit(true).await?;
        self.hub.wait_disconnected(id, WAIT).await?;
        println!(
            "Dropped the reply and lost voter {} after commit {} in view {}.",
            slot + 1,
            proof.committed,
            proof.view
        );
        self.failed = Some(proof);
        Ok(())
    }

    pub async fn finish(mut self) -> Result<Report> {
        let slot = self.owner().await?;
        let failed = self.failed.context("missing injected fault")?;
        let active = self.peers[slot].as_mut().context("missing replacement")?;
        let head = active.inspect(failed.committed).await?;
        ensure!(
            head.primary == Some(active.id)
                && head.primary != failed.primary
                && head.view > failed.view
                && head.committed > failed.committed,
            "no new primary"
        );
        send(&mut active.pipe, &Command::Report).await?;
        let report: Report = read(&mut active.pipe).await?;
        ensure!(self.model.calls() == 3, "unexpected model call count");
        let mut survivors = 0;
        for peer in self.peers.iter_mut().flatten() {
            let proof = peer.inspect(head.committed).await?;
            ensure!(
                proof.conversions == 0,
                "conversion ran again after the fault"
            );
            ensure!(
                proof.primary == head.primary
                    && proof.view == head.view
                    && proof.committed == head.committed
                    && proof.root == head.root,
                "voters differ"
            );
            survivors += 1;
        }
        ensure!(survivors == 2, "unexpected survivor count");
        println!(
            "Voter {} restored the turn. Both survivors match at commit {} in view {}.",
            slot + 1,
            head.committed,
            head.view
        );
        for peer in self.peers.into_iter().flatten() {
            peer.exit(false).await?;
        }
        self.hub.shutdown().await;
        Ok(report)
    }
}
