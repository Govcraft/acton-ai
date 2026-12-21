//! Each process owns a voting identity, journal, Acton AI runtime, and
//! an independently activated worker. No launcher command promotes a voter.

use crate::{
    control::{read, send, Begin, Command, Proof, Setup},
    host,
    inference::Adapter,
    quorum::{self, Image, Store, WAIT},
};
use acton_ai::{portable::TurnKey, prelude::ActonAI};
use acton_reactive::{
    distributed::{Node, PeerId},
    durable::ReplicaHandle,
};
use anyhow::{ensure, Context, Result};
use std::{
    net::SocketAddr,
    path::Path,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};
use tokio::io::{AsyncRead, AsyncWrite};

pub enum Exit {
    Clean,
    #[cfg(test)]
    Crash,
}

pub async fn serve(
    mut pipe: impl AsyncRead + AsyncWrite + Unpin,
    bind: SocketAddr,
    directory: &Path,
    crash: fn() -> Exit,
) -> Result<Exit> {
    let setup: Setup = read(&mut pipe).await?;
    let key = setup.turn.parse()?;
    let voters = setup.voters;
    let hub = setup.hub;
    let relay = Adapter::bind().await?;
    let calls = Arc::new(AtomicUsize::default());
    let ai = host::runtime(relay.provider(&setup.model)?, calls.clone()).await?;
    let node = ai.runtime().start_node(setup.config(bind)?)?;
    let server = relay.serve(&node, hub)?;
    send(&mut pipe, &node.local_addr()).await?;
    let Begin = read(&mut pipe).await?;
    for peer in [hub].into_iter().chain(voters).filter(|&p| p != node.id()) {
        node.wait_connected(peer, Duration::from_secs(30))
            .await
            .context("incomplete voter mesh")?;
    }
    let replica = quorum::create(&node, voters, directory.join("history")).await?;
    let voter = Voter {
        ai,
        key,
        node,
        calls,
        replica,
        crash,
    };
    let result = voter.run(pipe, hub).await;
    server.abort();
    voter.node.shutdown().await;
    voter.ai.shutdown().await?;
    result
}

struct Voter {
    ai: ActonAI,
    crash: fn() -> Exit,
    key: TurnKey,
    node: Node,
    calls: Arc<AtomicUsize>,
    replica: ReplicaHandle<Image>,
}

impl Voter {
    async fn run(
        &self,
        mut pipe: impl AsyncRead + AsyncWrite + Unpin,
        hub: PeerId,
    ) -> Result<Exit> {
        let supervise = quorum::supervise(
            self.ai.clone(),
            self.key,
            self.node.clone(),
            hub,
            self.replica.clone(),
        );
        tokio::pin!(supervise);
        let command = tokio::select! {
            stopped = &mut supervise => {
                stopped?;
                anyhow::bail!("supervisor stopped unexpectedly")
            },
            command = self.control(&mut pipe) => command?,
        };
        self.replica.shutdown().await;
        supervise.await?;
        Ok(command)
    }

    async fn control(&self, pipe: &mut (impl AsyncRead + AsyncWrite + Unpin)) -> Result<Exit> {
        loop {
            match read(pipe).await? {
                Command::Inspect { through } => {
                    let status = self
                        .replica
                        .wait_for(WAIT, |s| s.primary.is_some() && s.committed >= through)
                        .await?;
                    ensure!(status.prepared == status.committed, "uncommitted operation");
                    let proof = Proof {
                        primary: status.primary,
                        view: status.view,
                        committed: status.committed,
                        root: status.state_root,
                        conversions: self.calls.load(Ordering::SeqCst),
                    };
                    send(pipe, &proof).await?;
                }
                Command::Report => {
                    let image = Store::acquire(self.replica.clone())?.load()?;
                    let report = host::report(&self.ai, self.key, &image)?;
                    send(pipe, &report).await?;
                }
                Command::Crash => return Ok((self.crash)()),
                Command::Stop => return Ok(Exit::Clean),
            }
        }
    }
}
