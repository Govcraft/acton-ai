//! Private launcher channel for provisioning, fault injection and evidence.
//! The running turn, model calls, elections and replication use Acton TLS.
use acton_reactive::distributed::{
    CertificateDer, Identity, NodeConfig, PeerId, PrivateKeyDer, RootCertStore, ServerName,
};
use anyhow::{ensure, Result};
use rcgen::{BasicConstraints, CertificateParams, IsCa, Issuer, KeyPair};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::{
    io,
    net::{Ipv4Addr, SocketAddr},
};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use zeroize::{Zeroize, Zeroizing};

const LIMIT: usize = 16 * 1024;
pub const CRASH: i32 = 42;

pub async fn send(w: &mut (impl AsyncWrite + Unpin), value: &impl Serialize) -> Result<()> {
    let data = Zeroizing::new(serde_json::to_vec(value)?);
    ensure!(data.len() <= LIMIT, "oversized control message");
    w.write_u32(u32::try_from(data.len())?).await?;
    w.write_all(&data).await?;
    w.flush().await?;
    Ok(())
}

pub async fn read<T: DeserializeOwned>(r: &mut (impl AsyncRead + Unpin)) -> Result<T> {
    let len = usize::try_from(r.read_u32().await?)?;
    ensure!(len <= LIMIT, "oversized control message");
    let mut data = Zeroizing::new(vec![0; len]);
    r.read_exact(&mut data).await?;
    Ok(serde_json::from_slice(&data)?)
}

// The CA signing key never leaves the parent. Give each voter only its
// own private key and the public fingerprints for this one run.
#[derive(Serialize, Deserialize)]
pub struct Credentials {
    root: Vec<u8>,
    leaf: Vec<u8>,
    key: Vec<u8>,
}

impl Drop for Credentials {
    fn drop(&mut self) {
        self.key.zeroize();
    }
}

impl Credentials {
    pub fn id(&self) -> PeerId {
        PeerId::from_certificate(&CertificateDer::from(self.leaf.as_slice()))
    }

    pub fn identity(mut self) -> Result<Identity> {
        let mut trust = RootCertStore::empty();
        trust.add(std::mem::take(&mut self.root).into())?;
        Ok(Identity::new(
            vec![std::mem::take(&mut self.leaf).into()],
            PrivateKeyDer::try_from(std::mem::take(&mut self.key)).map_err(io::Error::other)?,
            trust,
        )?)
    }
}

pub fn identities() -> Result<[Credentials; 4]> {
    let mut root = CertificateParams::default();
    root.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    let signer = KeyPair::generate()?;
    let ca = root.self_signed(&signer)?;
    let issuer = Issuer::new(root, signer);
    let issue = || -> Result<Credentials> {
        let key = KeyPair::generate()?;
        let leaf =
            CertificateParams::new(vec!["localhost".to_owned()])?.signed_by(&key, &issuer)?;
        Ok(Credentials {
            root: ca.der().to_vec(),
            leaf: leaf.der().to_vec(),
            key: key.serialize_der(),
        })
    };
    Ok([issue()?, issue()?, issue()?, issue()?])
}

#[derive(Serialize, Deserialize)]
pub struct Setup {
    pub identity: Credentials,
    pub voters: [PeerId; 3],
    pub hub: PeerId,
    pub seeds: Vec<SocketAddr>,
    pub turn: String,
    pub model: String,
}

pub fn listen_address(ip: Ipv4Addr) -> Result<SocketAddr> {
    let [a, b, _, _] = ip.octets();
    ensure!(
        ip.is_loopback() || ip.is_private() || (a == 100 && (64..=127).contains(&b)),
        "use a loopback, private or tailnet IPv4 address"
    );
    Ok(SocketAddr::from((ip, 0)))
}

impl Setup {
    pub fn config(self, bind: SocketAddr) -> Result<NodeConfig> {
        let slot = self.seeds.len();
        ensure!(
            self.voters.get(slot) == Some(&self.identity.id()),
            "wrong voting identity"
        );
        let mut config = NodeConfig::new(bind, self.identity.identity()?).allow(self.hub);
        for (&peer, addr) in self.voters.iter().zip(self.seeds) {
            config = config.seed(peer, addr, ServerName::try_from("localhost")?);
        }
        for &peer in &self.voters[slot + 1..] {
            config = config.allow(peer);
        }
        Ok(config)
    }
}

#[derive(Serialize, Deserialize)]
pub struct Begin;

#[derive(Serialize, Deserialize)]
pub enum Command {
    Inspect { through: u64 },
    Report,
    Crash,
    Stop,
}

#[derive(Serialize, Deserialize)]
pub struct Proof {
    pub primary: Option<PeerId>,
    pub view: u64,
    pub committed: u64,
    pub root: [u8; 32],
    pub conversions: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn listener_requires_an_explicit_private_address() {
        for ip in ["0.0.0.0", "192.0.2.1", "100.63.255.255", "100.128.0.0"] {
            assert!(listen_address(ip.parse().unwrap()).is_err());
        }
        for ip in ["127.0.0.1", "10.0.0.2", "100.64.0.1", "100.127.255.254"] {
            assert!(listen_address(ip.parse().unwrap()).is_ok());
        }
    }

    #[tokio::test]
    async fn launcher_rejects_unbounded_frames_before_allocating() {
        let mut input = &u32::MAX.to_be_bytes()[..];
        let err = read::<Command>(&mut input).await.err().unwrap();
        assert!(err.to_string().contains("oversized"));
    }
}
