use std::{path::Path, process::Stdio};

use acton_ai_device::TurnKey;
use acton_core::{
    link::{
        datagram::{Channel, Role, MAX_PACKET_LEN},
        Frame, MAX_FRAME_LEN,
    },
    routing::{Error, Exchange},
};
use anyhow::{ensure, Result};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    process::Command,
};

use crate::{Board, Edge};
use zeroize::Zeroizing;

pub struct Native<'a, 'b> {
    pub edge: &'a mut Edge<'b>,
    pub device: Channel,
}

impl Exchange for Native<'_, '_> {
    async fn exchange(
        &mut self,
        request: Frame<'_>,
        response: &mut [u8; MAX_FRAME_LEN],
    ) -> Result<usize, Error> {
        let mut data = [0; MAX_PACKET_LEN];
        let n = self.device.seal(request, &mut data)?.len();
        let mut reply = self.edge.packet(&mut data[..n]).await.map_err(|cause| {
            eprintln!("Gateway stopped ({cause})");
            Error::Unavailable
        })?;
        if reply.is_empty() {
            return Err(Error::Disconnected);
        }
        Ok(self.device.open(&mut reply)?.encode(response)?)
    }
}

async fn provision(
    mut rx: &mut BufReader<tokio::process::ChildStdout>,
    tx: &mut tokio::process::ChildStdin,
    session: u8,
    key: TurnKey,
    secret: &[u8; 32],
) -> Result<()> {
    let mut boot = Vec::new();
    loop {
        ensure!(boot.len() < 8192, "unexpected boot output");
        ensure!(
            (&mut rx).take(1024).read_until(b'\n', &mut boot).await? > 0,
            "board stopped during boot"
        );
        ensure!(
            !boot.ends_with(b"ACTON STOP\n"),
            "check the firmware and the erased acton_turn partition"
        );
        if boot.ends_with(b"ACTON AI FLASH READY\n") {
            break;
        }
    }
    // Provision only over a private point-to-point UART or emulator pipe.
    let id = key.to_string();
    ensure!(id.len() == 31);
    tx.write_u8(session).await?;
    tx.write_all(secret).await?;
    tx.write_all(id.as_bytes()).await?;
    tx.flush().await?;
    Ok(())
}

pub async fn board(
    board: &Board,
    edge: &mut Edge<'_>,
    key: TurnKey,
    secret: &[u8; 32],
) -> Result<()> {
    let mut cmd = match board {
        Board::Emulator(image) => {
            let mut cmd = Command::new("esp-emu");
            cmd.args([
                "--chip",
                "esp32c6",
                "--net",
                "user,net=192.168.4.0/24",
                "--console",
                "uart0",
                "--timeout",
                "180s",
                "--firmware",
            ])
            .arg(image);
            cmd
        }
        Board::Serial(port) => {
            let mut cmd = Command::new("python3");
            cmd.arg("-B")
                .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("serial_bridge.py"))
                .arg(port);
            cmd
        }
        Board::Native => anyhow::bail!("expected a board transport"),
    };
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()?;
    let mut rx = BufReader::new(child.stdout.take().unwrap());
    let mut tx = child.stdin.take().unwrap();
    provision(&mut rx, &mut tx, 1, key, secret).await?;
    let mut rebooted = false;
    let mut bytes = [0; MAX_PACKET_LEN];
    loop {
        match rx.read_u8().await? {
            b'P' => {
                let n = usize::from(rx.read_u8().await?);
                ensure!(n <= MAX_PACKET_LEN);
                rx.read_exact(&mut bytes[..n]).await?;
                let packet = edge.packet(&mut bytes[..n]).await?;
                tx.write_u8(u8::try_from(packet.len())?).await?;
                tx.write_all(&packet).await?;
                tx.flush().await?;
            }
            b'R' => {
                let mut marker = [0; 8];
                rx.read_exact(&mut marker).await?;
                ensure!(
                    &marker == b"EBOOT 1\n" && edge.lost.is_some() && !rebooted,
                    "unexpected reboot"
                );
                // The device lost its packet counters. Start a fresh channel
                // while keeping the logical turn and the original grant.
                let mut fresh = Zeroizing::new([0u8; 32]);
                getrandom::fill(&mut fresh[..])?;
                edge.channel = Channel::new(Role::Gateway, &fresh);
                provision(&mut rx, &mut tx, 2, key, &fresh).await?;
                rebooted = true;
                println!("Board rebooted and provisioned a new channel for the same turn");
            }
            b'A' => {
                let mut end = Vec::new();
                rx.take(64).read_until(b'\n', &mut end).await?;
                ensure!(
                    rebooted && end == b"CTON ANSWER 0\n",
                    "board did not recover a single reading"
                );
                break;
            }
            _ => anyhow::bail!("unexpected UART traffic"),
        }
    }
    drop(tx);
    child.kill().await?;
    Ok(())
}
