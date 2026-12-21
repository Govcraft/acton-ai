//! A deterministic on-device turn with one intentionally lost tool reply.
//! Use a native controller by default or run the same source on an ESP32.

#[path = "support/host.rs"]
mod host;
#[path = "../../../tests/mock_llm/mod.rs"]
pub mod mock_llm;
#[path = "support/quorum.rs"]
mod quorum;
#[path = "../scenario.rs"]
mod scenario;
#[path = "support/transport.rs"]
mod transport;

use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use acton_ai::prelude::{ActonAI, ProviderConfig, TurnId};
use acton_ai_device::{Request, Response, Step, Stop, TurnKey};
use acton_core::{
    link::{
        datagram::{Channel, Role, MAX_PACKET_LEN},
        Frame, MAX_FRAME_LEN,
    },
    routing::{wire::Part, ActorRef, Client, Payload},
    storage::RamFlash,
};
use anyhow::{ensure, Result};
use mock_llm::{MockServer, Round};
use scenario::{Boot, Progress};
use serde_json::json;
use zeroize::Zeroizing;

struct Edge<'a> {
    service: host::Service<'a>,
    channel: Channel,
    lost: Option<Response>,
    replayed: bool,
}

impl Edge<'_> {
    async fn packet(&mut self, bytes: &mut [u8]) -> Result<Vec<u8>> {
        let request = self.channel.open(bytes)?;
        let mut buffer = [0; MAX_FRAME_LEN];
        let n = self.service.gateway.exchange(request, &mut buffer).await?;
        let reply = Frame::decode(&buffer[..n])?;
        ensure!(reply.is_response_to(request), "uncorrelated reply");
        match Part::decode(reply.payload())? {
            Part::Failed(error) => return Err(error.into()),
            Part::Output(fragment) if fragment.total() as usize == Response::LEN => {
                let answer = Response::decode(fragment.bytes())?;
                let Part::Invoke(command) = Part::decode(request.payload())? else {
                    anyhow::bail!("unexpected answer")
                };
                ensure!(
                    Step::decode(command.bytes())?.0 == answer.request(),
                    "wrong turn or command"
                );
                if matches!(answer.request(), Request::Delegate(_)) {
                    if let Some(prior) = self.lost {
                        ensure!(
                            prior == answer && request.route().session() == 2,
                            "missing committed reply"
                        );
                        self.replayed = true;
                    } else {
                        ensure!(request.route().session() == 1);
                        self.lost = Some(answer);
                        println!("Dropped the committed reply and stopped the first host");
                        self.service.restart().await?;
                        return Ok(Vec::new());
                    }
                }
            }
            _ => {}
        }
        let mut packet = [0; MAX_PACKET_LEN];
        Ok(self.channel.seal(reply, &mut packet)?.to_vec())
    }
}

#[derive(Debug)]
enum Board {
    Native,
    Emulator(PathBuf),
    Serial(PathBuf),
}

async fn run(board: Board) -> Result<()> {
    let provider = MockServer::start(vec![
        Round::tool_call("read", "sample", json!({"value":0})),
        Round::tool_call("convert", "fahrenheit", json!({"value":23})),
        Round::text("23 C is 73.4 F"),
    ])
    .await;
    let calls = Arc::new(AtomicUsize::new(0));
    let count = calls.clone();
    let ai = ActonAI::builder()
        .app_name("acton-split-turn")
        .provider(ProviderConfig::openai_compatible(
            provider.base_url(),
            "scripted",
        ))
        .with_tool(host::definition("fahrenheit"), move |args| {
            let count = count.clone();
            async move {
                let input = host::project(&args).ok_or_else(|| {
                    acton_ai::tools::ToolError::validation_failed(
                        "fahrenheit",
                        "expected one integer",
                    )
                })?;
                count.fetch_add(1, Ordering::SeqCst);
                Ok(json!({"tenths_f":input*18+320}))
            }
        })
        .launch()
        .await?;
    let result = exercise(board, &ai, &provider, &calls).await;
    ai.shutdown().await?;
    result
}

async fn exercise(
    board: Board,
    ai: &ActonAI,
    provider: &MockServer,
    calls: &AtomicUsize,
) -> Result<()> {
    let key: TurnKey = TurnId::new().to_string().parse()?;
    let mut secret = Zeroizing::new([0u8; 32]);
    getrandom::fill(&mut secret[..])?;
    let mut edge = Edge {
        service: host::Service::start(ai, key).await?,
        channel: Channel::new(Role::Gateway, &secret),
        lost: None,
        replayed: false,
    };
    match board {
        Board::Native => {
            let link = transport::Native {
                device: Channel::new(Role::Device, &secret),
                edge: &mut edge,
            };
            let client = Client::<_, 64>::new(link, 1)?;
            let mut host = ActorRef::<Step, _, 64>::remote(&client, scenario::URI)?;
            let mut banks = RamFlash::<128>::new();
            let first = scenario::run(&mut host, key, &mut banks, Boot::Start).await?;
            ensure!(first == Progress::Lost(1), "expected one sensor sample");
            client.reconnect(2)?;
            let resumed = scenario::run(&mut host, key, banks, Boot::Resume).await?;
            ensure!(
                resumed == Progress::Stopped(Stop::Answered, 0),
                "unexpected controller result"
            );
        }
        board => transport::board(&board, &mut edge, key, &secret).await?,
    }
    ensure!(edge.replayed, "the resumed controller did not retry");
    let answer = edge.service.finish().await?;
    ensure!(answer == "23 C is 73.4 F");
    ensure!(calls.load(Ordering::SeqCst) == 1, "delegated tool repeated");
    ensure!(provider.request_count() == 3, "unexpected inference count");
    let requests = provider.requests();
    let messages = &requests[2]["messages"];
    ensure!(
        messages[2]["content"] == "23" && messages[2]["tool_call_id"] == "read",
        "missing device observation"
    );
    ensure!(
        messages[4]["content"] == r#"{"tenths_f":734}"# && messages[4]["tool_call_id"] == "convert",
        "missing host result"
    );
    println!("PASS {answer}. One device sample, one host conversion, three model rounds and one recovered reply.");
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let board = match &args[..] {
        [] => Board::Native,
        [flag, path] if flag == "--emulate" => Board::Emulator(path.into()),
        [flag, path] if flag == "--serial" => Board::Serial(path.into()),
        _ => anyhow::bail!("use no arguments, --emulate IMAGE or --serial PORT"),
    };
    tokio::time::timeout(Duration::from_secs(60), run(board)).await?
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_same_tool_receipt_survives_loss_and_a_dual_restart() -> Result<()> {
    tokio::time::timeout(Duration::from_secs(15), run(Board::Native)).await?
}
