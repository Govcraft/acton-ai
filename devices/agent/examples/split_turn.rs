//! An on-device turn with one intentionally lost tool reply.
//! Choose the deterministic fixture or a local OpenAI-compatible model.
//! Use a native controller by default or run the same source on an ESP32.

#[path = "support/cluster.rs"]
mod cluster;
#[path = "support/control.rs"]
mod control;
#[path = "support/host.rs"]
mod host;
#[path = "support/inference.rs"]
mod inference;
#[path = "../../../tests/mock_llm/mod.rs"]
pub mod mock_llm;
#[path = "support/quorum.rs"]
mod quorum;
#[path = "../scenario.rs"]
mod scenario;
#[path = "support/transport.rs"]
mod transport;
#[path = "support/voter.rs"]
mod voter;

use std::{num::NonZeroU16, path::PathBuf, time::Duration};

use acton_ai::prelude::TurnId;
use acton_ai_device::{Request, Response, Step, Stop, TurnKey};
use acton_core::{
    link::{
        datagram::{Channel, Role, MAX_PACKET_LEN},
        Frame, MAX_FRAME_LEN,
    },
    routing::{wire::Part, ActorRef, Client, Payload},
    storage::RamFlash,
};
use acton_reactive::prelude::{ActonApp, ActorRuntime};
use anyhow::{ensure, Result};
use cluster::{Launch, Service};
use inference::Model;
use mock_llm::{MockServer, Round};
use scenario::{Boot, Progress};
use serde_json::json;
use zeroize::Zeroizing;

struct Edge {
    service: Service,
    channel: Channel,
    lost: Option<Response>,
    replayed: bool,
}

impl Edge {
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
                        self.service.crash_primary().await?;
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

#[derive(Clone)]
struct LocalModel {
    port: NonZeroU16,
    name: String,
}

async fn run(board: Board, model: Option<LocalModel>, launch: Launch) -> Result<()> {
    let (provider, fixture) = if let Some(model) = model {
        (model, None)
    } else {
        let server = MockServer::start(vec![
            Round::tool_call("read", "sample", json!({"value":0})),
            Round::tool_call("convert", "fahrenheit", json!({"value":23})),
            Round::text("23 C is 73.4 F"),
        ])
        .await;
        let port = reqwest::Url::parse(server.base_url())?
            .port()
            .and_then(NonZeroU16::new)
            .ok_or_else(|| anyhow::anyhow!("test server must supply a port"))?;
        (
            LocalModel {
                port,
                name: "scripted".into(),
            },
            Some(server),
        )
    };
    let mut app = ActonApp::launch();
    let result = exercise(board, &app, fixture.as_ref(), Model::new(provider)?, launch).await;
    app.shutdown_all().await?;
    result
}

async fn exercise(
    board: Board,
    app: &ActorRuntime,
    fixture: Option<&MockServer>,
    model: Model,
    launch: Launch,
) -> Result<()> {
    let key: TurnKey = TurnId::new().to_string().parse()?;
    let mut secret = Zeroizing::new([0u8; 32]);
    getrandom::fill(&mut secret[..])?;
    let mut edge = Edge {
        service: Service::start(app, key, model, launch).await?,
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
    let host::Report {
        answer,
        celsius,
        tenths_f,
    } = edge.service.finish().await?;
    if let Some(provider) = fixture {
        ensure!(answer == "23 C is 73.4 F");
        check_requests(provider)?;
    } else {
        println!("Local model answered {answer:?}");
    }
    let fahrenheit = f64::from(tenths_f) / 10.0;
    println!(
        "PASS {celsius} C is {fahrenheit:.1} F. One device sample, one host conversion, \
         three model rounds and one recovered reply."
    );
    Ok(())
}

fn check_requests(provider: &MockServer) -> Result<()> {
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
    Ok(())
}

#[tokio::main(worker_threads = 2)]
async fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if let [flag, ip, dir] = &args[..] {
        if flag == "--voter" {
            let bind = control::listen_address(ip.parse()?)?;
            let pipe = tokio::io::join(tokio::io::stdin(), tokio::io::stdout());
            // Exit without any unwinding, protocol handoff or final disk write.
            let serve = voter::serve(pipe, bind, std::path::Path::new(dir), || {
                std::process::exit(control::CRASH)
            });
            tokio::time::timeout(Duration::from_secs(210), serve).await??;
            return Ok(());
        }
    }
    let (launch, args) = match &args[..] {
        [flag, path, args @ ..] if flag == "--launcher" => (Launch::External(path.into()), args),
        args => (Launch::Local, args),
    };
    let (model, args) = match args {
        [flag, port, name, args @ ..] if flag == "--local" => {
            ensure!(!name.trim().is_empty(), "supply a local model name");
            (
                Some(LocalModel {
                    port: port.parse()?,
                    name: name.clone(),
                }),
                args,
            )
        }
        args => (None, args),
    };
    let board = match args {
        [] => Board::Native,
        [flag, path] if flag == "--emulate" => Board::Emulator(path.into()),
        [flag, path] if flag == "--serial" => Board::Serial(path.into()),
        _ => anyhow::bail!(
            "usage: split_turn [--launcher PROGRAM] [--local PORT MODEL] [--emulate IMAGE | --serial PORT]"
        ),
    };
    tokio::time::timeout(Duration::from_secs(180), run(board, model, launch)).await?
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_same_tool_receipt_survives_loss_and_a_dual_restart() -> Result<()> {
    tokio::time::timeout(
        Duration::from_secs(15),
        run(Board::Native, None, Launch::Task),
    )
    .await?
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_local_provider_chooses_its_own_call_ids_and_answer() -> Result<()> {
    let server = MockServer::start(vec![
        Round::tool_call("probe-7", "sample", json!({"value":0})),
        Round::tool_call("calculation-9", "fahrenheit", json!({"value":23})),
        Round::text("The thermostat shows 73.4 degrees Fahrenheit."),
    ])
    .await;
    let port = reqwest::Url::parse(server.base_url())?
        .port()
        .and_then(NonZeroU16::new)
        .ok_or_else(|| anyhow::anyhow!("test server must supply a port"))?;
    let model = LocalModel {
        port,
        name: "test-model".into(),
    };
    tokio::time::timeout(
        Duration::from_secs(15),
        run(Board::Native, Some(model), Launch::Task),
    )
    .await??;
    ensure!(server.request_count() == 3);
    Ok(())
}
