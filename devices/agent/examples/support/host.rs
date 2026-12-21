//! The gateway resolves a single turn URI. The worker at that address
//! uses supervised Acton AI provider and tool actors on the primary.

use crate::{quorum::Store, scenario::URI};
use acton_ai::{
    messages::{Message, ToolDefinition},
    portable::{Binding, HostError, RoundHost, ToolCode, TurnKey},
    prelude::{ActonAI, ProviderConfig},
};
use acton_ai_device::{Answer, Step};
use acton_core::routing::{Error, Payload, Rpc};
use acton_reactive::{
    distributed::{AgentUri, DeliveryError, DeviceGateway, Export, Node, PeerId},
    prelude::*,
};
use anyhow::ensure;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};
use tokio::sync::Mutex;

// An inference can take much longer than an election or journal write.
const ROUND_TIMEOUT: Duration = Duration::from_secs(45);

pub async fn runtime(provider: ProviderConfig, count: Arc<AtomicUsize>) -> anyhow::Result<ActonAI> {
    Ok(ActonAI::builder()
        .app_name("acton-split-turn")
        .provider(provider)
        .with_tool(
            definition(
                "fahrenheit",
                "Convert the whole Celsius value to tenths of a degree Fahrenheit.",
            ),
            move |args| {
                let count = count.clone();
                async move {
                    let input = project(&args)
                        .filter(|n| (-40..=125).contains(n))
                        .ok_or_else(|| {
                            acton_ai::tools::ToolError::validation_failed(
                                "fahrenheit",
                                "expected a whole Celsius value in -40..=125",
                            )
                        })?;
                    count.fetch_add(1, Ordering::SeqCst);
                    Ok(json!({"tenths_f":input*18+320}))
                }
            },
        )
        .launch()
        .await?)
}

fn definition(name: &str, description: &str) -> ToolDefinition {
    ToolDefinition::new(
        name,
        description,
        json!({
            "type":"object","properties":{"value":{"type":"integer"}},
            "required":["value"],"additionalProperties":false
        }),
    )
}

fn project(args: &Value) -> Option<i32> {
    if args.as_object()?.len() != 1 {
        return None;
    }
    args["value"].as_i64()?.try_into().ok()
}

fn bindings() -> anyhow::Result<Vec<Binding>> {
    Ok(vec![
        Binding::local(
            ToolCode::new(1)?,
            definition(
                "sample",
                "Read whole degrees Celsius. Use value 0 for sensor zero.",
            ),
            project,
        ),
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

pub async fn worker(
    ai: &ActonAI,
    key: TurnKey,
    store: Store,
    node: &Node,
    hub: PeerId,
) -> anyhow::Result<ActorHandle> {
    let host = if store.is_new() {
        let history = vec![Message::user(
            "Call sample with value 0. Then call fahrenheit with the returned Celsius reading. \
             Report both temperatures. The tool returns tenths of a degree Fahrenheit. \
             Divide by ten for degrees.",
        )];
        RoundHost::new(ai, key, history, bindings()?)?
    } else {
        RoundHost::restore(ai, key, bindings()?, &store.load()?)?
    };
    // Prove the new writer can still reach a quorum before advertising it.
    store.clone().save(host.checkpoint()?).await?;
    let state = Arc::new(Mutex::new(host));
    let mut actor = ai.runtime().clone().new_actor::<()>();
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
    let export = Export::actor(&uri, handle.clone())
        .allow(hub)
        .request::<Execute>()?;
    if let Err(error) = node.export(export) {
        handle.stop().await?;
        return Err(error.into());
    }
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

pub fn register(gateway: &mut DeviceGateway<64>, hub: &Node) -> anyhow::Result<()> {
    // Install this grant exactly once. The URI follows its authenticated owner.
    let remote = hub.actor(&AgentUri::parse(URI)?);
    gateway.register::<Step, _, _>(URI, move |step| {
        let remote = remote.clone();
        async move {
            let mut buf = [0; acton_ai_device::Request::LEN];
            step.encode(&mut buf)?;
            remote
                .wait_available(crate::quorum::WAIT)
                .await
                .map_err(|_| Error::Uncertain)?;
            let answer = remote
                .ask_with_timeout(Execute(buf.to_vec()), ROUND_TIMEOUT)
                .await
                .map_err(|_| Error::Uncertain)?
                .map_err(|_| Error::Uncertain)?;
            Answer::decode(&answer)
        }
    })?;
    Ok(())
}

pub fn report(ai: &ActonAI, key: TurnKey, bytes: &[u8]) -> anyhow::Result<Report> {
    let host = RoundHost::restore(ai, key, bindings()?, bytes)?;
    let answer = host
        .answer()
        .ok_or_else(|| anyhow::anyhow!("missing committed answer"))?;
    let (celsius, tenths_f) = verify_history(host.history())?;
    Ok(Report {
        answer: answer.to_owned(),
        celsius,
        tenths_f,
    })
}

#[derive(Serialize, Deserialize)]
pub struct Report {
    pub answer: String,
    pub celsius: i32,
    pub tenths_f: i32,
}

// The evidence comes from the committed tool messages, independent of
// the model's prose or its choice of tool call IDs.
fn verify_history(history: &[Message]) -> anyhow::Result<(i32, i32)> {
    let [_, read, sample, convert, result, _] = history else {
        anyhow::bail!("expected two tool rounds and a final answer");
    };
    let celsius = sample.content.parse::<i32>()?;
    ensure!(
        (-40..=125).contains(&celsius),
        "sample outside the device contract"
    );
    for (proposal, receipt, name, argument) in [
        (read, sample, "sample", 0),
        (convert, result, "fahrenheit", celsius),
    ] {
        let Some([call]) = proposal.tool_calls.as_deref() else {
            anyhow::bail!("expected a single {name} proposal");
        };
        ensure!(
            call.name == name
                && project(&call.arguments) == Some(argument)
                && receipt.tool_call_id.as_deref() == Some(call.id.as_str()),
            "unexpected committed {name} result"
        );
    }
    let converted: Value = serde_json::from_str(&result.content)?;
    let tenths_f = celsius * 18 + 320;
    ensure!(
        converted == json!({"tenths_f": tenths_f}),
        "incorrect conversion"
    );
    Ok((celsius, tenths_f))
}
