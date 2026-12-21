//! Drive an Acton AI host from a device turn using the actual wire codecs.
//!
//! Start a local tool-capable model such as Ollama's `qwen2.5:7b`, then run
//! `cargo run --example device_turn`. Supply an alternate OpenAI-compatible
//! base URL and model as positional arguments. The test suite runs the same
//! protocol against a scripted loopback provider without a live model.
//!
//! Both peers run in this process. RAM stands in for two independent journals.
//! Replace those writes with atomic persistent storage for deployment.

use acton_ai::messages::{Message, ToolDefinition};
use acton_ai::portable::{
    Binding, Call, Checkpoint, Command, Decision, Limits, Outcome, Request, Response, RoundHost,
    Stop, ToolCode, Turn, TurnKey,
};
use acton_ai::prelude::{ActonAI, ProviderConfig, TurnId};
use serde_json::{json, Value};

/// The device's complete policy for two agreed operations.
fn decide(call: Call) -> Decision {
    match (call.tool().get(), call.argument()) {
        (1, 0) => Decision::Local { idempotent: true },
        (2, -40..=125) => Decision::Delegate,
        _ => Decision::Refuse,
    }
}

fn definition(name: &str, description: &str) -> ToolDefinition {
    ToolDefinition::new(
        name,
        description,
        json!({
            "type": "object",
            "properties": {"value": {"type": "integer"}},
            "required": ["value"],
            "additionalProperties": false
        }),
    )
    .idempotent()
}

fn project(args: &Value) -> Option<i32> {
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

async fn run(ai: &ActonAI) -> anyhow::Result<()> {
    // An application can also create the key on-device from time and entropy.
    let key: TurnKey = TurnId::new().to_string().parse()?;
    let limits = Limits::new(4, 3)?;
    let mut device = Turn::new(key, limits);
    let history = vec![Message::user(
        "Call sample with value 0. Then call fahrenheit with the returned temperature. Report both readings."
    )];
    let mut host = RoundHost::new(ai, key, history, bindings()?)?;
    let mut device_image = [0; Checkpoint::LEN];
    let mut host_image = Vec::new();
    let mut restarted = false;
    loop {
        match device.command() {
            Command::Save(image) => {
                device_image.copy_from_slice(image.as_bytes());
                if let Some(permit) = device.saved(&image)? {
                    // A real board reads the selected sensor here.
                    println!("Sampling channel {}", permit.call().argument());
                    device.complete(permit, Outcome::Value(23))?;
                }
            }
            Command::Request(request) => {
                // A deployed transport authenticates both frames and routes
                // the request to the single writer for this turn.
                let mut outgoing = [0; Request::LEN];
                request.encode(&mut outgoing)?;
                let response = host
                    .handle_durable(Request::decode(&outgoing)?, |image| {
                        host_image = image;
                        std::future::ready(Ok(()))
                    })
                    .await?;
                if !restarted && matches!(request, Request::Delegate(_)) {
                    // Lose the reply and restart both peers. The next request
                    // replays the committed receipt without another execution.
                    restarted = true;
                    device = Turn::restore(key, limits, &device_image)?;
                    host = RoundHost::restore(ai, key, bindings()?, &host_image)?;
                    println!("Both peers resumed after losing the delegated reply");
                    continue;
                }
                let mut incoming = [0; Response::LEN];
                response.encode(&mut incoming)?;
                device.accept(Response::decode(&incoming)?)?;
            }
            Command::Review(call) => device.decide(call, decide(call))?,
            Command::Waiting => anyhow::bail!("sensor call outstanding"),
            Command::Finished(Stop::Answered) => {
                println!(
                    "{}",
                    host.answer()
                        .ok_or_else(|| anyhow::anyhow!("missing answer"))?
                );
                return Ok(());
            }
            Command::Finished(reason) => anyhow::bail!("device stopped with {reason:?}"),
        }
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let url = args
        .next()
        .unwrap_or_else(|| "http://127.0.0.1:11434/v1".into());
    let model = args.next().unwrap_or_else(|| "qwen2.5:7b".into());
    let ai = ActonAI::builder()
        .app_name("device-turn")
        .provider(ProviderConfig::openai_compatible(url, model))
        .with_tool(
            definition(
                "fahrenheit",
                "Convert the whole Celsius value to Fahrenheit.",
            ),
            |args| async move {
                let degrees = project(&args).ok_or_else(|| {
                    acton_ai::tools::ToolError::validation_failed("fahrenheit", "invalid degrees")
                })?;
                println!("Converting {degrees} Celsius on the host");
                Ok(json!({"fahrenheit": f64::from(degrees) * 1.8 + 32.0}))
            },
        )
        .launch()
        .await?;
    let result = run(&ai).await;
    ai.shutdown().await?;
    result
}
