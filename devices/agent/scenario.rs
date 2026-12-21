//! One scenario shared by the native check and ESP firmware.

use acton_ai_device::{Agent, Call, Decision, Error, Limits, Outcome, Step, Stop, Tools, TurnKey};
use acton_core::{
    routing::{ActorRef, Error as LinkError, Exchange},
    storage::{Flash, Scope},
};

pub const URI: &str = "agent://lab.example/ai/round_01h455vb4pex5vsknk084sn02q";
const PARTITION: Scope = Scope::new(*b"demo-thermometer");

struct Sensor(u8);

impl Tools for Sensor {
    fn decide(&mut self, call: Call) -> Decision {
        match (call.tool().get(), call.argument()) {
            (1, 0) => Decision::Local { idempotent: true },
            (2, -40..=125) => Decision::Delegate,
            _ => Decision::Refuse,
        }
    }

    async fn execute(&mut self, _: Call) -> Outcome {
        self.0 += 1;
        // A deterministic fixture in place of a physical thermometer.
        Outcome::Value(23)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boot {
    Start,
    Resume,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Progress {
    Lost(u8),
    Stopped(Stop, u8),
}

pub async fn run<F: Flash, T: Exchange>(
    host: &mut ActorRef<'_, '_, Step, T, 64>,
    key: TurnKey,
    flash: F,
    boot: Boot,
) -> Result<Progress, Error<F::Error>> {
    let limits = Limits::new(3, 2)?;
    let mut sensor = Sensor(0);
    let mut agent = match boot {
        Boot::Start => Agent::create(flash, PARTITION, key, limits)?,
        Boot::Resume => Agent::resume(flash, PARTITION, key, limits)?,
    };
    match agent.run(host, &mut sensor).await {
        Err(Error::Actor(LinkError::Disconnected)) => Ok(Progress::Lost(sensor.0)),
        result => Ok(Progress::Stopped(result?, sensor.0)),
    }
}
