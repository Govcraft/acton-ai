//! One scenario shared by the native check and ESP firmware.

use acton_ai_device::{Agent, Call, Decision, Error, Limits, Outcome, Step, Stop, Tools, TurnKey};
use acton_core::{
    routing::{ActorRef, Client, Error as LinkError, Exchange},
    storage::{RamFlash, RamFlashError, Scope},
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

pub async fn run(
    link: impl Exchange,
    key: TurnKey,
) -> Result<(Stop, u8, bool), Error<RamFlashError>> {
    let limits = Limits::new(3, 2)?;
    let mut sensor = Sensor(0);
    let client = Client::<_, 64>::new(link, 1)?;
    let mut host = ActorRef::<Step, _, 64>::remote(&client, URI)?;
    let mut agent = Agent::create(RamFlash::<128>::new(), PARTITION, key, limits)?;
    let mut recovered = false;
    let stop = loop {
        match agent.run(&mut host, &mut sensor).await {
            Err(Error::Actor(LinkError::Disconnected)) if !recovered => {
                // Rebuild only the agent. The authenticated channel retains
                // its packet counters. A full reboot would need a new key.
                agent = Agent::resume(agent.into_flash(), PARTITION, key, limits)?;
                client.reconnect(2)?;
                recovered = true;
            }
            result => break result?,
        }
    };
    Ok((stop, sensor.0, recovered))
}
