use acton_ai_core::{Request, Response};
use acton_core::routing::{Error, Payload, Rpc};

/// A portable operation on the host for a particular turn and round.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct Step(pub Request);

/// A compact host response bound to the original request.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct Answer(pub Response);

impl acton_core::Request for Step {
    type Response = Answer;
}
impl Rpc for Step {
    const NAME: &'static str = "acton.ai.step.v1";
}

fn codec(error: acton_ai_core::Error) -> Error {
    if error == acton_ai_core::Error::BufferTooSmall {
        Error::TooLarge
    } else {
        Error::Invalid
    }
}

impl Payload for Step {
    fn encode(&self, out: &mut [u8]) -> Result<usize, Error> {
        self.0.encode(out).map_err(codec)
    }

    fn decode(bytes: &[u8]) -> Result<Self, Error> {
        Request::decode(bytes).map(Self).map_err(codec)
    }
}
impl Payload for Answer {
    fn encode(&self, out: &mut [u8]) -> Result<usize, Error> {
        self.0.encode(out).map_err(codec)
    }

    fn decode(bytes: &[u8]) -> Result<Self, Error> {
        Response::decode(bytes).map(Self).map_err(codec)
    }
}
