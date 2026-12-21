use crate::Error;
use core::{fmt, num::NonZeroU16, str::FromStr};
use mti::prelude::{MagicTypeId, TypeIdSuffix, Uuid};

/// The 16-byte suffix of Acton AI's `turn_...` TypeID.
///
/// Create a fresh key per turn. A key names a history and its receipts.
/// It does not authenticate its owner.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct TurnKey(pub(crate) [u8; 16]);

impl TurnKey {
    /// Supply a 48-bit UTC millisecond timestamp and fresh random entropy.
    pub fn new(unix_millis: u64, entropy: [u8; 10]) -> Result<Self, Error> {
        let suffix =
            TypeIdSuffix::try_new_v7(unix_millis, &entropy).map_err(|_| Error::InvalidKey)?;
        Ok(Self(suffix.to_uuid().into_bytes()))
    }

    pub(crate) fn from_bytes(bytes: [u8; 16]) -> Result<Self, Error> {
        if bytes[6] >> 4 != 7 || bytes[8] >> 6 != 2 {
            return Err(Error::InvalidKey);
        }
        Ok(Self(bytes))
    }
}

impl FromStr for TurnKey {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let id = MagicTypeId::from_str(s).map_err(|_| Error::InvalidKey)?;
        if id.prefix().as_str() != "turn" {
            return Err(Error::InvalidKey);
        }
        Self::from_bytes(id.suffix().to_uuid().into_bytes())
    }
}

impl fmt::Display for TurnKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "turn_{}", TypeIdSuffix::from(Uuid::from_bytes(self.0)))
    }
}

/// One entry in an application-defined, stable tool registry.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ToolCode(NonZeroU16);

impl ToolCode {
    /// Reserve zero so missing codes cannot name a real tool.
    pub fn new(code: u16) -> Result<Self, Error> {
        NonZeroU16::new(code).map(Self).ok_or(Error::InvalidTool)
    }

    /// Return the configured numeric code.
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0.get()
    }
}

/// Reference to one host-held inference and its ordered tool proposals.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Round {
    pub(crate) key: TurnKey,
    pub(crate) number: u16,
}

impl Round {
    /// The key shared by the entire turn.
    #[must_use]
    pub const fn key(self) -> TurnKey {
        self.key
    }

    /// The one-based round number.
    #[must_use]
    pub const fn number(self) -> u16 {
        self.number
    }
}

/// One pending proposal, keyed by round and zero-based position.
///
/// The argument is the complete input to local hardware. A hosted tool can
/// also use the original arguments at that position. Validate its contract
/// and projection before granting permission.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Call {
    pub(crate) round: Round,
    pub(crate) position: u16,
    pub(crate) tool: ToolCode,
    pub(crate) argument: i32,
}

impl Call {
    /// Reference to the host-held message that proposed this call.
    #[must_use]
    pub const fn round(self) -> Round {
        self.round
    }

    /// Index into the ordered tool calls in this round.
    #[must_use]
    pub const fn position(self) -> u16 {
        self.position
    }

    /// Look up a trusted implementation and local policy by this code.
    #[must_use]
    pub const fn tool(self) -> ToolCode {
        self.tool
    }

    /// The application-defined scalar projection, subject to local validation.
    #[must_use]
    pub const fn argument(self) -> i32 {
        self.argument
    }
}

/// A compact result delivered to the host for insertion in model history.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Outcome {
    /// A successful scalar result.
    Value(i32),
    /// A known failure.
    Failed,
    /// The device refused the proposal before execution.
    Refused,
    /// An operation may have taken effect. Verify before repeating it.
    Uncertain,
}

/// Commands a device can send to its inference and tool host.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Request {
    /// Infer against the host-held history.
    Infer(Round),
    /// Execute the previously proposed tool through host policy.
    Delegate(Call),
    /// Append an outcome for a local or refused call.
    Report(Call, Outcome),
}

impl Request {
    /// The round addressed by this request.
    #[must_use]
    pub const fn round(self) -> Round {
        match self {
            Self::Infer(round) => round,
            Self::Delegate(call) | Self::Report(call, _) => call.round,
        }
    }

    fn next_position(self) -> u16 {
        match self {
            Self::Infer(_) => 0,
            Self::Delegate(call) | Self::Report(call, _) => call.position + 1,
        }
    }
}

/// A host observation. Only the device decides whether and where a tool runs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Reply {
    /// The next proposal in the current round.
    Tool {
        /// Agreed registry code.
        tool: ToolCode,
        /// Projected application input.
        argument: i32,
    },
    /// No remaining proposals in this round.
    NextRound,
    /// A final answer is stored on the host.
    Answer,
    /// A proposal cannot be validated against the configured contract.
    Invalid,
}

/// The complete echoed request binds even the outcome to this reply.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Response {
    pub(crate) request: Request,
    pub(crate) reply: Reply,
}

impl Response {
    /// Construct a reply valid for this request.
    pub fn new(request: Request, reply: Reply) -> Result<Self, Error> {
        match (request, reply) {
            (Request::Infer(_), Reply::NextRound)
            | (Request::Report(..) | Request::Delegate(_), Reply::Answer) => {
                Err(Error::InvalidFrame)
            }
            (_, Reply::Tool { .. }) if request.next_position() == u16::MAX => {
                Err(Error::InvalidFrame)
            }
            _ => Ok(Self { request, reply }),
        }
    }

    /// The complete input acknowledged by this host reply.
    #[must_use]
    pub const fn request(self) -> Request {
        self.request
    }

    /// The associated host observation.
    #[must_use]
    pub const fn reply(self) -> Reply {
        self.reply
    }

    /// Derive the next call reference from the echoed request.
    #[must_use]
    pub fn proposal(self) -> Option<Call> {
        let Reply::Tool { tool, argument } = self.reply else {
            return None;
        };
        Some(Call {
            round: self.request.round(),
            position: self.request.next_position(),
            tool,
            argument,
        })
    }
}
