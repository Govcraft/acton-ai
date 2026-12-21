#![no_std]
#![deny(missing_docs)]

//! A device drives each round and tool decision through [`Turn`]. A host
//! retains inference history and raw tool arguments. All external inputs,
//! including identity, policy decisions and storage acknowledgements, enter
//! explicitly. This crate has no allocator, executor, clock or I/O.
//!
//! [`Request`] and [`Response`] are application payloads. Authenticate both
//! endpoints and bind the turn to a single trusted history before dispatch.
//! Use durable, ordered storage for [`Checkpoint`] and reject rollbacks.

mod codec;
mod protocol;
mod recovery;
mod turn;

pub use protocol::{Call, Outcome, Reply, Request, Response, Round, ToolCode, TurnKey};
pub use recovery::{next_round, recover, Progress, Recovery};
pub use turn::{Checkpoint, Command, Decision, Execution, Limits, Stop, Turn};

/// An invalid portable turn input. Each rejected event leaves the turn intact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// A turn needs a v7 TypeID with the `turn` prefix.
    InvalidKey,
    /// A turn needs at least one model round.
    InvalidLimits,
    /// Zero is reserved for the absence of a tool.
    InvalidTool,
    /// The caller's output buffer is too small.
    BufferTooSmall,
    /// Invalid length, version, discriminator, padding, or fields.
    InvalidFrame,
    /// Invalid checkpoint or different expected identity or limits.
    InvalidCheckpoint,
    /// A checkpoint acknowledgement does not match the outstanding save.
    UnexpectedSave,
    /// An operation is late, conflicts with another step, or is out of order.
    UnexpectedEvent,
    /// A recovered local attempt cannot change placement or retry unsafely.
    UnsafeRetry,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::InvalidKey => "invalid turn TypeID",
            Self::InvalidLimits => "a turn needs at least one model round",
            Self::InvalidTool => "tool code zero is reserved",
            Self::BufferTooSmall => "output buffer too small",
            Self::InvalidFrame => "invalid portable turn frame",
            Self::InvalidCheckpoint => "invalid or mismatched turn checkpoint",
            Self::UnexpectedSave => "no matching checkpoint awaits acknowledgement",
            Self::UnexpectedEvent => "event does not match the current step",
            Self::UnsafeRetry => "a recovered call requires the same idempotent local tool",
        })
    }
}

impl core::error::Error for Error {}
