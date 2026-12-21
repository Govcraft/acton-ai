use super::{Limits, Phase, Stop, Turn};
use crate::{codec::read, Error, Request, TurnKey};

const CRC: crc::Crc<u32, crc::NoTable> = crc::Crc::<u32, crc::NoTable>::new(&crc::CRC_32_ISCSI);

/// Canonical v1 device state. CRC-32C detects accidental damage. The storage
/// layer is responsible for atomic commits, authenticity and freshness.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Checkpoint([u8; Self::LEN]);

impl Checkpoint {
    /// Fixed image size including limits, tool count and checksum.
    pub const LEN: usize = 7 + Request::LEN + 4;

    /// Bytes to atomically replace in the device journal.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; Self::LEN] {
        &self.0
    }

    pub(super) fn of(turn: &Turn) -> Self {
        // Reuse a request's canonical encoding to store the round, call and
        // optional result. Only Phase::Send can emit a network command.
        let (tag, body) = match turn.phase {
            Phase::Send(request) => (0, request),
            Phase::Review { call, interrupted } => {
                (1 + u8::from(interrupted), Request::Delegate(call))
            }
            Phase::Started { call, idempotent } => {
                (3 + u8::from(idempotent), Request::Delegate(call))
            }
            Phase::Finished(round, stop) => {
                let tag = match stop {
                    Stop::Answered => 5,
                    Stop::Cancelled => 6,
                    Stop::RoundLimit => 7,
                    Stop::CallLimit => 8,
                    Stop::InvalidProposal => 9,
                };
                (tag, Request::Infer(round))
            }
        };
        let mut bytes = [0; Self::LEN];
        bytes[0] = tag;
        bytes[1..3].copy_from_slice(&turn.limits.rounds.to_be_bytes());
        bytes[3..5].copy_from_slice(&turn.limits.calls.to_be_bytes());
        bytes[5..7].copy_from_slice(&turn.calls.to_be_bytes());
        bytes[7..40].copy_from_slice(&body.bytes());
        let checksum = CRC.checksum(&bytes[..40]);
        bytes[40..].copy_from_slice(&checksum.to_be_bytes());
        Self(bytes)
    }

    pub(super) fn read(key: TurnKey, limits: Limits, bytes: &[u8]) -> Result<(Phase, u16), Error> {
        if bytes.len() != Self::LEN
            || CRC.checksum(&bytes[..40]) != u32::from_be_bytes(read(&bytes[40..])?)
            || u16::from_be_bytes(read(&bytes[1..3])?) != limits.rounds
            || u16::from_be_bytes(read(&bytes[3..5])?) != limits.calls
        {
            return Err(Error::InvalidCheckpoint);
        }
        let calls = u16::from_be_bytes(read(&bytes[5..7])?);
        let body = Request::decode(&bytes[7..40])?;
        let round = body.round();
        let prior = round.number - 1;
        if round.key != key || round.number > limits.rounds || calls > limits.calls || calls < prior
        {
            return Err(Error::InvalidCheckpoint);
        }
        if let Request::Delegate(call) | Request::Report(call, _) = body {
            // Every earlier round had at least one call, and this call
            // already occupies a slot, even if it has not run yet.
            if call.position() >= calls - prior {
                return Err(Error::InvalidCheckpoint);
            }
        }
        let phase = match (bytes[0], body) {
            (0, request) => Phase::Send(request),
            (tag @ (1 | 2), Request::Delegate(call)) => Phase::Review {
                call,
                interrupted: tag == 2,
            },
            (tag @ (3 | 4), Request::Delegate(call)) => Phase::Started {
                call,
                idempotent: tag == 4,
            },
            (5, Request::Infer(round)) => Phase::Finished(round, Stop::Answered),
            (6, Request::Infer(round)) => Phase::Finished(round, Stop::Cancelled),
            (7, Request::Infer(round)) if round.number == limits.rounds && calls > prior => {
                Phase::Finished(round, Stop::RoundLimit)
            }
            (8, Request::Infer(round)) if calls == limits.calls => {
                Phase::Finished(round, Stop::CallLimit)
            }
            (9, Request::Infer(round)) => Phase::Finished(round, Stop::InvalidProposal),
            _ => return Err(Error::InvalidCheckpoint),
        };
        Ok((phase, calls))
    }
}
