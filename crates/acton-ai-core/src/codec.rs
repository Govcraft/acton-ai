//! V1 uses fixed widths, big endian integers, and zero padding. Distinct
//! reply tags keep a truncated response from decoding as a request.

use crate::{Call, Error, Outcome, Reply, Request, Response, Round, ToolCode, TurnKey};

const VERSION: u8 = 1;

impl Request {
    /// Exact wire length of every v1 request.
    pub const LEN: usize = 33;

    /// Write a canonical request to the prefix of `output`.
    pub fn encode(&self, output: &mut [u8]) -> Result<usize, Error> {
        let dest = output.get_mut(..Self::LEN).ok_or(Error::BufferTooSmall)?;
        dest.copy_from_slice(&self.bytes());
        Ok(Self::LEN)
    }

    pub(crate) fn bytes(self) -> [u8; Self::LEN] {
        let mut out = [0; Self::LEN];
        out[0] = VERSION;
        out[2..18].copy_from_slice(&self.round().key.0);
        out[18..20].copy_from_slice(&self.round().number.to_be_bytes());
        let call = match self {
            Self::Infer(_) => return out,
            Self::Delegate(call) => {
                out[1] = 1;
                call
            }
            Self::Report(call, result) => {
                out[1] = 2;
                out[28] = match result {
                    Outcome::Value(value) => {
                        out[29..33].copy_from_slice(&value.to_be_bytes());
                        1
                    }
                    Outcome::Failed => 2,
                    Outcome::Refused => 3,
                    Outcome::Uncertain => 4,
                };
                call
            }
        };
        out[20..22].copy_from_slice(&call.position.to_be_bytes());
        out[22..24].copy_from_slice(&call.tool.get().to_be_bytes());
        out[24..28].copy_from_slice(&call.argument.to_be_bytes());
        out
    }

    /// Decode one complete, canonical v1 request.
    pub fn decode(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() != Self::LEN || bytes[0] != VERSION {
            return Err(Error::InvalidFrame);
        }
        let round = Round {
            key: TurnKey::from_bytes(read(&bytes[2..18])?)?,
            number: u16::from_be_bytes(read(&bytes[18..20])?),
        };
        if round.number == 0 {
            return Err(Error::InvalidFrame);
        }
        let request = if bytes[1] == 0 {
            Self::Infer(round)
        } else {
            let call = Call {
                round,
                position: u16::from_be_bytes(read(&bytes[20..22])?),
                tool: ToolCode::new(u16::from_be_bytes(read(&bytes[22..24])?))?,
                argument: i32::from_be_bytes(read(&bytes[24..28])?),
            };
            if call.position == u16::MAX {
                return Err(Error::InvalidFrame);
            }
            match (bytes[1], bytes[28]) {
                (1, _) => Self::Delegate(call),
                (2, 1) => Self::Report(
                    call,
                    Outcome::Value(i32::from_be_bytes(read(&bytes[29..33])?)),
                ),
                (2, 2) => Self::Report(call, Outcome::Failed),
                (2, 3) => Self::Report(call, Outcome::Refused),
                (2, 4) => Self::Report(call, Outcome::Uncertain),
                _ => return Err(Error::InvalidFrame),
            }
        };
        if request.bytes() != bytes {
            return Err(Error::InvalidFrame);
        }
        Ok(request)
    }
}

impl Response {
    /// Exact wire length of every v1 response, including the echoed request.
    pub const LEN: usize = 7 + Request::LEN;

    /// Write a canonical response to the prefix of `output`.
    pub fn encode(&self, output: &mut [u8]) -> Result<usize, Error> {
        let dest = output.get_mut(..Self::LEN).ok_or(Error::BufferTooSmall)?;
        dest[..7].fill(0);
        dest[0] = match self.reply {
            Reply::Tool { tool, argument } => {
                dest[1..3].copy_from_slice(&tool.get().to_be_bytes());
                dest[3..7].copy_from_slice(&argument.to_be_bytes());
                0x11
            }
            Reply::NextRound => 0x12,
            Reply::Answer => 0x13,
            Reply::Invalid => 0x14,
        };
        self.request.encode(&mut dest[7..])?;
        Ok(Self::LEN)
    }

    /// Decode one complete, canonical v1 response.
    pub fn decode(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() != Self::LEN {
            return Err(Error::InvalidFrame);
        }
        let reply = match bytes[0] {
            0x11 => Reply::Tool {
                tool: ToolCode::new(u16::from_be_bytes(read(&bytes[1..3])?))?,
                argument: i32::from_be_bytes(read(&bytes[3..7])?),
            },
            _ if bytes[1..7] != [0; 6] => return Err(Error::InvalidFrame),
            0x12 => Reply::NextRound,
            0x13 => Reply::Answer,
            0x14 => Reply::Invalid,
            _ => return Err(Error::InvalidFrame),
        };
        Self::new(Request::decode(&bytes[7..])?, reply)
    }
}

pub(crate) fn read<const N: usize>(bytes: &[u8]) -> Result<[u8; N], Error> {
    bytes.try_into().map_err(|_| Error::InvalidFrame)
}
