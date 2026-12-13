#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

mod chain;
mod claim;
mod entry;
pub mod redact;
mod sidecar;
mod trail_id;

pub use chain::{verify_chain, verify_next, ChainBreak, ChainBreakKind, ChainHead, GENESIS_HASH};
pub use claim::{claim_trail, TrailClaimError};
pub use entry::{hash_link, ChainEntry, Entry, SealError};
pub use redact::{Redactor, DEFAULT_REDACT_PATTERNS, REDACTED};
pub use sidecar::{
    read_trail_id, resolve_trail_id, write_trail_id, TrailIdConflict, TRAIL_ID_SUFFIX,
};
pub use trail_id::{InvalidTrailId, TrailId};
