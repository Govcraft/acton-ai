//! Sealing JSON entries and adapting existing audit formats.

use crate::{ChainHead, TrailId};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt;

/// The information an audit format supplies to the chain verifier.
///
/// Implement this trait for an existing record type to retain its wire format.
/// The verifier checks the sequence, predecessor and trail independently.
/// The implementation must cover those fields and the full record contents
/// when recomputing the digest.
pub trait ChainEntry {
    /// One-based position in the trail.
    fn sequence(&self) -> u64;
    /// Digest of the preceding entry, or [`crate::GENESIS_HASH`].
    fn prev_hash(&self) -> &str;
    /// Stored digest.
    fn hash(&self) -> &str;
    /// Identity sealed into the entry. Legacy formats may omit this.
    fn trail_id(&self) -> Option<&TrailId>;
    /// Compute a fresh digest without trusting the stored digest.
    fn recompute_hash(&self) -> String;
}

/// Hash the predecessor's ASCII digest, a zero byte and the encoded record
/// using BLAKE3. Returns lowercase hexadecimal.
///
/// A custom format must choose a stable encoding for all its covered fields.
/// The stored digest itself must be excluded.
#[must_use]
pub fn hash_link(prev_hash: &str, encoded: &[u8]) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(prev_hash.as_bytes());
    hasher.update(b"\0");
    hasher.update(encoded);
    hasher.finalize().to_hex().to_string()
}

/// A sealed JSON event. Each serialized event can occupy one JSONL line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    /// One-based position in this trail.
    pub sequence: u64,
    /// Identity of the trail that owns this event.
    pub trail_id: TrailId,
    /// Application data, already redacted as appropriate.
    pub payload: Value,
    /// Digest of the preceding entry, or [`crate::GENESIS_HASH`].
    pub prev_hash: String,
    /// BLAKE3 digest of this entry.
    pub hash: String,
}

/// Why a new entry could not be sealed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SealError {
    /// Start an identified trail with [`ChainHead::for_trail`].
    MissingIdentity,
    /// The last representable sequence number has already been used.
    SequenceExhausted,
}

impl fmt::Display for SealError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingIdentity => f.write_str("an audit entry requires a trail identity"),
            Self::SequenceExhausted => f.write_str("audit sequence exhausted"),
        }
    }
}

impl std::error::Error for SealError {}

impl Entry {
    /// Seal one payload after a trusted head, without advancing the head.
    /// Use [`crate::verify_next`] to check the link and derive the next head.
    ///
    /// # Errors
    ///
    /// Returns [`SealError`] if the head lacks an identity or the sequence
    /// number would overflow.
    pub fn seal(head: &ChainHead, payload: Value) -> Result<Self, SealError> {
        let trail_id = head.trail_id.clone().ok_or(SealError::MissingIdentity)?;
        let sequence = head
            .sequence
            .checked_add(1)
            .ok_or(SealError::SequenceExhausted)?;
        let mut entry = Self {
            sequence,
            trail_id,
            payload,
            prev_hash: head.hash.clone(),
            hash: String::new(),
        };
        entry.hash = entry.recompute_hash();
        Ok(entry)
    }
}

impl ChainEntry for Entry {
    fn sequence(&self) -> u64 {
        self.sequence
    }
    fn prev_hash(&self) -> &str {
        &self.prev_hash
    }
    fn hash(&self) -> &str {
        &self.hash
    }
    fn trail_id(&self) -> Option<&TrailId> {
        Some(&self.trail_id)
    }

    fn recompute_hash(&self) -> String {
        // Sort nested maps even if another dependency enabled preserve_order.
        let mut payload = self.payload.clone();
        payload.sort_all_objects();
        let encoded = format!(
            "acton-audit/v1\0{}\0{}\0{payload}",
            self.sequence, self.trail_id
        );
        hash_link(&self.prev_hash, encoded.as_bytes())
    }
}
