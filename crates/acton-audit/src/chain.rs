//! Verify a chain in memory or check individual entries as they arrive.
//!
//! Both paths use [`verify_next`] to apply the same rules.

use crate::{ChainEntry, TrailId};
use serde::{Deserialize, Serialize};
use std::fmt;

/// The `prev_hash` of the first entry in a chain.
///
/// A fixed, well-known value rather than an absent field, so the first entry
/// is hashed by exactly the same rule as every other one and verification has
/// no special case to get wrong.
pub const GENESIS_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// Where a verified chain ends.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChainHead {
    /// The sequence number of the last entry, or 0 for an empty chain.
    pub sequence: u64,
    /// The hash of the last entry, or [`GENESIS_HASH`] for an empty chain.
    pub hash: String,
    /// How many entries the chain holds.
    pub entries: u64,
    /// The trail identity supplied by a caller or observed in the chain.
    ///
    /// [`Self::empty`] starts with no identity. Once an identity is set,
    /// each following entry must carry the same one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trail_id: Option<TrailId>,
}

impl ChainHead {
    /// The head of a chain with nothing in it yet.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            sequence: 0,
            hash: GENESIS_HASH.to_string(),
            entries: 0,
            trail_id: None,
        }
    }

    /// The initial head for an identified trail.
    #[must_use]
    pub fn for_trail(trail_id: TrailId) -> Self {
        Self {
            trail_id: Some(trail_id),
            ..Self::empty()
        }
    }

    /// Whether the chain holds no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries == 0
    }
}

/// What is wrong at the first broken link.
///
/// Marked `#[non_exhaustive]` so further integrity checks can be added without
/// breaking downstream `match`es.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
#[non_exhaustive]
pub enum ChainBreakKind {
    /// An entry follows the last representable sequence number.
    SequenceExhausted,
    /// The entry's contents do not hash to the hash it carries: it was edited.
    HashMismatch {
        /// What the contents actually hash to.
        expected: String,
        /// What the entry claims.
        found: String,
    },
    /// The entry does not point at its predecessor: one was removed,
    /// reordered, or spliced in.
    PrevHashMismatch {
        /// The predecessor's real hash.
        expected: String,
        /// What this entry points at.
        found: String,
    },
    /// Sequence numbers are not consecutive: an entry was removed.
    SequenceGap {
        /// The sequence number this position should hold.
        expected: u64,
        /// What it holds.
        found: u64,
    },
    /// The entry names a different trail than the chain it sits in, or no
    /// trail at all where the chain already has one: an entry from another
    /// trail was spliced in, or the trail was relabelled.
    TrailMismatch {
        /// The identity the chain is sealed under, rendered; `None` never
        /// occurs today (a chain without an identity accepts anything) but
        /// is kept so the two sides read alike.
        expected: Option<String>,
        /// The identity this entry carries, rendered; `None` for an entry
        /// with no identity at all.
        found: Option<String>,
    },
}

impl fmt::Display for ChainBreakKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SequenceExhausted => f.write_str("audit sequence exhausted"),
            Self::HashMismatch { expected, found } => write!(
                f,
                "entry contents hash to {expected} but the entry carries {found}. The entry was modified",
            ),
            Self::PrevHashMismatch { expected, found } => write!(
                f,
                "entry points at predecessor {found} but the preceding entry hashes to \
                 {expected}. An entry was removed, reordered, or inserted",
            ),
            Self::SequenceGap { expected, found } => write!(
                f,
                "expected sequence {expected} but found {found}. An entry is missing",
            ),
            Self::TrailMismatch { expected, found } => write!(
                f,
                "the chain is sealed under trail {} but the entry carries {}. \
                 An entry from another trail was spliced in, or the trail was relabelled",
                expected.as_deref().unwrap_or("unidentified"),
                found.as_deref().unwrap_or("unidentified"),
            ),
        }
    }
}

/// The first broken link in a chain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChainBreak {
    /// The 1-based line the broken entry sits on in the file.
    pub line: usize,
    /// The sequence number the broken entry carries.
    pub sequence: u64,
    /// What is wrong.
    pub kind: ChainBreakKind,
}

impl fmt::Display for ChainBreak {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "line {}, sequence {}: {}",
            self.line, self.sequence, self.kind
        )
    }
}

impl std::error::Error for ChainBreak {}

/// Checks that `entry` is the next link after `head`, and returns the head it
/// advances to.
///
/// Four things are checked, in the order that gives the most specific
/// diagnosis first: that the sequence number is the next one, that the entry
/// points at the entry before it, that the entry's contents still hash to the
/// hash it carries, and that the entry belongs to the trail the chain is
/// sealed under.
///
/// A trail can begin with a legacy prefix without an identity. Once a
/// trail gains an identity, all later entries must carry that identity.
///
/// `line` is the 1-based position of the entry in the file, reported on a
/// break. A verifier without a file can pass the sequence number.
///
/// # Errors
///
/// Returns the [`ChainBreak`] describing why `entry` does not follow `head`.
pub fn verify_next(
    head: &ChainHead,
    entry: &impl ChainEntry,
    line: usize,
) -> Result<ChainHead, ChainBreak> {
    let broken = |kind| ChainBreak {
        line,
        sequence: entry.sequence(),
        kind,
    };

    let expected_sequence = head
        .sequence
        .checked_add(1)
        .ok_or_else(|| broken(ChainBreakKind::SequenceExhausted))?;
    if entry.sequence() != expected_sequence {
        return Err(broken(ChainBreakKind::SequenceGap {
            expected: expected_sequence,
            found: entry.sequence(),
        }));
    }

    if entry.prev_hash() != head.hash {
        return Err(broken(ChainBreakKind::PrevHashMismatch {
            expected: head.hash.clone(),
            found: entry.prev_hash().to_owned(),
        }));
    }

    let recomputed = entry.recompute_hash();
    if recomputed != entry.hash() {
        return Err(broken(ChainBreakKind::HashMismatch {
            expected: recomputed,
            found: entry.hash().to_owned(),
        }));
    }

    let trail_id = match (&head.trail_id, entry.trail_id()) {
        // Legacy prefix: nothing identified yet, and this entry does not
        // change that.
        (None, None) => None,
        // The first identified entry: the chain takes on its identity.
        (None, Some(found)) => Some(found.clone()),
        (Some(expected), Some(found)) if expected == found => Some(expected.clone()),
        (Some(expected), found) => {
            return Err(broken(ChainBreakKind::TrailMismatch {
                expected: Some(expected.to_string()),
                found: found.map(ToString::to_string),
            }));
        }
    };

    Ok(ChainHead {
        sequence: entry.sequence(),
        hash: entry.hash().to_owned(),
        entries: head.entries.saturating_add(1),
        trail_id,
    })
}

/// Walks a chain from the genesis hash and reports the first break.
///
/// A fold of [`verify_next`] over the entries, starting from
/// [`ChainHead::empty`].
///
/// # Errors
///
/// Returns the first [`ChainBreak`] found. An intact chain returns its
/// [`ChainHead`].
///
/// # Note on truncation
///
/// Removing entries from the *end* leaves a chain that is internally
/// consistent. To detect truncation, compare the verified [`ChainHead`] to
/// a trusted copy outside the writer’s control.
pub fn verify_chain(entries: &[impl ChainEntry]) -> Result<ChainHead, ChainBreak> {
    entries
        .iter()
        .enumerate()
        .try_fold(ChainHead::empty(), |head, (index, entry)| {
            verify_next(&head, entry, index + 1)
        })
}
