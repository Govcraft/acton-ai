//! Batch identifier type using TypeID format.
//!
//! BatchId provides a human-readable, time-sortable, globally unique identifier
//! for the runs that were asked for together. Format: `again_01h455vb4pex5vsknk084sn02q`

use mti::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

/// A validated identifier of a batch of runs.
///
/// Uses TypeID format for human-readable, time-sortable, globally unique IDs.
/// Example: `again_01h455vb4pex5vsknk084sn02q`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BatchId(MagicTypeId);

/// Error returned when attempting to create an invalid batch ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidBatchId {
    /// TypeID parsing failed
    Parse(String),
    /// Wrong prefix (expected "again")
    WrongPrefix {
        /// The expected prefix
        expected: &'static str,
        /// The actual prefix found
        actual: String,
    },
}

impl fmt::Display for InvalidBatchId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "invalid batch ID: {e}"),
            Self::WrongPrefix { expected, actual } => {
                write!(f, "expected prefix '{expected}', got '{actual}'")
            }
        }
    }
}

impl std::error::Error for InvalidBatchId {}

impl BatchId {
    /// The TypeID prefix for identifier of a batch of runss.
    pub const PREFIX: &'static str = "again";

    /// Creates a new batch ID with a fresh UUIDv7 (time-sortable).
    #[must_use]
    pub fn new() -> Self {
        Self(Self::PREFIX.create_type_id::<V7>())
    }

    /// Parses a batch ID from a string, validating the prefix.
    ///
    /// # Arguments
    ///
    /// * `s` - The string to parse
    ///
    /// # Returns
    ///
    /// A valid `BatchId` if the string is a valid TypeID with the "again" prefix.
    ///
    /// # Errors
    ///
    /// Returns `InvalidBatchId::Parse` if the string is not a valid TypeID format.
    /// Returns `InvalidBatchId::WrongPrefix` if the TypeID has a different prefix.
    pub fn parse(s: &str) -> Result<Self, InvalidBatchId> {
        let id = MagicTypeId::from_str(s).map_err(|e| InvalidBatchId::Parse(e.to_string()))?;

        let prefix = id.prefix().as_str();
        if prefix != Self::PREFIX {
            return Err(InvalidBatchId::WrongPrefix {
                expected: Self::PREFIX,
                actual: prefix.to_string(),
            });
        }

        Ok(Self(id))
    }

    /// Returns a reference to the underlying MagicTypeId.
    #[must_use]
    pub fn inner(&self) -> &MagicTypeId {
        &self.0
    }
}

impl Default for BatchId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for BatchId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for BatchId {
    type Err = InvalidBatchId;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl AsRef<MagicTypeId> for BatchId {
    fn as_ref(&self) -> &MagicTypeId {
        &self.0
    }
}

impl Serialize for BatchId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.0.to_string().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for BatchId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        Self::parse(&s).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_creates_valid_batch_id() {
        let id = BatchId::new();
        assert!(id.to_string().starts_with("again_"));
    }

    #[test]
    fn parse_valid_batch_id() {
        let id_str = BatchId::new().to_string();
        let parsed = BatchId::parse(&id_str);
        assert!(parsed.is_ok());
    }

    #[test]
    fn parse_wrong_prefix_fails() {
        let result = BatchId::parse("agent_01h455vb4pex5vsknk084sn02q");
        assert!(matches!(
            result,
            Err(InvalidBatchId::WrongPrefix {
                expected: "again",
                ..
            })
        ));
    }

    #[test]
    fn parse_invalid_format_fails() {
        let result = BatchId::parse("not-a-valid-typeid");
        assert!(matches!(result, Err(InvalidBatchId::Parse(_))));
    }

    #[test]
    fn batch_ids_are_unique() {
        let id1 = BatchId::new();
        let id2 = BatchId::new();
        assert_ne!(id1, id2);
    }

    #[test]
    fn batch_id_can_be_used_as_hash_key() {
        use std::collections::HashSet;

        let mut set = HashSet::new();
        let id = BatchId::new();
        set.insert(id.clone());

        assert!(set.contains(&id));
    }

    #[test]
    fn display_format() {
        let id = BatchId::new();
        let s = id.to_string();
        assert!(s.starts_with("again_"));
    }

    #[test]
    fn default_creates_new_id() {
        let id1 = BatchId::default();
        let id2 = BatchId::default();
        assert_ne!(id1, id2);
    }

    #[test]
    fn serialization_roundtrip() {
        let id = BatchId::new();
        let json = serde_json::to_string(&id).unwrap();
        let deserialized: BatchId = serde_json::from_str(&json).unwrap();
        assert_eq!(id, deserialized);
    }
}
