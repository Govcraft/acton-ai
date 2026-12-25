//! Identifier of one change to a project's fact, in TypeID format.
//!
//! `MemoryChangeId` names one line of a fact's history: that it was saved,
//! changed or forgotten. Time-sortable, so a history ordered by ID is in the
//! order things happened. Format: `memchg_01h455vb4pex5vsknk084sn02q`

use mti::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

/// A validated identifier of one change to a fact.
///
/// Uses TypeID format for human-readable, time-sortable, globally unique IDs.
/// Example: `memchg_01h455vb4pex5vsknk084sn02q`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MemoryChangeId(MagicTypeId);

/// Error returned when attempting to create an invalid memory change ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidMemoryChangeId {
    /// TypeID parsing failed
    Parse(String),
    /// Wrong prefix (expected "memchg")
    WrongPrefix {
        /// The expected prefix
        expected: &'static str,
        /// The actual prefix found
        actual: String,
    },
}

impl fmt::Display for InvalidMemoryChangeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "invalid memory change ID: {e}"),
            Self::WrongPrefix { expected, actual } => {
                write!(f, "expected prefix '{expected}', got '{actual}'")
            }
        }
    }
}

impl std::error::Error for InvalidMemoryChangeId {}

impl MemoryChangeId {
    /// The TypeID prefix for memory change identifiers.
    pub const PREFIX: &'static str = "memchg";

    /// Creates a new memory change ID with a fresh UUIDv7 (time-sortable).
    #[must_use]
    pub fn new() -> Self {
        Self(Self::PREFIX.create_type_id::<V7>())
    }

    /// Parses a memory change ID from a string, validating the prefix.
    ///
    /// # Arguments
    ///
    /// * `s` - The string to parse
    ///
    /// # Returns
    ///
    /// A valid `MemoryChangeId` if the string is a valid TypeID with the "memchg" prefix.
    ///
    /// # Errors
    ///
    /// Returns `InvalidMemoryChangeId::Parse` if the string is not a valid TypeID format.
    /// Returns `InvalidMemoryChangeId::WrongPrefix` if the TypeID has a different prefix.
    pub fn parse(s: &str) -> Result<Self, InvalidMemoryChangeId> {
        let id =
            MagicTypeId::from_str(s).map_err(|e| InvalidMemoryChangeId::Parse(e.to_string()))?;

        let prefix = id.prefix().as_str();
        if prefix != Self::PREFIX {
            return Err(InvalidMemoryChangeId::WrongPrefix {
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

impl Default for MemoryChangeId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for MemoryChangeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for MemoryChangeId {
    type Err = InvalidMemoryChangeId;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl AsRef<MagicTypeId> for MemoryChangeId {
    fn as_ref(&self) -> &MagicTypeId {
        &self.0
    }
}

impl Serialize for MemoryChangeId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.0.to_string().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for MemoryChangeId {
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
    fn new_creates_valid_memory_change_id() {
        let id = MemoryChangeId::new();
        assert!(id.to_string().starts_with("memchg_"));
    }

    #[test]
    fn parse_valid_memory_change_id() {
        let id_str = MemoryChangeId::new().to_string();
        let parsed = MemoryChangeId::parse(&id_str);
        assert!(parsed.is_ok());
    }

    #[test]
    fn parse_wrong_prefix_fails() {
        let result = MemoryChangeId::parse("agent_01h455vb4pex5vsknk084sn02q");
        assert!(matches!(
            result,
            Err(InvalidMemoryChangeId::WrongPrefix {
                expected: "memchg",
                ..
            })
        ));
    }

    #[test]
    fn parse_invalid_format_fails() {
        let result = MemoryChangeId::parse("not-a-valid-typeid");
        assert!(matches!(result, Err(InvalidMemoryChangeId::Parse(_))));
    }

    #[test]
    fn memory_change_ids_are_unique() {
        let id1 = MemoryChangeId::new();
        let id2 = MemoryChangeId::new();
        assert_ne!(id1, id2);
    }

    #[test]
    fn memory_change_id_can_be_used_as_hash_key() {
        use std::collections::HashSet;

        let mut set = HashSet::new();
        let id = MemoryChangeId::new();
        set.insert(id.clone());

        assert!(set.contains(&id));
    }

    #[test]
    fn display_format() {
        let id = MemoryChangeId::new();
        let s = id.to_string();
        assert!(s.starts_with("memchg_"));
    }

    #[test]
    fn a_memory_id_is_not_a_memory_change_id() {
        let fact = crate::types::MemoryId::new().to_string();
        assert!(matches!(
            MemoryChangeId::parse(&fact),
            Err(InvalidMemoryChangeId::WrongPrefix { actual, .. }) if actual == "mem"
        ));
    }

    #[test]
    fn default_creates_new_id() {
        let id1 = MemoryChangeId::default();
        let id2 = MemoryChangeId::default();
        assert_ne!(id1, id2);
    }

    #[test]
    fn serialization_roundtrip() {
        let id = MemoryChangeId::new();
        let json = serde_json::to_string(&id).unwrap();
        let deserialized: MemoryChangeId = serde_json::from_str(&json).unwrap();
        assert_eq!(id, deserialized);
    }
}
