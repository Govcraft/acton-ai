//! Identifier of one tool call, in TypeID format.
//!
//! A provider names each call it asks for with a string of its own making,
//! and no two providers agree on what such a string may hold. A call that
//! is kept in a conversation's history is named with a `ToolCallId`
//! instead: lowercase letters, digits and one underscore, 31 characters,
//! which every provider accepts. A history can then be sent to another
//! provider as it stands. Format: `call_01h455vb4pex5vsknk084sn02q`

use mti::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

/// A validated identifier of one tool call.
///
/// Uses TypeID format for human-readable, time-sortable, globally unique IDs.
/// Example: `call_01h455vb4pex5vsknk084sn02q`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ToolCallId(MagicTypeId);

/// Error returned when attempting to create an invalid tool call ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidToolCallId {
    /// TypeID parsing failed
    Parse(String),
    /// Wrong prefix (expected "call")
    WrongPrefix {
        /// The expected prefix
        expected: &'static str,
        /// The actual prefix found
        actual: String,
    },
}

impl fmt::Display for InvalidToolCallId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "invalid tool call ID: {e}"),
            Self::WrongPrefix { expected, actual } => {
                write!(f, "expected prefix '{expected}', got '{actual}'")
            }
        }
    }
}

impl std::error::Error for InvalidToolCallId {}

impl ToolCallId {
    /// The TypeID prefix for tool call identifiers.
    pub const PREFIX: &'static str = "call";

    /// Creates a new tool call ID with a fresh UUIDv7 (time-sortable).
    #[must_use]
    pub fn new() -> Self {
        Self(Self::PREFIX.create_type_id::<V7>())
    }

    /// Parses a tool call ID from a string, validating the prefix.
    ///
    /// # Arguments
    ///
    /// * `s` - The string to parse
    ///
    /// # Returns
    ///
    /// A valid `ToolCallId` if the string is a valid TypeID with the "call" prefix.
    ///
    /// # Errors
    ///
    /// Returns `InvalidToolCallId::Parse` if the string is not a valid TypeID format.
    /// Returns `InvalidToolCallId::WrongPrefix` if the TypeID has a different prefix.
    pub fn parse(s: &str) -> Result<Self, InvalidToolCallId> {
        let id = MagicTypeId::from_str(s).map_err(|e| InvalidToolCallId::Parse(e.to_string()))?;

        let prefix = id.prefix().as_str();
        if prefix != Self::PREFIX {
            return Err(InvalidToolCallId::WrongPrefix {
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

impl Default for ToolCallId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for ToolCallId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for ToolCallId {
    type Err = InvalidToolCallId;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl AsRef<MagicTypeId> for ToolCallId {
    fn as_ref(&self) -> &MagicTypeId {
        &self.0
    }
}

impl Serialize for ToolCallId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.0.to_string().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ToolCallId {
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
        let id = ToolCallId::new();
        assert!(id.to_string().starts_with("call_"));
    }

    #[test]
    fn parse_valid_memory_change_id() {
        let id_str = ToolCallId::new().to_string();
        let parsed = ToolCallId::parse(&id_str);
        assert!(parsed.is_ok());
    }

    #[test]
    fn parse_wrong_prefix_fails() {
        let result = ToolCallId::parse("agent_01h455vb4pex5vsknk084sn02q");
        assert!(matches!(
            result,
            Err(InvalidToolCallId::WrongPrefix {
                expected: "call",
                ..
            })
        ));
    }

    #[test]
    fn parse_invalid_format_fails() {
        let result = ToolCallId::parse("not-a-valid-typeid");
        assert!(matches!(result, Err(InvalidToolCallId::Parse(_))));
    }

    #[test]
    fn memory_change_ids_are_unique() {
        let id1 = ToolCallId::new();
        let id2 = ToolCallId::new();
        assert_ne!(id1, id2);
    }

    #[test]
    fn memory_change_id_can_be_used_as_hash_key() {
        use std::collections::HashSet;

        let mut set = HashSet::new();
        let id = ToolCallId::new();
        set.insert(id.clone());

        assert!(set.contains(&id));
    }

    #[test]
    fn display_format() {
        let id = ToolCallId::new();
        let s = id.to_string();
        assert!(s.starts_with("call_"));
    }

    #[test]
    fn a_memory_id_is_not_a_memory_change_id() {
        let fact = crate::types::MemoryId::new().to_string();
        assert!(matches!(
            ToolCallId::parse(&fact),
            Err(InvalidToolCallId::WrongPrefix { actual, .. }) if actual == "mem"
        ));
    }

    #[test]
    fn default_creates_new_id() {
        let id1 = ToolCallId::default();
        let id2 = ToolCallId::default();
        assert_ne!(id1, id2);
    }

    #[test]
    fn serialization_roundtrip() {
        let id = ToolCallId::new();
        let json = serde_json::to_string(&id).unwrap();
        let deserialized: ToolCallId = serde_json::from_str(&json).unwrap();
        assert_eq!(id, deserialized);
    }
}
