//! Command identifier type using TypeID format.
//!
//! CommandId provides a human-readable, time-sortable, globally unique identifier
//! for a command the person ran. Format: `cmd_01h455vb4pex5vsknk084sn02q`

use mti::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

/// A validated command identifier.
///
/// Uses TypeID format for human-readable, time-sortable, globally unique IDs.
/// Example: `cmd_01h455vb4pex5vsknk084sn02q`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CommandId(MagicTypeId);

/// Error returned when attempting to create an invalid command ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidCommandId {
    /// TypeID parsing failed
    Parse(String),
    /// Wrong prefix (expected "cmd")
    WrongPrefix {
        /// The expected prefix
        expected: &'static str,
        /// The actual prefix found
        actual: String,
    },
}

impl fmt::Display for InvalidCommandId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "invalid command ID: {e}"),
            Self::WrongPrefix { expected, actual } => {
                write!(f, "expected prefix '{expected}', got '{actual}'")
            }
        }
    }
}

impl std::error::Error for InvalidCommandId {}

impl CommandId {
    /// The TypeID prefix for command identifiers.
    pub const PREFIX: &'static str = "cmd";

    /// Creates a new command ID with a fresh UUIDv7 (time-sortable).
    #[must_use]
    pub fn new() -> Self {
        Self(Self::PREFIX.create_type_id::<V7>())
    }

    /// Parses a command ID from a string, validating the prefix.
    ///
    /// # Arguments
    ///
    /// * `s` - The string to parse
    ///
    /// # Returns
    ///
    /// A valid `CommandId` if the string is a valid TypeID with the "cmd" prefix.
    ///
    /// # Errors
    ///
    /// Returns `InvalidCommandId::Parse` if the string is not a valid TypeID format.
    /// Returns `InvalidCommandId::WrongPrefix` if the TypeID has a different prefix.
    pub fn parse(s: &str) -> Result<Self, InvalidCommandId> {
        let id = MagicTypeId::from_str(s).map_err(|e| InvalidCommandId::Parse(e.to_string()))?;

        let prefix = id.prefix().as_str();
        if prefix != Self::PREFIX {
            return Err(InvalidCommandId::WrongPrefix {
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

impl Default for CommandId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for CommandId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for CommandId {
    type Err = InvalidCommandId;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl AsRef<MagicTypeId> for CommandId {
    fn as_ref(&self) -> &MagicTypeId {
        &self.0
    }
}

impl Serialize for CommandId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.0.to_string().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for CommandId {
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
    fn new_creates_valid_command_id() {
        let id = CommandId::new();
        assert!(id.to_string().starts_with("cmd_"));
    }

    #[test]
    fn parse_valid_command_id() {
        let id_str = CommandId::new().to_string();
        let parsed = CommandId::parse(&id_str);
        assert!(parsed.is_ok());
    }

    #[test]
    fn parse_wrong_prefix_fails() {
        let result = CommandId::parse("agent_01h455vb4pex5vsknk084sn02q");
        assert!(matches!(
            result,
            Err(InvalidCommandId::WrongPrefix {
                expected: "cmd",
                ..
            })
        ));
    }

    #[test]
    fn parse_invalid_format_fails() {
        let result = CommandId::parse("not-a-valid-typeid");
        assert!(matches!(result, Err(InvalidCommandId::Parse(_))));
    }

    #[test]
    fn command_ids_are_unique() {
        let id1 = CommandId::new();
        let id2 = CommandId::new();
        assert_ne!(id1, id2);
    }

    #[test]
    fn command_id_can_be_used_as_hash_key() {
        use std::collections::HashSet;

        let mut set = HashSet::new();
        let id = CommandId::new();
        set.insert(id.clone());

        assert!(set.contains(&id));
    }

    #[test]
    fn display_format() {
        let id = CommandId::new();
        let s = id.to_string();
        assert!(s.starts_with("cmd_"));
    }

    #[test]
    fn default_creates_new_id() {
        let id1 = CommandId::default();
        let id2 = CommandId::default();
        assert_ne!(id1, id2);
    }

    #[test]
    fn serialization_roundtrip() {
        let id = CommandId::new();
        let json = serde_json::to_string(&id).unwrap();
        let deserialized: CommandId = serde_json::from_str(&json).unwrap();
        assert_eq!(id, deserialized);
    }
}
