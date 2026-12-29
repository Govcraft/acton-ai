//! Identifier of a chat in which nothing was said yet, in TypeID format.
//!
//! Such a chat has no conversation and is in no list. `NewChatId` names it
//! for as long as somebody writes in it. Format:
//! `newchat_01h455vb4pex5vsknk084sn02q`

use mti::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

/// A validated identifier of a chat in which nothing was said yet.
///
/// Uses TypeID format for human-readable, time-sortable, globally unique IDs.
/// Example: `newchat_01h455vb4pex5vsknk084sn02q`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NewChatId(MagicTypeId);

/// Error returned when attempting to create an invalid new chat ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidNewChatId {
    /// TypeID parsing failed
    Parse(String),
    /// Wrong prefix (expected "newchat")
    WrongPrefix {
        /// The expected prefix
        expected: &'static str,
        /// The actual prefix found
        actual: String,
    },
}

impl fmt::Display for InvalidNewChatId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "invalid new chat ID: {e}"),
            Self::WrongPrefix { expected, actual } => {
                write!(f, "expected prefix '{expected}', got '{actual}'")
            }
        }
    }
}

impl std::error::Error for InvalidNewChatId {}

impl NewChatId {
    /// The TypeID prefix for new chat IDs.
    pub const PREFIX: &'static str = "newchat";

    /// Creates a new new chat ID with a fresh UUIDv7 (time-sortable).
    #[must_use]
    pub fn new() -> Self {
        Self(Self::PREFIX.create_type_id::<V7>())
    }

    /// Parses a new chat ID from a string, validating the prefix.
    ///
    /// # Arguments
    ///
    /// * `s` - The string to parse
    ///
    /// # Returns
    ///
    /// A valid `NewChatId` if the string is a valid TypeID with the "newchat" prefix.
    ///
    /// # Errors
    ///
    /// Returns `InvalidNewChatId::Parse` if the string is not a valid TypeID format.
    /// Returns `InvalidNewChatId::WrongPrefix` if the TypeID has a different prefix.
    pub fn parse(s: &str) -> Result<Self, InvalidNewChatId> {
        let id = MagicTypeId::from_str(s).map_err(|e| InvalidNewChatId::Parse(e.to_string()))?;

        let prefix = id.prefix().as_str();
        if prefix != Self::PREFIX {
            return Err(InvalidNewChatId::WrongPrefix {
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

impl Default for NewChatId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for NewChatId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for NewChatId {
    type Err = InvalidNewChatId;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl AsRef<MagicTypeId> for NewChatId {
    fn as_ref(&self) -> &MagicTypeId {
        &self.0
    }
}

impl Serialize for NewChatId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.0.to_string().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for NewChatId {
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
    fn new_creates_valid_new_chat_id() {
        let id = NewChatId::new();
        assert!(id.to_string().starts_with("newchat_"));
    }

    #[test]
    fn parse_valid_new_chat_id() {
        let id_str = NewChatId::new().to_string();
        let parsed = NewChatId::parse(&id_str);
        assert!(parsed.is_ok());
    }

    #[test]
    fn parse_wrong_prefix_fails() {
        let result = NewChatId::parse("agent_01h455vb4pex5vsknk084sn02q");
        assert!(matches!(
            result,
            Err(InvalidNewChatId::WrongPrefix {
                expected: "newchat",
                ..
            })
        ));
    }

    #[test]
    fn parse_invalid_format_fails() {
        let result = NewChatId::parse("not-a-valid-typeid");
        assert!(matches!(result, Err(InvalidNewChatId::Parse(_))));
    }

    #[test]
    fn new_chat_ids_are_unique() {
        let id1 = NewChatId::new();
        let id2 = NewChatId::new();
        assert_ne!(id1, id2);
    }

    #[test]
    fn new_chat_id_can_be_used_as_hash_key() {
        use std::collections::HashSet;

        let mut set = HashSet::new();
        let id = NewChatId::new();
        set.insert(id.clone());

        assert!(set.contains(&id));
    }

    #[test]
    fn display_format() {
        let id = NewChatId::new();
        let s = id.to_string();
        assert!(s.starts_with("newchat_"));
    }

    #[test]
    fn another_id_is_no_new_chat_id() {
        let fact = crate::types::MemoryId::new().to_string();
        assert!(matches!(
            NewChatId::parse(&fact),
            Err(InvalidNewChatId::WrongPrefix { actual, .. }) if actual == "mem"
        ));
    }

    #[test]
    fn default_creates_new_id() {
        let id1 = NewChatId::default();
        let id2 = NewChatId::default();
        assert_ne!(id1, id2);
    }

    #[test]
    fn serialization_roundtrip() {
        let id = NewChatId::new();
        let json = serde_json::to_string(&id).unwrap();
        let deserialized: NewChatId = serde_json::from_str(&json).unwrap();
        assert_eq!(id, deserialized);
    }
}
