//! Identifier of one request for a check, in TypeID format.
//!
//! CheckRequestId provides a human-readable, time-sortable, globally unique identifier
//! for one time a model is asked for the check of a test case. The check it
//! proposes has a [`CheckId`](super::CheckId) of its own. Format: `checkreq_01h455vb4pex5vsknk084sn02q`

use mti::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

/// A validated identifier of one request for a check.
///
/// Uses TypeID format for human-readable, time-sortable, globally unique IDs.
/// Example: `checkreq_01h455vb4pex5vsknk084sn02q`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CheckRequestId(MagicTypeId);

/// Error returned when attempting to create an invalid check request ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidCheckRequestId {
    /// TypeID parsing failed
    Parse(String),
    /// Wrong prefix (expected "checkreq")
    WrongPrefix {
        /// The expected prefix
        expected: &'static str,
        /// The actual prefix found
        actual: String,
    },
}

impl fmt::Display for InvalidCheckRequestId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "invalid check request ID: {e}"),
            Self::WrongPrefix { expected, actual } => {
                write!(f, "expected prefix '{expected}', got '{actual}'")
            }
        }
    }
}

impl std::error::Error for InvalidCheckRequestId {}

impl CheckRequestId {
    /// The TypeID prefix for the identifier of a request for a check.
    pub const PREFIX: &'static str = "checkreq";

    /// Creates a new check request ID with a fresh UUIDv7 (time-sortable).
    #[must_use]
    pub fn new() -> Self {
        Self(Self::PREFIX.create_type_id::<V7>())
    }

    /// Parses a check request ID from a string, validating the prefix.
    ///
    /// # Arguments
    ///
    /// * `s` - The string to parse
    ///
    /// # Returns
    ///
    /// A valid `CheckRequestId` if the string is a valid TypeID with the "checkreq" prefix.
    ///
    /// # Errors
    ///
    /// Returns `InvalidCheckRequestId::Parse` if the string is not a valid TypeID format.
    /// Returns `InvalidCheckRequestId::WrongPrefix` if the TypeID has a different prefix.
    pub fn parse(s: &str) -> Result<Self, InvalidCheckRequestId> {
        let id =
            MagicTypeId::from_str(s).map_err(|e| InvalidCheckRequestId::Parse(e.to_string()))?;

        let prefix = id.prefix().as_str();
        if prefix != Self::PREFIX {
            return Err(InvalidCheckRequestId::WrongPrefix {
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

impl Default for CheckRequestId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for CheckRequestId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for CheckRequestId {
    type Err = InvalidCheckRequestId;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl AsRef<MagicTypeId> for CheckRequestId {
    fn as_ref(&self) -> &MagicTypeId {
        &self.0
    }
}

impl Serialize for CheckRequestId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.0.to_string().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for CheckRequestId {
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
    fn new_creates_valid_check_request_id() {
        let id = CheckRequestId::new();
        assert!(id.to_string().starts_with("checkreq_"));
    }

    #[test]
    fn parse_valid_check_request_id() {
        let id_str = CheckRequestId::new().to_string();
        let parsed = CheckRequestId::parse(&id_str);
        assert!(parsed.is_ok());
    }

    #[test]
    fn parse_wrong_prefix_fails() {
        let result = CheckRequestId::parse("agent_01h455vb4pex5vsknk084sn02q");
        assert!(matches!(
            result,
            Err(InvalidCheckRequestId::WrongPrefix {
                expected: "checkreq",
                ..
            })
        ));
    }

    #[test]
    fn parse_invalid_format_fails() {
        let result = CheckRequestId::parse("not-a-valid-typeid");
        assert!(matches!(result, Err(InvalidCheckRequestId::Parse(_))));
    }

    #[test]
    fn check_request_ids_are_unique() {
        let id1 = CheckRequestId::new();
        let id2 = CheckRequestId::new();
        assert_ne!(id1, id2);
    }

    #[test]
    fn check_request_id_can_be_used_as_hash_key() {
        use std::collections::HashSet;

        let mut set = HashSet::new();
        let id = CheckRequestId::new();
        set.insert(id.clone());

        assert!(set.contains(&id));
    }

    #[test]
    fn display_format() {
        let id = CheckRequestId::new();
        let s = id.to_string();
        assert!(s.starts_with("checkreq_"));
    }

    #[test]
    fn default_creates_new_id() {
        let id1 = CheckRequestId::default();
        let id2 = CheckRequestId::default();
        assert_ne!(id1, id2);
    }

    #[test]
    fn serialization_roundtrip() {
        let id = CheckRequestId::new();
        let json = serde_json::to_string(&id).unwrap();
        let deserialized: CheckRequestId = serde_json::from_str(&json).unwrap();
        assert_eq!(id, deserialized);
    }
}
