//! Identifier of a check proposed or written for a test case, in TypeID format.
//!
//! CheckId provides a human-readable, time-sortable, globally unique identifier
//! for the check a test case makes, from the moment it is proposed. Format: `check_01h455vb4pex5vsknk084sn02q`

use mti::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

/// A validated identifier of the check of one test case.
///
/// Uses TypeID format for human-readable, time-sortable, globally unique IDs.
/// Example: `check_01h455vb4pex5vsknk084sn02q`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CheckId(MagicTypeId);

/// Error returned when attempting to create an invalid check ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidCheckId {
    /// TypeID parsing failed
    Parse(String),
    /// Wrong prefix (expected "check")
    WrongPrefix {
        /// The expected prefix
        expected: &'static str,
        /// The actual prefix found
        actual: String,
    },
}

impl fmt::Display for InvalidCheckId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "invalid check ID: {e}"),
            Self::WrongPrefix { expected, actual } => {
                write!(f, "expected prefix '{expected}', got '{actual}'")
            }
        }
    }
}

impl std::error::Error for InvalidCheckId {}

impl CheckId {
    /// The TypeID prefix for the identifier of a check.
    pub const PREFIX: &'static str = "check";

    /// Creates a new check ID with a fresh UUIDv7 (time-sortable).
    #[must_use]
    pub fn new() -> Self {
        Self(Self::PREFIX.create_type_id::<V7>())
    }

    /// Parses a check ID from a string, validating the prefix.
    ///
    /// # Arguments
    ///
    /// * `s` - The string to parse
    ///
    /// # Returns
    ///
    /// A valid `CheckId` if the string is a valid TypeID with the "check" prefix.
    ///
    /// # Errors
    ///
    /// Returns `InvalidCheckId::Parse` if the string is not a valid TypeID format.
    /// Returns `InvalidCheckId::WrongPrefix` if the TypeID has a different prefix.
    pub fn parse(s: &str) -> Result<Self, InvalidCheckId> {
        let id = MagicTypeId::from_str(s).map_err(|e| InvalidCheckId::Parse(e.to_string()))?;

        let prefix = id.prefix().as_str();
        if prefix != Self::PREFIX {
            return Err(InvalidCheckId::WrongPrefix {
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

impl Default for CheckId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for CheckId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for CheckId {
    type Err = InvalidCheckId;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl AsRef<MagicTypeId> for CheckId {
    fn as_ref(&self) -> &MagicTypeId {
        &self.0
    }
}

impl Serialize for CheckId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.0.to_string().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for CheckId {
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
    fn new_creates_valid_check_id() {
        let id = CheckId::new();
        assert!(id.to_string().starts_with("check_"));
    }

    #[test]
    fn parse_valid_check_id() {
        let id_str = CheckId::new().to_string();
        let parsed = CheckId::parse(&id_str);
        assert!(parsed.is_ok());
    }

    #[test]
    fn parse_wrong_prefix_fails() {
        let result = CheckId::parse("agent_01h455vb4pex5vsknk084sn02q");
        assert!(matches!(
            result,
            Err(InvalidCheckId::WrongPrefix {
                expected: "check",
                ..
            })
        ));
    }

    #[test]
    fn parse_invalid_format_fails() {
        let result = CheckId::parse("not-a-valid-typeid");
        assert!(matches!(result, Err(InvalidCheckId::Parse(_))));
    }

    #[test]
    fn check_ids_are_unique() {
        let id1 = CheckId::new();
        let id2 = CheckId::new();
        assert_ne!(id1, id2);
    }

    #[test]
    fn check_id_can_be_used_as_hash_key() {
        use std::collections::HashSet;

        let mut set = HashSet::new();
        let id = CheckId::new();
        set.insert(id.clone());

        assert!(set.contains(&id));
    }

    #[test]
    fn display_format() {
        let id = CheckId::new();
        let s = id.to_string();
        assert!(s.starts_with("check_"));
    }

    #[test]
    fn default_creates_new_id() {
        let id1 = CheckId::default();
        let id2 = CheckId::default();
        assert_ne!(id1, id2);
    }

    #[test]
    fn serialization_roundtrip() {
        let id = CheckId::new();
        let json = serde_json::to_string(&id).unwrap();
        let deserialized: CheckId = serde_json::from_str(&json).unwrap();
        assert_eq!(id, deserialized);
    }
}
