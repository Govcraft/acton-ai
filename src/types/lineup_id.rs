//! Line-up identifier type using TypeID format.
//!
//! LineupId provides a human-readable, time-sortable, globally unique identifier
//! for one line-up of candidates. Format: `lineup_01h455vb4pex5vsknk084sn02q`

use mti::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

/// A validated identifier of a line-up.
///
/// Uses TypeID format for human-readable, time-sortable, globally unique IDs.
/// Example: `lineup_01h455vb4pex5vsknk084sn02q`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LineupId(MagicTypeId);

/// Error returned when attempting to create an invalid line-up ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidLineupId {
    /// TypeID parsing failed
    Parse(String),
    /// Wrong prefix (expected "lineup")
    WrongPrefix {
        /// The expected prefix
        expected: &'static str,
        /// The actual prefix found
        actual: String,
    },
}

impl fmt::Display for InvalidLineupId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "invalid line-up ID: {e}"),
            Self::WrongPrefix { expected, actual } => {
                write!(f, "expected prefix '{expected}', got '{actual}'")
            }
        }
    }
}

impl std::error::Error for InvalidLineupId {}

impl LineupId {
    /// The TypeID prefix for the identifier of a line-up.
    pub const PREFIX: &'static str = "lineup";

    /// Creates a new line-up ID with a fresh UUIDv7 (time-sortable).
    #[must_use]
    pub fn new() -> Self {
        Self(Self::PREFIX.create_type_id::<V7>())
    }

    /// Parses a line-up ID from a string, validating the prefix.
    ///
    /// # Arguments
    ///
    /// * `s` - The string to parse
    ///
    /// # Returns
    ///
    /// A valid `LineupId` if the string is a valid TypeID with the "lineup" prefix.
    ///
    /// # Errors
    ///
    /// Returns `InvalidLineupId::Parse` if the string is not a valid TypeID format.
    /// Returns `InvalidLineupId::WrongPrefix` if the TypeID has a different prefix.
    pub fn parse(s: &str) -> Result<Self, InvalidLineupId> {
        let id = MagicTypeId::from_str(s).map_err(|e| InvalidLineupId::Parse(e.to_string()))?;

        let prefix = id.prefix().as_str();
        if prefix != Self::PREFIX {
            return Err(InvalidLineupId::WrongPrefix {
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

impl Default for LineupId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for LineupId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for LineupId {
    type Err = InvalidLineupId;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl AsRef<MagicTypeId> for LineupId {
    fn as_ref(&self) -> &MagicTypeId {
        &self.0
    }
}

impl Serialize for LineupId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.0.to_string().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for LineupId {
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
    fn new_creates_valid_lineup_id() {
        let id = LineupId::new();
        assert!(id.to_string().starts_with("lineup_"));
    }

    #[test]
    fn parse_valid_lineup_id() {
        let id_str = LineupId::new().to_string();
        let parsed = LineupId::parse(&id_str);
        assert!(parsed.is_ok());
    }

    #[test]
    fn parse_wrong_prefix_fails() {
        let result = LineupId::parse("agent_01h455vb4pex5vsknk084sn02q");
        assert!(matches!(
            result,
            Err(InvalidLineupId::WrongPrefix {
                expected: "lineup",
                ..
            })
        ));
    }

    #[test]
    fn parse_invalid_format_fails() {
        let result = LineupId::parse("not-a-valid-typeid");
        assert!(matches!(result, Err(InvalidLineupId::Parse(_))));
    }

    #[test]
    fn lineup_ids_are_unique() {
        let id1 = LineupId::new();
        let id2 = LineupId::new();
        assert_ne!(id1, id2);
    }

    #[test]
    fn lineup_id_can_be_used_as_hash_key() {
        use std::collections::HashSet;

        let mut set = HashSet::new();
        let id = LineupId::new();
        set.insert(id.clone());

        assert!(set.contains(&id));
    }

    #[test]
    fn display_format() {
        let id = LineupId::new();
        let s = id.to_string();
        assert!(s.starts_with("lineup_"));
    }

    #[test]
    fn default_creates_new_id() {
        let id1 = LineupId::default();
        let id2 = LineupId::default();
        assert_ne!(id1, id2);
    }

    #[test]
    fn serialization_roundtrip() {
        let id = LineupId::new();
        let json = serde_json::to_string(&id).unwrap();
        let deserialized: LineupId = serde_json::from_str(&json).unwrap();
        assert_eq!(id, deserialized);
    }
}
