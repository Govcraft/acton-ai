//! Start question identifier type using TypeID format.
//!
//! StartQuestionId provides a human-readable, time-sortable, globally unique identifier
//! for a question about a start that a project's
//! [coordinator](crate::projects::work::coordinator) wants. Format: `start_question_01h455vb4pex5vsknk084sn02q`

use mti::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

/// A validated identifier of a question that the person is asked before a
/// project's coordinator starts something.
///
/// Uses TypeID format for human-readable, time-sortable, globally unique IDs.
/// Example: `start_question_01h455vb4pex5vsknk084sn02q`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StartQuestionId(MagicTypeId);

/// Error returned when attempting to create an invalid start question ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidStartQuestionId {
    /// TypeID parsing failed
    Parse(String),
    /// Wrong prefix (expected "start_question")
    WrongPrefix {
        /// The expected prefix
        expected: &'static str,
        /// The actual prefix found
        actual: String,
    },
}

impl fmt::Display for InvalidStartQuestionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "invalid start question ID: {e}"),
            Self::WrongPrefix { expected, actual } => {
                write!(f, "expected prefix '{expected}', got '{actual}'")
            }
        }
    }
}

impl std::error::Error for InvalidStartQuestionId {}

impl StartQuestionId {
    /// The TypeID prefix for start question identifiers.
    pub const PREFIX: &'static str = "start_question";

    /// Creates a new start question ID with a fresh UUIDv7 (time-sortable).
    #[must_use]
    pub fn new() -> Self {
        Self(Self::PREFIX.create_type_id::<V7>())
    }

    /// Parses a start question ID from a string, validating the prefix.
    ///
    /// # Arguments
    ///
    /// * `s` - The string to parse
    ///
    /// # Returns
    ///
    /// A valid `StartQuestionId` if the string is a valid TypeID with the "start_question" prefix.
    ///
    /// # Errors
    ///
    /// Returns `InvalidStartQuestionId::Parse` if the string is not a valid TypeID format.
    /// Returns `InvalidStartQuestionId::WrongPrefix` if the TypeID has a different prefix.
    pub fn parse(s: &str) -> Result<Self, InvalidStartQuestionId> {
        let id =
            MagicTypeId::from_str(s).map_err(|e| InvalidStartQuestionId::Parse(e.to_string()))?;

        let prefix = id.prefix().as_str();
        if prefix != Self::PREFIX {
            return Err(InvalidStartQuestionId::WrongPrefix {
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

impl Default for StartQuestionId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for StartQuestionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for StartQuestionId {
    type Err = InvalidStartQuestionId;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl AsRef<MagicTypeId> for StartQuestionId {
    fn as_ref(&self) -> &MagicTypeId {
        &self.0
    }
}

impl Serialize for StartQuestionId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.0.to_string().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for StartQuestionId {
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
    fn new_creates_valid_start_question_id() {
        let id = StartQuestionId::new();
        assert!(id.to_string().starts_with("start_question_"));
    }

    #[test]
    fn parse_valid_start_question_id() {
        let id_str = StartQuestionId::new().to_string();
        let parsed = StartQuestionId::parse(&id_str);
        assert!(parsed.is_ok());
    }

    #[test]
    fn parse_wrong_prefix_fails() {
        let result = StartQuestionId::parse("agent_01h455vb4pex5vsknk084sn02q");
        assert!(matches!(
            result,
            Err(InvalidStartQuestionId::WrongPrefix {
                expected: "start_question",
                ..
            })
        ));
    }

    #[test]
    fn parse_invalid_format_fails() {
        let result = StartQuestionId::parse("not-a-valid-typeid");
        assert!(matches!(result, Err(InvalidStartQuestionId::Parse(_))));
    }

    #[test]
    fn start_question_ids_are_unique() {
        let id1 = StartQuestionId::new();
        let id2 = StartQuestionId::new();
        assert_ne!(id1, id2);
    }

    #[test]
    fn start_question_id_can_be_used_as_hash_key() {
        use std::collections::HashSet;

        let mut set = HashSet::new();
        let id = StartQuestionId::new();
        set.insert(id.clone());

        assert!(set.contains(&id));
    }

    #[test]
    fn display_format() {
        let id = StartQuestionId::new();
        let s = id.to_string();
        assert!(s.starts_with("start_question_"));
    }

    #[test]
    fn default_creates_new_id() {
        let id1 = StartQuestionId::default();
        let id2 = StartQuestionId::default();
        assert_ne!(id1, id2);
    }

    #[test]
    fn serialization_roundtrip() {
        let id = StartQuestionId::new();
        let json = serde_json::to_string(&id).unwrap();
        let deserialized: StartQuestionId = serde_json::from_str(&json).unwrap();
        assert_eq!(id, deserialized);
    }
}
