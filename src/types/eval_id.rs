//! Evaluation identifier type using TypeID format.
//!
//! EvalId provides a human-readable, time-sortable, globally unique identifier
//! for one evaluation of a job. Format: `eval_01h455vb4pex5vsknk084sn02q`

use mti::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

/// A validated identifier of an evaluation.
///
/// Uses TypeID format for human-readable, time-sortable, globally unique IDs.
/// Example: `eval_01h455vb4pex5vsknk084sn02q`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct EvalId(MagicTypeId);

/// Error returned when attempting to create an invalid evaluation ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidEvalId {
    /// TypeID parsing failed
    Parse(String),
    /// Wrong prefix (expected "eval")
    WrongPrefix {
        /// The expected prefix
        expected: &'static str,
        /// The actual prefix found
        actual: String,
    },
}

impl fmt::Display for InvalidEvalId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "invalid evaluation ID: {e}"),
            Self::WrongPrefix { expected, actual } => {
                write!(f, "expected prefix '{expected}', got '{actual}'")
            }
        }
    }
}

impl std::error::Error for InvalidEvalId {}

impl EvalId {
    /// The TypeID prefix for the identifier of an evaluation.
    pub const PREFIX: &'static str = "eval";

    /// Creates a new evaluation ID with a fresh UUIDv7 (time-sortable).
    #[must_use]
    pub fn new() -> Self {
        Self(Self::PREFIX.create_type_id::<V7>())
    }

    /// Parses an evaluation ID from a string, validating the prefix.
    ///
    /// # Arguments
    ///
    /// * `s` - The string to parse
    ///
    /// # Returns
    ///
    /// A valid `EvalId` if the string is a valid TypeID with the "eval" prefix.
    ///
    /// # Errors
    ///
    /// Returns `InvalidEvalId::Parse` if the string is not a valid TypeID format.
    /// Returns `InvalidEvalId::WrongPrefix` if the TypeID has a different prefix.
    pub fn parse(s: &str) -> Result<Self, InvalidEvalId> {
        let id = MagicTypeId::from_str(s).map_err(|e| InvalidEvalId::Parse(e.to_string()))?;

        let prefix = id.prefix().as_str();
        if prefix != Self::PREFIX {
            return Err(InvalidEvalId::WrongPrefix {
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

impl Default for EvalId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for EvalId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for EvalId {
    type Err = InvalidEvalId;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl AsRef<MagicTypeId> for EvalId {
    fn as_ref(&self) -> &MagicTypeId {
        &self.0
    }
}

impl Serialize for EvalId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.0.to_string().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for EvalId {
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
    fn new_creates_valid_eval_id() {
        let id = EvalId::new();
        assert!(id.to_string().starts_with("eval_"));
    }

    #[test]
    fn parse_valid_eval_id() {
        let id_str = EvalId::new().to_string();
        let parsed = EvalId::parse(&id_str);
        assert!(parsed.is_ok());
    }

    #[test]
    fn parse_wrong_prefix_fails() {
        let result = EvalId::parse("agent_01h455vb4pex5vsknk084sn02q");
        assert!(matches!(
            result,
            Err(InvalidEvalId::WrongPrefix {
                expected: "eval",
                ..
            })
        ));
    }

    #[test]
    fn parse_invalid_format_fails() {
        let result = EvalId::parse("not-a-valid-typeid");
        assert!(matches!(result, Err(InvalidEvalId::Parse(_))));
    }

    #[test]
    fn eval_ids_are_unique() {
        let id1 = EvalId::new();
        let id2 = EvalId::new();
        assert_ne!(id1, id2);
    }

    #[test]
    fn eval_id_can_be_used_as_hash_key() {
        use std::collections::HashSet;

        let mut set = HashSet::new();
        let id = EvalId::new();
        set.insert(id.clone());

        assert!(set.contains(&id));
    }

    #[test]
    fn display_format() {
        let id = EvalId::new();
        let s = id.to_string();
        assert!(s.starts_with("eval_"));
    }

    #[test]
    fn default_creates_new_id() {
        let id1 = EvalId::default();
        let id2 = EvalId::default();
        assert_ne!(id1, id2);
    }

    #[test]
    fn serialization_roundtrip() {
        let id = EvalId::new();
        let json = serde_json::to_string(&id).unwrap();
        let deserialized: EvalId = serde_json::from_str(&json).unwrap();
        assert_eq!(id, deserialized);
    }
}
