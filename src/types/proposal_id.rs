//! Identifier of one proposal a model made to change a setting, in TypeID
//! format.
//!
//! `ProposalId` names a proposal from the moment a person is asked about
//! it until they have answered. Format: `setprop_01h455vb4pex5vsknk084sn02q`

use mti::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

/// A validated identifier of one proposal to change a setting.
///
/// Uses TypeID format for human-readable, time-sortable, globally unique IDs.
/// Example: `setprop_01h455vb4pex5vsknk084sn02q`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ProposalId(MagicTypeId);

/// Error returned when attempting to create an invalid proposal ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidProposalId {
    /// TypeID parsing failed
    Parse(String),
    /// Wrong prefix (expected "setprop")
    WrongPrefix {
        /// The expected prefix
        expected: &'static str,
        /// The actual prefix found
        actual: String,
    },
}

impl fmt::Display for InvalidProposalId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "invalid proposal ID: {e}"),
            Self::WrongPrefix { expected, actual } => {
                write!(f, "expected prefix '{expected}', got '{actual}'")
            }
        }
    }
}

impl std::error::Error for InvalidProposalId {}

impl ProposalId {
    /// The TypeID prefix for proposal IDs.
    pub const PREFIX: &'static str = "setprop";

    /// Creates a new proposal ID with a fresh UUIDv7 (time-sortable).
    #[must_use]
    pub fn new() -> Self {
        Self(Self::PREFIX.create_type_id::<V7>())
    }

    /// Parses a proposal ID from a string, validating the prefix.
    ///
    /// # Arguments
    ///
    /// * `s` - The string to parse
    ///
    /// # Returns
    ///
    /// A valid `ProposalId` if the string is a valid TypeID with the "setprop" prefix.
    ///
    /// # Errors
    ///
    /// Returns `InvalidProposalId::Parse` if the string is not a valid TypeID format.
    /// Returns `InvalidProposalId::WrongPrefix` if the TypeID has a different prefix.
    pub fn parse(s: &str) -> Result<Self, InvalidProposalId> {
        let id = MagicTypeId::from_str(s).map_err(|e| InvalidProposalId::Parse(e.to_string()))?;

        let prefix = id.prefix().as_str();
        if prefix != Self::PREFIX {
            return Err(InvalidProposalId::WrongPrefix {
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

impl Default for ProposalId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for ProposalId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for ProposalId {
    type Err = InvalidProposalId;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl AsRef<MagicTypeId> for ProposalId {
    fn as_ref(&self) -> &MagicTypeId {
        &self.0
    }
}

impl Serialize for ProposalId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.0.to_string().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ProposalId {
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
    fn new_creates_valid_proposal_id() {
        let id = ProposalId::new();
        assert!(id.to_string().starts_with("setprop_"));
    }

    #[test]
    fn parse_valid_proposal_id() {
        let id_str = ProposalId::new().to_string();
        let parsed = ProposalId::parse(&id_str);
        assert!(parsed.is_ok());
    }

    #[test]
    fn parse_wrong_prefix_fails() {
        let result = ProposalId::parse("agent_01h455vb4pex5vsknk084sn02q");
        assert!(matches!(
            result,
            Err(InvalidProposalId::WrongPrefix {
                expected: "setprop",
                ..
            })
        ));
    }

    #[test]
    fn parse_invalid_format_fails() {
        let result = ProposalId::parse("not-a-valid-typeid");
        assert!(matches!(result, Err(InvalidProposalId::Parse(_))));
    }

    #[test]
    fn proposal_ids_are_unique() {
        let id1 = ProposalId::new();
        let id2 = ProposalId::new();
        assert_ne!(id1, id2);
    }

    #[test]
    fn proposal_id_can_be_used_as_hash_key() {
        use std::collections::HashSet;

        let mut set = HashSet::new();
        let id = ProposalId::new();
        set.insert(id.clone());

        assert!(set.contains(&id));
    }

    #[test]
    fn display_format() {
        let id = ProposalId::new();
        let s = id.to_string();
        assert!(s.starts_with("setprop_"));
    }

    #[test]
    fn another_id_is_not_a_proposal_id() {
        let fact = crate::types::MemoryId::new().to_string();
        assert!(matches!(
            ProposalId::parse(&fact),
            Err(InvalidProposalId::WrongPrefix { actual, .. }) if actual == "mem"
        ));
    }

    #[test]
    fn default_creates_new_id() {
        let id1 = ProposalId::default();
        let id2 = ProposalId::default();
        assert_ne!(id1, id2);
    }

    #[test]
    fn serialization_roundtrip() {
        let id = ProposalId::new();
        let json = serde_json::to_string(&id).unwrap();
        let deserialized: ProposalId = serde_json::from_str(&json).unwrap();
        assert_eq!(id, deserialized);
    }
}
