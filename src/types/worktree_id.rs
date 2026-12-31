//! Worktree identifier type using TypeID format.
//!
//! WorktreeId provides a human-readable, time-sortable, globally unique identifier
//! for a [worktree](crate::worktrees) made for an agent. Format: `worktree_01h455vb4pex5vsknk084sn02q`

use mti::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

/// A validated worktree identifier.
///
/// Uses TypeID format for human-readable, time-sortable, globally unique IDs.
/// Example: `worktree_01h455vb4pex5vsknk084sn02q`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct WorktreeId(MagicTypeId);

/// Error returned when attempting to create an invalid worktree ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidWorktreeId {
    /// TypeID parsing failed
    Parse(String),
    /// Wrong prefix (expected "worktree")
    WrongPrefix {
        /// The expected prefix
        expected: &'static str,
        /// The actual prefix found
        actual: String,
    },
}

impl fmt::Display for InvalidWorktreeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "invalid worktree ID: {e}"),
            Self::WrongPrefix { expected, actual } => {
                write!(f, "expected prefix '{expected}', got '{actual}'")
            }
        }
    }
}

impl std::error::Error for InvalidWorktreeId {}

impl WorktreeId {
    /// The TypeID prefix for worktree identifiers.
    pub const PREFIX: &'static str = "worktree";

    /// Creates a new worktree ID with a fresh UUIDv7 (time-sortable).
    #[must_use]
    pub fn new() -> Self {
        Self(Self::PREFIX.create_type_id::<V7>())
    }

    /// Parses a worktree ID from a string, validating the prefix.
    ///
    /// # Arguments
    ///
    /// * `s` - The string to parse
    ///
    /// # Returns
    ///
    /// A valid `WorktreeId` if the string is a valid TypeID with the "worktree" prefix.
    ///
    /// # Errors
    ///
    /// Returns `InvalidWorktreeId::Parse` if the string is not a valid TypeID format.
    /// Returns `InvalidWorktreeId::WrongPrefix` if the TypeID has a different prefix.
    pub fn parse(s: &str) -> Result<Self, InvalidWorktreeId> {
        let id = MagicTypeId::from_str(s).map_err(|e| InvalidWorktreeId::Parse(e.to_string()))?;

        let prefix = id.prefix().as_str();
        if prefix != Self::PREFIX {
            return Err(InvalidWorktreeId::WrongPrefix {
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

impl Default for WorktreeId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for WorktreeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for WorktreeId {
    type Err = InvalidWorktreeId;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl AsRef<MagicTypeId> for WorktreeId {
    fn as_ref(&self) -> &MagicTypeId {
        &self.0
    }
}

impl Serialize for WorktreeId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.0.to_string().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for WorktreeId {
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
    fn new_creates_valid_worktree_id() {
        let id = WorktreeId::new();
        assert!(id.to_string().starts_with("worktree_"));
    }

    #[test]
    fn parse_valid_worktree_id() {
        let id_str = WorktreeId::new().to_string();
        let parsed = WorktreeId::parse(&id_str);
        assert!(parsed.is_ok());
    }

    #[test]
    fn parse_wrong_prefix_fails() {
        let result = WorktreeId::parse("agent_01h455vb4pex5vsknk084sn02q");
        assert!(matches!(
            result,
            Err(InvalidWorktreeId::WrongPrefix {
                expected: "worktree",
                ..
            })
        ));
    }

    #[test]
    fn parse_invalid_format_fails() {
        let result = WorktreeId::parse("not-a-valid-typeid");
        assert!(matches!(result, Err(InvalidWorktreeId::Parse(_))));
    }

    #[test]
    fn worktree_ids_are_unique() {
        let id1 = WorktreeId::new();
        let id2 = WorktreeId::new();
        assert_ne!(id1, id2);
    }

    #[test]
    fn worktree_id_can_be_used_as_hash_key() {
        use std::collections::HashSet;

        let mut set = HashSet::new();
        let id = WorktreeId::new();
        set.insert(id.clone());

        assert!(set.contains(&id));
    }

    #[test]
    fn display_format() {
        let id = WorktreeId::new();
        let s = id.to_string();
        assert!(s.starts_with("worktree_"));
    }

    #[test]
    fn default_creates_new_id() {
        let id1 = WorktreeId::default();
        let id2 = WorktreeId::default();
        assert_ne!(id1, id2);
    }

    #[test]
    fn serialization_roundtrip() {
        let id = WorktreeId::new();
        let json = serde_json::to_string(&id).unwrap();
        let deserialized: WorktreeId = serde_json::from_str(&json).unwrap();
        assert_eq!(id, deserialized);
    }
}
