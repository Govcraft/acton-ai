//! Project visit identifier type using TypeID format.
//!
//! ProjectVisitId provides a human-readable, time-sortable, globally unique identifier
//! for one time that a program works on a project's tasks. Format: `project_visit_01h455vb4pex5vsknk084sn02q`

use mti::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

/// A validated identifier of one time that a program works on a project's tasks.
///
/// Uses TypeID format for human-readable, time-sortable, globally unique IDs.
/// Example: `project_visit_01h455vb4pex5vsknk084sn02q`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ProjectVisitId(MagicTypeId);

/// Error returned when attempting to create an invalid project visit ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidProjectVisitId {
    /// TypeID parsing failed
    Parse(String),
    /// Wrong prefix (expected "project_visit")
    WrongPrefix {
        /// The expected prefix
        expected: &'static str,
        /// The actual prefix found
        actual: String,
    },
}

impl fmt::Display for InvalidProjectVisitId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "invalid project visit ID: {e}"),
            Self::WrongPrefix { expected, actual } => {
                write!(f, "expected prefix '{expected}', got '{actual}'")
            }
        }
    }
}

impl std::error::Error for InvalidProjectVisitId {}

impl ProjectVisitId {
    /// The TypeID prefix for project visit identifiers.
    pub const PREFIX: &'static str = "project_visit";

    /// Creates a new project visit ID with a fresh UUIDv7 (time-sortable).
    #[must_use]
    pub fn new() -> Self {
        Self(Self::PREFIX.create_type_id::<V7>())
    }

    /// Parses a project visit ID from a string, validating the prefix.
    ///
    /// # Arguments
    ///
    /// * `s` - The string to parse
    ///
    /// # Returns
    ///
    /// A valid `ProjectVisitId` if the string is a valid TypeID with the "project_visit" prefix.
    ///
    /// # Errors
    ///
    /// Returns `InvalidProjectVisitId::Parse` if the string is not a valid TypeID format.
    /// Returns `InvalidProjectVisitId::WrongPrefix` if the TypeID has a different prefix.
    pub fn parse(s: &str) -> Result<Self, InvalidProjectVisitId> {
        let id =
            MagicTypeId::from_str(s).map_err(|e| InvalidProjectVisitId::Parse(e.to_string()))?;

        let prefix = id.prefix().as_str();
        if prefix != Self::PREFIX {
            return Err(InvalidProjectVisitId::WrongPrefix {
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

impl Default for ProjectVisitId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for ProjectVisitId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for ProjectVisitId {
    type Err = InvalidProjectVisitId;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl AsRef<MagicTypeId> for ProjectVisitId {
    fn as_ref(&self) -> &MagicTypeId {
        &self.0
    }
}

impl Serialize for ProjectVisitId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.0.to_string().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ProjectVisitId {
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
    fn new_creates_valid_project_visit_id() {
        let id = ProjectVisitId::new();
        assert!(id.to_string().starts_with("project_visit_"));
    }

    #[test]
    fn parse_valid_project_visit_id() {
        let id_str = ProjectVisitId::new().to_string();
        let parsed = ProjectVisitId::parse(&id_str);
        assert!(parsed.is_ok());
    }

    #[test]
    fn parse_wrong_prefix_fails() {
        let result = ProjectVisitId::parse("agent_01h455vb4pex5vsknk084sn02q");
        assert!(matches!(
            result,
            Err(InvalidProjectVisitId::WrongPrefix {
                expected: "project_visit",
                ..
            })
        ));
    }

    #[test]
    fn parse_invalid_format_fails() {
        let result = ProjectVisitId::parse("not-a-valid-typeid");
        assert!(matches!(result, Err(InvalidProjectVisitId::Parse(_))));
    }

    #[test]
    fn project_visit_ids_are_unique() {
        let id1 = ProjectVisitId::new();
        let id2 = ProjectVisitId::new();
        assert_ne!(id1, id2);
    }

    #[test]
    fn project_visit_id_can_be_used_as_hash_key() {
        use std::collections::HashSet;

        let mut set = HashSet::new();
        let id = ProjectVisitId::new();
        set.insert(id.clone());

        assert!(set.contains(&id));
    }

    #[test]
    fn display_format() {
        let id = ProjectVisitId::new();
        let s = id.to_string();
        assert!(s.starts_with("project_visit_"));
    }

    #[test]
    fn default_creates_new_id() {
        let id1 = ProjectVisitId::default();
        let id2 = ProjectVisitId::default();
        assert_ne!(id1, id2);
    }

    #[test]
    fn serialization_roundtrip() {
        let id = ProjectVisitId::new();
        let json = serde_json::to_string(&id).unwrap();
        let deserialized: ProjectVisitId = serde_json::from_str(&json).unwrap();
        assert_eq!(id, deserialized);
    }
}
