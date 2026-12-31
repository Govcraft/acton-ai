//! Project task identifier type using TypeID format.
//!
//! ProjectTaskId provides a human-readable, time-sortable, globally unique identifier
//! for a [task](crate::projects::work) of a project. Format: `project_task_01h455vb4pex5vsknk084sn02q`

use mti::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

/// A validated identifier of a project's task.
///
/// Uses TypeID format for human-readable, time-sortable, globally unique IDs.
/// Example: `project_task_01h455vb4pex5vsknk084sn02q`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ProjectTaskId(MagicTypeId);

/// Error returned when attempting to create an invalid project task ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidProjectTaskId {
    /// TypeID parsing failed
    Parse(String),
    /// Wrong prefix (expected "project_task")
    WrongPrefix {
        /// The expected prefix
        expected: &'static str,
        /// The actual prefix found
        actual: String,
    },
}

impl fmt::Display for InvalidProjectTaskId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "invalid project task ID: {e}"),
            Self::WrongPrefix { expected, actual } => {
                write!(f, "expected prefix '{expected}', got '{actual}'")
            }
        }
    }
}

impl std::error::Error for InvalidProjectTaskId {}

impl ProjectTaskId {
    /// The TypeID prefix for project task identifiers.
    pub const PREFIX: &'static str = "project_task";

    /// Creates a new project task ID with a fresh UUIDv7 (time-sortable).
    #[must_use]
    pub fn new() -> Self {
        Self(Self::PREFIX.create_type_id::<V7>())
    }

    /// Parses a project task ID from a string, validating the prefix.
    ///
    /// # Arguments
    ///
    /// * `s` - The string to parse
    ///
    /// # Returns
    ///
    /// A valid `ProjectTaskId` if the string is a valid TypeID with the "project_task" prefix.
    ///
    /// # Errors
    ///
    /// Returns `InvalidProjectTaskId::Parse` if the string is not a valid TypeID format.
    /// Returns `InvalidProjectTaskId::WrongPrefix` if the TypeID has a different prefix.
    pub fn parse(s: &str) -> Result<Self, InvalidProjectTaskId> {
        let id =
            MagicTypeId::from_str(s).map_err(|e| InvalidProjectTaskId::Parse(e.to_string()))?;

        let prefix = id.prefix().as_str();
        if prefix != Self::PREFIX {
            return Err(InvalidProjectTaskId::WrongPrefix {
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

impl Default for ProjectTaskId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for ProjectTaskId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for ProjectTaskId {
    type Err = InvalidProjectTaskId;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl AsRef<MagicTypeId> for ProjectTaskId {
    fn as_ref(&self) -> &MagicTypeId {
        &self.0
    }
}

impl Serialize for ProjectTaskId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.0.to_string().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ProjectTaskId {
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
    fn new_creates_valid_project_task_id() {
        let id = ProjectTaskId::new();
        assert!(id.to_string().starts_with("project_task_"));
    }

    #[test]
    fn parse_valid_project_task_id() {
        let id_str = ProjectTaskId::new().to_string();
        let parsed = ProjectTaskId::parse(&id_str);
        assert!(parsed.is_ok());
    }

    #[test]
    fn parse_wrong_prefix_fails() {
        let result = ProjectTaskId::parse("agent_01h455vb4pex5vsknk084sn02q");
        assert!(matches!(
            result,
            Err(InvalidProjectTaskId::WrongPrefix {
                expected: "project_task",
                ..
            })
        ));
    }

    #[test]
    fn parse_invalid_format_fails() {
        let result = ProjectTaskId::parse("not-a-valid-typeid");
        assert!(matches!(result, Err(InvalidProjectTaskId::Parse(_))));
    }

    #[test]
    fn project_task_ids_are_unique() {
        let id1 = ProjectTaskId::new();
        let id2 = ProjectTaskId::new();
        assert_ne!(id1, id2);
    }

    #[test]
    fn project_task_id_can_be_used_as_hash_key() {
        use std::collections::HashSet;

        let mut set = HashSet::new();
        let id = ProjectTaskId::new();
        set.insert(id.clone());

        assert!(set.contains(&id));
    }

    #[test]
    fn display_format() {
        let id = ProjectTaskId::new();
        let s = id.to_string();
        assert!(s.starts_with("project_task_"));
    }

    #[test]
    fn default_creates_new_id() {
        let id1 = ProjectTaskId::default();
        let id2 = ProjectTaskId::default();
        assert_ne!(id1, id2);
    }

    #[test]
    fn serialization_roundtrip() {
        let id = ProjectTaskId::new();
        let json = serde_json::to_string(&id).unwrap();
        let deserialized: ProjectTaskId = serde_json::from_str(&json).unwrap();
        assert_eq!(id, deserialized);
    }
}
