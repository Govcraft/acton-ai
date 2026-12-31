//! Agent file identifier type using TypeID format.
//!
//! An [agent](crate::agents) is a file that somebody edits. An
//! `AgentFileId` names one version of it: the same settings and
//! instructions give the same id on any machine, wherever the file is, and
//! any change to them gives another. So the record of an answer says which
//! version gave it.
//!
//! Like [`SetupId`](super::SetupId) it is made from what it names, with a
//! UUIDv5.
//!
//! Format: `agent_file_2x4y6z8a0b1c2d3e4f5g6h7j8k`

use mti::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

/// What a description is prefixed with before it is hashed. Changing how an
/// agent is described changes this.
const DESCRIPTION_HEADER: &[u8] = b"acton-ai agent v1\n";

/// A validated identifier for one version of an agent.
///
/// Uses TypeID format over a name-based UUID (version 5), so it does not sort
/// by time.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AgentFileId(MagicTypeId);

/// Error returned when attempting to create an invalid agent file ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidAgentFileId {
    /// TypeID parsing failed
    Parse(String),
    /// Wrong prefix (expected "agent_file")
    WrongPrefix {
        /// The expected prefix
        expected: &'static str,
        /// The actual prefix found
        actual: String,
    },
}

impl fmt::Display for InvalidAgentFileId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "invalid agent file ID: {e}"),
            Self::WrongPrefix { expected, actual } => {
                write!(f, "expected prefix '{expected}', got '{actual}'")
            }
        }
    }
}

impl std::error::Error for InvalidAgentFileId {}

impl AgentFileId {
    /// The TypeID prefix for agent file identifiers.
    pub const PREFIX: &'static str = "agent_file";

    /// The id of the agent that `description` describes: any bytes that say
    /// everything it consists of, in a fixed order.
    /// [`AgentFile::id`](crate::agents::AgentFile::id) makes them.
    #[must_use]
    pub(crate) fn of(description: &[u8]) -> Self {
        let mut name = Vec::with_capacity(DESCRIPTION_HEADER.len() + description.len());
        name.extend_from_slice(DESCRIPTION_HEADER);
        name.extend_from_slice(description);
        Self(Self::PREFIX.create_type_id_v5(NamespaceId::URL, &name))
    }

    /// Parses an agent file ID from a string, validating the prefix.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidAgentFileId::Parse`] if the string is not a valid
    /// TypeID, and [`InvalidAgentFileId::WrongPrefix`] if it carries a
    /// different prefix.
    pub fn parse(s: &str) -> Result<Self, InvalidAgentFileId> {
        let id = MagicTypeId::from_str(s).map_err(|e| InvalidAgentFileId::Parse(e.to_string()))?;

        let prefix = id.prefix().as_str();
        if prefix != Self::PREFIX {
            return Err(InvalidAgentFileId::WrongPrefix {
                expected: Self::PREFIX,
                actual: prefix.to_string(),
            });
        }

        Ok(Self(id))
    }

    /// The last characters of the id, for a place too narrow for all of
    /// it. Every character of a name-based id comes from the hash, so the
    /// end tells two versions apart as well as the start does.
    #[must_use]
    pub fn short(&self) -> String {
        let id = self.0.to_string();
        let tail = id.len().saturating_sub(Self::SHORT);
        id.get(tail..).unwrap_or(&id).to_string()
    }

    /// How many characters [`short`](Self::short) keeps.
    pub const SHORT: usize = 6;

    /// Returns a reference to the underlying `MagicTypeId`.
    #[must_use]
    pub fn inner(&self) -> &MagicTypeId {
        &self.0
    }
}

impl fmt::Display for AgentFileId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for AgentFileId {
    type Err = InvalidAgentFileId;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl AsRef<MagicTypeId> for AgentFileId {
    fn as_ref(&self) -> &MagicTypeId {
        &self.0
    }
}

impl Serialize for AgentFileId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.0.to_string().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for AgentFileId {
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
    fn the_id_is_made_of_the_description_alone() {
        let id = AgentFileId::of(b"x");
        assert_eq!(id, AgentFileId::of(b"x"));
        assert_ne!(id, AgentFileId::of(b"y"));
        assert_eq!(id.inner().suffix().to_uuid().get_version_num(), 5);
        assert!(id.to_string().ends_with(&id.short()));
    }

    #[test]
    fn it_reads_back_and_another_kind_of_id_does_not() {
        let id = AgentFileId::of(b"x");
        let json = serde_json::to_string(&id).expect("an id serializes");
        assert!(json.starts_with("\"agent_file_"));
        let read: AgentFileId = serde_json::from_str(&json).expect("and reads back");
        assert_eq!(id, read);
        assert!(matches!(
            AgentFileId::parse("turn_01h455vb4pex5vsknk084sn02q"),
            Err(InvalidAgentFileId::WrongPrefix { .. })
        ));
        assert!(matches!(
            AgentFileId::parse("not-a-valid-typeid"),
            Err(InvalidAgentFileId::Parse(_))
        ));
    }
}
