//! Change identifier type using TypeID format.
//!
//! A `ChangeId` names what a [worktree](crate::worktrees) changed as a
//! person looked at it: the files it started from and the files it had then.
//! The same change gives the same id, and one more edit gives another. So a
//! merge brings back what was looked at and nothing else.
//!
//! Like [`SetupId`](super::SetupId) it is made from what it names, with a
//! UUIDv5.
//!
//! Format: `change_2x4y6z8a0b1c2d3e4f5g6h7j8k`

use mti::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

/// What a description is prefixed with before it is hashed. Changing how a
/// change is described changes this.
const DESCRIPTION_HEADER: &[u8] = b"acton-ai change v1\n";

/// A validated identifier for what a worktree changed.
///
/// Uses TypeID format over a name-based UUID (version 5), so it does not sort
/// by time.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ChangeId(MagicTypeId);

/// Error returned when attempting to create an invalid change ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidChangeId {
    /// TypeID parsing failed
    Parse(String),
    /// Wrong prefix (expected "change")
    WrongPrefix {
        /// The expected prefix
        expected: &'static str,
        /// The actual prefix found
        actual: String,
    },
}

impl fmt::Display for InvalidChangeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "invalid change ID: {e}"),
            Self::WrongPrefix { expected, actual } => {
                write!(f, "expected prefix '{expected}', got '{actual}'")
            }
        }
    }
}

impl std::error::Error for InvalidChangeId {}

impl ChangeId {
    /// The TypeID prefix for change identifiers.
    pub const PREFIX: &'static str = "change";

    /// The id of the change that `description` describes: any bytes that say
    /// everything it consists of, in a fixed order.
    #[must_use]
    pub(crate) fn of(description: &[u8]) -> Self {
        let mut name = Vec::with_capacity(DESCRIPTION_HEADER.len() + description.len());
        name.extend_from_slice(DESCRIPTION_HEADER);
        name.extend_from_slice(description);
        Self(Self::PREFIX.create_type_id_v5(NamespaceId::URL, &name))
    }

    /// Parses a change ID from a string, validating the prefix.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidChangeId::Parse`] if the string is not a valid
    /// TypeID, and [`InvalidChangeId::WrongPrefix`] if it carries a
    /// different prefix.
    pub fn parse(s: &str) -> Result<Self, InvalidChangeId> {
        let id = MagicTypeId::from_str(s).map_err(|e| InvalidChangeId::Parse(e.to_string()))?;

        let prefix = id.prefix().as_str();
        if prefix != Self::PREFIX {
            return Err(InvalidChangeId::WrongPrefix {
                expected: Self::PREFIX,
                actual: prefix.to_string(),
            });
        }

        Ok(Self(id))
    }

    /// Returns a reference to the underlying `MagicTypeId`.
    #[must_use]
    pub fn inner(&self) -> &MagicTypeId {
        &self.0
    }
}

impl fmt::Display for ChangeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for ChangeId {
    type Err = InvalidChangeId;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl AsRef<MagicTypeId> for ChangeId {
    fn as_ref(&self) -> &MagicTypeId {
        &self.0
    }
}

impl Serialize for ChangeId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.0.to_string().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ChangeId {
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
        let id = ChangeId::of(b"x");
        assert_eq!(id, ChangeId::of(b"x"));
        assert_ne!(id, ChangeId::of(b"y"));
        assert_eq!(id.inner().suffix().to_uuid().get_version_num(), 5);
    }

    #[test]
    fn it_reads_back_and_another_kind_of_id_does_not() {
        let id = ChangeId::of(b"x");
        let json = serde_json::to_string(&id).expect("an id serializes");
        assert!(json.starts_with("\"change_"));
        let read: ChangeId = serde_json::from_str(&json).expect("and reads back");
        assert_eq!(id, read);
        assert!(matches!(
            ChangeId::parse("turn_01h455vb4pex5vsknk084sn02q"),
            Err(InvalidChangeId::WrongPrefix { .. })
        ));
        assert!(matches!(
            ChangeId::parse("not-a-valid-typeid"),
            Err(InvalidChangeId::Parse(_))
        ));
    }
}
