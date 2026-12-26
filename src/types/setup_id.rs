//! Setup identifier type using TypeID format.
//!
//! A *setup* is everything that shapes what a model is asked and may do in
//! a run: the model and where it is served, the system prompt, the tools it
//! is offered, the sampling settings, the limits and the safety switches.
//! Two runs with the same setup have the same `SetupId`, and a run with
//! anything changed has another, so the id answers "was this the same
//! configuration?" without comparing the configurations.
//!
//! Every other id in the crate names one thing that happened and is made
//! from the time, with a UUIDv7. This one names a description, so it is
//! made from the description, with a UUIDv5: the same bytes give the same
//! id on any machine.
//!
//! Format: `setup_2x4y6z8a0b1c2d3e4f5g6h7j8k`

use mti::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

/// What a description is prefixed with before it is hashed. Changing how a
/// setup is described changes this, so ids made from the old description
/// never pass for ids made from the new one.
const DESCRIPTION_HEADER: &[u8] = b"acton-ai setup v1\n";

/// A validated identifier for one setup.
///
/// Uses TypeID format over a name-based UUID (version 5). Unlike the
/// crate's other ids it does not sort by time: it is the same for the same
/// description, whenever it is made.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SetupId(MagicTypeId);

/// Error returned when attempting to create an invalid setup ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidSetupId {
    /// TypeID parsing failed
    Parse(String),
    /// Wrong prefix (expected "setup")
    WrongPrefix {
        /// The expected prefix
        expected: &'static str,
        /// The actual prefix found
        actual: String,
    },
}

impl fmt::Display for InvalidSetupId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "invalid setup ID: {e}"),
            Self::WrongPrefix { expected, actual } => {
                write!(f, "expected prefix '{expected}', got '{actual}'")
            }
        }
    }
}

impl std::error::Error for InvalidSetupId {}

impl SetupId {
    /// The TypeID prefix for setup identifiers.
    pub const PREFIX: &'static str = "setup";

    /// The id of the setup that `description` describes.
    ///
    /// The description is the caller's: any bytes that say everything the
    /// setup consists of, in a fixed order. The id is the UUIDv5 of those
    /// bytes in the URL namespace, behind a header that names this crate
    /// and the version of the scheme.
    ///
    /// Leave credentials out of the description, and anything derived from
    /// one. An id is shown on screens and kept in files.
    #[must_use]
    pub fn of(description: &[u8]) -> Self {
        let mut name = Vec::with_capacity(DESCRIPTION_HEADER.len() + description.len());
        name.extend_from_slice(DESCRIPTION_HEADER);
        name.extend_from_slice(description);
        Self(Self::PREFIX.create_type_id_v5(NamespaceId::URL, &name))
    }

    /// Parses a setup ID from a string, validating the prefix.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidSetupId::Parse`] if the string is not a valid
    /// TypeID, and [`InvalidSetupId::WrongPrefix`] if it carries a
    /// different prefix.
    pub fn parse(s: &str) -> Result<Self, InvalidSetupId> {
        let id = MagicTypeId::from_str(s).map_err(|e| InvalidSetupId::Parse(e.to_string()))?;

        let prefix = id.prefix().as_str();
        if prefix != Self::PREFIX {
            return Err(InvalidSetupId::WrongPrefix {
                expected: Self::PREFIX,
                actual: prefix.to_string(),
            });
        }

        Ok(Self(id))
    }

    /// The last characters of the id, for a place too narrow for all of
    /// it. Every character of a name-based id comes from the hash, so the
    /// end tells two setups apart as well as the start does.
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

impl fmt::Display for SetupId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for SetupId {
    type Err = InvalidSetupId;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl AsRef<MagicTypeId> for SetupId {
    fn as_ref(&self) -> &MagicTypeId {
        &self.0
    }
}

impl Serialize for SetupId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.0.to_string().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for SetupId {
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
    fn the_same_description_gives_the_same_id() {
        let first = SetupId::of(b"model=sonnet\ntools=read_file\n");
        let again = SetupId::of(b"model=sonnet\ntools=read_file\n");
        assert_eq!(first, again);
        assert!(first.to_string().starts_with("setup_"));
    }

    #[test]
    fn the_id_does_not_depend_on_when_or_where_it_is_made() {
        // Fixed for good: a change here would give every setup a new id.
        assert_eq!(
            SetupId::of(b"model=sonnet\n").to_string(),
            "setup_4yctm7dkwra53rjf4j5rtbpvdw"
        );
        let uuid = SetupId::of(b"model=sonnet\n").inner().suffix().to_uuid();
        assert_eq!(uuid.get_version_num(), 5, "a name-based id");
    }

    #[test]
    fn any_change_to_the_description_gives_another_id() {
        let base = SetupId::of(b"model=sonnet\n");
        assert_ne!(base, SetupId::of(b"model=opus\n"));
        assert_ne!(base, SetupId::of(b"model=sonnet\n "));
        assert_ne!(base, SetupId::of(b""));
    }

    #[test]
    fn the_short_form_is_the_end_of_the_id() {
        let id = SetupId::of(b"model=sonnet\n");
        let short = id.short();
        assert_eq!(short.len(), SetupId::SHORT);
        assert!(id.to_string().ends_with(&short));
    }

    #[test]
    fn parse_round_trips_and_checks_the_prefix() {
        let id = SetupId::of(b"x");
        assert_eq!(SetupId::parse(&id.to_string()), Ok(id));
        assert!(matches!(
            SetupId::parse("turn_01h455vb4pex5vsknk084sn02q"),
            Err(InvalidSetupId::WrongPrefix {
                expected: "setup",
                ..
            })
        ));
        assert!(matches!(
            SetupId::parse("not-a-valid-typeid"),
            Err(InvalidSetupId::Parse(_))
        ));
    }

    #[test]
    fn serialization_roundtrip() {
        let id = SetupId::of(b"x");
        let json = serde_json::to_string(&id).expect("an id serializes");
        let read: SetupId = serde_json::from_str(&json).expect("and reads back");
        assert_eq!(id, read);
    }
}
