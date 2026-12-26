//! Identifier of one change to the settings that waits for a person's
//! word, in TypeID format.
//!
//! `SettingsTicket` names a change the configuration keeper is holding
//! until a person confirms it. Format: `setchg_01h455vb4pex5vsknk084sn02q`

use mti::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

/// A validated identifier of one change to the settings that is held.
///
/// Uses TypeID format for human-readable, time-sortable, globally unique IDs.
/// Example: `setchg_01h455vb4pex5vsknk084sn02q`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SettingsTicket(MagicTypeId);

/// Error returned when attempting to create an invalid settings ticket.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidSettingsTicket {
    /// TypeID parsing failed
    Parse(String),
    /// Wrong prefix (expected "setchg")
    WrongPrefix {
        /// The expected prefix
        expected: &'static str,
        /// The actual prefix found
        actual: String,
    },
}

impl fmt::Display for InvalidSettingsTicket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "invalid settings ticket: {e}"),
            Self::WrongPrefix { expected, actual } => {
                write!(f, "expected prefix '{expected}', got '{actual}'")
            }
        }
    }
}

impl std::error::Error for InvalidSettingsTicket {}

impl SettingsTicket {
    /// The TypeID prefix for settings tickets.
    pub const PREFIX: &'static str = "setchg";

    /// Creates a new settings ticket with a fresh UUIDv7 (time-sortable).
    #[must_use]
    pub fn new() -> Self {
        Self(Self::PREFIX.create_type_id::<V7>())
    }

    /// Parses a settings ticket from a string, validating the prefix.
    ///
    /// # Arguments
    ///
    /// * `s` - The string to parse
    ///
    /// # Returns
    ///
    /// A valid `SettingsTicket` if the string is a valid TypeID with the "setchg" prefix.
    ///
    /// # Errors
    ///
    /// Returns `InvalidSettingsTicket::Parse` if the string is not a valid TypeID format.
    /// Returns `InvalidSettingsTicket::WrongPrefix` if the TypeID has a different prefix.
    pub fn parse(s: &str) -> Result<Self, InvalidSettingsTicket> {
        let id =
            MagicTypeId::from_str(s).map_err(|e| InvalidSettingsTicket::Parse(e.to_string()))?;

        let prefix = id.prefix().as_str();
        if prefix != Self::PREFIX {
            return Err(InvalidSettingsTicket::WrongPrefix {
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

impl Default for SettingsTicket {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for SettingsTicket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for SettingsTicket {
    type Err = InvalidSettingsTicket;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl AsRef<MagicTypeId> for SettingsTicket {
    fn as_ref(&self) -> &MagicTypeId {
        &self.0
    }
}

impl Serialize for SettingsTicket {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.0.to_string().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for SettingsTicket {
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
    fn new_creates_valid_settings_ticket() {
        let id = SettingsTicket::new();
        assert!(id.to_string().starts_with("setchg_"));
    }

    #[test]
    fn parse_valid_settings_ticket() {
        let id_str = SettingsTicket::new().to_string();
        let parsed = SettingsTicket::parse(&id_str);
        assert!(parsed.is_ok());
    }

    #[test]
    fn parse_wrong_prefix_fails() {
        let result = SettingsTicket::parse("agent_01h455vb4pex5vsknk084sn02q");
        assert!(matches!(
            result,
            Err(InvalidSettingsTicket::WrongPrefix {
                expected: "setchg",
                ..
            })
        ));
    }

    #[test]
    fn parse_invalid_format_fails() {
        let result = SettingsTicket::parse("not-a-valid-typeid");
        assert!(matches!(result, Err(InvalidSettingsTicket::Parse(_))));
    }

    #[test]
    fn settings_tickets_are_unique() {
        let id1 = SettingsTicket::new();
        let id2 = SettingsTicket::new();
        assert_ne!(id1, id2);
    }

    #[test]
    fn settings_ticket_can_be_used_as_hash_key() {
        use std::collections::HashSet;

        let mut set = HashSet::new();
        let id = SettingsTicket::new();
        set.insert(id.clone());

        assert!(set.contains(&id));
    }

    #[test]
    fn display_format() {
        let id = SettingsTicket::new();
        let s = id.to_string();
        assert!(s.starts_with("setchg_"));
    }

    #[test]
    fn another_id_is_not_a_settings_ticket() {
        let fact = crate::types::MemoryId::new().to_string();
        assert!(matches!(
            SettingsTicket::parse(&fact),
            Err(InvalidSettingsTicket::WrongPrefix { actual, .. }) if actual == "mem"
        ));
    }

    #[test]
    fn default_creates_new_id() {
        let id1 = SettingsTicket::default();
        let id2 = SettingsTicket::default();
        assert_ne!(id1, id2);
    }

    #[test]
    fn serialization_roundtrip() {
        let id = SettingsTicket::new();
        let json = serde_json::to_string(&id).unwrap();
        let deserialized: SettingsTicket = serde_json::from_str(&json).unwrap();
        assert_eq!(id, deserialized);
    }
}
