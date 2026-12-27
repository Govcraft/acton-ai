//! What agents had to do with the figures of a turn's receipt.

use super::Cost;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

/// Whether the tokens and the cost of a [`Receipt`](super::Receipt) have in
/// them what agents used that worked for the turn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Agents {
    /// Nobody noted it, as in a chat that was saved before this was. The
    /// figures may be too small.
    #[default]
    NotSaid,
    /// None worked for the turn. The figures are whole.
    NoneWorked,
    /// Some did, and their share is in the figures, which are whole.
    Counted(Share),
    /// Some did, and what they used is not in the figures: the turn has no
    /// record that tells, or an agent was cut short and nobody knows what its
    /// last request used.
    LeftOut,
}

impl Agents {
    /// Whether nobody noted it.
    #[must_use]
    pub const fn is_not_said(&self) -> bool {
        matches!(self, Self::NotSaid)
    }
}

/// The part of a turn's figures that its agents used, with the agents that
/// those called in turn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Share {
    /// Tokens sent to their models, cached or not.
    pub input_tokens: u64,
    /// How many of those a prompt cache served.
    pub cached_tokens: u64,
    /// Tokens their models wrote.
    pub output_tokens: u64,
    /// What they cost.
    #[serde(default, skip_serializing_if = "Cost::is_not_shown")]
    pub cost: Cost,
}

/// Reads what a note says of it. What a later version wrote and this one does
/// not know reads as nothing said, and costs the note nothing else.
pub(super) fn known<'de, D: Deserializer<'de>>(from: D) -> Result<Agents, D::Error> {
    let said = Value::deserialize(from)?;
    Ok(serde_json::from_value(said).unwrap_or_default())
}
