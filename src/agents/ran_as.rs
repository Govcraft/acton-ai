//! Which agent, and which version of it.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use super::{AgentFile, AgentSource, FoundAgent};
use crate::types::AgentFileId;

/// Where an agent was taken from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AgentFrom {
    /// Whose it is.
    pub source: AgentSource,
    /// Its file.
    pub path: PathBuf,
}

/// An agent to run a conversation as, with the file it is from when it is
/// from one.
///
/// It is made from a [`FoundAgent`], which has a file, or from an
/// [`AgentFile`] alone, for an agent that code made.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ChosenAgent {
    /// Who it is.
    pub agent: AgentFile,
    /// Where it was taken from, for the record of what it answers.
    pub from: Option<AgentFrom>,
}

impl From<AgentFile> for ChosenAgent {
    fn from(agent: AgentFile) -> Self {
        Self { agent, from: None }
    }
}

impl From<&AgentFile> for ChosenAgent {
    fn from(agent: &AgentFile) -> Self {
        agent.clone().into()
    }
}

impl From<&FoundAgent> for ChosenAgent {
    fn from(found: &FoundAgent) -> Self {
        Self {
            agent: found.agent.clone(),
            from: Some(AgentFrom {
                source: found.source,
                path: found.shown.path.clone(),
            }),
        }
    }
}

/// The agent that a turn ran as, as the turn's record has it under
/// `meta.agent`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RanAs {
    /// What it is called.
    pub name: String,
    /// Which version of it: made of all that its file says, so the same file
    /// has the same one everywhere.
    pub id: AgentFileId,
    /// Where it was taken from. `None` for an agent that code made, and for
    /// a chat that took its agent before this was kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<AgentFrom>,
}

impl RanAs {
    /// `agent`, taken from there.
    #[must_use]
    pub fn new(agent: &AgentFile, from: Option<AgentFrom>) -> Self {
        Self {
            name: agent.name.clone(),
            id: agent.id(),
            from,
        }
    }

    /// The agent of the turn whose record says this of it under `meta`.
    pub(crate) fn of_meta(meta: &serde_json::Value) -> Option<Self> {
        Self::deserialize(meta.get("agent")?).ok()
    }

    /// The same without where it was taken from, for a file that is shared.
    pub(crate) fn without_its_place(self) -> Self {
        Self { from: None, ..self }
    }
}
