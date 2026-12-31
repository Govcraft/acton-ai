//! The agents that were found, as a front end shows them.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::file::{AgentFile, AgentFileError};
use crate::agreements::FileShown;
use crate::instructions::{LeftOutReason, Standing};

/// Whose an agent is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum AgentSource {
    /// The person's own, who can use it in every project.
    Own,
    /// The project's, and so written by whoever wrote the project.
    Project,
}

/// An agent, with the file it is from.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct FoundAgent {
    /// Who it is.
    pub agent: AgentFile,
    /// Whose it is.
    pub source: AgentSource,
    /// Its file, for an answer about it and for a change to it.
    pub shown: FileShown,
    /// All of the file's text.
    pub text: Arc<str>,
    /// Where it stands with the person. Only one that is
    /// [in force](Standing::in_force) may be used.
    pub standing: Standing,
}

impl FoundAgent {
    /// Whether its file says something else by now than `kept`, the agent as
    /// a chat took it. A chat goes on as it was until the person takes the
    /// new version, which is one
    /// [choice](crate::config::conversation::ConversationChoice::agent) more.
    #[must_use]
    pub fn differs_from(&self, kept: &AgentFile) -> bool {
        let now = AgentFile {
            // They mean nothing, and a chat does not keep them.
            unknown: Vec::new(),
            ..self.agent.clone()
        };
        *kept != now
    }
}

/// A file in one of the folders that no agent came of.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct AgentProblem {
    /// Whose it is.
    pub source: AgentSource,
    /// Where it is.
    pub path: PathBuf,
    /// What is wrong with it.
    pub why: WhyNoAgent,
    /// The file and its text, when it could be read, so that the person can
    /// put it right.
    pub read: Option<(FileShown, Arc<str>)>,
}

/// Why no agent came of a file.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WhyNoAgent {
    /// It was not read.
    LeftOut(LeftOutReason),
    /// It is not an agent's file.
    NotAnAgent(AgentFileError),
    /// There is an agent of its name, which has it.
    NameTaken {
        /// The file of the one that has the name.
        by: PathBuf,
    },
    /// The folder at this path holds more files than are looked at.
    TooMany {
        /// How many of them were.
        looked_at: usize,
    },
}

impl fmt::Display for WhyNoAgent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LeftOut(reason) => reason.fmt(f),
            Self::NotAnAgent(error) => error.fmt(f),
            Self::NameTaken { by } => write!(f, "{} has the same name", by.display()),
            Self::TooMany { looked_at } => {
                write!(f, "only {looked_at} of its files were looked at")
            }
        }
    }
}

/// The agents there are, and the files that are none.
///
/// Of two with one name the first has it: the person's own before the
/// project's, and in a project the one closest to the folder worked in.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AgentList {
    pub(super) agents: Vec<FoundAgent>,
    pub(super) problems: Vec<AgentProblem>,
    /// Those whose name another has. Each is among the problems too.
    pub(super) hidden: Vec<FoundAgent>,
}

impl AgentList {
    /// The agent `name`, when it may be used.
    ///
    /// One of the project's that waits for the person's word is not returned.
    /// It is in [`waiting`](Self::waiting).
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&FoundAgent> {
        self.usable().find(|found| found.agent.name == name)
    }

    /// Every agent there is, used or not, in the order they got their names.
    pub fn iter(&self) -> impl Iterator<Item = &FoundAgent> {
        self.agents.iter()
    }

    /// Those that may be used.
    pub fn usable(&self) -> impl Iterator<Item = &FoundAgent> {
        self.agents.iter().filter(|found| found.standing.in_force())
    }

    /// The agent that has the name of `kept` by now, when it
    /// [differs](FoundAgent::differs_from) from what a chat took. It need not
    /// be usable: a project's waits for the person's word again once its file
    /// has changed.
    #[must_use]
    pub fn changed_since(&self, kept: &AgentFile) -> Option<&FoundAgent> {
        let mut agents = self.iter();
        let now = agents.find(|found| found.agent.name == kept.name);
        now.filter(|now| now.differs_from(kept))
    }

    /// Those of the project that the person is still to be asked about.
    pub fn waiting(&self) -> impl Iterator<Item = &FoundAgent> {
        self.agents.iter().filter(|found| found.standing.asks())
    }

    /// Every agent, also one whose name another has.
    pub(super) fn all(&self) -> impl Iterator<Item = &FoundAgent> {
        self.agents.iter().chain(&self.hidden)
    }

    /// The files that no agent came of.
    #[must_use]
    pub fn problems(&self) -> &[AgentProblem] {
        &self.problems
    }

    pub(super) fn take(&mut self, found: FoundAgent) {
        let has_it = self
            .agents
            .iter()
            .find(|a| a.agent.name == found.agent.name);
        match has_it {
            None => self.agents.push(found),
            Some(has_it) => {
                let by = has_it.shown.path.clone();
                self.problems.push(AgentProblem {
                    source: found.source,
                    path: found.shown.path.clone(),
                    why: WhyNoAgent::NameTaken { by },
                    read: Some((found.shown.clone(), Arc::clone(&found.text))),
                });
                self.hidden.push(found);
            }
        }
    }
}
