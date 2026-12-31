//! Agents that a person and a project keep in files.
//!
//! An agent has a name, a line that says what it is good at, a provider with
//! a model of its own, the tools it may use, and its instructions. It is one
//! Markdown file:
//!
//! ```markdown
//! ---
//! name: reviewer
//! description: Looks for faults in a change. Never edits.
//! provider: chatgpt/gpt-6-luna
//! effort: high
//! tools: [read_file, grep, glob]
//! ---
//! Read the change as if you had to maintain it. Name the line and the
//! input that breaks it.
//! ```
//!
//! A person's own are in `~/.agents/agents`, and a project's in
//! `.agents/agents`, from the folder worked in up to the root of its
//! checkout. A project's agents were written by whoever wrote the project:
//! each waits until the person has seen its text and said yes.
//!
//! [`AgentKeeper`] is the actor that reads the files and changes them for a
//! front end, so that nobody needs another editor. A form fills itself from
//! an [`AgentFile`] and saves with [`AgentFile::written_into`], which leaves
//! comments and settings it doesn't know as they are. A person who changes
//! the text itself saves that. Neither overwrites what changed in the
//! meantime.
//!
//! This module says who the agents are and runs none of them. An
//! [`Agent`](crate::agent::Agent) is another thing: an actor that code starts
//! with a configuration of its own.

mod asked_as;
mod file;
mod folders;
mod keeper;
mod list;
mod ran_as;

pub(crate) use asked_as::{is_told, AskedAs};
pub use file::{is_name, AgentFile, AgentFileError, AgentFileErrorKind, Expects, NO_AGENT};
pub use folders::{own_folder, AgentChangeError, AgentFolders, SaveAgentTo};
pub use keeper::{
    AgentAnswerTaken, AgentKeeper, AgentRemoved, AgentSaved, AgentsChanged, AgentsLooked,
    AnswerAboutAgent, LookAtAgents, RemoveAgent, SaveAgent,
};
pub use list::{AgentList, AgentProblem, AgentSource, FoundAgent, WhyNoAgent};
pub(crate) use ran_as::if_known;
pub use ran_as::{AgentFrom, ChosenAgent, RanAs};
