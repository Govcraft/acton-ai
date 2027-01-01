//! Projects that a person keeps: a goal, the folders it is about, who works
//! on it, and which providers may see it.
//!
//! A project is one Markdown file in `~/.agents/projects`:
//!
//! ```markdown
//! ---
//! name: stats-lib 1.0
//! goal: Ship 1.0 with streaming percentiles by the end of January.
//! folders: [~/code/stats-lib]
//! team: [builder, reviewer]
//! providers: [local, chatgpt]
//! tasks_at_once: 3
//! budget_usd: 20
//! task_budget_usd: 2.50
//! ---
//! One change for each pull request. Never touch the public API without
//! asking me.
//! ```
//!
//! The files are the person's own and not part of a repository: a project
//! says where its text may be sent, and nobody else may say that. So the
//! file tools of a model change nothing there after a
//! [safe start](crate::facade::ActonAIBuilder::safe_start).
//!
//! [`ProjectKeeper`] is the actor that reads the files and changes them for a
//! front end, so that nobody needs another editor. A form fills itself from
//! a [`ProjectFile`] and saves with [`ProjectFile::written_into`], which
//! leaves comments and settings it doesn't know as they are. A person who
//! changes the text itself saves that. Neither overwrites what changed in the
//! meantime.
//!
//! This module says what the projects are and runs nothing. The checkout that
//! a folder is part of, by which chats and facts are told apart, is another
//! thing: [`crate::project::Project`].

mod file;
mod folder;
mod folders;
mod keeper;
pub mod work;

pub use file::{CheckCommands, ProjectFile, ProjectFileError, ProjectFileErrorKind, ProjectTakes};
pub use folder::{
    own_folder, FoundProject, ProjectChangeError, ProjectList, ProjectProblem, SaveProjectTo,
    WhyNoProject,
};
pub use folders::{FolderTrouble, FolderUnusable};
pub use keeper::{
    AgreeToChecks, ChecksAgreed, LookAtProjects, ProjectKeeper, ProjectRemoved, ProjectSaved,
    ProjectsChanged, ProjectsLooked, RemoveProject, SaveProject,
};
