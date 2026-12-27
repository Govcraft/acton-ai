//! Agent Skills module.
//!
//! This module provides integration with the `agent-skills` crate for loading
//! and managing reusable agent behaviors defined via YAML frontmatter + markdown.
//!
//! ## Usage
//!
//! ```rust,ignore
//! use acton_ai::skills::SkillRegistry;
//! use std::path::Path;
//!
//! // Load skills from a directory
//! let registry = SkillRegistry::from_paths(&[Path::new("./skills")]).await?;
//!
//! // List available skills
//! for skill in registry.list() {
//!     println!("Skill: {} - {}", skill.name, skill.description);
//! }
//!
//! // Get a skill by name
//! if let Some(skill) = registry.get("code-review") {
//!     println!("Instructions: {}", skill.instructions());
//! }
//! ```
//!
//! A person starts one by its name. [`SkillRegistry::offered`] has those
//! that complete what they are typing, and [`SkillRegistry::starts`] says
//! what their line does:
//!
//! ```rust,ignore
//! let typed = "/release-notes since v0.43";
//! // Whether the application has a command of its own by this name.
//! let is_command = |name: &str| name == "clear";
//! match registry.starts(typed, is_command) {
//!     Some(Starts::Skill(started)) => {
//!         let question = Question::new(typed).with_skill(started);
//!         chat.ask(Submit::new(question)).await?;
//!     }
//!     // A skill of the project, which the person is shown first.
//!     Some(Starts::Asks(theirs)) => ask_about(theirs),
//!     _ => {}
//! }
//! ```

mod folders;
mod heard;
mod keeper;
mod offered;
mod registry;
mod started;
mod told;
mod types;

pub(crate) use folders::{linked_in, own_folder};
pub use folders::{ProjectSkill, SkillFolders, SkillSource};
pub(crate) use keeper::Skills;
pub use keeper::{SkillChanges, SkillsChanged};
pub use offered::{OfferedSkill, Starts};
pub use registry::SkillRegistry;
pub use started::{called, Called, StartedSkill};
pub(crate) use told::skills_noted;
pub use told::SkillsTold;
pub use types::{LoadedSkill, SkillInfo, SkillsError, SkippedSkill};
