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
//! A person starts one by its name, with [`called`] and [`StartedSkill`]:
//!
//! ```rust,ignore
//! let typed = "/release-notes since v0.43";
//! if let Some((call, skill)) = called(typed).and_then(|call| Some((call, registry.get(call.name)?))) {
//!     let started = StartedSkill::new(skill, call.arguments);
//!     chat.ask(Submit::new(Question::new(typed).with_skill(started))).await?;
//! }
//! ```

mod folders;
mod registry;
mod started;
mod types;

pub(crate) use folders::{linked_in, own_folder, Skills};
pub use folders::{ProjectSkill, SkillFolders, SkillSource};
pub use registry::SkillRegistry;
pub use started::{called, Called, StartedSkill};
pub use types::{LoadedSkill, SkillInfo, SkillsError, SkippedSkill};
