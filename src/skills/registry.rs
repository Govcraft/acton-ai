//! Skill registry for loading and managing skills.
//!
//! Wraps the `agent-skills` crate to provide skill loading and querying.

use super::folders::{ProjectSkill, SkillSource};
use super::types::{LoadedSkill, SkillInfo, SkillsError, SkippedSkill};
use agent_skills::Skill;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::agreements::{Answer, FileShown};
use crate::instructions::Standing;

/// Registry of loaded skills.
///
/// Provides methods to load skills from paths, list available skills,
/// and retrieve skills by name or trigger patterns.
#[derive(Clone, Debug, Default)]
pub struct SkillRegistry {
    /// Skills indexed by name
    skills: BTreeMap<String, LoadedSkill>,
    /// Which of them are the person's own.
    personal: BTreeSet<String>,
    /// The project's, whatever the person said about them. Those they
    /// agreed to are among the skills too.
    project: BTreeMap<String, ProjectSkill>,
    /// What was not loaded, and why.
    skipped: Vec<SkippedSkill>,
    /// Whether there was a skill in a list before this one.
    had_any: bool,
}

impl SkillRegistry {
    /// Creates a new empty skill registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Loads skills from the given paths.
    ///
    /// Paths can be directories (scanned recursively for .md files) or
    /// individual .md files.
    ///
    /// # Arguments
    ///
    /// * `paths` - Paths to skill files or directories
    ///
    /// # Returns
    ///
    /// A registry containing all successfully loaded skills.
    ///
    /// # Errors
    ///
    /// Returns an error if any path doesn't exist. A single skill that does
    /// not load doesn't prevent the others from loading: it is logged, and
    /// [`skipped`](Self::skipped) lists it.
    pub async fn from_paths(paths: &[&Path]) -> Result<Self, SkillsError> {
        let mut registry = Self::new();
        for path in paths {
            registry.load_path(path).await?;
        }
        Ok(registry)
    }

    /// Loads skills from those of the given paths that can be read.
    ///
    /// Like [`from_paths`](Self::from_paths), but a path that is missing or
    /// can't be read is passed over too, and listed in
    /// [`skipped`](Self::skipped).
    pub async fn from_readable_paths(paths: &[&Path]) -> Self {
        let mut registry = Self::new();
        for path in paths {
            if let Err(error) = registry.load_path(path).await {
                registry.skipped.push(SkippedSkill::new(*path, error));
            }
        }
        registry
    }

    /// The files and folders that were passed over, and why, in the order
    /// they were found.
    #[must_use]
    pub fn skipped(&self) -> &[SkippedSkill] {
        &self.skipped
    }

    /// Loads what is at one of the paths the registry was given.
    async fn load_path(&mut self, path: &Path) -> Result<(), SkillsError> {
        if !path.exists() {
            return Err(SkillsError::PathNotFound {
                path: path.to_path_buf(),
            });
        }
        if path.is_file() {
            self.load_or_skip(path).await;
        } else if path.is_dir() {
            self.load_skill_directory(path).await?;
        }
        Ok(())
    }

    /// Loads a single skill file, or notes why it could not be.
    async fn load_or_skip(&mut self, path: &Path) {
        if let Err(error) = self.load_skill_file(path).await {
            tracing::warn!(path = %path.display(), %error, "Failed to load skill");
            self.skipped.push(SkippedSkill::new(path, error));
        }
    }

    /// Loads a single skill file.
    async fn load_skill_file(&mut self, path: &Path) -> Result<(), SkillsError> {
        // Read the file content
        let content =
            tokio::fs::read_to_string(path)
                .await
                .map_err(|e| SkillsError::LoadFailed {
                    path: path.to_path_buf(),
                    reason: e.to_string(),
                })?;

        let loaded = parsed(&content, path)?;
        tracing::debug!(
            name = %loaded.info.name,
            description = %loaded.info.description,
            path = %path.display(),
            "skill loaded",
        );
        self.skills.insert(loaded.info.name.clone(), loaded);

        Ok(())
    }

    /// Recursively loads skills from a directory.
    ///
    /// Honors the `agent-skills` package convention: a directory containing a
    /// `SKILL.md` file IS a single skill package, with sibling `references/`,
    /// `scripts/`, and `assets/` directories treated as supporting material
    /// rather than additional skills. In that case only `SKILL.md` is loaded
    /// and recursion stops.
    ///
    /// For directories without a `SKILL.md` (e.g. a directory-of-skills layout
    /// like `~/.claude/skills/` or a flat collection of `.md` files), the
    /// scanner loads top-level `.md` files as bare skills and recurses into
    /// non-hidden subdirectories.
    async fn load_skill_directory(&mut self, dir: &Path) -> Result<(), SkillsError> {
        // Skill package: <dir>/SKILL.md present → load just that, don't recurse.
        let skill_md = dir.join("SKILL.md");
        if tokio::fs::metadata(&skill_md)
            .await
            .is_ok_and(|m| m.is_file())
        {
            self.load_or_skip(&skill_md).await;
            return Ok(());
        }

        let mut entries = tokio::fs::read_dir(dir)
            .await
            .map_err(|e| SkillsError::LoadFailed {
                path: dir.to_path_buf(),
                reason: e.to_string(),
            })?;

        while let Some(entry) = entries
            .next_entry()
            .await
            .map_err(|e| SkillsError::LoadFailed {
                path: dir.to_path_buf(),
                reason: e.to_string(),
            })?
        {
            let path = entry.path();

            if path.is_dir() {
                // Skip hidden directories
                if path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with('.'))
                {
                    continue;
                }
                // Use Box::pin for recursive async call
                if let Err(error) = Box::pin(self.load_skill_directory(&path)).await {
                    tracing::warn!(path = %path.display(), %error, "Failed to load skills");
                    self.skipped.push(SkippedSkill::new(path, error));
                }
            } else if path.extension().is_some_and(|ext| ext == "md") {
                self.load_or_skip(&path).await;
            }
        }

        Ok(())
    }

    /// Returns the number of loaded skills.
    #[must_use]
    pub fn len(&self) -> usize {
        self.skills.len()
    }

    /// Returns true if no skills are loaded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.skills.is_empty()
    }

    /// Lists all loaded skills (metadata only).
    #[must_use]
    pub fn list(&self) -> Vec<SkillInfo> {
        self.skills.values().map(|s| s.info.clone()).collect()
    }

    /// Gets a skill by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&LoadedSkill> {
        self.skills.get(name)
    }

    /// Gets skills that match the given trigger text.
    #[must_use]
    pub fn find_by_trigger(&self, text: &str) -> Vec<&LoadedSkill> {
        self.skills
            .values()
            .filter(|s| s.matches_trigger(text))
            .collect()
    }

    /// Gets all skills that are enabled by default.
    #[must_use]
    pub fn default_skills(&self) -> Vec<&LoadedSkill> {
        self.skills
            .values()
            .filter(|s| s.enabled_by_default)
            .collect()
    }

    /// Returns an iterator over all loaded skills.
    pub fn iter(&self) -> impl Iterator<Item = &LoadedSkill> {
        self.skills.values()
    }

    /// Adds a skill to the registry, in place of one with the same name.
    pub fn add(&mut self, skill: LoadedSkill) {
        self.remove(skill.name());
        self.skills.insert(skill.info.name.clone(), skill);
    }

    /// Removes a skill from the registry by name.
    pub fn remove(&mut self, name: &str) -> Option<LoadedSkill> {
        self.personal.remove(name);
        self.project.remove(name);
        self.skills.remove(name)
    }

    /// Where the skill of this name comes from, also when it still waits
    /// for the person's word.
    #[must_use]
    pub fn source(&self, name: &str) -> Option<SkillSource> {
        if self.project.contains_key(name) {
            Some(SkillSource::Project)
        } else if self.personal.contains(name) {
            Some(SkillSource::Personal)
        } else {
            self.skills
                .contains_key(name)
                .then_some(SkillSource::Configured)
        }
    }

    /// The project's skills that the person has not agreed to, by name. No
    /// other method knows them, and the model does not either.
    pub fn waiting(&self) -> impl Iterator<Item = &ProjectSkill> {
        self.of_project()
            .filter(|theirs| !theirs.standing.in_force())
    }

    /// All of the project's skills, by name, for a person who wants to look
    /// at their answers again.
    pub fn of_project(&self) -> impl Iterator<Item = &ProjectSkill> {
        self.project.values()
    }

    /// Takes in a skill of the person's, unless its name is taken.
    pub(super) fn take(&mut self, skill: LoadedSkill, source: SkillSource) {
        if self.is_free_for(&skill) {
            if source == SkillSource::Personal {
                self.personal.insert(skill.info.name.clone());
            }
            self.skills.insert(skill.info.name.clone(), skill);
        }
    }

    /// Takes in a skill of the project's, unless its name is taken.
    pub(super) fn take_from_project(&mut self, theirs: ProjectSkill) {
        if self.is_free_for(&theirs.skill) {
            let name = theirs.skill.info.name.clone();
            if theirs.standing.in_force() {
                self.skills.insert(name.clone(), theirs.skill.clone());
            }
            self.project.insert(name, theirs);
        }
    }

    /// Whether nobody has the skill's name. When somebody has, the skill is
    /// passed over.
    fn is_free_for(&mut self, skill: &LoadedSkill) -> bool {
        let name = skill.name();
        let theirs = self.project.get(name).map(|theirs| &theirs.skill);
        let Some(holder) = self.skills.get(name).or(theirs) else {
            return true;
        };
        let error = SkillsError::NameTaken {
            name: name.to_string(),
            by: holder.info.path.clone(),
        };
        let path = skill.info.path.clone();
        self.skipped.push(SkippedSkill::new(path, error));
        false
    }

    /// Whether the model is offered its tools for skills. Once it was, it
    /// still is when the last skill has gone: another set of tools would
    /// have the provider read the whole history anew.
    pub(crate) fn is_offered(&self) -> bool {
        self.had_any || !self.is_empty()
    }

    /// Takes the place of the list `before`.
    pub(super) fn follows(&mut self, before: &Self) {
        self.had_any |= before.is_offered();
    }

    /// Adds to what was not loaded.
    pub(super) fn pass_over(&mut self, skipped: Vec<SkippedSkill>) {
        self.skipped.extend(skipped);
    }

    /// Lets an answer about a skill of the project count. `false` when none
    /// of them is what was shown.
    pub(super) fn answered(&mut self, shown: &FileShown, answer: Answer) -> bool {
        let mut project = self.project.values_mut();
        let Some(theirs) = project.find(|theirs| theirs.shown == *shown) else {
            return false;
        };
        theirs.standing = Standing::Answered(answer);
        let name = theirs.skill.info.name.clone();
        if theirs.standing.in_force() {
            self.skills.insert(name, theirs.skill.clone());
        } else {
            self.skills.remove(&name);
        }
        true
    }
}

/// The skill that `content` holds, which was read from `path`.
pub(super) fn parsed(content: &str, path: &Path) -> Result<LoadedSkill, SkillsError> {
    let skill = Skill::parse(content).map_err(|e| SkillsError::InvalidFormat {
        path: path.to_path_buf(),
        reason: e.to_string(),
    })?;
    Ok(convert_skill(skill, path))
}

/// Converts an agent_skills::Skill to our LoadedSkill type.
fn convert_skill(skill: Skill, path: &Path) -> LoadedSkill {
    let frontmatter = skill.frontmatter();

    // Get name from frontmatter
    let name = frontmatter.name().as_str().to_string();

    // Get description from frontmatter
    let description = frontmatter.description().as_str().to_string();

    // Extract triggers from metadata if present
    let triggers = frontmatter
        .metadata()
        .and_then(|m| m.get("triggers"))
        .map(|t| t.split(',').map(|s| s.trim().to_string()).collect())
        .unwrap_or_default();

    // Check if enabled by default from metadata
    let enabled_by_default = frontmatter
        .metadata()
        .and_then(|m| m.get("enabled"))
        .is_some_and(|v| v == "true");

    // Extract tags from metadata
    let tags = frontmatter
        .metadata()
        .and_then(|m| m.get("tags"))
        .map(|t| t.split(',').map(|s| s.trim().to_string()).collect())
        .unwrap_or_default();

    LoadedSkill {
        info: SkillInfo {
            name,
            description,
            path: path.to_path_buf(),
            tags,
        },
        content: skill.body().to_string(),
        triggers,
        enabled_by_default,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::TempDir;

    async fn create_test_skill(dir: &Path, name: &str, content: &str) {
        let path = dir.join(format!("{name}.md"));
        let mut file = std::fs::File::create(&path).unwrap();
        write!(file, "{content}").unwrap();
    }

    #[tokio::test]
    async fn load_skill_from_file() {
        let dir = TempDir::new().unwrap();
        let skill_content = r#"---
name: test-skill
description: A test skill
metadata:
  triggers: test, example
  enabled: "true"
  tags: testing, example
---

# Test Skill

This is the skill content.
"#;

        create_test_skill(dir.path(), "test-skill", skill_content).await;

        let registry = SkillRegistry::from_paths(&[dir.path()]).await.unwrap();

        assert_eq!(registry.len(), 1);

        let skill = registry.get("test-skill").unwrap();
        assert_eq!(skill.name(), "test-skill");
        assert_eq!(skill.description(), "A test skill");
        assert!(skill.instructions().contains("Test Skill"));
        assert!(skill.has_triggers());
        assert!(skill.matches_trigger("run the test"));
        assert!(skill.enabled_by_default);
    }

    /// Agent runtimes add their own top-level fields, and most published
    /// skills use one. They are outside the specification, not a reason to
    /// drop the skill.
    #[tokio::test]
    async fn fields_defined_by_other_runtimes_do_not_prevent_loading() {
        let dir = TempDir::new().unwrap();
        let content = r#"---
name: portable
description: Written for another agent runtime
version: 1.0.0
model: opus
context: fork
user-invocable: true
---
Portable instructions.
"#;
        create_test_skill(dir.path(), "portable", content).await;

        let registry = SkillRegistry::from_paths(&[dir.path()]).await.unwrap();

        let skill = registry.get("portable").unwrap();
        assert_eq!(skill.description(), "Written for another agent runtime");
    }

    #[tokio::test]
    async fn load_skills_from_directory() {
        let dir = TempDir::new().unwrap();

        let skill1 = r#"---
name: skill-one
description: First skill
---
Content one
"#;

        let skill2 = r#"---
name: skill-two
description: Second skill
---
Content two
"#;

        create_test_skill(dir.path(), "skill-one", skill1).await;
        create_test_skill(dir.path(), "skill-two", skill2).await;

        let registry = SkillRegistry::from_paths(&[dir.path()]).await.unwrap();

        assert_eq!(registry.len(), 2);
        assert!(registry.get("skill-one").is_some());
        assert!(registry.get("skill-two").is_some());
    }

    #[tokio::test]
    async fn find_skills_by_trigger() {
        let dir = TempDir::new().unwrap();

        let skill_with_trigger = r#"---
name: triggered-skill
description: Has triggers
metadata:
  triggers: activate me
---
Content
"#;

        let skill_without = r#"---
name: no-trigger
description: No triggers
---
Content
"#;

        create_test_skill(dir.path(), "triggered", skill_with_trigger).await;
        create_test_skill(dir.path(), "no-trigger", skill_without).await;

        let registry = SkillRegistry::from_paths(&[dir.path()]).await.unwrap();

        let found = registry.find_by_trigger("please activate me now");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].name(), "triggered-skill");
    }

    #[tokio::test]
    async fn skill_package_directory_ignores_references() {
        // Layout:
        //   pkg/
        //     SKILL.md
        //     references/
        //       notes.md              ← must NOT be parsed as a skill
        //     scripts/
        //       helper.md             ← must NOT be parsed as a skill
        let dir = TempDir::new().unwrap();
        let pkg = dir.path().join("email");
        std::fs::create_dir_all(pkg.join("references")).unwrap();
        std::fs::create_dir_all(pkg.join("scripts")).unwrap();

        let skill = r#"---
name: email
description: Email skill
---
Email body content
"#;
        std::fs::write(pkg.join("SKILL.md"), skill).unwrap();
        std::fs::write(pkg.join("references/notes.md"), "# Just a reference").unwrap();
        std::fs::write(pkg.join("scripts/helper.md"), "# Just a script doc").unwrap();

        let registry = SkillRegistry::from_paths(&[pkg.as_path()]).await.unwrap();

        assert_eq!(registry.len(), 1, "should load exactly one skill");
        assert!(registry.get("email").is_some());
    }

    #[tokio::test]
    async fn directory_of_skill_packages_loads_each() {
        // Layout:
        //   root/
        //     email/SKILL.md
        //     bash/SKILL.md
        let dir = TempDir::new().unwrap();
        for name in ["email", "bash"] {
            let pkg = dir.path().join(name);
            std::fs::create_dir_all(&pkg).unwrap();
            let skill =
                format!("---\nname: {name}\ndescription: {name} skill\n---\n{name} body\n",);
            std::fs::write(pkg.join("SKILL.md"), skill).unwrap();
        }

        let registry = SkillRegistry::from_paths(&[dir.path()]).await.unwrap();

        assert_eq!(registry.len(), 2);
        assert!(registry.get("email").is_some());
        assert!(registry.get("bash").is_some());
    }

    #[tokio::test]
    async fn path_not_found_error() {
        let result = SkillRegistry::from_paths(&[Path::new("/nonexistent/path")]).await;

        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            SkillsError::PathNotFound { .. }
        ));
    }

    #[tokio::test]
    async fn what_was_passed_over_is_listed_with_the_reason() {
        let dir = TempDir::new().unwrap();
        let good = "---\nname: good\ndescription: Fine\n---\nBody\n";
        create_test_skill(dir.path(), "good", good).await;
        create_test_skill(dir.path(), "notes", "# Only notes").await;
        let missing = dir.path().join("missing");

        let strict = SkillRegistry::from_paths(&[dir.path()]).await.unwrap();
        let [skipped] = strict.skipped() else {
            panic!("one file is no skill: {:?}", strict.skipped());
        };
        assert!(skipped.path.starts_with(dir.path()));
        assert!(matches!(skipped.error, SkillsError::InvalidFormat { .. }));

        let paths = [missing.as_path(), dir.path()];
        let readable = SkillRegistry::from_readable_paths(&paths).await;
        assert_eq!(readable.len(), 1);
        assert!(readable.get("good").is_some());
        assert_eq!(
            readable.skipped(),
            [
                SkippedSkill::new(
                    &missing,
                    SkillsError::PathNotFound {
                        path: missing.clone()
                    }
                ),
                skipped.clone(),
            ]
        );
    }

    #[tokio::test]
    async fn empty_registry() {
        let registry = SkillRegistry::new();

        assert!(registry.is_empty());
        assert_eq!(registry.len(), 0);
        assert!(registry.list().is_empty());
        assert!(registry.get("anything").is_none());
    }

    #[test]
    fn add_and_remove_skill() {
        let mut registry = SkillRegistry::new();

        let skill = LoadedSkill {
            info: SkillInfo {
                name: "manual-skill".to_string(),
                description: "Added manually".to_string(),
                path: std::path::PathBuf::from("/fake/path.md"),
                tags: vec![],
            },
            content: "Manual content".to_string(),
            triggers: vec![],
            enabled_by_default: false,
        };

        registry.add(skill);
        assert_eq!(registry.len(), 1);
        assert!(registry.get("manual-skill").is_some());

        let removed = registry.remove("manual-skill");
        assert!(removed.is_some());
        assert!(registry.is_empty());
    }
}
