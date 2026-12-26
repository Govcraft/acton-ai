//! The project a folder belongs to.
//!
//! A plain `acton-ai chat` opens the chat that belongs to the project it was
//! started in, so that a conversation about one codebase does not follow its
//! user into the next. The project is the checkout the folder is part of:
//! starting in a subdirectory finds the same chat as starting at the top.
//!
//! An application that keeps chats per project finds the project the same
//! way, so that it and the command line agree on which chat is a folder's,
//! and on which facts are its project's:
//!
//! ```
//! use acton_ai::project::Project;
//!
//! # fn main() -> std::io::Result<()> {
//! let project = Project::of_folder(std::env::current_dir()?)?;
//! // What `NewProjectSession` takes as `project` and `preferred_name`.
//! let (key, name) = (project.key(), project.session_name());
//! # let _ = (key, name);
//! # Ok(())
//! # }
//! ```

use std::path::{Path, PathBuf};

/// The name a project's chat gets when its directory has none that would
/// do, as the filesystem root has.
const UNNAMED_PROJECT: &str = "project";

/// The longest name taken from a directory. A session name is typed after
/// `--session` and is part of a history file's name.
const MAX_NAME_CHARS: usize = 48;

/// The project a workspace belongs to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Project {
    root: PathBuf,
}

impl Project {
    /// The project `workspace` is in: the nearest ancestor holding a `.git`
    /// file or directory, or the workspace itself outside any checkout.
    ///
    /// Pass a resolved directory, as [`Path::canonicalize`] gives it, so
    /// that two ways of spelling one directory name one project. Nothing
    /// is resolved here: the session database compares the root byte for
    /// byte.
    #[must_use]
    pub fn containing(workspace: &Path) -> Self {
        Self {
            root: crate::instructions::find_workspace_root(workspace),
        }
    }

    /// The project a folder is in, however the folder was named: through a
    /// link, with `..` in it, or from the current directory.
    ///
    /// This is the way to ask for a folder a person picked. Two applications
    /// that ask it about one folder get one project. Show the person the
    /// project's [`root`](Self::root), which may be above the folder.
    ///
    /// # Errors
    ///
    /// When the folder is not there or cannot be resolved.
    pub fn of_folder(folder: impl AsRef<Path>) -> std::io::Result<Self> {
        Ok(Self::containing(&folder.as_ref().canonicalize()?))
    }

    /// The project's root directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// What the session database knows the project by: its root directory.
    #[must_use]
    pub fn key(&self) -> String {
        self.root.to_string_lossy().into_owned()
    }

    /// The name the project's chat should get: the directory's own name,
    /// reduced to what can be typed back after `--session` without quoting.
    #[must_use]
    pub fn session_name(&self) -> String {
        let directory = self
            .root
            .file_name()
            .map(|name| name.to_string_lossy())
            .unwrap_or_default();
        session_name_from(&directory)
    }
}

/// A session name made from a directory name.
///
/// Letters and digits are kept as they are, along with `-`, `_` and `.`
/// inside the name. Everything else becomes one `-`, and none is left at
/// either end.
fn session_name_from(directory: &str) -> String {
    let mut name = String::new();
    for c in directory.chars().take(MAX_NAME_CHARS) {
        if c.is_alphanumeric() || matches!(c, '_' | '.') {
            name.push(c);
        } else if !name.ends_with('-') {
            name.push('-');
        }
    }
    let name = name.trim_matches(|c| matches!(c, '-' | '.'));
    if name.is_empty() {
        UNNAMED_PROJECT.to_string()
    } else {
        name.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn a_subdirectory_of_a_checkout_is_in_the_checkouts_project() {
        let outside = tempfile::tempdir().unwrap();
        let root = outside.path().canonicalize().unwrap().join("api");
        let nested = root.join("src").join("handlers");
        fs::create_dir_all(&nested).unwrap();
        fs::create_dir(root.join(".git")).unwrap();

        let from_the_top = Project::containing(&root);
        let from_inside = Project::containing(&nested);

        assert_eq!(from_the_top.root(), root);
        assert_eq!(from_inside, from_the_top);
        assert_eq!(from_inside.session_name(), "api");
    }

    #[test]
    fn a_worktree_is_its_own_project() {
        // A linked worktree and a submodule mark their top with a `.git`
        // file. Each is a different checkout from the one around it.
        let outside = tempfile::tempdir().unwrap();
        let root = outside.path().canonicalize().unwrap();
        let worktree = root.join("worktrees").join("fix");
        fs::create_dir_all(&worktree).unwrap();
        fs::create_dir(root.join(".git")).unwrap();
        fs::write(worktree.join(".git"), "gitdir: elsewhere\n").unwrap();

        assert_eq!(Project::containing(&worktree).root(), worktree);
    }

    #[test]
    fn a_directory_outside_any_checkout_is_its_own_project() {
        let outside = tempfile::tempdir().unwrap();
        let root = outside.path().canonicalize().unwrap();
        let notes = root.join("notes");
        fs::create_dir(&notes).unwrap();

        let project = Project::containing(&notes);

        assert_eq!(project.root(), notes);
        assert_eq!(project.key(), notes.to_string_lossy());
    }

    #[test]
    fn a_session_name_can_be_typed_back_without_quoting() {
        let cases = [
            ("acton-ai", "acton-ai"),
            ("My Project (v2)", "My-Project-v2"),
            ("notes.2026", "notes.2026"),
            ("snake_case", "snake_case"),
            (".config", "config"),
            ("--weird--", "weird"),
            ("résumé", "résumé"),
            ("", "project"),
            ("...", "project"),
            ("a b\tc", "a-b-c"),
        ];

        for (directory, name) in cases {
            assert_eq!(session_name_from(directory), name, "{directory:?}");
        }
    }

    #[test]
    fn a_long_directory_name_gives_a_name_short_enough_to_type() {
        let name = session_name_from(&"x".repeat(200));

        assert_eq!(name.chars().count(), MAX_NAME_CHARS);
    }

    #[test]
    fn the_filesystem_root_still_gets_a_name() {
        let project = Project {
            root: PathBuf::from("/"),
        };

        assert_eq!(project.session_name(), "project");
    }
}
