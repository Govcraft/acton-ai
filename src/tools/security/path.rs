//! Path validation for filesystem security.
//!
//! Provides `PathValidator` for restricting filesystem access to allowed
//! directories and blocking paths containing denied patterns.

use std::ffi::OsStr;
use std::fmt;
use std::path::{Component, Path, PathBuf, Prefix};

/// The way up, refused as a whole part of a path.
const PARENT: &str = "..";
/// Git's own folder, or the file a worktree has in its place.
const GIT: &str = ".git";
/// Files that hold secrets by convention. See [`holds_secrets`].
const ENV: &str = ".env";

/// Error returned when path validation fails.
///
/// This error type provides detailed information about why a path
/// was rejected, enabling users to understand and fix the issue.
///
/// Marked `#[non_exhaustive]` so new failure kinds can be added without
/// breaking downstream `match`es.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum PathValidationError {
    /// Path could not be canonicalized (doesn't exist or permission denied).
    CanonicalizeError {
        /// The path that failed to canonicalize.
        path: PathBuf,
        /// The underlying error reason.
        reason: String,
    },
    /// Path is outside all allowed root directories.
    OutsideAllowedRoots {
        /// The path that was rejected.
        path: PathBuf,
        /// The list of allowed root directories.
        allowed_roots: Vec<PathBuf>,
    },
    /// Path contains a denied pattern.
    DeniedPattern {
        /// The path that was rejected.
        path: PathBuf,
        /// The pattern that matched.
        pattern: String,
    },
    /// Path is in a folder the tools are kept out of, such as the one a
    /// sign-in is stored in.
    KeptOut {
        /// The path that was rejected.
        path: PathBuf,
    },
    /// The path may be read and not changed, and the caller would change it.
    ReadOnly {
        /// The path that was rejected.
        path: PathBuf,
    },
}

impl fmt::Display for PathValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CanonicalizeError { path, reason } => {
                write!(
                    f,
                    "cannot resolve path '{}': {}; verify the path exists and is accessible",
                    path.display(),
                    reason
                )
            }
            Self::OutsideAllowedRoots {
                path,
                allowed_roots,
            } => {
                let roots: Vec<String> = allowed_roots
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect();
                write!(
                    f,
                    "path '{}' is outside allowed directories [{}]; \
                     operations are restricted to these locations",
                    path.display(),
                    roots.join(", ")
                )
            }
            Self::DeniedPattern { path, pattern } if pattern == ENV => {
                write!(
                    f,
                    "path '{}' contains denied pattern '{ENV}'; a file named .env, .envrc or \
                     .envs, or after one of them such as prod.env or .env.local, may hold \
                     secrets and no tool may open it; only .env.example, .env.sample and \
                     .env.template are open to them",
                    path.display()
                )
            }
            Self::DeniedPattern { path, pattern } => {
                write!(
                    f,
                    "path '{}' contains denied pattern '{}'; \
                     access to paths with this pattern is blocked for security",
                    path.display(),
                    pattern
                )
            }
            Self::KeptOut { path } => {
                write!(
                    f,
                    "path '{}' is in a private folder, such as one a sign-in is kept in, which \
                     no tool may read or change; nothing there is needed for the task",
                    path.display()
                )
            }
            Self::ReadOnly { path } if path.ends_with("SKILL.md") => {
                write!(
                    f,
                    "'{}' is a skill of the person's, and no file tool may change it; to have \
                     it changed, the person starts a chat in the folder that the file itself is \
                     in, not a link to it",
                    path.display()
                )
            }
            Self::ReadOnly { path } => {
                write!(
                    f,
                    "'{}' holds settings the person decides, and no file tool may change it; \
                     use a tool for settings if you have one, or tell the person what to change",
                    path.display()
                )
            }
        }
    }
}

impl std::error::Error for PathValidationError {}

/// Validates paths against an allowlist for filesystem operations.
///
/// `PathValidator` provides security controls for filesystem access by:
/// - Restricting operations to allowed root directories
/// - Refusing denied names (`..`, `.git`, `.env` and its like)
/// - Canonicalizing paths to prevent symlink attacks
///
/// A denied pattern is looked for in the part of a path that lies inside an
/// allowed root, both as the path was written and as it resolves. So a link
/// named `notes.txt` that points at `.env` is refused like `.env` itself,
/// and a root at `/srv/site.github.io` does not deny everything under it
/// for having `.git` in its own name: where the root is was the host's
/// choice, not something a caller can steer.
///
/// The names refused by default are compared with each whole part of a path,
/// in any case:
///
/// - `..`. A name with two dots in it, such as `[...slug].tsx`, is a name.
/// - `.git`, as a folder and as a file, and a bare repository such as
///   `library.git`. `.github`, `.gitignore` and
///   `.gitattributes` are ordinary files.
/// - `.env`, `.envrc`, `.envs`, and any name with one of them as an ending or
///   before another ending: `prod.env`, `.env.local`, `.env-staging`. The
///   templates `.env.example`, `.env.sample` and `.env.template` are ordinary
///   files.
///
/// A pattern of your own is looked for anywhere in the path.
///
/// # Example
///
/// ```rust,ignore
/// use std::path::{Path, PathBuf};
/// use acton_ai::tools::security::PathValidator;
///
/// let validator = PathValidator::new()
///     .with_allowed_root(PathBuf::from("/home/user/project"));
///
/// // This succeeds (within allowed root)
/// let canonical = validator.validate(Path::new("/home/user/project/src/main.rs"));
///
/// // This fails (path traversal attempt)
/// let result = validator.validate(Path::new("/home/user/project/../secrets.txt"));
/// assert!(result.is_err());
/// ```
#[derive(Debug, Clone)]
pub struct PathValidator {
    /// Directories where filesystem operations are permitted.
    allowed_roots: Vec<PathBuf>,
    /// Patterns that are blocked from appearing in paths.
    denied_patterns: Vec<String>,
    /// Folders nothing may be read from or written to, even inside an
    /// allowed root.
    kept_out: Vec<PathBuf>,
    /// Files and folders that may be read and not changed. Given only to
    /// the validator of a tool that changes files.
    unwritable: Vec<PathBuf>,
}

impl PathValidator {
    /// Creates a new `PathValidator` with default settings.
    ///
    /// Default settings:
    /// - Allowed roots: current working directory and system temp directory
    /// - Denied patterns: `..`, `.git`, `.env`
    #[must_use]
    pub fn new() -> Self {
        let mut allowed_roots = Vec::new();

        // Add current working directory
        if let Ok(cwd) = std::env::current_dir() {
            allowed_roots.push(cwd);
        }

        // Add system temp directory (for legitimate temp file operations)
        allowed_roots.push(std::env::temp_dir());

        Self {
            allowed_roots,
            denied_patterns: default_patterns(),
            kept_out: Vec::new(),
            unwritable: Vec::new(),
        }
    }

    /// Creates a validator confined to exactly one directory.
    ///
    /// Unlike [`new`](Self::new) this adds neither the process working
    /// directory nor the system temp directory: the caller has named the
    /// boundary and nothing else is implied by it. That distinction matters
    /// for a multi-tenant host, where the daemon's own directory and a shared
    /// `/tmp` are precisely the places a session must not reach.
    ///
    /// The default denied patterns (`..`, `.git`, `.env`) still apply.
    #[must_use]
    pub fn scoped(root: PathBuf) -> Self {
        Self {
            allowed_roots: vec![root],
            denied_patterns: default_patterns(),
            kept_out: Vec::new(),
            unwritable: Vec::new(),
        }
    }

    /// Adds an allowed root directory.
    ///
    /// Paths must be within at least one allowed root to pass validation.
    #[must_use]
    pub fn with_allowed_root(mut self, root: PathBuf) -> Self {
        self.allowed_roots.push(root);
        self
    }

    /// Keeps the tools out of `folders`, even where one lies inside an
    /// allowed root: the folder a sign-in is stored in, say. A path is
    /// compared by where it really is, so a link into such a folder is
    /// refused as the folder is.
    ///
    /// The part of a path that does not exist yet is compared by its exact
    /// letters. On a file system that takes `Private` and `private` for one
    /// folder, a folder that is not there yet can be made by another
    /// spelling.
    #[must_use]
    pub fn with_kept_out<I, P>(mut self, folders: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: Into<PathBuf>,
    {
        self.kept_out.extend(folders.into_iter().map(Into::into));
        self
    }

    /// Refuses `paths` to a tool that would change them, by where each
    /// really is. For the validator of a tool that writes: it does not ask
    /// what a call is for.
    #[must_use]
    pub fn with_unwritable<I, P>(mut self, paths: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: Into<PathBuf>,
    {
        self.unwritable.extend(paths.into_iter().map(Into::into));
        self
    }

    /// The folders the tools are kept out of, as they resolve. One that
    /// does not exist yet is resolved as far as it does.
    #[must_use]
    pub fn kept_out(&self) -> Vec<PathBuf> {
        self.kept_out
            .iter()
            .map(|folder| acton_sandbox::resolved(folder))
            .collect()
    }

    /// Fails when `canonical` is a kept-out folder or one that must not be
    /// changed, or lies in one. `named`
    /// is the path the caller asked about.
    fn refuse_kept_out(&self, canonical: &Path, named: &Path) -> Result<(), PathValidationError> {
        if self
            .kept_out()
            .iter()
            .any(|folder| canonical.starts_with(folder))
        {
            return Err(PathValidationError::KeptOut {
                path: named.to_path_buf(),
            });
        }
        if self
            .unwritable
            .iter()
            .any(|path| canonical.starts_with(acton_sandbox::resolved(path)))
        {
            return Err(PathValidationError::ReadOnly {
                path: named.to_path_buf(),
            });
        }
        Ok(())
    }

    /// Adds a denied pattern.
    ///
    /// A path is rejected when the pattern appears anywhere in the part of
    /// it that lies inside an allowed root, as written or as it resolves.
    /// The default ones are compared with whole names instead, also when they
    /// are added here.
    #[must_use]
    pub fn with_denied_pattern(mut self, pattern: impl Into<String>) -> Self {
        self.denied_patterns.push(pattern.into());
        self
    }

    /// Clears the default denied patterns.
    ///
    /// Use this followed by `with_denied_pattern` to customize the deny list.
    #[must_use]
    pub fn clear_denied_patterns(mut self) -> Self {
        self.denied_patterns.clear();
        self
    }

    /// Clears the default allowed roots.
    ///
    /// Use this followed by `with_allowed_root` to customize allowed directories.
    #[must_use]
    pub fn clear_allowed_roots(mut self) -> Self {
        self.allowed_roots.clear();
        self
    }

    /// Returns a reference to the allowed roots.
    #[must_use]
    pub fn allowed_roots(&self) -> &[PathBuf] {
        &self.allowed_roots
    }

    /// Returns a reference to the denied patterns.
    #[must_use]
    pub fn denied_patterns(&self) -> &[String] {
        &self.denied_patterns
    }

    /// Validates a path against the configured rules.
    ///
    /// Validation steps:
    /// 1. Check for denied patterns in the path as written
    /// 2. Canonicalize the path (resolves symlinks, normalizes)
    /// 3. Verify the canonical path is within an allowed root
    /// 4. Check for denied patterns in the canonical path, so a link cannot
    ///    give a denied file an innocent name
    ///
    /// # Returns
    ///
    /// The canonicalized path on success, or an error describing why validation failed.
    ///
    /// # Errors
    ///
    /// Returns `PathValidationError` if:
    /// - The path contains a denied pattern
    /// - The path cannot be canonicalized (doesn't exist, permission denied)
    /// - The canonical path is outside all allowed roots
    pub fn validate(&self, path: &Path) -> Result<PathBuf, PathValidationError> {
        self.refuse_to_reach_out(path)?;
        let roots = self.roots();

        // 1. Check denied patterns in the path as written FIRST. This
        // catches path traversal attempts like "../../../etc/passwd" before
        // we try to canonicalize.
        self.refuse_denied(&roots, path, path)?;

        // 2. Canonicalize the path (resolves symlinks, normalizes)
        let canonical =
            path.canonicalize()
                .map_err(|e| PathValidationError::CanonicalizeError {
                    path: path.to_path_buf(),
                    reason: e.to_string(),
                })?;

        // A kept-out folder is refused wherever it lies, and by where the
        // path leads, not by what it is called.
        self.refuse_kept_out(&canonical, path)?;

        // 3. Check if canonical path is within an allowed root
        if !roots.contain(&canonical) {
            return Err(PathValidationError::OutsideAllowedRoots {
                path: path.to_path_buf(),
                allowed_roots: self.allowed_roots.clone(),
            });
        }

        // 4. Check denied patterns again in what the path resolved to. The
        // name a link goes by says nothing about the file it reads.
        self.refuse_denied(&roots, &canonical, path)?;

        Ok(canonical)
    }

    /// How to open `checked`, a path that this validator gave back, without
    /// following a link that came after the check. `None` when it lies under
    /// no root.
    pub(crate) fn spot(&self, checked: &Path) -> Option<super::Spot> {
        let roots = self.roots().canonical;
        roots
            .iter()
            .find_map(|root| super::Spot::new(root, checked.strip_prefix(root).ok()?))
    }

    /// Fails when only looking whether `path` is there would contact another
    /// computer or a device, and no allowed root is there. Goes by how the
    /// path is written, so it comes before anything that looks.
    ///
    /// This concerns Windows, where `\\host\share\file` is a path: opening
    /// it contacts the host and may offer it the sign-in of the person.
    pub(crate) fn refuse_to_reach_out(&self, path: &Path) -> Result<(), PathValidationError> {
        let Some(place) = place_beyond_the_disks(path) else {
            return Ok(());
        };
        let allowed = |root: &PathBuf| {
            let there = |root: &Path| place_beyond_the_disks(root).as_ref() == Some(&place);
            // A drive letter can stand for a share.
            there(root) || root.canonicalize().is_ok_and(|root| there(&root))
        };
        if self.allowed_roots.iter().any(allowed) {
            return Ok(());
        }
        Err(PathValidationError::OutsideAllowedRoots {
            path: path.to_path_buf(),
            allowed_roots: self.allowed_roots.clone(),
        })
    }

    /// The allowed roots, as given and as they resolve.
    fn roots(&self) -> Roots {
        Roots {
            canonical: self
                .allowed_roots
                .iter()
                .filter_map(|root| root.canonicalize().ok())
                .collect(),
            as_given: self.allowed_roots.clone(),
        }
    }

    /// Fails when `examined` has a denied pattern in the part of it that
    /// lies inside an allowed root. `named` is the path the caller asked
    /// about, which is the one the error reports.
    ///
    /// A path under no root is examined whole: nothing says which part of
    /// it the host chose. A path under several roots passes if it is clean
    /// under any of them.
    fn refuse_denied(
        &self,
        roots: &Roots,
        examined: &Path,
        named: &Path,
    ) -> Result<(), PathValidationError> {
        let mut inside = roots.parts_inside(examined).peekable();
        let denied = if inside.peek().is_none() {
            self.denied_pattern_in(examined)
        } else {
            let mut found = None;
            for part in inside {
                match self.denied_pattern_in(part) {
                    None => return Ok(()),
                    Some(pattern) => found = found.or(Some(pattern)),
                }
            }
            found
        };

        denied.map_or(Ok(()), |pattern| {
            Err(PathValidationError::DeniedPattern {
                path: named.to_path_buf(),
                pattern: pattern.to_string(),
            })
        })
    }

    /// The first denied pattern in `part`, the part of a path below its
    /// root. This is the one rule about names. Whatever lists files for a
    /// person or a tool asks it too.
    pub(crate) fn denied_pattern_in(&self, part: &Path) -> Option<&str> {
        self.denied_patterns
            .iter()
            .map(String::as_str)
            .find(|pattern| denies(pattern, part))
    }

    /// Validates a path for directory operations.
    ///
    /// Same as `validate`, but performs an additional check that the path
    /// is actually a directory after canonicalization.
    ///
    /// # Errors
    ///
    /// Returns error if validation fails or the path is not a directory.
    pub fn validate_directory(&self, path: &Path) -> Result<PathBuf, PathValidationError> {
        let canonical = self.validate(path)?;

        // The path exists (canonicalize succeeded), but is it a directory?
        if !canonical.is_dir() {
            return Err(PathValidationError::CanonicalizeError {
                path: path.to_path_buf(),
                reason: "path is not a directory".to_string(),
            });
        }

        Ok(canonical)
    }

    /// Validates a path for file operations.
    ///
    /// Same as `validate`, but performs an additional check that the path
    /// is actually a file after canonicalization.
    ///
    /// # Errors
    ///
    /// Returns error if validation fails or the path is not a file.
    pub fn validate_file(&self, path: &Path) -> Result<PathBuf, PathValidationError> {
        let canonical = self.validate(path)?;

        // The path exists (canonicalize succeeded), but is it a file?
        if !canonical.is_file() {
            return Err(PathValidationError::CanonicalizeError {
                path: path.to_path_buf(),
                reason: "path is not a file".to_string(),
            });
        }

        Ok(canonical)
    }

    /// Validates a parent directory for file creation.
    ///
    /// For write operations where the file may not exist yet, this validates
    /// that the parent directory exists and is within allowed roots.
    ///
    /// # Errors
    ///
    /// Returns error if:
    /// - The path contains denied patterns
    /// - The parent directory cannot be resolved
    /// - The parent is outside allowed roots
    pub fn validate_parent(&self, path: &Path) -> Result<PathBuf, PathValidationError> {
        self.refuse_to_reach_out(path)?;
        let roots = self.roots();

        // Check denied patterns first
        self.refuse_denied(&roots, path, path)?;

        // A symlink whose target does not exist yet looks like a file that
        // is not there, and writing to it would create the target wherever
        // the link points. Its parent says nothing about that place.
        if path
            .symlink_metadata()
            .is_ok_and(|found| found.file_type().is_symlink())
        {
            return Err(PathValidationError::CanonicalizeError {
                path: path.to_path_buf(),
                reason: "it is a symbolic link to a file that does not exist".to_string(),
            });
        }

        // Get parent directory
        let parent = path
            .parent()
            .ok_or_else(|| PathValidationError::CanonicalizeError {
                path: path.to_path_buf(),
                reason: "path has no parent directory".to_string(),
            })?;

        // If parent exists, validate it
        if parent.exists() {
            let canonical_parent = self.validate_directory(parent)?;
            // Return the intended file path with canonical parent
            Ok(canonical_parent.join(path.file_name().unwrap_or_default()))
        } else {
            // Parent doesn't exist - check if any ancestor is in allowed roots
            let mut ancestor = parent;
            while let Some(next_parent) = ancestor.parent() {
                if next_parent.exists() {
                    let canonical_ancestor = next_parent.canonicalize().map_err(|e| {
                        PathValidationError::CanonicalizeError {
                            path: next_parent.to_path_buf(),
                            reason: e.to_string(),
                        }
                    })?;
                    // Where the file would be, once the folders on the way
                    // are made: a kept-out folder may be one of them.
                    let below = path.strip_prefix(next_parent).unwrap_or(path);
                    self.refuse_kept_out(&canonical_ancestor.join(below), path)?;

                    if !roots.contain(&canonical_ancestor) {
                        return Err(PathValidationError::OutsideAllowedRoots {
                            path: path.to_path_buf(),
                            allowed_roots: self.allowed_roots.clone(),
                        });
                    }

                    // The ancestor may be a link into a denied directory.
                    self.refuse_denied(&roots, &canonical_ancestor, path)?;

                    // Parent would be created under an allowed ancestor. The
                    // way there has no link in it: nothing is there yet.
                    return Ok(canonical_ancestor.join(below));
                }
                ancestor = next_parent;
            }

            Err(PathValidationError::CanonicalizeError {
                path: path.to_path_buf(),
                reason: "no existing ancestor directory found".to_string(),
            })
        }
    }
}

/// The host and share, or the device, that `path` begins with. `None` for a
/// path on a disk, which every path is but on Windows.
fn place_beyond_the_disks(path: &Path) -> Option<(String, String)> {
    let Some(Component::Prefix(prefix)) = path.components().next() else {
        return None;
    };
    let name = |name: &OsStr| name.to_string_lossy().to_lowercase();
    match prefix.kind() {
        Prefix::Disk(_) | Prefix::VerbatimDisk(_) => None,
        Prefix::UNC(host, share) | Prefix::VerbatimUNC(host, share) => {
            Some((name(host), name(share)))
        }
        Prefix::DeviceNS(device) | Prefix::Verbatim(device) => Some((String::new(), name(device))),
    }
}

fn default_patterns() -> Vec<String> {
    [PARENT, GIT, ENV].map(str::to_string).to_vec()
}

/// Whether `pattern` refuses `path`.
fn denies(pattern: &str, path: &Path) -> bool {
    let path = path.to_string_lossy();
    // Either slash parts names on some system.
    let any_name = |refused: fn(&str) -> bool| path.split(['/', '\\']).any(refused);
    match pattern {
        PARENT => any_name(|name| name == PARENT),
        GIT => any_name(is_repository),
        ENV => any_name(holds_secrets),
        other => path.contains(other),
    }
}

/// Whether `name` is git's own folder, the file a worktree has instead, or
/// a bare repository such as `library.git`. A file written into the `hooks`
/// of any of them runs outside the sandbox the next time git is used.
pub(crate) fn is_git_dir(name: &OsStr) -> bool {
    is_repository(&name.to_string_lossy())
}

fn is_repository(name: &str) -> bool {
    name_on_disk(name).ends_with(GIT)
}

/// Whether a file of this name holds secrets by convention: `.env`,
/// `.envrc`, a folder `.envs`, and what is named after one of them, such as
/// `prod.env`, `.env.local` or `.env-staging`. A template is made to be
/// shared and holds none.
///
/// The letters behind `.env` decide, so `.environment` is another word.
fn holds_secrets(name: &str) -> bool {
    const TEMPLATES: [&str; 3] = [".env.example", ".env.sample", ".env.template"];

    let name = name_on_disk(name);
    if TEMPLATES.contains(&name.as_str()) {
        return false;
    }
    name.match_indices(ENV).any(|(at, _)| {
        let rest = &name[at + ENV.len()..];
        [rest]
            .into_iter()
            .chain(rest.strip_prefix("rc"))
            .chain(rest.strip_prefix('s'))
            .any(|rest| !rest.starts_with(char::is_alphabetic))
    })
}

/// A name as a file system may take it: without regard to case, and on
/// Windows also without dots and spaces at the end and without the name of a
/// stream behind a colon.
fn name_on_disk(name: &str) -> String {
    let name = name.to_lowercase();
    let name = name.split(':').next().unwrap_or_default();
    name.trim_end_matches(['.', ' ']).to_string()
}

/// A validator's allowed roots, resolved once for a call.
struct Roots {
    /// The roots as the host named them.
    as_given: Vec<PathBuf>,
    /// The roots that exist, with links resolved.
    canonical: Vec<PathBuf>,
}

impl Roots {
    /// Whether a canonical path lies under a root.
    fn contain(&self, canonical: &Path) -> bool {
        self.canonical
            .iter()
            .any(|root| canonical.starts_with(root))
    }

    /// For each root `path` lies under, by either spelling of the root, the
    /// rest of `path` below that root.
    fn parts_inside<'a>(&'a self, path: &'a Path) -> impl Iterator<Item = &'a Path> {
        self.as_given
            .iter()
            .chain(&self.canonical)
            .filter_map(move |root| path.strip_prefix(root).ok())
    }
}

impl Default for PathValidator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[cfg(windows)]
    #[test]
    fn a_path_to_another_computer_is_refused_before_it_is_looked_at() {
        let refused = |validator: &PathValidator, path: &str| {
            validator.refuse_to_reach_out(Path::new(path)).is_err()
        };
        let on_a_disk = PathValidator::scoped(r"C:\project".into());
        for path in [
            r"\\host\share\a.png",
            "//host/share/a.png",
            r"/\host\share/a.png",
            r"\/host/share\a.png",
            r"\\?\UNC\host\share\a.png",
            r"\\.\pipe\a",
        ] {
            assert!(refused(&on_a_disk, path), "{path}");
        }
        for path in [
            r"C:\a.png",
            r"\\?\C:\a.png",
            r"D:\a.png",
            r"src\a.png",
            "/a.png",
        ] {
            assert!(!refused(&on_a_disk, path), "{path}");
        }
        // A project on a share is worked on as one on a disk is.
        let on_a_share = PathValidator::scoped(r"\\Host\share\project".into());
        assert!(!refused(&on_a_share, "//host/share/project/a.png"));
        assert!(!refused(&on_a_share, r"\\?\UNC\host\Share\project\a.png"));
        assert!(refused(&on_a_share, r"\\other\share\project\a.png"));
    }

    #[test]
    fn new_uses_current_dir_as_allowed_root() {
        let validator = PathValidator::new();
        let cwd = std::env::current_dir().unwrap();
        assert!(validator.allowed_roots().iter().any(|r| r == &cwd));
    }

    #[test]
    fn new_has_default_denied_patterns() {
        let validator = PathValidator::new();
        assert!(validator.denied_patterns().contains(&"..".to_string()));
        assert!(validator.denied_patterns().contains(&".git".to_string()));
        assert!(validator.denied_patterns().contains(&".env".to_string()));
    }

    #[test]
    fn with_allowed_root_adds_root() {
        let validator = PathValidator::new().with_allowed_root(PathBuf::from("/custom/path"));

        assert!(validator
            .allowed_roots()
            .iter()
            .any(|r| r == Path::new("/custom/path")));
    }

    #[test]
    fn with_denied_pattern_adds_pattern() {
        let validator = PathValidator::new().with_denied_pattern("secrets");

        assert!(validator.denied_patterns().contains(&"secrets".to_string()));
    }

    /// The first refused pattern in `path` below the root of a project.
    fn refused(path: &str) -> Option<String> {
        let validator = PathValidator::scoped(PathBuf::from("/project"));
        validator
            .denied_pattern_in(Path::new(path))
            .map(str::to_string)
    }

    #[test]
    fn names_that_only_look_like_a_refused_one_are_ordinary() {
        for path in [
            ".github/workflows/ci.yml",
            ".gitignore",
            ".gitattributes",
            ".gitmodules",
            "docs/.gitkeep",
            ".gitlab-ci.yml",
            "pages/[...slug].tsx",
            "notes..old",
            ".env.example",
            "api/.env.sample",
            ".ENV.Template",
            ".environment/setup.sh",
            "src/app.environment.ts",
            "src/env.rs",
            "environment.yml",
        ] {
            assert_eq!(refused(path), None, "{path}");
        }
    }

    #[test]
    fn refused_names_are_refused_in_any_case_and_at_any_depth() {
        for (path, pattern) in [
            ("a/../b", ".."),
            ("..", ".."),
            ("a/..", ".."),
            ("a\\..\\b", ".."),
            ("..\\b", ".."),
            ("vendor/library.git/hooks/post-receive", ".git"),
            (".git", ".git"),
            ("sub/.git/config", ".git"),
            (".GIT/hooks/pre-commit", ".git"),
            (".git./config", ".git"),
            (".git::$INDEX_ALLOCATION/config", ".git"),
            (".env", ".env"),
            (".Env", ".env"),
            ("api/.env.local", ".env"),
            (".env.production.local", ".env"),
            (".env-staging", ".env"),
            (".env_old", ".env"),
            (".env2", ".env"),
            (".env~", ".env"),
            (".envrc", ".env"),
            (".envrc.local", ".env"),
            (".envs/.production/.django", ".env"),
            ("deploy/prod.env", ".env"),
            ("prod.env.bak", ".env"),
            // A folder's name does not make a template of what is in it.
            (".env.example/.env", ".env"),
            (".env.example.local", ".env"),
        ] {
            assert_eq!(refused(path).as_deref(), Some(pattern), "{path}");
        }
    }

    #[test]
    fn the_refusal_of_a_file_of_secrets_names_the_rule() {
        let error = PathValidationError::DeniedPattern {
            path: PathBuf::from("types/process.env.d.ts"),
            pattern: ENV.to_string(),
        };
        let said = error.to_string();
        assert!(said.contains("denied pattern '.env'"), "{said}");
        assert!(said.contains("prod.env") && said.contains(".env.example"));
    }

    #[test]
    fn a_pattern_of_ones_own_is_looked_for_anywhere() {
        let validator = PathValidator::new().with_denied_pattern("secret");
        let denied = validator.denied_pattern_in(Path::new("my-secrets/a.txt"));
        assert_eq!(denied, Some("secret"));
    }

    #[test]
    fn validate_succeeds_within_allowed_root() {
        let dir = TempDir::new().unwrap();
        let file_path = dir.path().join("test.txt");
        fs::write(&file_path, "content").unwrap();

        let validator = PathValidator::new()
            .clear_allowed_roots()
            .with_allowed_root(dir.path().to_path_buf());

        let result = validator.validate(&file_path);
        assert!(result.is_ok());
    }

    #[test]
    fn validate_fails_outside_allowed_roots() {
        let allowed_dir = TempDir::new().unwrap();
        let outside_dir = TempDir::new().unwrap();
        let file_path = outside_dir.path().join("test.txt");
        fs::write(&file_path, "content").unwrap();

        let validator = PathValidator::new()
            .clear_allowed_roots()
            .with_allowed_root(allowed_dir.path().to_path_buf());

        let result = validator.validate(&file_path);
        assert!(matches!(
            result,
            Err(PathValidationError::OutsideAllowedRoots { .. })
        ));
    }

    #[test]
    fn validate_catches_path_traversal() {
        let validator = PathValidator::new();
        let result = validator.validate(Path::new("/some/path/../../../etc/passwd"));

        assert!(
            matches!(result, Err(PathValidationError::DeniedPattern { pattern, .. }) if pattern == "..")
        );
    }

    #[test]
    fn validate_catches_git_directory() {
        let dir = TempDir::new().unwrap();
        let git_dir = dir.path().join(".git");
        fs::create_dir(&git_dir).unwrap();

        let validator = PathValidator::new()
            .clear_allowed_roots()
            .with_allowed_root(dir.path().to_path_buf());

        let result = validator.validate(&git_dir);
        assert!(
            matches!(result, Err(PathValidationError::DeniedPattern { pattern, .. }) if pattern == ".git")
        );
    }

    #[test]
    fn validate_catches_env_file() {
        let dir = TempDir::new().unwrap();
        let env_file = dir.path().join(".env");
        fs::write(&env_file, "SECRET=value").unwrap();

        let validator = PathValidator::new()
            .clear_allowed_roots()
            .with_allowed_root(dir.path().to_path_buf());

        let result = validator.validate(&env_file);
        assert!(
            matches!(result, Err(PathValidationError::DeniedPattern { pattern, .. }) if pattern == ".env")
        );
    }

    #[test]
    fn validate_fails_for_nonexistent_path() {
        let dir = TempDir::new().unwrap();
        let validator = PathValidator::new()
            .clear_allowed_roots()
            .with_allowed_root(dir.path().to_path_buf());

        let result = validator.validate(&dir.path().join("nonexistent.txt"));
        assert!(matches!(
            result,
            Err(PathValidationError::CanonicalizeError { .. })
        ));
    }

    #[test]
    fn validate_file_succeeds_for_file() {
        let dir = TempDir::new().unwrap();
        let file_path = dir.path().join("test.txt");
        fs::write(&file_path, "content").unwrap();

        let validator = PathValidator::new()
            .clear_allowed_roots()
            .with_allowed_root(dir.path().to_path_buf());

        let result = validator.validate_file(&file_path);
        assert!(result.is_ok());
    }

    #[test]
    fn validate_file_fails_for_directory() {
        let dir = TempDir::new().unwrap();
        let subdir = dir.path().join("subdir");
        fs::create_dir(&subdir).unwrap();

        let validator = PathValidator::new()
            .clear_allowed_roots()
            .with_allowed_root(dir.path().to_path_buf());

        let result = validator.validate_file(&subdir);
        assert!(
            matches!(result, Err(PathValidationError::CanonicalizeError { reason, .. }) if reason.contains("not a file"))
        );
    }

    #[test]
    fn validate_directory_succeeds_for_directory() {
        let dir = TempDir::new().unwrap();
        let subdir = dir.path().join("subdir");
        fs::create_dir(&subdir).unwrap();

        let validator = PathValidator::new()
            .clear_allowed_roots()
            .with_allowed_root(dir.path().to_path_buf());

        let result = validator.validate_directory(&subdir);
        assert!(result.is_ok());
    }

    #[test]
    fn validate_directory_fails_for_file() {
        let dir = TempDir::new().unwrap();
        let file_path = dir.path().join("test.txt");
        fs::write(&file_path, "content").unwrap();

        let validator = PathValidator::new()
            .clear_allowed_roots()
            .with_allowed_root(dir.path().to_path_buf());

        let result = validator.validate_directory(&file_path);
        assert!(
            matches!(result, Err(PathValidationError::CanonicalizeError { reason, .. }) if reason.contains("not a directory"))
        );
    }

    #[test]
    fn validate_parent_succeeds_for_existing_parent() {
        let dir = TempDir::new().unwrap();
        let new_file = dir.path().join("new_file.txt");

        let validator = PathValidator::new()
            .clear_allowed_roots()
            .with_allowed_root(dir.path().to_path_buf());

        let result = validator.validate_parent(&new_file);
        assert!(result.is_ok());
    }

    #[test]
    fn validate_parent_succeeds_for_nested_new_path() {
        let dir = TempDir::new().unwrap();
        let nested_file = dir.path().join("new_dir").join("nested").join("file.txt");

        let validator = PathValidator::new()
            .clear_allowed_roots()
            .with_allowed_root(dir.path().to_path_buf());

        let result = validator.validate_parent(&nested_file);
        assert!(result.is_ok());
    }

    #[test]
    fn validate_parent_fails_outside_allowed_roots() {
        let allowed_dir = TempDir::new().unwrap();
        let outside_dir = TempDir::new().unwrap();
        let new_file = outside_dir.path().join("new_file.txt");

        let validator = PathValidator::new()
            .clear_allowed_roots()
            .with_allowed_root(allowed_dir.path().to_path_buf());

        let result = validator.validate_parent(&new_file);
        assert!(matches!(
            result,
            Err(PathValidationError::OutsideAllowedRoots { .. })
        ));
    }

    #[test]
    fn clear_denied_patterns_removes_all() {
        let validator = PathValidator::new().clear_denied_patterns();

        assert!(validator.denied_patterns().is_empty());
    }

    #[test]
    fn clear_allowed_roots_removes_all() {
        let validator = PathValidator::new().clear_allowed_roots();

        assert!(validator.allowed_roots().is_empty());
    }

    #[test]
    fn error_display_canonicalize() {
        let err = PathValidationError::CanonicalizeError {
            path: PathBuf::from("/some/path"),
            reason: "No such file or directory".to_string(),
        };
        let msg = err.to_string();
        assert!(msg.contains("/some/path"));
        assert!(msg.contains("No such file"));
        assert!(msg.contains("verify the path exists"));
    }

    #[test]
    fn error_display_outside_roots() {
        let err = PathValidationError::OutsideAllowedRoots {
            path: PathBuf::from("/outside/path"),
            allowed_roots: vec![PathBuf::from("/allowed/root")],
        };
        let msg = err.to_string();
        assert!(msg.contains("/outside/path"));
        assert!(msg.contains("/allowed/root"));
        assert!(msg.contains("outside allowed directories"));
    }

    #[test]
    fn error_display_denied_pattern() {
        let err = PathValidationError::DeniedPattern {
            path: PathBuf::from("/some/.git/config"),
            pattern: ".git".to_string(),
        };
        let msg = err.to_string();
        assert!(msg.contains(".git"));
        assert!(msg.contains("denied pattern"));
        assert!(msg.contains("blocked for security"));
    }

    #[test]
    fn validator_is_clone() {
        let validator = PathValidator::new();
        let cloned = validator.clone();
        assert_eq!(validator.allowed_roots(), cloned.allowed_roots());
    }

    #[test]
    fn validator_default_matches_new() {
        let new_validator = PathValidator::new();
        let default_validator = PathValidator::default();
        assert_eq!(
            new_validator.allowed_roots(),
            default_validator.allowed_roots()
        );
        assert_eq!(
            new_validator.denied_patterns(),
            default_validator.denied_patterns()
        );
    }

    #[cfg(unix)]
    #[test]
    fn validate_resolves_symlinks_within_allowed() {
        let dir = TempDir::new().unwrap();
        let real_file = dir.path().join("real.txt");
        let link = dir.path().join("link.txt");
        fs::write(&real_file, "content").unwrap();
        std::os::unix::fs::symlink(&real_file, &link).unwrap();

        let validator = PathValidator::new()
            .clear_allowed_roots()
            .with_allowed_root(dir.path().to_path_buf());

        let result = validator.validate(&link);
        assert!(result.is_ok());
        // Canonical path should be the real file
        assert_eq!(result.unwrap(), real_file.canonicalize().unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn validate_blocks_symlink_escaping_allowed_root() {
        let allowed_dir = TempDir::new().unwrap();
        let outside_dir = TempDir::new().unwrap();
        let outside_file = outside_dir.path().join("secret.txt");
        fs::write(&outside_file, "secret").unwrap();

        let escape_link = allowed_dir.path().join("escape.txt");
        std::os::unix::fs::symlink(&outside_file, &escape_link).unwrap();

        let validator = PathValidator::new()
            .clear_allowed_roots()
            .with_allowed_root(allowed_dir.path().to_path_buf());

        let result = validator.validate(&escape_link);
        assert!(matches!(
            result,
            Err(PathValidationError::OutsideAllowedRoots { .. })
        ));
    }

    #[cfg(unix)]
    #[test]
    fn a_link_to_a_denied_file_is_refused_whatever_the_link_is_called() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        std::fs::create_dir(root.join(".git")).unwrap();
        std::fs::write(root.join(".git/config"), "[remote]").unwrap();
        std::fs::write(root.join(".env"), "KEY=1").unwrap();
        std::os::unix::fs::symlink(root.join(".git/config"), root.join("settings.txt")).unwrap();
        std::os::unix::fs::symlink(root.join(".env"), root.join("notes.txt")).unwrap();
        std::os::unix::fs::symlink(root.join(".git"), root.join("history")).unwrap();
        // A name that is allowed says nothing about where it leads either.
        std::os::unix::fs::symlink(root.join(".env"), root.join(".env.example")).unwrap();

        let validator = PathValidator::scoped(root.to_path_buf());

        for name in [
            "settings.txt",
            "notes.txt",
            "history",
            "history/config",
            ".env.example",
        ] {
            let refused = validator.validate(&root.join(name));
            assert!(
                matches!(refused, Err(PathValidationError::DeniedPattern { .. })),
                "{name}: {refused:?}"
            );
        }
        // A new file cannot be made in a denied directory through a link
        // either, at any depth.
        for name in ["history/new.txt", "history/hooks/deep/new.txt"] {
            let refused = validator.validate_parent(&root.join(name));
            assert!(
                matches!(refused, Err(PathValidationError::DeniedPattern { .. })),
                "{name}: {refused:?}"
            );
        }
    }

    #[test]
    fn a_root_whose_own_path_has_a_denied_pattern_in_it_still_works() {
        let dir = TempDir::new().unwrap();
        for name in ["site.github.io", ".environments", "notes..old"] {
            let root = dir.path().join(name).join("project");
            std::fs::create_dir_all(root.join("src")).unwrap();
            std::fs::write(root.join("src/main.rs"), "fn main() {}").unwrap();
            std::fs::write(root.join(".env"), "KEY=1").unwrap();

            let validator = PathValidator::scoped(root.clone());

            assert!(
                validator.validate_file(&root.join("src/main.rs")).is_ok(),
                "{name}"
            );
            // The canonical spelling of the same file, which is what a walk
            // that began at a validated path hands back.
            let canonical = root.canonicalize().unwrap().join("src").join("main.rs");
            assert!(validator.validate_file(&canonical).is_ok(), "{name}");
            assert!(
                validator.validate_parent(&root.join("src/new.rs")).is_ok(),
                "{name}"
            );
            // What is denied inside the root is still denied.
            assert!(
                matches!(
                    validator.validate(&root.join(".env")),
                    Err(PathValidationError::DeniedPattern { .. })
                ),
                "{name}"
            );
            assert!(
                matches!(
                    validator.validate(&root.join("src/../.env")),
                    Err(PathValidationError::DeniedPattern { .. })
                ),
                "{name}"
            );
        }
    }

    #[test]
    fn validate_parent_refuses_a_kept_out_folder_that_does_not_exist_yet() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let validator =
            PathValidator::scoped(root.clone()).with_kept_out([root.join("config/app/private")]);

        for refused in ["config/app/private/file", "config/app/private/deeper/file"] {
            assert!(matches!(
                validator.validate_parent(&root.join(refused)),
                Err(PathValidationError::KeptOut { .. })
            ));
        }
        for allowed in ["config/app/file", "config/app/private-notes/file"] {
            assert!(validator.validate_parent(&root.join(allowed)).is_ok());
        }
    }

    #[cfg(unix)]
    #[test]
    fn validate_parent_refuses_a_symlink_to_a_file_that_does_not_exist() {
        let dir = tempfile::tempdir().unwrap();
        let workspace = dir.path().join("workspace");
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        let link = workspace.join("notes.txt");
        std::os::unix::fs::symlink(outside.join("created-outside.txt"), &link).unwrap();
        let validator = PathValidator::scoped(workspace);

        let refused = validator.validate_parent(&link);

        assert!(
            matches!(refused, Err(PathValidationError::CanonicalizeError { .. })),
            "{refused:?}"
        );
    }
}
