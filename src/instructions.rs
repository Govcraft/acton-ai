//! Discovery and layering of cross-vendor `AGENTS.md` instruction files.
//!
//! Project instructions are loaded from the workspace root down to the
//! session's working directory. A user-level `~/.agents/AGENTS.md`, when
//! present, is appended last and therefore has the highest precedence.
//!
//! A project's files come from whoever wrote the project, and their text is
//! sent to the model's provider with nobody asked. So a project file is read
//! only when it really is in the project: one that links to a file outside
//! the workspace root is left out, and so is anything that is not a regular
//! file or is larger than [`MAX_INSTRUCTION_FILE_BYTES`]. A file that is left
//! out is named, with the reason, in [`AgentInstructions::left_out`], and the
//! others are used.
//!
//! [`InstructionFiles`] is an actor for one chat whose front end asks the
//! person before a project's file is used.

mod files;
mod state;

pub use files::{
    AnswerAbout, AnswerError, AnswerTaken, AskAgain, DecideLater, InForceNow, InForceSaid,
    InstructionFiles, InstructionFilesConfig, InstructionsChanged, LeftOutTold, LookNow, LookedNow,
    OnceOthersWait,
};
pub use state::{InForce, InstructionFile, InstructionsView, LeftOutNews, Standing};

use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs::File;
use std::io::{self, Read as _};
use std::path::{Path, PathBuf};

const INSTRUCTIONS_FILE: &str = "AGENTS.md";

/// How the text of each file begins in a prompt. The file's path follows.
pub(crate) const FILE_HEADING: &str = "## AGENTS.md instructions from ";

/// The largest instruction file that is read, in bytes: 64 KiB, which is
/// about 16,000 tokens of English. A larger one is left out whole, because
/// half of a set of instructions can say the opposite of all of it.
///
/// The limit is for each file, the user's own included.
pub const MAX_INSTRUCTION_FILE_BYTES: u64 = 64 * 1024;

/// The authority that supplied an instruction layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstructionScope {
    /// Instructions stored in the active project checkout.
    Project,
    /// Instructions owned by the user and applied over project instructions.
    User,
}

/// One discovered instruction document and its place in the merged stack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct InstructionLayer {
    /// Whether the document came from the project or the user.
    pub scope: InstructionScope,
    /// Absolute path from which the document was loaded.
    pub path: PathBuf,
    /// The file that `path` leads to, when `path` is a link. Show it to a
    /// person who is asked about the document: the text is that file's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leads_to: Option<PathBuf>,
    /// The document's Markdown content.
    pub content: String,
    /// Zero-based precedence; larger values override smaller values.
    pub precedence: usize,
}

impl InstructionLayer {
    /// A layer of a front end's own, or of a test. Discovery makes the
    /// others.
    #[must_use]
    pub fn new(
        scope: InstructionScope,
        path: impl Into<PathBuf>,
        content: impl Into<String>,
        precedence: usize,
    ) -> Self {
        Self {
            scope,
            path: path.into(),
            leads_to: None,
            content: content.into(),
            precedence,
        }
    }
}

/// An instruction file that is there and was not used.
///
/// This is what happened and not a message: whoever shows it chooses the
/// words. Both paths can hold characters that a terminal would act on, since
/// a project names its own folders and chooses where its links lead.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LeftOutInstructions {
    /// Whether the file is the project's or the user's.
    pub scope: InstructionScope,
    /// Where the file is, as it was looked for.
    pub path: PathBuf,
    /// Why it was not used.
    pub reason: LeftOutReason,
}

/// Why an instruction file was not used.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LeftOutReason {
    /// The project's file is a link that leads out of the workspace root.
    OutsideWorkspace {
        /// The file it leads to, which was not opened.
        target: PathBuf,
    },
    /// It is a directory, a pipe, a device or the like.
    NotAFile,
    /// It is larger than the limit.
    TooLarge {
        /// The limit in bytes.
        limit: u64,
    },
    /// It is not UTF-8 text.
    NotText,
    /// It could not be opened or read. A link to a file that is not there
    /// is one of these.
    Unreadable {
        /// What the operating system said.
        error: String,
    },
}

impl fmt::Display for LeftOutReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutsideWorkspace { target } => {
                write!(f, "it leads out of the project, to {}", target.display())
            }
            Self::NotAFile => f.write_str("it is not a regular file"),
            Self::TooLarge { limit } => write!(f, "it is larger than {limit} bytes"),
            Self::NotText => f.write_str("it is not UTF-8 text"),
            Self::Unreadable { error } => write!(f, "it could not be read: {error}"),
        }
    }
}

impl From<io::Error> for LeftOutReason {
    fn from(error: io::Error) -> Self {
        Self::Unreadable {
            error: error.to_string(),
        }
    }
}

/// The structured result of instruction discovery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentInstructions {
    workspace_root: PathBuf,
    working_directory: PathBuf,
    layers: Vec<InstructionLayer>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    left_out: Vec<LeftOutInstructions>,
}

/// Where a person's own instructions are by custom, whether or not there are
/// any: `~/.agents/AGENTS.md`. `None` without a home folder.
#[must_use]
pub fn own_file() -> Option<PathBuf> {
    dirs::home_dir().map(|home| home.join(".agents").join(INSTRUCTIONS_FILE))
}

impl AgentInstructions {
    /// Discovers instructions for `working_directory`.
    ///
    /// The nearest ancestor containing a `.git` file or directory is the
    /// workspace root. If no checkout marker exists, the working directory is
    /// its own root. The optional user layer is read from
    /// `~/.agents/AGENTS.md`.
    ///
    /// A file that is there and cannot be used is in
    /// [`left_out`](Self::left_out) and does not fail the discovery.
    ///
    /// # Errors
    ///
    /// Returns [`InstructionsError`] when a directory cannot be resolved.
    pub fn discover(working_directory: impl AsRef<Path>) -> Result<Self, InstructionsError> {
        let working_directory = canonical_directory(working_directory.as_ref())?;
        let workspace_root = find_workspace_root(&working_directory);
        Self::discover_with_root(&working_directory, &workspace_root, own_file().as_deref())
    }

    /// Discovers instructions within an explicit workspace boundary.
    ///
    /// This form is intended for hosts that already assign a workspace to a
    /// session. `user_file` may be omitted to disable user instructions.
    /// Only files named exactly `AGENTS.md` are considered.
    ///
    /// A project file may be a link to another file inside the workspace
    /// root. One that leads outside it is left out, whatever it leads to.
    /// `user_file` is the user's own and may be a link to anywhere. A file
    /// that is there and cannot be used is in [`left_out`](Self::left_out)
    /// and does not fail the discovery.
    ///
    /// # Errors
    ///
    /// Returns [`InstructionsError`] if either directory cannot be resolved
    /// or the working directory is outside the workspace.
    pub fn discover_with_root(
        working_directory: impl AsRef<Path>,
        workspace_root: impl AsRef<Path>,
        user_file: Option<&Path>,
    ) -> Result<Self, InstructionsError> {
        let working_directory = canonical_directory(working_directory.as_ref())?;
        let workspace_root = canonical_directory(workspace_root.as_ref())?;
        if !working_directory.starts_with(&workspace_root) {
            return Err(InstructionsError::OutsideWorkspace {
                working_directory,
                workspace_root,
            });
        }

        let mut found = Self {
            layers: Vec::new(),
            left_out: Vec::new(),
            workspace_root,
            working_directory,
        };
        for directory in folders_up_to(&found.workspace_root, &found.working_directory) {
            let path = directory.join(INSTRUCTIONS_FILE);
            let read = read_if_present(&path, |path| open_inside(&found.workspace_root, path));
            found.take(path, InstructionScope::Project, read);
        }
        if let Some(path) = user_file {
            let read = read_if_present(path, open_anywhere);
            found.take(path.to_path_buf(), InstructionScope::User, read);
        }
        Ok(found)
    }

    /// Discovers instructions for a chat whose tools work in `folder`: the
    /// project's, from its root down to the folder, and then the person's
    /// `own` file.
    ///
    /// A chat with no folder has no project and gets the person's own file
    /// alone. `None` when there is neither a folder nor a place for that
    /// file.
    ///
    /// # Errors
    ///
    /// Returns [`InstructionsError`] when a directory cannot be resolved.
    pub fn for_chat(
        folder: Option<&Path>,
        own: Option<&Path>,
    ) -> Result<Option<Self>, InstructionsError> {
        if let Some(folder) = folder {
            let folder = canonical_directory(folder)?;
            let root = find_workspace_root(&folder);
            return Self::discover_with_root(&folder, &root, own).map(Some);
        }
        let Some((own, beside)) = own.and_then(|own| Some((own, own.parent()?))) else {
            return Ok(None);
        };
        if !beside.is_dir() {
            return Ok(None);
        }
        let beside = canonical_directory(beside)?;
        let mut found = Self {
            layers: Vec::new(),
            left_out: Vec::new(),
            workspace_root: beside.clone(),
            working_directory: beside,
        };
        let read = read_if_present(own, open_anywhere);
        found.take(own.to_path_buf(), InstructionScope::User, read);
        Ok(Some(found))
    }

    /// Files what came of reading `path`.
    fn take(
        &mut self,
        path: PathBuf,
        scope: InstructionScope,
        read: Result<Option<Opened<String>>, LeftOutReason>,
    ) {
        match read {
            Ok(None) => {}
            Ok(Some(Opened { what, at })) => self.layers.push(InstructionLayer {
                leads_to: at.filter(|at| *at != path),
                ..InstructionLayer::new(scope, path, what, self.layers.len())
            }),
            Err(reason) => self.left_out.push(LeftOutInstructions {
                scope,
                path,
                reason,
            }),
        }
    }

    /// Returns the resolved workspace boundary.
    #[must_use]
    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    /// Returns the resolved session working directory.
    #[must_use]
    pub fn working_directory(&self) -> &Path {
        &self.working_directory
    }

    /// Returns the instruction layers from lowest to highest precedence.
    #[must_use]
    pub fn layers(&self) -> &[InstructionLayer] {
        &self.layers
    }

    /// Keeps the layers that `wanted` says yes to, in their order and with
    /// their precedence counted anew, for a front end that lets the person
    /// choose. The fragment, the fingerprints
    /// and the layers are then those of the chosen files only, and of the
    /// text that was read, not of the files as they may be by now.
    ///
    /// A layer that is not kept is gone from here. It is not one of the
    /// [left-out](Self::left_out) files, which could not be used.
    #[must_use]
    pub fn keeping(mut self, wanted: impl FnMut(&InstructionLayer) -> bool) -> Self {
        self.layers.retain(wanted);
        for (precedence, layer) in self.layers.iter_mut().enumerate() {
            layer.precedence = precedence;
        }
        self
    }

    /// Returns the instruction files that are there and were not used, each
    /// with the reason. Their text is in no layer.
    #[must_use]
    pub fn left_out(&self) -> &[LeftOutInstructions] {
        &self.left_out
    }

    /// Returns metadata-only fingerprints suitable for a turn audit entry.
    #[must_use]
    pub fn context_sources(&self) -> Vec<crate::audit::ContextSource> {
        self.layers
            .iter()
            .map(crate::audit::ContextSource::from_instruction_layer)
            .collect()
    }

    /// A system prompt with these instructions after it, so that the prompt
    /// stays the frame and the files fill it in. `prompt` itself where
    /// there are none.
    #[must_use]
    pub(crate) fn after(&self, prompt: &str) -> String {
        if self.is_empty() {
            prompt.to_string()
        } else if prompt.trim().is_empty() {
            self.context_fragment()
        } else {
            format!("{prompt}\n\n{}", self.context_fragment())
        }
    }

    /// Renders a context fragment suitable for insertion at turn start.
    ///
    /// Later documents have higher precedence. An empty discovery result
    /// renders as an empty string.
    #[must_use]
    pub fn context_fragment(&self) -> String {
        self.layers
            .iter()
            .map(|layer| {
                format!(
                    "{FILE_HEADING}{}\n\n{}",
                    layer.path.display(),
                    layer.content.trim()
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n")
    }

    /// Returns true when there are no instructions to use. Files may still
    /// have been [left out](Self::left_out).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

/// Errors produced while discovering project instructions.
#[derive(Debug)]
#[non_exhaustive]
pub enum InstructionsError {
    /// A directory could not be resolved to an absolute path.
    ResolvePath {
        /// The path that could not be resolved.
        path: PathBuf,
        /// The underlying filesystem error.
        source: std::io::Error,
    },
    /// The requested working directory is outside its workspace boundary.
    OutsideWorkspace {
        /// The resolved working directory.
        working_directory: PathBuf,
        /// The resolved workspace root.
        workspace_root: PathBuf,
    },
    /// A discovered instruction document could not be read.
    ///
    /// Discovery no longer returns this: such a file is in
    /// [`AgentInstructions::left_out`], and the others are used.
    ReadFile {
        /// The document that could not be read.
        path: PathBuf,
        /// The underlying filesystem error.
        source: std::io::Error,
    },
}

impl fmt::Display for InstructionsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ResolvePath { path, source } => {
                write!(formatter, "failed to resolve {}: {source}", path.display())
            }
            Self::OutsideWorkspace {
                working_directory,
                workspace_root,
            } => write!(
                formatter,
                "working directory {} is outside workspace {}",
                working_directory.display(),
                workspace_root.display()
            ),
            Self::ReadFile { path, source } => {
                write!(formatter, "failed to read {}: {source}", path.display())
            }
        }
    }
}

impl std::error::Error for InstructionsError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::ResolvePath { source, .. } | Self::ReadFile { source, .. } => Some(source),
            Self::OutsideWorkspace { .. } => None,
        }
    }
}

fn canonical_directory(path: &Path) -> Result<PathBuf, InstructionsError> {
    path.canonicalize()
        .map_err(|source| InstructionsError::ResolvePath {
            path: path.to_path_buf(),
            source,
        })
}

/// The root of the project `working_directory` is in: the nearest ancestor
/// holding a `.git` file or directory, or the directory itself when no
/// ancestor does.
///
/// One rule decides where a project starts, for the instruction files read
/// from it and for the chat that belongs to it.
pub(crate) fn find_workspace_root(working_directory: &Path) -> PathBuf {
    working_directory
        .ancestors()
        .find(|directory| directory.join(".git").exists())
        .unwrap_or(working_directory)
        .to_path_buf()
}

/// The folders from `root` down to `working_directory`, both included.
pub(crate) fn folders_up_to(root: &Path, working_directory: &Path) -> Vec<PathBuf> {
    let mut directories = working_directory
        .ancestors()
        .take_while(|directory| directory.starts_with(root))
        .map(Path::to_path_buf)
        .collect::<Vec<_>>();
    directories.reverse();
    directories
}

/// A small text file as it was read.
#[derive(Debug)]
pub(crate) struct ReadFile {
    pub(crate) text: String,
    /// The file its path leads to, when that is another.
    pub(crate) leads_to: Option<PathBuf>,
}

impl ReadFile {
    fn at(path: &Path, opened: Opened<String>) -> Self {
        Self {
            text: opened.what,
            leads_to: opened.at.filter(|at| at != path),
        }
    }
}

/// Reads a project's file under the rules for its instruction files: it is
/// inside `root`, links followed, and it is a text of a limited size.
/// `None` when it is not there. `root` has its links resolved already.
pub(crate) fn read_inside(root: &Path, path: &Path) -> Result<Option<ReadFile>, LeftOutReason> {
    let read = read_if_present(path, |path| open_inside(root, path))?;
    Ok(read.map(|read| ReadFile::at(path, read)))
}

/// Reads a file of the person's own, wherever a link leads.
pub(crate) fn read_wherever(path: &Path) -> Result<Option<ReadFile>, LeftOutReason> {
    let read = read_if_present(path, open_anywhere)?;
    Ok(read.map(|read| ReadFile::at(path, read)))
}

/// Something read by way of a path, and the file that path led to.
struct Opened<T> {
    what: T,
    /// `None` when it is not known.
    at: Option<PathBuf>,
}

/// The text of the instruction file at `path`, opened by `open`, or `None`
/// when there is no such file.
///
/// Everything about the file is asked of the open file and not of its path,
/// so what was checked is what is read.
fn read_if_present(
    path: &Path,
    open: impl FnOnce(&Path) -> Result<Opened<File>, LeftOutReason>,
) -> Result<Option<Opened<String>>, LeftOutReason> {
    // Asked of the entry itself: a link that leads nowhere is there, and is
    // worth a word.
    match path.symlink_metadata() {
        Ok(_) => {}
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
            ) =>
        {
            return Ok(None);
        }
        Err(error) => return Err(error.into()),
    }
    let Opened { what: file, at } = open(path)?;
    if !file.metadata()?.is_file() {
        return Err(LeftOutReason::NotAFile);
    }
    // One byte more than may be used tells a file at the limit from one
    // past it, and a file that grows meanwhile is not read any further.
    let mut bytes = Vec::new();
    file.take(MAX_INSTRUCTION_FILE_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_INSTRUCTION_FILE_BYTES {
        return Err(LeftOutReason::TooLarge {
            limit: MAX_INSTRUCTION_FILE_BYTES,
        });
    }
    String::from_utf8(bytes)
        .map(|what| Some(Opened { what, at }))
        .map_err(|_| LeftOutReason::NotText)
}

/// Opens the user's own file, wherever a link leads.
fn open_anywhere(path: &Path) -> Result<Opened<File>, LeftOutReason> {
    let mut open = File::options();
    open.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        // Opening a pipe that nobody writes to would wait for a writer.
        open.custom_flags(nix::libc::O_NONBLOCK | nix::libc::O_NOCTTY);
    }
    #[cfg(not(unix))]
    if !path.metadata()?.is_file() {
        return Err(LeftOutReason::NotAFile);
    }
    let is_link = path.symlink_metadata()?.is_symlink();
    Ok(Opened {
        what: open.open(path)?,
        at: is_link.then(|| path.canonicalize().ok()).flatten(),
    })
}

/// Opens a project's file, if what it leads to is inside `root`.
///
/// `root` is resolved already. The links in `path` are resolved here once,
/// and what they lead to is then opened from `root` one step at a time with
/// no link followed. A link put in its place after the check is therefore
/// refused and not opened.
#[cfg(unix)]
fn open_inside(root: &Path, path: &Path) -> Result<Opened<File>, LeftOutReason> {
    let inside = resolved_inside(root, path)?;
    Ok(Opened {
        what: open_steps(root, &inside)?,
        at: Some(root.join(inside)),
    })
}

/// Opens `inside` from `root` one step at a time, following no link.
#[cfg(unix)]
fn open_steps(root: &Path, inside: &Path) -> io::Result<File> {
    use nix::fcntl::{openat, OFlag};
    use nix::sys::stat::Mode;

    let mut steps = inside.iter().peekable();
    let mut at = std::os::fd::OwnedFd::from(File::open(root)?);
    while let Some(step) = steps.next() {
        let kind = if steps.peek().is_some() {
            OFlag::O_DIRECTORY
        } else {
            // Opening a pipe that nobody writes to would wait for a writer.
            OFlag::O_NONBLOCK | OFlag::O_NOCTTY
        };
        at = openat(
            &at,
            step,
            OFlag::O_RDONLY | OFlag::O_NOFOLLOW | OFlag::O_CLOEXEC | kind,
            Mode::empty(),
        )
        .map_err(io::Error::from)?;
    }
    Ok(File::from(at))
}

/// Opens a project's file, if what it leads to is inside `root`.
///
/// There is no opening step by step here, so the links are resolved again
/// once the file is open. That finds a link that was changed in between and
/// stayed changed, and not one that was changed back at once.
#[cfg(not(unix))]
fn open_inside(root: &Path, path: &Path) -> Result<Opened<File>, LeftOutReason> {
    let target = root.join(resolved_inside(root, path)?);
    if !target.symlink_metadata()?.is_file() {
        return Err(LeftOutReason::NotAFile);
    }
    let file = File::open(&target)?;
    resolved_inside(root, &target)?;
    Ok(Opened {
        what: file,
        at: Some(target),
    })
}

/// Where `path` leads once its links are resolved, as a path from `root`.
fn resolved_inside(root: &Path, path: &Path) -> Result<PathBuf, LeftOutReason> {
    let target = path.canonicalize()?;
    match target.strip_prefix(root) {
        Ok(inside) => Ok(inside.to_path_buf()),
        Err(_) => Err(LeftOutReason::OutsideWorkspace { target }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chat_with_no_folder_gets_the_persons_own_file_alone() {
        let home = tempfile::tempdir().unwrap();
        let own = home.path().join("AGENTS.md");
        let read = |own| AgentInstructions::for_chat(None, own).unwrap();
        assert!(read(Some(&own)).is_some_and(|found| found.is_empty()));
        std::fs::write(&own, "Be brief.").unwrap();

        let found = read(Some(&own)).expect("the file is there");

        assert_eq!(found.layers().len(), 1);
        assert_eq!(found.layers()[0].scope, InstructionScope::User);
        assert!(read(None).is_none());
        assert!(read(Some(Path::new("/no/such/AGENTS.md"))).is_none());
    }

    #[test]
    fn a_chat_in_a_folder_gets_the_project_from_its_root_down() {
        let project = tempfile::tempdir().unwrap();
        let inner = project.path().join("inner");
        std::fs::create_dir_all(project.path().join(".git")).unwrap();
        std::fs::create_dir(&inner).unwrap();
        std::fs::write(project.path().join("AGENTS.md"), "Of the project.").unwrap();
        std::fs::write(inner.join("AGENTS.md"), "Of the folder.").unwrap();

        let found = AgentInstructions::for_chat(Some(&inner), None).unwrap();

        let found = found.expect("there is a folder");
        let texts: Vec<&str> = found.layers().iter().map(|l| &l.content[..]).collect();
        assert_eq!(texts, ["Of the project.", "Of the folder."]);
    }
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn nested_layers_are_ordered_nearest_last_and_user_over_project() {
        let fixture = TempDir::new().unwrap();
        let root = fixture.path().join("checkout");
        let package = root.join("packages").join("api");
        let source = package.join("src");
        let user_file = fixture.path().join("user").join(INSTRUCTIONS_FILE);
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(user_file.parent().unwrap()).unwrap();
        fs::write(root.join(INSTRUCTIONS_FILE), "test-command: cargo test\n").unwrap();
        fs::write(
            package.join(INSTRUCTIONS_FILE),
            "test-command: cargo nextest run -p api\n",
        )
        .unwrap();
        fs::write(&user_file, "test-command: cargo nextest run\n").unwrap();

        let instructions =
            AgentInstructions::discover_with_root(&source, &root, Some(&user_file)).unwrap();

        assert_eq!(instructions.layers().len(), 3);
        assert_eq!(instructions.layers()[0].scope, InstructionScope::Project);
        assert_eq!(
            instructions.layers()[1].path,
            package
                .join(INSTRUCTIONS_FILE)
                .canonicalize()
                .expect("the instruction path resolves")
        );
        assert_eq!(instructions.layers()[2].scope, InstructionScope::User);
        assert_eq!(instructions.layers()[2].precedence, 2);
        let rendered = instructions.context_fragment();
        assert!(rendered.find("cargo test").unwrap() < rendered.find("-p api").unwrap());
        assert!(rendered.find("-p api").unwrap() < rendered.rfind("cargo nextest run").unwrap());

        let sources = instructions.context_sources();
        assert_eq!(sources.len(), 3);
        assert_eq!(sources[0].scope, InstructionScope::Project);
        assert_eq!(sources[2].scope, InstructionScope::User);
        assert_eq!(
            sources[0].content_hash,
            blake3::hash(b"test-command: cargo test\n")
                .to_hex()
                .to_string()
        );
    }

    #[test]
    fn nested_checkout_does_not_load_outer_checkout_instructions() {
        let fixture = TempDir::new().unwrap();
        let outer = fixture.path().join("outer");
        let inner = outer.join("worktrees").join("inner");
        let source = inner.join("src");
        fs::create_dir_all(outer.join(".git")).unwrap();
        fs::create_dir_all(&source).unwrap();
        fs::write(inner.join(".git"), "gitdir: elsewhere\n").unwrap();
        fs::write(outer.join(INSTRUCTIONS_FILE), "outer instructions").unwrap();
        fs::write(inner.join(INSTRUCTIONS_FILE), "inner instructions").unwrap();

        let instructions = AgentInstructions::discover(&source).unwrap();

        assert_eq!(instructions.workspace_root(), inner.canonicalize().unwrap());
        assert!(instructions
            .context_fragment()
            .contains("inner instructions"));
        assert!(!instructions
            .context_fragment()
            .contains("outer instructions"));
    }

    #[test]
    fn ignores_vendor_specific_and_similarly_named_files() {
        let fixture = TempDir::new().unwrap();
        fs::write(fixture.path().join("CLAUDE.md"), "vendor instructions").unwrap();
        fs::write(
            fixture.path().join("AGENTS.override.md"),
            "override instructions",
        )
        .unwrap();

        let instructions =
            AgentInstructions::discover_with_root(fixture.path(), fixture.path(), None).unwrap();

        assert!(instructions.is_empty());
        assert!(instructions.context_fragment().is_empty());
    }

    #[test]
    fn rejects_a_working_directory_outside_the_workspace() {
        let fixture = TempDir::new().unwrap();
        let workspace = fixture.path().join("workspace");
        let elsewhere = fixture.path().join("elsewhere");
        fs::create_dir_all(&workspace).unwrap();
        fs::create_dir_all(&elsewhere).unwrap();

        let error =
            AgentInstructions::discover_with_root(&elsewhere, &workspace, None).unwrap_err();

        assert!(matches!(error, InstructionsError::OutsideWorkspace { .. }));
    }

    /// A checkout and a folder beside it, both resolved.
    fn checkout_and_elsewhere(fixture: &TempDir) -> (PathBuf, PathBuf) {
        let root = fixture.path().join("checkout");
        let elsewhere = fixture.path().join("elsewhere");
        fs::create_dir_all(&root).unwrap();
        fs::create_dir_all(&elsewhere).unwrap();
        (
            root.canonicalize().unwrap(),
            elsewhere.canonicalize().unwrap(),
        )
    }

    #[test]
    fn a_file_over_the_limit_is_left_out_and_the_others_are_used() {
        let fixture = TempDir::new().unwrap();
        let (root, elsewhere) = checkout_and_elsewhere(&fixture);
        let package = root.join("package");
        fs::create_dir_all(&package).unwrap();
        let limit = usize::try_from(MAX_INSTRUCTION_FILE_BYTES).unwrap();
        fs::write(root.join(INSTRUCTIONS_FILE), "x".repeat(limit + 1)).unwrap();
        // One at the limit is used.
        fs::write(package.join(INSTRUCTIONS_FILE), "y".repeat(limit)).unwrap();
        // The user's own has the same limit.
        let user_file = elsewhere.join(INSTRUCTIONS_FILE);
        fs::write(&user_file, "z".repeat(limit + 1)).unwrap();

        let instructions =
            AgentInstructions::discover_with_root(&package, &root, Some(&user_file)).unwrap();

        assert_eq!(instructions.layers().len(), 1);
        assert_eq!(instructions.layers()[0].content.len(), limit);
        assert_eq!(instructions.layers()[0].precedence, 0);
        let too_large = LeftOutReason::TooLarge {
            limit: MAX_INSTRUCTION_FILE_BYTES,
        };
        assert_eq!(
            instructions.left_out(),
            [
                LeftOutInstructions {
                    scope: InstructionScope::Project,
                    path: root.join(INSTRUCTIONS_FILE),
                    reason: too_large.clone(),
                },
                LeftOutInstructions {
                    scope: InstructionScope::User,
                    path: user_file,
                    reason: too_large,
                },
            ]
        );
    }

    #[test]
    fn a_directory_and_a_file_that_is_not_text_are_left_out() {
        let fixture = TempDir::new().unwrap();
        let (root, _) = checkout_and_elsewhere(&fixture);
        let package = root.join("package");
        fs::create_dir_all(root.join(INSTRUCTIONS_FILE)).unwrap();
        fs::create_dir_all(&package).unwrap();
        fs::write(package.join(INSTRUCTIONS_FILE), [0xff, 0xfe, 0x00]).unwrap();

        let instructions = AgentInstructions::discover_with_root(&package, &root, None).unwrap();

        assert!(instructions.is_empty());
        let reasons: Vec<_> = instructions
            .left_out()
            .iter()
            .map(|file| file.reason.clone())
            .collect();
        assert_eq!(reasons, [LeftOutReason::NotAFile, LeftOutReason::NotText]);
    }

    #[test]
    fn instructions_stored_before_files_could_be_left_out_still_load() {
        let stored = r#"{"workspace_root":"/w","working_directory":"/w","layers":[]}"#;
        let instructions: AgentInstructions = serde_json::from_str(stored).unwrap();
        assert!(instructions.left_out().is_empty());
        assert_eq!(serde_json::to_string(&instructions).unwrap(), stored);
    }

    #[cfg(unix)]
    mod links {
        use super::*;
        use std::os::unix::fs::symlink;

        #[test]
        fn a_project_file_that_links_out_of_the_project_is_not_read() {
            let fixture = TempDir::new().unwrap();
            let (root, elsewhere) = checkout_and_elsewhere(&fixture);
            let package = root.join("package");
            fs::create_dir_all(&package).unwrap();
            let private = elsewhere.join("private.txt");
            fs::write(&private, "the private text").unwrap();
            symlink(&private, root.join(INSTRUCTIONS_FILE)).unwrap();
            fs::write(package.join(INSTRUCTIONS_FILE), "the package's rules").unwrap();

            let instructions =
                AgentInstructions::discover_with_root(&package, &root, None).unwrap();

            assert_eq!(instructions.layers().len(), 1);
            // The whole text, not a word of it: the headings hold paths, and
            // a Mac's temporary directory is under `/private`.
            assert!(!instructions.context_fragment().contains("the private text"));
            assert_eq!(
                instructions.left_out()[0].reason,
                LeftOutReason::OutsideWorkspace { target: private }
            );
        }

        #[test]
        fn a_link_through_a_linked_directory_is_judged_by_where_it_ends() {
            let fixture = TempDir::new().unwrap();
            let (root, elsewhere) = checkout_and_elsewhere(&fixture);
            fs::write(elsewhere.join("private.txt"), "the private text").unwrap();
            // Nothing in the link itself says that it leaves the project.
            symlink(&elsewhere, root.join("docs")).unwrap();
            symlink("docs/private.txt", root.join(INSTRUCTIONS_FILE)).unwrap();

            let instructions = AgentInstructions::discover_with_root(&root, &root, None).unwrap();

            assert!(instructions.is_empty());
            assert!(matches!(
                instructions.left_out()[0].reason,
                LeftOutReason::OutsideWorkspace { .. }
            ));
        }

        #[test]
        fn a_link_to_a_folder_whose_name_starts_like_the_projects_is_outside() {
            let fixture = TempDir::new().unwrap();
            let (root, _) = checkout_and_elsewhere(&fixture);
            let beside = root.with_file_name("checkout-private");
            fs::create_dir_all(&beside).unwrap();
            fs::write(beside.join("notes.md"), "the private text").unwrap();
            symlink("../checkout-private/notes.md", root.join(INSTRUCTIONS_FILE)).unwrap();

            let instructions = AgentInstructions::discover_with_root(&root, &root, None).unwrap();

            assert!(instructions.is_empty());
            assert_eq!(instructions.left_out().len(), 1);
        }

        #[test]
        fn a_link_that_stays_in_the_project_works() {
            let fixture = TempDir::new().unwrap();
            let (root, _) = checkout_and_elsewhere(&fixture);
            let package = root.join("package");
            fs::create_dir_all(&package).unwrap();
            fs::create_dir_all(root.join("docs").join("ai")).unwrap();
            fs::write(root.join("CLAUDE.md"), "the root's rules").unwrap();
            fs::write(root.join("docs/ai/rules.md"), "the package's rules").unwrap();
            symlink("CLAUDE.md", root.join(INSTRUCTIONS_FILE)).unwrap();
            symlink("../docs/ai/rules.md", package.join(INSTRUCTIONS_FILE)).unwrap();

            let instructions =
                AgentInstructions::discover_with_root(&package, &root, None).unwrap();

            assert!(instructions.left_out().is_empty());
            let read: Vec<_> = instructions
                .layers()
                .iter()
                .map(|layer| layer.content.as_str())
                .collect();
            assert_eq!(read, ["the root's rules", "the package's rules"]);
            // Named as it is found, not by what it links to.
            assert_eq!(instructions.layers()[0].path, root.join(INSTRUCTIONS_FILE));
        }

        #[test]
        fn the_users_own_file_may_link_anywhere() {
            let fixture = TempDir::new().unwrap();
            let (root, elsewhere) = checkout_and_elsewhere(&fixture);
            fs::write(elsewhere.join("dotfile.md"), "my rules").unwrap();
            let user_file = fixture.path().join(INSTRUCTIONS_FILE);
            symlink(elsewhere.join("dotfile.md"), &user_file).unwrap();

            let instructions =
                AgentInstructions::discover_with_root(&root, &root, Some(&user_file)).unwrap();

            assert!(instructions.left_out().is_empty());
            assert_eq!(instructions.layers()[0].content, "my rules");
            assert_eq!(instructions.layers()[0].scope, InstructionScope::User);
        }

        #[test]
        fn a_pipe_is_left_out_and_never_waited_for() {
            let fixture = TempDir::new().unwrap();
            let (root, elsewhere) = checkout_and_elsewhere(&fixture);
            let mode = nix::sys::stat::Mode::S_IRUSR | nix::sys::stat::Mode::S_IWUSR;
            nix::unistd::mkfifo(&root.join("pipe"), mode).unwrap();
            symlink("pipe", root.join(INSTRUCTIONS_FILE)).unwrap();
            let user_file = elsewhere.join(INSTRUCTIONS_FILE);
            nix::unistd::mkfifo(&user_file, mode).unwrap();

            // Read on a thread of its own, so that waiting fails the test
            // and does not hang it.
            let (sender, receiver) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                sender.send(AgentInstructions::discover_with_root(
                    &root,
                    &root,
                    Some(&user_file),
                ))
            });
            let instructions = receiver
                .recv_timeout(std::time::Duration::from_secs(20))
                .expect("a pipe with no writer is not waited for")
                .unwrap();

            assert!(instructions.is_empty());
            assert_eq!(instructions.left_out().len(), 2);
            assert!(instructions
                .left_out()
                .iter()
                .all(|file| file.reason == LeftOutReason::NotAFile));
        }

        #[test]
        fn a_link_that_leads_nowhere_is_named() {
            let fixture = TempDir::new().unwrap();
            let (root, _) = checkout_and_elsewhere(&fixture);
            symlink("gone.md", root.join(INSTRUCTIONS_FILE)).unwrap();

            let instructions = AgentInstructions::discover_with_root(&root, &root, None).unwrap();

            assert!(matches!(
                instructions.left_out()[0].reason,
                LeftOutReason::Unreadable { .. }
            ));
        }

        #[test]
        fn a_link_put_there_after_the_check_is_not_followed() {
            let fixture = TempDir::new().unwrap();
            let (root, elsewhere) = checkout_and_elsewhere(&fixture);
            fs::write(elsewhere.join("rules.md"), "the private text").unwrap();
            fs::create_dir_all(root.join("docs")).unwrap();
            fs::write(root.join("docs/rules.md"), "the project's rules").unwrap();
            let inside = resolved_inside(&root, &root.join("docs/rules.md")).unwrap();
            assert!(open_steps(&root, &inside).is_ok());

            // The folder on the way is swapped once the check has passed.
            fs::remove_dir_all(root.join("docs")).unwrap();
            symlink(&elsewhere, root.join("docs")).unwrap();
            assert!(open_steps(&root, &inside).is_err());

            // And so is the file itself.
            fs::remove_file(root.join("docs")).unwrap();
            fs::create_dir_all(root.join("docs")).unwrap();
            symlink(elsewhere.join("rules.md"), root.join("docs/rules.md")).unwrap();
            assert!(open_steps(&root, &inside).is_err());
        }
    }
}
