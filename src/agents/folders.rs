//! The folders agents are kept in, and what is done to the files there.
//!
//! Everything here blocks. [`AgentKeeper`](super::AgentKeeper) calls it
//! beside its mailbox.

use std::fmt;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::file::{AgentFile, AgentFileError};
use super::list::{AgentList, AgentProblem, AgentSource, FoundAgent, WhyNoAgent};
use crate::agreements::FileShown;
use crate::instructions::{
    find_workspace_root, folders_up_to, read_inside, read_wherever, LeftOutReason, ReadFile,
    Standing, MAX_INSTRUCTION_FILE_BYTES,
};

/// What an agent's file is called after its name.
const ENDING: &str = "md";
/// The most files of one folder that are looked at.
const MOST_IN_A_FOLDER: usize = 256;
/// Where agents are, in a home folder and in a project.
const PLACE: [&str; 2] = [".agents", "agents"];

/// Which folders to read agents from.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use = "nothing is read until it is given to AgentKeeper::spawn"]
pub struct AgentFolders {
    answers: PathBuf,
    own: Option<PathBuf>,
    project: Option<PathBuf>,
}

/// Where a person keeps their own agents: `~/.agents/agents`. `None` without
/// a home folder.
///
/// What is in it is used without a question, so no tool of a model may write
/// there. A [safe start](crate::facade::ActonAIBuilder::safe_start) sees to
/// that for the file tools.
#[must_use]
pub fn own_folder() -> Option<PathBuf> {
    Some(in_place(&dirs::home_dir()?))
}

fn in_place(folder: &Path) -> PathBuf {
    folder.join(PLACE[0]).join(PLACE[1])
}

impl AgentFolders {
    /// No folder yet. What the person says about files that others can write
    /// is kept in the file `answers`:
    /// [`shared_file`](crate::agreements::shared_file) is the one that every
    /// application here can share.
    pub fn new(answers: impl Into<PathBuf>) -> Self {
        Self {
            answers: answers.into(),
            own: None,
            project: None,
        }
    }

    /// The person's own agents, in [`own_folder`].
    pub fn with_own(self) -> Self {
        match own_folder() {
            Some(folder) => self.with_own_in(folder),
            None => self,
        }
    }

    /// The person's own agents, in this folder. It need not be there.
    ///
    /// They are used without a question. One that is a link out of the
    /// folder waits for the person's word, as a project's does: nobody keeps
    /// a model's tools from changing the file it leads to.
    pub fn with_own_in(mut self, folder: impl Into<PathBuf>) -> Self {
        self.own = Some(folder.into());
        self
    }

    /// The agents of the project that `folder` is in: in `.agents/agents`,
    /// from there up to the root of the checkout. Each waits for the person's
    /// word, and does so again when its file changes.
    pub fn with_project(mut self, folder: impl Into<PathBuf>) -> Self {
        self.project = Some(folder.into());
        self
    }

    pub(super) fn answers(&self) -> &Path {
        &self.answers
    }

    /// The folder worked in and the root of its checkout, with their links
    /// resolved.
    fn project(&self) -> Option<(PathBuf, PathBuf)> {
        let folder = self.project.as_ref()?.canonicalize().ok()?;
        Some((find_workspace_root(&folder), folder))
    }

    /// Reads the files. Whether a file that needs the person's word has it
    /// is not known here: it is [`Standing::Unread`].
    pub(super) fn find(&self) -> Found {
        let mut found = Found::default();
        let own = self.own.as_deref().and_then(|own| own.canonicalize().ok());
        if let Some(own) = &own {
            found.look_in(own, AgentSource::Own, |path| {
                let read = read_wherever(path)?;
                let leads_to = read.as_ref().and_then(|read| read.leads_to.as_ref());
                let standing = match leads_to {
                    Some(target) if !target.starts_with(own) => Standing::Unread,
                    _ => Standing::Own,
                };
                Ok(read.map(|read| (read, standing)))
            });
        }
        if let Some((root, folder)) = self.project() {
            // The agents closest to the work come first.
            for at in folders_up_to(&root, &folder).into_iter().rev() {
                let theirs = in_place(&at);
                // Somebody works in their home folder.
                if own.is_some() && theirs.canonicalize().ok() == own {
                    continue;
                }
                found.look_in(&theirs, AgentSource::Project, |path| {
                    let read = read_inside(&root, path)?;
                    Ok(read.map(|read| (read, Standing::Unread)))
                });
            }
        }
        found
    }

    /// Writes the agent in `text`, and returns its file as it is then.
    pub(super) fn save(
        &self,
        list: &AgentList,
        to: &SaveAgentTo,
        text: &str,
    ) -> Result<FileShown, AgentChangeError> {
        let (source, over) = match to {
            SaveAgentTo::New(source) => (*source, None),
            SaveAgentTo::Over(shown) => (self.source_of(list, shown)?, Some(shown)),
        };
        let called = over.map_or(String::new(), |shown| stem(&shown.path));
        if text.len() as u64 > MAX_INSTRUCTION_FILE_BYTES {
            // It would not be read again.
            let limit = MAX_INSTRUCTION_FILE_BYTES;
            return Err(AgentChangeError::LeftOut(LeftOutReason::TooLarge { limit }));
        }
        let agent = AgentFile::parse(text, &called).map_err(AgentChangeError::NotAnAgent)?;
        // The person's own and a project's may share a name. Which of them a
        // chat gets is settled as they are found.
        let theirs = list.all().filter(|other| other.source == source);
        let others = theirs.filter(|other| over.is_none_or(|over| over.path != other.shown.path));
        if let Some(has_it) = others.into_iter().find(|a| a.agent.name == agent.name) {
            let by = has_it.shown.path.clone();
            return Err(AgentChangeError::NameTaken { by });
        }
        let Some(over) = over else {
            let folder = self.folder_of(source)?;
            let path = folder.join(&agent.name).with_extension(ENDING);
            write(&path, text, source, None).map_err(|error| at(&path, error))?;
            return Ok(FileShown::new(path, text));
        };
        self.is_as_shown(source, over)?;
        // A file that was called after its agent still is. A link keeps its
        // name: a file in its place would be used without the person's word.
        let was = list.all().find(|a| a.shown.path == over.path);
        let renamed = was.is_some_and(|was| was.agent.name == called)
            && agent.name != called
            && over.leads_to.is_none();
        if renamed {
            let path = over.path.with_file_name(format!("{}.{ENDING}", agent.name));
            write(&path, text, source, None).map_err(|error| at(&path, error))?;
            if let Err(error) = std::fs::remove_file(&over.path) {
                // One agent, one file: the old one stays, so the new one goes.
                let _ = std::fs::remove_file(&path);
                return Err(at(&over.path, error));
            }
            return Ok(FileShown::new(path, text));
        }
        // A link stays one, and the file it leads to is changed.
        let file = over.leads_to.as_ref().unwrap_or(&over.path);
        write(file, text, source, Some(file)).map_err(|error| at(file, error))?;
        let shown = FileShown::new(&over.path, text);
        Ok(match &over.leads_to {
            Some(target) => shown.leading_to(target),
            None => shown,
        })
    }

    /// Takes the file away. Where it is a link, the link alone.
    pub(super) fn remove(
        &self,
        list: &AgentList,
        shown: &FileShown,
    ) -> Result<(), AgentChangeError> {
        self.is_as_shown(self.source_of(list, shown)?, shown)?;
        std::fs::remove_file(&shown.path).map_err(|error| at(&shown.path, error))
    }

    /// Whose the file is. Only those that were found can be changed.
    fn source_of(
        &self,
        list: &AgentList,
        shown: &FileShown,
    ) -> Result<AgentSource, AgentChangeError> {
        let agents = list.iter().map(|a| (&a.shown.path, a.source));
        let problems = list.problems().iter().map(|p| (&p.path, p.source));
        agents
            .chain(problems)
            .find(|(path, _)| **path == shown.path)
            .map(|(_, source)| source)
            .ok_or(AgentChangeError::NotFound)
    }

    /// Whether the file still says what the person was shown.
    fn is_as_shown(&self, source: AgentSource, shown: &FileShown) -> Result<(), AgentChangeError> {
        let read = match (source, self.project()) {
            (AgentSource::Own, _) => read_wherever(&shown.path),
            (AgentSource::Project, Some((root, _))) => read_inside(&root, &shown.path),
            (AgentSource::Project, None) => return Err(AgentChangeError::NotFound),
        };
        let now = read
            .map_err(AgentChangeError::LeftOut)?
            .ok_or(AgentChangeError::NotFound)?;
        if now.shown(&shown.path) == *shown {
            return Ok(());
        }
        let text = now.text.into();
        Err(AgentChangeError::ChangedSince { text })
    }

    /// Where a new agent goes. The folder is there afterwards.
    fn folder_of(&self, source: AgentSource) -> Result<PathBuf, AgentChangeError> {
        match source {
            AgentSource::Own => {
                let own = self.own.as_deref().ok_or(AgentChangeError::NoFolder)?;
                crate::owner_only::create_dir_all(own).map_err(|error| at(own, error))?;
                own.canonicalize().map_err(|error| at(own, error))
            }
            AgentSource::Project => {
                let (root, _) = self.project().ok_or(AgentChangeError::NoFolder)?;
                // A project's folder can be a link. Each step is looked at
                // before the next is made in it.
                let mut folder = root.clone();
                for step in PLACE {
                    folder.push(step);
                    match std::fs::create_dir(&folder) {
                        Err(e) if e.kind() != io::ErrorKind::AlreadyExists => {
                            return Err(at(&folder, e));
                        }
                        _ => {}
                    }
                    let target = folder.canonicalize().map_err(|error| at(&folder, error))?;
                    if !target.starts_with(&root) {
                        let reason = LeftOutReason::OutsideWorkspace { target };
                        return Err(AgentChangeError::LeftOut(reason));
                    }
                }
                Ok(folder)
            }
        }
    }
}

/// What a look at the folders found.
#[derive(Clone, Debug, Default)]
pub(super) struct Found {
    /// The agents, before names are given out.
    pub(super) agents: Vec<FoundAgent>,
    problems: Vec<AgentProblem>,
}

impl Found {
    pub(super) fn list(self) -> AgentList {
        let mut list = AgentList {
            agents: Vec::new(),
            problems: self.problems,
            hidden: Vec::new(),
        };
        for agent in self.agents {
            list.take(agent);
        }
        list
    }

    fn look_in(
        &mut self,
        folder: &Path,
        source: AgentSource,
        read: impl Fn(&Path) -> Result<Option<(ReadFile, Standing)>, LeftOutReason>,
    ) {
        for path in self.files_in(folder, source) {
            let mut problem = |why, read| {
                self.problems.push(AgentProblem {
                    source,
                    path: path.clone(),
                    why,
                    read,
                });
            };
            let (read, standing) = match read(&path) {
                Ok(Some(read)) => read,
                Ok(None) => continue,
                Err(reason) => {
                    problem(WhyNoAgent::LeftOut(reason), None);
                    continue;
                }
            };
            let shown = read.shown(&path);
            let text: Arc<str> = read.text.into();
            match AgentFile::parse(&text, &stem(&path)) {
                Ok(agent) => self.agents.push(FoundAgent {
                    agent,
                    source,
                    shown,
                    text,
                    standing,
                }),
                Err(error) => problem(WhyNoAgent::NotAnAgent(error), Some((shown, text))),
            }
        }
    }

    /// The Markdown files in `folder`, by name.
    fn files_in(&mut self, folder: &Path, source: AgentSource) -> Vec<PathBuf> {
        let Ok(entries) = std::fs::read_dir(folder) else {
            return Vec::new();
        };
        let paths = entries.filter_map(|entry| Some(entry.ok()?.path()));
        let mut paths: Vec<_> = paths
            .filter(|path| path.extension().is_some_and(|ending| ending == ENDING))
            .filter(|path| !stem(path).starts_with('.'))
            .take(MOST_IN_A_FOLDER + 1)
            .collect();
        paths.sort();
        if paths.len() > MOST_IN_A_FOLDER {
            paths.truncate(MOST_IN_A_FOLDER);
            self.problems.push(AgentProblem {
                source,
                path: folder.to_path_buf(),
                why: WhyNoAgent::TooMany {
                    looked_at: MOST_IN_A_FOLDER,
                },
                read: None,
            });
        }
        paths
    }
}

impl ReadFile {
    fn shown(&self, path: &Path) -> FileShown {
        let shown = FileShown::new(path, &self.text);
        match &self.leads_to {
            Some(target) => shown.leading_to(target),
            None => shown,
        }
    }
}

/// A file's name without its ending.
fn stem(path: &Path) -> String {
    let stem = path.file_stem().unwrap_or_default();
    stem.to_string_lossy().into_owned()
}

/// Puts `text` at `path` in one step, so that nobody finds half a file. With
/// no file to put it `over`, there must be none.
fn write(path: &Path, text: &str, source: AgentSource, over: Option<&Path>) -> io::Result<()> {
    let folder = path.parent().unwrap_or(Path::new("."));
    let mut draft = tempfile::Builder::new();
    #[cfg(unix)]
    let new = {
        use std::os::unix::fs::PermissionsExt as _;
        // What belongs to the project is for whoever may read the project.
        // The account's own mask is applied to it.
        std::fs::Permissions::from_mode(match source {
            AgentSource::Own => 0o600,
            AgentSource::Project => 0o666,
        })
    };
    #[cfg(unix)]
    draft.permissions(new);
    #[cfg(not(unix))]
    let _ = source;
    let mut draft = draft.tempfile_in(folder)?;
    draft.write_all(text.as_bytes())?;
    draft.as_file().sync_all()?;
    match over {
        Some(over) => {
            let as_before = std::fs::metadata(over)?.permissions();
            // Replacing it would get around that.
            if as_before.readonly() {
                return Err(io::ErrorKind::PermissionDenied.into());
            }
            draft.as_file().set_permissions(as_before)?;
            draft.persist(path)
        }
        None => draft.persist_noclobber(path),
    }
    .map(drop)
    .map_err(|error| error.error)
}

/// Where the text of an agent is saved.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SaveAgentTo {
    /// A new file, called after the agent, in the folder of the person or of
    /// the project.
    New(AgentSource),
    /// The file that the person was shown. It has to be there still, saying
    /// what it said. When the file is called after the agent and the agent
    /// gets another name, so does the file.
    Over(FileShown),
}

/// Why a change to an agent's file was not made. Nothing changed then.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AgentChangeError {
    /// The text is not an agent's file.
    NotAnAgent(AgentFileError),
    /// Another agent of the same folders has the name.
    NameTaken {
        /// Its file.
        by: PathBuf,
    },
    /// The file says something else than the person was shown.
    ChangedSince {
        /// What it says now.
        text: Arc<str>,
    },
    /// The file is not among those of the agents, or no longer there.
    NotFound,
    /// The keeper was given no folder for it.
    NoFolder,
    /// The file or its folder is one that isn't used, such as a link that
    /// leads out of the project.
    LeftOut(LeftOutReason),
    /// It could not be written or taken away.
    Failed {
        /// Which file or folder.
        path: PathBuf,
        /// What the system said.
        reason: String,
    },
    /// There was no answer in time. A look says whether it was made.
    NoAnswer,
}

fn at(path: &Path, error: io::Error) -> AgentChangeError {
    if error.kind() == io::ErrorKind::AlreadyExists {
        let by = path.to_path_buf();
        return AgentChangeError::NameTaken { by };
    }
    AgentChangeError::Failed {
        path: path.to_path_buf(),
        reason: error.to_string(),
    }
}

impl fmt::Display for AgentChangeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAnAgent(error) => error.fmt(f),
            Self::NameTaken { by } => write!(f, "{} is there already", by.display()),
            Self::ChangedSince { .. } => f.write_str("the file was changed in the meantime"),
            Self::NotFound => f.write_str("there is no such agent's file any more"),
            Self::NoFolder => f.write_str("there is no folder to keep it in"),
            Self::LeftOut(reason) => reason.fmt(f),
            Self::Failed { path, reason } => write!(f, "{}: {reason}", path.display()),
            Self::NoAnswer => f.write_str("there was no answer in time"),
        }
    }
}

impl std::error::Error for AgentChangeError {}
