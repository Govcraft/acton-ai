//! The folder projects are kept in, and what is done to the files there.
//!
//! Everything here blocks. [`ProjectKeeper`](super::ProjectKeeper) calls it
//! beside its mailbox.

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::file::{ProjectFile, ProjectFileError};
use super::folders::{overlap, FolderUnusable};
use super::work::{has_tasks, unless_unfinished, UnfinishedTasks};
use crate::agreements::FileShown;
use crate::instructions::{read_inside, LeftOutReason, MAX_INSTRUCTION_FILE_BYTES};
use crate::markdown_files::{self, stem, write, For, ENDING};

/// The most characters of a file's name that are made of a project's.
const MOST_IN_A_KEY: usize = 48;
/// How often a name that is taken gets another number.
const MOST_OF_ONE_NAME: usize = 100;

/// Where a person keeps their projects: `~/.agents/projects`. `None` without
/// a home folder.
#[must_use]
pub fn own_folder() -> Option<PathBuf> {
    Some(dirs::home_dir()?.join(".agents").join("projects"))
}

/// A project, with the file it is from.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct FoundProject {
    /// What a person types for it, and what its tasks are kept under: the
    /// name of its file without `.md`. It stays when the project gets
    /// another name.
    pub key: String,
    /// What it is.
    pub project: ProjectFile,
    /// Its file, for a change to it.
    pub shown: FileShown,
    /// All of the file's text.
    pub text: Arc<str>,
}

/// A file that no project came of.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ProjectProblem {
    /// Where it is.
    pub path: PathBuf,
    /// What is wrong with it.
    pub why: WhyNoProject,
    /// The file and its text, when it could be read, so that the person can
    /// put it right.
    pub read: Option<(FileShown, Arc<str>)>,
}

/// Why no project came of a file.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WhyNoProject {
    /// It was not read. A link that leads out of the folder isn't, since a
    /// model's tools could change the file it leads to.
    LeftOut(LeftOutReason),
    /// It is not a project's file.
    NotAProject(ProjectFileError),
    /// The folder at this path holds more files than are looked at.
    TooMany {
        /// How many of them were.
        looked_at: usize,
    },
}

impl fmt::Display for WhyNoProject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LeftOut(reason) => reason.fmt(f),
            Self::NotAProject(error) => error.fmt(f),
            Self::TooMany { looked_at } => {
                write!(f, "only {looked_at} of its files were looked at")
            }
        }
    }
}

/// The projects there are, and the files that are none.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProjectList {
    projects: Vec<FoundProject>,
    problems: Vec<ProjectProblem>,
}

impl ProjectList {
    /// The project with this [key](FoundProject::key).
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&FoundProject> {
        self.iter().find(|found| found.key == key)
    }

    /// Every project, by the names of their files.
    pub fn iter(&self) -> impl Iterator<Item = &FoundProject> {
        self.projects.iter()
    }

    /// The projects that work in `folder` is work on: `folder` is one of
    /// theirs, or lies in one, and nobody else's lies between the two. It is
    /// more than one where several projects are about the same folder.
    /// `home` stands for `~` in the projects' folders.
    #[must_use]
    pub fn about(&self, folder: &Path, home: &Path) -> Vec<&FoundProject> {
        let whole = |path: &Path| dunce::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let folder = whole(folder);
        let depth = |found: &FoundProject| {
            let folders = found.project.folders_at(home).into_iter();
            let around = folders.map(|one| whole(&one));
            let around = around.filter(|one| folder.starts_with(one));
            around.map(|one| one.components().count()).max()
        };
        let about = self.iter().map(|found| (depth(found), found));
        let about: Vec<_> = about.filter(|(depth, _)| depth.is_some()).collect();
        let closest = about.iter().map(|(depth, _)| *depth).max();
        let about = about.into_iter();
        let about = about.filter(|(depth, _)| Some(*depth) == closest);
        about.map(|(_, found)| found).collect()
    }

    /// The files that no project came of.
    #[must_use]
    pub fn problems(&self) -> &[ProjectProblem] {
        &self.problems
    }
}

/// Where the text of a project is saved.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SaveProjectTo {
    /// A new file, called after the project.
    New,
    /// The file that the person was shown. It has to be there still, saying
    /// what it said. It keeps its name, also when the project gets another.
    Over(FileShown),
}

/// Why a change to a project's file was not made. Nothing changed then.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProjectChangeError {
    /// The text is not a project's file.
    NotAProject(ProjectFileError),
    /// The file says something else than the person was shown.
    ChangedSince {
        /// What it says now.
        text: Arc<str>,
    },
    /// The file is not among those of the projects, or no longer there.
    NotFound,
    /// The file is one that isn't used, such as one that is too large.
    LeftOut(LeftOutReason),
    /// The project has tasks that something is still to become of. Without
    /// its file, nobody could reach them.
    HasTasks(UnfinishedTasks),
    /// Two of its folders are the same, or one lies in the other.
    Overlap(FolderUnusable),
    /// It could not be written or taken away.
    Failed {
        /// Which file or folder.
        path: PathBuf,
        /// What the system said.
        reason: String,
    },
}

impl fmt::Display for ProjectChangeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAProject(error) => error.fmt(f),
            Self::ChangedSince { .. } => f.write_str("the file was changed in the meantime"),
            Self::NotFound => f.write_str("there is no such project's file any more"),
            Self::LeftOut(reason) => reason.fmt(f),
            Self::HasTasks(unfinished) => {
                let count = unfinished.count();
                let tasks = if count == 1 { "task" } else { "tasks" };
                write!(f, "the project has {count} unfinished {tasks}")
            }
            Self::Overlap(folder) => folder.fmt(f),
            Self::Failed { path, reason } => write!(f, "{}: {reason}", path.display()),
        }
    }
}

impl std::error::Error for ProjectChangeError {}

fn at(path: &Path, error: &io::Error) -> ProjectChangeError {
    ProjectChangeError::Failed {
        path: path.to_path_buf(),
        reason: error.to_string(),
    }
}

/// The folder of one person's projects.
#[derive(Clone, Debug)]
pub(super) struct ProjectFolder {
    pub(super) files: PathBuf,
    /// Where the tasks of each project are kept, in a folder called by its
    /// key.
    pub(super) tasks: PathBuf,
}

impl ProjectFolder {
    /// Reads the files.
    pub(super) fn find(&self) -> ProjectList {
        let mut list = ProjectList::default();
        // The folder itself may be a link, as in a home that is kept in git.
        let Ok(folder) = self.files.canonicalize() else {
            return list;
        };
        let (paths, are_all) = markdown_files::in_folder(&folder);
        if !are_all {
            list.problems.push(ProjectProblem {
                path: folder.clone(),
                why: WhyNoProject::TooMany {
                    looked_at: paths.len(),
                },
                read: None,
            });
        }
        for path in paths {
            let read = match read_inside(&folder, &path) {
                Ok(Some(read)) => read,
                Ok(None) => continue,
                Err(reason) => {
                    let why = WhyNoProject::LeftOut(reason);
                    let read = None;
                    list.problems.push(ProjectProblem { path, why, read });
                    continue;
                }
            };
            let (key, shown) = (stem(&path), read.shown(&path));
            let text: Arc<str> = read.text.into();
            match ProjectFile::parse(&text, &key) {
                Ok(project) => list.projects.push(FoundProject {
                    key,
                    project,
                    shown,
                    text,
                }),
                Err(error) => list.problems.push(ProjectProblem {
                    path,
                    why: WhyNoProject::NotAProject(error),
                    read: Some((shown, text)),
                }),
            }
        }
        list
    }

    /// Writes the project in `text`, and returns its file as it is then.
    pub(super) fn save(
        &self,
        to: &SaveProjectTo,
        text: &str,
    ) -> Result<FileShown, ProjectChangeError> {
        if text.len() as u64 > MAX_INSTRUCTION_FILE_BYTES {
            // It would not be read again.
            let limit = MAX_INSTRUCTION_FILE_BYTES;
            let reason = LeftOutReason::TooLarge { limit };
            return Err(ProjectChangeError::LeftOut(reason));
        }
        let called = match to {
            SaveProjectTo::New => String::new(),
            SaveProjectTo::Over(shown) => stem(&shown.path),
        };
        let project = ProjectFile::parse(text, &called);
        let project = project.map_err(ProjectChangeError::NotAProject)?;
        // Where there is no home folder, `~` stands for the same in all.
        let home = dirs::home_dir().unwrap_or_default();
        if let Some(folder) = overlap(project.folders_at(&home)) {
            return Err(ProjectChangeError::Overlap(folder));
        }
        match to {
            SaveProjectTo::New => self.save_new(&project.name, text),
            SaveProjectTo::Over(shown) => {
                self.is_as_shown(shown)?;
                // A link stays one, and the file it leads to is changed.
                let file = shown.leads_to.as_ref().unwrap_or(&shown.path);
                write(file, text, For::Owner, Some(file)).map_err(|error| at(file, &error))?;
                let now = FileShown::new(&shown.path, text);
                Ok(match &shown.leads_to {
                    Some(target) => now.leading_to(target),
                    None => now,
                })
            }
        }
    }

    fn save_new(&self, name: &str, text: &str) -> Result<FileShown, ProjectChangeError> {
        crate::owner_only::create_dir_all(&self.files).map_err(|error| at(&self.files, &error))?;
        let folder = self
            .files
            .canonicalize()
            .map_err(|error| at(&self.files, &error))?;
        let key = key_of(name);
        let more = (2..=MOST_OF_ONE_NAME).map(|number| format!("{key}-{number}"));
        for key in std::iter::once(key.clone()).chain(more) {
            // The tasks of a project that was deleted are not this one's, and
            // neither is what they cost.
            let tasks = self.tasks.join(&key);
            if has_tasks(&tasks).map_err(|error| at(&tasks, &error))? {
                continue;
            }
            let path = folder.join(format!("{key}.{ENDING}"));
            match write(&path, text, For::Owner, None) {
                Ok(()) => return Ok(FileShown::new(path, text)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(at(&path, &error)),
            }
        }
        let path = folder.join(format!("{key}.{ENDING}"));
        Err(at(&path, &io::ErrorKind::AlreadyExists.into()))
    }

    /// Takes the file away, unless a task of the project is unfinished. Where
    /// it is a link, the link alone.
    pub(super) fn remove(&self, shown: &FileShown) -> Result<(), ProjectChangeError> {
        self.is_as_shown(shown)?;
        let tasks = self.tasks.join(stem(&shown.path));
        let removed = unless_unfinished(&tasks, || std::fs::remove_file(&shown.path));
        let removed = removed.map_err(|error| at(&tasks, &error))?;
        let removed = removed.map_err(ProjectChangeError::HasTasks)?;
        removed.map_err(|error| at(&shown.path, &error))
    }

    /// Whether the file is one of the folder's and still says what the person
    /// was shown.
    fn is_as_shown(&self, shown: &FileShown) -> Result<(), ProjectChangeError> {
        let folder = self.files.canonicalize();
        let folder = folder.map_err(|_| ProjectChangeError::NotFound)?;
        if shown.path.parent() != Some(&folder) {
            return Err(ProjectChangeError::NotFound);
        }
        let read = read_inside(&folder, &shown.path).map_err(ProjectChangeError::LeftOut)?;
        let now = read.ok_or(ProjectChangeError::NotFound)?;
        if now.shown(&shown.path) == *shown {
            return Ok(());
        }
        let text = now.text.into();
        Err(ProjectChangeError::ChangedSince { text })
    }
}

/// What the file of a project of this name is called: something that can be
/// typed and be a file's name everywhere.
fn key_of(name: &str) -> String {
    let mut key = String::new();
    for c in name.to_lowercase().chars() {
        if c.is_ascii_alphanumeric() {
            key.push(c);
        } else if !key.is_empty() && !key.ends_with('-') {
            key.push('-');
        }
    }
    key.truncate(MOST_IN_A_KEY);
    match key.trim_end_matches('-') {
        "" => "project".to_string(),
        device if is_a_device(device) => format!("project-{device}"),
        key => key.to_string(),
    }
}

/// Whether Windows keeps this name for a device, with any ending.
fn is_a_device(key: &str) -> bool {
    let port = key.strip_prefix("com").or(key.strip_prefix("lpt"));
    matches!(key, "con" | "prn" | "aux" | "nul")
        || port.is_some_and(|port| matches!(port.as_bytes(), [b'1'..=b'9']))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_is_called_so_that_it_can_be_typed() {
        for (name, key) in [
            ("stats-lib 1.0", "stats-lib-1-0"),
            ("  Tea & Café!  ", "tea-caf"),
            ("茶", "project"),
            ("Con", "project-con"),
            ("COM1", "project-com1"),
            ("lpt9", "project-lpt9"),
            ("com10", "com10"),
            ("../../etc", "etc"),
        ] {
            assert_eq!(key_of(name), key);
        }
        assert_eq!(key_of(&"a".repeat(100)).len(), MOST_IN_A_KEY);
    }

    #[test]
    fn a_folder_is_that_of_the_projects_around_it() {
        let dir = tempfile::tempdir().expect("a folder");
        let home = dir.path().canonicalize().expect("it is there");
        std::fs::create_dir_all(home.join("code/shop/src")).expect("made");
        let project = |key: &str, folder: &str| {
            let mut project = ProjectFile::new(key);
            project.folders = vec![folder.into()];
            FoundProject {
                key: key.to_string(),
                project,
                shown: FileShown::new(key, ""),
                text: "".into(),
            }
        };
        let list = ProjectList {
            projects: vec![
                project("all", "~/code"),
                project("other", "~/code/shop-2"),
                project("shop", "~/code/shop"),
                project("tills", "~/code/shop"),
            ],
            problems: Vec::new(),
        };
        let about = |folder: &str| {
            let about = list.about(&home.join(folder), &home).into_iter();
            about.map(|found| found.key.as_str()).collect::<Vec<_>>()
        };
        assert_eq!(about("code/shop/src"), ["shop", "tills"]);
        assert_eq!(about("code"), ["all"]);
        assert!(about(".").is_empty());
    }
}
