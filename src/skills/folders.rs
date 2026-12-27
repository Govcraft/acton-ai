//! The folders where a person and a project keep skills by custom, and the
//! person's word about those of a project.
//!
//! A person's own skills are in `~/.agents/skills`, and a project's in
//! `.agents/skills`, from the folder worked in up to the root of its
//! checkout. A project's skills were written by whoever wrote the project.
//! Each waits until the person has seen its text and said yes, and neither
//! the model nor [`SkillRegistry::get`] knows of it before that.
//!
//! [`SkillFolders`] says which folders to read, for
//! [`ActonAIBuilder::skill_folders`]. The skills are in
//! [`ActonAI::skills`], where a front end finds those that
//! [wait](SkillRegistry::waiting). It shows one with its text and hands the
//! answer to [`ActonAI::answer_about_skill`].
//!
//! The folders are read again when a front end calls
//! [`ActonAI::look_at_skills`], such as when the person begins to type a
//! name. A change is broadcast as a [`SkillsChanged`](super::SkillsChanged).
//!
//! [`ActonAIBuilder::skill_folders`]: crate::facade::ActonAIBuilder::skill_folders
//! [`ActonAI::look_at_skills`]: crate::facade::ActonAI::look_at_skills
//! [`ActonAI::skills`]: crate::facade::ActonAI::skills
//! [`ActonAI::answer_about_skill`]: crate::facade::ActonAI::answer_about_skill

use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::registry::parsed;
use super::{LoadedSkill, SkillRegistry, SkillsError, SkippedSkill};
use crate::agreements::FileShown;
use crate::config::Stamp;
use crate::instructions::{
    find_workspace_root, folders_up_to, read_inside, read_wherever, LeftOutReason, ReadFile,
    Standing,
};

/// The file a skill is in, inside a folder of its own.
const SKILL_FILE: &str = "SKILL.md";

/// The most entries of one folder that are looked at.
const MOST_IN_A_FOLDER: usize = 256;

/// Where a skill comes from. When two have one name, the first of these
/// wins.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub enum SkillSource {
    /// A path the application was given, or a skill it added itself.
    #[default]
    Configured,
    /// The person's own folder.
    Personal,
    /// The project worked in.
    Project,
}

/// A skill of the project, with what the person is shown before it is used.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ProjectSkill {
    /// The skill.
    pub skill: LoadedSkill,
    /// Its file, for the answer about it.
    pub shown: FileShown,
    /// All of the file's text. It is what was read, and what is used.
    pub text: Arc<str>,
    /// What the person said about it.
    pub standing: Standing,
}

/// Where a person keeps their own skills.
pub(crate) fn own_folder() -> Option<PathBuf> {
    Some(dirs::home_dir()?.join(".agents").join("skills"))
}

/// The skills in `folder` that are only linked there and lie somewhere else:
/// the link to a skill's folder, or to its `SKILL.md` alone.
pub(crate) fn linked_in(folder: &Path) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(folder).into_iter().flatten().flatten();
    let paths = entries.map(|entry| match entry.file_type() {
        Ok(kind) if kind.is_dir() => entry.path().join(SKILL_FILE),
        _ => entry.path(),
    });
    paths.filter(|path| path.is_symlink()).collect()
}

/// Which folders to read skills from, besides the paths an application is
/// given. `[skills] folders = false` in the configuration reads none of
/// them.
#[derive(Clone, Debug, Default)]
#[must_use = "hand it to ActonAIBuilder::skill_folders"]
pub struct SkillFolders {
    personal: Option<PathBuf>,
    project: Option<(PathBuf, PathBuf)>,
}

impl SkillFolders {
    /// No folder.
    pub fn new() -> Self {
        Self::default()
    }

    /// The person's own skills, in `~/.agents/skills`. Without a home folder
    /// there are none.
    pub fn with_own(self) -> Self {
        match own_folder() {
            Some(folder) => self.with_own_in(folder),
            None => self,
        }
    }

    /// The person's own skills, in this folder. It need not be there.
    pub fn with_own_in(mut self, folder: impl Into<PathBuf>) -> Self {
        self.personal = Some(folder.into());
        self
    }

    /// The skills of the project that `folder` is in. The person's answers
    /// about them are kept in the file `answers`:
    /// [`shared_file`](crate::agreements::shared_file) is the one that every
    /// application here can share.
    pub fn with_project(mut self, folder: impl Into<PathBuf>, answers: impl Into<PathBuf>) -> Self {
        self.project = Some((folder.into(), answers.into()));
        self
    }

    /// The folder of the person's own skills, when it is read.
    pub(crate) fn own(&self) -> Option<&Path> {
        self.personal.as_deref()
    }

    /// The file with the person's answers, when a project is read.
    pub(super) fn answers(&self) -> Option<&Path> {
        self.project.as_ref().map(|(_, answers)| answers.as_path())
    }

    /// Looks at the files, and reads those that are not as `before` saw
    /// them. It blocks.
    pub(super) fn find(&self, before: &Seen) -> Seen {
        let mut seen = Seen {
            closed: before.closed.clone(),
            ..Seen::default()
        };
        let own = self.personal.as_deref();
        if let Some(own) = own {
            for path in packages(own, &mut seen.skipped) {
                let file = SeenFile::at(path, None, before, read_wherever);
                seen.files.extend(file);
            }
        }
        let folder = self.project.as_ref().and_then(|(folder, _)| {
            let folder = folder.canonicalize();
            folder.ok()
        });
        if let Some(folder) = folder {
            let root = find_workspace_root(&folder);
            let own = own.and_then(|own| own.canonicalize().ok());
            // The skills closest to the work come first.
            for at in folders_up_to(&root, &folder).into_iter().rev() {
                let theirs = at.join(".agents").join("skills");
                // Somebody works in their home folder.
                if own.is_some() && theirs.canonicalize().ok() == own {
                    continue;
                }
                for path in packages(&theirs, &mut seen.skipped) {
                    let standing = Some(Standing::Unread);
                    let file =
                        SeenFile::at(path, standing, before, |path| read_inside(&root, path));
                    seen.files.extend(file);
                }
            }
        }
        // The answers may have been changed by another application.
        seen.answers = self.answers().and_then(stamp_of);
        if seen.closed.is_none() {
            seen.closed = Some(own.map(|own| seen.places_of(own)).unwrap_or_default());
        }
        seen.leave_out_what_is_open();
        seen
    }
}

/// What a look at the folders found.
#[derive(Clone, Debug, Default)]
pub(super) struct Seen {
    /// The skills' files, in the order in which they get their names.
    pub(super) files: Vec<SeenFile>,
    /// The folders that hold more than was looked at.
    pub(super) skipped: Vec<SkippedSkill>,
    /// Which version of the person's answers there was.
    pub(super) answers: Option<Stamp>,
    /// The places the person's own skills were in at the first look. A safe
    /// start closes them to the model's tools, and no other place later on.
    closed: Option<Arc<[PathBuf]>>,
}

/// The file of one skill.
#[derive(Clone, Debug)]
pub(super) struct SeenFile {
    path: PathBuf,
    /// `None` when it cannot be asked. The file is then read at each look.
    stamp: Option<Stamp>,
    /// What the person said about it, for one of the project.
    pub(super) standing: Option<Standing>,
    pub(super) read: Result<Arc<SkillRead>, SkillsError>,
}

/// What a skill's file says.
#[derive(Debug)]
pub(super) struct SkillRead {
    skill: LoadedSkill,
    text: Arc<str>,
    leads_to: Option<PathBuf>,
}

impl Seen {
    /// The places that the person's own skills are in now.
    fn places_of(&self, own: &Path) -> Arc<[PathBuf]> {
        let linked = linked_in(own).into_iter();
        let linked = linked.filter_map(|link| link.canonicalize().ok());
        let read = self.files.iter().filter(|file| file.standing.is_none());
        let read = read.filter_map(SeenFile::lies_at);
        let folder = acton_sandbox::resolved(own);
        std::iter::once(folder).chain(linked).chain(read).collect()
    }

    /// Passes over a skill of the person's that lies where the model's tools
    /// may write: it counts without a question, so the model could write
    /// one. The next start closes that place too.
    fn leave_out_what_is_open(&mut self) {
        let closed = self.closed.clone().unwrap_or_default();
        for file in &mut self.files {
            if file.standing.is_some() || file.read.is_err() {
                continue;
            }
            let at = file.lies_at();
            let is_closed = at
                .as_deref()
                .is_some_and(|at| closed.iter().any(|closed| at.starts_with(closed)));
            if !is_closed {
                file.read = Err(SkillsError::NextStart {
                    path: file.path.clone(),
                    leads_to: at,
                });
            }
        }
    }

    /// Whether `later` found just the same.
    pub(super) fn is_as(&self, later: &Self) -> bool {
        self.answers == later.answers
            && self.skipped == later.skipped
            && self.files.len() == later.files.len()
            && self.files.iter().zip(&later.files).all(|(one, other)| {
                one.path == other.path
                    && one.stamp == other.stamp
                    && match (&one.read, &other.read) {
                        // Without a stamp nobody knows.
                        (Ok(_), Ok(_)) => one.stamp.is_some(),
                        (Err(one), Err(other)) => one == other,
                        _ => false,
                    }
            })
    }

    /// Whether a skill that could be used is not there, or cannot be read,
    /// in `later`. An editor may empty a file before it writes it.
    pub(super) fn lost_one_in(&self, later: &Self) -> bool {
        let usable = |seen: &Self, path: &Path| {
            let mut files = seen.files.iter();
            files.any(|file| file.path == path && file.read.is_ok())
        };
        let mut had = self.files.iter().filter(|file| file.read.is_ok());
        had.any(|file| !usable(later, &file.path))
    }

    /// What the person said about `file` before, when neither it nor their
    /// answers have changed since.
    pub(super) fn standing_of(&self, file: &SeenFile, answers: Option<&Stamp>) -> Option<Standing> {
        if self.answers.as_ref() != answers {
            return None;
        }
        let mut files = self.files.iter();
        let same = |seen: &&SeenFile| seen.path == file.path && seen.stamp == file.stamp;
        files.find(same).filter(|_| file.stamp.is_some())?.standing
    }

    /// `given`, with the skills that were found. The names in `given` are
    /// taken.
    pub(super) fn registry(&self, given: &SkillRegistry) -> SkillRegistry {
        let mut registry = given.clone();
        let mut skipped = self.skipped.clone();
        for file in &self.files {
            match (&file.read, file.standing) {
                (Ok(read), None) => registry.take(read.skill.clone(), SkillSource::Personal),
                (Ok(read), Some(standing)) => registry.take_from_project(ProjectSkill {
                    skill: read.skill.clone(),
                    shown: read.shown(&file.path),
                    text: Arc::clone(&read.text),
                    standing,
                }),
                (Err(error), _) => skipped.push(SkippedSkill::new(&file.path, error.clone())),
            }
        }
        registry.pass_over(skipped);
        registry
    }
}

impl SeenFile {
    /// The skill's file at `path`, or `None` when nothing is there. What
    /// `before` read of the same version is not read again.
    fn at(
        path: PathBuf,
        standing: Option<Standing>,
        before: &Seen,
        read: impl FnOnce(&Path) -> Result<Option<ReadFile>, LeftOutReason>,
    ) -> Option<Self> {
        // Before the text: a write between the two is seen by the next look.
        let stamp = stamp_of(&path);
        let known = before.files.iter().find(|file| {
            stamp.is_some()
                && file.path == path
                && file.stamp == stamp
                && file.standing.is_some() == standing.is_some()
                && !matches!(file.read, Err(SkillsError::NextStart { .. }))
        });
        let read = match known {
            Some(known) => known.read.clone(),
            None => read_skill(&path, read(&path))?.map(Arc::new),
        };
        Some(Self {
            path,
            stamp,
            standing,
            read,
        })
    }

    /// The file itself, wherever a link leads.
    fn lies_at(&self) -> Option<PathBuf> {
        let read = self.read.as_ref().ok()?;
        let at = read.leads_to.clone();
        at.or_else(|| self.path.canonicalize().ok())
    }

    /// Whether it is the project's, which the person is asked about.
    pub(super) fn is_of_project(&self) -> bool {
        self.standing.is_some()
    }

    /// The file as the person is shown it.
    pub(super) fn shown(&self) -> Option<FileShown> {
        Some(self.read.as_ref().ok()?.shown(&self.path))
    }
}

impl SkillRead {
    fn shown(&self, path: &Path) -> FileShown {
        let shown = FileShown::new(path, &self.text);
        match &self.leads_to {
            Some(target) => shown.leading_to(target),
            None => shown,
        }
    }
}

/// Which version of the file at `path` there is, wherever a link leads.
fn stamp_of(path: &Path) -> Option<Stamp> {
    Some(Stamp::of(&path.metadata().ok()?))
}

/// Where the skill files in `folder` would be, by name. Only one level is
/// looked at: a link in a project could lead anywhere.
fn packages(folder: &Path, skipped: &mut Vec<SkippedSkill>) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return Vec::new();
    };
    let mut names: Vec<_> = entries
        .take(MOST_IN_A_FOLDER + 1)
        .filter_map(|entry| entry.ok().map(|entry| entry.file_name()))
        .collect();
    if names.len() > MOST_IN_A_FOLDER {
        names.truncate(MOST_IN_A_FOLDER);
        skipped.push(SkippedSkill::new(
            folder,
            SkillsError::LoadFailed {
                path: folder.to_path_buf(),
                reason: format!("only {MOST_IN_A_FOLDER} of its entries were looked at"),
            },
        ));
    }
    names.sort();
    names
        .into_iter()
        .filter(|name| !name.to_string_lossy().starts_with('.'))
        .map(|name| folder.join(name).join(SKILL_FILE))
        .collect()
}

/// The skill in what was read of `path`, or `None` when nothing is there.
fn read_skill(
    path: &Path,
    read: Result<Option<ReadFile>, LeftOutReason>,
) -> Option<Result<SkillRead, SkillsError>> {
    let read = match read {
        Ok(read) => read?,
        Err(reason) => {
            let path = path.to_path_buf();
            return Some(Err(SkillsError::LeftOut { path, reason }));
        }
    };
    let skill = parsed(&read.text, path);
    Some(skill.map(|skill| SkillRead {
        skill,
        text: read.text.into(),
        leads_to: read.leads_to,
    }))
}
