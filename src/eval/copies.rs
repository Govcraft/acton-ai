//! The copies of a project that the trials of an evaluation work in.
//!
//! The files are copied once, before the first trial: the snapshot. Each
//! trial then works in a copy of the snapshot, which is removed after it. So
//! every trial of every model starts from the same files, whatever another
//! trial or the person does meanwhile, and nothing of the person's is
//! changed.
//!
//! All of it is in one folder among the temporary files, which only this
//! person can open, and which is marked for as long as the evaluation is
//! there. When its program is killed, the mark goes with it and the folder
//! stays. The next one that makes copies removes it.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use mti::prelude::*;

use super::grader::Grader;
use crate::again::files::{why_no_copy, FilesCopy, NoCopy, Room, WhyNoCopy};
use crate::facade::ActonAI;
use crate::job::ready::folder_at;
use crate::job::{JobError, JobSetup};
use crate::record::shelf::{self, OpenMark, MARK};

/// How the name of a folder with copies begins.
const COPIES: &str = "acton-ai-eval-";

/// How it begins when the folder could not be marked.
const NOT_MARKED: &str = ".acton-ai-eval-";

/// Why a job that can change files can't have a copy of them.
#[derive(Debug)]
pub(super) enum NotCopied {
    Job(JobError),
    NotInGit(PathBuf),
    LeftOutByGit(PathBuf),
}

/// The workspace that has to be copied for `job`. `None` when the job only
/// reads: it can work in the original.
pub(super) async fn to_copy(job: &JobSetup) -> Result<Option<PathBuf>, NotCopied> {
    if !job.may_change_files().await.map_err(NotCopied::Job)? {
        return Ok(None);
    }
    let workspace = folder_at(job.workspace()).await.map_err(NotCopied::Job)?;
    match why_no_copy(&workspace).await {
        None => Ok(Some(workspace)),
        Some(WhyNoCopy::NotInGit) => Err(NotCopied::NotInGit(workspace)),
        Some(WhyNoCopy::LeftOutByGit) => Err(NotCopied::LeftOutByGit(workspace)),
    }
}

/// The files that the trials start from.
#[derive(Debug)]
pub(super) struct Snapshot {
    /// Holds this and the copies the trials work in.
    folder: PathBuf,
    files: FilesCopy,
}

impl Snapshot {
    /// The copy of the workspace that no trial changes.
    pub(super) fn workspace(&self) -> &Path {
        self.files.workspace()
    }

    /// Takes out what the tools of `engine` are kept out of in the original.
    /// Nobody keeps them out of its copy.
    pub(super) async fn close(&self, engine: &ActonAI) -> std::io::Result<()> {
        let inner = &engine.inner;
        let closed = [&inner.kept_out[..], &inner.shielded[..]].concat();
        self.files.leave_out(&closed).await
    }

    /// A copy for one trial.
    pub(super) async fn for_a_trial(&self) -> Result<FilesCopy, NoCopy> {
        self.files.once_more_in(&self.folder).await
    }
}

/// `grader`, running in `copy` where it would have run in the original: a
/// command that looks at the files has to see those of the trial it judges.
pub(super) async fn judging_in(grader: &Grader, copy: &FilesCopy) -> Grader {
    let like = match std::env::current_dir() {
        Ok(here) => copy.folder_like(&here).await,
        Err(_) => None,
    };
    let folder = like.unwrap_or_else(|| copy.workspace().to_path_buf());
    grader.clone().running_in(folder)
}

/// The snapshot and the copies of it, for as long as the evaluation is
/// there. They are removed when this is dropped.
#[derive(Debug)]
pub(super) struct Copies {
    folder: Marked,
    snapshot: Arc<Snapshot>,
    room: Room,
}

impl Copies {
    /// Makes the snapshot of `workspace`, after removing what evaluations
    /// that were killed have left.
    pub(super) async fn of(workspace: &Path) -> Result<Self, String> {
        let place = std::env::temp_dir();
        let making = tokio::task::spawn_blocking(move || {
            clear_left(&place);
            Marked::new_in(&place)
        });
        let made = making.await.map_err(std::io::Error::other);
        let folder = made
            .and_then(|made| made)
            .map_err(|error| format!("no temporary folder: {error}"))?;
        let files = FilesCopy::kept_in(&folder.path, workspace).await;
        let files = files.map_err(|error| error.to_string())?;
        Ok(Self {
            room: files.room().await,
            snapshot: Arc::new(Snapshot {
                folder: folder.path.clone(),
                files,
            }),
            folder,
        })
    }

    pub(super) const fn snapshot(&self) -> &Arc<Snapshot> {
        &self.snapshot
    }

    /// How much room the snapshot takes.
    pub(super) const fn room(&self) -> Room {
        self.room
    }

    /// Removes all of it, and returns the folder when that is still there.
    pub(super) async fn remove(self) -> Option<PathBuf> {
        let mut folder = self.folder;
        let path = folder.path.clone();
        let removed = tokio::task::spawn_blocking(move || folder.clear()).await;
        let why = match removed {
            Ok(Ok(())) => return None,
            Ok(Err(error)) => error.to_string(),
            Err(error) => error.to_string(),
        };
        if !tokio::fs::try_exists(&path).await.unwrap_or(true) {
            return None;
        }
        tracing::warn!(folder = %path.display(), why, "copies of the files were left behind");
        Some(path)
    }
}

/// A folder for copies, marked as in use.
#[derive(Debug)]
struct Marked {
    path: PathBuf,
    /// `None` where the file system locks no files. Nobody but this then
    /// removes the folder.
    mark: Option<OpenMark>,
    cleared: bool,
}

impl Marked {
    /// Makes one in `place`. Only one that is marked keeps the name that
    /// [`clear_left`] looks for, so none in use is taken for one that was
    /// left. It is not named after it is marked: Windows renames no folder
    /// with an open file in it. A [`clear_left`] that finds it before the
    /// mark is held may remove it, and then the mark is taken in a new one.
    fn new_in(place: &Path) -> std::io::Result<Self> {
        let id = "copies".create_type_id::<V7>().to_string();
        let named = place.join(format!("{COPIES}{id}"));
        crate::owner_only::create_dir_all(&named)?;
        if let Some(mark) = OpenMark::take(&named) {
            return Ok(Self {
                path: named,
                mark: Some(mark),
                cleared: false,
            });
        }
        // Nothing but the mark's file is in it.
        let _ = std::fs::remove_dir_all(&named);
        let path = place.join(format!("{NOT_MARKED}{id}"));
        crate::owner_only::create_dir_all(&path)?;
        Ok(Self {
            path,
            mark: None,
            cleared: false,
        })
    }

    /// Removes the folder with all that is in it, the mark last: when this
    /// is cut short, what is left can still be told from one in use.
    fn clear(&mut self) -> std::io::Result<()> {
        self.cleared = true;
        for entry in std::fs::read_dir(&self.path)? {
            let entry = entry?;
            if entry.file_name().to_str() == Some(MARK) {
                continue;
            }
            if entry.file_type()?.is_dir() {
                std::fs::remove_dir_all(entry.path())?;
            } else {
                std::fs::remove_file(entry.path())?;
            }
        }
        match self.mark.take() {
            Some(mark) => shelf::unmark(&self.path, mark),
            None => std::fs::remove_dir_all(&self.path)?,
        }
        Ok(())
    }
}

impl Drop for Marked {
    fn drop(&mut self) {
        if !self.cleared {
            if let Err(error) = self.clear() {
                tracing::warn!(folder = %self.path.display(), %error, "copies were left behind");
            }
        }
    }
}

/// Removes from `place` the folders with copies that nobody has in use.
fn clear_left(place: &Path) {
    let Ok(entries) = std::fs::read_dir(place) else {
        return;
    };
    for entry in entries.flatten() {
        let named = entry.file_name().to_string_lossy().starts_with(COPIES);
        let path = entry.path();
        // A place for temporary files is open to others. A link or another
        // person's folder is none of ours.
        if !named || !is_our_folder(&path) || !path.join(MARK).is_file() {
            continue;
        }
        // The mark is free only when nobody holds it.
        if shelf::open_elsewhere(&path) {
            continue;
        }
        let Some(mark) = OpenMark::take(&path) else {
            continue;
        };
        let mut left = Marked {
            path,
            mark: Some(mark),
            cleared: false,
        };
        match left.clear() {
            Ok(()) => tracing::info!(folder = %left.path.display(), "removed copies left behind"),
            Err(error) => {
                tracing::warn!(folder = %left.path.display(), %error, "copies are left behind");
            }
        }
    }
}

/// Whether `path` is a folder, not a link to one, and this person's.
fn is_our_folder(path: &Path) -> bool {
    let Ok(about) = std::fs::symlink_metadata(path) else {
        return false;
    };
    #[cfg(unix)]
    let ours = {
        use std::os::unix::fs::MetadataExt as _;
        about.uid() == nix::unistd::geteuid().as_raw()
    };
    #[cfg(not(unix))]
    let ours = true;
    about.is_dir() && ours
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_folder_nobody_has_in_use_is_removed() {
        let place = tempfile::tempdir().expect("a folder");
        let in_use = Marked::new_in(place.path()).expect("made");
        std::fs::write(in_use.path.join("file"), "x").expect("written");
        // What a program that was killed leaves: the mark, and no lock on it.
        let left = place.path().join(format!("{COPIES}left"));
        std::fs::create_dir_all(left.join("copy/files")).expect("made");
        std::fs::write(left.join(MARK), "").expect("written");
        // Not made here, or not by this.
        let unmarked = place.path().join(format!("{COPIES}unmarked"));
        let other = place.path().join("other");
        for folder in [&unmarked, &other] {
            std::fs::create_dir(folder).expect("made");
        }
        std::fs::write(other.join(MARK), "").expect("written");
        let link = place.path().join(format!("{COPIES}link"));
        #[cfg(unix)]
        std::os::unix::fs::symlink(&other, &link).expect("linked");

        clear_left(place.path());

        assert!(!left.exists());
        assert!(in_use.path.join("file").exists());
        assert!(unmarked.exists() && other.join(MARK).exists());
        assert_eq!(link.exists(), cfg!(unix));
        let path = in_use.path.clone();
        drop(in_use);
        assert!(!path.exists());
    }
}
