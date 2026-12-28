//! The copy of a project that an evaluation's job works in, so that its
//! trials change nothing of the person's.

use std::path::{Path, PathBuf};

use super::grader::Grader;
use crate::again::files::{why_no_copy, FilesCopy, WhyNoCopy};
use crate::facade::ActonAI;
use crate::job::ready::folder_at;
use crate::job::{JobError, JobSetup};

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

/// `grader`, running in `copy` where it would have run in the original: a
/// command that looks at the files has to see those of the job it judges.
pub(super) async fn judging_in(grader: Grader, copy: &FilesCopy) -> Grader {
    let like = match std::env::current_dir() {
        Ok(here) => copy.folder_like(&here).await,
        Err(_) => None,
    };
    grader.running_in(like.unwrap_or_else(|| copy.workspace().to_path_buf()))
}

/// Takes out of `copy` what the tools of `engine` are kept out of in the
/// original. Nobody keeps them out of its copy.
pub(super) async fn close(copy: &FilesCopy, engine: &ActonAI) -> std::io::Result<()> {
    let inner = &engine.inner;
    let closed = [&inner.kept_out[..], &inner.shielded[..]].concat();
    copy.leave_out(&closed).await
}

/// The copy one evaluation works in, and what the job reaches besides.
#[derive(Debug)]
pub(super) struct Copied {
    files: FilesCopy,
    /// The MCP servers the job has.
    pub(super) servers: Vec<String>,
    /// The folders outside its workspace that its commands may write in.
    pub(super) folders: Vec<PathBuf>,
}

impl Copied {
    /// Copies `workspace` for `job`.
    pub(super) async fn of(workspace: &Path, job: &JobSetup) -> Result<Self, String> {
        let files = FilesCopy::of(workspace)
            .await
            .map_err(|error| error.to_string())?;
        let (servers, folders) = job.reaches_besides();
        Ok(Self {
            files,
            servers,
            folders,
        })
    }

    pub(super) const fn files(&self) -> &FilesCopy {
        &self.files
    }

    /// Removes the copy, and returns its folder when that is still there.
    pub(super) async fn remove(self) -> Option<PathBuf> {
        self.files.remove().await.err()
    }
}
