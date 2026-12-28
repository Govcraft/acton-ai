//! A copy of a workspace's files that a run can change freely.
//!
//! A turn that is run several more times can edit files each time. Each run
//! therefore works in a copy of its own: a separate local clone of the
//! workspace's git repository in a temporary folder, with the changes that
//! are not committed laid over it.
//!
//! A clone and not a `git worktree`: a worktree shares the real
//! repository's branches, stash and config, so a run that commits or
//! switches a branch would change the person's repository. The clone has
//! no remote either, so a push from inside it has nowhere to go.
//!
//! What git ignores is not copied: dependencies, build output, `.env`. A
//! check can fail in the copy for that reason alone, and whoever shows the
//! runs says so.

use std::path::{Path, PathBuf};
use std::process::Stdio;

use tokio::process::Command;

/// A copy of a workspace. The folder is removed when this is dropped.
#[derive(Debug)]
pub(crate) struct FilesCopy {
    /// Holds the temporary folder for as long as the copy is in use.
    kept: tempfile::TempDir,
    /// The top of the repository that was copied, by where it really is.
    top: PathBuf,
    /// The copy of that.
    clone: PathBuf,
    /// The copy of the workspace itself, which is a folder inside the
    /// clone when the workspace is one inside its repository.
    workspace: PathBuf,
}

/// Why a workspace has no copy for a run to work in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum WhyNoCopy {
    /// It is not inside a git repository, so there is nothing to clone.
    NotInGit,
    /// It is a folder inside a repository, and git ignores it or finds no
    /// file in it. The copy of the repository would be without it.
    LeftOutByGit,
}

impl std::fmt::Display for WhyNoCopy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NotInGit => "the workspace is not in a git repository",
            Self::LeftOutByGit => {
                "git ignores the workspace or has no file in it, so a copy would be without it"
            }
        })
    }
}

/// Why no copy could be made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum NoCopy {
    /// There can be none.
    Never(WhyNoCopy),
    /// A step failed. Holds what to tell the person.
    Failed(String),
}

impl std::fmt::Display for NoCopy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Never(why) => why.fmt(f),
            Self::Failed(why) => f.write_str(why),
        }
    }
}

/// Why there can be no copy of `workspace`. `None` when there can.
pub(crate) async fn why_no_copy(workspace: &Path) -> Option<WhyNoCopy> {
    // The way from the top of the repository to the folder, empty at the
    // top itself, which every copy has.
    let Ok(inside) = git(workspace, &["rev-parse", "--show-prefix"]).await else {
        return Some(WhyNoCopy::NotInGit);
    };
    if inside.trim().is_empty() {
        return None;
    }
    let files = [
        "ls-files",
        "-z",
        "--cached",
        "--others",
        "--exclude-standard",
        "--",
        ".",
    ];
    let has_files = git(workspace, &files)
        .await
        .is_ok_and(|files| !files.is_empty());
    (!has_files).then_some(WhyNoCopy::LeftOutByGit)
}

impl FilesCopy {
    /// Copies `workspace` as it is now: its repository's last commit, the
    /// changes not yet committed, and the files git neither tracks nor
    /// ignores.
    pub(crate) async fn of(workspace: &Path) -> Result<Self, NoCopy> {
        if let Some(why) = why_no_copy(workspace).await {
            return Err(NoCopy::Never(why));
        }
        let top = match git(workspace, &["rev-parse", "--show-toplevel"]).await {
            Ok(top) => PathBuf::from(top.trim_end_matches(['\n', '\r'])),
            Err(_) => return Err(NoCopy::Never(WhyNoCopy::NotInGit)),
        };
        let really = tokio::fs::canonicalize(&top)
            .await
            .unwrap_or_else(|_| top.clone());
        let inside = tokio::fs::canonicalize(workspace)
            .await
            .ok()
            .and_then(|workspace| workspace.strip_prefix(&really).map(Path::to_path_buf).ok())
            .unwrap_or_default();

        let kept = tempfile::Builder::new()
            .prefix("acton-ai-again-")
            .tempdir()
            .map_err(|error| NoCopy::Failed(format!("no temporary folder: {error}")))?;
        let clone = kept.path().join("files");
        let (from, to) = (top.display().to_string(), clone.display().to_string());
        // `--no-hardlinks`: the copy shares no file with the repository,
        // so nothing done to it can reach the original's objects.
        git(
            kept.path(),
            &["clone", "--quiet", "--local", "--no-hardlinks", &from, &to],
        )
        .await
        .map_err(NoCopy::Failed)?;
        // A repository without a commit clones without a remote to remove.
        let _ = git(&clone, &["remote", "remove", "origin"]).await;

        // What differs from the last commit: changed and new files are
        // copied over, and files deleted without a commit are deleted.
        let listed = git(
            &top,
            &[
                "ls-files",
                "-z",
                "--modified",
                "--others",
                "--deleted",
                "--exclude-standard",
            ],
        )
        .await
        .map_err(NoCopy::Failed)?;
        // What was added for the next commit does not differ from the
        // index, so the list above is without it.
        let added = ["diff", "--cached", "--name-only", "--no-renames", "-z"];
        let added = git(&top, &added).await.map_err(NoCopy::Failed)?;
        let names = listed.split('\0').chain(added.split('\0'));
        for name in names.filter(|name| !name.is_empty()) {
            let (theirs, ours) = (top.join(name), clone.join(name));
            lay_over(&theirs, &ours)
                .await
                .map_err(|error| NoCopy::Failed(format!("{name} was not copied: {error}")))?;
        }

        Ok(Self {
            workspace: clone.join(inside),
            kept,
            top: really,
            clone,
        })
    }

    /// The copy of the workspace: where a run's tools work.
    pub(crate) fn workspace(&self) -> &Path {
        &self.workspace
    }

    /// Where the folder `original` of the repository is in the copy. `None`
    /// when it is not in the repository, or was not copied.
    pub(crate) async fn folder_like(&self, original: &Path) -> Option<PathBuf> {
        let really = tokio::fs::canonicalize(original).await.ok()?;
        let copied = self.clone.join(really.strip_prefix(&self.top).ok()?);
        let found = tokio::fs::metadata(&copied).await.ok()?;
        found.is_dir().then_some(copied)
    }

    /// Takes out of the copy what lies at `closed` in the original: files
    /// and folders the tools are kept out of there. Where a home folder is
    /// the repository, a saved sign-in can be among what was copied, and
    /// nobody keeps the tools out of its copy. A folder that holds the
    /// workspace stays: the tools work in there, closed or not.
    pub(crate) async fn leave_out(&self, closed: &[PathBuf]) -> std::io::Result<()> {
        for path in closed {
            let really = tokio::fs::canonicalize(path).await;
            let inside = [really.as_deref().ok(), Some(path)]
                .into_iter()
                .flatten()
                .find_map(|path| path.strip_prefix(&self.top).ok());
            let Some(inside) = inside.filter(|inside| !inside.as_os_str().is_empty()) else {
                continue;
            };
            let copied = self.clone.join(inside);
            if self.workspace.starts_with(&copied) {
                continue;
            }
            let removed = match tokio::fs::symlink_metadata(&copied).await {
                Err(_) => continue,
                Ok(found) if found.is_dir() => tokio::fs::remove_dir_all(&copied).await,
                Ok(_) => tokio::fs::remove_file(&copied).await,
            };
            removed?;
        }
        Ok(())
    }

    /// Removes the copy, and returns its folder when that is still there
    /// afterwards.
    pub(crate) async fn remove(self) -> Result<(), PathBuf> {
        let folder = self.kept.path().to_path_buf();
        let removed = tokio::task::spawn_blocking(move || self.kept.close()).await;
        let why = match removed {
            Ok(Ok(())) => return Ok(()),
            Ok(Err(error)) => error.to_string(),
            Err(error) => error.to_string(),
        };
        if tokio::fs::try_exists(&folder).await.unwrap_or(true) {
            tracing::warn!(folder = %folder.display(), why, "a copy of the files was left behind");
            return Err(folder);
        }
        Ok(())
    }
}

/// Makes `ours` what `theirs` is: the same file, the same link, or absent.
async fn lay_over(theirs: &Path, ours: &Path) -> std::io::Result<()> {
    let Ok(found) = tokio::fs::symlink_metadata(theirs).await else {
        // Deleted in the workspace and not yet committed.
        return match tokio::fs::remove_file(ours).await {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error),
            _ => Ok(()),
        };
    };
    if let Some(parent) = ours.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    if found.is_symlink() {
        let target = tokio::fs::read_link(theirs).await?;
        let _ = tokio::fs::remove_file(ours).await;
        #[cfg(unix)]
        tokio::fs::symlink(&target, ours).await?;
        #[cfg(not(unix))]
        drop(target);
        return Ok(());
    }
    if found.is_file() {
        tokio::fs::copy(theirs, ours).await?;
    }
    // A folder git lists is a repository of its own inside this one, and
    // is left as the clone has it.
    Ok(())
}

/// Runs git in `directory` and returns what it printed, or what it said
/// went wrong.
async fn git(directory: &Path, arguments: &[&str]) -> Result<String, String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(directory)
        .args(arguments)
        .stdin(Stdio::null())
        // The person's own git settings decide nothing here: no prompt for
        // a password, and no pager.
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_PAGER", "cat")
        .kill_on_drop(true)
        .output()
        .await
        .map_err(|error| format!("git could not be run: {error}"))?;
    if output.status.success() {
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    } else {
        Err(format!(
            "git {} failed: {}",
            arguments.first().copied().unwrap_or_default(),
            String::from_utf8_lossy(&output.stderr).trim()
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A repository with one committed file, one ignored file, and a
    /// remote it could push to.
    async fn repository() -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("a folder");
        let at = dir.path();
        for arguments in [
            &["init", "--quiet"][..],
            &[
                "remote",
                "add",
                "origin",
                "https://example.invalid/repo.git",
            ],
        ] {
            git(at, arguments).await.expect("git runs");
        }
        std::fs::write(at.join(".gitignore"), "ignored/\n.env\n").expect("written");
        std::fs::write(at.join("kept.txt"), "committed\n").expect("written");
        std::fs::write(at.join("gone.txt"), "to be deleted\n").expect("written");
        git(at, &["add", "."]).await.expect("git runs");
        git(
            at,
            &[
                "-c",
                "user.name=A Person",
                "-c",
                "user.email=person@example.invalid",
                "commit",
                "--quiet",
                "-m",
                "first",
            ],
        )
        .await
        .expect("git commits");
        dir
    }

    #[tokio::test]
    async fn the_copy_holds_the_files_as_they_are_now_without_what_git_ignores() {
        let repository = repository().await;
        let at = repository.path();
        std::fs::write(at.join("kept.txt"), "changed, not committed\n").expect("written");
        std::fs::remove_file(at.join("gone.txt")).expect("removed");
        std::fs::create_dir(at.join("new")).expect("made");
        std::fs::write(at.join("new/untracked.txt"), "new\n").expect("written");
        std::fs::create_dir(at.join("ignored")).expect("made");
        std::fs::write(at.join("ignored/dependency"), "big\n").expect("written");
        std::fs::write(at.join(".env"), "KEY=secret\n").expect("written");

        let copy = FilesCopy::of(at).await.expect("a copy is made");
        let read = |name: &str| std::fs::read_to_string(copy.workspace().join(name));

        assert_eq!(
            read("kept.txt").expect("copied"),
            "changed, not committed\n"
        );
        assert_eq!(read("new/untracked.txt").expect("copied"), "new\n");
        assert!(
            read("gone.txt").is_err(),
            "a deleted file is not in the copy"
        );
        assert!(read("ignored/dependency").is_err());
        assert!(read(".env").is_err(), "an ignored secret is not copied");
    }

    #[tokio::test]
    async fn what_was_added_for_the_next_commit_is_in_the_copy() {
        let repository = repository().await;
        let at = repository.path();
        std::fs::write(at.join("kept.txt"), "changed and added\n").expect("written");
        std::fs::write(at.join("fresh.txt"), "added\n").expect("written");
        git(at, &["add", "."]).await.expect("git runs");
        git(at, &["mv", "gone.txt", "moved.txt"])
            .await
            .expect("git runs");

        let copy = FilesCopy::of(at).await.expect("a copy is made");
        let read = |name: &str| std::fs::read_to_string(copy.workspace().join(name));

        assert_eq!(read("kept.txt").expect("copied"), "changed and added\n");
        assert_eq!(read("fresh.txt").expect("copied"), "added\n");
        assert_eq!(read("moved.txt").expect("copied"), "to be deleted\n");
        assert!(read("gone.txt").is_err());
    }

    #[tokio::test]
    async fn a_workspace_that_git_leaves_out_has_no_copy() {
        let repository = repository().await;
        let at = repository.path();
        let ignored = at.join("ignored/work");
        std::fs::create_dir_all(&ignored).expect("made");
        std::fs::write(ignored.join("file"), "x").expect("written");
        let empty = at.join("empty");
        std::fs::create_dir(&empty).expect("made");

        for folder in [&ignored, &empty] {
            let why = why_no_copy(folder).await;
            assert_eq!(why, Some(WhyNoCopy::LeftOutByGit), "{}", folder.display());
            let refused = FilesCopy::of(folder).await.expect_err("no copy");
            assert_eq!(refused, NoCopy::Never(WhyNoCopy::LeftOutByGit));
        }
        assert_eq!(why_no_copy(at).await, None);
        std::fs::write(empty.join("file"), "x").expect("written");
        assert_eq!(why_no_copy(&empty).await, None);
    }

    #[tokio::test]
    async fn nothing_done_in_the_copy_reaches_the_repository_or_a_remote() {
        let repository = repository().await;
        let at = repository.path();
        let copy = FilesCopy::of(at).await.expect("a copy is made");
        let inside = copy.workspace().to_path_buf();

        assert_eq!(
            git(&inside, &["remote"]).await.expect("git runs").trim(),
            ""
        );
        std::fs::write(inside.join("kept.txt"), "a run wrote this\n").expect("written");
        git(&inside, &["checkout", "--quiet", "-b", "a-runs-branch"])
            .await
            .expect("git runs");

        assert_eq!(
            std::fs::read_to_string(at.join("kept.txt")).expect("read"),
            "committed\n"
        );
        let branches = git(at, &["branch", "--list", "a-runs-branch"])
            .await
            .expect("git runs");
        assert_eq!(branches.trim(), "");

        // The copy goes when it is let go of.
        drop(copy);
        assert!(!inside.exists());
    }

    #[tokio::test]
    async fn a_workspace_inside_its_repository_is_copied_as_that_folder() {
        let repository = repository().await;
        let at = repository.path();
        std::fs::create_dir(at.join("crate")).expect("made");
        std::fs::write(at.join("crate/lib.rs"), "// new\n").expect("written");

        let copy = FilesCopy::of(&at.join("crate"))
            .await
            .expect("a copy is made");

        assert!(copy.workspace().ends_with("files/crate"));
        assert!(copy.workspace().join("lib.rs").exists());
    }

    #[tokio::test]
    async fn what_the_tools_are_kept_out_of_is_not_in_the_copy() {
        let repository = repository().await;
        let at = repository.path();
        std::fs::create_dir_all(at.join("config/sign-in")).expect("made");
        std::fs::write(at.join("config/sign-in/token"), "secret").expect("written");
        std::fs::write(at.join("config/other"), "kept").expect("written");
        let elsewhere = tempfile::tempdir().expect("a folder");

        let copy = FilesCopy::of(at).await.expect("a copy is made");
        let inside = copy.workspace().to_path_buf();
        assert!(inside.join("config/sign-in/token").exists());
        let closed = [
            at.join("config/sign-in"),
            at.join("kept.txt"),
            at.join("was/never/there"),
            elsewhere.path().to_path_buf(),
        ];
        copy.leave_out(&closed).await.expect("they are taken out");

        assert!(!inside.join("config/sign-in").exists());
        assert!(!inside.join("kept.txt").exists());
        assert!(inside.join("config/other").exists());
        assert!(at.join("config/sign-in/token").exists() && elsewhere.path().exists());

        copy.remove().await.expect("it is removed");
        assert!(!inside.exists());
    }

    #[tokio::test]
    async fn a_closed_folder_that_holds_the_workspace_stays_in_the_copy() {
        let repository = repository().await;
        let at = repository.path();
        let work = at.join("closed/work");
        std::fs::create_dir_all(work.join("closed-too")).expect("made");
        std::fs::write(work.join("mine"), "mine").expect("written");
        std::fs::write(work.join("closed-too/token"), "secret").expect("written");

        let copy = FilesCopy::of(&work).await.expect("a copy is made");
        let closed = [at.join("closed"), work.clone(), work.join("closed-too")];
        copy.leave_out(&closed)
            .await
            .expect("the last is taken out");

        assert!(copy.workspace().join("mine").exists());
        assert!(!copy.workspace().join("closed-too").exists());
        let like = copy.folder_like(&work).await.expect("it was copied");
        assert_eq!(like, copy.workspace());
        assert_eq!(copy.folder_like(&at.join("never-there")).await, None);
        assert_eq!(copy.folder_like(&std::env::temp_dir()).await, None);
    }

    #[tokio::test]
    async fn a_folder_outside_a_repository_has_no_copy() {
        let plain = tempfile::tempdir().expect("a folder");
        // A folder under a repository would be found; the system's
        // temporary folder is not in one.
        let made = FilesCopy::of(plain.path()).await;
        assert_eq!(made.err(), Some(NoCopy::Never(WhyNoCopy::NotInGit)));
    }
}
