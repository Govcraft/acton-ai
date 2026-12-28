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

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Stdio;

use tokio::process::Command;

/// A copy of a workspace. The folder is removed when this is dropped.
#[derive(Debug)]
pub(crate) struct FilesCopy {
    /// Holds the temporary folder for as long as the copy is in use.
    _kept: tempfile::TempDir,
    /// The copy of the workspace itself, which is a folder inside the
    /// clone when the workspace is one inside its repository.
    workspace: PathBuf,
}

/// Why no copy could be made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum NoCopy {
    /// The workspace is not inside a git repository, so there is nothing
    /// to clone.
    NotARepository,
    /// A step failed. Holds what to tell the person.
    Failed(String),
}

impl std::fmt::Display for NoCopy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotARepository => f.write_str("the workspace is not in a git repository"),
            Self::Failed(why) => f.write_str(why),
        }
    }
}

/// Whether `workspace` is inside a git repository, so that a copy of it
/// can be made.
pub(crate) async fn can_copy(workspace: &Path) -> bool {
    git(workspace, &["rev-parse", "--show-toplevel"])
        .await
        .is_ok()
}

impl FilesCopy {
    /// Copies `workspace` as it is now: its repository's last commit, the
    /// changes not yet committed, and the files git neither tracks nor
    /// ignores.
    pub(crate) async fn of(workspace: &Path) -> Result<Self, NoCopy> {
        let top = match git(workspace, &["rev-parse", "--show-toplevel"]).await {
            Ok(top) => PathBuf::from(top.trim_end_matches(['\n', '\r'])),
            Err(_) => return Err(NoCopy::NotARepository),
        };
        let inside = tokio::fs::canonicalize(workspace)
            .await
            .ok()
            .zip(tokio::fs::canonicalize(&top).await.ok())
            .and_then(|(workspace, top)| workspace.strip_prefix(&top).map(Path::to_path_buf).ok())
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
        let names = listed.split('\0').filter(|name| !name.is_empty());
        lay_over(&top, &clone, &names.collect())
            .await
            .map_err(NoCopy::Failed)?;

        Ok(Self {
            workspace: clone.join(inside),
            _kept: kept,
        })
    }

    /// The copy of the workspace: where a run's tools work.
    pub(crate) fn workspace(&self) -> &Path {
        &self.workspace
    }
}

/// Makes each of `names` in `ours` what it is in `theirs`: the same file, the
/// same link, or absent.
///
/// A file can have become a folder since the last commit, a folder a file,
/// and either a link. So whatever is of another kind now is taken away
/// before anything is written. Nothing is ever written through a link: it
/// can lead out of the copy, to the person's own files.
async fn lay_over(theirs: &Path, ours: &Path, names: &BTreeSet<&str>) -> Result<(), String> {
    let not_copied = |name: &str, error: std::io::Error| format!("{name} was not copied: {error}");
    let mut to_write = Vec::new();
    for name in names {
        let found = entry_at(theirs, name).await;
        let copied = entry_at(ours, name).await;
        let stays = match (&found, &copied) {
            (_, None) => true,
            (None, Some(_)) => false,
            (Some(found), Some(copied)) => found.file_type() == copied.file_type(),
        };
        if !stays {
            let gone = ours.join(name);
            let removed = match copied {
                Some(copied) if copied.is_dir() => tokio::fs::remove_dir_all(gone).await,
                _ => tokio::fs::remove_file(gone).await,
            };
            removed.map_err(|error| not_copied(name, error))?;
        }
        // A folder git lists is a repository of its own inside this one, and
        // is left as the clone has it. Anything else, such as a pipe, has
        // nothing to copy, and reading it could wait forever.
        if let Some(found) = found.filter(|found| found.is_file() || found.is_symlink()) {
            to_write.push((name, found));
        }
    }
    for (name, found) in to_write {
        let (from, to) = (theirs.join(name), ours.join(name));
        let written = async {
            clear_way(ours, name).await?;
            if found.is_symlink() {
                link_like(&from, &to).await
            } else {
                tokio::fs::copy(&from, &to).await.map(drop)
            }
        };
        written.await.map_err(|error| not_copied(name, error))?;
    }
    Ok(())
}

/// What lies at `name` below `top`. `None` when nothing does, also when the
/// way there leads through a link: git keeps nothing behind one.
async fn entry_at(top: &Path, name: &str) -> Option<std::fs::Metadata> {
    let mut at = top.to_path_buf();
    let mut parts = Path::new(name).components().peekable();
    while let Some(part) = parts.next() {
        at.push(part);
        let found = tokio::fs::symlink_metadata(&at).await.ok()?;
        if parts.peek().is_none() {
            return Some(found);
        }
        if !found.is_dir() {
            return None;
        }
    }
    None
}

/// Makes the folders that `name` lies in below `top`, and takes away a link
/// or a file that is in the place of one, and a link at `name` itself.
///
/// This looks at what is there and not at what git listed, so that a write
/// to `name` stays below `top` whatever the list left out.
async fn clear_way(top: &Path, name: &str) -> std::io::Result<()> {
    let mut at = top.to_path_buf();
    let mut parts = Path::new(name).components().peekable();
    while let Some(part) = parts.next() {
        at.push(part);
        let is_folder = parts.peek().is_some();
        match tokio::fs::symlink_metadata(&at).await {
            Ok(found) if found.is_symlink() || (is_folder && !found.is_dir()) => {
                tokio::fs::remove_file(&at).await?;
            }
            Ok(_) => continue,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        if is_folder {
            tokio::fs::create_dir(&at).await?;
        }
    }
    Ok(())
}

async fn link_like(from: &Path, to: &Path) -> std::io::Result<()> {
    let target = tokio::fs::read_link(from).await?;
    let _ = tokio::fs::remove_file(to).await;
    #[cfg(unix)]
    tokio::fs::symlink(&target, to).await?;
    #[cfg(not(unix))]
    drop(target);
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
    async fn a_folder_outside_a_repository_has_no_copy() {
        let plain = tempfile::tempdir().expect("a folder");
        // A folder under a repository would be found; the system's
        // temporary folder is not in one.
        let made = FilesCopy::of(plain.path()).await;
        assert_eq!(made.err(), Some(NoCopy::NotARepository));
    }

    async fn commit(at: &Path) {
        git(at, &["add", "."]).await.expect("git runs");
        let commit = [
            "-c",
            "user.name=A Person",
            "-c",
            "user.email=person@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "as it is",
        ];
        git(at, &commit).await.expect("git commits");
    }

    /// The person replaced a committed link with a file or a folder. In the
    /// clone it is still a link at first, and it leads out of the clone. What
    /// was written there went through it, into the person's own files.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_copy_is_not_written_through_a_link_to_a_file() {
        let outside = tempfile::tempdir().expect("a folder");
        let file = outside.path().join("file");
        std::fs::write(&file, "outside").expect("written");
        let repository = repository().await;
        let at = repository.path();
        std::os::unix::fs::symlink(&file, at.join("was-link")).expect("linked");
        commit(at).await;
        std::fs::remove_file(at.join("was-link")).expect("removed");
        std::fs::write(at.join("was-link"), "a file now").expect("written");

        let copy = FilesCopy::of(at).await.expect("a copy is made");

        let read = |path: PathBuf| std::fs::read_to_string(path).expect("it is there");
        assert_eq!(read(file), "outside");
        assert_eq!(read(copy.workspace().join("was-link")), "a file now");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_copy_is_not_written_through_a_link_to_a_folder() {
        let outside = tempfile::tempdir().expect("a folder");
        std::fs::write(outside.path().join("inner"), "outside").expect("written");
        let repository = repository().await;
        let at = repository.path();
        std::os::unix::fs::symlink(outside.path(), at.join("was-link")).expect("linked");
        commit(at).await;
        std::fs::remove_file(at.join("was-link")).expect("removed");
        std::fs::create_dir(at.join("was-link")).expect("made");
        std::fs::write(at.join("was-link/inner"), "a folder now").expect("written");
        std::fs::write(at.join("was-link/new"), "new").expect("written");

        let copy = FilesCopy::of(at).await.expect("a copy is made");

        let read = |path: PathBuf| std::fs::read_to_string(path).expect("it is there");
        assert_eq!(read(outside.path().join("inner")), "outside");
        assert!(!outside.path().join("new").exists());
        assert_eq!(
            read(copy.workspace().join("was-link/inner")),
            "a folder now"
        );
    }

    /// Taken up for the next commit, the folder is no news to git. Only what
    /// changed in it since is, and the link is not on that list.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_link_replaced_for_the_next_commit_leads_nothing_out() {
        let outside = tempfile::tempdir().expect("a folder");
        for name in ["changed", "deleted"] {
            std::fs::write(outside.path().join(name), "outside").expect("written");
        }
        let repository = repository().await;
        let at = repository.path();
        let was_link = at.join("was-link");
        std::os::unix::fs::symlink(outside.path(), &was_link).expect("linked");
        commit(at).await;
        std::fs::remove_file(&was_link).expect("removed");
        std::fs::create_dir(&was_link).expect("made");
        std::fs::write(was_link.join("changed"), "at first").expect("written");
        std::fs::write(was_link.join("deleted"), "at first").expect("written");
        git(at, &["add", "."]).await.expect("git runs");
        std::fs::write(was_link.join("changed"), "changed since").expect("written");
        std::fs::remove_file(was_link.join("deleted")).expect("removed");

        let copy = FilesCopy::of(at).await.expect("a copy is made");

        for name in ["changed", "deleted"] {
            let text = std::fs::read_to_string(outside.path().join(name));
            assert_eq!(text.expect("it is still there"), "outside", "{name}");
        }
        let copied = copy.workspace().join("was-link");
        let changed = std::fs::read_to_string(copied.join("changed"));
        assert_eq!(changed.expect("copied"), "changed since");
        assert!(!copied.join("deleted").exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_file_that_became_a_pipe_is_left_out_and_not_waited_for() {
        let repository = repository().await;
        let at = repository.path();
        std::fs::remove_file(at.join("kept.txt")).expect("removed");
        let made = Command::new("mkfifo").arg(at.join("kept.txt")).status();
        assert!(made.await.expect("mkfifo runs").success());

        let copy = tokio::time::timeout(std::time::Duration::from_secs(20), FilesCopy::of(at));

        let copy = copy.await.expect("it does not wait").expect("a copy");
        assert!(!copy.workspace().join("kept.txt").exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_folder_that_became_a_link_is_a_link_in_the_copy() {
        let outside = tempfile::tempdir().expect("a folder");
        std::fs::write(outside.path().join("inner"), "outside").expect("written");
        let repository = repository().await;
        let at = repository.path();
        std::fs::create_dir(at.join("becomes-link")).expect("made");
        std::fs::write(at.join("becomes-link/inner"), "inside").expect("written");
        commit(at).await;
        std::fs::remove_dir_all(at.join("becomes-link")).expect("removed");
        std::os::unix::fs::symlink(outside.path(), at.join("becomes-link")).expect("linked");

        let copy = FilesCopy::of(at).await.expect("a copy is made");

        let link = std::fs::read_link(copy.workspace().join("becomes-link"));
        assert_eq!(link.expect("a link"), outside.path());
        let inner = std::fs::read_to_string(outside.path().join("inner"));
        assert_eq!(inner.expect("it is there"), "outside");
    }
}
