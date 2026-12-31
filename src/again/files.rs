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
        Self::kept_in(&std::env::temp_dir(), workspace).await
    }

    /// The same, in a new folder in `place`.
    pub(crate) async fn kept_in(place: &Path, workspace: &Path) -> Result<Self, NoCopy> {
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

        let kept = folder_in(place).map_err(no_folder)?;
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
        let names = names.filter(|name| !name.is_empty()).collect();
        lay_over(&top, &clone, &names)
            .await
            .map_err(NoCopy::Failed)?;

        Ok(Self {
            workspace: clone.join(inside),
            kept,
            top: really,
            clone,
        })
    }

    /// A copy of this copy as it is now, in a new folder in `place`.
    ///
    /// The two share the files that hold git's history, as links to one file
    /// on disk, so a further copy takes the room of its own files only. Git
    /// never writes to such a file once it is there: it makes a new one or
    /// takes the name away, and neither is seen in the other copy. A command
    /// that makes one writable and writes to it is seen in both.
    pub(crate) async fn once_more_in(&self, place: &Path) -> Result<Self, NoCopy> {
        let kept = folder_in(place).map_err(no_folder)?;
        let (from, to) = (self.clone.clone(), kept.path().join("files"));
        let inside = self.workspace.strip_prefix(&self.clone);
        let workspace = to.join(inside.unwrap_or(Path::new("")));
        let clone = to.clone();
        let copying =
            tokio::task::spawn_blocking(move || tree_like(&from, &to, &from.join(HISTORY), false));
        let copied = copying.await.map_err(std::io::Error::other);
        copied
            .and_then(|copied| copied)
            .map_err(|error| NoCopy::Failed(error.to_string()))?;
        Ok(Self {
            kept,
            top: self.top.clone(),
            clone,
            workspace,
        })
    }

    /// How much room the copy takes.
    pub(crate) async fn room(&self) -> Room {
        let clone = self.clone.clone();
        let measuring = tokio::task::spawn_blocking(move || {
            let history = clone.join(HISTORY);
            let all = bytes_in(&clone);
            let shared = bytes_in(&history);
            Room {
                files: all.saturating_sub(shared),
                history: shared,
            }
        });
        measuring.await.unwrap_or_default()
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

/// Where a clone keeps git's history.
const HISTORY: &str = ".git/objects";

/// The room a copy takes on disk, in bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Room {
    /// What every further copy takes as well.
    pub(crate) files: u64,
    /// What further copies share with it.
    pub(crate) history: u64,
}

/// A new folder in `place` that only this person can open.
fn folder_in(place: &Path) -> std::io::Result<tempfile::TempDir> {
    tempfile::Builder::new()
        .prefix("acton-ai-again-")
        .tempdir_in(place)
}

fn no_folder(error: std::io::Error) -> NoCopy {
    NoCopy::Failed(format!("no temporary folder: {error}"))
}

/// Makes `to` a copy of the folder `from`. A link becomes the same link, and
/// a file in `shared` is one more name for the same file where the file
/// system can do that. What is none of these, such as a pipe, is left out.
fn tree_like(from: &Path, to: &Path, shared: &Path, sharing: bool) -> std::io::Result<()> {
    let sharing = sharing || from == shared;
    std::fs::create_dir(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let (theirs, ours) = (entry.path(), to.join(entry.file_name()));
        let kind = entry.file_type()?;
        let copied = if kind.is_dir() {
            tree_like(&theirs, &ours, shared, sharing)
        } else if kind.is_symlink() {
            same_link(&theirs, &ours)
        } else if kind.is_file() {
            let linked = sharing && std::fs::hard_link(&theirs, &ours).is_ok();
            if linked {
                Ok(())
            } else {
                std::fs::copy(&theirs, &ours).map(drop)
            }
        } else {
            Ok(())
        };
        copied.map_err(|error| match kind.is_dir() {
            // It names the file already.
            true => error,
            false => std::io::Error::new(
                error.kind(),
                format!("{} was not copied: {error}", entry.path().display()),
            ),
        })?;
    }
    Ok(())
}

fn same_link(from: &Path, to: &Path) -> std::io::Result<()> {
    let target = std::fs::read_link(from)?;
    #[cfg(unix)]
    std::os::unix::fs::symlink(target, to)?;
    #[cfg(not(unix))]
    let _ = (target, to);
    Ok(())
}

/// The bytes of all files in `folder`. What can't be read counts nothing.
fn bytes_in(folder: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return 0;
    };
    let sizes = entries.flatten().map(|entry| match entry.file_type() {
        Ok(kind) if kind.is_dir() => bytes_in(&entry.path()),
        Ok(kind) if kind.is_file() => entry.metadata().map_or(0, |about| about.len()),
        _ => 0,
    });
    sizes.sum()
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
    let mut git = Command::new("git");
    // Without this, a console window opens for each of these on Windows when
    // the program has no console of its own, as a desktop app has none.
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        git.creation_flags(CREATE_NO_WINDOW);
    }
    let output = git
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
        commit(at).await;
        dir
    }

    /// Commits everything that is there.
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
    async fn a_path_that_changed_its_kind_is_copied_as_it_is_now() {
        for (added, half) in [(false, false), (true, false), (true, true)] {
            let repository = repository().await;
            let at = repository.path();
            std::fs::create_dir_all(at.join("folder/deep")).expect("made");
            std::fs::write(at.join("folder/deep/file"), "x").expect("written");
            commit(at).await;

            std::fs::remove_file(at.join("kept.txt")).expect("removed");
            if half {
                // What went is added, and what came is not.
                git(at, &["add", "--all"]).await.expect("git runs");
            }
            std::fs::create_dir(at.join("kept.txt")).expect("made");
            std::fs::write(at.join("kept.txt/inside"), "a folder now").expect("written");
            std::fs::remove_dir_all(at.join("folder")).expect("removed");
            std::fs::write(at.join("folder"), "a file now").expect("written");
            if added && !half {
                git(at, &["add", "--all"]).await.expect("git runs");
            }

            let copy = FilesCopy::of(at).await.expect("a copy is made");
            let read = |name: &str| std::fs::read_to_string(copy.workspace().join(name));
            assert_eq!(read("kept.txt/inside").expect("copied"), "a folder now");
            assert_eq!(read("folder").expect("copied"), "a file now");
        }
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

    /// A shallow repository is one `git clone` can't share the history of.
    #[tokio::test]
    async fn a_further_copy_is_the_same_and_shares_the_history_only() {
        let whole = repository().await;
        std::fs::write(whole.path().join("kept.txt"), "second\n").expect("written");
        commit(whole.path()).await;
        let place = tempfile::tempdir().expect("a folder");
        let shallow = place.path().join("shallow");
        let from = format!("file://{}", whole.path().display());
        let to = shallow.display().to_string();
        let clone = ["clone", "--quiet", "--depth", "1", &from, &to];
        git(place.path(), &clone).await.expect("git clones");
        std::fs::write(shallow.join("new.txt"), "new\n").expect("written");
        #[cfg(unix)]
        std::os::unix::fs::symlink("kept.txt", shallow.join("link")).expect("linked");

        for at in [whole.path(), &shallow] {
            let first = FilesCopy::of(at).await.expect("a copy is made");
            let kept = || std::fs::read_to_string(first.workspace().join("kept.txt"));
            // Git may give what it checks out other line ends on Windows.
            let as_it_was = kept().expect("read");
            assert_eq!(as_it_was.trim_end(), "second");
            let further = first.once_more_in(place.path()).await.expect("another");
            for asked in [&["status", "--short"][..], &["log", "--format=%H"]] {
                let of = async |copy: &FilesCopy| git(copy.workspace(), asked).await;
                assert_eq!(of(&further).await, of(&first).await);
            }
            // What is done in one is not seen in the other.
            std::fs::write(further.workspace().join("kept.txt"), "mine\n").expect("written");
            commit(further.workspace()).await;
            let _ = git(further.workspace(), &["gc", "--quiet", "--prune=now"]).await;
            assert_eq!(kept().expect("read"), as_it_was);
            git(first.workspace(), &["fsck"])
                .await
                .expect("it is whole");
            let room = first.room().await;
            assert!(room.files > 0 && room.history > 0, "{room:?}");
            let folder = further.workspace().to_path_buf();
            further.remove().await.expect("removed");
            assert!(!folder.exists());
            git(first.workspace(), &["fsck"])
                .await
                .expect("it is whole");
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_further_copy_takes_no_room_for_the_history() {
        use std::os::unix::fs::MetadataExt as _;

        let repository = repository().await;
        let first = FilesCopy::of(repository.path()).await.expect("a copy");
        let place = tempfile::tempdir().expect("a folder");
        let further = first.once_more_in(place.path()).await.expect("another");
        let head = git(first.workspace(), &["rev-parse", "HEAD"]).await;
        let head = head.expect("there is one");
        let object = Path::new(HISTORY).join(&head[..2]).join(head[2..].trim());
        let file = |copy: &FilesCopy, name: &Path| {
            let about = std::fs::metadata(copy.workspace().join(name));
            about.expect("it is there").ino()
        };
        assert_eq!(file(&first, &object), file(&further, &object));
        // The person's own is never one of them.
        let theirs = std::fs::metadata(repository.path().join(&object));
        let theirs = theirs.expect("it is there");
        assert_ne!(file(&first, &object), theirs.ino());
        assert_eq!(theirs.nlink(), 1);
        let own = Path::new("kept.txt");
        assert_ne!(file(&first, own), file(&further, own));
    }

    /// No file can have a second name on another disk.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn where_no_file_can_be_shared_a_further_copy_has_its_own() {
        use std::os::unix::fs::MetadataExt as _;

        let repository = repository().await;
        let first = FilesCopy::of(repository.path()).await.expect("a copy");
        let device = |path: &Path| std::fs::metadata(path).map(|about| about.dev()).ok();
        let memory = Path::new("/dev/shm");
        let here = device(first.workspace());
        if device(memory).is_none() || device(memory) == here {
            eprintln!("skipped: there is one disk only");
            return;
        }
        let place = tempfile::tempdir_in(memory).expect("a folder");
        let further = first.once_more_in(place.path()).await.expect("another");
        assert_ne!(device(further.workspace()), here);
        git(further.workspace(), &["fsck"])
            .await
            .expect("it is whole");
        assert_eq!(first.room().await.history, further.room().await.history);
    }
}
