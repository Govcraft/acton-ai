//! Files in a worktree that git ignores. No merge and no branch has them, and
//! they go with the worktree's files, so the person hears of them before.

use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use super::change::{Ignored, WorktreeError};
use super::git::{parts, path_of};
use super::kept::About;
use super::steps::Steps;

/// How git marks a file that it ignores in its list.
const MARK: &[u8] = b"!! ";

/// Folders that a build, a package manager or a test run fills, and that the
/// next one fills again.
const MADE_AGAIN: [&str; 28] = [
    ".cache",
    ".eggs",
    ".gradle",
    ".mypy_cache",
    ".next",
    ".nox",
    ".nuxt",
    ".nyc_output",
    ".parcel-cache",
    ".pytest_cache",
    ".ruff_cache",
    ".svelte-kit",
    ".terraform",
    ".tox",
    ".turbo",
    ".venv",
    "__pycache__",
    "_build",
    "bower_components",
    "build",
    "coverage",
    "dist",
    "htmlcov",
    "node_modules",
    "obj",
    "out",
    "target",
    "venv",
];

/// Ends of names that such a file or folder has, or its whole name.
const MADE_AGAIN_ENDS: [&str; 11] = [
    ".DS_Store",
    ".class",
    ".coverage",
    ".egg-info",
    ".o",
    ".obj",
    ".pyc",
    ".pyo",
    ".swp",
    ".tsbuildinfo",
    "Thumbs.db",
];

/// The most files that are looked at in one ignored folder. One with more is
/// named.
const MOST_IN_A_FOLDER: usize = 2000;

/// The largest file, in bytes, that is read to see whether it is a copy of
/// the person's. A larger one is taken for it when it is as long.
const LARGEST_READ: u64 = 16 * 1024 * 1024;

/// The most files that are remembered of those that `.worktreeinclude`
/// brought. The rest is compared with what the person has now.
pub(super) const MOST_KNOWN: usize = 2000;

impl Steps {
    /// What git ignores in the worktree and the person would miss. What a
    /// build makes is not in it, and neither are their own files that
    /// `.worktreeinclude` brought there, as long as they are as they were.
    pub(super) async fn ignored(&self, about: &About) -> Result<Option<Ignored>, WorktreeError> {
        if !self.has_files(about) {
            return Ok(None);
        }
        let Ok(files) = self.with_files(about) else {
            return Ok(None);
        };
        // A folder that holds nothing but ignored files is not one that git
        // ignores: its files are named then.
        let asked = [
            "status",
            "--porcelain",
            "-z",
            "--ignored=matching",
            "--untracked-files=all",
            "--ignore-submodules=all",
            "--no-renames",
        ];
        let list = files.git(asked).env("GIT_OPTIONAL_LOCKS", "0");
        let list = list.read().await?;
        let ignored = parts(&list).filter_map(|line| line.strip_prefix(MARK));
        let ignored = ignored.map(path_of).filter(|path| !is_made_again(path));
        // Without the slash that git ends a folder with.
        let ignored: Vec<PathBuf> = ignored.map(|path| path.components().collect()).collect();
        if ignored.is_empty() {
            return Ok(None);
        }
        let begin = Begin {
            theirs: self.theirs.top.clone(),
            agents: files.top,
            copied: about.copied.clone(),
        };
        let looking = tokio::task::spawn_blocking(move || {
            let is_new = |path: &PathBuf| !begin.has(path, &mut MOST_IN_A_FOLDER.clone());
            let all = ignored.into_iter().filter(is_new).collect();
            Ignored::of(all, begin.agents)
        });
        Ok(looking.await.map_err(std::io::Error::other)?)
    }
}

/// Whether a build, a package manager or a test run made it, by its name.
pub(super) fn is_made_again(path: &Path) -> bool {
    path.iter().any(|part| {
        let part = part.to_string_lossy();
        MADE_AGAIN.contains(&&*part) || MADE_AGAIN_ENDS.iter().any(|end| part.ends_with(end))
    })
}

/// What a worktree began with of the files that git ignores.
struct Begin {
    /// The top of the person's checkout.
    theirs: PathBuf,
    /// The top of the worktree.
    agents: PathBuf,
    /// What was in the files that were copied, by their way from the top.
    copied: BTreeMap<PathBuf, String>,
}

impl Begin {
    /// Whether nothing at `path` is lost with the worktree: it is as it was
    /// brought there, or the person has the same. `left` is how many files
    /// may still be looked at.
    fn has(&self, path: &Path, left: &mut usize) -> bool {
        if *left == 0 {
            return false;
        }
        *left -= 1;
        let at = self.agents.join(path);
        // One that can't be looked at is gone by now.
        if !std::fs::symlink_metadata(&at).is_ok_and(|about| about.is_dir()) {
            return self.is_as_it_was(path, &at).unwrap_or(false);
        }
        let Ok(mut entries) = std::fs::read_dir(&at) else {
            return false;
        };
        entries.all(|entry| {
            entry.is_ok_and(|entry| {
                let name = entry.file_name();
                is_made_again(Path::new(&name)) || self.has(&path.join(&name), left)
            })
        })
    }

    fn is_as_it_was(&self, path: &Path, at: &Path) -> std::io::Result<bool> {
        let Some(now) = in_short(at)? else {
            return Ok(true);
        };
        let is_it = |other: Option<&String>| other == Some(&now);
        Ok(is_it(self.copied.get(path))
            || is_it(in_short(&self.theirs.join(path)).ok().flatten().as_ref()))
    }
}

/// What is in a file, or where a link leads, in a few characters. `None`
/// where there is nothing, and for a pipe or the like, which holds nothing.
pub(super) fn in_short(path: &Path) -> std::io::Result<Option<String>> {
    let about = match std::fs::symlink_metadata(path) {
        Ok(about) => about,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    if about.is_symlink() {
        let to = std::fs::read_link(path)?;
        let to = blake3::hash(to.as_os_str().as_encoded_bytes()).to_hex();
        return Ok(Some(format!("link {to}")));
    }
    if !about.is_file() {
        return Ok(None);
    }
    let length = about.len();
    if length > LARGEST_READ {
        return Ok(Some(format!("{length} bytes")));
    }
    let mut open = std::fs::File::options();
    open.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        // The agent can put a pipe there meanwhile, which would wait for a
        // writer.
        open.custom_flags(nix::libc::O_NONBLOCK | nix::libc::O_NOCTTY | nix::libc::O_NOFOLLOW);
    }
    let mut bytes = Vec::new();
    open.open(path)?
        .take(LARGEST_READ)
        .read_to_end(&mut bytes)?;
    Ok(Some(format!("{length} {}", blake3::hash(&bytes).to_hex())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_a_build_makes_is_told_by_its_name() {
        for made in [
            "target",
            "web/node_modules",
            "src/__pycache__/shop.pyc",
            "shop.egg-info",
            "lib/a.o",
            ".coverage",
        ] {
            assert!(is_made_again(Path::new(made)), "{made}");
        }
        for written in [
            ".env",
            "notes",
            "data/prices.csv",
            "builder.toml",
            "run.log",
        ] {
            assert!(!is_made_again(Path::new(written)), "{written}");
        }
    }
}
