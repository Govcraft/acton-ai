//! What is kept of each worktree beside its files, so that a program that
//! was killed finds its way again.

use std::collections::BTreeMap;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};

use mti::prelude::*;
use serde::{Deserialize, Serialize};

use super::aside::Aside;
use super::change::Brought;
use super::fitted::{Clash, Move, Version};
use crate::owner_only;
use crate::types::WorktreeId;

/// The file with what is known of a worktree.
const ABOUT: &str = "about.json";

/// Whose change it began with. It has a file of its own, because a program
/// that knows nothing of this writes the other one anew.
const BEGAN: &str = "began.json";

/// Its files, as the agent sees them.
const FILES: &str = "files";

/// What a merge that is under way has written down.
const MERGE: &str = "merge";

/// What the name of a folder for one step begins with.
const SCRATCH: &str = "step-";

/// The folder with the worktrees made from one checkout.
#[derive(Clone, Debug)]
pub(super) struct Place {
    root: PathBuf,
}

/// What is known of one worktree.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct About {
    pub(super) id: WorktreeId,
    /// Whose it is, in the words of whoever asked for it.
    pub(super) made_for: String,
    /// The top of the person's checkout.
    pub(super) top: PathBuf,
    /// The way from there to the folder the agent works in.
    pub(super) inside: PathBuf,
    /// The branch the person was on. `None` when they were on none.
    pub(super) branch: Option<String>,
    /// The commit they were on.
    pub(super) head: String,
    /// When it was made, in seconds since 1970.
    pub(super) made_at: u64,
    /// The commit with the person's files as they were. `None` while the
    /// worktree is being made.
    pub(super) start: Option<String>,
    /// The commit with what the last look found.
    pub(super) change: Option<String>,
    /// Where git keeps what belongs to it.
    pub(super) own: Option<PathBuf>,
    /// Folders that are repositories of their own, and empty here.
    pub(super) empty: Vec<PathBuf>,
    /// New files of the person's that were too large to copy.
    pub(super) too_large: Vec<PathBuf>,
    /// Files of the person's that would have been copied, had nothing else
    /// been in their place.
    #[serde(default)]
    pub(super) not_copied: Vec<PathBuf>,
    /// What was in the files of the person's that git ignores and that were
    /// copied, in short. They can change theirs while the agent works.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub(super) copied: BTreeMap<PathBuf, String>,
    /// Whether its files are on their way in or out, so that what is there
    /// says nothing.
    #[serde(default)]
    pub(super) is_partial: bool,
    /// Since when nobody works in it.
    pub(super) rests_since: Option<u64>,
    /// Whether this took its files away, so that git has them.
    #[serde(default)]
    pub(super) is_folded: bool,
    /// Whether somebody else took its files away.
    #[serde(default)]
    pub(super) lost_files: bool,
    /// Whether it is on its way out.
    #[serde(default)]
    pub(super) goes: bool,
    /// That its change is out of it for the moment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) aside: Option<Aside>,
    /// Where its change clashed with the branch that it was fitted to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) clash: Option<Clash>,
    /// What was in it before that, or after, where the person went back.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) other: Option<Version>,
    /// That its files are on their way from one of these to the other.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) moves: Option<Move>,
}

impl About {
    /// Whether what is in its folder is what the agent made.
    pub(super) const fn is_in_one_piece(&self) -> bool {
        self.aside.is_none() && self.moves.is_none()
    }
}

/// What is known of a worktree while its change is out of it or on its way,
/// in a form that a program from before this can't read. It leaves such a
/// worktree alone. Otherwise it would take the files there for what the agent
/// made.
#[derive(Serialize, Deserialize)]
struct ChangeIsOut<A> {
    change_is_out: A,
}

/// What a worktree has of others, because it began with a change that was not
/// merged yet.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Began {
    /// The worktree it began from, until the person decided about that.
    pub(super) after: Option<After>,
    /// Whether nobody writes in it. Then there is nothing to merge, whatever
    /// becomes of the other.
    pub(super) only_reads: bool,
    /// The files that differed in the other then.
    pub(super) with: Vec<PathBuf>,
    /// What the other had changed then. It stays when that one is gone.
    #[serde(default)]
    pub(super) had: Option<Had>,
    /// Whose work comes with its change.
    #[serde(default)]
    pub(super) brings: Vec<Brought>,
    /// Files that the change it began with brought as edits. No commit has
    /// them before the person makes one.
    #[serde(default)]
    pub(super) edits: Vec<PathBuf>,
}

/// A change, by the commits before and after it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Had {
    pub(super) start: String,
    pub(super) change: String,
}

/// The worktree that another one began from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct After {
    pub(super) id: WorktreeId,
    pub(super) made_for: String,
    /// What that one began with, as a commit.
    pub(super) start: String,
    /// What was in it then, as a commit.
    pub(super) had: String,
}

impl Place {
    /// The folder in `all` for the checkout whose git folder is `own`. A
    /// repository can have several, and a merge goes to the one that the
    /// worktree was made from.
    pub(super) fn of(all: &Path, own: &Path) -> io::Result<Self> {
        let code =
            "repository".create_type_id_v5(NamespaceId::URL, own.as_os_str().as_encoded_bytes());
        let root = all.join(code.to_string());
        owner_only::create_dir_all(&root)?;
        // A worktree's path is compared with what git says of it.
        Ok(Self {
            root: dunce::canonicalize(root)?,
        })
    }

    /// The file whose lock a program holds while it does a git step.
    pub(super) fn lock(&self) -> PathBuf {
        self.root.join("lock")
    }

    fn of_one(&self, id: &WorktreeId) -> PathBuf {
        self.root.join(id.to_string())
    }

    pub(super) fn files(&self, id: &WorktreeId) -> PathBuf {
        self.of_one(id).join(FILES)
    }

    pub(super) fn merge(&self, id: &WorktreeId) -> PathBuf {
        self.of_one(id).join(MERGE)
    }

    /// The folder of the entry that holds the other version.
    pub(super) fn holder(&self, id: &WorktreeId) -> PathBuf {
        self.of_one(id).join("other")
    }

    /// The file whose lock whoever took the change out holds.
    pub(super) fn aside_lock(&self, id: &WorktreeId) -> PathBuf {
        self.of_one(id).join("aside.lock")
    }

    /// Where what git has no place for lies while the change is out.
    pub(super) fn aside(&self, id: &WorktreeId) -> PathBuf {
        self.of_one(id).join("aside")
    }

    /// The same with nothing in it.
    pub(super) fn fresh_aside(&self, id: &WorktreeId) -> io::Result<PathBuf> {
        let folder = self.aside(id);
        remove_all(&folder)?;
        owner_only::create_dir_all(&folder)?;
        Ok(folder)
    }

    /// A folder for what one step needs only while it runs.
    pub(super) fn scratch(&self) -> io::Result<tempfile::TempDir> {
        tempfile::Builder::new()
            .prefix(SCRATCH)
            .tempdir_in(&self.root)
    }

    /// Takes away what steps left that never came to their end. Only for
    /// whoever holds the [`lock`](Self::lock).
    pub(super) fn drop_scratch(&self) {
        let Ok(entries) = std::fs::read_dir(&self.root) else {
            return;
        };
        for entry in entries.flatten() {
            if entry.file_name().to_string_lossy().starts_with(SCRATCH) {
                let _ = remove_all(&entry.path());
            }
        }
    }

    pub(super) fn save(&self, about: &About) -> io::Result<()> {
        let folder = self.of_one(&about.id);
        owner_only::create_dir_all(&folder)?;
        let text = match about.is_in_one_piece() {
            false => serde_json::to_vec_pretty(&ChangeIsOut {
                change_is_out: about,
            })?,
            true => serde_json::to_vec_pretty(about)?,
        };
        write_whole(&folder.join(ABOUT), &text)
    }

    pub(super) fn read(&self, id: &WorktreeId) -> io::Result<About> {
        let text = std::fs::read(self.of_one(id).join(ABOUT))?;
        match serde_json::from_slice(&text) {
            Ok(ChangeIsOut { change_is_out }) => Ok(change_is_out),
            Err(_) => Ok(serde_json::from_slice(&text)?),
        }
    }

    pub(super) fn save_began(&self, id: &WorktreeId, began: &Began) -> io::Result<()> {
        write_whole(
            &self.of_one(id).join(BEGAN),
            &serde_json::to_vec_pretty(began)?,
        )
    }

    /// What `id` has of others, which for most is nothing.
    pub(super) fn began(&self, id: &WorktreeId) -> io::Result<Began> {
        match std::fs::read(self.of_one(id).join(BEGAN)) {
            Ok(text) => Ok(serde_json::from_slice(&text)?),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Began::default()),
            Err(error) => Err(error),
        }
    }

    /// Every worktree there is, the oldest first. Also the ids of those that
    /// were never made or are almost gone, with no word about them.
    pub(super) fn all(&self) -> io::Result<(Vec<About>, Vec<WorktreeId>)> {
        let (mut known, mut unknown) = (Vec::new(), Vec::new());
        for entry in std::fs::read_dir(&self.root)? {
            let name = entry?.file_name();
            let Ok(id) = WorktreeId::parse(&name.to_string_lossy()) else {
                continue;
            };
            match self.read(&id) {
                Ok(about) => known.push(about),
                Err(error) if error.kind() == io::ErrorKind::NotFound => unknown.push(id),
                // A newer program can have written it, so it stays.
                Err(error) => {
                    tracing::warn!(%id, %error, "nothing can be read about a worktree");
                }
            }
        }
        known.sort_by_key(|about| (about.made_at, about.id.to_string()));
        Ok((known, unknown))
    }

    /// Takes away the files of `id`, and leaves what is known of it.
    pub(super) fn drop_files(&self, id: &WorktreeId) -> io::Result<()> {
        remove_all(&self.files(id))
    }

    /// Takes away everything about `id`.
    pub(super) fn forget(&self, id: &WorktreeId) -> io::Result<()> {
        remove_all(&self.of_one(id))
    }
}

/// Writes all of a file or nothing of it.
pub(crate) fn write_whole(path: &Path, text: &[u8]) -> io::Result<()> {
    let folder = path.parent().unwrap_or(Path::new("."));
    let mut draft = tempfile::NamedTempFile::new_in(folder)?;
    draft.write_all(text)?;
    draft.as_file().sync_all()?;
    draft.persist(path).map_err(|error| error.error)?;
    Ok(())
}

/// Removes a folder with everything in it, also what was made read-only, as
/// some tools make what they download. A link in it is removed, and what it
/// leads to stays.
fn remove_all(folder: &Path) -> io::Result<()> {
    let first = match std::fs::remove_dir_all(folder) {
        Ok(()) => return Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => error,
    };
    if first.kind() != io::ErrorKind::PermissionDenied {
        return Err(first);
    }
    open_up(folder);
    std::fs::remove_dir_all(folder)
}

/// Lets the owner change every folder in `folder`.
fn open_up(folder: &Path) {
    let Ok(about) = std::fs::symlink_metadata(folder) else {
        return;
    };
    if !about.is_dir() {
        return;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = about.permissions().mode() | 0o700;
        let _ = std::fs::set_permissions(folder, std::fs::Permissions::from_mode(mode));
    }
    let Ok(entries) = std::fs::read_dir(folder) else {
        return;
    };
    for entry in entries.flatten() {
        open_up(&entry.path());
    }
}

/// The bytes of all files in `folder`, whether git knows them or not.
/// What can't be read counts nothing.
pub(super) fn bytes_in(folder: &Path) -> u64 {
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
