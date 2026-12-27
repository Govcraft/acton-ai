//! Keeps the kept files of all conversations within a size: the oldest
//! turns lose theirs first.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use super::folder::{needs, turns_of, Folder};
use super::Digest;
use crate::record::shelf::{self, OpenMark};
use crate::types::TurnId;

/// How long ago something must have been kept last in a conversation without
/// a session before it goes. A session is saved after its first turn, and
/// until then only this tells a new conversation from one that was deleted.
const LEFT_OVER_AFTER: Duration = Duration::from_secs(24 * 60 * 60);

/// Turns that have to go, by their conversation's folder.
pub(super) type Going = HashMap<PathBuf, HashSet<TurnId>>;

/// One file on the disk. Two chats can share a content.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum OnDisk {
    #[cfg(unix)]
    Inode(u64, u64),
    #[cfg_attr(unix, allow(dead_code))]
    Path(PathBuf),
}

#[cfg(unix)]
fn on_disk(_path: PathBuf, about: &std::fs::Metadata) -> OnDisk {
    use std::os::unix::fs::MetadataExt as _;
    OnDisk::Inode(about.dev(), about.ino())
}

#[cfg(not(unix))]
fn on_disk(path: PathBuf, _about: &std::fs::Metadata) -> OnDisk {
    OnDisk::Path(path)
}

/// The turns to forget so that what is left fits in `limit` bytes. Never the
/// last turn of a conversation in `open`, which may still be running, and
/// none of one that another program has open.
pub(super) fn too_much(root: &Path, open: &[PathBuf], limit: u64) -> Going {
    let mut turns: Vec<(TurnId, PathBuf, BTreeSet<Digest>)> = Vec::new();
    // Who needs a content of a folder, and which file on the disk it is.
    let mut needed: HashMap<(PathBuf, Digest), usize> = HashMap::new();
    let mut files: HashMap<(PathBuf, Digest), OnDisk> = HashMap::new();
    let mut links: HashMap<OnDisk, (u64, usize)> = HashMap::new();
    for path in folders(root) {
        let folder = Folder::new(path.clone(), 0);
        for (digest, about) in folder.contents() {
            let file = on_disk(folder.content_file(&digest), &about);
            links.entry(file.clone()).or_insert((about.len(), 0)).1 += 1;
            files.insert((path.clone(), digest), file);
        }
        let ours = open.contains(&path);
        let lines = folder.lines().unwrap_or_default();
        let last = turns_of(&lines).pop();
        let spared = !ours && shelf::open_elsewhere(&path);
        for (turn, contents) in needs(&lines) {
            for digest in &contents {
                *needed.entry((path.clone(), digest.clone())).or_default() += 1;
            }
            // Counted all the same, as is a turn that has nothing to give.
            if !(spared || contents.is_empty() || ours && last.as_ref() == Some(&turn)) {
                turns.push((turn, path.clone(), contents));
            }
        }
    }

    // A turn's ID sorts by when it began.
    turns.sort_by_cached_key(|(turn, ..)| turn.to_string());
    let mut total: u64 = links.values().map(|(bytes, _)| bytes).sum();
    let mut going = Going::new();
    for (turn, path, contents) in turns {
        if total <= limit {
            break;
        }
        for digest in contents {
            let at = (path.clone(), digest);
            let Some(left) = needed.get_mut(&at) else {
                continue;
            };
            *left -= 1;
            if *left > 0 {
                continue;
            }
            let link = files.get(&at).and_then(|file| links.get_mut(file));
            if let Some((bytes, left)) = link {
                *left -= 1;
                if *left == 0 {
                    total = total.saturating_sub(*bytes);
                }
            }
        }
        going.entry(path).or_default().insert(turn);
    }
    going
}

/// Forgets turns of a conversation that nobody has open. Nothing happens
/// when somebody opened it meanwhile.
pub(super) fn drop_closed(path: &Path, turns: &HashSet<TurnId>) -> std::io::Result<()> {
    let Some(mark) = OpenMark::take(path) else {
        return Ok(());
    };
    let folder = Folder::new(path.to_path_buf(), 0);
    folder.drop_turns(turns)?;
    leave(path, Some(&mark));
    Ok(())
}

/// Closes a conversation's folder. Nothing is left of one in which nothing
/// was kept.
pub(super) fn leave(path: &Path, mark: Option<&OpenMark>) {
    let folder = Folder::new(path.to_path_buf(), 0);
    if folder.is_empty() {
        let _ = folder.clear();
    }
    match mark {
        Some(mark) => shelf::leave(path, mark),
        None => shelf::forget(path),
    }
}

/// Removes everything kept in `path`. Returns how many turns had changes
/// there.
///
/// `held` is this program's own mark on it, when it has one. Without one
/// nothing goes while another program has the conversation open.
pub(crate) fn remove(path: &Path, held: Option<&OpenMark>) -> std::io::Result<usize> {
    match std::fs::symlink_metadata(path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error),
        // What a link leads to is not this program's to remove.
        Ok(about) if !about.is_dir() => return Err(std::io::Error::other("it is not a folder")),
        Ok(_) => {}
    }
    let taken = if held.is_none() {
        OpenMark::take(path)
    } else {
        None
    };
    if held.is_none() && taken.is_none() && shelf::open_elsewhere(path) {
        return Err(std::io::Error::other(
            "the conversation is open in another program",
        ));
    }
    let removed = Folder::new(path.to_path_buf(), 0).clear()?;
    leave(path, held.or(taken.as_ref()));
    Ok(removed)
}

/// Removes what was kept of conversations whose session is gone from
/// `database`. `sessions` are the ones it has, by the names of their
/// folders, and `before` the folders that were there when it was asked.
///
/// A folder that names another database, or none, stays, and so does one
/// that can't be marked: somebody may have it open. One in which something
/// was kept in the last [day](LEFT_OVER_AFTER) stays for a later start: its
/// session may not be saved yet.
pub(super) fn remove_orphans(before: &[PathBuf], database: &Path, sessions: &HashSet<String>) {
    let now = SystemTime::now();
    for path in before {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let folder = Folder::new(path.clone(), 0);
        let ours = || folder.of().and_then(|of| of.database).as_deref() == Some(database);
        // A time ahead of the clock says nothing about how old it is.
        let left_over = || {
            let ago = folder.last_kept().map(|last| now.duration_since(last));
            matches!(ago, Some(Ok(ago)) if ago >= LEFT_OVER_AFTER)
        };
        // Looked at before it is marked, so that who opens a new
        // conversation meanwhile doesn't find it taken.
        if sessions.contains(name.as_ref()) || !ours() || !left_over() {
            continue;
        }
        let Some(mark) = OpenMark::take(path) else {
            continue;
        };
        if let Err(error) = remove(path, Some(&mark)) {
            tracing::warn!(%error, path = %path.display(), "kept files could not be removed");
        }
    }
}

/// The folders of conversations under `root`. A link is not followed.
pub(super) fn folders(root: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        .filter(|entry| entry.file_name().to_string_lossy().starts_with("conv_"))
        .map(|entry| entry.path())
        .collect()
}
