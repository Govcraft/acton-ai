//! Which window has the words of which new chat.
//!
//! Each id has a lock file beside its words, and whoever has the words holds
//! the lock. The system lets go of it when a program ends, however it ends,
//! so words whose lock is free are nobody's. A lock is taken, and a lock file
//! made or removed, only by whoever holds the one lock of the folder: so no
//! one ever waits for a lock file that another is removing.

use std::fs::{File, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use super::file::{self, Trouble};
use super::{new_chat_file, SavedUnsent, NEW_CHAT, UNSENT};
use crate::input::typed::remove_file;
use crate::owner_only;
use crate::types::NewChatId;

/// What the lock file of one id ends in.
const OPEN: &str = ".open";
/// The lock of the folder. It is never removed.
const FOLDER_LOCK: &str = "new.lock";
/// How long to wait for the folder's lock. It is held for the time it takes
/// to look at a few files.
const PATIENCE: Duration = Duration::from_secs(5);
const LOOK_AGAIN: Duration = Duration::from_millis(5);

/// The lock on one new chat. Let go when the last copy is dropped.
#[derive(Debug, Clone)]
pub(super) struct Claim(#[allow(dead_code)] Arc<Lock>);

#[derive(Debug)]
struct Lock(File);

impl Drop for Lock {
    fn drop(&mut self) {
        // Not left to the closing: a command that starts at this moment has
        // a copy of the open file until it runs, and with it the lock.
        let _ = self.0.unlock();
    }
}

fn open(path: &Path) -> io::Result<File> {
    owner_only::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
}

/// The lock file at `path`, locked, or `None` when somebody has it.
fn locked(path: &Path) -> io::Result<Option<Lock>> {
    let file = open(path)?;
    match file.try_lock() {
        Ok(()) => Ok(Some(Lock(file))),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(error)) => Err(error),
    }
}

/// Waits for the lock of `folder`.
fn folder_lock(folder: &Path) -> io::Result<Lock> {
    let path = folder.join(FOLDER_LOCK);
    let since = Instant::now();
    loop {
        if let Some(lock) = locked(&path)? {
            return Ok(lock);
        }
        if since.elapsed() >= PATIENCE {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!("another program holds '{}'", path.display()),
            ));
        }
        std::thread::sleep(LOOK_AGAIN);
    }
}

fn open_file(folder: &Path, id: &NewChatId) -> PathBuf {
    folder.join(format!("{NEW_CHAT}{id}{OPEN}"))
}

/// The ids whose file ends in `ending`, those written last first.
fn ids(folder: &Path, ending: &str) -> io::Result<Vec<NewChatId>> {
    let mut found: Vec<(SystemTime, NewChatId)> = std::fs::read_dir(folder)?
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let name = entry.file_name().into_string().ok()?;
            let id = name.strip_prefix(NEW_CHAT)?.strip_suffix(ending)?;
            let about = entry.metadata().ok().filter(std::fs::Metadata::is_file)?;
            Some((about.modified().ok()?, NewChatId::parse(id).ok()?))
        })
        .collect();
    found.sort_by_key(|(written, _)| std::cmp::Reverse(*written));
    Ok(found.into_iter().map(|(_, id)| id).collect())
}

/// Takes the newest words that nobody has, or a new id when there are none.
pub(super) fn take(folder: &Path) -> io::Result<(NewChatId, Claim, Option<SavedUnsent>)> {
    owner_only::create_dir_all(folder)?;
    let _held = folder_lock(folder)?;
    // What a window that has ended left, when it left no words.
    for id in ids(folder, OPEN)? {
        let path = open_file(folder, &id);
        if !new_chat_file(folder, &id).exists() && matches!(locked(&path), Ok(Some(_))) {
            let _ = remove_file(&path);
        }
    }
    for id in ids(folder, UNSENT)? {
        let Some(lock) = locked(&open_file(folder, &id))? else {
            continue;
        };
        match file::read(&new_chat_file(folder, &id)) {
            Ok(Some(found)) => return Ok((id, Claim(Arc::new(lock)), Some(found))),
            Ok(None) => {}
            // Left for whoever can read it.
            Err(Trouble::Newer) => {}
            Err(Trouble::Io(error)) => {
                tracing::debug!(%id, %error, "the words of a new chat could not be read");
            }
        }
    }
    let id = NewChatId::new();
    let lock = locked(&open_file(folder, &id))?
        .ok_or_else(|| io::Error::other("a new lock file is already locked"))?;
    Ok((id, Claim(Arc::new(lock)), None))
}
