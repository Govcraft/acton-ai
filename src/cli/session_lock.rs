//! One session is open in one process at a time.
//!
//! Two chats that write into one session mix their turns in one history.
//! A process that means to write to a session first takes a lock on a file
//! named after it, beside the session database, and holds it for as long
//! as it has the session open. The operating system lets the lock go when
//! the process ends, however it ends, so a chat that crashed or was killed
//! leaves nothing to clean up.
//!
//! The lock is a resource of the process, like an open file, and nothing
//! is shared through it: whoever holds the [`SessionLock`] has the session.

use std::fs::{File, TryLockError};
use std::path::{Path, PathBuf};

/// The directory, beside the session database, that holds a lock file for
/// each session that was ever opened.
const DIRECTORY: &str = "session-locks";

/// Where the locks of one session database are taken.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SessionLocks {
    directory: PathBuf,
}

/// A session held open by this process. Dropping it lets the session go.
#[derive(Debug)]
pub(crate) struct SessionLock {
    /// Held for its lock, never read or written.
    _file: File,
}

/// What became of an attempt to take a session.
#[derive(Debug)]
pub(crate) enum Claim {
    /// This process has the session until the lock is dropped.
    Held(SessionLock),
    /// Another process has it open.
    OpenElsewhere,
    /// The lock could not be taken for a reason that has nothing to do
    /// with another process: the directory cannot be written, or the file
    /// system does not lock files. The session is not protected.
    Unprotected(String),
}

impl SessionLocks {
    /// The locks for the sessions in the database at `database`.
    #[must_use]
    pub(crate) fn beside(database: &Path) -> Self {
        let beside = database
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        // The lock belongs to the database, not to the path it was reached
        // by: a link to its directory shares the locks of the directory.
        // One that is not there yet is used as given, and is the same for
        // everyone who names it the same way.
        let beside = beside
            .canonicalize()
            .unwrap_or_else(|_| beside.to_path_buf());
        Self {
            directory: beside.join(DIRECTORY),
        }
    }

    /// Tries to take `session` for this process, without waiting.
    #[must_use]
    pub(crate) fn claim(&self, session: &str) -> Claim {
        if let Err(error) = crate::owner_only::create_dir_all(&self.directory) {
            return Claim::Unprotected(format!(
                "{} could not be created: {error}",
                self.directory.display()
            ));
        }
        let path = self.directory.join(file_name(session));
        let file = match crate::owner_only::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)
        {
            Ok(file) => file,
            Err(error) => {
                return Claim::Unprotected(format!(
                    "{} could not be opened: {error}",
                    path.display()
                ))
            }
        };
        match file.try_lock() {
            Ok(()) => Claim::Held(SessionLock { _file: file }),
            Err(TryLockError::WouldBlock) => Claim::OpenElsewhere,
            Err(TryLockError::Error(error)) => {
                Claim::Unprotected(format!("{} could not be locked: {error}", path.display()))
            }
        }
    }
}

/// The lock file's name for a session. A session can be named anything, so
/// every byte that is not a letter, a digit, `-` or `_` is written as `%`
/// and its two hex digits: two names never share a file, and none leaves
/// the directory.
fn file_name(session: &str) -> String {
    let mut name = String::with_capacity(session.len() + 5);
    for byte in session.bytes() {
        if byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_' {
            name.push(char::from(byte));
        } else {
            name.push_str(&format!("%{byte:02x}"));
        }
    }
    name.push_str(".lock");
    name
}

#[cfg(test)]
mod tests {
    use super::*;

    fn locks() -> (tempfile::TempDir, SessionLocks) {
        let dir = tempfile::tempdir().expect("a temporary directory");
        let locks = SessionLocks::beside(&dir.path().join("acton-ai.db"));
        (dir, locks)
    }

    #[test]
    fn a_session_is_held_once_and_free_again_when_let_go() {
        let (_dir, locks) = locks();

        let held = locks.claim("api");
        assert!(matches!(held, Claim::Held(_)), "{held:?}");
        // A second handle on the file, as another process would have.
        assert!(matches!(locks.claim("api"), Claim::OpenElsewhere));
        // Another session is nobody's yet.
        assert!(matches!(locks.claim("api-2"), Claim::Held(_)));

        drop(held);
        assert!(matches!(locks.claim("api"), Claim::Held(_)));
    }

    #[test]
    fn the_locks_are_kept_beside_the_database() {
        let (dir, locks) = locks();
        let _held = locks.claim("api");
        assert!(dir.path().join("session-locks").join("api.lock").exists());

        let bare = SessionLocks::beside(Path::new("acton-ai.db"));
        assert_eq!(
            bare.directory,
            Path::new(".").canonicalize().unwrap().join("session-locks")
        );
    }

    /// A database reached through a link has the locks of the database.
    #[cfg(unix)]
    #[test]
    fn a_database_reached_through_a_link_shares_its_locks() {
        let dir = tempfile::tempdir().expect("a temporary directory");
        let real = dir.path().join("real");
        std::fs::create_dir(&real).expect("a directory");
        let link = dir.path().join("link");
        std::os::unix::fs::symlink(&real, &link).expect("a link");

        let _held = SessionLocks::beside(&real.join("acton-ai.db")).claim("api");
        assert!(matches!(
            SessionLocks::beside(&link.join("acton-ai.db")).claim("api"),
            Claim::OpenElsewhere
        ));
    }

    #[test]
    fn any_session_name_makes_a_file_name_of_its_own_inside_the_directory() {
        assert_eq!(file_name("api-2_x"), "api-2_x.lock");
        assert_eq!(file_name("../etc"), "%2e%2e%2fetc.lock");
        assert_eq!(file_name("a b"), "a%20b.lock");
        assert_ne!(file_name("a/b"), file_name("a%2fb"));
        assert_eq!(file_name("é"), "%c3%a9.lock");
    }

    #[test]
    fn a_directory_that_cannot_be_made_leaves_the_session_unprotected() {
        let dir = tempfile::tempdir().expect("a temporary directory");
        // A file stands where the directory would go.
        std::fs::write(dir.path().join("session-locks"), b"").expect("a file is written");
        let locks = SessionLocks::beside(&dir.path().join("acton-ai.db"));

        let claim = locks.claim("api");
        assert!(matches!(claim, Claim::Unprotected(_)), "{claim:?}");
    }

    #[cfg(unix)]
    #[test]
    fn a_lock_file_and_its_folder_are_the_owners_alone() {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;

        let dir = tempfile::tempdir().expect("a folder");
        let locks = SessionLocks::beside(&dir.path().join("acton-ai.db"));
        let _held = locks.claim("api");

        assert_eq!(mode(&locks.directory), 0o700);
        let files: Vec<_> = std::fs::read_dir(&locks.directory)
            .expect("the folder")
            .map(|entry| entry.expect("an entry").path())
            .collect();
        assert_eq!(files.len(), 1);
        assert_eq!(mode(&files[0]), 0o600);
    }
}
