//! One session is written by one front end at a time.
//!
//! Two chats that write into one session mix their turns in one history.
//! So whoever means to write to a session first claims it with
//! [`ClaimSession`](super::ClaimSession), and has it until it says
//! [`ReleaseSession`](super::ReleaseSession), deletes the session, or the
//! store stops.
//!
//! What a store has claimed is state of its actor. What keeps a second
//! store out, in this process or another, is a lock on a file named after
//! the session. The operating system lets that lock go when the process
//! ends, however it ends, so a program that crashed or was killed leaves
//! nothing to clean up.

use super::persistence::PersistenceConfig;
use acton_reactive::prelude::runtime::task;
use std::collections::{HashMap, HashSet};
use std::fs::{File, TryLockError};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

/// The folder, beside the database, with a lock file for each session that
/// is or was open.
const FOLDER: &str = "session-locks";

/// The ending of a session's lock file.
const ENDING: &str = ".lock";

/// How often a lock is tried again when its file was removed in between.
const TRIES: usize = 3;

/// How often a lock is tried again because others were only looking whether
/// the session is open, and how long to wait each time. A look takes far
/// less than one wait.
const LOOKED_AT: usize = 500;
const A_LOOK: Duration = Duration::from_millis(1);

/// What became of an attempt to claim a session.
///
/// Marked `#[non_exhaustive]`: match on the outcomes you handle and treat
/// any other as one that does not let you write.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SessionClaim {
    /// This store has the session now, until it is released.
    Held,
    /// This store had the session already, from an earlier claim. A claim
    /// is the store's and outlives the actor that asked for it, so this is
    /// also what an actor started again by its supervisor is told. Claims are not counted: one
    /// release lets the session go.
    HeldHere,
    /// Another store has it, in another process or in this one.
    OpenElsewhere,
    /// The session could not be protected, for a reason that has nothing
    /// to do with who has it open: the lock folder cannot be written, or
    /// the file system does not lock files. It can be written to, and so
    /// can it from elsewhere. This store does not count it as claimed.
    Unprotected {
        /// What stood in the way.
        why: String,
    },
}

/// Who has a session open, as far as this store can see. It is how things
/// stood at one moment: only a [claim](SessionClaim) says who has it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum OpenIn {
    /// Nobody has it.
    Nowhere,
    /// This store has it.
    Here,
    /// Another store has it, in another process or in this one.
    Elsewhere,
    /// It cannot be told, because sessions are not protected here. See
    /// [`SessionClaim::Unprotected`].
    Unknown,
}

/// Where the sessions of one database are locked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum SessionLocks {
    /// The database is in memory, so no other store can reach it.
    NotNeeded,
    /// In the folder the configuration names.
    In(PathBuf),
    /// In the folder that belongs to the database at this path.
    Beside(PathBuf),
    /// The database is given as a `file:` address, which says nothing
    /// certain about a folder.
    Unknown,
}

/// A session this store has. Dropping it lets the session go.
#[derive(Debug)]
pub(super) struct SessionHold {
    /// Held for its lock, never read or written. `None` where there is
    /// nothing to lock.
    file: Option<(File, PathBuf)>,
}

/// What an attempt to lock a session came to.
#[derive(Debug)]
pub(super) enum Locked {
    Held(SessionHold),
    OpenElsewhere,
    Unprotected(String),
}

impl SessionLocks {
    /// The locks for the sessions of the database `config` names.
    pub(super) fn of(config: &PersistenceConfig) -> Self {
        if config.is_in_memory() {
            Self::NotNeeded
        } else if let Some(folder) = &config.session_locks {
            Self::In(folder.clone())
        } else if config.db_path.starts_with("file:") {
            Self::Unknown
        } else {
            Self::Beside(PathBuf::from(&config.db_path))
        }
    }

    /// The folder of the lock files, or why there is none.
    fn folder(&self) -> Result<Option<PathBuf>, String> {
        match self {
            Self::NotNeeded => Ok(None),
            Self::In(folder) => Ok(Some(folder.clone())),
            Self::Beside(database) => Ok(Some(beside(database).join(FOLDER))),
            Self::Unknown => Err(
                "the database is given as a `file:` address, and no folder for the session \
                 locks was named"
                    .to_string(),
            ),
        }
    }

    /// Tries to lock `session`, without waiting for whoever has it.
    ///
    /// The work on the disk is done on the pool for work that blocks.
    pub(super) async fn lock(self, session: String) -> Locked {
        task::spawn_blocking(move || self.lock_now(&session))
            .await
            .unwrap_or_else(|error| {
                Locked::Unprotected(format!("the lock could not be tried: {error:?}"))
            })
    }

    fn lock_now(&self, session: &str) -> Locked {
        let folder = match self.folder() {
            Ok(Some(folder)) => folder,
            Ok(None) => return Locked::Held(SessionHold { file: None }),
            Err(why) => return Locked::Unprotected(why),
        };
        if let Err(error) = crate::owner_only::create_dir_all(&folder) {
            return Locked::Unprotected(format!(
                "{} could not be created: {error}",
                folder.display()
            ));
        }
        let path = folder.join(file_name(session));
        let (mut removed, mut looked_at) = (0, 0);
        while removed < TRIES {
            let file = match crate::owner_only::options()
                .create(true)
                .truncate(false)
                .write(true)
                .open(&path)
            {
                Ok(file) => file,
                Err(error) => {
                    return Locked::Unprotected(format!(
                        "{} could not be opened: {error}",
                        path.display()
                    ))
                }
            };
            match file.try_lock() {
                // Whoever holds a lock file may remove it. One that was
                // removed between opening it and locking it is a file
                // nobody else will ever find, so its lock protects
                // nothing: the one that has the name now is tried.
                Ok(()) if !is_at(&file, &path) => removed += 1,
                Ok(()) => {
                    return Locked::Held(SessionHold {
                        file: Some((file, path)),
                    })
                }
                // Whoever has the session shares its lock with nobody. One
                // that can be shared is held by others who only look.
                Err(TryLockError::WouldBlock)
                    if looked_at < LOOKED_AT && file.try_lock_shared().is_ok() =>
                {
                    let _ = file.unlock();
                    looked_at += 1;
                    std::thread::sleep(A_LOOK);
                }
                Err(TryLockError::WouldBlock) => return Locked::OpenElsewhere,
                Err(TryLockError::Error(error)) => {
                    return Locked::Unprotected(format!(
                        "{} could not be locked: {error}",
                        path.display()
                    ))
                }
            }
        }
        Locked::Unprotected(format!("{} kept being removed", path.display()))
    }

    /// Looks who has each of `sessions` open, without claiming any. `ours`
    /// are those this store has.
    ///
    /// The work on the disk is done on the pool for work that blocks.
    pub(super) async fn look(self, sessions: Vec<String>, ours: HashSet<String>) -> Vec<OpenIn> {
        let unknown = vec![OpenIn::Unknown; sessions.len()];
        let look = move || {
            let look = |session: &String| match ours.contains(session) {
                true => OpenIn::Here,
                false => self.look_now(session),
            };
            sessions.iter().map(look).collect()
        };
        task::spawn_blocking(look).await.unwrap_or(unknown)
    }

    /// The lock is only shared, and only for a moment. So those who look
    /// are not in each other's way, and [`lock_now`](Self::lock_now) can
    /// tell them from somebody who has the session.
    fn look_now(&self, session: &str) -> OpenIn {
        let folder = match self.folder() {
            Ok(Some(folder)) => folder,
            Ok(None) => return OpenIn::Nowhere,
            Err(_) => return OpenIn::Unknown,
        };
        let file = match File::open(folder.join(file_name(session))) {
            Ok(file) => file,
            // Nobody ever claimed it.
            Err(error) if error.kind() == ErrorKind::NotFound => return OpenIn::Nowhere,
            Err(_) => return OpenIn::Unknown,
        };
        match file.try_lock_shared() {
            Ok(()) => {
                let _ = file.unlock();
                OpenIn::Nowhere
            }
            Err(TryLockError::WouldBlock) => OpenIn::Elsewhere,
            Err(TryLockError::Error(_)) => OpenIn::Unknown,
        }
    }

    /// Removes the lock files of sessions that are not among `kept` and
    /// that nobody has open, and says how many.
    ///
    /// A session is claimed before it is created, and one that never was
    /// leaves its file. The work on the disk is done on the pool for work
    /// that blocks.
    pub(super) async fn clear(self, kept: Vec<String>) -> usize {
        task::spawn_blocking(move || self.clear_now(&kept))
            .await
            .unwrap_or_default()
    }

    fn clear_now(&self, kept: &[String]) -> usize {
        // Where a lock file is never removed there is nothing to clear.
        let (true, Ok(Some(folder))) = (cfg!(unix), self.folder()) else {
            return 0;
        };
        // No folder yet means no session was ever claimed.
        let Ok(files) = std::fs::read_dir(folder) else {
            return 0;
        };
        let kept: HashSet<&str> = kept.iter().map(String::as_str).collect();
        files
            .filter_map(Result::ok)
            // What a lock file holds is nothing. Anything else in the
            // folder is somebody's.
            .filter(|file| {
                file.metadata()
                    .is_ok_and(|file| file.is_file() && file.len() == 0)
            })
            .filter_map(|file| session_of(file.file_name().to_str()?))
            .filter(|session| !kept.contains(session.as_str()))
            // Taken before it is removed, so a session that is open and
            // not created yet keeps its file.
            .filter(|session| match self.lock_now(session) {
                Locked::Held(hold) => {
                    hold.retire_now();
                    true
                }
                Locked::OpenElsewhere | Locked::Unprotected(_) => false,
            })
            .count()
    }
}

impl Drop for SessionHold {
    fn drop(&mut self) {
        // Not left to the closing: a command that starts at this moment has
        // a copy of the open file until it runs, and with it the lock.
        if let Some((file, _)) = &self.file {
            let _ = file.unlock();
        }
    }
}

impl SessionHold {
    /// Lets the session go for good, because the session is gone: its lock
    /// file goes with it.
    pub(super) async fn retire(self) {
        // A failure to run it drops the hold, which lets the session go.
        let _ = task::spawn_blocking(move || self.retire_now()).await;
    }

    fn retire_now(self) {
        let Some((_, path)) = &self.file else {
            return;
        };
        // Removed while still held, so nobody takes it in between. Only
        // where `is_at` can tell a removed file from the one that has its
        // name now: anywhere else the empty file stays.
        #[cfg(unix)]
        if let Err(error) = std::fs::remove_file(path) {
            tracing::debug!(%error, path = %path.display(), "a deleted session's lock file stays");
        }
        #[cfg(not(unix))]
        let _ = path;
        drop(self);
    }
}

/// Whether the name still leads to the file that was opened by it. It does
/// not once the file was removed, or removed and made again.
#[cfg(unix)]
fn is_at(opened: &File, path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    match (opened.metadata(), std::fs::metadata(path)) {
        (Ok(opened), Ok(named)) => opened.dev() == named.dev() && opened.ino() == named.ino(),
        _ => false,
    }
}

/// Lock files are never removed here, so the name leads to the same file
/// for good.
#[cfg(not(unix))]
fn is_at(_opened: &File, _path: &Path) -> bool {
    true
}

/// The folder a database is in. The locks belong to the database and not
/// to the path it was reached by: a link to its folder shares the folder's
/// locks. One that is not there yet is used as given.
fn beside(database: &Path) -> PathBuf {
    let folder = database
        .parent()
        .filter(|folder| !folder.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    folder
        .canonicalize()
        .unwrap_or_else(|_| folder.to_path_buf())
}

/// The lock file's name for a session. A session can be named anything, so
/// every byte that is not a letter, a digit, `-` or `_` is written as `%`
/// and its two hex digits: two names never share a file, and none leaves
/// the folder.
fn file_name(session: &str) -> String {
    let mut name = String::with_capacity(session.len() + ENDING.len());
    for byte in session.bytes() {
        if byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_' {
            name.push(char::from(byte));
        } else {
            name.push_str(&format!("%{byte:02x}"));
        }
    }
    name.push_str(ENDING);
    name
}

/// The session a lock file is named after. `None` for a name that
/// [`file_name`] does not make.
fn session_of(name: &str) -> Option<String> {
    let mut rest = name.strip_suffix(ENDING)?.bytes();
    let mut session = Vec::with_capacity(name.len());
    while let Some(byte) = rest.next() {
        if byte == b'%' {
            let digits = [rest.next()?, rest.next()?];
            let digits = std::str::from_utf8(&digits).ok()?;
            session.push(u8::from_str_radix(digits, 16).ok()?);
        } else {
            session.push(byte);
        }
    }
    let session = String::from_utf8(session).ok()?;
    (file_name(&session) == name).then_some(session)
}

/// Where a handler leaves the session it took.
///
/// A handler's work on the disk runs after the handler has let go of the
/// actor's state, so it is given a place to put the outcome. The store
/// takes its next claim, release or deletion only once that work is done,
/// so each finds the place filled, or empty for good.
pub(super) type Slot = Arc<OnceLock<SessionHold>>;

/// Where a handler leaves a session whose name it had to find first.
pub(super) type NamedSlot = Arc<OnceLock<(String, SessionHold)>>;

/// The sessions a store has.
#[derive(Debug, Default)]
pub(super) struct SessionClaims {
    taken: HashMap<String, Slot>,
    /// What the last handler of that kind left, not among `taken` yet.
    named: Option<NamedSlot>,
}

impl SessionClaims {
    /// Whether the store has `session`.
    pub(super) fn has(&mut self, session: &str) -> bool {
        self.settle();
        self.taken
            .get(session)
            .is_some_and(|slot| slot.get().is_some())
    }

    /// A place for `session`, which the store does not have.
    pub(super) fn place_for(&mut self, session: &str) -> Slot {
        self.settle();
        self.taken.retain(|_, slot| slot.get().is_some());
        let slot = Slot::default();
        self.taken.insert(session.to_string(), slot.clone());
        slot
    }

    /// Takes `session` out of what the store has. Dropping the answer lets
    /// the session go.
    pub(super) fn take(&mut self, session: &str) -> Option<SessionHold> {
        self.settle();
        Arc::into_inner(self.taken.remove(session)?)?.into_inner()
    }

    /// A place for a session whose name is not known yet.
    pub(super) fn place_to_be_named(&mut self) -> NamedSlot {
        self.settle();
        let slot = NamedSlot::default();
        self.named = Some(slot.clone());
        slot
    }

    /// The names of the sessions the store has.
    pub(super) fn names(&mut self) -> HashSet<String> {
        self.settle();
        self.taken
            .iter()
            .filter(|(_, slot)| slot.get().is_some())
            .map(|(name, _)| name.clone())
            .collect()
    }

    /// Puts what was left in a place without a name under its name.
    fn settle(&mut self) {
        let left = self.named.take().and_then(Arc::into_inner);
        if let Some((name, hold)) = left.and_then(OnceLock::into_inner) {
            self.taken.insert(name, Arc::new(OnceLock::from(hold)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn locks() -> (tempfile::TempDir, SessionLocks) {
        let folder = tempfile::tempdir().expect("a scratch folder");
        let locks = beside_database(folder.path());
        (folder, locks)
    }

    fn beside_database(folder: &Path) -> SessionLocks {
        let database = folder.join("acton-ai.db");
        SessionLocks::of(&PersistenceConfig::new(database.to_string_lossy()))
    }

    fn held(locked: Locked) -> SessionHold {
        match locked {
            Locked::Held(hold) => hold,
            other => panic!("the session is free, and yet: {other:?}"),
        }
    }

    #[test]
    fn a_session_is_locked_once_and_free_again_when_let_go() {
        let (_folder, locks) = locks();

        let hold = held(locks.lock_now("api"));
        // A second handle on the file, as another process would have.
        assert!(matches!(locks.lock_now("api"), Locked::OpenElsewhere));
        // Another session is nobody's yet.
        drop(held(locks.lock_now("api-2")));

        drop(hold);
        held(locks.lock_now("api"));
    }

    /// A command that is being started has one until it runs.
    #[test]
    fn a_copy_of_the_open_file_keeps_no_session() {
        let (_folder, locks) = locks();
        let hold = held(locks.lock_now("api"));
        let (file, _) = hold.file.as_ref().expect("it is a file");
        let copy = file.try_clone().expect("copied");
        drop(hold);
        assert_eq!(locks.look_now("api"), OpenIn::Nowhere);
        held(locks.lock_now("api"));
        drop(copy);
    }

    #[test]
    fn a_look_says_who_has_a_session_and_makes_no_file() {
        let (folder, locks) = locks();
        assert_eq!(locks.look_now("api"), OpenIn::Nowhere);
        assert!(!folder.path().join(FOLDER).exists());

        let hold = held(locks.lock_now("api"));
        assert_eq!(locks.look_now("api"), OpenIn::Elsewhere);
        assert_eq!(locks.look_now("web"), OpenIn::Nowhere);
        drop(hold);
        assert_eq!(locks.look_now("api"), OpenIn::Nowhere);

        let address = SessionLocks::of(&PersistenceConfig::new("file:/data/acton-ai.db"));
        assert_eq!(address.look_now("api"), OpenIn::Unknown);
    }

    /// Somebody who looks is in nobody's way: neither of another who does,
    /// nor of one who claims the session at the same moment.
    #[test]
    fn a_session_that_is_only_looked_at_can_be_claimed() {
        let (folder, locks) = locks();
        drop(held(locks.lock_now("api")));
        let path = folder.path().join(FOLDER).join("api.lock");
        let looking = File::open(path).expect("the lock file is there");
        looking.try_lock_shared().expect("nobody has it");
        assert_eq!(locks.look_now("api"), OpenIn::Nowhere);

        let claims = locks.clone();
        let claim = std::thread::spawn(move || claims.lock_now("api"));
        std::thread::sleep(A_LOOK * 20);
        assert!(!claim.is_finished(), "it waits for the look to end");
        drop(looking);
        let _hold = held(claim.join().expect("no panic"));
    }

    /// Two terminals with a list that is opened over and over, and a third
    /// that opens the chat.
    #[test]
    fn lists_that_are_opened_all_the_time_keep_nobody_from_a_session() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let (_folder, locks) = locks();
        drop(held(locks.lock_now("api")));
        let over = AtomicBool::new(false);
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    while !over.load(Ordering::Relaxed) {
                        // The claims below come and go meanwhile.
                        assert_ne!(locks.look_now("api"), OpenIn::Unknown);
                    }
                });
            }
            let claimed: Vec<bool> = (0..300)
                .map(|_| matches!(locks.lock_now("api"), Locked::Held(_)))
                .collect();
            over.store(true, Ordering::Relaxed);
            assert!(claimed.iter().all(|held| *held), "a claim was refused");
        });
    }

    #[test]
    fn the_locks_follow_the_database_unless_a_folder_is_named() {
        let (folder, locks) = locks();
        let _hold = held(locks.lock_now("api"));
        assert!(folder.path().join(FOLDER).join("api.lock").exists());

        let bare = SessionLocks::of(&PersistenceConfig::new("acton-ai.db"));
        assert_eq!(
            bare.folder(),
            Ok(Some(Path::new(".").canonicalize().unwrap().join(FOLDER)))
        );

        let named = PersistenceConfig::new("acton-ai.db").with_session_locks("/run/locks");
        assert_eq!(
            SessionLocks::of(&named).folder(),
            Ok(Some(PathBuf::from("/run/locks")))
        );
    }

    #[test]
    fn a_database_in_memory_needs_no_lock_and_makes_no_file() {
        let folder = tempfile::tempdir().expect("a scratch folder");
        let locks =
            SessionLocks::of(&PersistenceConfig::in_memory().with_session_locks(folder.path()));

        let _hold = held(locks.lock_now("api"));
        // No other store can reach it, so there is nothing to keep out.
        held(locks.lock_now("api"));
        assert_eq!(std::fs::read_dir(folder.path()).unwrap().count(), 0);
    }

    #[test]
    fn a_database_given_as_an_address_is_protected_once_a_folder_is_named() {
        let folder = tempfile::tempdir().expect("a scratch folder");
        let config = PersistenceConfig::new("file:/data/acton-ai.db?cache=shared");

        assert!(matches!(
            SessionLocks::of(&config).lock_now("api"),
            Locked::Unprotected(_)
        ));
        let named = config.with_session_locks(folder.path());
        held(SessionLocks::of(&named).lock_now("api"));
    }

    /// A database reached through a link has the locks of the database.
    #[cfg(unix)]
    #[test]
    fn a_database_reached_through_a_link_shares_its_locks() {
        let folder = tempfile::tempdir().expect("a scratch folder");
        let real = folder.path().join("real");
        std::fs::create_dir(&real).expect("a folder");
        let link = folder.path().join("link");
        std::os::unix::fs::symlink(&real, &link).expect("a link");

        let _hold = held(beside_database(&real).lock_now("api"));
        assert!(matches!(
            beside_database(&link).lock_now("api"),
            Locked::OpenElsewhere
        ));
    }

    #[test]
    fn any_session_name_makes_a_file_name_of_its_own_inside_the_folder() {
        assert_eq!(file_name("api-2_x"), "api-2_x.lock");
        assert_eq!(file_name("../etc"), "%2e%2e%2fetc.lock");
        assert_eq!(file_name("a b"), "a%20b.lock");
        assert_ne!(file_name("a/b"), file_name("a%2fb"));
        assert_eq!(file_name("é"), "%c3%a9.lock");
    }

    #[test]
    fn a_lock_file_says_which_session_it_is_for() {
        for session in ["api-2_x", "../etc", "a b", "a%2fb", "é", ""] {
            assert_eq!(session_of(&file_name(session)).as_deref(), Some(session));
        }
        for other in [
            "api",
            "notes.txt",
            "a b.lock",
            "%.lock",
            "%zz.lock",
            "%2F.lock",
            "%ff.lock",
        ] {
            assert_eq!(session_of(other), None, "{other}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn only_the_empty_lock_files_of_sessions_nobody_has_are_cleared() {
        let (folder, locks) = locks();
        // There is no folder before the first claim, and none is made.
        assert_eq!(locks.clear_now(&[]), 0);
        assert!(!folder.path().join(FOLDER).exists());

        for session in ["saved chat", "never saved"] {
            drop(held(locks.lock_now(session)));
        }
        let _open = held(locks.lock_now("open"));
        let folder = folder.path().join(FOLDER);
        std::fs::write(folder.join("notes.txt"), b"").expect("written");
        std::fs::write(folder.join("written.lock"), b"not a lock").expect("written");

        assert_eq!(locks.clear_now(&["saved chat".to_string()]), 1);

        let mut left: Vec<String> = std::fs::read_dir(&folder)
            .expect("the folder stays")
            .map(|file| file.expect("an entry").file_name().into_string().unwrap())
            .collect();
        left.sort();
        assert_eq!(
            left,
            [
                "notes.txt",
                "open.lock",
                "saved%20chat.lock",
                "written.lock"
            ]
        );
    }

    #[test]
    fn a_folder_that_cannot_be_made_leaves_the_session_unprotected() {
        let (folder, locks) = locks();
        // A file stands where the folder would go.
        std::fs::write(folder.path().join(FOLDER), b"").expect("a file is written");

        assert!(matches!(locks.lock_now("api"), Locked::Unprotected(_)));
    }

    #[cfg(unix)]
    #[test]
    fn a_lock_file_and_its_folder_are_the_owners_alone() {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;

        let (folder, locks) = locks();
        let _hold = held(locks.lock_now("api"));

        let folder = folder.path().join(FOLDER);
        assert_eq!(mode(&folder), 0o700);
        assert_eq!(mode(&folder.join("api.lock")), 0o600);
    }

    #[cfg(unix)]
    #[test]
    fn a_lock_file_that_was_removed_meanwhile_is_not_the_lock() {
        let (folder, locks) = locks();
        let path = folder.path().join(FOLDER).join("api.lock");
        let first = held(locks.lock_now("api"));
        // What a slower process would have in hand: the file as it was
        // before the first one removed it.
        let late = File::open(&path).expect("the lock file is there");
        first.retire_now();
        assert!(!path.exists());
        assert!(late.try_lock().is_ok());
        assert!(!is_at(&late, &path));

        // Whoever comes now gets a file under the name, and is alone with
        // it.
        let _now = held(locks.lock_now("api"));
        assert!(matches!(locks.lock_now("api"), Locked::OpenElsewhere));
    }

    #[test]
    fn a_place_nobody_filled_is_not_a_session_the_store_has() {
        let mut claims = SessionClaims::default();
        let slot = claims.place_for("api");
        assert!(!claims.has("api"));
        drop(slot);
        assert!(claims.take("api").is_none());

        let slot = claims.place_for("api");
        slot.set(SessionHold { file: None })
            .expect("the place is empty");
        drop(slot);
        assert!(claims.has("api"));
        // Making a place for another keeps the one that is taken.
        drop(claims.place_for("web"));
        assert!(claims.has("api"));
        assert!(claims.take("api").is_some());
        assert!(!claims.has("api"));
    }
}
