//! Hold a filesystem lock for the lifetime of a writer.

use std::fmt;
use std::fs::{File, TryLockError};
use std::path::{Path, PathBuf};

/// Why the audit trail could not be claimed for exclusive writing.
#[derive(Debug)]
#[non_exhaustive]
pub enum TrailClaimError {
    /// Another process holds the trail's exclusive lock.
    Busy {
        /// The trail that is already owned.
        path: PathBuf,
        /// The holder's process id, when the platform exposes it
        /// (`/proc/locks` on Linux); `None` means "another process, unknown
        /// which".
        holder_pid: Option<u32>,
    },
    /// The trail could not be opened or locked at all.
    Io {
        /// The trail that could not be claimed.
        path: PathBuf,
        /// What the operating system said.
        source: std::io::Error,
    },
}

impl TrailClaimError {
    /// The trail this error is about.
    #[must_use]
    pub fn path(&self) -> &Path {
        match self {
            Self::Busy { path, .. } | Self::Io { path, .. } => path,
        }
    }
}

impl fmt::Display for TrailClaimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Busy { path, holder_pid } => {
                write!(
                    f,
                    "the audit trail at {} is already owned by another process ",
                    path.display()
                )?;
                match holder_pid {
                    Some(pid) => write!(f, "(pid {pid} holds its exclusive lock)")?,
                    None => write!(f, "(its exclusive lock is held)")?,
                }
                write!(
                    f,
                    ". A hash chain has exactly one writer. Stop the other process, or point \
                     this one at a different trail"
                )
            }
            Self::Io { path, source } => {
                write!(
                    f,
                    "could not claim the audit trail at {}: {source}",
                    path.display()
                )
            }
        }
    }
}

impl std::error::Error for TrailClaimError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Busy { .. } => None,
            Self::Io { source, .. } => Some(source),
        }
    }
}

/// Takes the exclusive advisory lock on the trail.
///
/// The returned handle *is* the lock: dropping it, or the process dying,
/// releases it. Unix locks the trail itself. Windows locks a sibling
/// `<trail>.lock` file because an exclusive lock on the trail prevents the
/// writer from opening its own second append handle there. Both are opened in
/// read/write mode without truncation. On Windows, `LockFileEx` rejects an
/// append-only handle, while read/write still leaves existing data untouched.
///
/// # Errors
///
/// Returns [`TrailClaimError::Busy`] for contention and [`TrailClaimError::Io`]
/// if the file cannot be opened or locked.
pub fn claim_trail(path: &Path) -> Result<File, TrailClaimError> {
    ensure_trail_exists_for_claim(path)?;
    let target = claim_target(path);
    let file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(target)
        .map_err(|source| TrailClaimError::Io {
            path: path.to_path_buf(),
            source,
        })?;

    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(TryLockError::WouldBlock) => Err(TrailClaimError::Busy {
            path: path.to_path_buf(),
            holder_pid: lock_holder_pid(&file),
        }),
        Err(TryLockError::Error(source)) => Err(TrailClaimError::Io {
            path: path.to_path_buf(),
            source,
        }),
    }
}

#[cfg(windows)]
fn ensure_trail_exists_for_claim(path: &Path) -> Result<(), TrailClaimError> {
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map(drop)
        .map_err(|source| TrailClaimError::Io {
            path: path.to_path_buf(),
            source,
        })
}

#[cfg(not(windows))]
fn ensure_trail_exists_for_claim(_path: &Path) -> Result<(), TrailClaimError> {
    Ok(())
}

#[cfg(windows)]
fn claim_target(path: &Path) -> PathBuf {
    let mut target = path.as_os_str().to_os_string();
    target.push(".lock");
    PathBuf::from(target)
}

#[cfg(not(windows))]
fn claim_target(path: &Path) -> PathBuf {
    path.to_path_buf()
}

/// Best-effort: which process holds the lock on this file.
///
/// Linux publishes every held lock in `/proc/locks`, keyed by device and
/// inode. Anywhere that table does not exist, or the file cannot be stat'ed,
/// the holder remains unknown and the claim still fails.
#[cfg(target_os = "linux")]
fn lock_holder_pid(file: &File) -> Option<u32> {
    use std::os::unix::fs::MetadataExt;

    let meta = file.metadata().ok()?;
    let locks = std::fs::read_to_string("/proc/locks").ok()?;
    find_lock_holder(&locks, meta.dev(), meta.ino())
}

#[cfg(not(target_os = "linux"))]
fn lock_holder_pid(_file: &File) -> Option<u32> {
    None
}

/// Finds the pid holding a lock on `(dev, inode)` in `/proc/locks` text.
///
/// Each line reads `N: FLOCK ADVISORY WRITE pid MAJ:MIN:INODE start end`. The
/// device is encoded as major and minor in hex. Pure, so the parser is tested
/// against a captured table rather than a live kernel.
#[cfg(any(target_os = "linux", test))]
fn find_lock_holder(locks: &str, dev: u64, inode: u64) -> Option<u32> {
    locks.lines().find_map(|line| {
        let mut fields = line.split_whitespace();
        let pid = fields.nth(4)?.parse::<u32>().ok()?;
        let mut location = fields.next()?.split(':');
        let major = u64::from_str_radix(location.next()?, 16).ok()?;
        let minor = u64::from_str_radix(location.next()?, 16).ok()?;
        let ino = location.next()?.parse::<u64>().ok()?;
        (ino == inode && device_matches(dev, major, minor)).then_some(pid)
    })
}

/// Whether a `stat` device number names the same device as `/proc/locks`'
/// `major:minor` pair, using the kernel's `makedev` layout.
#[cfg(any(target_os = "linux", test))]
fn device_matches(dev: u64, major: u64, minor: u64) -> bool {
    let stat_major = ((dev >> 32) & 0xffff_f000) | ((dev >> 8) & 0xfff);
    let stat_minor = ((dev >> 12) & 0xffff_ff00) | (dev & 0xff);
    stat_major == major && stat_minor == minor
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trail_in(dir: &tempfile::TempDir) -> PathBuf {
        dir.path().join("audit.jsonl")
    }

    #[test]
    fn claiming_a_trail_twice_is_refused_as_busy() {
        let dir = tempfile::tempdir().unwrap();
        let path = trail_in(&dir);

        let first = claim_trail(&path).expect("an unclaimed trail can be claimed");

        // Two open file descriptions in one process conflict under flock, so
        // this proves the cross-process case without forking.
        match claim_trail(&path) {
            Err(TrailClaimError::Busy { path: busy, .. }) => assert_eq!(busy, path),
            other => panic!("a second claim must be refused as busy, got {other:?}"),
        }

        drop(first);
        claim_trail(&path).expect("dropping the handle releases the lock");
    }

    #[test]
    fn a_busy_refusal_names_the_holder_on_linux() {
        let dir = tempfile::tempdir().unwrap();
        let path = trail_in(&dir);
        let _held = claim_trail(&path).unwrap();

        let Err(error) = claim_trail(&path) else {
            panic!("the second claim must be refused");
        };
        let message = error.to_string();
        assert!(
            message.contains("already owned by another process"),
            "{message}"
        );
        if cfg!(target_os = "linux") {
            assert!(
                matches!(error, TrailClaimError::Busy { holder_pid: Some(pid), .. } if pid == std::process::id()),
                "the holder is this very process, and /proc/locks says so: {error:?}"
            );
            assert!(
                message.contains(&format!("pid {}", std::process::id())),
                "{message}"
            );
        }
    }

    #[test]
    fn a_missing_directory_is_an_io_refusal() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("no-such-dir").join("audit.jsonl");

        match claim_trail(&path) {
            Err(TrailClaimError::Io { path: failed, .. }) => assert_eq!(failed, path),
            other => panic!("an unopenable trail must be an io refusal, got {other:?}"),
        }
    }

    #[test]
    fn the_proc_locks_parser_matches_on_device_and_inode() {
        // makedev(0x103, 0x2): major 0x103 -> bits 8..20, minor 2 -> bits 0..8.
        let dev = (0x103_u64 << 8) | 0x2;
        let locks = "1: FLOCK  ADVISORY  WRITE 4242 103:02:9876 0 EOF\n\
                     2: POSIX  ADVISORY  WRITE 17 08:01:555 0 EOF\n\
                     3: FLOCK  ADVISORY  WRITE 99 103:02:1 0 EOF\n";

        assert_eq!(find_lock_holder(locks, dev, 9876), Some(4242));
        assert_eq!(find_lock_holder(locks, dev, 1), Some(99));
        assert_eq!(find_lock_holder(locks, dev, 555), None, "wrong device");
        assert_eq!(find_lock_holder(locks, dev, 7), None, "no such inode");
        assert_eq!(find_lock_holder("garbage\n\n", dev, 9876), None);
    }
}
