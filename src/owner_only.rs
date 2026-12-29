//! Files and folders that only their owner can read.
//!
//! A session database holds whole chats and the facts saved from them, a
//! turn record holds everything a run saw, and a log can quote either. A
//! new file usually takes the mode the umask leaves, which on most machines
//! lets every other account read it. Beside a config in `/tmp`, or in a
//! home folder others can list, that is the person's chats shown to
//! whoever else uses the machine.
//!
//! On Unix, what is made here is made `0600` (files) or `0700` (folders).
//! A folder that was already there is never changed: it is the person's,
//! and they may share it on purpose. A file of ours that was already there
//! loses what it gave to the group and to others, because an earlier
//! version made it with the umask and nobody chose that.
//!
//! On other systems these do the plain thing: a new file there takes its
//! access from the folder it is in.

use std::fs::OpenOptions;
use std::io;
use std::path::Path;

/// The bits that let the group or anyone else in.
#[cfg(unix)]
const FOR_OTHERS: u32 = 0o077;

/// Makes a folder and any missing folder above it, for the owner only.
///
/// Folders that already exist keep the mode they have.
///
/// # Errors
///
/// As [`std::fs::create_dir_all`].
pub(crate) fn create_dir_all(path: &Path) -> io::Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        builder.mode(0o700);
    }
    builder.create(path)
}

/// Options that give a file to its owner only if opening it creates it.
///
/// The caller says how to open it (`create`, `append`, and so on).
#[must_use]
pub(crate) fn options() -> OpenOptions {
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut options = OpenOptions::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    options
}

/// Takes a file of ours away from the group and from others.
///
/// Does nothing when the file is not there, is not a plain file, belongs to
/// another account, or is already private. The owner's own bits stay as
/// they are, so a file they made read-only stays read-only.
///
/// # Errors
///
/// Returns an error if the file's mode could not be read or changed.
pub(crate) fn keep(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};

        let metadata = match std::fs::metadata(path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(error),
        };
        let ours = metadata.uid() == nix::unistd::geteuid().as_raw();
        let mode = metadata.permissions().mode();
        if metadata.is_file() && ours && mode & FOR_OTHERS != 0 {
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode & !FOR_OTHERS))?;
        }
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

/// Makes sure a file is there and private: created for the owner only when
/// it is missing, and taken from others as [`keep`] does when it is not.
///
/// Never opens a file that exists. On Unix, closing any descriptor of a
/// file drops every lock this process holds on it through `fcntl`,
/// whichever descriptor took them. SQLite locks its database that way, so
/// opening and closing a database that another connection in this process
/// has open would quietly give its locks away, and a second process could
/// then write under it or delete its `-wal`. A file that is there is only
/// looked at and has its mode changed, which touches no lock.
///
/// # Errors
///
/// Returns an error if the file could not be created or its mode changed.
pub(crate) fn file(path: &Path) -> io::Result<()> {
    match options().create_new(true).write(true).open(path) {
        Ok(_) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => keep(path),
        Err(error) => Err(error),
    }
}

/// Writes a new file that only its owner can read, and gives it back.
///
/// What an earlier attempt left under that name is removed first, and the
/// file is always a new one: a link of that name, which a repository or a
/// tool can have put there, is never followed.
///
/// # Errors
///
/// Returns an error if the file could not be made or written.
pub(crate) fn write_new(path: &Path, body: &[u8]) -> io::Result<std::fs::File> {
    use std::io::Write as _;

    match std::fs::remove_file(path) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
        _ => {}
    }
    let mut file = options().write(true).create_new(true).open(path)?;
    file.write_all(body)?;
    Ok(file)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt as _;

    fn mode(path: &Path) -> u32 {
        std::fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    fn with_mode(path: &Path, mode: u32) {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    }

    #[test]
    fn folders_it_makes_are_the_owners_and_one_already_there_is_left_alone() {
        let dir = tempfile::tempdir().unwrap();
        let shared = dir.path().join("shared");
        std::fs::create_dir(&shared).unwrap();
        with_mode(&shared, 0o755);

        let inner = shared.join("a").join("b");
        create_dir_all(&inner).unwrap();
        create_dir_all(&inner).unwrap();

        assert_eq!(mode(&shared), 0o755);
        assert_eq!(mode(&shared.join("a")), 0o700);
        assert_eq!(mode(&inner), 0o700);
    }

    #[test]
    fn a_file_it_creates_is_the_owners() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("new");
        file(&path).unwrap();
        assert_eq!(mode(&path), 0o600);

        let appended = dir.path().join("log");
        options().create(true).append(true).open(&appended).unwrap();
        assert_eq!(mode(&appended), 0o600);
    }

    #[test]
    fn a_file_already_there_loses_only_what_others_had() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("old");
        std::fs::write(&path, "kept").unwrap();
        with_mode(&path, 0o644);
        file(&path).unwrap();
        assert_eq!(mode(&path), 0o600);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "kept");

        // The owner made it read-only; that is theirs to decide.
        with_mode(&path, 0o444);
        keep(&path).unwrap();
        assert_eq!(mode(&path), 0o400);
    }

    #[test]
    fn a_missing_file_and_a_folder_are_left_alone() {
        let dir = tempfile::tempdir().unwrap();
        keep(&dir.path().join("absent")).unwrap();
        assert!(!dir.path().join("absent").exists());

        let folder = dir.path().join("folder");
        std::fs::create_dir(&folder).unwrap();
        with_mode(&folder, 0o755);
        keep(&folder).unwrap();
        assert_eq!(mode(&folder), 0o755);
    }
}
