//! Read, write and reconcile trail identities.

use crate::TrailId;
use std::fmt;
use std::path::{Path, PathBuf};

/// What is appended to the trail's file name to name its identity sidecar.
pub const TRAIL_ID_SUFFIX: &str = ".trail";

/// Reads a trail's identity sidecar.
///
/// # Errors
///
/// Returns `Ok(None)` when there is no sidecar and `InvalidData` when the
/// stored ID is invalid. Other I/O failures propagate unchanged.
pub fn read_trail_id(path: &Path) -> Result<Option<TrailId>, std::io::Error> {
    let contents = match std::fs::read_to_string(path) {
        Ok(contents) => contents,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };

    TrailId::parse(contents.trim())
        .map(Some)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error.to_string()))
}

/// Writes a trail's identity sidecar, once.
///
/// The id is written and synced to a temporary file beside the destination,
/// then given its final name in one step, so a reader never sees a partial
/// file. An existing sidecar is never replaced: two identities for one trail
/// is exactly the confusion the sidecar exists to rule out.
///
/// The final name is taken with whichever of these the filesystem supports,
/// tried in order:
///
/// 1. A hard link, which fails if the name exists.
/// 2. An atomic rename that refuses to replace. This is what serves exFAT and
///    FAT32, which have no hard links, on Windows and with the Linux kernel's
///    own drivers.
/// 3. A check that the name is free, then a plain rename. Only filesystems
///    with neither of the above get here, such as FAT32 mounted through an
///    older FUSE driver.
///
/// The third is weaker. The file is still never partial, but another process
/// that writes the sidecar between the check and the rename has its identity
/// replaced. Hold the trail's lock ([`claim_trail`](crate::claim_trail)) from
/// before the sidecar is read until this returns, and no such writer exists.
///
/// # Errors
///
/// Returns `AlreadyExists` if a sidecar is already there, and any other IO
/// failure as is.
pub fn write_trail_id(path: &Path, id: &TrailId) -> Result<(), std::io::Error> {
    use std::io::Write as _;

    let mut staged_name = path.as_os_str().to_os_string();
    staged_name.push(format!(".{}.tmp", TrailId::new()));
    let staged = PathBuf::from(staged_name);

    let mut file = std::fs::File::create_new(&staged)?;
    let written = writeln!(file, "{id}").and_then(|()| file.sync_all());
    drop(file);

    let published =
        written.and_then(|()| publish(&staged, path, &[hard_link, rename_exclusive, rename_free]));
    // Already gone after a rename. After a link, a cleanup failure cannot
    // undo the publication.
    let _ = std::fs::remove_file(&staged);
    published
}

/// One way of giving a staged file its final name without replacing a file
/// that already has it.
type Publish = fn(&Path, &Path) -> Result<(), std::io::Error>;

/// Tries each method until one succeeds or finds the name taken.
///
/// Only a refusal that can mean "this filesystem cannot do that" moves on to
/// the next method. Anything else, a full disk for one, is the answer.
fn publish(staged: &Path, path: &Path, methods: &[Publish]) -> Result<(), std::io::Error> {
    let mut outcome = Err(std::io::ErrorKind::Unsupported.into());
    for method in methods {
        outcome = method(staged, path);
        match &outcome {
            Err(error) if may_be_unsupported(error) => {}
            _ => break,
        }
    }
    outcome
}

/// Whether an error can mean the filesystem lacks the operation.
///
/// There is no one answer to go by. For a missing hard link Linux says
/// `EPERM`, macOS `ENOTSUP` and Windows `ERROR_INVALID_FUNCTION`, which has no
/// [`ErrorKind`](std::io::ErrorKind) of its own. A genuine permission failure
/// also matches, and fails again the same way on the next method.
fn may_be_unsupported(error: &std::io::Error) -> bool {
    use std::io::ErrorKind::{InvalidInput, PermissionDenied, Unsupported};

    const ERROR_INVALID_FUNCTION: i32 = 1;

    matches!(error.kind(), InvalidInput | PermissionDenied | Unsupported)
        || (cfg!(windows) && error.raw_os_error() == Some(ERROR_INVALID_FUNCTION))
}

fn hard_link(staged: &Path, path: &Path) -> Result<(), std::io::Error> {
    std::fs::hard_link(staged, path)
}

/// `renameat2` on Linux, `renamex_np` on macOS, `MoveFileExW` on Windows.
fn rename_exclusive(staged: &Path, path: &Path) -> Result<(), std::io::Error> {
    tempfile::TempPath::try_from_path(staged)?
        .persist_noclobber(path)
        .map_err(|refused| {
            let tempfile::PathPersistError { error, path } = refused;
            // Dropping it would delete the staged file, which the next method
            // still needs. `write_trail_id` does the cleanup.
            let _ = path.keep();
            error
        })
}

/// Not atomic: see the third method on [`write_trail_id`].
fn rename_free(staged: &Path, path: &Path) -> Result<(), std::io::Error> {
    // Not `exists`, which follows a symlink and calls a dangling one free.
    match std::fs::symlink_metadata(path) {
        Ok(_) => Err(std::io::ErrorKind::AlreadyExists.into()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => std::fs::rename(staged, path),
        Err(error) => Err(error),
    }
}

/// A trail whose two homes for its identity disagree.
///
/// The ids are carried rendered: this is a report, and what matters is that
/// the refusal names both.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrailIdConflict {
    /// What the sidecar says.
    pub sidecar: String,
    /// What the chain's entries are sealed under.
    pub chain: String,
}

impl fmt::Display for TrailIdConflict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the chain is sealed under trail {} but the sidecar says {}",
            self.chain, self.sidecar
        )
    }
}

impl std::error::Error for TrailIdConflict {}

/// Settles which identity a trail has, from its sidecar and its chain.
///
/// Matching IDs, or a single available ID, establish the trail identity.
/// If neither source has an ID, a fresh one is created. If they disagree,
/// the writer must refuse to append.
///
/// # Errors
///
/// Returns [`TrailIdConflict`] when the sidecar and the chain name different
/// trails.
pub fn resolve_trail_id(
    sidecar: Option<TrailId>,
    chain: Option<TrailId>,
) -> Result<TrailId, TrailIdConflict> {
    match (sidecar, chain) {
        (Some(sidecar), Some(chain)) if sidecar == chain => Ok(sidecar),
        (Some(sidecar), Some(chain)) => Err(TrailIdConflict {
            sidecar: sidecar.to_string(),
            chain: chain.to_string(),
        }),
        (Some(sidecar), None) => Ok(sidecar),
        (None, Some(chain)) => Ok(chain),
        (None, None) => Ok(TrailId::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_sidecar_reads_as_no_identity() {
        let dir = tempfile::tempdir().unwrap();
        let sidecar = dir.path().join("audit.jsonl.trail");
        assert_eq!(read_trail_id(&sidecar).unwrap(), None);
    }

    #[test]
    fn a_written_sidecar_reads_back_and_is_never_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        let sidecar = dir.path().join("audit.jsonl.trail");
        let id = TrailId::new();

        write_trail_id(&sidecar, &id).expect("the first write succeeds");
        assert_eq!(
            std::fs::read_to_string(&sidecar).unwrap(),
            format!("{id}\n"),
            "one line, newline-terminated, nothing else"
        );
        assert_eq!(read_trail_id(&sidecar).unwrap(), Some(id.clone()));
        assert!(
            std::fs::read_dir(dir.path()).unwrap().count() == 1,
            "no staging file is left behind"
        );

        let error = write_trail_id(&sidecar, &TrailId::new())
            .expect_err("a second identity must not replace the first");
        assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(read_trail_id(&sidecar).unwrap(), Some(id));
    }

    /// Stages `contents` beside a sidecar path, as `write_trail_id` does.
    fn staged_in(dir: &tempfile::TempDir, contents: &str) -> (PathBuf, PathBuf) {
        let staged = dir.path().join("audit.jsonl.trail.tmp");
        std::fs::write(&staged, contents).unwrap();
        (staged, dir.path().join("audit.jsonl.trail"))
    }

    /// What `link(2)` says on exFAT and FAT32.
    fn no_such_operation(_: &Path, _: &Path) -> Result<(), std::io::Error> {
        Err(std::io::ErrorKind::PermissionDenied.into())
    }

    fn disk_full(_: &Path, _: &Path) -> Result<(), std::io::Error> {
        Err(std::io::ErrorKind::StorageFull.into())
    }

    #[test]
    fn every_method_publishes_the_file_and_refuses_to_replace_one() {
        for method in [hard_link as Publish, rename_exclusive, rename_free] {
            let dir = tempfile::tempdir().unwrap();
            let (staged, sidecar) = staged_in(&dir, "first");
            // The volume the tests run on may itself have no hard links.
            match method(&staged, &sidecar) {
                Err(error) if may_be_unsupported(&error) => continue,
                outcome => outcome.expect("a free name can be taken"),
            }
            // A link leaves the staged name on the same file. Writing the
            // next one through it would change the sidecar itself.
            let _ = std::fs::remove_file(&staged);

            let (staged, sidecar) = staged_in(&dir, "second");
            let error = method(&staged, &sidecar).expect_err("a taken name is refused");
            assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
            assert_eq!(std::fs::read_to_string(&sidecar).unwrap(), "first");
            assert!(staged.exists(), "a refusal leaves the staged file alone");
        }
    }

    #[test]
    fn a_filesystem_without_hard_links_falls_through_to_a_rename() {
        for last in [rename_exclusive as Publish, rename_free] {
            let dir = tempfile::tempdir().unwrap();
            let (staged, sidecar) = staged_in(&dir, "id");

            match publish(&staged, &sidecar, &[no_such_operation, last]) {
                Err(error) if may_be_unsupported(&error) => continue,
                outcome => outcome.expect("the rename publishes it"),
            }

            assert_eq!(std::fs::read_to_string(&sidecar).unwrap(), "id");
            assert!(!staged.exists());
        }
    }

    #[test]
    fn a_failure_that_is_not_a_missing_operation_is_final() {
        let dir = tempfile::tempdir().unwrap();
        let (staged, sidecar) = staged_in(&dir, "id");

        let error = publish(&staged, &sidecar, &[disk_full, rename_free])
            .expect_err("a full disk is not a reason to try something weaker");

        assert_eq!(error.kind(), std::io::ErrorKind::StorageFull);
        assert!(!sidecar.exists());
    }

    #[test]
    fn a_filesystem_with_no_method_at_all_reports_the_refusal() {
        let dir = tempfile::tempdir().unwrap();
        let (staged, sidecar) = staged_in(&dir, "id");

        let error =
            publish(&staged, &sidecar, &[no_such_operation]).expect_err("nothing could publish it");

        assert_eq!(error.kind(), std::io::ErrorKind::PermissionDenied);
        assert!(!sidecar.exists());
    }

    #[cfg(unix)]
    #[test]
    fn a_dangling_symlink_counts_as_a_taken_name() {
        let dir = tempfile::tempdir().unwrap();
        let (staged, sidecar) = staged_in(&dir, "id");
        // exFAT and FAT32 have no symlinks either.
        if std::os::unix::fs::symlink("nowhere", &sidecar).is_err() {
            return;
        }

        let error = rename_free(&staged, &sidecar).expect_err("the name is taken");
        assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
    }

    #[test]
    fn a_sidecar_that_is_not_a_trail_id_is_invalid_data() {
        let dir = tempfile::tempdir().unwrap();
        let sidecar = dir.path().join("audit.jsonl.trail");
        std::fs::write(&sidecar, "turn_01h455vb4pex5vsknk084sn02q\n").unwrap();

        let error = read_trail_id(&sidecar).expect_err("a wrong prefix is not an identity");
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
    }

    #[test]
    fn identities_that_agree_resolve_to_themselves() {
        let id = TrailId::new();
        assert_eq!(
            resolve_trail_id(Some(id.clone()), Some(id.clone())),
            Ok(id.clone())
        );
        assert_eq!(resolve_trail_id(Some(id.clone()), None), Ok(id.clone()));
        assert_eq!(resolve_trail_id(None, Some(id.clone())), Ok(id));
    }

    #[test]
    fn a_trail_with_no_identity_anywhere_is_given_a_fresh_one() {
        let first = resolve_trail_id(None, None).unwrap();
        let second = resolve_trail_id(None, None).unwrap();
        assert_ne!(first, second, "each fresh trail is its own");
    }

    #[test]
    fn disagreeing_identities_are_a_conflict_naming_both() {
        let sidecar = TrailId::new();
        let chain = TrailId::new();

        let conflict = resolve_trail_id(Some(sidecar.clone()), Some(chain.clone()))
            .expect_err("two identities for one trail must be refused");

        assert_eq!(
            conflict,
            TrailIdConflict {
                sidecar: sidecar.to_string(),
                chain: chain.to_string()
            }
        );
        let text = conflict.to_string();
        assert!(text.contains(&sidecar.to_string()), "{text}");
        assert!(text.contains(&chain.to_string()), "{text}");
    }
}
