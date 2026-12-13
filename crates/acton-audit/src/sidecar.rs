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
/// The id is written to a temporary file beside the destination and then
/// hard-linked into place, so a reader never sees a partial file and an
/// existing sidecar is never replaced: two identities for one trail is
/// exactly the confusion the sidecar exists to rule out.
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

    let linked = written.and_then(|()| std::fs::hard_link(&staged, path));
    // A cleanup failure cannot undo a successful link.
    let _ = std::fs::remove_file(&staged);
    linked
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
