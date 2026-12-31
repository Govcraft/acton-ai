//! Folders with one Markdown file for each thing a person keeps, such as
//! their [agents](crate::agents) and [projects](crate::projects).
//!
//! Everything here blocks.

use std::io::{self, Write as _};
use std::path::{Path, PathBuf};

use crate::agreements::FileShown;
use crate::instructions::ReadFile;

/// What a file is called after its name.
pub(crate) const ENDING: &str = "md";
/// The most files of one folder that are looked at.
const MOST_IN_A_FOLDER: usize = 256;

/// The Markdown files in `folder`, by name, and whether these are all.
pub(crate) fn in_folder(folder: &Path) -> (Vec<PathBuf>, bool) {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return (Vec::new(), true);
    };
    let paths = entries.filter_map(|entry| Some(entry.ok()?.path()));
    let mut paths: Vec<_> = paths
        .filter(|path| path.extension().is_some_and(|ending| ending == ENDING))
        .filter(|path| !stem(path).starts_with('.'))
        .take(MOST_IN_A_FOLDER + 1)
        .collect();
    paths.sort();
    let are_all = paths.len() <= MOST_IN_A_FOLDER;
    paths.truncate(MOST_IN_A_FOLDER);
    (paths, are_all)
}

/// A file's name without its ending.
pub(crate) fn stem(path: &Path) -> String {
    let stem = path.file_stem().unwrap_or_default();
    stem.to_string_lossy().into_owned()
}

impl ReadFile {
    /// The file as the person is shown it, by the `path` it was read at.
    pub(crate) fn shown(&self, path: &Path) -> FileShown {
        let shown = FileShown::new(path, &self.text);
        match &self.leads_to {
            Some(target) => shown.leading_to(target),
            None => shown,
        }
    }
}

/// Who may read a new file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum For {
    /// Nobody but the person.
    Owner,
    /// Whom the account's own mask lets.
    Everybody,
}

/// Puts `text` at `path` in one step, so that nobody finds half a file. With
/// no file to put it `over`, there must be none.
pub(crate) fn write(path: &Path, text: &str, readers: For, over: Option<&Path>) -> io::Result<()> {
    let folder = path.parent().unwrap_or(Path::new("."));
    #[cfg(unix)]
    let draft = {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = std::fs::Permissions::from_mode(match readers {
            For::Owner => 0o600,
            For::Everybody => 0o666,
        });
        tempfile::Builder::new()
            .permissions(mode)
            .tempfile_in(folder)
    };
    #[cfg(not(unix))]
    let draft = {
        let _ = readers;
        tempfile::Builder::new().tempfile_in(folder)
    };
    let mut draft = draft?;
    draft.write_all(text.as_bytes())?;
    draft.as_file().sync_all()?;
    match over {
        Some(over) => {
            let as_before = std::fs::metadata(over)?.permissions();
            // Replacing it would get around that.
            if as_before.readonly() {
                return Err(io::ErrorKind::PermissionDenied.into());
            }
            draft.as_file().set_permissions(as_before)?;
            draft.persist(path)
        }
        None => draft.persist_noclobber(path),
    }
    .map(drop)
    .map_err(|error| error.error)
}
