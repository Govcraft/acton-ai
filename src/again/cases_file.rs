//! Whether runs come across the file with the kept cases.

use super::RunPlan;
use acton_reactive::prelude::*;
use std::path::{Path, PathBuf};

/// The file with the kept cases, as runs that work in a folder find it. A
/// model that opens it reads what a right answer must have.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum CasesFile {
    /// Its place is outside of that folder.
    #[default]
    Elsewhere,
    /// Its place is in the folder, and it isn't there: no case was kept yet.
    NotYet,
    /// It is in the folder.
    There,
}

impl RunPlan {
    /// Whether the runs come across `dataset`, the file that cases are kept
    /// in. A case can be kept after the plan was made, so ask again when that
    /// may have happened.
    ///
    /// A file that git ignores is in the folder like any other, and the runs'
    /// [copies](Self::copies) of the folder may not have it.
    pub async fn cases_file(&self, dataset: impl AsRef<Path>) -> CasesFile {
        let (dataset, folder) = (dataset.as_ref().to_path_buf(), self.workspace.clone());
        let looking = runtime::task::spawn_blocking(move || look(&dataset, &folder));
        looking.await.unwrap_or_default()
    }
}

fn look(dataset: &Path, folder: &Path) -> CasesFile {
    let Ok(folder) = folder.canonicalize() else {
        return CasesFile::Elsewhere;
    };
    // Its name can be in the folder and the file elsewhere, or the other way
    // round. A run opens it either way.
    let named = dataset
        .parent()
        .zip(dataset.file_name())
        .and_then(|(parent, name)| Some(real(parent)?.join(name)));
    let is_inside = |path: Option<PathBuf>| path.is_some_and(|path| path.starts_with(&folder));
    if !is_inside(named) && !is_inside(real(dataset)) {
        CasesFile::Elsewhere
    } else if dataset.exists() {
        CasesFile::There
    } else {
        CasesFile::NotYet
    }
}

/// `path` without links. What of it isn't there yet stays as it is named.
fn real(path: &Path) -> Option<PathBuf> {
    let path = std::path::absolute(path).ok()?;
    path.ancestors().find_map(|there| {
        let rest = path.strip_prefix(there).ok()?;
        let there = there.canonicalize().ok()?;
        // Joined with nothing, a file's path would end in a separator.
        Some(match rest.as_os_str().is_empty() {
            true => there,
            false => there.join(rest),
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_come_across_the_cases_only_in_their_own_folder() {
        let (project, other) = (tempfile::tempdir(), tempfile::tempdir());
        let (project, other) = (project.expect("a folder"), other.expect("a folder"));
        // Its own folder is made with the first case.
        let dataset = project.path().join("evals/cases.jsonl");
        assert_eq!(look(&dataset, project.path()), CasesFile::NotYet);
        std::fs::create_dir(project.path().join("evals")).expect("a folder");
        std::fs::write(&dataset, "{}").expect("a case");
        assert_eq!(look(&dataset, project.path()), CasesFile::There);
        assert_eq!(look(&dataset, other.path()), CasesFile::Elsewhere);
        // A turn that worked in a folder below never sees the file.
        let below = project.path().join("below");
        std::fs::create_dir(&below).expect("a folder");
        assert_eq!(look(&dataset, &below), CasesFile::Elsewhere);
        let gone = project.path().join("gone");
        assert_eq!(look(&dataset, &gone), CasesFile::Elsewhere);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_does_not_hide_the_cases() {
        use std::os::unix::fs::symlink;

        let (project, other) = (tempfile::tempdir(), tempfile::tempdir());
        let (project, other) = (project.expect("a folder"), other.expect("a folder"));
        let dataset = project.path().join("cases.jsonl");
        std::fs::write(&dataset, "{}").expect("a case");
        // The folder under another name.
        let same = other.path().join("same");
        symlink(project.path(), &same).expect("a link");
        assert_eq!(look(&dataset, &same), CasesFile::There);
        assert_eq!(
            look(&same.join("cases.jsonl"), project.path()),
            CasesFile::There
        );
        // A link outside of the folder to the file in it, and one in the
        // folder to a file outside.
        let outside = other.path().join("cases.jsonl");
        symlink(&dataset, &outside).expect("a link");
        assert_eq!(look(&outside, project.path()), CasesFile::There);
        assert_eq!(look(&outside, other.path()), CasesFile::There);
    }
}
