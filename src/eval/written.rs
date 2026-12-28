//! The files that evaluations write in a folder, and moving them.
//!
//! The folder is the person's, and other things can be in it. So files are
//! known by their names, a link is not followed, and nothing else is ever
//! moved or removed.

use std::io;
use std::path::{Path, PathBuf};

use super::place::{REPLACED, RESULTS_FILE, UNFINISHED};
use super::trial::RECORDS_DIR;

/// The files that one evaluation wrote in `folder`. Its results come before
/// their records.
pub(super) fn written_in(folder: &Path) -> Vec<PathBuf> {
    let unfinished = folder.join(UNFINISHED);
    let replaced = unfinished.join(REPLACED);
    let mut files = Vec::new();
    for place in [folder.to_path_buf(), unfinished, replaced] {
        if !is_folder(&place) {
            break;
        }
        files.extend(Some(place.join(RESULTS_FILE)).filter(|file| is_file(file)));
        files.extend(records_in(&place.join(RECORDS_DIR)));
    }
    files
}

/// Removes what one evaluation wrote in `folder`, and the folders that this
/// leaves empty, with `folder` itself.
pub(super) fn clear(folder: &Path) {
    for file in written_in(folder) {
        let _ = std::fs::remove_file(file);
    }
    let unfinished = folder.join(UNFINISHED);
    let replaced = unfinished.join(REPLACED);
    for folder in [
        replaced.join(RECORDS_DIR),
        replaced,
        unfinished.join(RECORDS_DIR),
        unfinished,
        folder.join(RECORDS_DIR),
        folder.to_path_buf(),
    ] {
        // Only when nothing else is left in it.
        let _ = std::fs::remove_dir(folder);
    }
}

/// The records of trials in `folder`, with those that were being written
/// when their program was killed.
fn records_in(folder: &Path) -> Vec<PathBuf> {
    if !is_folder(folder) {
        return Vec::new();
    }
    let entries = std::fs::read_dir(folder).into_iter().flatten().flatten();
    entries
        .filter(|entry| entry.file_name().to_str().is_some_and(is_a_record))
        .map(|entry| entry.path())
        .filter(|file| is_file(file))
        .collect()
}

/// Whether `name` is one that a trial's record has, such as
/// `0003-refund-t2.json`, or one that is not finished.
fn is_a_record(name: &str) -> bool {
    let digits = |text: &str| !text.is_empty() && text.bytes().all(|it| it.is_ascii_digit());
    let Some((stem, after)) = name.split_once(".json") else {
        return false;
    };
    let begun = after
        .strip_prefix('.')
        .and_then(|after| after.strip_suffix(".partial"));
    let ends_well = after.is_empty() || begun.is_some_and(digits);
    let number = stem.split_once('-').map(|(number, _)| number);
    let trial = stem.rsplit_once("-t").map(|(_, trial)| trial);
    ends_well && number.is_some_and(digits) && trial.is_some_and(digits)
}

pub(super) fn is_file(path: &Path) -> bool {
    path.symlink_metadata().is_ok_and(|about| about.is_file())
}

pub(super) fn is_folder(path: &Path) -> bool {
    path.symlink_metadata().is_ok_and(|about| about.is_dir())
}

/// The real folders in `folder`.
pub(super) fn folders_in(folder: &Path) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(folder).into_iter().flatten().flatten();
    entries
        .map(|entry| entry.path())
        .filter(|path| is_folder(path))
        .collect()
}

/// The files that were moved, each from where to where, in order.
#[derive(Debug, Default)]
pub(super) struct Moved {
    pub(super) steps: Vec<(PathBuf, PathBuf)>,
}

impl Moved {
    /// Moves a file, into a folder that is made when it is not there.
    pub(super) fn step(&mut self, from: &Path, to: PathBuf) -> io::Result<()> {
        if let Some(folder) = to.parent() {
            std::fs::create_dir_all(folder)?;
        }
        std::fs::rename(from, &to)?;
        self.steps.push((from.to_path_buf(), to));
        Ok(())
    }

    /// Moves every file back, the last one first. Returns what to tell of
    /// those that stayed: where each is, where it belongs, and why.
    pub(super) fn undo(self) -> String {
        let mut stayed = String::new();
        for (from, to) in self.steps.into_iter().rev() {
            if let Err(error) = std::fs::rename(&to, &from) {
                stayed.push_str(&format!(
                    ". '{}' belongs in '{}' and could not be moved back: {error}",
                    to.display(),
                    from.display()
                ));
            }
        }
        stayed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_record_is_known_by_its_name() {
        for name in [
            "0001-refund-t1.json",
            "12345-a-b-t10.json",
            "0001--t1.json",
            "0001-refund-t1.json.4711.partial",
        ] {
            assert!(is_a_record(name), "{name}");
        }
        for name in [
            "refund-t1.json",
            "0001-refund.json",
            "0001-refund-t1.jsonl",
            "0001-refund-t1.json.bak",
            "0001-refund-tx.json",
        ] {
            assert!(!is_a_record(name), "{name}");
        }
    }

    #[test]
    fn only_what_an_evaluation_wrote_is_cleared() {
        let dir = tempfile::tempdir().expect("a folder");
        let of = dir.path().join("model");
        let unfinished = of.join(UNFINISHED);
        for folder in [&of, &unfinished] {
            std::fs::create_dir_all(folder.join(RECORDS_DIR)).expect("folders");
            std::fs::write(folder.join(RESULTS_FILE), "{}").expect("written");
            let record = folder.join(RECORDS_DIR).join("0001-a-t1.json");
            std::fs::write(record, "{}").expect("written");
        }
        std::fs::write(of.join("notes.md"), "mine").expect("written");

        clear(&of);

        assert!(of.join("notes.md").exists());
        assert!(!unfinished.exists() && !of.join(RECORDS_DIR).exists());
        std::fs::remove_file(of.join("notes.md")).expect("removed");
        clear(&of);
        assert!(!of.exists());
    }
}
