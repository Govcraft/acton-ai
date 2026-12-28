//! The records of runs on disk: `<root>/<conversation>/<turn>/<batch>/`,
//! with `records` and `audit` in each batch. Runs that a batch compares
//! with those have the same two in its folder `now`. What was kept before
//! 0.44 lies in `<root>/<turn>/<batch>/`.
//!
//! Only what a run writes is ever removed: files in those folders of a
//! folder named like a batch. A link is not followed, and anything else
//! stays, with the folder that holds it.

use std::io;
use std::path::{Path, PathBuf};

#[cfg(doc)]
use crate::record::shelf::OpenMark;
use crate::record::shelf::{self, Tidied};

/// The folders that hold the files of a batch, or of its second set.
const HOLD_FILES: [&str; 2] = ["records", "audit"];

/// The folder of a batch's second set.
pub(super) const NOW: &str = "now";

/// One batch on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Batch {
    folder: PathBuf,
    bytes: u64,
}

/// Whether a run is still out in the `folder` of a conversation or a turn.
/// Whoever makes a batch holds a [mark](OpenMark) on its folder until it is
/// over.
pub(crate) fn any_out(folder: &Path) -> io::Result<bool> {
    if !folder.exists() {
        return Ok(false);
    }
    Ok(batches_in(folder)?
        .iter()
        .any(|batch| shelf::open_elsewhere(batch)))
}

/// Removes every batch in the `folder` of a conversation or a turn, and the
/// folder with them. Returns how many records of runs there were. Nothing
/// goes while a run is out.
pub(crate) fn remove(folder: &Path) -> io::Result<usize> {
    match std::fs::symlink_metadata(folder) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error),
        // What a link leads to is not this program's to remove.
        Ok(about) if !about.is_dir() => return Err(io::Error::other("it is not a folder")),
        Ok(_) => {}
    }
    if any_out(folder)? {
        return Err(io::Error::other("runs of the conversation are still out"));
    }
    let mut removed = 0;
    for batch in batches_in(folder)? {
        removed += remove_batch(&batch)?;
        forget_up_to(folder, &batch);
    }
    let _ = std::fs::remove_dir(folder);
    if folder.exists() {
        return Err(io::Error::other("it holds something that no run wrote"));
    }
    Ok(removed)
}

/// Removes the oldest batches under `root` until the rest fit in `limit`
/// bytes. Spared are those in `spare`, and those with a run that is out,
/// here or in another program.
pub(crate) fn sweep(root: &Path, spare: &[PathBuf], limit: u64) -> Tidied {
    let mut tidied = Tidied::default();
    let mut batches: Vec<Batch> = Vec::new();
    for folder in folders_in(root).unwrap_or_default() {
        for batch in batches_in(&folder).unwrap_or_default() {
            batches.push(Batch {
                bytes: size_of(&batch),
                folder: batch,
            });
        }
    }
    // One that is spared still counts.
    let mut total: u64 = batches.iter().map(|batch| batch.bytes).sum();
    batches.retain(|batch| !spare.contains(&batch.folder) && !shelf::open_elsewhere(&batch.folder));
    // An ID sorts by when it was made.
    batches.sort_by(|a, b| a.folder.file_name().cmp(&b.folder.file_name()));
    for batch in batches {
        if total <= limit {
            break;
        }
        // Another program may have removed it first.
        if let Ok(records) = remove_batch(&batch.folder) {
            total = total.saturating_sub(batch.bytes);
            tidied.removed += records;
            tidied.bytes += batch.bytes;
            forget_up_to(root, &batch.folder);
        }
    }
    tidied
}

/// The real folders in `folder`.
fn folders_in(folder: &Path) -> io::Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(folder)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            found.push(entry.path());
        }
    }
    Ok(found)
}

fn is_named(folder: &Path, prefix: &str) -> bool {
    folder
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.starts_with(prefix))
}

/// The batches in the folder of a conversation, or of a turn.
fn batches_in(folder: &Path) -> io::Result<Vec<PathBuf>> {
    let mut batches = Vec::new();
    for inside in folders_in(folder)? {
        if is_named(&inside, "again_") {
            batches.push(inside);
        } else if is_named(&inside, "turn_") {
            batches.extend(
                folders_in(&inside)?
                    .into_iter()
                    .filter(|batch| is_named(batch, "again_")),
            );
        }
    }
    Ok(batches)
}

/// Whether `folder` is there and no link.
fn is_real(folder: &Path) -> bool {
    folder.symlink_metadata().is_ok_and(|about| about.is_dir())
}

/// The folders of a batch that can hold files.
fn hold_files(batch: &Path) -> impl Iterator<Item = PathBuf> {
    let now = Some(batch.join(NOW)).filter(|now| is_real(now));
    let sets = std::iter::once(batch.to_path_buf()).chain(now);
    sets.flat_map(|set| HOLD_FILES.map(|name| set.join(name)))
}

/// The files a batch's runs wrote.
fn files_of(batch: &Path) -> Vec<PathBuf> {
    hold_files(batch)
        .filter(|folder| is_real(folder))
        .filter_map(|folder| std::fs::read_dir(folder).ok())
        .flat_map(|entries| entries.flatten())
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_file()))
        .map(|entry| entry.path())
        .collect()
}

fn size_of(batch: &Path) -> u64 {
    files_of(batch)
        .iter()
        .filter_map(|file| file.metadata().ok())
        .map(|about| about.len())
        .sum()
}

/// Removes what the runs of one batch wrote. Returns how many records.
fn remove_batch(batch: &Path) -> io::Result<usize> {
    let mut removed = 0;
    for file in files_of(batch) {
        std::fs::remove_file(&file)?;
        let is_a_record = file.extension().is_some_and(|kind| kind == "json")
            && file
                .parent()
                .is_some_and(|folder| folder.ends_with("records"));
        removed += usize::from(is_a_record);
    }
    // Only a folder that is empty goes.
    for folder in hold_files(batch).chain([batch.join(NOW)]) {
        let _ = std::fs::remove_dir(folder);
    }
    Ok(removed)
}

/// Removes `batch` and the folders above it that are empty now, up to
/// `root`, which stays.
fn forget_up_to(root: &Path, batch: &Path) {
    for folder in batch.ancestors().take_while(|folder| *folder != root) {
        // A program that was killed leaves its mark, which nobody holds.
        shelf::forget(folder);
        if folder.exists() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::shelf::OpenMark;

    /// A run's record of `bytes` bytes, and its audit trail beside it.
    fn a_batch(root: &Path, path: &str, bytes: usize) -> PathBuf {
        let batch = root.join(path);
        std::fs::create_dir_all(batch.join("records")).expect("a folder");
        std::fs::create_dir_all(batch.join("audit")).expect("a folder");
        std::fs::write(
            batch.join("records").join("0001-turn-t1.json"),
            vec![b'x'; bytes],
        )
        .expect("written");
        std::fs::write(batch.join("audit").join("t1.jsonl"), b"").expect("written");
        batch
    }

    #[test]
    fn the_oldest_runs_make_room_but_not_those_that_are_out_or_spared() {
        let root = tempfile::tempdir().expect("a folder");
        let root = root.path();
        // From before the runs were kept by conversation.
        let oldest = a_batch(root, "turn_1/again_1", 40);
        let out = a_batch(root, "conv_a/turn_2/again_2", 40);
        let next = a_batch(root, "conv_b/turn_3/again_3", 40);
        let later = a_batch(root, "conv_b/turn_4/again_4", 40);
        let spared = a_batch(root, "conv_c/turn_5/again_5", 40);
        let mark = OpenMark::take(&out);
        assert!(remove(&root.join("conv_a")).is_err());

        let tidied = sweep(root, std::slice::from_ref(&spared), 120);
        assert_eq!((tidied.removed, tidied.bytes), (2, 80));
        assert!(!oldest.exists() && !next.exists());
        assert!(out.exists() && later.exists() && spared.exists());
        // An empty folder goes, and one with a run in it does not.
        assert!(!root.join("turn_1").exists());
        assert!(!root.join("conv_b").join("turn_3").exists());

        // What is out or spared can pass the limit on its own.
        assert_eq!(sweep(root, std::slice::from_ref(&spared), 0).removed, 1);
        assert!(out.exists() && spared.exists() && !root.join("conv_b").exists());
        drop(mark);
        assert_eq!(sweep(root, &[spared], 0).removed, 1);
        assert!(!root.join("conv_a").exists());
    }

    #[test]
    fn a_conversations_runs_go_and_what_no_run_wrote_stays() {
        let root = tempfile::tempdir().expect("a folder");
        let chat = root.path().join("conv_a");
        a_batch(&chat, "turn_1/again_1", 10);
        a_batch(&chat, "turn_1/again_2", 10);
        assert_eq!(remove(&chat).expect("removed"), 2);
        assert!(!chat.exists());
        // Nothing to remove is no failure.
        assert_eq!(remove(&chat).expect("there is none"), 0);

        let batch = a_batch(&chat, "turn_1/again_3", 10);
        std::fs::write(batch.join("notes.txt"), "mine").expect("written");
        assert!(remove(&chat).is_err());
        assert_eq!(
            std::fs::read_to_string(batch.join("notes.txt")).expect("it stays"),
            "mine"
        );
        assert!(!batch.join("records").exists());
    }

    #[test]
    fn a_second_set_of_runs_counts_and_goes_with_its_batch() {
        let root = tempfile::tempdir().expect("a folder");
        let root = root.path();
        let batch = a_batch(root, "conv_a/turn_1/again_1", 40);
        a_batch(root, "conv_a/turn_1/again_1/now", 60);
        assert_eq!(size_of(&batch), 100);
        let tidied = sweep(root, &[], 10);
        assert_eq!((tidied.removed, tidied.bytes), (2, 100));
        assert!(!root.join("conv_a").exists());

        // What nobody ran stays, and so does what a link leads to.
        let batch = a_batch(root, "conv_a/turn_1/again_2/now", 60);
        std::fs::write(batch.join("notes.txt"), "mine").expect("written");
        assert!(remove(&root.join("conv_a")).is_err());
        assert!(batch.join("notes.txt").exists() && !batch.join("records").exists());
        #[cfg(unix)]
        {
            let elsewhere = a_batch(root, "elsewhere", 60);
            let batch = a_batch(root, "conv_b/turn_1/again_3", 40);
            std::os::unix::fs::symlink(&elsewhere, batch.join(NOW)).expect("a link");
            assert_eq!(size_of(&batch), 40);
            let _ = remove(&root.join("conv_b"));
            assert!(elsewhere.join("records/0001-turn-t1.json").exists());
        }
    }
}
