//! Keeps the evaluations in a folder within a size.
//!
//! A front end that keeps every evaluation gives each a folder of its own in
//! one folder for all of them. A record holds every tool result of its trial
//! in full, so that folder only grows. An evaluation that was given a limit
//! removes the oldest of the others as it is shut down.
//!
//! ```text
//! evaluations/<one>/results.json, records/, unfinished/   an evaluation
//!             <two>/lineup.json, <model>/…, unfinished/   a line-up
//! ```
//!
//! Only files that an evaluation or a line-up wrote are removed. A line-up
//! goes as a whole or not at all, so that no `lineup.json` names results
//! that are gone. A link is not followed, and a folder with a `results.json`
//! or a `lineup.json` that is somebody else's is left alone as a whole. Whoever runs an
//! evaluation holds a [mark](Working) on its folder, and nothing goes from a
//! folder in use.

use std::collections::{BTreeMap, HashSet};
use std::io;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use chrono::{DateTime, Utc};
use serde::de::{DeserializeOwned, IgnoredAny};
use serde::Deserialize;

use super::lineup::LINEUP_FILE;
use super::place::{REPLACED, RESULTS_FILE, UNFINISHED};
use super::trial::RECORDS_DIR;
use super::written::{clear, folders_in, is_file, is_folder, written_in};
use crate::record::shelf::{self, OpenMark, MARK};
use crate::types::LineupId;

/// A folder in which an evaluation or a line-up works, for as long as this
/// is held.
#[derive(Debug)]
pub(super) struct Working {
    folder: PathBuf,
    mark: Option<OpenMark>,
    /// Whether the folder was made for it.
    made: bool,
}

impl Working {
    /// Marks the folder of an evaluation that has one, and makes it when it
    /// is not there. `None` also when it could not be made: whoever writes
    /// there first says why.
    pub(super) async fn at(folder: Option<PathBuf>) -> Option<Self> {
        let folder = folder?;
        let marking = tokio::task::spawn_blocking(move || Self::in_folder(&folder));
        marking.await.ok()?.ok()
    }

    fn in_folder(folder: &Path) -> io::Result<Self> {
        let made = !folder.exists();
        std::fs::create_dir_all(folder)?;
        Ok(Self {
            mark: OpenMark::take(folder),
            folder: folder.to_path_buf(),
            made,
        })
    }
}

impl Drop for Working {
    fn drop(&mut self) {
        // Of somebody else's mark nothing is removed.
        if let Some(mark) = self.mark.take() {
            // While it is still held: nobody else can have taken it.
            let _ = std::fs::remove_file(self.folder.join(MARK));
            drop(mark);
        }
        if self.made {
            // Fails, as it should, when anything was written there.
            let _ = std::fs::remove_dir(&self.folder);
        }
    }
}

/// Removes the oldest evaluations beside `own` until all of them, with
/// `own`, fit in `limit` bytes. Returns the folders they were in.
///
/// Those that a later one is compared with go last: the newest complete one
/// of every job, and the one that this was compared with. `own` stays, and
/// so does one that still runs. Nothing goes from a folder that is itself an
/// evaluation's or a line-up's: what is in there belongs to that one.
pub(super) fn make(own: &Path, limit: u64) -> Vec<PathBuf> {
    let Some((root, own)) = in_its_root(own) else {
        return Vec::new();
    };
    if is_ones_own(&root) {
        return Vec::new();
    }
    let mut kept = beside(&root);
    if size_of(&kept) <= limit {
        return Vec::new();
    }
    // Only now, since it takes a while: what is no evaluation's drops out.
    kept.retain_mut(Kept::read);
    let last = go_last(&kept);
    let mut total = size_of(&kept);
    let mut going: Vec<(Turn, Kept)> = kept
        .into_iter()
        .filter(|it| it.folder != own)
        .map(|it| {
            let turn = match it.whole {
                _ if last.contains(&it.folder) => Turn::Last,
                true => Turn::Second,
                false => Turn::First,
            };
            (turn, it)
        })
        .collect();
    going.sort_by(|(a, one), (b, other)| (a, one.age()).cmp(&(b, other.age())));
    let mut removed = Vec::new();
    for (_, it) in going {
        if total <= limit {
            break;
        }
        if it.in_use() {
            continue;
        }
        // Held meanwhile, so that no other program starts one there. Where no
        // file can be locked nothing says what is in use, and all of it stays.
        let Some(mark) = OpenMark::take(&it.folder) else {
            continue;
        };
        let gone = it.remove();
        shelf::unmark(&it.folder, mark);
        match gone {
            Ok(()) => {
                total = total.saturating_sub(it.bytes);
                removed.push(it.folder);
            }
            Err(error) => {
                tracing::warn!(%error, folder = %it.folder.display(), "an old evaluation stays");
            }
        }
    }
    removed
}

/// When an evaluation goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Turn {
    /// It has a part of its trials only, and is no measure for another.
    First,
    Second,
    /// A later one is compared with it.
    Last,
}

/// The folder that holds `own`, and `own` in it.
fn in_its_root(own: &Path) -> Option<(PathBuf, PathBuf)> {
    // `.` and `..` name no folder in another.
    let own = match own.file_name() {
        Some(_) => std::path::absolute(own),
        None => own.canonicalize(),
    };
    let own = own.ok()?;
    let root = own.parent()?.canonicalize().ok()?;
    let own = root.join(own.file_name()?);
    Some((root, own))
}

/// Whether an evaluation or a line-up wrote in `folder` itself, and not each
/// in a folder of its own.
pub(super) fn is_ones_own(folder: &Path) -> bool {
    let holds = |name: &str| folder.join(name).symlink_metadata().is_ok();
    [LINEUP_FILE, RESULTS_FILE, RECORDS_DIR, UNFINISHED]
        .into_iter()
        .any(holds)
}

/// One evaluation or line-up on disk.
#[derive(Debug)]
struct Kept {
    folder: PathBuf,
    /// The folders in it that evaluations wrote in: itself, or those of a
    /// line-up's candidates.
    of: Vec<PathBuf>,
    files: Vec<PathBuf>,
    bytes: u64,
    is_a_lineup: bool,
    /// When it began, or was last written to when nothing says so.
    at: DateTime<Utc>,
    /// When it was last written to. Results name the second they began in,
    /// and several can begin in one.
    written: SystemTime,
    /// Whether it has the results of every trial.
    whole: bool,
    job: Option<String>,
    /// The files of the results that its own were compared with.
    baselines: Vec<PathBuf>,
}

/// What is asked of a `results.json` here.
#[derive(Deserialize)]
pub(super) struct Results {
    #[serde(rename = "schemaVersion")]
    _schema_version: u32,
    pub(super) job: String,
    pub(super) started_at: DateTime<Utc>,
    #[serde(default)]
    interrupted: bool,
    #[serde(default)]
    comparison: Option<ComparedWith>,
}

/// What is asked of a `lineup.json` here, to know that it is a line-up's.
#[derive(Deserialize)]
struct SideBySide {
    #[serde(rename = "schemaVersion")]
    _schema_version: u32,
    #[serde(rename = "id")]
    _id: LineupId,
    #[serde(rename = "job")]
    _job: String,
    #[serde(rename = "pairs")]
    _pairs: Vec<IgnoredAny>,
}

#[derive(Deserialize)]
struct ComparedWith {
    baseline: String,
}

/// What `file` holds, when that is a `T`.
pub(super) fn read_as<T: DeserializeOwned>(file: &Path) -> Option<T> {
    serde_json::from_slice(&std::fs::read(file).ok()?).ok()
}

/// The evaluations and line-ups that have a folder in `root`.
fn beside(root: &Path) -> Vec<Kept> {
    folders_in(root).into_iter().filter_map(Kept::at).collect()
}

fn size_of(kept: &[Kept]) -> u64 {
    kept.iter().map(|it| it.bytes).sum()
}

/// The folders of those that a later one is compared with.
fn go_last(kept: &[Kept]) -> Vec<PathBuf> {
    let mut newest: BTreeMap<(&str, bool), &Kept> = BTreeMap::new();
    for it in kept.iter().filter(|it| it.whole) {
        let Some(job) = &it.job else { continue };
        let newest = newest.entry((job, it.is_a_lineup)).or_insert(it);
        if it.age() > newest.age() {
            *newest = it;
        }
    }
    let mut last = Vec::new();
    for it in newest.into_values() {
        last.push(it.folder.clone());
        let compared = kept
            .iter()
            .filter(|other| it.baselines.iter().any(|file| other.files.contains(file)));
        last.extend(compared.map(|other| other.folder.clone()));
    }
    last
}

impl Kept {
    /// What is in `folder`, by the names of the files. `None` when no
    /// evaluation wrote there.
    fn at(folder: PathBuf) -> Option<Self> {
        let unfinished = folder.join(UNFINISHED);
        let replaced = unfinished.join(REPLACED);
        let mut of = vec![folder.clone()];
        let mut files = Vec::new();
        for place in [&folder, &unfinished, &replaced] {
            // What a link leads to is not this program's.
            if !is_folder(place) {
                break;
            }
            files.extend(Some(place.join(LINEUP_FILE)).filter(|file| is_file(file)));
        }
        let is_a_lineup = !files.is_empty();
        if is_a_lineup {
            of.extend(folders_in(&folder));
            if is_folder(&unfinished) {
                of.extend(folders_in(&unfinished));
                if is_folder(&replaced) {
                    of.extend(folders_in(&replaced));
                }
            }
        }
        // The line-up's own file last: without it nothing would say, after
        // half of a removal, that the rest belongs together.
        let mut seen = HashSet::new();
        let of_each = of.iter().flat_map(|folder| written_in(folder));
        let of_each: Vec<PathBuf> = of_each.filter(|file| seen.insert(file.clone())).collect();
        files.splice(0..0, of_each);
        if files.is_empty() {
            return None;
        }
        let about = files.iter().filter_map(|file| file.metadata().ok());
        let (mut bytes, mut written) = (0, SystemTime::UNIX_EPOCH);
        for about in about {
            bytes += about.len();
            written = written.max(about.modified().unwrap_or(written));
        }
        Some(Self {
            folder,
            of,
            files,
            bytes,
            is_a_lineup,
            at: written.into(),
            written,
            whole: false,
            job: None,
            baselines: Vec::new(),
        })
    }

    /// What says which of two is the older one.
    fn age(&self) -> (DateTime<Utc>, SystemTime) {
        (self.at, self.written)
    }

    /// Reads its results. `false` when one of the files is no evaluation's
    /// or line-up's: somebody else can have a file of the same name.
    fn read(&mut self) -> bool {
        let mut lineups = self.files.iter().filter(|file| file.ends_with(LINEUP_FILE));
        if !lineups.all(|file| read_as::<SideBySide>(file).is_some()) {
            return false;
        }
        let results = self
            .files
            .iter()
            .filter(|file| file.ends_with(RESULTS_FILE));
        let mut found = Vec::new();
        for file in results {
            let Some(results) = read_as::<Results>(file) else {
                return false;
            };
            let within = file.strip_prefix(&self.folder).unwrap_or(file);
            let beside_whole = within.starts_with(UNFINISHED);
            if !beside_whole {
                found.push(results);
            }
        }
        if let Some(at) = found.iter().map(|results| results.started_at).max() {
            self.at = at;
        }
        // One candidate that finished makes a line-up a measure.
        found.retain(|results| !results.interrupted);
        self.whole = !found.is_empty();
        for results in found {
            self.job = Some(results.job);
            let file = results.comparison.map(|it| PathBuf::from(it.baseline));
            self.baselines
                .extend(file.and_then(|file| file.canonicalize().ok()));
        }
        true
    }

    /// Whether an evaluation works there, in this program or another.
    fn in_use(&self) -> bool {
        self.of.iter().any(|folder| shelf::open_elsewhere(folder))
    }

    /// Removes its files, and the folders that this leaves empty.
    fn remove(&self) -> io::Result<()> {
        for file in &self.files {
            match std::fs::remove_file(file) {
                Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
                _ => {}
            }
        }
        // Itself is the first, and goes after the others.
        for folder in self.of.iter().rev() {
            clear(folder);
            // With the mark of a program that was killed.
            shelf::forget(folder);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    /// An evaluation of `job` in `folder`, begun at `hour`, with a record of
    /// `bytes` bytes.
    fn evaluation(folder: &Path, job: &str, hour: u8, bytes: usize) -> PathBuf {
        let results = serde_json::json!({
            "schemaVersion": 1, "job": job,
            "started_at": format!("2026-12-28T{hour:02}:00:00Z"),
        });
        saved(folder, &results, bytes)
    }

    fn saved(folder: &Path, results: &serde_json::Value, bytes: usize) -> PathBuf {
        records(folder, bytes);
        std::fs::write(folder.join(RESULTS_FILE), results.to_string()).expect("written");
        folder.to_path_buf()
    }

    fn records(folder: &Path, bytes: usize) {
        let records = folder.join(RECORDS_DIR);
        std::fs::create_dir_all(&records).expect("a folder");
        std::fs::write(records.join("0001-refund-t1.json"), vec![b'x'; bytes]).expect("written");
    }

    /// The file that makes `folder` a line-up's.
    fn side_by_side(folder: &Path) {
        let results = serde_json::json!({
            "schemaVersion": 1, "id": LineupId::new(), "job": "triage",
            "finished": [], "pairs": [],
        });
        std::fs::write(folder.join(LINEUP_FILE), results.to_string()).expect("written");
    }

    /// Room for `n` evaluations of 10,000 bytes, their results included.
    fn room_for(n: u64) -> u64 {
        n * 10_000 + 2_000
    }

    fn a_root() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().expect("a folder");
        let root = dir.path().canonicalize().expect("a path");
        (dir, root)
    }

    #[test]
    fn the_oldest_make_room_and_the_new_one_stays() {
        let (_dir, root) = a_root();
        // Named so that the names say nothing of the order.
        let oldest = evaluation(&root.join("c"), "triage", 1, 10_000);
        let next = evaluation(&root.join("a"), "triage", 2, 10_000);
        let newer = evaluation(&root.join("d"), "triage", 3, 10_000);
        let own = evaluation(&root.join("b"), "triage", 4, 10_000);

        assert!(make(&own, room_for(4)).is_empty());
        assert_eq!(make(&own, room_for(2)), vec![oldest.clone(), next.clone()]);

        assert!(!oldest.exists() && !next.exists());
        assert!(newer.exists());
        assert_eq!(make(&own, 0), vec![newer]);
        assert!(own.join(RESULTS_FILE).exists());
        assert!(own.join(RECORDS_DIR).join("0001-refund-t1.json").exists());
    }

    #[test]
    fn of_those_begun_in_one_second_the_one_written_first_goes_first() {
        let (_dir, root) = a_root();
        // In an order that no listing of a folder has.
        let names = ["c", "a", "d", "b", "e"];
        let begun = SystemTime::now() - Duration::from_secs(60);
        let folders = names.map(|name| evaluation(&root.join(name), "triage", 1, 10_000));
        for (after, folder) in (0..).zip(&folders) {
            let at = begun + Duration::from_millis(after);
            for file in written_in(folder) {
                let file = std::fs::File::options().write(true).open(file);
                file.and_then(|file| file.set_modified(at)).expect("set");
            }
        }
        let own = &folders[4];

        assert_eq!(make(own, room_for(3)), folders[..2]);
        assert_eq!(make(own, 0), folders[2..4]);
    }

    #[test]
    fn a_part_goes_first_and_what_others_are_compared_with_last() {
        let (_dir, root) = a_root();
        let main = evaluation(&root.join("main"), "triage", 1, 10_000);
        let other_job = evaluation(&root.join("other"), "refunds", 2, 10_000);
        let old = evaluation(&root.join("old"), "triage", 3, 10_000);
        let stopped = root.join("stopped");
        let part = serde_json::json!({
            "schemaVersion": 1, "job": "triage", "interrupted": true,
            "started_at": "2026-12-28T04:00:00Z",
        });
        saved(&stopped, &part, 10_000);
        // Killed before it wrote any results.
        let killed = root.join("killed");
        records(&killed, 10_000);
        let compared = serde_json::json!({
            "schemaVersion": 1, "job": "triage",
            "started_at": "2026-12-28T05:00:00Z",
            "comparison": {"baseline": main.join(RESULTS_FILE)},
        });
        let own = saved(&root.join("own"), &compared, 10_000);

        assert_eq!(
            make(&own, room_for(3)),
            vec![stopped, killed, old],
            "the ones without all of their trials, then the one nobody needs"
        );
        assert!(main.exists() && other_job.exists());
        assert_eq!(make(&own, room_for(2)), vec![main]);
    }

    #[test]
    fn one_that_still_runs_stays() {
        let (_dir, root) = a_root();
        let runs = root.join("runs");
        records(&runs, 10_000);
        let own = evaluation(&root.join("own"), "triage", 4, 10_000);

        let working = Working::in_folder(&runs).expect("marked");
        assert!(make(&own, 0).is_empty());
        drop(working);

        assert!(!runs.join(MARK).exists(), "a mark goes with its holder");
        assert_eq!(make(&own, 0), vec![runs]);
    }

    #[test]
    fn a_lineup_goes_as_a_whole() {
        let (_dir, root) = a_root();
        let lineup = root.join("lineup");
        evaluation(&lineup.join("small"), "triage", 1, 10_000);
        evaluation(&lineup.join("large"), "triage", 2, 10_000);
        side_by_side(&lineup);
        let alone = evaluation(&root.join("alone"), "triage", 3, 10_000);
        let own = evaluation(&root.join("own"), "triage", 4, 10_000);

        let working = Working::in_folder(&lineup).expect("marked");
        assert_eq!(make(&own, 0), vec![alone], "the line-up still runs");
        drop(working);

        assert_eq!(make(&own, 0), vec![lineup.clone()]);
        assert!(!lineup.exists());
    }

    #[test]
    fn only_what_an_evaluation_wrote_goes() {
        let (_dir, root) = a_root();
        let noted = evaluation(&root.join("noted"), "triage", 1, 10_000);
        std::fs::write(noted.join("notes.md"), "mine").expect("written");
        std::fs::write(noted.join(RECORDS_DIR).join("mine.json"), "mine").expect("written");
        let foreign = root.join("foreign");
        records(&foreign, 10_000);
        std::fs::write(foreign.join(RESULTS_FILE), r#"{"score": 1}"#).expect("written");
        let source = root.join("source");
        std::fs::create_dir_all(&source).expect("a folder");
        std::fs::write(source.join("main.rs"), "fn main() {}").expect("written");
        let own = evaluation(&root.join("own"), "triage", 4, 10_000);

        assert_eq!(make(&own, 0), vec![noted.clone()]);

        assert!(noted.join("notes.md").exists());
        assert!(noted.join(RECORDS_DIR).join("mine.json").exists());
        assert!(!noted.join(RESULTS_FILE).exists());
        assert!(foreign.join(RESULTS_FILE).exists());
        assert!(foreign
            .join(RECORDS_DIR)
            .join("0001-refund-t1.json")
            .exists());
        assert!(source.join("main.rs").exists());
    }

    #[test]
    fn a_lineup_file_of_somebody_else_stays() {
        let (_dir, root) = a_root();
        let text = format!(
            r#"{{"schemaVersion": 1, "players": "{}"}}"#,
            "x".repeat(20_000)
        );
        let (alone, beside) = (root.join("team"), root.join("mixed"));
        std::fs::create_dir(&alone).expect("a folder");
        evaluation(&beside, "triage", 1, 10_000);
        for folder in [&alone, &beside] {
            std::fs::write(folder.join(LINEUP_FILE), &text).expect("written");
        }
        let old = evaluation(&root.join("old"), "triage", 2, 10_000);
        let own = evaluation(&root.join("own"), "triage", 4, 10_000);

        assert_eq!(make(&own, 0), vec![old]);

        for folder in [&alone, &beside] {
            let left = std::fs::read_to_string(folder.join(LINEUP_FILE));
            assert_eq!(left.expect("still there"), text);
        }
        assert!(beside.join(RESULTS_FILE).exists());
    }

    #[cfg(unix)]
    #[test]
    fn a_link_is_not_followed() {
        let (_dir, root) = a_root();
        let (_elsewhere, outside) = a_root();
        let theirs = evaluation(&outside.join("theirs"), "triage", 1, 10_000);
        std::os::unix::fs::symlink(&theirs, root.join("linked")).expect("a link");
        let own = evaluation(&root.join("own"), "triage", 4, 10_000);
        let old = evaluation(&root.join("old"), "triage", 2, 10);
        std::fs::remove_dir_all(old.join(RECORDS_DIR)).expect("removed");
        std::os::unix::fs::symlink(theirs.join(RECORDS_DIR), old.join(RECORDS_DIR))
            .expect("a link");

        assert_eq!(make(&own, 0), vec![old]);

        assert!(theirs.join(RESULTS_FILE).exists());
        assert!(theirs
            .join(RECORDS_DIR)
            .join("0001-refund-t1.json")
            .exists());
    }

    #[test]
    fn a_lineup_goes_with_what_a_later_one_left_unfinished() {
        let (_dir, root) = a_root();
        let lineup = root.join("lineup");
        let unfinished = lineup.join(UNFINISHED);
        let replaced = unfinished.join(REPLACED);
        for place in [&lineup, &unfinished, &replaced] {
            evaluation(&place.join("small"), "triage", 1, 10_000);
            side_by_side(place);
        }
        let own = evaluation(&root.join("own"), "triage", 4, 10_000);

        assert!(make(&own, room_for(4) + 2_000).is_empty());
        assert_eq!(make(&own, room_for(3)), vec![lineup.clone()]);
        assert!(!lineup.exists());
    }

    #[test]
    fn nothing_goes_that_a_lineup_or_an_evaluation_around_it_names() {
        for name in [LINEUP_FILE, RESULTS_FILE] {
            let (_dir, root) = a_root();
            std::fs::write(root.join(name), "{}").expect("written");
            let small = evaluation(&root.join("small"), "triage", 1, 10_000);
            // One of its models once more, by itself.
            let own = evaluation(&root.join("large"), "triage", 4, 10_000);

            assert!(make(&own, 0).is_empty(), "{name}");
            assert!(small.join(RESULTS_FILE).exists());
        }
    }

    #[test]
    fn a_folder_made_for_one_that_never_began_goes_again() {
        let (_dir, root) = a_root();
        let (new, theirs) = (root.join("new"), root.join("theirs"));
        std::fs::create_dir(&theirs).expect("a folder");
        for folder in [&new, &theirs] {
            let working = Working::in_folder(folder).expect("marked");
            assert!(folder.join(MARK).exists());
            drop(working);
        }
        assert!(!new.exists());
        assert!(theirs.exists() && !theirs.join(MARK).exists());
    }
}
