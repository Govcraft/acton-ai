//! Finds the earlier results that a next evaluation is compared with.
//!
//! ```text
//! evaluations/<one>/results.json           an evaluation
//!             <two>/lineup.json            a line-up
//!                   <model>/results.json   what it names
//! ```

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use chrono::{DateTime, Utc};

use super::lineup::{LineupResults, LINEUP_FILE};
use super::place::RESULTS_FILE;
use super::room::{is_ones_own, read_as, Results};
use super::trial::sampling_asked_for;
use super::written::{folders_in, is_file};
use super::{Baseline, EvalResults};
use crate::job::JobFacts;

/// A folder in which each evaluation and each line-up has a folder of its
/// own, whatever those are called.
///
/// It finds the newest results there that the next evaluation can be compared
/// with. Those are results with every trial, that no spending cap cut short,
/// and that have at least one of the next one's cases. What cannot be read is
/// passed over, and so is every file that no evaluation wrote. Newest is what
/// began last, as the results themselves say.
///
/// Only the folders directly in this one are looked at. A folder that an
/// evaluation or a line-up wrote in itself has nothing to find: name the one
/// that holds it.
///
/// This reads files on the calling thread. In an actor or a task, call it
/// through `tokio::task::spawn_blocking`.
///
/// ```no_run
/// use acton_ai::eval::{DatasetFile, EvalFolder};
/// use std::path::Path;
///
/// fn last_time(dataset: &DatasetFile) -> Option<f64> {
///     let ids = dataset.dataset.cases.iter().map(|case| case.id.as_str());
///     let last = EvalFolder::at("evaluations").last("triage", ids)?;
///     println!("compared with {}", last.file.display());
///     last.results.summary.rate_of_judged()
/// }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalFolder {
    path: PathBuf,
}

/// Results that an [`EvalFolder`] holds.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct EarlierResults {
    /// The `results.json` they are in.
    pub file: PathBuf,
    /// What is in it.
    pub results: EvalResults,
    baseline: Baseline,
}

impl EarlierResults {
    /// They as what a later evaluation is compared with, named by their file.
    #[must_use]
    pub const fn baseline(&self) -> &Baseline {
        &self.baseline
    }
}

impl EvalFolder {
    /// The one at `path`. Nothing is read yet, and a folder that is not there
    /// holds no results.
    #[must_use]
    pub fn at(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// The newest results of `job` that have one of `cases`, by their IDs,
    /// whichever model it asked. Those of a line-up are left out, since no
    /// single one of them is the job's.
    #[must_use]
    pub fn last<'a>(
        &self,
        job: &str,
        cases: impl IntoIterator<Item = &'a str>,
    ) -> Option<EarlierResults> {
        self.newest(job, cases, alone, |_| true)
    }

    /// The newest results of the same job, asking the same model of the same
    /// provider with the same sampling settings, that have one of `cases`. It
    /// may have been asked alone or in a line-up.
    ///
    /// `asked` is what a [prepared evaluation](super::Evaluation::facts) or a
    /// [started job](crate::job::Job::facts) says. The sampling settings are
    /// the job's own: results don't hold those that the provider's section
    /// of the configuration adds, nor how many tokens an answer may have.
    /// Credentials in them are not compared.
    #[must_use]
    pub fn last_of<'a>(
        &self,
        asked: &JobFacts,
        cases: impl IntoIterator<Item = &'a str>,
    ) -> Option<EarlierResults> {
        // Through text, as those in a file went.
        let sampling = sampling_asked_for(&asked.sampling).to_string();
        let sampling: serde_json::Value = serde_json::from_str(&sampling).ok()?;
        self.newest(&asked.job, cases, alone_or_beside_others, |then| {
            let said = |key| then.provider.get(key).and_then(serde_json::Value::as_str);
            said("name") == Some(&asked.provider)
                && said("model") == asked.model.as_deref()
                && then.sampling == sampling
        })
    }

    /// The newest results of `job` among those that `files` names in each
    /// folder, that have one of `cases` and are `wanted`.
    fn newest<'a>(
        &self,
        job: &str,
        cases: impl IntoIterator<Item = &'a str>,
        files: fn(&Path) -> Vec<PathBuf>,
        wanted: impl Fn(&EvalResults) -> bool,
    ) -> Option<EarlierResults> {
        if is_ones_own(&self.path) {
            return None;
        }
        let cases: Vec<&str> = cases.into_iter().collect();
        let mut of_the_job: Vec<(Began, PathBuf)> = folders_in(&self.path)
            .iter()
            .flat_map(|folder| files(folder))
            .filter_map(|file| {
                let results = read_as::<Results>(&file)?;
                let began = (results.job == job).then(|| began(&results, &file))?;
                Some((began, file))
            })
            .collect();
        of_the_job.sort_by(|one, other| other.cmp(one));
        of_the_job.into_iter().find_map(|(_, file)| {
            let results = EvalResults::read(&file).ok()?;
            let baseline = Baseline::of(file.display().to_string(), &results)?;
            let is_it = wanted(&results) && baseline.shares_a_case(cases.iter().copied());
            is_it.then_some(EarlierResults {
                file,
                results,
                baseline,
            })
        })
    }
}

/// When an evaluation began. Its results name the second, and several can
/// begin in one, so then the one that was written last is the newest.
type Began = (DateTime<Utc>, SystemTime);

fn began(results: &Results, file: &Path) -> Began {
    let written = file.metadata().and_then(|about| about.modified());
    (
        results.started_at,
        written.unwrap_or(SystemTime::UNIX_EPOCH),
    )
}

/// The results of the evaluation in `folder`.
fn alone(folder: &Path) -> Vec<PathBuf> {
    let file = folder.join(RESULTS_FILE);
    Vec::from_iter(is_file(&file).then_some(file))
}

/// The same, and those of each candidate of the line-up there.
fn alone_or_beside_others(folder: &Path) -> Vec<PathBuf> {
    let mut files = alone(folder);
    let lineup = folder.join(LINEUP_FILE);
    if is_file(&lineup) {
        let finished = LineupResults::read(&lineup).map(|results| results.finished);
        let beside = finished.unwrap_or_default().into_iter();
        files.extend(beside.filter_map(|candidate| candidate.file_beside(&lineup)));
    }
    files
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};

    use super::*;

    /// Results of the job `triage`, begun at `hour`, with one passed trial
    /// of each of `cases`.
    fn results(hour: u8, model: &str, cases: &[&str]) -> Value {
        let trial = json!({
            "trial": 1, "passed": true, "duration_ms": 1000,
            "input_tokens": 10, "output_tokens": 5,
        });
        let count = cases.len();
        let of_each =
            |id: &&str| json!({ "id": id, "passed": 1, "pass_rate": 1.0, "trials": [trial] });
        let of_cases: Vec<Value> = cases.iter().map(of_each).collect();
        json!({
            "schemaVersion": 1, "acton_ai_version": "0.45.0", "job": "triage",
            "started_at": format!("2026-12-28T{hour:02}:00:00Z"), "duration_ms": 1000,
            "dataset": { "path": "cases.jsonl", "blake3": "", "cases": count },
            "trials_per_case": 1, "concurrency": 1,
            "provider": { "name": "local", "type": "ollama", "model": model, "base_url": null },
            "summary": {
                "cases": count, "trials": count, "passed": count, "errors": 0,
                "pass_rate": 1.0, "pass_rate_stderr": 0.0,
                "input_tokens": 10, "output_tokens": 5, "cost_usd": null,
                "duration_ms": { "mean": 1000, "p50": 1000, "p95": 1000 },
            },
            "verdict": { "passed": true, "undecided": false, "reasons": [] },
            "cases": of_cases,
        })
    }

    fn save(folder: &Path, results: &Value) {
        std::fs::create_dir_all(folder).expect("a folder");
        std::fs::write(folder.join(RESULTS_FILE), results.to_string()).expect("written");
    }

    /// The name of the folder with the newest results of `cases`.
    fn last(root: &Path, cases: &[&str]) -> Option<String> {
        let earlier = EvalFolder::at(root).last("triage", cases.iter().copied())?;
        assert!(earlier.baseline().shares_a_case(cases.iter().copied()));
        let folder = earlier.file.parent()?.file_name()?;
        Some(folder.to_string_lossy().into_owned())
    }

    #[test]
    fn the_newest_is_the_one_that_began_last_whatever_its_folder_is_called() {
        let root = tempfile::tempdir().expect("a folder");
        save(&root.path().join("z"), &results(8, "m", &["a", "b"]));
        save(&root.path().join("a"), &results(10, "m", &["a"]));
        save(&root.path().join("m"), &results(9, "m", &["a"]));

        assert_eq!(last(root.path(), &["a", "new"]).as_deref(), Some("a"));
        assert_eq!(last(root.path(), &["b"]).as_deref(), Some("z"));
        assert_eq!(last(root.path(), &["new"]), None, "they share no case");
        assert_eq!(EvalFolder::at(root.path()).last("other", ["a"]), None);
    }

    #[test]
    fn what_is_no_measure_for_another_is_passed_over() {
        let root = tempfile::tempdir().expect("a folder");
        let at = |name: &str| root.path().join(name);
        save(&at("whole"), &results(8, "m", &["a"]));

        let mut stopped = results(9, "m", &["a"]);
        stopped["interrupted"] = json!(true);
        save(&at("stopped"), &stopped);
        let mut capped = results(10, "m", &["a"]);
        capped["cases"][0]["trials"][0]["error"] = json!({
            "class": "budget_exceeded", "exit_code": 10, "message": "the cap is reached",
        });
        save(&at("capped"), &capped);
        let mut later = results(11, "m", &["a"]);
        later["schemaVersion"] = json!(99);
        save(&at("later-layout"), &later);
        save(&at("foreign"), &json!({ "mine": true }));
        save(&at("begun/unfinished"), &results(12, "m", &["a"]));
        std::fs::write(at("a-file"), "").expect("written");

        assert_eq!(last(root.path(), &["a"]).as_deref(), Some("whole"));
        assert_eq!(last(&at("nowhere"), &["a"]), None);
    }

    #[test]
    fn the_folder_of_one_line_up_holds_no_evaluations_of_a_job() {
        let root = tempfile::tempdir().expect("a folder");
        save(&root.path().join("m"), &results(8, "m", &["a"]));
        assert!(last(root.path(), &["a"]).is_some());
        std::fs::write(root.path().join(LINEUP_FILE), "{}").expect("written");
        assert_eq!(last(root.path(), &["a"]), None);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_is_not_followed() {
        let root = tempfile::tempdir().expect("a folder");
        let elsewhere = tempfile::tempdir().expect("a folder");
        save(elsewhere.path(), &results(8, "m", &["a"]));
        let link = root.path().join("link");
        std::os::unix::fs::symlink(elsewhere.path(), link).expect("a link");
        assert_eq!(last(root.path(), &["a"]), None);
    }
}
