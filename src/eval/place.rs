//! Where the files of an evaluation go, and what must not be lost there.
//!
//! ```text
//! eval/main/results.json              every trial, or a part of them when
//!                                     nothing complete was there before
//!           records/                  one record for each trial
//!           unfinished/results.json   a part of the trials, beside complete
//!                      records/       results that were there before
//! ```
//!
//! Nobody knows at the start how an evaluation will end. So one that finds
//! complete results works in `unfinished`, and takes their place only once
//! every trial is done. However it ends before that, killed or out of money,
//! the results that were there stay whole, and so do their records.

use std::io;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use super::results::EvalResults;
use super::trial::RECORDS_DIR;
use crate::record::writer::write_whole;

pub(super) const RESULTS_FILE: &str = "results.json";
const UNFINISHED: &str = "unfinished";

/// The folder of one evaluation.
#[derive(Debug, Clone)]
pub(super) struct Place {
    /// The one the person named.
    out: PathBuf,
    /// Where it writes until it is done. The same one, unless that holds
    /// complete results.
    works_in: PathBuf,
}

impl Place {
    /// Looks at what is in `out` and settles where the evaluation writes.
    /// Reads a file, so not for an actor's own thread.
    pub(super) fn look(out: PathBuf) -> Self {
        let works_in = if holds_a_whole(&out.join(RESULTS_FILE)) {
            out.join(UNFINISHED)
        } else {
            out.clone()
        };
        Self { out, works_in }
    }

    /// The folder the person named.
    pub(super) fn folder(&self) -> PathBuf {
        self.out.clone()
    }

    /// Where the record called `name` in the results is written.
    pub(super) fn record_file(&self, name: &str) -> PathBuf {
        self.works_in.join(name)
    }

    /// The results that the evaluation found in its folder.
    pub(super) fn earlier(&self) -> PathBuf {
        self.out.join(RESULTS_FILE)
    }

    /// Writes the results of every trial in the place of what was there, and
    /// says where they are.
    pub(super) fn keep_whole(
        &self,
        results: &EvalResults,
        secrets: &[String],
    ) -> Result<PathBuf, String> {
        if self.works_in != self.out {
            self.bring_records(results)
                .map_err(|error| format!("the records were not moved into place: {error}"))?;
        }
        let file = write(&self.out, results, secrets)?;
        if self.works_in != self.out {
            // Of an earlier evaluation, whose records these have replaced.
            let _ = std::fs::remove_file(self.works_in.join(RESULTS_FILE));
            // Only when nothing else is left in them.
            let _ = std::fs::remove_dir(self.works_in.join(RECORDS_DIR));
            let _ = std::fs::remove_dir(&self.works_in);
        }
        Ok(file)
    }

    /// Writes the results of a part of the trials, and says where they are.
    pub(super) fn keep_part(
        &self,
        results: &EvalResults,
        secrets: &[String],
    ) -> Result<PathBuf, String> {
        write(&self.works_in, results, secrets)
    }

    /// Moves the records that `results` name to where they name them.
    fn bring_records(&self, results: &EvalResults) -> io::Result<()> {
        let trials = results.cases.iter().flat_map(|case| &case.trials);
        for name in trials.filter_map(|trial| trial.record.as_ref()) {
            std::fs::rename(self.works_in.join(name), self.out.join(name))?;
        }
        Ok(())
    }
}

fn write(folder: &Path, results: &EvalResults, secrets: &[String]) -> Result<PathBuf, String> {
    let file = folder.join(RESULTS_FILE);
    write_whole(&file, "results", results, secrets).map_err(|error| error.to_string())?;
    Ok(file)
}

/// Whether `file` is there and is not known to hold a part only. What can't
/// be read is somebody's all the same.
fn holds_a_whole(file: &Path) -> bool {
    #[derive(Deserialize)]
    struct Part {
        #[serde(default)]
        interrupted: bool,
    }
    if file.symlink_metadata().is_err() {
        return false;
    }
    let read = std::fs::read(file).ok();
    let part = read.and_then(|text| serde_json::from_slice::<Part>(&text).ok());
    !part.is_some_and(|part| part.interrupted)
}
