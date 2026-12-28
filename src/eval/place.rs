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
/// Where the earlier records wait, in `unfinished`, while the new ones are
/// moved into their place.
const REPLACED: &str = "replaced";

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
    ///
    /// When they can't take that place, what was there stays as it was and
    /// they are written where the evaluation worked: every trial was paid
    /// for.
    pub(super) fn keep_whole(&self, results: &EvalResults, secrets: &[String]) -> Kept {
        if self.works_in == self.out {
            return Kept::of(write(&self.out, results, secrets));
        }
        let mut moved = Moved::default();
        let placed = self
            .bring_records(results, &mut moved)
            .and_then(|()| write(&self.out, results, secrets));
        let why = match placed {
            Ok(file) => {
                self.clear(&moved);
                return Kept::of(Ok(file));
            }
            Err(why) => why,
        };
        let mut why = format!("the results did not take the place of the earlier ones: {why}");
        for (from, to, error) in moved.undo() {
            why.push_str(&format!(
                ". '{}' belongs in '{}' and could not be moved back: {error}",
                from.display(),
                to.display()
            ));
        }
        let kept = Kept::of(self.keep_part(results, secrets));
        match (&kept.file, &kept.not_written) {
            (Some(file), _) => why.push_str(&format!(". They are in '{}'", file.display())),
            (None, neither) => why.push_str(&format!(
                ". They were not written elsewhere either: {}",
                neither.as_deref().unwrap_or_default()
            )),
        }
        Kept {
            not_written: Some(why),
            ..kept
        }
    }

    /// Writes the results of a part of the trials, and says where they are.
    pub(super) fn keep_part(
        &self,
        results: &EvalResults,
        secrets: &[String],
    ) -> Result<PathBuf, String> {
        write(&self.works_in, results, secrets)
    }

    /// Moves the records that `results` name to where they name them, and
    /// those of the earlier results aside. `moved` lists every step.
    fn bring_records(&self, results: &EvalResults, moved: &mut Moved) -> Result<(), String> {
        let aside = self.works_in.join(REPLACED);
        let trials = results.cases.iter().flat_map(|case| &case.trials);
        for name in trials.filter_map(|trial| trial.record.as_ref()) {
            let (new, place) = (self.works_in.join(name), self.out.join(name));
            let failed =
                |error: io::Error| format!("'{}' could not be replaced: {error}", place.display());
            if place.symlink_metadata().is_ok() {
                let earlier = aside.join(name);
                if let Some(folder) = earlier.parent() {
                    std::fs::create_dir_all(folder).map_err(failed)?;
                }
                moved.step(&place, earlier).map_err(failed)?;
            }
            moved.step(&new, place.clone()).map_err(failed)?;
        }
        Ok(())
    }

    /// Removes what the new results have replaced, and the folders that this
    /// leaves empty.
    fn clear(&self, moved: &Moved) {
        let aside = self.works_in.join(REPLACED);
        for (_, now) in &moved.steps {
            if now.starts_with(&aside) {
                let _ = std::fs::remove_file(now);
            }
        }
        // Of an earlier evaluation, whose records these have replaced.
        let _ = std::fs::remove_file(self.works_in.join(RESULTS_FILE));
        for folder in [
            aside.join(RECORDS_DIR),
            aside,
            self.works_in.join(RECORDS_DIR),
            self.works_in.clone(),
        ] {
            // Only when nothing else is left in it.
            let _ = std::fs::remove_dir(folder);
        }
    }
}

/// What became of the results.
#[derive(Debug)]
pub(super) struct Kept {
    /// Where they are.
    pub(super) file: Option<PathBuf>,
    /// Why they are not where they were to be.
    pub(super) not_written: Option<String>,
}

impl Kept {
    pub(super) fn of(written: Result<PathBuf, String>) -> Self {
        match written {
            Ok(file) => Self {
                file: Some(file),
                not_written: None,
            },
            Err(why) => Self {
                file: None,
                not_written: Some(why),
            },
        }
    }
}

/// The files that were moved, each from where to where, in order.
#[derive(Debug, Default)]
struct Moved {
    steps: Vec<(PathBuf, PathBuf)>,
}

impl Moved {
    fn step(&mut self, from: &Path, to: PathBuf) -> io::Result<()> {
        std::fs::rename(from, &to)?;
        self.steps.push((from.to_path_buf(), to));
        Ok(())
    }

    /// Moves every file back, the last one first. Returns those that stayed:
    /// where each is, where it belongs, and why.
    fn undo(self) -> Vec<(PathBuf, PathBuf, io::Error)> {
        let back = self.steps.into_iter().rev();
        back.filter_map(|(from, to)| {
            let error = std::fs::rename(&to, &from).err()?;
            Some((to, from, error))
        })
        .collect()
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
