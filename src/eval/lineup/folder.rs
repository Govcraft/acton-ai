//! Where the files of a line-up go.
//!
//! ```text
//! eval/models/lineup.json            the models side by side
//!             <model>/results.json   what a single evaluation leaves
//!                     records/
//!             unfinished/            the same for a line-up that found a
//!                                    `lineup.json`, until it is complete
//! ```
//!
//! A `lineup.json` names the results beside it. So a line-up that finds one
//! works in `unfinished`, with all of its models, and takes its place only
//! once every model has its results. However it ends before that, the
//! earlier file and what it names stay as they are.

use std::io;
use std::path::{Path, PathBuf};

use super::LineupResults;
use crate::eval::place::{Kept, REPLACED, RESULTS_FILE, UNFINISHED};
use crate::eval::written::{clear, folders_in, written_in, Moved};
use crate::record::writer::write_whole;

pub(in crate::eval) const LINEUP_FILE: &str = "lineup.json";

/// The names in a line-up's folder that no model's folder can have.
pub(super) const TAKEN: [&str; 2] = [LINEUP_FILE, UNFINISHED];

/// The folder of one line-up.
#[derive(Debug, Clone)]
pub(super) struct Folder {
    /// The one the person named.
    out: PathBuf,
    /// Where it writes until it is done. The same one, unless that has a
    /// `lineup.json`.
    works_in: PathBuf,
}

impl Folder {
    /// Looks at what is in `out` and settles where the line-up works. Reads
    /// from the disk, so not for an actor's own thread.
    pub(super) fn look(out: PathBuf) -> Self {
        let works_in = if out.join(LINEUP_FILE).symlink_metadata().is_ok() {
            out.join(UNFINISHED)
        } else {
            out.clone()
        };
        Self { out, works_in }
    }

    /// The folder with results of an earlier line-up that this one leaves as
    /// they are: one that was killed while it took the place of another.
    pub(super) fn left_over(&self) -> Option<PathBuf> {
        let folder = self.out.join(UNFINISHED);
        if self.works_in == folder {
            return None;
        }
        let of_models = folders_in(&folder);
        let has_results = |model: &PathBuf| {
            let mut files = written_in(model).into_iter();
            files.any(|file| file.ends_with(RESULTS_FILE))
        };
        of_models.iter().any(has_results).then_some(folder)
    }

    /// Where the model with the folder `name` works.
    pub(super) fn of_model(&self, name: &str) -> PathBuf {
        self.works_in.join(name)
    }

    /// `file` as a `lineup.json` names it.
    pub(super) fn name_of(&self, file: &Path) -> Option<String> {
        let parts = file.strip_prefix(&self.works_in).ok()?.components();
        let parts: Vec<_> = parts
            .map(|part| part.as_os_str().to_string_lossy())
            .collect();
        Some(parts.join("/"))
    }

    /// Makes way for the first model: the file of an earlier line-up that
    /// was not finished goes, since its results are about to be replaced.
    pub(super) async fn begins(&self) {
        if self.works_in == self.out {
            return;
        }
        let file = self.works_in.join(LINEUP_FILE);
        match tokio::fs::remove_file(&file).await {
            Err(error) if error.kind() != io::ErrorKind::NotFound => {
                tracing::warn!(%error, file = %file.display(), "an old line-up stays");
            }
            _ => {}
        }
    }

    /// The `lineup.json` in the folder that the person named, when there is
    /// one.
    pub(super) fn earlier(&self) -> Option<PathBuf> {
        let file = self.out.join(LINEUP_FILE);
        file.symlink_metadata().is_ok().then_some(file)
    }

    /// Writes `results`, and says where they are. With the results of every
    /// model they take the place of what was there.
    pub(super) fn keep(
        &self,
        models: &[&str],
        results: &LineupResults,
        secrets: &[String],
    ) -> Kept {
        let part = || write(&self.works_in, results, secrets);
        if self.works_in == self.out || !results.not_finished.is_empty() {
            return Kept::of(part());
        }
        let mut moved = Moved::default();
        let placed = self
            .bring(models, &mut moved)
            .and_then(|()| write(&self.out, results, secrets));
        match placed {
            Ok(file) => {
                self.clear();
                Kept::of(Ok(file))
            }
            Err(why) => {
                let stayed = moved.undo();
                let why = format!(
                    "the results did not take the place of the earlier ones: {why}{stayed}"
                );
                Kept::elsewhere(why, part())
            }
        }
    }

    /// Moves what every model wrote to where a finished line-up has it, and
    /// what was there aside.
    ///
    /// The earlier `lineup.json` goes first and the new one is written last:
    /// a program that is killed in between leaves none, and not one that
    /// names results which are gone.
    fn bring(&self, models: &[&str], moved: &mut Moved) -> Result<(), String> {
        let aside = self.works_in.join(REPLACED);
        // Of a line-up that was killed here.
        clear_all(&aside);
        let mut step = |from: &Path, to: PathBuf| {
            moved
                .step(from, to)
                .map_err(|error| format!("'{}' could not be moved: {error}", from.display()))
        };
        if let Some(earlier) = self.earlier() {
            step(&earlier, aside.join(LINEUP_FILE))?;
        }
        for model in models {
            let (new, place) = (self.works_in.join(model), self.out.join(model));
            for file in written_in(&place) {
                let name = file.strip_prefix(&place).unwrap_or(&file);
                step(&file, aside.join(model).join(name))?;
            }
            // The results after their records.
            for file in written_in(&new).into_iter().rev() {
                let name = file.strip_prefix(&new).unwrap_or(&file);
                step(&file, place.join(name))?;
            }
        }
        Ok(())
    }

    /// Removes what the new results have replaced, and what line-ups before
    /// left unfinished.
    fn clear(&self) {
        clear_all(&self.works_in.join(REPLACED));
        clear_all(&self.works_in);
    }
}

/// Removes what a line-up wrote in `folder`, and `folder` when nothing else
/// is in it.
fn clear_all(folder: &Path) {
    // What a link leads to is not a line-up's.
    if !folder.symlink_metadata().is_ok_and(|about| about.is_dir()) {
        return;
    }
    let _ = std::fs::remove_file(folder.join(LINEUP_FILE));
    for model in folders_in(folder) {
        clear(&model);
    }
    let _ = std::fs::remove_dir(folder);
}

fn write(folder: &Path, results: &LineupResults, secrets: &[String]) -> Result<PathBuf, String> {
    let file = folder.join(LINEUP_FILE);
    write_whole(&file, "line-up", results, secrets).map_err(|error| error.to_string())?;
    Ok(file)
}
