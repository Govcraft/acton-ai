//! Several candidates over the same dataset, side by side.
//!
//! What stands here is worked out from finished evaluations. It names no
//! winner by itself: the candidates stay in the order they were given, and
//! only a [`Pair`] that an exact test tells apart from chance says that one
//! is better.

use std::fmt;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::chance;
use super::error::{EvalError, EvalFile};
use super::results::{read_layout, CaseResult, DatasetInfo, EvalResults, Summary, TrialError};
use super::verdict::{excused, Missed};
use crate::types::{EvalId, LineupId};

/// The layout of `lineup.json` that this version writes and reads.
pub const LINEUP_LAYOUT: u32 = 1;

/// One evaluation and what it is called in a line-up.
#[derive(Debug, Clone, PartialEq)]
#[must_use]
pub struct LineupEntry {
    name: String,
    results: EvalResults,
    file: Option<String>,
}

impl LineupEntry {
    /// `results`, called `name`: the model's name, or what else tells it
    /// from the others.
    pub fn new(name: impl Into<String>, results: EvalResults) -> Self {
        Self {
            name: name.into(),
            results,
            file: None,
        }
    }

    /// Names the `results.json` they are in.
    pub fn saved_as(mut self, file: impl Into<String>) -> Self {
        self.file = Some(file.into());
        self
    }
}

/// Several evaluations side by side. This is `lineup.json`.
///
/// It holds no answers. Those are in each candidate's `results.json`.
///
/// ```no_run
/// use acton_ai::eval::{EvalResults, LineupEntry, LineupResults};
/// use std::path::Path;
///
/// fn main() -> Result<(), Box<dyn std::error::Error>> {
///     let mut entries = Vec::new();
///     for name in ["gemma", "luna"] {
///         let file = format!("eval/{name}/results.json");
///         let results = EvalResults::read(Path::new(&file))?;
///         entries.push(LineupEntry::new(name, results).saved_as(file));
///     }
///     let lineup = LineupResults::of(entries)?;
///     for pair in lineup.pairs.iter().filter(|pair| pair.is_shown()) {
///         println!("{} passes more often than {}", pair.better(), pair.worse());
///     }
///     Ok(())
/// }
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LineupResults {
    /// The layout of the file, [`LINEUP_LAYOUT`] when this version wrote it.
    #[serde(rename = "schemaVersion")]
    pub schema_version: u32,
    /// The line-up.
    pub id: LineupId,
    /// The version of acton-ai that put it together.
    pub acton_ai_version: String,
    /// The job every candidate ran.
    pub job: String,
    /// The dataset every candidate ran.
    pub dataset: DatasetInfo,
    /// How many times each case ran.
    pub trials_per_case: usize,
    /// The grader, when one judged the answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grader: Option<String>,
    /// The candidates that ran every trial, in the order they were given.
    pub finished: Vec<CandidateResults>,
    /// The others. They are compared with nothing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub not_finished: Vec<NotFinished>,
    /// Every two of the candidates that finished.
    pub pairs: Vec<Pair>,
}

/// A candidate that ran every trial.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CandidateResults {
    /// What it is called in the line-up.
    pub name: String,
    /// Its evaluation. Files written before version 0.45 name none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<EvalId>,
    /// The provider and model it was addressed to.
    pub provider: serde_json::Value,
    /// The sampling settings that were asked for.
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub sampling: serde_json::Value,
    /// Its `results.json`, when one is known. It serves as a
    /// [baseline](super::Baseline::read) as it is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// The whole in a few numbers.
    pub summary: Summary,
}

/// A candidate without a result. It has no pass rate here, because one over
/// a part of the trials reads like the others' and is not.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct NotFinished {
    /// What it is called in the line-up.
    pub name: String,
    /// The provider and model it was addressed to.
    pub provider: serde_json::Value,
    /// The sampling settings that were asked for.
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub sampling: serde_json::Value,
    /// How many of its trials were done.
    pub done: usize,
    /// How many there were to be.
    pub of: usize,
    /// Why it has no result.
    pub why: WhyNotFinished,
}

/// Why a candidate has no result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum WhyNotFinished {
    /// It was stopped before every trial was done.
    Stopped,
    /// A spending cap was reached first.
    Capped {
        /// The failure that named the cap.
        cap: String,
    },
    /// Every trial ran, and none says anything about the answers: the
    /// provider failed each time, or the grader could judge none.
    NothingJudged {
        /// What went wrong the first time.
        why: String,
    },
}

/// Two candidates, compared case by case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Pair {
    /// The [name](CandidateResults::name) of the one given first.
    pub one: String,
    /// The name of the other.
    pub other: String,
    /// The pass rate of `other` less that of `one`, from -1 to 1.
    pub change: f64,
    /// How often two equally good candidates would differ by as much or
    /// more, from 0 to 1.
    ///
    /// It is corrected for the number of pairs, by Holm's rule: among many
    /// pairs some differ by chance. Trials that failed at the provider or
    /// could not be judged count for the weaker candidate here, so an outage
    /// never shows that a model is worse.
    pub chance: f64,
}

impl Pair {
    /// Whether one is shown to be better: chance would make such a
    /// difference in at most 5 of 100 line-ups. `false` does not mean that
    /// the two are equally good.
    #[must_use]
    pub fn is_shown(&self) -> bool {
        chance::is_ruled_out(self.chance)
    }

    /// The one that passed more often. That is only what was seen, unless it
    /// [is shown](Self::is_shown).
    #[must_use]
    pub fn better(&self) -> &str {
        if self.change > 0.0 {
            &self.other
        } else {
            &self.one
        }
    }

    /// The one that is not the [better](Self::better).
    #[must_use]
    pub fn worse(&self) -> &str {
        if self.change > 0.0 {
            &self.one
        } else {
            &self.other
        }
    }
}

impl LineupResults {
    /// Sets evaluations of the same job over the same cases side by side.
    /// They need not have run at the same time.
    ///
    /// With some thousand cases each pair can take about a second to
    /// compute. In an actor or a task, call it through
    /// `tokio::task::spawn_blocking`.
    ///
    /// # Errors
    ///
    /// When there are none, when two have the same name, and when they
    /// differ in more than the model: [`LineupErrorKind`] says in what.
    pub fn of(entries: impl IntoIterator<Item = LineupEntry>) -> Result<Self, LineupError> {
        let entries: Vec<LineupEntry> = entries.into_iter().collect();
        let first = entries.first().ok_or(LineupErrorKind::Empty)?;
        for (at, entry) in entries.iter().enumerate() {
            if entries[..at].iter().any(|before| before.name == entry.name) {
                let name = entry.name.clone();
                return Err(LineupErrorKind::SameName { name }.into());
            }
            // One that was interrupted lacks cases, so the cases are looked at
            // against the first that has them all.
            let whole = entries.iter().find(|entry| !entry.results.interrupted);
            let differs = [Some(first), whole]
                .into_iter()
                .flatten()
                .find_map(|before| Some((before, differs(&before.results, &entry.results)?)));
            if let Some((before, what)) = differs {
                return Err(LineupErrorKind::NotAlike {
                    one: before.name.clone(),
                    other: entry.name.clone(),
                    what,
                }
                .into());
            }
        }

        let results = &first.results;
        let mut lineup = Self {
            schema_version: LINEUP_LAYOUT,
            id: LineupId::new(),
            acton_ai_version: env!("CARGO_PKG_VERSION").to_string(),
            job: results.job.clone(),
            dataset: results.dataset.clone(),
            trials_per_case: results.trials_per_case,
            grader: results.grader.clone(),
            finished: Vec::new(),
            not_finished: Vec::new(),
            pairs: Vec::new(),
        };
        let mut compared: Vec<(String, Vec<CaseResult>)> = Vec::new();
        for LineupEntry {
            name,
            results,
            file,
        } in entries
        {
            if let Some(why) = has_no_result(&results) {
                let refused = refused_at_a_cap(&results).count();
                lineup.not_finished.push(NotFinished {
                    name,
                    done: results.summary.trials.saturating_sub(refused),
                    of: planned(&results),
                    provider: results.provider,
                    sampling: results.sampling,
                    why,
                });
                continue;
            }
            compared.push((name.clone(), results.cases));
            lineup.finished.push(CandidateResults {
                name,
                id: results.id,
                provider: results.provider,
                sampling: results.sampling,
                file,
                summary: results.summary,
            });
        }
        lineup.pairs = in_pairs(&compared);
        Ok(lineup)
    }

    /// Reads a `lineup.json`.
    ///
    /// This reads the file on the calling thread. In an actor or a task,
    /// call it through `tokio::task::spawn_blocking`.
    ///
    /// # Errors
    ///
    /// When the file cannot be read, holds no line-up, or has
    /// [another layout](super::EvalErrorKind::OtherLayout).
    pub fn read(path: &Path) -> Result<Self, EvalError> {
        read_layout(EvalFile::Lineup, path)
    }

    /// The candidate that is shown to be better than every other one that
    /// finished. `None` when there is no such candidate, which is usual:
    /// two good ones are hard to tell apart.
    #[must_use]
    pub fn best(&self) -> Option<&CandidateResults> {
        let others = self.finished.len().checked_sub(1).filter(|it| *it > 0)?;
        self.finished.iter().find(|candidate| {
            let beaten = self
                .pairs
                .iter()
                .filter(|pair| pair.is_shown() && pair.better() == candidate.name);
            beaten.count() == others
        })
    }

    /// The fewest cases a dataset needs for any difference between this
    /// many candidates to be shown. With fewer, none is, whatever the
    /// answers. More trials of the same cases do not change that.
    #[must_use]
    pub fn cases_needed(candidates: usize) -> usize {
        chance::cases_needed(candidates * candidates.saturating_sub(1) / 2)
    }
}

/// How many trials there were to be.
const fn planned(results: &EvalResults) -> usize {
    results
        .dataset
        .cases
        .saturating_mul(results.trials_per_case)
}

/// What `one` and `other` differ in that a line-up cannot have.
fn differs(one: &EvalResults, other: &EvalResults) -> Option<LineupDiffers> {
    let ids = |results: &EvalResults| -> Vec<(String, usize)> {
        let cases = results.cases.iter();
        cases
            .map(|case| (case.id.clone(), case.trials.len()))
            .collect()
    };
    if one.job != other.job {
        Some(LineupDiffers::Job)
    } else if one.dataset.blake3 != other.dataset.blake3 {
        Some(LineupDiffers::Dataset)
    } else if one.trials_per_case != other.trials_per_case {
        Some(LineupDiffers::Trials)
    } else if one.grader != other.grader {
        Some(LineupDiffers::Grader)
    } else if !one.interrupted && !other.interrupted && ids(one) != ids(other) {
        // The same dataset, so one of the files is not as it was written.
        Some(LineupDiffers::Dataset)
    } else {
        None
    }
}

/// What the trials say that a spending cap refused. Only a file that a
/// version up to 0.44 wrote has any: its evaluation went on after the cap,
/// and nothing else in it says that those trials were never tried.
fn refused_at_a_cap(results: &EvalResults) -> impl Iterator<Item = &TrialError> {
    let trials = results.cases.iter().flat_map(|case| &case.trials);
    let errors = trials.filter_map(|trial| trial.error.as_ref());
    errors.filter(|error| error.is_of_a_cap())
}

/// Why `results` say nothing about their candidate, when they don't.
fn has_no_result(results: &EvalResults) -> Option<WhyNotFinished> {
    if results.interrupted {
        let mut reasons = results.verdict.reasons.iter();
        let cap = reasons.find_map(|reason| match reason {
            Missed::Capped { cap, .. } => Some(cap.clone()),
            _ => None,
        });
        return Some(
            cap.map_or(WhyNotFinished::Stopped, |cap| WhyNotFinished::Capped {
                cap,
            }),
        );
    }
    if let Some(refused) = refused_at_a_cap(results).next() {
        let cap = refused.message.clone();
        return Some(WhyNotFinished::Capped { cap });
    }
    let judged = results
        .cases
        .iter()
        .any(|case| excused(case) < case.trials.len());
    if judged {
        return None;
    }
    let mut trials = results.cases.iter().flat_map(|case| &case.trials);
    let why = trials.find_map(|trial| trial.error.as_ref());
    Some(WhyNotFinished::NothingJudged {
        why: why.map(|error| error.message.clone()).unwrap_or_default(),
    })
}

/// Compares every two of `candidates`, which have the same cases with
/// equally many trials.
fn in_pairs(candidates: &[(String, Vec<CaseResult>)]) -> Vec<Pair> {
    let mut pairs = Vec::new();
    for (at, (one, cases)) in candidates.iter().enumerate() {
        for (other, others) in &candidates[at + 1..] {
            let (change, chance) = between(cases, others);
            pairs.push(Pair {
                one: one.clone(),
                other: other.clone(),
                change,
                chance,
            });
        }
    }
    let chances: Vec<f64> = pairs.iter().map(|pair| pair.chance).collect();
    for (pair, chance) in pairs.iter_mut().zip(chance::among_all(&chances)) {
        pair.chance = chance;
    }
    pairs
}

/// How far `other` is from `one`, and how often chance does as much.
fn between(one: &[CaseResult], other: &[CaseResult]) -> (f64, f64) {
    let total = |cases: &[CaseResult], count: fn(&CaseResult) -> usize| -> usize {
        cases.iter().map(count).sum()
    };
    let trials = total(one, |case| case.trials.len()).max(1) as f64;
    let (passed_one, passed_other) = (total(one, |it| it.passed), total(other, |it| it.passed));
    let change = (passed_other as f64 - passed_one as f64) / trials;

    // The weaker one gets every trial that says nothing about its answers.
    // Should that turn the two around, nothing is shown.
    let (weaker, stronger) = if passed_other > passed_one {
        (one, other)
    } else {
        (other, one)
    };
    let at_best = |case: &CaseResult| case.passed + excused(case);
    if total(weaker, at_best) >= total(stronger, |it| it.passed) {
        return (change, 1.0);
    }
    let pairs: Vec<(usize, usize)> = weaker
        .iter()
        .zip(stronger)
        .map(|(weaker, stronger)| (at_best(weaker), stronger.passed))
        .collect();
    (change, chance::of_a_change_like(&pairs))
}

/// Why evaluations cannot be set side by side.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct LineupError {
    /// What is in the way.
    pub kind: LineupErrorKind,
}

/// What keeps evaluations from being set side by side.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum LineupErrorKind {
    /// There are none.
    Empty,
    /// Two have the same name.
    SameName {
        /// The name.
        name: String,
    },
    /// They differ in more than the model and its settings, so a difference
    /// in the answers would not be the model's.
    NotAlike {
        /// The name of the first.
        one: String,
        /// The name of the one that differs from it.
        other: String,
        /// In what.
        what: LineupDiffers,
    },
}

/// What has to be the same for every candidate and is not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum LineupDiffers {
    /// The job.
    Job,
    /// The cases.
    Dataset,
    /// How often each case ran.
    Trials,
    /// Who judged the answers.
    Grader,
}

impl From<LineupErrorKind> for LineupError {
    fn from(kind: LineupErrorKind) -> Self {
        Self { kind }
    }
}

impl fmt::Display for LineupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            LineupErrorKind::Empty => f.write_str("there is no evaluation to compare"),
            LineupErrorKind::SameName { name } => {
                write!(f, "two candidates are called '{name}'")
            }
            LineupErrorKind::NotAlike { one, other, what } => {
                let what = match what {
                    LineupDiffers::Job => "ran different jobs",
                    LineupDiffers::Dataset => "ran different cases",
                    LineupDiffers::Trials => "ran each case a different number of times",
                    LineupDiffers::Grader => "were judged by different graders",
                };
                write!(
                    f,
                    "'{one}' and '{other}' {what}, so they can't be set side by side"
                )
            }
        }
    }
}

impl std::error::Error for LineupError {}

#[cfg(test)]
mod tests;
