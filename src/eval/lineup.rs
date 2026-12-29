//! Several candidates over the same dataset, side by side.
//!
//! What stands here is worked out from finished evaluations. It names no
//! winner by itself: the candidates stay in the order they were given, and
//! only a [`Pair`] that an exact test tells apart from chance says that one
//! is better.

use std::fmt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::chance;
use super::error::{EvalError, EvalFile};
use super::results::{
    beside, read_layout, AnsweredTrials, CaseResult, DatasetInfo, EvalResults, Summary, TrialError,
};
use super::setup::EvaluationError;
use super::stats::{mean, TOLERANCE};
use super::verdict::Missed;
use crate::error::FailureClass;
use crate::types::{EvalId, LineupId};

mod actor;
mod folder;
mod lanes;
mod prepared;
mod setup;

pub use actor::{
    CandidateOver, CandidateSoFar, CandidateStarted, CandidateState, LineupOver, LineupSoFar,
    LineupStarted, ReadLineup, StartLineup, StopLineup,
};
pub(super) use folder::LINEUP_FILE;
pub use lanes::WhyInTurn;
pub use prepared::{CandidateFacts, Lineup, LineupUsage};
pub use setup::{Candidate, LineupNotice, LineupSetup};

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
    /// Its `results.json`, when one is known, as whoever set the line-up
    /// side by side [named it](LineupEntry::saved_as). It serves as a
    /// [baseline](super::Baseline::read) as it is. In the file that a
    /// [`Lineup`] writes it starts in that file's folder: see
    /// [`file_beside`](Self::file_beside).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// The whole in a few numbers.
    pub summary: Summary,
}

impl CandidateResults {
    /// Where its `results.json` lies, when `lineup_file` is the
    /// `lineup.json` that a [`Lineup`] wrote.
    ///
    /// `None` when none was kept, and when the name leads out of the
    /// line-up's folder: a file someone sent is not to choose what is
    /// opened.
    #[must_use]
    pub fn file_beside(&self, lineup_file: &Path) -> Option<PathBuf> {
        beside(lineup_file, self.file.as_ref()?)
    }
}

impl CandidateResults {
    /// Who answered in the place of this candidate, as
    /// [`EvalResults::stand_ins`] has it.
    #[must_use]
    pub fn stand_ins(&self) -> Vec<AnsweredTrials> {
        AnsweredTrials::of_others(&self.summary.answered_by, &self.provider)
    }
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
    /// provider failed each time, say, or the grader could judge none.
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
    /// The pass rate of `other` less that of `one`, from -1 to 1, over the
    /// [`shared_cases`](Self::shared_cases) and the trials that could be
    /// judged. So it can differ from what the two
    /// [rates](Summary::rate_of_judged) say, each of which is over the cases
    /// of its own candidate.
    pub change: f64,
    /// How many cases both have a judged answer for. The others say nothing
    /// about which of the two is better.
    #[serde(default)]
    pub shared_cases: usize,
    /// How often two equally good candidates would differ by as much or
    /// more, from 0 to 1.
    ///
    /// It is corrected for the number of pairs, by Holm's rule: among many
    /// pairs some differ by chance. Trials that
    /// [could not be judged](super::TrialOutcome::NotJudged) count for the
    /// weaker candidate here, so an outage never shows that a model is worse.
    pub chance: f64,
    /// What `chance` would be at the least, had those trials been judged: it
    /// counts them for the better candidate. Absent when all were judged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chance_once_judged: Option<f64>,
}

impl Pair {
    /// Whether one is shown to be better: chance would make such a
    /// difference in at most 5 of 100 line-ups. `false` does not mean that
    /// the two are equally good.
    #[must_use]
    pub fn is_shown(&self) -> bool {
        chance::is_ruled_out(self.chance)
    }

    /// Whether the two may be [shown](Self::is_shown) to differ once the
    /// trials that could not be judged are: the others don't show it, and
    /// these could. It is worth running those again then. `false` when more
    /// cases are what it takes.
    #[must_use]
    pub fn may_be_shown_once_judged(&self) -> bool {
        !self.is_shown() && self.chance_once_judged.is_some_and(chance::is_ruled_out)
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

        let like = first.results.clone();
        Ok(Self::side_by_side(LineupId::new(), &like, entries))
    }

    /// The same for entries that are known to be alike: each is of the job,
    /// the cases and the grader that `results` name.
    fn side_by_side(id: LineupId, results: &EvalResults, entries: Vec<LineupEntry>) -> Self {
        let mut lineup = Self {
            schema_version: LINEUP_LAYOUT,
            id,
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
            let summary = results.summary.with_judged(&results.cases);
            compared.push((name.clone(), results.cases));
            lineup.finished.push(CandidateResults {
                name,
                id: results.id,
                provider: results.provider,
                sampling: results.sampling,
                file,
                summary,
            });
        }
        lineup.pairs = in_pairs(&compared);
        lineup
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
    let judged = results.cases.iter().any(|case| case.answers().judged > 0);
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
            let between = Between::of(cases, others);
            pairs.push(Pair {
                one: one.clone(),
                other: other.clone(),
                change: between.change,
                shared_cases: between.shared_cases,
                chance: between.chance,
                chance_once_judged: between.chance_once_judged,
            });
        }
    }
    let chances: Vec<f64> = pairs.iter().map(|pair| pair.chance).collect();
    let once_judged = pairs
        .iter()
        .map(|pair| pair.chance_once_judged.unwrap_or(pair.chance));
    let once_judged = chance::among_all(&once_judged.collect::<Vec<_>>());
    let among_all = chance::among_all(&chances).into_iter().zip(once_judged);
    for (pair, (chance, once_judged)) in pairs.iter_mut().zip(among_all) {
        pair.chance = chance;
        pair.chance_once_judged = pair.chance_once_judged.map(|_| once_judged);
    }
    pairs
}

/// How far one candidate is from another, before the other pairs are looked
/// at.
struct Between {
    change: f64,
    shared_cases: usize,
    chance: f64,
    chance_once_judged: Option<f64>,
}

impl Between {
    /// How far `other` is from `one`, and how often chance does as much.
    fn of(one: &[CaseResult], other: &[CaseResult]) -> Self {
        // A case that only one has an answer for is left out: a model that
        // was down for the hard cases would look better than it is.
        let shared: Vec<f64> = one
            .iter()
            .zip(other)
            .filter_map(|(one, other)| Some(other.judged_rate()? - one.judged_rate()?))
            .collect();
        let change = Some(mean(&shared)).filter(|change| change.abs() > TOLERANCE);
        let change = change.unwrap_or_default();
        let not_judged = |cases: &[CaseResult]| cases.iter().any(|it| it.answers().not_judged > 0);
        let (weaker, stronger) = if change > 0.0 {
            (one, other)
        } else {
            (other, one)
        };
        let once_judged = || {
            let ahead = chance_that(stronger, passed_at_best, weaker, passed);
            if change == 0.0 {
                // Either could be the better one.
                ahead.min(chance_that(weaker, passed_at_best, stronger, passed))
            } else {
                ahead
            }
        };
        Self {
            change,
            shared_cases: shared.len(),
            chance: chance_that(stronger, passed, weaker, passed_at_best),
            chance_once_judged: (not_judged(one) || not_judged(other)).then(once_judged),
        }
    }
}

/// How many trials of `case` passed.
const fn passed(case: &CaseResult) -> usize {
    case.passed
}

/// How many would have, had every trial that says nothing about its answer.
fn passed_at_best(case: &CaseResult) -> usize {
    case.passed + case.answers().not_judged
}

/// How often two equally good candidates would differ by as much as
/// `stronger` is ahead of `weaker`, each with its passes counted in its own
/// way. 1 when it is not ahead, counted so: then nothing is shown.
fn chance_that(
    stronger: &[CaseResult],
    of_stronger: fn(&CaseResult) -> usize,
    weaker: &[CaseResult],
    of_weaker: fn(&CaseResult) -> usize,
) -> f64 {
    let pairs: Vec<(usize, usize)> = weaker
        .iter()
        .zip(stronger)
        .map(|(weaker, stronger)| (of_weaker(weaker), of_stronger(stronger)))
        .collect();
    let (behind, ahead) = pairs
        .iter()
        .fold((0, 0), |(behind, ahead), (weaker, stronger)| {
            (behind + weaker, ahead + stronger)
        });
    if behind >= ahead {
        return 1.0;
    }
    chance::of_a_change_like(&pairs)
}

/// Why evaluations cannot be set side by side, or a line-up not be run.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct LineupError {
    /// What is in the way.
    pub kind: LineupErrorKind,
    /// The folder with copies of the files, when it could not be removed
    /// after it.
    pub copies_left: Option<PathBuf>,
}

/// What is in the way of a line-up.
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
    /// Two would ask the same model with the same settings.
    SameCandidate {
        /// The name of the first.
        one: String,
        /// The name of the other.
        other: String,
    },
    /// What is asked of all of them cannot work.
    Setup(Box<EvaluationError>),
    /// One of them cannot run. No model was asked anything.
    Candidate {
        /// Its name.
        name: String,
        /// Why it cannot.
        why: Box<EvaluationError>,
    },
    /// The job can change files and its workspace is in no git repository,
    /// so there is no copy of it for each trial. In one folder a trial
    /// would find the work of the one before it already done.
    NotInGit {
        /// The workspace.
        workspace: PathBuf,
    },
    /// The job can change files, and git ignores its workspace or finds no
    /// file in it, so a copy of the repository would be without it.
    LeftOutByGit {
        /// The workspace.
        workspace: PathBuf,
    },
    /// The files could not be copied.
    NoCopy {
        /// Why.
        why: String,
    },
    /// It was started before. Another run is another [`Lineup`].
    StartedAlready,
    /// It has stopped, or its runtime is stopping.
    Stopped,
}

impl LineupError {
    /// What kind of failure this is.
    #[must_use]
    pub fn class(&self) -> FailureClass {
        match &self.kind {
            LineupErrorKind::Setup(why) | LineupErrorKind::Candidate { why, .. } => why.class(),
            _ => FailureClass::Configuration,
        }
    }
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
        Self {
            kind,
            copies_left: None,
        }
    }
}

impl fmt::Display for LineupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.kind.fmt(f)?;
        if let Some(folder) = &self.copies_left {
            write!(
                f,
                "; the copies of the files in '{}' could not be removed",
                folder.display()
            )?;
        }
        Ok(())
    }
}

impl fmt::Display for LineupErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("there is no evaluation to compare"),
            Self::SameName { name } => {
                write!(f, "two models are called '{name}'")
            }
            Self::NotAlike { one, other, what } => {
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
            Self::SameCandidate { one, other } => write!(
                f,
                "'{one}' and '{other}' ask the same model with the same settings"
            ),
            Self::Setup(why) => why.fmt(f),
            Self::Candidate { name, why } => write!(f, "'{name}' can't run: {why}"),
            Self::NotInGit { workspace } => write!(
                f,
                "the job can change files, so each trial needs a copy of them, and '{}' is \
                 not in a git repository, which a copy is made from. A job whose tools only read \
                 needs none",
                workspace.display()
            ),
            Self::LeftOutByGit { workspace } => write!(
                f,
                "the job can change files, so each trial needs a copy of them, and git \
                 ignores '{}' or has no file in it, so a copy would be without it. A job whose tools \
                 only read needs none",
                workspace.display()
            ),
            Self::NoCopy { why } => write!(f, "the files could not be copied: {why}"),
            Self::StartedAlready => f.write_str("the line-up was started before"),
            Self::Stopped => f.write_str("the line-up has stopped"),
        }
    }
}

impl std::error::Error for LineupError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match &self.kind {
            LineupErrorKind::Setup(why) | LineupErrorKind::Candidate { why, .. } => {
                Some(why.as_ref())
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests;
