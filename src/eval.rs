//! Running a job over a dataset, and comparing what came of it with an
//! earlier run.
//!
//! This is what `acton-ai eval` does, for any program. An [`Evaluation`]
//! gives each case of a [dataset](crate::case::Dataset) to a
//! [`Job`](crate::job::Job), checks the answers and holds the pass rate
//! against a [`Bar`]. Its results are the `results.json` that the command
//! writes.
//!
//! - [`EvalSetup`] says which cases run, how often, how many at once, what
//!   they are held to and where the files go.
//! - [`Evaluation::run`] waits for the end. An actor sends
//!   [`StartEvaluation`] and hears [`TrialStarted`], [`TrialFinished`] and
//!   one [`EvaluationOver`]. [`StopEvaluation`] ends it early.
//! - [`EvalResults::read`] opens a run's results: every trial, the
//!   [`Summary`], and the [`Verdict`] it came to.
//! - [`Baseline::read`] opens an earlier run to compare with, and
//!   [`EvalResults::compared_with`] says which cases got better or worse.
//! - [`EvalFolder`] finds the newest results of a job or of one model in a
//!   folder with many evaluations.
//! - [`EvalResults::held_to`] holds a run against another [`Bar`].
//! - [`DatasetFile::read`] reads the cases, with the digest that tells two
//!   versions of a dataset apart.
//! - [`Grader`] judges an answer that a case's own checks cannot, by a
//!   command or by a function of the program's.
//! - [`Lineup`] runs one dataset over several models, and
//!   [`LineupResults`] sets finished evaluations side by side.
//!
//! Reading, comparing and holding against a bar are plain functions of
//! finished trials. None of them runs a model.
//!
//! ```no_run
//! use acton_ai::eval::{Bar, Baseline, EvalError, EvalResults};
//! use std::path::Path;
//!
//! fn look() -> Result<(), EvalError> {
//!     let main = Baseline::read(Path::new("eval/main/results.json"))?;
//!     let candidate = EvalResults::read(Path::new("eval/candidate/results.json"))?;
//!
//!     if let Some(comparison) = candidate.compared_with(&main) {
//!         for case in &comparison.regressed {
//!             println!("{}: {} then, {} now", case.id, case.baseline, case.now);
//!         }
//!     }
//!     let verdict = candidate.held_to(Bar::default().max_drop(0.05), Some(&main));
//!     for reason in &verdict.reasons {
//!         println!("{reason}");
//!     }
//!     Ok(())
//! }
//! ```

mod chance;
mod compare;
mod copies;
mod dataset;
mod earlier;
mod error;
mod evaluation;
mod failure;
mod grader;
mod lineup;
mod place;
mod results;
mod room;
mod running;
mod setup;
mod stats;
#[cfg(test)]
mod tests;
mod trial;
mod verdict;
mod waiting;
mod written;

pub use compare::{Baseline, BaselineCase, CaseChange, Comparison, CountedChange};
pub use dataset::DatasetFile;
pub use earlier::{EarlierResults, EvalFolder};
pub use error::{EvalError, EvalErrorKind, EvalFile};
pub use evaluation::{Evaluation, EvaluationUsage};
pub use failure::TrialFailure;
pub(crate) use grader::{says, Says};
pub use grader::{Graded, Grader, GraderFailure, Judgement, COULD_NOT_JUDGE, USUAL_LIMIT};
pub use lineup::{
    Candidate, CandidateFacts, CandidateOver, CandidateResults, CandidateSoFar, CandidateStarted,
    CandidateState, Lineup, LineupDiffers, LineupEntry, LineupError, LineupErrorKind, LineupNotice,
    LineupOver, LineupResults, LineupSetup, LineupSoFar, LineupStarted, LineupUsage, NotFinished,
    Pair, ReadLineup, StartLineup, StopLineup, WhyInTurn, WhyNotFinished, LINEUP_LAYOUT,
};
pub use results::{
    AnsweredTrials, Answers, CaseResult, DatasetInfo, EvalResults, RateInterval, Spread, Summary,
    TrialError, TrialOutcome, TrialResult, RESULTS_LAYOUT,
};
pub use running::{
    EvaluationEnding, EvaluationOver, EvaluationSoFar, EvaluationStarted, EvaluationWaits,
    ReadEvaluation, StartEvaluation, StopEvaluation, TrialFinished, TrialPutBack, TrialStarted,
    TrialUnanswered,
};
pub use setup::{EvalNotice, EvalSetup, EvaluationError, EvaluationErrorKind};
pub(crate) use verdict::percent;
pub use verdict::{Bar, Missed, Verdict};
