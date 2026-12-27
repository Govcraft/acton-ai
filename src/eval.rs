//! What an evaluation found, and how it compares with an earlier one.
//!
//! `acton-ai eval` runs a job over a [dataset](crate::case::Dataset) and
//! writes `results.json`. This reads such a file, compares two of them and
//! holds one against a bar, so that any front end can show a run that is
//! over. Running one is still the command's.
//!
//! - [`EvalResults::read`] opens a run's results: every trial, the
//!   [`Summary`], and the [`Verdict`] it came to.
//! - [`Baseline::read`] opens an earlier run to compare with, and
//!   [`EvalResults::compared_with`] says which cases got better or worse.
//! - [`EvalResults::held_to`] holds a run against another [`Bar`].
//! - [`DatasetFile::read`] reads the cases, with the digest that tells two
//!   versions of a dataset apart.
//!
//! - [`Grader`] judges an answer that a case's own checks cannot, by a
//!   command or by a function of the program's.
//!
//! Apart from the grader, these are plain functions of finished trials. None
//! of them runs a model.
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

mod compare;
mod dataset;
mod error;
mod failure;
mod grader;
mod results;
mod stats;
#[cfg(test)]
mod tests;
mod verdict;

pub use compare::{Baseline, BaselineCase, CaseChange, Comparison};
pub use dataset::DatasetFile;
pub use error::{EvalError, EvalErrorKind, EvalFile};
pub(crate) use failure::held_against;
pub use failure::TrialFailure;
pub use grader::{Graded, Grader, GraderFailure, Judgement, COULD_NOT_JUDGE, USUAL_LIMIT};
pub(crate) use results::{by_case, RanAs, Scored};
pub use results::{
    CaseResult, DatasetInfo, EvalResults, Spread, Summary, TrialError, TrialResult, RESULTS_LAYOUT,
};
pub(crate) use verdict::percent;
pub use verdict::{Bar, Missed, Verdict};
