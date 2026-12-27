//! Test cases made from recorded turns, and the checks they make.
//!
//! A turn that went wrong left a [record](crate::record). A [`Case`] made
//! from it holds what the turn was asked, what was said before it, and what
//! a right answer has to satisfy. It is one line of a dataset that
//! `acton-ai eval` runs, so the mistake is caught the next time.
//!
//! - [`Case::from_record`] makes a case from a turn's record and takes
//!   credentials out of it. What it left out or changed comes back beside
//!   the case, in [`MadeCase`].
//! - [`Said`] is one message before the turn. Tool calls made there are part
//!   of what the turn was sent, and [`EarlierCalls`] says what becomes of
//!   them.
//! - [`Expect`] is what an answer has to satisfy, and
//!   [`Expect::failures`] holds an answer against it.
//! - [`Dataset::parse`] reads a dataset, and [`Dataset::keep`] adds a case
//!   to one.
//! - [`suggest`] asks a model which check a case should make.
//! - [`Cases`] is the actor a front end asks for all of it, step by step:
//!   a check is proposed for a recorded turn, looked at and kept.
//!
//! Apart from [`suggest`] and [`Cases`], these are plain functions with no
//! actor behind them. What all of it finds is data: a front end says it in its own
//! words.
//!
//! ```
//! use acton_ai::case::{Case, CaseError, CaseOptions, Expect, Observed};
//! use acton_ai::record::RunRecord;
//! use serde_json::json;
//!
//! /// Makes a case of a turn that should have named the five days.
//! fn case_of(turn: &RunRecord) -> Result<String, CaseError> {
//!     let expect = Expect::from_json(&json!({ "contains": "5 days" }))?;
//!     let missed = expect.failures(&Observed::of(turn));
//!     println!("this turn misses {} of its checks", missed.len());
//!
//!     let made = Case::from_record(turn, CaseOptions::new().checking(expect))?;
//!     Ok(made.line())
//! }
//! ```

mod cases;
mod checks;
mod dataset;
mod error;
mod history;
mod made;
pub mod suggest;

pub use cases::{
    CaseKept, Cases, CasesConfig, CasesError, CasesErrorKind, CheckProposed, CheckRead, KeepCheck,
    KeepWritten, Kept, Proposal, ProposeCheck, ReadCheck, SkipCheck,
};
pub use checks::{CheckFailure, JsonDifference, JsonDifferenceKind, Observed};
pub use dataset::{Case, Dataset, Expect, KeptCase, Pattern, TakenId};
pub(crate) use error::size;
pub use error::{CaseError, CaseErrorKind};
pub(crate) use history::text_of;
pub use history::{Carried, Said, SaidCall, Speaker};
use made::{said_before, sent_first};
pub use made::{CaseOptions, CaseOrigin, EarlierCalls, MadeCase, MOST_IN_CALLS};
