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
//! - [`Expect`] is what an answer has to satisfy, and
//!   [`Expect::failures`] holds an answer against it.
//! - [`Dataset::parse`] reads a dataset, and [`Dataset::keep`] adds a case
//!   to one.
//! - [`suggest`] asks a model which check a case should make.
//!
//! Apart from [`suggest`], these are plain functions with no actor behind
//! them. What all of it finds is data: a front end says it in its own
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

mod checks;
mod dataset;
mod error;
mod made;
pub mod suggest;

pub use checks::{CheckFailure, JsonDifference, JsonDifferenceKind, Observed};
pub use dataset::{Case, Dataset, Expect, KeptCase, Pattern, Said, Speaker, TakenId};
pub use error::{CaseError, CaseErrorKind};
pub(crate) use made::text_of;
use made::{said_before, sent_first};
pub use made::{CaseOptions, CaseOrigin, MadeCase};
