//! Why an answer did not pass, and which of that is not the answer's doing.

use std::fmt;

use serde::{Deserialize, Serialize};

use super::grader::{Graded, Grader, GraderFailure, Judgement};
use super::results::{CaseResult, TrialError, TrialResult};
use crate::case::{CheckFailure, Observed};

/// The [`kind`](TrialError::kind) of a trial that the grader could not
/// judge.
pub(super) const GRADER: &str = "grader";

/// One reason why a trial's answer did not pass.
///
/// Its `Display` is the sentence `results.json` holds. Read back from a
/// file, a reason is [that sentence](Self::Said).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(into = "String", from = "String")]
#[non_exhaustive]
pub enum TrialFailure {
    /// It does not meet a check of its case.
    Check(CheckFailure),
    /// The grader did not pass it.
    Grader(GraderFailure),
    /// The grader could not judge it either, and this is why.
    NotJudged(String),
    /// A reason read from a file, as it was written there.
    Said(String),
}

impl fmt::Display for TrialFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Check(failure) => write!(f, "{failure}"),
            Self::Grader(failure) => write!(f, "{failure}"),
            Self::NotJudged(said) | Self::Said(said) => f.write_str(said),
        }
    }
}

impl From<TrialFailure> for String {
    fn from(failure: TrialFailure) -> Self {
        failure.to_string()
    }
}

impl From<String> for TrialFailure {
    fn from(said: String) -> Self {
        Self::Said(said)
    }
}

/// Holds an answer against its case's checks, and then against `grader`.
/// `Err` says why it could not be judged.
///
/// An answer that already misses a check is wrong, whatever becomes of its
/// grader.
pub(crate) async fn held_against(
    graded: Graded,
    seen: &Observed<'_>,
    grader: Option<&Grader>,
) -> Result<Vec<TrialFailure>, TrialError> {
    let checks = graded.case.expect.failures(seen);
    let mut failures: Vec<_> = checks.into_iter().map(TrialFailure::Check).collect();
    let Some(grader) = grader else {
        return Ok(failures);
    };
    match grader.judge(graded).await {
        Judgement::Passed => {}
        Judgement::Failed(failure) => failures.push(TrialFailure::Grader(failure)),
        Judgement::CouldNotJudge(why) if failures.is_empty() => return Err(not_judged(why)),
        Judgement::CouldNotJudge(why) => failures.push(TrialFailure::NotJudged(why)),
    }
    Ok(failures)
}

fn not_judged(message: String) -> TrialError {
    TrialError {
        kind: GRADER.to_string(),
        message,
        waits: 0,
    }
}

/// `cases`, with a grader that is broken told apart from wrong answers.
///
/// A shell's "no such command" can be the answer's doing, when the grader
/// runs what the model wrote, and so can a panic, when it takes the answer
/// apart. When the grader broke so on every answer there was, it is the
/// grader that is broken.
pub(super) fn without_a_broken_grader(mut cases: Vec<CaseResult>) -> Vec<CaseResult> {
    let mut answered = cases
        .iter()
        .flat_map(|case| &case.trials)
        .filter(|trial| trial.answer.is_some())
        .peekable();
    let broken = answered.peek().is_some()
        && answered.all(|trial| {
            trial
                .failures
                .iter()
                .any(|failure| if_broken(failure).is_some())
        });
    if broken {
        for trial in cases.iter_mut().flat_map(|case| &mut case.trials) {
            excuse(trial);
        }
    }
    cases
}

/// What broke the grader, when this says that it may be broken.
fn if_broken(failure: &TrialFailure) -> Option<String> {
    match failure {
        TrialFailure::Grader(failure) => failure.if_it_is_broken(),
        _ => None,
    }
}

/// Turns a trial that only a broken grader failed into one that was not
/// judged.
fn excuse(trial: &mut TrialResult) {
    if let [failure] = trial.failures.as_slice() {
        if let Some(why) = if_broken(failure) {
            trial.error = Some(not_judged(why));
            trial.failures.clear();
        }
    }
}
