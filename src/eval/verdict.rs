//! Whether an evaluation met the bar it was held to.

use std::fmt;

use serde::{Deserialize, Serialize};

use super::compare::{Baseline, Comparison};
use super::failure::GRADER;
use super::results::{rate, CaseResult, DatasetInfo, Summary, TrialError};
use super::stats::TOLERANCE;

/// The [`kind`](super::TrialError::kind) of a trial whose provider failed.
const PROVIDER: &str = "provider";

/// The bar an evaluation has to meet. The default asks for nothing.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub struct Bar {
    /// The lowest pass rate that passes, from 0 to 1, when there is one.
    pub fail_under: Option<f64>,
    /// How far the pass rate may fall from the baseline, from 0 to 1. Holds
    /// only when there is a baseline.
    pub max_drop: f64,
}

impl Bar {
    /// Every trial has to pass.
    #[must_use]
    pub fn every_trial() -> Self {
        Self::default().fail_under(1.0)
    }

    /// With `rate` as the lowest pass rate that passes.
    #[must_use]
    pub fn fail_under(mut self, rate: f64) -> Self {
        self.fail_under = Some(rate);
        self
    }

    /// With a fall of `rate` from the baseline allowed: 0.05 is five points.
    #[must_use]
    pub fn max_drop(mut self, rate: f64) -> Self {
        self.max_drop = rate;
        self
    }
}

/// Whether the bar was met, and each way it was not.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Verdict {
    /// Whether it was met.
    pub passed: bool,
    /// Set when the bar was missed and the trials that the provider failed
    /// or the grader could not judge can account for all of it: had they
    /// passed, the bar would have been met. The run then shows an outage or
    /// a broken grader, not worse answers. Also set when the evaluation was
    /// interrupted, unless a spending cap ended it and the trials that
    /// finished had put the bar out of reach.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub undecided: bool,
    /// Why it was not met. What settles it comes first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<Missed>,
}

/// One way an evaluation missed its bar, or why that settles nothing.
///
/// Its `Display` is the sentence `results.json` holds. Read back from a
/// file, a reason is [that sentence](Self::Said).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(into = "String", from = "String")]
#[non_exhaustive]
pub enum Missed {
    /// The pass rate is under the floor.
    UnderFloor {
        /// The pass rate, from 0 to 1.
        rate: f64,
        /// The lowest that passes.
        floor: f64,
    },
    /// The pass rate fell further from the baseline than allowed. Both
    /// rates are over the cases the two runs share.
    Fell {
        /// The earlier run's rate, from 0 to 1.
        from: f64,
        /// This run's rate.
        to: f64,
        /// The largest fall that passes.
        allowed: f64,
    },
    /// These trials say nothing about the answers, and had they passed the
    /// bar would have been met.
    NotTheAnswers {
        /// How many failed at the provider.
        provider: usize,
        /// How many the grader could not judge.
        grader: usize,
    },
    /// A person ended the evaluation before every trial was done, so there
    /// is no saying whether the bar would have been met.
    Interrupted {
        /// How many trials had finished.
        done: usize,
        /// How many there were to be.
        planned: usize,
    },
    /// A spending cap was reached before every trial was done.
    Capped {
        /// How many trials had finished.
        done: usize,
        /// How many there were to be.
        planned: usize,
        /// The failure that named the cap.
        cap: String,
    },
    /// The bar would have been missed whatever the trials that never ran, or
    /// say nothing about the answers, had come to.
    EvenAtBest(Box<Missed>),
    /// A reason read from a file, as it was written there.
    Said(String),
}

impl fmt::Display for Missed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            // The highest floor there is, asked for or not.
            Self::UnderFloor { rate, floor } if *floor >= 1.0 => write!(
                f,
                "the pass rate is {}, and every trial has to pass",
                percent(*rate)
            ),
            Self::UnderFloor { rate, floor } => write!(
                f,
                "the pass rate is {}, under the {} asked for",
                percent(*rate),
                percent(*floor)
            ),
            Self::Fell { from, to, allowed } => write!(
                f,
                "the pass rate fell {} from the baseline ({} to {}), more than the {} allowed",
                points(from - to),
                percent(*from),
                percent(*to),
                points(*allowed)
            ),
            Self::NotTheAnswers { provider, grader } => {
                if *provider > 0 {
                    write!(f, "{provider} of the trials failed at the provider, and ")?;
                }
                if *grader > 0 {
                    write!(f, "the grader could not judge {grader} of the trials, and ")?;
                }
                f.write_str(
                    "had they passed the bar would have been met, so this run does not show \
                     worse answers",
                )
            }
            Self::Interrupted { done, planned } => {
                write!(f, "it was stopped with {done} of {planned} trials finished")
            }
            Self::Capped { done, planned, cap } => write!(
                f,
                "a spending cap was reached with {done} of {planned} trials finished: {cap}"
            ),
            Self::EvenAtBest(missed) => {
                write!(f, "with every other trial counted as passed, {missed}")
            }
            Self::Said(reason) => f.write_str(reason),
        }
    }
}

impl From<Missed> for String {
    fn from(missed: Missed) -> Self {
        match missed {
            Missed::Said(reason) => reason,
            missed => missed.to_string(),
        }
    }
}

impl From<String> for Missed {
    fn from(reason: String) -> Self {
        Self::Said(reason)
    }
}

/// `0.9` as `90.0%`.
pub(crate) fn percent(rate: f64) -> String {
    format!("{:.1}%", rate * 100.0)
}

/// A difference between two rates: `0.05` as `5.0 points`.
fn points(difference: f64) -> String {
    format!("{:.1} points", difference * 100.0)
}

/// Everything worked out from an evaluation's trials.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Judged {
    pub(super) summary: Summary,
    pub(super) comparison: Option<Comparison>,
    pub(super) verdict: Verdict,
}

impl Judged {
    /// Adds up `cases`, compares them and holds them against `bar`.
    ///
    /// A missed bar is the job's doing only if it is still missed with the
    /// trials that say nothing about their answers counted as passes.
    pub(super) fn of(
        dataset: &DatasetInfo,
        cases: &[CaseResult],
        bar: Bar,
        baseline: Option<&Baseline>,
    ) -> Self {
        let judge = |cases: &[CaseResult]| {
            let summary = Summary::of(cases);
            let comparison = baseline.and_then(|it| Comparison::between(it, dataset, cases));
            let verdict = Verdict::of(&summary, comparison.as_ref(), bar);
            Self {
                summary,
                comparison,
                verdict,
            }
        };
        let mut judged = judge(cases);
        if !judged.verdict.passed {
            if let Some((best, why)) = at_best(cases) {
                if judge(&best).verdict.passed {
                    judged.verdict.undecided = true;
                    judged.verdict.reasons.push(why);
                }
            }
        }
        judged
    }

    /// Adds up what had finished of `planned` trials when the evaluation was
    /// ended. That is compared with nothing and held to no bar.
    pub(super) fn interrupted(cases: &[CaseResult], planned: usize) -> Self {
        let summary = Summary::of(cases);
        let done = summary.trials;
        Self {
            summary,
            comparison: None,
            verdict: Verdict {
                passed: false,
                undecided: true,
                reasons: vec![Missed::Interrupted { done, planned }],
            },
        }
    }

    /// Adds up what had finished when a spending cap ended the evaluation.
    /// `cases` are all there were to be, each with the trials that finished
    /// out of `per_case`.
    ///
    /// The bar was missed if it still is with every other trial counted as
    /// passed. Otherwise there is no saying.
    pub(super) fn capped(
        cases: &[CaseResult],
        per_case: usize,
        bar: Bar,
        baseline: Option<(&Baseline, &DatasetInfo)>,
        cap: String,
    ) -> Self {
        let ran: Vec<_> = cases
            .iter()
            .filter(|case| !case.trials.is_empty())
            .cloned()
            .collect();
        let summary = Summary::of(&ran);
        let best: Vec<_> = cases
            .iter()
            .map(|case| {
                let never_ran = per_case.saturating_sub(case.trials.len());
                let passed = case.passed + never_ran + excused(case);
                CaseResult {
                    passed,
                    pass_rate: rate(passed, per_case),
                    ..case.clone()
                }
            })
            .collect();
        let comparison =
            baseline.and_then(|(baseline, dataset)| Comparison::between(baseline, dataset, &best));
        let at_best = Verdict::of(&Summary::of(&best), comparison.as_ref(), bar);

        // What settles the verdict comes first, where something does.
        let missed = at_best.reasons.into_iter();
        let mut reasons: Vec<Missed> = missed
            .map(|missed| Missed::EvenAtBest(Box::new(missed)))
            .collect();
        reasons.push(Missed::Capped {
            done: summary.trials,
            planned: cases.len().saturating_mul(per_case),
            cap,
        });
        Self {
            summary,
            comparison: None,
            verdict: Verdict {
                passed: false,
                undecided: at_best.passed,
                reasons,
            },
        }
    }
}

/// Whether a trial that ended in `error` says nothing about its answer: the
/// provider failed, or the grader could not judge.
pub(super) fn is_excused(error: Option<&TrialError>) -> bool {
    error.is_some_and(|error| error.kind == PROVIDER || error.kind == GRADER)
}

/// How many trials of `case` say nothing about their answers: the provider
/// failed, or the grader could not judge.
pub(super) fn excused(case: &CaseResult) -> usize {
    ended_by(case, PROVIDER) + ended_by(case, GRADER)
}

/// How many trials of `case` ended in an error of this kind.
fn ended_by(case: &CaseResult, kind: &str) -> usize {
    let errors = case.trials.iter().filter_map(|trial| trial.error.as_ref());
    errors.filter(|error| error.kind == kind).count()
}

/// `cases` as they would stand had every trial that says nothing about its
/// answer passed instead, and how many such trials there were. `None` when
/// there were none.
///
/// A bar that only these trials put out of reach was not missed by the job.
fn at_best(cases: &[CaseResult]) -> Option<(Vec<CaseResult>, Missed)> {
    let total = |kind| cases.iter().map(|case| ended_by(case, kind)).sum();
    let (provider, grader) = (total(PROVIDER), total(GRADER));
    if provider + grader == 0 {
        return None;
    }
    let best = cases
        .iter()
        .map(|case| {
            let passed = case.passed + excused(case);
            CaseResult {
                passed,
                pass_rate: rate(passed, case.trials.len()),
                ..case.clone()
            }
        })
        .collect();
    Some((best, Missed::NotTheAnswers { provider, grader }))
}

impl Verdict {
    /// Holds `summary`, and `comparison` when there is one, against `bar`.
    fn of(summary: &Summary, comparison: Option<&Comparison>, bar: Bar) -> Self {
        let mut reasons = Vec::new();
        if let Some(floor) = bar.fail_under {
            if summary.pass_rate < floor - TOLERANCE {
                reasons.push(Missed::UnderFloor {
                    rate: summary.pass_rate,
                    floor,
                });
            }
        }
        if let Some(comparison) = comparison {
            if -comparison.change > bar.max_drop + TOLERANCE {
                reasons.push(Missed::Fell {
                    from: comparison.baseline_pass_rate,
                    to: comparison.pass_rate,
                    allowed: bar.max_drop,
                });
            }
        }
        Self {
            passed: reasons.is_empty(),
            undecided: false,
            reasons,
        }
    }
}
