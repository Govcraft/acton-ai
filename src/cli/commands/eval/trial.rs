//! One trial: one case given to the job once, and its answer checked.
//!
//! A trial is the run `run-job` would have made for the same input. It
//! keeps the same record, so a trial that fails can be read the way any
//! other run is.

use crate::again::bench::{Trial, Trials};
use crate::case::{Case, Observed, Said};
use crate::cli::error::CliError;
use crate::cli::output::OutputWriter;
use crate::cli::stopping::unless;
use crate::error::ActonAIError;
use crate::eval::{held_against, Graded, Grader, Scored, TrialError, TrialFailure, TrialResult};
use crate::job::{Job, JobAnswer, JobEnding, JobInput};
use crate::record::RunRecord;
use crate::stream::CollectedResponse;
use acton_reactive::prelude::runtime::sync::CancellationToken;
use futures::future::BoxFuture;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::time::timeout;

/// The directory under `--out` that holds one record per trial.
pub(super) const RECORDS_DIR: &str = "records";

/// How long after a grader's failure the signal that ends this program may
/// still be heard. Both can come from one stop.
const LONGEST_NEWS: Duration = Duration::from_millis(50);

/// Everything the trials of one evaluation share.
pub(super) struct Work {
    /// The job, set up once.
    pub(super) job: Job,
    /// The dataset.
    pub(super) cases: Vec<Case>,
    /// The `--out` directory, when records are kept.
    pub(super) out: Option<PathBuf>,
    /// A program that judges each answer, when one was named.
    pub(super) grader: Option<Grader>,
    /// Where a line goes as each trial comes in, unless the run is quiet.
    pub(super) progress: Option<OutputWriter>,
    /// Cancelled when a person ends the evaluation. The runs that are out
    /// stop, and no other begins.
    pub(super) ended: CancellationToken,
}

impl Trials for Work {
    /// `None` for a trial that the evaluation's end kept from finishing.
    type Score = Option<Scored>;

    fn run(self: Arc<Self>, trial: Trial) -> BoxFuture<'static, Option<Scored>> {
        Box::pin(async move { self.score(trial).await })
    }

    fn lost(&self, trial: Trial) -> Option<Scored> {
        Some(lost(trial))
    }

    fn came_in(&self, scored: &Option<Scored>, done: usize, of: usize) {
        let (Some(progress), Some(scored)) = (&self.progress, scored) else {
            return;
        };
        let Some(case) = self.cases.get(scored.case) else {
            return;
        };
        let result = &scored.result;
        let verdict = match (&result.error, result.passed) {
            (Some(error), _) => format!("error ({})", error.kind),
            (None, true) => "pass".to_string(),
            (None, false) => "fail".to_string(),
        };
        let _ = progress.status(&format!(
            "[{done}/{of}] {} #{}: {verdict} ({})",
            case.id,
            result.trial,
            seconds(result.duration_ms)
        ));
    }
}

/// What a run of `case` is given.
pub(super) fn input_of(case: &Case) -> JobInput {
    let mut input = case
        .input
        .as_ref()
        .map_or_else(JobInput::new, JobInput::text);
    for (name, value) in &case.params {
        input = input.param(name, value);
    }
    // A case made from a turn of a chat goes on from what was said before
    // it. The system prompt is still the job's.
    input.said_before(case.history.iter().map(Said::to_message))
}

impl Work {
    /// Where one trial's record goes, relative to `--out`. Numbered by the
    /// case's place in the dataset, so a listing reads in dataset order and
    /// two ids that differ only in punctuation cannot collide.
    fn record_name(&self, trial: Trial) -> Option<String> {
        self.out.as_ref()?;
        let id: String = self.cases[trial.case]
            .id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .take(64)
            .collect();
        Some(format!(
            "{RECORDS_DIR}/{:04}-{id}-t{}.json",
            trial.case + 1,
            trial.number
        ))
    }

    /// Runs one trial and checks its answer. `None` when the evaluation
    /// was ended before both were done.
    pub(super) async fn score(&self, trial: Trial) -> Option<Scored> {
        if self.ended.is_cancelled() {
            return None;
        }
        let case = &self.cases[trial.case];
        let started = Instant::now();
        let record_name = self.record_name(trial);
        let record_path = self
            .out
            .as_ref()
            .zip(record_name.as_ref())
            .map(|(out, name)| out.join(name));

        let mut input = input_of(case).trial(&case.id, trial.number);
        if let Some(path) = &record_path {
            // Written as the trial goes, as a `run-job` record is: an
            // evaluation that is stopped leaves the trials it was in.
            input = input.record_to(path);
        }
        let ran = match self.job.run_until(input, &self.ended).await {
            Ok(ran) => ran,
            Err(error) => return Some(unfinished(trial, &error.into(), started)),
        };
        let duration_ms = millis(started);

        let mut result = TrialResult {
            trial: trial.number,
            passed: false,
            failures: Vec::new(),
            error: None,
            answer: None,
            record: None,
            duration_ms,
            input_tokens: 0,
            cache_read_tokens: 0,
            cache_creation_tokens: 0,
            output_tokens: 0,
            cost_microusd: None,
            tool_calls: Vec::new(),
            history_shortened: false,
            cut_off: false,
        };
        if let Some(record) = &ran.record {
            result.record = ran.files.record.and(record_name);
            result.input_tokens = record.usage.input_tokens;
            result.cache_read_tokens = record.usage.cache_read_tokens;
            result.cache_creation_tokens = record.usage.cache_creation_tokens;
            result.output_tokens = record.usage.output_tokens;
            result.cost_microusd = ran.cost_microusd;
            result.tool_calls = ran.tool_calls;
            result.history_shortened = ran.history_shortened;
        }

        let response = ran.response.as_ref();
        result.cut_off = response.is_some_and(CollectedResponse::is_truncated);

        // Without its record a run cannot be checked for the tools it
        // called, and a trial nobody can read back is not a pass.
        let unread = ran.record_error.map(CliError::request);
        match (ran.ending, ran.record, unread) {
            (JobEnding::Failed(error), ..) => result.error = Some(describe(&error.into())),
            (JobEnding::Stopped, ..) if self.ended.is_cancelled() => return None,
            (JobEnding::Stopped, ..) => {
                result.error = Some(describe(&ActonAIError::turn_cancelled().into()));
            }
            (JobEnding::Answered(answer), Some(record), None) => {
                let judging = self.judge(trial, &answer, record, record_path);
                match unless(&self.ended, judging).await? {
                    Ok(failures) => {
                        result.passed = failures.is_empty();
                        result.failures = failures;
                    }
                    Err(error) => result.error = Some(error),
                }
                result.answer = Some(answer.text().into_owned());
            }
            (JobEnding::Answered(_), _, unread) => {
                let unread = unread.unwrap_or_else(|| CliError::request("the run left no record"));
                result.error = Some(describe(&unread));
            }
        }
        Some(Scored {
            case: trial.case,
            result,
        })
    }

    /// Every way a finished run's answer falls short of its case. `Err`
    /// says why it could not be judged.
    async fn judge(
        &self,
        trial: Trial,
        answer: &JobAnswer,
        record: RunRecord,
        record_path: Option<PathBuf>,
    ) -> Result<Vec<TrialFailure>, TrialError> {
        let text = answer.text();
        let record = Arc::new(record);
        let seen = Observed::new(&text)
            .with_value(answer.value())
            .with_tool_calls(&record.tool_calls);
        let graded = Graded::new(self.cases[trial.case].clone(), trial.number, &*text)
            .with_record(Arc::clone(&record))
            .kept_at(record_path);
        let judged = held_against(graded, &seen, self.grader.as_ref()).await;
        let met = judged.as_ref().is_ok_and(Vec::is_empty);
        if self.grader.is_some() && !met {
            // What stops this program can stop a grader as well, and what it
            // says then is no verdict. Its end can be seen before the signal
            // is.
            let _ = timeout(LONGEST_NEWS, self.ended.cancelled()).await;
        }
        judged
    }
}

/// The score of a trial that broke instead of finishing.
pub(super) fn lost(trial: Trial) -> Scored {
    errored(
        trial,
        TrialError {
            kind: "runtime".to_string(),
            message: "the trial stopped unexpectedly; see the log".to_string(),
        },
        0,
    )
}

/// The score of a trial whose run could not start.
pub(super) fn unfinished(trial: Trial, error: &CliError, started: Instant) -> Scored {
    errored(trial, describe(error), millis(started))
}

/// The score of a trial that has no answer.
fn errored(trial: Trial, error: TrialError, duration_ms: u64) -> Scored {
    Scored {
        case: trial.case,
        result: TrialResult {
            trial: trial.number,
            passed: false,
            failures: Vec::new(),
            error: Some(error),
            answer: None,
            record: None,
            duration_ms,
            input_tokens: 0,
            cache_read_tokens: 0,
            cache_creation_tokens: 0,
            output_tokens: 0,
            cost_microusd: None,
            tool_calls: Vec::new(),
            history_shortened: false,
            cut_off: false,
        },
    }
}

/// A failure as results name it: the class a failed `run-job` would exit
/// with, and the message it would print.
fn describe(error: &CliError) -> TrialError {
    TrialError {
        kind: error.class().name().to_string(),
        message: error.to_string(),
    }
}

fn millis(since: Instant) -> u64 {
    u64::try_from(since.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// `1234` as `1.2s`.
pub(super) fn seconds(duration_ms: u64) -> String {
    format!("{}.{}s", duration_ms / 1000, (duration_ms % 1000) / 100)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durations_read_in_seconds() {
        assert_eq!(seconds(0), "0.0s");
        assert_eq!(seconds(1234), "1.2s");
        assert_eq!(seconds(61_950), "61.9s");
    }
}
