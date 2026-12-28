//! One trial: one case given to the job once, and its answer checked.
//!
//! A trial is the run `run-job` would have made for the same input. It
//! keeps the same record, so a trial that fails can be read the way any
//! other run is.

use super::results::{Scored, TrialError, TrialResult};
use crate::again::bench::{Trial, Trials};
use crate::case::{Case, Observed, Said};
use crate::cli::error::CliError;
use crate::cli::output::OutputWriter;
use crate::cli::stopping::unless;
use crate::error::ActonAIError;
use crate::job::{Job, JobAnswer, JobEnding, JobInput};
use crate::record::RunRecord;
use crate::stream::CollectedResponse;
use acton_reactive::prelude::runtime::sync::CancellationToken;
use futures::future::BoxFuture;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt as _;
use tokio::time::timeout;

/// The directory under `--out` that holds one record per trial.
pub(super) const RECORDS_DIR: &str = "records";

/// How long after a grader's failure Ctrl+C may still be heard. Both come
/// from the same key press.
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

/// A program that judges answers.
pub(super) struct Grader {
    /// The shell command line.
    pub(super) command: String,
    /// How long it may take over one answer.
    pub(super) limit: Duration,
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
                let judging = self.judge(trial, &answer, &record, record_path.as_deref());
                result.failures = unless(&self.ended, judging).await?;
                result.passed = result.failures.is_empty();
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

    /// Every way a finished run's answer falls short of its case.
    async fn judge(
        &self,
        trial: Trial,
        answer: &JobAnswer,
        record: &RunRecord,
        record_path: Option<&Path>,
    ) -> Vec<String> {
        let case = &self.cases[trial.case];
        let text = answer.text();
        let seen = Observed::new(&text)
            .with_value(answer.value())
            .with_tool_calls(&record.tool_calls);
        let mut failures: Vec<String> = case
            .expect
            .failures(&seen)
            .iter()
            .map(ToString::to_string)
            .collect();
        if let Some(grader) = &self.grader {
            let graded = grade(
                grader,
                &Graded {
                    case,
                    trial: trial.number,
                    answer: &text,
                    record: record_path,
                },
            )
            .await;
            if let Err(reason) = graded {
                // Ctrl+C reaches a grader as well, and what it says then is
                // no verdict. Its end can be seen before the signal is.
                let _ = timeout(LONGEST_NEWS, self.ended.cancelled()).await;
                failures.push(reason);
            }
        }
        failures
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

/// One answer, as a grader is shown it.
struct Graded<'a> {
    case: &'a Case,
    trial: usize,
    answer: &'a str,
    record: Option<&'a Path>,
}

/// Asks the grader about one answer. `Err` is why it did not pass.
///
/// The grader is a shell command. It reads the answer on stdin and finds
/// the case in `ACTON_EVAL_CASE` as JSON, its id in `ACTON_EVAL_CASE_ID`,
/// the trial number in `ACTON_EVAL_TRIAL` and, when records are kept, the
/// run's record in `ACTON_EVAL_RECORD`. Exit code 0 passes. Anything else
/// fails, and the first line it printed is the reason.
///
/// A grader still running at its time limit is stopped, and the answer
/// fails: one that hangs would otherwise hold the whole evaluation.
async fn grade(grader: &Grader, graded: &Graded<'_>) -> Result<(), String> {
    let mut command = shell(&grader.command);
    command
        .env("ACTON_EVAL_CASE", graded.case.written().to_string())
        .env("ACTON_EVAL_CASE_ID", &graded.case.id)
        .env("ACTON_EVAL_TRIAL", graded.trial.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if let Some(record) = graded.record {
        let record = std::path::absolute(record).unwrap_or_else(|_| record.to_path_buf());
        command.env("ACTON_EVAL_RECORD", record);
    }
    let mut child = command
        .spawn()
        .map_err(|error| format!("the grader could not be started: {error}"))?;
    let stdin = child.stdin.take();
    let answer = graded.answer.as_bytes().to_vec();
    let feed = async move {
        if let Some(mut stdin) = stdin {
            // A grader that decides without reading its input closes the
            // pipe early, which is its business.
            let _ = stdin.write_all(&answer).await;
            let _ = stdin.shutdown().await;
        }
    };
    // The child is killed when it is dropped, which the time limit does by
    // dropping the wait.
    let judged = async { tokio::join!(child.wait_with_output(), feed).0 };
    let output = match timeout(grader.limit, judged).await {
        Ok(output) => {
            output.map_err(|error| format!("the grader could not be waited for: {error}"))?
        }
        Err(_) => {
            return Err(format!(
                "the grader did not finish in {:?} and was stopped",
                grader.limit
            ))
        }
    };
    if output.status.success() {
        return Ok(());
    }
    let said = [&output.stdout, &output.stderr]
        .into_iter()
        .find_map(|stream| {
            String::from_utf8_lossy(stream)
                .lines()
                .map(str::trim)
                .find(|line| !line.is_empty())
                .map(|line| line.chars().take(300).collect::<String>())
        });
    Err(match (said, output.status.code()) {
        (Some(said), _) => format!("the grader failed it: {said}"),
        (None, Some(code)) => format!("the grader failed it with exit code {code}"),
        (None, None) => "the grader was stopped by a signal".to_string(),
    })
}

/// A command line handed to the platform's shell.
fn shell(command_line: &str) -> tokio::process::Command {
    #[cfg(windows)]
    let (program, flag) = ("cmd", "/C");
    #[cfg(not(windows))]
    let (program, flag) = ("sh", "-c");
    let mut command = tokio::process::Command::new(program);
    command.arg(flag).arg(command_line);
    command
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::case::Dataset;

    fn case() -> Case {
        Dataset::parse(r#"{"id": "refund", "input": "x", "meta": {"wants": "days"}}"#)
            .expect("the case reads")
            .cases
            .remove(0)
    }

    async fn graded(grader: &str, answer: &str) -> Result<(), String> {
        graded_within(Duration::from_secs(60), grader, answer).await
    }

    async fn graded_within(limit: Duration, grader: &str, answer: &str) -> Result<(), String> {
        let case = case();
        grade(
            &Grader {
                command: grader.to_string(),
                limit,
            },
            &Graded {
                case: &case,
                trial: 2,
                answer,
                record: None,
            },
        )
        .await
    }

    #[tokio::test]
    async fn a_grader_reads_the_answer_and_passes_it_by_exiting_zero() {
        assert_eq!(graded("grep -q days", "in 5 days").await, Ok(()));
    }

    #[tokio::test]
    async fn a_grader_fails_an_answer_and_its_first_line_is_the_reason() {
        let failed = graded("cat >/dev/null; echo; echo 'too vague'; exit 3", "soon").await;

        assert_eq!(failed, Err("the grader failed it: too vague".to_string()));
    }

    #[tokio::test]
    async fn a_silent_grader_fails_with_its_exit_code() {
        let failed = graded("exit 3", "soon").await;

        assert_eq!(
            failed,
            Err("the grader failed it with exit code 3".to_string())
        );
    }

    #[tokio::test]
    async fn a_grader_is_told_which_case_and_trial_it_is_judging() {
        let told = graded(
            r#"test "$ACTON_EVAL_CASE_ID" = refund && test "$ACTON_EVAL_TRIAL" = 2 \
               && printf %s "$ACTON_EVAL_CASE" | grep -q '"wants":"days"'"#,
            "anything",
        )
        .await;

        assert_eq!(told, Ok(()));
    }

    #[tokio::test]
    async fn a_grader_that_hangs_is_stopped_and_fails_the_answer() {
        let started = Instant::now();

        let failed = graded_within(Duration::from_millis(200), "exec sleep 60", "soon").await;

        assert_eq!(
            failed,
            Err("the grader did not finish in 200ms and was stopped".to_string())
        );
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "it was waited for"
        );
    }

    #[test]
    fn durations_read_in_seconds() {
        assert_eq!(seconds(0), "0.0s");
        assert_eq!(seconds(1234), "1.2s");
        assert_eq!(seconds(61_950), "61.9s");
    }
}
