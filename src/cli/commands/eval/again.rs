//! Running a turn of the chat again, several times, beside the chat.
//!
//! One answer is an anecdote. `/again 5` runs the last turn five more
//! times and says how often it went the same way, in the words `eval`
//! uses, because it is `eval`'s machinery: the turn becomes a case, the
//! [`bench`](super::bench) actor sends the runs out, and each run is
//! scored as a trial is.
//!
//! A run must not disturb the chat it is made beside, so each has a
//! runtime of its own:
//!
//! - It works on its own [copy of the files](crate::cli::files_copy), and
//!   the copy is removed when the run ends. A workspace that is not in a
//!   git repository has no copy; its runs work in place and every call
//!   that could change something is refused.
//! - It starts no MCP server and no skill. Those act outside the copy, so
//!   five runs would do a real thing five times.
//! - It has no session, no project memory and no approver. In a copy, with
//!   the sandbox on, the built-in tools run without asking, because the
//!   sandbox confines them to the copy. Without the sandbox they follow
//!   `[tool_policy]`, as a job's do.
//! - Its spend goes on the chat's books
//!   ([`spend_on`](crate::facade::ActonAIBuilder::spend_on)), so one cap
//!   holds for the chat and every run together.

use super::bench::{self, Trial, Trials};
use super::case::RecordedTurn;
use super::dataset::Case;
use super::results::Scored;
use super::trial::Work;
use crate::cli::commands::run_job::{JobPlan, JobSetup, CHAT_JOB};
use crate::cli::commands::sampling::SamplingArgs;
use crate::cli::error::CliError;
use crate::cli::files_copy::FilesCopy;
use crate::cli::trust::TrustArgs;
use crate::config::{ActonAIConfig, ApprovalMode};
use crate::facade::ActonAI;
use futures::future::BoxFuture;
use serde_json::Value;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{mpsc, watch};

/// The most runs one `/again` makes.
pub(crate) const MOST: usize = 20;

/// A turn, ready to be run again.
#[derive(Debug, Clone)]
pub(crate) struct Rerun {
    case: Case,
    /// Whether the case checks anything. Without a check there is no
    /// pass or fail, only the answers to compare.
    pub(crate) checked: bool,
    /// Whether the turn searched the web, which a run again does not.
    pub(crate) searched: bool,
}

impl Rerun {
    /// Makes the case from the turn's record, with `expect` as its check
    /// when there is one.
    pub(crate) fn of(turn: &RecordedTurn, expect: Option<&Value>) -> Result<Self, String> {
        let (case, searched) = turn.as_a_case(expect)?;
        Ok(Self {
            checked: !case.expect.is_empty(),
            case,
            searched,
        })
    }
}

/// Everything the runs share.
pub(crate) struct Runs {
    /// The turn to run.
    pub(crate) rerun: Rerun,
    /// The chat's config as it read it, and where it read it from.
    pub(crate) config: ActonAIConfig,
    pub(crate) config_dir: PathBuf,
    pub(crate) config_file: Option<PathBuf>,
    /// The provider the turn ran on, when it is not the default.
    pub(crate) provider: Option<String>,
    /// The chat's workspace.
    pub(crate) workspace: PathBuf,
    /// Whether each run gets a copy of the workspace. Without one the
    /// runs work in place and change nothing.
    pub(crate) copies: bool,
    /// Whether the chat's tools run in a sandbox.
    pub(crate) sandboxed: bool,
    /// The chat's runtime, whose books the runs' spend goes on.
    pub(crate) chat: ActonAI,
    /// Where each run's record is written.
    pub(crate) out: PathBuf,
    /// Turns true when the person stops the runs.
    pub(crate) stop: watch::Receiver<bool>,
    /// Told of each run as it comes in.
    pub(crate) came_in: mpsc::UnboundedSender<Run>,
}

/// How one run went.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Run {
    /// Which run it was, counted from 1.
    pub(crate) number: usize,
    pub(crate) ending: Ending,
    /// The first line of what it answered, when it answered.
    pub(crate) answer: Option<String>,
    pub(crate) tool_calls: usize,
    pub(crate) duration_ms: u64,
    /// What it cost, when every request in it could be priced.
    pub(crate) cost_microusd: Option<u64>,
    /// Everything it was sent and everything it wrote, in tokens.
    pub(crate) tokens: (u64, u64),
    /// Its record, relative to the folder the runs write to.
    pub(crate) record: Option<String>,
}

/// How a run ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Ending {
    /// It answered and the answer met the check, or there was no check.
    Passed,
    /// It answered and the check found this wrong.
    Failed(String),
    /// It did not finish. Holds why.
    Errored(String),
    /// The person stopped it.
    Stopped,
}

impl Run {
    fn of(scored: Scored) -> Self {
        let result = scored.result;
        let ending = match (&result.error, result.passed) {
            (Some(error), _) if error.kind == STOPPED => Ending::Stopped,
            (Some(error), _) => Ending::Errored(error.message.clone()),
            (None, true) => Ending::Passed,
            (None, false) => Ending::Failed(result.failures.join("; ")),
        };
        Self {
            number: result.trial,
            ending,
            answer: result
                .answer
                .as_deref()
                .and_then(|answer| answer.lines().find(|line| !line.trim().is_empty()))
                .map(|line| line.trim().to_string()),
            tool_calls: result.tool_calls.len(),
            duration_ms: result.duration_ms,
            cost_microusd: result.cost_microusd,
            tokens: (
                result
                    .input_tokens
                    .saturating_add(result.cache_read_tokens)
                    .saturating_add(result.cache_creation_tokens),
                result.output_tokens,
            ),
            record: result.record,
        }
    }
}

/// The kind a stopped run's error carries, to tell it from a failure.
const STOPPED: &str = "stopped";

/// Runs the turn `times` over, `at_once` at a time, and returns every run
/// in the order of its number. Each is also sent to
/// [`Runs::came_in`] as it finishes.
pub(crate) async fn run(runs: Runs, times: usize, at_once: usize) -> Result<Vec<Run>, CliError> {
    let runtime = runs.chat.runtime().clone();
    let scored = bench::run(
        &runtime,
        Arc::new(runs) as Arc<dyn Trials>,
        bench::schedule(1, times),
        at_once.max(1),
    )
    .await?;
    let mut all: Vec<Run> = scored.into_iter().map(Run::of).collect();
    all.sort_by_key(|run| run.number);
    Ok(all)
}

impl Trials for Runs {
    fn run(self: Arc<Self>, trial: Trial) -> BoxFuture<'static, Scored> {
        Box::pin(async move { self.one(trial).await })
    }

    fn came_in(&self, scored: &Scored, _done: usize, _of: usize) {
        // Nobody listening means the chat has gone, and so will the runs.
        let _ = self.came_in.send(Run::of(scored.clone()));
    }
}

impl Runs {
    /// One run, from its copy of the files to its score.
    async fn one(&self, trial: Trial) -> Scored {
        let started = Instant::now();
        let mut stop = self.stop.clone();
        if *stop.borrow() {
            return stopped(trial, started);
        }
        let work = tokio::select! {
            work = self.set_up() => work,
            () = told_to_stop(&mut stop) => return stopped(trial, started),
        };
        let (work, copy) = match work {
            Ok(ready) => ready,
            Err(error) => return unfinished(trial, &error, started),
        };

        let scored = {
            let scoring = work.score(trial);
            tokio::pin!(scoring);
            tokio::select! {
                scored = &mut scoring => Some(scored),
                () = told_to_stop(&mut stop) => None,
            }
        };
        // The run's runtime comes down either way. A run that was stopped
        // ends here: its request is cut off with its runtime.
        if let Err(error) = work.plan.rt.shutdown_shared().await {
            tracing::debug!(%error, "a run's runtime did not stop cleanly");
        }
        // The copy goes with the run.
        drop(copy);
        scored.unwrap_or_else(|| stopped(trial, started))
    }

    /// A runtime for one run, on its own copy of the files.
    async fn set_up(&self) -> Result<(Work, Option<FilesCopy>), CliError> {
        let copy = if self.copies {
            Some(
                FilesCopy::of(&self.workspace)
                    .await
                    .map_err(|why| CliError::request(format!("no copy of the files: {why}")))?,
            )
        } else {
            None
        };
        let trust = TrustArgs {
            workspace: Some(copy.as_ref().map_or_else(
                || self.workspace.clone(),
                |copy| copy.workspace().to_path_buf(),
            )),
            approval: match (&copy, self.sandboxed) {
                // The sandbox confines the built-in tools to the copy.
                (Some(_), true) => Some(ApprovalMode::Auto),
                // A copy without a sandbox: as a job, by `[tool_policy]`.
                (Some(_), false) => None,
                // The person's own files: nothing may change them.
                (None, _) => Some(ApprovalMode::Deny),
            },
            // The config was read, and what its folder may decide was
            // settled, when the chat started. No file is read here.
            ..TrustArgs::default()
        };
        let sampling = SamplingArgs::default();
        let setup = JobSetup {
            name: CHAT_JOB,
            sampling: &sampling,
            extra_body: None,
            max_rounds: None,
            schema: None,
            tools: None,
            memory: false,
            // The chat tells the model the date, so a run again does too.
            date: true,
        };
        let plan = JobPlan::prepare_loaded(
            &setup,
            (
                self.config.clone(),
                self.config_dir.clone(),
                self.config_file.clone(),
            ),
            None,
            self.provider.as_deref(),
            &trust,
            Some(&self.chat),
        )
        .await?;
        Ok((
            Work {
                plan,
                cases: vec![self.rerun.case.clone()],
                out: Some(self.out.clone()),
                grader: None,
                progress: None,
            },
            copy,
        ))
    }
}

/// Resolves when the person stops the runs. Never, when nobody can.
async fn told_to_stop(stop: &mut watch::Receiver<bool>) {
    if stop.wait_for(|stopped| *stopped).await.is_err() {
        std::future::pending::<()>().await;
    }
}

/// The score of a run the person stopped.
fn stopped(trial: Trial, started: Instant) -> Scored {
    let mut scored = unfinished(
        trial,
        &CliError::request("stopped before it finished".to_string()),
        started,
    );
    if let Some(error) = &mut scored.result.error {
        error.kind = STOPPED.to_string();
    }
    scored
}

/// The score of a run that could not start.
fn unfinished(trial: Trial, error: &CliError, started: Instant) -> Scored {
    super::trial::unfinished(trial, error, started)
}

/// The pass rate of `passed` runs out of `of`, in percent, and its
/// standard error in points: each run is one draw of pass or fail.
pub(crate) fn pass_rate(passed: usize, of: usize) -> Option<(f64, f64)> {
    let (passed, of) = (u32::try_from(passed).ok()?, u32::try_from(of).ok()?);
    if of == 0 {
        return None;
    }
    let rate = f64::from(passed) / f64::from(of);
    let error = (rate * (1.0 - rate) / f64::from(of)).sqrt();
    Some((rate * 100.0, error * 100.0))
}

#[cfg(test)]
mod tests {
    use super::super::results::{TrialError, TrialResult};
    use super::*;

    fn scored(number: usize, passed: bool, error: Option<(&str, &str)>) -> Scored {
        Scored {
            case: 0,
            result: TrialResult {
                trial: number,
                passed,
                failures: if passed || error.is_some() {
                    Vec::new()
                } else {
                    vec!["the answer does not contain \"16\"".to_string()]
                },
                error: error.map(|(kind, message)| TrialError {
                    kind: kind.to_string(),
                    message: message.to_string(),
                }),
                answer: error
                    .is_none()
                    .then(|| "\n  There are 16 lines.\nMore.".to_string()),
                record: Some("records/0001-turn-t1.json".to_string()),
                duration_ms: 4_200,
                input_tokens: 100,
                cache_read_tokens: 900,
                cache_creation_tokens: 0,
                output_tokens: 12,
                cost_microusd: Some(140_000),
                tool_calls: vec!["bash".to_string(), "read_file".to_string()],
            },
        }
    }

    #[test]
    fn a_run_is_read_from_its_score() {
        let run = Run::of(scored(2, true, None));
        assert_eq!(run.number, 2);
        assert_eq!(run.ending, Ending::Passed);
        assert_eq!(run.answer.as_deref(), Some("There are 16 lines."));
        assert_eq!(run.tool_calls, 2);
        // In is the whole prompt, the part read from a cache included.
        assert_eq!(run.tokens, (1_000, 12));

        let failed = Run::of(scored(1, false, None));
        assert_eq!(
            failed.ending,
            Ending::Failed("the answer does not contain \"16\"".to_string())
        );
        let errored = Run::of(scored(1, false, Some(("provider", "no answer"))));
        assert_eq!(errored.ending, Ending::Errored("no answer".to_string()));
        assert_eq!(errored.answer, None);
    }

    #[test]
    fn a_stopped_run_is_told_from_one_that_failed() {
        let run = Run::of(stopped(Trial { case: 0, number: 3 }, Instant::now()));
        assert_eq!(run.number, 3);
        assert_eq!(run.ending, Ending::Stopped);
    }

    #[test]
    fn the_pass_rate_comes_with_how_far_it_can_be_trusted() {
        let (rate, error) = pass_rate(3, 5).expect("five runs");
        assert!((rate - 60.0).abs() < 1e-9);
        assert!((error - 21.908_902).abs() < 1e-3, "{error}");
        // Every run alike: no spread to speak of in these runs.
        assert_eq!(pass_rate(5, 5), Some((100.0, 0.0)));
        assert_eq!(pass_rate(0, 0), None);
    }
}
