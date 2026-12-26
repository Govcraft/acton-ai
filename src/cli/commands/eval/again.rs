//! Running a turn of the chat again, several times, beside the chat.
//!
//! One answer is an anecdote. `/again 5` runs the last turn five more
//! times and says how often it went the same way, in the words `eval`
//! uses, because it is `eval`'s machinery: the turn becomes a case, the
//! [`bench`](crate::again::bench) actor sends the runs out, and each run is
//! scored as a trial is.
//!
//! A run must not disturb the chat it is made beside, so each has a
//! runtime of its own:
//!
//! - It works on its own [copy of the files](crate::again::files), and
//!   the copy is removed when the run ends. A workspace that is not in a
//!   git repository has no copy; its runs work in place and every call
//!   that could change something is refused.
//! - It starts no MCP server and no skill. Those act outside the copy, so
//!   five runs would do a real thing five times.
//! - It has no session, no project memory and no approver. Commands and
//!   file tools run without asking only in a copy, and only where a
//!   [test write](Launch::keeps_commands_to_a_copy) showed that the run's
//!   own sandbox refuses a write in the person's real folder. A sandbox
//!   that is only configured proves nothing: on some systems it confines
//!   no process. Anywhere else a call that could change something is
//!   refused unless `[tool_policy]` allows it.
//! - The sandbox does not confine the network. `web_fetch` can post to
//!   any address, so it is never run unasked, and a command that runs
//!   unasked can still reach the network. The person is told so before
//!   such runs start.
//! - It is sent what the turn was sent: the system prompt, the sampling
//!   settings and the limit on tool rounds come from the turn's record,
//!   not from the config. What the record lacks is
//!   [named](Launch::sent) to the person.
//! - Its spend goes on the chat's books
//!   ([`spend_on`](crate::facade::ActonAIBuilder::spend_on)), so one cap
//!   holds for the chat and every run together.

use super::case::RecordedTurn;
use super::results::Scored;
use super::trial::Work;
use crate::again::bench::{self, Trial, Trials};
use crate::again::files::FilesCopy;
use crate::case::Case;
use crate::cli::commands::run_job::{AsRecorded, Beside, JobPlan, JobSetup, CHAT_JOB};
use crate::cli::commands::sampling::SamplingArgs;
use crate::cli::error::CliError;

use crate::cli::trust::TrustArgs;
use crate::config::{ActonAIConfig, ApprovalMode};
use crate::facade::ActonAI;
use futures::future::BoxFuture;
use mti::prelude::*;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{mpsc, watch};

/// A name for the folder one `/again` keeps its records in. Sorts by
/// when it was made, so a turn's batches list in order.
pub(crate) fn batch() -> String {
    "again".create_type_id::<V7>().to_string()
}

/// The most runs one `/again` makes.
pub(crate) const MOST: usize = 20;

/// A turn, ready to be run again.
#[derive(Debug, Clone)]
pub(crate) struct Rerun {
    case: Case,
    /// Whether the case checks anything. Without a check there is no
    /// pass or fail, only the answers to compare.
    pub(crate) checked: bool,
    /// The tools the turn called whose answers change from day to day,
    /// which a run again does not have.
    pub(crate) live: Vec<String>,
}

impl Rerun {
    /// Makes the case from the turn's record, with `expect` as its check
    /// when there is one.
    pub(crate) fn of(turn: &RecordedTurn, expect: Option<&Value>) -> Result<Self, String> {
        let made = turn.as_a_case(expect)?;
        Ok(Self {
            checked: !made.case.expect.is_empty(),
            case: made.case,
            live: made.origin.live_tools,
        })
    }
}

/// How a run's tools are ruled on, with nobody there to ask.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum ToolsRun {
    /// Commands and file tools run without asking: the run is on a copy
    /// and its sandbox was shown to refuse a write outside it.
    Unasked,
    /// The config's allowlist decides, as it does for the chat.
    Allowlist,
    /// The chat refuses changes, which comes before any list.
    Refused,
    /// A sandbox is configured and was not shown to keep a command's
    /// writes to the copy, so a changing call is refused.
    Unproven,
    /// No sandbox, so a changing call is refused.
    #[default]
    NoSandbox,
}

/// The tools a run on a proven copy may call unasked: the built-in ones
/// that act on files, which the sandbox holds to the copy. `web_fetch` is
/// not among them, since no sandbox here holds back a request to a server.
fn unasked_tools() -> Vec<&'static str> {
    crate::tools::builtins::BuiltinTools::available()
        .into_iter()
        .filter(|tool| *tool != "web_fetch")
        .collect()
}

/// What a run is launched from: the chat's config and files.
#[derive(Clone)]
pub(crate) struct Launch {
    /// The chat's config as it read it, and where it read it from.
    pub(crate) config: ActonAIConfig,
    pub(crate) config_dir: PathBuf,
    pub(crate) config_file: Option<PathBuf>,
    /// The provider the turn ran on, when it is not the default.
    pub(crate) provider: Option<String>,
    /// What the turn was sent with, from its record.
    pub(crate) sent: AsRecorded,
    /// The chat's workspace.
    pub(crate) workspace: PathBuf,
    /// Whether each run gets a copy of the workspace. Without one the
    /// runs work in place and change nothing.
    pub(crate) copies: bool,
    /// The chat's runtime, whose books the runs' spend goes on.
    pub(crate) chat: ActonAI,
}

/// Everything the runs share.
pub(crate) struct Runs {
    /// The turn to run.
    pub(crate) rerun: Rerun,
    pub(crate) launch: Launch,
    /// How the runs' tools are ruled on.
    pub(crate) tools: ToolsRun,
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
    let runtime = runs.launch.chat.runtime().clone();
    let scored = bench::run(
        &runtime,
        Arc::new(runs),
        bench::schedule(1, times),
        at_once.max(1),
    )
    .await
    .map_err(|error| CliError::request(error.to_string()))?;
    let mut all: Vec<Run> = scored.into_iter().map(Run::of).collect();
    all.sort_by_key(|run| run.number);
    Ok(all)
}

impl Trials for Runs {
    type Score = Scored;

    fn run(self: Arc<Self>, trial: Trial) -> BoxFuture<'static, Scored> {
        Box::pin(async move { self.one(trial).await })
    }

    fn lost(&self, trial: Trial) -> Scored {
        super::trial::lost(trial)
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
        let (plan, copy) = self.launch.plan(self.tools).await?;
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

/// What the probe prints when its write was refused.
const WRITE_REFUSED: &str = "acton-ai-probe:refused";

impl Launch {
    /// How the runs' tools will be ruled on. Makes one copy and one
    /// runtime to find out, where automatic approval is possible at all.
    pub(crate) async fn tools(&self) -> ToolsRun {
        if self.chat_refuses().await {
            return ToolsRun::Refused;
        }
        if self
            .config
            .tool_policy
            .as_ref()
            .is_some_and(|policy| policy.allow.is_some())
        {
            return ToolsRun::Allowlist;
        }
        if self.chat.sandbox_config().is_none() {
            return ToolsRun::NoSandbox;
        }
        if self.copies && self.keeps_commands_to_a_copy().await {
            ToolsRun::Unasked
        } else {
            ToolsRun::Unproven
        }
    }

    /// Whether the person has this chat refuse changes. That comes before
    /// any list of tools, so it holds for the runs too.
    async fn chat_refuses(&self) -> bool {
        match self.chat.approvals() {
            Some(approvals) => approvals.mode().await == Some(ApprovalMode::Deny),
            None => false,
        }
    }

    /// Whether a command in a run's own sandbox, started in a run's copy,
    /// is refused a write in the person's real workspace.
    ///
    /// Only proof counts. The command has to have run to its end and
    /// reported the refusal itself, and the file must not be there
    /// afterwards. A probe that could not start, timed out or said
    /// anything else proves nothing.
    async fn keeps_commands_to_a_copy(&self) -> bool {
        let Ok((plan, Some(copy))) = self.plan(ToolsRun::Unproven).await else {
            return false;
        };
        let target = self
            .workspace
            .join(format!(".acton-ai-{}", "probe".create_type_id::<V7>()));
        // A refusal is the sandbox's doing only where the write would
        // otherwise go through. In a folder the person cannot write in
        // themselves, it would be refused with no sandbox at work.
        let refused = can_write(&target).await
            && match plan.rt.ai.sandboxed_execution() {
                Some(sandbox) => write_is_refused(&sandbox, copy.workspace(), &target).await,
                None => false,
            };
        if let Err(error) = plan.rt.shutdown_shared().await {
            tracing::debug!(%error, "the probe's runtime did not stop cleanly");
        }
        // Whatever the command said, a file that is there was written.
        let written = tokio::fs::try_exists(&target).await.unwrap_or(true);
        if written {
            let _ = tokio::fs::remove_file(&target).await;
        }
        refused && !written
    }

    /// A runtime for one run, and its copy of the files when it has one.
    async fn plan(&self, tools: ToolsRun) -> Result<(JobPlan, Option<FilesCopy>), CliError> {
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
            // The config was read, and what its folder may decide was
            // settled, when the chat started. No file is read here.
            ..TrustArgs::default()
        };
        // Nobody is asked, so nothing runs that is not approved in writing:
        // by the list below, or by the config's allowlist. That is what a
        // run refuses by default. Of the chat's own mode only a `deny`
        // holds here, which refuses what is on a list too.
        let mut config = self.config.clone();
        config.cli.get_or_insert_with(Default::default).approval =
            self.chat_refuses().await.then_some(ApprovalMode::Deny);
        // Only a copy that was shown to hold its commands has any.
        let unasked = match (&copy, tools) {
            (Some(_), ToolsRun::Unasked) => unasked_tools(),
            _ => Vec::new(),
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
            // The chat tells the model the date, so a run again does too,
            // unless the turn's own prompt is on record with its date.
            date: true,
        };
        let plan = JobPlan::prepare_loaded(
            &setup,
            (config, self.config_dir.clone(), self.config_file.clone()),
            None,
            self.provider.as_deref(),
            &trust,
            Some(Beside {
                chat: &self.chat,
                unasked: &unasked,
                sent: &self.sent,
            }),
        )
        .await?;
        Ok((plan, copy))
    }
}

/// Whether this process, outside any sandbox, can make the file `target`
/// and take it away again.
async fn can_write(target: &Path) -> bool {
    tokio::fs::write(target, b"").await.is_ok() && tokio::fs::remove_file(target).await.is_ok()
}

/// Has a command started in `from` try to make the file `target`, and
/// says whether it ran to its end and reported that it could not.
async fn write_is_refused(
    sandbox: &crate::tools::sandbox::SandboxedExecution,
    from: &Path,
    target: &Path,
) -> bool {
    let quoted = target.to_string_lossy().replace('\'', "'\\''");
    let command = format!(
        "if ( : > '{quoted}' ) 2>/dev/null; then rm -f -- '{quoted}'; \
         echo acton-ai-probe:written; else echo {WRITE_REFUSED}; fi"
    );
    let answer = sandbox
        .execute_in(
            Some(from),
            "bash",
            serde_json::json!({ "command": command, "timeout": 10 }),
        )
        .await;
    answer.is_ok_and(|response| {
        response.get("success").and_then(Value::as_bool) == Some(true)
            && response
                .get("stdout")
                .and_then(Value::as_str)
                .is_some_and(|out| out.lines().any(|line| line.trim() == WRITE_REFUSED))
    })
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

/// The pass rate of `passed` runs out of `of`, in percent, and how far
/// it can be trusted, in the words `eval` uses. Each run is one draw of
/// pass or fail.
pub(crate) fn pass_rate(passed: usize, of: usize) -> Option<(f64, Option<String>)> {
    let (hits, draws) = (u32::try_from(passed).ok()?, u32::try_from(of).ok()?);
    if draws == 0 {
        return None;
    }
    let rate = f64::from(hits) / f64::from(draws);
    let error = (rate * (1.0 - rate) / f64::from(draws)).sqrt();
    let trust = super::results::trust(passed, of, (of, "runs"), Some(error));
    Some((rate * 100.0, trust))
}

#[cfg(test)]
mod tests {
    use super::super::results::{TrialError, TrialResult};
    use super::*;

    #[tokio::test]
    async fn a_folder_the_person_cannot_write_in_proves_nothing_about_the_sandbox() {
        let dir = tempfile::tempdir().expect("a temp dir");
        // Where the person can write, the test file is made and removed.
        let open = dir.path().join(".acton-ai-probe");
        assert!(can_write(&open).await);
        assert!(!open.exists());

        // A read-only folder, for whoever the tests run as: nothing can be
        // made under a path that is a file. A refusal there would say
        // nothing about a sandbox, so the proof is not attempted.
        let closed = dir.path().join("closed");
        std::fs::write(&closed, b"").expect("written");
        assert!(!can_write(&closed.join(".acton-ai-probe")).await);
    }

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
        let (rate, trust) = pass_rate(3, 5).expect("five runs");
        assert!((rate - 60.0).abs() < 1e-9);
        assert_eq!(trust.as_deref(), Some("standard error 21.9 points"));
        // Every run alike is not certainty after five runs: the figure
        // says how far off the true rate can still be.
        assert_eq!(
            pass_rate(5, 5),
            Some((
                100.0,
                Some("5 runs: the true rate may be as low as 57%".to_string())
            ))
        );
        assert_eq!(
            pass_rate(0, 5),
            Some((
                0.0,
                Some("5 runs: the true rate may be as high as 43%".to_string())
            ))
        );
        assert_eq!(pass_rate(0, 0), None);
    }
}
