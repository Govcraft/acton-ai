//! Making the runs of a plan: each on a runtime of its own, recorded, and
//! its answer held to the check.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use acton_reactive::prelude::runtime::sync::CancellationToken;
use acton_reactive::prelude::*;
use futures::future::BoxFuture;
use tokio::sync::mpsc;

use super::bench::{self, Trial, Trials};
use super::launch::Launched;
use super::plan::Ready;
use super::{PassRate, RateChange, Run, RunEnding, RunFinished, RunSet, RunsFinished, ToolsRun};
use crate::case::{Observed, Said};
use crate::config::ApprovalMode;
use crate::error::ActonAIError;
use crate::job::once::{self, Ending, Kept, Moment, Once, Standing};
use crate::known_files::ReadsFirst;
use crate::messages::Message;
use crate::prompt::PromptBuilder;
use crate::record::meta::{ConfigMeta, EvalRef, Input, Platform, ProviderMeta, RunMeta, Settings};
use crate::record::writer::{Files, LiveSecrets, Recording};
use crate::record::RoundRecord;
use crate::types::TurnId;

/// The sets, as the bench counts its cases.
const SETS: [RunSet; 2] = [RunSet::Recorded, RunSet::Now];

/// Makes every run of `ready`, reporting each to `report_to` as it ends.
/// Cancelling `stop` ends them early.
pub(super) async fn all(
    ready: &Arc<Ready>,
    stop: CancellationToken,
    report_to: &ActorHandle,
) -> RunsFinished {
    let plan = &ready.plan;
    let (came_in, mut comes_in) = mpsc::unbounded_channel();
    let runs = Arc::new(Runs {
        ready: Arc::clone(ready),
        stop,
        came_in,
    });
    let running = bench::run(
        ready.launch.ai.runtime(),
        runs,
        // The two sets alternate, so that a busy server or an edit to the
        // files meets both alike.
        bench::schedule(plan.sets(), plan.times),
        plan.at_once,
    );
    let report = |run| {
        report_to.send(RunFinished {
            batch: plan.batch.clone(),
            run,
        })
    };
    tokio::pin!(running);
    let finished = loop {
        tokio::select! {
            finished = &mut running => break finished,
            Some(run) = comes_in.recv() => report(run).await,
        }
    };
    // What came in as the last run did.
    while let Ok(run) = comes_in.try_recv() {
        report(run).await;
    }
    let mut runs = finished.unwrap_or_else(|error| {
        tracing::debug!(%error, "the runs did not finish");
        Vec::new()
    });
    runs.sort_by_key(|run| (run.set, run.number));
    let (rate, rate_now) = (rate(&runs, RunSet::Recorded), rate(&runs, RunSet::Now));
    RunsFinished {
        batch: plan.batch.clone(),
        rate,
        rate_now,
        change: rate
            .zip(rate_now)
            .map(|(before, after)| RateChange::between(before, after)),
        runs,
        folder: plan.folder.clone(),
        removed: 0,
        removed_bytes: 0,
    }
}

/// How many of the runs of `set` that answered in full passed. A run that did
/// not finish says nothing about the answer, and one that the token limit cut
/// off can miss a check for want of room, so neither is counted.
fn rate(runs: &[Run], set: RunSet) -> Option<PassRate> {
    let of_set = || runs.iter().filter(|run| run.set == set && !run.cut_off);
    let count = |holds: fn(&RunEnding) -> bool| of_set().filter(|r| holds(&r.ending)).count();
    let passed = count(|ending| matches!(ending, RunEnding::Passed));
    let failed = count(|ending| matches!(ending, RunEnding::Failed(_)));
    PassRate::of(passed, passed + failed)
}

/// Everything the runs of a batch share.
struct Runs {
    ready: Arc<Ready>,
    stop: CancellationToken,
    /// Told of each run as it ends.
    came_in: mpsc::UnboundedSender<Run>,
}

impl Trials for Runs {
    type Score = Run;

    fn run(self: Arc<Self>, trial: Trial) -> BoxFuture<'static, Run> {
        Box::pin(async move {
            let started = Instant::now();
            let set = set_of(trial);
            let mut run = self.one(set, trial.number).await;
            run.set = set;
            run.took = started.elapsed();
            run
        })
    }

    fn lost(&self, trial: Trial) -> Run {
        let mut run = broke(trial.number, "the run stopped unexpectedly; see the log");
        run.set = set_of(trial);
        run
    }

    fn came_in(&self, run: &Run, _done: usize, _of: usize) {
        // Nobody listening means the actor has gone, and so will the runs.
        let _ = self.came_in.send(run.clone());
    }
}

/// The set that `trial` is a run of.
fn set_of(trial: Trial) -> RunSet {
    SETS.get(trial.case).copied().unwrap_or_default()
}

/// A run that did not finish.
fn broke(number: usize, why: impl Into<String>) -> Run {
    Run::new(number, RunEnding::Broke { why: why.into() })
}

impl Runs {
    /// One run, from its copy of the files to what came of it.
    async fn one(&self, set: RunSet, number: usize) -> Run {
        let launch = &self.ready.launch;
        if self.stop.is_cancelled() {
            return Run::new(number, RunEnding::Stopped);
        }
        // A runtime of its own would take the turn. The one it is made
        // beside is on its way down, or was told to take no more.
        let admits = launch.ai.admission_state();
        if admits != crate::introspection::AdmissionState::Running {
            return broke(number, ActonAIError::turns_not_admitted(admits).to_string());
        }
        let launched = tokio::select! {
            launched = launch.launch(set, Some(number)) => launched,
            () = self.stop.cancelled() => return Run::new(number, RunEnding::Stopped),
        };
        match launched {
            Ok(launched) => {
                let run = self.on(set, number, &launched).await;
                // A run that was stopped ends here: its request is cut off
                // with its runtime.
                launched.end().await;
                run
            }
            Err(why) => broke(number, why),
        }
    }

    /// One run on its own runtime.
    async fn on(&self, set: RunSet, number: usize, launched: &Launched) -> Run {
        let id = TurnId::new();
        let file = self.record_file(set, number);
        let files = Files {
            record: Some(file.clone()),
            trajectory: None,
            secrets: launched.ai.secrets().await.to_vec(),
            live: LiveSecrets::of(&launched.ai),
        };
        let once = Once {
            ai: &launched.ai,
            prompt: self.prompt(set, launched),
            answer: None,
            recording: Some(Recording::start(&launched.ai, id, files).await),
            stop: self.stop.clone(),
        };
        let ended = once::run(once, |moment| self.meta(set, number, launched, moment)).await;
        let (written, record) = match ended.kept {
            Some(Kept {
                record: Some(record),
                written: Ok(written),
            }) => (written, record),
            Some(Kept {
                written: Err(error),
                ..
            }) if matches!(ended.ending, Ending::Stopped) => {
                tracing::debug!(%error, "a stopped run's record could not be kept");
                return Run::new(number, RunEnding::Stopped);
            }
            // Without its record a run cannot be checked for the tools it
            // called, and one that nobody can read back is not a pass.
            Some(Kept {
                written: Err(error),
                ..
            }) => return broke(number, error.to_string()),
            Some(Kept { record: None, .. }) | None => {
                return broke(number, "the run kept no record")
            }
        };
        let mut run = Run::new(number, RunEnding::Stopped);
        run.record = written.record;
        run.usage = record.usage;
        run.cost_microusd = record.cost.as_ref().map(|cost| cost.total_microusd);
        run.unreported = record.rounds.iter().any(RoundRecord::is_unreported);
        run.tool_calls = record
            .tool_calls
            .iter()
            .map(|call| call.name.clone())
            .collect();
        match ended.ending {
            Ending::Answered(response, _) => {
                let seen = Observed::new(&response.text).with_tool_calls(&record.tool_calls);
                let failures = self.ready.case.expect.failures(&seen);
                run.ending = if self.ready.case.expect.is_empty() {
                    RunEnding::Answered
                } else if failures.is_empty() {
                    RunEnding::Passed
                } else {
                    RunEnding::Failed(failures)
                };
                run.cut_off = response.is_truncated();
                run.answer = Some(response.text);
            }
            Ending::Failed(error) => {
                run.ending = RunEnding::Broke {
                    why: error.to_string(),
                };
            }
            Ending::Stopped => {}
        }
        run
    }

    /// The turn, as the runs send it.
    fn prompt(&self, set: RunSet, launched: &Launched) -> PromptBuilder {
        let Ready { case, launch, .. } = &*self.ready;
        let sent = &launch.side(set).sent;
        let input = case.input.clone().unwrap_or_default();
        let mut prompt = launched
            .ai
            .prompt(input.clone())
            .wait_for_room()
            .reads_first(ReadsFirst::as_before(case.known_files.clone()));
        match (&sent.system, &launch.system) {
            (Some(system), _) => {
                // It has the date it was sent with. The agents the run hands
                // work to are still told today's.
                prompt = prompt.date_in_prompt(false);
                if !system.is_empty() {
                    prompt = prompt.system(system);
                }
            }
            (None, Some(system)) => prompt = prompt.system(system),
            (None, None) => {}
        }
        if let Some(sampling) = sent.sampling.clone().filter(|sent| !sent.is_empty()) {
            prompt = prompt.sampling(sampling);
        }
        if let Some(most) = sent.max_rounds {
            prompt = prompt.max_tool_rounds(most);
        }
        if !case.history.is_empty() {
            let said = case.history.iter().map(Said::to_message);
            prompt = prompt.messages(said.chain([Message::user(input)]));
        }
        prompt
    }

    /// Where a run's record goes, by the name `eval` would give it.
    fn record_file(&self, set: RunSet, number: usize) -> PathBuf {
        self.ready
            .launch
            .side(set)
            .folder
            .join("records")
            .join(format!("0001-{}-t{number}.json", self.ready.case.id))
    }

    /// What a run's record says of it: how it ended, and what it ran under.
    fn meta<'a>(
        &'a self,
        set: RunSet,
        number: usize,
        launched: &Launched,
        moment: Moment<'_>,
    ) -> RunMeta<'a> {
        let Ready { case, launch, .. } = &*self.ready;
        let Standing {
            status,
            error,
            stop_reason,
            answer,
        } = moment.standing;
        RunMeta {
            id: moment.id.to_string(),
            acton_ai_version: env!("CARGO_PKG_VERSION"),
            command: "eval",
            job: "chat",
            session: None,
            agent: launch.side(set).sent.agent.as_ref(),
            status,
            error,
            stop_reason,
            answer,
            provider: ProviderMeta::from_config(
                &launched.ai,
                &launched.config,
                launched.ai.default_provider_name(),
            ),
            settings: Settings {
                max_tool_rounds: moment.max_tool_rounds,
                workspace: launched.workspace.clone(),
                approval: match launch.tools {
                    ToolsRun::Unasked | ToolsRun::Allowlist => ApprovalMode::Auto,
                    _ => ApprovalMode::Deny,
                },
                sandbox: launched.ai.sandbox_config().is_some(),
                instruction_files: Vec::new(),
                memory: None,
                tool_history: None,
            },
            input: Input {
                params: std::collections::BTreeMap::new(),
                stdin: case.input.as_deref(),
            },
            eval: Some(EvalRef {
                case: &case.id,
                trial: number,
            }),
            config: ConfigMeta {
                file: launch
                    .how
                    .file
                    .as_ref()
                    .map(|file| std::path::absolute(file).unwrap_or_else(|_| file.clone())),
                effective: crate::config::scrub::scrub_secrets(launched.config.clone()),
            },
            platform: Platform::current(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::case::CheckFailure;

    #[test]
    fn an_answer_the_token_limit_cut_off_is_in_no_rate() {
        let run = |number, passes, cut_off| {
            let ending = if passes {
                RunEnding::Passed
            } else {
                RunEnding::Failed(vec![CheckFailure::NotJson])
            };
            let mut run = Run::new(number, ending);
            run.cut_off = cut_off;
            run
        };
        let runs = [
            run(1, true, false),
            run(2, false, false),
            run(3, false, true),
            run(4, true, true),
        ];

        let counted = |runs| rate(runs, RunSet::Recorded).map(|rate| (rate.passed, rate.of));
        assert_eq!(counted(&runs), Some((1, 2)));
        assert_eq!(counted(&runs[2..]), None);
    }
}
