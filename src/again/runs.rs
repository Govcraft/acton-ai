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
use super::{PassRate, Run, RunEnding, RunFinished, RunsFinished, ToolsRun};
use crate::case::{Observed, Speaker};
use crate::config::ApprovalMode;
use crate::error::ActonAIError;
use crate::messages::Message;
use crate::prompt::PromptBuilder;
use crate::record::meta::{
    ConfigMeta, EvalRef, Input, Platform, ProviderMeta, RunMeta, RunStatus, Settings,
};
use crate::record::writer::{Files, LiveSecrets, Recording};
use crate::stream::CollectedResponse;
use crate::types::TurnId;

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
        bench::schedule(1, plan.times),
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
    runs.sort_by_key(|run| run.number);
    RunsFinished {
        batch: plan.batch.clone(),
        rate: rate(&runs),
        runs,
        folder: plan.folder.clone(),
        removed: 0,
        removed_bytes: 0,
    }
}

/// How many of the runs that answered passed. A run that did not finish
/// says nothing about the answer, so it is not counted.
fn rate(runs: &[Run]) -> Option<PassRate> {
    let count = |holds: fn(&RunEnding) -> bool| runs.iter().filter(|r| holds(&r.ending)).count();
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
            let mut run = self.one(trial.number).await;
            run.took = started.elapsed();
            run
        })
    }

    fn lost(&self, trial: Trial) -> Run {
        broke(trial.number, "the run stopped unexpectedly; see the log")
    }

    fn came_in(&self, run: &Run, _done: usize, _of: usize) {
        // Nobody listening means the actor has gone, and so will the runs.
        let _ = self.came_in.send(run.clone());
    }
}

/// A run that did not finish.
fn broke(number: usize, why: impl Into<String>) -> Run {
    Run::new(number, RunEnding::Broke { why: why.into() })
}

impl Runs {
    /// One run, from its copy of the files to what came of it.
    async fn one(&self, number: usize) -> Run {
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
            launched = launch.launch(Some(number)) => launched,
            () = self.stop.cancelled() => return Run::new(number, RunEnding::Stopped),
        };
        match launched {
            Ok(launched) => {
                let run = self.on(number, &launched).await;
                // A run that was stopped ends here: its request is cut off
                // with its runtime.
                launched.end().await;
                run
            }
            Err(why) => broke(number, why),
        }
    }

    /// One run on its own runtime.
    async fn on(&self, number: usize, launched: &Launched) -> Run {
        let id = TurnId::new();
        let file = self.record_file(number);
        let files = Files {
            record: Some(file.clone()),
            trajectory: None,
            secrets: launched.ai.secrets().await.to_vec(),
            live: LiveSecrets::of(&launched.ai),
        };
        let recording = Recording::start(&launched.ai, id.clone(), files).await;
        let prompt = self
            .prompt(launched)
            .turn_id(id.clone())
            .record(&recording.recorder);
        let rounds = prompt.current_max_tool_rounds();
        let meta = |outcome| self.meta(number, launched, id.to_string(), rounds, outcome);
        // Written as the run goes, so one that is killed leaves its record.
        recording.keep_as_it_goes(&meta(Outcome::Running)).await;

        let answered = tokio::select! {
            answered = prompt.collect() => Some(answered),
            () = self.stop.cancelled() => None,
        };
        let outcome = match &answered {
            Some(Ok(response)) => Outcome::Answered(response),
            Some(Err(error)) => Outcome::Failed(error),
            None => Outcome::Stopped,
        };
        let (written, record) = match recording.finish_and_keep(&meta(outcome)).await {
            Ok(kept) => kept,
            // Without its record a run cannot be checked for the tools it
            // called, and one that nobody can read back is not a pass.
            Err(error) if answered.is_some() => return broke(number, error.to_string()),
            Err(error) => {
                tracing::debug!(%error, "a stopped run's record could not be kept");
                return Run::new(number, RunEnding::Stopped);
            }
        };
        let mut run = Run::new(number, RunEnding::Stopped);
        run.record = written.record;
        run.usage = record.usage;
        run.cost_microusd = record.cost.as_ref().map(|cost| cost.total_microusd);
        run.tool_calls = record
            .tool_calls
            .iter()
            .map(|call| call.name.clone())
            .collect();
        match answered {
            Some(Ok(response)) => {
                let seen = Observed::new(&response.text).with_tool_calls(&record.tool_calls);
                let failures = self.ready.case.expect.failures(&seen);
                run.ending = if self.ready.case.expect.is_empty() {
                    RunEnding::Answered
                } else if failures.is_empty() {
                    RunEnding::Passed
                } else {
                    RunEnding::Failed(failures)
                };
                run.answer = Some(response.text);
            }
            Some(Err(error)) => {
                run.ending = RunEnding::Broke {
                    why: error.to_string(),
                };
            }
            None => {}
        }
        run
    }

    /// The turn, as the runs send it.
    fn prompt(&self, launched: &Launched) -> PromptBuilder {
        let Ready { case, launch, .. } = &*self.ready;
        let input = case.input.clone().unwrap_or_default();
        let mut prompt = launched.ai.prompt(input.clone());
        match (&launch.sent.system, &launch.system) {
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
        if let Some(sampling) = launch.sent.sampling.clone().filter(|sent| !sent.is_empty()) {
            prompt = prompt.sampling(sampling);
        }
        if let Some(most) = launch.sent.max_rounds {
            prompt = prompt.max_tool_rounds(most);
        }
        if !case.history.is_empty() {
            let said = case.history.iter().map(|said| match said.role {
                Speaker::User => Message::user(said.content.clone()),
                Speaker::Assistant => Message::assistant(said.content.clone()),
            });
            prompt = prompt.messages(said.chain([Message::user(input)]));
        }
        prompt
    }

    /// Where a run's record goes, by the name `eval` would give it.
    fn record_file(&self, number: usize) -> PathBuf {
        self.ready
            .plan
            .folder
            .join("records")
            .join(format!("0001-{}-t{number}.json", self.ready.case.id))
    }

    /// What a run's record says of it: how it ended, and what it ran under.
    fn meta<'a>(
        &'a self,
        number: usize,
        launched: &Launched,
        id: String,
        max_tool_rounds: usize,
        outcome: Outcome<'_>,
    ) -> RunMeta<'a> {
        let Ready { case, launch, .. } = &*self.ready;
        let (status, error, stop_reason, answer) = match outcome {
            Outcome::Running => (RunStatus::Running, None, None, None),
            Outcome::Stopped => (RunStatus::Stopped, None, None, None),
            Outcome::Failed(error) => (RunStatus::Failed, Some(error.to_string()), None, None),
            Outcome::Answered(response) => (
                RunStatus::Completed,
                None,
                Some(response.stop_reason),
                Some(serde_json::json!({ "text": response.text })),
            ),
        };
        RunMeta {
            id,
            acton_ai_version: env!("CARGO_PKG_VERSION"),
            command: "eval",
            job: "chat",
            session: None,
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
                max_tool_rounds,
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

/// How a run stands, for its record.
#[derive(Clone, Copy)]
enum Outcome<'a> {
    Running,
    Answered(&'a CollectedResponse),
    Failed(&'a ActonAIError),
    Stopped,
}
