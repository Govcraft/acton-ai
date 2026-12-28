//! An evaluation that is ready to run.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use acton_reactive::prelude::*;
use runtime::sync::CancellationToken;
use tokio::time::{timeout, Instant};

use super::place::Place;
use super::running::{self, EndEvaluation, EvaluationOver, RanToEnd, RunToEnd, Running};
use super::setup::{notices, EvalNotice, EvalSetup, EvaluationError, EvaluationErrorKind};
use super::trial::{input_of, Plan, RECORDS_DIR};
use crate::facade::{ActonAI, FinalUsage};
use crate::heap::on_heap;
use crate::job::{Job, JobFacts, JobSetup, Out};
use crate::providers::ProviderLocation;
use crate::types::EvalId;

/// How long a caller waits for the end: as long as the trials take.
///
/// A year stands in for "no limit". Each trial is bounded by its own run's
/// limits, not by this.
const PATIENCE: Duration = Duration::from_secs(365 * 24 * 60 * 60);

/// How long the actor has to stop once nothing of it runs.
const LONGEST_GOODBYE: Duration = Duration::from_secs(1);

/// A job set up to run over a dataset. No model has been asked anything yet.
///
/// [`run`](Self::run) waits for the end. An actor sends
/// [`StartEvaluation`](super::StartEvaluation) to the
/// [`handle`](Self::handle) instead, and hears each trial as it goes. One
/// evaluation runs once.
///
/// ```no_run
/// use acton_ai::eval::{DatasetFile, EvalSetup, Evaluation, EvaluationError};
/// use acton_ai::job::JobSetup;
/// use std::time::Duration;
///
/// async fn evaluate(job: JobSetup, cases: DatasetFile) -> Result<bool, EvaluationError> {
///     let setup = EvalSetup::new(cases).trials(3).at_once(4).out("eval/main");
///     let evaluation = Evaluation::prepare(job, setup).await?;
///     let over = evaluation.run().await?;
///     evaluation.shutdown(Duration::from_secs(10)).await;
///
///     for reason in &over.results.verdict.reasons {
///         println!("{reason}");
///     }
///     Ok(over.results.verdict.passed)
/// }
/// ```
pub struct Evaluation {
    plan: Arc<Plan>,
    actor: ActorHandle,
}

impl fmt::Debug for Evaluation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Evaluation")
            .field("id", &self.plan.id)
            .field("job", &self.plan.job)
            .finish_non_exhaustive()
    }
}

/// Whether a model there shares one machine with whatever else is asked of
/// it.
const fn is_a_machine_of_theirs(location: &ProviderLocation) -> bool {
    matches!(
        location,
        ProviderLocation::ThisMachine | ProviderLocation::PrivateNetwork { .. }
    )
}

impl Evaluation {
    /// Starts `job` and looks for whatever would be wrong with every trial,
    /// before any of them is paid for.
    ///
    /// The job is the evaluation's alone, and runs as many trials at once as
    /// `setup` says, whatever `job` says.
    ///
    /// # Errors
    ///
    /// [`EvaluationErrorKind`] says what is in the way. Nothing is left
    /// running then.
    pub async fn prepare(job: JobSetup, setup: EvalSetup) -> Result<Self, EvaluationError> {
        on_heap(|| Self::preparing(job, setup, None, false)).await
    }

    /// The same beside an engine the program has already, on that engine's
    /// books and under its spending cap. See
    /// [`Job::start_beside`](crate::job::Job::start_beside).
    ///
    /// # Errors
    ///
    /// As [`prepare`](Self::prepare).
    pub async fn prepare_beside(
        job: JobSetup,
        setup: EvalSetup,
        engine: &ActonAI,
    ) -> Result<Self, EvaluationError> {
        on_heap(|| Self::preparing(job, setup, Some(engine), false)).await
    }

    /// With `alone_on_a_machine`, a model on this machine or this network
    /// has one trial at a time, whatever `setup` says.
    pub(super) async fn preparing(
        job: JobSetup,
        setup: EvalSetup,
        beside: Option<&ActonAI>,
        alone_on_a_machine: bool,
    ) -> Result<Self, EvaluationError> {
        setup.check()?;
        let place = match setup.out.clone() {
            None => None,
            Some(out) => {
                let path = out.join(RECORDS_DIR);
                let no_folder = |why: String| EvaluationErrorKind::NoFolder { path, why };
                let looking = tokio::task::spawn_blocking(move || {
                    std::fs::create_dir_all(out.join(RECORDS_DIR)).map(|()| Place::look(out))
                });
                let looked = looking.await.map_err(std::io::Error::other);
                let looked = looked.and_then(|looked| looked);
                Some(looked.map_err(|error| no_folder(error.to_string()))?)
            }
        };
        let job = job.at_once(setup.at_once).made_by("eval");
        let job = match beside {
            Some(engine) => Job::start_beside(job, engine).await?,
            None => Job::start(job).await?,
        };
        let cases = &setup.dataset.dataset.cases;
        let unusable = cases
            .iter()
            .find(|case| job.message(&input_of(case)).is_err());
        if let Some(case) = unusable {
            let kind = EvaluationErrorKind::NoInput {
                case: case.id.clone(),
                job: job.facts().job,
            };
            // The failure to report is the one that is in the way.
            let _usage = job.shutdown(LONGEST_GOODBYE).await;
            return Err(kind.into());
        }

        let alone = alone_on_a_machine
            && job
                .engine()
                .provider_info(&job.facts().provider)
                .is_some_and(|provider| is_a_machine_of_theirs(&provider.location));
        let mut runtime = job.engine().runtime().clone();
        let keys_at_start = job.engine().secrets().await;
        let plan = Arc::new(Plan {
            id: EvalId::new(),
            job,
            bar: setup.in_force(),
            cases: setup.dataset.dataset.cases,
            dataset: setup.dataset.info,
            trials: setup.trials,
            at_once: if alone { 1 } else { setup.at_once },
            place,
            grader: setup.grader,
            baseline: setup.baseline,
            keys_at_start,
        });
        let mut actor = runtime.new_actor_with_name::<Running>("evaluation".to_string());
        running::configure(&mut actor, &plan);
        let actor = actor.start().await;
        Ok(Self { plan, actor })
    }

    /// Its ID, as its messages and its results name it.
    #[must_use]
    pub fn id(&self) -> &EvalId {
        &self.plan.id
    }

    /// What was settled as its job started.
    #[must_use]
    pub fn facts(&self) -> JobFacts {
        self.plan.job.facts()
    }

    /// What a person should know of the cases before the trials are paid
    /// for.
    #[must_use]
    pub fn notices(&self) -> Vec<EvalNotice> {
        let facts = self.plan.job.facts();
        notices(&self.plan.cases, &facts.live_tools, &facts.tools)
    }

    /// How many trials there are to run.
    #[must_use]
    pub fn trials(&self) -> usize {
        self.plan.planned()
    }

    /// The actor that takes [`StartEvaluation`](super::StartEvaluation),
    /// [`StopEvaluation`](super::StopEvaluation) and
    /// [`ReadEvaluation`](super::ReadEvaluation).
    #[must_use]
    pub const fn handle(&self) -> &ActorHandle {
        &self.actor
    }

    /// What its trials share.
    pub(super) const fn plan(&self) -> &Arc<Plan> {
        &self.plan
    }

    /// The runtime of its job, for an actor of the command that listens.
    pub(crate) fn runtime(&self) -> ActorRuntime {
        self.plan.job.engine().runtime().clone()
    }

    /// Runs every trial and returns what they came to. A bar that was missed
    /// is in the [verdict](super::EvalResults::verdict) and is no error.
    ///
    /// Dropping the future stops the trials.
    ///
    /// # Errors
    ///
    /// When it was [started before](EvaluationErrorKind::StartedAlready) or
    /// has [stopped](EvaluationErrorKind::Stopped).
    pub async fn run(&self) -> Result<EvaluationOver, EvaluationError> {
        let stop = CancellationToken::new();
        let _stops_when_dropped = Out(stop.clone());
        let asked = self.actor.ask_with_timeout(RunToEnd { stop }, PATIENCE);
        match asked.await {
            Ok(RanToEnd { result }) => result.map(|over| *over),
            Err(error) => {
                tracing::debug!(%error, "the evaluation did not answer");
                Err(EvaluationErrorKind::Stopped.into())
            }
        }
    }

    /// Stops the trials that run, waits for whoever listens to be told, and
    /// stops the job. Returns what the job used.
    ///
    /// It takes about `limit` at the most.
    /// [`FinalUsage::settled`] says whether everything was over by then. For
    /// an evaluation [beside](Self::prepare_beside) an engine the usage is
    /// the engine's.
    pub async fn shutdown(self, limit: Duration) -> FinalUsage {
        let until = Instant::now() + limit;
        if let Err(error) = self.actor.ask_with_timeout(EndEvaluation, limit).await {
            tracing::warn!(%error, id = %self.plan.id, "not every trial was over");
        }
        // What is left of it goes with its runtime.
        let left = until.saturating_duration_since(Instant::now());
        match timeout(left.min(LONGEST_GOODBYE), self.actor.stop()).await {
            Ok(Ok(())) => {}
            Ok(Err(error)) => tracing::debug!(%error, "the actor of an evaluation"),
            Err(_) => tracing::debug!("an evaluation was left to its runtime to stop"),
        }
        let left = until.saturating_duration_since(Instant::now());
        self.plan.job.stop(left).await
    }
}
