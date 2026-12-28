//! Running a job of the configuration from a program.
//!
//! A job is a named prompt under `[jobs]` with its own tools, limits and
//! answer format. The `acton-ai run-job` command runs one from a terminal.
//! [`Job`] runs one from a program, by the same rules: the command is made
//! of what is here.
//!
//! ```rust,no_run
//! use std::path::Path;
//! use std::time::Duration;
//!
//! use acton_ai::job::{Job, JobEnding, JobInput, JobSetup};
//!
//! # async fn triage(ticket: String) -> Result<(), Box<dyn std::error::Error>> {
//! let file = Path::new("/work/acton-ai.toml");
//! let config = acton_ai::config::from_path(file)?;
//! let setup = JobSetup::new(config, "triage", "/work/project").settings_file(file);
//! let job = Job::start(setup).await?;
//!
//! let done = job.run(JobInput::text(ticket).param("lang", "en")).await?;
//! match done.ending {
//!     JobEnding::Answered(answer) => println!("{}", answer.text()),
//!     JobEnding::Failed(error) => eprintln!("{error}"),
//!     _ => {}
//! }
//!
//! let used = job.shutdown(Duration::from_secs(10)).await;
//! used.stopped?;
//! # Ok(())
//! # }
//! ```
//!
//! A program whose `main` starts jobs has to begin with
//! [`run_if_sandbox_child`](crate::tools::sandbox::process::runner::run_if_sandbox_child),
//! as [`safe_defaults`](crate::safe_defaults) explains.
//!
//! # From an actor
//!
//! A front end does not wait in a handler. It sends [`RunJob`] to
//! [`Job::handle`], hears [`JobStarted`] at once, then what a chat's front
//! end hears of a turn, and one [`JobFinished`] at the end. [`StopJob`] ends
//! a run early.
//!
//! ```rust,no_run
//! use acton_ai::conversation::StreamToken;
//! use acton_ai::job::{Job, JobFinished, JobInput, JobStarted, RunJob, StopJob};
//! use acton_ai::prelude::*;
//!
//! #[acton_actor]
//! struct Screen;
//!
//! # async fn show(
//! #     app: &mut ActorRuntime,
//! #     job: &Job,
//! #     ticket: String,
//! # ) -> Result<(), Box<dyn std::error::Error>> {
//! let mut screen = app.new_actor::<Screen>();
//! screen.act_on_sync::<StreamToken>(|_, ctx| print!("{}", ctx.message().text));
//! screen.act_on_sync::<JobFinished>(|_, ctx| println!("\n{:?}", ctx.message().ending));
//! let screen = screen.start().await;
//!
//! let runs = job.handle().ok_or("the job has stopped")?;
//! let run = RunJob::new(JobInput::text(ticket), &screen);
//! let id = run.run().clone();
//! let JobStarted { result, .. } = runs.ask(run).await?;
//! result?;
//!
//! // Later, if the person has seen enough:
//! runs.send(StopJob { run: id }).await;
//! # Ok(())
//! # }
//! ```
//!
//! # What keeps a job safe
//!
//! Nobody is there to ask while a job runs, so these hold without being
//! asked for:
//!
//! - A tool call that could change something is refused, and the model is
//!   told why, unless the tool was approved in writing: by the job's own
//!   `tools`, or by `[tool_policy] allow`. A written `deny` comes before
//!   both. `approval = "auto"` counts only with [`JobSetup::follow_auto`].
//! - `"*"` in `tools` means the built-in tools. A tool that is listed and
//!   that nothing provides stops the start.
//! - The tools whose answers change from day to day, `web_search` and
//!   `latest_release`, are there only when the job names them.
//! - A job that proposes a tool call runs none, and starts no MCP server
//!   and no skill.
//! - The job is told neither the date nor the project's saved facts, unless
//!   the setup says so.
//! - The tools are held to the workspace and kept out of what
//!   [`SafeStart`](crate::safe_defaults::SafeStart) closes.
//! - A run's record holds no keys, and says which settings were in force.
//! - A provider on a ChatGPT plan that nobody is signed in to is an error
//!   before any work. Nothing opens a browser.
//! - The rules stay as they are for as long as the job is there, whatever
//!   happens to the configuration file. The next [`Job::start`] goes by the
//!   configuration it is given.
//!
//! # Runs at once
//!
//! The runs of a job share a folder, so one goes at a time unless
//! [`JobSetup::at_once`] says otherwise. A run over the limit is refused as
//! [busy](JobErrorKind::Busy), never queued. A tool that runs the very job
//! it was called from is therefore refused, and does not wait for itself. It
//! may start another [`Job`], which has a count of its own. A job that keeps
//! starting new ones is ended by nothing but a spending cap: start them
//! [beside](Job::start_beside) an engine that has one.

mod ended;
mod error;
mod input;
pub(crate) mod once;
pub(crate) mod ready;
pub(crate) mod rules;
mod runs;
mod setup;

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use acton_reactive::prelude::*;
use runtime::sync::CancellationToken;
use tokio::time::{timeout, Instant};

use crate::audit::ContextSource;
use crate::config::ApprovalMode;
use crate::error::ActonAIError;
use crate::facade::{ActonAI, FinalUsage};
use crate::heap::on_heap;
use crate::instructions::LeftOutInstructions;
use crate::llm::SamplingParams;
use crate::messages::Content;
use crate::record::MemoryUse;
use crate::safe_defaults::Safeguards;

use ready::Ready;
pub(crate) use runs::Out;
use runs::{EndRuns, JobRuns, RanToEnd, RunToEnd};

pub use ended::{JobAnswer, JobEnding, JobFiles, JobFinished};
pub use error::{AnswerFileHolds, JobError, JobErrorKind};
pub use input::JobInput;
pub use rules::JobOverrides;
pub use runs::{JobStarted, RunJob, StopJob};
pub use setup::JobSetup;

/// How long [`Job::run`] waits for the end of its run: as long as that
/// takes. A run is bounded by its own limits, and a year stands in for
/// "no limit".
const PATIENCE: Duration = Duration::from_secs(365 * 24 * 60 * 60);

/// A job that was started and takes input. See the [module](self).
///
/// It has a runtime of its own, because some of its rules hold only when
/// they are set as a runtime starts, and have to hold for an agent the job
/// hands work to as well. [Shut it down](Self::shutdown) when it is done
/// with: dropping it leaves the runtime there.
pub struct Job {
    ready: Arc<Ready>,
    runs: SupervisedChild,
    /// Who keeps `runs` going.
    kept: SupervisorHandle,
}

impl fmt::Debug for Job {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Job").field("ready", &self.ready).finish()
    }
}

/// What was settled as a job started, for whoever shows it.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct JobFacts {
    /// The job's name.
    pub job: String,
    /// The provider it asks.
    pub provider: String,
    /// The model that provider has.
    pub model: Option<String>,
    /// The sampling settings of every request, before the provider's own.
    pub sampling: SamplingParams,
    /// Every tool the job is offered.
    pub tools: Vec<String>,
    /// Which tools whose answers change from day to day the job names, and
    /// so has.
    pub live_tools: Vec<String>,
    /// The folder its tools work in.
    pub workspace: PathBuf,
    /// What happens to a call that nobody approved in writing and that
    /// could change something. Under `ask` it is refused as well, since
    /// nobody is there.
    pub approval: ApprovalMode,
    /// The `AGENTS.md` files in the job's system prompt.
    pub instruction_files: Vec<ContextSource>,
    /// Those that are there and were not used, each with the reason.
    pub instructions_left_out: Vec<LeftOutInstructions>,
    /// The project facts the job is told. `None` for one that is told none.
    pub memory: Option<MemoryUse>,
    /// The trail its tool calls are written to, when there is one. A job
    /// that stands [beside](Job::start_beside) an audited engine has a trail
    /// of its own next to that engine's, because a trail has one writer.
    pub audit: Option<PathBuf>,
    /// What holds the job's built-in tools.
    pub safeguards: Safeguards,
}

/// Holds [`JobRuns`], and starts it again should it stop.
#[acton_actor]
struct RunsKept;

impl Job {
    /// Reads what the job names, settles its rules and starts its runtime,
    /// with its MCP servers and skills.
    ///
    /// # Errors
    ///
    /// When the job cannot run as it was written: [`JobErrorKind`] says
    /// what is in the way. A start that fails leaves nothing running.
    pub async fn start(setup: JobSetup) -> Result<Self, JobError> {
        on_heap(|| Self::starting(setup, None)).await
    }

    /// The same beside an engine the program has already.
    ///
    /// The job counts on that engine's books and under its spending cap, and
    /// uses its ChatGPT sign-in. Where both have a provider of the same name at
    /// the same address with the same `requests_per_minute`, they share that
    /// limit. It starts no run once the engine drains or
    /// is paused. The engine's own tools, policy and conversations are not
    /// the job's. Shut the job down before the engine.
    ///
    /// The job's own `[budget]`, `[checkpoint]`, `[introspection]` and
    /// `[telemetry]` are left out: the engine has those for both. Name the
    /// providers alike in both, since a request is priced by its provider's
    /// name.
    ///
    /// # Errors
    ///
    /// As [`start`](Self::start).
    pub async fn start_beside(setup: JobSetup, engine: &ActonAI) -> Result<Self, JobError> {
        on_heap(|| Self::starting(setup, Some(engine.clone()))).await
    }

    async fn starting(setup: JobSetup, beside: Option<ActonAI>) -> Result<Self, JobError> {
        let at_once = setup.at_once;
        Self::of(Ready::start(setup, beside).await?, at_once).await
    }

    /// The same job once more, beside this one and for one run at a time,
    /// with its tools in `workspace`. It goes by what was settled for this
    /// one, whatever has happened to the files that was read from.
    pub(crate) async fn once_more_in(&self, workspace: &Path) -> Result<Self, JobError> {
        let ready = on_heap(|| self.ready.once_more_in(workspace)).await?;
        Self::of(ready, 1).await
    }

    async fn of(ready: Ready, at_once: usize) -> Result<Self, JobError> {
        let ready = Arc::new(ready);
        match supervised(&ready, at_once).await {
            Ok((runs, kept)) => Ok(Self { ready, runs, kept }),
            Err(why) => {
                if let Err(error) = ready.ai.clone().shutdown().await {
                    tracing::debug!(%error, "the runtime of a job that did not start");
                }
                Err(ActonAIError::launch_failed(why).into())
            }
        }
    }

    /// Runs the job on `input` and returns what came of it: a run that
    /// failed is a [`JobFinished`] as well.
    ///
    /// Dropping the future stops the run. An actor sends [`RunJob`] instead
    /// of waiting here.
    ///
    /// # Errors
    ///
    /// When no run was made: there is [no input](JobErrorKind::NoInput), the
    /// job is [busy](JobErrorKind::Busy) or [stopping](JobErrorKind::Stopping).
    pub async fn run(&self, input: JobInput) -> Result<JobFinished, JobError> {
        self.run_until(input, &CancellationToken::new()).await
    }

    /// The same, for a caller that stops its runs together: each still ends
    /// with its [`JobFinished`] once `ended` is cancelled.
    pub(crate) async fn run_until(
        &self,
        input: JobInput,
        ended: &CancellationToken,
    ) -> Result<JobFinished, JobError> {
        let stopping = || JobError::from(JobErrorKind::Stopping);
        let runs = self.running().await.ok_or_else(stopping)?;
        // Its own, because it is cancelled when this run is over.
        let stop = ended.child_token();
        let _stops_when_dropped = Out(stop.clone());
        match runs
            .ask_with_timeout(RunToEnd { input, stop }, PATIENCE)
            .await
        {
            Ok(RanToEnd { result }) => result.map(|finished| *finished),
            Err(error) => {
                tracing::debug!(%error, "the job did not answer");
                Err(stopping())
            }
        }
    }

    /// The actor that takes [`RunJob`] and [`StopJob`]. `None` while it is
    /// being started again and once the job has stopped. Ask for it each
    /// time: a handle goes stale when its actor is started again.
    #[must_use]
    pub fn handle(&self) -> Option<ActorHandle> {
        self.runs.current()
    }

    /// The same, waiting for one that is being started again.
    async fn running(&self) -> Option<ActorHandle> {
        self.runs.clone().wait_running().await.ok()
    }

    /// What was settled at the start.
    #[must_use]
    pub fn facts(&self) -> JobFacts {
        self.ready.facts()
    }

    /// The message the model would be sent for `input`: the job's template
    /// filled in, or the text itself where there is no template.
    ///
    /// # Errors
    ///
    /// [`JobErrorKind::NoInput`] when there is neither.
    pub fn message(&self, input: &JobInput) -> Result<Content, JobError> {
        self.ready.message(input)
    }

    /// The system prompt every run is sent: the job's own, then the
    /// instruction files and the project facts it has. A line with the date
    /// follows it where the setup asked for that.
    #[must_use]
    pub fn system_prompt(&self) -> String {
        self.ready.system_prompt()
    }

    /// Lets nothing new in, stops the runs that are out, waits for their
    /// records, and stops the job's runtime. Returns what the job used.
    ///
    /// It takes about `limit` at the most.
    /// [`FinalUsage::settled`] says whether everything was over by then. For
    /// a job [beside](Self::start_beside) an engine the usage is the
    /// engine's.
    pub async fn shutdown(self, limit: Duration) -> FinalUsage {
        self.stop(limit).await
    }

    /// What [`shutdown`](Self::shutdown) does, for an evaluation, which lends
    /// the job to several tasks and so cannot give it up.
    pub(crate) async fn stop(&self, limit: Duration) -> FinalUsage {
        let until = Instant::now() + limit;
        if let Some(runs) = self.handle() {
            if let Err(error) = runs.ask_with_timeout(EndRuns, limit).await {
                tracing::warn!(%error, job = %self.ready.name(), "not every run was over");
            }
        }
        let left = || until.saturating_duration_since(Instant::now());
        // In this order, so that the actor's word that it has stopped does
        // not find its supervisor's mailbox closed.
        let stopping = async {
            let _gone_already = self.kept.unsupervise(self.runs.ern()).await;
            self.kept.stop().await
        };
        match timeout(left(), stopping).await {
            Ok(Ok(())) => {}
            Ok(Err(error)) => tracing::debug!(%error, "the keeper of a job's runs"),
            Err(_) => tracing::debug!("the runs of a job were left to its runtime to stop"),
        }
        let left = left();
        self.ready.ai.clone().shutdown_with_usage(left).await
    }

    /// The job's runtime, for the command, which keeps a session beside a
    /// run.
    pub(crate) fn engine(&self) -> &ActonAI {
        &self.ready.ai
    }

    /// The most tokens an answer may have, where one is set.
    pub(crate) fn answer_limit(&self) -> Option<u32> {
        self.ready.answer_limit()
    }

    /// What its provider is, as a record says it.
    pub(crate) fn provider_meta(&self) -> crate::record::meta::ProviderMeta {
        self.ready.provider_meta()
    }
}

/// Starts the actor that holds the runs, under a supervisor of its own.
async fn supervised(
    ready: &Arc<Ready>,
    at_once: usize,
) -> Result<(SupervisedChild, SupervisorHandle), String> {
    let mut runtime = ready.ai.runtime().clone();
    let kept = runtime.new_supervisor::<RunsKept>(SupervisionStrategy::OneForOne);
    let kept = kept.start().await;
    let config =
        ActorConfig::for_supervised_child("job_runs", kept.clone(), Some(runtime.broker()))
            .map_err(|error| error.to_string())?;
    let ready = Arc::clone(ready);
    let runs = kept
        .supervise_with::<JobRuns, _>(&runtime, config, move |runs| {
            runs::configure(runs, &ready, at_once);
        })
        .await
        .map_err(|error| error.to_string())?;
    Ok((runs, kept))
}
