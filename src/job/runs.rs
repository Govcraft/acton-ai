//! The actor that holds the runs of one job that are out.
//!
//! A run is a task of the actor's, off its mailbox, so that a stop reaches
//! the actor whatever the runs do. The actor knows which runs are out and
//! holds what stops each of them. It never starts a run again by itself: the
//! run's tools may have changed something already.

use std::collections::HashMap;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use acton_reactive::prelude::*;
use futures::future::BoxFuture;
use futures::FutureExt as _;
use runtime::sync::CancellationToken;
use tokio::time::Instant;

use super::error::{JobError, JobErrorKind};
use super::input::JobInput;
use super::ready::Ready;
use super::JobFinished;
use crate::error::ActonAIError;
use crate::messages::Content;
use crate::prompt::panic_message;
use crate::types::TurnId;

/// To a job: run it on this input, and tell this actor how it goes.
///
/// The answer is [`JobStarted`], at once. When it was taken, the actor named
/// here then hears what a chat's front end hears of a turn:
/// [`RoundStarted`](crate::conversation::RoundStarted),
/// [`StreamToken`](crate::conversation::StreamToken),
/// [`ToolStarted`](crate::conversation::ToolStarted) and
/// [`ToolEnded`](crate::conversation::ToolEnded), all of which name the run
/// by [`run`](Self::run). One [`JobFinished`] follows the last of them,
/// however the run ended.
///
/// The run is for that actor. If it stops, so does the run.
#[acton_message]
pub struct RunJob {
    run: TurnId,
    input: JobInput,
    report_to: ActorHandle,
}

impl RunJob {
    /// Runs the job on `input` and reports to `report_to`.
    #[must_use]
    pub fn new(mut input: JobInput, report_to: &ActorHandle) -> Self {
        Self {
            run: input.id.take().unwrap_or_default(),
            input,
            report_to: report_to.clone(),
        }
    }

    /// The run this makes.
    #[must_use]
    pub const fn run(&self) -> &TurnId {
        &self.run
    }
}

/// Reply to [`RunJob`].
#[acton_message]
pub struct JobStarted {
    /// The run that was asked for.
    pub run: TurnId,
    /// Why there is no such run, when there is none. No [`JobFinished`]
    /// follows then.
    pub result: Result<(), JobError>,
}

impl Request for RunJob {
    type Response = JobStarted;
}

/// To a job: stop this run. It still ends with its [`JobFinished`], once its
/// tools have let go. Nothing happens when the run is over.
#[acton_message]
pub struct StopJob {
    /// The run.
    pub run: TurnId,
}

/// Runs the job for a caller that waits for the end.
#[acton_message]
pub(super) struct RunToEnd {
    pub(super) input: JobInput,
    /// Cancelled when the caller has gone.
    pub(super) stop: CancellationToken,
}

/// How a [`RunToEnd`] ended, or why it did not begin.
#[acton_message]
pub(super) struct RanToEnd {
    pub(super) result: Result<Box<JobFinished>, JobError>,
}

impl Request for RunToEnd {
    type Response = RanToEnd;
}

/// Let nothing new in, stop the runs, and answer when the last is over.
#[acton_message]
pub(super) struct EndRuns;

/// Every run is over and its record finished.
#[acton_message]
pub(super) struct RunsEnded;

impl Request for EndRuns {
    type Response = RunsEnded;
}

/// To itself: a run is over.
#[acton_message]
struct RunOver {
    run: TurnId,
}

/// A run, or runs, that are out. They stop when this is let go of, so an
/// actor or a caller that goes leaves none behind.
#[derive(Debug)]
pub(crate) struct Out(pub(crate) CancellationToken);

impl Drop for Out {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// The runs of one job that are out. See the [module](self).
#[acton_actor]
pub(super) struct JobRuns {
    ready: Option<Arc<Ready>>,
    at_once: usize,
    out: HashMap<TurnId, Out>,
    ending: bool,
    /// Who waits for the last run to be over.
    waiting: Vec<OutboundEnvelope>,
}

/// Where a run says how it went.
enum Tells {
    /// An actor that hears it as it goes, and who asked for the run.
    AsItGoes {
        asker: OutboundEnvelope,
        front_end: ActorHandle,
    },
    /// Whoever waits for its end.
    AtTheEnd(OutboundEnvelope),
}

impl Tells {
    /// Says that the run `run` is on its way, and gives who hears what the
    /// model does. Said from the run itself, so it comes before all of that.
    async fn began(&self, run: &TurnId) -> Option<&ActorHandle> {
        match self {
            Self::AsItGoes { asker, front_end } => {
                let run = run.clone();
                asker
                    .send(JobStarted {
                        run,
                        result: Ok(()),
                    })
                    .await;
                Some(front_end)
            }
            Self::AtTheEnd(_) => None,
        }
    }

    /// Says that there is no run `run`.
    async fn refused(self, run: TurnId, error: JobError) {
        match self {
            Self::AsItGoes { asker, .. } => {
                let result = Err(error);
                asker.send(JobStarted { run, result }).await;
            }
            Self::AtTheEnd(asker) => asker.send(RanToEnd { result: Err(error) }).await,
        }
    }

    async fn finished(self, finished: JobFinished) {
        match self {
            Self::AsItGoes { front_end, .. } => front_end.send(finished).await,
            Self::AtTheEnd(asker) => {
                let result = Ok(Box::new(finished));
                asker.send(RanToEnd { result }).await;
            }
        }
    }
}

impl JobRuns {
    /// Lets the run `run` out, unless something is in its way. Returns the
    /// job and the message the model is to be sent.
    fn let_out(
        &mut self,
        run: &TurnId,
        input: &JobInput,
        stop: &CancellationToken,
    ) -> Result<(Arc<Ready>, Content), JobError> {
        let ready = match &self.ready {
            Some(ready) if !self.ending => Arc::clone(ready),
            _ => return Err(JobErrorKind::Stopping.into()),
        };
        ready.admits()?;
        if self.out.contains_key(run) {
            return Err(JobErrorKind::SameRun.into());
        }
        if self.out.len() >= self.at_once {
            let at_once = self.at_once;
            return Err(JobErrorKind::Busy { at_once }.into());
        }
        let message = ready.message(input)?;
        self.out.insert(run.clone(), Out(stop.clone()));
        Ok((ready, message))
    }

    /// Stops every run. Each stays out until its tools have let go.
    fn stop_all(&self) {
        for Out(stop) in self.out.values() {
            stop.cancel();
        }
    }

    /// Those who wait for the last run, once it is over.
    fn all_over(&mut self) -> Vec<OutboundEnvelope> {
        if self.out.is_empty() {
            std::mem::take(&mut self.waiting)
        } else {
            Vec::new()
        }
    }
}

type Runs = ManagedActor<Started, JobRuns>;

pub(super) fn configure(
    runs: &mut ManagedActor<Idle, JobRuns>,
    ready: &Arc<Ready>,
    at_once: usize,
) {
    runs.model.ready = Some(Arc::clone(ready));
    runs.model.at_once = at_once;

    runs.mutate_on::<RunJob>(|actor, ctx| {
        let RunJob {
            run,
            input,
            report_to,
        } = ctx.message().clone();
        let tells = Tells::AsItGoes {
            asker: ctx.reply_envelope(),
            front_end: report_to,
        };
        begin(actor, run, input, CancellationToken::new(), tells)
    });
    runs.mutate_on::<RunToEnd>(|actor, ctx| {
        let RunToEnd { mut input, stop } = ctx.message().clone();
        let run = input.id.take().unwrap_or_default();
        begin(
            actor,
            run,
            input,
            stop,
            Tells::AtTheEnd(ctx.reply_envelope()),
        )
    });
    runs.mutate_on_sync::<StopJob>(|actor, ctx| {
        // It stays out until its tools have let go.
        if let Some(Out(stop)) = actor.model.out.get(&ctx.message().run) {
            stop.cancel();
        }
    });
    runs.mutate_on::<RunOver>(|actor, ctx| {
        actor.model.out.remove(&ctx.message().run);
        tell_all_over(actor)
    });
    runs.mutate_on::<EndRuns>(|actor, ctx| {
        actor.model.ending = true;
        actor.model.waiting.push(ctx.reply_envelope());
        actor.model.stop_all();
        tell_all_over(actor)
    });
    // Its tasks are waited for as it stops, before its state goes.
    runs.before_stop(|actor| {
        actor.model.stop_all();
        Reply::ready()
    });
}

/// Lets a run out as a task of the actor's, or says why not.
fn begin(
    actor: &mut Runs,
    run: TurnId,
    input: JobInput,
    stop: CancellationToken,
    tells: Tells,
) -> BoxFuture<'static, ()> {
    let (ready, message) = match actor.model.let_out(&run, &input, &stop) {
        Ok(let_out) => let_out,
        Err(error) => return Reply::pending(tells.refused(run, error)),
    };
    let runs = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let front_end = tells.began(&run).await;
        let started = Instant::now();
        let making = ready.run(run.clone(), &input, message, front_end, stop);
        // Whoever waits has to hear of a run that broke, too.
        let finished = AssertUnwindSafe(making)
            .catch_unwind()
            .await
            .unwrap_or_else(|payload| {
                let why = format!("the run panicked: {}", panic_message(&payload));
                let error = ActonAIError::prompt_failed(why);
                JobFinished::broke(run.clone(), error, started.elapsed())
            });
        // First, so that whoever hears of the end finds room for the next.
        runs.send(RunOver { run }).await;
        tells.finished(finished).await;
    });
    Reply::ready()
}

fn tell_all_over(actor: &mut Runs) -> BoxFuture<'static, ()> {
    let waiting = actor.model.all_over();
    Reply::pending(async move {
        for asker in waiting {
            asker.send(RunsEnded).await;
        }
    })
}
