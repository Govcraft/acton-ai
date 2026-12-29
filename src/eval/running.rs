//! The actor that runs one evaluation.
//!
//! It holds which trials wait, which are out and what came of the others.
//! Each trial is a task of the actor's, off its mailbox, and comes home as a
//! message, so a stop reaches the actor whatever the trials do. It is never
//! started a second time and starts no trial again by itself: the job's
//! tools may have changed something already. The one exception is a trial that
//! never reached the provider: see [`waiting`].

use std::collections::BTreeMap;
use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use acton_reactive::prelude::*;
use futures::future::BoxFuture;
use futures::FutureExt as _;
use runtime::sync::CancellationToken;

use super::place::{Kept, Place};
use super::results::{by_case, CaseResult, EvalResults, RanAs, Scored, TrialResult};
use super::setup::{EvaluationError, EvaluationErrorKind};
use super::trial::{lost, Home, Plan, RECORDS_DIR};
use super::waiting::{self, OutAgain, Outage, PutBack, Tried, TryOne};
use crate::again::bench::{schedule, Queue, Trial};
use crate::error::ActonAIError;
use crate::prompt::Unanswered;
use crate::secrets::Secrets;
use crate::types::{EvalId, TurnId};

/// To an evaluation: run every trial, and tell this actor how it goes.
///
/// The answer is [`EvaluationStarted`], at once. When it was taken, the
/// actor named here hears [`TrialStarted`] and [`TrialFinished`] for each
/// trial, and after the last of them one [`EvaluationOver`], however the
/// evaluation ended.
///
/// The evaluation is for that actor. If it stops, so do the trials.
#[acton_message]
pub struct StartEvaluation {
    report_to: ActorHandle,
}

impl StartEvaluation {
    /// Runs the trials and reports to `report_to`.
    #[must_use]
    pub fn new(report_to: &ActorHandle) -> Self {
        Self {
            report_to: report_to.clone(),
        }
    }
}

/// Reply to [`StartEvaluation`].
#[acton_message]
#[non_exhaustive]
pub struct EvaluationStarted {
    /// The evaluation.
    pub id: EvalId,
    /// How many trials there are to run.
    pub trials: usize,
    /// Why they don't run, when they don't. No [`EvaluationOver`] follows
    /// then.
    pub result: Result<(), EvaluationError>,
}

impl Request for StartEvaluation {
    type Response = EvaluationStarted;
}

/// To an evaluation: start no more trials and stop those that run. It still
/// ends with its [`EvaluationOver`], once their tools have let go. Nothing
/// happens when it isn't running.
#[acton_message]
pub struct StopEvaluation;

/// To an evaluation: how far are you? For a window that is opened late.
#[acton_message]
pub struct ReadEvaluation;

/// Reply to [`ReadEvaluation`].
#[acton_message]
#[non_exhaustive]
pub struct EvaluationSoFar {
    /// The evaluation.
    pub id: EvalId,
    /// How many trials have finished.
    pub done: usize,
    /// How many there are to run.
    pub of: usize,
    /// The trials that run now.
    pub running: Vec<TrialStarted>,
    /// The cases that have finished trials, with those, in the dataset's
    /// order.
    pub cases: Vec<CaseResult>,
    /// What it waits for, as it was told when the wait began. `None` while
    /// it doesn't wait.
    pub waits: Option<EvaluationWaits>,
    /// Whether the evaluation is over.
    pub over: bool,
}

impl Request for ReadEvaluation {
    type Response = EvaluationSoFar;
}

/// A trial of an evaluation has begun.
#[acton_message]
#[non_exhaustive]
pub struct TrialStarted {
    /// The evaluation.
    pub id: EvalId,
    /// The ID of the trial's case in the dataset.
    pub case: String,
    /// Which run of the case this is, counted from 1.
    pub trial: usize,
    /// The run of the job, which is also its turn's ID.
    pub run: TurnId,
    /// The file its record is written to while it runs, when records are
    /// kept. Beside complete results of an earlier run it is in the folder
    /// `unfinished`, and moves out of there with the results once every
    /// trial is done.
    pub record: Option<PathBuf>,
}

/// A trial of an evaluation is over. One that the end of the evaluation
/// stopped is not reported.
#[acton_message]
#[non_exhaustive]
pub struct TrialFinished {
    /// The evaluation.
    pub id: EvalId,
    /// The ID of the trial's case in the dataset.
    pub case: String,
    /// What came of it. Keys are taken out of its texts.
    pub result: TrialResult,
    /// How many trials have finished with this one.
    pub done: usize,
    /// How many there are to run.
    pub of: usize,
}

/// A trial that had begun did not begin after all: the provider is left alone
/// and refused its first request, or no connection to it could be made. It is
/// made later, which another [`TrialStarted`] says. It has no record, because
/// it sent nothing.
#[acton_message]
#[non_exhaustive]
pub struct TrialPutBack {
    /// The evaluation.
    pub id: EvalId,
    /// The ID of the trial's case in the dataset.
    pub case: String,
    /// Which run of the case it was to be.
    pub trial: usize,
    /// The run of the job, as its [`TrialStarted`] named it.
    pub run: TurnId,
}

/// A trial of an evaluation has no answer from its provider yet, a minute after
/// a request of it went out. Nothing is wrong so far: a large model on a small
/// machine can take longer. Said once per trial at the most, and not at all
/// when the request is given up sooner.
#[acton_message]
#[non_exhaustive]
pub struct TrialUnanswered {
    /// The evaluation.
    pub id: EvalId,
    /// The ID of the trial's case in the dataset.
    pub case: String,
    /// Which run of the case it is.
    pub trial: usize,
    /// The run of the job.
    pub run: TurnId,
    /// How long ago the request went out. No text and no tool call has come
    /// since. A model can be thinking, which is not told apart from silence.
    pub after: Duration,
    /// How long after it went out the request is given up: the provider's
    /// `timeout_secs`.
    pub limit: Duration,
}

/// An evaluation waits for a provider that failed several times in a row.
/// No trial begins meanwhile. After it one does, and when the provider
/// answers that, the others follow. See
/// [`EvalSetup::waits`](super::EvalSetup::waits).
#[acton_message]
#[derive(PartialEq, Eq)]
#[non_exhaustive]
pub struct EvaluationWaits {
    /// The evaluation.
    pub id: EvalId,
    /// The provider that the job asks, by its configured name.
    pub provider: String,
    /// How long it waits, from this message on.
    pub time: Duration,
    /// Which wait in a row this is, counted from 1. An answer from the
    /// provider starts the count again.
    pub wait: usize,
    /// After how many it gives up.
    pub of: usize,
}

/// An evaluation is over: what [`Evaluation::run`](super::Evaluation::run)
/// returns, and the one message that ends a [`StartEvaluation`].
#[acton_message]
#[non_exhaustive]
pub struct EvaluationOver {
    /// The evaluation.
    pub id: EvalId,
    /// How it ended.
    pub ending: EvaluationEnding,
    /// What it found. With fewer trials than were planned they are marked
    /// [interrupted](EvalResults::interrupted).
    pub results: EvalResults,
    /// The `results.json` that was written. It is in the folder
    /// `unfinished` when it holds a part of the trials and complete results
    /// were there before.
    pub file: Option<PathBuf>,
    /// Why the results are not in the `results.json` they were for. They
    /// stand all the same, since the trials were paid for: when complete
    /// ones could not take the place of earlier ones, [`file`](Self::file)
    /// says where they are, and the earlier ones are as they were.
    pub not_written: Option<String>,
    /// The `results.json` of an earlier run that is still there. This one
    /// wrote none, or a part of the trials only, which never takes the place
    /// of complete results.
    pub earlier_file: Option<PathBuf>,
    /// The folder that holds the records of its trials.
    pub records: Option<PathBuf>,
    /// The trials that began and are in no result: those the end of the
    /// evaluation cut short, and those a spending cap refused. The records
    /// they had begun are kept. One that was [put back](TrialPutBack) sent
    /// nothing, so it is not among them and has no record.
    pub cut_short: Vec<TrialStarted>,
}

/// How an evaluation ended.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum EvaluationEnding {
    /// Every trial finished.
    Finished,
    /// It was stopped first. What had finished is written to
    /// `results.json`, marked as interrupted. When nothing had, no file is
    /// written, and an earlier one is left as it is.
    Stopped,
    /// A spending cap was reached first, and this is the failure that named
    /// it. No `results.json` is written; the records of the trials are kept.
    Capped(ActonAIError),
}

/// Runs the trials for a caller that waits for the end.
#[acton_message]
pub(super) struct RunToEnd {
    /// Cancelled when the caller has gone.
    pub(super) stop: CancellationToken,
}

/// How a [`RunToEnd`] ended, or why it did not begin.
#[acton_message]
pub(super) struct RanToEnd {
    pub(super) result: Result<Box<EvaluationOver>, EvaluationError>,
}

impl Request for RunToEnd {
    type Response = RanToEnd;
}

/// Let nothing new in, stop what runs, and answer when it is over.
#[acton_message]
pub(super) struct EndEvaluation;

/// Nothing runs any more, and whoever listened has been told.
#[acton_message]
pub(super) struct EvaluationEnded;

impl Request for EndEvaluation {
    type Response = EvaluationEnded;
}

/// To itself: a trial is over.
#[acton_message]
struct CameHome {
    trial: Trial,
    home: Home,
}

/// Who hears how the evaluation goes.
#[derive(Debug, Clone)]
pub(super) enum Listener {
    /// An actor that hears it as it goes.
    FrontEnd(ActorHandle),
    /// Whoever waits for its end.
    Caller(OutboundEnvelope),
}

impl Listener {
    /// Tells a front end how it goes.
    pub(super) async fn hears(&self, message: impl ActonMessage) {
        if let Self::FrontEnd(front_end) = self {
            front_end.send(message).await;
        }
    }

    /// Tells it the end: a front end `over`, and a caller what `answer`
    /// makes of it.
    pub(super) async fn hears_the_end<O, A>(self, over: O, answer: fn(O) -> A)
    where
        O: ActonMessage,
        A: ActonMessage,
    {
        match self {
            Self::FrontEnd(front_end) => front_end.send(over).await,
            Self::Caller(asker) => asker.send(answer(over)).await,
        }
    }

    /// Runs until it has gone, when it is a front end, or `ended` is
    /// cancelled.
    pub(super) async fn has_gone(&self, ended: &CancellationToken) -> bool {
        let Self::FrontEnd(front_end) = self else {
            ended.cancelled().await;
            return false;
        };
        let tracker = front_end.tracker();
        tokio::select! {
            () = tracker.wait() => true,
            () = ended.cancelled() => false,
        }
    }
}

/// An evaluation that has begun.
#[derive(Debug, Clone)]
struct Began {
    /// When, RFC 3339 in UTC.
    at: String,
    clock: Instant,
    listener: Listener,
    /// Cancelled to stop the trials, and when there is none left to stop.
    stop: CancellationToken,
}

/// The state of one evaluation. See the [module](self).
#[acton_actor]
pub(super) struct Running {
    pub(super) plan: Option<Arc<Plan>>,
    pub(super) queue: Queue<Scored>,
    /// The trials that wait again after a provider refused them.
    pub(super) back: BTreeMap<(usize, usize), PutBack>,
    pub(super) outage: Outage,
    out: BTreeMap<(usize, usize), TrialStarted>,
    /// Those that came home without a result.
    cut_short: Vec<TrialStarted>,
    began: Option<Began>,
    /// The cap that was reached.
    capped: Option<ActonAIError>,
    over: bool,
    /// Set once it takes no start any more.
    closed: bool,
    /// Who waits for it to be over.
    waiting: Vec<OutboundEnvelope>,
}

pub(super) type Actor = ManagedActor<Started, Running>;

pub(super) fn configure(actor: &mut ManagedActor<Idle, Running>, plan: &Arc<Plan>) {
    actor.model.queue = Queue::new(plan.at_once);
    actor.model.plan = Some(Arc::clone(plan));

    actor.mutate_on::<StartEvaluation>(|actor, ctx| {
        let asker = ctx.reply_envelope();
        let Some(plan) = actor.model.plan.clone() else {
            return Reply::ready();
        };
        let answer = |result| EvaluationStarted {
            id: plan.id.clone(),
            trials: plan.planned(),
            result,
        };
        let listener = Listener::FrontEnd(ctx.message().report_to.clone());
        match begin(actor, listener, CancellationToken::new()) {
            Ok(goes) => {
                let answer = answer(Ok(()));
                Reply::pending(async move {
                    asker.send(answer).await;
                    goes.await;
                })
            }
            Err(error) => {
                let answer = answer(Err(error));
                Reply::pending(async move { asker.send(answer).await })
            }
        }
    });
    actor.mutate_on::<RunToEnd>(|actor, ctx| {
        let asker = ctx.reply_envelope();
        let listener = Listener::Caller(asker.clone());
        match begin(actor, listener, ctx.message().stop.clone()) {
            Ok(goes) => goes,
            Err(error) => {
                let result = Err(error);
                Reply::pending(async move { asker.send(RanToEnd { result }).await })
            }
        }
    });
    actor.mutate_on::<CameHome>(|actor, ctx| {
        let CameHome { trial, home } = ctx.message().clone();
        came_home(actor, trial, home)
    });
    actor.act_on::<Unanswered>(|actor, ctx| {
        let unanswered = actor.model.unanswered(ctx.message());
        let listener = actor.model.began.as_ref().map(|it| it.listener.clone());
        Reply::pending(async move {
            if let (Some(unanswered), Some(listener)) = (unanswered, listener) {
                listener.hears(unanswered).await;
            }
        })
    });
    actor.mutate_on::<TryOne>(|actor, ctx| {
        let one = waiting::wake(actor, ctx.message());
        lets_go(actor, one, Vec::new())
    });
    actor.mutate_on::<OutAgain>(|actor, _| {
        let next = waiting::out_again(actor);
        lets_go(actor, next, Vec::new())
    });
    actor.mutate_on::<StopEvaluation>(|actor, _| {
        actor.model.stop();
        // While it waits for a provider nothing may be out that would come
        // home and end it.
        finish(actor)
    });
    actor.mutate_on::<EndEvaluation>(|actor, ctx| {
        actor.model.closed = true;
        actor.model.stop();
        let asker = ctx.reply_envelope();
        if actor.model.runs() {
            actor.model.waiting.push(asker);
            return finish(actor);
        }
        Reply::pending(async move { asker.send(EvaluationEnded).await })
    });
    actor.act_on::<ReadEvaluation>(|actor, ctx| {
        let asker = ctx.reply_envelope();
        let so_far = actor.model.so_far();
        Reply::pending(async move {
            if let Some(so_far) = so_far {
                asker.send(so_far).await;
            }
        })
    });
    // Only when the actor goes down with trials out, as it does with its
    // runtime: an evaluation that is shut down is over by now. Its trials are
    // waited for after this, and what they come to is not heard any more.
    actor.before_stop(|actor| {
        let model = &actor.model;
        model.cancel();
        let running = model.plan.clone().zip(model.began.clone());
        let ending = running.filter(|_| model.runs()).map(|(plan, began)| {
            let scored = model.queue.scores().to_vec();
            let mut cut_short = model.cut_short.clone();
            cut_short.extend(model.out.values().cloned());
            close(plan, began, scored, model.capped.clone(), cut_short)
        });
        let waiting = model.waiting.clone();
        Reply::pending(async move {
            if let Some(ending) = ending {
                ending.await;
            }
            tell_ended(waiting).await;
        })
    });
}

impl Running {
    /// Whether it has begun and isn't over.
    const fn runs(&self) -> bool {
        self.began.is_some() && !self.over
    }

    /// Lets no other trial out and stops those that are.
    fn stop(&mut self) {
        self.let_none_wait();
        self.cancel();
    }

    /// Drops the trials that wait, so that none starts any more.
    fn let_none_wait(&mut self) {
        self.outage.is_over();
        self.queue.let_none_wait();
        self.back.clear();
    }

    fn cancel(&self) {
        self.outage.watches_no_more();
        if let Some(began) = &self.began {
            began.stop.cancel();
        }
    }

    /// What to say of a trial that has no answer yet. `None` when it is over.
    fn unanswered(&self, told: &Unanswered) -> Option<TrialUnanswered> {
        let started = self.out.values().find(|it| it.run == told.turn)?;
        Some(TrialUnanswered {
            id: started.id.clone(),
            case: started.case.clone(),
            trial: started.trial,
            run: started.run.clone(),
            after: told.after,
            limit: told.allowed,
        })
    }

    /// What to say of the trials that finished after the first `before`.
    pub(super) fn finished_since(&self, before: usize) -> Vec<TrialFinished> {
        let Some(plan) = &self.plan else {
            return Vec::new();
        };
        let scores = self.queue.scores().iter().enumerate().skip(before);
        scores
            .map(|(place, scored)| TrialFinished {
                id: plan.id.clone(),
                case: plan.cases[scored.case].id.clone(),
                result: scored.result.clone(),
                done: place + 1,
                of: plan.planned(),
            })
            .collect()
    }

    /// Whether any trial is out.
    pub(super) fn is_any_out(&self) -> bool {
        !self.out.is_empty()
    }

    /// Whether `trial` had gone out and is in line again.
    pub(super) fn waits_again(&self, trial: Trial) -> bool {
        self.back.contains_key(&(trial.case, trial.number))
    }

    /// Who hears how it goes, and what stops it.
    pub(super) fn heard_by(&self) -> Option<(Listener, CancellationToken)> {
        let began = self.began.as_ref()?;
        Some((began.listener.clone(), began.stop.clone()))
    }

    fn so_far(&self) -> Option<EvaluationSoFar> {
        let plan = self.plan.as_ref()?;
        let mut cases = by_case(&plan.ids(), self.queue.scores().to_vec());
        cases.retain(|case| !case.trials.is_empty());
        Some(EvaluationSoFar {
            id: plan.id.clone(),
            done: self.queue.scores().len(),
            of: plan.planned(),
            running: self.out.values().cloned().collect(),
            cases,
            waits: self.outage.waits(),
            over: self.over,
        })
    }
}

/// Lets the first trials out. What comes back says so to `listener`.
fn begin(
    actor: &mut Actor,
    listener: Listener,
    stop: CancellationToken,
) -> Result<BoxFuture<'static, ()>, EvaluationError> {
    let model = &mut actor.model;
    let plan = match &model.plan {
        Some(plan) if !model.closed => Arc::clone(plan),
        _ => return Err(EvaluationErrorKind::Stopped.into()),
    };
    if model.began.is_some() {
        return Err(EvaluationErrorKind::StartedAlready.into());
    }
    let now = plan.job.engine().time_source().now().as_utc();
    model.began = Some(Began {
        at: now.to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        clock: Instant::now(),
        listener: listener.clone(),
        stop: stop.clone(),
    });
    let (hears, watched) = (listener.clone(), stop.clone());
    actor.handle().tracker().spawn(async move {
        if hears.has_gone(&watched).await {
            // Nobody hears of the trials any more.
            watched.cancel();
        }
    });
    let first = actor
        .model
        .queue
        .add(schedule(plan.cases.len(), plan.trials));
    let out = let_out(actor, &plan, &stop, first);
    let over = finish(actor);
    Ok(Reply::pending(async move {
        for started in out {
            listener.hears(started).await;
        }
        over.await;
    }))
}

/// Notes what came of `trial` and lets the next one out in its place.
fn came_home(actor: &mut Actor, trial: Trial, home: Home) -> BoxFuture<'static, ()> {
    let model = &mut actor.model;
    let (Some(plan), Some(began)) = (model.plan.clone(), model.began.clone()) else {
        return Reply::ready();
    };
    let Began { stop, .. } = began;
    let started = model.out.remove(&(trial.case, trial.number));
    if stop.is_cancelled() {
        model.let_none_wait();
    }
    if plan.is_known_to_answer() {
        model.outage.has_answered();
    }
    let is_refused = matches!(home, Home::Refused(_));
    let home = match home {
        Home::Refused(scored) => Home::Scored(scored),
        Home::NotSent { .. } if stop.is_cancelled() => Home::Stopped,
        Home::NotSent { scored, .. } if !model.outage.may_wait(plan.waits) => {
            Home::Scored(Box::new(model.outage.refused(*scored)))
        }
        Home::NotConnected { .. } if stop.is_cancelled() => Home::Stopped,
        Home::NotConnected { scored } => {
            let (waits, limit) = (plan.waits, plan.failures_borne());
            if model.outage.may_go_again(trial, waits, limit) {
                Home::NotConnected { scored }
            } else {
                Home::Scored(Box::new(model.outage.not_made(*scored, waits, limit)))
            }
        }
        home => home,
    };
    if matches!(home, Home::Stopped | Home::Capped(_)) {
        model.cut_short.extend(started.clone());
    }
    let next = match home {
        Home::Scored(scored) => {
            let sent = !scored.result.not_sent;
            let record = started.filter(|_| !sent).and_then(|it| it.record);
            let last = !model.is_any_out();
            let refused = is_refused.then(|| plan.failures_borne());
            let tried = model.outage.came_home(trial, &scored.result, refused, last);
            if matches!(tried, Tried::Listen | Tried::NobodyIsAnswered) {
                model.queue.hold();
            }
            let next = model.queue.came_in(*scored);
            let finished = model.finished_since(model.queue.scores().len() - 1);
            let next = match tried {
                Tried::Nothing | Tried::Listen | Tried::NobodyIsAnswered => next,
                Tried::Another => waiting::try_one(actor),
                Tried::AllGoOn => model.queue.go_on(),
            };
            let goes_on = lets_go(actor, next, finished);
            let given_up = (tried == Tried::NobodyIsAnswered).then(|| waiting::give_up(actor, 0));
            return Reply::pending(async move {
                waiting::no_record(record).await;
                goes_on.await;
                if let Some(given_up) = given_up {
                    given_up.await;
                }
            });
        }
        Home::NotSent { after, scored } => {
            let Some(started) = started else {
                return Reply::ready();
            };
            return waiting::put_back(actor, trial, PutBack { started, scored }, after);
        }
        Home::NotConnected { scored } => {
            let Some(started) = started else {
                return Reply::ready();
            };
            return waiting::go_again(actor, trial, PutBack { started, scored });
        }
        // A refused trial has its score, see above.
        Home::Stopped | Home::Refused(_) => model.queue.went_away(),
        Home::Capped(cap) => {
            // After a stop it says nothing new: the evaluation was at its
            // end already.
            if !stop.is_cancelled() {
                model.capped.get_or_insert(cap);
            }
            model.let_none_wait();
            model.queue.went_away()
        }
    };
    lets_go(actor, next, Vec::new())
}

/// Says that `finished` are over, lets `next` out, and ends the evaluation
/// when nothing is left.
pub(super) fn lets_go(
    actor: &mut Actor,
    next: Vec<Trial>,
    finished: Vec<TrialFinished>,
) -> BoxFuture<'static, ()> {
    let (Some(plan), Some(began)) = (actor.model.plan.clone(), actor.model.began.clone()) else {
        return Reply::ready();
    };
    let out = let_out(actor, &plan, &began.stop, next);
    let over = finish(actor);
    Reply::pending(async move {
        for finished in finished {
            began.listener.hears(finished).await;
        }
        for started in out {
            began.listener.hears(started).await;
        }
        over.await;
    })
}

/// Starts each of `trials` as a task of the actor's.
fn let_out(
    actor: &mut Actor,
    plan: &Arc<Plan>,
    stop: &CancellationToken,
    trials: Vec<Trial>,
) -> Vec<TrialStarted> {
    let mut out = Vec::with_capacity(trials.len());
    for trial in trials {
        let run = TurnId::new();
        let started = TrialStarted {
            id: plan.id.clone(),
            case: plan.cases[trial.case].id.clone(),
            trial: trial.number,
            run: run.clone(),
            record: plan.record_file(trial),
        };
        let key = (trial.case, trial.number);
        actor.model.back.remove(&key);
        actor.model.out.insert(key, started.clone());
        out.push(started);

        let (me, plan, stop) = (actor.handle().clone(), Arc::clone(plan), stop.clone());
        actor.handle().tracker().spawn(async move {
            // A trial that panics still has to come home, or the evaluation
            // would wait for it for good.
            let home = AssertUnwindSafe(plan.run(trial, run, &me, &stop))
                .catch_unwind()
                .await
                .unwrap_or_else(|_| lost(trial));
            me.send(CameHome { trial, home }).await;
        });
    }
    out
}

/// Ends the evaluation once nothing waits and nothing is out.
fn finish(actor: &mut Actor) -> BoxFuture<'static, ()> {
    let model = &mut actor.model;
    let (Some(plan), Some(began)) = (&model.plan, &model.began) else {
        return Reply::ready();
    };
    if model.over || !model.queue.is_done() {
        return Reply::ready();
    }
    model.over = true;
    began.stop.cancel();
    let ending = close(
        Arc::clone(plan),
        began.clone(),
        model.queue.scores().to_vec(),
        model.capped.clone(),
        model.cut_short.clone(),
    );
    let waiting = std::mem::take(&mut model.waiting);
    Reply::pending(async move {
        ending.await;
        tell_ended(waiting).await;
    })
}

async fn tell_ended(waiting: Vec<OutboundEnvelope>) {
    for asker in waiting {
        asker.send(EvaluationEnded).await;
    }
}

/// What `plan` ran under. `keys` are taken out of it.
fn ran_as(
    plan: &Plan,
    keys: &Secrets,
    started_at: String,
    duration_ms: u64,
    capped: Option<String>,
) -> RanAs {
    let grader = plan.grader.as_ref().map(|grader| {
        let name = grader.name();
        keys.taken_out_of(name).unwrap_or_else(|| name.to_string())
    });
    RanAs {
        id: plan.id.clone(),
        job: plan.job.facts().job,
        started_at,
        duration_ms,
        dataset: plan.dataset.clone(),
        trials_per_case: plan.trials,
        concurrency: plan.at_once,
        provider: serde_json::to_value(plan.job.provider_meta()).unwrap_or_default(),
        sampling: plan.sampling_asked_for(),
        grader,
        capped,
    }
}

/// The results of an evaluation of which nothing is known.
pub(super) fn nothing_ran(plan: &Plan) -> EvalResults {
    let now = plan.job.engine().time_source().now().as_utc();
    let now = now.to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    let ran = ran_as(plan, &plan.keys_at_start, now, 0, None);
    EvalResults::of(ran, Vec::new(), plan.bar, None)
}

/// Adds up `scored`, writes the file and tells whoever listens.
async fn close(
    plan: Arc<Plan>,
    began: Began,
    scored: Vec<Scored>,
    capped: Option<ActonAIError>,
    cut_short: Vec<TrialStarted>,
) {
    let duration_ms = u64::try_from(began.clock.elapsed().as_millis()).unwrap_or(u64::MAX);
    let done = scored.len();
    let ending = match capped {
        _ if done >= plan.planned() => EvaluationEnding::Finished,
        Some(cap) => EvaluationEnding::Capped(cap),
        None => EvaluationEnding::Stopped,
    };
    let keys = plan.keys().await;
    let capped = match &ending {
        EvaluationEnding::Capped(cap) => Some(cap.to_string()),
        _ => None,
    };
    let ran = ran_as(&plan, &keys, began.at, duration_ms, capped);
    let adding_up = {
        let plan = Arc::clone(&plan);
        // With some thousand cases the comparison takes a while.
        runtime::task::spawn_blocking(move || {
            let cases = by_case(&plan.ids(), scored);
            EvalResults::of(ran, cases, plan.bar, plan.baseline.as_ref())
        })
    };
    let (results, added_up) = match adding_up.await {
        Ok(results) => (results, true),
        Err(error) => {
            // It is a fault of the program's: nothing in it can fail.
            tracing::error!(%error, "the results were not added up");
            (nothing_ran(&plan), false)
        }
    };

    let kept = match ending {
        _ if !added_up => false,
        EvaluationEnding::Finished => true,
        // Results of an earlier run in the same place are left as they are.
        EvaluationEnding::Stopped => done > 0,
        EvaluationEnding::Capped(_) => false,
    };
    let Kept { file, not_written } = match plan.place.clone().filter(|_| kept) {
        None => Kept {
            file: None,
            not_written: None,
        },
        Some(place) => {
            let found = results.clone();
            let written = runtime::task::spawn_blocking(move || {
                if found.interrupted {
                    Kept::of(place.keep_part(&found, &keys.to_vec()))
                } else {
                    place.keep_whole(&found, &keys.to_vec())
                }
            });
            written.await.unwrap_or_else(|error| {
                Kept::of(Err(format!("the results were not written: {error}")))
            })
        }
    };
    let earlier = plan.place.as_ref().map(Place::earlier);
    let earlier_file = match earlier.filter(|earlier| file.as_ref() != Some(earlier)) {
        Some(earlier) if tokio::fs::try_exists(&earlier).await.unwrap_or(false) => Some(earlier),
        _ => None,
    };
    let records = plan.place.as_ref().map(|place| match &file {
        Some(file) => file.with_file_name(RECORDS_DIR),
        None => place.record_file(RECORDS_DIR),
    });
    let over = EvaluationOver {
        id: plan.id.clone(),
        ending,
        results,
        file,
        not_written,
        earlier_file,
        records,
        cut_short,
    };
    let answer = |over| {
        let result = Ok(Box::new(over));
        RanToEnd { result }
    };
    began.listener.hears_the_end(over, answer).await;
}
