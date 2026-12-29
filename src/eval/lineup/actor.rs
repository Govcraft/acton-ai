//! The actor that runs a line-up.
//!
//! It alone knows which candidates wait, which run and which are over. Each
//! candidate is an [`Evaluation`](crate::eval::Evaluation) with an actor of
//! its own, which reports to this one. What an evaluation says of its trials
//! goes on to the front end as it is, and the end of one lets the next in its
//! lane begin.
//!
//! Like an evaluation it is never started a second time, so no trial runs
//! twice by itself.

use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;

use acton_reactive::prelude::*;
use futures::future::BoxFuture;
use runtime::sync::CancellationToken;

use super::folder::Folder;
use super::{LineupEntry, LineupError, LineupErrorKind, LineupResults};
use crate::eval::place::Kept;
use crate::eval::running::{
    nothing_ran, EvaluationEnding, EvaluationOver, EvaluationStarted, EvaluationWaits, Listener,
    StartEvaluation, StopEvaluation, TrialFinished, TrialPutBack, TrialStarted, TrialUnanswered,
};
use crate::eval::trial::Plan;
use crate::job::Out;
use crate::types::{EvalId, LineupId};

/// To a line-up: run every candidate, and tell this actor how it goes.
///
/// The answer is [`LineupStarted`], at once. When it was taken, the actor
/// named here hears [`CandidateStarted`] and [`CandidateOver`] for each
/// candidate that begins, and between the two what an evaluation says of its
/// trials and of its provider: [`TrialStarted`], [`TrialUnanswered`], [`TrialPutBack`],
/// [`TrialFinished`] and [`EvaluationWaits`], which name the evaluation.
/// Several candidates can be out at once. After the last of them comes one
/// [`LineupOver`], however the line-up ended.
///
/// The line-up is for that actor. If it stops, so do the trials.
#[acton_message]
pub struct StartLineup {
    report_to: ActorHandle,
}

impl StartLineup {
    /// Runs the candidates and reports to `report_to`.
    #[must_use]
    pub fn new(report_to: &ActorHandle) -> Self {
        Self {
            report_to: report_to.clone(),
        }
    }
}

/// Reply to [`StartLineup`].
#[acton_message]
#[non_exhaustive]
pub struct LineupStarted {
    /// The line-up.
    pub id: LineupId,
    /// How many candidates there are.
    pub candidates: usize,
    /// How many trials all of them have together.
    pub trials: usize,
    /// Why they don't run, when they don't. No [`LineupOver`] follows then.
    pub result: Result<(), LineupError>,
}

impl Request for StartLineup {
    type Response = LineupStarted;
}

/// To a line-up: start no more candidates, and stop those that run. It still
/// ends with its [`LineupOver`]. Nothing happens when it isn't running.
#[acton_message]
pub struct StopLineup;

/// To a line-up: how far are you? For a window that is opened late.
#[acton_message]
pub struct ReadLineup;

/// Reply to [`ReadLineup`].
#[acton_message]
#[non_exhaustive]
pub struct LineupSoFar {
    /// The line-up.
    pub id: LineupId,
    /// The candidates, in the order they were given.
    pub candidates: Vec<CandidateSoFar>,
    /// Whether the line-up is over.
    pub over: bool,
}

impl Request for ReadLineup {
    type Response = LineupSoFar;
}

/// How far a candidate of a line-up is.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CandidateSoFar {
    /// What it is called.
    pub name: String,
    /// Its evaluation, as the messages about its trials name it.
    pub evaluation: EvalId,
    /// How many trials it has to run.
    pub of: usize,
    /// Where it stands.
    pub state: CandidateState,
}

/// Where a candidate of a line-up stands.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum CandidateState {
    /// It has not begun. In a line-up that is over it never did.
    Waiting,
    /// Its trials run.
    Running {
        /// How many have finished.
        done: usize,
        /// Those that run now.
        trials: Vec<TrialStarted>,
        /// What it waits for, as it was told when the wait began. `None`
        /// while it doesn't wait.
        waits: Option<EvaluationWaits>,
    },
    /// It is over, and this is how it ended.
    Over(Box<EvaluationOver>),
}

/// A candidate of a line-up has begun.
#[acton_message]
#[non_exhaustive]
pub struct CandidateStarted {
    /// The line-up.
    pub id: LineupId,
    /// What the candidate is called.
    pub name: String,
    /// Its evaluation, as the messages about its trials name it.
    pub evaluation: EvalId,
    /// How many trials it has to run.
    pub trials: usize,
}

/// A candidate of a line-up is over.
#[acton_message]
#[non_exhaustive]
pub struct CandidateOver {
    /// The line-up.
    pub id: LineupId,
    /// What the candidate is called.
    pub name: String,
    /// How its evaluation ended, and what it found. The files it names are
    /// in the folder `unfinished` while an earlier line-up's are in the
    /// place they are for, and move there when the line-up is over with a
    /// result of every candidate.
    pub over: EvaluationOver,
}

/// A line-up is over: what [`Lineup::run`](super::Lineup::run) returns, and
/// the one message that ends a [`StartLineup`].
#[acton_message]
#[non_exhaustive]
pub struct LineupOver {
    /// The line-up.
    pub id: LineupId,
    /// Whether it was stopped before every candidate had ended by itself.
    pub stopped: bool,
    /// The candidates side by side.
    pub results: LineupResults,
    /// The `lineup.json` that was written. None is when no trial finished.
    /// It is in the folder `unfinished`, with the files of all candidates,
    /// when one of them has no result here and an earlier line-up left a
    /// `lineup.json`.
    pub file: Option<PathBuf>,
    /// The `lineup.json` of an earlier line-up that is still there. The
    /// results it names are as they were.
    pub earlier_file: Option<PathBuf>,
    /// Why the results are not in the `lineup.json` they were for. They
    /// stand all the same, since the trials were paid for: when they could
    /// not take the place of earlier ones, [`file`](Self::file) says where
    /// they are.
    pub not_written: Option<String>,
}

/// Runs the candidates for a caller that waits for the end.
#[acton_message]
pub(super) struct RunLineup {
    /// Cancelled when the caller has gone.
    pub(super) stop: CancellationToken,
}

/// How a [`RunLineup`] ended, or why it did not begin.
#[acton_message]
pub(super) struct RanLineup {
    pub(super) result: Result<Box<LineupOver>, LineupError>,
}

impl Request for RunLineup {
    type Response = RanLineup;
}

/// Let nothing new in, stop what runs, and answer when it is over.
#[acton_message]
pub(super) struct EndLineup;

/// Nothing runs any more, and whoever listened has been told.
#[acton_message]
pub(super) struct LineupEnded;

impl Request for EndLineup {
    type Response = LineupEnded;
}

/// To itself: this candidate's evaluation will say nothing more.
#[acton_message]
struct WentQuiet {
    candidate: usize,
}

/// To itself: the last candidate is over, and the front end knows it.
#[acton_message]
struct AllOver;

/// To itself: whoever listened knows the end.
#[acton_message]
struct EndTold;

/// A candidate as the line-up runs it.
#[derive(Debug, Clone)]
pub(super) struct Seat {
    pub(super) name: String,
    /// Its folder in the line-up's, by name.
    pub(super) folder: String,
    pub(super) plan: Arc<Plan>,
    /// The actor of its evaluation.
    pub(super) evaluation: ActorHandle,
}

/// What a line-up is to do. It is settled before the first trial and never
/// changes.
#[derive(Debug)]
pub(super) struct Table {
    pub(super) id: LineupId,
    pub(super) seats: Vec<Seat>,
    /// The candidates that run one after another, by their place.
    pub(super) lanes: Vec<Vec<usize>>,
    /// Where the files go, when they are kept.
    pub(super) folder: Option<Folder>,
}

impl Table {
    pub(super) fn planned(&self) -> usize {
        self.seats.iter().map(|seat| seat.plan.planned()).sum()
    }
}

/// Where a candidate stands, for the actor.
#[derive(Debug, Clone, Default)]
enum Place {
    #[default]
    Waits,
    Runs {
        done: usize,
        trials: BTreeMap<(String, usize), TrialStarted>,
        waits: Option<EvaluationWaits>,
        /// Cancelled once it is over, for the task that watches it.
        over: CancellationToken,
    },
    Over(Box<EvaluationOver>),
}

/// A line-up that has begun.
#[derive(Debug, Clone)]
struct Began {
    listener: Listener,
    /// Cancelled once it is over, for the task that watches the listener.
    over: CancellationToken,
}

/// The state of one line-up. See the [module](self).
#[acton_actor]
pub(super) struct Running {
    table: Option<Arc<Table>>,
    places: Vec<Place>,
    /// Who waits in each lane.
    lanes: Vec<VecDeque<usize>>,
    began: Option<Began>,
    /// It was told to stop while something ran or waited.
    stopped: bool,
    /// Set when the last candidate is over: a task puts the results
    /// together, and cancels this once whoever listens was told.
    closing: Option<CancellationToken>,
    /// The end was told.
    over: bool,
    /// Set once it takes no start any more.
    closed: bool,
    /// Who waits for it to be over.
    waiting: Vec<OutboundEnvelope>,
}

type Actor = ManagedActor<Started, Running>;

pub(super) fn configure(actor: &mut ManagedActor<Idle, Running>, table: &Arc<Table>) {
    actor.model.places = vec![Place::Waits; table.seats.len()];
    actor.model.lanes = table.lanes.iter().cloned().map(VecDeque::from).collect();
    actor.model.table = Some(Arc::clone(table));

    actor.mutate_on::<StartLineup>(|actor, ctx| {
        let asker = ctx.reply_envelope();
        let Some(table) = actor.model.table.clone() else {
            return Reply::ready();
        };
        let answer = |result| LineupStarted {
            id: table.id.clone(),
            candidates: table.seats.len(),
            trials: table.planned(),
            result,
        };
        let listener = Listener::FrontEnd(ctx.message().report_to.clone());
        match begin(actor, listener) {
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
    actor.mutate_on::<RunLineup>(|actor, ctx| {
        let asker = ctx.reply_envelope();
        let given_up = ctx.message().stop.clone();
        match begin(actor, Listener::Caller(asker.clone())) {
            Ok(goes) => {
                let me = actor.handle().clone();
                actor.handle().tracker().spawn(async move {
                    given_up.cancelled().await;
                    me.send(StopLineup).await;
                });
                goes
            }
            Err(error) => {
                let result = Err(error);
                Reply::pending(async move { asker.send(RanLineup { result }).await })
            }
        }
    });
    actor.mutate_on::<TrialStarted>(|actor, ctx| {
        let started = ctx.message().clone();
        let place = actor.model.place_of(&started.id);
        if let Some(Place::Runs { trials, waits, .. }) = place {
            trials.insert((started.case.clone(), started.trial), started.clone());
            // None begins while it waits.
            *waits = None;
        }
        actor.model.tells(started)
    });
    actor.mutate_on::<TrialPutBack>(|actor, ctx| {
        let put_back = ctx.message().clone();
        if let Some(Place::Runs { trials, .. }) = actor.model.place_of(&put_back.id) {
            trials.remove(&(put_back.case.clone(), put_back.trial));
        }
        actor.model.tells(put_back)
    });
    actor.act_on::<TrialUnanswered>(|actor, ctx| actor.model.tells(ctx.message().clone()));
    actor.mutate_on::<EvaluationWaits>(|actor, ctx| {
        let told = ctx.message().clone();
        if let Some(Place::Runs { waits, .. }) = actor.model.place_of(&told.id) {
            *waits = Some(told.clone());
        }
        actor.model.tells(told)
    });
    actor.mutate_on::<TrialFinished>(|actor, ctx| {
        let finished = ctx.message().clone();
        let place = actor.model.place_of(&finished.id);
        if let Some(Place::Runs { trials, done, .. }) = place {
            trials.remove(&(finished.case.clone(), finished.result.trial));
            *done = finished.done;
        }
        actor.model.tells(finished)
    });
    actor.mutate_on::<EvaluationOver>(|actor, ctx| {
        let over = ctx.message().clone();
        match actor.model.seat_of(&over.id) {
            Some(candidate) => is_over(actor, candidate, over),
            None => Reply::ready(),
        }
    });
    // The answer to the start of a candidate. One that did not begin says
    // nothing more.
    actor.mutate_on::<EvaluationStarted>(|actor, ctx| {
        let EvaluationStarted { id, result, .. } = ctx.message();
        match (actor.model.seat_of(id), result) {
            (Some(candidate), Err(_)) => went_quiet(actor, candidate),
            _ => Reply::ready(),
        }
    });
    actor.mutate_on::<WentQuiet>(|actor, ctx| went_quiet(actor, ctx.message().candidate));
    actor.mutate_on_sync::<AllOver>(|actor, _| close_apart(actor));
    actor.mutate_on::<EndTold>(|actor, _| {
        actor.model.over = true;
        let waiting = std::mem::take(&mut actor.model.waiting);
        Reply::pending(tell_ended(waiting))
    });
    actor.mutate_on::<StopLineup>(|actor, _| stop(actor));
    actor.mutate_on::<EndLineup>(|actor, ctx| {
        actor.model.closed = true;
        let asker = ctx.reply_envelope();
        if actor.model.runs() {
            actor.model.waiting.push(asker);
            return stop(actor);
        }
        Reply::pending(async move { asker.send(LineupEnded).await })
    });
    actor.act_on::<ReadLineup>(|actor, ctx| {
        let asker = ctx.reply_envelope();
        let so_far = actor.model.so_far();
        Reply::pending(async move {
            if let Some(so_far) = so_far {
                asker.send(so_far).await;
            }
        })
    });
    // Only when the actor goes down with candidates out, as it does with its
    // runtime. The evaluations stop by themselves: whoever they report to has
    // gone.
    actor.before_stop(|actor| {
        let model = &actor.model;
        let running = model.table.clone().zip(model.began.clone());
        // The end is told once: a task that is about to tell it is waited
        // for.
        let closing = model.closing.clone();
        let running = running.filter(|_| model.runs() && closing.is_none());
        for place in &model.places {
            if let Place::Runs { over, .. } = place {
                over.cancel();
            }
        }
        let (places, waiting) = (model.places.clone(), model.waiting.clone());
        Reply::pending(async move {
            if let Some((table, began)) = running {
                began.over.cancel();
                close(table, began, places, true).await;
            }
            if let Some(told) = closing {
                told.cancelled().await;
            }
            tell_ended(waiting).await;
        })
    });
}

impl Running {
    /// Whether it has begun and its end was not told yet.
    const fn runs(&self) -> bool {
        self.began.is_some() && !self.over
    }

    fn seat_of(&self, evaluation: &EvalId) -> Option<usize> {
        let seats = &self.table.as_ref()?.seats;
        seats.iter().position(|seat| seat.plan.id == *evaluation)
    }

    fn place_of(&mut self, evaluation: &EvalId) -> Option<&mut Place> {
        let seat = self.seat_of(evaluation)?;
        self.places.get_mut(seat)
    }

    /// Passes `message` on to the front end.
    fn tells(&self, message: impl ActonMessage) -> BoxFuture<'static, ()> {
        let Some(began) = &self.began else {
            return Reply::ready();
        };
        let listener = began.listener.clone();
        Reply::pending(async move { listener.hears(message).await })
    }

    /// Whether no candidate runs and none waits.
    fn is_done(&self) -> bool {
        let runs = |place: &Place| matches!(place, Place::Runs { .. });
        !self.places.iter().any(runs) && self.lanes.iter().all(VecDeque::is_empty)
    }

    fn so_far(&self) -> Option<LineupSoFar> {
        let table = self.table.as_ref()?;
        let seats = table.seats.iter().zip(&self.places);
        let candidates = seats.map(|(seat, place)| CandidateSoFar {
            name: seat.name.clone(),
            evaluation: seat.plan.id.clone(),
            of: seat.plan.planned(),
            state: match place {
                Place::Waits => CandidateState::Waiting,
                Place::Runs {
                    done,
                    trials,
                    waits,
                    ..
                } => CandidateState::Running {
                    done: *done,
                    trials: trials.values().cloned().collect(),
                    waits: waits.clone(),
                },
                Place::Over(over) => CandidateState::Over(over.clone()),
            },
        });
        Some(LineupSoFar {
            id: table.id.clone(),
            candidates: candidates.collect(),
            over: self.over,
        })
    }
}

/// Lets the first of every lane begin. What comes back says so to
/// `listener`.
fn begin(actor: &mut Actor, listener: Listener) -> Result<BoxFuture<'static, ()>, LineupError> {
    let model = &mut actor.model;
    if model.closed || model.table.is_none() {
        return Err(LineupErrorKind::Stopped.into());
    }
    if model.began.is_some() {
        return Err(LineupErrorKind::StartedAlready.into());
    }
    let over = CancellationToken::new();
    model.began = Some(Began {
        listener: listener.clone(),
        over: over.clone(),
    });
    let lanes = model.lanes.len();
    let (me, hears) = (actor.handle().clone(), listener.clone());
    actor.handle().tracker().spawn(async move {
        if hears.has_gone(&over).await {
            me.send(StopLineup).await;
        }
    });
    let begins: Vec<Begins> = (0..lanes)
        .filter_map(|lane| let_next_begin(actor, lane))
        .collect();
    let folder = actor
        .model
        .table
        .as_ref()
        .and_then(|table| table.folder.clone());
    Ok(Reply::pending(async move {
        if let Some(folder) = folder {
            folder.begins().await;
        }
        for begins in begins {
            begins.go(&listener).await;
        }
    }))
}

/// A candidate that is about to begin.
struct Begins {
    plan: Arc<Plan>,
    says: CandidateStarted,
    asks: OutboundEnvelope,
    start: StartEvaluation,
}

impl Begins {
    /// Tells `listener` and starts the evaluation.
    ///
    /// It is part of the handler that let the candidate begin. So a stop,
    /// which is handled after that one, reaches the evaluation after its
    /// start and never before it.
    async fn go(self, listener: &Listener) {
        self.plan.begins_afresh().await;
        listener.hears(self.says).await;
        self.asks.send(self.start).await;
    }
}

/// Lets the next candidate in `lane` begin.
fn let_next_begin(actor: &mut Actor, lane: usize) -> Option<Begins> {
    let candidate = actor.model.lanes.get_mut(lane)?.pop_front()?;
    let table = actor.model.table.clone()?;
    let seat = &table.seats[candidate];
    let over = CancellationToken::new();
    actor.model.places[candidate] = Place::Runs {
        done: 0,
        trials: BTreeMap::new(),
        waits: None,
        over: over.clone(),
    };
    let (me, evaluation) = (actor.handle().clone(), seat.evaluation.clone());
    actor.handle().tracker().spawn(async move {
        let gone = evaluation.tracker();
        tokio::select! {
            () = over.cancelled() => {}
            () = gone.wait() => me.send(WentQuiet { candidate }).await,
        }
    });
    let me = actor.handle();
    Some(Begins {
        plan: Arc::clone(&seat.plan),
        says: CandidateStarted {
            id: table.id.clone(),
            name: seat.name.clone(),
            evaluation: seat.plan.id.clone(),
            trials: seat.plan.planned(),
        },
        asks: me.create_envelope(Some(seat.evaluation.reply_address())),
        start: StartEvaluation::new(me),
    })
}

/// Notes that `candidate` will not say how it ended. Its actor went down
/// without a word, as it does with its runtime.
fn went_quiet(actor: &mut Actor, candidate: usize) -> BoxFuture<'static, ()> {
    let model = &actor.model;
    let (Some(table), Some(Place::Runs { trials, .. })) =
        (&model.table, model.places.get(candidate))
    else {
        return Reply::ready();
    };
    let cut_short = trials.values().cloned().collect();
    let over = lost(&table.seats[candidate].plan, cut_short);
    is_over(actor, candidate, over)
}

/// Notes how `candidate` ended and lets the next in its lane begin.
fn is_over(actor: &mut Actor, candidate: usize, over: EvaluationOver) -> BoxFuture<'static, ()> {
    let model = &mut actor.model;
    let (Some(table), Some(began)) = (model.table.clone(), model.began.clone()) else {
        return Reply::ready();
    };
    let ended = Place::Over(Box::new(over.clone()));
    match std::mem::replace(&mut model.places[candidate], ended) {
        Place::Runs { over, .. } => over.cancel(),
        // It was given up on before its last word came.
        before => {
            model.places[candidate] = before;
            return Reply::ready();
        }
    }
    let tells = CandidateOver {
        id: table.id.clone(),
        name: table.seats[candidate].name.clone(),
        over,
    };
    let mut lanes = table.lanes.iter();
    let lane = lanes.position(|lane| lane.contains(&candidate));
    let next = lane.and_then(|lane| let_next_begin(actor, lane));
    let all_over = actor.model.is_done().then(|| actor.handle().clone());
    Reply::pending(async move {
        began.listener.hears(tells).await;
        if let Some(next) = next {
            next.go(&began.listener).await;
        }
        if let Some(me) = all_over {
            me.send(AllOver).await;
        }
    })
}

/// Lets no other candidate begin and stops those that run.
fn stop(actor: &mut Actor) -> BoxFuture<'static, ()> {
    let model = &mut actor.model;
    let Some(table) = model.table.clone().filter(|_| model.began.is_some()) else {
        return Reply::ready();
    };
    if model.is_done() {
        return Reply::ready();
    }
    model.stopped = true;
    model.lanes.iter_mut().for_each(VecDeque::clear);
    let seats = table.seats.iter().zip(&model.places);
    let running: Vec<ActorHandle> = seats
        .filter(|(_, place)| matches!(place, Place::Runs { .. }))
        .map(|(seat, _)| seat.evaluation.clone())
        .collect();
    Reply::pending(async move {
        for evaluation in running {
            evaluation.send(StopEvaluation).await;
        }
    })
}

/// Puts the results together as a task of the actor's, off its mailbox.
fn close_apart(actor: &mut Actor) {
    let model = &mut actor.model;
    let (Some(table), Some(began)) = (model.table.clone(), model.began.clone()) else {
        return;
    };
    if model.closing.is_some() {
        return;
    }
    let told = CancellationToken::new();
    model.closing = Some(told.clone());
    began.over.cancel();
    let (places, stopped) = (model.places.clone(), model.stopped);
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        // Also when the task is dropped with its runtime.
        let told = Out(told);
        close(table, began, places, stopped).await;
        drop(told);
        me.send(EndTold).await;
    });
}

async fn tell_ended(waiting: Vec<OutboundEnvelope>) {
    for asker in waiting {
        asker.send(LineupEnded).await;
    }
}

/// What is known of an evaluation that will not say how it ended.
fn lost(plan: &Plan, cut_short: Vec<TrialStarted>) -> EvaluationOver {
    EvaluationOver {
        id: plan.id.clone(),
        ending: EvaluationEnding::Stopped,
        results: nothing_ran(plan),
        file: None,
        not_written: None,
        earlier_file: None,
        records: None,
        cut_short,
    }
}

/// Sets the candidates side by side, writes the file and tells whoever
/// listens.
async fn close(table: Arc<Table>, began: Began, places: Vec<Place>, stopped: bool) {
    let mut secrets = Vec::new();
    for seat in &table.seats {
        secrets.extend(seat.plan.keys().await.to_vec());
    }
    let putting = runtime::task::spawn_blocking(move || {
        let results = side_by_side(&table, places);
        let ran = |done: usize| done > 0;
        let any = results.finished.iter().any(|it| ran(it.summary.trials))
            || results.not_finished.iter().any(|it| ran(it.done));
        let models: Vec<&str> = table.seats.iter().map(|it| it.folder.as_str()).collect();
        let Kept { file, not_written } = match table.folder.as_ref().filter(|_| any) {
            None => Kept {
                file: None,
                not_written: None,
            },
            Some(folder) => folder.keep(&models, &results, &secrets),
        };
        let earlier_file = table.folder.as_ref().and_then(Folder::earlier);
        let earlier_file = earlier_file.filter(|earlier| file.as_ref() != Some(earlier));
        LineupOver {
            id: table.id.clone(),
            stopped,
            results,
            file,
            earlier_file,
            not_written,
        }
    });
    match putting.await {
        Ok(over) => {
            let answer = |over| {
                let result = Ok(Box::new(over));
                RanLineup { result }
            };
            began.listener.hears_the_end(over, answer).await;
        }
        // The runtime goes down, and whoever waits hears that instead.
        Err(error) => tracing::error!(%error, "the line-up was not put together"),
    }
}

/// The candidates as `places` has them, in the table's order.
fn side_by_side(table: &Table, places: Vec<Place>) -> LineupResults {
    // Of a candidate that still ran, no results are known, but how far it
    // was.
    let mut so_far = Vec::new();
    let mut entries = Vec::with_capacity(places.len());
    for (seat, place) in table.seats.iter().zip(places) {
        let (results, file) = match place {
            Place::Over(over) => (over.results, over.file),
            Place::Waits => (nothing_ran(&seat.plan), None),
            Place::Runs { done, .. } => {
                so_far.push((seat.name.clone(), done));
                (nothing_ran(&seat.plan), None)
            }
        };
        let mut entry = LineupEntry::new(&seat.name, results);
        let name = file.zip(table.folder.as_ref());
        if let Some(name) = name.and_then(|(file, folder)| folder.name_of(&file)) {
            entry = entry.saved_as(name);
        }
        entries.push(entry);
    }
    let like = table.seats.first().map(|seat| nothing_ran(&seat.plan));
    let like = like.unwrap_or_else(|| entries[0].results.clone());
    let mut lineup = LineupResults::side_by_side(table.id.clone(), &like, entries);
    for candidate in &mut lineup.not_finished {
        if let Some((_, done)) = so_far.iter().find(|(name, _)| *name == candidate.name) {
            candidate.done = *done;
        }
    }
    lineup
}
