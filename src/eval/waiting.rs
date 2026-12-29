//! How an evaluation waits for a provider that is down.
//!
//! A provider that failed several times in a row refuses requests for a
//! while. Trials that go on meanwhile come back within milliseconds, so an
//! outage of seconds would cost the rest of an evaluation. A trial that was
//! refused before it had sent anything goes back in line instead, and so does
//! one that got no connection. The actor sets itself a timer for the time the
//! provider named, lets one trial out after it, and the others once the
//! provider has answered that one.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use acton_reactive::prelude::*;
use futures::future::BoxFuture;
use runtime::sync::CancellationToken;

use super::results::{Scored, TrialError, TrialResult};
use super::running::{
    lets_go, Actor, EvaluationWaits, Listener, StopEvaluation, TrialPutBack, TrialStarted,
};
use super::trial::Plan;
use crate::again::bench::Trial;
use crate::error::FailureClass;

#[cfg(test)]
mod tests;

/// A trial that waits again after the provider refused its first request.
#[derive(Debug, Clone)]
pub(super) struct PutBack {
    pub(super) started: TrialStarted,
    /// What it comes to when it is not made again.
    pub(super) scored: Box<Scored>,
}

/// To itself: the wait is over, so see whether the provider answers.
#[acton_message]
pub(super) struct TryOne {
    /// The wait that was meant. One that was ended early may have sent this
    /// already.
    number: u64,
}

/// To itself: a trial that got no connection can go out again.
#[acton_message]
pub(super) struct OutAgain;

/// What the end of a trial says about the provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Tried {
    /// It changes nothing.
    Nothing,
    /// The one trial that was let out failed at the provider. The next one
    /// finds out how long it is left alone now.
    Another,
    /// The provider answers again.
    AllGoOn,
}

/// How the evaluation stands with its provider.
#[derive(Debug, Default)]
pub(super) struct Outage {
    /// The waits since the provider last answered.
    in_a_row: usize,
    /// The waits so far.
    number: u64,
    /// Whether the provider answered a trial of this evaluation.
    answered: bool,
    /// The trials that got no connection: how often each went back at once,
    /// and what it came to last.
    not_connected: BTreeMap<(usize, usize), (usize, Box<Scored>)>,
    stage: Stage,
}

#[derive(Debug, Default)]
enum Stage {
    /// Trials go out as there is room for them.
    #[default]
    None,
    /// None goes out until the timer rings.
    Waits {
        timer: ScheduledSend,
        /// Cancelled once it is over, for the task that watches for a stop.
        over: CancellationToken,
        told: EvaluationWaits,
    },
    /// This one is out to see whether the provider answers.
    Tries(Trial),
    /// It waited as often as it was to.
    GaveUp,
}

impl Outage {
    /// Whether a refused trial may go back in line, when `waits` in a row are
    /// allowed.
    pub(super) const fn may_wait(&self, waits: usize) -> bool {
        waits > 0 && !matches!(self.stage, Stage::GaveUp)
    }

    /// Whether `trial`, which got no connection, may go out again.
    ///
    /// Not before the provider has answered in this evaluation: until then a
    /// wrong address is as likely as an outage, and is to be said at once.
    /// The one trial that finds out after a wait goes back however often it
    /// has, since there are only so many waits.
    ///
    /// `waits` in a row are allowed, and a trial goes back at once `limit`
    /// times.
    pub(super) fn may_go_again(&self, trial: Trial, waits: usize, limit: usize) -> bool {
        let times = self.not_connected.get(&(trial.case, trial.number));
        let times = times.map_or(0, |(times, _)| *times);
        self.may_wait(waits) && self.answered && limit > 0 && (times < limit || self.tries(trial))
    }

    /// Whether `trial` is out to see whether the provider answers.
    fn tries(&self, trial: Trial) -> bool {
        matches!(self.stage, Stage::Tries(one) if one == trial)
    }

    /// What a trial that got no connection comes to when it is made no more.
    ///
    /// It was not sent where the evaluation makes such trials again, and only
    /// did so often enough or gave up. Elsewhere it failed.
    pub(super) fn not_made(&self, scored: Scored, waits: usize, limit: usize) -> Scored {
        if !self.answered || waits == 0 || limit == 0 {
            return scored;
        }
        Scored {
            result: scored.result.never_sent(),
            ..scored
        }
    }

    /// Whether a wait begins now that `trial` was refused. Several can be out
    /// when the provider begins to refuse. Those that come back later join
    /// the wait, or leave it to the one that is out to find out more.
    fn begins_with(&self, trial: Trial) -> bool {
        match self.stage {
            Stage::Waits { .. } => false,
            Stage::Tries(one) => one == trial,
            Stage::None | Stage::GaveUp => true,
        }
    }

    /// Notes that `trial` is over, and whether the provider answered it.
    pub(super) fn came_home(&mut self, trial: Trial, served: bool) -> Tried {
        if served {
            self.answered = true;
            self.in_a_row = 0;
        }
        match self.stage {
            Stage::Tries(_) if served => {
                self.stage = Stage::None;
                Tried::AllGoOn
            }
            Stage::Tries(tried) if tried == trial => Tried::Another,
            _ => Tried::Nothing,
        }
    }

    /// The wait it is in.
    pub(super) fn waits(&self) -> Option<EvaluationWaits> {
        match &self.stage {
            Stage::Waits { told, .. } => Some(told.clone()),
            _ => None,
        }
    }

    /// Ends the wait, if there is one, without a trial.
    pub(super) fn is_over(&mut self) {
        self.watches_no_more();
        if let Stage::Waits { timer, .. } = std::mem::take(&mut self.stage) {
            timer.cancel();
        }
    }

    /// Lets the task go that watches for a stop.
    pub(super) fn watches_no_more(&self) {
        if let Stage::Waits { over, .. } = &self.stage {
            over.cancel();
        }
    }
}

/// Puts `trial` first in line again, and waits for the provider unless that
/// was done often enough.
pub(super) fn put_back(
    actor: &mut Actor,
    trial: Trial,
    back: PutBack,
    after: Duration,
) -> BoxFuture<'static, ()> {
    let Some((listener, stop)) = actor.model.heard_by() else {
        return Reply::ready();
    };
    let Some(plan) = actor.model.plan.clone() else {
        return Reply::ready();
    };
    let told = in_line_again(actor, &listener, trial, back);
    let model = &mut actor.model;
    let begins = model.outage.begins_with(trial);
    if begins && model.outage.in_a_row >= plan.waits {
        let given_up = give_up(actor, plan.waits);
        return Reply::pending(async move {
            told.await;
            given_up.await;
        });
    }
    let waits = begins.then(|| wait(actor, &plan, stop, after));
    Reply::pending(async move {
        told.await;
        if let Some(waits) = waits {
            listener.hears(waits).await;
        }
    })
}

/// Puts `trial`, which got no connection, first in line again and has it go
/// out at once. After a few more such failures the provider is left alone,
/// and then the evaluation waits for it.
pub(super) fn go_again(actor: &mut Actor, trial: Trial, back: PutBack) -> BoxFuture<'static, ()> {
    let Some((listener, _)) = actor.model.heard_by() else {
        return Reply::ready();
    };
    let outage = &mut actor.model.outage;
    let tries = outage.tries(trial);
    let last = back.scored.clone();
    let known = outage.not_connected.entry((trial.case, trial.number));
    let (times, scored) = known.or_insert_with(|| (0, last.clone()));
    *times += usize::from(!tries);
    *scored = last;
    let told = in_line_again(actor, &listener, trial, back);
    let me = actor.handle().clone();
    Reply::pending(async move {
        told.await;
        // Not from here: its record has to be gone before it begins one.
        me.send(OutAgain).await;
    })
}

/// The trials that can go out after one got no connection.
pub(super) fn out_again(actor: &mut Actor) -> Vec<Trial> {
    match actor.model.outage.stage {
        // The one that was to find out has not, unless it is out again.
        Stage::Tries(one) if actor.model.waits_again(one) => try_one(actor),
        Stage::None => actor.model.queue.go_on(),
        Stage::Tries(_) | Stage::Waits { .. } | Stage::GaveUp => Vec::new(),
    }
}

/// Puts `trial` first in line. The future removes its record and tells
/// whoever listens.
fn in_line_again(
    actor: &mut Actor,
    listener: &Listener,
    trial: Trial,
    mut back: PutBack,
) -> BoxFuture<'static, ()> {
    let put_back = TrialPutBack {
        id: back.started.id.clone(),
        case: back.started.case.clone(),
        trial: back.started.trial,
        run: back.started.run.clone(),
    };
    let record = back.started.record.clone();
    back.scored.result.record = None;
    let model = &mut actor.model;
    model.queue.put_back(trial);
    model.back.insert((trial.case, trial.number), back);
    let listener = listener.clone();
    Box::pin(async move {
        // Before anyone hears that it is put back, and before it can begin
        // a second time under the same name.
        no_record(record).await;
        listener.hears(put_back).await;
    })
}

/// Removes the record of a trial that sent nothing.
pub(super) async fn no_record(record: Option<PathBuf>) {
    if let Some(record) = record {
        if let Err(error) = tokio::fs::remove_file(&record).await {
            tracing::debug!(%error, "the record of a trial that sent nothing");
        }
    }
}

/// Begins a wait of `time`, and returns what to say of it.
fn wait(
    actor: &mut Actor,
    plan: &Plan,
    stop: CancellationToken,
    time: Duration,
) -> EvaluationWaits {
    let me = actor.handle().clone();
    // The provider's own clock: it said how long it is left alone.
    let clocked = plan.job.engine().wait_clock().times(&me);
    let outage = &mut actor.model.outage;
    outage.in_a_row += 1;
    outage.number += 1;
    let told = EvaluationWaits {
        id: plan.id.clone(),
        provider: plan.job.facts().provider,
        time,
        wait: outage.in_a_row,
        of: plan.waits,
    };
    let number = outage.number;
    let over = CancellationToken::new();
    outage.stage = Stage::Waits {
        timer: clocked.send_after(TryOne { number }, time),
        over: over.clone(),
        told: told.clone(),
    };
    // Whoever cancels the token tells no actor, and there may be no trial out
    // that would notice.
    actor.handle().tracker().spawn(async move {
        tokio::select! {
            biased;
            () = over.cancelled() => {}
            () = stop.cancelled() => me.send(StopEvaluation).await,
        }
    });
    told
}

/// Ends the wait that `rang` means, and returns the trial that is to find
/// out whether the provider answers.
pub(super) fn wake(actor: &mut Actor, rang: &TryOne) -> Vec<Trial> {
    let outage = &mut actor.model.outage;
    if !matches!(outage.stage, Stage::Waits { .. }) || rang.number != outage.number {
        return Vec::new();
    }
    outage.is_over();
    try_one(actor)
}

/// Lets one trial out to find out whether the provider answers.
pub(super) fn try_one(actor: &mut Actor) -> Vec<Trial> {
    let one = actor.model.queue.try_one();
    actor.model.outage.stage = one.first().map_or(Stage::None, |one| Stage::Tries(*one));
    one
}

/// Makes none of the trials that are left, after `waits` waits in a row.
fn give_up(actor: &mut Actor, waits: usize) -> BoxFuture<'static, ()> {
    let model = &mut actor.model;
    model.outage.stage = Stage::GaveUp;
    let before = model.queue.scores().len();
    let mut back = std::mem::take(&mut model.back);
    let times = if waits == 1 { "wait" } else { "waits" };
    let why = format!("not sent: the provider still did not answer after {waits} {times}");
    let not_connected = std::mem::take(&mut model.outage.not_connected);
    model.queue.score_those_that_wait(|trial| {
        let key = (trial.case, trial.number);
        // What happened to it says more than that it was not made again.
        if let Some((_, last)) = not_connected.get(&key) {
            let Scored { case, result } = Scored::clone(last);
            let result = result.never_sent();
            return Scored { case, result };
        }
        let mut scored = match back.remove(&key) {
            Some(refused) => *refused.scored,
            None => Scored {
                case: trial.case,
                result: TrialResult::began(trial.number).never_sent(),
            },
        };
        scored.result.error = Some(TrialError::of(FailureClass::Provider, why.clone()));
        scored
    });
    let finished = model.finished_since(before);
    lets_go(actor, Vec::new(), finished)
}
