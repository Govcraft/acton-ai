//! Tells whoever watches a turn that a request of it has no answer yet.
//!
//! The collector hears when a request goes out and when the first piece of
//! its answer comes, so it is the one that can tell. It sets itself a timer
//! for each request of a watched turn, and says once per turn that one rang.

use std::time::Duration;

use acton_reactive::prelude::*;

use super::StreamCollector;
use crate::clock::WaitClock;
use crate::messages::{RequestHeld, RequestSent};
use crate::tell;
use crate::types::{CorrelationId, TurnId};

/// Watch this turn, until [`Forget`] or the first [`Unanswered`].
#[acton_message]
struct Watch {
    turn: TurnId,
    watcher: Watcher,
}

/// The turn is over.
#[acton_message]
struct Forget(TurnId);

/// To itself: this much time is over since a request went out.
#[acton_message]
struct Rings {
    id: CorrelationId,
    /// The sending that was meant. A request can go out again.
    sent: u64,
}

/// To a watcher: a request of the turn went out `after` ago, and no text and
/// no tool call has come of it.
#[acton_message]
pub(crate) struct Unanswered {
    pub(crate) turn: TurnId,
    pub(crate) after: Duration,
    /// How long after it went out it is given up.
    pub(crate) allowed: Duration,
}

/// Who hears of a turn, and after how long.
#[derive(Debug, Clone)]
pub(super) struct Watcher {
    actor: ActorHandle,
    after: Duration,
}

/// A request that has no answer yet.
#[derive(Debug)]
pub(super) struct Silence {
    timer: ScheduledSend,
    sent: u64,
    allowed: Duration,
}

impl Drop for Silence {
    fn drop(&mut self) {
        self.timer.cancel();
    }
}

/// Has the collector watch a turn for as long as this is there.
pub(crate) struct Watched<'a> {
    collector: &'a ActorHandle,
    turn: TurnId,
}

impl<'a> Watched<'a> {
    /// Has `collector` tell `actor` with one [`Unanswered`] when a request
    /// of `turn` has no answer `after` this time. A request that is given up
    /// sooner says so itself. Call it before the turn begins.
    pub(crate) async fn begins(
        collector: &'a ActorHandle,
        turn: TurnId,
        actor: ActorHandle,
        after: Duration,
    ) -> Self {
        let watch = Watch {
            turn: turn.clone(),
            watcher: Watcher { actor, after },
        };
        // From here on, so that a caller that goes away takes it along.
        let watched = Self { collector, turn };
        collector.send(watch).await;
        watched
    }
}

impl Drop for Watched<'_> {
    fn drop(&mut self) {
        tell::soon_while_running(self.collector, Forget(self.turn.clone()));
    }
}

pub(super) fn configure(collector: &mut ManagedActor<Idle, StreamCollector>, clock: &WaitClock) {
    let clock = clock.clone();
    collector.mutate_on_sync::<Watch>(|actor, ctx| {
        let Watch { turn, watcher } = ctx.message();
        actor.model.watched.insert(turn.clone(), watcher.clone());
    });
    collector.mutate_on_sync::<Forget>(|actor, ctx| {
        actor.model.watched.remove(&ctx.message().0);
    });
    collector.mutate_on_sync::<RequestSent>(move |actor, ctx| {
        let request = ctx.message();
        let id = &request.correlation_id;
        let clocked = clock.times(actor.handle());
        let model = &mut actor.model;
        let Some(round) = model.rounds.get_mut(id) else {
            return;
        };
        round.was_sent_to(&request.model);
        round.silence = None;
        let watcher = model.watched.get(&round.turn);
        let Some(watcher) = watcher.filter(|it| it.after < request.allowed) else {
            return;
        };
        model.sent += 1;
        let rings = Rings {
            id: id.clone(),
            sent: model.sent,
        };
        round.silence = Some(Silence {
            timer: clocked.send_after(rings, watcher.after),
            sent: model.sent,
            allowed: request.allowed,
        });
    });
    collector.mutate_on_sync::<RequestHeld>(|actor, ctx| {
        let held = &ctx.message().correlation_id;
        if let Some(round) = actor.model.rounds.get_mut(held) {
            round.silence = None;
        }
    });
    collector.mutate_on::<Rings>(|actor, ctx| {
        let Rings { id, sent } = ctx.message();
        let model = &mut actor.model;
        let round = model.rounds.get_mut(id);
        let Some(round) = round.filter(|it| it.silence.as_ref().is_some_and(|it| it.sent == *sent))
        else {
            return Reply::ready();
        };
        let (Some(silence), Some(Watcher { actor, after })) =
            (round.silence.take(), model.watched.remove(&round.turn))
        else {
            return Reply::ready();
        };
        let unanswered = Unanswered {
            turn: round.turn.clone(),
            after,
            allowed: silence.allowed,
        };
        Reply::pending(async move { actor.send(unanswered).await })
    });
}
