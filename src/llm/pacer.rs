//! One rate limit for every model of a provider.
//!
//! A person writes `requests_per_minute` for a provider, and each of its
//! models is asked by an actor of its own. Where there is more than one, a
//! [`RequestPacer`] owns the count for all of them: a model asks it for a
//! permit before it sends, and hears when it may. Who asked first is served
//! first, whichever model it is.
//!
//! A permit counts for the minute it was given in. One that is never used,
//! because the actor that asked for it is gone, ends with that minute, so
//! nothing has to be cleaned up for the others to go on.
//!
//! What a service itself refuses with a rate limit is not known here. Most
//! services limit each model on its own, so that stays with the model.

use acton_reactive::prelude::*;
use mti::prelude::*;
use std::collections::{HashSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::tell;

/// Length of the window requests are counted in.
pub(super) const RATE_LIMIT_WINDOW: Duration = Duration::from_secs(60);

/// Names one permit, from when it is asked for.
///
/// The request's correlation ID is not enough: a request the service refused
/// is sent again under the same one, and counts again.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct PermitId(MagicTypeId);

impl PermitId {
    pub(crate) fn new() -> Self {
        Self("permit".create_type_id::<V7>())
    }
}

/// Asks for a permit to send one request. The answer is a [`PermitSaid`],
/// which for one that waits comes when it is its turn.
#[acton_message]
pub(crate) struct AskPermit {
    pub(crate) permit: PermitId,
    /// The model that asks, by its name as a provider.
    pub(crate) model: String,
    /// Whether it can wait, and with how many others of its model.
    pub(crate) wait: Wait,
}

/// Whether a request can wait for its permit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wait {
    /// It is refused when it can't go at once.
    Never,
    /// It waits when fewer than this many of its model do.
    Behind(usize),
    /// It waits however many do.
    Always,
}

/// What became of a permit that was asked for.
#[acton_message]
#[derive(PartialEq, Eq)]
pub(crate) enum PermitSaid {
    /// The request may be sent now.
    Go(PermitId),
    /// It can't go at once and was not to wait. There is room after this
    /// long.
    NotNow(PermitId, Duration),
    /// As many of its model wait as may.
    Full(PermitId),
}

/// A permit is not needed any more, whether it was given or is waited for.
#[acton_message]
pub(crate) struct PermitBack(pub(crate) PermitId);

/// A request was sent without waiting for a permit, and counts.
#[acton_message]
pub(crate) struct SentAnyway(pub(crate) PermitId);

/// What a model had sent before it shared its limit.
#[acton_message]
pub(crate) struct SentBefore {
    pub(crate) requests: u32,
    /// When the window they were sent in began.
    pub(crate) since: Instant,
}

/// The actor of a model stops, and nothing it waits for is needed.
#[acton_message]
pub(crate) struct ModelGone(pub(crate) String);

/// The window that was full is over.
#[acton_message]
struct WindowOver;

/// One that waits for its permit.
#[derive(Debug)]
struct Waiting<A> {
    permit: PermitId,
    model: String,
    asker: A,
}

/// The count of the window, and who waits for the next one.
///
/// `A` is where an answer goes.
#[derive(Debug)]
struct Pace<A> {
    /// How many requests a window takes.
    limit: usize,
    began: Option<Instant>,
    /// The permits given in this window.
    given: HashSet<PermitId>,
    /// What was sent in it before anyone asked here.
    before: usize,
    line: VecDeque<Waiting<A>>,
}

impl<A> Default for Pace<A> {
    fn default() -> Self {
        Self {
            limit: 0,
            began: None,
            given: HashSet::new(),
            before: 0,
            line: VecDeque::new(),
        }
    }
}

impl<A> Pace<A> {
    fn ends_at(&self) -> Option<Instant> {
        self.began.map(|began| began + RATE_LIMIT_WINDOW)
    }

    /// Forgets a window that is over.
    fn look_at(&mut self, now: Instant) {
        if self.ends_at().is_some_and(|end| now >= end) {
            self.began = None;
            self.given.clear();
            self.before = 0;
        }
    }

    fn has_room(&self) -> bool {
        self.given.len() + self.before < self.limit
    }

    /// Counts a permit. The window begins with the first.
    fn give(&mut self, permit: PermitId, now: Instant) {
        self.began.get_or_insert(now);
        self.given.insert(permit);
    }

    /// Takes a question. The answer, unless it waits.
    fn ask(&mut self, ask: AskPermit, asker: A, now: Instant) -> Option<(A, PermitSaid)> {
        let AskPermit {
            permit,
            model,
            wait,
        } = ask;
        self.look_at(now);
        if self.line.is_empty() && self.has_room() {
            self.give(permit.clone(), now);
            return Some((asker, PermitSaid::Go(permit)));
        }
        let ahead = self.line.iter().filter(|one| one.model == model).count();
        let refused = match wait {
            Wait::Never => {
                let left = self.ends_at().map(|end| end.saturating_duration_since(now));
                Some(PermitSaid::NotNow(
                    permit.clone(),
                    left.unwrap_or(RATE_LIMIT_WINDOW),
                ))
            }
            Wait::Behind(room) if ahead >= room => Some(PermitSaid::Full(permit.clone())),
            Wait::Behind(_) | Wait::Always => None,
        };
        if let Some(refused) = refused {
            return Some((asker, refused));
        }
        self.line.push_back(Waiting {
            permit,
            model,
            asker,
        });
        None
    }

    /// Gives permits to those who waited longest, as many as there is room
    /// for.
    fn serve(&mut self, now: Instant) -> Vec<(A, PermitSaid)> {
        self.look_at(now);
        let mut served = Vec::new();
        while self.has_room() {
            let Some(next) = self.line.pop_front() else {
                break;
            };
            self.give(next.permit.clone(), now);
            served.push((next.asker, PermitSaid::Go(next.permit)));
        }
        served
    }

    fn back(&mut self, permit: &PermitId) {
        self.given.remove(permit);
        self.line.retain(|one| one.permit != *permit);
    }

    fn sent_before(&mut self, sent: &SentBefore, now: Instant) {
        self.look_at(now);
        // One window from here on, and the older one ends first.
        self.began = Some(self.began.map_or(sent.since, |own| own.min(sent.since)));
        self.before += usize::try_from(sent.requests).unwrap_or(usize::MAX);
        self.look_at(now);
    }

    /// When there will be room for whoever waits.
    fn next(&self) -> Option<Instant> {
        self.ends_at().filter(|_| !self.line.is_empty())
    }
}

/// Owns how many requests the models of one provider may still send.
#[acton_actor(no_default)]
pub(crate) struct RequestPacer {
    pace: Pace<OutboundEnvelope>,
    clock: Arc<dyn Clock>,
    /// The timer for the end of the window, while someone waits for it.
    timer: Option<ScheduledSend>,
}

impl Default for RequestPacer {
    fn default() -> Self {
        Self {
            pace: Pace::default(),
            clock: Arc::new(SystemClock),
            timer: None,
        }
    }
}

impl RequestPacer {
    /// Starts one that lets `per_minute` requests go in a minute, by `clock`.
    pub(crate) async fn spawn(
        runtime: &mut ActorRuntime,
        per_minute: u32,
        clock: Arc<dyn Clock>,
    ) -> ActorHandle {
        let mut builder = runtime.new_actor_with_name::<Self>("request_pacer".to_string());
        builder.model.pace.limit = usize::try_from(per_minute).unwrap_or(usize::MAX);
        builder.model.clock = clock;

        builder.mutate_on::<AskPermit>(|actor, ctx| {
            let now = actor.model.clock.now();
            let asker = ctx.reply_envelope();
            let said = actor.model.pace.ask(ctx.message().clone(), asker, now);
            go_on(actor, said.into_iter().collect());
            Reply::ready()
        });
        builder.mutate_on::<PermitBack>(|actor, ctx| {
            actor.model.pace.back(&ctx.message().0);
            go_on(actor, Vec::new());
            Reply::ready()
        });
        builder.mutate_on::<SentAnyway>(|actor, ctx| {
            let now = actor.model.clock.now();
            actor.model.pace.look_at(now);
            actor.model.pace.give(ctx.message().0.clone(), now);
            Reply::ready()
        });
        builder.mutate_on::<SentBefore>(|actor, ctx| {
            let now = actor.model.clock.now();
            actor.model.pace.sent_before(ctx.message(), now);
            Reply::ready()
        });
        builder.mutate_on::<ModelGone>(|actor, ctx| {
            let gone = &ctx.message().0;
            actor.model.pace.line.retain(|one| one.model != *gone);
            Reply::ready()
        });
        builder.mutate_on::<WindowOver>(|actor, _| {
            actor.model.timer = None;
            go_on(actor, Vec::new());
            Reply::ready()
        });
        builder.start().await
    }
}

/// Serves whoever can be, sends the answers, and sees to it that the next
/// window finds those who wait.
fn go_on(
    actor: &mut ManagedActor<Started, RequestPacer>,
    mut said: Vec<(OutboundEnvelope, PermitSaid)>,
) {
    let now = actor.model.clock.now();
    said.extend(actor.model.pace.serve(now));
    if !said.is_empty() {
        // Not awaited here. A provider waits for room in this mailbox when
        // it asks, and must never find this actor waiting for room in its
        // own. The tracker ends these before the actor does.
        actor.handle().tracker().spawn(async move {
            for (asker, answer) in said {
                // A provider can stop while it waits for its turn.
                tell::the_asker(&asker, answer).await;
            }
        });
    }
    if actor.model.timer.is_none() {
        if let Some(at) = actor.model.pace.next() {
            let me = actor.handle().with_clock(actor.model.clock.clone());
            actor.model.timer = Some(me.send_at(WindowOver, at));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask(permit: &PermitId, model: &str, wait: Wait) -> AskPermit {
        AskPermit {
            permit: permit.clone(),
            model: model.to_string(),
            wait,
        }
    }

    fn pace(limit: usize) -> Pace<&'static str> {
        Pace {
            limit,
            ..Pace::default()
        }
    }

    fn permits<const N: usize>() -> [PermitId; N] {
        std::array::from_fn(|_| PermitId::new())
    }

    /// Who asked first goes first, so a model with many requests does not
    /// keep another from its turn.
    #[test]
    fn the_models_share_one_count_in_the_order_they_asked() {
        let mut pace = pace(2);
        let now = Instant::now();
        let [a, b, c, d, e] = permits();
        for (permit, model) in [(&a, "opus"), (&b, "opus")] {
            let said = pace.ask(ask(permit, model, Wait::Always), "x", now);
            assert_eq!(said, Some(("x", PermitSaid::Go(permit.clone()))));
        }
        for (permit, model) in [(&c, "opus"), (&d, "haiku"), (&e, "opus")] {
            assert_eq!(pace.ask(ask(permit, model, Wait::Always), "x", now), None);
        }
        let end = now + RATE_LIMIT_WINDOW;
        assert_eq!(pace.next(), Some(end));
        assert_eq!(pace.serve(end - Duration::from_millis(1)), []);
        let go = |permit: &PermitId| ("x", PermitSaid::Go(permit.clone()));
        assert_eq!(pace.serve(end), [go(&c), go(&d)]);
        assert_eq!(pace.serve(end + RATE_LIMIT_WINDOW), [go(&e)]);
        assert_eq!(pace.next(), None);
    }

    #[test]
    fn one_that_can_not_wait_is_told_and_each_model_has_its_own_room() {
        let mut pace = pace(1);
        let now = Instant::now();
        let [a, b, c, d, e] = permits();
        pace.ask(ask(&a, "opus", Wait::Never), "x", now);
        let later = now + Duration::from_secs(20);
        assert_eq!(
            pace.ask(ask(&b, "opus", Wait::Never), "x", later),
            Some(("x", PermitSaid::NotNow(b, Duration::from_secs(40))))
        );
        let room = Wait::Behind(1);
        assert_eq!(pace.ask(ask(&c, "opus", room), "x", later), None);
        assert_eq!(
            pace.ask(ask(&d, "opus", room), "x", later),
            Some(("x", PermitSaid::Full(d)))
        );
        assert_eq!(pace.ask(ask(&e, "haiku", room), "x", later), None);
    }

    /// A permit handed back makes room at once, once, and one that is never
    /// heard of again is forgotten with its window.
    #[test]
    fn a_permit_nobody_uses_blocks_nothing() {
        let mut pace = pace(1);
        let now = Instant::now();
        let [a, b, c, d] = permits();
        pace.ask(ask(&a, "opus", Wait::Always), "x", now);
        pace.ask(ask(&b, "opus", Wait::Always), "x", now);
        pace.ask(ask(&c, "haiku", Wait::Always), "x", now);
        pace.back(&b);
        pace.back(&a);
        pace.back(&a);
        assert_eq!(pace.serve(now), [("x", PermitSaid::Go(c))]);

        let end = now + RATE_LIMIT_WINDOW;
        let said = pace.ask(ask(&d, "opus", Wait::Never), "x", end);
        assert_eq!(said, Some(("x", PermitSaid::Go(d))));
    }

    #[test]
    fn what_a_model_sent_before_it_shared_counts_until_its_own_window_ends() {
        let mut pace = pace(3);
        let now = Instant::now();
        let since = now.checked_sub(Duration::from_secs(50)).expect("a time");
        let sent = SentBefore { requests: 2, since };
        pace.sent_before(&sent, now);
        let [a, b] = permits();
        assert!(pace.ask(ask(&a, "opus", Wait::Always), "x", now).is_some());
        assert_eq!(pace.ask(ask(&b, "opus", Wait::Always), "x", now), None);
        assert_eq!(pace.next(), Some(since + RATE_LIMIT_WINDOW));

        // One that is over does not.
        let since = now.checked_sub(RATE_LIMIT_WINDOW).expect("a time");
        let mut pace = self::pace(1);
        pace.sent_before(&SentBefore { requests: 9, since }, now);
        assert!(pace.has_room());
    }
}
