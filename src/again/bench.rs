//! Running trials side by side.
//!
//! One actor owns a set of trials while they run: which are waiting, how
//! many are out, and the scores that have come back. Each trial runs as a
//! task off the actor's mailbox and comes home as a message, so the count
//! of what is running and the list of what has finished change in one place
//! and in the order the trials ended.
//!
//! What a score is, is the caller's: an evaluation's has a verdict and a
//! record, and the bench only needs to hand it on.

use acton_reactive::prelude::*;
use futures::future::BoxFuture;
use futures::FutureExt as _;
use std::collections::VecDeque;
use std::fmt;
use std::marker::PhantomData;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::time::Duration;

/// How long the caller waits for the scores: as long as the trials take.
///
/// A year stands in for "no limit". Each trial is bounded by its own run's
/// limits, not by this.
const PATIENCE: Duration = Duration::from_secs(365 * 24 * 60 * 60);

/// One run of one case.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Trial {
    /// The case, by position in the dataset.
    pub(crate) case: usize,
    /// Which run of the case this is, counted from 1.
    pub(crate) number: usize,
}

/// What runs a trial. The bench decides when; this decides how.
pub(crate) trait Trials: Send + Sync + 'static {
    /// What a trial comes to.
    type Score: Clone + fmt::Debug + Send + Sync + 'static;

    /// Runs one trial to its score. A run that fails is a score too.
    fn run(self: Arc<Self>, trial: Trial) -> BoxFuture<'static, Self::Score>;

    /// The score of a trial that broke instead of finishing.
    fn lost(&self, trial: Trial) -> Self::Score;

    /// Told as each trial comes in, in the order they finish.
    fn came_in(&self, _scored: &Self::Score, _done: usize, _of: usize) {}
}

/// Every case `times` over: each case once, then each case again, so the
/// second run of a case starts after its first has had time to finish.
pub(crate) fn schedule(cases: usize, times: usize) -> Vec<Trial> {
    (1..=times)
        .flat_map(|number| (0..cases).map(move |case| Trial { case, number }))
        .collect()
}

/// Runs `trials` with no more than `limit` out at once and returns their
/// scores in the order they finished.
///
/// # Errors
///
/// When the bench stopped before the last trial was in, as it does when
/// `runtime` shuts down.
pub(crate) async fn run<T: Trials>(
    runtime: &ActorRuntime,
    how: Arc<T>,
    trials: Vec<Trial>,
    limit: usize,
) -> Result<Vec<T::Score>, AskError> {
    let mut runtime = runtime.clone();
    let mut bench = runtime.new_actor_with_name::<Bench<T>>("bench".to_string());
    bench.model.queue = Queue::new(limit);
    bench.model.how = Some(how);

    bench.mutate_on::<Score<T::Score>>(|actor, ctx| {
        actor.model.asked = Some(ctx.reply_envelope());
        let next = actor.model.queue.add(ctx.message().trials.clone());
        send_out(actor.handle(), actor.model.how.as_ref(), next);
        // An evaluation of nothing is over as soon as it is asked for.
        let report = actor.model.report();
        Reply::pending(deliver(report))
    });
    bench.mutate_on::<CameIn<T::Score>>(|actor, ctx| {
        let scored = ctx.message().0.clone();
        let next = actor.model.queue.came_in(scored.clone());
        if let Some(how) = &actor.model.how {
            let (done, of) = actor.model.queue.progress();
            how.came_in(&scored, done, of);
        }
        send_out(actor.handle(), actor.model.how.as_ref(), next);
        let report = actor.model.report();
        Reply::pending(deliver(report))
    });

    let bench = bench.start().await;
    let scores = bench
        .ask_with_timeout(Score::<T::Score>::of(trials), PATIENCE)
        .await;
    if let Err(error) = bench.stop().await {
        tracing::debug!("the bench did not stop cleanly: {error}");
    }
    scores.map(|Scores(scores)| scores)
}

/// Run these trials and answer with their scores.
#[derive(Clone, Debug)]
struct Score<S> {
    trials: Vec<Trial>,
    scored_as: PhantomData<fn() -> S>,
}

impl<S> Score<S> {
    fn of(trials: Vec<Trial>) -> Self {
        Self {
            trials,
            scored_as: PhantomData,
        }
    }
}

impl<S: Clone + fmt::Debug + Send + Sync + 'static> Request for Score<S> {
    type Response = Scores<S>;
}

/// Every trial's score, in the order they finished.
#[derive(Clone, Debug)]
struct Scores<S>(Vec<S>);

/// A trial finished.
#[derive(Clone, Debug)]
struct CameIn<S>(S);

/// The bench's state. Every change to it arrives as a message.
struct Bench<T: Trials> {
    queue: Queue<T::Score>,
    /// What runs a trial.
    how: Option<Arc<T>>,
    /// Who asked for the scores, held until the last trial is in.
    asked: Option<OutboundEnvelope>,
}

// Not derived: `T` itself needs neither a default nor a way to print.
impl<T: Trials> Default for Bench<T> {
    fn default() -> Self {
        Self {
            queue: Queue::default(),
            how: None,
            asked: None,
        }
    }
}

impl<T: Trials> fmt::Debug for Bench<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Bench")
            .field("queue", &self.queue)
            .finish_non_exhaustive()
    }
}

impl<T: Trials> Bench<T> {
    /// The scores and who they go to, once every trial is in and someone
    /// has asked. Hands them over once.
    fn report(&mut self) -> Option<(OutboundEnvelope, Vec<T::Score>)> {
        if !self.queue.is_done() {
            return None;
        }
        let asked = self.asked.take()?;
        Some((asked, self.queue.take_scores()))
    }
}

/// Sends the scores to whoever asked, when there is something to send.
async fn deliver<S>(report: Option<(OutboundEnvelope, Vec<S>)>)
where
    S: Clone + fmt::Debug + Send + Sync + 'static,
{
    if let Some((asked, scores)) = report {
        asked.send(Scores(scores)).await;
    }
}

/// Starts each of `trials` as a task of the bench's own. The task's score
/// comes back to the bench as a message.
fn send_out<T: Trials>(bench: &ActorHandle, how: Option<&Arc<T>>, trials: Vec<Trial>) {
    let Some(how) = how else {
        return;
    };
    for trial in trials {
        let (home, how) = (bench.clone(), Arc::clone(how));
        bench.tracker().spawn(async move {
            // A trial that panics still has to come in, or the bench would
            // wait for it for good.
            let scored = AssertUnwindSafe(Arc::clone(&how).run(trial))
                .catch_unwind()
                .await
                .unwrap_or_else(|_| how.lost(trial));
            home.send(CameIn(scored)).await;
        });
    }
}

/// The order of work: what waits, how much is out, what has come back.
#[derive(Debug)]
pub(crate) struct Queue<S> {
    waiting: VecDeque<Trial>,
    out: usize,
    limit: usize,
    scored: Vec<S>,
    total: usize,
    /// Set while no other trial may go out, whatever the limit leaves.
    held: bool,
}

impl<S> Default for Queue<S> {
    fn default() -> Self {
        Self::new(1)
    }
}

impl<S> Queue<S> {
    /// A queue that lets `limit` trials out at once, and never fewer than
    /// one.
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            waiting: VecDeque::new(),
            out: 0,
            limit: limit.max(1),
            scored: Vec::new(),
            total: 0,
            held: false,
        }
    }

    /// Takes on `trials` and returns the ones to start now.
    pub(crate) fn add(&mut self, trials: Vec<Trial>) -> Vec<Trial> {
        self.total += trials.len();
        self.waiting.extend(trials);
        self.next()
    }

    /// Notes one finished trial and returns the ones to start in its place.
    pub(crate) fn came_in(&mut self, scored: S) -> Vec<Trial> {
        self.out = self.out.saturating_sub(1);
        self.scored.push(scored);
        self.next()
    }

    /// Notes that a trial which was out has no score, and returns the ones to
    /// start in its place.
    pub(crate) fn went_away(&mut self) -> Vec<Trial> {
        self.out = self.out.saturating_sub(1);
        self.next()
    }

    /// Drops the trials that wait, so that none starts any more.
    pub(crate) fn let_none_wait(&mut self) {
        self.waiting.clear();
    }

    /// Puts a trial that was out first in line again, and lets no other out
    /// until [`go_on`](Self::go_on).
    pub(crate) fn put_back(&mut self, trial: Trial) {
        self.out = self.out.saturating_sub(1);
        self.waiting.push_front(trial);
        self.held = true;
    }

    /// Lets no other trial out until [`go_on`](Self::go_on).
    pub(crate) const fn hold(&mut self) {
        self.held = true;
    }

    /// Lets one waiting trial out while the others are held.
    pub(crate) fn try_one(&mut self) -> Vec<Trial> {
        let one: Vec<Trial> = self.waiting.pop_front().into_iter().collect();
        self.out += one.len();
        one
    }

    /// Holds nothing back any more, and returns the trials to start now.
    pub(crate) fn go_on(&mut self) -> Vec<Trial> {
        self.held = false;
        self.next()
    }

    /// Scores all that wait as `score` says, so that none starts any more,
    /// and returns how many those were.
    pub(crate) fn score_those_that_wait(&mut self, score: impl FnMut(Trial) -> S) -> usize {
        self.held = false;
        let waiting = std::mem::take(&mut self.waiting);
        let count = waiting.len();
        self.scored.extend(waiting.into_iter().map(score));
        count
    }

    /// The scores so far, in the order the trials finished.
    pub(crate) fn scores(&self) -> &[S] {
        &self.scored
    }

    /// As many waiting trials as the limit leaves room for.
    fn next(&mut self) -> Vec<Trial> {
        if self.held {
            return Vec::new();
        }
        let room = self.limit.saturating_sub(self.out).min(self.waiting.len());
        self.out += room;
        self.waiting.drain(..room).collect()
    }

    /// Whether nothing waits and nothing is out.
    pub(crate) fn is_done(&self) -> bool {
        self.waiting.is_empty() && self.out == 0
    }

    /// How many trials are in, and of how many.
    fn progress(&self) -> (usize, usize) {
        (self.scored.len(), self.total)
    }

    fn take_scores(&mut self) -> Vec<S> {
        std::mem::take(&mut self.scored)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::ActorHost;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::Semaphore;

    /// What a trial of these tests comes to.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Went {
        Well,
        Badly,
        Nowhere(usize),
    }

    #[test]
    fn every_case_runs_once_before_any_runs_twice() {
        let trials = schedule(2, 2);

        let order: Vec<(usize, usize)> = trials
            .iter()
            .map(|trial| (trial.case, trial.number))
            .collect();
        assert_eq!(order, [(0, 1), (1, 1), (0, 2), (1, 2)]);
    }

    #[test]
    fn a_trial_that_is_put_back_goes_out_alone_and_first() {
        let mut queue: Queue<Went> = Queue::new(2);
        let out = queue.add(schedule(4, 1));
        assert_eq!(out.len(), 2);

        queue.put_back(out[1]);
        assert!(queue.came_in(Went::Well).is_empty(), "the others are held");
        assert!(!queue.is_done());
        assert_eq!(queue.try_one(), [out[1]]);

        assert!(queue.came_in(Went::Well).is_empty(), "until they may go on");
        assert_eq!(queue.go_on().len(), 2);
        queue.put_back(Trial { case: 2, number: 1 });
        queue.came_in(Went::Well);
        assert_eq!(queue.score_those_that_wait(|_| Went::Badly), 1);
        assert!(queue.is_done());
        assert_eq!(queue.scores().len(), 4);
    }

    #[test]
    fn the_queue_lets_out_no_more_than_its_limit() {
        let mut queue = Queue::new(2);

        let first = queue.add(schedule(5, 1));
        assert_eq!(first.len(), 2);
        assert!(!queue.is_done());

        // One comes in, one goes out in its place.
        let next = queue.came_in(Went::Well);
        assert_eq!(next.len(), 1);
        assert_eq!(next[0].case, 2);
        assert_eq!(queue.progress(), (1, 5));

        // Nothing goes out while both places are still taken.
        let mut out = vec![first[1], next[0]];
        while out.pop().is_some() {
            out.extend(queue.came_in(Went::Well));
            assert!(queue.out <= 2, "never more than the limit");
        }
        assert!(queue.is_done());
        assert_eq!(queue.take_scores().len(), 5);
    }

    #[test]
    fn a_queue_whose_waiting_trials_are_dropped_is_done_once_the_others_are_home() {
        let mut queue = Queue::<Went>::new(2);
        queue.add(schedule(5, 1));

        queue.let_none_wait();
        assert!(queue.went_away().is_empty(), "none starts in its place");
        assert!(!queue.is_done(), "one is still out");

        assert!(queue.came_in(Went::Well).is_empty());
        assert!(queue.is_done());
        // Only a trial that finished has a score.
        assert_eq!(queue.scores(), [Went::Well]);
    }

    #[test]
    fn a_limit_of_nothing_still_runs_one_at_a_time() {
        let mut queue = Queue::<Went>::new(0);

        assert_eq!(queue.add(schedule(3, 1)).len(), 1);
    }

    #[test]
    fn an_empty_queue_is_done_before_it_starts() {
        let mut queue = Queue::<Went>::new(4);

        assert!(queue.add(Vec::new()).is_empty());
        assert!(queue.is_done());
    }

    /// Trials that hold a place until the test lets them go, and count how
    /// many held one at once.
    struct Held {
        gate: Semaphore,
        out: AtomicUsize,
        most: AtomicUsize,
        announced: AtomicUsize,
    }

    impl Trials for Held {
        type Score = Went;

        fn run(self: Arc<Self>, trial: Trial) -> BoxFuture<'static, Went> {
            Box::pin(async move {
                let out = self.out.fetch_add(1, Ordering::SeqCst) + 1;
                self.most.fetch_max(out, Ordering::SeqCst);
                let pass = self.gate.acquire().await.expect("the gate stays open");
                pass.forget();
                self.out.fetch_sub(1, Ordering::SeqCst);
                assert!(trial.case != 3, "the fourth case breaks");
                if trial.case.is_multiple_of(2) {
                    Went::Well
                } else {
                    Went::Badly
                }
            })
        }

        fn lost(&self, trial: Trial) -> Went {
            Went::Nowhere(trial.case)
        }

        fn came_in(&self, _scored: &Went, done: usize, of: usize) {
            assert_eq!(of, 6);
            // Told in order, one at a time.
            assert_eq!(self.announced.fetch_add(1, Ordering::SeqCst) + 1, done);
        }
    }

    #[tokio::test]
    async fn the_bench_runs_every_trial_within_its_limit_and_reports_once() {
        let (_host, runtime) = ActorHost::launch().await.expect("the actors start");
        let held = Arc::new(Held {
            gate: Semaphore::new(0),
            out: AtomicUsize::new(0),
            most: AtomicUsize::new(0),
            announced: AtomicUsize::new(0),
        });

        let running = tokio::spawn({
            let (runtime, held) = (runtime.clone(), Arc::clone(&held));
            async move { run(&runtime, held, schedule(6, 1), 2).await }
        });
        // Every trial is let through; only two can be holding at a time.
        held.gate.add_permits(6);
        let scores = running
            .await
            .expect("the evaluation does not panic")
            .expect("the bench reports");

        assert_eq!(scores.len(), 6);
        assert!(held.most.load(Ordering::SeqCst) <= 2);
        assert_eq!(held.announced.load(Ordering::SeqCst), 6);
        // Cases 0, 2 and 4 pass. Case 3 broke and is reported as such.
        let well = scores.iter().filter(|went| **went == Went::Well).count();
        assert_eq!(well, 3);
        assert_eq!(
            scores
                .iter()
                .filter(|went| matches!(went, Went::Nowhere(_)))
                .collect::<Vec<_>>(),
            [&Went::Nowhere(3)]
        );
    }

    #[tokio::test]
    async fn an_evaluation_of_nothing_reports_at_once() {
        let (_host, runtime) = ActorHost::launch().await.expect("the actors start");
        let held = Arc::new(Held {
            gate: Semaphore::new(0),
            out: AtomicUsize::new(0),
            most: AtomicUsize::new(0),
            announced: AtomicUsize::new(0),
        });

        let scores = run(&runtime, held, Vec::new(), 2).await;

        assert!(scores.expect("the bench reports").is_empty());
    }
}
