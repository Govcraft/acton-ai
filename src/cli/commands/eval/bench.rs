//! Running trials side by side.
//!
//! One actor owns an evaluation while it runs: which trials are waiting,
//! how many are out, and the scores that have come back. Each trial runs as
//! a task off the actor's mailbox and comes home as a message, so the count
//! of what is running and the list of what has finished change in one place
//! and in the order the trials ended.

use super::results::{Scored, TrialError, TrialResult};
use crate::cli::error::CliError;
use acton_reactive::prelude::*;
use futures::future::BoxFuture;
use futures::FutureExt as _;
use std::collections::VecDeque;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::time::Duration;

/// How long the command waits for the scores: as long as the trials take.
///
/// A year stands in for "no limit". Each trial is bounded by its own run's
/// limits, not by this.
const PATIENCE: Duration = Duration::from_secs(365 * 24 * 60 * 60);

/// One run of one case.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Trial {
    /// The case, by position in the dataset.
    pub(super) case: usize,
    /// Which run of the case this is, counted from 1.
    pub(super) number: usize,
}

/// What runs a trial. The bench decides when; this decides how.
pub(super) trait Trials: Send + Sync + 'static {
    /// Runs one trial to its score. A run that fails is a score too.
    fn run(self: Arc<Self>, trial: Trial) -> BoxFuture<'static, Scored>;

    /// Told as each trial comes in, in the order they finish.
    fn came_in(&self, _scored: &Scored, _done: usize, _of: usize) {}
}

/// Every case `times` over: each case once, then each case again, so the
/// second run of a case starts after its first has had time to finish.
pub(super) fn schedule(cases: usize, times: usize) -> Vec<Trial> {
    (1..=times)
        .flat_map(|number| (0..cases).map(move |case| Trial { case, number }))
        .collect()
}

/// Runs `trials` with no more than `limit` out at once and returns their
/// scores in the order they finished.
pub(super) async fn run(
    runtime: &ActorRuntime,
    how: Arc<dyn Trials>,
    trials: Vec<Trial>,
    limit: usize,
) -> Result<Vec<Scored>, CliError> {
    let mut runtime = runtime.clone();
    let mut bench = runtime.new_actor_with_name::<Bench>("eval_bench".to_string());
    bench.model.queue = Queue::new(limit);
    bench.model.how = Some(how);

    bench.mutate_on::<Score>(|actor, ctx| {
        actor.model.asked = Some(ctx.reply_envelope());
        let next = actor.model.queue.add(ctx.message().trials.clone());
        send_out(actor.handle(), actor.model.how.as_ref(), next);
        // An evaluation of nothing is over as soon as it is asked for.
        let report = actor.model.report();
        Reply::pending(deliver(report))
    });
    bench.mutate_on::<CameIn>(|actor, ctx| {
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
    let scores = bench.ask_with_timeout(Score { trials }, PATIENCE).await;
    if let Err(error) = bench.stop().await {
        tracing::debug!("the eval bench did not stop cleanly: {error}");
    }
    scores
        .map(|Scores(scores)| scores)
        .map_err(|error| CliError::configuration(format!("the evaluation did not finish: {error}")))
}

/// Run these trials and answer with their scores.
#[acton_message]
struct Score {
    trials: Vec<Trial>,
}

impl Request for Score {
    type Response = Scores;
}

/// Every trial's score, in the order they finished.
#[acton_message]
struct Scores(Vec<Scored>);

/// A trial finished.
#[acton_message]
struct CameIn(Scored);

/// The bench's state. Every change to it arrives as a message.
#[acton_actor]
struct Bench {
    queue: Queue,
    /// What runs a trial.
    how: Option<Arc<dyn Trials>>,
    /// Who asked for the scores, held until the last trial is in.
    asked: Option<OutboundEnvelope>,
}

impl std::fmt::Debug for dyn Trials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Trials")
    }
}

impl Bench {
    /// The scores and who they go to, once every trial is in and someone
    /// has asked. Hands them over once.
    fn report(&mut self) -> Option<(OutboundEnvelope, Vec<Scored>)> {
        if !self.queue.is_done() {
            return None;
        }
        let asked = self.asked.take()?;
        Some((asked, self.queue.take_scores()))
    }
}

/// Sends the scores to whoever asked, when there is something to send.
async fn deliver(report: Option<(OutboundEnvelope, Vec<Scored>)>) {
    if let Some((asked, scores)) = report {
        asked.send(Scores(scores)).await;
    }
}

/// Starts each of `trials` as a task of the bench's own. The task's score
/// comes back to the bench as a message.
fn send_out(bench: &ActorHandle, how: Option<&Arc<dyn Trials>>, trials: Vec<Trial>) {
    let Some(how) = how else {
        return;
    };
    for trial in trials {
        let (home, how) = (bench.clone(), Arc::clone(how));
        bench.tracker().spawn(async move {
            // A trial that panics still has to come in, or the bench would
            // wait for it for good.
            let scored = AssertUnwindSafe(how.run(trial))
                .catch_unwind()
                .await
                .unwrap_or_else(|_| lost(trial));
            home.send(CameIn(scored)).await;
        });
    }
}

/// The score of a trial that broke instead of finishing.
fn lost(trial: Trial) -> Scored {
    Scored {
        case: trial.case,
        result: TrialResult {
            trial: trial.number,
            passed: false,
            failures: Vec::new(),
            error: Some(TrialError {
                kind: "runtime".to_string(),
                message: "the trial stopped unexpectedly; see the log".to_string(),
            }),
            answer: None,
            record: None,
            duration_ms: 0,
            input_tokens: 0,
            cache_read_tokens: 0,
            cache_creation_tokens: 0,
            output_tokens: 0,
            cost_microusd: None,
            tool_calls: Vec::new(),
        },
    }
}

/// The order of work: what waits, how much is out, what has come back.
#[derive(Debug, Default)]
struct Queue {
    waiting: VecDeque<Trial>,
    out: usize,
    limit: usize,
    scored: Vec<Scored>,
    total: usize,
}

impl Queue {
    /// A queue that lets `limit` trials out at once, and never fewer than
    /// one.
    fn new(limit: usize) -> Self {
        Self {
            limit: limit.max(1),
            ..Self::default()
        }
    }

    /// Takes on `trials` and returns the ones to start now.
    fn add(&mut self, trials: Vec<Trial>) -> Vec<Trial> {
        self.total += trials.len();
        self.waiting.extend(trials);
        self.next()
    }

    /// Notes one finished trial and returns the ones to start in its place.
    fn came_in(&mut self, scored: Scored) -> Vec<Trial> {
        self.out = self.out.saturating_sub(1);
        self.scored.push(scored);
        self.next()
    }

    /// As many waiting trials as the limit leaves room for.
    fn next(&mut self) -> Vec<Trial> {
        let room = self.limit.saturating_sub(self.out).min(self.waiting.len());
        self.out += room;
        self.waiting.drain(..room).collect()
    }

    /// Whether nothing waits and nothing is out.
    fn is_done(&self) -> bool {
        self.waiting.is_empty() && self.out == 0
    }

    /// How many trials are in, and of how many.
    fn progress(&self) -> (usize, usize) {
        (self.scored.len(), self.total)
    }

    fn take_scores(&mut self) -> Vec<Scored> {
        std::mem::take(&mut self.scored)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::ActorHost;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::Semaphore;

    fn score(trial: Trial, passed: bool) -> Scored {
        let mut scored = lost(trial);
        scored.result.passed = passed;
        scored.result.error = None;
        scored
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
    fn the_queue_lets_out_no_more_than_its_limit() {
        let mut queue = Queue::new(2);

        let first = queue.add(schedule(5, 1));
        assert_eq!(first.len(), 2);
        assert!(!queue.is_done());

        // One comes in, one goes out in its place.
        let next = queue.came_in(score(first[0], true));
        assert_eq!(next.len(), 1);
        assert_eq!(next[0].case, 2);
        assert_eq!(queue.progress(), (1, 5));

        // Nothing goes out while both places are still taken.
        let mut out = vec![first[1], next[0]];
        while let Some(trial) = out.pop() {
            out.extend(queue.came_in(score(trial, true)));
            assert!(queue.out <= 2, "never more than the limit");
        }
        assert!(queue.is_done());
        assert_eq!(queue.take_scores().len(), 5);
    }

    #[test]
    fn a_limit_of_nothing_still_runs_one_at_a_time() {
        let mut queue = Queue::new(0);

        assert_eq!(queue.add(schedule(3, 1)).len(), 1);
    }

    #[test]
    fn an_empty_queue_is_done_before_it_starts() {
        let mut queue = Queue::new(4);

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
        fn run(self: Arc<Self>, trial: Trial) -> BoxFuture<'static, Scored> {
            Box::pin(async move {
                let out = self.out.fetch_add(1, Ordering::SeqCst) + 1;
                self.most.fetch_max(out, Ordering::SeqCst);
                let pass = self.gate.acquire().await.expect("the gate stays open");
                pass.forget();
                self.out.fetch_sub(1, Ordering::SeqCst);
                assert!(trial.case != 3, "the fourth case breaks");
                score(trial, trial.case.is_multiple_of(2))
            })
        }

        fn came_in(&self, _scored: &Scored, done: usize, of: usize) {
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
        let passed = scores.iter().filter(|scored| scored.result.passed).count();
        // Cases 0, 2 and 4 pass. Case 3 broke and is reported as an error.
        assert_eq!(passed, 3);
        let broken: Vec<&Scored> = scores
            .iter()
            .filter(|scored| scored.result.error.is_some())
            .collect();
        assert_eq!(broken.len(), 1);
        assert_eq!(broken[0].case, 3);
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
