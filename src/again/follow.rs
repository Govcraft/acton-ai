//! The runs a front end asked for, as it hears of them.
//!
//! [`RunsAgain`](super::RunsAgain) plans and makes runs, and tells the actor
//! that asked. [`Followed`] is what such an actor keeps of it: the plan the
//! person looks at, the runs that are out and what came of the ones before.
//! It is a value with nothing in it that waits. The actor hands it every
//! answer, and sends what it says is to be sent:
//!
//! | The person | Ask it | Then send |
//! |---|---|---|
//! | wants to know what runs would do | [`plan`](Followed::plan) | [`PlanTurn`](super::PlanTurn) or [`PlanRuns`](super::PlanRuns) |
//! | says yes to the plan | [`start`](Followed::start) | [`StartRuns`](super::StartRuns) |
//! | stops them | [`stop`](Followed::stop) | [`StopRuns`](super::StopRuns) |
//!
//! An answer to something that was given up meanwhile changes nothing.

use super::{AgainErrorKind, NeedsYes, Run, RunEnding, RunFinished, RunPlan, RunsFinished};
use crate::case::Expect;
use crate::session::next::NotSaid;
use crate::types::{BatchId, TurnId};
use std::sync::Arc;

/// Why there is no plan.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum NotPlanned {
    /// The runs can't be made, and why.
    Because(AgainErrorKind),
    /// The chat can't say what it is set to now, for runs with that.
    NotSaid(NotSaid),
    /// Nobody answered, and why.
    Unheard(Arc<str>),
}

impl From<AgainErrorKind> for NotPlanned {
    fn from(why: AgainErrorKind) -> Self {
        Self::Because(why)
    }
}

impl From<NotSaid> for NotPlanned {
    fn from(why: NotSaid) -> Self {
        Self::NotSaid(why)
    }
}

/// How planning runs stands.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum Planning {
    /// Nobody asked.
    #[default]
    No,
    /// It is being found out what they would do.
    Asked,
    /// They would do this.
    There(Arc<RunPlan>),
    /// The person said yes to this plan, and the runs are about to start.
    Starting(Arc<RunPlan>),
    /// There is none, and why.
    None(NotPlanned),
}

/// How a batch of runs stands.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Stage {
    /// They are being made.
    Out,
    /// The person stopped them, and what is under way is ending.
    Stopping,
    /// The last one ended.
    Over(Arc<RunsFinished>),
    /// Nobody heard how they ended.
    Lost,
}

/// The runs that were started together.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Batch {
    /// What the person said yes to.
    pub plan: Arc<RunPlan>,
    /// The runs that ended, in the order of their sets and numbers.
    pub runs: Vec<Run>,
    /// How they stand.
    pub stage: Stage,
}

impl Batch {
    const fn of(plan: Arc<RunPlan>) -> Self {
        Self {
            plan,
            runs: Vec::new(),
            stage: Stage::Out,
        }
    }

    /// Whether some are still being made.
    #[must_use]
    pub const fn is_out(&self) -> bool {
        matches!(self.stage, Stage::Out | Stage::Stopping)
    }

    /// The runs in the order to look at them: by their numbers while some
    /// are still out, so that none moves under the person's hand. After that
    /// the ones that went wrong come first, each set for itself.
    #[must_use]
    pub fn in_order(&self) -> Vec<&Run> {
        let mut runs: Vec<&Run> = self.runs.iter().collect();
        if !self.is_out() {
            runs.sort_by_key(|run| (run.set, rank(&run.ending)));
        }
        runs
    }
}

/// Where a run stands among those of its batch.
const fn rank(ending: &RunEnding) -> u8 {
    match ending {
        RunEnding::Failed(_) => 0,
        RunEnding::Broke { .. } => 1,
        RunEnding::Stopped => 3,
        _ => 2,
    }
}

/// What was done about running the turns of a chat again. See the
/// [module documentation](self).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Followed {
    /// The plan for the turn at hand.
    pub planning: Planning,
    /// The runs that were made, the last ones of each turn.
    batches: Vec<Arc<Batch>>,
    /// How often a plan was asked for.
    asked: u64,
}

impl Followed {
    /// The runs of `turn`.
    #[must_use]
    pub fn of(&self, turn: &TurnId) -> Option<&Arc<Batch>> {
        self.batches.iter().find(|batch| batch.plan.turn == *turn)
    }

    /// The runs that are still being made.
    #[must_use]
    pub fn out(&self) -> Option<&Arc<Batch>> {
        self.batches.iter().find(|batch| batch.is_out())
    }

    /// The person wants to know what runs would do. Returns the number of
    /// that asking, which goes with its answer to [`planned`](Self::planned),
    /// or `None` when it is not to be asked: one batch is made at a time.
    #[must_use]
    pub fn plan(&mut self) -> Option<u64> {
        let busy = matches!(self.planning, Planning::Asked | Planning::Starting(_))
            || self.out().is_some();
        (!busy).then(|| {
            self.planning = Planning::Asked;
            self.asked += 1;
            self.asked
        })
    }

    /// What was answered to the asking with this number.
    pub fn planned(&mut self, nth: u64, answer: Result<RunPlan, NotPlanned>) {
        if self.planning == Planning::Asked && nth == self.asked {
            self.planning = match answer {
                Ok(plan) => Planning::There(Arc::new(plan)),
                Err(why) => Planning::None(why),
            };
        }
    }

    /// Another turn is at hand, so the plan is not for it.
    pub fn go_to_another(&mut self) {
        // One that is starting goes on: the person said yes to it.
        if !matches!(self.planning, Planning::Starting(_)) {
            self.planning = Planning::No;
        }
    }

    /// The person starts the runs of the plan `batch`. Returns whether that
    /// is to be done.
    #[must_use]
    pub fn start(&mut self, batch: &BatchId) -> bool {
        let plan = match &self.planning {
            Planning::There(plan) if plan.batch == *batch && self.out().is_none() => {
                Arc::clone(plan)
            }
            _ => return false,
        };
        self.planning = Planning::Starting(plan);
        true
    }

    /// What was answered to that, or why it could not be asked. Returns
    /// whether these runs are wanted: some that started and are not have to
    /// be stopped.
    #[must_use]
    pub fn started(&mut self, batch: &BatchId, result: Result<(), NotPlanned>) -> bool {
        let plan = match &self.planning {
            Planning::Starting(plan) if plan.batch == *batch => Arc::clone(plan),
            _ => return false,
        };
        self.planning = match result {
            Ok(()) => {
                self.batches.retain(|other| other.plan.turn != plan.turn);
                self.batches.push(Arc::new(Batch::of(plan)));
                Planning::No
            }
            // Something asks for a yes that did not when it was planned.
            // The plan still stands, and the person sees that too.
            Err(NotPlanned::Because(AgainErrorKind::NotAgreed { missing })) => {
                Planning::There(Arc::new(asking_for(&plan, missing)))
            }
            Err(why) => Planning::None(why),
        };
        true
    }

    fn named(&mut self, batch: &BatchId) -> Option<&mut Batch> {
        let found = self
            .batches
            .iter_mut()
            .find(|other| other.plan.batch == *batch)?;
        found.is_out().then(|| Arc::make_mut(found))
    }

    /// A run ended.
    pub fn came_in(&mut self, finished: &RunFinished) {
        let RunFinished { batch, run, .. } = finished;
        if let Some(batch) = self.named(batch) {
            let place = |run: &Run| (run.set, run.number);
            batch.runs.retain(|other| place(other) != place(run));
            let at = batch
                .runs
                .partition_point(|other| place(other) < place(run));
            batch.runs.insert(at, run.clone());
        }
    }

    /// The last run of a batch ended.
    pub fn finished(&mut self, finished: &RunsFinished) {
        if let Some(batch) = self.named(&finished.batch) {
            // There are none when the engine went down under them. What
            // came in before that is still so.
            if finished.runs.is_empty() {
                batch.stage = Stage::Lost;
                return;
            }
            batch.runs.clone_from(&finished.runs);
            batch.stage = Stage::Over(Arc::new(finished.clone()));
        }
    }

    /// The person stops the runs that are out. Returns which ones, when
    /// there are any that were not stopped yet.
    #[must_use]
    pub fn stop(&mut self) -> Option<BatchId> {
        let out = self
            .batches
            .iter_mut()
            .find(|batch| batch.stage == Stage::Out)?;
        Arc::make_mut(out).stage = Stage::Stopping;
        Some(out.plan.batch.clone())
    }

    /// The runs nobody listens to any more once this is gone, so that they
    /// can be stopped.
    #[must_use]
    pub fn left_out(&self) -> Option<BatchId> {
        let starting = match &self.planning {
            Planning::Starting(plan) => Some(plan),
            _ => None,
        };
        let plan = self.out().map(|batch| &batch.plan).or(starting)?;
        Some(plan.batch.clone())
    }

    /// The same for an actor that starts again: the runs report to the one
    /// before it. `lost` says why a plan that was asked for never came.
    #[must_use]
    pub fn without_answers(mut self, lost: &str) -> Self {
        if matches!(self.planning, Planning::Asked | Planning::Starting(_)) {
            self.planning = Planning::None(NotPlanned::Unheard(Arc::from(lost)));
        }
        for batch in self.batches.iter_mut().filter(|batch| batch.is_out()) {
            Arc::make_mut(batch).stage = Stage::Lost;
        }
        self
    }
}

/// The plan, asking for a yes to `missing` as well.
fn asking_for(plan: &RunPlan, missing: Vec<NeedsYes>) -> RunPlan {
    let mut plan = plan.clone();
    for reason in missing {
        if !plan.needs_yes.contains(&reason) {
            plan.needs_yes.push(reason);
        }
    }
    plan
}

/// Whether `plan` is for so many runs with these checks. A plan that was made
/// with others is not what the person asked for any more.
#[must_use]
pub fn fits(plan: &RunPlan, times: usize, expect: Option<&Expect>) -> bool {
    plan.times == times && plan.expect.as_ref() == expect
}

#[cfg(test)]
mod tests {
    use super::super::{RunSet, ToolsRun, TurnAsked};
    use super::*;
    use crate::providers::ProviderLocation;
    use std::path::PathBuf;

    fn a_plan(turn: &TurnId) -> RunPlan {
        RunPlan {
            batch: BatchId::new(),
            turn: turn.clone(),
            times: 3,
            at_once: 1,
            workspace: PathBuf::from("/work/shop"),
            copies: true,
            no_copy: None,
            tools: ToolsRun::NoSandbox,
            needs_yes: Vec::new(),
            expect: None,
            provider: "local".to_string(),
            model: "small".to_string(),
            location: ProviderLocation::ThisMachine,
            turn_asked: TurnAsked {
                provider: None,
                model: None,
                location: None,
            },
            live_tools: Vec::new(),
            left_out: Vec::new(),
            skills: Vec::new(),
            images: 0,
            not_on_record: Vec::new(),
            credential_replaced: false,
            priced: false,
            turn_cost_microusd: None,
            left_of_cap_microusd: None,
            folder: PathBuf::from("/data/again"),
            compared: None,
        }
    }

    /// One whose runs are out.
    fn with_runs_out(turn: &TurnId) -> (Followed, BatchId) {
        let mut followed = Followed::default();
        let nth = followed.plan().expect("nothing is out");
        let plan = a_plan(turn);
        let batch = plan.batch.clone();
        followed.planned(nth, Ok(plan));
        assert!(followed.start(&batch));
        assert!(followed.started(&batch, Ok(())));
        (followed, batch)
    }

    fn ended(batch: &BatchId, set: RunSet, number: usize, ending: RunEnding) -> RunFinished {
        let mut run = Run::new(number, ending);
        run.set = set;
        RunFinished {
            batch: batch.clone(),
            run,
        }
    }

    fn all_ended(batch: &BatchId, runs: Vec<Run>) -> RunsFinished {
        RunsFinished {
            batch: batch.clone(),
            runs,
            rate: None,
            rate_now: None,
            change: None,
            folder: PathBuf::from("/data/again"),
            removed: 0,
            removed_bytes: 0,
        }
    }

    fn places(runs: &[&Run]) -> Vec<(RunSet, usize)> {
        runs.iter().map(|run| (run.set, run.number)).collect()
    }

    #[test]
    fn one_batch_is_made_at_a_time() {
        let turn = TurnId::new();
        let (mut followed, batch) = with_runs_out(&turn);
        assert_eq!(followed.planning, Planning::No);
        assert_eq!(followed.plan(), None, "runs are out");
        assert_eq!(followed.left_out(), Some(batch.clone()));

        assert_eq!(followed.stop(), Some(batch.clone()));
        assert_eq!(followed.stop(), None, "they are stopped once");
        assert_eq!(followed.plan(), None, "they are still ending");
        let stopped = vec![Run::new(1, RunEnding::Stopped)];
        followed.finished(&all_ended(&batch, stopped));
        assert_eq!(followed.left_out(), None);
        let of_it = followed.of(&turn).expect("they were made");
        assert!(matches!(&of_it.stage, Stage::Over(over) if over.tally().stopped == 1));
        assert!(followed.plan().is_some());
    }

    #[test]
    fn an_answer_to_an_asking_that_was_given_up_changes_nothing() {
        let mut followed = Followed::default();
        let first = followed.plan().expect("nothing is out");
        followed.go_to_another();
        followed.planned(first, Ok(a_plan(&TurnId::new())));
        assert_eq!(followed.planning, Planning::No);

        let second = followed.plan().expect("nothing is out");
        followed.planned(first, Ok(a_plan(&TurnId::new())));
        assert_eq!(followed.planning, Planning::Asked);
        let why = NotPlanned::Because(AgainErrorKind::NoWorkspace);
        followed.planned(second, Err(why.clone()));
        assert_eq!(followed.planning, Planning::None(why));
    }

    #[test]
    fn runs_that_start_after_nobody_wants_them_are_to_be_stopped() {
        let mut followed = Followed::default();
        assert!(!followed.start(&BatchId::new()), "there is no plan");
        assert!(!followed.started(&BatchId::new(), Ok(())));
        assert_eq!(followed, Followed::default());
    }

    #[test]
    fn a_yes_that_is_missing_after_all_is_asked_for_with_the_same_plan() {
        let mut followed = Followed::default();
        let nth = followed.plan().expect("nothing is out");
        let mut plan = a_plan(&TurnId::new());
        plan.needs_yes = vec![NeedsYes::Cost];
        let batch = plan.batch.clone();
        followed.planned(nth, Ok(plan));
        assert!(followed.start(&batch));
        let missing = vec![NeedsYes::Cost, NeedsYes::GoesElsewhere];
        let refused = AgainErrorKind::NotAgreed { missing };
        assert!(followed.started(&batch, Err(refused.into())));
        let Planning::There(plan) = &followed.planning else {
            panic!("the plan still stands: {:?}", followed.planning);
        };
        assert_eq!(plan.batch, batch);
        assert_eq!(plan.needs_yes, [NeedsYes::Cost, NeedsYes::GoesElsewhere]);
    }

    /// The chat may be busy by the time the person says yes, and then the
    /// runs are never asked for.
    #[test]
    fn a_start_that_could_not_be_asked_for_leaves_its_reason() {
        let mut followed = Followed::default();
        let nth = followed.plan().expect("nothing is out");
        let plan = a_plan(&TurnId::new());
        let batch = plan.batch.clone();
        followed.planned(nth, Ok(plan));
        assert!(followed.start(&batch));
        assert!(followed.started(&batch, Err(NotSaid::Busy.into())));
        let busy = NotPlanned::NotSaid(NotSaid::Busy);
        assert_eq!(followed.planning, Planning::None(busy));
        assert!(followed.plan().is_some(), "it can be asked again");
    }

    #[test]
    fn runs_stay_in_their_place_until_the_last_has_ended() {
        let turn = TurnId::new();
        let (mut followed, batch) = with_runs_out(&turn);
        let failed = || RunEnding::Failed(Vec::new());
        // The runs of the two sets have the same numbers.
        followed.came_in(&ended(&batch, RunSet::Now, 1, RunEnding::Passed));
        followed.came_in(&ended(&batch, RunSet::Now, 2, failed()));
        followed.came_in(&ended(&batch, RunSet::Recorded, 2, failed()));
        followed.came_in(&ended(&batch, RunSet::Recorded, 1, RunEnding::Passed));
        followed.came_in(&ended(&BatchId::new(), RunSet::Now, 9, failed()));
        let in_place = [
            (RunSet::Recorded, 1),
            (RunSet::Recorded, 2),
            (RunSet::Now, 1),
            (RunSet::Now, 2),
        ];
        let of_it = followed.of(&turn).expect("they are out");
        assert_eq!(places(&of_it.in_order()), in_place);

        let runs = of_it.runs.clone();
        followed.finished(&all_ended(&batch, runs));
        let of_it = followed.of(&turn).expect("they were made");
        let wrong_first = [
            (RunSet::Recorded, 2),
            (RunSet::Recorded, 1),
            (RunSet::Now, 2),
            (RunSet::Now, 1),
        ];
        assert_eq!(places(&of_it.in_order()), wrong_first);
    }

    #[test]
    fn an_actor_that_starts_again_does_not_wait_for_what_it_cannot_hear() {
        let turn = TurnId::new();
        let (mut followed, batch) = with_runs_out(&turn);
        followed.came_in(&ended(&batch, RunSet::Recorded, 1, RunEnding::Answered));
        let followed = followed.without_answers("started again");
        let of_it = followed.of(&turn).expect("they were made");
        assert_eq!((of_it.stage.clone(), of_it.runs.len()), (Stage::Lost, 1));

        let mut asking = Followed::default();
        assert!(asking.plan().is_some());
        let asking = asking.without_answers("started again");
        let unheard = NotPlanned::Unheard("started again".into());
        assert_eq!(asking.planning, Planning::None(unheard));
    }
}
