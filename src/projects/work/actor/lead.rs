//! The coordinator's own chat: how it opens, and what it hears of the tasks.
//!
//! What it knows of a task is kept by what the task was when it was told. A
//! task that is something else by now is news. The news goes with the
//! person's next message. An answer to something it handed out itself also
//! has it go on by itself, once for each.

use std::collections::BTreeMap;
use std::time::Duration;

use super::super::coordinator::{
    CloseCoordinator, CoordinatorClosed, CoordinatorOpened, CoordinatorView, OpenCoordinator,
};
use super::super::ready::{readiness, Readiness};
use super::super::reports::{
    ReportedLimit, ReportedState, ReportsForTurn, ReportsFound, ReportsTold, TaskReminder,
    TaskReport, TasksReported,
};
use super::super::runs::asks_for;
use super::super::steps::{coordinator, Coordinates};
use super::super::task::COORDINATOR;
use super::*;
use crate::session::chat::{TasksHaveNews, TasksStopped};
use crate::types::ConversationId;
use crate::worktrees::{Change, NotMerged};
use futures::future::join_all;

/// How long the coordinator waits for more answers before it goes on, so
/// that those which come close together are one turn.
const GOES_ON_AFTER: Duration = Duration::from_secs(1);

/// The end of what the coordinator knows of a task that had used up its limit
/// then. Of the project, which has no number, it is all there is to know.
const USED_UP: &str = ":used up";

/// What stands before the digest of why a change can't be merged, in what the
/// coordinator knows of its task.
const UNFIT: &str = ":can't merge ";

/// The same before why the person could not merge it when they tried.
const REFUSED: &str = ":refused ";

/// How long it takes at most to see which changes still fit, before the
/// coordinator is told of them. It is told without the rest.
const FITS_WITHIN: Duration = Duration::from_millis(1500);

/// The coordinator's chat, beside what it may start.
#[derive(Debug, Default)]
pub(super) struct Hears {
    /// The conversation that was told all this. Another one begins when
    /// somebody deleted the chat.
    told_in: Option<ConversationId>,
    /// What it was told last of each task. One that went to work since isn't
    /// here. Under the coordinator's own number is that the project had used
    /// up its limit.
    knows: BTreeMap<u32, String>,
    /// What its next turn was given of each task, until that is told.
    given: BTreeMap<u32, String>,
    /// Why the person can't merge the change of each task that was looked at
    /// last, or `None` when they can.
    unfit: BTreeMap<u32, Option<String>>,
    /// Whether each task is ready to be merged that waits for the person's
    /// decision, as far as anybody could tell last.
    ready: BTreeMap<u32, Readiness>,
    /// What had it go on by itself, or could have.
    woke: BTreeMap<u32, String>,
    /// It goes on in a moment, for this much news.
    goes_on: Option<(ScheduledSend, usize)>,
    /// Who waits for its chat to be closed.
    closing: Vec<OutboundEnvelope>,
    /// Who asked for its chat while that was being closed, and whether they
    /// agreed to where it goes.
    opens_again: Vec<(bool, OutboundEnvelope)>,
}

/// To itself: who the coordinator is, for who wants its chat open.
#[acton_message]
struct CoordinatorFound {
    result: Result<Coordinates, TaskError>,
    agreed: bool,
    asker: OutboundEnvelope,
}

/// To itself: this came of looking which changes can still be merged, for the
/// coordinator, whose chat holds so many bytes in a note.
#[acton_message]
struct FitsSeen {
    changes: BTreeMap<u32, Arc<Change>>,
    holds: usize,
    asker: OutboundEnvelope,
}

/// To itself: the coordinator may go on now.
#[acton_message]
struct GoesOn;

/// News of a task.
struct News {
    report: TaskReport,
    /// What the coordinator knows of the task once it is told.
    known_by: String,
    /// Whether it goes on for this by itself.
    wakes: bool,
}

impl Entry {
    /// What the coordinator hears of this task. `None` while there is nothing
    /// to say of it. `knew` is what it heard last, `is_used_up` whether nothing
    /// is left of what the task may use, and `unfit` why its change can't be
    /// merged, when somebody looked.
    fn news(
        &self,
        knew: Option<&String>,
        is_used_up: bool,
        unfit: Option<&Option<String>>,
    ) -> Option<News> {
        let own = |text: &String| text.clone();
        let state = match (&self.now, &self.task.stage) {
            (TaskNow::Asks(_), _) => ReportedState::WaitsForTheUser,
            (TaskNow::AtRest | TaskNow::Open, stage) => match stage {
                TaskStage::Waiting | TaskStage::Working => return None,
                TaskStage::Answered { said } => ReportedState::Answered { said: own(said) },
                TaskStage::Failed { why } => ReportedState::Failed { why: own(why) },
                TaskStage::Stopped => ReportedState::StoppedByTheUser,
                TaskStage::BrokenOff => ReportedState::BrokenOff,
                TaskStage::Merged {
                    branch,
                    commit: Some(_),
                } => ReportedState::MergedByTheUser {
                    branch: own(branch),
                },
                TaskStage::Merged { branch, .. } => ReportedState::TakenByTheUser {
                    branch: own(branch),
                },
                TaskStage::Kept { branch } => ReportedState::KeptByTheUser {
                    branch: own(branch),
                },
                TaskStage::ThrownAway => ReportedState::ThrownAwayByTheUser,
                TaskStage::Closed | TaskStage::WorktreeGone => ReportedState::ClosedByTheUser,
            },
            _ => return None,
        };
        let is_over = matches!(
            state,
            ReportedState::Answered { .. } | ReportedState::Failed { .. }
        );
        let check = self.task.check.as_ref().map(|check| check.outcome.clone());
        let check = check.filter(|_| matches!(state, ReportedState::Answered { .. }));
        let passed_by_agent = self.task.check.as_ref().filter(|_| check.is_some());
        let passed_by_agent = passed_by_agent.and_then(super::super::TaskCheck::passed_by_agent);
        let passed_by_agent = passed_by_agent.map(str::to_string);
        let waits_for = matches!(state, ReportedState::WaitsForTheUser);
        let waits_for = self.runs.as_ref().filter(|_| waits_for);
        let waits_for = waits_for.and_then(|runs| asks_for(&runs.session.view()));
        let whole = match (&check, &waits_for) {
            (Some(check), _) => serde_json::to_vec(&(&state, check)),
            (None, Some(asks)) => serde_json::to_vec(&(&state, asks)),
            (None, None) => serde_json::to_vec(&state),
        };
        let digest = |of: &[u8]| blake3::hash(of).to_hex()[..16].to_string();
        let mut known_by = digest(&whole.unwrap_or_default());
        // What changed can be the limit alone, or whether it can be merged.
        let knew_used_up = knew.is_some_and(|knew| knew.ends_with(USED_UP));
        let knew_it = knew.map(|knew| knew.strip_suffix(USED_UP).unwrap_or(knew));
        let knew_it = knew_it.map(|it| it.split_once(REFUSED).map_or(it, |(it, _)| it));
        let (knew_it, knew_unfit) = match knew_it.and_then(|it| it.split_once(UNFIT)) {
            Some((it, unfit)) => (Some(it), Some(unfit)),
            None => (knew_it, None),
        };
        let is_the_same = knew_it == Some(known_by.as_str());
        let knew_it_all = is_the_same && knew_used_up;
        let may_be_merged = self.task.is_unmerged() && state_is_an_answer(&state);
        let unfit = unfit.filter(|_| may_be_merged);
        let is_unfit = match unfit {
            Some(unfit) => unfit.as_ref().map(|why| digest(why.as_bytes())),
            // Nobody looked, so it is taken to be as it was.
            None => knew_unfit
                .filter(|_| may_be_merged && is_the_same)
                .map(str::to_string),
        };
        if let Some(is_unfit) = is_unfit {
            known_by.push_str(UNFIT);
            known_by.push_str(&is_unfit);
        }
        let merge_refused = self.task.merge_refused.clone();
        let merge_refused = merge_refused.filter(|_| may_be_merged);
        if let Some(why) = &merge_refused {
            known_by.push_str(REFUSED);
            known_by.push_str(&digest(why.as_bytes()));
        }
        let limit = if self.task.stage.is_over() {
            None
        } else if is_used_up {
            Some(ReportedLimit::UsedUp)
        } else {
            knew_it_all.then_some(ReportedLimit::Raised)
        };
        if limit == Some(ReportedLimit::UsedUp) {
            known_by.push_str(USED_UP);
        }
        Some(News {
            report: TaskReport {
                task: self.task.number,
                title: self.task.title.clone(),
                agent: self.task.agent.clone(),
                not_merged: self.task.is_unmerged(),
                ready_to_merge: None,
                can_not_merge: unfit.cloned().flatten(),
                fits_now: merge_refused.is_some() && unfit == Some(&None),
                merge_refused,
                waits_for,
                limit,
                check,
                passed_by_agent,
                state,
            },
            known_by,
            // A limit that the person changed goes with what they say next.
            wakes: is_over && !is_the_same && self.task.by == HandedOutBy::TheCoordinator,
        })
    }
}

const fn state_is_an_answer(state: &ReportedState) -> bool {
    matches!(state, ReportedState::Answered { .. })
}

impl ProjectWork {
    /// The tasks whose change the person could merge, as far as that is known
    /// without a look at it.
    fn may_be_merged(&self) -> Vec<(u32, ActorHandle, WorktreeId)> {
        let waits = self.tasks.values().filter(|entry| {
            let rests = matches!(entry.now, TaskNow::AtRest | TaskNow::Open);
            let has_answered = matches!(entry.task.stage, TaskStage::Answered { .. });
            rests && has_answered && entry.task.is_unmerged()
        });
        let waits = waits.filter_map(|entry| {
            let worktrees = self.worktrees.get(&entry.task.folder)?.clone();
            Some((entry.task.number, worktrees, entry.task.worktree.clone()?))
        });
        waits.collect()
    }

    /// What the coordinator's next turn has to hear, and that it was given.
    fn gives_news(&mut self, holds: usize) -> ReportsFound {
        let news = self.news();
        let known_by = news
            .iter()
            .map(|news| (news.report.task, news.known_by.clone()));
        self.hears.given = known_by.collect();
        let ready = &self.hears.ready;
        let reports = news.into_iter().map(|news| TaskReport {
            ready_to_merge: ready
                .get(&news.report.task)
                .map(|ready| ready.answer(news.report.task)),
            ..news.report
        });
        let reports: Vec<_> = reports.collect();
        let reminders = self.not_ready_still(&reports);
        let limit = self.limit_is_raised();
        let says_it = limit || !reports.is_empty() || !reminders.is_empty();
        let news = says_it
            .then(|| TasksReported::with_limit(reports, limit, holds).reminding(reminders, holds));
        let news = news.filter(|news| news.is_news() || !news.reminders.is_empty());
        ReportsFound { news }
    }

    /// The tasks that are not ready and of which there is no news in
    /// `reports`. The coordinator may have called one ready before, and goes
    /// by that when it is asked again.
    fn not_ready_still(&self, reports: &[TaskReport]) -> Vec<TaskReminder> {
        let is_told = |number: u32| reports.iter().any(|report| report.task == number);
        let waits = self.hears.ready.iter().filter_map(|(number, ready)| {
            let entry = self.tasks.get(number)?;
            let is_not = matches!(ready, Readiness::NotReady(_)) && !is_told(*number);
            is_not.then(|| TaskReminder {
                task: *number,
                title: entry.task.title.clone(),
                ready_to_merge: ready.answer(*number),
            })
        });
        waits.collect()
    }

    /// Takes what a look at the changes found.
    fn sees(&mut self, changes: &BTreeMap<u32, Arc<Change>>) {
        let unfit = changes.iter().map(|(number, change)| {
            let why = change.fits.as_ref().err();
            let why = why.filter(|why| !matches!(why, NotMerged::Nothing));
            (*number, why.map(ToString::to_string))
        });
        self.hears.unfit = unfit.collect();
        let waits = self.tasks.values().filter(|entry| {
            let rests = matches!(entry.now, TaskNow::AtRest | TaskNow::Open);
            rests && matches!(entry.task.stage, TaskStage::Answered { .. })
        });
        let ready = waits.filter_map(|entry| {
            let number = entry.task.number;
            let change = changes.get(&number).map(Arc::as_ref);
            Some((number, readiness(&entry.task, &entry.now, change)?))
        });
        self.hears.ready = ready.collect();
    }

    /// What the coordinator has not been told yet, by the tasks' numbers.
    fn news(&self) -> Vec<News> {
        let knows = &self.hears.knows;
        let news = self.tasks.values().filter_map(|entry| {
            let knew = knows.get(&entry.task.number);
            let unfit = self.hears.unfit.get(&entry.task.number);
            entry.news(knew, self.used_by(entry).is_used_up(), unfit)
        });
        news.filter(|news| knows.get(&news.report.task) != Some(&news.known_by))
            .collect()
    }

    /// Whether the person raised the project's limit since the coordinator
    /// last heard of that.
    fn limit_is_raised(&self) -> bool {
        self.hears.knows.contains_key(&COORDINATOR) && !self.is_used_up()
    }

    /// What the coordinator goes on for by itself and has not been told yet.
    /// None when it may not go on.
    fn answers_to_hear(&self) -> Vec<News> {
        let Some(own) = &self.tasks.coordinator else {
            return Vec::new();
        };
        // The person stopped its last answer.
        let is_quiet = own.task.stage == TaskStage::Stopped;
        let is_here = own.runs.is_some() && self.leaving.is_empty();
        // Where a request is refused anyway, or the person wants quiet, the
        // news waits for them.
        if !is_here || is_quiet || self.lead.is_stopped() || self.is_used_up() {
            return Vec::new();
        }
        let news = self.news().into_iter();
        news.filter(|news| news.wakes).collect()
    }

    /// How many answers wait for the coordinator to go on by itself. None
    /// while it answers.
    fn has_to_go_on(&self) -> usize {
        let own = self.tasks.coordinator.as_ref();
        if own.is_none_or(|own| own.now != TaskNow::Open) {
            return 0;
        }
        // Whether it can be merged is nothing to go on for.
        let of_work = |known_by: &str| {
            let cut = [UNFIT, REFUSED].iter().filter_map(|it| known_by.find(it));
            known_by[..cut.min().unwrap_or(known_by.len())].to_string()
        };
        let woke = |news: &News| {
            let woke = self.hears.woke.get(&news.report.task);
            woke.is_some_and(|woke| of_work(woke) == of_work(&news.known_by))
        };
        let waits = self.answers_to_hear().into_iter();
        waits.filter(|news| !woke(news)).count()
    }

    /// Has nothing that is news now make the coordinator go on by itself.
    fn lets_news_wait(&mut self) {
        let news = self.news().into_iter();
        let news = news.map(|news| (news.report.task, news.known_by));
        self.hears.woke.extend(news);
    }

    pub(super) fn coordinator_view(&self) -> Option<CoordinatorView> {
        let own = self.tasks.coordinator.as_ref()?;
        Some(CoordinatorView {
            now: own.now.clone(),
            runs: own.runs.clone(),
            agent: own.task.agent.clone(),
            provider: own.task.provider.clone(),
            spending: self.used_by(own),
            goes_on: !self.answers_to_hear().is_empty(),
        })
    }
}

pub(super) fn handlers(work: &mut ManagedActor<Idle, ProjectWork, Supervising>) {
    work.mutate_on_sync::<OpenCoordinator>(|actor, ctx| {
        opens(actor, ctx.message().agreed, ctx.reply_envelope());
    });
    work.mutate_on_sync::<CloseCoordinator>(|actor, ctx| {
        let asker = ctx.reply_envelope();
        let own = actor.model.tasks.coordinator.as_ref();
        let result = match own.filter(|own| own.child.is_some()) {
            None => Ok(()),
            Some(own) if own.now == TaskNow::Stopping => {
                return actor.model.hears.closing.push(asker);
            }
            Some(_) if actor.model.view().is_under_way() => Err(TaskError::AtWork),
            Some(_) => {
                actor.model.hears.closing.push(asker);
                // It only counts for one that is at work, and it isn't.
                stop(actor, COORDINATOR, TaskStage::BrokenOff);
                return actor.model.publish();
            }
        };
        answer(actor, asker, CoordinatorClosed { result });
    });
    work.mutate_on_sync::<CoordinatorFound>(|actor, ctx| {
        let CoordinatorFound {
            result,
            agreed,
            asker,
        } = ctx.message().clone();
        let is_leaving = !actor.model.leaving.is_empty();
        let found = result.and_then(|found| match is_leaving {
            true => Err(TaskError::Stopping),
            false => Ok(found),
        });
        let Coordinates { task, doer } = match found {
            Ok(found) => found,
            Err(why) => {
                let opened = CoordinatorOpened { result: Err(why) };
                return answer(actor, asker, opened);
            }
        };
        let model = &mut actor.model;
        if model
            .tasks
            .coordinator
            .as_ref()
            .is_none_or(|own| own.child.is_none())
        {
            model.hears.knows.clone_from(&task.knows);
            model.hears.told_in.clone_from(&task.conversation);
            // Nothing begins by itself because a program was started.
            model.lets_news_wait();
        }
        let own = model
            .tasks
            .coordinator
            .get_or_insert_with(|| Entry::new(task.clone()));
        own.opening.push(Asker::Coordinates(asker));
        if own.child.is_some() {
            return;
        }
        own.coordinates = Some(doer);
        own.agreed = agreed;
        own.task = task;
        begin(actor, COORDINATOR);
        actor.model.publish();
    });
    work.mutate_on_sync::<ReportsForTurn>(|actor, ctx| {
        let holds = ctx.message().holds;
        let asker = ctx.reply_envelope();
        let looks = actor.model.may_be_merged();
        if looks.is_empty() {
            actor.model.sees(&BTreeMap::new());
            let found = actor.model.gives_news(holds);
            return answer(actor, asker, found);
        }
        // What the person merged since, here or anywhere, can keep others from
        // being merged, and nobody else would tell the coordinator.
        let (numbers, me) = (actor.model.numbers(), actor.handle().clone());
        actor.handle().tracker().spawn(async move {
            let looks = looks.into_iter().map(|(number, worktrees, worktree)| {
                let numbers = &numbers;
                async move {
                    let look = LookAtChange { worktree };
                    let looked = worktrees.ask_with_timeout(look, FITS_WITHIN).await;
                    Some((number, numbers.in_change(looked.ok()?.result.ok()?)))
                }
            });
            let changes = join_all(looks).await.into_iter().flatten().collect();
            let seen = FitsSeen {
                changes,
                holds,
                asker,
            };
            tell::while_running(&me, seen).await;
        });
    });
    work.mutate_on_sync::<FitsSeen>(|actor, ctx| {
        let FitsSeen {
            changes,
            holds,
            asker,
        } = ctx.message().clone();
        actor.model.sees(&changes);
        let found = actor.model.gives_news(holds);
        answer(actor, asker, found);
    });
    work.mutate_on_sync::<ReportsTold>(|actor, ctx| {
        let told = &ctx.message().news;
        let hears = &mut actor.model.hears;
        if told.limit_raised {
            hears.knows.remove(&COORDINATOR);
        }
        for report in told.reports.iter() {
            // One that went on since is news again.
            if let Some(known_by) = hears.given.remove(&report.task) {
                hears.knows.insert(report.task, known_by);
            }
        }
        // There was no room for these. They have it go on once more.
        for task in std::mem::take(&mut hears.given).into_keys() {
            hears.woke.remove(&task);
        }
        keeps(actor);
    });
    work.mutate_on_sync::<GoesOn>(|actor, _| {
        actor.model.hears.goes_on = None;
        if actor.model.has_to_go_on() == 0 {
            return;
        }
        actor.model.lets_news_wait();
        let own = actor.model.tasks.coordinator.as_ref();
        let Some(runs) = own.and_then(|own| own.runs.clone()) else {
            return;
        };
        actor.handle().tracker().spawn(async move {
            if let Some(chat) = runs.session.running().await {
                chat.send(TasksHaveNews).await;
            }
        });
    });
}

/// Opens the coordinator's chat for `asker`.
fn opens(actor: &mut Work, agreed: bool, asker: OutboundEnvelope) {
    let opened = |result| CoordinatorOpened { result };
    let model = &mut actor.model;
    if !model.leaving.is_empty() {
        return answer(actor, asker, opened(Err(TaskError::Stopping)));
    }
    if let Some(own) = &mut model.tasks.coordinator {
        if own.child.is_some() && own.now == TaskNow::Stopping {
            return model.hears.opens_again.push((agreed, asker));
        }
        if let Some(runs) = own.runs.clone() {
            return answer(actor, asker, opened(Ok(runs)));
        }
        if own.child.is_some() {
            own.opening.push(Asker::Coordinates(asker));
            return;
        }
    }
    let (Some(how), Some(files), Some(project)) = (
        model.how.clone(),
        model.files.clone(),
        model.project.clone(),
    ) else {
        return;
    };
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let found = CoordinatorFound {
            result: coordinator(&how, &files, &project).await,
            agreed,
            asker,
        };
        tell::while_running(&me, found).await;
    });
}

/// The coordinator's chat is closed.
pub(super) fn is_closed(actor: &mut Work) {
    for asker in std::mem::take(&mut actor.model.hears.closing) {
        answer(actor, asker, CoordinatorClosed { result: Ok(()) });
    }
    for (agreed, asker) in std::mem::take(&mut actor.model.hears.opens_again) {
        opens(actor, agreed, asker);
    }
}

/// The coordinator's chat is open. A new one begins with what comes from now
/// on, and can look at the rest.
pub(super) fn is_open(actor: &mut Work) {
    let model = &mut actor.model;
    let own = model.tasks.coordinator.as_ref();
    let Some(now) = own.and_then(|own| own.task.conversation.clone()) else {
        return;
    };
    if model.hears.told_in.replace(now.clone()) == Some(now) {
        return;
    }
    model.hears.knows.clear();
    let news = model.news().into_iter();
    let knows = news.map(|news| (news.report.task, news.known_by));
    model.hears.knows = knows.collect();
    model.lets_news_wait();
    keeps(actor);
}

/// Sees to what the coordinator hears, after anything changed.
pub(super) fn hears(actor: &mut Work) {
    let model = &mut actor.model;
    if model.tasks.coordinator.is_none() {
        return;
    }
    // Whatever comes of these is news again, also where it reads the same.
    let at_work = model.tasks.values();
    let at_work = at_work.filter(|entry| matches!(entry.now, TaskNow::Starting | TaskNow::Working));
    let at_work: Vec<u32> = at_work.map(|entry| entry.task.number).collect();
    for number in at_work {
        model.hears.knows.remove(&number);
        model.hears.given.remove(&number);
        model.hears.woke.remove(&number);
        model.hears.unfit.remove(&number);
    }
    let is_news = model.is_used_up() && !model.hears.knows.contains_key(&COORDINATOR);
    if is_news {
        let used_up = (COORDINATOR, USED_UP.to_string());
        model.hears.knows.extend([used_up]);
    }
    let waits = model.has_to_go_on();
    let (before, waited) = match model.hears.goes_on.take() {
        Some((before, waited)) => (Some(before), waited),
        None => (None, 0),
    };
    let next = if waits > waited {
        // One more has answered, so the next may too.
        if let Some(before) = before {
            before.cancel();
        }
        Some(actor.handle().send_after(GoesOn, GOES_ON_AFTER))
    } else {
        before
    };
    actor.model.hears.goes_on = next.map(|next| (next, waits.max(waited)));
    if is_news {
        keeps(actor);
    }
}

/// Stops the coordinator's answer. Its chat stays open.
pub(super) fn stops_answering(actor: &Work) {
    let own = actor.model.tasks.coordinator.as_ref();
    let Some(runs) = own.and_then(|own| own.runs.clone()) else {
        return;
    };
    actor.handle().tracker().spawn(async move {
        if let Some(chat) = runs.session.running().await {
            chat.send(TasksStopped).await;
        }
    });
}

/// Writes down what the coordinator knows.
fn keeps(actor: &Work) {
    let Some(files) = actor.model.files.clone() else {
        return;
    };
    let knows = Changed::Knows(actor.model.hears.knows.clone());
    actor.handle().tracker().spawn(async move {
        if let Err(error) = change(&files, COORDINATOR, knows).await {
            tracing::warn!(%error, "what the coordinator was told is not kept");
        }
    });
}
