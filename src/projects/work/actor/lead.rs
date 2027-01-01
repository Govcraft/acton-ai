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
use super::super::reports::{
    ReportedLimit, ReportedState, ReportsForTurn, ReportsFound, ReportsTold, TaskReport,
    TasksReported,
};
use super::super::steps::{coordinator, Coordinates};
use super::super::task::COORDINATOR;
use super::*;
use crate::session::chat::{TasksHaveNews, TasksStopped};
use crate::types::ConversationId;

/// How long the coordinator waits for more answers before it goes on, so
/// that those which come close together are one turn.
const GOES_ON_AFTER: Duration = Duration::from_secs(1);

/// The end of what the coordinator knows of a task that had used up its limit
/// then. Of the project, which has no number, it is all there is to know.
const USED_UP: &str = ":used up";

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
    /// to say of it. `knew` is what it heard last, and `is_used_up` whether
    /// nothing is left of what the task may use.
    fn news(&self, knew: Option<&String>, is_used_up: bool) -> Option<News> {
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
        let whole = match &check {
            Some(check) => serde_json::to_vec(&(&state, check)),
            None => serde_json::to_vec(&state),
        };
        let whole = whole.unwrap_or_default();
        let mut known_by = blake3::hash(&whole).to_hex()[..16].to_string();
        // What changed can be the limit alone.
        let knew_it_all = knew.and_then(|knew| knew.strip_suffix(USED_UP)) == Some(&known_by);
        let is_the_same = knew_it_all || knew == Some(&known_by);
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
                limit,
                check,
                state,
            },
            known_by,
            // A limit that the person changed goes with what they say next.
            wakes: is_over && !is_the_same && self.task.by == HandedOutBy::TheCoordinator,
        })
    }
}

impl ProjectWork {
    /// What the coordinator has not been told yet, by the tasks' numbers.
    fn news(&self) -> Vec<News> {
        let knows = &self.hears.knows;
        let news = self.tasks.values().filter_map(|entry| {
            let knew = knows.get(&entry.task.number);
            entry.news(knew, self.used_by(entry).is_used_up())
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
        let woke = |news: &News| self.hears.woke.get(&news.report.task) == Some(&news.known_by);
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
        let news = actor.model.news();
        let known_by = news
            .iter()
            .map(|news| (news.report.task, news.known_by.clone()));
        actor.model.hears.given = known_by.collect();
        let reports: Vec<_> = news.into_iter().map(|news| news.report).collect();
        let limit = actor.model.limit_is_raised();
        let is_news = limit || !reports.is_empty();
        let news = is_news.then(|| TasksReported::with_limit(reports, limit, holds));
        answer(actor, ctx.reply_envelope(), ReportsFound { news });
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
