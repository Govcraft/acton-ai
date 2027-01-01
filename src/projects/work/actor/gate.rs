//! What the project's coordinator may start, and what the person is asked
//! about first.
//!
//! All of it is decided in the mailbox of the project's actor. Two starts of
//! one round are looked at one after the other, and none is on its way past
//! [`StopAll`].

use std::collections::HashSet;

use super::super::coordinator::{
    AllStopped, AnswerStart, AskedStart, PersonHeard, PersonWrote, StartAnswer, StartAnswered,
    StopAll, WhyAsked, Wish, Wished, MOST_STARTS,
};
use super::super::steps::{who_does, Doer};
use super::super::HandedOutBy;
use super::*;
use crate::types::{ChangeId, StartQuestionId};

/// What the coordinator did and what it waits for.
#[derive(Debug, Default)]
pub(super) struct Lead {
    /// What it started since the person last wrote to it.
    starts: usize,
    /// Whether everything was stopped since then.
    is_stopped: bool,
    /// The tasks that the person stopped since then.
    hands_off: HashSet<u32>,
    /// What the person said no to since then.
    noes: Vec<Named>,
    /// What waits for the person, oldest first.
    asks: Vec<OpenAsk>,
    /// Who waits until everything has stopped.
    stopping: Vec<OutboundEnvelope>,
}

#[derive(Debug)]
struct OpenAsk {
    asked: AskedStart,
    ready: Ready,
    asker: OutboundEnvelope,
    /// Closes when nobody waits for the answer any more.
    leash: watch::Receiver<()>,
    /// Waits until then.
    _watching: BackgroundTurn,
}

/// What a no is remembered by: the task or the folder, the words, and the
/// task that it would begin from.
type Named = (Option<u32>, Option<PathBuf>, String, Option<u32>);

/// Something that can start, but for the person's word.
#[derive(Clone, Debug)]
enum Ready {
    Start(Box<(HandOut, Doer)>),
    Tell {
        number: u32,
        words: String,
    },
    /// An agent is to fit this change, which clashes in these files.
    Fit {
        number: u32,
        change: ChangeId,
        clashes: Arc<[PathBuf]>,
    },
}

/// What the coordinator says to a task, once there is a place for it.
#[derive(Debug)]
pub(super) struct ToTell {
    words: String,
    /// Who hears what came of it, as long as that is known at once.
    asker: Option<OutboundEnvelope>,
}

/// To itself: it is known who would do a task.
#[acton_message]
struct DoerKnown {
    asked: HandOut,
    doer: Result<Doer, TaskError>,
    /// The provider that the person said yes to.
    agreed_on: Option<String>,
    /// How often everything had been stopped when it was looked for.
    stops: usize,
    asker: OutboundEnvelope,
    leash: watch::Receiver<()>,
}

/// To itself: nobody waits for the answer to this question any more.
#[acton_message]
struct AskLetGo {
    id: StartQuestionId,
}

/// To itself: a task whose chat is open didn't take what it was told.
#[acton_message]
struct NotTold {
    number: u32,
    why: TaskError,
}

impl Lead {
    pub(super) fn asked(&self) -> Arc<[AskedStart]> {
        self.asks.iter().map(|open| open.asked.clone()).collect()
    }

    pub(super) const fn is_stopped(&self) -> bool {
        self.is_stopped
    }

    /// The person stopped this one. The coordinator doesn't go on with it.
    pub(super) fn leaves_alone(&mut self, number: u32) {
        self.hands_off.insert(number);
    }
}

impl ProjectWork {
    /// Whether the model of a provider answers on this machine, where it
    /// costs nothing.
    pub(super) fn is_here(&self, provider: &str) -> bool {
        let info = self
            .how
            .as_ref()
            .and_then(|how| how.ai.provider_info(provider));
        info.is_some_and(|info| info.location == ProviderLocation::ThisMachine)
    }

    fn budget(&self) -> Allowance {
        let project = self.project.as_ref();
        project.map_or_else(Allowance::default, |project| project.project.budget)
    }

    /// Whether what the project may use is used up.
    pub(super) fn is_used_up(&self) -> bool {
        Spending::new(&self.all_used(), self.budget()).is_used_up()
    }

    /// What nobody can say yes to.
    fn refuses(&self, ready: Option<&Ready>) -> Option<TaskError> {
        if !self.leaving.is_empty() {
            return Some(TaskError::Stopping);
        }
        if self.lead.is_stopped {
            return Some(TaskError::AllStopped);
        }
        if self.is_used_up() {
            return Some(TaskError::UsedUp);
        }
        let number = match ready {
            Some(Ready::Tell { number, .. } | Ready::Fit { number, .. }) => number,
            Some(Ready::Start(start)) => return self.source(start.0.from_task).err(),
            None => return None,
        };
        let Some(entry) = self.tasks.get(number) else {
            return Some(TaskError::NoSuchTask);
        };
        if let Some(why) = why_not(entry) {
            return Some(why);
        }
        if entry.now == TaskNow::Elsewhere {
            return Some(TaskError::OpenElsewhere);
        }
        if entry.chat_is_gone {
            return Some(TaskError::ChatGone);
        }
        if self.lead.hands_off.contains(number) {
            return Some(TaskError::PersonStoppedIt);
        }
        if entry.now != TaskNow::AtRest && entry.now != TaskNow::Open || entry.to_tell.is_some() {
            return Some(TaskError::AtWork);
        }
        if entry.task.conversation.is_none() {
            let why = "the task has not begun".to_string();
            return Some(TaskError::NotSaid { why });
        }
        let used = self.used_by(entry);
        used.is_used_up().then_some(TaskError::UsedUp)
    }

    /// Why the person is asked first. `None` when they needn't be.
    fn asks_because(&self, ready: &Ready) -> Option<WhyAsked> {
        let project = &self.project.as_ref()?.project;
        if let Ready::Fit { .. } = ready {
            return Some(WhyAsked::ChangesWhatIsThere);
        }
        if project.coordinator_asks {
            return Some(WhyAsked::EachTime);
        }
        if self.lead.starts >= MOST_STARTS {
            return Some(WhyAsked::ManyStarts);
        }
        let is_free = match ready {
            Ready::Start(start) => self.is_here(&start.1.provider),
            Ready::Tell { number, .. } => {
                let entry = self.tasks.get(number)?;
                if entry.task.by == HandedOutBy::ThePerson {
                    return Some(WhyAsked::PersonsTask);
                }
                self.answers_here(entry)
            }
            Ready::Fit { .. } => false,
        };
        (project.budget.is_unlimited() && !is_free).then_some(WhyAsked::NoBudget)
    }

    /// Whether what a task is told next is answered on this machine. The
    /// person can have chosen another model for it.
    pub(super) fn answers_here(&self, entry: &Entry) -> bool {
        let used = entry.uses.as_ref().map(|uses| &uses.used.here);
        let used = used.into_iter().chain([&entry.task.spent]);
        let mut names = used.flat_map(|spent| spent.providers.keys());
        let is_on = |runs: &TaskRuns| match &runs.session.view().settings.provider {
            OpensOn::Default => true,
            OpensOn::Chosen(name) => self.is_here(name),
            _ => false,
        };
        self.is_here(&entry.task.provider)
            && names.all(|name| self.is_here(name))
            && entry.runs.as_ref().is_none_or(is_on)
    }

    fn asked(&self, ready: &Ready, why: WhyAsked) -> Option<AskedStart> {
        let id = StartQuestionId::new();
        Some(match ready {
            Ready::Start(start) => {
                let (asked, doer) = start.as_ref();
                AskedStart {
                    id,
                    task: None,
                    folder: asked.folder.clone()?,
                    from_task: asked.from_task,
                    agent: asked.agent.clone(),
                    provider: doer.provider.clone(),
                    words: asked.words.clone(),
                    writes: asked.writes,
                    clashes: None,
                    why,
                }
            }
            Ready::Tell { number, .. } | Ready::Fit { number, .. } => {
                let (words, clashes) = match ready {
                    Ready::Tell { words, .. } => (words.clone(), None),
                    Ready::Fit { clashes, .. } => (String::new(), Some(Arc::clone(clashes))),
                    Ready::Start(_) => return None,
                };
                let task = &self.tasks.get(number)?.task;
                AskedStart {
                    id,
                    task: Some(*number),
                    folder: task.folder.clone(),
                    from_task: None,
                    agent: task.agent.clone(),
                    provider: task.provider.clone(),
                    words,
                    writes: task.writes,
                    clashes,
                    why,
                }
            }
        })
    }
}

impl Ready {
    fn named(&self) -> Named {
        match self {
            Self::Start(start) => {
                let asked = &start.0;
                let (folder, words) = (asked.folder.clone(), asked.words.clone());
                (None, folder, words, asked.from_task)
            }
            Self::Tell { number, words } => (Some(*number), None, words.clone(), None),
            // Nobody tells a task nothing, so this is no order of theirs.
            Self::Fit { number, .. } => (Some(*number), None, String::new(), None),
        }
    }
}

pub(super) fn handlers(work: &mut ManagedActor<Idle, ProjectWork, Supervising>) {
    work.mutate_on_sync::<Wish>(|actor, ctx| {
        let Wish { what, leash } = ctx.message().clone();
        let asker = ctx.reply_envelope();
        if let Some(why) = actor.model.refuses(None) {
            return handed(actor, asker, Err(why));
        }
        match what {
            Wished::Start(asked) => finds_who(actor, *asked, None, asker, leash),
            Wished::Tell { number, words } => {
                looks_at(actor, Ready::Tell { number, words }, asker, leash);
            }
            Wished::Fit {
                number,
                change,
                clashes,
            } => {
                let ready = Ready::Fit {
                    number,
                    change,
                    clashes,
                };
                looks_at(actor, ready, asker, leash);
            }
        }
    });
    work.mutate_on_sync::<DoerKnown>(|actor, ctx| {
        let DoerKnown {
            asked,
            doer,
            agreed_on,
            stops,
            asker,
            leash,
        } = ctx.message().clone();
        // The turn that wanted it was cancelled.
        if leash.has_changed().is_err() {
            return;
        }
        // The person may have written since, which opens the gate again, but
        // not for what was on its way when they stopped everything.
        if stops != actor.model.stops {
            return handed(actor, asker, Err(TaskError::AllStopped));
        }
        let doer = match doer {
            Ok(doer) => doer,
            Err(why) => return handed(actor, asker, Err(why)),
        };
        let is_agreed = agreed_on.as_ref() == Some(&doer.provider);
        let ready = Ready::Start(Box::new((asked, doer)));
        if !is_agreed {
            return looks_at(actor, ready, asker, leash);
        }
        match actor.model.refuses(Some(&ready)) {
            Some(why) => handed(actor, asker, Err(why)),
            None => starts(actor, ready, asker),
        }
    });
    work.mutate_on_sync::<AskLetGo>(|actor, ctx| {
        let id = &ctx.message().id;
        actor.model.lead.asks.retain(|open| open.asked.id != *id);
        actor.model.publish();
    });
    work.mutate_on_sync::<NotTold>(|actor, ctx| {
        let NotTold { number, why } = ctx.message().clone();
        tracing::warn!(%why, number, "a task did not hear what the coordinator said");
        if let Some(entry) = actor.model.tasks.get_mut(&number) {
            if entry.runs.is_some() && entry.now == TaskNow::Working {
                entry.now = TaskNow::Open;
            }
        }
        go_on(actor);
    });
    work.mutate_on_sync::<AnswerStart>(|actor, ctx| {
        let AnswerStart { id, answer: said } = ctx.message().clone();
        let asks = &mut actor.model.lead.asks;
        let open = asks.iter().position(|open| open.asked.id == id);
        let open = open.map(|at| asks.remove(at));
        let taken = open.is_some();
        answer(actor, ctx.reply_envelope(), StartAnswered { taken });
        if let Some(open) = open {
            let OpenAsk { ready, asker, .. } = &open;
            let asker = asker.clone();
            match said {
                // Something else may have changed while they thought.
                StartAnswer::Yes => match actor.model.refuses(Some(ready)) {
                    Some(why) => handed(actor, asker, Err(why)),
                    None => is_let(actor, open, true),
                },
                StartAnswer::No(words) => {
                    actor.model.lead.noes.push(ready.named());
                    handed(actor, asker, Err(TaskError::SaidNo { words }));
                }
            }
        }
        actor.model.publish();
    });
    work.mutate_on_sync::<PersonWrote>(|actor, ctx| {
        let lead = &mut actor.model.lead;
        lead.starts = 0;
        lead.is_stopped = false;
        lead.hands_off.clear();
        lead.noes.clear();
        answer(actor, ctx.reply_envelope(), PersonHeard);
        actor.model.publish();
    });
    work.mutate_on_sync::<StopAll>(|actor, ctx| {
        // First of all, so that nothing starts behind it.
        actor.model.lead.is_stopped = true;
        actor.model.stops += 1;
        actor.model.lead.stopping.push(ctx.reply_envelope());
        nobody_answers(actor, &TaskError::AllStopped);
        let (mut at_work, mut askers) = (Vec::new(), Vec::new());
        for entry in actor.model.tasks.values_mut() {
            if entry.child.is_some() && entry.now.is_at_work() {
                at_work.push(entry.task.number);
            } else if entry.is_queued {
                askers.append(&mut entry.leaves_queue());
            }
        }
        hear(actor, askers, &Err(TaskError::Stopping));
        for number in at_work {
            stop(actor, number, TaskStage::Stopped);
        }
        super::lead::stops_answering(actor);
        go_on(actor);
        have_stopped(actor);
    });
}

/// Refuses everything that waits for the person or for a place on the
/// coordinator's word.
pub(super) fn nobody_answers(actor: &mut Work, why: &TaskError) {
    for open in std::mem::take(&mut actor.model.lead.asks) {
        handed(actor, open.asker, Err(why.clone()));
    }
    for entry in actor.model.tasks.values_mut() {
        if entry.to_tell.take().is_some() && matches!(entry.now, TaskNow::Queued(_)) {
            entry.now = TaskNow::AtRest;
        }
    }
}

/// Answers who stopped everything, once nothing is at work.
pub(super) fn have_stopped(actor: &mut Work) {
    let is_busy = |entry: &Entry| entry.now.is_at_work() || entry.now == TaskNow::Stopping;
    if actor.model.adding > 0 || actor.model.tasks.all().any(is_busy) {
        return;
    }
    for asker in std::mem::take(&mut actor.model.lead.stopping) {
        answer(actor, asker, AllStopped);
    }
}

/// Starts what waited for nothing but a budget, now that the project has
/// one.
pub(super) fn has_a_budget(actor: &mut Work) {
    let asks = std::mem::take(&mut actor.model.lead.asks);
    for open in asks {
        let is_free = open.asked.why == WhyAsked::NoBudget
            && actor.model.asks_because(&open.ready).is_none()
            && actor.model.refuses(Some(&open.ready)).is_none();
        match is_free {
            true => is_let(actor, open, false),
            false => actor.model.lead.asks.push(open),
        }
    }
}

fn handed(actor: &Work, asker: OutboundEnvelope, result: Result<Task, TaskError>) {
    answer(actor, asker, HandedOut { result });
}

/// Finds who would do a task and where, beside the mailbox.
fn finds_who(
    actor: &Work,
    mut asked: HandOut,
    agreed_on: Option<String>,
    asker: OutboundEnvelope,
    leash: watch::Receiver<()>,
) {
    let (Some(how), Some(project)) = (actor.model.how.clone(), actor.model.project.clone()) else {
        return;
    };
    let from = match actor.model.source(asked.from_task) {
        Ok(from) => from,
        Err(why) => return handed(actor, asker, Err(why)),
    };
    let stops = actor.model.stops;
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let project = &project.project;
        let folder = how.folder_from(project, asked.folder.take(), from.as_ref());
        let doer = match folder.await {
            Ok(folder) => {
                asked.folder = Some(folder);
                who_does(&how, project, &asked).await
            }
            Err(why) => Err(why),
        };
        let known = DoerKnown {
            asked,
            doer,
            agreed_on,
            stops,
            asker,
            leash,
        };
        tell::while_running(&me, known).await;
    });
}

/// Goes on with what waited for the person. While it did, they can have
/// changed the team, the providers or the budget, so who does a new task is
/// looked up again. With their yes it starts, unless it would go to another
/// provider than they were told.
fn is_let(actor: &mut Work, open: OpenAsk, said_yes: bool) {
    let OpenAsk {
        ready,
        asker,
        leash,
        ..
    } = open;
    match ready {
        Ready::Start(start) => {
            let (asked, doer) = *start;
            let agreed_on = said_yes.then_some(doer.provider);
            finds_who(actor, asked, agreed_on, asker, leash);
        }
        Ready::Tell { .. } | Ready::Fit { .. } => starts(actor, ready, asker),
    }
}

/// Starts it, asks the person, or refuses it.
fn looks_at(
    actor: &mut Work,
    ready: Ready,
    asker: OutboundEnvelope,
    mut leash: watch::Receiver<()>,
) {
    if let Some(why) = actor.model.refuses(Some(&ready)) {
        return handed(actor, asker, Err(why));
    }
    let Some(why) = actor.model.asks_because(&ready) else {
        return starts(actor, ready, asker);
    };
    if actor.model.lead.noes.contains(&ready.named()) {
        return handed(actor, asker, Err(TaskError::SaidNo { words: None }));
    }
    let is_attended = actor
        .model
        .how
        .as_ref()
        .is_some_and(|how| how.is_attended());
    let Some(asked) = actor.model.asked(&ready, why).filter(|_| is_attended) else {
        return handed(actor, asker, Err(TaskError::NobodyToAsk { why }));
    };
    let id = asked.id.clone();
    let held = leash.clone();
    let gone = async move {
        // It says nothing by its value, only by closing.
        while leash.changed().await.is_ok() {}
        AskLetGo { id }
    };
    let open = OpenAsk {
        asked,
        ready,
        asker,
        leash: held,
        _watching: BackgroundTurn::start(actor.handle(), gone),
    };
    actor.model.lead.asks.push(open);
    actor.model.publish();
}

fn starts(actor: &mut Work, ready: Ready, asker: OutboundEnvelope) {
    actor.model.lead.starts += 1;
    match ready {
        Ready::Start(start) => {
            let (asked, doer) = *start;
            keep(
                actor,
                (asked, HandedOutBy::TheCoordinator),
                Some(doer),
                asker,
            );
        }
        Ready::Fit { number, change, .. } => {
            fits::for_the_coordinator(actor, number, change, asker)
        }
        Ready::Tell { number, words } => {
            let Some(entry) = actor.model.tasks.get_mut(&number) else {
                return handed(actor, asker, Err(TaskError::NoSuchTask));
            };
            let task = entry.task.clone();
            entry.to_tell = Some(ToTell {
                words,
                asker: Some(asker),
            });
            go_on(actor);
            // It waits for a place. What comes of it then is no answer to
            // this any more.
            let entry = actor.model.tasks.get_mut(&number);
            let waits = entry.and_then(|entry| entry.to_tell.as_mut()?.asker.take());
            if let Some(asker) = waits {
                handed(actor, asker, Ok(task));
            }
        }
    }
}

/// Goes on with a task whose place has come.
pub(super) fn tells(actor: &mut Work, number: u32) {
    let Some(entry) = actor.model.tasks.get_mut(&number) else {
        return;
    };
    let Some(ToTell { words, asker }) = entry.to_tell.take() else {
        return;
    };
    let task = entry.task.clone();
    let Some(child) = &entry.child else {
        entry.words = Some(words);
        entry.agreed = false;
        entry
            .opening
            .extend(asker.map(|asker| Asker::Told(asker, Box::new(task))));
        return begin(actor, number);
    };
    // Its chat is open. It has the place from now on.
    let child = child.1.current();
    entry.now = TaskNow::Working;
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let told = match child {
            None => Err(TaskError::Stopping),
            Some(child) => match child.ask(Say { words }).await {
                Ok(SaidToTask { result }) => result,
                Err(error) => Err(TaskError::NotSaid {
                    why: error.to_string(),
                }),
            },
        };
        if let Err(why) = told.clone() {
            tell::while_running(&me, NotTold { number, why }).await;
        }
        if let Some(asker) = asker {
            let result = told.map(|()| task);
            tell::the_asker(&asker, HandedOut { result }).await;
        }
    });
}
