//! Tasks that broke off when a program ended: which go on by themselves, and
//! one question about all the others.

use std::collections::BTreeSet;
use std::time::Instant;

use super::{About, Asking, Asks, Choice, Line, Screen, Tone};
use crate::approval::make_safe;
use crate::cli::chat_ui::project::ForProject;
use crate::cli::chat_ui::screen::{on_one_line, truncate, Block, Effect};
use crate::projects::work::{ProjectView, TaskNow, TaskStage, TaskView, WhyNot};

/// The most tasks that the question names one by one.
const NAMED: usize = 8;

/// What the person knows of these tasks, by their numbers.
#[derive(Debug, Default)]
pub(super) struct GoingOn {
    /// Those they were asked about. They are asked once while the chat is
    /// open.
    asked: BTreeSet<u32>,
    /// Those they heard of that go on by themselves.
    told: BTreeSet<u32>,
    /// Those they heard of that wait for a higher limit.
    used_up: BTreeSet<u32>,
}

/// Which tasks wait for the person's word now.
pub(super) fn waiting(view: &ProjectView) -> impl Iterator<Item = u32> + '_ {
    view.waiting_to_go_on().map(|(one, _)| one.task.number)
}

/// Why a task did not go on by itself, to the person.
fn reason(why: &WhyNot) -> String {
    match why {
        WhyNot::TheyLeft => "stopped when you left".to_string(),
        WhyNot::WentOnBefore => "went on by itself before, and the program ended again".to_string(),
        WhyNot::EachTime => "the program ended, and the project asks each time".to_string(),
        WhyNot::NoBudget => "the program ended, and the project has no limit".to_string(),
        WhyNot::UsedUp => "its limit is used up".to_string(),
        WhyNot::Trouble(why) => on_one_line(&make_safe(&why.to_string())),
    }
}

/// Numbers as in `Task 3` and `Tasks 1, 2 and 3`.
fn named(tasks: &[u32]) -> String {
    let all: Vec<_> = tasks.iter().map(ToString::to_string).collect();
    match all.split_last() {
        None => String::new(),
        Some((one, [])) => format!("Task {one}"),
        Some((last, first)) => format!("Tasks {} and {last}", first.join(", ")),
    }
}

/// What the question calls them.
pub(super) fn counted(tasks: usize) -> String {
    match tasks {
        1 => "1 task".to_string(),
        many => format!("{many} tasks"),
    }
}

impl Screen {
    /// Says which tasks go on by themselves and which can't, and gives those
    /// that the person is to be asked about now.
    pub(super) fn looks_at_what_broke_off(&mut self, view: &ProjectView) -> Vec<u32> {
        self.says_what_goes_on(view);
        self.says_what_waits_for_a_limit(view);
        let before = self.project.now.as_ref();
        let waited: BTreeSet<u32> = before.map_or_else(BTreeSet::new, |now| {
            let waiting = now.view.waiting_to_go_on();
            waiting.map(|(one, _)| one.task.number).collect()
        });
        let mut asks = Vec::new();
        for (one, why) in view.waiting_to_go_on() {
            let number = one.task.number;
            if *why == WhyNot::UsedUp {
                continue;
            }
            if self.project.going_on.asked.insert(number) {
                asks.push(number);
            } else if matches!(why, WhyNot::Trouble(_)) && !waited.contains(&number) {
                // They said that it goes on, and it could not.
                let line = Line::plain("  ").with(Tone::Bad, "✗").with(
                    Tone::Plain,
                    format!(
                        " Task {number} can't go on: {}. /task start {number} tries it again.",
                        reason(why)
                    ),
                );
                self.say(vec![line]);
            }
        }
        asks
    }

    /// One line for those that begin to go on together.
    fn says_what_goes_on(&mut self, view: &ProjectView) {
        let is_about_to =
            |one: &TaskView| one.now == TaskNow::Starting && one.task.stage == TaskStage::BrokenOff;
        if view.tasks.iter().any(is_about_to) {
            return;
        }
        let told = &mut self.project.going_on.told;
        let goes_on = view.went_on().map(|one| one.task.number);
        let new: Vec<u32> = goes_on.filter(|number| told.insert(*number)).collect();
        let (goes, was) = match new.len() {
            0 => return,
            1 => ("goes on where it was", "it"),
            _ => ("go on where they were", "them"),
        };
        self.say(vec![Line::dim(format!(
            "  {} {goes} when the program ended. /stop stops {was}.",
            named(&new)
        ))]);
    }

    /// Nobody can say yes to these before there is a higher limit. Then they
    /// go on, or are asked about.
    fn says_what_waits_for_a_limit(&mut self, view: &ProjectView) {
        let waiting = view.waiting_to_go_on();
        let used_up: Vec<&TaskView> = waiting
            .filter(|(_, why)| **why == WhyNot::UsedUp)
            .map(|(one, _)| one)
            .collect();
        let known = &mut self.project.going_on.used_up;
        known.retain(|number| used_up.iter().any(|one| one.task.number == *number));
        let new: Vec<u32> = used_up
            .iter()
            .map(|one| one.task.number)
            .filter(|number| known.insert(*number))
            .collect();
        if new.is_empty() {
            return;
        }
        let verb = if new.len() == 1 { "waits" } else { "wait" };
        let raises = if view.spending.is_used_up() {
            "for a higher limit of the project".to_string()
        } else {
            format!(
                "for a higher limit of its own. /task limit {} sets one",
                new[0]
            )
        };
        self.say(vec![Line::dim(format!(
            "  {} broke off and {verb} {raises}.",
            named(&new)
        ))]);
    }

    /// Asks about all of `tasks` together.
    pub(super) fn asked_to_go_on(
        &mut self,
        ticket: u64,
        tasks: &[u32],
        view: &ProjectView,
        at: Instant,
    ) {
        let what = counted(tasks.len());
        let head = Line::plain("  ")
            .with(Tone::Busy, "?")
            .with(Tone::Plain, " ")
            .with(Tone::Strong, format!("{what} broke off"))
            .with(Tone::Dim, "  Nothing is lost");
        let waiting = view.waiting_to_go_on();
        let waiting = waiting.filter(|(one, _)| tasks.contains(&one.task.number));
        let rows = waiting.take(NAMED).map(|(one, why)| {
            let title = on_one_line(&make_safe(&one.task.title));
            Line::plain("      ")
                .with(Tone::Accent, format!("Task {}", one.task.number))
                .with(Tone::Plain, format!("  {}", truncate(&title, 60)))
                .with(Tone::Dim, format!("  {}", reason(why)))
        });
        let mut rows: Vec<Line> = rows.collect();
        if let Some(more) = tasks.len().checked_sub(NAMED).filter(|more| *more > 0) {
            rows.push(Line::dim(format!(
                "      and {more} more. /task lists them"
            )));
        }
        let about = About::GoOn { tasks: tasks.len() };
        self.asks((ticket, what, about), head, rows, None, at);
    }

    /// Passes on what the person said about these tasks. What they leave for
    /// another time is asked when they come back.
    pub(in crate::cli::chat_ui::screen) fn answered_going_on(
        &mut self,
        asking: &Asking,
        choice: Choice,
        now: Instant,
    ) {
        let asks = self.project.asks.iter();
        let mut asks = asks.filter(|(ticket, _)| *ticket == asking.ticket);
        let tasks = match asks.next() {
            Some((_, Asks::GoOn(tasks))) => tasks.clone(),
            _ => Vec::new(),
        };
        // One may have begun meanwhile, as with /task start.
        let view = self.project.now.as_ref().map(|now| &now.view);
        let still = |number: &u32| view.is_some_and(|view| waiting(view).any(|one| one == *number));
        let tasks: Vec<u32> = tasks.into_iter().filter(still).collect();
        let is_one = asking.about == About::GoOn { tasks: 1 };
        let (mark, tone, said) = match (choice, is_one) {
            (Choice::Answer(super::Answer::No), true) => {
                ("✗", Tone::Bad, " left as it is. /task start has it go on")
            }
            (Choice::Answer(super::Answer::No), false) => (
                "✗",
                Tone::Bad,
                " left as they are. /task start has one go on",
            ),
            (Choice::Later, _) => ("·", Tone::Dim, " not now. You are asked again next time"),
            (_, true) => ("✓", Tone::Good, " it goes on"),
            (_, false) => ("✓", Tone::Good, " they go on"),
        };
        let line = Line::plain("      ").with(tone, mark).with(Tone::Dim, said);
        self.print(Block::Tool, line, 8);
        self.effects.push(Effect::Heard(asking.ticket));
        if !matches!(choice, Choice::Later) && !tasks.is_empty() {
            let go = !matches!(choice, Choice::Answer(super::Answer::No));
            let wanted = ForProject::GoOn { tasks, go };
            self.effects.push(Effect::Project(wanted));
        }
        self.next_question(now, false);
    }
}
