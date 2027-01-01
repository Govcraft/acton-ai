//! The project beside its coordinator's chat: how its tasks stand, and the
//! questions about them.

mod going_on;

use std::path::PathBuf;
use std::time::Instant;

use going_on::GoingOn;

use super::{
    push_say_why, saying_row, truncate, About, Answer, Asking, Block, Choice, Composer, Effect,
    Line, Screen, Tone, NOTICE, TYPING,
};
use crate::accounting::Allowance;
use crate::approval::make_safe;
use crate::cli::chat_ui::project::{safety, CallOfTask, ForProject, ProjectNow};
use crate::cli::chat_ui::slash::{self, Place, SlashAction};
use crate::cli::chat_ui::{grouped, question, usd};
use crate::cli::projects::{folder_in, parse_limit, used_up_in_the_chat};
use crate::projects::work::coordinator::{AskedStart, StartAnswer, WhyAsked};
use crate::projects::work::{ProjectView, TaskNow, TaskStage, TaskView};
use crate::types::StartQuestionId;

/// The most lines of what an agent would be told that its question shows, and
/// the most characters.
const SHOWN_LINES: usize = 12;
const SHOWN_CHARS: usize = 1_200;

/// What Ctrl+O opens at a question that is shortened.
const ALL_IT_IS_TOLD: &str = "all that it would be told";

/// The project, as the screen knows it.
#[derive(Debug, Default)]
pub(super) struct Project {
    now: Option<ProjectNow>,
    /// The questions there are, answered ones too until the project has heard
    /// of that.
    asks: Vec<(u64, Asks)>,
    /// How many there have been.
    asked: u64,
    /// The limit that the person heard is used up.
    used_up: Option<Allowance>,
    /// When the person was told that agents stop when they leave.
    warned: Option<Instant>,
    going_on: GoingOn,
}

/// What a question is, for those who wait for its answer.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Asks {
    Start(StartQuestionId),
    Call {
        task: u32,
        ticket: u64,
    },
    /// Whether these go on, which broke off.
    GoOn(Vec<u32>),
}

impl Asks {
    fn is_open_in(&self, now: &ProjectNow) -> bool {
        match self {
            Self::Start(id) => now.view.asks.iter().any(|open| open.id == *id),
            Self::Call { task, ticket } => {
                let mut calls = now.calls.iter();
                calls.any(|open| open.task == *task && open.call.ticket == *ticket)
            }
            Self::GoOn(tasks) => going_on::waiting(&now.view).any(|one| tasks.contains(&one)),
        }
    }
}

impl Project {
    /// How many agents work, and would stop if the person left.
    fn at_work(&self) -> usize {
        let tasks = self.now.iter().flat_map(|now| now.view.tasks.iter());
        tasks.filter(|one| one.now.is_at_work()).count()
    }

    /// How the tasks stand and what they used, in one row. `None` before
    /// there is anything to say.
    pub(super) fn row(&self, room: usize) -> Option<Line> {
        let view = &self.now.as_ref()?.view;
        let used = spent(view);
        let mut row = Line::plain("  ");
        for (at, (tone, part)) in standing(view).into_iter().enumerate() {
            row.push(Tone::Dim, if at == 0 { "tasks  " } else { " · " });
            row.push(tone, part);
        }
        let Some(used) = used else {
            return (row.width() > 2).then(|| row.fit(room));
        };
        let used = Line::dim(used);
        Some(if row.width() + 2 + used.width() <= room {
            super::spread(row, used, room)
        } else {
            row.fit(room)
        })
    }
}

/// How many tasks stand how, those first that need the person.
fn standing(view: &ProjectView) -> Vec<(Tone, String)> {
    let open = || view.tasks.iter().filter(|one| !one.task.stage.is_over());
    let count = |is: &dyn Fn(&TaskView) -> bool| open().filter(|one| is(one)).count();
    let rests = |one: &TaskView| matches!(one.now, TaskNow::AtRest | TaskNow::Open);
    let parts = [
        (
            Tone::Busy,
            count(&|one| matches!(one.now, TaskNow::Asks(_))),
            "asks you",
            "ask you",
        ),
        (
            Tone::Plain,
            count(&|one| {
                matches!(
                    one.now,
                    TaskNow::Working | TaskNow::Starting | TaskNow::Checking(_)
                )
            }),
            "at work",
            "at work",
        ),
        (
            Tone::Dim,
            count(&|one| matches!(one.now, TaskNow::Queued(_))),
            "waiting",
            "waiting",
        ),
        (
            Tone::Good,
            count(&|one| rests(one) && matches!(one.task.stage, TaskStage::Answered { .. })),
            "answered",
            "answered",
        ),
        (
            Tone::Bad,
            count(&|one| rests(one) && matches!(one.task.stage, TaskStage::Failed { .. })),
            "failed",
            "failed",
        ),
        (
            Tone::Dim,
            count(&|one| rests(one) && one.task.stage == TaskStage::Stopped),
            "stopped",
            "stopped",
        ),
        (
            Tone::Dim,
            count(&|one| rests(one) && one.task.stage == TaskStage::BrokenOff),
            "broken off",
            "broken off",
        ),
    ];
    let parts = parts.into_iter().filter(|(_, count, ..)| *count > 0);
    parts
        .map(|(tone, count, one, many)| {
            let word = if count == 1 { one } else { many };
            (tone, format!("{count} {word}"))
        })
        .collect()
}

/// What the project used, and may use.
fn spent(view: &ProjectView) -> Option<String> {
    let spending = &view.spending;
    if let Some(most) = spending.budget.microusd {
        return Some(format!("{} of {}", usd(spending.microusd), usd(most)));
    }
    if let Some(most) = spending.budget.tokens {
        let (used, most) = (super::count(spending.tokens), super::count(most));
        return Some(format!("{used} of {most} tokens"));
    }
    (spending.microusd > 0).then(|| format!("{}, no limit", usd(spending.microusd)))
}

/// The names of a few of `files`, and how many more there are.
fn some_of(files: &[PathBuf]) -> String {
    const NAMED: usize = 3;
    let named = files.iter().take(NAMED);
    let named = named.map(|file| make_safe(&file.to_string_lossy()).replace('\n', " "));
    let named = named.collect::<Vec<_>>().join(", ");
    match files.len().saturating_sub(NAMED) {
        0 => named,
        more => format!("{named} and {more} more"),
    }
}

/// Why the person is asked, to them.
const fn why(why: &WhyAsked) -> &'static str {
    match why {
        WhyAsked::NoBudget => "asks, because the project has no limit",
        WhyAsked::ManyStarts => "asks, after many tasks since you last wrote",
        WhyAsked::EachTime => "asks each time, as the project says",
        WhyAsked::PersonsTask => "asks, because you handed it out yourself",
        WhyAsked::ChangesWhatIsThere => "asks, because you may have read the change",
    }
}

impl Screen {
    /// The project changed, or somebody asks something in it. Gives the
    /// questions that were not there before.
    pub(crate) fn project_is(&mut self, now: ProjectNow, at: Instant) -> Vec<u64> {
        let asks = std::mem::take(&mut self.project.asks).into_iter();
        let (open, gone): (Vec<_>, Vec<_>) = asks.partition(|(_, asks)| asks.is_open_in(&now));
        self.project.asks = open;
        for (ticket, _) in gone {
            self.withdrawn(ticket, at);
        }
        let mut new = Vec::new();
        for start in now.view.asks.iter() {
            let asks = Asks::Start(start.id.clone());
            if let Some(ticket) = self.is_new(asks) {
                self.asked_start(ticket, start, &now.view, at);
                new.push(ticket);
            }
        }
        for of in &now.calls {
            let asks = Asks::Call {
                task: of.task,
                ticket: of.call.ticket,
            };
            if let Some(ticket) = self.is_new(asks) {
                self.asked_by_a_task(ticket, of, at);
                new.push(ticket);
            }
        }
        let broke_off = self.looks_at_what_broke_off(&now.view);
        if !broke_off.is_empty() {
            if let Some(ticket) = self.is_new(Asks::GoOn(broke_off.clone())) {
                self.asked_to_go_on(ticket, &broke_off, &now.view, at);
                new.push(ticket);
            }
        }
        if let Some(found) = &now.view.project {
            let (safety, short) = safety(&found.project);
            self.facts.safety = safety.to_string();
            self.facts.safety_short = short.to_string();
        }
        self.says_what_is_used_up(&now.view);
        self.project.now = Some(now);
        new
    }

    /// Says it in the chat when nothing is left of the project's limit. What
    /// stops for that says nothing by itself.
    fn says_what_is_used_up(&mut self, view: &ProjectView) {
        let Some(said) = used_up_in_the_chat(&view.spending) else {
            self.project.used_up = None;
            return;
        };
        if self.project.used_up.replace(view.spending.budget) != Some(view.spending.budget) {
            self.say(vec![Line::plain("  ").with(Tone::Busy, said)]);
        }
    }

    /// What a question is called here that was not asked before.
    fn is_new(&mut self, asks: Asks) -> Option<u64> {
        if self.project.asks.iter().any(|(_, known)| *known == asks) {
            return None;
        }
        self.project.asked += 1;
        // Clear of the tickets of the chat's own questions, which count up
        // from the bottom, from the middle and down from the top.
        let ticket = u64::MAX / 4 + self.project.asked;
        self.project.asks.push((ticket, asks));
        Some(ticket)
    }

    /// Whether this question is one of the project's.
    pub(super) fn is_of_the_project(&self, ticket: u64) -> bool {
        (u64::MAX / 4..u64::MAX / 2).contains(&ticket)
    }

    fn asked_start(&mut self, ticket: u64, start: &AskedStart, view: &ProjectView, at: Instant) {
        let what = match (start.task, &start.clashes) {
            (Some(task), Some(_)) => {
                format!("The coordinator wants task {task} fitted to your branch")
            }
            (Some(task), None) => format!("The coordinator wants to tell task {task} more"),
            (None, _) => "The coordinator wants to start a task".to_string(),
        };
        let head = Line::plain("  ")
            .with(Tone::Busy, "?")
            .with(Tone::Plain, " ")
            .with(Tone::Strong, what)
            .with(Tone::Dim, format!("  {}", why(&start.why)));
        let agent = start.agent.as_deref();
        let agent = agent.map_or_else(|| "an agent without a role".to_string(), make_safe);
        let provider = make_safe(&start.provider);
        let has_worktrees = view.project.as_ref().is_some_and(|it| it.project.worktrees)
            && view
                .folder(Some(&start.folder))
                .is_none_or(|folder| folder.no_worktrees.is_none());
        let does = match (start.writes, has_worktrees) {
            (true, true) => "may change files, in a worktree of its own",
            (true, false) => "may change the files in your folder",
            (false, _) => "only reads",
        };
        let first = view.folder(None).is_none_or(|one| one.path == start.folder);
        let place = folder_in(view, &start.folder).filter(|_| !first);
        let place = place.map_or_else(String::new, |place| format!(" · in {place}"));
        let who = Line::plain("      ")
            .with(Tone::Accent, agent)
            .with(Tone::Plain, format!(", on {provider}"))
            .with(Tone::Dim, format!("{place} · {does}"));
        let text = make_safe(start.words.trim());
        let all: Vec<&str> = text.lines().collect();
        let mut rows = vec![who];
        if let Some(from) = start.from_task {
            let begins = format!("begins with what task {from} changed, which is not merged");
            rows.push(Line::plain("      ").with(Tone::Dim, begins));
        }
        if let Some(files) = &start.clashes {
            let says = |text| Line::plain("      ").with(Tone::Dim, text);
            rows.push(says(format!("both changed {}", some_of(files))));
            let other = "its change becomes another one, and you can go back to the one before";
            rows.push(says(other.to_string()));
        }
        let quoted = |text: &str| {
            Line::plain("      ")
                .with(Tone::Dim, "│ ")
                .with(Tone::Plain, text)
        };
        let mut left = SHOWN_CHARS;
        let mut is_whole = all.len() <= SHOWN_LINES;
        for line in all.iter().take(SHOWN_LINES) {
            let start: String = line.chars().take(left).collect();
            is_whole &= start.len() == line.len();
            left -= start.chars().count();
            if !start.is_empty() || line.is_empty() {
                rows.push(quoted(&start));
            }
        }
        let whole = (!is_whole).then(|| all.iter().map(|line| Line::plain(*line)).collect());
        if whole.is_some() {
            let note = format!("This is not all of it. Ctrl+O opens {ALL_IT_IS_TOLD}.");
            rows.push(Line::plain("      ").with(Tone::Busy, note));
        }
        let tool = match start.task {
            Some(task) if start.clashes.is_some() => format!("fitting task {task}"),
            Some(task) => format!("telling task {task}"),
            None => "this task".to_string(),
        };
        let about = About::Start {
            can_limit: start.why == WhyAsked::NoBudget,
            is_new: start.task.is_none(),
        };
        let asks = (ticket, tool, about);
        self.asks(asks, head, rows, whole.map(|all| (ALL_IT_IS_TOLD, all)), at);
    }

    /// An agent in a task needs a yes for a call.
    fn asked_by_a_task(&mut self, ticket: u64, of: &CallOfTask, at: Instant) {
        let agent = of.agent.as_deref().map(make_safe);
        let who = match agent {
            Some(agent) => format!("Task {}, {agent}: ", of.task),
            None => format!("Task {}: ", of.task),
        };
        let tool = make_safe(&of.call.tool).replace('\n', " ");
        let head = Line::plain("  ")
            .with(Tone::Busy, "?")
            .with(Tone::Plain, format!(" {who}"))
            .with(Tone::Strong, tool.clone())
            .with(Tone::Dim, "  needs your OK");
        let shown = question::rows(&of.call.tool, &of.call.arguments);
        let rows = shown.rows.into_iter().map(|row| {
            let mut line = Line::plain("      ");
            line.0.extend(row.0);
            line
        });
        let about = About::OfTask {
            task: of.task,
            each_time: of.call.each_time,
        };
        let whole = shown.whole.map(|whole| (question::WHOLE_CALL, whole));
        self.asks((ticket, tool, about), head, rows.collect(), whole, at);
    }

    fn asks(
        &mut self,
        (ticket, tool, about): (u64, String, About),
        head: Line,
        rows: Vec<Line>,
        whole: Option<(&'static str, Vec<Line>)>,
        at: Instant,
    ) {
        // A question is not asked behind a cover.
        self.viewer = None;
        self.flush_partial();
        let typing = self
            .last_key
            .is_some_and(|key| at.saturating_duration_since(key) < TYPING);
        self.print(Block::Tool, head.clone(), 6);
        for row in rows {
            self.print(Block::Tool, row, 8);
        }
        let opens =
            whole.and_then(|(called, all)| self.keep_whole(ticket, called, head, Some(all)));
        self.asking.push_back(Asking {
            ticket,
            call: String::new(),
            tool,
            asked: at,
            typing,
            chosen: None,
            about,
            opens,
            saying: false,
            limiting: false,
            aside: Composer::default(),
        });
    }

    /// Passes on what the person said to a question of the project.
    pub(super) fn answered_of_project(
        &mut self,
        asking: &Asking,
        answer: Answer,
        words: Option<String>,
        now: Instant,
    ) {
        let (mark, tone) = match answer {
            Answer::No => ("✗", Tone::Bad),
            _ => ("✓", Tone::Good),
        };
        let said = match (answer, asking.about) {
            (Answer::No, _) if words.is_some() => " you said no: ",
            (Answer::No, About::Start { is_new: true, .. }) => " not started",
            (Answer::No, About::Start { .. }) => " not told",
            (Answer::No, _) => " not allowed",
            (_, About::Start { is_new: true, .. }) => " it starts",
            (_, About::Start { .. }) => " it is told",
            (Answer::Always, _) => " allowed for the rest of this task",
            (Answer::Yes, _) => " allowed",
        };
        let mut line = Line::plain("      ").with(tone, mark);
        if let About::OfTask { task, .. } = asking.about {
            line.push(Tone::Dim, format!(" Task {task}, {}:", asking.tool));
        }
        line.push(Tone::Dim, said);
        if let Some(words) = &words {
            line.push(Tone::Plain, super::on_one_line(words));
        }
        self.print(Block::Tool, line, 8);
        let asks = self.project.asks.iter();
        let mut asks = asks.filter(|(ticket, _)| *ticket == asking.ticket);
        let wanted = match asks.next().map(|(_, asks)| asks.clone()) {
            Some(Asks::Start(id)) => ForProject::AnswerStart {
                id,
                answer: match answer {
                    Answer::No => StartAnswer::No(words),
                    _ => StartAnswer::Yes,
                },
            },
            Some(Asks::Call { task, ticket }) => ForProject::AnswerCall {
                task,
                ticket,
                answer,
                words,
            },
            Some(Asks::GoOn(_)) | None => return,
        };
        self.effects.push(Effect::Heard(asking.ticket));
        self.effects.push(Effect::Project(wanted));
        self.next_question(now, false);
    }

    /// Enter was pressed on a limit for the project. The question stays until
    /// the project has it: that answers it.
    pub(super) fn sets_limit(&mut self, at: Instant) {
        let typed = self.composer.text().trim().to_string();
        match parse_limit(&typed) {
            Ok(most) => {
                self.composer.clear();
                self.say_nothing(at);
                self.notice = Some(("Saving the limit".to_string(), at + NOTICE));
                self.effects.push(Effect::Project(ForProject::Limit(most)));
            }
            Err(why) => self.notice = Some((why, at + NOTICE)),
        }
    }

    /// Does `text` when it is about the project. That goes beside whatever
    /// the coordinator does. Returns whether it did.
    pub(super) fn is_for_the_project(&mut self, text: &str, at: Instant) -> bool {
        if self.facts.place != Place::Project {
            return false;
        }
        let wanted = match slash::parse(text.trim()) {
            SlashAction::Tasks(words) => ForProject::Task(words.to_string()),
            SlashAction::Limit("") => {
                let now = self.project.now.as_ref();
                let spending = now.map(|now| now.view.spending);
                let spending = spending.unwrap_or_default();
                let used = match now.and_then(|now| spent(&now.view)) {
                    Some(used) => used,
                    None if spending.tokens > 0 => {
                        format!("{} tokens, no limit", super::count(spending.tokens))
                    }
                    None => "nothing, no limit".to_string(),
                };
                // Dollars limit nothing where the models have no price.
                let has_price = spending.microusd > 0 || spending.tokens == 0;
                let example = if has_price {
                    "/limit 10 lets them cost $10".to_string()
                } else {
                    let most = (spending.tokens * 2).div_ceil(100_000) * 100_000;
                    let most = grouped(most);
                    format!("/limit {most} tokens lets them use as many")
                };
                self.show_message(text);
                self.say(vec![Line::dim(format!(
                    "  All tasks together used {used}. {example}."
                ))]);
                return true;
            }
            SlashAction::Limit(most) => match parse_limit(most) {
                Ok(most) => ForProject::Limit(most),
                Err(why) => {
                    self.notice = Some((why, at + NOTICE));
                    return true;
                }
            },
            SlashAction::Stop("" | "all") => ForProject::Stop(None),
            SlashAction::Stop(number) => match number.parse() {
                Ok(number) => ForProject::Stop(Some(number)),
                Err(_) => {
                    let why = "/stop stops everything, and /stop 3 only task 3.";
                    self.notice = Some((why.to_string(), at + NOTICE));
                    return true;
                }
            },
            _ => return false,
        };
        self.effects.push(Effect::Remember(text.to_string()));
        self.flush_partial();
        self.show_message(text);
        self.effects.push(Effect::Project(wanted));
        true
    }

    /// Whether the person hears first that agents stop when they leave.
    pub(super) fn warns_of_leaving(&mut self, at: Instant) -> bool {
        let is_told = self
            .project
            .warned
            .is_some_and(|told| at.saturating_duration_since(told) <= NOTICE);
        let agents = match self.project.at_work() {
            _ if is_told => return false,
            0 => return false,
            1 => "An agent works, and stops".to_string(),
            many => format!("{many} agents work, and stop"),
        };
        self.project.warned = Some(at);
        let said = format!("{agents} when you leave. Ctrl+D again leaves.");
        self.notice = Some((said, at + NOTICE));
        true
    }
}

/// The row that asks about a start or about a call of a task's agent, with
/// its keys.
pub(super) fn row(asking: &Asking, room: usize) -> Line {
    if asking.limiting {
        return Line::plain("  ")
            .with(Tone::Busy, "$")
            .with(Tone::Plain, " Limit of all tasks together   ")
            .with(Tone::Accent, "enter")
            .with(Tone::Plain, " sets it and starts this   ")
            .with(Tone::Accent, "esc")
            .with(Tone::Plain, " back");
    }
    let (asks, keys): (&str, Vec<(&str, &str)>) = match asking.about {
        About::Start { can_limit, is_new } => {
            let mut keys = vec![("y", " yes   ")];
            if can_limit {
                keys.push(("l", " set a limit   "));
            }
            keys.push(("n", " no"));
            (if is_new { " Start " } else { " Allow " }, keys)
        }
        About::OfTask { each_time, .. } => {
            let mut keys = vec![("y", " yes   ")];
            if !each_time {
                keys.push(("a", " always in this task   "));
            }
            keys.push(("n", " no"));
            (" Allow ", keys)
        }
        About::GoOn { .. } => {
            let keys = vec![
                ("y", " yes   "),
                ("n", " leave as is   "),
                ("esc", " ask me next time"),
            ];
            (" Go on with ", keys)
        }
        _ => (" Allow ", Vec::new()),
    };
    let named = match asking.about {
        About::OfTask { task, .. } => format!("{} in task {task}", truncate(&asking.tool, 20)),
        _ => asking.tool.clone(),
    };
    if asking.saying {
        return saying_row(&named, 30);
    }
    let mut row = Line::plain("  ")
        .with(Tone::Busy, "?")
        .with(Tone::Plain, asks)
        .with(Tone::Strong, named)
        .with(Tone::Plain, "?   ");
    match asking.chosen {
        Some((choice, _)) => {
            let said = match choice {
                Choice::Answer(Answer::Yes) => "yes",
                Choice::Answer(Answer::Always) => "always in this task",
                Choice::Later => "next time",
                Choice::Answer(Answer::No) => "no",
            };
            row.push(Tone::Accent, said);
        }
        None => {
            for (key, does) in keys {
                row.push(Tone::Accent, key);
                row.push(Tone::Plain, does);
            }
            if !matches!(asking.about, About::GoOn { .. }) {
                push_say_why(&mut row, room);
            }
        }
    }
    row
}

#[cfg(test)]
mod tests {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use std::time::Duration;

    use super::super::tests::{asked_call, press, printed, screen, shown, type_text};
    use super::*;
    use crate::projects::work::{ProjectView, WhyNot};
    use crate::types::TurnId;

    /// The chat with the coordinator, and a clock that the person's keys go
    /// by.
    struct Chat {
        screen: Screen,
        now: Instant,
    }

    impl Chat {
        fn new() -> Self {
            let mut screen = screen();
            screen.facts.place = Place::Project;
            Self {
                screen,
                now: Instant::now(),
            }
        }

        /// The person reads, and then goes on.
        fn wait(&mut self) {
            self.now += Duration::from_secs(5);
            for _ in 0..40 {
                self.screen.tick(self.now);
            }
        }

        fn is(&mut self, asks: &[AskedStart], calls: &[CallOfTask]) -> Vec<u64> {
            let view = ProjectView {
                asks: asks.into(),
                ..ProjectView::default()
            };
            let calls = calls.to_vec();
            let new = self.screen.project_is(ProjectNow { view, calls }, self.now);
            self.wait();
            new
        }

        fn key(&mut self, code: KeyCode) {
            self.screen.key(press(code), self.now);
            self.wait();
        }

        fn enters(&mut self, text: &str) {
            type_text(&mut self.screen, text, self.now);
            self.wait();
            self.key(KeyCode::Enter);
        }

        /// What it wants done about the project, and what it printed.
        fn wants(&mut self) -> (Vec<ForProject>, String) {
            let effects = self.screen.take_effects();
            let printed = printed(&effects).join("\n");
            let wants = effects.into_iter().filter_map(|effect| match effect {
                Effect::Project(wanted) => Some(wanted),
                _ => None,
            });
            (wants.collect(), printed)
        }

        fn shows(&self) -> String {
            shown(&self.screen, self.now).join("\n")
        }
    }

    fn start(why: WhyAsked) -> AskedStart {
        AskedStart {
            id: StartQuestionId::new(),
            task: None,
            agent: Some("tester".to_string()),
            provider: "hosted".to_string(),
            words: "Test the empty list.".to_string(),
            writes: false,
            folder: "/code/shop".into(),
            from_task: None,
            clashes: None,
            why,
        }
    }

    fn call(task: u32, ticket: u64) -> CallOfTask {
        CallOfTask {
            task,
            agent: Some("tester".to_string()),
            call: asked_call(ticket, "bash", TurnId::new()),
        }
    }

    #[test]
    fn a_start_from_another_task_says_which() {
        let mut chat = Chat::new();
        let mut asks = start(WhyAsked::EachTime);
        asks.from_task = Some(1);
        chat.is(std::slice::from_ref(&asks), &[]);
        let (_, printed) = chat.wants();
        let begins = "begins with what task 1 changed, which is not merged";
        assert!(printed.contains(begins), "{printed}");
    }

    #[test]
    fn a_start_is_asked_once_and_answered() {
        let mut chat = Chat::new();
        let asks = start(WhyAsked::EachTime);
        assert_eq!(chat.is(std::slice::from_ref(&asks), &[]).len(), 1);
        assert!(chat.is(std::slice::from_ref(&asks), &[]).is_empty());
        let (_, printed) = chat.wants();
        for said in ["wants to start a task", "tester, on hosted", "only reads"] {
            assert!(printed.contains(said), "{said}: {printed}");
        }
        assert_eq!(printed.matches("Test the empty list.").count(), 1);
        assert!(!printed.contains("begins with"), "{printed}");
        assert!(!chat.shows().contains("set a limit"), "{}", chat.shows());

        chat.key(KeyCode::Char('y'));
        let yes = ForProject::AnswerStart {
            id: asks.id.clone(),
            answer: StartAnswer::Yes,
        };
        assert_eq!(chat.wants().0, [yes]);
        // Until the project has heard of it, it is not asked again.
        assert!(chat.is(&[asks], &[]).is_empty());
        assert!(!chat.shows().contains("Start this task?"));
    }

    #[test]
    fn a_no_goes_with_the_persons_words() {
        let mut chat = Chat::new();
        let asks = start(WhyAsked::ManyStarts);
        chat.is(std::slice::from_ref(&asks), &[]);
        chat.key(KeyCode::Tab);
        chat.enters("Too much");
        let no = ForProject::AnswerStart {
            id: asks.id,
            answer: StartAnswer::No(Some("Too much".to_string())),
        };
        assert_eq!(chat.wants().0, [no]);
    }

    #[test]
    fn the_limit_is_set_from_the_question() {
        let mut chat = Chat::new();
        let asks = start(WhyAsked::NoBudget);
        chat.is(std::slice::from_ref(&asks), &[]);
        chat.key(KeyCode::Char('l'));
        type_text(&mut chat.screen, "much", chat.now);
        chat.now += Duration::from_secs(1);
        chat.screen.key(press(KeyCode::Enter), chat.now);
        assert!(chat.shows().contains("an amount in dollars"));
        for _ in 0..4 {
            chat.key(KeyCode::Backspace);
        }
        // Esc leaves the limit and not the question.
        chat.key(KeyCode::Esc);
        assert!(
            chat.shows().contains("Start this task?"),
            "{}",
            chat.shows()
        );
        chat.key(KeyCode::Char('l'));
        chat.enters("2.50");
        let most = Allowance {
            microusd: Some(2_500_000),
            tokens: None,
        };
        assert_eq!(chat.wants().0, [ForProject::Limit(most)]);
        // The project answers it.
        chat.is(&[], &[]);
        assert!(!chat.shows().contains("Start this task?"));
        assert!(!chat.shows().contains("Limit of all"), "{}", chat.shows());
    }

    #[test]
    fn the_chat_says_when_the_limit_is_used_up_and_raises_it() {
        let mut chat = Chat::new();
        let mut view = ProjectView::default();
        let is = |chat: &mut Chat, view: &ProjectView| {
            let now = ProjectNow {
                view: view.clone(),
                calls: Vec::new(),
            };
            chat.screen.project_is(now, chat.now);
            chat.wants().1.matches("is used up").count()
        };
        view.spending.tokens = 900;
        view.spending.budget.tokens = Some(1_000);
        assert_eq!(is(&mut chat, &view), 0);
        view.spending.tokens = 1_100;
        // It is said once, and again when another limit isn't enough.
        assert_eq!(is(&mut chat, &view), 1);
        assert_eq!(is(&mut chat, &view), 0);
        view.spending.budget.tokens = Some(1_050);
        assert_eq!(is(&mut chat, &view), 1);

        chat.enters("/limit 2,000 tokens");
        let most = Allowance {
            microusd: None,
            tokens: Some(2_000),
        };
        assert_eq!(chat.wants().0, [ForProject::Limit(most)]);
        chat.enters("/limit");
        let (wants, said) = chat.wants();
        assert!(
            wants.is_empty() && said.contains("used 1.1k of 1.0k tokens"),
            "{said}"
        );
        // Its model has no price, so a limit in dollars would hold nothing.
        assert!(said.contains("/limit 100,000 tokens lets"), "{said}");
        type_text(&mut chat.screen, "/limit much", chat.now);
        chat.now += Duration::from_secs(1);
        chat.screen.key(press(KeyCode::Enter), chat.now);
        assert!(chat.shows().contains("an amount in dollars"));
        assert!(chat.wants().0.is_empty());
    }

    #[test]
    fn a_tasks_call_is_answered_in_its_own_chat() {
        let mut chat = Chat::new();
        // The same ticket in two chats is two questions.
        assert_eq!(chat.is(&[], &[call(1, 7), call(2, 7)]).len(), 2);
        let (_, printed) = chat.wants();
        assert!(printed.contains("Task 1, tester: bash"), "{printed}");
        chat.key(KeyCode::Char('a'));
        // The next question has to be read too.
        chat.wait();
        chat.key(KeyCode::Char('n'));
        let answers = |task, answer| ForProject::AnswerCall {
            task,
            ticket: 7,
            answer,
            words: None,
        };
        let (wants, _) = chat.wants();
        assert_eq!(wants, [answers(1, Answer::Always), answers(2, Answer::No)]);
    }

    #[test]
    fn a_question_that_is_gone_is_not_asked_any_more() {
        let mut chat = Chat::new();
        chat.is(&[], &[call(1, 7)]);
        assert!(chat.shows().contains("bash in task 1"), "{}", chat.shows());
        chat.is(&[], &[]);
        assert!(!chat.shows().contains("bash in task 1"));
        chat.key(KeyCode::Char('y'));
        assert_eq!(chat.wants().0, []);
    }

    #[test]
    fn its_commands_are_done_while_the_coordinator_answers() {
        let mut chat = Chat::new();
        for text in ["/task merge 1", "/stop", "/stop 3", "/stop now", "/new"] {
            chat.enters(text);
        }
        let (wants, printed) = chat.wants();
        assert_eq!(
            wants,
            [
                ForProject::Task("merge 1".to_string()),
                ForProject::Stop(None),
                ForProject::Stop(Some(3)),
            ]
        );
        assert!(printed.contains("/task merge 1"), "{printed}");
    }

    /// A task as its file says, with what else there is in it.
    fn task(number: u32, more: &serde_json::Value) -> TaskView {
        let mut task = serde_json::json!({
            "id": crate::types::ProjectTaskId::new(),
            "number": number,
            "title": format!("Add tea {number}"),
            "words": "Add tea.",
            "agent": null,
            "provider": "hosted",
            "writes": true,
            "folder": "/shop",
            "worktree": null,
            "chat": "shop-1",
            "conversation": null,
            "made_at": 0,
            "stage": "working",
            "revision": 0,
        });
        for (key, value) in more.as_object().into_iter().flatten() {
            task[key] = value.clone();
        }
        let task: crate::projects::work::Task = serde_json::from_value(task).expect("a task");
        TaskView {
            task: std::sync::Arc::new(task),
            now: TaskNow::Working,
            runs: None,
            why_not: None,
            chat_is_gone: false,
            spending: crate::projects::work::Spending::default(),
            spent_on_checks: crate::projects::work::Spending::default(),
        }
    }

    /// One that broke off and waits for the person.
    fn broke_off(number: u32, why: WhyNot) -> TaskView {
        let more = serde_json::json!({ "stage": "broken_off", "ended_by": "died" });
        TaskView {
            now: TaskNow::AtRest,
            why_not: Some(why),
            ..task(number, &more)
        }
    }

    fn stands(chat: &mut Chat, tasks: &[TaskView]) -> usize {
        let view = ProjectView {
            tasks: tasks.into(),
            ..ProjectView::default()
        };
        let calls = Vec::new();
        let new = chat.screen.project_is(ProjectNow { view, calls }, chat.now);
        chat.wait();
        new.len()
    }

    #[test]
    fn one_question_asks_about_all_that_broke_off() {
        let tasks = [
            broke_off(1, WhyNot::TheyLeft),
            broke_off(2, WhyNot::NoBudget),
            broke_off(3, WhyNot::UsedUp),
        ];
        let mut chat = Chat::new();
        assert_eq!(stands(&mut chat, &tasks), 1);
        assert_eq!(stands(&mut chat, &tasks), 0);
        let (_, printed) = chat.wants();
        for said in [
            "2 tasks broke off",
            "Task 1  Add tea 1  stopped when you left",
            "Task 2  Add tea 2  the program ended, and the project has no limit",
            "Task 3 broke off and waits for a higher limit of its own. /task limit 3 sets one",
        ] {
            assert_eq!(printed.matches(said).count(), 1, "{said}: {printed}");
        }
        assert!(
            chat.shows().contains("Go on with 2 tasks?"),
            "{}",
            chat.shows()
        );
        // A no takes no words: nobody would read them.
        chat.key(KeyCode::Tab);
        // One of them began meanwhile.
        let more = serde_json::json!({});
        assert_eq!(stands(&mut chat, &[task(1, &more), tasks[1].clone()]), 0);
        chat.key(KeyCode::Char('y'));
        let yes = ForProject::GoOn {
            tasks: vec![2],
            go: true,
        };
        assert_eq!(chat.wants().0, [yes]);
        // One that could not says why, and nobody is asked in a circle.
        assert_eq!(stands(&mut chat, &[task(2, &more)]), 0);
        let why = crate::projects::work::TaskError::NoSuchTask;
        let trouble = broke_off(2, WhyNot::Trouble(Box::new(why)));
        assert_eq!(stands(&mut chat, std::slice::from_ref(&trouble)), 0);
        assert!(chat.wants().1.contains("Task 2 can't go on: "));
        assert_eq!(stands(&mut chat, &[trouble]), 0);
        assert!(!chat.wants().1.contains("can't go on"));
    }

    #[test]
    fn tasks_that_broke_off_are_left_or_asked_about_another_time() {
        let tasks = [broke_off(1, WhyNot::TheyLeft)];
        let mut chat = Chat::new();
        stands(&mut chat, &tasks);
        chat.key(KeyCode::Char('n'));
        let (wants, printed) = chat.wants();
        let no = ForProject::GoOn {
            tasks: vec![1],
            go: false,
        };
        assert_eq!(wants, [no]);
        assert!(printed.contains("/task start has it go on"), "{printed}");

        let mut chat = Chat::new();
        stands(&mut chat, &tasks);
        chat.key(KeyCode::Esc);
        let (wants, printed) = chat.wants();
        assert!(wants.is_empty(), "{wants:?}");
        assert!(printed.contains("asked again next time"), "{printed}");
        assert!(!chat.shows().contains("Go on with"), "{}", chat.shows());
        assert_eq!(stands(&mut chat, &tasks), 0);
    }

    #[test]
    fn tasks_that_go_on_together_are_said_in_one_line() {
        let more = serde_json::json!({ "went_on": true });
        let starting = TaskView {
            now: TaskNow::Starting,
            ..broke_off(2, WhyNot::TheyLeft)
        };
        let mut chat = Chat::new();
        stands(&mut chat, &[task(1, &more), starting]);
        assert!(!chat.wants().1.contains("when the program ended"));
        for _ in 0..2 {
            stands(&mut chat, &[task(1, &more), task(2, &more)]);
        }
        let (_, printed) = chat.wants();
        let said = "Tasks 1 and 2 go on where they were when the program ended.";
        assert_eq!(printed.matches(said).count(), 1, "{printed}");
    }

    #[test]
    fn whoever_leaves_hears_that_agents_stop() {
        let mut chat = Chat::new();
        let left = |chat: &mut Chat| {
            let leaves = KeyEvent::new(KeyCode::Char('d'), KeyModifiers::CONTROL);
            chat.screen.key(leaves, chat.now);
            let effects = chat.screen.take_effects();
            effects.iter().any(|effect| matches!(effect, Effect::Quit))
        };
        let view = ProjectView {
            tasks: [task(1, &serde_json::json!({}))].into(),
            ..ProjectView::default()
        };
        let calls = Vec::new();
        chat.screen.project_is(ProjectNow { view, calls }, chat.now);
        assert!(chat.shows().contains("1 at work"), "{}", chat.shows());
        assert!(!left(&mut chat));
        assert!(chat.shows().contains("stops when you leave"));
        assert!(left(&mut chat));
    }
}
