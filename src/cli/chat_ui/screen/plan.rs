//! A plan first: Shift+Tab and `/plan`, the plan the model shows, and what
//! can be said to it.
//!
//! What holds the model back is the approval desk's
//! [guard](crate::approval::desk::Guard), which the chat's session keeps.
//! Here are its keys and its words.

use std::time::Instant;

use super::{Block, Choice, Effect, Line, Markdown, Piece, Running, Screen, Tone, NOTICE};
use crate::approval::desk::{Answer, Guard};
use crate::approval::make_safe;
use crate::cli::chat_ui::slash::{self, SlashAction};
use crate::cli::chat_ui::text::truncate;
use crate::session::view::View;
use crate::tools::present_plan;

/// What `/go` sends.
pub(in crate::cli::chat_ui) const GO_AHEAD: &str = "Go ahead with the plan.";

/// What Tab writes under an answer that is a plan, one after the other.
const GO: [&str; 2] = ["/go", "/go ask"];

/// Said where a plan was asked for and is not there yet.
pub(in crate::cli::chat_ui) const NO_PLAN_YET: &str =
    "There is no plan yet. The model makes one for your next message.";

/// Said where there is no plan to say yes to.
pub(in crate::cli::chat_ui) const NO_PLAN: &str =
    "There is no plan to go ahead with. Shift+Tab or /plan asks for one.";

/// Said when nothing here can hold a call back.
pub(in crate::cli::chat_ui) const NOT_HELD: &str =
    "This chat can't hold the model to a plan first.";

/// How the chat stands with plans.
#[derive(Debug, Default)]
pub(super) struct PlanFirst {
    guard: Guard,
    /// Whether the last answer is where the plan is.
    in_answer: bool,
    /// The person typed yes under it, and was told what goes ahead.
    told: bool,
}

impl PlanFirst {
    /// What the status row says instead of how calls are held back
    /// otherwise.
    pub(super) const fn word(&self) -> Option<&'static str> {
        match self.guard {
            Guard::PlanFirst => Some("plan first"),
            Guard::EachChange => Some("asks before each change"),
            Guard::Nothing => None,
        }
    }

    /// One quiet line under an answer that is a plan. `typed` is what the
    /// box holds.
    pub(super) fn row(&self, typed: &str, room: usize) -> Option<Line> {
        let said = if typed == GO[0] {
            "  enter: go ahead · tab: ask before each change"
        } else if typed == GO[1] {
            "  enter: go ahead, and ask before each change · tab: don't ask"
        } else {
            "  nothing changes until /go · tab writes it · or answer, or say what to change"
        };
        self.in_answer.then(|| Line::dim(truncate(said, room)))
    }

    /// What Tab writes into a box that holds `typed`. Only an empty box is
    /// written into, and what Tab wrote there itself: a key that agrees at
    /// once could be the first of a message, and this one shows what it
    /// says before Enter sends it.
    pub(super) fn tab(&self, typed: &str) -> Option<&'static str> {
        let next = match typed {
            "" => GO[0],
            typed if typed == GO[0] => GO[1],
            typed if typed == GO[1] => GO[0],
            _ => return None,
        };
        self.in_answer.then_some(next)
    }
}

/// The keys under the plan, or the answer that a key gave.
pub(super) fn choices(saying: bool, chosen: Option<Choice>, room: usize) -> Line {
    let lead = Line::plain("  ");
    if saying {
        return lead
            .with(Tone::Busy, "?")
            .with(Tone::Plain, " What should be different?   ")
            .with(Tone::Accent, "enter")
            .with(Tone::Plain, " tells the model   ")
            .with(Tone::Accent, "esc")
            .with(Tone::Plain, " back");
    }
    let lead = lead
        .with(Tone::Busy, "?")
        .with(Tone::Plain, " Go ahead?   ");
    if let Some(choice) = chosen {
        return lead.with(
            Tone::Accent,
            match choice {
                Choice::Answer(Answer::Yes) => "yes",
                Choice::Answer(Answer::Always) => "yes, ask before each change",
                Choice::Answer(Answer::No) | Choice::Later => "no",
            },
        );
    }
    let row = |each: &'static str, tab: &'static str| {
        lead.clone()
            .with(Tone::Accent, "y")
            .with(Tone::Plain, " yes   ")
            .with(Tone::Accent, "a")
            .with(Tone::Plain, each)
            .with(Tone::Accent, "n")
            .with(Tone::Plain, " no   ")
            .with(Tone::Accent, "tab")
            .with(Tone::Plain, tab)
    };
    let long = row(" yes, ask before each change   ", " say what to change");
    if long.width() <= room {
        long
    } else {
        row(" ask each time   ", " change")
    }
}

/// What the chat's lines say of the answer.
pub(super) const fn outcome(answer: Answer) -> &'static str {
    match answer {
        Answer::Yes => "go ahead",
        Answer::Always => "go ahead, and ask before each change",
        Answer::No => "not like this",
    }
}

impl Screen {
    /// Whether the model is to show a plan before it changes anything.
    pub(super) fn plan_comes_first(&self) -> bool {
        self.plan_first.guard == Guard::PlanFirst
    }

    pub(super) fn seen_plan(&mut self, view: &View) {
        self.plan_first.guard = view.guard;
        self.plan_first.in_answer = view.plan_in_answer();
        self.plan_first.told &= self.plan_first.in_answer;
    }

    /// Shift+Tab: a plan first, or no longer.
    pub(super) fn turn_plan_over(&mut self) {
        let guard = match self.plan_first.guard {
            Guard::Nothing => Guard::PlanFirst,
            _ => Guard::Nothing,
        };
        self.guard(guard);
    }

    /// The next key counts from what was asked for, not from when the chat
    /// says that it is so.
    fn guard(&mut self, guard: Guard) {
        self.plan_first.guard = guard;
        self.plan_first.in_answer &= guard == Guard::PlanFirst;
        self.effects.push(Effect::Guard(guard));
    }

    /// The chat did not take it.
    pub(crate) fn not_guarded(&mut self, now: Instant) {
        self.plan_first = PlanFirst::default();
        self.notice = Some((NOT_HELD.to_string(), now + NOTICE));
    }

    /// Does `text` when it is about a plan. Returns what is to be sent to
    /// the model, which can be nothing, or `None` when it is about
    /// something else.
    pub(super) fn does_plan(&mut self, text: &str, at: Instant) -> Option<Option<String>> {
        match slash::parse(text.trim()) {
            SlashAction::Plan("") => {
                self.turn_plan_over();
                Some(None)
            }
            SlashAction::Plan(message) => {
                self.guard(Guard::PlanFirst);
                Some(Some(message.to_string()))
            }
            SlashAction::Go(how) => {
                let guard = match how {
                    "" => Guard::Nothing,
                    "ask" => Guard::EachChange,
                    _ => {
                        self.notice = Some((slash::GO_USAGE.to_string(), at + NOTICE));
                        return Some(None);
                    }
                };
                if self.busy || !self.plan_first.in_answer {
                    let why = match self.plan_first.guard {
                        Guard::PlanFirst => NO_PLAN_YET,
                        _ => NO_PLAN,
                    };
                    self.notice = Some((why.to_string(), at + NOTICE));
                    return Some(None);
                }
                self.guard(guard);
                Some(Some(GO_AHEAD.to_string()))
            }
            _ => None,
        }
    }

    /// Whether what is typed is a yes under an answer that can be a plan. It
    /// does not go ahead, and the person may think that it does, so it is
    /// sent the second time.
    pub(super) fn waits_for_go(&mut self, at: Instant) -> bool {
        let yes = self.plan_first.in_answer && present_plan::is_bare_yes(self.composer.text());
        if !yes || std::mem::replace(&mut self.plan_first.told, true) {
            self.plan_first.told = false;
            return false;
        }
        let said = "Only /go goes ahead with a plan. Enter again sends this as your answer.";
        self.notice = Some((said.to_string(), at + NOTICE));
        true
    }

    /// The call that shows the plan is over. Returns whether there is
    /// nothing more to say of it: the plan and the answer to it are on the
    /// screen, or are now, when nobody was asked about it.
    pub(super) fn plan_finished(&mut self, went_well: bool, call: Option<&Running>) -> bool {
        let Some(call) = call else { return false };
        if call.seen {
            return true;
        }
        let plan = present_plan::read(&call.args).ok();
        let Some(plan) = plan.filter(|_| went_well) else {
            return false;
        };
        let head = Line::plain("  ").with(Tone::Strong, "The plan");
        self.print(Block::Tool, head, 6);
        for row in self.plan_rows(plan) {
            self.print(Block::Tool, row, 6);
        }
        true
    }

    /// The plan as the model wrote it, drawn like an answer.
    pub(super) fn plan_rows(&self, plan: &str) -> Vec<Line> {
        let room = self.answer_room().saturating_sub(4).max(1);
        let mut markdown: Markdown = self.markdown.anew();
        let safe = make_safe(plan.trim());
        let mut pieces: Vec<Piece> = Vec::new();
        for line in safe.lines() {
            pieces.extend(markdown.line(line, room));
        }
        pieces.extend(markdown.finish(room));
        let mut rows = Vec::new();
        for piece in pieces {
            match piece {
                Piece::Blank => rows.push(Line::new()),
                Piece::Text { line, hang, fitted } => {
                    let mut row = Line::plain("      ");
                    row.0.extend(line.0);
                    if fitted {
                        rows.push(row);
                    } else {
                        rows.extend(row.wrap_with_indent(room + 6, hang + 6));
                    }
                }
            }
        }
        rows
    }
}

#[cfg(test)]
mod tests {
    use crossterm::event::KeyCode;
    use std::time::Duration;

    use super::super::tests::{asked_call, press, printed, screen, shown, status, type_text};
    use super::super::Ended;
    use super::*;
    use crate::approval::refusal;
    use crate::tools::plan::{Plan, PlanStep, PlanStepStatus};
    use crate::tools::present_plan::PRESENT_PLAN_TOOL;
    use crate::types::TurnId;

    fn guards_and_messages(screen: &mut Screen) -> (Vec<Guard>, Vec<String>) {
        let (mut guards, mut sent) = (Vec::new(), Vec::new());
        for effect in screen.take_effects() {
            match effect {
                Effect::Guard(guard) => guards.push(guard),
                Effect::Submit(text) => sent.push(text),
                _ => {}
            }
        }
        (guards, sent)
    }

    fn enter(screen: &mut Screen, text: &str) -> (Vec<Guard>, Vec<String>) {
        let later = Instant::now() + Duration::from_secs(1);
        type_text(screen, text, Instant::now());
        screen.key(press(KeyCode::Enter), later);
        guards_and_messages(screen)
    }

    #[test]
    fn shift_tab_and_the_command_ask_for_a_plan_and_take_it_back() {
        let mut screen = screen();
        type_text(&mut screen, "a draft", Instant::now());
        screen.key(press(KeyCode::BackTab), Instant::now());
        assert!(status(&screen, Instant::now()).contains("plan first"));
        screen.key(press(KeyCode::BackTab), Instant::now());
        assert!(!status(&screen, Instant::now()).contains("plan first"));
        let both = vec![Guard::PlanFirst, Guard::Nothing];
        assert_eq!(guards_and_messages(&mut screen), (both, vec![]));
        assert_eq!(screen.composer.text(), "a draft");
        screen.composer.clear();

        assert_eq!(enter(&mut screen, "/go").1, [""; 0]);
        assert!(shown(&screen, Instant::now())
            .join("\n")
            .contains("no plan to go ahead"));
        assert_eq!(
            enter(&mut screen, "/plan"),
            (vec![Guard::PlanFirst], vec![])
        );
        let said = enter(&mut screen, "/plan add a cache");
        assert_eq!(
            said,
            (vec![Guard::PlanFirst], vec!["add a cache".to_string()])
        );
        // Nobody has answered yet: there is nothing to agree to, and the
        // hold stays.
        assert_eq!(enter(&mut screen, "/go"), (vec![], vec![]));
        assert!(shown(&screen, Instant::now())
            .join("\n")
            .contains("There is no plan yet."));
        assert!(status(&screen, Instant::now()).contains("plan first"));
        screen.plan_first.in_answer = true;
        let said = enter(&mut screen, "/go ask");
        assert_eq!(said, (vec![Guard::EachChange], vec![GO_AHEAD.to_string()]));
        assert!(status(&screen, Instant::now()).contains("asks before each change"));
        screen.key(press(KeyCode::BackTab), Instant::now());
        assert_eq!(guards_and_messages(&mut screen).0, [Guard::Nothing]);
    }

    #[test]
    fn tab_under_a_plan_writes_what_agrees_to_it() {
        let now = Instant::now();
        let mut screen = screen();
        screen.key(press(KeyCode::Tab), now);
        assert!(screen.composer.is_empty(), "there is no plan");

        screen.plan_first = PlanFirst {
            guard: Guard::PlanFirst,
            in_answer: true,
            told: false,
        };
        let row = |screen: &Screen| shown(screen, now).join("\n");
        assert!(row(&screen).contains("nothing changes until /go · tab writes it"));
        for (written, said) in [
            ("/go", "enter: go ahead · tab"),
            ("/go ask", "enter: go ahead, and ask"),
            ("/go", "enter: go ahead · tab"),
            ("/go ask", "enter: go ahead, and ask"),
        ] {
            screen.key(press(KeyCode::Tab), now);
            assert_eq!(screen.composer.text(), written);
            assert!(row(&screen).contains(said), "{}", row(&screen));
        }
        screen.key(press(KeyCode::Esc), now);
        assert!(screen.composer.is_empty(), "Esc takes it back");
        screen.key(press(KeyCode::Tab), now);
        screen.key(press(KeyCode::Tab), now);
        assert!(screen.take_effects().is_empty(), "nothing is sent yet");
        screen.key(press(KeyCode::Enter), now);
        assert_eq!(
            guards_and_messages(&mut screen),
            (vec![Guard::EachChange], vec![GO_AHEAD.to_string()])
        );

        // What the person writes stays theirs.
        screen.plan_first.in_answer = true;
        type_text(&mut screen, "use a map", now);
        screen.key(press(KeyCode::Tab), now);
        assert_eq!(screen.composer.text(), "use a map");
    }

    #[test]
    fn a_typed_yes_is_held_back_once_and_agrees_to_nothing() {
        let mut screen = screen();
        assert_eq!(enter(&mut screen, "yes").1, ["yes"], "there is no plan");
        screen.plan_first.guard = Guard::PlanFirst;
        screen.plan_first.in_answer = true;
        assert_eq!(enter(&mut screen, "Yes!"), (vec![], vec![]));
        assert_eq!(screen.composer.text(), "Yes!");
        let said = shown(&screen, Instant::now()).join("\n");
        assert!(said.contains("Only /go goes ahead"), "{said}");
        // It can be the answer to something the model asked.
        assert_eq!(enter(&mut screen, ""), (vec![], vec!["Yes!".to_string()]));
        // What is more than a yes is sent at once.
        let more = "yes, and the tests too";
        assert_eq!(enter(&mut screen, more).1, [more]);
    }

    #[test]
    fn steps_listed_before_the_plan_are_not_shown_beside_it() {
        let now = Instant::now();
        let step = |title| PlanStep::parse(title, PlanStepStatus::Pending).expect("a step");
        let steps = vec![step("look around"), step("write it")];
        let listed = Plan::new(steps, None).expect("a list");
        for (plan_comes, times) in [(true, 0), (false, 1)] {
            let mut screen = screen();
            screen.turn_began(None, now);
            screen.plan_first.guard = Guard::PlanFirst;
            screen.plan_updated(&listed);
            assert!(printed(&screen.take_effects()).is_empty(), "it waits");
            if plan_comes {
                let mut plan = asked_call(7, PRESENT_PLAN_TOOL, TurnId::new());
                plan.arguments = serde_json::json!({ "plan": "- one" }).into();
                screen.asked(&plan, now);
            }
            screen.turn_over(Ended::Completed, now);
            let said = printed(&screen.take_effects()).join("\n");
            assert_eq!(said.matches("look around").count(), times, "{said}");
        }
    }

    #[test]
    fn the_plan_is_shown_whole_and_a_key_says_go_ahead() {
        let start = Instant::now();
        let mut plan = asked_call(7, PRESENT_PLAN_TOOL, TurnId::new());
        let steps: Vec<String> = (1..60).map(|n| format!("- step **{n}**\u{202e}")).collect();
        plan.arguments = serde_json::json!({ "plan": steps.join("\n") }).into();
        for (key, answer, guard) in [
            ('y', Answer::Yes, vec![]),
            ('a', Answer::Yes, vec![Guard::EachChange]),
            ('n', Answer::No, vec![]),
        ] {
            let mut screen = screen();
            screen.asked(&plan, start);
            let text = printed(&screen.take_effects()).join("\n");
            assert!(
                text.contains("step 1\u{fffd}") && text.contains("step 59"),
                "{text}"
            );
            assert!(!text.contains("**") && !text.contains('\u{202e}'), "{text}");
            assert!(shown(&screen, start).join("\n").contains("Go ahead?"));
            let mut now = start + Duration::from_secs(2);
            screen.key(press(KeyCode::Char(key)), now);
            for _ in 0..40 {
                now += Duration::from_millis(100);
                screen.tick(now);
            }
            let effects = screen.take_effects();
            let guards = effects.iter().filter_map(|effect| match effect {
                Effect::Guard(guard) => Some(*guard),
                _ => None,
            });
            assert_eq!(guards.collect::<Vec<_>>(), guard);
            let answers = effects.iter().filter_map(|effect| match effect {
                Effect::Answer { ticket, answer, .. } => Some((*ticket, *answer)),
                _ => None,
            });
            assert_eq!(answers.collect::<Vec<_>>(), [(7, answer)]);
        }
    }

    #[test]
    fn a_call_refused_before_the_plan_is_known_by_the_start_of_its_reason() {
        let reason = refusal::plan_first("write_file");
        assert!(refusal::is_plan_first(&reason[..100]));
        assert!(!refusal::is_plan_first(&refusal::by_mode("write_file")));
    }
}
