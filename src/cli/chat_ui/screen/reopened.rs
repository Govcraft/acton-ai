//! What a chat that is opened again shows of itself: the last question and
//! what came of it, drawn as they were when they were new.

use super::{hang_of, Block, Effect, Kept, Line, Screen, Tone};
use crate::approval::{headline, make_safe};
use crate::cli::chat_ui::clipboard::name_of;
use crate::cli::chat_ui::text::count;
use crate::cli::output::CUT_OFF_IN_CHAT;
use crate::policy::Refused;
use crate::session::note::{Consent, Ending, Tool};
use crate::session::row::{Answer, AskedBy, Command, LastExchange, Question, What};
use crate::shell;
use serde_json::Value;

/// The fewest rows a long answer gets, however low the window is.
const FEWEST_ROWS: usize = 6;

/// The most rows of a question. The answer's end has to stay in sight, also
/// below a log that was pasted.
const QUESTION_ROWS: usize = 5;

impl Screen {
    /// Shows where the chat stopped the last time.
    pub(crate) fn reopened(&mut self, last: &LastExchange) {
        if last.earlier > 0 {
            let earlier = match last.earlier {
                1 => "1 earlier message".to_string(),
                more => format!("{} earlier messages", count(more as u64)),
            };
            let line = Line::dim(format!("  {earlier} · /history lists them"));
            self.print(Block::Note, line, 2);
        }
        for row in last.rows.iter() {
            match &row.what {
                What::Question(question) if question.by != AskedBy::ThePerson => {}
                What::Question(question) => self.asked_before(question),
                What::Answer(answer) => self.answered_before(answer),
                What::Command(command) => self.ran_before(command),
                // The model was told these. The person was not, then or now.
                _ => {}
            }
        }
    }

    fn asked_before(&mut self, question: &Question) {
        // Pictures without a word are shown as when they were sent.
        if question.text.trim().is_empty() {
            self.show_question(question);
            return;
        }
        let drawn_so_far = self.effects.len();
        self.show_message(&question.text);
        let (gap, rows) = self.take_drawn(drawn_so_far);
        self.print_as_drawn(&gap);
        let room = self.answer_room() + 2;
        let rows: Vec<Line> = rows
            .iter()
            .flat_map(|row| row.wrap_with_indent(room, 2))
            .collect();
        if rows.len() <= QUESTION_ROWS {
            self.print_as_drawn(&rows);
        } else {
            let shown = QUESTION_ROWS - 1;
            let more = count((rows.len() - shown) as u64);
            self.print_as_drawn(&rows[..shown]);
            self.print_as_drawn(&[Line::dim(format!(
                "  … {more} more lines · ctrl+o shows all"
            ))]);
            self.keep(Kept {
                title: Line::of(Tone::Brand, "› ").with(Tone::Strong, "Your last message"),
                rows,
                asked: None,
            });
        }
        self.show_started(question.skill.as_ref());
        for image in question.images.iter() {
            let line = Line::dim(format!("  + {}", name_of(image)));
            self.print(Block::User, line, 4);
        }
    }

    fn answered_before(&mut self, answer: &Answer) {
        // What was added stands where it was said, between two parts.
        let mut from = 0;
        for added in answer.added.iter() {
            let at = added.at.clamp(from, answer.text.len());
            let part = answer.text.get(from..at).unwrap_or_default();
            self.wrote_before(part);
            self.asked_before(&added.said);
            from = at;
        }
        self.wrote_before(answer.text.get(from..).unwrap_or_default());
        for tool in answer.tools.iter() {
            self.declined_before(tool);
            if answer.ending == Ending::CutOff {
                self.called_before(tool);
            }
        }
        if answer.cut_at_limit {
            let line = Line::of(Tone::Busy, format!("  {CUT_OFF_IN_CHAT}"));
            self.print(Block::Note, line, 2);
        }
        let ending = match (answer.ending, answer.why.as_deref()) {
            (Ending::Complete, _) => return,
            (Ending::Stopped, _) => "You stopped this answer.".to_string(),
            (Ending::Left, _) => "You left the chat before this answer was finished.".to_string(),
            (Ending::Failed, Some(why)) => format!("This answer failed: {}", make_safe(why)),
            (Ending::Failed, None) => "This answer failed.".to_string(),
            (Ending::CutOff, _) => {
                "This answer was cut off when the program ended. /retry tries again.".to_string()
            }
            (Ending::Unanswered, _) if answer.text.trim().is_empty() => {
                "No answer to this was saved.".to_string()
            }
            (Ending::Unanswered, _) => return,
        };
        self.print(Block::Note, Line::dim(format!("  {ending}")), 2);
    }

    /// A part of an answer, laid out as when it arrived. Of a long one the
    /// end is shown, because that is where the chat goes on; the rest can be
    /// opened.
    fn wrote_before(&mut self, text: &str) {
        if text.trim().is_empty() {
            return;
        }
        let drawn_so_far = self.effects.len();
        self.answer_rows = 0;
        self.blanks = 0;
        for line in text.trim().lines() {
            self.answer_line(line);
        }
        self.flush_partial();
        self.answer_rows = 0;

        let (gap, rows) = self.take_drawn(drawn_so_far);
        self.print_as_drawn(&gap);
        let room = (self.height / 2).max(FEWEST_ROWS);
        if rows.len() <= room {
            self.print_as_drawn(&rows);
            return;
        }
        let above = rows.len() + 1 - room;
        let more = format!("… {} lines above · ctrl+o shows all", count(above as u64));
        self.print_as_drawn(&[Line::of(Tone::Brand, "● ").with(Tone::Dim, more)]);
        self.print_as_drawn(&rows[above..]);
        self.keep(Kept {
            title: Line::of(Tone::Brand, "● ").with(Tone::Strong, "The last answer"),
            rows,
            asked: None,
        });
    }

    /// Takes back what was printed from `start` on: the gap above it, if
    /// there is one, and the rest.
    fn take_drawn(&mut self, start: usize) -> (Vec<Line>, Vec<Line>) {
        let mut gap: Vec<Line> = self
            .effects
            .drain(start..)
            .filter_map(|effect| match effect {
                Effect::Print { line, .. } => Some(line),
                _ => None,
            })
            .collect();
        let blank = gap.iter().take_while(|line| is_blank(line)).count();
        let rows = gap.split_off(blank);
        (gap, rows)
    }

    fn print_as_drawn(&mut self, rows: &[Line]) {
        let rows = rows.iter().cloned();
        self.effects
            .extend(rows.map(|line| Effect::Print { line, hang: 0 }));
    }

    /// A call the person said no to, with the words they gave.
    fn declined_before(&mut self, tool: &Tool) {
        let Some(Refused::Declined { words }) = &tool.refused else {
            return;
        };
        let name = make_safe(&tool.name);
        let line = Line::dim(match words {
            Some(words) => format!("  You said no to {name}: {}", make_safe(words)),
            None => format!("  You said no to {name}."),
        });
        let hang = hang_of(&line);
        self.print(Block::Note, line, hang);
    }

    /// A call of an answer that was cut off. What it did still stands, so
    /// the person has to know of it before they try again.
    fn called_before(&mut self, tool: &Tool) {
        let became = match (&tool.result, tool.consent) {
            _ if tool.refused.is_some() => return,
            (Some(result), _) if result.success => "it ran",
            (Some(_), _) => "it failed",
            (None, Consent::Unanswered) => {
                "you had not answered yet, so it most likely did not run"
            }
            (None, _) => "it had begun and may have partly run",
        };
        let what = headline(&tool.arguments).text;
        let what = match &tool.arguments {
            Value::Null => String::new(),
            _ => format!(" {}", make_safe(&what)),
        };
        let line = Line::dim(format!("  {}{what} · {became}", make_safe(&tool.name)));
        self.print(Block::Note, line, 4);
    }

    fn ran_before(&mut self, ran: &Command) {
        self.show_message(&format!("{}{}", shell::MARK, ran.command));
        let printed = ran.printed.lines.len() + ran.printed.dropped;
        let printed = match printed {
            0 => "no output".to_string(),
            1 => "1 line of output".to_string(),
            more => format!("{} lines of output", count(more as u64)),
        };
        let line = Line::dim(format!("  {printed}"));
        self.print(Block::Shell, line, 2);
    }
}

fn is_blank(line: &Line) -> bool {
    line.text().trim().is_empty()
}

#[cfg(test)]
mod tests {
    use super::super::tests::{printed, screen};
    use super::*;
    use crate::messages::Message;
    use crate::session::note::Consent;
    use crate::session::row::{last_exchange, rows, Added, Row};

    fn reopened(rows: &[Row]) -> (Screen, Vec<String>) {
        let mut screen = screen();
        screen.reopened(&last_exchange(rows).expect("something was asked"));
        let shown = printed(&screen.take_effects());
        (screen, shown)
    }

    #[test]
    fn the_last_question_and_its_answer_are_drawn_as_when_they_were_new() {
        let said = [
            Message::user("one"),
            Message::assistant("first"),
            Message::user("two"),
            Message::assistant("It is **done**.\n\n- a\n- b"),
        ];

        let (_, shown) = reopened(&rows(&said, &[]));

        assert_eq!(
            shown,
            [
                "  2 earlier messages · /history lists them",
                "",
                "› two",
                "",
                "● It is done.",
                "",
                "  • a",
                "  • b",
            ]
        );
    }

    #[test]
    fn a_long_answer_shows_its_end_and_opens_whole() {
        let lines: Vec<_> = (1..=40).map(|n| format!("- item {n}")).collect();
        let said = [Message::user("list"), Message::assistant(lines.join("\n"))];

        let (screen, shown) = reopened(&rows(&said, &[]));

        // Half of the 24 rows, below the question and the gap.
        assert_eq!(shown.len(), 2 + 12, "{shown:#?}");
        assert_eq!(shown[2], "● … 29 lines above · ctrl+o shows all");
        assert_eq!(shown[3], "  • item 30");
        assert_eq!(shown.last().map(String::as_str), Some("  • item 40"));
        assert_eq!(screen.kept.len(), 1);
        assert_eq!(screen.kept[0].rows.len(), 40);
    }

    #[test]
    fn a_long_question_leaves_the_answer_in_sight() {
        let log = format!("why?\n{}\n{}", "x".repeat(200), "line\n".repeat(50));
        let said = [Message::user(log), Message::assistant("Because.")];

        let (screen, shown) = reopened(&rows(&said, &[]));

        // The second line fills four rows of its own.
        assert_eq!(shown[0], "› why?");
        assert_eq!(shown[4], "  … 51 more lines · ctrl+o shows all");
        assert_eq!(shown[5..], ["", "● Because."]);
        assert_eq!(screen.kept[0].rows.len(), 55);
    }

    #[test]
    fn how_the_turn_ended_and_the_words_of_a_no_are_said() {
        let mut no = Tool::new("1", "bash", serde_json::Value::Null, Consent::Declined);
        no.refused = Some(Refused::Declined {
            words: Some("use\x1b[2J make".to_string()),
        });
        let mut answer = Answer::complete("Let me see. Fine.");
        answer.ending = Ending::Stopped;
        answer.tools = [no].into();
        answer.added = [Added::new(Question::new("hurry"), 11)].into();
        let turn = [
            Row::new(What::Question(Question::new("build it"))),
            Row::new(What::Answer(answer.into())),
        ];

        let (_, shown) = reopened(&turn);

        let shown: Vec<_> = shown.iter().filter(|row| !row.is_empty()).collect();
        assert_eq!(
            shown[..4],
            ["› build it", "● Let me see.", "› hurry", "● Fine."]
        );
        assert!(
            shown[4].starts_with("  You said no to bash: use"),
            "{shown:?}"
        );
        assert!(!shown[4].contains('\x1b'));
        assert_eq!(shown[5], "  You stopped this answer.");
    }

    #[test]
    fn an_answer_that_the_token_limit_ended_still_says_so() {
        let mut answer = Answer::complete("The three parts are the");
        answer.cut_at_limit = true;
        let turn = [
            Row::new(What::Question(Question::new("name them"))),
            Row::new(What::Answer(answer.into())),
        ];

        let (_, shown) = reopened(&turn);

        let shown: Vec<_> = shown.iter().filter(|row| !row.is_empty()).collect();
        assert_eq!(shown[2].trim(), CUT_OFF_IN_CHAT);
    }

    #[test]
    fn a_question_without_an_answer_and_a_command_since_are_shown() {
        let ran = Command::new(
            "ls",
            crate::session::row::Printed::default(),
            shell::Ending::Exited(Some(0)),
        );
        let mut all = rows(&[Message::user("hi")], &[]).to_vec();
        all.push(Row::new(What::Command(ran)));

        let (_, shown) = reopened(&all);

        let shown: Vec<_> = shown.iter().filter(|row| !row.is_empty()).collect();
        assert_eq!(
            shown,
            [
                "› hi",
                "  No answer to this was saved.",
                "! ls",
                "  no output"
            ]
        );
    }
}
