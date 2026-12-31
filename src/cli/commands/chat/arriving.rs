//! An answer on a terminal while the model writes it.

use crate::cli::chat_ui::{ansi::Unstyled, STARTS_OVER};
use crate::session::row::Answer;
use crate::session::view::RunningTurn;
use std::io::{self, Write};

/// Writes an answer piece by piece as it arrives. What the model wrote
/// before it called a tool is a paragraph of its own. Instructions to the
/// terminal are left out, as in the open chat.
pub(in crate::cli) struct Arriving<W> {
    to: W,
    /// Where it is said that the answer starts over, which is not a part of
    /// it. `None` when nobody wants to hear it.
    aside: Option<Box<dyn Write + Send>>,
    /// What of the answer has been written, as the model wrote it.
    shown: String,
    /// Where in it the words of the last request begin, as far as is known.
    /// What stands before them stays.
    round_at: usize,
    /// Leaves out instructions to the terminal, also one that is split
    /// between two pieces.
    unstyled: Unstyled,
    /// Where the last break was put, in bytes of `shown`.
    broken_at: usize,
    /// How many line breaks the terminal's text ends with. Before the first
    /// text, as many as a new paragraph needs.
    breaks: usize,
}

impl<W: Write> Arriving<W> {
    /// The line breaks before a new paragraph.
    const PARAGRAPH: usize = 2;

    pub(in crate::cli) fn on(to: W, aside: Option<Box<dyn Write + Send>>) -> Self {
        Self {
            to,
            aside,
            shown: String::new(),
            round_at: 0,
            unstyled: Unstyled::default(),
            broken_at: 0,
            breaks: Self::PARAGRAPH,
        }
    }

    /// Writes what `turn` has that is not written yet.
    pub(in crate::cli) fn show(&mut self, turn: &RunningTurn) -> io::Result<()> {
        self.go_on(&turn.text, turn.tools.iter().map(|tool| tool.at))?;
        self.round_at = turn.round_at;
        Ok(())
    }

    /// Writes the rest of `answer`, and ends its line.
    pub(in crate::cli) fn end(&mut self, answer: &Answer) -> io::Result<()> {
        self.go_on(&answer.text, answer.tools.iter().map(|tool| tool.at))?;
        writeln!(self.to)?;
        self.to.flush()
    }

    /// Ends the line of an answer that does not go on, for the next word on
    /// the terminal to begin its own.
    pub(in crate::cli) fn end_line(&mut self) -> io::Result<()> {
        if self.breaks == 0 {
            self.put("\n")?;
            self.to.flush()?;
        }
        Ok(())
    }

    fn go_on(&mut self, text: &str, calls: impl Iterator<Item = usize>) -> io::Result<()> {
        if !text.starts_with(&self.shown) {
            // The answer began anew, as after a request that broke off. What
            // comes in its place is parted from it by an empty line.
            self.end_line()?;
            if let Some(aside) = &mut self.aside {
                writeln!(aside, "({STARTS_OVER})")?;
            }
            if self.breaks < Self::PARAGRAPH {
                self.put("\n")?;
                self.to.flush()?;
            }
            let stays = self.shown.get(..self.round_at);
            let stays = stays.filter(|before| text.starts_with(before));
            let stays = stays.map_or(0, str::len);
            self.shown.truncate(stays);
            self.unstyled.end();
            self.broken_at = self.broken_at.min(stays);
        }
        let from = self.shown.len();
        if text.len() == from {
            return Ok(());
        }
        for at in calls.filter(|at| *at >= from && *at < text.len()) {
            self.write(text, at)?;
            if at > self.broken_at {
                // An instruction the call cut short does not go on after it.
                self.unstyled.end();
                let missing = Self::PARAGRAPH.saturating_sub(self.breaks);
                self.put(&"\n".repeat(missing))?;
                self.broken_at = at;
            }
        }
        self.write(text, text.len())?;
        self.to.flush()
    }

    fn write(&mut self, text: &str, to: usize) -> io::Result<()> {
        if let Some(new) = text.get(self.shown.len()..to) {
            self.shown.push_str(new);
            let safe = self.unstyled.take(new);
            self.put(&safe)?;
        }
        Ok(())
    }

    /// Writes `text`, which holds nothing but text, to the terminal.
    fn put(&mut self, text: &str) -> io::Result<()> {
        self.to.write_all(text.as_bytes())?;
        let ends = text.bytes().rev().take_while(|b| *b == b'\n').count();
        self.breaks = if ends == text.len() {
            self.breaks + ends
        } else {
            ends
        };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What is on the terminal after each of `steps`, a text with where in
    /// it tools were called.
    fn after(steps: &[(&str, &[usize])]) -> Vec<String> {
        let mut arriving = Arriving::on(Vec::new(), None);
        let written = |arriving: &Arriving<Vec<u8>>| {
            String::from_utf8(arriving.to.clone()).expect("it is text")
        };
        let mut all = Vec::new();
        for (text, calls) in steps {
            let said = arriving.go_on(text, calls.iter().copied());
            said.expect("a list takes everything");
            all.push(written(&arriving));
        }
        all
    }

    #[test]
    fn only_what_is_new_is_written() {
        let steps: &[(&str, &[usize])] = &[("It", &[]), ("It is", &[]), ("It is 42.", &[])];
        assert_eq!(after(steps), ["It", "It is", "It is 42."]);
    }

    /// The break comes with the text behind the call, so that none is left
    /// at the end of an answer that a call ends.
    #[test]
    fn what_comes_after_a_tool_call_is_a_new_paragraph() {
        let steps: &[(&str, &[usize])] = &[
            ("I look.", &[]),
            ("I look.", &[7, 7]),
            ("I look.It", &[7, 7]),
            ("I look.It is 42.", &[7, 7]),
        ];
        assert_eq!(
            after(steps),
            [
                "I look.",
                "I look.",
                "I look.\n\nIt",
                "I look.\n\nIt is 42."
            ]
        );
        assert_eq!(after(&[("a\nb", &[0, 2])]), ["a\n\nb"]);
    }

    #[test]
    fn an_answer_that_did_not_arrive_in_pieces_is_written_whole() {
        let answer = |text: &str| Answer {
            text: text.into(),
            ..Answer::default()
        };
        let mut arriving = Arriving::on(Vec::new(), None);
        arriving.end(&answer("It is 42.")).expect("it is written");
        assert_eq!(arriving.to, b"It is 42.\n");

        let mut arriving = Arriving::on(Vec::new(), None);
        arriving
            .go_on("It is", std::iter::empty())
            .expect("written");
        arriving.end(&answer("No.")).expect("it is written");
        assert_eq!(arriving.to, b"It is\n\nNo.\n");
    }

    /// A request that breaks off is made again, and its answer begins anew.
    #[test]
    fn an_answer_that_begins_anew_is_a_new_paragraph() {
        let steps: &[(&str, &[usize])] = &[
            ("It is probably", &[]),
            ("The answer", &[]),
            ("The answer is 42.", &[]),
        ];
        assert_eq!(
            after(steps),
            [
                "It is probably",
                "It is probably\n\nThe answer",
                "It is probably\n\nThe answer is 42."
            ]
        );
        // Also when what there is of it so far is how the first one began.
        let steps: &[(&str, &[usize])] = &[("It is", &[]), ("It", &[]), ("It was", &[])];
        assert_eq!(after(steps), ["It is", "It is\n\nIt", "It is\n\nIt was"]);
    }

    /// What it wrote before it called its tools is not written twice.
    #[test]
    fn what_stands_before_the_request_that_broke_off_stays() {
        let mut arriving = Arriving::on(Vec::new(), None);
        for (text, round_at) in [
            ("I look.", 0),
            ("I look.The salt", 7),
            ("I look.", 7),
            ("I look.Elias", 7),
        ] {
            arriving.go_on(text, [7].into_iter()).expect("written");
            arriving.round_at = round_at;
        }
        let written = String::from_utf8(arriving.to).expect("it is text");
        assert_eq!(written, "I look.\n\nThe salt\n\nElias");
    }

    /// What a model read on a page can make it write to the terminal's
    /// clipboard, its title or the lines above.
    #[test]
    fn instructions_to_the_terminal_are_left_out() {
        let steps: &[(&str, &[usize])] = &[
            ("a\tb\n", &[]),
            ("a\tb\nc\u{1b}]52;c;aGk", &[]),
            ("a\tb\nc\u{1b}]52;c;aGk=\u{7}d\u{1b}", &[]),
            ("a\tb\nc\u{1b}]52;c;aGk=\u{7}d\u{1b}[2Je\u{8}\rf", &[]),
        ];
        assert_eq!(
            after(steps),
            ["a\tb\n", "a\tb\nc", "a\tb\ncd", "a\tb\ncdef"]
        );

        let mut arriving = Arriving::on(Vec::new(), None);
        let whole = Answer {
            text: "\u{1b}[31mIt is\u{1b}[0m 42.\u{1b}[".into(),
            ..Answer::default()
        };
        arriving.end(&whole).expect("it is written");
        assert_eq!(arriving.to, b"It is 42.\n");
    }
}
