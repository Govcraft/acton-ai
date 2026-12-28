//! An answer on a terminal while the model writes it.

use crate::session::row::Answer;
use crate::session::view::RunningTurn;
use std::io::{self, Write};

/// Writes an answer piece by piece as it arrives. What the model wrote
/// before it called a tool is a paragraph of its own.
pub(super) struct Arriving<W> {
    to: W,
    /// What is written so far, without the breaks put into it.
    shown: String,
    /// Where the last break was put, in bytes of `shown`.
    broken_at: usize,
}

impl<W: Write> Arriving<W> {
    pub(super) fn on(to: W) -> Self {
        Self {
            to,
            shown: String::new(),
            broken_at: 0,
        }
    }

    /// Writes what `turn` has that is not written yet.
    pub(super) fn show(&mut self, turn: &RunningTurn) -> io::Result<()> {
        self.go_on(&turn.text, turn.tools.iter().map(|tool| tool.at))
    }

    /// Writes the rest of `answer`, and ends its line.
    pub(super) fn end(&mut self, answer: &Answer) -> io::Result<()> {
        if !answer.text.starts_with(&self.shown) {
            // Another text than the one that arrived is written whole.
            self.end_line()?;
            self.shown.clear();
            self.broken_at = 0;
        }
        self.go_on(&answer.text, answer.tools.iter().map(|tool| tool.at))?;
        writeln!(self.to)?;
        self.to.flush()
    }

    /// Ends the line of an answer that does not go on, for the next word on
    /// the terminal to begin its own.
    pub(super) fn end_line(&mut self) -> io::Result<()> {
        if !self.shown.is_empty() && !self.shown.ends_with('\n') {
            writeln!(self.to)?;
            self.to.flush()?;
        }
        Ok(())
    }

    fn go_on(&mut self, text: &str, calls: impl Iterator<Item = usize>) -> io::Result<()> {
        let from = self.shown.len();
        if text.len() <= from {
            return Ok(());
        }
        for at in calls.filter(|at| *at >= from && *at < text.len()) {
            self.write(text, at)?;
            if at > self.broken_at {
                let ends = self.shown.bytes().rev().take_while(|b| *b == b'\n').count();
                self.to.write_all(&b"\n\n"[ends.min(2)..])?;
                self.broken_at = at;
            }
        }
        self.write(text, text.len())?;
        self.to.flush()
    }

    fn write(&mut self, text: &str, to: usize) -> io::Result<()> {
        if let Some(new) = text.get(self.shown.len()..to) {
            self.to.write_all(new.as_bytes())?;
            self.shown.push_str(new);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What is on the terminal after each of `steps`, a text with where in
    /// it tools were called.
    fn after(steps: &[(&str, &[usize])]) -> Vec<String> {
        let mut arriving = Arriving::on(Vec::new());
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
        let mut arriving = Arriving::on(Vec::new());
        arriving.end(&answer("It is 42.")).expect("it is written");
        assert_eq!(arriving.to, b"It is 42.\n");

        let mut arriving = Arriving::on(Vec::new());
        arriving
            .go_on("It is", std::iter::empty())
            .expect("written");
        arriving.end(&answer("No.")).expect("it is written");
        assert_eq!(arriving.to, b"It is\nNo.\n");
    }
}
