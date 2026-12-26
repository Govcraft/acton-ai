//! When a front end is sent what a command printed.

use super::output::OutputLine;

/// How many lines may wait for the front end before the command is read no
/// further.
pub(super) const WAITING_MOST: usize = 1_000;

/// What the front end is sent of a command's output, and when.
///
/// The front end is sent one batch at a time and says when it has shown it.
/// Lines that end meanwhile wait here, and while [`WAITING_MOST`] of them
/// do the command is not read.
#[derive(Debug, Default)]
pub(super) struct Pace {
    /// Lines that ended and the front end has not been sent.
    waiting: Vec<OutputLine>,
    /// The line the command is still writing, as it stands.
    partial: Option<OutputLine>,
    /// Whether the front end has yet to be sent what is held here.
    unsent: bool,
    /// Whether the front end has yet to say it showed what it was last sent.
    showing: bool,
    /// Whether the task that follows the command waits to read on.
    held: bool,
}

/// What to do after output arrived or the front end showed some.
#[derive(Debug, Default, PartialEq)]
pub(super) struct Step {
    /// What the front end is sent now.
    pub(super) send: Option<(Vec<OutputLine>, Option<OutputLine>)>,
    /// Whether the command may be read on.
    pub(super) read_on: bool,
}

impl Pace {
    /// The command printed `lines` and is writing `partial`.
    pub(super) fn printed(&mut self, lines: Vec<OutputLine>, partial: Option<OutputLine>) -> Step {
        self.waiting.extend(lines);
        self.partial = partial;
        self.unsent = true;
        self.held = true;
        self.step()
    }

    /// The front end has shown what it was last sent.
    pub(super) fn shown(&mut self) -> Step {
        self.showing = false;
        self.step()
    }

    fn step(&mut self) -> Step {
        let send = (self.unsent && !self.showing).then(|| {
            self.unsent = false;
            self.showing = true;
            (std::mem::take(&mut self.waiting), self.partial.clone())
        });
        let read_on = self.held && self.waiting.len() < WAITING_MOST;
        if read_on {
            self.held = false;
        }
        Step { send, read_on }
    }

    /// The lines the front end has not been sent, now that the command is
    /// over.
    pub(super) fn rest(&mut self) -> Vec<OutputLine> {
        std::mem::take(&mut self.waiting)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(count: usize) -> Vec<OutputLine> {
        (0..count)
            .map(|n| OutputLine::plain(format!("{n}")))
            .collect()
    }

    #[test]
    fn the_screen_is_sent_one_batch_at_a_time() {
        let mut pace = Pace::default();
        // The first goes straight on, and the command is read on.
        let step = pace.printed(lines(2), None);
        assert_eq!(step.send, Some((lines(2), None)));
        assert!(step.read_on);
        // What is printed before the front end has shown that waits.
        let step = pace.printed(lines(3), Some(OutputLine::plain("40%")));
        assert_eq!(step.send, None);
        assert!(step.read_on);
        let step = pace.printed(lines(1), Some(OutputLine::plain("80%")));
        assert_eq!(step.send, None);
        // Then it goes on together, with the line as it stands by now.
        let step = pace.shown();
        let mut waited = lines(3);
        waited.extend(lines(1));
        assert_eq!(step.send, Some((waited, Some(OutputLine::plain("80%")))));
        // Nothing new: nothing is sent, and nothing is owed.
        assert_eq!(pace.shown(), Step::default());
        assert!(pace.rest().is_empty());
    }

    #[test]
    fn a_line_being_written_is_shown_when_nothing_else_is_new() {
        let mut pace = Pace::default();
        pace.printed(lines(1), None);
        pace.shown();
        let step = pace.printed(Vec::new(), Some(OutputLine::plain("linking")));
        assert_eq!(
            step.send,
            Some((Vec::new(), Some(OutputLine::plain("linking"))))
        );
    }

    #[test]
    fn a_command_is_not_read_while_many_lines_wait_for_the_screen() {
        let mut pace = Pace::default();
        assert!(pace.printed(lines(10), None).read_on);
        // The front end is busy with those. A flood arrives behind them.
        let step = pace.printed(lines(WAITING_MOST), None);
        assert_eq!(step.send, None);
        assert!(!step.read_on, "the command waits to be read");
        // Once the front end has shown what it had, the flood goes to it and
        // the command is read again, once.
        let step = pace.shown();
        assert_eq!(step.send.map(|(lines, _)| lines.len()), Some(WAITING_MOST));
        assert!(step.read_on);
        // What waits when the command ends is not lost.
        assert_eq!(pace.printed(lines(4), None).send, None);
        assert_eq!(pace.rest().len(), 4);
        // The front end's word for the flood asks for no second read.
        assert!(!pace.shown().read_on);
    }
}
