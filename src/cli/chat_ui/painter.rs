//! Draws the chat screen on a terminal.
//!
//! The terminal's scrollback is left to the terminal: a finished line is
//! written once and never touched again, so it scrolls, selects and stays
//! after the chat exits like any other program's output. Only the last few
//! rows are redrawn: the painter remembers how many of them it drew and
//! where it left the cursor, climbs back to the first, clears from there
//! down, and writes them again.

use std::io::Write;

use super::screen::Frame;
use super::text::{Line, Tone};

const RESET: &str = "\x1b[0m";

/// Hides the cursor while rows are rewritten, so it is not seen jumping.
const HIDE_CURSOR: &str = "\x1b[?25l";
const SHOW_CURSOR: &str = "\x1b[?25h";

/// Asks the terminal to show everything between these as one change.
/// Terminals that do not know the request ignore it.
const BEGIN_UPDATE: &str = "\x1b[?2026h";
const END_UPDATE: &str = "\x1b[?2026l";

/// Writes the scrollback and the rows below it.
#[derive(Debug)]
pub(crate) struct Painter<W: Write> {
    out: W,
    colors: bool,
    width: usize,
    /// What is written on the next [`flush`](Self::flush).
    pending: String,
    /// How wide each of the rows now on the terminal was drawn.
    drawn: Vec<usize>,
    /// Which of those rows the cursor is on, and the column.
    resting: (usize, usize),
    /// The rows as last drawn, to leave the terminal alone when nothing
    /// changed.
    last: Option<Frame>,
}

impl<W: Write> Painter<W> {
    pub(crate) fn new(out: W, width: usize, colors: bool) -> Self {
        Self {
            out,
            colors,
            width: width.max(1),
            pending: String::new(),
            drawn: Vec::new(),
            resting: (0, 0),
            last: None,
        }
    }

    /// The terminal changed size. The rows on it may have been wrapped
    /// again by the terminal, which [`erase`](Self::erase) allows for.
    pub(crate) fn resized(&mut self, width: usize) {
        let width = width.max(1);
        if width != self.width {
            self.width = width;
            self.last = None;
        }
    }

    /// Adds a line to the scrollback, above the rows at the bottom. Rows
    /// after the first are indented by `hang` columns.
    pub(crate) fn print(&mut self, line: &Line, hang: usize) {
        self.erase();
        for row in line.wrap_with_indent(self.width.saturating_sub(1).max(1), hang) {
            self.styled(&row);
            self.pending.push_str("\r\n");
        }
    }

    /// Adds text that carries its own styling to the scrollback.
    pub(crate) fn print_raw(&mut self, text: &str) {
        self.erase();
        for row in text.trim_end_matches('\n').split('\n') {
            self.pending.push_str(row.trim_end_matches('\r'));
            self.pending.push_str(RESET);
            self.pending.push_str("\r\n");
        }
    }

    /// Draws the rows at the bottom, unless they are on the terminal
    /// already.
    pub(crate) fn paint(&mut self, frame: &Frame) {
        if !self.drawn.is_empty() && self.last.as_ref() == Some(frame) {
            return;
        }
        self.erase();
        for (index, row) in frame.rows.iter().enumerate() {
            if index > 0 {
                self.pending.push_str("\r\n");
            }
            self.styled(row);
        }
        self.drawn = frame.rows.iter().map(Line::width).collect();
        let last_row = frame.rows.len().saturating_sub(1);
        let (row, column) = frame.caret.unwrap_or((last_row, 0));
        let row = row.min(last_row);
        if last_row > row {
            self.pending.push_str(&format!("\x1b[{}A", last_row - row));
        }
        self.pending.push('\r');
        if column > 0 {
            self.pending.push_str(&format!("\x1b[{column}C"));
        }
        self.pending.push_str(if frame.caret.is_some() {
            SHOW_CURSOR
        } else {
            HIDE_CURSOR
        });
        self.resting = (row, column);
        self.last = Some(frame.clone());
    }

    /// Takes the rows at the bottom off the terminal, leaving the cursor
    /// where the first of them was.
    pub(crate) fn erase(&mut self) {
        if self.drawn.is_empty() {
            return;
        }
        // A terminal that was made narrower has wrapped the rows it was
        // showing, so each may now take more than one.
        let taken = |drawn: usize| drawn.max(1).div_ceil(self.width);
        let (row, column) = self.resting;
        let above: usize = self.drawn.iter().take(row).map(|w| taken(*w)).sum();
        let up = above + column / self.width;
        self.pending.push_str(HIDE_CURSOR);
        self.pending.push('\r');
        if up > 0 {
            self.pending.push_str(&format!("\x1b[{up}A"));
        }
        self.pending.push_str("\x1b[J");
        self.drawn.clear();
        self.resting = (0, 0);
    }

    /// Leaves the terminal as another program expects to find it: the rows
    /// at the bottom gone and the cursor showing.
    pub(crate) fn close(&mut self) {
        self.erase();
        self.pending.push_str(SHOW_CURSOR);
        self.last = None;
    }

    /// Sends what has been drawn since the last flush, as one change.
    pub(crate) fn flush(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut self.pending);
        // A terminal that has gone away cannot be drawn on, and there is
        // nowhere to say so. The key reader ends the chat when it finds out.
        let _ = write!(self.out, "{BEGIN_UPDATE}{pending}{END_UPDATE}");
        let _ = self.out.flush();
    }

    fn styled(&mut self, line: &Line) {
        for span in &line.0 {
            let code = match span.tone {
                _ if !self.colors => "",
                Tone::Plain => "",
                Tone::Dim => "\x1b[2m",
                Tone::Strong => "\x1b[1m",
                Tone::Accent => "\x1b[36m",
                Tone::Good => "\x1b[32m",
                Tone::Bad => "\x1b[31m",
                Tone::Busy => "\x1b[33m",
            };
            self.pending.push_str(code);
            self.pending.push_str(&span.text);
            if !code.is_empty() {
                self.pending.push_str(RESET);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A terminal of the given size showing everything a painter wrote.
    struct Terminal {
        painter: Painter<Vec<u8>>,
        parser: vt100::Parser,
    }

    impl Terminal {
        fn new(rows: u16, columns: u16) -> Self {
            Self {
                painter: Painter::new(Vec::new(), usize::from(columns), true),
                parser: vt100::Parser::new(rows, columns, 100),
            }
        }

        fn show(&mut self) {
            self.painter.flush();
            let written = std::mem::take(&mut self.painter.out);
            self.parser.process(&written);
        }

        fn rows(&self) -> Vec<String> {
            let text = self.parser.screen().contents();
            text.lines().map(str::to_string).collect()
        }

        fn cursor(&self) -> (u16, u16) {
            self.parser.screen().cursor_position()
        }
    }

    fn frame(rows: &[&str], caret: Option<(usize, usize)>) -> Frame {
        Frame {
            rows: rows.iter().map(|row| Line::plain(*row)).collect(),
            caret,
        }
    }

    #[test]
    fn the_rows_are_drawn_and_the_cursor_rests_in_the_box() {
        let mut terminal = Terminal::new(10, 40);
        terminal
            .painter
            .paint(&frame(&["----", "> hello", "----", "status"], Some((1, 7))));
        terminal.show();

        assert_eq!(terminal.rows(), ["----", "> hello", "----", "status"]);
        assert_eq!(terminal.cursor(), (1, 7));
        assert!(!terminal.parser.screen().hide_cursor());
    }

    #[test]
    fn redrawing_replaces_the_rows_and_leaves_nothing_behind() {
        let mut terminal = Terminal::new(10, 40);
        terminal.painter.paint(&frame(
            &["one", "two", "three", "> a long message"],
            Some((3, 16)),
        ));
        terminal.show();
        terminal.painter.paint(&frame(&["> hi"], Some((0, 4))));
        terminal.show();

        assert_eq!(terminal.rows(), ["> hi"]);
        assert_eq!(terminal.cursor(), (0, 4));
    }

    #[test]
    fn a_printed_line_goes_above_the_rows_and_stays_there() {
        let mut terminal = Terminal::new(10, 40);
        let bottom = frame(&["----", "> ", "status"], Some((1, 2)));
        terminal.painter.paint(&bottom);
        terminal.show();

        terminal.painter.print(&Line::plain("first answer line"), 0);
        terminal.painter.paint(&bottom);
        terminal.show();
        terminal
            .painter
            .print(&Line::plain("second answer line"), 0);
        terminal.painter.paint(&bottom);
        terminal.show();

        assert_eq!(
            terminal.rows(),
            [
                "first answer line",
                "second answer line",
                "----",
                "> ",
                "status"
            ]
        );
        assert_eq!(terminal.cursor(), (3, 2));
    }

    #[test]
    fn output_longer_than_the_terminal_scrolls_and_the_rows_stay_at_the_bottom() {
        let mut terminal = Terminal::new(6, 40);
        let bottom = frame(&["----", "> ", "status"], Some((1, 2)));
        terminal.painter.paint(&bottom);
        for number in 0..20 {
            terminal
                .painter
                .print(&Line::plain(format!("line {number}")), 0);
            terminal.painter.paint(&bottom);
            terminal.show();
        }

        assert_eq!(
            terminal.rows(),
            ["line 17", "line 18", "line 19", "----", "> ", "status"]
        );
        assert_eq!(terminal.cursor(), (4, 2));
    }

    #[test]
    fn a_long_printed_line_is_wrapped_with_its_indent() {
        let mut terminal = Terminal::new(10, 20);
        terminal
            .painter
            .print(&Line::plain("● one two three four five six"), 2);
        terminal.painter.paint(&frame(&["> "], Some((0, 2))));
        terminal.show();

        assert_eq!(
            terminal.rows(),
            ["● one two three", "  four five six", "> "]
        );
    }

    #[test]
    fn the_same_rows_are_not_written_twice() {
        let mut terminal = Terminal::new(10, 40);
        let bottom = frame(&["> hi", "status"], Some((0, 4)));
        terminal.painter.paint(&bottom);
        terminal.show();
        terminal.painter.paint(&bottom);
        assert!(terminal.painter.pending.is_empty());
    }

    #[test]
    fn with_no_caret_the_cursor_is_hidden() {
        let mut terminal = Terminal::new(10, 40);
        terminal
            .painter
            .paint(&frame(&["Allow bash?", "status"], None));
        terminal.show();
        assert!(terminal.parser.screen().hide_cursor());

        terminal
            .painter
            .paint(&frame(&["> ", "status"], Some((0, 2))));
        terminal.show();
        assert!(!terminal.parser.screen().hide_cursor());
    }

    #[test]
    fn closing_leaves_only_what_was_printed() {
        let mut terminal = Terminal::new(10, 40);
        terminal.painter.print(&Line::plain("the answer"), 0);
        terminal
            .painter
            .paint(&frame(&["----", "> half typed", "status"], Some((1, 12))));
        terminal.show();
        terminal.painter.close();
        terminal.show();

        assert_eq!(terminal.rows(), ["the answer"]);
        assert_eq!(terminal.cursor(), (1, 0));
        assert!(!terminal.parser.screen().hide_cursor());
    }

    #[test]
    fn styled_text_is_closed_before_the_next_row() {
        let mut terminal = Terminal::new(10, 40);
        let line = Line::of(Tone::Good, "✓").with(Tone::Plain, " done");
        terminal.painter.print(&line, 0);
        terminal.painter.paint(&frame(&["> "], Some((0, 2))));
        terminal.show();

        let screen = terminal.parser.screen();
        let mark = screen.cell(0, 0).expect("a cell");
        assert_eq!(mark.fgcolor(), vt100::Color::Idx(2));
        let after = screen.cell(0, 2).expect("a cell");
        assert_eq!(after.fgcolor(), vt100::Color::Default);
    }

    #[test]
    fn without_colours_nothing_but_text_and_movement_is_written() {
        let mut painter = Painter::new(Vec::new(), 40, false);
        painter.print(&Line::of(Tone::Bad, "✗ failed"), 0);
        painter.flush();
        let written = String::from_utf8(painter.out).expect("text");
        assert!(written.contains("✗ failed\r\n"));
        assert!(!written.contains("\x1b[31m"));
    }

    #[test]
    fn rows_wrapped_by_a_narrower_terminal_are_still_cleared() {
        let mut terminal = Terminal::new(10, 40);
        terminal.painter.print(&Line::plain("kept"), 0);
        terminal.painter.paint(&frame(
            &["a row thirty columns wide.....", "> typed", "status"],
            Some((1, 7)),
        ));
        terminal.show();

        // The terminal is made 20 columns wide and wraps the first row.
        terminal.parser.set_size(10, 20);
        let mut narrow = vt100::Parser::new(10, 20, 100);
        narrow.process(
            b"kept\r\na row thirty columns wide.....\r\n> typed\r\nstatus\x1b[1A\r\x1b[7C",
        );
        terminal.parser = narrow;
        terminal.painter.resized(20);
        terminal
            .painter
            .paint(&frame(&["> typed", "status"], Some((0, 7))));
        terminal.show();

        assert_eq!(terminal.rows(), ["kept", "> typed", "status"]);
    }
}
