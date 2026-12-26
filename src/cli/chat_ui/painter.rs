//! Draws the chat screen on a terminal.
//!
//! The terminal's scrollback is left to the terminal: a finished line is
//! written once and never touched again, so it scrolls, selects and stays
//! after the chat exits like any other program's output. Only the last few
//! rows are redrawn: the painter remembers how many of them it drew and
//! where it left the cursor, climbs back to the first, clears from there
//! down, and writes them again.
//!
//! Those rows sit on the last rows of the window from the first moment,
//! and the conversation ends right above them. When the chat starts, the
//! text already on the terminal is moved down to meet them, so the empty
//! part of the window is above it and not between it and the box.
//!
//! To do that the painter counts how many rows there are from the next
//! line of output to the bottom of the window. It is told once, at the
//! start, and keeps the count from what it writes. Every move it makes
//! after the first is relative to the cursor, so a count that a resize has
//! made wrong costs a blank row or a box that floats for a moment, never a
//! line of output.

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

/// Goes to the terminal's other screen, the one a pager draws on, and
/// back. The terminal keeps the first screen and its cursor as they were.
///
/// On the way in the terminal is also asked to send the mouse wheel as the
/// arrow keys while the other screen is up, so that the wheel scrolls what
/// is shown there. Most terminals do that without being asked. It is not
/// asked to stop on the way out: where it is the terminal's own habit,
/// stopping it would take it from every pager run after the chat.
const OTHER_SCREEN: &str = "\x1b[?1049h\x1b[?1007h\x1b[?25l";
const FIRST_SCREEN: &str = "\x1b[?1049l";

/// Writes the scrollback and the rows below it.
#[derive(Debug)]
pub(crate) struct Painter<W: Write> {
    out: W,
    colors: bool,
    /// Whether the product's violet can be shown as itself.
    violet: bool,
    width: usize,
    height: usize,
    /// How many rows there are from the row the next line of output goes
    /// on to the last row of the window, both counted.
    below: usize,
    /// What is written on the next [`flush`](Self::flush).
    pending: String,
    /// Whether the text on the terminal has been moved down to meet the
    /// rows at the bottom, which is done once.
    met: bool,
    /// How many blank rows were left between the output and the rows
    /// drawn at the bottom.
    gap: usize,
    /// How wide each of the rows now on the terminal was drawn.
    drawn: Vec<usize>,
    /// Which of those rows the cursor is on, and the column.
    resting: (usize, usize),
    /// The rows as last drawn, to leave the terminal alone when nothing
    /// changed.
    last: Option<Frame>,
    /// The rows now covering the window on the terminal's other screen,
    /// when something is.
    cover: Option<Vec<Line>>,
}

impl<W: Write> Painter<W> {
    /// A painter for a window `width` by `height`, whose cursor is at the
    /// start of a row with `below` rows from there to the last one.
    pub(crate) fn new(out: W, (width, height): (usize, usize), below: usize, colors: bool) -> Self {
        let height = height.max(1);
        Self {
            out,
            colors,
            violet: false,
            width: width.max(1),
            height,
            below: below.clamp(1, height),
            pending: String::new(),
            met: false,
            gap: 0,
            drawn: Vec::new(),
            resting: (0, 0),
            last: None,
            cover: None,
        }
    }

    /// The terminal changed size. The rows on it may have been wrapped
    /// again by the terminal, which [`erase`](Self::erase) allows for.
    ///
    /// Where the text now sits in the window is the terminal's choice: one
    /// adds or removes rows at the bottom, another at the top. `cursor_row`
    /// is the row the terminal says its cursor is on, counted from 0, and
    /// settles it. Without it the count is kept as it was, which is right
    /// for a terminal that keeps its text at the bottom of the window; on
    /// another the rows float above the last row until output has moved
    /// them down.
    pub(crate) fn resized(&mut self, width: usize, height: usize, cursor_row: Option<usize>) {
        // While the window is covered, the cursor asked about is the other
        // screen's, and says nothing of where the chat's text sits.
        let cursor_row = cursor_row.filter(|_| self.cover.is_none());
        let (width, height) = (width.max(1), height.max(1));
        if (width, height) == (self.width, self.height) {
            return;
        }
        self.width = width;
        self.height = height;
        self.last = None;
        self.below = match cursor_row {
            // The cursor rests in the rows drawn here, a known number of
            // rows under where the next line of output goes.
            Some(row) => height.saturating_sub(row.saturating_sub(self.rows_up())),
            None => self.below,
        }
        .clamp(1, height);
    }

    /// How many rows the cursor is below the row the next line of output
    /// goes on.
    fn rows_up(&self) -> usize {
        // A terminal that was made narrower has wrapped the rows it was
        // showing, so each may now take more than one.
        let taken = |drawn: usize| drawn.max(1).div_ceil(self.width);
        let (row, column) = self.resting;
        let above: usize = self.drawn.iter().take(row).map(|w| taken(*w)).sum();
        self.gap + above + column / self.width
    }

    /// Adds a line to the scrollback, above the rows at the bottom. Rows
    /// after the first are indented by `hang` columns.
    pub(crate) fn print(&mut self, line: &Line, hang: usize) {
        self.erase();
        if line.is_address() {
            // Written in one piece. The terminal breaks it at its edge and
            // knows that the rows are one line.
            self.styled(line);
            self.pending.push_str("\r\n");
            let rows = line.width().div_ceil(self.width.max(1)).max(1);
            self.below = self.below.saturating_sub(rows).max(1);
            return;
        }
        for row in line.wrap_with_indent(self.width.saturating_sub(1).max(1), hang) {
            self.styled(&row);
            self.pending.push_str("\r\n");
            // On the last row the terminal scrolls, and the next line is
            // on the last row again.
            self.below = self.below.saturating_sub(1).max(1);
        }
    }

    /// Draws the rows at the bottom, unless they are on the terminal
    /// already.
    pub(crate) fn paint(&mut self, frame: &Frame) {
        // Under a cover nobody sees the rows, and they are drawn once when
        // it comes off.
        if self.cover.is_some() {
            return;
        }
        if !self.drawn.is_empty() && self.last.as_ref() == Some(frame) {
            return;
        }
        self.erase();
        if !std::mem::replace(&mut self.met, true) {
            // The rows under the cursor are empty. The text above them is
            // moved down by as many as the rows here do not need, and the
            // cursor goes with it.
            let spare = self.below.saturating_sub(frame.rows.len());
            if spare > 0 {
                self.pending
                    .push_str(&format!("\x1b[{spare}T\x1b[{spare}B"));
                self.below -= spare;
            }
        }
        // Down to where the rows end on the window's last row. They do not
        // always begin where the output ends: after they have become
        // fewer, or the window taller, blank rows are left between until
        // output fills them. With more rows than there is room for, the
        // terminal scrolls as they are written.
        self.below = self.below.max(frame.rows.len());
        self.gap = self.below - frame.rows.len();
        self.pending.push_str(&"\r\n".repeat(self.gap));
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
    /// where the next line of output goes.
    pub(crate) fn erase(&mut self) {
        if self.drawn.is_empty() {
            return;
        }
        let up = self.rows_up();
        self.pending.push_str(HIDE_CURSOR);
        self.pending.push('\r');
        if up > 0 {
            self.pending.push_str(&format!("\x1b[{up}A"));
        }
        self.pending.push_str("\x1b[J");
        self.gap = 0;
        self.drawn.clear();
        self.resting = (0, 0);
    }

    /// Covers the whole window with `rows`, on the terminal's other screen.
    /// The chat's lines and the rows at the bottom stay as they are under
    /// it. What is printed while the window is covered is written when it
    /// is [uncovered](Self::uncover).
    pub(crate) fn cover(&mut self, rows: &[Line]) {
        if self.cover.as_deref() == Some(rows) {
            return;
        }
        let mut text = String::new();
        if self.cover.is_none() {
            // The rows at the bottom come off first. A window resized
            // while it is covered comes back with its text moved, and rows
            // left on it could not be found again to be taken off.
            self.erase();
            self.flush();
            text.push_str(OTHER_SCREEN);
        }
        text.push_str("\x1b[H");
        for (index, row) in rows.iter().enumerate() {
            if index > 0 {
                text.push_str("\r\n");
            }
            styled_into(&mut text, row, self.colors, self.violet);
            text.push_str("\x1b[K");
        }
        text.push_str("\x1b[J");
        self.cover = Some(rows.to_vec());
        // As in `flush`: a terminal that has gone away cannot be told.
        let _ = write!(self.out, "{BEGIN_UPDATE}{text}{END_UPDATE}");
        let _ = self.out.flush();
    }

    /// Gives the window back to the chat, as it was when it was covered.
    pub(crate) fn uncover(&mut self) {
        if self.cover.take().is_some() {
            let _ = write!(self.out, "{FIRST_SCREEN}");
            let _ = self.out.flush();
        }
    }

    /// Leaves the terminal as another program expects to find it: the rows
    /// at the bottom gone and the cursor showing.
    pub(crate) fn close(&mut self) {
        self.uncover();
        self.erase();
        self.pending.push_str(SHOW_CURSOR);
        self.last = None;
    }

    /// Sends a code that draws nothing and leaves the cursor where it is,
    /// such as the bell or the window's title. It does not wait for what
    /// is drawn, so it arrives also while something covers the window.
    pub(crate) fn send_code(&mut self, code: &str) {
        let _ = self.out.write_all(code.as_bytes());
        let _ = self.out.flush();
    }

    /// Sends what has been drawn since the last flush, as one change.
    pub(crate) fn flush(&mut self) {
        // What is pending is for the chat's own screen. Every move in it
        // is counted from where that screen's cursor was left, so it is
        // as right later as it is now.
        if self.pending.is_empty() || self.cover.is_some() {
            return;
        }
        let pending = std::mem::take(&mut self.pending);
        // A terminal that has gone away cannot be drawn on, and there is
        // nowhere to say so. The key reader ends the chat when it finds out.
        let _ = write!(self.out, "{BEGIN_UPDATE}{pending}{END_UPDATE}");
        let _ = self.out.flush();
    }

    fn styled(&mut self, line: &Line) {
        styled_into(&mut self.pending, line, self.colors, self.violet);
    }

    /// Says whether the terminal has the 256 colours the product's violet
    /// is one of. Without them the marks that carry it are cyan, one of
    /// the terminal's own sixteen.
    pub(crate) fn with_violet(mut self, violet: bool) -> Self {
        self.violet = violet;
        self
    }
}

/// Adds `line` to `out` as the terminal is to be sent it.
fn styled_into(out: &mut String, line: &Line, colors: bool, violet: bool) {
    for span in &line.0 {
        let codes = if colors {
            codes_of(span.tone, violet)
        } else {
            String::new()
        };
        if codes.is_empty() {
            out.push_str(&span.text);
            continue;
        }
        out.push_str("\x1b[");
        out.push_str(&codes);
        out.push('m');
        out.push_str(&span.text);
        out.push_str(RESET);
    }
}

/// Whether a terminal that names itself so shows 256 colours: `TERM` and
/// `COLORTERM` as the environment has them.
///
/// A terminal that has only sixteen may read the three numbers of a
/// 256-colour code as three codes of its own, one of which is blink, so
/// the answer is yes only where the terminal says so.
pub(crate) fn shows_256_colors(term: Option<&str>, colorterm: Option<&str>) -> bool {
    /// Terminals whose name does not say what all of them can do.
    const KNOWN: [&str; 7] = [
        "alacritty",
        "foot",
        "ghostty",
        "kitty",
        "wezterm",
        "contour",
        "rio",
    ];
    if colorterm.is_some_and(|value| !value.trim().is_empty()) {
        return true;
    }
    let term = term.unwrap_or_default().to_lowercase();
    term.contains("256color")
        || term.contains("direct")
        || KNOWN.iter().any(|name| term.contains(name))
}

/// [`shows_256_colors`] for the terminal this process is on.
pub(crate) fn terminal_shows_256_colors() -> bool {
    // Every console of a Windows that can run this program shows them, and
    // none of them sets TERM.
    cfg!(windows)
        || shows_256_colors(
            std::env::var("TERM").ok().as_deref(),
            std::env::var("COLORTERM").ok().as_deref(),
        )
}

/// The product's violet, the one colour that is not the terminal's own:
/// 256-colour 99, the same violet as the name in the banner.
const VIOLET: &str = "38;5;99";

/// The parameters of the escape sequence that gives a tone its look. Every
/// colour but one is one of the terminal's own sixteen, which the person's
/// theme has already made readable on their background. The one is the
/// product's violet, on the two marks that carry it, where the terminal
/// has it (`violet`). Only a command's own output can ask for another.
fn codes_of(tone: Tone, violet: bool) -> String {
    let fixed = match tone {
        Tone::Brand if violet => VIOLET,
        Tone::Brand => "36",
        Tone::Plain => "",
        Tone::Dim | Tone::Comment => "2",
        Tone::Strong => "1",
        Tone::Accent | Tone::Name => "36",
        Tone::Good | Tone::Quoted => "32",
        Tone::Bad => "31",
        Tone::Busy | Tone::Number => "33",
        Tone::Emph => "3",
        Tone::Link => "4",
        Tone::Title => "1;36",
        Tone::Keyword => "35",
        Tone::Shown(paint) => return paint.codes(),
    };
    fixed.to_string()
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
        /// An empty window.
        fn new(rows: u16, columns: u16) -> Self {
            Self::with_text(rows, columns, &[])
        }

        /// A window with lines of another program's output on it and the
        /// cursor under them, as a chat finds it when it starts.
        fn with_text(rows: u16, columns: u16, text: &[&str]) -> Self {
            let mut parser = vt100::Parser::new(rows, columns, 100);
            for line in text {
                parser.process(format!("{line}\r\n").as_bytes());
            }
            let (at, _) = parser.screen().cursor_position();
            Self {
                painter: Painter::new(
                    Vec::new(),
                    (usize::from(columns), usize::from(rows)),
                    usize::from(rows - at),
                    true,
                ),
                parser,
            }
        }

        fn show(&mut self) {
            self.painter.flush();
            let written = std::mem::take(&mut self.painter.out);
            self.parser.process(&written);
        }

        /// Every row of the window, top to bottom.
        fn rows(&self) -> Vec<String> {
            let (height, width) = self.parser.screen().size();
            self.parser
                .screen()
                .rows(0, width)
                .take(usize::from(height))
                .collect()
        }

        fn cursor(&self) -> (u16, u16) {
            self.parser.screen().cursor_position()
        }
    }

    /// `text` after `blank` empty rows.
    fn under(blank: usize, text: &[&str]) -> Vec<String> {
        std::iter::repeat_n(String::new(), blank)
            .chain(text.iter().map(|row| (*row).to_string()))
            .collect()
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

        assert_eq!(
            terminal.rows(),
            under(6, &["----", "> hello", "----", "status"])
        );
        assert_eq!(terminal.cursor(), (7, 7));
        assert!(!terminal.parser.screen().hide_cursor());
    }

    #[test]
    fn an_address_is_written_in_one_piece_for_the_terminal_to_wrap() {
        let mut terminal = Terminal::new(10, 20);
        let rows = ["----", "> ", "----"];
        terminal.painter.paint(&frame(&rows, Some((1, 2))));
        terminal.show();
        // 45 columns in a window of 20: three rows of one line.
        let address = format!("https://example.com/{}", "a".repeat(25));
        terminal.painter.print(&Line::plain("  Open this:"), 2);
        terminal.painter.print(&Line::of(Tone::Link, &address), 2);
        terminal.painter.paint(&frame(&rows, Some((1, 2))));
        terminal.show();

        assert_eq!(
            terminal.rows(),
            under(
                3,
                &[
                    "  Open this:",
                    &address[..20],
                    &address[20..40],
                    &address[40..],
                    "----",
                    "> ",
                    "----"
                ]
            )
        );
        // The terminal knows the three rows are one line, which is what
        // lets it be copied whole.
        let screen = terminal.parser.screen();
        assert!(screen.row_wrapped(4) && screen.row_wrapped(5));
        assert!(!screen.row_wrapped(6));
        assert_eq!(terminal.cursor(), (8, 2));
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

        assert_eq!(terminal.rows(), under(9, &["> hi"]));
        assert_eq!(terminal.cursor(), (9, 4));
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
            under(
                5,
                &[
                    "first answer line",
                    "second answer line",
                    "----",
                    "> ",
                    "status"
                ]
            )
        );
        assert_eq!(terminal.cursor(), (8, 2));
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
            under(7, &["● one two three", "  four five six", "> "])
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

        // The shell's prompt comes back right under what was said.
        assert_eq!(terminal.rows(), under(6, &["the answer", "", "", ""]));
        assert_eq!(terminal.cursor(), (7, 0));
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
        let mark = screen.cell(8, 0).expect("a cell");
        assert_eq!(mark.fgcolor(), vt100::Color::Idx(2));
        let after = screen.cell(8, 2).expect("a cell");
        assert_eq!(after.fgcolor(), vt100::Color::Default);
    }

    #[test]
    fn without_colours_nothing_but_text_and_movement_is_written() {
        let mut painter = Painter::new(Vec::new(), (40, 10), 10, false);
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

        // The terminal is made 20 columns wide and wraps the first row,
        // which pushes the top line out of the window.
        let mut narrow = vt100::Parser::new(10, 20, 100);
        narrow.process(
            b"\r\n\r\n\r\n\r\n\r\n\r\nkept\r\na row thirty columns wide.....\r\n> typed\r\nstatus\x1b[1A\r\x1b[7C",
        );
        terminal.parser = narrow;
        let at = usize::from(terminal.cursor().0);
        terminal.painter.resized(20, 10, Some(at));
        terminal
            .painter
            .paint(&frame(&["> typed", "status"], Some((0, 7))));
        terminal.show();

        assert_eq!(
            terminal.rows(),
            under(5, &["kept", "", "", "> typed", "status"])
        );
    }

    #[test]
    fn the_rows_start_at_the_bottom_and_the_text_on_the_terminal_meets_them() {
        let mut terminal = Terminal::with_text(10, 40, &["$ ls", "calc.py", "$ acton-ai chat"]);
        let bottom = frame(&["----", "> ", "status"], Some((1, 2)));
        terminal.painter.paint(&bottom);
        terminal.show();
        assert_eq!(
            terminal.rows(),
            under(
                4,
                &["$ ls", "calc.py", "$ acton-ai chat", "----", "> ", "status"]
            )
        );

        // Output goes on from where the text ended, and the rows stay put.
        terminal.painter.print(&Line::plain("hello"), 0);
        terminal.painter.paint(&bottom);
        terminal.show();
        assert_eq!(
            terminal.rows(),
            under(
                3,
                &[
                    "$ ls",
                    "calc.py",
                    "$ acton-ai chat",
                    "hello",
                    "----",
                    "> ",
                    "status"
                ]
            )
        );
        assert_eq!(terminal.cursor(), (8, 2));
    }

    #[test]
    fn a_full_terminal_scrolls_just_enough_to_make_room() {
        let text: Vec<String> = (0..9).map(|n| format!("old {n}")).collect();
        let text: Vec<&str> = text.iter().map(String::as_str).collect();
        let mut terminal = Terminal::with_text(10, 40, &text);
        terminal
            .painter
            .paint(&frame(&["----", "> ", "status"], Some((1, 2))));
        terminal.show();

        let rows = terminal.rows();
        assert_eq!(rows[..7], text[2..]);
        assert_eq!(rows[7..], ["----", "> ", "status"]);
        // The two lines that left the window are in the scrollback.
        terminal.parser.set_scrollback(2);
        assert_eq!(terminal.rows()[..2], ["old 0", "old 1"]);
    }

    #[test]
    fn rows_that_grow_and_shrink_keep_their_last_row_on_the_last_row() {
        let mut terminal = Terminal::new(10, 40);
        terminal.painter.print(&Line::plain("said"), 0);
        for rows in [
            &["----", "> ", "status"][..],
            &["queued", "| next", "", "----", "> ", "status"][..],
            &["> ", "status"][..],
        ] {
            terminal.painter.paint(&frame(rows, Some((0, 0))));
            terminal.show();
            let shown = terminal.rows();
            let first = 10 - rows.len();
            assert_eq!(shown[9], "status");
            assert_eq!(shown[first], rows[0]);
            // What was said is still there, with nothing but blank rows
            // between it and the rows at the bottom.
            let said = shown.iter().position(|row| row == "said").expect("said");
            assert!(shown[said + 1..first].iter().all(String::is_empty));
        }
    }

    #[test]
    fn a_taller_window_gets_the_rows_on_its_new_last_rows() {
        // A terminal that adds the new rows at the bottom.
        let mut terminal = Terminal::with_text(6, 40, &["one", "two"]);
        let bottom = frame(&["----", "> ", "status"], Some((1, 2)));
        terminal.painter.paint(&bottom);
        terminal.show();
        assert_eq!(
            terminal.rows(),
            under(1, &["one", "two", "----", "> ", "status"])
        );

        terminal.parser.set_size(9, 40);
        let at = usize::from(terminal.cursor().0);
        terminal.painter.resized(40, 9, Some(at));
        terminal.painter.paint(&bottom);
        terminal.show();
        assert_eq!(
            terminal.rows(),
            ["", "one", "two", "", "", "", "----", "> ", "status"]
        );
    }

    #[test]
    fn a_terminal_that_does_not_say_where_its_cursor_is_loses_nothing() {
        // The same, on a terminal that gives no answer: the rows stay under
        // the text until output moves them down.
        let mut terminal = Terminal::with_text(6, 40, &["one", "two"]);
        let bottom = frame(&["----", "> ", "status"], Some((1, 2)));
        terminal.painter.paint(&bottom);
        terminal.show();
        terminal.parser.set_size(9, 40);
        terminal.painter.resized(40, 9, None);
        terminal.painter.paint(&bottom);
        terminal.show();
        assert_eq!(
            terminal.rows(),
            ["", "one", "two", "----", "> ", "status", "", "", ""]
        );

        for line in ["three", "four", "five", "six"] {
            terminal.painter.print(&Line::plain(line), 0);
            terminal.painter.paint(&bottom);
            terminal.show();
        }
        assert_eq!(
            terminal.rows(),
            ["one", "two", "three", "four", "five", "six", "----", "> ", "status"]
        );
    }

    #[test]
    fn a_taller_window_that_brings_back_old_lines_keeps_them_all() {
        // A terminal that keeps the text at the bottom of a taller window
        // and brings lines back from the scrollback above it.
        let mut terminal = Terminal::with_text(6, 40, &["one", "two"]);
        let bottom = frame(&["----", "> ", "status"], Some((1, 2)));
        terminal.painter.paint(&bottom);
        terminal.show();
        let mut taller = vt100::Parser::new(9, 40, 100);
        taller.process(
            b"old a\r\nold b\r\nold c\r\n\r\none\r\ntwo\r\n----\r\n> \r\nstatus\x1b[1A\r\x1b[2C",
        );
        terminal.parser = taller;
        let at = usize::from(terminal.cursor().0);
        terminal.painter.resized(40, 9, Some(at));
        terminal.painter.paint(&bottom);
        terminal.show();

        // The lines that came back stay, and the rows are where they were:
        // on the last rows.
        assert_eq!(
            terminal.rows(),
            ["old a", "old b", "old c", "", "one", "two", "----", "> ", "status"]
        );
    }

    #[test]
    fn a_shorter_window_keeps_the_conversation_above_the_rows() {
        // A terminal that moves the top of its text out of a shorter
        // window, into the scrollback.
        let mut terminal = Terminal::with_text(9, 40, &["one", "two", "three"]);
        let bottom = frame(&["----", "> ", "status"], Some((1, 2)));
        terminal.painter.paint(&bottom);
        terminal.show();
        assert_eq!(
            terminal.rows(),
            under(3, &["one", "two", "three", "----", "> ", "status"])
        );

        let mut shorter = vt100::Parser::new(6, 40, 100);
        shorter.process(b"one\r\ntwo\r\nthree\r\n----\r\n> \r\nstatus\x1b[1A\r\x1b[2C");
        terminal.parser = shorter;
        let at = usize::from(terminal.cursor().0);
        terminal.painter.resized(40, 6, Some(at));
        terminal.painter.paint(&bottom);
        terminal.show();
        assert_eq!(
            terminal.rows(),
            ["one", "two", "three", "----", "> ", "status"]
        );
    }

    #[test]
    fn a_shorter_window_that_cuts_from_the_bottom_loses_no_output() {
        // A terminal that removes rows from the bottom of a shorter window
        // and scrolls only as far as keeps the cursor in it.
        let mut terminal = Terminal::with_text(9, 40, &["one", "two", "three"]);
        let bottom = frame(&["----", "> ", "status"], Some((1, 2)));
        terminal.painter.paint(&bottom);
        terminal.show();
        let mut shorter = vt100::Parser::new(6, 40, 100);
        shorter.process(b"\r\none\r\ntwo\r\nthree\r\n----\r\n> ");
        terminal.parser = shorter;
        let at = usize::from(terminal.cursor().0);
        terminal.painter.resized(40, 6, Some(at));
        terminal.painter.paint(&bottom);
        terminal.show();
        assert_eq!(
            terminal.rows(),
            ["one", "two", "three", "----", "> ", "status"]
        );
    }

    #[test]
    fn a_terminal_that_does_not_move_its_text_still_gets_the_rows_at_the_bottom() {
        // The request to move the text down is ignored: the text stays at
        // the top, and the rows are drawn on the last rows all the same.
        let mut terminal = Terminal::with_text(10, 40, &["$ acton-ai chat"]);
        let bottom = frame(&["----", "> ", "status"], Some((1, 2)));
        terminal.painter.paint(&bottom);
        terminal.painter.flush();
        let written = String::from_utf8(std::mem::take(&mut terminal.painter.out)).expect("text");
        terminal
            .parser
            .process(written.replace("\x1b[6T", "").as_bytes());
        assert_eq!(
            terminal.rows(),
            [
                "$ acton-ai chat",
                "",
                "",
                "",
                "",
                "",
                "",
                "----",
                "> ",
                "status"
            ]
        );
    }
    fn lines(rows: &[&str]) -> Vec<Line> {
        rows.iter().map(|row| Line::plain(*row)).collect()
    }

    #[test]
    fn a_cover_takes_the_whole_window_and_gives_it_back_as_it_was() {
        let mut terminal = Terminal::with_text(8, 30, &["$ acton-ai chat"]);
        terminal.painter.print(&Line::plain("an answer"), 0);
        let rows = frame(&["----", "> ", "----"], Some((1, 2)));
        terminal.painter.paint(&rows);
        terminal.show();
        let before = terminal.rows();
        let cursor = terminal.cursor();

        terminal
            .painter
            .cover(&lines(&["title", "output 1", "output 2", "keys"]));
        terminal.show();
        assert_eq!(
            terminal.rows(),
            ["title", "output 1", "output 2", "keys", "", "", "", ""]
        );
        // Scrolled: every row is written again, and shorter rows leave
        // nothing of the longer ones behind.
        terminal
            .painter
            .cover(&lines(&["title", "out 2", "", "keys"]));
        terminal.show();
        assert_eq!(
            terminal.rows(),
            ["title", "out 2", "", "keys", "", "", "", ""]
        );

        terminal.painter.uncover();
        terminal.painter.paint(&rows);
        terminal.show();
        assert_eq!(terminal.rows(), before);
        assert_eq!(terminal.cursor(), cursor);
    }

    #[test]
    fn what_is_printed_under_a_cover_is_there_when_it_comes_off() {
        let mut terminal = Terminal::new(8, 30);
        terminal.painter.print(&Line::plain("first"), 0);
        let rows = frame(&["----", "> ", "----"], Some((1, 2)));
        terminal.painter.paint(&rows);
        terminal.show();

        terminal.painter.cover(&lines(&["title", "output", "keys"]));
        terminal.show();
        // The turn goes on under the cover.
        terminal.painter.print(&Line::plain("second"), 0);
        terminal.painter.paint(&rows);
        terminal.painter.print(&Line::plain("third"), 0);
        terminal.painter.paint(&rows);
        terminal.show();
        assert_eq!(terminal.rows()[..3], ["title", "output", "keys"]);

        terminal.painter.uncover();
        terminal.painter.paint(&rows);
        terminal.show();
        assert_eq!(
            terminal.rows(),
            under(2, &["first", "second", "third", "----", "> ", "----"])
        );
    }

    #[test]
    fn closing_under_a_cover_leaves_the_first_screen_without_the_rows() {
        let mut terminal = Terminal::new(6, 30);
        terminal.painter.print(&Line::plain("an answer"), 0);
        terminal
            .painter
            .paint(&frame(&["----", "> ", "----"], Some((1, 2))));
        terminal.show();
        terminal.painter.cover(&lines(&["title", "output", "keys"]));
        terminal.show();
        terminal.painter.close();
        terminal.show();
        let rows = terminal.rows();
        assert!(rows.iter().any(|row| row == "an answer"), "{rows:?}");
        assert!(
            !rows.iter().any(|row| row == "----" || row == "title"),
            "{rows:?}"
        );
        assert!(!terminal.parser.screen().alternate_screen());
    }
    #[test]
    fn the_brand_marks_are_violet_where_the_terminal_has_it_and_cyan_where_not() {
        let mark = Line::of(Tone::Brand, "● ").with(Tone::Plain, "answer");
        let shown = |colors: bool, violet: bool| {
            let mut out = String::new();
            styled_into(&mut out, &mark, colors, violet);
            out
        };
        assert_eq!(shown(true, true), "\x1b[38;5;99m● \x1b[0manswer");
        assert_eq!(shown(true, false), "\x1b[36m● \x1b[0manswer");
        assert_eq!(shown(false, true), "● answer", "no colours means none");
        // Nothing else takes the violet: words stay on the terminal's own.
        for tone in [Tone::Accent, Tone::Title, Tone::Name, Tone::Link] {
            assert!(!codes_of(tone, true).contains("38;5"), "{tone:?}");
        }
    }

    #[test]
    fn a_terminal_is_asked_for_violet_only_when_it_says_it_has_256_colors() {
        assert!(shows_256_colors(Some("xterm-256color"), None));
        assert!(shows_256_colors(Some("tmux-256color"), None));
        assert!(shows_256_colors(Some("xterm-kitty"), None));
        assert!(shows_256_colors(Some("xterm"), Some("truecolor")));
        assert!(!shows_256_colors(Some("xterm"), None));
        assert!(!shows_256_colors(Some("xterm"), Some(" ")));
        assert!(!shows_256_colors(Some("linux"), None));
        assert!(!shows_256_colors(Some("vt100"), None));
        assert!(!shows_256_colors(None, None));
    }
}
