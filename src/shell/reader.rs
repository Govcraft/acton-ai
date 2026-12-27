//! Reads what a command writes, as the bytes arrive, into lines.

use super::output::{Look, OutputLine};

/// How long a line may grow before the part of it a carriage return has
/// written over is let go, as a progress bar's is.
const FOLD_AT: usize = 4 * 1024;

/// How long a line may be before it is shown as it stands.
const LINE_MAX: usize = 16 * 1024;

/// What a program writes to take the whole screen for itself, as an editor
/// or a pager does: the requests for the terminal's other screen.
const TAKEOVERS: [&[u8]; 3] = [b"\x1b[?1049h", b"\x1b[?1047h", b"\x1b[?47h"];

/// Notices a program asking for the whole screen, wherever in what it
/// writes the request falls.
#[derive(Debug, Default)]
pub(super) struct Takeover {
    /// The end of what was seen last, which may be the start of a request.
    carried: Vec<u8>,
}

impl Takeover {
    pub(super) fn seen_in(&mut self, bytes: &[u8]) -> bool {
        let mut window = std::mem::take(&mut self.carried);
        window.extend_from_slice(bytes);
        let seen = TAKEOVERS
            .iter()
            .any(|request| window.windows(request.len()).any(|part| part == *request));
        let longest = TAKEOVERS.iter().map(|request| request.len()).max();
        let keep = window
            .len()
            .saturating_sub(longest.unwrap_or(1).saturating_sub(1));
        self.carried = window.split_off(keep);
        seen
    }
}

/// A line with what it struck over itself turned into the looks that
/// stands for.
///
/// `man` and its kin write for a printer: a letter, a backspace and the
/// same letter again is bold, and an underscore, a backspace and a letter
/// is underlined. Read without the backspaces those come out as doubled
/// letters. Here each pair becomes one letter in bold or underlined, which
/// the model is given as the plain letter. Any other letter written over
/// another takes its place.
fn overstruck(line: &str) -> std::borrow::Cow<'_, str> {
    const BACK: char = '\u{8}';
    if !line.contains(BACK) {
        return std::borrow::Cow::Borrowed(line);
    }
    #[derive(Clone, Copy, PartialEq)]
    enum Look {
        Plain,
        Bold,
        Under,
    }
    let mut cells: Vec<(char, Look)> = Vec::new();
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c != BACK {
            cells.push((c, Look::Plain));
            continue;
        }
        // A backspace with nothing before or after it moves nothing.
        if cells.is_empty() {
            continue;
        }
        let Some(over) = chars.next_if(|&next| next != BACK) else {
            continue;
        };
        let Some(under) = cells.pop() else { continue };
        cells.push(match (under.0, over) {
            (was, now) if was == now => (now, Look::Bold),
            ('_', now) => (now, Look::Under),
            (was, '_') => (was, Look::Under),
            (_, now) => (now, under.1),
        });
    }
    let mut out = String::with_capacity(line.len());
    let mut look = Look::Plain;
    for (c, wanted) in cells {
        if wanted != look {
            out.push_str(match look {
                Look::Bold => "\u{1b}[22m",
                Look::Under => "\u{1b}[24m",
                Look::Plain => "",
            });
            out.push_str(match wanted {
                Look::Bold => "\u{1b}[1m",
                Look::Under => "\u{1b}[4m",
                Look::Plain => "",
            });
            look = wanted;
        }
        out.push(c);
    }
    out.push_str(match look {
        Look::Bold => "\u{1b}[22m",
        Look::Under => "\u{1b}[24m",
        Look::Plain => "",
    });
    std::borrow::Cow::Owned(out)
}

/// Turns what a command writes into lines, as the bytes arrive.
#[derive(Debug, Default)]
pub(super) struct Reader {
    /// The start of a character whose other bytes have not arrived.
    undecoded: Vec<u8>,
    /// The line being written, as the command wrote it.
    partial: String,
    /// The look the command had turned on when that line began.
    shown: Look,
    /// The line being written had grown too long, and its start was given
    /// out already.
    mid_line: bool,
}

impl Reader {
    /// Whether the last line given out goes on, because it was too long to
    /// wait for its end.
    pub(super) const fn is_mid_line(&self) -> bool {
        self.mid_line
    }

    /// Takes in more of the output. Returns the lines that ended, and the
    /// line still being written as it stands.
    pub(super) fn read(&mut self, bytes: &[u8]) -> (Vec<OutputLine>, Option<OutputLine>) {
        self.undecoded.extend_from_slice(bytes);
        self.decode();
        let mut lines = Vec::new();
        while let Some(end) = self.partial.find('\n') {
            let line: String = self.partial.drain(..=end).collect();
            self.mid_line = false;
            lines.push(self.shown.line(&overstruck(line.trim_end_matches('\n'))));
        }
        // A progress bar rewrites one line for as long as it runs. What a
        // carriage return has written over can go, once the look it left
        // on is taken note of.
        if self.partial.len() > FOLD_AT {
            if let Some(at) = self.partial.rfind('\r') {
                let over: String = self.partial.drain(..=at).collect();
                self.shown.line(&over);
            }
        }
        if self.partial.len() > LINE_MAX {
            let line = std::mem::take(&mut self.partial);
            self.mid_line = true;
            lines.push(self.shown.line(&overstruck(&line)));
        }
        (lines, self.preview())
    }

    /// The line that never ended, now that the command has.
    pub(super) fn finish(&mut self) -> Option<OutputLine> {
        if !self.undecoded.is_empty() {
            self.partial
                .push_str(&String::from_utf8_lossy(&self.undecoded));
            self.undecoded.clear();
        }
        let partial = std::mem::take(&mut self.partial);
        let line = self.shown.line(&overstruck(&partial));
        (!line.text().is_empty()).then_some(line)
    }

    fn preview(&self) -> Option<OutputLine> {
        let line = self.shown.clone().line(&overstruck(&self.partial));
        (!line.text().trim().is_empty()).then_some(line)
    }

    /// Moves what is text from `undecoded` to `partial`. Bytes that are not
    /// text are shown as such; the start of a character stays until the
    /// rest of it arrives.
    fn decode(&mut self) {
        let mut bytes = std::mem::take(&mut self.undecoded);
        let mut from = 0;
        while from < bytes.len() {
            match std::str::from_utf8(&bytes[from..]) {
                Ok(text) => {
                    self.partial.push_str(text);
                    from = bytes.len();
                }
                Err(error) => {
                    let valid = from + error.valid_up_to();
                    self.partial
                        .push_str(&String::from_utf8_lossy(&bytes[from..valid]));
                    match error.error_len() {
                        Some(bad) => {
                            self.partial.push(char::REPLACEMENT_CHARACTER);
                            from = valid + bad;
                        }
                        None => {
                            self.undecoded = bytes.split_off(valid);
                            return;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::output::{Color, Paint};
    use super::*;

    fn texts(lines: &[OutputLine]) -> Vec<String> {
        lines.iter().map(OutputLine::text).collect()
    }

    #[test]
    fn lines_end_where_the_command_ended_them_however_the_bytes_arrive() {
        let mut reader = Reader::default();
        let (lines, partial) = reader.read(b"one\ntw");
        assert_eq!(texts(&lines), ["one"]);
        assert_eq!(partial.map(|line| line.text()).as_deref(), Some("tw"));

        let (lines, partial) = reader.read(b"o\r\nthree");
        assert_eq!(texts(&lines), ["two"]);
        assert_eq!(partial.map(|line| line.text()).as_deref(), Some("three"));
        assert_eq!(
            reader.finish().map(|line| line.text()).as_deref(),
            Some("three")
        );
        assert_eq!(reader.finish(), None);
    }

    #[test]
    fn a_character_cut_in_two_by_a_read_is_one_character() {
        let mut reader = Reader::default();
        let bytes = "naïve ✓\n".as_bytes();
        let (first, _) = reader.read(&bytes[..3]);
        assert!(first.is_empty());
        let (rest, _) = reader.read(&bytes[3..]);
        assert_eq!(texts(&rest), ["naïve ✓"]);
        // Bytes that are no text at all are shown as such, not kept back.
        let (lines, _) = reader.read(b"a\xffb\n");
        assert_eq!(texts(&lines), ["a\u{fffd}b"]);
    }

    #[test]
    fn a_colour_turned_on_in_one_read_holds_in_the_next() {
        let mut reader = Reader::default();
        let (lines, _) = reader.read(b"\x1b[31mred\nstill red\n\x1b[0mplain\n");
        assert_eq!(texts(&lines), ["red", "still red", "plain"]);
        assert_eq!(lines[0].spans[0].paint.ink, Some(Color::Indexed(1)));
        assert_eq!(lines[1].spans[0].paint.ink, Some(Color::Indexed(1)));
        assert_eq!(lines[2].spans[0].paint, Paint::default());
    }

    #[test]
    fn a_progress_bar_shows_as_its_latest_state_and_does_not_grow() {
        let mut reader = Reader::default();
        let mut partial = None;
        for percent in 0..2_000 {
            (_, partial) = reader.read(format!("\rworking {percent}").as_bytes());
        }
        assert_eq!(
            partial.map(|line| line.text()).as_deref(),
            Some("working 1999")
        );
        assert!(
            reader.partial.len() <= FOLD_AT + 32,
            "{}",
            reader.partial.len()
        );
        let (lines, _) = reader.read(b"\rdone\n");
        assert_eq!(texts(&lines), ["done"]);
    }

    #[test]
    fn a_line_that_never_ends_is_shown_in_parts() {
        let mut reader = Reader::default();
        let (lines, _) = reader.read(&vec![b'x'; LINE_MAX + 1]);
        assert_eq!(lines.len(), 1);
        assert!(reader.partial.is_empty());
    }

    #[test]
    fn a_request_for_the_whole_screen_is_seen_across_two_reads() {
        let mut takeover = Takeover::default();
        assert!(!takeover.seen_in(b"plain \x1b[31mred\x1b[0m"));
        assert!(!takeover.seen_in(b"text \x1b[?10"));
        assert!(takeover.seen_in(b"49h\x1b[H"));
        assert!(Takeover::default().seen_in(b"\x1b[?47h"));
        // Hiding the cursor is not taking the screen.
        assert!(!Takeover::default().seen_in(b"\x1b[?25l"));
    }

    #[test]
    fn letters_struck_over_themselves_are_bold_and_read_once() {
        let mut reader = Reader::default();
        // As `man` writes a heading, an option and a word in a sentence.
        let (lines, _) = reader.read(
            b"S\x08SE\x08EE\x08E A\x08AL\x08LS\x08SO\x08O\n  _\x08f_\x08i_\x08l_\x08e plain a\x08b\n",
        );
        assert_eq!(lines[0].text(), "SEE ALSO");
        assert!(lines[0]
            .spans
            .iter()
            .all(|span| span.text.trim().is_empty() || span.paint.bold));
        assert_eq!(lines[1].text(), "  file plain b");
        assert!(lines[1]
            .spans
            .iter()
            .any(|span| span.text == "file" && span.paint.underline));
        // The look ends with the letters it was for.
        let (lines, _) = reader.read(b"after\n");
        assert_eq!(lines[0], OutputLine::plain("after"));
        // A stray backspace is nothing.
        assert_eq!(overstruck("\u{8}a\u{8}"), "a");
    }
}
