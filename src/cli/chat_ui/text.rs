//! Styled text for the chat screen, and how it is cut to the terminal's
//! width.
//!
//! The screen keeps a few rows at the bottom of the terminal up to date. To
//! redraw them it has to know exactly how many rows its text takes, so text
//! is kept as spans with a tone, never as strings with escape codes in them,
//! and every row is cut to the width here, never by the terminal.

use unicode_width::UnicodeWidthChar;

/// What a piece of text is for. The painter turns it into colours, or into
/// nothing when colours are off.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum Tone {
    /// Body text.
    #[default]
    Plain,
    /// Secondary detail: hints, counts, rules.
    Dim,
    /// What the eye should land on in a line.
    Strong,
    /// Keys, names of commands and what a list is marked with.
    Accent,
    /// The product's own colour, on the prompt mark and the answer's dot
    /// and nowhere else: it is fixed, so it is never the colour of words,
    /// which the person's theme has to keep readable.
    Brand,
    /// Something finished well.
    Good,
    /// Something failed or was refused.
    Bad,
    /// Something is in progress or waiting for the person.
    Busy,
    /// Text the writer stressed lightly.
    Emph,
    /// Text that stands for an address.
    Link,
    /// A heading of the answer. The first two levels take the product's
    /// colour, so a long answer can be skimmed by its headings.
    Title,
    /// A word of a programming language's own, in a code block.
    Keyword,
    /// Text a program holds as data: a string in a code block.
    Quoted,
    /// A number or a named constant in a code block.
    Number,
    /// A note for the reader in a code block.
    Comment,
    /// The name of a type, of a function being called or of a setting.
    Name,
    /// Text a command printed, in the colours the command gave it.
    Shown(Paint),
}

/// One of a terminal's colours.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Color {
    /// A colour of the terminal's own palette. The first sixteen follow the
    /// person's theme.
    Indexed(u8),
    /// A colour given as red, green and blue.
    Rgb(u8, u8, u8),
}

/// How a command asked for a run of its text to look. This is all a command
/// can ask of the chat's terminal: colours and a few ways to stress text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Paint {
    pub ink: Option<Color>,
    pub ground: Option<Color>,
    pub bold: bool,
    pub faint: bool,
    pub italic: bool,
    pub underline: bool,
    pub inverse: bool,
    pub struck: bool,
}

impl Paint {
    /// The parameters of the one escape sequence that turns this on. Empty
    /// when the text is to look like any other.
    pub(crate) fn codes(self) -> String {
        let mut codes: Vec<String> = [
            (self.bold, "1"),
            (self.faint, "2"),
            (self.italic, "3"),
            (self.underline, "4"),
            (self.inverse, "7"),
            (self.struck, "9"),
        ]
        .iter()
        .filter(|(on, _)| *on)
        .map(|(_, code)| (*code).to_string())
        .collect();
        let colour = |colour: Color, dark: u16, bright: u16, other: u16| match colour {
            Color::Indexed(n @ 0..=7) => (dark + u16::from(n)).to_string(),
            Color::Indexed(n @ 8..=15) => (bright + u16::from(n) - 8).to_string(),
            Color::Indexed(n) => format!("{other};5;{n}"),
            Color::Rgb(r, g, b) => format!("{other};2;{r};{g};{b}"),
        };
        codes.extend(self.ink.map(|ink| colour(ink, 30, 90, 38)));
        codes.extend(self.ground.map(|ground| colour(ground, 40, 100, 48)));
        codes.join(";")
    }
}

/// A run of text in one tone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Span {
    pub tone: Tone,
    pub text: String,
}

/// What a quoted line starts with, and every row it wraps onto.
pub(crate) const QUOTE_BAR: &str = "│ ";

/// One line of styled text, before it is cut to a width.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct Line(pub Vec<Span>);

impl Line {
    pub(crate) fn new() -> Self {
        Self(Vec::new())
    }

    /// A line of one tone.
    pub(crate) fn of(tone: Tone, text: impl Into<String>) -> Self {
        Self::new().with(tone, text)
    }

    pub(crate) fn plain(text: impl Into<String>) -> Self {
        Self::of(Tone::Plain, text)
    }

    pub(crate) fn dim(text: impl Into<String>) -> Self {
        Self::of(Tone::Dim, text)
    }

    /// Adds a run of text, leaving out what a terminal would act on.
    #[must_use]
    pub(crate) fn with(mut self, tone: Tone, text: impl Into<String>) -> Self {
        self.push(tone, text);
        self
    }

    pub(crate) fn push(&mut self, tone: Tone, text: impl Into<String>) {
        let text = printable(&text.into());
        if text.is_empty() {
            return;
        }
        match self.0.last_mut() {
            Some(last) if last.tone == tone => last.text.push_str(&text),
            _ => self.0.push(Span { tone, text }),
        }
    }

    /// How many terminal columns the line takes.
    pub(crate) fn width(&self) -> usize {
        self.0.iter().map(|span| width(&span.text)).sum()
    }

    /// Whether the line is an address and nothing else. Such a line is
    /// left for the terminal to wrap: cut into rows by us, with their
    /// indent, it could be neither copied nor clicked.
    pub(crate) fn is_address(&self) -> bool {
        !self.0.is_empty() && self.0.iter().all(|span| span.tone == Tone::Link)
    }

    /// The line's text with no styling.
    pub(crate) fn text(&self) -> String {
        self.0.iter().map(|span| span.text.as_str()).collect()
    }

    /// Cuts the line into rows no wider than `width`, breaking between
    /// words where it can. Every row after the first is indented, so a
    /// wrapped list item or tool line stays visibly one thing.
    pub(crate) fn wrap_with_indent(&self, width: usize, indent: usize) -> Vec<Line> {
        let width = width.max(1);
        // An indent that leaves no room for text is not worth keeping.
        let indent = if indent + 8 > width { 0 } else { indent };
        let bar = indent >= width_of(QUOTE_BAR) && self.has_quote_bar_before(indent);
        let mut rows = Vec::new();
        let mut row = Row::default();
        for (tone, word) in self.words() {
            let limit = width;
            let word_width = width_of(&word);
            // A row that holds only what the next one would start with, a
            // list's mark or a quote's bar, is not left behind on its own.
            if row.width + word_width > limit && row.width > row.indent.max(indent) {
                // The word goes to the next row. The space that would have
                // separated it from the last word is not carried over.
                rows.push(row.broken());
                row = Row::indented(indent, bar);
                if word.trim().is_empty() {
                    continue;
                }
            }
            if row.width + word_width <= limit {
                row.push(tone, &word);
                continue;
            }
            // A word longer than a whole row is cut wherever the row ends.
            for c in word.chars() {
                let w = c.width().unwrap_or(0);
                if row.width + w > limit && row.width > row.indent {
                    rows.push(row.finish());
                    row = Row::indented(indent, bar);
                }
                row.push_char(tone, c, w);
            }
        }
        rows.push(row.finish());
        rows
    }

    /// Whether the line is a quote: a dim [`QUOTE_BAR`] ends at column
    /// `indent`, with nothing but the answer's own lead before it.
    fn has_quote_bar_before(&self, indent: usize) -> bool {
        let mut column = 0;
        for span in &self.0 {
            for (at, c) in span.text.char_indices() {
                if column + width_of(QUOTE_BAR) == indent {
                    return span.tone == Tone::Dim && span.text[at..].starts_with(QUOTE_BAR);
                }
                column += c.width().unwrap_or(0);
                if column >= indent {
                    return false;
                }
            }
        }
        false
    }

    /// The line cut to one row of at most `width` columns, ending in an
    /// ellipsis when something was left out.
    pub(crate) fn fit(self, width: usize) -> Line {
        if self.width() <= width {
            return self;
        }
        let mut kept = Line::new();
        let mut used = 0;
        'spans: for span in &self.0 {
            for c in span.text.chars() {
                let cells = c.width().unwrap_or(0);
                if used + cells + 1 > width {
                    break 'spans;
                }
                used += cells;
                let mut buffer = [0_u8; 4];
                kept.push(span.tone, &*c.encode_utf8(&mut buffer));
            }
        }
        kept.with(Tone::Dim, "…")
    }

    /// The line as words and the gaps between them, each with its tone.
    fn words(&self) -> Vec<(Tone, String)> {
        let mut words = Vec::new();
        for span in &self.0 {
            let mut word = String::new();
            let mut in_space = None;
            for c in span.text.chars() {
                let space = c == ' ';
                if in_space.is_some_and(|was| was != space) && !word.is_empty() {
                    words.push((span.tone, std::mem::take(&mut word)));
                }
                in_space = Some(space);
                word.push(c);
            }
            if !word.is_empty() {
                words.push((span.tone, word));
            }
        }
        words
    }
}

/// A row being filled.
#[derive(Default)]
struct Row {
    line: Line,
    width: usize,
    indent: usize,
}

impl Row {
    /// A row that starts `indent` columns in. With `bar`, the last of
    /// those columns are a quote's bar, so every row of a wrapped quote is
    /// marked as part of it.
    fn indented(indent: usize, bar: bool) -> Self {
        let mut row = Self {
            indent,
            ..Self::default()
        };
        let spaces = if bar {
            indent - width_of(QUOTE_BAR)
        } else {
            indent
        };
        if spaces > 0 {
            row.push(Tone::Plain, &" ".repeat(spaces));
        }
        if bar {
            row.push(Tone::Dim, QUOTE_BAR);
        }
        row
    }

    fn push(&mut self, tone: Tone, text: &str) {
        self.width += width_of(text);
        self.line.push(tone, text);
    }

    fn push_char(&mut self, tone: Tone, c: char, width: usize) {
        self.width += width;
        let mut buffer = [0_u8; 4];
        self.line.push(tone, &*c.encode_utf8(&mut buffer));
    }

    fn finish(self) -> Line {
        self.line
    }

    /// The row as it ends when the next word did not fit: the gap before
    /// that word is not left hanging at the edge.
    fn broken(mut self) -> Line {
        if let Some(last) = self.line.0.last_mut() {
            let kept = last.text.trim_end_matches(' ').len();
            last.text.truncate(kept);
            if last.text.is_empty() {
                self.line.0.pop();
            }
        }
        self.line
    }
}

/// How many terminal columns `text` takes.
pub(crate) fn width(text: &str) -> usize {
    width_of(text)
}

fn width_of(text: &str) -> usize {
    text.chars().map(|c| c.width().unwrap_or(0)).sum()
}

/// Text with nothing in it a terminal would act on.
///
/// What is shown here comes from the model and from tools, and a carriage
/// return or an escape sequence in it could redraw a line to show a command
/// other than the one that ran. Control characters and the Unicode
/// direction overrides become U+FFFD; a tab becomes spaces, since its width
/// depends on where it lands.
pub(crate) fn printable(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\t' => out.push_str("    "),
            c if c.is_control() => out.push(char::REPLACEMENT_CHARACTER),
            '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' => {
                out.push(char::REPLACEMENT_CHARACTER);
            }
            c => out.push(c),
        }
    }
    out
}

/// Shortens `text` to at most `max` columns, ending in an ellipsis when
/// something was cut. What comes back is printable.
pub(crate) fn truncate(text: &str, max: usize) -> String {
    // Measured as it will be shown: a tab is four columns once printable.
    let text = &printable(text);
    if width_of(text) <= max {
        return text.to_string();
    }
    let mut out = String::new();
    let mut used = 0;
    for c in text.chars() {
        let w = c.width().unwrap_or(0);
        if used + w + 1 > max {
            break;
        }
        used += w;
        out.push(c);
    }
    out.push('…');
    out
}

/// Seconds as a person reads them: `8s`, `2m05s`, `1h02m`.
pub(crate) fn elapsed(seconds: u64) -> String {
    if seconds < 60 {
        format!("{seconds}s")
    } else if seconds < 3600 {
        format!("{}m{:02}s", seconds / 60, seconds % 60)
    } else {
        format!("{}h{:02}m", seconds / 3600, (seconds % 3600) / 60)
    }
}

/// A count of tokens as a person reads it: `310`, `2.1k`, `41k`, `1.2M`.
pub(crate) fn count(tokens: u64) -> String {
    if tokens < 1_000 {
        tokens.to_string()
    } else if tokens < 10_000 {
        format!("{}.{}k", tokens / 1_000, (tokens % 1_000) / 100)
    } else if tokens < 1_000_000 {
        format!("{}k", tokens / 1_000)
    } else {
        format!("{}.{}M", tokens / 1_000_000, (tokens % 1_000_000) / 100_000)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(line: &Line, width: usize) -> Vec<String> {
        line.wrap_with_indent(width, 0)
            .iter()
            .map(Line::text)
            .collect()
    }

    #[test]
    fn a_line_that_fits_is_one_row() {
        assert_eq!(rows(&Line::plain("hello there"), 20), ["hello there"]);
        assert_eq!(rows(&Line::new(), 20), [""]);
    }

    #[test]
    fn a_long_line_breaks_between_words() {
        let line = Line::plain("the median of an even list is wrong");
        assert_eq!(
            rows(&line, 16),
            ["the median of an", "even list is", "wrong"]
        );
    }

    #[test]
    fn no_row_is_wider_than_the_terminal() {
        let line = Line::plain("a".repeat(50)).with(Tone::Dim, " and 東京東京東京東京東京 too");
        for width in [1, 2, 7, 10, 33] {
            for row in line.wrap_with_indent(width, 0) {
                assert!(row.width() <= width.max(2), "{width}: {:?}", row.text());
            }
        }
    }

    #[test]
    fn a_word_longer_than_a_row_is_cut_at_the_edge() {
        assert_eq!(
            rows(&Line::plain("see /a/very/long/path/name.rs now"), 10),
            ["see", "/a/very/lo", "ng/path/na", "me.rs now"]
        );
    }

    #[test]
    fn tones_survive_wrapping() {
        let line = Line::of(Tone::Strong, "bash").with(Tone::Dim, " cargo test --workspace");
        let wrapped = line.wrap_with_indent(12, 0);
        assert_eq!(wrapped[0].0[0].tone, Tone::Strong);
        assert_eq!(wrapped[1].0[0].tone, Tone::Dim);
    }

    #[test]
    fn rows_after_the_first_can_be_indented() {
        let line = Line::plain("- one two three four five six");
        let wrapped: Vec<String> = line
            .wrap_with_indent(14, 2)
            .iter()
            .map(Line::text)
            .collect();
        assert_eq!(wrapped, ["- one two", "  three four", "  five six"]);
    }

    /// A quote that wraps keeps its bar on every row, so the rows read as
    /// one quote and not as a quote followed by indented text.
    #[test]
    fn a_wrapped_quote_keeps_its_bar_on_every_row() {
        let quote = Line::dim(QUOTE_BAR).with(Tone::Dim, "one two three four five six");
        let wrapped = quote.wrap_with_indent(14, 2);
        let rows: Vec<String> = wrapped.iter().map(Line::text).collect();
        assert_eq!(rows, ["│ one two", "│ three four", "│ five six"]);
        assert!(wrapped.iter().all(|row| row.0[0].tone == Tone::Dim));

        // As an answer shows it: two columns in, under the answer's dot.
        let mut shown = Line::plain("  ");
        shown.0.extend(quote.0.iter().cloned());
        let rows: Vec<String> = shown
            .wrap_with_indent(16, 4)
            .iter()
            .map(Line::text)
            .collect();
        assert_eq!(rows, ["  │ one two", "  │ three four", "  │ five six"]);

        // A word too long for a row is cut, and its rows have the bar too.
        let long = Line::dim(QUOTE_BAR).with(Tone::Dim, "abcdefghijklmnopqrstuvwx");
        let rows: Vec<String> = long
            .wrap_with_indent(14, 2)
            .iter()
            .map(Line::text)
            .collect();
        assert_eq!(rows, ["│ abcdefghijkl", "│ mnopqrstuvwx"]);
    }

    /// Only a quote: text that merely has a bar in it, or a bar that is not
    /// where a quote's is, wraps onto plainly indented rows.
    #[test]
    fn a_bar_that_is_not_a_quotes_is_not_repeated() {
        let rows = |line: Line, indent| -> Vec<String> {
            line.wrap_with_indent(14, indent)
                .iter()
                .map(Line::text)
                .collect()
        };
        assert_eq!(
            rows(Line::plain("│ one two three four"), 2),
            ["│ one two", "  three four"],
            "plain text that starts with the character"
        );
        assert_eq!(
            rows(Line::dim("a │ one two three four"), 2),
            ["a │ one two", "  three four"],
            "a bar further in, as in a table"
        );
        assert_eq!(
            rows(Line::dim("│ one two three four five"), 0),
            ["│ one two", "three four", "five"],
            "no hang, no bar"
        );
    }

    #[test]
    fn text_from_a_tool_cannot_drive_the_terminal() {
        let line = Line::plain("safe\u{1b}[2K\rrm -rf /\u{202e}");
        let text = line.text();
        assert!(!text.contains('\u{1b}') && !text.contains('\r'));
        assert!(!text.contains('\u{202e}'));
        assert!(text.contains("rm -rf /"), "what ran stays visible");
    }

    #[test]
    fn wide_characters_count_as_two_columns() {
        assert_eq!(width("東京"), 4);
        assert_eq!(rows(&Line::plain("東京東京"), 4), ["東京", "東京"]);
    }

    #[test]
    fn truncating_keeps_within_the_width_and_says_so() {
        assert_eq!(truncate("short", 10), "short");
        let cut = truncate("a much longer line", 8);
        assert_eq!(cut, "a much …");
        assert!(width(&cut) <= 8);
    }

    #[test]
    fn a_line_cut_to_one_row_keeps_its_tones_and_says_it_was_cut() {
        let line = Line::of(Tone::Strong, "bash").with(Tone::Plain, "  cargo test --workspace");
        let cut = line.clone().fit(12);
        assert_eq!(cut.text(), "bash  cargo…");
        assert_eq!(cut.0[0].tone, Tone::Strong);
        assert_eq!(cut.width(), 12);
        assert_eq!(line.clone().fit(80), line);
    }

    #[test]
    fn counts_and_times_read_naturally() {
        assert_eq!(elapsed(8), "8s");
        assert_eq!(elapsed(125), "2m05s");
        assert_eq!(elapsed(3720), "1h02m");
        assert_eq!(count(310), "310");
        assert_eq!(count(2_140), "2.1k");
        assert_eq!(count(41_300), "41k");
        assert_eq!(count(1_200_000), "1.2M");
    }
}
