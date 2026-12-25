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
    /// The prompt mark, keys and the product's one colour.
    Accent,
    /// Something finished well.
    Good,
    /// Something failed or was refused.
    Bad,
    /// Something is in progress or waiting for the person.
    Busy,
}

/// A run of text in one tone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Span {
    pub tone: Tone,
    pub text: String,
}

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

    /// The line's text with no styling.
    pub(crate) fn text(&self) -> String {
        self.0.iter().map(|span| span.text.as_str()).collect()
    }

    /// Cuts the line into rows no wider than `width`, breaking between
    /// words where it can.
    pub(crate) fn wrap(&self, width: usize) -> Vec<Line> {
        self.wrap_with_indent(width, 0)
    }

    /// As [`wrap`](Self::wrap), with every row after the first indented, so
    /// a wrapped list item or tool line stays visibly one thing.
    pub(crate) fn wrap_with_indent(&self, width: usize, indent: usize) -> Vec<Line> {
        let width = width.max(1);
        // An indent that leaves no room for text is not worth keeping.
        let indent = if indent + 8 > width { 0 } else { indent };
        let mut rows = Vec::new();
        let mut row = Row::default();
        for (tone, word) in self.words() {
            let limit = width;
            let word_width = width_of(&word);
            if row.width + word_width > limit && row.width > row.indent {
                // The word goes to the next row. The space that would have
                // separated it from the last word is not carried over.
                rows.push(row.broken());
                row = Row::indented(indent);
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
                    row = Row::indented(indent);
                }
                row.push_char(tone, c, w);
            }
        }
        rows.push(row.finish());
        rows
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
    fn indented(indent: usize) -> Self {
        let mut row = Self {
            indent,
            ..Self::default()
        };
        if indent > 0 {
            row.push(Tone::Plain, &" ".repeat(indent));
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

/// As [`printable`], for text of several lines: the line breaks are kept.
pub(crate) fn printable_lines(text: &str) -> String {
    text.lines().map(printable).collect::<Vec<_>>().join("\n")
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
        line.wrap(width).iter().map(Line::text).collect()
    }

    #[test]
    fn printable_lines_keeps_the_breaks_and_drops_escape_sequences() {
        let cleaned = printable_lines("# Title\r\n\x1b]0;owned\x07text\n\tcode\x1b[2J");
        assert_eq!(
            cleaned,
            "# Title\n\u{fffd}]0;owned\u{fffd}text\n    code\u{fffd}[2J"
        );
        assert!(!cleaned.contains('\x1b'));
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
            for row in line.wrap(width) {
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
        let wrapped = line.wrap(12);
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
