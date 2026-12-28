//! The model's answer, styled as it arrives.
//!
//! An answer is markdown, and it comes a few characters at a time. The
//! screen sends each finished row to the scrollback and can never take it
//! back, so the styling of a line must not change as the rest of it comes
//! in. Two rules keep that true:
//!
//! - A mark is taken for what it will most likely be as soon as it is seen.
//!   `**` starts bold text without waiting for the `**` that ends it, and a
//!   mark that is never closed styles the rest of its line.
//! - What cannot be told yet is held back. [`Markdown::preview`] shows an
//!   unfinished line only as far as its meaning is settled: not a trailing
//!   `*` that may be half of `**`, not a `[` that may open a link, not a
//!   line that may still turn out to be a rule or the edge of a code block.
//!
//! This is the subset of markdown that models write in a chat, read line by
//! line: headings, lists, quotes, rules, fenced code, tables, and bold,
//! italic, code and links inside a line. Anything else is shown as written.
//!
//! Asked for colour, a model writes the terminal's own colour codes into
//! its answer. They are read as a command's output is ([`super::ansi`]):
//! the ones that colour or stress text do that, every other instruction to
//! the terminal is left out whole, and none of them reaches the terminal
//! as the model wrote it. A colour left on ends with its paragraph or its
//! code block. One still arriving is held back until it is whole.

use super::ansi::{self, Shown};
use super::text::{width, Line, Paint, Tone, QUOTE_BAR};
use crate::code::{CodeBlock, Kind, Part};
use crate::plain_math;

/// How far past a `[` its `]` may be for the two to be a link's text.
const LINK_TEXT: usize = 80;
/// How long a link's address may be.
const LINK_ADDRESS: usize = 300;
/// The rule drawn for `---`.
const RULE: &str = "────────────────────────";

/// A line of a code block in the tones of its parts.
fn coloured(raw: &str, parts: Vec<Part>) -> Line {
    parts.into_iter().fold(Line::new(), |line, part| {
        let tone = match part.kind {
            Kind::Keyword => Tone::Keyword,
            Kind::Quoted => Tone::Quoted,
            Kind::Number => Tone::Number,
            Kind::Comment => Tone::Comment,
            Kind::Name => Tone::Name,
            Kind::Added => Tone::Good,
            Kind::Removed => Tone::Bad,
            Kind::Position => Tone::Accent,
            Kind::Plain => Tone::Plain,
        };
        line.with(tone, &raw[part.range])
    })
}

/// One row of the answer, ready to be shown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Piece {
    /// An empty line between blocks. The screen shows one for any number.
    Blank,
    /// Text, and how far the rows it wraps onto are indented.
    Text {
        line: Line,
        hang: usize,
        /// Whether the row was laid out to its width here, as a table is,
        /// and must not be wrapped again.
        fitted: bool,
    },
}

impl Piece {
    fn text(line: Line, hang: usize) -> Self {
        Self::Text {
            line,
            hang,
            fitted: false,
        }
    }
}

/// Where in the answer the lines seen so far have left off.
#[derive(Debug, Default)]
pub(crate) struct Markdown {
    /// Whether marks become styling. Without colours they are left in the
    /// text, where they still say what was meant.
    styled: bool,
    /// The fence that opened the code block the answer is inside, if any.
    fence: Option<Fence>,
    /// What colours that block's code, when its language is known.
    code: Option<CodeBlock>,
    /// Whether that block has colour codes of its own. From its first one
    /// on, the block is shown in its own colours and not in ours.
    own: bool,
    /// The look the answer's own colour codes have turned on, in the
    /// paragraph or the code block the answer is inside.
    shown: Shown,
    /// The rows of a table that has not ended yet.
    table: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Fence {
    mark: char,
    length: usize,
}

impl Markdown {
    pub(crate) fn new(styled: bool) -> Self {
        Self {
            styled,
            ..Self::default()
        }
    }

    /// One for another text, styled or not as this one is.
    pub(crate) fn anew(&self) -> Self {
        Self::new(self.styled)
    }

    /// A finished line of the answer. `room` is how wide a row may be.
    pub(crate) fn line(&mut self, raw: &str, room: usize) -> Vec<Piece> {
        if !self.styled {
            // Without colours the codes for them have nothing to say, and
            // are no more to be read than with them.
            let text = ansi::text_of(raw);
            return vec![if text.trim().is_empty() {
                Piece::Blank
            } else {
                Piece::text(Line::plain(text), 0)
            }];
        }
        if let Some(fence) = self.fence {
            if closes(raw, fence) {
                self.leave_block();
                return Vec::new();
            }
            self.own |= ansi::instructs(raw);
            let code = match &mut self.code {
                _ if self.own => self.shown.written(raw, Tone::Plain),
                Some(code) => coloured(raw, code.line(raw)),
                None => Line::plain(raw),
            };
            return vec![Piece::text(indented(code), 2)];
        }
        let raw = &*plain_math::plain(raw);
        if is_table_row(raw) {
            self.table.push(raw.to_string());
            return Vec::new();
        }
        let mut pieces = self.end_table(room);
        match Block::of(raw) {
            Block::Blank => {
                // A colour left on ends with its paragraph.
                self.shown = Shown::default();
                pieces.push(Piece::Blank);
            }
            Block::Fence { fence, label } => {
                self.leave_block();
                self.fence = Some(fence);
                self.code = CodeBlock::of(label);
                if !label.is_empty() {
                    pieces.push(Piece::text(Line::dim(format!("  {label}")), 2));
                }
            }
            block => pieces.extend(block.piece(true, &mut self.shown).map(|piece| {
                // A line of nothing but colour codes is an empty line.
                if shows_nothing(&piece) {
                    Piece::Blank
                } else {
                    piece
                }
            })),
        }
        pieces
    }

    /// The code block has ended, or one is about to begin: nothing of the
    /// one is carried into the other, or into the text around them.
    fn leave_block(&mut self) {
        self.fence = None;
        self.code = None;
        self.own = false;
        self.shown = Shown::default();
    }

    /// The answer has stopped, for now or for good: a table still open is
    /// shown, and a code block left open is not carried into what follows.
    pub(crate) fn finish(&mut self, room: usize) -> Vec<Piece> {
        self.leave_block();
        self.end_table(room)
    }

    /// An unfinished line, as far as it can be shown without having to be
    /// changed later. `None` while nothing of it is settled.
    pub(crate) fn preview(&self, raw: &str) -> Option<Piece> {
        // A colour code cut short by the end of what has arrived is not
        // shown as the characters it is made of. It waits to be whole.
        let raw = ansi::settled(raw);
        if !self.styled {
            let text = ansi::text_of(raw);
            return (!text.trim().is_empty()).then(|| Piece::text(Line::plain(text), 0));
        }
        if let Some(fence) = self.fence {
            // It may be the fence that ends the block.
            let unsettled = raw.trim().chars().all(|c| c == fence.mark);
            return (!unsettled).then(|| {
                let code = match &self.code {
                    _ if self.own || ansi::instructs(raw) => {
                        self.shown.clone().written(raw, Tone::Plain)
                    }
                    Some(code) => coloured(raw, code.preview(raw)),
                    None => Line::plain(raw),
                };
                Piece::text(indented(code), 2)
            });
        }
        let raw = &*plain_math::plain(plain_math::settled(raw));
        if !self.table.is_empty() || !settled(raw) {
            return None;
        }
        match Block::of(raw) {
            Block::Blank | Block::Fence { .. } | Block::Rule => None,
            block => block
                .piece(false, &mut self.shown.clone())
                .filter(|piece| !shows_nothing(piece)),
        }
    }

    /// The rows of the table being received, laid out as they would be if it
    /// ended now.
    pub(crate) fn open_table(&self, room: usize) -> Vec<Line> {
        table(&self.table, room)
            .into_iter()
            .filter_map(|piece| match piece {
                Piece::Text { line, .. } => Some(line),
                Piece::Blank => None,
            })
            .collect()
    }

    /// Whether rows of a table are being held until it ends.
    pub(crate) fn in_table(&self) -> bool {
        !self.table.is_empty()
    }

    /// The table has ended: its rows, laid out.
    pub(crate) fn end_table(&mut self, room: usize) -> Vec<Piece> {
        table(&std::mem::take(&mut self.table), room)
    }
}

/// What kind of line this is, outside a code block and a table.
#[derive(Debug, PartialEq, Eq)]
enum Block<'a> {
    Blank,
    Fence {
        fence: Fence,
        label: &'a str,
    },
    Rule,
    Heading {
        level: usize,
        text: &'a str,
    },
    Quote(&'a str),
    Item {
        indent: usize,
        mark: String,
        text: &'a str,
    },
    Paragraph(&'a str),
}

impl<'a> Block<'a> {
    fn of(raw: &'a str) -> Self {
        let body = raw.trim_start();
        let indent = raw.len() - body.len();
        if body.trim().is_empty() {
            return Self::Blank;
        }
        if let Some((fence, label)) = opens(body) {
            return Self::Fence { fence, label };
        }
        if is_rule(body) {
            return Self::Rule;
        }
        let hashes = body.chars().take_while(|c| *c == '#').count();
        if (1..=6).contains(&hashes) {
            if let Some(text) = body[hashes..].strip_prefix(' ') {
                return Self::Heading {
                    level: hashes,
                    text: text.trim().trim_end_matches('#').trim_end(),
                };
            }
        }
        if let Some(text) = body.strip_prefix('>') {
            return Self::Quote(text.strip_prefix(' ').unwrap_or(text));
        }
        if let Some(text) = ["- ", "* ", "+ "]
            .iter()
            .find_map(|mark| body.strip_prefix(mark))
        {
            let (mark, text) = match text.get(..4) {
                Some("[ ] ") => ("☐ ", &text[4..]),
                Some("[x] " | "[X] ") => ("☑ ", &text[4..]),
                _ => ("• ", text),
            };
            return Self::Item {
                indent,
                mark: mark.to_string(),
                text: text.trim_start(),
            };
        }
        let digits = body.chars().take_while(char::is_ascii_digit).count();
        if (1..=9).contains(&digits) {
            let rest = &body[digits..];
            if let Some(text) = rest.strip_prefix(". ").or_else(|| rest.strip_prefix(") ")) {
                return Self::Item {
                    indent,
                    mark: format!("{} ", &body[..=digits]),
                    text: text.trim_start(),
                };
            }
        }
        Self::Paragraph(raw)
    }

    /// The line styled. `whole` is whether the line is finished; an
    /// unfinished one is styled as far as it is settled. `shown` is the
    /// look the answer's own colour codes have left on, and is left as the
    /// line leaves it.
    fn piece(&self, whole: bool, shown: &mut Shown) -> Option<Piece> {
        Some(match self {
            Self::Blank | Self::Fence { .. } => return None,
            Self::Rule => Piece::text(Line::dim(RULE), 0),
            // The first two levels carry the product's colour, and the
            // levels under them are bold alone.
            Self::Heading { level, text } => {
                let tone = if *level <= 2 {
                    Tone::Title
                } else {
                    Tone::Strong
                };
                let mut line = Line::new();
                inline(text, tone, whole, shown, &mut line);
                Piece::text(line, 0)
            }
            Self::Quote(text) => {
                // The hang is the bar's width: the rows a long quote wraps
                // onto start with the bar too.
                let mut line = Line::dim(QUOTE_BAR);
                inline(text, Tone::Dim, whole, shown, &mut line);
                Piece::text(line, width(QUOTE_BAR))
            }
            Self::Item { indent, mark, text } => {
                let mut line = Line::plain(" ".repeat(*indent)).with(Tone::Accent, mark.as_str());
                inline(text, Tone::Plain, whole, shown, &mut line);
                Piece::text(line, indent + width(mark))
            }
            Self::Paragraph(text) => {
                let mut line = Line::new();
                inline(text, Tone::Plain, whole, shown, &mut line);
                Piece::text(line, 0)
            }
        })
    }
}

/// Whether enough of an unfinished line has arrived to tell what kind of
/// line it is.
fn settled(raw: &str) -> bool {
    let body = raw.trim_start();
    let Some(first) = body.chars().next() else {
        return false;
    };
    match first {
        // A fence, or the first row of a table: shown when it is whole.
        '`' | '~' => !body.chars().all(|c| c == first) && opens(body).is_none(),
        '|' => false,
        // A heading once its text has begun; `#tag` is a paragraph.
        '#' => {
            let rest = body.trim_start_matches('#');
            !rest.is_empty() && (!rest.starts_with(' ') || !rest.trim().is_empty())
        }
        // A list item, a rule, or bold text: told apart by what follows.
        '-' | '*' | '+' | '_' => {
            let begun = body
                .chars()
                .any(|c| !matches!(c, '-' | '*' | '+' | '_' | ' '));
            // `- [x]` is a ticked box once the bracket has closed.
            let boxed = ["- ", "* ", "+ "]
                .iter()
                .find_map(|mark| body.strip_prefix(mark))
                .is_some_and(|text| text.starts_with('[') && text.len() < 4);
            begun && !boxed
        }
        // `1. item`, `3.14` or `1999 was`: told apart after the number.
        '0'..='9' => {
            let rest = body.trim_start_matches(|c: char| c.is_ascii_digit());
            let mut after = rest.chars();
            match (after.next(), after.next()) {
                (None, _) | (Some('.' | ')'), None) => false,
                (Some('.' | ')'), Some(' ')) => !rest[1..].trim().is_empty(),
                _ => true,
            }
        }
        _ => true,
    }
}

/// Whether a piece is text with nothing in it to see.
fn shows_nothing(piece: &Piece) -> bool {
    matches!(piece, Piece::Text { line, .. } if line.text().trim().is_empty())
}

/// A line of a code block, set in from the text around it.
fn indented(code: Line) -> Line {
    let mut line = Line::plain("  ");
    for span in code.0 {
        line.push(span.tone, span.text);
    }
    line
}

fn opens(body: &str) -> Option<(Fence, &str)> {
    let mark = body.chars().next().filter(|c| matches!(c, '`' | '~'))?;
    let length = body.chars().take_while(|c| *c == mark).count();
    let label = body[length..].trim();
    // A backtick after the fence means a code span, not a block.
    (length >= 3 && !(mark == '`' && label.contains('`')))
        .then_some((Fence { mark, length }, label))
}

fn closes(raw: &str, fence: Fence) -> bool {
    let body = raw.trim();
    body.chars().count() >= fence.length && body.chars().all(|c| c == fence.mark)
}

fn is_rule(body: &str) -> bool {
    let mut marks = body.chars().filter(|c| *c != ' ');
    let Some(first) = marks.next().filter(|c| matches!(c, '-' | '*' | '_')) else {
        return false;
    };
    let mut count = 1;
    for mark in marks {
        if mark != first {
            return false;
        }
        count += 1;
    }
    count >= 3
}

fn is_table_row(raw: &str) -> bool {
    let body = raw.trim();
    body.starts_with('|') && body.len() > 1 && body[1..].contains('|')
}

// -------------------------------------------------------------------------
// Inside a line
// -------------------------------------------------------------------------

/// Styling in force at one point of a line. Each is the mark that began it.
#[derive(Default, Clone, Copy)]
struct Style {
    bold: Option<char>,
    italic: Option<char>,
}

impl Style {
    /// The tone of text in this styling, under the look the answer's own
    /// colour codes have turned on, if any. That look is the answer's
    /// choice and wins over ours, and the marks around the text still make
    /// it bold or italic.
    fn tone_under(self, base: Tone, paint: Option<Paint>) -> Tone {
        match paint {
            Some(paint) => Tone::Shown(Paint {
                bold: paint.bold || self.bold.is_some() || base == Tone::Title,
                italic: paint.italic || self.italic.is_some(),
                ..paint
            }),
            None => self.tone(base),
        }
    }

    fn tone(self, base: Tone) -> Tone {
        if base == Tone::Title {
            // A heading is bold already, and keeps its colour throughout.
            Tone::Title
        } else if self.bold.is_some() {
            Tone::Strong
        } else if self.italic.is_some() {
            Tone::Emph
        } else {
            base
        }
    }
}

/// Adds `text` to `line` with its marks turned into styling.
///
/// When `whole` is false the text is the start of a line still arriving,
/// and what could change with the next character is left out.
///
/// The text's own colour codes change `shown`, and text after one takes
/// the look it turned on.
fn inline(text: &str, base: Tone, whole: bool, shown: &mut Shown, line: &mut Line) {
    let chars: Vec<char> = text.chars().collect();
    let mut end = chars.len();
    if !whole {
        // A mark at the very end may be half of a longer one, and whether
        // it opens or closes depends on what comes after it.
        while end > 0 && matches!(chars[end - 1], '*' | '_' | '`' | '\\') {
            end -= 1;
        }
    }
    let chars = &chars[..end];
    let mut style = Style::default();
    let mut plain = String::new();
    let mut at = 0;
    while at < chars.len() {
        let c = chars[at];
        match c {
            c if ansi::begins_an_instruction(c) => {
                line.push(
                    style.tone_under(base, shown.paint()),
                    std::mem::take(&mut plain),
                );
                let mut rest = chars[at + 1..].iter().copied();
                shown.sequence(c, &mut rest);
                at = chars.len() - rest.len();
            }
            '\\' if chars.get(at + 1).is_some_and(char::is_ascii_punctuation) => {
                plain.push(chars[at + 1]);
                at += 2;
            }
            '`' => {
                line.push(
                    style.tone_under(base, shown.paint()),
                    std::mem::take(&mut plain),
                );
                let run = run_of(chars, at);
                let from = at + run;
                // To the run that closes it, or to the end of the line.
                let to = (from..chars.len())
                    .find(|&i| chars[i] == '`' && run_of(chars, i) == run && !follows(chars, i))
                    .unwrap_or(chars.len());
                let code: String = chars[from..to].iter().collect();
                line.0.extend(shown.written(&code, Tone::Accent).0);
                at = (to + run).min(chars.len());
            }
            '*' | '_' => {
                let run = run_of(chars, at);
                let before = at.checked_sub(1).map(|i| chars[i]);
                let after = chars.get(at + run).copied();
                let word = |c: Option<char>| c.is_some_and(char::is_alphanumeric);
                let space = |c: Option<char>| c.is_none_or(char::is_whitespace);
                // An underscore inside a word is part of the word.
                let can_open = !space(after) && (c == '*' || !word(before));
                let can_close = !space(before) && (c == '*' || !word(after));
                let mut left = run;
                loop {
                    let was = style;
                    if left >= 2 && style.bold == Some(c) && can_close {
                        style.bold = None;
                        left -= 2;
                    } else if left >= 2 && style.bold.is_none() && can_open {
                        style.bold = Some(c);
                        left -= 2;
                    } else if left >= 1 && style.italic == Some(c) && can_close {
                        style.italic = None;
                        left -= 1;
                    } else if left >= 1 && style.italic.is_none() && can_open {
                        style.italic = Some(c);
                        left -= 1;
                    } else {
                        break;
                    }
                    line.push(
                        was.tone_under(base, shown.paint()),
                        std::mem::take(&mut plain),
                    );
                }
                plain.extend(std::iter::repeat_n(c, left));
                at += run;
            }
            '[' => match link_at(chars, at) {
                Scan::Link { text_end, end } => {
                    line.push(
                        style.tone_under(base, shown.paint()),
                        std::mem::take(&mut plain),
                    );
                    // A link is shown as a link, whatever is written in it.
                    let text = ansi::text_of(&chars[at + 1..text_end].iter().collect::<String>());
                    let address =
                        ansi::text_of(&chars[text_end + 2..end].iter().collect::<String>());
                    let address = address.split(' ').next().unwrap_or_default();
                    if text == address || text.is_empty() {
                        line.push(Tone::Link, address);
                    } else {
                        line.push(Tone::Link, text);
                        if !address.starts_with('#') {
                            line.push(Tone::Dim, format!(" ({address})"));
                        }
                    }
                    at = end + 1;
                }
                Scan::Unsettled if !whole => break,
                Scan::Unsettled | Scan::Text => {
                    plain.push(c);
                    at += 1;
                }
            },
            _ => {
                plain.push(c);
                at += 1;
            }
        }
    }
    line.push(style.tone_under(base, shown.paint()), plain);
}

/// How many times the character at `at` repeats from there.
fn run_of(chars: &[char], at: usize) -> usize {
    chars[at..].iter().take_while(|c| **c == chars[at]).count()
}

/// Whether the character at `at` continues a run that began before it.
fn follows(chars: &[char], at: usize) -> bool {
    at > 0 && chars[at - 1] == chars[at]
}

enum Scan {
    /// `[text](address)`, with where the `]` and the `)` are.
    Link { text_end: usize, end: usize },
    /// A bracket that is only a bracket.
    Text,
    /// The line ended before it could be told.
    Unsettled,
}

fn link_at(chars: &[char], open: usize) -> Scan {
    let Some(text_end) = (open + 1..chars.len().min(open + 1 + LINK_TEXT))
        .find(|&i| chars[i] == ']' || chars[i] == '[')
    else {
        return if chars.len() - open <= LINK_TEXT {
            Scan::Unsettled
        } else {
            Scan::Text
        };
    };
    if chars[text_end] == '[' {
        return Scan::Text;
    }
    match chars.get(text_end + 1) {
        None => return Scan::Unsettled,
        Some('(') => {}
        Some(_) => return Scan::Text,
    }
    let from = text_end + 2;
    match (from..chars.len().min(from + LINK_ADDRESS)).find(|&i| chars[i] == ')') {
        Some(end) => Scan::Link { text_end, end },
        None if chars.len() - from < LINK_ADDRESS => Scan::Unsettled,
        None => Scan::Text,
    }
}

// -------------------------------------------------------------------------
// Tables
// -------------------------------------------------------------------------

/// The rows of a table laid out in columns. A table too wide for `room` is
/// shown one row at a time, each cell under its column's name; rows that
/// are not a table are shown as they were written.
fn table(rows: &[String], room: usize) -> Vec<Piece> {
    let as_written = || -> Vec<Piece> {
        rows.iter()
            .map(|row| Piece::text(Line::plain(ansi::text_of(row)), 0))
            .collect()
    };
    let cells: Vec<Vec<String>> = rows.iter().map(|row| cells_of(row)).collect();
    // The second row says it is a table: `|---|:--:|`.
    let Some(rule) = cells.get(1).filter(|row| row.iter().all(|c| is_dashes(c))) else {
        return as_written();
    };
    let to_right: Vec<bool> = rule
        .iter()
        .map(|cell| cell.ends_with(':') && !cell.starts_with(':'))
        .collect();
    // A cell's colour codes colour that cell, and end with it.
    let styled = |text: &str, base: Tone| {
        let mut line = Line::new();
        inline(text, base, true, &mut Shown::default(), &mut line);
        line
    };
    let head: Vec<Line> = cells[0]
        .iter()
        .map(|cell| styled(cell, Tone::Title))
        .collect();
    let body: Vec<Vec<Line>> = cells[2..]
        .iter()
        .map(|row| row.iter().map(|cell| styled(cell, Tone::Plain)).collect())
        .collect();
    let columns = body
        .iter()
        .map(Vec::len)
        .chain([head.len()])
        .max()
        .unwrap_or(0);
    let widths: Vec<usize> = (0..columns)
        .map(|column| {
            body.iter()
                .chain([&head])
                .filter_map(|row| row.get(column))
                .map(Line::width)
                .max()
                .unwrap_or(0)
                .max(1)
        })
        .collect();
    if widths.iter().sum::<usize>() + 3 * columns.saturating_sub(1) > room {
        let names: Vec<Line> = cells[0]
            .iter()
            .map(|cell| styled(cell, Tone::Name))
            .collect();
        return stacked(&names, body);
    }

    let lay = |row: &[Line]| {
        let mut line = Line::new();
        for (column, wide) in widths.iter().enumerate() {
            if column > 0 {
                line.push(Tone::Dim, " │ ");
            }
            let cell = row.get(column).cloned().unwrap_or_default();
            let pad = " ".repeat(wide - cell.width());
            let last = column + 1 == columns;
            if to_right.get(column).copied().unwrap_or(false) {
                line.push(Tone::Plain, pad);
                line.0.extend(cell.0);
            } else {
                line.0.extend(cell.0);
                if !last {
                    line.push(Tone::Plain, pad);
                }
            }
        }
        Piece::Text {
            line,
            hang: 0,
            fitted: true,
        }
    };
    let under = widths
        .iter()
        .map(|wide| "─".repeat(*wide))
        .collect::<Vec<_>>()
        .join("─┼─");
    let mut pieces = vec![
        lay(&head),
        Piece::Text {
            line: Line::dim(under),
            hang: 0,
            fitted: true,
        },
    ];
    pieces.extend(body.iter().map(|row| lay(row)));
    pieces
}

/// A table too wide to lay out: each row becomes a short list of
/// `column: cell` lines, which wrap like any other text.
fn stacked(names: &[Line], rows: Vec<Vec<Line>>) -> Vec<Piece> {
    let mut pieces = Vec::new();
    for row in rows {
        if !pieces.is_empty() {
            pieces.push(Piece::Blank);
        }
        for (column, cell) in row.into_iter().enumerate() {
            if cell.width() == 0 {
                continue;
            }
            let mut line = names.get(column).cloned().unwrap_or_default();
            if line.width() > 0 {
                line.push(Tone::Dim, ": ");
            }
            line.0.extend(cell.0);
            pieces.push(Piece::text(line, 2));
        }
    }
    pieces
}

/// The cells of one row: split at each `|` that is not escaped or inside a
/// code span.
fn cells_of(row: &str) -> Vec<String> {
    let body = row.trim();
    let body = body.strip_prefix('|').unwrap_or(body);
    let body = body.strip_suffix('|').unwrap_or(body);
    let mut cells = Vec::new();
    let mut cell = String::new();
    let mut code = false;
    let mut escaped = false;
    for c in body.chars() {
        match c {
            '|' if escaped => {
                cell.pop();
                cell.push('|');
            }
            '|' if !code => cells.push(std::mem::take(&mut cell).trim().to_string()),
            '`' => {
                code = !code;
                cell.push(c);
            }
            _ => cell.push(c),
        }
        escaped = c == '\\' && !escaped;
    }
    cells.push(cell.trim().to_string());
    cells
}

fn is_dashes(cell: &str) -> bool {
    let inner = cell.trim_matches(':');
    !inner.is_empty() && inner.chars().all(|c| c == '-')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spans(piece: &Piece) -> Vec<(Tone, &str)> {
        match piece {
            Piece::Text { line, .. } => line
                .0
                .iter()
                .map(|span| (span.tone, span.text.as_str()))
                .collect(),
            Piece::Blank => Vec::new(),
        }
    }

    fn text(piece: &Piece) -> String {
        match piece {
            Piece::Text { line, .. } => line.text(),
            Piece::Blank => String::new(),
        }
    }

    fn one(raw: &str) -> Piece {
        let mut pieces = Markdown::new(true).line(raw, 80);
        assert_eq!(pieces.len(), 1, "{raw:?} gave {pieces:?}");
        pieces.remove(0)
    }

    fn all(answer: &str) -> Vec<String> {
        let mut markdown = Markdown::new(true);
        let mut shown: Vec<String> = Vec::new();
        for raw in answer.lines() {
            shown.extend(markdown.line(raw, 60).iter().map(text));
        }
        shown.extend(markdown.finish(60).iter().map(text));
        shown
    }

    #[test]
    fn bold_italic_and_code_lose_their_marks_and_gain_a_tone() {
        assert_eq!(
            spans(&one("Use **cargo** to *build* the `main` crate.")),
            [
                (Tone::Plain, "Use "),
                (Tone::Strong, "cargo"),
                (Tone::Plain, " to "),
                (Tone::Emph, "build"),
                (Tone::Plain, " the "),
                (Tone::Accent, "main"),
                (Tone::Plain, " crate."),
            ]
        );
    }

    #[test]
    fn marks_that_are_not_marks_are_left_alone() {
        for raw in [
            "2 * 3 * 4 is 24",
            "call read_file_at or write_file_at",
            "a pointer is *not* a reference: `*p` reads it",
            "an array like [1, 2] or xs[0]",
            "costs 5 \\* 2",
        ] {
            let shown = text(&one(raw));
            let expected = raw.replace("*not*", "not").replace(['`', '\\'], "");
            assert_eq!(shown, expected);
        }
    }

    #[test]
    fn simple_math_is_shown_in_plain_characters() {
        for (raw, shown) in [
            (r"It is $32^\circ\text{F}$ outside.", "It is 32°F outside."),
            (r"$-3 \times x^2$ falls", "-3 × x² falls"),
            (r"\(a_1 * b_1\) and **$n \leq 5$**", "a₁ * b₁ and n ≤ 5"),
            // Not math, or none that can be written plainly.
            ("It costs $5 to $10.", "It costs $5 to $10."),
            ("Set $HOME and $PATH first", "Set $HOME and $PATH first"),
            (r"the code `$x^2$` stays", "the code $x^2$ stays"),
        ] {
            assert_eq!(text(&one(raw)), shown, "{raw}");
        }
        let code = all("```sh\necho $x^2$\n```");
        assert_eq!(code.last().map(|line| line.trim()), Some("echo $x^2$"));
    }

    #[test]
    fn nothing_inside_a_code_span_is_a_mark() {
        assert_eq!(
            spans(&one("run `ls **/*.rs` here")),
            [
                (Tone::Plain, "run "),
                (Tone::Accent, "ls **/*.rs"),
                (Tone::Plain, " here"),
            ]
        );
        assert_eq!(
            spans(&one("``a ` b`` done")),
            [(Tone::Accent, "a ` b"), (Tone::Plain, " done")]
        );
    }

    #[test]
    fn a_link_shows_its_text_and_then_its_address() {
        assert_eq!(
            spans(&one("See [the guide](https://example.com/guide) first.")),
            [
                (Tone::Plain, "See "),
                (Tone::Link, "the guide"),
                (Tone::Dim, " (https://example.com/guide)"),
                (Tone::Plain, " first."),
            ]
        );
        assert_eq!(
            spans(&one("[https://example.com](https://example.com)")),
            [(Tone::Link, "https://example.com")]
        );
    }

    #[test]
    fn headings_lists_quotes_and_rules() {
        assert_eq!(
            spans(&one("## What **changed**")),
            [(Tone::Title, "What changed")]
        );
        assert_eq!(
            spans(&one("### A detail with `code`")),
            [(Tone::Strong, "A detail with "), (Tone::Accent, "code")]
        );
        assert_eq!(
            spans(&one("- the **first** thing")),
            [
                (Tone::Accent, "• "),
                (Tone::Plain, "the "),
                (Tone::Strong, "first"),
                (Tone::Plain, " thing"),
            ]
        );
        assert_eq!(text(&one("  * nested")), "  • nested");
        assert_eq!(text(&one("3. third")), "3. third");
        assert_eq!(text(&one("- [x] done")), "☑ done");
        assert_eq!(text(&one("- [ ] to do")), "☐ to do");
        assert_eq!(text(&one("> quoted")), "│ quoted");
        assert_eq!(text(&one("---")), RULE);
        assert_eq!(text(&one("#hashtag")), "#hashtag");
        assert_eq!(text(&one("3.14 is pi")), "3.14 is pi");
    }

    #[test]
    fn a_wrapped_list_item_lines_up_under_its_text() {
        let Piece::Text { hang, .. } = one("  12. twelfth") else {
            panic!("text");
        };
        assert_eq!(hang, 6);
    }

    #[test]
    fn code_blocks_are_shown_as_written_without_their_fences() {
        assert_eq!(
            all("Run this:\n```python\ndef f(x):\n    return x ** 2  # **not bold**\n\n```\nDone."),
            [
                "Run this:",
                "  python",
                "  def f(x):",
                "      return x ** 2  # **not bold**",
                "  ",
                "Done.",
            ]
        );
    }

    #[test]
    fn code_in_a_known_language_is_coloured_as_it_arrives() {
        let mut markdown = Markdown::new(true);
        assert!(markdown.line("```rust", 80).len() == 1);
        // `le` may yet be `let` or `length`, and waits.
        let arriving = markdown.preview("le").expect("a row");
        assert_eq!(spans(&arriving), [(Tone::Plain, "  ")]);
        let arriving = markdown.preview("let x = \"a").expect("a row");
        assert_eq!(
            spans(&arriving),
            [
                (Tone::Plain, "  "),
                (Tone::Keyword, "let"),
                (Tone::Plain, " x = "),
                (Tone::Quoted, "\"a"),
            ]
        );
        let done = markdown.line("let x = \"a\"; // note", 80);
        assert_eq!(
            spans(&done[0]),
            [
                (Tone::Plain, "  "),
                (Tone::Keyword, "let"),
                (Tone::Plain, " x = "),
                (Tone::Quoted, "\"a\""),
                (Tone::Plain, "; "),
                (Tone::Comment, "// note"),
            ]
        );
        markdown.line("```", 80);
        // The block is over, and so is its language.
        assert_eq!(spans(&one("let it be")), [(Tone::Plain, "let it be")]);
        let after = markdown.line("let it be", 80);
        assert_eq!(spans(&after[0]), [(Tone::Plain, "let it be")]);
    }

    #[test]
    fn a_code_block_in_no_known_language_is_shown_as_written() {
        let mut markdown = Markdown::new(true);
        markdown.line("```", 80);
        let row = markdown.line("let x = 1", 80);
        assert_eq!(spans(&row[0]), [(Tone::Plain, "  let x = 1")]);
    }

    #[test]
    fn a_code_block_left_open_does_not_swallow_the_next_answer() {
        let mut markdown = Markdown::new(true);
        markdown.line("```", 60);
        markdown.line("let x = 1;", 60);
        markdown.finish(60);
        assert_eq!(text(&markdown.line("**after**", 60)[0]), "after");
    }

    #[test]
    fn a_table_is_laid_out_in_columns_when_it_ends() {
        assert_eq!(
            all("| Name | Runs |\n|:--|--:|\n| `fix-git` | 3 |\n| cobol | 12 |\nNext."),
            [
                "Name    │ Runs",
                "────────┼─────",
                "fix-git │    3",
                "cobol   │   12",
                "Next.",
            ]
        );
    }

    #[test]
    fn a_table_too_wide_for_the_terminal_is_shown_a_row_at_a_time() {
        let mut markdown = Markdown::new(true);
        markdown.line("| task | note |", 12);
        markdown.line("|---|---|", 12);
        markdown.line("| fix-git | |", 12);
        markdown.line("| cobol | three **timeouts** |", 12);
        let shown: Vec<String> = markdown.finish(12).iter().map(text).collect();
        assert_eq!(
            shown,
            ["task: fix-git", "", "task: cobol", "note: three timeouts"]
        );
    }

    #[test]
    fn rows_that_begin_with_a_bar_but_are_no_table_are_shown_as_written() {
        assert_eq!(
            all("| just | a line |\nNext."),
            ["| just | a line |", "Next."]
        );
    }

    #[test]
    fn a_table_can_be_seen_while_it_is_still_arriving() {
        let mut markdown = Markdown::new(true);
        markdown.line("| a | b |", 60);
        markdown.line("|---|---|", 60);
        markdown.line("| 1 | 2 |", 60);
        let rows: Vec<String> = markdown.open_table(60).iter().map(Line::text).collect();
        assert_eq!(rows, ["a │ b", "──┼──", "1 │ 2"]);
        assert!(markdown.preview("| 3 |").is_none());
    }

    #[test]
    fn without_colours_the_answer_is_left_as_written() {
        let mut markdown = Markdown::new(false);
        assert_eq!(text(&markdown.line("## **Title**", 60)[0]), "## **Title**");
        assert_eq!(markdown.line("```", 60).len(), 1);
        assert_eq!(markdown.line("", 60), [Piece::Blank]);
    }

    /// The rule the screen depends on: what is shown of a line while it
    /// arrives is the start of what is shown when it has arrived, so a row
    /// already in the scrollback never has to change.
    #[test]
    fn a_line_shown_as_it_arrives_never_has_to_be_taken_back() {
        for raw in [
            "Use **cargo** to *build* the `main` crate, then ***both***.",
            "See [the guide](https://example.com/guide) and [1] and xs[0] first.",
            "- a list item with `code` and a_snake_case name",
            "12. numbered, with __bold__ and _italic_ text",
            "## A heading with `code`",
            "> a quote that is **loud**",
            "a stray ` backtick and a stray ** star pair",
            "1999 was a year. 3.14 is not a list.",
            "* italic at the start* of a line",
            "**bold at the start** of a line",
            "_under_ and ___ and ---x",
            "#hashtag and # heading",
            "text with a trailing star *",
            "a [bracket that never closes and goes on for a long while, well past the point where it could still be a link's text",
            "~~~ is not a fence here ` because",
            r"It is $32^\circ\text{F}$ now, or **$72^{\circ}$F** and $x * y$.",
            r"- \(a_1 * b_1\) for $5 to $10, with $DIR_1/$DIR_2 and `$x^2$`",
            r"$-3 \times x^2$ falls and [$x^2$](https://x.dev/$x^2$) stays",
            r"> $\oint$ and $$x^2$$ and a ` tick, $y^2$",
        ] {
            let markdown = Markdown::new(true);
            let whole = Markdown::new(true).line(raw, 200);
            let whole = whole.first().map(text).unwrap_or_default();
            let chars: Vec<char> = raw.chars().collect();
            for cut in 0..chars.len() {
                let part: String = chars[..cut].iter().collect();
                if let Some(piece) = markdown.preview(&part) {
                    let seen = text(&piece);
                    assert!(
                        whole.starts_with(seen.trim_end()),
                        "{part:?} was shown as {seen:?}, but the line ends up as {whole:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_tones_of_an_arriving_line_do_not_change_either() {
        let raw = "Use **cargo** to *build* `main` and [docs](https://x.dev) now";
        let markdown = Markdown::new(true);
        let whole = one(raw);
        let whole = spans(&whole);
        let flat: Vec<(Tone, char)> = whole
            .iter()
            .flat_map(|(tone, text)| text.chars().map(|c| (*tone, c)))
            .collect();
        let chars: Vec<char> = raw.chars().collect();
        for cut in 1..chars.len() {
            let part: String = chars[..cut].iter().collect();
            let Some(piece) = markdown.preview(&part) else {
                continue;
            };
            let seen: Vec<(Tone, char)> = spans(&piece)
                .iter()
                .flat_map(|(tone, text)| text.chars().map(|c| (*tone, c)))
                .collect();
            assert_eq!(seen[..], flat[..seen.len()], "after {part:?}");
        }
    }

    #[test]
    fn a_line_that_may_be_a_fence_a_rule_or_a_table_waits() {
        let markdown = Markdown::new(true);
        for part in [
            "`", "``", "```", "```py", "-", "--", "---", "- ", "|", "| a", "#", "# ", "1", "1.",
        ] {
            assert!(markdown.preview(part).is_none(), "{part:?} was shown");
        }
        for part in ["- a", "# T", "1. x", "`code", "-5 degrees", "plain"] {
            assert!(markdown.preview(part).is_some(), "{part:?} was held");
        }
    }

    #[test]
    fn inside_a_code_block_only_a_possible_closing_fence_waits() {
        let mut markdown = Markdown::new(true);
        markdown.line("```", 60);
        assert!(markdown.preview("``").is_none());
        assert_eq!(text(&markdown.preview("let x").expect("shown")), "  let x");
    }
    // ---------------------------------------------------------------------
    // The answer's own colour codes
    // ---------------------------------------------------------------------

    const ESC: char = '\u{1b}';

    fn ink(n: u8) -> Tone {
        Tone::Shown(Paint {
            ink: Some(super::super::text::Color::Indexed(n)),
            ..Paint::default()
        })
    }

    /// The drawing a model wrote when asked to use colour.
    fn drawing() -> String {
        format!(
            "Here it is:\n\n```text\n{ESC}[34m    __( {ESC}[37mo{ESC}[34m ){ESC}[34m___{ESC}[0m\n\
             {ESC}[35m   /  \\___/   \\{ESC}[0m\n```\n\nDone."
        )
    }

    fn pieces_of(answer: &str) -> Vec<Piece> {
        let mut markdown = Markdown::new(true);
        let mut pieces = Vec::new();
        for raw in answer.lines() {
            pieces.extend(markdown.line(raw, 60));
        }
        pieces.extend(markdown.finish(60));
        pieces
    }

    #[test]
    fn colour_codes_in_a_code_block_colour_its_text() {
        let pieces = pieces_of(&drawing());
        let shown: Vec<String> = pieces.iter().map(text).collect();
        assert_eq!(
            shown,
            [
                "Here it is:",
                "",
                "  text",
                "      __( o )___",
                "     /  \\___/   \\",
                "",
                "Done."
            ]
        );
        assert_eq!(
            spans(&pieces[3]),
            [
                (Tone::Plain, "  "),
                (ink(4), "    __( "),
                (ink(7), "o"),
                (ink(4), " )___"),
            ]
        );
        assert_eq!(
            spans(&pieces[4]),
            [(Tone::Plain, "  "), (ink(5), "   /  \\___/   \\")]
        );
    }

    #[test]
    fn nothing_of_a_colour_code_is_ever_shown_as_text() {
        for styled in [true, false] {
            let mut markdown = Markdown::new(styled);
            let mut shown = String::new();
            for raw in drawing().lines() {
                for piece in markdown.line(raw, 60) {
                    shown.push_str(&text(&piece));
                    shown.push('\n');
                }
            }
            assert!(!shown.contains(ESC), "{shown:?}");
            assert!(!shown.contains('\u{fffd}'), "{shown:?}");
            assert!(!shown.contains("[34m"), "{shown:?}");
            assert!(shown.contains("__( o )___"), "{shown:?}");
        }
    }

    #[test]
    fn without_colours_the_codes_are_left_out_and_the_text_is_kept() {
        let mut markdown = Markdown::new(false);
        let piece = markdown.line(&format!("{ESC}[1;31mred{ESC}[0m and plain"), 60);
        assert_eq!(spans(&piece[0]), [(Tone::Plain, "red and plain")]);
        let piece = markdown
            .preview(&format!("{ESC}[1;31mred{ESC}[0"))
            .expect("the text so far");
        assert_eq!(spans(&piece), [(Tone::Plain, "red")]);
    }

    #[test]
    fn a_colour_code_still_arriving_waits_to_be_whole() {
        let raw = format!("{ESC}[34m  __( {ESC}[38;5;201mo{ESC}[0m )");
        // In a code block, and in a paragraph.
        for fenced in [true, false] {
            let mut markdown = Markdown::new(true);
            if fenced {
                markdown.line("```", 60);
            }
            let whole = markdown
                .preview(&raw)
                .map(|piece| text(&piece))
                .unwrap_or_default();
            let mut cut = 0;
            for (at, _) in raw.char_indices().chain([(raw.len(), ' ')]) {
                let so_far = markdown
                    .preview(&raw[..at])
                    .map(|piece| text(&piece))
                    .unwrap_or_default();
                assert!(
                    whole.starts_with(&so_far),
                    "{:?} showed {so_far:?}, which the whole line {whole:?} does not start with",
                    &raw[..at]
                );
                cut += 1;
            }
            assert!(cut > 20);
        }
    }

    #[test]
    fn a_line_shown_while_it_arrives_keeps_its_colours_when_it_is_whole() {
        let raw = format!("{ESC}[34m  __( {ESC}[37mo{ESC}[34m ){ESC}[0m");
        let mut markdown = Markdown::new(true);
        markdown.line("```text", 60);
        let whole = markdown.preview(&raw).expect("a line");
        let whole = spans(&whole);
        for (at, _) in raw.char_indices() {
            let Some(piece) = markdown.preview(&raw[..at]) else {
                continue;
            };
            let so_far = spans(&piece);
            for (index, (tone, text)) in so_far.iter().enumerate() {
                let (whole_tone, whole_text) = whole[index];
                assert_eq!(*tone, whole_tone, "{:?}", &raw[..at]);
                assert!(whole_text.starts_with(text), "{:?}", &raw[..at]);
            }
        }
    }

    #[test]
    fn a_colour_left_on_ends_with_its_code_block() {
        let answer = format!("```\n{ESC}[31mred\nstill red\n```\nplain again\n```\nplain too\n```");
        let pieces = pieces_of(&answer);
        assert_eq!(spans(&pieces[0]), [(Tone::Plain, "  "), (ink(1), "red")]);
        assert_eq!(
            spans(&pieces[1]),
            [(Tone::Plain, "  "), (ink(1), "still red")]
        );
        assert_eq!(spans(&pieces[2]), [(Tone::Plain, "plain again")]);
        assert_eq!(spans(&pieces[3]), [(Tone::Plain, "  plain too")]);
    }

    #[test]
    fn a_colour_left_on_ends_when_the_answer_stops() {
        let mut markdown = Markdown::new(true);
        markdown.line("```", 60);
        markdown.line(&format!("{ESC}[31mred"), 60);
        markdown.finish(60);
        assert_eq!(
            spans(&markdown.line("the next answer", 60)[0]),
            [(Tone::Plain, "the next answer")]
        );
    }

    #[test]
    fn a_block_with_colours_of_its_own_is_not_coloured_by_language() {
        let answer = format!("```python\nprint(1)\n{ESC}[32mprint(2){ESC}[0m\nprint(3)\n```");
        let pieces = pieces_of(&answer);
        // Until the block shows a colour of its own, the language's.
        assert!(spans(&pieces[1]).len() > 2, "{:?}", pieces[1]);
        assert_eq!(
            spans(&pieces[2]),
            [(Tone::Plain, "  "), (ink(2), "print(2)")]
        );
        assert_eq!(spans(&pieces[3]), [(Tone::Plain, "  print(3)")]);
    }

    #[test]
    fn colour_codes_in_a_paragraph_colour_its_text() {
        let answer = format!(
            "A {ESC}[31mred **bold** word{ESC}[0m and `{ESC}[32mcode{ESC}[0m`.\n\
             {ESC}[33mleft on\nthe next line\n\na new paragraph"
        );
        let pieces = pieces_of(&answer);
        let bold_red = Tone::Shown(Paint {
            ink: Some(super::super::text::Color::Indexed(1)),
            bold: true,
            ..Paint::default()
        });
        assert_eq!(
            spans(&pieces[0]),
            [
                (Tone::Plain, "A "),
                (ink(1), "red "),
                (bold_red, "bold"),
                (ink(1), " word"),
                (Tone::Plain, " and "),
                (ink(2), "code"),
                (Tone::Plain, "."),
            ]
        );
        assert_eq!(spans(&pieces[1]), [(ink(3), "left on")]);
        assert_eq!(spans(&pieces[2]), [(ink(3), "the next line")]);
        assert_eq!(pieces[3], Piece::Blank);
        assert_eq!(spans(&pieces[4]), [(Tone::Plain, "a new paragraph")]);
    }

    #[test]
    fn other_instructions_to_the_terminal_are_left_out_whole() {
        // Clear the screen, move the cursor, set the window's title.
        let raw = format!("safe{ESC}[2J{ESC}[10;10H{ESC}]0;title\u{7} text{ESC}[?25l");
        assert_eq!(spans(&one(&raw)), [(Tone::Plain, "safe text")]);
        let mut markdown = Markdown::new(true);
        markdown.line("```", 60);
        assert_eq!(
            spans(&markdown.line(&raw, 60)[0]),
            [(Tone::Plain, "  safe text")]
        );
    }

    #[test]
    fn a_line_of_nothing_but_colour_codes_is_an_empty_line() {
        let mut markdown = Markdown::new(true);
        assert_eq!(markdown.line(&format!("{ESC}[0m"), 60), [Piece::Blank]);
        assert_eq!(markdown.preview(&format!("{ESC}[31m")), None);
    }

    #[test]
    fn a_colour_code_written_out_as_text_is_left_as_written() {
        for raw in [
            "Use \\033[34m for blue and \\033[0m to reset.",
            "printf '\\x1b[31mred\\x1b[0m'",
            "the code is ^[[34m or \\e[34m",
        ] {
            let mut markdown = Markdown::new(true);
            markdown.line("```", 60);
            assert_eq!(text(&markdown.line(raw, 60)[0]), format!("  {raw}"));
        }
        assert_eq!(
            text(&one("In a shell, `\\033[34m` turns text blue.")),
            "In a shell, \\033[34m turns text blue."
        );
    }

    #[test]
    fn colour_codes_in_a_table_colour_their_cell_and_keep_the_columns_straight() {
        let answer = format!(
            "| Name | State |\n|---|---|\n| build | {ESC}[32mpassed{ESC}[0m |\n| lint | {ESC}[31mfailed |\n"
        );
        let pieces = pieces_of(&answer);
        let shown: Vec<String> = pieces.iter().map(text).collect();
        assert_eq!(
            shown,
            [
                "Name  │ State",
                "──────┼───────",
                "build │ passed",
                "lint  │ failed",
            ]
        );
        assert!(spans(&pieces[2]).contains(&(ink(2), "passed")));
        // The colour the last cell left on is not the next thing's.
        assert!(spans(&pieces[3]).contains(&(ink(1), "failed")));
    }
}
