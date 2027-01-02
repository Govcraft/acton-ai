//! What `edit_file` tells the model about an edit that could not be made, or
//! that changed more than it may have meant.
//!
//! A model that is told only "not found" has nothing to act on, and the usual
//! next move is the same call again. Each answer here says what the file
//! holds instead, with line numbers, and what to do about it:
//!
//! - text that is not in the file: the lines that differ from it only in
//!   whitespace, or that it spells a line break as a backslash and a letter,
//!   or word that the replacement is already there, or the closest text the
//!   file has;
//! - old and new text that are the same: that nothing would change, and
//!   whether the file already has that text;
//! - text found more than once: where;
//! - a `replace_all` that also changed parts of longer words: which ones.
//!
//! Everything here is a pure function of the file's content and the call's
//! arguments, so it is tested without a file or a runtime. The answers are
//! kept to a few lines: they are read by a model with a budget, and shown to
//! a person in the chat.
//!
//! A line can be a whole paragraph. Text is looked for inside such a line,
//! section by section, and the part quoted is the part that is close, not
//! the start of the line.

use std::collections::HashMap;
use std::fmt::Write as _;

/// The most lines of the file one answer quotes.
const MAX_SHOWN_LINES: usize = 6;

/// The most characters of one quoted line.
const MAX_LINE_CHARS: usize = 160;

/// The most places one answer names.
const MAX_PLACES: usize = 5;

/// The letters that `read_file` gives the number of a line at least.
pub(super) const NUMBER_WIDTH: usize = 4;

/// The most characters of one word quoted from the file.
const MAX_WORD_CHARS: usize = 40;

/// How long a replacement has to be before finding it in the file says
/// anything. A short one, such as `}` or `x = 2`, is there by chance too
/// often to be read as "this edit is already made".
const MIN_TELLING_CHARS: usize = 12;

/// How alike two lines have to be, from 0 to 1, for one to be shown as the
/// closest thing to the other.
const CLOSE_ENOUGH: f64 = 0.5;

/// How alike a long line must be: see [`Wanted::close_enough`].
const CLOSE_ENOUGH_LONG: f64 = 0.65;

/// Up to this many characters a line is short, and [`CLOSE_ENOUGH`] holds.
const SHORT_CHARS: usize = 60;

/// From this many characters a line is long, and [`CLOSE_ENOUGH_LONG`] holds.
const LONG_CHARS: usize = 160;

/// How many lines of a file are searched for the closest text.
const MAX_LINES_SEARCHED: usize = 50_000;

/// How many bytes of a file are searched for the closest text.
const MAX_BYTES_SEARCHED: usize = 4_000_000;

/// The most characters of one line of `old_string` that are compared.
const MAX_WANTED_CHARS: usize = 2_000;

/// How many characters of a long line are shown ahead of the text of
/// interest, so it is read in its setting.
const LEAD_CHARS: usize = 20;

/// How far to either side of the closest section its exact start is looked
/// for. The search for the section counts shared pairs of characters, which
/// places it to within a few characters.
const ALIGN_REACH: usize = 8;

/// The fewest characters the file and the wanted text have to share from a
/// place for the two to count as lined up there.
const MIN_ALIGNED_CHARS: usize = 4;

/// How many places that resemble the first line are compared on the lines
/// that follow it.
const CANDIDATES: usize = 5;

/// The answer when `old` is not in the file.
pub(super) fn not_found(content: &str, old: &str, new: &str) -> String {
    let lines = file_lines(content);

    if let Some(found) = find_ignoring_whitespace(content, old) {
        let quotes = found.quotes(&lines, old);
        let why = if quotes.iter().any(|quote| lines[quote.index].contains('\t'))
            && !old.contains('\t')
        {
            " (the file uses tabs there)"
        } else if content.contains("\r\n") && !old.contains('\r') {
            " (the file's lines end with \\r\\n)"
        } else {
            ""
        };
        let has = if found.first == found.last {
            "has"
        } else {
            "have"
        };
        let (quoted, cut) = excerpt(&lines, &quotes);
        return format!(
            "old_string was not found exactly, so nothing was changed. But {} {has} the \
             same text with different whitespace{why}:\n{quoted}\nCopy old_string from the \
             file exactly, spaces, tabs and line breaks included.{}",
            span(found.first, found.last),
            cut_note(cut),
        );
    }

    if let Some(spelled) = SpelledBreaks::read(old) {
        if let Some(found) = find_ignoring_whitespace(content, &spelled.real) {
            let (quoted, cut) = excerpt(&lines, &found.quotes(&lines, &spelled.real));
            let the_text = if content.contains(&spelled.real) {
                "the text is"
            } else {
                "the same text with different whitespace is"
            };
            return format!(
                "old_string was not found in the file, so nothing was changed. It has {} \
                 where the file has none. With {} read as {}, {the_text} at {}:\n{quoted}\n\
                 Send line breaks and tabs as the characters themselves, not as a backslash \
                 and a letter.{}",
                spelled.what,
                spelled.that,
                spelled.as_what,
                span(found.first, found.last),
                cut_note(cut),
            );
        }
    }

    // A replacement that is part of the text it replaces is what an edit
    // that removes something looks like: the lines kept are in the file
    // whether or not the rest was removed, so finding them says nothing.
    let telling = new.trim();
    if telling.chars().count() >= MIN_TELLING_CHARS && !old.contains(telling) {
        if let Some(at) = content.find(telling) {
            let line = line_at(content, at);
            return format!(
                "old_string was not found in the file, so nothing was changed. new_string \
                 is already there, at line {line}, so this edit looks already made. Do not \
                 send it again. If the file still needs a change, read it around line \
                 {line} first."
            );
        }
    }

    if content.trim().is_empty() {
        return "old_string was not found in the file, so nothing was changed. The file is \
                empty."
            .to_string();
    }

    match closest(&lines, old) {
        Closest::At(quotes) => {
            let (quoted, cut) = excerpt(&lines, &quotes);
            let first = quotes.first().map_or(0, |quote| quote.index);
            format!(
                "old_string was not found in the file, so nothing was changed. The closest \
                 text is at {}:\n{quoted}\nCopy old_string from the file exactly, or read \
                 the file again if this is not the place you meant.{}",
                span(first + 1, first + quotes.len()),
                cut_note(cut),
            )
        }
        Closest::Nowhere => "old_string was not found in the file, so nothing was changed, \
                             and nothing in the file is close to it. Read the file again \
                             before the next edit: it may not say what you expect."
            .to_string(),
        // Nothing may be said about the part that was not looked at.
        Closest::NotInThePartSearched => "old_string was not found in the file, so nothing \
                                          was changed. The file is too large to look \
                                          through all of it for the closest text, and \
                                          nothing in the part that was searched is close. \
                                          Read the part you mean to change before the next \
                                          edit."
            .to_string(),
    }
}

/// What is added to an answer that quotes part of a long line.
fn cut_note(cut: bool) -> &'static str {
    if cut {
        " Long lines are cut at the dots."
    } else {
        ""
    }
}

/// An `old_string` that spells a line break or a tab as two characters, a
/// backslash and a letter, read with the real characters instead.
///
/// A model that escapes once too often sends this, and the text it means is
/// in the file.
struct SpelledBreaks {
    /// The text with real line breaks and tabs.
    real: String,
    /// What the text has, in words.
    what: &'static str,
    /// "that" or "those".
    that: &'static str,
    /// What it is read as, in words.
    as_what: &'static str,
}

impl SpelledBreaks {
    /// `None` when `old` has neither spelling in it.
    fn read(old: &str) -> Option<Self> {
        let (what, that, as_what) = match (old.contains("\\n"), old.contains("\\t")) {
            (true, true) => (
                "a backslash followed by the letter n or t",
                "those",
                "real line breaks and tabs",
            ),
            (true, false) => (
                "a backslash followed by the letter n",
                "that",
                "a real line break",
            ),
            (false, true) => ("a backslash followed by the letter t", "that", "a real tab"),
            (false, false) => return None,
        };
        Some(Self {
            real: old.replace("\\n", "\n").replace("\\t", "\t"),
            what,
            that,
            as_what,
        })
    }
}

/// The answer when the old and the new text are the same, and this very
/// edit has been refused `refusals` times before in the turn.
///
/// The first answer explains. A model that sends the same edit again did
/// not take that in, so the answer after it is another one: it counts, it
/// shows what the file says at that place now, and it names the one thing
/// that would make the edit a change.
pub(super) fn identical_again(content: &str, text: &str, refusals: u32) -> String {
    let times = refusals.saturating_add(1);
    let Some(at) = content.find(text) else {
        return format!(
            "The same edit again, refused {times} times now. old_string and new_string are \
             the same text, and the file does not have it. Do not send this edit again. Read \
             the file, then send the text it has as old_string and a different text as \
             new_string."
        );
    };
    let lines = file_lines(content);
    let first = line_at(content, at) - 1;
    let last = first + text.trim_end_matches('\n').matches('\n').count();
    // One line either side, as far as the quote has room.
    let from = first.saturating_sub(1);
    let to = (last + 1)
        .min(lines.len().saturating_sub(1))
        .min(from + MAX_SHOWN_LINES - 1);
    let quotes: Vec<Quote> = (from..=to).map(Quote::whole).collect();
    let (quoted, cut) = excerpt(&lines, &quotes);
    format!(
        "The same edit again, refused {times} times now. old_string and new_string are \
         the same text, so nothing can change. The file at {} says:\n{quoted}\nDo not send \
         this edit again. If the text there is right, go on to the next step. {ELSEWHERE} \
         To change it, new_string must be the new wording, different from old_string.{}",
        span(first + 1, last + 1),
        cut_note(cut),
    )
}

/// The answer when the old and the new text are the same and the file was
/// not looked at, because nobody has allowed the edit yet. This very edit has
/// been refused `refusals` times before in the turn.
pub(super) fn identical_unread(refusals: u32) -> String {
    if refusals == 0 {
        return format!(
            "old_string and new_string are the same text, so this edit would change nothing. \
             If that text is what the file should say, it is right already: go on to the next \
             step. {ELSEWHERE} To change it, send a new_string that differs from old_string."
        );
    }
    let times = refusals.saturating_add(1);
    format!(
        "The same edit again, refused {times} times now. old_string and new_string are the \
         same text, so nothing can change. Do not send this edit again. If the text there is \
         right, go on to the next step. {ELSEWHERE} To change it, new_string must be the new \
         wording, different from old_string."
    )
}

/// Why a text must not be written to a file as it stands: it ends with
/// one of the tool's own argument names, written as the start of the next
/// argument. `None` for every other text.
///
/// A model that garbles a call can run two arguments together, so that
/// the text for the file ends `...</td>,old_string:`. Applied, that puts
/// the call's syntax in the file and loses whatever the next argument was
/// to carry. Only the very end is looked at, and only for a comma, a
/// name of `fields` and a colon or an equals sign, each with or without
/// quotes: the same words anywhere else, or at the end in any other
/// shape, are text like any other.
pub(super) fn garbled_end(argument: &str, text: &str, fields: &[&str]) -> Option<String> {
    let quote = |rest: &'_ str| -> usize {
        rest.strip_suffix(['"', '\''])
            .or_else(|| rest.strip_suffix("\\\""))
            .map_or(rest.len(), str::len)
    };
    let end = text.trim_end();
    // An opening quote of the next argument's value, then the separator.
    let rest = &end[..quote(end)];
    let rest = rest.trim_end().strip_suffix([':', '='])?.trim_end();
    let rest = &rest[..quote(rest)];
    let field = fields.iter().find(|field| rest.ends_with(**field))?;
    let rest = &rest[..rest.len() - field.len()];
    let rest = &rest[..quote(rest)];
    let rest = rest.trim_end().strip_suffix(',')?;
    let tail = &end[rest.len()..];
    Some(format!(
        "{argument} ends with `{tail}`, which is the start of this tool's next argument \
         and not text for the file: the call ran two arguments together, so nothing was \
         changed. Send the call again with {argument} holding only the text for the file \
         and `{field}` as an argument of its own. If the file really must end the text \
         with `{tail}`, send this same call again and it will be applied."
    ))
}

/// Why a text must not be written to a file as it stands: each of its lines
/// begins with its number, as `read_file` shows it. `None` for every other
/// text.
///
/// The numbers rise by one, and are set to the right as they are there. So a
/// table with a column of numbers is text like any other. The first line can
/// have lost its spaces, which a model leaves out at the start of a text.
pub(super) fn numbered_as_read(argument: &str, text: &str) -> Option<String> {
    let text = text.strip_suffix('\n').unwrap_or(text);
    let mut before: Option<usize> = None;
    let mut lines = 0;
    for line in text.split('\n') {
        let (number, _) = line.split_once('\t')?;
        let count: usize = number.trim_start_matches(' ').parse().ok()?;
        let is_first = before.is_none();
        let follows = before.is_none_or(|before| before.checked_add(1) == Some(count));
        if !follows || !(is_first || number.len() >= NUMBER_WIDTH) {
            return None;
        }
        before = Some(count);
        lines += 1;
    }
    (lines > 1).then(|| {
        format!(
            "every line of {argument} begins with a number and a tab, which is how read_file \
             shows a file. They are not in the file itself, so nothing was changed. Send the \
             call again without them. If the file really must have them, send this same call \
             again and it will be applied."
        )
    })
}

/// What an agent is told that edits a text which is right already, because
/// something fails whose cause is in another place.
const ELSEWHERE: &str = "If something still fails, its cause is not this text: look at the line \
                         and the file that the failure names.";

/// The answer when the old and the new text are the same.
pub(super) fn identical(content: &str, text: &str) -> String {
    match content.find(text) {
        Some(at) => format!(
            "old_string and new_string are the same text, so this edit would change \
             nothing. The file has that text at line {}. If that is what the file should \
             say, it is right already: go on to the next step. {ELSEWHERE} To change it, \
             send a new_string that differs from old_string.",
            line_at(content, at)
        ),
        None => "old_string and new_string are the same text, so this edit would change \
                 nothing. That text is not in the file either. Read the file to see what it \
                 says now, then send the text to replace as old_string and what it should \
                 become as new_string."
            .to_string(),
    }
}

/// The answer when `old` is in the file `count` times and only one
/// replacement was asked for.
pub(super) fn ambiguous(content: &str, old: &str, count: usize) -> String {
    let mut lines: Vec<usize> = content
        .match_indices(old)
        .take(MAX_PLACES)
        .map(|(at, _)| line_at(content, at))
        .collect();
    lines.dedup();
    format!(
        "old_string found {count} times, at {}; use replace_all: true to replace all, or \
         provide more context to make it unique",
        places(&lines, count > MAX_PLACES)
    )
}

/// A warning for a `replace_all` that changed whole words in some places and
/// parts of longer words in others, or `None` when it did not.
///
/// The mix is the sign of an accident: `long` replaced everywhere also
/// turns `longtable` into something else. A call whose every match is part of
/// a longer word, such as renaming a prefix, is taken to be meant, and gets
/// no warning. A letter, a digit or an underscore counts as part of a word.
///
/// `content` is the file before the edit and `new_content` after it; the
/// lines named are where the words are now.
pub(super) fn inside_longer_words(
    content: &str,
    new_content: &str,
    old: &str,
    new: &str,
) -> Option<String> {
    let starts_word = old.chars().next().is_some_and(in_word);
    let ends_word = old.chars().next_back().is_some_and(in_word);
    if !starts_word && !ends_word {
        return None;
    }

    let mut total = 0_usize;
    let mut inside = Vec::new();
    for (nth, (at, _)) in content.match_indices(old).enumerate() {
        total += 1;
        let end = at + old.len();
        let joined_before = starts_word && content[..at].chars().next_back().is_some_and(in_word);
        let joined_after = ends_word && content[end..].chars().next().is_some_and(in_word);
        if joined_before || joined_after {
            inside.push((nth, at));
        }
    }
    if inside.is_empty() || inside.len() == total {
        return None;
    }

    let mut text = format!(
        "{} of the {total} replacements changed part of a longer word:",
        inside.len()
    );
    let mut last_named = None;
    for &(nth, at) in inside.iter().take(MAX_PLACES) {
        let end = at + old.len();
        let word_start = if starts_word {
            at - trailing_word_bytes(&content[..at])
        } else {
            at
        };
        let word_end = if ends_word {
            end + leading_word_bytes(&content[end..])
        } else {
            end
        };
        let was = &content[word_start..word_end];
        let now = format!(
            "{}{new}{}",
            &content[word_start..at],
            &content[end..word_end]
        );
        // Every earlier match moved this one by the difference in length.
        let now_at = at - nth * old.len() + nth * new.len();
        let line = line_at(new_content, now_at.min(new_content.len()));
        if last_named == Some((line, was)) {
            continue;
        }
        last_named = Some((line, was));
        let _ = write!(
            text,
            " line {line} \"{}\" became \"{}\";",
            clipped(was, MAX_WORD_CHARS),
            clipped(&now, MAX_WORD_CHARS)
        );
    }
    if inside.len() > MAX_PLACES {
        let _ = write!(text, " and {} more;", inside.len() - MAX_PLACES);
    }
    text.pop();
    text.push_str(
        ". If that was not meant, change those back, and next time give old_string enough \
         context to match only what you mean instead of using replace_all.",
    );
    Some(text)
}

/// Whether `c` is part of a word: a letter, a digit or an underscore.
fn in_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// How many bytes at the end of `text` belong to one word.
fn trailing_word_bytes(text: &str) -> usize {
    text.chars()
        .rev()
        .take_while(|c| in_word(*c))
        .map(char::len_utf8)
        .sum()
}

/// How many bytes at the start of `text` belong to one word.
fn leading_word_bytes(text: &str) -> usize {
    text.chars()
        .take_while(|c| in_word(*c))
        .map(char::len_utf8)
        .sum()
}

/// The file's lines, without their line endings.
fn file_lines(content: &str) -> Vec<&str> {
    content.lines().collect()
}

/// The 1-based line the byte at `offset` is on.
fn line_at(content: &str, offset: usize) -> usize {
    content.as_bytes()[..offset]
        .iter()
        .filter(|byte| **byte == b'\n')
        .count()
        + 1
}

/// "line 4" or "lines 4 to 6", for 1-based lines.
fn span(first: usize, last: usize) -> String {
    if first == last {
        format!("line {first}")
    } else {
        format!("lines {first} to {last}")
    }
}

/// "line 4", "lines 4 and 9" or "lines 4, 9 and 30", with "and others" when
/// there are more places than were looked up.
fn places(lines: &[usize], more: bool) -> String {
    let numbers: Vec<String> = lines.iter().map(usize::to_string).collect();
    let listed = match numbers.as_slice() {
        [] => return "more than one place".to_string(),
        [only] => return format!("line {only}{}", if more { " and others" } else { "" }),
        [rest @ .., last] if !more => format!("{} and {last}", rest.join(", ")),
        all => format!("{} and others", all.join(", ")),
    };
    format!("lines {listed}")
}

/// One line of the file to quote, and the part of it to show when it is too
/// long to show whole.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Quote {
    /// The 0-based line.
    index: usize,
    /// The character the text of interest starts at.
    start: usize,
    /// The character that has to be in view: where the line first differs
    /// from the text that was wanted, when that is known.
    focus: usize,
}

impl Quote {
    /// A line of interest from its start.
    fn whole(index: usize) -> Self {
        Self {
            index,
            start: 0,
            focus: 0,
        }
    }
}

/// The quoted lines, numbered the way `read_file` numbers them, and whether
/// any of them was cut.
fn excerpt(lines: &[&str], quotes: &[Quote]) -> (String, bool) {
    let last = quotes
        .iter()
        .map(|quote| quote.index + 1)
        .max()
        .unwrap_or(1);
    let width = last.to_string().len().max(4);
    let mut text = String::new();
    let mut any_cut = false;
    for quote in quotes {
        let Some(line) = lines.get(quote.index) else {
            continue;
        };
        let (shown, cut) = part_of(line, quote.start, quote.focus);
        any_cut |= cut;
        if !text.is_empty() {
            text.push('\n');
        }
        let _ = write!(text, "{:>width$}\t{shown}", quote.index + 1);
    }
    (text, any_cut)
}

/// `line` whole when it is short enough, and otherwise the part of it that
/// begins a little before `start` and has `focus` in view, with dots where
/// it was cut. Also whether it was cut.
fn part_of(line: &str, start: usize, focus: usize) -> (String, bool) {
    let count = line.chars().count();
    if count <= MAX_LINE_CHARS {
        return (line.to_string(), false);
    }

    let mut from = start.saturating_sub(LEAD_CHARS);
    if focus + LEAD_CHARS > from + MAX_LINE_CHARS {
        from = focus.saturating_sub(MAX_LINE_CHARS / 3);
    }
    let from = from.min(count - MAX_LINE_CHARS);

    let mut shown = String::new();
    if from > 0 {
        shown.push_str("...");
    }
    shown.extend(line.chars().skip(from).take(MAX_LINE_CHARS));
    if from + MAX_LINE_CHARS < count {
        shown.push_str("...");
    }
    (shown, true)
}

/// `text`, cut to `max` characters with a mark when it was longer.
fn clipped(text: &str, max: usize) -> String {
    match text.char_indices().nth(max) {
        Some((at, _)) => format!("{}...", &text[..at]),
        None => text.to_string(),
    }
}

/// A place in the file that reads as the wanted text once whitespace is left
/// out of both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SameApartFromWhitespace {
    /// The 1-based line it starts on.
    first: usize,
    /// The 1-based line it ends on.
    last: usize,
    /// The character of the first line it starts at.
    start: usize,
}

impl SameApartFromWhitespace {
    /// The lines to quote. In the first, the place where the whitespace of
    /// the file and of `wanted` first differ is kept in view, which matters
    /// when the text sits deep in a long line.
    fn quotes(&self, lines: &[&str], wanted: &str) -> Vec<Quote> {
        let index = self.first - 1;
        let same = lines.get(index).map_or(0, |line| {
            line.chars()
                .skip(self.start)
                .zip(wanted.trim_start().chars())
                .take_while(|(found, wanted)| found == wanted)
                .count()
        });
        let shown = (self.last - self.first + 1).min(MAX_SHOWN_LINES);
        let mut quotes = vec![Quote {
            index,
            start: self.start,
            focus: self.start + same,
        }];
        quotes.extend((index + 1..index + shown).map(Quote::whole));
        quotes
    }
}

/// The first place in the file that reads as `old` once whitespace is left
/// out of both.
///
/// This is what a wrong indent, a tab for spaces, a trailing space or a
/// different line ending looks like: the commonest reasons text that is
/// plainly in the file is not found.
fn find_ignoring_whitespace(content: &str, old: &str) -> Option<SameApartFromWhitespace> {
    let needle: String = old.chars().filter(|c| !c.is_whitespace()).collect();
    if needle.is_empty() {
        return None;
    }

    // The file with its whitespace left out, and where each line starts in it.
    let mut squeezed = String::with_capacity(content.len());
    let mut starts = Vec::new();
    for line in content.split('\n') {
        starts.push(squeezed.len());
        squeezed.extend(line.chars().filter(|c| !c.is_whitespace()));
    }

    let at = squeezed.find(&needle)?;
    // A blank line starts where the next line with text does, so the line
    // that holds an offset is the last one starting at or before it.
    let line_of = |offset: usize| starts.partition_point(|start| *start <= offset);
    let first = line_of(at);

    // Back from the place in the squeezed line to the place in the line.
    let before = squeezed[starts[first - 1]..at].chars().count();
    let start = content
        .split('\n')
        .nth(first - 1)
        .and_then(|line| {
            line.chars()
                .enumerate()
                .filter(|(_, c)| !c.is_whitespace())
                .nth(before)
        })
        .map_or(0, |(index, _)| index);

    Some(SameApartFromWhitespace {
        first,
        last: line_of(at + needle.len() - 1),
        start,
    })
}

/// Where the text most like `old_string` is.
#[derive(Debug, PartialEq, Eq)]
enum Closest {
    /// These lines.
    At(Vec<Quote>),
    /// Nothing in the file is close enough.
    Nowhere,
    /// Nothing is close enough in the part of the file that was searched,
    /// and the rest was too much to search.
    NotInThePartSearched,
}

/// The lines to quote from the place in the file most like `old`.
///
/// The first line of `old` with text on it is compared with every line of
/// the file, and inside a line longer than it with every section of its own
/// length. The few best places are then compared on the lines that follow,
/// so a first line the file has in many places, such as a closing brace,
/// still leads to the right one.
fn closest(lines: &[&str], old: &str) -> Closest {
    closest_within(lines, old, MAX_LINES_SEARCHED, MAX_BYTES_SEARCHED)
}

/// [`closest`], looking at no more than `max_lines` lines and `max_bytes`
/// bytes from the top of the file. The line that crosses the byte limit is
/// searched up to it, so a file that is one enormous line is bounded too.
fn closest_within(lines: &[&str], old: &str, max_lines: usize, max_bytes: usize) -> Closest {
    let mut wanted: Vec<Wanted> = old
        .lines()
        .map(str::trim)
        .skip_while(|line| line.is_empty())
        .take(MAX_SHOWN_LINES)
        .map(Wanted::new)
        .collect();
    let Some((first, rest)) = wanted.split_first_mut() else {
        return Closest::Nowhere;
    };

    let mut room = max_bytes;
    let mut searched_all = lines.len() <= max_lines;
    let mut candidates: Vec<(f64, usize, usize)> = Vec::new();
    for (index, line) in lines.iter().enumerate().take(max_lines) {
        if room == 0 {
            searched_all = false;
            break;
        }
        let line = if line.len() > room {
            searched_all = false;
            let mut end = room;
            while !line.is_char_boundary(end) {
                end -= 1;
            }
            &line[..end]
        } else {
            line
        };
        room -= line.len();
        let (score, start) = first.nearest(line);
        if score >= first.close_enough() {
            candidates.push((score, index, start));
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    candidates.truncate(CANDIDATES);

    let mut best: Option<(f64, usize, usize)> = None;
    for (first_score, index, start) in candidates {
        let following: f64 = rest
            .iter_mut()
            .enumerate()
            .map(|(offset, wanted)| {
                lines
                    .get(index + offset + 1)
                    .map_or(0.0, |line| wanted.nearest(line).0)
            })
            .sum();
        let score = (first_score + following) / (rest.len() + 1) as f64;
        // A first line the file has, followed by lines that are nothing
        // like the rest, is not the place that was meant.
        if score >= CLOSE_ENOUGH && best.is_none_or(|(top, ..)| score > top) {
            best = Some((score, index, start));
        }
    }

    let Some((_, index, start)) = best else {
        return if searched_all {
            Closest::Nowhere
        } else {
            Closest::NotInThePartSearched
        };
    };
    let mut quotes = vec![first.lined_up(lines[index], index, start)];
    for (offset, wanted) in rest.iter_mut().enumerate() {
        let at = index + offset + 1;
        let Some(line) = lines.get(at) else {
            break;
        };
        let (score, start) = wanted.nearest(line);
        quotes.push(if score >= wanted.close_enough() {
            wanted.lined_up(line, at, start)
        } else {
            Quote::whole(at)
        });
    }
    Closest::At(quotes)
}

/// One line of the text that was wanted, ready to be compared with many
/// lines of the file.
///
/// Two texts are compared by the pairs of neighbouring characters they
/// share: twice the shared pairs over the pairs both have, from 0 (nothing
/// shared) to 1 (the same). It is cheap enough to run over every line of a
/// large file, and over every section of a long line.
struct Wanted {
    /// The line's characters, without the whitespace around it.
    chars: Vec<char>,
    /// Its pairs of neighbouring characters, sorted.
    pairs: Vec<(char, char)>,
    /// For each of its pairs, how often the line has it, and how often the
    /// section of the file being looked at does. The second is scratch, and
    /// zero between calls.
    counts: HashMap<(char, char), (u32, u32)>,
}

impl Wanted {
    fn new(line: &str) -> Self {
        let chars: Vec<char> = line.trim().chars().take(MAX_WANTED_CHARS).collect();
        let pairs = sorted_pairs(&chars);
        let mut counts = HashMap::new();
        for pair in &pairs {
            counts.entry(*pair).or_insert((0, 0)).0 += 1;
        }
        Self {
            chars,
            pairs,
            counts,
        }
    }

    /// How alike a line of the file must be to this one to be called close.
    ///
    /// Long texts in the same language share many pairs of characters
    /// whatever they say: two unrelated sentences of 180 characters score
    /// about 0.4, and the best section of a long paragraph reaches 0.5. A
    /// short line cannot do that by chance. So the bar rises with length,
    /// from [`CLOSE_ENOUGH`] to [`CLOSE_ENOUGH_LONG`]. A long line that was
    /// really meant, with a few words changed, scores near 0.9.
    fn close_enough(&self) -> f64 {
        let length = self.chars.len().clamp(SHORT_CHARS, LONG_CHARS);
        let along = (length - SHORT_CHARS) as f64 / (LONG_CHARS - SHORT_CHARS) as f64;
        CLOSE_ENOUGH + along * (CLOSE_ENOUGH_LONG - CLOSE_ENOUGH)
    }

    /// How alike the wanted line and the part of `line` most like it are,
    /// and the character of `line` that part starts at.
    ///
    /// A line no longer than the wanted one is compared whole. A longer one
    /// is compared section by section, each as long as the wanted line, so
    /// a sentence is found in the middle of a paragraph that is one line.
    fn nearest(&mut self, line: &str) -> (f64, usize) {
        let lead = line.chars().take_while(|c| c.is_whitespace()).count();
        // Bounded here as well: the lines after a close first line are
        // compared too, and any of them can be enormous.
        let found: Vec<char> = line.trim().chars().take(MAX_BYTES_SEARCHED).collect();
        if found == self.chars {
            return (1.0, lead);
        }
        if self.chars.len() < 2 || found.len() < 2 {
            return (0.0, lead);
        }
        if found.len() <= self.chars.len() {
            return (self.whole(&found), lead);
        }
        let (score, at) = self.best_section(&found);
        (score, lead + at)
    }

    /// How alike the wanted line and all of `found` are.
    fn whole(&self, found: &[char]) -> f64 {
        let both = (self.pairs.len() + found.len() - 1) as f64;
        // No more pairs can be shared than the shorter text has.
        if 2.0 * (found.len() - 1) as f64 / both < CLOSE_ENOUGH {
            return 0.0;
        }
        let found_pairs = sorted_pairs(found);
        let (mut shared, mut a, mut b) = (0_usize, 0, 0);
        while a < self.pairs.len() && b < found_pairs.len() {
            match self.pairs[a].cmp(&found_pairs[b]) {
                std::cmp::Ordering::Less => a += 1,
                std::cmp::Ordering::Greater => b += 1,
                std::cmp::Ordering::Equal => {
                    shared += 1;
                    a += 1;
                    b += 1;
                }
            }
        }
        2.0 * shared as f64 / both
    }

    /// The section of `found`, as long as the wanted line, that is most like
    /// it: how alike, and the character it starts at. `found` is the longer.
    ///
    /// The section moves along one character at a time, and the count of
    /// shared pairs is kept up as a pair enters and a pair leaves, so the
    /// whole line costs one pass.
    fn best_section(&mut self, found: &[char]) -> (f64, usize) {
        let width = self.chars.len() - 1;
        let mut shared = 0_usize;
        let mut best = (0_usize, 0_usize);
        for entering in 0..found.len() - 1 {
            if let Some((wanted, here)) =
                self.counts.get_mut(&(found[entering], found[entering + 1]))
            {
                *here += 1;
                if *here <= *wanted {
                    shared += 1;
                }
            }
            if entering >= width {
                let leaving = entering - width;
                if let Some((wanted, here)) =
                    self.counts.get_mut(&(found[leaving], found[leaving + 1]))
                {
                    if *here <= *wanted {
                        shared -= 1;
                    }
                    *here -= 1;
                }
            }
            if entering + 1 >= width && shared > best.0 {
                best = (shared, entering + 1 - width);
            }
        }
        for (_, here) in self.counts.values_mut() {
            *here = 0;
        }
        (best.0 as f64 / width as f64, best.1)
    }

    /// The quote for `line`, whose part most like the wanted line starts
    /// near the character `start`.
    ///
    /// The exact start is the place nearby from which the file and the
    /// wanted line agree for longest, and the place they stop agreeing is
    /// what the quote keeps in view: in a long line, that is where the
    /// reader has to look.
    fn lined_up(&self, line: &str, index: usize, start: usize) -> Quote {
        // Only the stretch around `start` is looked at, however long the
        // line is.
        let from = start.saturating_sub(ALIGN_REACH);
        let nearby: Vec<char> = line
            .chars()
            .skip(from)
            .take(2 * ALIGN_REACH + self.chars.len())
            .collect();
        let mut best = (0_usize, start);
        for offset in 0..=(2 * ALIGN_REACH).min(nearby.len()) {
            let same = nearby[offset..]
                .iter()
                .zip(&self.chars)
                .take_while(|(found, wanted)| found == wanted)
                .count();
            if same > best.0 {
                best = (same, from + offset);
            }
        }
        let (same, at) = best;
        if same < MIN_ALIGNED_CHARS {
            return Quote {
                index,
                start,
                focus: start,
            };
        }
        Quote {
            index,
            start: at,
            focus: if same < self.chars.len() {
                at + same
            } else {
                at
            },
        }
    }
}

/// The pairs of neighbouring characters in `chars`, sorted.
fn sorted_pairs(chars: &[char]) -> Vec<(char, char)> {
    let mut pairs: Vec<(char, char)> = chars.windows(2).map(|pair| (pair[0], pair[1])).collect();
    pairs.sort_unstable();
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILE: &str = "\
fn area(width: u32, height: u32) -> u32 {
    let total = width * height;
    total
}

fn perimeter(width: u32, height: u32) -> u32 {
    2 * (width + height)
}
";

    /// No answer may carry the runs of spaces a lost line continuation
    /// leaves behind.
    #[track_caller]
    fn tidy(answer: &str) {
        for line in answer.lines().filter(|line| !line.contains('\t')) {
            assert!(!line.contains("  "), "a run of spaces in {line:?}");
        }
    }

    #[test]
    fn text_that_differs_only_in_indentation_is_pointed_at() {
        let answer = not_found(
            FILE,
            "let total = width * height;\ntotal",
            "let total = width * height * 2;\ntotal",
        );

        assert_eq!(
            answer,
            "old_string was not found exactly, so nothing was changed. But lines 2 to 3 \
             have the same text with different whitespace:\n   \
             2\t    let total = width * height;\n   3\t    total\n\
             Copy old_string from the file exactly, spaces, tabs and line breaks included."
        );
    }

    #[test]
    fn tabs_and_windows_line_endings_are_named() {
        let tabbed = "if ready {\n\tgo();\n}\n";
        let answer = not_found(
            tabbed,
            "if ready {\n    go();\n}",
            "if ready {\n    stop();\n}",
        );
        assert!(answer.contains("lines 1 to 3 have"), "{answer}");
        assert!(answer.contains("(the file uses tabs there)"), "{answer}");

        let windows = "one\r\ntwo\r\nthree\r\n";
        let answer = not_found(windows, "one\ntwo", "one\n2");
        assert!(answer.contains("lines 1 to 2 have"), "{answer}");
        assert!(answer.contains("end with \\r\\n"), "{answer}");
        assert!(
            !answer.contains('\r'),
            "quoted lines are shown bare: {answer:?}"
        );
    }

    #[test]
    fn text_that_starts_inside_a_line_is_still_found_apart_from_whitespace() {
        let answer = not_found(FILE, "2*(width+height)", "2 * width + 2 * height");

        assert!(answer.contains("But line 7 has the same text"), "{answer}");
        assert!(
            answer.contains("   7\t    2 * (width + height)"),
            "{answer}"
        );
    }

    #[test]
    fn a_replacement_that_is_already_in_the_file_is_said_to_be_made() {
        let edited = FILE.replace("width * height", "width.saturating_mul(height)");
        let answer = not_found(
            &edited,
            "let total = width * height;",
            "let total = width.saturating_mul(height);",
        );

        assert_eq!(
            answer,
            "old_string was not found in the file, so nothing was changed. new_string is \
             already there, at line 2, so this edit looks already made. Do not send it \
             again. If the file still needs a change, read it around line 2 first."
        );
    }

    #[test]
    fn an_edit_that_removes_text_is_not_called_already_made_for_the_text_it_keeps() {
        // The edit keeps the first line and deletes the second, which it
        // misspells. The line it keeps is in the file, and the line it meant
        // to delete is still there too.
        let answer = not_found(
            FILE,
            "    let total = width * height;\n    totl",
            "    let total = width * height;",
        );

        assert!(!answer.contains("already"), "{answer}");
        assert!(
            answer.contains("The closest text is at lines 2 to 3"),
            "{answer}"
        );
        assert!(answer.contains("   3\t    total"), "{answer}");
    }

    #[test]
    fn a_short_replacement_found_by_chance_is_not_called_already_made() {
        // `}` is in the file, and says nothing about this edit.
        let answer = not_found(FILE, "fn volume() {}", "}");

        assert!(!answer.contains("already"), "{answer}");
    }

    #[test]
    fn the_closest_lines_are_shown_with_their_numbers() {
        let answer = not_found(
            FILE,
            "fn perimeter(w: u32, h: u32) -> u32 {\n    2 * (w + h)\n}",
            "fn perimeter(w: u32, h: u32) -> u32 {\n    2 * w + 2 * h\n}",
        );

        assert_eq!(
            answer,
            "old_string was not found in the file, so nothing was changed. The closest \
             text is at lines 6 to 8:\n   \
             6\tfn perimeter(width: u32, height: u32) -> u32 {\n   \
             7\t    2 * (width + height)\n   8\t}\n\
             Copy old_string from the file exactly, or read the file again if this is \
             not the place you meant."
        );
    }

    #[test]
    fn a_first_line_found_in_many_places_leads_to_the_place_the_rest_matches() {
        let file = "\
if a {
    first();
}
if a {
    second();
}
if a {
    third();
}
";
        let answer = not_found(file, "if a {\n    secnod();\n}", "if a {\n    done();\n}");

        assert!(answer.contains("lines 4 to 6"), "{answer}");
        assert!(answer.contains("   5\t    second();"), "{answer}");
    }

    #[test]
    fn text_unlike_anything_in_the_file_says_so() {
        let answer = not_found(FILE, "SELECT name FROM users", "SELECT id FROM users");

        assert_eq!(
            answer,
            "old_string was not found in the file, so nothing was changed, and nothing in \
             the file is close to it. Read the file again before the next edit: it may \
             not say what you expect."
        );
    }

    #[test]
    fn an_empty_file_is_called_empty() {
        let answer = not_found("\n", "anything at all", "something else");

        assert!(answer.ends_with("The file is empty."), "{answer}");
    }

    #[test]
    fn a_long_passage_is_quoted_only_in_part() {
        let file: String = (1..=40).map(|n| format!("    step_{n}();\n")).collect();
        let old: String = (1..=40).map(|n| format!("step_{n}();\n")).collect();

        let answer = not_found(&file, &old, "nothing");

        assert!(answer.contains("lines 1 to 40 have"), "{answer}");
        assert_eq!(
            answer.lines().filter(|line| line.contains('\t')).count(),
            MAX_SHOWN_LINES,
            "{answer}"
        );
    }

    #[test]
    fn a_very_long_line_is_cut_around_the_place_it_differs() {
        let file = format!("let data = \"{}\";\n", "x".repeat(1000));
        let old = format!("let data = \"{}y\";", "x".repeat(999));
        let answer = not_found(&file, &old, "let data = \"\";");

        assert!(answer.len() < 600, "{} bytes", answer.len());
        // The two agree for a thousand characters; the end is where to look.
        assert!(answer.contains("   1\t...xxx"), "{answer}");
        assert!(answer.contains("xxx\";\nCopy old_string"), "{answer}");
        assert!(
            answer.ends_with("Long lines are cut at the dots."),
            "{answer}"
        );
    }

    /// A paragraph kept on one line, as prose and LaTeX often are: about
    /// 1,500 characters, with the sentence of interest in the middle.
    fn paragraph() -> String {
        let filler = "The quick brown fox jumps over the lazy dog near the old stone bridge. ";
        format!(
            "{}She answered every question with great knowledge and uncommon patience. {}",
            filler.repeat(10),
            filler.repeat(10)
        )
    }

    #[test]
    fn a_sentence_inside_a_long_line_is_found_and_that_part_is_quoted() {
        let file = format!("\\section{{One}}\n\n{}\n\n\\section{{Two}}\n", paragraph());
        let answer = not_found(
            &file,
            "She answered every question with great sagacity and uncommon patience.",
            "She answered each question wisely and patiently.",
        );

        assert!(
            answer.contains("The closest text is at line 3:"),
            "{answer}"
        );
        assert!(
            answer.contains("answered every question with great knowledge and uncommon patience."),
            "the part that is close is quoted, with the file's own word: {answer}"
        );
        assert!(answer.contains("   3\t..."), "{answer}");
        assert!(
            answer.ends_with("Long lines are cut at the dots."),
            "{answer}"
        );
        assert!(answer.len() < 600, "{} bytes", answer.len());
    }

    #[test]
    fn a_whole_long_line_with_one_word_wrong_is_quoted_where_it_differs() {
        let file = format!("{}\n", paragraph());
        let old = paragraph().replace("knowledge", "sagacity");

        let answer = not_found(&file, &old, "A shorter paragraph altogether.");

        assert!(
            answer.contains("The closest text is at line 1:"),
            "{answer}"
        );
        assert!(
            answer.contains("with great knowledge and uncommon"),
            "the place the two part ways is in view: {answer}"
        );
        assert!(answer.len() < 600, "{} bytes", answer.len());
    }

    #[test]
    fn text_deep_in_a_long_line_with_other_whitespace_is_quoted_there() {
        let file = format!("{}\n", paragraph());
        let answer = not_found(
            &file,
            "with great  knowledge and\nuncommon patience.",
            "with patience.",
        );

        assert!(
            answer.contains("But line 1 has the same text with different whitespace"),
            "{answer}"
        );
        assert!(
            answer.contains("with great knowledge and uncommon patience."),
            "{answer}"
        );
        assert!(answer.contains("   1\t..."), "{answer}");
        assert!(
            answer.ends_with("Long lines are cut at the dots."),
            "{answer}"
        );
    }

    #[test]
    fn a_line_break_spelled_as_a_backslash_and_a_letter_is_named() {
        let answer = not_found(
            FILE,
            "    let total = width * height;\\n    total",
            "    width * height",
        );

        assert_eq!(
            answer,
            "old_string was not found in the file, so nothing was changed. It has a \
             backslash followed by the letter n where the file has none. With that read \
             as a real line break, the text is at lines 2 to 3:\n   \
             2\t    let total = width * height;\n   3\t    total\n\
             Send line breaks and tabs as the characters themselves, not as a backslash \
             and a letter."
        );
    }

    #[test]
    fn a_tab_spelled_as_a_backslash_and_a_letter_is_named() {
        let file = "if ready {\n\tgo();\n}\n";

        let answer = not_found(file, "if ready {\\n\\tgo();", "if ready {\\n\\tstop();");
        assert!(
            answer.contains("a backslash followed by the letter n or t where the file has none"),
            "{answer}"
        );
        assert!(
            answer.contains(
                "With those read as real line breaks and tabs, the text is at lines 1 to 2:"
            ),
            "{answer}"
        );

        let answer = not_found(file, "\\tgo();", "\\tstop();");
        assert!(
            answer.contains("With that read as a real tab, the text is at line 2:"),
            "{answer}"
        );
    }

    #[test]
    fn a_spelled_line_break_with_other_whitespace_wrong_too_says_both() {
        let answer = not_found(
            FILE,
            "let total = width * height;\\ntotal",
            "width * height",
        );

        assert!(
            answer.contains(
                "With that read as a real line break, the same text with different \
                 whitespace is at lines 2 to 3:"
            ),
            "{answer}"
        );
    }

    #[test]
    fn a_backslash_and_a_letter_the_file_really_has_is_not_taken_for_a_line_break() {
        // LaTeX is full of them. The typo is elsewhere, and the answer is
        // the closest text, not a word about line breaks.
        let file = "\\noindent The first paragraph.\n\\textbf{Bold} and \\newline more.\n";

        let answer = not_found(file, "\\noindent The frist paragraph.", "\\noindent One.");
        assert!(!answer.contains("backslash"), "{answer}");
        assert!(
            answer.contains("The closest text is at line 1:"),
            "{answer}"
        );

        let answer = not_found(
            file,
            "\\textbf{Bold} and \\newline mroe.",
            "\\textbf{Bold}.",
        );
        assert!(!answer.contains("backslash"), "{answer}");
        assert!(
            answer.contains("The closest text is at line 2:"),
            "{answer}"
        );
    }

    #[test]
    fn a_file_too_large_to_search_is_not_said_to_hold_nothing_close() {
        let file: String = (0..MAX_LINES_SEARCHED + 10)
            .map(|n| format!("row {n}\n"))
            .collect();

        let answer = not_found(&file, "SELECT name FROM users", "SELECT id FROM users");

        assert_eq!(
            answer,
            "old_string was not found in the file, so nothing was changed. The file is too \
             large to look through all of it for the closest text, and nothing in the part \
             that was searched is close. Read the part you mean to change before the next \
             edit."
        );
    }

    #[test]
    fn the_search_stops_at_its_limits_and_says_when_it_did() {
        let lines = ["alpha beta", "gamma delta", "the wanted text here", "omega"];
        let wanted = "the wanted test here";

        // Within the limits the text is found, and nothing close is nothing.
        assert!(matches!(
            closest_within(&lines, wanted, 10, 1000),
            Closest::At(_)
        ));
        assert_eq!(
            closest_within(&lines, "zzzz yyyy", 10, 1000),
            Closest::Nowhere
        );

        // Past the line limit, or the byte limit, it is not looked at.
        assert_eq!(
            closest_within(&lines, wanted, 2, 1000),
            Closest::NotInThePartSearched
        );
        assert_eq!(
            closest_within(&lines, wanted, 10, 15),
            Closest::NotInThePartSearched
        );
        // A file searched to its very end has nothing left to be unsure of.
        let all: usize = lines.iter().map(|line| line.len()).sum();
        assert_eq!(
            closest_within(&lines, "zzzz yyyy", 4, all),
            Closest::Nowhere
        );
    }

    #[test]
    fn one_enormous_line_is_searched_as_far_as_the_limit() {
        let line = format!("{} ", paragraph()).repeat(4);
        let sentence = "with great sagacity and uncommon patience.";
        let at = line.find("with great knowledge").expect("the sentence");

        // The limit falls after the sentence: it is found.
        assert!(matches!(
            closest_within(&[&line], sentence, 10, at + 200),
            Closest::At(_)
        ));
        // The limit falls before it: the rest of the line is not looked at.
        assert_eq!(
            closest_within(&[&line], sentence, 10, at - 200),
            Closest::NotInThePartSearched
        );
        // A limit inside a character is moved back to the character's start.
        assert_eq!(
            closest_within(&["ééééé"], "zzzz yyyy", 10, 3),
            Closest::NotInThePartSearched
        );
    }

    #[test]
    fn looking_inside_one_long_line_leaves_nothing_behind_for_the_next() {
        let line = paragraph();
        let mut wanted = Wanted::new("with great sagacity and uncommon patience.");

        let first = wanted.nearest(&line);
        let again = wanted.nearest(&line);

        assert_eq!(first, again);
        assert!(first.0 > 0.7, "{first:?}");
        assert!(wanted.counts.values().all(|(_, here)| *here == 0));
    }

    #[test]
    fn a_short_line_is_shown_whole_wherever_the_text_of_interest_is() {
        assert_eq!(
            part_of("let x = 1;", 4, 8),
            ("let x = 1;".to_string(), false)
        );
    }

    #[test]
    fn the_part_shown_of_a_long_line_has_dots_only_where_it_was_cut() {
        let line: String = ('a'..='z').cycle().take(400).collect();

        let (start, _) = part_of(&line, 0, 0);
        assert!(
            !start.starts_with("...") && start.ends_with("..."),
            "{start}"
        );
        assert_eq!(start.chars().count(), MAX_LINE_CHARS + 3);

        let (middle, _) = part_of(&line, 200, 200);
        assert!(
            middle.starts_with("...") && middle.ends_with("..."),
            "{middle}"
        );
        assert_eq!(middle.chars().nth(3 + LEAD_CHARS), line.chars().nth(200));

        let (end, cut) = part_of(&line, 390, 399);
        assert!(end.starts_with("...") && !end.ends_with("..."), "{end}");
        assert!(end.ends_with(&line[390..]) && cut, "{end}");
    }

    #[test]
    fn the_same_text_twice_says_nothing_would_change_and_where_the_text_is() {
        assert_eq!(
            identical(FILE, "    total\n"),
            "old_string and new_string are the same text, so this edit would change \
             nothing. The file has that text at line 3. If that is what the file should \
             say, it is right already: go on to the next step. If something still fails, its \
             cause is not this text: look at the line and the file that the failure names. To \
             change it, send a new_string that differs from old_string."
        );
    }

    #[test]
    fn the_same_edit_sent_again_is_counted_and_shown_the_lines_as_they_are() {
        let first = identical(FILE, "    total");
        let again = identical_again(FILE, "    total", 1);
        tidy(&again);
        assert_ne!(first, again, "a repeat is answered differently");
        assert!(
            again.starts_with("The same edit again, refused 2 times now."),
            "{again}"
        );
        // The line, with the one before and the one after, as read_file
        // would number them.
        assert!(
            again.contains("at line 3 says:\n   2\t    let total = width * height;\n   3\t    total\n   4\t}\n"),
            "{again}"
        );
        assert!(
            again.contains("new_string must be the new wording"),
            "{again}"
        );
        assert!(identical_again(FILE, "    total", 4).contains("refused 5 times"));

        // Text of several lines is shown from its first, in the room there is.
        let lines = identical_again(FILE, "    let total = width * height;\n    total\n", 1);
        assert!(lines.contains("at lines 2 to 3 says:\n   1\t"), "{lines}");

        // Text the file does not have cannot be shown.
        let gone = identical_again(FILE, "fn volume()", 2);
        tidy(&gone);
        assert!(
            gone.contains("refused 3 times") && gone.contains("does not have it"),
            "{gone}"
        );

        // A repeat stays short however much text it carries.
        let long = format!("{}\n", "a line of the file\n".repeat(40));
        let answer = identical_again(&long, &long, 1);
        assert!(answer.lines().count() <= MAX_SHOWN_LINES + 2, "{answer}");
    }

    #[test]
    fn a_text_with_the_line_numbers_of_a_reading_is_refused() {
        let numbered = |text: &str| numbered_as_read("content", text);
        let read = "   1\tdef a():\n   2\t    return 1\n   3\t\n";
        let why = numbered(read).expect("it is refused");
        assert!(why.contains("every line of content") && why.contains("this same call again"));
        assert!(numbered(read.trim_start()).is_some());
        assert!(numbered(" 999\ta\n1000\tb").is_some());
        for text in [
            "1\tAnn\n2\tBob\n",
            "   1\tone line",
            "   1\ta\n   3\tb",
            "   1\ta\nb",
            "   1. a\n   2. b",
            "",
        ] {
            assert_eq!(numbered(text), None, "{text:?}");
        }
    }

    #[test]
    fn a_text_that_ends_with_the_start_of_the_next_argument_is_refused() {
        const FIELDS: [&str; 4] = ["old_string", "new_string", "replace_all", "path"];
        // What a call that ran two arguments together leaves at the end.
        for text in [
            "<td>creative</td>,old_string:",
            "<td>creative</td>, old_string: ",
            "<td>creative</td>,\"old_string\":",
            "<td>creative</td>\",\"old_string\":\"",
            "<td>creative</td>, 'new_string' = '",
            "done,replace_all:\n",
            "done ,path=",
        ] {
            let why = garbled_end("new_string", text, &FIELDS);
            assert!(why.is_some(), "{text:?}");
            tidy(&why.unwrap());
        }
        let why = garbled_end("new_string", "<td>creative</td>,old_string:", &FIELDS).unwrap();
        assert!(why.contains("ends with `,old_string:`"), "{why}");
        assert!(
            why.contains("`old_string` as an argument of its own"),
            "{why}"
        );

        // The same words as text, which code about this tool is full of.
        for text in [
            "let args = json!({\"path\": path, \"old_string\": old});",
            "struct Edit { path: String, old_string: String }",
            "    old_string: String,",
            "edit(path, old_string: \"a\")",
            "The fields are path, old_string:\n  the text to replace",
            "see old_string:",
            "\"old_string\":",
            "a, b, old_strings:",
            "- path:",
            "",
            ",",
        ] {
            assert_eq!(garbled_end("new_string", text, &FIELDS), None, "{text:?}");
        }
    }

    #[test]
    fn a_long_text_only_weakly_like_a_line_is_said_to_be_like_nothing() {
        // Two sentences that share a language and nothing else. The best
        // section of the paragraph is half like the text by its pairs of
        // characters, which says nothing in a text this long.
        let paragraph = "When the tide goes out the children walk along the shore collecting \
            shells and smooth stones, and their grandmother watches from the bench near the \
            lighthouse with a thermos of tea. The proposed method achieves a substantial \
            improvement over the baseline in all three benchmark settings, as the table shows. \
            Copyright 2024 Example Corporation. All rights reserved. Contact us at the address \
            below for licensing.";
        let wanted = "The quarterly report shows that revenue grew by twelve percent while \
            operating costs remained flat, which the board attributed to the new procurement \
            process introduced in the spring.";
        let file = format!("# Notes\n\n{paragraph}\n");
        let answer = not_found(&file, wanted, "something else entirely, never in the file");
        assert!(
            answer.contains("nothing in the file is close to it"),
            "{answer}"
        );

        // The same long text with a few words changed is still found.
        let file = format!(
            "# Notes\n\n{paragraph} The quarterly report shows that revenue grew by eleven \
             percent while operating costs stayed flat, which the board credited to the new \
             procurement process introduced in spring.\n"
        );
        let answer = not_found(&file, wanted, "something else entirely, never in the file");
        assert!(answer.contains("The closest text is at line 3"), "{answer}");

        // A first line the file has, followed by lines that are nothing
        // like the rest, is not the place either.
        let wanted = "}\n\nfn volume(width: u32, height: u32, depth: u32) -> u32 {\n    width * height * depth\n}";
        let file = "struct Unrelated;\n\nimpl Unrelated {\n}\n// The end of the file.\n";
        let answer = not_found(file, wanted, "something else entirely, never in the file");
        assert!(
            answer.contains("nothing in the file is close to it"),
            "{answer}"
        );
    }

    #[test]
    fn the_same_text_twice_that_is_not_in_the_file_says_that_too() {
        let answer = identical(FILE, "fn volume()");

        assert!(answer.contains("would change nothing"), "{answer}");
        assert!(answer.contains("not in the file either"), "{answer}");
        tidy(&answer);
    }

    #[test]
    fn text_found_more_than_once_says_where() {
        assert_eq!(
            ambiguous(FILE, "width", 6),
            "old_string found 6 times, at lines 1, 2, 6, 7 and others; use replace_all: \
             true to replace all, or provide more context to make it unique"
        );
        assert_eq!(
            ambiguous(FILE, "-> u32", 2),
            "old_string found 2 times, at lines 1 and 6; use replace_all: true to replace \
             all, or provide more context to make it unique"
        );
        assert!(ambiguous("a a a\n", "a", 3).contains("at line 1;"));
    }

    #[test]
    fn a_replace_all_that_also_changed_longer_words_says_which() {
        let before = "long text\n\\begin{longtable}\nhow long\nbelong\n";
        let after = before.replace("long", "short");

        let warning = inside_longer_words(before, &after, "long", "short").expect("a warning");

        assert_eq!(
            warning,
            "2 of the 4 replacements changed part of a longer word: line 2 \"longtable\" \
             became \"shorttable\"; line 4 \"belong\" became \"beshort\". If that was not \
             meant, change those back, and next time give old_string enough context to \
             match only what you mean instead of using replace_all."
        );
    }

    #[test]
    fn the_lines_named_are_where_the_words_are_after_the_edit() {
        // Each replacement adds a line, so the second word moves down one.
        let before = "cat\nconcat\n";
        let after = before.replace("cat", "kit\nten");

        let warning = inside_longer_words(before, &after, "cat", "kit\nten").expect("a warning");

        assert!(warning.contains("line 3 \"concat\""), "{warning}");
    }

    #[test]
    fn whole_words_only_and_parts_of_words_only_are_both_taken_as_meant() {
        // Every match is a word of its own.
        let whole = "long text\nhow long\n";
        assert!(
            inside_longer_words(whole, &whole.replace("long", "short"), "long", "short").is_none()
        );

        // Renaming a prefix: every match is part of a longer word.
        let prefix = "old_name = 1\nold_size = 2\n";
        assert!(
            inside_longer_words(prefix, &prefix.replace("old_", "new_"), "old_", "new_").is_none()
        );

        // Text that neither starts nor ends in a word cannot join one.
        let marks = "a -> b\nc->d\n";
        assert!(inside_longer_words(marks, &marks.replace("->", "=>"), "->", "=>").is_none());
    }

    #[test]
    fn only_the_side_that_is_a_word_can_join_a_longer_one() {
        // `(x` starts with a bracket, so `f(x` is no longer word; `(xs` is.
        let before = "f(x)\ng(xs)\n";
        let after = before.replace("(x", "(y");

        let warning = inside_longer_words(before, &after, "(x", "(y").expect("a warning");

        assert!(warning.starts_with("1 of the 2 replacements"), "{warning}");
        assert!(
            warning.contains("line 2 \"(xs\" became \"(ys\""),
            "{warning}"
        );
    }

    #[test]
    fn many_longer_words_are_counted_rather_than_listed() {
        let before: String = (0..9).map(|n| format!("ab{n} ab\n")).collect();
        let after = before.replace("ab", "cd");

        let warning = inside_longer_words(&before, &after, "ab", "cd").expect("a warning");

        assert!(warning.starts_with("9 of the 18 replacements"), "{warning}");
        assert!(
            warning.contains("line 5 \"ab4\" became \"cd4\"; and 4 more."),
            "{warning}"
        );
        assert!(!warning.contains("line 6"), "{warning}");
    }

    #[test]
    fn words_outside_ascii_are_handled_whole() {
        let before = "été\nétés\n";
        let after = before.replace("été", "hiver");

        let warning = inside_longer_words(before, &after, "été", "hiver").expect("a warning");

        assert!(
            warning.contains("line 2 \"étés\" became \"hivers\""),
            "{warning}"
        );
    }

    #[test]
    fn no_answer_has_runs_of_spaces() {
        tidy(&not_found(FILE, "total", "sum"));
        tidy(&not_found(
            FILE,
            "fn perimeter(w: u32)",
            "fn perimeter(width: u64)",
        ));
        tidy(&not_found(
            FILE,
            "SELECT name FROM users",
            "SELECT id FROM users",
        ));
        tidy(&not_found("", "anything at all", "something else"));
        tidy(&identical(FILE, "total"));
        tidy(&ambiguous(FILE, "width", 6));
    }
}
