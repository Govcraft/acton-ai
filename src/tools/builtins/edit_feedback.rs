//! What `edit_file` tells the model about an edit that could not be made, or
//! that changed more than it may have meant.
//!
//! A model that is told only "not found" has nothing to act on, and the usual
//! next move is the same call again. Each answer here says what the file
//! holds instead, with line numbers, and what to do about it:
//!
//! - text that is not in the file: the lines that differ from it only in
//!   whitespace, or word that the replacement is already there, or the
//!   closest lines the file has;
//! - old and new text that are the same: that nothing would change, and
//!   whether the file already has that text;
//! - text found more than once: where;
//! - a `replace_all` that also changed parts of longer words: which ones.
//!
//! Everything here is a pure function of the file's content and the call's
//! arguments, so it is tested without a file or a runtime. The answers are
//! kept to a few lines: they are read by a model with a budget, and shown to
//! a person in the chat.

use std::fmt::Write as _;

/// The most lines of the file one answer quotes.
const MAX_SHOWN_LINES: usize = 6;

/// The most characters of one quoted line.
const MAX_LINE_CHARS: usize = 160;

/// The most places one answer names.
const MAX_PLACES: usize = 5;

/// The most characters of one word quoted from the file.
const MAX_WORD_CHARS: usize = 40;

/// How long a replacement has to be before finding it in the file says
/// anything. A short one, such as `}` or `x = 2`, is there by chance too
/// often to be read as "this edit is already made".
const MIN_TELLING_CHARS: usize = 12;

/// How alike two lines have to be, from 0 to 1, for one to be shown as the
/// closest thing to the other.
const CLOSE_ENOUGH: f64 = 0.5;

/// How many lines of a file are searched for the closest text.
const MAX_LINES_SEARCHED: usize = 50_000;

/// How many places that resemble the first line are compared on the lines
/// that follow it.
const CANDIDATES: usize = 5;

/// The answer when `old` is not in the file.
pub(super) fn not_found(content: &str, old: &str, new: &str) -> String {
    let lines = file_lines(content);

    if let Some((first, last)) = find_ignoring_whitespace(content, old) {
        let shown = (last - first + 1).min(MAX_SHOWN_LINES);
        let quoted = &lines[first - 1..first - 1 + shown];
        let why = if quoted.iter().any(|line| line.contains('\t')) && !old.contains('\t') {
            " (the file uses tabs there)"
        } else if content.contains("\r\n") && !old.contains('\r') {
            " (the file's lines end with \\r\\n)"
        } else {
            ""
        };
        let has = if first == last { "has" } else { "have" };
        return format!(
            "old_string was not found exactly, so nothing was changed. But {} {has} the \
             same text with different whitespace{why}:\n{}\nCopy old_string from the file \
             exactly, spaces, tabs and line breaks included.",
            span(first, last),
            excerpt(&lines, first - 1, shown),
        );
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
        Some((first, shown)) => format!(
            "old_string was not found in the file, so nothing was changed. The closest \
             text is at {}:\n{}\nCopy old_string from the file exactly, or read the file \
             again if this is not the place you meant.",
            span(first + 1, first + shown),
            excerpt(&lines, first, shown),
        ),
        None => "old_string was not found in the file, so nothing was changed, and no line \
                 in the file is close to it. Read the file again before the next edit: it \
                 may not say what you expect."
            .to_string(),
    }
}

/// The answer when the old and the new text are the same.
pub(super) fn identical(content: &str, text: &str) -> String {
    match content.find(text) {
        Some(at) => format!(
            "old_string and new_string are the same text, so this edit would change \
             nothing. The file has that text at line {}. If that is what the file should \
             say, there is nothing to edit here: go on to the next step. To change it, \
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

/// `count` lines of the file from the 0-based `first`, numbered the way
/// `read_file` numbers them.
fn excerpt(lines: &[&str], first: usize, count: usize) -> String {
    let last = (first + count).min(lines.len());
    let width = last.to_string().len().max(4);
    let mut text = String::new();
    for (index, line) in lines.iter().enumerate().take(last).skip(first) {
        if !text.is_empty() {
            text.push('\n');
        }
        let _ = write!(
            text,
            "{:>width$}\t{}",
            index + 1,
            clipped(line, MAX_LINE_CHARS)
        );
    }
    text
}

/// `text`, cut to `max` characters with a mark when it was longer.
fn clipped(text: &str, max: usize) -> String {
    match text.char_indices().nth(max) {
        Some((at, _)) => format!("{}...", &text[..at]),
        None => text.to_string(),
    }
}

/// The 1-based first and last line of the first place in the file that reads
/// as `old` once whitespace is left out of both.
///
/// This is what a wrong indent, a tab for spaces, a trailing space or a
/// different line ending looks like: the commonest reasons text that is
/// plainly in the file is not found.
fn find_ignoring_whitespace(content: &str, old: &str) -> Option<(usize, usize)> {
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
    Some((line_of(at), line_of(at + needle.len() - 1)))
}

/// The 0-based first line, and how many lines to show, of the place in the
/// file most like `old`. `None` when nothing is close enough.
///
/// The first line of `old` with text on it is compared with every line of
/// the file. The few best places are then compared on the lines that follow,
/// so a first line the file has in many places, such as a closing brace,
/// still leads to the right one.
fn closest(lines: &[&str], old: &str) -> Option<(usize, usize)> {
    let wanted: Vec<&str> = old
        .lines()
        .map(str::trim)
        .skip_while(|line| line.is_empty())
        .take(MAX_SHOWN_LINES)
        .collect();
    let first = wanted.first()?;
    let first_pairs = pairs(first);

    let mut candidates: Vec<(f64, usize)> = lines
        .iter()
        .take(MAX_LINES_SEARCHED)
        .enumerate()
        .map(|(index, line)| (likeness(first, &first_pairs, line.trim()), index))
        .filter(|(score, _)| *score >= CLOSE_ENOUGH)
        .collect();
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    candidates.truncate(CANDIDATES);

    let mut best: Option<(f64, usize)> = None;
    for (first_score, index) in candidates {
        let rest: f64 = wanted
            .iter()
            .enumerate()
            .skip(1)
            .map(|(offset, line)| {
                lines
                    .get(index + offset)
                    .map_or(0.0, |found| likeness(line, &pairs(line), found.trim()))
            })
            .sum();
        let score = (first_score + rest) / wanted.len() as f64;
        if best.is_none_or(|(top, _)| score > top) {
            best = Some((score, index));
        }
    }

    let (_, index) = best?;
    Some((index, wanted.len().min(lines.len() - index)))
}

/// The pairs of neighbouring characters in `text`, sorted.
fn pairs(text: &str) -> Vec<(char, char)> {
    let mut pairs: Vec<(char, char)> = text
        .chars()
        .take(MAX_LINE_CHARS)
        .zip(text.chars().take(MAX_LINE_CHARS).skip(1))
        .collect();
    pairs.sort_unstable();
    pairs
}

/// How alike two lines are, from 0 (nothing shared) to 1 (the same): twice
/// the pairs of neighbouring characters they share, over the pairs both
/// have. Cheap enough to run over every line of a large file.
fn likeness(wanted: &str, wanted_pairs: &[(char, char)], found: &str) -> f64 {
    if wanted == found {
        return 1.0;
    }
    let found_pairs = pairs(found);
    if wanted_pairs.is_empty() || found_pairs.is_empty() {
        return 0.0;
    }

    let (mut shared, mut a, mut b) = (0_usize, 0, 0);
    while a < wanted_pairs.len() && b < found_pairs.len() {
        match wanted_pairs[a].cmp(&found_pairs[b]) {
            std::cmp::Ordering::Less => a += 1,
            std::cmp::Ordering::Greater => b += 1,
            std::cmp::Ordering::Equal => {
                shared += 1;
                a += 1;
                b += 1;
            }
        }
    }
    2.0 * shared as f64 / (wanted_pairs.len() + found_pairs.len()) as f64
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
            "old_string was not found in the file, so nothing was changed, and no line in \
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
    fn a_very_long_line_is_cut() {
        let file = format!("let data = \"{}\";\n", "x".repeat(1000));
        let old = format!("let data = \"{}y\";", "x".repeat(999));
        let answer = not_found(&file, &old, "let data = \"\";");

        assert!(answer.len() < 600, "{} bytes", answer.len());
        assert!(answer.contains("xxx...\n"), "{answer}");
    }

    #[test]
    fn the_same_text_twice_says_nothing_would_change_and_where_the_text_is() {
        assert_eq!(
            identical(FILE, "    total\n"),
            "old_string and new_string are the same text, so this edit would change \
             nothing. The file has that text at line 3. If that is what the file should \
             say, there is nothing to edit here: go on to the next step. To change it, \
             send a new_string that differs from old_string."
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
