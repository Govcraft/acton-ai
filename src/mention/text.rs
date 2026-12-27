//! Mentions as they stand in a text: finding, reading and writing them.

use std::ops::Range;
use std::path::{Component, Path};

/// A mention in a text: the one a cursor is in, as [`mention_at`] finds it,
/// or one of a finished text, as [`mentions_in`] does.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Mention {
    /// Its bytes in the text, from the `@` on and with any quotes. A pick
    /// replaces them.
    pub range: Range<usize>,
    /// What was typed after the `@`, without quotes and with escapes read.
    /// For the one a cursor is in, only up to the cursor.
    pub typed: String,
}

/// The mention `cursor`, a byte offset into `text`, is in.
///
/// A mention starts at an `@` that begins a word, so `me@example.com` has
/// none. The range covers the whole word, also when the cursor is inside
/// it. While a quote is open, as in `@"my no`, the range ends at the cursor
/// and spaces belong to the name. Behind a closing quote there is no
/// mention any more.
///
/// `None` also when `cursor` is not on a character boundary of `text`.
#[must_use]
pub fn mention_at(text: &str, cursor: usize) -> Option<Mention> {
    let before = text.get(..cursor)?;
    let mut after = 0;
    while let Some(start) = next_start(text, after) {
        if start >= cursor {
            return None;
        }
        let word = read_word(text, start);
        let inside = if word.closed {
            cursor < word.end
        } else {
            cursor <= word.end
        };
        if inside {
            let typed = &before[start + 1..];
            let typed = match typed.strip_prefix('"') {
                Some(quoted) => unescape(quoted),
                None => typed.to_string(),
            };
            let end = if word.quoted && !word.closed {
                cursor
            } else {
                word.end
            };
            return Some(Mention {
                range: start..end,
                typed,
            });
        }
        after = word.end.max(start + 1);
    }
    None
}

/// The mentions in a finished text, in order, each as the ways to read it,
/// the likeliest first.
///
/// Punctuation right behind a name without quotes may belong to the
/// sentence: `look at @plan.png.` names `plan.png.` or `plan.png`. So take
/// the first reading that names a file, as
/// [`PrepareMessage`](super::PrepareMessage) does. With none the `@` may be
/// only a word, as in `@someone`. A quote that is still open names nothing.
///
/// ```
/// use acton_ai::mention::mentions_in;
///
/// let text = "Is @plan.png in @\"my notes.md\"?";
/// let found = mentions_in(text);
/// assert_eq!(found[0][0].typed, "plan.png");
/// assert_eq!(found[1][0].typed, "my notes.md");
/// assert_eq!(&text[found[1][0].range.clone()], "@\"my notes.md\"");
///
/// let read: Vec<_> = mentions_in("See @a.md).").remove(0);
/// let read: Vec<_> = read.iter().map(|one| one.typed.as_str()).collect();
/// assert_eq!(read, ["a.md).", "a.md)", "a.md"]);
/// ```
#[must_use]
pub fn mentions_in(text: &str) -> Vec<Vec<Mention>> {
    let mut mentions = Vec::new();
    let mut after = 0;
    while let Some(start) = next_start(text, after) {
        let word = read_word(text, start);
        after = word.end.max(start + 1);
        if word.quoted {
            if word.closed {
                mentions.push(vec![Mention {
                    range: start..word.end,
                    typed: unescape(&text[start + 2..word.end - 1]),
                }]);
            }
            continue;
        }
        let from = start + 1;
        let whole = &text[from..word.end];
        let shorter = whole
            .char_indices()
            .rev()
            .take_while(|(_, c)| ends_a_phrase(*c))
            .map(|(at, _)| at);
        let readings: Vec<_> = std::iter::once(whole.len())
            .chain(shorter)
            .filter(|length| *length > 0)
            .map(|length| Mention {
                range: start..from + length,
                typed: whole[..length].to_string(),
            })
            .collect();
        if !readings.is_empty() {
            mentions.push(readings);
        }
    }
    mentions
}

/// `path` as a mention, when it lies in `folder`: `@src/main.rs`, or
/// `@"my notes.md"`. For a file that was dropped on the message or chosen in
/// a dialog. `None` for one outside, which can only be
/// [`Attached`](super::Attached), and for a name that is not Unicode.
///
/// It compares the paths as they are written and reads no disk. So give both
/// in full, as a file manager does.
///
/// ```
/// use acton_ai::mention::mention_of;
/// use std::path::Path;
///
/// let project = Path::new("/home/me/project");
/// let notes = mention_of(project, &project.join("my notes.md"));
/// assert_eq!(notes.as_deref(), Some("@\"my notes.md\""));
/// assert_eq!(mention_of(project, Path::new("/home/me/key.pem")), None);
/// ```
#[must_use]
pub fn mention_of(folder: &Path, path: &Path) -> Option<String> {
    let mut names = Vec::new();
    for part in path.strip_prefix(folder).ok()?.components() {
        match part {
            Component::Normal(name) => names.push(name.to_str()?),
            // `..` may lead out of the folder.
            _ => return None,
        }
    }
    (!names.is_empty()).then(|| written(&names.join("/"), false))
}

/// A path as a mention: `@src/main.rs`, or `@"my notes.md"`.
///
/// A folder ends in `/`. The quote of a folder stays open, so that the next
/// letters search inside it.
pub(super) fn written(path: &str, folder: bool) -> String {
    let slash = if folder { "/" } else { "" };
    if !needs_quotes(path) {
        return format!("@{path}{slash}");
    }
    let last = path.chars().count().saturating_sub(1);
    let mut name = String::with_capacity(path.len() + 4);
    for (at, c) in path.chars().enumerate() {
        let hidden = is_hidden(c)
            // Other spaces look like the plain one, and a space at the end
            // can't be told from none.
            || (c.is_whitespace() && (c != ' ' || at == last));
        match c {
            '"' | '\\' => name.extend(['\\', c]),
            c if hidden => name.extend(c.escape_unicode()),
            c => name.push(c),
        }
    }
    let close = if folder { "" } else { "\"" };
    format!("@\"{name}{slash}{close}")
}

/// Whether a person can't see `c` in their text.
pub(super) fn is_hidden(c: char) -> bool {
    c.is_control() || crate::approval::cannot_be_seen(c)
}

fn needs_quotes(path: &str) -> bool {
    path.chars()
        .any(|c| c.is_whitespace() || is_hidden(c) || matches!(c, '"' | '\\'))
}

fn ends_a_phrase(c: char) -> bool {
    matches!(
        c,
        '.' | ',' | ';' | ':' | '!' | '?' | ')' | ']' | '}' | '"' | '\'' | '*' | '_' | '`'
    )
}

/// The next `@` that begins a word, from byte `from` on.
fn next_start(text: &str, from: usize) -> Option<usize> {
    let begins = |at: usize| {
        text[..at]
            .chars()
            .next_back()
            .is_none_or(|c| c.is_whitespace() || matches!(c, '(' | '[' | '{'))
    };
    text[from..]
        .match_indices('@')
        .map(|(at, _)| from + at)
        .find(|at| begins(*at))
}

/// One mention as it stands in a text.
struct Word {
    /// Where it ends. For an open quote, the end of the line or the next
    /// quote.
    end: usize,
    quoted: bool,
    /// Whether a quote was closed.
    closed: bool,
}

/// Reads the mention whose `@` is at byte `start`.
fn read_word(text: &str, start: usize) -> Word {
    let rest = &text[start + 1..];
    let Some(quoted) = rest.strip_prefix('"') else {
        let length = rest.find(char::is_whitespace).unwrap_or(rest.len());
        return Word {
            end: start + 1 + length,
            quoted: false,
            closed: false,
        };
    };
    let mut before = None;
    let mut escaped = false;
    for (at, c) in quoted.char_indices() {
        let quote = c == '"' && !escaped;
        // A quote behind a space opens something else: `written` never
        // leaves a space at the end of a name.
        let other = quote && before.is_some_and(char::is_whitespace);
        if quote || c == '\n' {
            let closed = quote && !other;
            return Word {
                end: start + 2 + at + usize::from(closed),
                quoted: true,
                closed,
            };
        }
        escaped = c == '\\' && !escaped;
        before = Some(c);
    }
    Word {
        end: text.len(),
        quoted: true,
        closed: false,
    }
}

/// Reads the escapes `written` makes. A backslash that starts none of them
/// is a backslash.
fn unescape(name: &str) -> String {
    let mut read = String::with_capacity(name.len());
    let mut rest = name;
    while let Some(at) = rest.find('\\') {
        read.push_str(&rest[..at]);
        rest = &rest[at + 1..];
        if let Some(c @ ('"' | '\\')) = rest.chars().next() {
            read.push(c);
            rest = &rest[1..];
        } else if let Some((c, behind)) = unicode_escape(rest) {
            read.push(c);
            rest = behind;
        } else {
            read.push('\\');
        }
    }
    read.push_str(rest);
    read
}

/// Reads `u{202e}` at the start of `rest`.
fn unicode_escape(rest: &str) -> Option<(char, &str)> {
    let (digits, behind) = rest.strip_prefix("u{")?.split_once('}')?;
    let c = u32::from_str_radix(digits, 16)
        .ok()
        .and_then(char::from_u32)?;
    Some((c, behind))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The names in `text`, each as the ways to read it.
    fn names(text: &str) -> Vec<Vec<String>> {
        let found = mentions_in(text).into_iter();
        found
            .map(|readings| {
                let read = readings.into_iter().map(|one| {
                    // The bytes it stands at are read the same alone.
                    let alone = &mentions_in(&text[one.range.clone()])[0][0];
                    assert_eq!(alone.typed, one.typed);
                    one.typed
                });
                read.collect()
            })
            .collect()
    }

    /// The mention at the `|` in `marked`: what it covers, and what was typed.
    fn at(marked: &str) -> Option<(String, String)> {
        let cursor = marked.find('|').expect("a cursor");
        let text = marked.replacen('|', "", 1);
        let mention = mention_at(&text, cursor)?;
        Some((text[mention.range].to_string(), mention.typed))
    }

    fn found(covers: &str, typed: &str) -> Option<(String, String)> {
        Some((covers.to_string(), typed.to_string()))
    }

    #[test]
    fn a_mention_begins_a_word() {
        assert_eq!(at("@|"), found("@", ""));
        assert_eq!(at("read @src/ma|"), found("@src/ma", "src/ma"));
        assert_eq!(at("(see @a|"), found("@a", "a"));
        assert_eq!(at("me@example.com|"), None);
        assert_eq!(at("|@src"), None);
        assert_eq!(at("@src and|"), None);
    }

    #[test]
    fn a_cursor_inside_a_mention_covers_all_of_it() {
        assert_eq!(at("read @src/|main.rs now"), found("@src/main.rs", "src/"));
        assert_eq!(
            at("@\"my |notes.md\" now"),
            found("@\"my notes.md\"", "my ")
        );
    }

    #[test]
    fn an_open_quote_ends_at_the_cursor() {
        assert_eq!(at("@\"my no|"), found("@\"my no", "my no"));
        assert_eq!(at("@\"my | and the rest"), found("@\"my ", "my "));
        // The quotes further on are the person's own.
        assert_eq!(at("@\"my | say \"hi\""), found("@\"my ", "my "));
        assert_eq!(at("@\"my\nline|"), None);
    }

    #[test]
    fn a_closed_quote_is_finished() {
        assert_eq!(at("@\"my notes.md\"|"), None);
        assert_eq!(at("@\"my notes.md\" @x|"), found("@x", "x"));
    }

    #[test]
    fn a_cursor_off_the_text_is_no_mention() {
        assert_eq!(mention_at("@é", 2), None);
        assert_eq!(mention_at("@a", 9), None);
    }

    #[test]
    fn what_is_written_is_read_back() {
        for path in [
            "src/main.rs",
            "my notes.md",
            "say \"hi\".txt",
            "back\\slash \\u{41}",
            "ends in a space ",
            "right\u{202E}left.rs",
            "two\nlines",
            "wide\u{3000}space",
            "\"",
            "naïve/日本.md",
        ] {
            let text = format!("look at {} please", written(path, false));
            assert_eq!(names(&text), [[path]], "{text}");
            assert!(!text.chars().any(is_hidden), "{text:?}");
        }
    }

    #[test]
    fn a_folder_stays_open_for_the_next_letters() {
        assert_eq!(written("src", true), "@src/");
        assert_eq!(written("my docs", true), "@\"my docs/");
        let text = format!("{}pl", written("my docs", true));
        assert_eq!(mention_at(&text, text.len()).unwrap().typed, "my docs/pl");
    }

    #[test]
    fn the_end_of_a_sentence_may_not_belong_to_the_name() {
        assert_eq!(
            names("(see @a.png). And me@example.com, @"),
            [["a.png).", "a.png)", "a.png"]]
        );
        assert_eq!(names("an open @\"quote is none"), Vec::<Vec<String>>::new());
    }
}
