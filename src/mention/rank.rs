//! Which files match what was typed, the closest first.

use super::text::{is_hidden, written};
use super::walk::Entry;
use nucleo_matcher::pattern::{AtomKind, CaseMatching, Normalization, Pattern};
use nucleo_matcher::{Config, Matcher, Utf32Str};
use std::cmp::{Ordering, Reverse};
use std::sync::Arc;

/// What a match is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MatchKind {
    /// A file whose path goes into the message.
    File,
    /// A picture by its name. It goes along with the message.
    Picture,
    /// A folder. Picking it leaves the mention open, so that the next
    /// letters search inside it.
    Folder,
}

/// One file or folder that matches what was typed.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct FileMatch {
    /// The path below the folder, safe to show: on one line, with a mark
    /// for each character that can't be seen. A folder ends in `/`.
    pub shown: String,
    /// What replaces [`Mention::range`](super::Mention::range) in the text,
    /// with the `@` and any quotes.
    pub insert: String,
    /// What it is.
    pub kind: MatchKind,
    /// Which characters of `shown` matched, counted from 0, in order. For a
    /// front end that marks them.
    pub letters: Vec<u32>,
}

/// The parts of a list, as a walk handed them over.
pub(super) type Parts = Vec<Arc<[Entry]>>;

/// The `at_most` best matches for `typed`.
pub(super) fn matches(parts: &Parts, typed: &str, at_most: usize) -> Vec<FileMatch> {
    let typed = typed.strip_prefix("./").unwrap_or(typed);
    let entries = || parts.iter().flat_map(|part| part.iter());
    if typed.trim().is_empty() {
        let files = entries().filter(|entry| entry.kind != MatchKind::Folder);
        let latest = |entry: &&Entry| (Reverse(entry.changed), entry.path.clone());
        return best(files.collect(), at_most, |a, b| latest(a).cmp(&latest(b)))
            .into_iter()
            .map(|entry| shown(entry, Vec::new()))
            .collect();
    }
    if let Some(folder) = typed.strip_suffix('/') {
        let inside = inside(entries(), folder, at_most);
        if !inside.is_empty() {
            return inside;
        }
    }
    closest(entries(), typed, at_most)
}

/// What is in `folder`: its own entries first, then what lies deeper.
fn inside<'a>(
    entries: impl Iterator<Item = &'a Entry>,
    folder: &str,
    at_most: usize,
) -> Vec<FileMatch> {
    let below = entries
        .filter_map(|entry| {
            let rest = entry.path.strip_prefix(folder)?.strip_prefix('/')?;
            Some((rest.matches('/').count(), entry))
        })
        .collect();
    let letters = u32::try_from(folder.chars().count()).unwrap_or(u32::MAX);
    best(below, at_most, |a, b| {
        (a.0, &a.1.path).cmp(&(b.0, &b.1.path))
    })
    .into_iter()
    .map(|(_, entry)| shown(entry, (0..=letters).collect()))
    .collect()
}

/// The entries that have the letters of `typed` in order, the closest
/// first: letters that stand together or begin a name count more, then the
/// shorter path wins.
fn closest<'a>(
    entries: impl Iterator<Item = &'a Entry>,
    typed: &str,
    at_most: usize,
) -> Vec<FileMatch> {
    let mut matcher = Matcher::new(Config::DEFAULT.match_paths());
    let pattern = Pattern::new(
        typed,
        CaseMatching::Smart,
        Normalization::Smart,
        AtomKind::Fuzzy,
    );
    let mut chars = Vec::new();
    let found = entries
        .filter_map(|entry| {
            let score = pattern.score(letters_of(&entry.path, &mut chars), &mut matcher)?;
            Some((score, entry))
        })
        .collect();
    best(found, at_most, closer)
        .into_iter()
        .map(|(_, entry)| {
            let mut letters = Vec::new();
            pattern.indices(
                letters_of(&entry.path, &mut chars),
                &mut matcher,
                &mut letters,
            );
            letters.sort_unstable();
            letters.dedup();
            shown(entry, letters)
        })
        .collect()
}

fn closer((one, a): &(u32, &Entry), (other, b): &(u32, &Entry)) -> Ordering {
    other
        .cmp(one)
        .then_with(|| a.path.len().cmp(&b.path.len()))
        .then_with(|| a.path.cmp(&b.path))
}

/// `path` for the matcher, one item for each character. The matcher's own
/// conversion joins characters that are drawn as one, and then its indices
/// count those.
fn letters_of<'a>(path: &'a str, chars: &'a mut Vec<char>) -> Utf32Str<'a> {
    if path.is_ascii() {
        return Utf32Str::Ascii(path.as_bytes());
    }
    chars.clear();
    chars.extend(path.chars());
    Utf32Str::Unicode(chars)
}

/// The first `at_most` of `all` in `order`, without sorting the rest.
fn best<T>(mut all: Vec<T>, at_most: usize, order: impl Fn(&T, &T) -> Ordering) -> Vec<T> {
    if at_most == 0 {
        return Vec::new();
    }
    if all.len() > at_most {
        all.select_nth_unstable_by(at_most - 1, &order);
        all.truncate(at_most);
    }
    all.sort_by(order);
    all
}

fn shown(entry: &Entry, letters: Vec<u32>) -> FileMatch {
    let folder = entry.kind == MatchKind::Folder;
    // One character for one, so `letters` counts for both.
    let mut shown: String = entry
        .path
        .chars()
        .map(|c| {
            if is_hidden(c) {
                char::REPLACEMENT_CHARACTER
            } else {
                c
            }
        })
        .collect();
    if folder {
        shown.push('/');
    }
    FileMatch {
        shown,
        insert: written(&entry.path, folder),
        kind: entry.kind,
        letters,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, SystemTime};

    /// Files in two parts, each changed a second after the one before. A
    /// name that ends in `/` is a folder.
    fn list(names: &[&str]) -> Parts {
        let entries: Vec<Entry> = names
            .iter()
            .zip(1..)
            .map(|(name, second)| Entry {
                path: name.trim_end_matches('/').into(),
                kind: if name.ends_with('/') {
                    MatchKind::Folder
                } else {
                    MatchKind::File
                },
                changed: Some(SystemTime::UNIX_EPOCH + Duration::from_secs(second)),
            })
            .collect();
        let (one, two) = entries.split_at(entries.len() / 2);
        vec![one.into(), two.into()]
    }

    fn names(parts: &Parts, typed: &str) -> Vec<String> {
        let found = matches(parts, typed, 10);
        found.into_iter().map(|found| found.shown).collect()
    }

    #[test]
    fn the_closest_comes_first() {
        let list = list(&[
            "src/domain/ordinary.rs",
            "docs/main.md",
            "src/main.rs",
            "src/",
        ]);
        assert_eq!(names(&list, "src/ma")[0], "src/main.rs");
        assert_eq!(names(&list, "src")[0], "src/");
        assert!(names(&list, "zzz").is_empty());
    }

    #[test]
    fn nothing_typed_gives_the_latest_files() {
        let list = list(&["old.rs", "src/", "new.rs", "newest.rs"]);
        assert_eq!(names(&list, ""), ["newest.rs", "new.rs", "old.rs"]);
        assert_eq!(matches(&list, "", 1)[0].shown, "newest.rs");
        assert!(matches(&list, "", 0).is_empty());
    }

    #[test]
    fn a_folder_with_its_slash_gives_what_is_inside() {
        let list = list(&["src/a/deep.rs", "src/z.rs", "src/a/", "src/", "srcs/x.rs"]);
        assert_eq!(
            names(&list, "src/"),
            ["src/a/", "src/z.rs", "src/a/deep.rs"]
        );
        assert_eq!(names(&list, "./src/")[0], "src/a/");
        // No folder has that name, so it is letters like any others.
        assert_eq!(names(&list, "rcs/"), ["srcs/x.rs"]);
    }

    #[test]
    fn the_letters_that_matched_are_counted_in_what_is_shown() {
        // The accent is a character of its own, drawn over the one before.
        let list = list(&["cafe\u{301}\u{202E}/plan.md", "other"]);
        let found = &matches(&list, "plan", 5)[0];
        assert_eq!(found.shown, "cafe\u{301}\u{FFFD}/plan.md");
        let marked: String = found
            .letters
            .iter()
            .map(|at| found.shown.chars().nth(*at as usize).unwrap())
            .collect();
        assert_eq!(marked, "plan");
        assert_eq!(found.insert, "@\"cafe\u{301}\\u{202e}/plan.md\"");
    }

    #[test]
    fn signs_of_a_search_language_are_letters_here() {
        let list = list(&["!important.md", "important.md"]);
        assert_eq!(names(&list, "!imp"), ["!important.md"]);
    }
}
