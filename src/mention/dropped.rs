//! Pictures that arrive as the paths of their files, as a terminal pastes
//! what is dropped on it.

use super::picker::Put;
use super::pictures::looks_like_a_picture;
use super::text::{mention_of, written};
use acton_reactive::prelude::*;
use std::io::Read as _;
use std::path::{Component, Path, PathBuf, Prefix};
use url::Url;

/// The longest paste that is looked at, in bytes. The paths of a hundred
/// pictures fit.
const LONGEST: usize = 32 * 1024;

/// Request for what a paste stands for, when it may be the path of a picture
/// that the person dropped. The answer is a [`PasteRead`].
///
/// Put the paste into the text first, as it is, and send this beside it. For
/// anything but pictures nothing more happens. Send none for a paste into a
/// command line, where a path is a path.
#[acton_message]
#[derive(PartialEq, Eq)]
#[non_exhaustive]
pub struct ReadPaste {
    /// The paste as it stands in the text.
    pub text: String,
}

impl ReadPaste {
    /// Asks about `pasted`. `None` when it can't be the path of a picture,
    /// which is told without reading the disk.
    #[must_use]
    pub fn new(pasted: impl Into<String>) -> Option<Self> {
        let text = pasted.into();
        may_be_paths(&text).then_some(Self { text })
    }
}

impl Request for ReadPaste {
    type Response = PasteRead;
}

/// Reply to [`ReadPaste`].
///
/// From here on, a message prepared by the same [`ProjectFiles`] may name
/// these pictures, wherever they are: the person chose them. That holds for
/// these files only, not for their folders, and for as long as the actor
/// runs.
///
/// [`ProjectFiles`]: super::ProjectFiles
#[acton_message]
#[derive(PartialEq, Eq)]
#[non_exhaustive]
pub struct PasteRead {
    /// The paste, as it was asked about.
    pub text: String,
    /// A mention for each picture, in order. Empty when the paste is only
    /// text.
    pub mentions: Vec<String>,
}

impl PasteRead {
    /// The change that puts the mentions where the paste stands: at byte
    /// `at` of `text`, with the cursor at byte `cursor`.
    ///
    /// `None` when there is nothing to change: the paste is only text, or it
    /// does not stand there any more. [`Put::undo`] gives the way back.
    #[must_use]
    pub fn put(&self, text: &str, at: usize, cursor: usize) -> Option<Put> {
        let range = at..at + self.text.len();
        if self.mentions.is_empty() || text.get(range.clone()) != Some(self.text.as_str()) {
            return None;
        }
        let mut new = String::new();
        // A mention begins a word, and what follows is another.
        if text[..at]
            .chars()
            .next_back()
            .is_some_and(|c| !c.is_whitespace())
        {
            new.push(' ');
        }
        new.push_str(&self.mentions.join(" "));
        if !text[range.end..].starts_with(char::is_whitespace) {
            new.push(' ');
        }
        Some(Put::replacing(range, new, cursor))
    }
}

/// Whether `text` begins as the full path of a file does, in any of the ways
/// terminals write one.
fn may_be_paths(text: &str) -> bool {
    let trimmed = text.trim_start();
    let bare = trimmed.trim_start_matches(['\'', '"']);
    let drive = |text: &str| {
        let mut chars = text.chars();
        chars.next().is_some_and(|c| c.is_ascii_alphabetic()) && chars.next() == Some(':')
    };
    text.len() <= LONGEST
        && (bare.starts_with('/') || is_file_url(bare) || cfg!(windows) && drive(bare))
}

fn is_file_url(text: &str) -> bool {
    text.get(..7)
        .is_some_and(|start| start.eq_ignore_ascii_case("file://"))
}

/// What a paste turned out to be.
#[derive(Debug, Default)]
pub(super) struct Dropped {
    pub mentions: Vec<String>,
    /// Where the pictures are, with every link resolved.
    pub files: Vec<PathBuf>,
}

/// Reads `pasted` as the paths of pictures. All of it has to be, and each
/// picture has to be there: otherwise it is text, and nothing is dropped.
/// Reads the disk, so not for a handler.
pub(super) fn read_paste(folder: &Path, pasted: &str) -> Dropped {
    let resolved = folder.canonicalize();
    readings(pasted)
        .into_iter()
        .find_map(|paths| {
            let mut dropped = Dropped::default();
            for path in paths {
                let file = picture_at(&path)?;
                let mention = mention_of(folder, &path)
                    .or_else(|| mention_of(resolved.as_deref().ok()?, &file))
                    .or_else(|| Some(written(path.to_str()?, false)))?;
                dropped.mentions.push(mention);
                dropped.files.push(file);
            }
            (!dropped.files.is_empty()).then_some(dropped)
        })
        .unwrap_or_default()
}

/// The ways to read a paste as paths, the most literal first. Some terminals
/// paste a name with spaces as it is, others quote it or put a backslash
/// before each space, and several files come on one line or on one each.
fn readings(pasted: &str) -> Vec<Vec<PathBuf>> {
    let whole = pasted.trim();
    let lines = whole.lines().map(str::trim).filter(|line| !line.is_empty());
    let mut readings = vec![
        vec![path_of(whole)],
        lines.clone().map(path_of).collect(),
        lines
            .map(|line| match &words(line)?[..] {
                [one] => Some(path_of(one)),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
            .unwrap_or_default(),
    ];
    readings.extend(words(whole).map(|words| words.iter().map(|word| path_of(word)).collect()));
    readings
}

/// A path, or the one a `file://` address names. Such an address may name
/// another computer, and is then no path here.
fn path_of(text: &str) -> PathBuf {
    if is_file_url(text) {
        if let Some(path) = Url::parse(text)
            .ok()
            .and_then(|url| url.to_file_path().ok())
        {
            return path;
        }
    }
    PathBuf::from(text)
}

/// Splits `text` as a shell does. `None` for a quote that is not closed.
///
/// On Windows a backslash separates folders, and only `"` quotes.
fn words(text: &str) -> Option<Vec<String>> {
    let mut words = Vec::new();
    let mut word: Option<String> = None;
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' if !cfg!(windows) => word.get_or_insert_default().push(chars.next()?),
            '\'' if !cfg!(windows) => {
                let word = word.get_or_insert_default();
                loop {
                    match chars.next()? {
                        '\'' => break,
                        c => word.push(c),
                    }
                }
            }
            '"' => {
                let word = word.get_or_insert_default();
                loop {
                    match chars.next()? {
                        '"' => break,
                        '\\' if !cfg!(windows) => match chars.next()? {
                            c @ ('"' | '\\' | '$' | '`') => word.push(c),
                            c => word.extend(['\\', c]),
                        },
                        c => word.push(c),
                    }
                }
            }
            // The other kinds of space are part of a name: macOS writes one
            // into the names of its screenshots.
            ' ' | '\t' | '\n' | '\r' => words.extend(word.take()),
            c => word.get_or_insert_default().push(c),
        }
    }
    words.extend(word);
    Some(words)
}

/// Whether `path` is a full path on a disk of this computer, going by how it
/// is written.
///
/// On Windows `\\host\share` names another computer. Only looking whether
/// a file is there would contact it, and may offer it the person's sign-in.
/// So a path there has to begin with the letter of a drive.
fn is_on_this_computer(path: &Path) -> bool {
    path.is_absolute()
        && match path.components().next() {
            Some(Component::Prefix(prefix)) => matches!(prefix.kind(), Prefix::Disk(_)),
            _ => true,
        }
}

/// Where the picture at `path` is, if there is one. How large it is, is
/// looked at when it is sent, so that the person hears of it.
fn picture_at(path: &Path) -> Option<PathBuf> {
    // First of all, because looking at the path is what would reach out.
    if !is_on_this_computer(path) || !looks_like_a_picture(path) {
        return None;
    }
    let file = path.canonicalize().ok()?;
    // Opening a pipe would wait for someone to write to it.
    if !file.metadata().ok()?.is_file() {
        return None;
    }
    let mut start = Vec::new();
    let open = std::fs::File::open(&file).ok()?;
    open.take(16).read_to_end(&mut start).ok()?;
    acton_llm::sniff_media_type(&start).map(|_| file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    const PNG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

    fn read(text: &str, mentions: &[&str]) -> PasteRead {
        PasteRead {
            text: text.to_string(),
            mentions: mentions.iter().map(ToString::to_string).collect(),
        }
    }

    /// The text after `change`, with the cursor as `|`.
    fn after(change: &Put, text: &str) -> String {
        let mut text = change.applied_to(text);
        text.insert(change.cursor, '|');
        text
    }

    #[test]
    fn only_what_begins_as_a_path_is_asked_about() {
        for paths in [
            "/a.png",
            " '/a b.png' ",
            "\"/a.png\"",
            "file:///a.png",
            "FILE:///a",
        ] {
            assert!(ReadPaste::new(paths).is_some(), "{paths}");
        }
        let long = format!("/{}", "a".repeat(LONGEST));
        for text in ["", "a.png", "see /a.png", "https://a/b.png", "é", &long] {
            assert!(ReadPaste::new(text).is_none(), "{text:.20}");
        }
    }

    #[test]
    fn the_mentions_take_the_place_of_the_paste() {
        let paste = read("/x/a.png ", &["@/x/a.png"]);
        let put = |text: &str, at, cursor| paste.put(text, at, cursor);
        let text = "/x/a.png ";
        assert_eq!(after(&put(text, 0, 9).unwrap(), text), "@/x/a.png |");
        // In the middle of a text, and with more typed behind it.
        let text = "see/x/a.png now";
        assert_eq!(
            after(&put(text, 3, 15).unwrap(), text),
            "see @/x/a.png now|"
        );
        let text = "see /x/a.png \nnow";
        assert_eq!(
            after(&put(text, 4, 1).unwrap(), text),
            "s|ee @/x/a.png\nnow"
        );
        // It was changed meanwhile, or is only text.
        assert_eq!(put("see /x/b.png ", 4, 0), None);
        assert_eq!(put("é", 1, 0), None);
        assert_eq!(read("/x/a.png", &[]).put("/x/a.png", 0, 0), None);
    }

    #[test]
    fn a_change_can_be_undone_also_after_more_was_typed() {
        let before = "see /x/a.png";
        let put = read("/x/a.png", &["@/x/a.png"]).put(before, 4, 12).unwrap();
        let now = format!("{}please", put.applied_to(before));
        let undo = put.undo(before, &now, now.len()).unwrap();
        assert_eq!(after(&undo, &now), "see /x/a.pngplease|");
        assert_eq!(put.undo(before, "see @/x/b.png ", 0), None);
    }

    #[cfg(unix)]
    #[test]
    fn a_picture_is_known_in_every_way_a_terminal_writes_its_path() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let project = root.join("project");
        std::fs::create_dir(&project).unwrap();
        let at = root.to_str().unwrap();
        for name in [
            "plain.png",
            "my shot.png",
            "it's 5\u{202F}PM.png",
            "project/in it.png",
        ] {
            std::fs::write(root.join(name), PNG).unwrap();
        }
        let mentions = |pasted: &str| read_paste(&project, pasted).mentions;

        let plain = format!("@{at}/plain.png");
        let shot = format!("@\"{at}/my shot.png\"");
        let odd = format!("@\"{at}/it's 5\\u{{202f}}PM.png\"");
        for (pasted, expected) in [
            (format!("{at}/plain.png"), vec![&plain]),
            (format!("{at}/plain.png \n"), vec![&plain]),
            // As it is, escaped, and quoted in both ways.
            (format!("{at}/my shot.png "), vec![&shot]),
            (format!("{at}/my\\ shot.png "), vec![&shot]),
            (format!("'{at}/my shot.png' "), vec![&shot]),
            (format!("\"{at}/my shot.png\""), vec![&shot]),
            (format!("'{at}/it'\\''s 5\u{202F}PM.png'"), vec![&odd]),
            (format!("{at}/it\\'s\\ 5\u{202F}PM.png"), vec![&odd]),
            (format!("file://{at}/my%20shot.png"), vec![&shot]),
            (format!("file://localhost{at}/plain.png"), vec![&plain]),
            // Several at once.
            (
                format!("{at}/plain.png {at}/my\\ shot.png "),
                vec![&plain, &shot],
            ),
            (
                format!("'{at}/my shot.png' '{at}/plain.png'"),
                vec![&shot, &plain],
            ),
            (
                format!("{at}/my shot.png\n{at}/plain.png\n"),
                vec![&shot, &plain],
            ),
            (
                format!("file://{at}/plain.png\r\nfile://{at}/my%20shot.png"),
                vec![&plain, &shot],
            ),
            // One in the project is named as `@` names it.
            (
                format!("'{at}/project/in it.png'"),
                vec![&"@\"in it.png\"".to_string()],
            ),
        ] {
            assert_eq!(
                mentions(&pasted).iter().collect::<Vec<_>>(),
                expected,
                "{pasted}"
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn a_path_to_another_computer_is_not_looked_at() {
        for here in [r"C:\a b\c.png", "C:/a/c.png", "file:///C:/a/c.png"] {
            assert!(is_on_this_computer(&path_of(here)), "{here}");
        }
        for elsewhere in [
            r"\\host\share\a.png",
            "//host/share/a.png",
            "file://host/share/a.png",
            r"\\?\UNC\host\share\a.png",
            r"\\.\pipe\a.png",
            r"\\?\C:\a.png",
            // Not full paths.
            r"\a\c.png",
            r"C:a.png",
            "/a.png",
        ] {
            assert!(!is_on_this_computer(&path_of(elsewhere)), "{elsewhere}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn anything_else_stays_text() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let at = root.to_str().unwrap();
        std::fs::write(root.join("a.png"), PNG).unwrap();
        std::fs::write(root.join("fake.png"), "text").unwrap();
        std::fs::write(root.join("notes.txt"), PNG).unwrap();
        std::fs::create_dir(root.join("folder.png")).unwrap();
        for pasted in [
            format!("{at}/gone.png"),
            format!("{at}/fake.png"),
            format!("{at}/notes.txt"),
            format!("{at}/folder.png"),
            // Not the whole paste.
            format!("{at}/a.png is wrong"),
            format!("{at}/a.png {at}/gone.png"),
            format!("{at}/a.png\n\nand more"),
            format!("'{at}/a.png"),
            format!("file://elsewhere{at}/a.png"),
            "a.png".to_string(),
            String::new(),
        ] {
            let dropped = read_paste(&root, &pasted);
            assert!(dropped.mentions.is_empty(), "{pasted}: {dropped:?}");
            assert!(dropped.files.is_empty(), "{pasted}: {dropped:?}");
        }
    }
}
