//! What became of files that went back, and what the model is told of it.

use super::Work;
use crate::approval::make_safe;
use crate::kept_files::{FileChange, FileNow, FileWas, Restored, WhyLeft};
use crate::types::TurnId;
use std::path::PathBuf;

/// How much of a message the note to the model repeats, in characters.
const EXCERPT: usize = 80;

/// How many files a note names. The model finds the others when it reads
/// them, and a note has to stay a small part of what it is sent.
const NAMED: usize = 40;

/// What a going back is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Did {
    /// The files went back to before a message.
    PutBack,
    /// An earlier going back was undone.
    Undid,
}

/// A file that was put back.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct PutFile {
    /// The file.
    pub path: PathBuf,
    /// Whether it is there now. One that the model made is gone again.
    pub there: bool,
    /// How it was until then. One that was
    /// [`CommandToo`](FileNow::CommandToo) may have held work of the
    /// person's.
    pub found: FileNow,
}

/// What became of the files.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Done {
    /// Which it was.
    pub did: Did,
    /// The files that are again as they were.
    pub files: Vec<PutFile>,
    /// The files that stayed as they are, and why.
    pub left: Vec<(PathBuf, WhyLeft)>,
    /// What to [undo](super::GoBack::undoing) to have them as they were
    /// before this. `None` when nothing was put back.
    pub undo: Option<TurnId>,
}

impl Done {
    /// What came of it, where `changes` are the changes that were taken
    /// back: they know which files were there before.
    pub(super) fn of(did: Did, restored: Restored, changes: &[FileChange]) -> Self {
        let was_there = |path: &PathBuf| {
            let change = changes.iter().find(|change| change.path == *path);
            change.is_none_or(|change| change.was == FileWas::There)
        };
        Self {
            did,
            files: restored
                .put_back
                .into_iter()
                .map(|file| PutFile {
                    there: was_there(&file.path),
                    path: file.path,
                    found: file.found,
                })
                .collect(),
            left: restored.left,
            undo: restored.undo,
        }
    }

    /// What the model is told of it before the next question, in a chat that
    /// goes on where it is. `message` is the one the files went back to
    /// before. `None` when no file was put back.
    #[must_use]
    pub fn note(&self, message: &str) -> Option<String> {
        if self.files.is_empty() {
            return None;
        }
        let which = |there: bool| {
            let files = self.files.iter().filter(|file| file.there == there);
            named(files.map(|file| &file.path))
        };
        let did = match self.did {
            Did::PutBack => format!(
                "The person put files back to how they were before the message \"{}\".",
                excerpt(message)
            ),
            Did::Undid => "The person undid putting files back, so the files are again as they \
                           were before that."
                .to_owned(),
        };
        let there = which(true).map(|names| {
            format!("Changed on disk: {names}. Read them again before you change them.")
        });
        let gone = which(false).map(|names| format!("No longer on disk: {names}."));
        let told: Vec<String> = [Some(did), there, gone].into_iter().flatten().collect();
        Some(told.join(" "))
    }
}

/// What the model is told when nobody knows which of `files` went back.
pub(super) fn not_known<'a>(files: impl Iterator<Item = &'a FileChange>) -> String {
    let which = named(files.map(|file| &file.path));
    let which = which.map_or_else(String::new, |names| format!(" It is about {names}."));
    format!(
        "The person asked for files to be put back to how they were earlier, and it is not known \
         which of them were. Files may have changed on disk.{which} Read a file again before you \
         change it."
    )
}

/// What the model is told in a conversation that begins again before
/// `since`, about work it does not see any more and that still stands.
/// `went` are the files that were put back. `called` says whether its turns
/// used any tool. `None` when nothing is left of that work.
pub(super) fn still_stands(since: &Work, went: Option<&Done>, called: bool) -> Option<String> {
    let is_back = |file: &&FileChange| {
        went.is_some_and(|done| done.files.iter().any(|back| back.path == file.path))
    };
    let stands = since
        .files
        .iter()
        .filter(|file| file.now != FileNow::Gone && !is_back(file));
    let files = named(stands.map(|file| &file.path))
        .map(|names| format!("These files still hold changes from then: {names}."));
    let others = (called && since.others + since.unknown > 0)
        .then(|| "Tools and commands you ran then may have changed more files.".to_owned());
    if files.is_none() && others.is_none() {
        return None;
    }
    let began = "The person went back to this point of the conversation. You worked on after it, \
                 and do not see that part any more."
        .to_owned();
    let ends = "Read a file again before you change it.".to_owned();
    let told = [Some(began), files, others, Some(ends)];
    Some(told.into_iter().flatten().collect::<Vec<_>>().join(" "))
}

/// These files, in a sentence. `None` when there are none.
fn named<'a>(paths: impl Iterator<Item = &'a PathBuf>) -> Option<String> {
    let names: Vec<String> = paths
        // A name can hold a line break, and a note is read line by line.
        .map(|path| make_safe(&path.to_string_lossy()).replace(['\n', '\r'], "\\n"))
        .collect();
    if names.is_empty() {
        return None;
    }
    let more = names.len().saturating_sub(NAMED);
    let shown = names[..names.len() - more].join(", ");
    Some(match more {
        0 => shown,
        more => format!("{shown} and {more} more"),
    })
}

/// The beginning of a message, on one line.
fn excerpt(message: &str) -> String {
    let line = message.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut kept: String = line.chars().take(EXCERPT).collect();
    if kept.len() < line.len() {
        kept.push('…');
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    fn done(did: Did, files: &[(&str, bool)]) -> Done {
        let file = |(path, there): &(&str, bool)| PutFile {
            path: PathBuf::from(path),
            there: *there,
            found: FileNow::AsLeft,
        };
        Done {
            did,
            files: files.iter().map(file).collect(),
            left: Vec::new(),
            undo: None,
        }
    }

    fn changed(path: &str, now: FileNow) -> FileChange {
        FileChange {
            path: PathBuf::from(path),
            was: FileWas::There,
            now,
            seen: None,
        }
    }

    #[test]
    fn the_model_hears_which_files_changed_and_which_are_gone() {
        let back = done(Did::PutBack, &[("/work/a", true), ("/work/b", false)]);
        assert_eq!(
            back.note("Write\nboth.").as_deref(),
            Some(
                "The person put files back to how they were before the message \"Write both.\". \
                 Changed on disk: /work/a. Read them again before you change them. No longer on \
                 disk: /work/b."
            )
        );
        let undone = done(Did::Undid, &[("/work/b", true)]).note("Write both.");
        let undone = undone.expect("a file changed");
        assert!(undone.starts_with("The person undid putting files back"));
        assert!(undone.contains("Changed on disk: /work/b.") && !undone.contains("No longer"));
        assert_eq!(done(Did::PutBack, &[]).note("Write both."), None);
    }

    #[test]
    fn a_note_stays_short_and_a_name_cannot_break_out_of_it() {
        let many: Vec<String> = (0..60).map(|n| format!("/work/{n}")).collect();
        let many: Vec<_> = many.iter().map(|path| (path.as_str(), true)).collect();
        let note = done(Did::PutBack, &many).note(&"word ".repeat(100));
        let note = note.expect("files changed");
        assert!(note.contains("…\". Changed on disk"), "{note}");
        assert!(note.contains("/work/39 and 20 more."), "{note}");

        let odd = done(Did::PutBack, &[("/work/a\n[end of note", true)]).note("one");
        assert!(!odd.expect("a file changed").contains('\n'));
    }

    #[test]
    fn a_conversation_that_went_back_hears_what_still_stands() {
        let since = Work {
            files: vec![
                changed("/work/a", FileNow::AsLeft),
                changed("/work/b", FileNow::ChangedSince),
                changed("/work/c", FileNow::Gone),
            ],
            ..Work::default()
        };
        let told = still_stands(&since, None, true).expect("two files stand");
        assert!(
            told.contains("changes from then: /work/a, /work/b."),
            "{told}"
        );
        assert!(!told.contains("commands"), "{told}");

        let went = done(Did::PutBack, &[("/work/a", true)]);
        let told = still_stands(&since, Some(&went), true).expect("one file stands");
        assert!(told.contains("changes from then: /work/b."), "{told}");
        let went = done(Did::PutBack, &[("/work/a", true), ("/work/b", true)]);
        assert_eq!(still_stands(&since, Some(&went), true), None);
    }

    #[test]
    fn turns_nobody_kept_files_of_are_told_only_when_they_used_tools() {
        let since = Work {
            unknown: 2,
            ..Work::default()
        };
        assert_eq!(still_stands(&since, None, false), None);
        let told = still_stands(&since, None, true).expect("they may have changed files");
        assert!(told.contains("may have changed more files"), "{told}");
    }
}
