//! Where a chat can be taken back to, and what going there would undo.
//!
//! [`points`] joins two things: the [rows](super::row) of a chat, and what
//! its turns did to files, which [`KeptFiles`](crate::kept_files::KeptFiles)
//! lists. It only reads, and an open chat does it when it is asked
//! [`WhereTo`].
//!
//! Going back itself has two halves that can be asked for apart: the
//! conversation, and the files the model changed. [`GoBack`] asks an open
//! chat for either or both, and [`WentBack`] says what became of them. All
//! of it is data. The one text here is what the model is told, because what
//! it remembers of its files is not what is on disk any more.

mod going;
mod told;

pub(super) use going::{go, handlers, refuse, Going};
pub use going::{
    ConversationBack, FilesBack, GoBack, GoneBack, NotBack, Places, PlacesFound, WentBack, WhereTo,
};
pub use told::{Did, Done, PutFile};

use super::row::{Answer, AskedBy, Question, Row, RowId, What};
use crate::kept_files::{FileChange, FileNow, TurnChanges};
use crate::memory::{MEMORY_FORGET_TOOL, MEMORY_SAVE_TOOL, MEMORY_UPDATE_TOOL};
use crate::types::TurnId;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::SystemTime;

/// A message the person can go back to: to before they sent it.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Point {
    /// The message's row.
    pub at: RowId,
    /// The message. After going back on the conversation it is the person's
    /// to change and send again.
    pub message: Question,
    /// When the model began to work on it. `None` when the chat does not
    /// say, as one without notes.
    pub asked: Option<SystemTime>,
    /// What they added while the model worked on it, in order. No points of
    /// their own: a turn is not cut in half.
    pub meanwhile: Vec<Question>,
    /// What the model did for this message alone, in all of its tries.
    pub by_it: Work,
    /// What it did from this message on. This is what going back to here
    /// would undo.
    pub since: Work,
}

/// What the model did over some turns that lie next to each other.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Work {
    /// What to put files back to before. `None` when nothing is known of
    /// what these turns changed, so that only the conversation can go back.
    pub before: Option<TurnId>,
    /// The files they changed, each with what it was before the first of
    /// them that is known to have changed it.
    pub files: Vec<FileChange>,
    /// How many tool calls may have changed files that nobody can name, and
    /// that are not put back: shell commands, and tools of MCP servers and
    /// of the program.
    pub others: usize,
    /// How many of the turns are not on the list of changes. They may have
    /// changed files, and what those were before is lost. Say so: it does
    /// not mean that they changed nothing.
    pub unknown: usize,
    /// How many facts they saved to project memory, corrected or forgot.
    /// Those stay, because other chats may have used them since.
    pub facts: usize,
}

impl Work {
    /// The files that go back without a word more from the person: those
    /// that are as the model, or a command of its, left them.
    pub fn goes_back(&self) -> impl Iterator<Item = &FileChange> {
        self.files.iter().filter(|file| goes(file))
    }

    /// The files that stay unless the person names them, with
    /// [`GoBack::naming`], because somebody else changed or removed them.
    pub fn asks_for(&self) -> impl Iterator<Item = &FileChange> {
        self.files.iter().filter(|file| can_be_named(file))
    }

    /// The files that stay whatever the person picks.
    pub fn stays(&self) -> impl Iterator<Item = &FileChange> {
        let picked = |file: &FileChange| goes(file) || can_be_named(file);
        self.files.iter().filter(move |file| !picked(file))
    }
}

const fn goes(file: &FileChange) -> bool {
    matches!(file.now, FileNow::AsLeft | FileNow::CommandToo)
}

const fn can_be_named(file: &FileChange) -> bool {
    matches!(file.now, FileNow::ChangedSince | FileNow::Gone)
}

/// The messages of a chat that can be gone back to, oldest first.
///
/// `rows` are all rows of the chat. `changes` is the answer to
/// [`ListChanges`](crate::kept_files::ListChanges), oldest first as it comes,
/// and empty when no files are kept.
///
/// A turn is found on the list by its ID, which a saved chat has only where
/// a note was saved. The points of a chat without notes offer the
/// conversation alone.
#[must_use]
pub fn points(rows: &[Row], changes: &[TurnChanges]) -> Vec<Point> {
    let asked: Vec<usize> = rows
        .iter()
        .enumerate()
        .filter(|(_, row)| matches!(row.what, What::Question(_)))
        .map(|(place, _)| place)
        .collect();
    asked
        .iter()
        .enumerate()
        .filter_map(|(nth, &place)| {
            let What::Question(message) = &rows[place].what else {
                return None;
            };
            let next = asked.get(nth + 1).copied().unwrap_or(rows.len());
            let its_own = &rows[place..next];
            // Nobody wrote it, so nobody can change it.
            if message.by != AskedBy::ThePerson {
                return None;
            }
            Some(Point {
                at: rows[place].id.clone(),
                message: message.clone(),
                asked: answers(its_own)
                    .next()
                    .and_then(|answer| answer.turn.as_ref()?.began()),
                meanwhile: answers(its_own)
                    .flat_map(|answer| answer.added.iter())
                    .map(|added| added.said.clone())
                    .collect(),
                by_it: work(its_own, changes, Until::ItsLast),
                since: work(&rows[place..], changes, Until::Now),
            })
        })
        .collect()
}

/// The going back that can be undone: the last thing that happened to the
/// files. `None` when a turn came after it, since undoing it would take that
/// turn's changes along.
/// `None` too when every file is as it was before the going back: a chat
/// that went back and the one that was set aside can both undo it, and one
/// of them has.
///
/// To undo it, [put files back](crate::kept_files::PutBack) to before its
/// `turn`.
#[must_use]
pub fn undoable(changes: &[TurnChanges]) -> Option<&TurnChanges> {
    let last = changes.last()?;
    (last.going_back && !last.files.is_empty()).then_some(last)
}

/// How far the list of changes is read.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Until {
    /// To the last of the turns.
    ItsLast,
    /// To its end, with what was put back after the last turn.
    Now,
}

fn answers(rows: &[Row]) -> impl Iterator<Item = &Arc<Answer>> {
    rows.iter().filter_map(|row| match &row.what {
        What::Answer(answer) => Some(answer),
        _ => None,
    })
}

fn work(rows: &[Row], changes: &[TurnChanges], until: Until) -> Work {
    let place_of = |answer: &Answer| {
        let turn = answer.turn.as_ref()?;
        changes.iter().position(|changed| changed.turn == *turn)
    };
    let places: Vec<Option<usize>> = answers(rows).map(|answer| place_of(answer)).collect();
    let known = || places.iter().copied().flatten();
    let listed = match (known().min(), known().max()) {
        (Some(first), Some(last)) => match until {
            Until::ItsLast => &changes[first..=last],
            Until::Now => &changes[first..],
        },
        _ => &[],
    };
    let mut seen = HashSet::new();
    let files = match until {
        // The list says itself what going back to there would do.
        Until::Now => listed.first().map(|first| first.with_later.clone()),
        Until::ItsLast => Some(
            listed
                .iter()
                .flat_map(|turn| &turn.files)
                .filter(|file| seen.insert(&file.path))
                .cloned()
                .collect(),
        ),
    };
    Work {
        before: listed.first().map(|first| first.turn.clone()),
        files: files.unwrap_or_default(),
        others: listed.iter().map(|turn| turn.others).sum(),
        unknown: places.iter().filter(|place| place.is_none()).count(),
        facts: answers(rows).map(|answer| facts(answer)).sum(),
    }
}

/// How many times the answer's turn changed the project's memory.
fn facts(answer: &Answer) -> usize {
    const CHANGE_MEMORY: [&str; 3] = [MEMORY_SAVE_TOOL, MEMORY_UPDATE_TOOL, MEMORY_FORGET_TOOL];
    answer
        .tools
        .iter()
        .filter(|tool| CHANGE_MEMORY.contains(&tool.name.as_str()))
        .filter(|tool| tool.result.as_ref().is_some_and(|result| result.success))
        .count()
}

#[cfg(test)]
mod tests;
