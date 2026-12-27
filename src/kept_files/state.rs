//! What going back to before a turn would find, worked out from the list
//! and from what is on disk.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use super::folder::{turns_of, Folder, Found, Line};
use super::{FileChange, FileNow, FileWas, KeptFilesError, TurnChanges};
use crate::types::TurnId;

/// A file's way from before a turn until now, as far as it is known.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Way {
    /// What it was before the turn.
    pub(super) was: Found,
    /// What the list says it is. `None` when that can't be said: a tool
    /// that was changing it never said that it was done.
    last: Option<Found>,
    /// Whether somebody else changed it between two changes by the model.
    others: bool,
    /// Whether a command changed it after the model's last change.
    command: bool,
}

impl Way {
    const fn from(was: Found) -> Self {
        Self {
            was,
            last: None,
            others: false,
            command: false,
        }
    }

    /// Takes the next line about the file.
    fn next(&mut self, line: &Line) {
        match line {
            Line::Changing { was, .. } => {
                // It has to be as it was left. Where nobody knows how it was
                // left, it has to be as it was at the start.
                let known = self.last.as_ref().unwrap_or(&self.was);
                self.others |= !known.same_as(was);
                self.last = None;
                if self.others {
                    return;
                }
                self.command = false;
            }
            Line::Changed { now, .. } => self.last = Some(now.clone()),
            Line::Touched { now, .. } => {
                self.last = Some(now.clone());
                self.command = true;
            }
            Line::Began { .. } | Line::Ran { .. } => {}
        }
    }

    /// What to say of the file, which is `there` now. `None` when it is
    /// what it was before the turn.
    pub(super) fn now(&self, there: &Found) -> Option<FileNow> {
        if self.was.same_as(there) {
            return None;
        }
        if let Found::NotKept { why } = &self.was {
            return Some(FileNow::NotKept(*why));
        }
        if *there == Found::Absent {
            return Some(FileNow::Gone);
        }
        let as_left = self.last.as_ref().is_some_and(|last| last.same_as(there));
        Some(match (as_left && !self.others, self.command) {
            (true, false) => FileNow::AsLeft,
            (true, true) => FileNow::CommandToo,
            (false, _) => FileNow::ChangedSince,
        })
    }
}

/// The files changed in these lines, each with its way from the first change
/// there, in the order of those changes.
pub(super) fn ways(lines: &[Line]) -> Vec<(PathBuf, Way)> {
    let mut ways: Vec<(PathBuf, Way)> = Vec::new();
    let mut at: HashMap<&Path, usize> = HashMap::new();
    for line in lines {
        let (Line::Changing { path, .. } | Line::Changed { path, .. } | Line::Touched { path, .. }) =
            line
        else {
            continue;
        };
        if let Some(way) = at.get(path.as_path()).and_then(|at| ways.get_mut(*at)) {
            way.1.next(line);
        } else if let Line::Changing { was, .. } = line {
            at.insert(path, ways.len());
            ways.push((path.clone(), Way::from(was.clone())));
        }
    }
    ways
}

/// What the turns on the list changed.
pub(super) fn listed(folder: &Folder) -> Result<Vec<TurnChanges>, KeptFilesError> {
    match folder.lines() {
        Ok(lines) => Ok(turns(folder, &lines)),
        Err(error) => Err(KeptFilesError::folder(&folder.path, error)),
    }
}

/// Every turn on the list, the first one first, with what going back to
/// before it finds.
fn turns(folder: &Folder, lines: &[Line]) -> Vec<TurnChanges> {
    // Each file is looked at once, however many turns changed it.
    let mut there: HashMap<PathBuf, Found> = HashMap::new();
    turns_of(lines)
        .into_iter()
        .map(|turn| {
            let mut others = 0;
            let mut going_back = false;
            let mut here = HashSet::new();
            for line in lines.iter().filter(|line| *line.turn() == turn) {
                match line {
                    Line::Ran { .. } => others += 1,
                    Line::Began { going_back: is, .. } => going_back = *is,
                    Line::Changing { path, .. } => {
                        here.insert(path);
                    }
                    _ => {}
                }
            }
            let mut files = Vec::new();
            // Nothing to work out for a turn that wrote no file.
            let ways = if here.is_empty() {
                Vec::new()
            } else {
                ways(since(lines, &turn))
            };
            for (path, way) in ways {
                if !here.contains(&path) {
                    continue;
                }
                let found = there
                    .entry(path.clone())
                    .or_insert_with(|| folder.look(&path));
                if let Some(now) = way.now(found) {
                    files.push(change(path, &way, now, found));
                }
            }
            TurnChanges {
                turn,
                going_back,
                files,
                others,
            }
        })
        .collect()
}

fn change(path: PathBuf, way: &Way, now: FileNow, there: &Found) -> FileChange {
    FileChange {
        path,
        was: if way.was == Found::Absent {
            FileWas::Absent
        } else {
            FileWas::There
        },
        now,
        seen: there.digest().cloned(),
    }
}

/// The lines from the beginning of `turn` on. The list is in the order in
/// which things happened.
pub(super) fn since<'a>(lines: &'a [Line], turn: &TurnId) -> &'a [Line] {
    let began = |line: &Line| matches!(line, Line::Began { turn: this, .. } if this == turn);
    let at = lines.iter().position(began).unwrap_or(lines.len());
    &lines[at..]
}

/// What the list last says of each file. `None` for one that a tool was
/// changing and never said it was done with.
fn last_known(lines: &[Line]) -> HashMap<&Path, Option<&Found>> {
    let mut last = HashMap::new();
    for line in lines {
        match line {
            Line::Changing { path, .. } => last.insert(path.as_path(), None),
            Line::Changed { path, now, .. } | Line::Touched { path, now, .. } => {
                last.insert(path.as_path(), Some(now))
            }
            Line::Began { .. } | Line::Ran { .. } => None,
        };
    }
    last
}

/// The files that are as the list says, for a command that is about to
/// run: what is different afterwards, it changed.
pub(super) fn as_left(folder: &Folder, lines: &[Line]) -> Vec<(PathBuf, Found)> {
    last_known(lines)
        .into_iter()
        .filter_map(|(path, now)| Some((path, now?)))
        .filter(|(path, now)| folder.look(path).same_as(now))
        .map(|(path, now)| (path.to_path_buf(), now.clone()))
        .collect()
}

/// What a command changed of the files that were `as_left` when it began. A
/// file that was written again meanwhile, by an agent, has a line of its
/// own for that.
pub(super) fn touched(
    folder: &Folder,
    lines: &[Line],
    turn: &TurnId,
    as_left: Vec<(PathBuf, Found)>,
) -> Vec<Line> {
    let last = last_known(lines);
    as_left
        .into_iter()
        .filter(|(path, was)| last.get(path.as_path()) == Some(&Some(was)))
        .filter_map(|(path, was)| {
            let now = folder.look(&path);
            let turn = turn.clone();
            (!now.same_as(&was)).then_some(Line::Touched { turn, path, now })
        })
        .collect()
}
