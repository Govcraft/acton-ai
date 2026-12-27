//! What going back to before a turn would find, worked out from the list
//! and from what is on disk.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use super::chat::Touched;
use super::folder::{turns_of, Folder, Found, LeftBy, Line};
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
    /// What it was on the way with nobody else's change in it. A going back
    /// that writes one of these takes the file back to that place.
    known: Vec<(Found, bool)>,
    /// What the last going back found, when that was the chat's own work and
    /// nothing came after. Another chat that shares these files may have
    /// undone it.
    undone: Option<(Found, bool)>,
    /// What a going back found that is not said to be done.
    found: Option<Found>,
}

impl Way {
    fn from(was: Found) -> Self {
        Self {
            known: vec![(was.clone(), false)],
            was,
            last: None,
            others: false,
            command: false,
            undone: None,
            found: None,
        }
    }

    /// Takes the next line about the file, which a tool wrote, or a command.
    fn next(&mut self, line: &Line) {
        self.undone = None;
        match line {
            Line::Changing { was, .. } => self.is_about_to_change(was),
            Line::Changed { now, .. } => self.is_now(now, self.command),
            Line::Touched { now, .. } => self.is_now(now, true),
            Line::Began { .. } | Line::Ran { .. } => {}
        }
    }

    fn is_about_to_change(&mut self, was: &Found) {
        // It has to be as it was left. Where nobody knows how it was
        // left, it has to be as it was at the start.
        let known = self.last.as_ref().unwrap_or(&self.was);
        self.others |= !known.same_as(was);
        self.last = None;
        if !self.others {
            self.command = false;
        }
    }

    fn is_now(&mut self, now: &Found, command: bool) {
        self.last = Some(now.clone());
        self.command = command;
        if !self.others {
            self.known.push((now.clone(), command));
        }
    }

    /// Takes the next line about the file when a person went back. `far` says
    /// that it was to before a turn that came before this way begins.
    fn goes_back(&mut self, line: &Line, far: bool) {
        match line {
            Line::Changing { was, left_by, .. } => {
                self.found = Some(was.clone());
                self.undone = left_by.map(|by| (was.clone(), by == LeftBy::Command));
                match &self.undone {
                    Some(found) => {
                        self.known.push(found.clone());
                        self.last = None;
                    }
                    None => self.is_about_to_change(was),
                }
            }
            Line::Changed { now, .. } => {
                // What the chat put back itself is not somebody else's
                // change, unless it was that before. What the file was before
                // this way begins is nobody's change on it. But it may have
                // failed, and then the file is as it was found.
                let found = self.found.take();
                if far && !found.is_some_and(|found| found.same_as(now)) {
                    self.known.push((now.clone(), false));
                }
                let mut known = self.known.iter().rev();
                let known = known.find(|(known, _)| known.same_as(now));
                self.others = known.is_none();
                self.command = known.is_some_and(|(_, command)| *command);
                self.last = Some(now.clone());
            }
            _ => {}
        }
    }

    /// Who left the file as it is `there`. `None` when that was somebody
    /// else, or nobody.
    pub(super) fn left_by(&self, there: &Found) -> Option<LeftBy> {
        match self.now(there)? {
            FileNow::AsLeft => Some(LeftBy::Model),
            FileNow::CommandToo => Some(LeftBy::Command),
            _ => None,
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
        let last = self.last.as_ref().filter(|last| last.same_as(there));
        let last = last.filter(|_| !self.others).map(|_| self.command);
        let undone = self.undone.as_ref();
        let undone = undone.filter(|(found, _)| found.same_as(there));
        Some(match last.or(undone.map(|(_, command)| *command)) {
            Some(false) => FileNow::AsLeft,
            Some(true) => FileNow::CommandToo,
            None if *there == Found::Absent => FileNow::Gone,
            None => FileNow::ChangedSince,
        })
    }
}

/// The files changed in the lines from `from` on, each with its way from the
/// first change there, in the order of those changes. The lines before that
/// say what a file was that only a going back changed since.
pub(super) fn ways(lines: &[Line], from: usize) -> Vec<(PathBuf, Way)> {
    let (earlier, lines) = lines.split_at(from);
    let earlier_turns: HashSet<&TurnId> = earlier.iter().map(Line::turn).collect();
    let left = last_known(earlier);
    let was_left = |path: &PathBuf, was: &Found| {
        let left = left.get(path.as_path()).copied().flatten();
        left.is_some_and(|left| left.same_as(was))
    };
    let mut ways: Vec<(PathBuf, Way)> = Vec::new();
    let mut at: HashMap<&Path, usize> = HashMap::new();
    let first = lines.first().map(Line::turn);
    // Each going back, and whether it went to before a turn that is earlier.
    let went_back: HashMap<&TurnId, bool> = lines
        .iter()
        .filter_map(|line| match line {
            Line::Began {
                turn,
                going_back: true,
                before,
            } => {
                let before = before.as_ref();
                let far = before.is_some_and(|before| earlier_turns.contains(before));
                Some((turn, far))
            }
            _ => None,
        })
        .collect();
    // What a going back found of files that nothing before it here changed.
    let mut found: HashMap<&Path, &Line> = HashMap::new();
    for line in lines {
        let (Line::Changing { path, .. } | Line::Changed { path, .. } | Line::Touched { path, .. }) =
            line
        else {
            continue;
        };
        // One that is itself undone counts like a turn: what it wrote is what
        // goes.
        let goes_back = went_back.get(line.turn()).copied();
        let goes_back = goes_back.filter(|_| first != Some(line.turn()));
        if let Some(way) = at.get(path.as_path()).and_then(|at| ways.get_mut(*at)) {
            if let Some(far) = goes_back {
                way.1.goes_back(line, far);
            } else {
                way.1.next(line);
            }
            continue;
        }
        let way = match (line, goes_back) {
            // It took back a change from before these lines, so at the start
            // the file was as that change had left it, and so it was found.
            (Line::Changing { was, .. }, Some(true)) if was_left(path, was) => {
                let mut way = Way::from(was.clone());
                way.goes_back(line, true);
                way
            }
            (Line::Changing { .. }, Some(_)) => {
                found.insert(path, line);
                continue;
            }
            (Line::Changing { was, .. }, None) => Way::from(was.clone()),
            // The turn whose change went back is not on this list. The file
            // is as it was before that turn, and so as it was at the start.
            (Line::Changed { now, .. }, Some(far)) => {
                let Some(changing) = found.get(path.as_path()) else {
                    continue;
                };
                let mut way = Way::from(now.clone());
                way.goes_back(changing, far);
                way.goes_back(line, far);
                way
            }
            _ => continue,
        };
        at.insert(path, ways.len());
        ways.push((path.clone(), way));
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
            let mut with_later = Vec::new();
            for (path, way) in ways(lines, began(lines, &turn).unwrap_or(lines.len())) {
                let found = there
                    .entry(path.clone())
                    .or_insert_with(|| folder.look(&path));
                if let Some(now) = way.now(found) {
                    with_later.push(change(path, &way, now, found));
                }
            }
            let its_own = with_later.iter().filter(|file| here.contains(&file.path));
            TurnChanges {
                turn,
                going_back,
                files: its_own.cloned().collect(),
                with_later,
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

/// Where on the list `turn` begins. The list is in the order in which things
/// happened.
pub(super) fn began(lines: &[Line], turn: &TurnId) -> Option<usize> {
    let began = |line: &Line| matches!(line, Line::Began { turn: this, .. } if this == turn);
    lines.iter().position(began)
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

/// The lines for what a command changed. A file that was written again
/// meanwhile, by an agent, has a line of its own for that.
pub(super) fn touched(lines: &[Line], turn: &TurnId, touched: Vec<Touched>) -> Vec<Line> {
    let last = last_known(lines);
    touched
        .into_iter()
        .filter(|one| last.get(one.path.as_path()) == Some(&Some(&one.was)))
        .map(|Touched { path, now, .. }| Line::Touched {
            turn: turn.clone(),
            path,
            now,
        })
        .collect()
}
