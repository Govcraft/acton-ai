//! The panel for going back: the person's messages, and for the one they
//! choose what to go back on.
//!
//! It keeps no chat and touches no file. It is given the
//! [points](crate::session::back) and answers a key with what the person
//! wants.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use chrono::{DateTime, FixedOffset};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::text::{count, truncate, width, Line, Tone};
use crate::approval::make_safe;
use crate::kept_files::{FileChange, FileNow, FileWas, NotKept, WhyLeft};
use crate::session::back::{
    ConversationBack, Did as GoingDid, Done, FilesBack, GoBack, NotBack, Places, Point, WentBack,
    Work,
};
use crate::session::row::RowId;
use crate::types::TurnId;

/// What the person wants to go back on.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Wanted {
    /// The message to go back to before.
    pub at: RowId,
    /// When it was sent.
    pub asked: Option<SystemTime>,
    /// Whether the conversation goes back.
    pub conversation: bool,
    /// Whether the files do, with those that somebody else changed and the
    /// person picked all the same.
    pub files: Option<Vec<FileChange>>,
}

impl Wanted {
    /// The same for the open chat `session`. What it said until now is kept
    /// under a name with the time it goes back to.
    pub(crate) fn asked_of(self, session: &str, now: DateTime<FixedOffset>) -> GoBack {
        let before = self.asked.map_or(now, |asked| {
            DateTime::<chrono::Utc>::from(asked).with_timezone(now.offset())
        });
        let aside = format!("{session}-before-{}", before.format("%H%M"));
        let going = match (self.conversation, self.files.is_some()) {
            (true, true) => GoBack::both(self.at, aside),
            (true, false) => GoBack::conversation(self.at, aside),
            (false, _) => GoBack::files(self.at),
        };
        let files = self.files.unwrap_or_default();
        let going = files.iter().fold(going, GoBack::naming);
        going.titled(format!("{session}, before {}", before.format("%H:%M")))
    }
}

/// What a key in the panel asked for.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Did {
    Stay,
    Close,
    Go(Wanted),
    /// Undo the last going back on the files, which is this.
    Undo(TurnId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum What {
    Conversation,
    Files,
    Both,
}

/// The question about one point.
#[derive(Debug)]
struct Asking {
    /// Which point.
    point: usize,
    what: Vec<What>,
    /// The row the mark is on: one of `what`, then the files to pick.
    at: usize,
    /// The places, among the point's files, of those that can be picked.
    can_pick: Vec<usize>,
    picked: BTreeSet<usize>,
}

/// The open panel.
#[derive(Debug)]
pub(crate) struct Panel {
    /// Newest first.
    points: Vec<Point>,
    undo: Option<TurnId>,
    /// Whether the conversation can go back.
    conversation: bool,
    /// Why nothing is known of the files.
    files_unknown: Option<String>,
    workspace: PathBuf,
    now: DateTime<FixedOffset>,
    at: usize,
    asking: Option<Asking>,
}

impl Panel {
    /// The panel on `places`. `None` when there is nothing to go back to or
    /// to undo. `now` says what is today and where the clock stands.
    pub(crate) fn new(
        places: Places,
        workspace: PathBuf,
        now: DateTime<FixedOffset>,
    ) -> Option<Self> {
        let Places {
            mut points,
            undo,
            conversation,
            files_unknown,
            ..
        } = places;
        points.retain(|point| !choices(point, conversation).is_empty());
        points.reverse();
        if points.is_empty() && undo.is_none() {
            return None;
        }
        Some(Self {
            // The mark starts on a message, not on the undoing above it.
            at: usize::from(undo.is_some() && !points.is_empty()),
            points,
            undo,
            conversation,
            files_unknown: files_unknown.map(|why| make_safe(&why).replace('\n', " ")),
            workspace,
            now,
            asking: None,
        })
    }

    /// The keys, for the input box to show.
    pub(crate) fn keys(&self) -> &'static str {
        match &self.asking {
            None => "↑↓ choose · enter opens · esc closes",
            Some(asking) if asking.on_a_file() => "↑↓ choose · space picks the file · esc back",
            Some(asking) if !asking.can_pick.is_empty() => {
                "↑↓ choose · enter goes back · ↓ to the files to pick · esc back"
            }
            Some(_) => "↑↓ choose · enter goes back · esc back",
        }
    }

    /// A key was pressed while the panel is open.
    pub(crate) fn key(&mut self, key: KeyEvent) -> Did {
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        if control && matches!(key.code, KeyCode::Char('c' | 'd')) {
            return Did::Close;
        }
        let up = key.code == KeyCode::Up || (control && key.code == KeyCode::Char('p'));
        let down = key.code == KeyCode::Down || (control && key.code == KeyCode::Char('n'));
        let undo_rows = usize::from(self.undo.is_some());

        let Some(asking) = self.asking.as_mut() else {
            let last = (self.points.len() + undo_rows).saturating_sub(1);
            match key.code {
                _ if up => self.at = self.at.saturating_sub(1),
                _ if down => self.at = (self.at + 1).min(last),
                KeyCode::Home => self.at = 0,
                KeyCode::End => self.at = last,
                KeyCode::Esc => return Did::Close,
                KeyCode::Enter => match self.at.checked_sub(undo_rows) {
                    Some(point) => {
                        let on = &self.points[point];
                        self.asking = Some(Asking::about(point, on, self.conversation));
                    }
                    None => {
                        return self
                            .undo
                            .as_ref()
                            .map_or(Did::Stay, |undo| Did::Undo(undo.clone()))
                    }
                },
                _ => {}
            }
            return Did::Stay;
        };

        let last = asking.what.len() + asking.can_pick.len() - 1;
        match key.code {
            _ if up => asking.at = asking.at.saturating_sub(1),
            _ if down => asking.at = (asking.at + 1).min(last),
            KeyCode::Esc => self.asking = None,
            KeyCode::Char(' ') | KeyCode::Enter if asking.on_a_file() => {
                let file = asking.can_pick[asking.at - asking.what.len()];
                if !asking.picked.remove(&file) {
                    asking.picked.insert(file);
                }
            }
            // Nothing would go back, so the files to pick come first.
            KeyCode::Enter if asking.waits_for_a_pick(&self.points[asking.point].since) => {
                asking.at = asking.what.len();
            }
            KeyCode::Enter => return Did::Go(asking.wanted(&self.points[asking.point])),
            _ => {}
        }
        Did::Stay
    }

    /// The panel's rows, no more than `most` of them.
    pub(crate) fn rows(&self, room: usize, most: usize) -> Vec<Line> {
        let (mut rows, list, marked) = match &self.asking {
            None => self.messages(room),
            Some(asking) => self.question(asking, room),
        };
        rows.truncate(most);
        let window = most - rows.len();
        // What does not fit is counted, in a row of its own.
        let (from, shown) = if list.len() <= window {
            (0, list.len())
        } else {
            let shown = window.saturating_sub(1);
            let from = (marked + 1).saturating_sub(shown);
            (from, shown)
        };
        let hidden = list.len() - shown;
        rows.extend(list.into_iter().skip(from).take(shown));
        if hidden > 0 && rows.len() < most {
            rows.push(Line::dim(format!("    … {} more", count(hidden as u64))));
        }
        rows
    }

    /// The title, the messages, and where the mark is among them.
    fn messages(&self, room: usize) -> (Vec<Line>, Vec<Line>, usize) {
        let mut list = Vec::new();
        if self.undo.is_some() {
            let said = "have the files again as they were before the last going back";
            list.push(
                marked(self.at == 0).with(Tone::Plain, truncate(said, room.saturating_sub(4))),
            );
        }
        for point in &self.points {
            let chosen = self.at == list.len();
            let when = format!("{:<7}", self.when(point));
            let did = by_it_in_words(&point.by_it);
            let text_room = room.saturating_sub(4 + width(&when) + width(&did) + 3);
            let text = truncate(&first_line(&point.message.text), text_room.max(8));
            let gap = " ".repeat(text_room.saturating_sub(width(&text)) + 2);
            let tone = if chosen { Tone::Strong } else { Tone::Plain };
            let row = marked(chosen)
                .with(Tone::Dim, when)
                .with(tone, text)
                .with(Tone::Dim, format!("{gap}{did}"));
            list.push(row.fit(room));
        }
        let mut rows = vec![Line::of(Tone::Strong, "  Go back to before")];
        if let Some(why) = &self.files_unknown {
            let said = format!("  Files cannot go back now: {why}");
            rows.push(Line::dim(truncate(&said, room)));
        }
        (rows, list, self.at)
    }

    /// When the message was sent, short.
    fn when(&self, point: &Point) -> String {
        let Some(asked) = point.asked else {
            return String::new();
        };
        let asked = DateTime::<chrono::Utc>::from(asked).with_timezone(self.now.offset());
        if asked.date_naive() == self.now.date_naive() {
            asked.format("%H:%M").to_string()
        } else {
            asked.format("%-d %b").to_string()
        }
    }

    /// The question with all that is to be known before it is answered, then
    /// the files, and which of those the mark is on.
    fn question(&self, asking: &Asking, room: usize) -> (Vec<Line>, Vec<Line>, usize) {
        let point = &self.points[asking.point];
        let since = &point.since;
        let said = first_line(&point.message.text);
        let mut rows = vec![Line::of(
            Tone::Strong,
            format!("  Before \"{}\"", truncate(&said, room.saturating_sub(12))),
        )];
        for (at, what) in asking.what.iter().enumerate() {
            let going = since
                .files
                .iter()
                .enumerate()
                .filter(|(place, file)| goes_by_itself(file) || asking.picked.contains(place))
                .count();
            let all = since.files.len();
            let (name, note) = match what {
                What::Conversation => (
                    "the conversation",
                    "your message comes back into the box".to_string(),
                ),
                What::Files if going == all => {
                    ("the files", format!("puts back {}", files_in_words(all)))
                }
                What::Files if going == 0 => {
                    ("the files", "none goes back until you pick one".to_string())
                }
                What::Files => ("the files", format!("puts back {going} of {all}")),
                What::Both => ("both", String::new()),
            };
            let row = marked(asking.at == at)
                .with(Tone::Plain, format!("{name:<18}"))
                .with(Tone::Dim, note);
            rows.push(row.fit(room));
        }
        let notes = notes(since);
        rows.extend(
            notes
                .iter()
                .flat_map(|note| Line::dim(format!("  {note}")).wrap_with_indent(room, 2)),
        );
        let list = since
            .files
            .iter()
            .enumerate()
            .map(|(place, file)| self.file(asking, place, file, room))
            .collect();
        let marked = asking
            .at
            .checked_sub(asking.what.len())
            .map_or(0, |at| asking.can_pick[at]);
        (rows, list, marked)
    }

    fn file(&self, asking: &Asking, place: usize, file: &FileChange, room: usize) -> Line {
        let on_it = asking
            .at
            .checked_sub(asking.what.len())
            .is_some_and(|at| asking.can_pick[at] == place);
        let picked = asking.picked.contains(&place);
        let (tone, mark, note) = match (file.now, file.was) {
            (FileNow::AsLeft, FileWas::There) => (Tone::Good, "✓", "goes back"),
            (FileNow::AsLeft, FileWas::Absent) => {
                (Tone::Good, "✓", "is removed, the model made it")
            }
            (FileNow::CommandToo, FileWas::There) => {
                (Tone::Good, "✓", "goes back, a command changed it too")
            }
            (FileNow::CommandToo, FileWas::Absent) => {
                (Tone::Good, "✓", "is removed, a command changed it too")
            }
            (FileNow::ChangedSince, _) if picked => {
                (Tone::Busy, "✓", "goes back, later changes included")
            }
            (FileNow::ChangedSince, _) => (Tone::Busy, "!", "stays, it was changed since"),
            (FileNow::Gone, FileWas::There) if picked => (Tone::Busy, "✓", "comes back"),
            (FileNow::Gone, FileWas::There) => {
                (Tone::Busy, "!", "stays away, it was removed since")
            }
            (FileNow::Gone, FileWas::Absent) => (Tone::Dim, "·", "is gone already"),
            (FileNow::NotKept(why), _) => (Tone::Bad, "✗", why_not(why)),
        };
        let path = file
            .path
            .strip_prefix(&self.workspace)
            .unwrap_or(&file.path);
        let path = make_safe(&path.to_string_lossy());
        let path_room = room.saturating_sub(6 + 2 + width(note)).max(12);
        marked(on_it)
            .with(tone, mark)
            .with(Tone::Plain, format!(" {}", truncate(&path, path_room)))
            .with(Tone::Dim, format!("  {note}"))
            .fit(room)
    }
}

impl Asking {
    fn about(point: usize, on: &Point, conversation: bool) -> Self {
        let files = &on.since.files;
        let can_pick: Vec<usize> = files
            .iter()
            .enumerate()
            .filter(|(_, file)| can_be_picked(file))
            .map(|(place, _)| place)
            .collect();
        let what = choices(on, conversation);
        Self {
            point,
            can_pick: if what.contains(&What::Files) {
                can_pick
            } else {
                Vec::new()
            },
            what,
            at: 0,
            picked: BTreeSet::new(),
        }
    }

    fn on_a_file(&self) -> bool {
        self.at >= self.what.len()
    }

    /// Whether the row the mark is on asks for files, and none of them goes
    /// back as things stand.
    fn waits_for_a_pick(&self, since: &Work) -> bool {
        self.what
            .get(self.at)
            .is_some_and(|what| *what != What::Conversation)
            && self.picked.is_empty()
            && !since.files.iter().any(goes_by_itself)
    }

    fn wanted(&self, point: &Point) -> Wanted {
        let what = self.what[self.at];
        let picked = || {
            let picked = self.picked.iter();
            picked.map(|place| point.since.files[*place].clone())
        };
        Wanted {
            at: point.at.clone(),
            asked: point.asked,
            conversation: what != What::Files,
            files: (what != What::Conversation).then(|| picked().collect()),
        }
    }
}

/// What can go back to before the point.
fn choices(on: &Point, conversation: bool) -> Vec<What> {
    let mut files = on.since.files.iter();
    let any = files.any(|file| goes_by_itself(file) || can_be_picked(file));
    match (conversation, on.since.before.is_some() && any) {
        (true, true) => vec![What::Conversation, What::Files, What::Both],
        (true, false) => vec![What::Conversation],
        (false, true) => vec![What::Files],
        (false, false) => Vec::new(),
    }
}

const fn goes_by_itself(file: &FileChange) -> bool {
    matches!(file.now, FileNow::AsLeft | FileNow::CommandToo)
}

const fn can_be_picked(file: &FileChange) -> bool {
    match file.now {
        FileNow::ChangedSince => true,
        FileNow::Gone => matches!(file.was, FileWas::There),
        _ => false,
    }
}

/// What does not go back whatever is chosen. Said before the choice.
fn notes(since: &Work) -> Vec<String> {
    let mut notes = Vec::new();
    match since.others {
        0 => {}
        1 => notes.push(
            "The model ran 1 command or other tool since. What that changed stays.".to_string(),
        ),
        more => notes.push(format!(
            "The model ran {more} commands or other tools since. What those changed stays."
        )),
    }
    match since.unknown {
        0 => {}
        1 => notes.push("For 1 answer since, it is not known which files it changed.".to_string()),
        more => notes.push(format!(
            "For {more} answers since, it is not known which files they changed."
        )),
    }
    match since.facts {
        0 => {}
        1 => notes.push("1 change to project memory since stays. /memory shows it.".to_string()),
        more => notes.push(format!(
            "{more} changes to project memory since stay. /memory shows them."
        )),
    }
    notes
}

fn by_it_in_words(work: &Work) -> String {
    let mut said = Vec::new();
    if !work.files.is_empty() {
        said.push(files_in_words(work.files.len()));
    }
    match work.others {
        0 => {}
        1 => said.push("1 other call".to_string()),
        more => said.push(format!("{more} other calls")),
    }
    if work.unknown > 0 {
        said.push("files not known".to_string());
    }
    said.join(" · ")
}

fn files_in_words(files: usize) -> String {
    match files {
        1 => "1 file".to_string(),
        more => format!("{} files", count(more as u64)),
    }
}

const fn why_not(why: NotKept) -> &'static str {
    match why {
        NotKept::TooLarge => "stays, it was too large to keep a copy",
        NotKept::NoRoom => "stays, there was no room for a copy",
        NotKept::Unreadable => "stays, it could not be read for a copy",
        NotKept::NotAFile => "stays, it is not a plain file",
        NotKept::NotWritten | NotKept::TooSlow => "stays, no copy was made",
    }
}

/// What came of going back, for the person. `workspace` is where the chat
/// works.
pub(crate) fn outcome_lines(went: &WentBack, workspace: &Path) -> Vec<Line> {
    let gone = match &went.result {
        Ok(gone) => gone,
        Err(why) => return vec![bad(why_not_back(why))],
    };
    let mut lines = Vec::new();
    match &gone.conversation {
        Some(ConversationBack::GoesOn { set_aside, .. }) => {
            let set_aside = make_safe(set_aside);
            lines.push(good("The conversation went back.").with(
                Tone::Dim,
                format!(" All that was said is kept as the session '{set_aside}'."),
            ));
        }
        Some(ConversationBack::Stays { why }) => {
            let why = why.as_deref().map_or_else(
                || "it is not known which files went back".to_string(),
                make_safe,
            );
            lines.push(bad(format!("The conversation stays as it is: {why}")));
        }
        Some(ConversationBack::Unknown { why }) => lines.push(bad(format!(
            "The session database did not say whether the conversation went back: {}. What is \
             shown here is what the session holds now.",
            make_safe(why)
        ))),
        None => {}
    }
    match &gone.files {
        Some(FilesBack::Done(done)) => files_lines(done, workspace, &mut lines),
        Some(FilesBack::Unknown { why }) => lines.push(bad(format!(
            "It is not known which files went back: {}. Some may have.",
            make_safe(why)
        ))),
        None => {}
    }
    if let Some(earlier) = &gone.earlier {
        let earlier = make_safe(earlier);
        lines.push(Line::dim(format!(
            "  Only files come forward again. The conversation from before it went back is in \
             the session '{earlier}': /sessions {earlier} opens it."
        )));
    }
    lines
}

fn files_lines(done: &Done, workspace: &Path, lines: &mut Vec<Line>) {
    let shown = |path: &Path| {
        let path = path.strip_prefix(workspace).unwrap_or(path);
        make_safe(&path.to_string_lossy()).replace('\n', " ")
    };
    if done.files.is_empty() {
        lines.push(Line::dim("  No file was put back."));
    } else {
        let files = files_in_words(done.files.len());
        let undo = match done.did {
            _ if done.undo.is_none() => "",
            GoingDid::PutBack => " /back can undo it.",
            GoingDid::Undid => " /back can undo that too.",
        };
        let said = match done.did {
            GoingDid::PutBack => format!("{files} put back."),
            GoingDid::Undid => format!("{files} as before the last going back."),
        };
        lines.push(good(said).with(Tone::Dim, undo));
        for file in done.files.iter().take(FILES_SAID) {
            let note = if file.there { "" } else { "  removed" };
            let row = Line::plain(format!("      {}", shown(&file.path)));
            lines.push(row.with(Tone::Dim, note));
        }
        if let Some(more @ 1..) = done.files.len().checked_sub(FILES_SAID) {
            lines.push(Line::dim(format!("      … {} more", count(more as u64))));
        }
    }
    // Each of these is said: the person may count on it being back.
    for (path, why) in &done.left {
        let row = Line::plain("  ").with(Tone::Busy, "!");
        let row = row.with(Tone::Plain, format!(" {}", shown(path)));
        lines.push(row.with(Tone::Dim, format!("  {}", why_left(why))));
    }
}

/// How many of the files that went back are named.
const FILES_SAID: usize = 8;

fn why_left(why: &WhyLeft) -> String {
    match why {
        WhyLeft::ChangedSince => "stays, it was changed since".to_string(),
        WhyLeft::Gone => "stays away, it was removed since".to_string(),
        WhyLeft::ChangedAgain => "stays, it changed while you chose".to_string(),
        WhyLeft::NotKept(why) => why_not(*why).to_string(),
        WhyLeft::NowNotKept(_) => "stays, no copy could be made of what it is now".to_string(),
        WhyLeft::ThroughALink => "stays, a link is in the way".to_string(),
        WhyLeft::Failed { why } => format!("stays: {}", make_safe(why)),
    }
}

fn why_not_back(why: &NotBack) -> String {
    match why {
        NotBack::Busy => "Something still runs. Stop it first, then go back.".to_string(),
        NotBack::Waiting => {
            "A message still waits. Take it back with the up arrow, or let it go first.".to_string()
        }
        NotBack::GoingBack => "The chat goes back already.".to_string(),
        NotBack::Closing => "The chat is closing.".to_string(),
        NotBack::NotSaved { why } => format!(
            "Not everything of this chat is saved, and it would be lost: {}. Nothing was changed.",
            make_safe(why)
        ),
        NotBack::NoStore => "This chat is not saved, so only files can go back.".to_string(),
        NotBack::NoSuchMessage => "That message is not in this chat any more.".to_string(),
        NotBack::NothingKept => {
            "It is not known what was changed since, so no file can go back.".to_string()
        }
        NotBack::CannotUndo => "That cannot be undone any more.".to_string(),
        NotBack::Files { why } => {
            format!(
                "No file was put back: {}. Nothing was changed.",
                make_safe(why)
            )
        }
        NotBack::LetGo => {
            "The chat ended before it was back. Look at your files before you go on.".to_string()
        }
    }
}

fn good(said: impl Into<String>) -> Line {
    Line::plain("  ")
        .with(Tone::Good, "✓ ")
        .with(Tone::Plain, said)
}

fn bad(said: impl Into<String>) -> Line {
    Line::plain("  ")
        .with(Tone::Bad, "✗ ")
        .with(Tone::Plain, said)
}

pub(super) fn first_line(text: &str) -> String {
    let line = text.lines().find(|line| !line.trim().is_empty());
    match line {
        Some(line) => make_safe(line.trim()),
        None => "a picture".to_string(),
    }
}

pub(super) fn marked(chosen: bool) -> Line {
    if chosen {
        Line::of(Tone::Accent, "  › ")
    } else {
        Line::plain("    ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kept_files::TurnChanges;
    use crate::session::back::points;
    use crate::session::row::{Answer, Question, Row, What as Is};
    use chrono::TimeZone as _;

    fn now() -> DateTime<FixedOffset> {
        chrono::Local::now().fixed_offset()
    }

    fn places(points: Vec<Point>) -> Places {
        Places {
            points,
            conversation: true,
            ..Places::default()
        }
    }

    fn file(path: &str, was: FileWas, now: FileNow) -> FileChange {
        FileChange {
            path: format!("/work/{path}").into(),
            was,
            now,
            seen: None,
        }
    }

    /// Two messages. The second changed one file of each kind.
    fn panel() -> (Panel, Vec<Point>, Vec<TurnChanges>) {
        let turns = [TurnId::new(), TurnId::new()];
        let mut rows = Vec::new();
        for (text, turn) in ["what is this?", "split it\nplease"].iter().zip(&turns) {
            rows.push(Row::new(Is::Question(Question::new(*text))));
            let mut answer = Answer::complete("done");
            answer.turn = Some(turn.clone());
            rows.push(Row::new(Is::Answer(answer.into())));
        }
        let files = vec![
            file("src/a.rs", FileWas::There, FileNow::AsLeft),
            file("src/new.rs", FileWas::Absent, FileNow::AsLeft),
            file("README.md", FileWas::There, FileNow::ChangedSince),
            file("big", FileWas::There, FileNow::NotKept(NotKept::TooLarge)),
        ];
        let changes = vec![
            TurnChanges {
                turn: turns[0].clone(),
                going_back: false,
                files: Vec::new(),
                with_later: files.clone(),
                others: 0,
            },
            TurnChanges {
                turn: turns[1].clone(),
                going_back: false,
                files: files.clone(),
                with_later: files,
                others: 1,
            },
        ];
        let points = points(&rows, &changes);
        let panel = Panel::new(places(points.clone()), "/work".into(), now());
        (panel.expect("there are messages"), points, changes)
    }

    fn press(panel: &mut Panel, codes: &[KeyCode]) -> Did {
        let mut did = Did::Stay;
        for code in codes {
            did = panel.key(KeyEvent::new(*code, KeyModifiers::NONE));
        }
        did
    }

    fn texts(panel: &Panel, most: usize) -> Vec<String> {
        let rows = panel.rows(70, most);
        assert!(rows.iter().all(|row| row.width() <= 70));
        let text = |row: &Line| row.text().trim_end().to_string();
        rows.iter().map(text).collect()
    }

    #[test]
    fn the_messages_are_listed_newest_first_with_what_each_did() {
        let (panel, points, _) = panel();
        let sent = |point: &Point| {
            let asked = point.asked.expect("the turn has a time");
            let asked = DateTime::<chrono::Local>::from(asked);
            asked.format("%H:%M").to_string()
        };

        let rows = texts(&panel, 20);

        assert_eq!(rows[0], "  Go back to before");
        let start = format!("  › {}  split it ", sent(&points[1]));
        assert!(rows[1].starts_with(&start), "{rows:#?}");
        assert!(rows[1].ends_with("  4 files · 1 other call"), "{rows:#?}");
        assert_eq!(rows[2], format!("    {}  what is this?", sent(&points[0])));
        assert_eq!(rows.len(), 3);
    }

    #[test]
    fn a_message_of_another_day_shows_the_day() {
        let (_, points, _) = panel();
        let later = FixedOffset::east_opt(0)
            .and_then(|utc| utc.with_ymd_and_hms(2100, 1, 1, 0, 0, 0).single())
            .expect("a time");
        let day = DateTime::<chrono::Utc>::from(points[1].asked.expect("a time"));
        let panel = Panel::new(places(points), "/work".into(), later).expect("messages");

        let day = day.format("%-d %b").to_string();
        assert!(texts(&panel, 20)[1].starts_with(&format!("  › {day}")));
    }

    #[test]
    fn all_that_stays_is_said_before_the_choice() {
        let (mut panel, _, _) = panel();
        press(&mut panel, &[KeyCode::Enter]);

        assert_eq!(
            texts(&panel, 20),
            [
                "  Before \"split it\"",
                "  › the conversation  your message comes back into the box",
                "    the files         puts back 2 of 4",
                "    both",
                "  The model ran 1 command or other tool since. What that changed",
                "  stays.",
                "    ✓ src/a.rs  goes back",
                "    ✓ src/new.rs  is removed, the model made it",
                "    ! README.md  stays, it was changed since",
                "    ✗ big  stays, it was too large to keep a copy",
            ]
        );
    }

    #[test]
    fn a_file_somebody_changed_goes_back_only_when_it_is_picked() {
        let (mut panel, points, changes) = panel();
        let point = &points[1];
        let go = press(&mut panel, &[KeyCode::Enter, KeyCode::Down, KeyCode::Enter]);
        assert_eq!(
            go,
            Did::Go(Wanted {
                at: point.at.clone(),
                conversation: false,
                asked: point.asked,
                files: Some(Vec::new()),
            })
        );

        // Two rows down is the only file that can be picked.
        press(
            &mut panel,
            &[KeyCode::Down, KeyCode::Down, KeyCode::Char(' ')],
        );
        let rows = texts(&panel, 20);
        assert!(rows.contains(&"    the files         puts back 3 of 4".to_string()));
        assert!(rows.contains(&"  › ✓ README.md  goes back, later changes included".to_string()));
        // Enter on a file picks it too. It never goes back by surprise.
        assert_eq!(press(&mut panel, &[KeyCode::Enter]), Did::Stay);
        press(&mut panel, &[KeyCode::Enter]);

        let go = press(&mut panel, &[KeyCode::Up, KeyCode::Enter]);
        assert_eq!(
            go,
            Did::Go(Wanted {
                at: point.at.clone(),
                conversation: true,
                asked: point.asked,
                files: Some(vec![changes[1].files[2].clone()]),
            })
        );
    }

    #[test]
    fn files_that_all_stay_have_to_be_picked_first() {
        let (_, points, _) = panel();
        let mut last = points[1].clone();
        last.since.files.retain(|file| !goes_by_itself(file));
        let mut panel = Panel::new(places(vec![last]), "/work".into(), now()).expect("a message");
        press(&mut panel, &[KeyCode::Enter, KeyCode::Down]);
        let none = "  › the files         none goes back until you pick one";
        assert_eq!(texts(&panel, 20)[2], none);

        // Enter only moves to the files, from "both" as well.
        for rows in [0, 1] {
            press(&mut panel, &[KeyCode::Down; 1][..rows]);
            assert_eq!(press(&mut panel, &[KeyCode::Enter]), Did::Stay);
            let on_the_file = "  › ! README.md  stays, it was changed since";
            assert!(texts(&panel, 20).contains(&on_the_file.to_string()));
            press(&mut panel, &[KeyCode::Up, KeyCode::Up]);
        }

        // Once one is picked, it goes.
        let picked = [KeyCode::Enter, KeyCode::Enter, KeyCode::Up, KeyCode::Up];
        press(&mut panel, &picked);
        assert_eq!(
            texts(&panel, 20)[2],
            "  › the files         puts back 1 of 2"
        );
        assert!(matches!(
            press(&mut panel, &[KeyCode::Enter]),
            Did::Go(Wanted { files: Some(files), .. }) if files.len() == 1
        ));
    }

    #[test]
    fn a_message_whose_changes_are_not_known_offers_the_conversation_alone() {
        let (_, points, _) = panel();
        let mut last = points[1].clone();
        last.since = Work::default();
        last.since.unknown = 2;
        let mut panel =
            Panel::new(places(vec![last.clone()]), "/work".into(), now()).expect("a message");

        press(&mut panel, &[KeyCode::Enter, KeyCode::Down]);

        assert_eq!(
            texts(&panel, 20),
            [
                "  Before \"split it\"",
                "  › the conversation  your message comes back into the box",
                "  For 2 answers since, it is not known which files they changed.",
            ]
        );
        assert_eq!(
            press(&mut panel, &[KeyCode::Enter]),
            Did::Go(Wanted {
                at: last.at,
                asked: last.asked,
                conversation: true,
                files: None
            })
        );
    }

    #[test]
    fn the_last_going_back_can_be_undone_from_the_list() {
        let (_, points, _) = panel();
        let turn = TurnId::new();
        let mut there = places(points);
        there.undo = Some(turn.clone());
        let mut panel = Panel::new(there, "/work".into(), now()).expect("messages");

        // The mark is on the newest message to begin with.
        assert!(texts(&panel, 20)[2].starts_with("  › "));
        assert_eq!(
            texts(&panel, 20)[1],
            "    have the files again as they were before the last going back"
        );
        assert_eq!(
            press(&mut panel, &[KeyCode::Up, KeyCode::Enter]),
            Did::Undo(turn)
        );
        assert!(Panel::new(places(Vec::new()), "/work".into(), now()).is_none());
    }

    #[test]
    fn a_small_window_keeps_the_mark_in_sight() {
        let (_, points, _) = panel();
        let many: Vec<Point> = std::iter::repeat_n(points[1].clone(), 30).collect();
        let mut panel = Panel::new(places(many), "/work".into(), now()).expect("messages");
        press(&mut panel, &[KeyCode::Down; 17]);

        for most in 0..12 {
            let rows = texts(&panel, most);
            assert!(rows.len() <= most);
            let marked = rows.iter().any(|row| row.starts_with("  › "));
            assert_eq!(marked, most >= 3, "{most}: {rows:#?}");
        }
        assert_eq!(texts(&panel, 8).last().unwrap(), "    … 24 more");
        // Esc leaves the question first, and then the panel.
        assert_eq!(
            press(&mut panel, &[KeyCode::Enter, KeyCode::Esc]),
            Did::Stay
        );
        assert_eq!(press(&mut panel, &[KeyCode::Esc]), Did::Close);
    }
}
