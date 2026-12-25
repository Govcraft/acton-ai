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

use crate::cli::approval::Answer;
use crate::policy::ToolInvocation;

/// Longest argument preview shown before a question.
const PREVIEW_MAX_CHARS: usize = 2000;

/// What the person is shown: the one argument that says what the call does,
/// or the whole argument object when no single field does.
#[must_use]
fn describe(invocation: &ToolInvocation) -> String {
    let arguments = &invocation.arguments;
    let salient = ["command", "path", "url"]
        .iter()
        .find_map(|key| arguments.get(key).and_then(serde_json::Value::as_str));
    let text = match salient {
        Some(value) => value.to_string(),
        None => serde_json::to_string_pretty(arguments).unwrap_or_else(|_| arguments.to_string()),
    };
    let clean = sanitize_block(&text);
    if clean.chars().count() <= PREVIEW_MAX_CHARS {
        clean
    } else {
        let cut: String = clean.chars().take(PREVIEW_MAX_CHARS).collect();
        format!("{cut}…")
    }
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
        assert!(shown.contains("\"id\": 7") && shown.contains("\"tier\": \"gold\""));
    }
}
