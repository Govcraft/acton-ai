//! The line editor behind the chat prompt.
//!
//! Three things a person expects of an input box are settled here: text
//! pasted with line breaks arrives as one message, a message can have more
//! than one line, and Tab completes a slash command.

use std::sync::mpsc::{channel, Sender};
use std::time::{Duration, Instant};

use crossterm::event::{DisableBracketedPaste, EnableBracketedPaste};
use reedline::{
    default_emacs_keybindings, ColumnarMenu, Completer, EditCommand, EditMode, Emacs,
    FileBackedHistory, History, HistoryItem, KeyCode, KeyModifiers, Keybindings, MenuBuilder,
    Prompt, PromptEditMode, Reedline, ReedlineEvent, ReedlineMenu, ReedlineRawEvent, Signal, Span,
    Suggestion,
};

use super::skills::Skills;
use super::slash;
use crate::input::TYPED_BROUGHT_BACK;

/// The name the Tab key and the menu agree on.
const COMPLETION_MENU: &str = "completion_menu";

/// Offers the slash commands and the skills that start with what has been
/// typed.
struct SlashCompleter {
    skills: Skills,
    /// The task whose chat it is, if it is one.
    task: Option<u32>,
}

impl Completer for SlashCompleter {
    fn complete(&mut self, line: &str, pos: usize) -> Vec<Suggestion> {
        // Only with the cursor at the end: a command is one word, and
        // completing in the middle of one would overwrite what follows.
        if pos != line.len() {
            return Vec::new();
        }
        let own = slash::completions(line, self.task).into_iter();
        let own = own.map(|(name, what)| (name.to_string(), what.to_string()));
        let skills = self.skills.offered(line).into_iter();
        own.chain(skills.map(|skill| (skill.name, skill.what)))
            .map(|(name, what)| Suggestion {
                value: name,
                description: Some(what),
                span: Span::new(0, pos),
                append_whitespace: false,
                ..Suggestion::default()
            })
            .collect()
    }
}

/// How long after the prompt is back a line break counts as typed before.
///
/// What was typed ahead is there at once. Nobody sees the prompt and presses
/// Ctrl+J in so short a time.
const TYPED_AHEAD: Duration = Duration::from_millis(250);

/// The keys of the prompt, for one message.
///
/// While the prompt is not up, the terminal hands on Enter as a line break,
/// which is what Ctrl+J is once it is up. A line break that waits for the
/// prompt is therefore the Enter it was typed as.
struct Keys {
    keys: Emacs,
    /// When the prompt came back. `None` when nothing typed before counts.
    since: Option<Instant>,
    entered: bool,
    /// Where the edits go that were typed behind the Enter. The editor stops
    /// at the first one and would drop them.
    behind: Sender<EditCommand>,
}

impl EditMode for Keys {
    fn parse_event(&mut self, event: ReedlineRawEvent) -> ReedlineEvent {
        let event = self.keys.parse_event(event);
        if self.entered {
            if let ReedlineEvent::Edit(edits) = event {
                for edit in edits {
                    let _ = self.behind.send(edit);
                }
            }
            return ReedlineEvent::None;
        }
        let is_early = self
            .since
            .is_some_and(|since| since.elapsed() < TYPED_AHEAD);
        self.entered = is_early && event == new_line();
        if self.entered {
            ReedlineEvent::Enter
        } else {
            event
        }
    }

    fn edit_mode(&self) -> PromptEditMode {
        self.keys.edit_mode()
    }
}

/// Has the terminal hand on what is pasted as one piece while the prompt is
/// not up. The editor sees to that only while it reads, and otherwise the
/// first line of a paste would be sent as a message.
///
/// The terminal is put back when this is dropped.
pub(super) struct WholePastes;

impl WholePastes {
    pub(super) fn ask_for() -> Self {
        Self::want();
        Self
    }

    fn want() {
        let _ = crossterm::execute!(std::io::stdout(), EnableBracketedPaste);
    }
}

impl Drop for WholePastes {
    fn drop(&mut self) {
        let _ = crossterm::execute!(std::io::stdout(), DisableBracketedPaste);
    }
}

/// Reads the next message, and gives the editor back with it.
///
/// Of several messages typed ahead the first is read. The others stand at
/// the next prompt, for the person to send. So does the first one when it
/// would answer a question that `is_asked`: they typed it before they could
/// read what it says yes to.
pub(super) fn read(
    editor: Reedline,
    prompt: &dyn Prompt,
    is_asked: bool,
) -> (Reedline, std::io::Result<Signal>) {
    let (behind, typed) = channel();
    let mut editor = editor.with_edit_mode(Box::new(Keys {
        keys: Emacs::new(bindings()),
        since: (!is_asked).then(Instant::now),
        entered: false,
        behind,
    }));
    let read = editor.read_line(prompt);
    WholePastes::want();
    let mut typed: Vec<_> = typed.try_iter().collect();
    if typed.last() == Some(&EditCommand::InsertNewline) {
        typed.pop();
    }
    editor.run_edit_commands(&typed);
    (editor, read)
}

/// Writes `text` into the editor, for the person to go on with.
pub(super) fn write(editor: &mut Reedline, text: &str) {
    editor.run_edit_commands(&[EditCommand::InsertString(text.to_string())]);
}

fn new_line() -> ReedlineEvent {
    ReedlineEvent::Edit(vec![EditCommand::InsertNewline])
}

/// What each key does.
fn bindings() -> Keybindings {
    let mut keys = default_emacs_keybindings();
    // Enter sends, so a new line needs its own key. Alt+Enter is what most
    // terminals can tell apart from Enter; Ctrl+J works in all of them.
    keys.add_binding(KeyModifiers::ALT, KeyCode::Enter, new_line());
    keys.add_binding(KeyModifiers::CONTROL, KeyCode::Char('j'), new_line());
    keys.add_binding(
        KeyModifiers::NONE,
        KeyCode::Tab,
        ReedlineEvent::UntilFound(vec![
            ReedlineEvent::Menu(COMPLETION_MENU.to_string()),
            ReedlineEvent::MenuNext,
        ]),
    );
    keys
}

/// Builds the editor, with what was typed in the session before, oldest
/// first. The editor writes none of it down: what is typed can hold a key,
/// so the chat's own writer does.
pub(super) fn build(earlier: Vec<String>, skills: Skills, task: Option<u32>) -> Reedline {
    let editor = Reedline::create()
        // Without this the terminal delivers a paste as typed keys, and
        // every line break in it sends what came before as its own message.
        .use_bracketed_paste(true)
        .with_completer(Box::new(SlashCompleter { skills, task }))
        // A command with one match is filled in at once, with no menu.
        .with_quick_completions(true)
        .with_menu(ReedlineMenu::EngineCompleter(Box::new(
            ColumnarMenu::default().with_name(COMPLETION_MENU),
        )));

    let history = FileBackedHistory::new(TYPED_BROUGHT_BACK).and_then(|mut history| {
        for text in earlier {
            history.save(HistoryItem::from_command_line(text))?;
        }
        Ok(history)
    });
    match history {
        Ok(history) => editor.with_history(Box::new(history)),
        Err(error) => {
            tracing::warn!(%error, "the messages typed before are not brought back");
            editor
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn completer() -> SlashCompleter {
        SlashCompleter {
            skills: Skills::default(),
            task: None,
        }
    }

    fn offered(line: &str, pos: usize) -> Vec<String> {
        completer()
            .complete(line, pos)
            .into_iter()
            .map(|suggestion| suggestion.value)
            .collect()
    }

    #[test]
    fn a_command_prefix_is_replaced_by_the_whole_command() {
        let suggestions = completer().complete("/hi", 3);

        assert_eq!(suggestions.len(), 1);
        assert_eq!(suggestions[0].value, "/history");
        assert_eq!(suggestions[0].span, Span::new(0, 3));
        assert!(suggestions[0].description.is_some());
    }

    #[test]
    fn nothing_is_offered_inside_a_message() {
        assert!(offered("see /tmp/he", 11).is_empty());
        assert!(offered("hello", 5).is_empty());
    }

    #[test]
    fn nothing_is_offered_with_the_cursor_before_the_end() {
        assert_eq!(offered("/he", 3), ["/help"]);
        assert!(offered("/he", 1).is_empty());
    }
}
