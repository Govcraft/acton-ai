//! The line editor behind the chat prompt.
//!
//! Three things a person expects of an input box are settled here: text
//! pasted with line breaks arrives as one message, a message can have more
//! than one line, and Tab completes a slash command.

use std::path::Path;

use reedline::{
    default_emacs_keybindings, ColumnarMenu, Completer, EditCommand, Emacs, FileBackedHistory,
    KeyCode, KeyModifiers, MenuBuilder, Reedline, ReedlineEvent, ReedlineMenu, Span, Suggestion,
};

use super::slash;

/// Number of lines kept in the persistent reedline history file.
const HISTORY_SIZE: usize = 1000;

/// The name the Tab key and the menu agree on.
const COMPLETION_MENU: &str = "completion_menu";

/// Offers the slash commands that start with what has been typed.
struct SlashCompleter;

impl Completer for SlashCompleter {
    fn complete(&mut self, line: &str, pos: usize) -> Vec<Suggestion> {
        // Only with the cursor at the end: a command is one word, and
        // completing in the middle of one would overwrite what follows.
        if pos != line.len() {
            return Vec::new();
        }
        slash::completions(line)
            .into_iter()
            .map(|(name, what)| Suggestion {
                value: name.to_string(),
                description: Some(what.to_string()),
                span: Span::new(0, pos),
                append_whitespace: false,
                ..Suggestion::default()
            })
            .collect()
    }
}

/// Builds the editor, with the session's history when it has a file.
pub(super) fn build(history_path: Option<&Path>) -> Reedline {
    let mut keys = default_emacs_keybindings();
    // Enter sends, so a new line needs its own key. Alt+Enter is what most
    // terminals can tell apart from Enter; Ctrl+J works in all of them.
    let new_line = || ReedlineEvent::Edit(vec![EditCommand::InsertNewline]);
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

    let editor = Reedline::create()
        // Without this the terminal delivers a paste as typed keys, and
        // every line break in it sends what came before as its own message.
        .use_bracketed_paste(true)
        .with_edit_mode(Box::new(Emacs::new(keys)))
        .with_completer(Box::new(SlashCompleter))
        // A command with one match is filled in at once, with no menu.
        .with_quick_completions(true)
        .with_menu(ReedlineMenu::EngineCompleter(Box::new(
            ColumnarMenu::default().with_name(COMPLETION_MENU),
        )));

    let Some(path) = history_path else {
        return editor;
    };
    match FileBackedHistory::with_file(HISTORY_SIZE, path.to_path_buf()) {
        Ok(history) => editor.with_history(Box::new(history)),
        Err(e) => {
            tracing::warn!(
                path = %path.display(),
                error = %e,
                "failed to open reedline history file — continuing without persistence",
            );
            editor
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn offered(line: &str, pos: usize) -> Vec<String> {
        SlashCompleter
            .complete(line, pos)
            .into_iter()
            .map(|suggestion| suggestion.value)
            .collect()
    }

    #[test]
    fn a_command_prefix_is_replaced_by_the_whole_command() {
        let suggestions = SlashCompleter.complete("/hi", 3);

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
