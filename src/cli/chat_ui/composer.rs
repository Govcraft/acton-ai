//! The text being written at the prompt, and the keys that edit it.
//!
//! Plain data and plain methods: the screen actor owns one of these and
//! every key is a method call, so editing is tested without a terminal.

use std::path::{Path, PathBuf};

/// How many past messages the up arrow can reach, and the history file keeps.
const HISTORY_SIZE: usize = 1000;

/// The message being written.
#[derive(Debug, Default)]
pub(crate) struct Composer {
    /// The text, which may have line breaks in it.
    text: String,
    /// Where the next character goes: a byte offset on a character boundary.
    cursor: usize,
    /// Messages sent before, oldest first.
    history: Vec<String>,
    /// Which past message is showing, counted back from the newest.
    recalled: Option<usize>,
    /// What was being written when the up arrow was first pressed.
    draft: String,
    /// The last text removed by a kill key, for Ctrl+Y.
    killed: String,
}

impl Composer {
    pub(crate) fn with_history(history: Vec<String>) -> Self {
        Self {
            history,
            ..Self::default()
        }
    }

    pub(crate) fn text(&self) -> &str {
        &self.text
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    /// The lines of the message, the line the cursor is on, and how many
    /// bytes into that line it is.
    pub(crate) fn lines_and_cursor(&self) -> (Vec<&str>, usize, usize) {
        let lines: Vec<&str> = self.text.split('\n').collect();
        let before = &self.text[..self.cursor];
        let row = before.matches('\n').count();
        let line_start = before.rfind('\n').map_or(0, |at| at + 1);
        (lines, row, self.cursor - line_start)
    }

    pub(crate) fn insert(&mut self, c: char) {
        self.text.insert(self.cursor, c);
        self.cursor += c.len_utf8();
        self.recalled = None;
    }

    /// Adds text as typed or pasted. Line endings become plain line breaks,
    /// and nothing a terminal would act on is kept.
    pub(crate) fn insert_str(&mut self, text: &str) {
        let clean: String = text
            .replace("\r\n", "\n")
            .chars()
            .map(|c| if c == '\r' { '\n' } else { c })
            .filter(|c| *c == '\n' || *c == '\t' || !c.is_control())
            .collect();
        self.text.insert_str(self.cursor, &clean);
        self.cursor += clean.len();
        self.recalled = None;
    }

    pub(crate) fn backspace(&mut self) {
        if let Some(previous) = self.previous_boundary() {
            self.text.replace_range(previous..self.cursor, "");
            self.cursor = previous;
        }
    }

    pub(crate) fn delete(&mut self) {
        if let Some(next) = self.next_boundary() {
            self.text.replace_range(self.cursor..next, "");
        }
    }

    pub(crate) fn left(&mut self) {
        if let Some(previous) = self.previous_boundary() {
            self.cursor = previous;
        }
    }

    pub(crate) fn right(&mut self) {
        if let Some(next) = self.next_boundary() {
            self.cursor = next;
        }
    }

    /// To the start of the line the cursor is on.
    pub(crate) fn home(&mut self) {
        self.cursor = self.line_start();
    }

    /// To the end of the line the cursor is on.
    pub(crate) fn end(&mut self) {
        self.cursor = self.line_end();
    }

    pub(crate) fn word_left(&mut self) {
        self.cursor = self.word_start();
    }

    pub(crate) fn word_right(&mut self) {
        let rest = &self.text[self.cursor..];
        let skipped = rest.len() - rest.trim_start().len();
        let word = rest[skipped..]
            .find(char::is_whitespace)
            .unwrap_or(rest.len() - skipped);
        self.cursor += skipped + word;
    }

    /// Removes back to the previous whitespace, so one press takes a whole
    /// path or flag.
    pub(crate) fn kill_word_back(&mut self) {
        let start = self.word_start();
        self.killed = self.text[start..self.cursor].to_string();
        self.text.replace_range(start..self.cursor, "");
        self.cursor = start;
    }

    pub(crate) fn kill_to_line_start(&mut self) {
        let start = self.line_start();
        self.killed = self.text[start..self.cursor].to_string();
        self.text.replace_range(start..self.cursor, "");
        self.cursor = start;
    }

    pub(crate) fn kill_to_line_end(&mut self) {
        let end = self.line_end();
        self.killed = self.text[self.cursor..end].to_string();
        self.text.replace_range(self.cursor..end, "");
    }

    /// Puts back what the last kill key removed.
    pub(crate) fn yank(&mut self) {
        let killed = self.killed.clone();
        self.insert_str(&killed);
    }

    /// Up one line, or to the previous message when already on the first.
    pub(crate) fn up(&mut self) {
        if self.line_start() == 0 {
            self.recall_older();
        } else {
            self.move_vertically(false);
        }
    }

    /// Down one line, or to the next message when already on the last.
    pub(crate) fn down(&mut self) {
        if self.line_end() == self.text.len() {
            self.recall_newer();
        } else {
            self.move_vertically(true);
        }
    }

    /// Replaces the text, as completing a command does.
    pub(crate) fn set(&mut self, text: &str) {
        self.text = text.to_string();
        self.cursor = self.text.len();
        self.recalled = None;
    }

    /// Empties the box, keeping what was in it within reach of the up arrow.
    pub(crate) fn clear(&mut self) {
        let text = std::mem::take(&mut self.text);
        self.cursor = 0;
        self.recalled = None;
        self.remember(&text);
    }

    /// Takes the message to send. Empty when there is nothing but
    /// whitespace, and then the box is left as it was.
    pub(crate) fn take(&mut self) -> Option<String> {
        if self.text.trim().is_empty() {
            return None;
        }
        let text = std::mem::take(&mut self.text);
        self.cursor = 0;
        self.recalled = None;
        self.remember(&text);
        Some(text)
    }

    /// Whether a backslash sits right before the cursor at the end of the
    /// text: the way to ask for a new line on a terminal that sends nothing
    /// different for Alt+Enter.
    pub(crate) fn ends_with_continuation(&self) -> bool {
        self.cursor == self.text.len() && self.text.ends_with('\\')
    }

    fn remember(&mut self, text: &str) {
        let text = text.trim();
        if text.is_empty() || self.history.last().is_some_and(|last| last == text) {
            return;
        }
        self.history.push(text.to_string());
        if self.history.len() > HISTORY_SIZE {
            let extra = self.history.len() - HISTORY_SIZE;
            self.history.drain(..extra);
        }
    }

    fn recall_older(&mut self) {
        let next = match self.recalled {
            None => 0,
            Some(back) => back + 1,
        };
        if next >= self.history.len() {
            return;
        }
        if self.recalled.is_none() {
            self.draft = std::mem::take(&mut self.text);
        }
        self.recalled = Some(next);
        self.text = self.history[self.history.len() - 1 - next].clone();
        self.cursor = self.text.len();
    }

    fn recall_newer(&mut self) {
        match self.recalled {
            None => {}
            Some(0) => {
                self.recalled = None;
                self.text = std::mem::take(&mut self.draft);
                self.cursor = self.text.len();
            }
            Some(back) => {
                self.recalled = Some(back - 1);
                self.text = self.history[self.history.len() - back].clone();
                self.cursor = self.text.len();
            }
        }
    }

    fn move_vertically(&mut self, down: bool) {
        let column = self.text[self.line_start()..self.cursor].chars().count();
        let target_start = if down {
            self.line_end() + 1
        } else {
            self.text[..self.line_start() - 1]
                .rfind('\n')
                .map_or(0, |at| at + 1)
        };
        let target = self.text[target_start..]
            .split('\n')
            .next()
            .unwrap_or_default();
        let offset: usize = target.chars().take(column).map(char::len_utf8).sum();
        self.cursor = target_start + offset;
    }

    fn line_start(&self) -> usize {
        self.text[..self.cursor].rfind('\n').map_or(0, |at| at + 1)
    }

    fn line_end(&self) -> usize {
        self.text[self.cursor..]
            .find('\n')
            .map_or(self.text.len(), |at| self.cursor + at)
    }

    fn word_start(&self) -> usize {
        let before = self.text[..self.cursor].trim_end();
        before.rfind(char::is_whitespace).map_or(0, |at| {
            at + before[at..].chars().next().map_or(1, char::len_utf8)
        })
    }

    fn previous_boundary(&self) -> Option<usize> {
        self.text[..self.cursor]
            .char_indices()
            .next_back()
            .map(|(at, _)| at)
    }

    fn next_boundary(&self) -> Option<usize> {
        self.text[self.cursor..]
            .chars()
            .next()
            .map(|c| self.cursor + c.len_utf8())
    }
}

/// Reads the messages a session's history file holds, oldest first.
///
/// The file is the one the line editor has always written: one message per
/// line, with a line break inside a message written as `<\n>`. A file that
/// cannot be read is no history, not an error.
pub(crate) fn load_history(path: &Path) -> Vec<String> {
    let Ok(contents) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut history: Vec<String> = contents
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| line.replace("<\\n>", "\n"))
        .collect();
    if history.len() > HISTORY_SIZE {
        let extra = history.len() - HISTORY_SIZE;
        history.drain(..extra);
    }
    history
}

/// Adds one message to a session's history file.
pub(crate) fn append_history(path: &PathBuf, message: &str) -> std::io::Result<()> {
    use std::io::Write as _;

    // What the person typed, so the owner's alone.
    let _ = crate::owner_only::keep(path);
    let mut file = crate::owner_only::options()
        .create(true)
        .append(true)
        .open(path)?;
    writeln!(file, "{}", message.trim().replace('\n', "<\\n>"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn typed(text: &str) -> Composer {
        let mut composer = Composer::default();
        composer.insert_str(text);
        composer
    }

    #[test]
    fn typing_puts_characters_at_the_cursor() {
        let mut composer = typed("helo");
        composer.left();
        composer.insert('l');
        assert_eq!(composer.text(), "hello");
    }

    #[test]
    fn a_paste_with_line_breaks_stays_one_message() {
        let mut composer = typed("see:\r\nline one\rline two\n");
        assert_eq!(composer.text(), "see:\nline one\nline two\n");
        assert_eq!(
            composer.take().as_deref(),
            Some("see:\nline one\nline two\n")
        );
    }

    #[test]
    fn a_paste_cannot_carry_escape_sequences_into_the_box() {
        let composer = typed("ok\u{1b}[2Jgone");
        assert_eq!(composer.text(), "ok[2Jgone");
    }

    #[test]
    fn backspace_and_delete_remove_whole_characters() {
        let mut composer = typed("a東b");
        composer.left();
        composer.backspace();
        assert_eq!(composer.text(), "ab");
        composer.left();
        composer.delete();
        assert_eq!(composer.text(), "b");
        composer.left();
        composer.backspace();
        assert_eq!(composer.text(), "b", "nothing before the start");
    }

    #[test]
    fn the_cursor_is_reported_by_line_and_offset() {
        let mut composer = typed("ab\n東京x");
        composer.left();
        let (lines, row, offset) = composer.lines_and_cursor();
        assert_eq!(lines, ["ab", "東京x"]);
        assert_eq!((row, offset), (1, "東京".len()));
    }

    #[test]
    fn home_and_end_stay_on_the_cursor_line() {
        let mut composer = typed("first\nsecond");
        composer.home();
        composer.insert('>');
        assert_eq!(composer.text(), "first\n>second");
        composer.up();
        composer.end();
        composer.insert('!');
        assert_eq!(composer.text(), "first!\n>second");
    }

    #[test]
    fn up_and_down_move_between_lines_keeping_the_column() {
        let mut composer = typed("abcdef\nxy\nlonger line");
        composer.home();
        composer.right();
        composer.right();
        composer.right();
        composer.right();
        composer.up();
        composer.insert('|');
        assert_eq!(composer.text(), "abcdef\nxy|\nlonger line");
        composer.up();
        composer.insert('|');
        assert_eq!(composer.text(), "abc|def\nxy|\nlonger line");
    }

    #[test]
    fn one_key_removes_a_whole_path() {
        let mut composer = typed("open src/cli/chat_ui/mod.rs");
        composer.kill_word_back();
        assert_eq!(composer.text(), "open ");
        composer.yank();
        assert_eq!(composer.text(), "open src/cli/chat_ui/mod.rs");
    }

    #[test]
    fn killing_to_either_end_stops_at_the_line() {
        let mut composer = typed("one\ntwo three");
        composer.word_left();
        composer.kill_to_line_start();
        assert_eq!(composer.text(), "one\nthree");
        composer.kill_to_line_end();
        assert_eq!(composer.text(), "one\n");
    }

    #[test]
    fn words_are_stepped_over_in_both_directions() {
        let mut composer = typed("alpha beta  gamma");
        composer.word_left();
        composer.word_left();
        composer.insert('|');
        assert_eq!(composer.text(), "alpha |beta  gamma");
        composer.word_right();
        composer.word_right();
        composer.insert('|');
        assert_eq!(composer.text(), "alpha |beta  gamma|");
    }

    #[test]
    fn taking_the_message_empties_the_box_and_remembers_it() {
        let mut composer = typed("fix the median");
        assert_eq!(composer.take().as_deref(), Some("fix the median"));
        assert!(composer.is_empty());
        composer.up();
        assert_eq!(composer.text(), "fix the median");
    }

    #[test]
    fn nothing_but_whitespace_is_not_a_message() {
        let mut composer = typed("  \n ");
        assert_eq!(composer.take(), None);
        assert_eq!(composer.text(), "  \n ", "the box is left alone");
    }

    #[test]
    fn the_up_arrow_walks_back_and_down_returns_to_the_draft() {
        let mut composer = Composer::with_history(vec!["oldest".to_string(), "newest".to_string()]);
        composer.insert_str("half written");
        composer.up();
        assert_eq!(composer.text(), "newest");
        composer.up();
        assert_eq!(composer.text(), "oldest");
        composer.up();
        assert_eq!(composer.text(), "oldest", "nothing older");
        composer.down();
        composer.down();
        assert_eq!(composer.text(), "half written");
    }

    #[test]
    fn a_cleared_draft_can_be_brought_back() {
        let mut composer = typed("almost sent");
        composer.clear();
        assert!(composer.is_empty());
        composer.up();
        assert_eq!(composer.text(), "almost sent");
    }

    #[test]
    fn the_same_message_twice_in_a_row_is_remembered_once() {
        let mut composer = Composer::default();
        for _ in 0..2 {
            composer.insert_str("again");
            composer.take();
        }
        composer.up();
        composer.up();
        assert_eq!(composer.text(), "again");
        assert_eq!(composer.history.len(), 1);
    }

    #[test]
    fn a_trailing_backslash_asks_for_a_new_line() {
        assert!(typed("first line\\").ends_with_continuation());
        assert!(!typed("no").ends_with_continuation());
        let mut middle = typed("a\\b");
        middle.left();
        assert!(!middle.ends_with_continuation());
    }

    #[test]
    fn history_written_by_the_line_editor_is_read_back() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let path = dir.path().join("main.txt");
        std::fs::write(&path, "one\ntwo<\\n>lines\n").expect("the file is written");

        append_history(&path, "three\nlines\nnow").expect("the message is added");

        assert_eq!(
            load_history(&path),
            ["one", "two\nlines", "three\nlines\nnow"]
        );
    }

    #[test]
    fn a_missing_history_file_is_no_history() {
        assert!(load_history(Path::new("/nonexistent/acton/history.txt")).is_empty());
    }
}
