//! Ctrl+R: finding a message sent earlier, in this chat and the project's
//! others.
//!
//! Which message is shown is [`Search`]'s to say. Here are its keys and its
//! rows. While a search goes on every key is for it, and what was being
//! written stays as it is behind it. A message that was found goes into the
//! box and is not sent.

use std::ops::Range;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use unicode_width::UnicodeWidthChar;

use super::{Effect, Line, Screen, Tone, INPUT_ROWS_MAX};
use crate::approval::make_safe;
use crate::cli::chat_ui::chats::OthersTyped;
use crate::cli::chat_ui::text::{truncate, width};
use crate::input::{Found, Search};

/// What stands before what is searched for.
const SEARCHES: &str = "  search: ";

/// The search that goes on, if one does.
#[derive(Debug, Default)]
pub(super) struct Searching {
    search: Option<Search>,
    /// Names the request for the messages of the other chats.
    asked: u64,
}

impl Searching {
    pub(super) const fn is_on(&self) -> bool {
        self.search.is_some()
    }

    /// Text that was pasted. A message is found by its letters, and a line
    /// break is none of them.
    pub(super) fn pasted(&mut self, text: &str) {
        if let Some(search) = &mut self.search {
            let line = text.lines().next().unwrap_or_default();
            search.type_text(&make_safe(line));
        }
    }

    /// The message that was found, as the input box shows it.
    pub(super) fn box_rows(&self, inner: usize, height: usize) -> Option<Vec<Line>> {
        let search = self.search.as_ref()?;
        let most = INPUT_ROWS_MAX.min((height / 3).max(1));
        Some(match search.found() {
            Some(found) => found_rows(&found, inner, most),
            None => {
                let said = if search.words().is_empty() {
                    "Type some letters of an earlier message"
                } else {
                    "No earlier message has this"
                };
                let row = Line::of(Tone::Brand, "› ").with(Tone::Dim, truncate(said, inner));
                vec![row]
            }
        })
    }

    /// What is searched for, in which chat the message is and the keys, for
    /// the row under the box. And where in it the next letter goes.
    pub(super) fn words_row(&self, room: usize) -> Option<(Line, usize)> {
        let search = self.search.as_ref()?;
        // The end of it is where the person writes.
        let most = (room / 2).max(8);
        let mut words = search.words();
        while width(words) > most {
            let mut letters = words.chars();
            letters.next();
            words = letters.as_str();
        }
        let caret = SEARCHES.len() + width(words);
        let found = search.found();
        let chat = found.as_ref().and_then(|found| found.chat.as_deref());
        let from = chat.map(|chat| format!("from {} · ", make_safe(chat)));
        let keys = if found.is_some() {
            "ctrl+r older · enter takes it · esc back"
        } else {
            "esc back"
        };
        let rest = format!("   {}{keys}", from.unwrap_or_default());
        let row = Line::dim(SEARCHES)
            .with(Tone::Accent, words.to_string())
            .with(Tone::Dim, truncate(&rest, room.saturating_sub(caret)));
        Some((row, caret))
    }
}

/// The rows of a message around the letters that were found, `most` of them.
fn found_rows(found: &Found, inner: usize, most: usize) -> Vec<Line> {
    // Each row as its runs: whether they are the letters, and the text.
    let mut rows: Vec<Vec<(bool, String)>> = vec![Vec::new()];
    let mut used = 0;
    let mut first_found = None;
    for (at, c) in found.text.char_indices() {
        if c == '\n' {
            rows.push(Vec::new());
            used = 0;
            continue;
        }
        let shown = if c == '\t' { ' ' } else { c };
        let cells = shown.width().unwrap_or(0);
        if used + cells > inner && used > 0 {
            rows.push(Vec::new());
            used = 0;
        }
        used += cells;
        let is_found = is_in(&found.letters, at);
        if is_found && first_found.is_none() {
            first_found = Some(rows.len() - 1);
        }
        let row = rows.last_mut().expect("there is one from the start");
        match row.last_mut().filter(|(same, _)| *same == is_found) {
            Some((_, run)) => run.push(shown),
            None => row.push((is_found, shown.to_string())),
        }
    }
    let first = first_found.unwrap_or_default();
    // The start of the message, unless what was found would be below.
    let from = (first + 1).saturating_sub(most);
    let rows = rows.into_iter().enumerate().skip(from).take(most);
    rows.map(|(at, runs)| {
        let mut line = match at {
            0 => Line::of(Tone::Brand, "› "),
            _ => Line::plain("  "),
        };
        for (is_found, run) in runs {
            let tone = if is_found { Tone::Accent } else { Tone::Plain };
            line.push(tone, make_safe(&run));
        }
        line
    })
    .collect()
}

fn is_in(letters: &Range<usize>, at: usize) -> bool {
    letters.contains(&at)
}

impl Screen {
    /// The messages of the project's other chats are there.
    pub(crate) fn others_typed(&mut self, theirs: &OthersTyped) {
        if theirs.asked != self.searching.asked {
            return;
        }
        if let Some(search) = &mut self.searching.search {
            for (chat, typed) in &theirs.chats {
                search.add_from(chat, typed);
            }
        }
    }

    fn begin_to_search(&mut self) {
        self.searching.search = Some(Search::new(self.composer.sent()));
        self.searching.asked += 1;
        self.effects.push(Effect::Search(self.searching.asked));
    }

    /// A key, when a search goes on or this one begins it. Returns whether
    /// it was for the search.
    pub(super) fn search_key(&mut self, key: KeyEvent) -> bool {
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let Some(search) = &mut self.searching.search else {
            let begins = control && key.code == KeyCode::Char('r');
            if begins {
                self.begin_to_search();
            }
            return begins;
        };
        match key.code {
            KeyCode::Esc => self.searching.search = None,
            KeyCode::Char('c' | 'g') if control => self.searching.search = None,
            KeyCode::Up => {
                search.older();
            }
            KeyCode::Char('r' | 'p') if control => {
                search.older();
            }
            KeyCode::Down => {
                search.newer();
            }
            KeyCode::Char('s' | 'n') if control => {
                search.newer();
            }
            KeyCode::Backspace => search.take_back(),
            KeyCode::Char('h') if control => search.take_back(),
            KeyCode::Char('u') if control => search.clear(),
            // One that came with other keys is the end of a paste.
            KeyCode::Enter | KeyCode::Tab if !self.burst => {
                if let Some(found) = search.found() {
                    self.searching.search = None;
                    // What was being written is one Up away.
                    self.composer.clear();
                    self.composer.set(&found.text);
                }
            }
            KeyCode::Char(c) if !control && !alt => {
                search.type_text(c.encode_utf8(&mut [0; 4]));
            }
            _ => {}
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::super::tests::{asked_call, press, shown, type_text};
    use super::super::Facts;
    use super::*;
    use crate::types::TurnId;

    fn control(c: char) -> KeyEvent {
        KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL)
    }

    fn screen(sent: &[&str]) -> Screen {
        let sent = sent.iter().map(ToString::to_string).collect();
        Screen::new(60, 24, Facts::default(), sent)
    }

    fn key(screen: &mut Screen, key: KeyEvent) {
        screen.key(key, Instant::now());
    }

    fn text(screen: &Screen) -> String {
        shown(screen, Instant::now()).join("\n")
    }

    fn sends(screen: &mut Screen) -> Vec<String> {
        let effects = screen.take_effects().into_iter();
        let sends = effects.filter_map(|effect| match effect {
            Effect::Submit(text) => Some(text),
            _ => None,
        });
        sends.collect()
    }

    #[test]
    fn a_message_that_was_found_goes_into_the_box_and_is_sent_by_a_second_enter() {
        let mut screen = screen(&["run the tests", "why do tests fail", "thanks"]);
        type_text(&mut screen, "a draft", Instant::now());
        key(&mut screen, control('r'));
        assert!(text(&screen).contains("Type some letters"));
        type_text(&mut screen, "TESTS", Instant::now());
        assert!(
            text(&screen).contains("› why do tests fail"),
            "{}",
            text(&screen)
        );
        key(&mut screen, control('r'));
        assert!(text(&screen).contains("› run the tests"));
        key(&mut screen, press(KeyCode::Enter));
        assert_eq!(screen.composer.text(), "run the tests");
        assert!(sends(&mut screen).is_empty());
        key(&mut screen, press(KeyCode::Up));
        assert_eq!(screen.composer.text(), "a draft");
        key(&mut screen, press(KeyCode::Down));
        key(&mut screen, press(KeyCode::Up));
        key(&mut screen, press(KeyCode::Enter));
        assert_eq!(sends(&mut screen), ["a draft"]);
    }

    #[test]
    fn esc_brings_back_what_was_being_written() {
        let mut screen = screen(&["run the tests"]);
        type_text(&mut screen, "a draft", Instant::now());
        for leaves in [press(KeyCode::Esc), control('c'), control('g')] {
            key(&mut screen, control('r'));
            type_text(&mut screen, "nothing has this", Instant::now());
            assert!(text(&screen).contains("No earlier message has this"));
            // There is nothing to take.
            key(&mut screen, press(KeyCode::Enter));
            assert!(screen.searching.is_on());
            key(&mut screen, leaves);
            assert_eq!(screen.composer.text(), "a draft");
            assert!(text(&screen).contains("› a draft"));
        }
    }

    #[test]
    fn a_message_of_another_chat_says_which() {
        let mut screen = screen(&["run the tests"]);
        key(&mut screen, control('r'));
        type_text(&mut screen, "deploy", Instant::now());
        let theirs = |asked| OthersTyped {
            asked,
            chats: vec![("release".to_string(), vec!["deploy it".to_string()])],
        };
        screen.others_typed(&theirs(7));
        assert!(text(&screen).contains("No earlier message"));
        screen.others_typed(&theirs(1));
        let text = text(&screen);
        assert!(
            text.contains("› deploy it") && text.contains("from release"),
            "{text}"
        );
    }

    #[test]
    fn a_question_has_the_keys_before_a_search() {
        let question = asked_call(7, "bash", TurnId::new());
        let mut screen = screen(&["run the tests"]);
        key(&mut screen, control('r'));
        type_text(&mut screen, "run", Instant::now());
        screen.asked(&question, Instant::now());
        assert!(text(&screen).contains("Allow bash?"), "{}", text(&screen));
        type_text(&mut screen, "x", Instant::now());
        let words = screen.searching.search.as_ref().map(Search::words);
        assert_eq!(words, Some("run"));

        let mut screen = super::super::tests::screen();
        screen.asked(&question, Instant::now());
        key(&mut screen, control('r'));
        assert!(!screen.searching.is_on());
    }

    #[test]
    fn a_long_message_is_shown_where_the_letters_are() {
        let lines: Vec<String> = (0..40).map(|n| format!("line {n}")).collect();
        let mut screen = screen(&[&lines.join("\n")]);
        key(&mut screen, control('r'));
        type_text(&mut screen, "line 33", Instant::now());
        let shown = text(&screen);
        assert!(
            shown.contains("line 33") && !shown.contains("line 34"),
            "{shown}"
        );
        assert!(shown.contains("search: line 33"), "{shown}");
        screen.pasted("\u{1b}[2J", Instant::now());
        assert!(!text(&screen).contains('\u{1b}'));
    }

    #[test]
    fn ctrl_u_takes_back_all_that_was_typed_and_the_search_goes_on() {
        let mut screen = screen(&["add a flag"]);
        key(&mut screen, control('r'));
        type_text(&mut screen, "nothing", Instant::now());
        key(&mut screen, control('u'));
        type_text(&mut screen, "flag", Instant::now());
        let text = shown(&screen, Instant::now()).join("\n");
        assert!(text.contains("› add a flag"), "{text}");
        assert!(text.contains("search: flag"), "{text}");
    }
}
