//! The list of the project's files under the box, which an `@` opens.
//!
//! Which files match, which one is chosen and what a pick does to the text
//! is [`Picker`]'s to say. Here are its keys and its rows. While the list is
//! open the arrows, Enter, Tab and Esc belong to it, and every other key
//! goes on writing the message.

use std::time::Instant;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use unicode_width::UnicodeWidthChar;

use super::{Effect, Line, Screen, Tone};
use crate::cli::chat_ui::text::{count, truncate, width};
use crate::mention::{Coverage, FileMatch, FilesFound, Looking, MatchKind, Pick, Picker, Put};
use crate::shell;

/// How many ticks may pass without a word from whoever lists the files before
/// a key that waits for them goes to the message: about two seconds.
const SILENT_TICKS: usize = 20;

/// The most files the list shows.
pub(crate) const FILES_SHOWN: usize = 8;

/// The list, and how much room it has taken.
#[derive(Debug, Default)]
pub(super) struct FileList {
    /// Whether anyone lists the files of this chat.
    on: bool,
    picker: Picker,
    /// The most rows it had since it opened. It keeps them while it is
    /// open, so that the box above it stays where it is as letters narrow
    /// the list down.
    tallest: usize,
    /// The key that picked before the files were here.
    waiting: Option<KeyEvent>,
    /// How many ticks nothing has been heard for since it was pressed.
    silent: usize,
    /// Whether whoever lists the files said last that it still looks.
    looking: bool,
}

impl FileList {
    pub(super) const fn is_on(&self) -> bool {
        self.on
    }

    /// The list's rows, `spare` at most.
    pub(super) fn rows(&self, room: usize, spare: usize) -> Vec<Line> {
        if !self.picker.is_open() || spare == 0 {
            return Vec::new();
        }
        let matches = self.picker.matches();
        let coverage = self.picker.coverage();
        if matches.is_empty() {
            let said = if coverage == Coverage::Walking {
                "  Looking for files"
            } else {
                "  No file matches"
            };
            let mut rows = vec![Line::dim(said)];
            rows.resize(self.tallest.clamp(1, spare), Line::new());
            return rows;
        }

        // The keys have a row of their own when there is room for it.
        let with_keys = spare > 3;
        let most = if with_keys { spare - 1 } else { spare };
        let shown = matches.len().min(most);
        let chosen = self.picker.chosen().unwrap_or_default();
        let first = (chosen + 1).saturating_sub(shown);
        let mut rows: Vec<Line> = matches
            .iter()
            .enumerate()
            .skip(first)
            .take(shown)
            .map(|(at, one)| file_row(one, at == chosen, room))
            .collect();
        if with_keys {
            let chosen_opens = matches[chosen].kind == MatchKind::Folder;
            rows.push(keys_row(chosen_opens, coverage, room));
        }
        let held = self.tallest.min(spare);
        if rows.len() < held {
            rows.resize(held, Line::new());
        }
        rows
    }
}

impl Screen {
    /// From here on an `@` opens a list of files: there is somebody to ask
    /// for them.
    pub(crate) fn points_at_files(&mut self) {
        self.files.on = true;
    }

    /// The files that match what was typed.
    pub(crate) fn files_found(&mut self, found: FilesFound, at: Instant) {
        self.files.silent = 0;
        self.files.looking = found.coverage == Coverage::Walking;
        match self.files.picker.found(self.composer.text(), found) {
            Some(Pick::Put(put)) => self.put_file(&put),
            // The key was the message's after all.
            Some(Pick::Nothing) if self.takes_text() => {
                if let Some(key) = self.files.waiting.take() {
                    self.key(key, at);
                }
            }
            _ => {}
        }
        self.measure_files();
    }

    /// Lets a waiting key go to the message when nobody answers: whoever
    /// lists the files says something at once, even while it still looks.
    pub(super) fn files_tick(&mut self, at: Instant) -> bool {
        if !self.files.picker.waits() || self.files.looking || !self.takes_text() {
            return false;
        }
        self.files.silent += 1;
        if self.files.silent < SILENT_TICKS {
            return false;
        }
        let looking = self.files.picker.close();
        self.tell_files(looking);
        self.measure_files();
        if let Some(key) = self.files.waiting.take() {
            self.key(key, at);
        }
        true
    }

    /// A key while the list is open. Returns whether it was for the list.
    pub(super) fn files_key(&mut self, key: KeyEvent) -> bool {
        // Keys that arrive together are pasted text, which picks nothing.
        if !self.files.picker.is_open() || self.burst {
            return false;
        }
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        let plain = key.modifiers.is_empty();
        let any = !self.files.picker.matches().is_empty();
        match key.code {
            KeyCode::Up if any => self.files.picker.previous(),
            KeyCode::Down if any => self.files.picker.next(),
            KeyCode::Char('p') if control && any => self.files.picker.previous(),
            KeyCode::Char('n') if control && any => self.files.picker.next(),
            KeyCode::Esc => {
                let looking = self.files.picker.close();
                self.tell_files(looking);
            }
            KeyCode::Enter | KeyCode::Tab if plain => {
                match self.files.picker.pick(self.composer.text()) {
                    Pick::Put(put) => self.put_file(&put),
                    Pick::Waits => {
                        self.files.waiting = Some(key);
                        self.files.silent = 0;
                    }
                    // The name is whole, or nothing is called that. The key
                    // is the message's.
                    _ => return false,
                }
            }
            _ => return false,
        }
        true
    }

    fn put_file(&mut self, put: &Put) {
        self.composer.put(put);
        self.look_for_files(true);
    }

    /// Follows what is in the box. `typed` says that the person typed or
    /// deleted something, which is what can open the list.
    pub(super) fn look_for_files(&mut self, typed: bool) {
        if !self.files.on {
            return;
        }
        let text = self.composer.text();
        let cursor = self.composer.cursor();
        let picker = &mut self.files.picker;
        // A command names its files in the shell's way or its own.
        // What follows a skill's name is for the model, like any message.
        let is_command = text.starts_with('/')
            && !(text.contains(char::is_whitespace) && self.skills.started(text).is_some());
        let looking = if is_command || shell::command_in(text).is_some() {
            picker.moved("", 0)
        } else if typed {
            picker.typed(text, cursor)
        } else {
            picker.moved(text, cursor)
        };
        self.tell_files(looking);
        self.measure_files();
    }

    fn tell_files(&mut self, looking: Looking) {
        if looking != Looking::AsBefore {
            self.effects.push(Effect::Files(looking));
        }
    }

    fn measure_files(&mut self) {
        let list = &mut self.files;
        list.tallest = if list.picker.is_open() {
            // The files, and the keys under them.
            list.tallest.max(match list.picker.matches().len() {
                0 => 1,
                files => files + 1,
            })
        } else {
            0
        };
    }
}

/// Whether `key` writes or deletes, and does not bring back or remove a
/// whole text.
pub(super) fn is_typing(key: KeyEvent) -> bool {
    let command = key
        .modifiers
        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT);
    match key.code {
        KeyCode::Char('w' | 'h') => true,
        KeyCode::Char(_) => !command,
        KeyCode::Backspace | KeyCode::Delete => true,
        _ => false,
    }
}

/// The keys of the list, and what is to be known of it.
fn keys_row(chosen_opens: bool, coverage: Coverage, room: usize) -> Line {
    let enter = if chosen_opens { "opens" } else { "picks" };
    let mut said = format!("  ↑↓ choose · enter {enter} · esc closes");
    match coverage {
        Coverage::Walking => said.push_str(" · still looking"),
        Coverage::StoppedAt { entries } => {
            said.push_str(&format!(
                " · only the first {} listed",
                count(entries as u64)
            ));
        }
        _ => {}
    }
    Line::dim(truncate(&said, room))
}

/// One file: its mark when it is chosen, and its path with the letters that
/// matched picked out. A path that is too long loses its beginning, since
/// its name is at the end.
fn file_row(one: &FileMatch, chosen: bool, room: usize) -> Line {
    let mut row = if chosen {
        Line::of(Tone::Accent, "  › ")
    } else {
        Line::plain("    ")
    };
    let most = room.saturating_sub(4).max(2);
    let letters: Vec<char> = one.shown.chars().collect();
    let mut from = 0;
    if width(&one.shown) > most {
        let mut used = 1;
        from = letters.len();
        while from > 0 {
            let cells = letters[from - 1].width().unwrap_or(0);
            if used + cells > most {
                break;
            }
            used += cells;
            from -= 1;
        }
        row.push(Tone::Dim, "…");
    }
    let rest = if chosen { Tone::Strong } else { Tone::Plain };
    // Runs of one tone, so that a row is a few spans and not one a letter.
    let mut run = String::new();
    let mut run_matched = false;
    for (at, letter) in letters.iter().enumerate().skip(from) {
        let matched = u32::try_from(at).is_ok_and(|at| one.letters.binary_search(&at).is_ok());
        if matched != run_matched && !run.is_empty() {
            let tone = if run_matched { Tone::Accent } else { rest };
            row.push(tone, std::mem::take(&mut run));
        }
        run_matched = matched;
        run.push(*letter);
    }
    if !run.is_empty() {
        row.push(if run_matched { Tone::Accent } else { rest }, run);
    }
    row
}

#[cfg(test)]
mod tests {
    use crossterm::event::Event;

    use super::super::{Ended, Facts};
    use super::*;

    fn screen() -> Screen {
        let mut screen = Screen::new(60, 24, Facts::default(), Vec::new());
        screen.points_at_files();
        screen
    }

    fn press(screen: &mut Screen, code: KeyCode) {
        screen.key(KeyEvent::from(code), Instant::now());
    }

    fn write(screen: &mut Screen, text: &str) {
        for letter in text.chars() {
            press(screen, KeyCode::Char(letter));
        }
    }

    fn files(typed: &str, names: &[(&str, &[u32])]) -> FilesFound {
        FilesFound {
            typed: typed.to_string(),
            matches: names
                .iter()
                .map(|(name, letters)| FileMatch {
                    shown: (*name).to_string(),
                    insert: format!("@{name}"),
                    kind: if name.ends_with('/') {
                        MatchKind::Folder
                    } else {
                        MatchKind::File
                    },
                    letters: letters.to_vec(),
                })
                .collect(),
            coverage: Coverage::Whole,
        }
    }

    fn found(screen: &mut Screen, found: FilesFound) {
        screen.files_found(found, Instant::now());
    }

    fn asked(screen: &mut Screen) -> Vec<Looking> {
        let effects = screen.take_effects().into_iter();
        effects
            .filter_map(|effect| match effect {
                Effect::Files(looking) => Some(looking),
                _ => None,
            })
            .collect()
    }

    fn rows(screen: &Screen) -> Vec<String> {
        let frame = screen.frame(Instant::now());
        frame.rows.iter().map(Line::text).collect()
    }

    /// The row of the box's upper rule.
    fn box_at(screen: &Screen) -> usize {
        let rows = rows(screen);
        rows.iter()
            .position(|row| row.starts_with('─'))
            .expect("a box")
    }

    #[test]
    fn a_file_is_found_chosen_and_put_into_the_message() {
        let mut screen = screen();
        write(&mut screen, "read @ma");
        assert_eq!(
            asked(&mut screen),
            [
                Looking::For(String::new()),
                Looking::For("m".into()),
                Looking::For("ma".into())
            ]
        );
        assert!(rows(&screen).contains(&"  Looking for files".to_string()));

        found(
            &mut screen,
            files("ma", &[("src/main.rs", &[4, 5]), ("make.sh", &[0, 1])]),
        );
        let shown = rows(&screen);
        assert!(shown.contains(&"  › src/main.rs".to_string()), "{shown:?}");
        assert!(shown.contains(&"    make.sh".to_string()), "{shown:?}");
        press(&mut screen, KeyCode::Down);
        assert!(rows(&screen).contains(&"  › make.sh".to_string()));
        press(&mut screen, KeyCode::Up);
        press(&mut screen, KeyCode::Enter);

        let effects = screen.take_effects();
        assert_eq!(effects, [Effect::Files(Looking::Over)], "nothing was sent");
        assert!(rows(&screen).contains(&"› read @src/main.rs ".to_string()));
        write(&mut screen, "first");
        press(&mut screen, KeyCode::Enter);
        let sent = Effect::Submit("read @src/main.rs first".to_string());
        assert!(screen.take_effects().contains(&sent));
    }

    #[test]
    fn a_folder_opens_and_the_list_goes_on_inside_it() {
        let mut screen = screen();
        write(&mut screen, "@sr");
        found(&mut screen, files("sr", &[("src/", &[0, 1])]));
        assert!(rows(&screen).iter().any(|row| row.contains("enter opens")));
        screen.take_effects();
        press(&mut screen, KeyCode::Tab);
        assert_eq!(asked(&mut screen), [Looking::For("src/".into())]);
        assert!(rows(&screen).contains(&"› @src/".to_string()));
    }

    #[test]
    fn escape_closes_the_list_and_only_then_stops_the_turn() {
        let now = Instant::now();
        let mut screen = screen();
        write(&mut screen, "go");
        press(&mut screen, KeyCode::Enter);
        screen.turn_began(None, now);
        write(&mut screen, "see @a");
        screen.take_effects();

        press(&mut screen, KeyCode::Esc);
        assert_eq!(screen.take_effects(), [Effect::Files(Looking::Over)]);
        press(&mut screen, KeyCode::Esc);
        assert_eq!(screen.take_effects(), [Effect::Interrupt]);
        screen.turn_over(Ended::Stopped, now);
    }

    #[test]
    fn the_box_stays_where_it_is_while_letters_narrow_the_list_down() {
        let mut screen = screen();
        write(&mut screen, "@m");
        let many = files("m", &[("ma", &[0]), ("mb", &[0]), ("mc", &[0])]);
        found(&mut screen, many);
        let (at, tall) = (box_at(&screen), rows(&screen).len());
        write(&mut screen, "a");
        found(&mut screen, files("ma", &[("ma", &[0, 1])]));
        assert_eq!((box_at(&screen), rows(&screen).len()), (at, tall));
        write(&mut screen, "x");
        found(&mut screen, files("max", &[]));
        assert!(rows(&screen).contains(&"  No file matches".to_string()));
        assert_eq!((box_at(&screen), rows(&screen).len()), (at, tall));

        write(&mut screen, " ");
        assert!(rows(&screen).len() < tall, "the room is given back");
    }

    #[test]
    fn an_earlier_message_a_paste_and_a_command_open_no_list() {
        let mut screen = screen();
        write(&mut screen, "see @a.rs");
        press(&mut screen, KeyCode::Enter);
        assert!(rows(&screen).contains(&"› see @a.rs".to_string()));
        // The name is whole, so the Enter that waited sends the message.
        found(&mut screen, files("a.rs", &[("a.rs", &[0])]));
        let sent = Effect::Submit("see @a.rs".to_string());
        assert!(screen.take_effects().contains(&sent));
        screen.take_effects();
        press(&mut screen, KeyCode::Up);
        assert!(rows(&screen).contains(&"› see @a.rs".to_string()));
        assert_eq!(asked(&mut screen), []);
        press(&mut screen, KeyCode::Down);

        screen.pasted("see @b", Instant::now());
        assert_eq!(asked(&mut screen), []);
        press(&mut screen, KeyCode::Char('c'));
        assert_eq!(asked(&mut screen), [Looking::For("bc".into())]);
        screen.key(
            KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL),
            Instant::now(),
        );
        assert_eq!(asked(&mut screen), [Looking::Over]);

        write(&mut screen, "!cat @c");
        assert_eq!(asked(&mut screen), []);
    }

    #[test]
    fn keys_that_arrive_together_pick_nothing() {
        let mut screen = screen();
        write(&mut screen, "@m");
        found(&mut screen, files("m", &[("main.rs", &[0])]));
        screen.take_effects();
        let now = Instant::now();
        let burst = [KeyCode::Enter, KeyCode::Char('x')]
            .map(|code| (Event::Key(KeyEvent::from(code)), now));
        screen.input(&burst);
        let sent = Effect::Submit("@m".to_string());
        assert!(screen.take_effects().contains(&sent), "as without a list");
    }

    #[test]
    fn a_long_path_keeps_its_end_and_its_marks() {
        let one = &files("rs", &[("a/very/long/way/down/to/main.rs", &[29, 30])]).matches[0];
        let row = file_row(one, false, 16);
        assert_eq!(row.text(), "    …/to/main.rs");
        let last = row.0.last().expect("spans");
        assert_eq!((last.tone, last.text.as_str()), (Tone::Accent, "rs"));
    }

    #[test]
    fn a_small_window_shows_the_chosen_file_and_leaves_the_status_row() {
        let mut screen = screen();
        screen.resized(60, 9);
        write(&mut screen, "@m");
        let names: Vec<String> = (0..8).map(|at| format!("m{at}")).collect();
        let names: Vec<(&str, &[u32])> =
            names.iter().map(|name| (name.as_str(), &[0][..])).collect();
        found(&mut screen, files("m", &names));
        for _ in 0..7 {
            press(&mut screen, KeyCode::Down);
        }
        let shown = rows(&screen);
        assert!(shown.len() < 9, "{shown:?}");
        assert!(shown.contains(&"  › m7".to_string()), "{shown:?}");
        assert!(shown.iter().any(|row| row.starts_with("› @m")), "{shown:?}");
    }
    #[test]
    fn a_key_that_nobody_answers_goes_to_the_message() {
        let mut screen = screen();
        write(&mut screen, "read @ma");
        press(&mut screen, KeyCode::Enter);
        for _ in 1..SILENT_TICKS {
            screen.tick(Instant::now());
        }
        let submitted = |screen: &mut Screen| {
            let effects = screen.take_effects().into_iter();
            effects
                .filter(|effect| matches!(effect, Effect::Submit(text) if text == "read @ma"))
                .count()
        };
        assert_eq!(submitted(&mut screen), 0);

        screen.tick(Instant::now());
        assert_eq!(submitted(&mut screen), 1);

        // A large folder takes its time, and that is an answer.
        write(&mut screen, "read @ma");
        let mut walking = files("ma", &[]);
        walking.coverage = Coverage::Walking;
        found(&mut screen, walking);
        press(&mut screen, KeyCode::Enter);
        for _ in 0..2 * SILENT_TICKS {
            screen.tick(Instant::now());
        }
        assert_eq!(submitted(&mut screen), 0);
    }
}
