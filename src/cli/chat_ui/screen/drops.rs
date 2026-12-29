//! Pictures dropped on the window. The terminal pastes their paths, and
//! once those are read as pictures a mention takes their place. Ctrl+Z puts
//! the paths back.

use std::time::{Duration, Instant};

use super::{Effect, Screen};
use crate::input::DroppedPicture;
use crate::mention::{PasteRead, Put, ReadPaste};

/// How long the box says that a picture goes along, and how to have the
/// text back.
const NOTICE: Duration = Duration::from_secs(8);

/// The pastes that may be pictures.
#[derive(Debug, Default)]
pub(super) struct Drops {
    /// Those nobody has read yet: where each stands in the box, and its
    /// text. Some terminals paste each of several files on its own.
    unread: Vec<(usize, String)>,
    /// The mentions that took the place of one, oldest first, each with the
    /// text it was put into and when.
    made: Vec<(Put, String, Instant)>,
}

impl Drops {
    /// When the last mention took the place of a paste.
    pub(super) fn last(&self) -> Option<Instant> {
        self.made.last().map(|(_, _, at)| *at)
    }

    /// The pastes nobody has read yet.
    pub(super) fn unread(&self) -> impl Iterator<Item = DroppedPicture> + '_ {
        let unread = self.unread.iter();
        unread.map(|(at, text)| DroppedPicture::new(Some(*at), text.as_str()))
    }

    /// `paste` stands at `at`, and is being read.
    pub(super) fn wait_for(&mut self, at: usize, paste: &ReadPaste) {
        self.unread.push((at, paste.text.clone()));
    }
}

impl Screen {
    /// Text was pasted into a box that held `before`, and stands at `at`.
    pub(super) fn ask_about_paste(&mut self, before: &str, at: usize) {
        // In a command a path is a path, and an answer is only words.
        let message =
            !is_command(before) && self.asking.is_empty() && !self.settings.holds_the_box();
        if !self.files.is_on() || !message {
            return;
        }
        let pasted = &self.composer.text()[at..self.composer.cursor()];
        if let Some(paste) = ReadPaste::new(pasted) {
            self.drops.wait_for(at, &paste);
            self.effects.push(Effect::ReadPaste(paste));
        }
    }

    /// What a paste stands for.
    pub(crate) fn paste_read(&mut self, read: &PasteRead, now: Instant) {
        let unread = &mut self.drops.unread;
        let Some(asked) = unread.iter().position(|(_, text)| *text == read.text) else {
            return;
        };
        let (at, _) = unread.remove(asked);
        let before = self.composer.text().to_string();
        // Nothing to do for text, or once the box holds something else.
        let Some(put) = read.put(&before, at, self.composer.cursor()) else {
            return;
        };
        for (later, _) in unread.iter_mut().filter(|(later, _)| *later > at) {
            *later = *later - put.range.len() + put.text.len();
        }
        self.composer.put(&put);
        self.drops.made.push((put, before, now));
        self.look_for_files(false);
        let goes = match read.mentions.len() {
            1 => "The picture goes along".to_string(),
            several => format!("The {several} pictures go along"),
        };
        self.notice = Some((
            format!("{goes} · ctrl+z puts back what was pasted"),
            now + NOTICE,
        ));
    }

    /// Once the box is empty there is nothing to put back, and nothing is
    /// said about it any more.
    pub(super) fn forget_drops(&mut self) {
        if !self.composer.is_empty() {
            return;
        }
        let Drops { unread, made } = std::mem::take(&mut self.drops);
        if !(unread.is_empty() && made.is_empty()) {
            self.notice = None;
        }
    }

    /// Puts back the text of the last picture that is still in the box.
    /// Returns whether there was one.
    pub(super) fn undo_drop(&mut self) -> bool {
        while let Some((put, before, _)) = self.drops.made.pop() {
            let undo = put.undo(&before, self.composer.text(), self.composer.cursor());
            if let Some(undo) = undo {
                self.composer.put(&undo);
                self.notice = None;
                return true;
            }
        }
        false
    }
}

/// Whether `text` begins with a command of the chat or of a shell. A path in
/// front, as of a picture dropped before, is neither.
fn is_command(text: &str) -> bool {
    let first = text.split_whitespace().next().unwrap_or_default();
    match text.strip_prefix('/') {
        Some(_) => !first[1..].contains('/'),
        None => text.starts_with(crate::shell::MARK),
    }
}

#[cfg(test)]
mod tests {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

    use super::super::Facts;
    use super::*;

    fn screen() -> Screen {
        let mut screen = Screen::new(80, 24, Facts::default(), Vec::new());
        screen.points_at_files();
        screen
    }

    /// The pastes the screen asked about.
    fn asked(screen: &mut Screen) -> Vec<String> {
        let effects = screen.take_effects().into_iter();
        effects
            .filter_map(|effect| match effect {
                Effect::ReadPaste(paste) => Some(paste.text),
                _ => None,
            })
            .collect()
    }

    fn read(screen: &mut Screen, text: &str, mentions: &[&str]) {
        let read = PasteRead {
            text: text.to_string(),
            mentions: mentions.iter().map(ToString::to_string).collect(),
        };
        screen.paste_read(&read, Instant::now());
    }

    fn write(screen: &mut Screen, text: &str) {
        for letter in text.chars() {
            screen.key(KeyEvent::from(KeyCode::Char(letter)), Instant::now());
        }
    }

    fn undo(screen: &mut Screen) {
        let key = KeyEvent::new(KeyCode::Char('z'), KeyModifiers::CONTROL);
        screen.key(key, Instant::now());
    }

    #[test]
    fn a_dropped_picture_becomes_a_mention_and_ctrl_z_takes_that_back() {
        let mut screen = screen();
        write(&mut screen, "see ");
        screen.pasted("/x/a.png ", Instant::now());
        assert_eq!(asked(&mut screen), ["/x/a.png "]);
        assert_eq!(screen.composer.text(), "see /x/a.png ");
        write(&mut screen, "now");
        read(&mut screen, "/x/a.png ", &["@/x/a.png"]);
        assert_eq!(screen.composer.text(), "see @/x/a.png now");
        let frame = screen.frame(Instant::now());
        let mut rows = frame.rows.iter().map(crate::cli::chat_ui::text::Line::text);
        assert!(rows.any(|row| row.contains("The picture goes along · ctrl+z")));

        write(&mut screen, "!");
        undo(&mut screen);
        write(&mut screen, "?");
        assert_eq!(screen.composer.text(), "see /x/a.png now!?");
        undo(&mut screen);
        assert_eq!(screen.composer.text(), "see /x/a.png now!?");
    }

    #[test]
    fn nothing_is_said_about_a_picture_that_was_sent() {
        let mut screen = screen();
        screen.pasted("/x/a.png", Instant::now());
        read(&mut screen, "/x/a.png", &["@/x/a.png"]);
        assert!(screen.notice.is_some());
        screen.key(KeyEvent::from(KeyCode::Enter), Instant::now());
        assert!(screen.composer.is_empty() && screen.notice.is_none());
        undo(&mut screen);
        assert!(screen.composer.is_empty());
    }

    #[test]
    fn pictures_that_are_pasted_one_by_one_each_find_their_place() {
        let mut screen = screen();
        screen.pasted("/x/a.png ", Instant::now());
        screen.pasted("/x/b c.png ", Instant::now());
        assert_eq!(asked(&mut screen).len(), 2);
        read(&mut screen, "/x/a.png ", &["@/x/a.png"]);
        read(&mut screen, "/x/b c.png ", &["@\"/x/b c.png\""]);
        assert_eq!(screen.composer.text(), "@/x/a.png @\"/x/b c.png\" ");
        undo(&mut screen);
        assert_eq!(screen.composer.text(), "@/x/a.png /x/b c.png ");
        undo(&mut screen);
        assert_eq!(screen.composer.text(), "/x/a.png /x/b c.png ");
    }

    #[test]
    fn text_and_what_was_changed_meanwhile_stay_as_they_are() {
        let mut screen = screen();
        screen.pasted("/etc/hosts", Instant::now());
        read(&mut screen, "/etc/hosts", &[]);
        assert_eq!(screen.composer.text(), "/etc/hosts");
        screen.composer.set("");
        screen.pasted("/x/a.png", Instant::now());
        screen.composer.set("something else");
        read(&mut screen, "/x/a.png", &["@/x/a.png"]);
        assert_eq!(screen.composer.text(), "something else");
        undo(&mut screen);
        assert_eq!(screen.composer.text(), "something else");
    }

    #[test]
    fn a_path_in_a_command_is_a_path() {
        for command in ["!file ", "/case "] {
            let mut screen = screen();
            write(&mut screen, command);
            screen.pasted("/x/a.png", Instant::now());
            assert!(asked(&mut screen).is_empty(), "{command}");
        }
    }
}
