//! The pictures beside the input box: copied ones, which go with the next
//! message, and those that came back with a message to change.

use std::time::Instant;

use super::{slash, Block, Effect, Line, Screen, Tone, NOTICE, ON_ITS_WAY};
use crate::cli::chat_ui::clipboard::{name_of, size_of, Copied, NoPicture};
use crate::cli::chat_ui::slash::SlashAction;
use crate::cli::chat_ui::text::width;
use crate::cli::chat_ui::tool_view;
use crate::input::PlanWords;
use crate::messages::Image;
use crate::session::row::Question;
use crate::shell;

/// How many have a row each. More are counted in one.
const ROWS: usize = 3;

#[derive(Debug, Default)]
pub(super) struct Beside {
    /// Each with when it came, for Ctrl+Z.
    pictures: Vec<(Copied, Instant)>,
    /// Since when the clipboard is being read.
    reading: Option<Instant>,
    /// Whether it is the terminal that was asked.
    asks_terminal: bool,
    /// Whether the terminal can be asked at all.
    terminal_can: bool,
}

impl Beside {
    pub(super) fn is_empty(&self) -> bool {
        self.pictures.is_empty()
    }

    pub(super) fn images(&self) -> impl Iterator<Item = &Image> {
        self.pictures.iter().map(|(one, _)| &one.image)
    }

    pub(super) const fn is_reading(&self) -> bool {
        self.reading.is_some()
    }

    /// When the last one came.
    fn last(&self) -> Option<Instant> {
        self.pictures.last().map(|(_, at)| *at)
    }

    pub(super) fn clear(&mut self) {
        self.pictures.clear();
    }

    /// Puts these back beside the box, with a message that came back.
    pub(super) fn put_back(&mut self, images: impl IntoIterator<Item = Image>, now: Instant) {
        let back = images.into_iter().map(|image| {
            let measures = None;
            (Copied { image, measures }, now)
        });
        self.pictures.extend(back);
    }

    /// Takes these away again: they went after all.
    pub(super) fn take_out(&mut self, images: &[Image]) {
        for image in images {
            let at = self
                .pictures
                .iter()
                .position(|(one, _)| one.image == *image);
            at.map(|at| self.pictures.remove(at));
        }
    }

    pub(super) fn rows(&self, spin: &str, now: Instant) -> Vec<Line> {
        let mut rows: Vec<Line> = if self.pictures.len() > ROWS {
            let images = self.pictures.iter().map(|(one, _)| &one.image);
            let bytes = images.filter_map(size_of).sum();
            let many = format!("{} pictures", self.pictures.len());
            let size = format!(" · {}", tool_view::size(bytes));
            vec![Line::dim("  + ")
                .with(Tone::Plain, many)
                .with(Tone::Dim, size)]
        } else {
            self.pictures.iter().map(|(one, _)| one.line()).collect()
        };
        if let Some(last) = rows.last_mut() {
            let out = if self.pictures.len() > 1 {
                "   ctrl+z takes the last one out"
            } else {
                "   ctrl+z takes it out"
            };
            last.push(Tone::Dim, out);
        }
        // One that takes its time is shown after a moment.
        let slow = |since: &Instant| now.saturating_duration_since(*since) >= ON_ITS_WAY;
        if self.reading.as_ref().is_some_and(slow) {
            let what = if self.asks_terminal {
                "asking your terminal for the picture · it may ask you first · esc stops waiting"
            } else {
                "reading the clipboard"
            };
            rows.push(Line::dim(format!("  {spin} {what}")));
        }
        rows
    }
}

/// How a message is called in one row: by its first line, or as pictures.
pub(super) fn first_row(text: &str, pictures: usize) -> String {
    match (text.trim().lines().next(), pictures) {
        (Some(first), 0) => first.to_string(),
        (Some(first), 1) => format!("{first} + a picture"),
        (Some(first), many) => format!("{first} + {many} pictures"),
        (None, 0 | 1) => "a picture".to_string(),
        (None, many) => format!("{many} pictures"),
    }
}

impl Screen {
    /// Ctrl+V: the picture on the clipboard is to go with the next message.
    pub(super) fn paste_picture(&mut self, at: Instant) {
        if !self.beside.is_reading() {
            self.beside.reading = Some(at);
            self.effects.push(Effect::ReadCopied);
        }
    }

    /// Somebody asks the terminal for a picture when this machine has no
    /// clipboard to read.
    pub(crate) fn may_ask_the_terminal(&mut self) {
        self.beside.terminal_can = true;
    }

    /// What was on the clipboard.
    pub(crate) fn copied_read(&mut self, read: &Result<Copied, NoPicture>, now: Instant) {
        let not_here = matches!(read, Err(NoPicture::Elsewhere | NoPicture::NoClipboard));
        if not_here && self.beside.terminal_can && !self.beside.asks_terminal {
            self.beside.asks_terminal = true;
            self.effects.push(Effect::AskTerminal);
            return;
        }
        self.beside.reading = None;
        self.beside.asks_terminal = false;
        match read {
            Ok(picture) => self.beside.pictures.push((picture.clone(), now)),
            Err(why) => {
                let said = why.said();
                // A notice is one row. A longer one is printed.
                if width(&said) + 4 <= self.width {
                    self.notice = Some((said, now + NOTICE));
                } else {
                    self.aside(Block::Note, Line::dim(format!("  {said}")), 2);
                }
            }
        }
    }

    /// Does `text` when it is `/paste`. Returns whether it was.
    pub(super) fn does_paste(&mut self, text: &str, at: Instant) -> bool {
        let SlashAction::Paste(what) = slash::parse(text.trim()) else {
            return false;
        };
        match what {
            "" => self.paste_picture(at),
            "none" => self.beside.clear(),
            _ => self.notice = Some((slash::PASTE_USAGE.to_string(), at + NOTICE)),
        }
        true
    }

    /// Whether `text` is for the model, and takes the pictures along.
    fn is_message(&self, text: &str) -> bool {
        let text = text.trim();
        shell::command_in(text).is_none()
            && match slash::parse(text) {
                SlashAction::NotSlash => true,
                SlashAction::Plan(words) => words != PlanWords::TurnOver,
                _ => self.skills.started(text).is_some() || self.skills.waits(text).is_some(),
            }
    }

    /// Whether Enter has to wait: the picture for this message is not here
    /// yet.
    pub(super) fn waits_for_picture(&mut self, at: Instant) -> bool {
        let waits = self.beside.is_reading() && self.is_message(self.composer.text());
        if waits {
            let said = "Still reading the clipboard. Press Enter again in a moment.";
            self.notice = Some((said.to_string(), at + NOTICE));
        }
        waits
    }

    /// Sends `text`, with the pictures when it is a message.
    pub(super) fn submit(&mut self, text: String, at: Instant) {
        let mut pictures = Vec::new();
        if self.is_message(&text) {
            let beside = std::mem::take(&mut self.beside.pictures);
            pictures.extend(beside.into_iter().map(|(one, _)| one.image));
        }
        let row = first_row(&text, pictures.len());
        self.entered.push_back((row, at));
        if !pictures.is_empty() {
            self.effects.push(Effect::Attach(pictures));
        }
        self.effects.push(Effect::Submit(text));
    }

    /// Ctrl+Z: takes out the last picture, or puts back what was dropped
    /// last, whichever came later.
    pub(super) fn undo_picture(&mut self) {
        let dropped = self.drops.last();
        if self.beside.last() < dropped && self.undo_drop() {
            return;
        }
        if self.beside.pictures.pop().is_none() {
            self.undo_drop();
        }
    }

    /// Prints what the person asked, above, with the pictures that its
    /// words don't name.
    pub(super) fn show_question(&mut self, asked: &Question) {
        let attached = asked.attached();
        let mut attached = attached.iter();
        if asked.text.trim().is_empty() {
            let first = attached.next().map(name_of).unwrap_or_default();
            let line = Line::of(Tone::Brand, "› ").with(Tone::Dim, first);
            self.print(Block::User, line, 2);
        } else {
            self.show_message(&asked.text);
        }
        for image in attached {
            let line = Line::dim(format!("  + {}", name_of(image)));
            self.print(Block::User, line, 4);
        }
        self.show_started(asked.skill.as_ref());
    }
}

#[cfg(test)]
mod tests {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

    use super::super::tests::{press, printed, screen, shown, type_text};
    use super::*;
    use crate::cli::chat_ui::clipboard::tests::copied;
    use crate::mention::PasteRead;
    use crate::session::row::{last_exchange, Row, What};

    fn control(letter: char) -> KeyEvent {
        KeyEvent::new(KeyCode::Char(letter), KeyModifiers::CONTROL)
    }

    /// Presses Ctrl+V and hands over this picture.
    fn paste(screen: &mut Screen, name: &str, at: Instant) -> Image {
        screen.key(control('v'), at);
        assert!(screen.take_effects().contains(&Effect::ReadCopied));
        let picture = copied(name);
        screen.copied_read(&Ok(picture.clone()), at);
        picture.image
    }

    fn rows(screen: &Screen, now: Instant) -> String {
        shown(screen, now).join("\n")
    }

    /// What Enter sends: the text, and the pictures with it.
    fn sent(screen: &mut Screen, at: Instant) -> Vec<Effect> {
        screen.key(press(KeyCode::Enter), at);
        let mut effects = screen.take_effects();
        effects.retain(|effect| matches!(effect, Effect::Attach(_) | Effect::Submit(_)));
        effects
    }

    #[test]
    fn a_copied_picture_stands_above_the_box_and_goes_with_the_message() {
        let (mut screen, now) = (screen(), Instant::now());
        type_text(&mut screen, "what is", now);
        let picture = paste(&mut screen, "copied picture", now);
        type_text(&mut screen, " this", now);
        let said = rows(&screen, now);
        let row = "  + copied picture · 20×10 · 300 B   ctrl+z takes it out";
        assert!(said.contains(row), "{said}");
        let expected = [
            Effect::Attach(vec![picture]),
            Effect::Submit("what is this".to_string()),
        ];
        assert_eq!(sent(&mut screen, now), expected);
        assert!(!rows(&screen, now).contains("copied picture"));
        // On its way it is one row.
        let later = now + ON_ITS_WAY;
        assert!(rows(&screen, later).contains("what is this + a picture"));
    }

    #[test]
    fn a_picture_goes_alone_and_not_with_a_command() {
        let (mut screen, now) = (screen(), Instant::now());
        let picture = paste(&mut screen, "copied picture", now);
        for command in ["!ls", "/history"] {
            type_text(&mut screen, command, now);
            let expected = [Effect::Submit(command.to_string())];
            assert_eq!(sent(&mut screen, now), expected);
        }
        let expected = [Effect::Attach(vec![picture]), Effect::Submit(String::new())];
        assert_eq!(sent(&mut screen, now), expected);
        assert_eq!(sent(&mut screen, now), []);
    }

    #[test]
    fn enter_waits_for_the_picture_and_keeps_the_text() {
        let (mut screen, now) = (screen(), Instant::now());
        type_text(&mut screen, "look", now);
        screen.key(control('v'), now);
        screen.key(control('v'), now);
        let asked = screen.take_effects();
        assert_eq!(asked, [Effect::ReadCopied], "once");
        assert_eq!(sent(&mut screen, now), []);
        assert_eq!(screen.composer.text(), "look");
        let later = now + ON_ITS_WAY;
        assert!(rows(&screen, later).contains("reading the clipboard"));
        screen.copied_read(&Err(NoPicture::NoneThere), later);
        let said = rows(&screen, later);
        assert!(said.contains("No picture on the clipboard. "));
        assert!(said.contains("V pastes text."), "{said}");
        assert_eq!(sent(&mut screen, later), [Effect::Submit("look".into())]);
        // What is too long for a row is printed.
        screen.copied_read(&Err(NoPicture::Elsewhere), later);
        let said = printed(&screen.take_effects()).join("\n");
        assert!(said.contains("name it with @."), "{said}");
    }

    #[test]
    fn the_command_does_what_the_key_does_and_takes_them_out_again() {
        let (mut screen, now) = (screen(), Instant::now());
        type_text(&mut screen, "/paste", now);
        screen.key(press(KeyCode::Enter), now);
        assert_eq!(screen.take_effects(), [Effect::ReadCopied]);
        for name in ["a", "b", "c", "d"] {
            screen.copied_read(&Ok(copied(name)), now);
        }
        let said = rows(&screen, now);
        let row = "  + 4 pictures · 1.2 kB   ctrl+z takes the last one out";
        assert!(said.contains(row), "{said}");
        type_text(&mut screen, "/paste none", now);
        screen.key(press(KeyCode::Enter), now);
        assert!(screen.beside.is_empty());
    }

    #[test]
    fn control_z_undoes_what_came_last_and_control_c_drops_it_all() {
        let (mut screen, now) = (screen(), Instant::now());
        screen.points_at_files();
        paste(&mut screen, "first", now);
        let later = now + ON_ITS_WAY;
        screen.pasted("/x/a.png", later);
        let read = PasteRead {
            text: "/x/a.png".to_string(),
            mentions: vec!["@/x/a.png".to_string()],
        };
        screen.paste_read(&read, later);
        paste(&mut screen, "last", later);
        assert_eq!(screen.beside.pictures.len(), 2);
        screen.key(control('z'), later);
        assert_eq!(screen.beside.pictures.len(), 1);
        assert_eq!(screen.composer.text(), "@/x/a.png ");
        screen.key(control('z'), later);
        assert_eq!(screen.beside.pictures.len(), 1);
        assert_eq!(screen.composer.text(), "/x/a.png");
        screen.key(control('c'), later);
        assert!(screen.beside.is_empty() && screen.composer.is_empty());
        // Alone they are dropped too, before the chat is left.
        paste(&mut screen, "alone", later);
        screen.key(control('c'), later);
        assert!(screen.beside.is_empty() && screen.quit_armed.is_none());
    }

    #[test]
    fn a_question_is_shown_with_the_pictures_its_words_do_not_name() {
        let mut screen = screen();
        let images = ["copied picture", "plan.png"].map(|name| copied(name).image);
        let asked = Question::new("see @plan.png").with_images(images.clone());
        screen.show_question(&asked);
        let said = printed(&screen.take_effects());
        assert_eq!(said, ["› see @plan.png", "  + copied picture"]);
        screen.show_question(&Question::new("").with_images(images));
        let said = printed(&screen.take_effects());
        assert_eq!(said, ["› copied picture", "  + plan.png"]);
        // And so when the chat is opened again.
        let what = What::Question(Question::new("").with_images([copied("copied picture").image]));
        let last = last_exchange(&[Row::new(what)]);
        screen.reopened(&last.expect("something was asked"));
        let said = printed(&screen.take_effects());
        assert_eq!(said, ["› copied picture"]);
    }
}
