//! `/back` on the screen: the panel, and the wait while the chat goes back.
//!
//! While either holds the input box, the box takes nothing. The chat takes
//! nothing new while it goes back, and what the person would type then could
//! belong to a conversation that is about to be another one.

use std::path::Path;
use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::{Effect, Line, Screen, Tone, SPINNER};
use crate::cli::chat_ui::back_view::{self, Did, Panel};
use crate::cli::chat_ui::slash::Place;
use crate::cli::chat_ui::text::truncate;
use crate::session::back::{ConversationBack, Places, WentBack};

/// How long a second Esc has to follow the first to open the panel.
const ESC_WINDOW: Duration = Duration::from_secs(2);

/// Where `/back` stands.
#[derive(Debug, Default)]
pub(super) struct Back {
    panel: Option<Panel>,
    /// Since when the chat goes back.
    going: Option<Instant>,
    /// Whether the person leaves without waiting for that.
    leaving: bool,
    /// When Esc was pressed on an empty box with nothing to stop.
    armed: Option<Instant>,
}

impl Back {
    pub(super) const fn holds_the_box(&self) -> bool {
        self.panel.is_some() || self.going.is_some()
    }

    pub(super) fn panel_rows(&self, room: usize, most: usize) -> Vec<Line> {
        self.panel.as_ref().map_or_else(Vec::new, |panel| {
            let mut rows = panel.rows(room, most.saturating_sub(1));
            rows.push(Line::new());
            rows
        })
    }

    /// What the input box shows in place of what is typed.
    pub(super) fn box_row(&self, inner: usize) -> Option<Line> {
        let said = match (&self.panel, self.going) {
            (Some(panel), _) => panel.keys(),
            (None, Some(_)) => "One moment, the chat goes back",
            (None, None) => return None,
        };
        Some(Line::plain("  ").with(Tone::Dim, truncate(said, inner)))
    }

    pub(super) fn status_row(&self, spin: usize, now: Instant) -> Option<Line> {
        let took = now.saturating_duration_since(self.going?).as_secs();
        let spin = SPINNER[spin % SPINNER.len()];
        Some(
            Line::plain("  ")
                .with(Tone::Busy, format!("{spin} Going back"))
                .with(Tone::Dim, format!(" {took}s")),
        )
    }

    /// Another key than Esc was pressed.
    pub(super) fn disarm(&mut self) {
        self.armed = None;
    }
}

impl Screen {
    /// The session that is open.
    pub(crate) fn session_name(&self) -> &str {
        &self.facts.session
    }

    /// The chat said where it can go back to.
    pub(crate) fn places_found(&mut self, places: Places) {
        let workspace = self.facts.workspace.clone().unwrap_or_default();
        let now = chrono::Local::now().fixed_offset();
        self.flush_partial();
        self.back.panel = Panel::new(places, workspace, now);
        if self.back.panel.is_none() {
            self.say(vec![Line::dim("  There is no message to go back to yet.")]);
        }
    }

    /// Esc with nothing to stop and nothing in the box: the second one in a
    /// row opens the panel.
    pub(super) fn escape(&mut self, at: Instant) {
        let idle = self.turn.is_none() && self.command.is_none() && self.working.is_none();
        let empty = self.composer.is_empty() && self.beside.is_empty();
        if !idle || self.busy || !empty || !self.queued.is_empty() {
            self.back.armed = None;
            self.interrupt();
            return;
        }
        if self.facts.place != Place::Own {
            return;
        }
        let armed = self.back.armed.take();
        if armed.is_some_and(|armed| at.saturating_duration_since(armed) <= ESC_WINDOW) {
            self.notice = None;
            self.effects.push(Effect::Submit("/back".to_string()));
        } else {
            self.back.armed = Some(at);
            self.notice = Some((
                "Press Esc again to go back to before an earlier message.".to_string(),
                at + ESC_WINDOW,
            ));
        }
    }

    /// Gives a key to `/back` when it is the one to take it. Returns whether
    /// it did.
    pub(super) fn back_key(&mut self, key: KeyEvent, at: Instant) -> bool {
        // It is done in a moment, and stopping halfway would leave some
        // files back and others not. Leaving waits for it, for a while.
        if self.back.going.is_some() {
            let control = key.modifiers.contains(KeyModifiers::CONTROL);
            self.back.leaving |= control && key.code == KeyCode::Char('d');
            return !self.back.leaving;
        }
        let Some(panel) = self.back.panel.as_mut() else {
            return false;
        };
        // An Enter that came in one read with other keys is the end of a
        // paste, and a paste chooses nothing.
        if self.burst && matches!(key.code, KeyCode::Enter | KeyCode::Char(' ')) {
            return true;
        }
        let effect = match panel.key(key) {
            Did::Stay => return true,
            Did::Close => None,
            Did::Go(wanted) => Some(Effect::GoBack(wanted)),
            Did::Undo(turn) => Some(Effect::UndoGoingBack(turn)),
        };
        self.back.panel = None;
        if let Some(effect) = effect {
            self.back.going = Some(at);
            self.effects.push(effect);
        }
        true
    }

    /// The chat went back, or did not. Returns whether it is over as it was
    /// and has to be opened again. What became of it is then said there.
    pub(crate) fn went_back(&mut self, went: &WentBack) -> bool {
        let over = matches!(
            went.result.as_ref().map(|gone| &gone.conversation),
            Ok(Some(
                ConversationBack::GoesOn { .. } | ConversationBack::Unknown { .. }
            ))
        );
        // Nobody opens it again for a person who left.
        let again = over && !self.back.leaving;
        if !again {
            self.back.going = None;
            self.say_of_going_back(went);
        }
        again
    }

    /// The chat was opened again after it went back. The person has their
    /// message to change and send again.
    pub(crate) fn came_back(&mut self, went: &WentBack, now: Instant) {
        self.say_of_going_back(went);
        let message = went.result.as_ref().ok().and_then(|gone| {
            let is_back = matches!(gone.conversation, Some(ConversationBack::GoesOn { .. }));
            gone.message.as_ref().filter(|_| is_back)
        });
        if let Some(message) = message.filter(|_| self.composer.is_empty()) {
            self.composer.set(&message.text);
            self.beside.put_back(message.attached(), now);
        }
    }

    fn say_of_going_back(&mut self, went: &WentBack) {
        let workspace = self.facts.workspace.clone();
        let workspace = workspace.as_deref().unwrap_or_else(|| Path::new(""));
        self.say(back_view::outcome_lines(went, workspace));
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{press, printed, screen, shown, type_text};
    use super::*;
    use crate::cli::chat_ui::clipboard::tests::copied;
    use crate::session::back::GoneBack;
    use crate::session::row::Question;
    use crate::types::ConversationId;

    fn gone_back() -> WentBack {
        let conversation = ConversationBack::GoesOn {
            conversation: ConversationId::new(),
            set_aside: "main-before-1432".to_string(),
        };
        WentBack {
            result: Ok(GoneBack {
                message: Some(
                    Question::new("make one").with_images([copied("copied picture").image]),
                ),
                conversation: Some(conversation),
                ..GoneBack::default()
            }),
        }
    }

    fn submitted(screen: &mut Screen) -> bool {
        let effects = screen.take_effects();
        effects
            .iter()
            .any(|effect| *effect == Effect::Submit("/back".to_string()))
    }

    #[test]
    fn a_second_escape_soon_after_the_first_opens_the_list() {
        let mut screen = screen();
        let now = Instant::now();
        let esc = press(KeyCode::Esc);
        screen.key(esc, now);
        assert!(shown(&screen, now).join("\n").contains("Press Esc again"));
        screen.key(esc, now + ESC_WINDOW * 2);
        assert!(!submitted(&mut screen), "that was too long after");
        // Something else was done in between, so it is a first one again.
        type_text(&mut screen, "a", now + ESC_WINDOW * 2);
        screen.key(press(KeyCode::Backspace), now + ESC_WINDOW * 2);
        screen.key(esc, now + ESC_WINDOW * 2);
        assert!(!submitted(&mut screen));
        screen.key(esc, now + ESC_WINDOW * 2);
        assert!(submitted(&mut screen));
    }

    #[test]
    fn what_went_back_is_said_where_the_chat_is_opened_again_or_was_left() {
        let now = Instant::now();
        let leave = KeyEvent::new(KeyCode::Char('d'), KeyModifiers::CONTROL);
        for leaves in [false, true] {
            let mut screen = screen();
            screen.back.going = Some(now);
            type_text(&mut screen, "lost", now);
            assert!(screen.composer.is_empty(), "the box takes nothing");
            if leaves {
                screen.key(leave, now);
                assert!(screen.take_effects().contains(&Effect::Quit));
            }
            assert_eq!(screen.went_back(&gone_back()), !leaves);
            let said = printed(&screen.take_effects()).join("\n");
            assert_eq!(said.contains("main-before-1432"), leaves, "{said}");
        }

        let mut again = screen();
        again.came_back(&gone_back(), now);
        let said = printed(&again.take_effects()).join("\n");
        assert!(said.contains("main-before-1432"), "{said}");
        assert_eq!(again.composer.text(), "make one");
        let rows = shown(&again, now).join("\n");
        assert!(rows.contains("  + copied picture · 300 B"), "{rows}");
    }
}
