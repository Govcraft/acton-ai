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
        if !idle || self.busy || !self.composer.is_empty() || !self.queued.is_empty() {
            self.back.armed = None;
            self.interrupt();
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
            return !(key.code == KeyCode::Char('d')
                && key.modifiers.contains(KeyModifiers::CONTROL));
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
        if !over {
            self.back.going = None;
            self.say_of_going_back(went);
        }
        over
    }

    /// The chat was opened again after it went back. The person has their
    /// message to change and send again.
    pub(crate) fn came_back(&mut self, went: &WentBack) {
        self.say_of_going_back(went);
        let message = went.result.as_ref().ok().and_then(|gone| {
            let is_back = matches!(gone.conversation, Some(ConversationBack::GoesOn { .. }));
            gone.message.as_ref().filter(|_| is_back)
        });
        if let Some(message) = message.filter(|_| self.composer.is_empty()) {
            self.composer.set(&message.text);
        }
    }

    fn say_of_going_back(&mut self, went: &WentBack) {
        let workspace = self.facts.workspace.clone();
        let workspace = workspace.as_deref().unwrap_or_else(|| Path::new(""));
        self.say(back_view::outcome_lines(went, workspace));
    }
}
