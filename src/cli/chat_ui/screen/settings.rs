//! `/settings` on the screen: the panel, and the word that confirms a
//! change which loosens safety.
//!
//! The panel is open between a key that asked for it and a key that
//! closes it. While it is open the keys move through it and the input box
//! takes nothing. A change that loosens what holds the model back is not
//! made when it is chosen: its meaning goes to the scrollback and the box
//! waits for one word. Only that word, typed and entered by itself,
//! confirms it. Text that arrives in one read, as a paste does, is typed
//! into the box like any other and its Enter is not taken as the person's.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::{Block, Effect, Line, Screen, Tone};
use crate::cli::chat_ui::settings_view::{self, Ask, Did, Panel};
use crate::cli::chat_ui::text::truncate;
use crate::cli::settings::keeper::{Outcome, Pending};
use crate::cli::settings::Sheet;

/// Where `/settings` stands.
#[derive(Debug, Default)]
pub(super) struct Settings {
    panel: Option<Panel>,
    /// The change waiting for its word.
    confirming: Option<Pending>,
    /// Whether the keeper has been asked something it has not answered.
    asked: bool,
    /// The chat was to move to another model and did not, and this many of
    /// the things entered before the person knew are still on their way to
    /// it.
    on_their_way: usize,
}

impl Settings {
    pub(super) fn panel_is_open(&self) -> bool {
        self.panel.is_some()
    }

    pub(super) fn pasted(&mut self, text: &str) {
        if let Some(panel) = &mut self.panel {
            panel.pasted(text);
        }
    }

    /// Whether the input box is spoken for, so that a queued message must
    /// wait.
    pub(super) fn holds_the_box(&self) -> bool {
        self.panel.is_some() || self.confirming.is_some() || self.asked || self.on_their_way > 0
    }

    /// Whether what is typed is the word that confirms a change.
    pub(super) const fn is_confirming(&self) -> bool {
        self.confirming.is_some()
    }

    pub(super) fn panel_rows(&self, room: usize, most: usize) -> Vec<Line> {
        match &self.panel {
            Some(panel) => {
                let mut rows = panel.rows(room, most.saturating_sub(1));
                rows.push(Line::new());
                rows
            }
            None => Vec::new(),
        }
    }

    /// What the input box shows in place of what is typed: the panel's
    /// keys, or the word to type.
    pub(super) fn box_row(&self, box_is_empty: bool, inner: usize) -> Option<Line> {
        if let Some(panel) = &self.panel {
            return Some(Line::plain("  ").with(Tone::Dim, truncate(panel.keys(), inner)));
        }
        let pending = self.confirming.as_ref().filter(|_| box_is_empty)?;
        Some(
            Line::of(Tone::Accent, "› ")
                .with(Tone::Dim, "Type ")
                .with(Tone::Strong, pending.word.as_str())
                .with(Tone::Dim, " and press Enter to confirm"),
        )
    }

    pub(super) fn status_row(&self, room: usize) -> Option<Line> {
        self.confirming.as_ref()?;
        let left = Line::dim("  Esc cancels");
        let right = Line::dim("only you can answer this, not the model");
        Some(super::spread(left, right, room))
    }
}

impl Screen {
    /// The settings arrived for the panel. `open` names the setting to go
    /// straight to.
    pub(crate) fn settings_shown(&mut self, mut sheet: Sheet, open: Option<&str>) {
        sheet.stand_in = self.stand_in.as_ref().map(|by| by.provider.clone());
        self.settings.asked = false;
        self.flush_partial();
        if let Some(named) = open {
            let Some(entry) = sheet.find(named) else {
                let words = sheet.words().join(", ");
                self.say(settings_view::refused_lines(&format!(
                    "`{named}` is not a setting. The settings are: {words}."
                )));
                return;
            };
            // A value that is typed is typed in the box.
            if let Some(text) = settings_view::typed(entry) {
                self.say(settings_view::about_lines(entry));
                self.composer.set(&text);
                return;
            }
        }
        self.settings.panel = Some(Panel::new(sheet, open));
        self.ask_for_models();
    }

    /// Has the providers' services asked for their models when the panel
    /// has just opened the list of providers.
    fn ask_for_models(&mut self) {
        if self
            .settings
            .panel
            .as_mut()
            .is_some_and(Panel::wants_models)
        {
            self.effects.push(Effect::Settings(Ask::Models));
        }
    }

    /// These services were asked for their models.
    pub(crate) fn models_asked(&mut self, services: Vec<(String, String)>) {
        if let Some(panel) = self.settings.panel.as_mut() {
            panel.asked(services);
        }
    }

    /// A service said which models it has. Where the list is not open any
    /// more, nobody is waiting for it.
    pub(crate) fn models_offered(&mut self, offer: &settings_view::Offer) {
        if let Some(panel) = self.settings.panel.as_mut() {
            panel.offered(offer);
        }
    }

    /// The keeper answered a change.
    pub(crate) fn settings_outcome(&mut self, outcome: &Outcome) {
        self.settings.asked = false;
        self.flush_partial();
        match outcome {
            Outcome::Pending(pending) => {
                for line in settings_view::pending_lines(pending) {
                    self.print(Block::Note, line, 4);
                }
                self.settings.confirming = Some(pending.clone());
            }
            done => {
                for line in settings_view::outcome_lines(done) {
                    self.print(Block::Note, line, 4);
                }
                if done.stayed() {
                    self.keep_from_the_old_model();
                }
            }
        }
    }

    /// The chat stays on the model the person wanted to leave. What they
    /// wrote before they knew waits until they send it: the old model may
    /// be with a service they did not want it to go to.
    fn keep_from_the_old_model(&mut self) {
        self.settings.on_their_way = self.entered.len();
        if self.settings.on_their_way == 0 {
            self.effects.push(Effect::Hold);
        }
    }

    /// One more of the things entered has reached the chat, which holds
    /// what it has once all of them are there.
    pub(super) fn one_arrived(&mut self) {
        if self.settings.on_their_way > 0 {
            self.settings.on_their_way -= 1;
            if self.settings.on_their_way == 0 {
                self.effects.push(Effect::Hold);
            }
        }
    }

    /// The status row's account of how tool calls are held back changed.
    pub(crate) fn safety_changed(&mut self, safety: String, short: String) {
        self.facts.safety = safety;
        self.facts.safety_short = short;
    }

    /// The chat answers with another model from its next message. How
    /// full that model's window is will be known after its first answer.
    pub(crate) fn model_changed(&mut self, model: String) {
        self.facts.model = model;
        self.context = None;
        self.context_used = 0;
    }

    /// `/settings` was entered and the keeper is about to be asked.
    pub(crate) fn settings_asked(&mut self, ask: Ask) {
        self.settings.asked = true;
        self.effects.push(Effect::Settings(ask));
    }

    /// Gives a key to `/settings` when it is the one to take it. Returns
    /// whether it did.
    pub(super) fn settings_key(&mut self, key: KeyEvent) -> bool {
        if let Some(panel) = self.settings.panel.as_mut() {
            // An Enter that came in one read with other keys is the end of
            // a paste, and a paste chooses nothing.
            if self.burst && key.code == KeyCode::Enter {
                return true;
            }
            match panel.key(key) {
                Did::Stay => self.ask_for_models(),
                Did::Close => {
                    self.settings.panel = None;
                }
                Did::Ask(ask) => {
                    self.settings.panel = None;
                    self.settings_asked(ask);
                }
                Did::Type(text) => {
                    self.settings.panel = None;
                    self.composer.set(&text);
                }
            }
            return true;
        }

        let Some(pending) = self.settings.confirming.as_ref() else {
            return false;
        };
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        let plain = !key
            .modifiers
            .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT | KeyModifiers::SHIFT);
        match key.code {
            KeyCode::Esc => self.not_confirmed(),
            KeyCode::Char('c' | 'd') if control => self.not_confirmed(),
            // Keys that came in one read are pasted text. Their Enter is
            // part of the paste, not the person confirming.
            KeyCode::Enter if self.burst => {}
            KeyCode::Enter if plain => {
                let typed = self.composer.take().unwrap_or_default();
                if typed.trim() == pending.word.as_str() {
                    let ticket = pending.ticket.clone();
                    self.settings.confirming = None;
                    self.settings_asked(Ask::Confirm(ticket));
                } else {
                    self.not_confirmed();
                }
            }
            // Anything else is typing: the box takes it as usual.
            _ => return false,
        }
        true
    }

    /// Drops the change that was waiting for its word, and says so.
    fn not_confirmed(&mut self) {
        let Some(pending) = self.settings.confirming.take() else {
            return;
        };
        self.composer.clear();
        self.effects
            .push(Effect::Settings(Ask::Withdraw(pending.ticket.clone())));
        for line in settings_view::kept_lines(&pending) {
            self.print(Block::Note, line, 4);
        }
        if pending.moves {
            self.keep_from_the_old_model();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{press, printed, screen, shown, status, type_text};
    use super::*;
    use crate::cli::settings::keeper::{Change, Changed};
    use crate::cli::settings::Keep;
    use std::time::Instant;

    fn pending() -> Pending {
        let Outcome::Pending(pending) = crate::cli::settings::keeper::tests::a_pending_change()
        else {
            unreachable!("the helper returns a pending change");
        };
        pending
    }

    fn asks(effects: &[Effect]) -> Vec<&Ask> {
        effects
            .iter()
            .filter_map(|effect| match effect {
                Effect::Settings(ask) => Some(ask),
                _ => None,
            })
            .collect()
    }

    fn open(screen: &mut Screen) {
        let sheet = crate::cli::settings::keeper::tests::a_sheet();
        screen.settings_asked(Ask::Look { open: None });
        screen.take_effects();
        screen.settings_shown(sheet, None);
    }

    #[test]
    fn the_panel_takes_the_keys_and_the_box_takes_none() {
        let mut screen = screen();
        let now = Instant::now();
        open(&mut screen);

        let rows = shown(&screen, now);
        assert!(
            rows.iter().any(|row| row.starts_with("  Settings")),
            "{rows:#?}"
        );
        assert!(rows
            .iter()
            .any(|row| row.contains("Enter change · Esc close")));
        assert_eq!(screen.frame(now).caret, None);

        // Typing does not reach the box, and a paste does not either.
        type_text(&mut screen, "x", now);
        screen.pasted("pasted", now);
        screen.key(press(KeyCode::Esc), now);
        let rows = shown(&screen, now);
        assert!(!rows.iter().any(|row| row.starts_with("  Settings")));
        assert!(
            rows.iter().any(|row| row.contains("Message the model")),
            "{rows:#?}"
        );
    }

    #[test]
    fn the_panel_fits_a_small_terminal() {
        let mut screen = Screen::new(60, 14, super::super::Facts::default(), Vec::new());
        open(&mut screen);
        let rows = shown(&screen, Instant::now());

        assert!(rows.len() <= 13, "{} rows: {rows:#?}", rows.len());
        assert!(rows.iter().any(|row| row.contains("more")), "{rows:#?}");
        assert!(
            rows.iter().any(|row| row.contains("Esc close")),
            "{rows:#?}"
        );
    }

    #[test]
    fn choosing_a_value_asks_the_keeper_and_closes_the_panel() {
        let mut screen = screen();
        let now = Instant::now();
        let sheet = crate::cli::settings::keeper::tests::a_sheet();
        screen.settings_shown(sheet, Some("approval"));

        // The mark starts on the mode in effect, `ask`. Down is `auto`.
        screen.key(press(KeyCode::Down), now);
        screen.key(press(KeyCode::Enter), now);
        let effects = screen.take_effects();
        let [Ask::Change(Change { named, value, keep })] = asks(&effects)[..] else {
            panic!("one change is asked for: {effects:?}");
        };
        assert_eq!((named.as_str(), value.as_str()), ("approval", "auto"));
        // Approving everything loosens, so it stays with the chat.
        assert_eq!(*keep, Some(Keep::ThisChat));
        assert!(!screen.settings.panel_is_open());
    }

    #[test]
    fn the_box_is_spoken_for_from_the_question_until_the_person_is_done() {
        let mut screen = screen();
        assert!(!screen.holds_the_box());
        screen.settings_asked(Ask::Look { open: None });
        assert!(screen.holds_the_box(), "the panel is coming");
        screen.settings_shown(crate::cli::settings::keeper::tests::a_sheet(), None);
        assert!(screen.holds_the_box());
        screen.key(press(KeyCode::Esc), Instant::now());
        assert!(!screen.holds_the_box());

        screen.settings_asked(Ask::Look { open: None });
        screen.settings_outcome(&Outcome::Pending(pending()));
        assert!(screen.holds_the_box(), "a change waits for its word");
        super::super::tests::type_text(&mut screen, "dir", Instant::now());
        assert!(screen.unsent().is_empty(), "the word is no message");
        screen.key(press(KeyCode::Esc), Instant::now());
        assert!(!screen.holds_the_box());
    }

    #[test]
    fn a_loosening_change_waits_for_its_word_typed_and_entered() {
        let mut screen = screen();
        let now = Instant::now();
        let waiting = pending();
        screen.settings_outcome(&Outcome::Pending(waiting.clone()));

        let said = printed(&screen.take_effects());
        assert!(
            said.iter().any(|line| line.contains("! approval")),
            "{said:#?}"
        );
        assert!(said
            .iter()
            .any(|line| line.contains("without showing you first")));
        let rows = shown(&screen, now);
        assert!(
            rows.iter()
                .any(|row| row == "› Type auto and press Enter to confirm"),
            "{rows:#?}"
        );
        assert!(status(&screen, now).contains("only you can answer this, not the model"));

        type_text(&mut screen, "auto", now);
        screen.key(press(KeyCode::Enter), now);
        let effects = screen.take_effects();
        assert!(
            matches!(asks(&effects)[..], [Ask::Confirm(ticket)] if *ticket == waiting.ticket),
            "{effects:?}"
        );
        // Not a message for the model.
        assert!(!effects
            .iter()
            .any(|effect| matches!(effect, Effect::Submit(_))));
    }

    /// A line that starts with `!` would run in the person's own shell.
    /// Typed where a word is waited for, it is not the word: nothing
    /// runs, the box does not dress as a command, and the setting stays.
    #[test]
    fn a_command_typed_where_the_word_is_waited_for_does_not_run() {
        let mut screen = screen();
        let now = Instant::now();
        screen.settings_outcome(&Outcome::Pending(pending()));
        screen.take_effects();

        type_text(&mut screen, "!touch made.txt", now);
        let rows = shown(&screen, now);
        assert!(
            rows.iter().any(|row| row == "› !touch made.txt"),
            "it is shown as typed, not as a command: {rows:#?}"
        );
        assert!(status(&screen, now).contains("only you can answer this"));

        screen.key(press(KeyCode::Enter), now);
        let effects = screen.take_effects();
        assert!(
            !effects
                .iter()
                .any(|effect| matches!(effect, Effect::Submit(_))),
            "{effects:?}"
        );
        assert!(matches!(asks(&effects)[..], [Ask::Withdraw(_)]));
        assert!(printed(&effects)
            .iter()
            .any(|line| line.contains("approval  stays asks before changes")));
    }

    #[test]
    fn any_other_word_or_escape_leaves_the_setting_as_it_was() {
        for keys in ["yes", "", "auto please"] {
            let mut screen = screen();
            let now = Instant::now();
            screen.settings_outcome(&Outcome::Pending(pending()));
            screen.take_effects();

            type_text(&mut screen, keys, now);
            screen.key(press(KeyCode::Enter), now);
            let effects = screen.take_effects();
            assert!(
                matches!(asks(&effects)[..], [Ask::Withdraw(_)]),
                "{keys:?}: {effects:?}"
            );
            assert!(printed(&effects)
                .iter()
                .any(|line| line.contains("approval  stays asks before changes")));
            assert!(shown(&screen, now)
                .iter()
                .any(|row| row.contains("Message the model")));
        }

        let mut screen = screen();
        let now = Instant::now();
        screen.settings_outcome(&Outcome::Pending(pending()));
        screen.take_effects();
        type_text(&mut screen, "auto", now);
        screen.key(press(KeyCode::Esc), now);
        assert!(matches!(
            asks(&screen.take_effects())[..],
            [Ask::Withdraw(_)]
        ));
    }

    /// The setting the mark is on stays closed, whichever way the terminal
    /// hands a paste over.
    #[test]
    fn pasted_text_chooses_nothing_in_the_panel() {
        use crossterm::event::Event;

        let mut screen = screen();
        let now = Instant::now();
        open(&mut screen);
        screen.take_effects();
        let before = screen.settings.panel.clone();
        let burst = [KeyCode::Char('x'), KeyCode::Enter];
        screen.input(&burst.map(|code| (Event::Key(press(code)), now)));
        screen.pasted("x\n", now);
        assert_eq!(screen.settings.panel, before);
        assert!(asks(&screen.take_effects()).is_empty());
    }

    #[test]
    fn pasted_text_never_confirms() {
        use crossterm::event::Event;

        let mut screen = screen();
        let now = Instant::now();
        screen.settings_outcome(&Outcome::Pending(pending()));
        screen.take_effects();

        // A terminal that does not mark pastes sends the keys in one read.
        let burst: Vec<(Event, Instant)> = "auto"
            .chars()
            .map(KeyCode::Char)
            .chain([KeyCode::Enter])
            .map(|code| (Event::Key(press(code)), now))
            .collect();
        screen.input(&burst);
        assert!(asks(&screen.take_effects()).is_empty());

        // One that does mark them hands the text over whole.
        screen.pasted("auto\n", now);
        assert!(asks(&screen.take_effects()).is_empty());
    }

    #[test]
    fn a_change_is_reported_in_the_scrollback() {
        let mut screen = screen();
        screen.settings_outcome(&Outcome::Changed(Changed {
            name: "reasoning effort",
            moves: false,
            from: "the model's own".to_string(),
            to: "high".to_string(),
            saved_to: None,
            in_effect: true,
            mid_turn: false,
            remembered: true,
            note: None,
        }));
        let said = printed(&screen.take_effects());
        assert!(
            said.iter()
                .any(|line| line == "  ✓ reasoning effort  the model's own → high  · this session"),
            "{said:#?}"
        );

        screen.settings_outcome(&Outcome::Refused("temperature takes a number.".to_string()));
        let said = printed(&screen.take_effects());
        assert!(said
            .iter()
            .any(|line| line == "  ✗ temperature takes a number."));
        assert!(said.iter().any(|line| line == "    Nothing was changed."));
    }

    fn holds(screen: &mut Screen) -> usize {
        let effects = screen.take_effects();
        let holds = effects.iter().filter(|one| matches!(one, Effect::Hold));
        holds.count()
    }

    #[test]
    fn what_waits_is_held_when_the_chat_does_not_move() {
        let not_moved = Outcome::NotMoved("provider takes one of local.".to_string());
        let mut screen = screen();
        screen.settings_outcome(&not_moved);
        assert_eq!(holds(&mut screen), 1);
        assert!(!screen.holds_the_box());

        // Any other refusal leaves the messages to the model they are for.
        screen.settings_outcome(&Outcome::Refused("temperature takes a number.".to_string()));
        assert_eq!(holds(&mut screen), 0);
    }

    #[test]
    fn what_waits_is_held_when_a_move_does_not_get_its_word() {
        let now = Instant::now();
        for (outcome, held) in [
            (crate::cli::settings::keeper::tests::a_pending_move(), 1),
            (Outcome::Pending(pending()), 0),
        ] {
            for key in [KeyCode::Esc, KeyCode::Enter] {
                let mut screen = screen();
                screen.settings_outcome(&outcome);
                screen.take_effects();
                screen.key(press(key), now);
                assert_eq!(holds(&mut screen), held, "{key:?} {outcome:?}");
            }
        }
    }

    /// A message can be on its way to the chat, which would not hold what
    /// it does not have yet. The box stays taken until it is there.
    #[test]
    fn a_message_on_its_way_is_held_once_it_is_there() {
        let mut screen = screen();
        let now = Instant::now();
        type_text(&mut screen, "hello", now);
        screen.key(press(KeyCode::Enter), now);
        screen.take_effects();

        screen.settings_outcome(&Outcome::NotMoved("no such model".to_string()));
        assert_eq!(holds(&mut screen), 0);
        assert!(screen.holds_the_box());
        screen.arrived();
        assert_eq!(holds(&mut screen), 1);
        assert!(!screen.holds_the_box());
    }

    #[test]
    fn naming_a_setting_that_is_typed_starts_the_command_in_the_box() {
        let mut screen = screen();
        let now = Instant::now();
        let sheet = crate::cli::settings::keeper::tests::a_sheet();
        screen.settings_shown(sheet.clone(), Some("temperature"));

        let said = printed(&screen.take_effects());
        assert!(
            said.iter()
                .any(|line| line.contains("a number from 0 to 2")),
            "{said:#?}"
        );
        assert!(shown(&screen, now)
            .iter()
            .any(|row| row == "› /settings temperature "));

        screen.settings_shown(sheet, Some("volume"));
        let said = printed(&screen.take_effects());
        assert!(said
            .iter()
            .any(|line| line.contains("`volume` is not a setting")));
    }
}
