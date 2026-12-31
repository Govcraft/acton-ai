//! `/sessions` and `/new` on the screen: the list, what is asked before the
//! chat is changed, and the wait while it is.
//!
//! They work while the model does, so they do not wait for their turn like
//! the chat's other commands. While one is at hand the input box takes
//! nothing, and what waits in the chat stays there.

use std::sync::Arc;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::{Effect, Line, Screen, Tone, SPINNER};
use crate::cli::chat_ui::chats::{Another, ChatsFound, Ready};
use crate::cli::chat_ui::chats_view::{self, Did, Panel};
use crate::cli::chat_ui::slash::{self, SlashAction};
use crate::cli::chat_ui::text::truncate;
use crate::session::view::{Leaving, View};

/// What the screen wants of whoever finds and opens the other chats. The
/// number names the request, so that a late answer is not taken for the one
/// that is waited for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ForChats {
    List(u64),
    Open(u64, Another),
    /// The person changes to the chat that was opened, whatever they were
    /// asked about it.
    Go(u64),
    /// They stay here.
    LetGo,
}

/// Where the change to another chat stands.
#[derive(Debug, Default)]
enum Step {
    #[default]
    Here,
    /// The list was asked for.
    Listing,
    Choosing(Panel),
    /// The chat that was picked is being opened.
    Opening,
    /// It is open, and the one they are in has something to lose.
    Leaving(Ready),
    /// It is open, and its next message would go to somebody new.
    Moving(Ready),
    /// The person said yes to all there was to ask.
    Going,
}

/// The change to another chat, and what of the open one it would cut short.
#[derive(Debug, Default)]
pub(super) struct Chats {
    step: Step,
    asked: u64,
    leaving: Option<Leaving>,
    /// The command of the chat's own that is at work.
    work: Option<Arc<str>>,
}

impl Chats {
    pub(super) const fn holds_the_box(&self) -> bool {
        !matches!(self.step, Step::Here)
    }

    pub(super) fn pasted(&mut self, text: &str) {
        if let Step::Choosing(panel) = &mut self.step {
            panel.pasted(text);
        }
    }

    pub(super) fn seen(&mut self, view: &View) {
        self.leaving = view.leaving();
        self.work = view.errand.as_ref().map(|errand| Arc::clone(&errand.text));
    }

    /// The question or the list, above the box.
    pub(super) fn panel_rows(&self, open: &str, room: usize, most: usize) -> Vec<Line> {
        // A row of air goes under it, unless there is room for no more than
        // one.
        let air = usize::from(most > 1);
        let most = most - air;
        let mut rows = match &self.step {
            Step::Choosing(panel) => panel.rows(room, most),
            Step::Leaving(_) => {
                let (leaving, work) = (self.leaving.as_ref(), self.work.as_deref());
                chats_view::leaving_rows(open, leaving, work, room)
            }
            Step::Moving(Ready {
                name,
                new_place: Some(place),
            }) => chats_view::place_rows(name, place, room),
            _ => return Vec::new(),
        };
        rows.truncate(most);
        rows.extend((air > 0).then(Line::new));
        rows
    }

    /// What the input box shows in place of what is typed.
    pub(super) fn box_row(&self, inner: usize) -> Option<Line> {
        let said = match &self.step {
            Step::Here => return None,
            Step::Listing | Step::Opening => "One moment · esc stays here".to_string(),
            Step::Choosing(panel) => panel.keys(),
            Step::Leaving(_) => "enter leaves · esc stays".to_string(),
            Step::Moving(_) => "enter opens it · esc stays here".to_string(),
            Step::Going => "One moment, this chat closes".to_string(),
        };
        Some(Line::plain("  ").with(Tone::Dim, truncate(&said, inner)))
    }

    /// What the bottom row says meanwhile. The keys of a turn or a command
    /// that goes on behind it do something else here.
    pub(super) fn status_row(&self, spin: usize) -> Option<Line> {
        let said = match &self.step {
            Step::Here => return None,
            Step::Going => {
                let spin = SPINNER[spin % SPINNER.len()];
                let row = Line::plain("  ");
                return Some(row.with(Tone::Busy, format!("{spin} Closing this chat")));
            }
            Step::Leaving(_) => "  enter leaves this chat · esc stays in it",
            _ => "  esc goes back to this chat",
        };
        Some(Line::dim(said))
    }
}

impl Screen {
    /// Says why `text` does nothing in the chat of a task, when that is so.
    /// Returns whether it did.
    pub(super) fn is_not_for_a_task(&mut self, text: &str) -> bool {
        let why = slash::not_in_a_task(&slash::parse(text.trim()), self.facts.task);
        if let Some(why) = &why {
            self.stays(why);
        }
        why.is_some()
    }

    /// Does `text` when it asks for another chat. Returns whether it did.
    pub(super) fn asks_for_another_chat(&mut self, text: &str) -> bool {
        let which = match slash::parse(text.trim()) {
            SlashAction::Sessions("") => None,
            SlashAction::Sessions(name) => Some(Another::Named(name.to_string())),
            SlashAction::New => Some(Another::New),
            _ => return false,
        };
        self.chats.asked += 1;
        let asked = self.chats.asked;
        let (step, wanted) = match which {
            None => (Step::Listing, ForChats::List(asked)),
            Some(which) => (Step::Opening, ForChats::Open(asked, which)),
        };
        self.chats.step = step;
        self.effects.push(Effect::Chats(wanted));
        true
    }

    /// The list is there, or cannot be.
    pub(crate) fn chats_found(&mut self, found: &ChatsFound) {
        if found.asked != self.chats.asked || !matches!(self.chats.step, Step::Listing) {
            return;
        }
        let now = chrono::Local::now().fixed_offset();
        self.chats.step = match &found.result {
            Ok(chats) => Step::Choosing(Panel::new(chats.clone(), found.project.as_str(), now)),
            Err(why) => {
                self.stays(why);
                Step::Here
            }
        };
    }

    /// The chat that was picked is open, or cannot be. One that was agreed
    /// to comes again when it would go somewhere else by now.
    pub(crate) fn another_ready(&mut self, asked: u64, ready: Result<Ready, String>) {
        if asked != self.chats.asked {
            return;
        }
        let ready = match ready {
            Ok(ready) => ready,
            Err(why) => {
                self.chats.step = Step::Here;
                self.stays(&why);
                return;
            }
        };
        let loses = self.chats.leaving.is_some() || self.chats.work.is_some();
        match self.chats.step {
            Step::Opening if loses => self.chats.step = Step::Leaving(ready),
            Step::Opening | Step::Going => self.goes_to(ready),
            _ => {}
        }
    }

    /// Changes to `ready`, once the person was asked where it goes.
    fn goes_to(&mut self, ready: Ready) {
        if ready.new_place.is_some() {
            self.chats.step = Step::Moving(ready);
        } else {
            self.goes();
        }
    }

    fn goes(&mut self) {
        self.chats.step = Step::Going;
        self.effects
            .push(Effect::Chats(ForChats::Go(self.chats.asked)));
    }

    fn stays(&mut self, why: &str) {
        self.flush_partial();
        let line = Line::plain("  ").with(Tone::Bad, "✗");
        self.say(vec![line.with(Tone::Plain, format!(" {why}"))]);
    }

    /// Gives a key to the change to another chat when it is the one to take
    /// it. Returns whether it did.
    pub(super) fn chats_key(&mut self, key: KeyEvent) -> bool {
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        let no = key.code == KeyCode::Esc
            || (control && matches!(key.code, KeyCode::Char('c' | 'd')))
            || (!control && matches!(key.code, KeyCode::Char('n' | 'N')));
        // An Enter that came in one read with other keys is the end of a
        // paste, and a paste chooses nothing.
        let enter = key.code == KeyCode::Enter;
        if enter && self.burst && self.chats.holds_the_box() {
            return true;
        }
        let yes = enter || (!control && matches!(key.code, KeyCode::Char('y' | 'Y')));
        match std::mem::take(&mut self.chats.step) {
            Step::Here => return false,
            // It is over in a moment, and there is no way back from it.
            Step::Going => self.chats.step = Step::Going,
            Step::Choosing(mut panel) => match panel.key(key) {
                Did::Stay => self.chats.step = Step::Choosing(panel),
                Did::Close => {}
                Did::Open(which) => {
                    self.chats.asked += 1;
                    self.chats.step = Step::Opening;
                    let open = ForChats::Open(self.chats.asked, which);
                    self.effects.push(Effect::Chats(open));
                }
            },
            step if no => {
                // Whatever is still answered to it comes too late.
                self.chats.asked += 1;
                if !matches!(step, Step::Listing) {
                    self.effects.push(Effect::Chats(ForChats::LetGo));
                }
            }
            Step::Leaving(ready) if yes => self.goes_to(ready),
            Step::Moving(_) if yes => self.goes(),
            step => self.chats.step = step,
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::super::tests::{press, printed, screen, shown, type_text};
    use super::*;
    use crate::session::note::{new_place, AnsweredBy, Sent};

    fn wants(screen: &mut Screen) -> Vec<ForChats> {
        let effects = screen.take_effects().into_iter();
        let wants = effects.filter_map(|effect| match effect {
            Effect::Chats(wants) => Some(wants),
            Effect::Submit(text) => panic!("{text} went to the chat"),
            _ => None,
        });
        wants.collect()
    }

    fn enters(screen: &mut Screen, text: &str) {
        type_text(screen, text, Instant::now());
        screen.key(press(KeyCode::Enter), Instant::now());
    }

    fn ready(elsewhere: bool) -> Ready {
        let host = Sent::Host("api.example.com".to_string());
        let answering = AnsweredBy::new("far", "a-model", host);
        Ready {
            name: "other".to_string(),
            new_place: new_place(&answering, None).filter(|_| elsewhere),
        }
    }

    fn text(screen: &Screen) -> String {
        shown(screen, Instant::now()).join("\n")
    }

    #[test]
    fn a_chat_with_nothing_to_lose_is_left_without_a_question() {
        let mut screen = screen();
        enters(&mut screen, "/new");
        assert_eq!(wants(&mut screen), [ForChats::Open(1, Another::New)]);
        screen.another_ready(1, Ok(ready(false)));
        assert_eq!(wants(&mut screen), [ForChats::Go(1)]);
        // From here on nothing stops it.
        screen.key(press(KeyCode::Esc), Instant::now());
        assert!(wants(&mut screen).is_empty());
        assert!(text(&screen).contains("this chat closes"));
    }

    #[test]
    fn what_would_be_lost_is_asked_about_first_and_then_the_new_place() {
        let mut screen = screen();
        screen.chats.leaving = Some(Leaving {
            questions: 1,
            ..Leaving::default()
        });
        enters(&mut screen, "/sessions other");
        let other = Another::Named("other".to_string());
        assert_eq!(wants(&mut screen), [ForChats::Open(1, other)]);
        screen.another_ready(1, Ok(ready(true)));
        assert!(text(&screen).contains("1 question"), "{}", text(&screen));
        assert!(text(&screen).contains("enter leaves this chat"));
        screen.key(press(KeyCode::Enter), Instant::now());
        assert!(wants(&mut screen).is_empty());
        assert!(text(&screen).contains("api.example.com"));
        screen.key(press(KeyCode::Enter), Instant::now());
        assert_eq!(wants(&mut screen), [ForChats::Go(1)]);
        // The place is another one by now, so it is asked about again.
        screen.another_ready(1, Ok(ready(true)));
        assert!(text(&screen).contains("api.example.com"));
    }

    #[test]
    fn a_no_lets_go_of_the_chat_and_what_comes_late_changes_nothing() {
        let mut screen = screen();
        enters(&mut screen, "/sessions other");
        screen.key(press(KeyCode::Esc), Instant::now());
        assert_eq!(wants(&mut screen).last(), Some(&ForChats::LetGo));
        screen.another_ready(1, Ok(ready(false)));
        assert!(wants(&mut screen).is_empty());
        type_text(&mut screen, "still here", Instant::now());
        assert_eq!(screen.composer.text(), "still here");
    }

    #[test]
    fn a_chat_that_cannot_be_had_leaves_the_person_where_they_are() {
        let mut screen = screen();
        enters(&mut screen, "/sessions other");
        let _ = wants(&mut screen);
        screen.another_ready(1, Err("'other' is open in another terminal.".to_string()));
        let said = printed(&screen.take_effects()).join("\n");
        assert!(said.contains("another terminal"), "{said}");
        assert!(!screen.holds_the_box());
    }

    #[test]
    fn what_comes_in_one_read_opens_nothing() {
        let mut screen = screen();
        enters(&mut screen, "/sessions");
        assert_eq!(wants(&mut screen), [ForChats::List(1)]);
        screen.chats_found(&ChatsFound {
            asked: 1,
            project: "app".to_string(),
            result: Ok(Vec::new()),
        });
        screen.burst = true;
        screen.key(press(KeyCode::Enter), Instant::now());
        assert!(wants(&mut screen).is_empty());
        screen.burst = false;
        screen.key(press(KeyCode::Enter), Instant::now());
        assert_eq!(wants(&mut screen), [ForChats::Open(2, Another::New)]);
    }
}
