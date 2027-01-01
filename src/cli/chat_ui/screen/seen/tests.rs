//! The screen in front of the rules the library runs a chat by. The actors
//! that stand between the two in a real chat are left out.

use super::super::tests::{press, printed, screen, shown, status, type_text};
use super::super::Effect;
use super::*;
use crate::cli::chat_ui::clipboard::tests::copied;
use crate::cli::settings::keeper::Outcome as Refusal;
use crate::clock::EventTime;
use crate::input::Goes;
use crate::session::note::Returned;
use crate::session::row::{Command, Printed, Question};
use crate::session::rules::{Effect as Does, Event, Outcome, Rules};
use crossterm::event::KeyCode;
use serde_json::json;

/// A person at the screen of a chat.
pub(in crate::cli::chat_ui::screen) struct Sitting {
    pub screen: Screen,
    rules: Rules,
    now: Instant,
    /// Whether the disk is full.
    full: bool,
}

fn at() -> EventTime {
    EventTime::wall_clock()
}

impl Sitting {
    pub fn new() -> Self {
        Self::with(&Arc::default())
    }

    fn with(rows: &Arc<[Row]>) -> Self {
        Self {
            screen: screen().knowing(rows),
            rules: Rules::new(Arc::clone(rows)),
            now: Instant::now(),
            full: false,
        }
    }

    /// Writes `text`, presses Enter, and returns what is printed.
    pub fn enter(&mut self, text: &str) -> Vec<String> {
        type_text(&mut self.screen, text, self.now);
        self.press(KeyCode::Enter)
    }

    /// Presses a key, and returns what is printed.
    pub fn press(&mut self, code: KeyCode) -> Vec<String> {
        self.screen.key(press(code), self.now);
        self.goes_on()
    }

    fn apply(&mut self, event: Event) -> Vec<String> {
        self.happens(event);
        self.goes_on()
    }

    /// Tells the chat, and saves what it wants saved.
    fn happens(&mut self, event: Event) {
        let mut effects = self.rules.apply(event);
        while let Some(effect) = effects.pop() {
            let Does::Save { row } = effect else {
                continue;
            };
            let at = at();
            let saved = if self.full {
                let why = "the disk is full".into();
                Event::NotSaved { row, why, at }
            } else {
                Event::Saved { row, at }
            };
            effects.extend(self.rules.apply(saved));
        }
    }

    /// Carries what the screen asks for to the chat, and shows it the chat.
    fn goes_on(&mut self) -> Vec<String> {
        let mut effects = self.screen.take_effects();
        let mut copied = Vec::new();
        for effect in &effects {
            let event = match effect {
                Effect::Attach(pictures) => {
                    copied.clone_from(pictures);
                    continue;
                }
                Effect::Submit(text) if text.starts_with('/') => Event::ErrandSent {
                    row: RowId::new(),
                    text: text.as_str().into(),
                    alone: false,
                    at: at(),
                },
                Effect::Submit(text) => Event::Submitted {
                    row: RowId::new(),
                    said: Question::new(text.as_str()).with_images(std::mem::take(&mut copied)),
                    goes: Goes::AtTheNextPause,
                    at: at(),
                },
                Effect::TakeBack(row) => Event::TakenBack { row: row.clone() },
                Effect::SendNext => Event::NextSent { at: at() },
                Effect::Hold => Event::Held,
                Effect::Interrupt => match self.screen.stoppable() {
                    Some(row) => Event::StopRequested { row: row.clone() },
                    None => continue,
                },
                _ => continue,
            };
            if matches!(effect, Effect::Submit(_)) {
                self.screen.arrived();
            }
            self.happens(event);
        }
        self.look();
        effects.extend(self.screen.take_effects());
        printed(&effects)
    }

    fn look(&mut self) -> Vec<Happened> {
        let mut did = Vec::new();
        let mut latest = Latest {
            view: self.rules.view(),
            ..Latest::default()
        };
        self.screen.seen(&mut latest, self.now, &mut did);
        did
    }

    fn turn(&self) -> TurnId {
        self.rules.view().turn.expect("a turn runs").turn
    }

    /// The model takes in what was written meanwhile.
    fn hands_in(&mut self) -> Vec<String> {
        let turn = self.turn();
        let rows = self.rules.hand_in(&turn);
        let rows = rows.into_iter().map(|one| one.id).collect();
        self.apply(Event::WentIn { turn, rows })
    }

    pub fn writes(&mut self, text: &str) -> Vec<String> {
        let turn = self.turn();
        let text = text.to_string();
        self.apply(Event::Wrote { turn, text })
    }

    fn calls(&mut self, call: &str) -> Vec<String> {
        let started = Event::ToolStarted {
            turn: self.turn(),
            call: call.to_string(),
            name: "bash".to_string(),
            arguments: json!({ "command": "ls" }),
        };
        self.apply(started)
    }

    pub fn ends(&mut self, outcome: Outcome) -> Vec<String> {
        let turn = self.turn();
        let ended = Event::TurnEnded {
            turn: turn.clone(),
            outcome,
            at: at(),
        };
        let mut lines = self.apply(ended);
        lines.extend(self.apply(Event::TurnSettled { turn }));
        lines
    }

    fn command_ends(&mut self) {
        let running = self.rules.view().command.expect("a command runs");
        let ran = Command::new(&*running.command, Printed::default(), done());
        let row = running.row;
        self.happens(Event::CommandEnded { row, ran, at: at() });
    }

    pub fn errand_ends(&mut self) -> Vec<String> {
        let row = self.rules.view().errand.expect("one is at hand").row;
        self.apply(Event::ErrandOver { row, at: at() })
    }

    pub fn shows(&self, text: &str) -> bool {
        let rows = shown(&self.screen, self.now);
        rows.iter().any(|row| row.contains(text))
    }
}

fn done() -> Ending {
    Ending::Exited(Some(0))
}

#[test]
fn a_wait_near_a_cap_shows_until_the_request_goes_out() {
    let mut chat = Sitting::new();
    chat.enter("go on");
    let own = chat.turn();
    let waits = |chat: &mut Sitting, by: &TurnId| {
        let (turn, by) = (chat.turn(), by.clone());
        chat.apply(Event::WaitsForRoom { turn, by });
    };

    waits(&mut chat, &own);
    assert!(chat.shows("Waits for other requests to finish"));
    // Why is left out where there is little room, and how to stop it stays.
    assert!(chat.shows("finish 0s · esc to stop"));
    chat.apply(Event::WaitForRoomOver { by: own });
    assert!(!chat.shows("Waits for"));
    assert!(chat.shows("Waiting for the model"));

    chat.calls("one");
    let agents = [TurnId::new(), TurnId::new()];
    waits(&mut chat, &agents[0]);
    assert!(chat.shows("Running bash"));
    assert!(chat.shows("1 agent waits for other requests"));
    waits(&mut chat, &agents[1]);
    assert!(chat.shows("2 agents wait for other requests"));

    chat.press(KeyCode::Esc);
    assert!(chat.shows("Stopping"));
}

#[test]
fn enter_sends_the_message_and_shows_it_above() {
    let mut chat = Sitting::new();
    type_text(&mut chat.screen, "fix the median", chat.now);
    chat.screen.key(press(KeyCode::Enter), chat.now);
    let effects = chat.screen.take_effects();
    let text = "fix the median".to_string();
    assert_eq!(
        effects,
        [Effect::Remember(text.clone()), Effect::Submit(text)]
    );

    assert_eq!(Sitting::new().enter("fix it"), ["› fix it"]);
}

#[test]
fn a_message_entered_while_busy_waits_its_turn() {
    let mut chat = Sitting::new();
    chat.enter("first");
    // A command is the chat's, so the running turn cannot take it in.
    assert!(chat.enter("!git status").is_empty());
    assert!(chat.shows("queued · sends when this is done"));
    assert!(chat.shows("  │ !git status"));

    chat.writes("Done.");
    let lines = chat.ends(Outcome::answered("Done."));
    assert_eq!(lines.last().map(String::as_str), Some("! git status"));
    assert!(!chat.shows("queued"));
}

#[test]
fn a_running_turn_takes_messages_in_and_they_are_shown_there() {
    let mut chat = Sitting::new();
    chat.enter("first");
    // What is still being written stays below until its row is full.
    assert!(chat.writes("Let me").is_empty());
    assert!(chat.writes(" see.").is_empty());
    assert!(chat.shows("● Let me see."));
    assert!(
        chat.enter("use tabs").is_empty(),
        "not shown until it is in"
    );
    assert!(chat.shows("queued · goes in at the next step"));

    let lines = chat.hands_in();
    let lines: Vec<&str> = lines.iter().map(|line| line.trim_end()).collect();
    assert_eq!(lines, ["", "● Let me see.", "", "› use tabs"]);
    assert!(!chat.shows("queued"));
    let lines = chat.ends(Outcome::answered("Let me see."));
    assert!(!lines.iter().any(|line| line.contains("use tabs")));
}

#[test]
fn a_failed_turn_holds_the_queue_until_the_person_lets_it_go() {
    let mut chat = Sitting::new();
    chat.enter("first");
    chat.enter("second");
    chat.enter("third");
    chat.ends(Outcome::failed("the provider is down"));
    assert!(chat.shows("the last turn failed"));
    assert!(chat.shows("  │ second"));

    // Enter on the empty box sends the next one. The rest follow when that
    // turn works.
    assert_eq!(chat.press(KeyCode::Enter).last().unwrap(), "› second");
    assert!(chat.shows("  │ third"));
    let lines = chat.ends(Outcome::answered("Yes."));
    assert_eq!(lines.last().unwrap(), "› third");
}

/// The chat holds what waited for a move it cannot make, and so does the
/// screen when it hears of it.
#[test]
fn what_the_chat_and_the_screen_both_hold_is_said_once_and_goes_with_one_enter() {
    let mut chat = Sitting::new();
    chat.enter("one");
    chat.apply(Event::Choosing);
    chat.enter("two");
    chat.enter("three");
    chat.apply(Event::Chosen {
        holds: true,
        at: at(),
    });
    let refused = Refusal::NotMoved("This chat did not take it: it is gone.".to_string());
    chat.screen.settings_outcome(&refused);
    let said = chat.goes_on();
    let told = said.iter().filter(|line| line.contains("did not take it"));
    assert_eq!(told.count(), 1, "{said:#?}");
    chat.ends(Outcome::answered("Yes."));

    let rows = shown(&chat.screen, chat.now);
    let held = rows.iter().filter(|row| row.contains("not sent"));
    assert_eq!(held.count(), 1, "{rows:#?}");
    assert!(chat.shows("not sent, the chat is on"));
    assert_eq!(chat.press(KeyCode::Enter).last().unwrap(), "› two");
    let lines = chat.ends(Outcome::answered("Yes."));
    assert_eq!(lines.last().unwrap(), "› three");
    assert!(chat.rules.view().queue.is_empty());
}

#[test]
fn a_message_taken_back_is_not_left_in_the_box_when_it_went_all_the_same() {
    let mut chat = Sitting::new();
    chat.enter("first");
    chat.enter("secnd");
    chat.press(KeyCode::Up);
    assert!(chat.shows("› secnd") && !chat.shows("queued"));
    chat.press(KeyCode::Char('x'));
    let lines = chat.ends(Outcome::answered("Yes."));
    assert!(!lines.iter().any(|line| line.contains("secnd")));

    // The turn takes it in just as the person asks for it.
    let mut chat = Sitting::new();
    chat.enter("first");
    chat.enter("second");
    chat.screen.key(press(KeyCode::Up), chat.now);
    chat.screen.take_effects();
    assert_eq!(chat.hands_in().last().unwrap(), "› second");
    assert!(chat.shows("› Say something"), "the box is empty");
}

#[test]
fn what_is_said_of_a_messages_pictures_goes_under_it() {
    let mut chat = Sitting::new();
    chat.enter("first");
    let row = RowId::new();
    let text = "see @b.png";
    let about = vec![Line::dim("  b.png was not sent")];
    chat.screen
        .about_pictures(row.clone(), text.into(), about.clone());
    let lines = chat.apply(Event::Submitted {
        row,
        said: Question::new(text),
        goes: Goes::AtTheNextPause,
        at: at(),
    });
    assert!(lines.is_empty(), "it waits: {lines:?}");
    let lines = chat.hands_in();
    assert_eq!(
        lines[lines.len() - 3..],
        ["› see @b.png", "", "  b.png was not sent"]
    );

    // Nothing is left to say of one the chat did not take.
    let row = RowId::new();
    chat.screen.about_pictures(row.clone(), text.into(), about);
    let why = vec![Line::plain("  Not sent.")];
    let copied = vec![copied("copied picture").image];
    chat.screen.not_taken(Some(&row), why, copied, chat.now);
    assert!(chat.screen.chat.pictures.is_empty());
    assert!(
        chat.shows("  + copied picture"),
        "the picture is not lost with it"
    );
}

#[test]
fn a_copied_picture_waits_with_its_message_and_comes_back_with_it() {
    let row = "  + copied picture · 300 B   ctrl+z takes it out";
    let sitting = || {
        let mut chat = Sitting::new();
        chat.enter("first");
        chat.screen
            .copied_read(&Ok(copied("copied picture")), chat.now);
        chat.enter("second");
        assert!(chat.shows("│ second + a picture"));
        assert!(!chat.shows("ctrl+z"));
        chat
    };
    let mut chat = sitting();
    chat.press(KeyCode::Up);
    assert!(chat.shows("› second") && chat.shows(row) && !chat.shows("queued"));
    chat.press(KeyCode::Enter);
    assert!(chat.shows("│ second + a picture"));
    let lines = chat.hands_in();
    assert_eq!(
        lines[lines.len() - 2..],
        ["› second", "  + copied picture"],
        "{lines:?}"
    );

    // It went just as the person asked for it back.
    let mut chat = sitting();
    chat.screen.key(press(KeyCode::Up), chat.now);
    assert!(chat.shows(row));
    chat.screen.take_effects();
    chat.hands_in();
    assert!(!chat.shows("ctrl+z"), "it is not sent twice");
}

#[test]
fn what_takes_its_time_to_reach_the_chat_is_shown_on_its_way() {
    let mut chat = Sitting::new();
    type_text(&mut chat.screen, "see @huge.png ", chat.now);
    chat.screen.key(press(KeyCode::Enter), chat.now);
    assert!(
        !chat.shows("see @huge.png"),
        "it nearly always takes no time"
    );
    chat.now += super::super::ON_ITS_WAY;
    assert!(chat.screen.tick(chat.now) && chat.shows("see @huge.png"));
    chat.screen.arrived();
    assert!(!chat.shows("see @huge.png"));
}

#[test]
fn a_command_is_over_once_the_last_of_its_output_is_drawn() {
    let mut chat = Sitting::new();
    assert_eq!(chat.enter("!ls"), ["! ls"]);
    assert!(chat.screen.takes_output());
    chat.screen.command_began("ls", chat.now);
    chat.enter("and now?");

    // The chat says that it is over before the last line is here.
    chat.command_ends();
    assert!(chat.goes_on().is_empty());
    chat.screen
        .command_printed(vec![Line::plain("a.txt")], None);
    chat.screen
        .output_ended(&done(), Shared::default(), chat.now);
    let lines = chat.goes_on();
    assert_eq!(lines[0], "  a.txt");
    assert!(lines[1].contains("done"));
    assert_eq!(lines.last().unwrap(), "› and now?");
    assert!(!chat.screen.takes_output());
}

#[test]
fn a_command_that_is_seen_only_once_it_is_over_is_drawn_whole() {
    let mut chat = Sitting::new();
    let submitted = Event::Submitted {
        row: RowId::new(),
        said: Question::new("!ls"),
        goes: Goes::AfterTheTurn,
        at: at(),
    };
    let _ = chat.rules.apply(submitted);
    chat.command_ends();
    assert_eq!(chat.goes_on(), ["! ls"]);
    chat.screen
        .output_ended(&done(), Shared::default(), chat.now);
    assert_eq!(chat.goes_on().len(), 1, "how it went, and no second mark");
    assert!(!chat.screen.takes_output());
}

#[test]
fn an_opened_chat_is_not_drawn_again_and_a_cleared_one_is_forgotten() {
    let rows: Arc<[Row]> = Arc::from(vec![
        Row::named(RowId::new(), What::Question(Question::new("before"))),
        Row::named(RowId::new(), What::Answer(Answer::complete("Yes.").into())),
    ]);
    let mut chat = Sitting::with(&rows);
    assert!(chat.goes_on().is_empty());
    assert_eq!(chat.enter("now"), ["› now"]);
    chat.ends(Outcome::answered("Yes."));
    chat.enter("/clear");
    let _ = chat.rules.apply(Event::ClearRequested);
    chat.errand_ends();
    assert!(chat.screen.chat.rows.is_empty());
}

#[test]
fn a_turn_that_is_seen_only_once_it_is_over_is_drawn_whole() {
    let mut chat = Sitting::new();
    let _ = chat.rules.apply(Event::Submitted {
        row: RowId::new(),
        said: Question::new("hi"),
        goes: Goes::AtTheNextPause,
        at: at(),
    });
    let turn = chat.turn();
    let _ = chat.rules.apply(Event::TurnEnded {
        turn,
        outcome: Outcome::answered("Hello."),
        at: at(),
    });
    let view = chat.rules.view();
    let over = Over {
        row: view.rows.last().expect("the answer").id.clone(),
        failure: Vec::new(),
        used: Some((1_200, 30)),
        incomplete: false,
        brief: None,
        spend: Spends::default(),
        plans: Plans::new(),
        setup: None,
        notes: vec![Line::dim("  a note")],
        sources: Vec::new(),
    };
    let said = vec![Line::dim("  said first")];
    let mut latest = Latest {
        view,
        said,
        over: Some(over),
    };
    let mut did = Vec::new();
    assert!(chat.screen.seen(&mut latest, chat.now, &mut did));
    let lines = printed(&chat.screen.take_effects());
    let at = |what: &str| {
        let at = lines.iter().position(|line| line.contains(what));
        at.unwrap_or_else(|| panic!("no {what}: {lines:?}"))
    };
    assert!(at("› hi") < at("said first"));
    assert!(at("said first") < at("● Hello."));
    assert!(at("● Hello.") < at("a note"));
    assert!(at("1.2k") < at("a note"), "{lines:?}");
    let whole = [Happened::TurnBegan, Happened::TurnEnded(Ended::Completed)];
    assert_eq!(did, whole);
    assert!(chat.goes_on().is_empty(), "each thing is drawn once");
}

#[test]
fn a_command_of_the_chats_own_is_over_before_what_comes_after_it() {
    let mut chat = Sitting::new();
    let _ = chat.rules.apply(Event::ErrandSent {
        row: RowId::new(),
        text: "/again".into(),
        alone: false,
        at: at(),
    });
    let did = chat.look();
    assert!(matches!(&did[..], [Happened::ErrandBegan { text, .. }] if &**text == "/again"));
    chat.screen.work_began();
    chat.enter("next");
    let row = chat.rules.view().errand.expect("at hand").row;
    let _ = chat.rules.apply(Event::ErrandOver { row, at: at() });
    assert_eq!(
        chat.look(),
        [Happened::ErrandOver(false), Happened::TurnBegan]
    );
}

#[test]
fn what_is_not_saved_is_said_for_as_long_as_it_is_not() {
    let mut chat = Sitting::new();
    chat.full = true;
    chat.enter("first");
    chat.ends(Outcome::answered("Yes."));
    assert!(chat.shows("Not saved yet: the disk is full"));
    chat.enter("second");
    assert!(chat.shows("Not saved yet"));
    chat.full = false;
    chat.ends(Outcome::answered("Yes."));
    assert!(!chat.shows("Not saved yet"));
}

#[test]
fn what_a_turn_goes_without_is_said_once() {
    let mut chat = Sitting::new();
    chat.enter("first");
    let without = vec![
        Without::MemoryNews("no answer".into()),
        Without::Record("no room".into()),
    ];
    let turn = chat.turn();
    let prepared = Event::Prepared {
        turn: turn.clone(),
        memory: None,
        skills: None,
        reports: None,
        without,
    };
    // Until its request is out, the chat may still tell of the turn before.
    assert!(chat.apply(prepared).is_empty());
    let lines = chat.apply(Event::RoundStarted {
        turn,
        starts_over: false,
    });
    let said = "  Memory could not be checked for changes: no answer";
    assert_eq!(lines.iter().filter(|line| *line == said).count(), 1);
    assert!(!lines.iter().any(|line| line.contains("no room")));
    let lines = chat.ends(Outcome::answered("Yes."));
    assert!(!lines.iter().any(|line| line == said));
}

#[test]
fn a_question_leaves_the_screen_when_the_chat_does_not_ask_it_any_more() {
    let mut chat = Sitting::new();
    chat.enter("first");
    chat.calls("c1");
    let turn = chat.turn();
    let call = super::super::tests::asked_call(7, "bash", turn);
    let _ = chat.rules.apply(Event::CallAsked(call));
    assert_eq!(chat.look(), [Happened::Asked(7)]);
    assert!(chat.screen.is_asking() && chat.shows("Allow bash"));
    assert!(chat.look().is_empty(), "it is asked once");
    chat.apply(Event::CallLetGo { ticket: 7 });
    assert!(!chat.screen.is_asking());
}

#[test]
fn a_proposed_setting_is_asked_once_and_leaves_with_the_chats_question() {
    let mut chat = Sitting::new();
    chat.enter("first");
    let proposal = super::super::tests::proposal(true);
    let _ = chat.rules.apply(Event::SettingAsked(proposal.clone()));
    let [Happened::Asked(first)] = chat.look()[..] else {
        panic!("it is asked");
    };
    assert!(chat.screen.is_asking() && chat.shows("Change temperature?"));
    assert!(chat.look().is_empty(), "it is asked once");
    chat.apply(Event::SettingLetGo { id: proposal.id });
    assert!(!chat.screen.is_asking());

    // The next one is another question.
    let next = super::super::tests::proposal(false);
    let _ = chat.rules.apply(Event::SettingAsked(next));
    assert!(matches!(chat.look()[..], [Happened::Asked(ticket)] if ticket != first));
}

#[test]
fn a_turn_that_stops_says_which_tool_it_waits_for() {
    let mut chat = Sitting::new();
    chat.enter("first");
    chat.calls("c1");
    chat.press(KeyCode::Esc);
    let row = status(&chat.screen, chat.now);
    assert!(chat.rules.view().turn.expect("it runs").step == Step::Stopping);
    assert!(chat.shows("Stopping · waiting for bash to end"), "{row}");
    let ended = Event::ToolEnded {
        turn: chat.turn(),
        call: "c1".to_string(),
        returned: Returned::new(false, "stopped"),
        refused: None,
    };
    chat.apply(ended);
    assert!(!chat.shows("waiting for bash"));
}
