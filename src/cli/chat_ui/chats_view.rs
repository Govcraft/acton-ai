//! The list of chats to change to, and what is asked before a change.
//!
//! It keeps no chat and opens none. It is given the
//! [list](crate::memory::ListChats) and answers a key with the chat the
//! person wants. What a question says is made from what the open chat would
//! [leave behind](Leaving) and from [where](NewPlace) the other one goes.

use std::collections::BTreeSet;

use chrono::{DateTime, FixedOffset, NaiveDateTime, Utc};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::back_view::{first_line, marked};
use super::chats::Another;
use super::text::{count, truncate, width, Line, Tone};
use crate::approval::make_safe;
use crate::memory::{FindByName, ListedChat, OpenIn, SessionSummary};
use crate::session::note::{NewPlace, Sent};
use crate::session::view::Leaving;

/// The most columns a chat's name takes in the list.
const NAME_COLUMNS: usize = 26;

/// What a key in the list asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Did {
    Stay,
    Close,
    Open(Another),
}

/// A row that the mark can be on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Choice<'a> {
    New,
    Chat(&'a ListedChat),
    /// The earlier versions of a chat, by its name, which are not shown.
    Earlier(&'a str, usize),
}

/// The open list.
#[derive(Debug)]
pub(crate) struct Panel {
    chats: Vec<ListedChat>,
    /// What the project is called.
    project: String,
    now: DateTime<FixedOffset>,
    /// What the person typed to find one.
    typed: String,
    at: usize,
    /// The chats whose earlier versions are shown.
    unfolded: BTreeSet<String>,
}

impl Panel {
    /// The list of `chats`, newest first. `now` says what is today.
    pub(crate) fn new(
        chats: Vec<ListedChat>,
        project: impl Into<String>,
        now: DateTime<FixedOffset>,
    ) -> Self {
        Self {
            chats,
            project: project.into(),
            now,
            typed: String::new(),
            at: 0,
            unfolded: BTreeSet::new(),
        }
    }

    fn choices(&self) -> Vec<Choice<'_>> {
        if !self.typed.is_empty() {
            let is_found = |chat: &&ListedChat| chat.is_found(&self.typed, FindByName::Yes);
            return self
                .chats
                .iter()
                .filter(is_found)
                .map(Choice::Chat)
                .collect();
        }
        let mut choices = vec![Choice::New];
        for chat in self.chats.iter().filter(|chat| chat.under.is_none()) {
            choices.push(Choice::Chat(chat));
            let name = chat.session.name.as_str();
            let earlier = self.chats.iter();
            let earlier = earlier.filter(|one| one.under.as_deref() == Some(name));
            if self.unfolded.contains(name) {
                choices.extend(earlier.map(Choice::Chat));
            } else if let many @ 1.. = earlier.count() {
                choices.push(Choice::Earlier(name, many));
            }
        }
        choices
    }

    /// The keys, for the input box to show.
    pub(crate) fn keys(&self) -> String {
        let choices = self.choices();
        let enter = match choices.get(self.at) {
            Some(Choice::New) => "enter starts one",
            Some(Choice::Chat(chat)) => match chat.open {
                OpenIn::Here => "you are in this one",
                OpenIn::Elsewhere => "open in another terminal, close it there first",
                _ => "enter opens it",
            },
            Some(Choice::Earlier(..)) => "enter shows them",
            None => "nothing has that in it",
        };
        if self.typed.is_empty() {
            format!("type to find · ↑↓ choose · {enter} · esc closes")
        } else {
            format!("{} · ↑↓ choose · {enter} · esc", self.typed)
        }
    }

    /// Text was pasted while the list is open.
    pub(crate) fn pasted(&mut self, text: &str) {
        self.typed.push_str(text.lines().next().unwrap_or_default());
        self.at = 0;
    }

    /// A key was pressed while the list is open.
    pub(crate) fn key(&mut self, key: KeyEvent) -> Did {
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        if control && matches!(key.code, KeyCode::Char('c' | 'd')) {
            return Did::Close;
        }
        let choices = self.choices();
        let last = choices.len().saturating_sub(1);
        match key.code {
            KeyCode::Up => self.at = self.at.saturating_sub(1),
            KeyCode::Down => self.at = (self.at + 1).min(last),
            KeyCode::Char('p') if control => self.at = self.at.saturating_sub(1),
            KeyCode::Char('n') if control => self.at = (self.at + 1).min(last),
            KeyCode::Home => self.at = 0,
            KeyCode::End => self.at = last,
            KeyCode::Esc if self.typed.is_empty() => return Did::Close,
            KeyCode::Esc => {
                self.typed.clear();
                self.at = 0;
            }
            KeyCode::Char('u') if control => {
                self.typed.clear();
                self.at = 0;
            }
            KeyCode::Backspace => {
                self.typed.pop();
                self.at = 0;
            }
            KeyCode::Enter | KeyCode::Right => match choices.get(self.at) {
                Some(Choice::Earlier(name, _)) => {
                    let name = (*name).to_string();
                    self.unfolded.insert(name);
                }
                Some(Choice::New) if key.code == KeyCode::Enter => return Did::Open(Another::New),
                Some(Choice::Chat(chat)) if key.code == KeyCode::Enter && can_open(chat) => {
                    return Did::Open(Another::Named(chat.session.name.clone()));
                }
                _ => {}
            },
            KeyCode::Char(c) if !control && !key.modifiers.contains(KeyModifiers::ALT) => {
                self.typed.push(c);
                self.at = 0;
            }
            _ => {}
        }
        Did::Stay
    }

    /// The list's rows, no more than `most` of them.
    pub(crate) fn rows(&self, room: usize, most: usize) -> Vec<Line> {
        if most == 0 {
            return Vec::new();
        }
        let choices = self.choices();
        let names = self.name_columns();
        let list = choices.iter().enumerate();
        let list: Vec<Line> = list
            .map(|(place, choice)| self.row(*choice, place == self.at, names, room))
            .collect();
        // The chat with the mark comes before anything around the list. As
        // the window gets lower the count of those that are left out goes
        // first, then the line on other projects, then the title.
        let (titled, others) = (most > 1, most > 2);
        let window = most - usize::from(titled) - usize::from(others);
        let counted = list.len() > window && window > 1;
        let shown = list.len().min(window - usize::from(counted));
        let from = (self.at + 1).saturating_sub(shown);
        let hidden = list.len() - shown;
        let mut rows = Vec::new();
        if titled {
            let title = format!("  Chats of {}", make_safe(&self.project));
            rows.push(Line::of(Tone::Strong, truncate(&title, room)));
        }
        rows.extend(list.into_iter().skip(from).take(shown));
        if counted {
            rows.push(Line::dim(format!("    … {} more", count(hidden as u64))));
        }
        if others {
            rows.push(elsewhere(room));
        }
        rows
    }

    /// How wide the names are.
    fn name_columns(&self) -> usize {
        let names = self.chats.iter().map(|chat| width(&called(&chat.session)));
        names.max().unwrap_or_default().clamp(10, NAME_COLUMNS)
    }

    fn row(&self, choice: Choice<'_>, chosen: bool, names: usize, room: usize) -> Line {
        let row = marked(chosen);
        let chat = match choice {
            Choice::New => return row.with(Tone::Plain, "a new chat"),
            Choice::Earlier(_, 1) => return row.with(Tone::Dim, "  1 earlier version of it →"),
            Choice::Earlier(_, many) => {
                return row.with(Tone::Dim, format!("  {many} earlier versions of it →"))
            }
            Choice::Chat(chat) => chat,
        };
        let session = &chat.session;
        let lead = if chat.under.is_some() { "  " } else { "" };
        let name = truncate(&format!("{lead}{}", called(session)), names);
        let gap = " ".repeat(names.saturating_sub(width(&name)) + 2);
        let when = if chat.open == OpenIn::Here {
            "now".to_string()
        } else {
            used(&session.last_active, &self.now)
        };
        let when = format!("{when:<7}");
        let note = noted(chat);
        let text_room = room.saturating_sub(4 + names + 2 + width(&when) + 2 + width(&note) + 2);
        let said = session.latest.as_deref().or(session.opening.as_deref());
        let said = truncate(&said.map(first_line).unwrap_or_default(), text_room);
        let far = " ".repeat(text_room.saturating_sub(width(&said)) + 2);
        let tone = match (chosen, can_open(chat)) {
            (_, false) => Tone::Dim,
            (true, true) => Tone::Strong,
            (false, true) => Tone::Plain,
        };
        row.with(tone, name)
            .with(Tone::Dim, format!("{gap}{when}  "))
            .with(tone, said)
            .with(Tone::Dim, format!("{far}{note}"))
            .fit(room)
    }

    /// The whole list as text, for a terminal that cannot show a panel.
    pub(crate) fn lines(&self, room: usize) -> Vec<Line> {
        let names = self.name_columns();
        let title = format!("  Chats of {}", make_safe(&self.project));
        let mut lines = vec![Line::of(Tone::Strong, truncate(&title, room))];
        let chats = self.chats.iter();
        lines.extend(chats.map(|chat| self.row(Choice::Chat(chat), false, names, room)));
        lines.push(elsewhere(room));
        lines
    }
}

fn elsewhere(room: usize) -> Line {
    let program = crate::cli::program_name();
    let said = format!("  Chats of other projects: {program} session list");
    Line::dim(truncate(&said, room))
}

const fn can_open(chat: &ListedChat) -> bool {
    !matches!(chat.open, OpenIn::Here | OpenIn::Elsewhere)
}

fn called(session: &SessionSummary) -> String {
    make_safe(session.title.as_deref().unwrap_or(&session.name)).replace('\n', " ")
}

fn noted(chat: &ListedChat) -> String {
    let messages = match chat.session.message_count {
        0 => "nothing said".to_string(),
        1 => "1 message".to_string(),
        many => format!("{} messages", count(many as u64)),
    };
    match chat.open {
        OpenIn::Here => "this chat".to_string(),
        OpenIn::Elsewhere => "open elsewhere".to_string(),
        _ if chat.session.project.is_none() => "no project".to_string(),
        _ => messages,
    }
}

/// When a chat was used, short. The store writes the time in UTC, with or
/// without saying so.
fn used(at: &str, now: &DateTime<FixedOffset>) -> String {
    let said = DateTime::parse_from_rfc3339(at).map(|at| at.with_timezone(&Utc));
    let plain = || NaiveDateTime::parse_from_str(at, "%Y-%m-%d %H:%M:%S").map(|at| at.and_utc());
    let Ok(at) = said.or_else(|_| plain()) else {
        return String::new();
    };
    let at = at.with_timezone(now.offset());
    let days = now
        .date_naive()
        .signed_duration_since(at.date_naive())
        .num_days();
    let form = match days {
        ..=0 => "%H:%M",
        1..=6 => "%a",
        _ if days < 300 => "%-d %b",
        _ => "%b %Y",
    };
    at.format(form).to_string()
}

/// What is asked before the chat `name` is left, when it has something to
/// lose. `work` is the command of the chat's own that is at work.
pub(crate) fn leaving_rows(
    name: &str,
    leaving: Option<&Leaving>,
    work: Option<&str>,
    room: usize,
) -> Vec<Line> {
    let name = make_safe(name);
    let nothing = Leaving::default();
    let leaving = leaving.unwrap_or(&nothing);
    let state = if leaving.turn.is_some() {
        "The model is still working."
    } else if leaving.command.is_some() || work.is_some() {
        "A command still runs."
    } else if !leaving.waiting.is_empty() {
        "Something still waits."
    } else if leaving.questions > 0 {
        "A question is still open."
    } else {
        "Nothing runs in it any more."
    };
    let mut rows = vec![Line::of(Tone::Strong, format!("  Leave {name}? {state}"))];
    let mut row = |what: String, then: String| {
        let line = Line::plain(format!("    {what:<17} ")).with(Tone::Dim, then);
        rows.extend(line.wrap_with_indent(room, 22));
    };
    if leaving.turn.is_some() {
        let then = "stops, and what it did so far is saved";
        row("the turn".to_string(), then.to_string());
    }
    for call in leaving.calls.iter() {
        let tool = truncate(&make_safe(&call.name), 17);
        let then = "is stopped. What it has done by then stays done";
        row(tool, then.to_string());
    }
    if let Some(command) = &leaving.command {
        let command = truncate(&format!("!{}", first_line(command)), 17);
        let then = "is stopped. What it has done by then stays done";
        row(command, then.to_string());
    }
    if let Some(work) = work {
        row(truncate(&first_line(work), 17), "is given up".to_string());
    }
    match leaving.questions {
        0 => {}
        1 => row(
            "1 question".to_string(),
            "gets no answer, and what it asks about is not done".to_string(),
        ),
        many => row(
            format!("{many} questions"),
            "get no answer, and what they ask about is not done".to_string(),
        ),
    }
    let (errands, messages): (Vec<_>, Vec<_>) =
        leaving.waiting.iter().partition(|waiting| waiting.errand);
    match messages.len() {
        0 => {}
        1 => row(
            "1 message".to_string(),
            "is not sent. ↑ in that chat brings it back".to_string(),
        ),
        many => row(
            format!("{many} messages"),
            "are not sent. ↑ in that chat brings them back".to_string(),
        ),
    }
    for errand in errands {
        let errand = truncate(&first_line(&errand.text), 17);
        row(errand, "is not run".to_string());
    }
    rows
}

/// What is asked before the chat `name` is opened, when its next message
/// would take it to somebody new.
pub(crate) fn place_rows(name: &str, place: &NewPlace, room: usize) -> Vec<Line> {
    let sentences = place_said(name, place);
    let tones = [Tone::Strong, Tone::Plain];
    let lines = sentences.into_iter().zip(tones);
    lines
        .flat_map(|(said, tone)| Line::of(tone, format!("  {said}")).wrap_with_indent(room, 2))
        .collect()
}

/// The same in two sentences: where the chat was, or what it was on that is
/// gone, and where it would go.
pub(crate) fn place_said(name: &str, place: &NewPlace) -> [String; 2] {
    let name = make_safe(name);
    let was = match (&place.last, &place.known) {
        _ if place.instead_of.is_some() => format!(
            "{name} was on '{}', which is not there any more.",
            make_safe(place.instead_of.as_deref().unwrap_or_default())
        ),
        (Some(last), _) => format!("{name} was last answered {}.", place_by(last)),
        // Something was kept in it since that does not say where it went.
        (None, Some(known)) => format!(
            "{name} was answered {}, as far as it says.",
            place_by(known)
        ),
        (None, None) => format!("{name} does not say where it was answered last."),
    };
    let goes = format!(
        "It would now go to {}, all of it, with your next message.",
        who_answers(place)
    );
    [was, goes]
}

/// Where the chat would go, and to which model.
pub(crate) fn who_answers(place: &NewPlace) -> String {
    let to = &place.answering;
    format!("{} ({})", place_in_words(&to.place), make_safe(&to.model))
}

/// By whom, or where, something was answered.
fn place_by(place: &Sent) -> String {
    match place {
        Sent::Here | Sent::BuiltIn => "on this machine".to_string(),
        other => format!("by {}", place_in_words(other)),
    }
}

fn place_in_words(place: &Sent) -> String {
    match place {
        Sent::Here | Sent::BuiltIn => "this machine".to_string(),
        Sent::Host(host) => make_safe(host),
        Sent::ChatGptPlan => "OpenAI, on your ChatGPT plan".to_string(),
        Sent::Unknown => "a place that is not known".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::Waiting;
    use crate::session::note::AnsweredBy;
    use crate::session::row::RowId;
    use crate::types::ConversationId;

    fn listed(name: &str, latest: &str, open: OpenIn) -> ListedChat {
        let session = serde_json::json!({
            "name": name,
            "conversation_id": ConversationId::new().to_string(),
            "project": "/work/app",
            "created_at": "2026-12-20 10:00:00",
            "last_active": "2026-12-26 20:32:00",
            "message_count": 12,
            "latest": latest,
        });
        ListedChat {
            session: serde_json::from_value(session).expect("a summary"),
            under: None,
            open,
        }
    }

    fn panel() -> Panel {
        let mut earlier = listed("app-before-1432", "make one", OpenIn::Nowhere);
        earlier.under = Some("app-2".to_string());
        let mut loose = listed("main", "what is this?", OpenIn::Nowhere);
        loose.session.project = None;
        let chats = vec![
            listed("app", "hello", OpenIn::Here),
            listed("app-2", "now add a flag", OpenIn::Nowhere),
            earlier,
            listed("release", "why does it fail?", OpenIn::Elsewhere),
            loose,
        ];
        let now = DateTime::parse_from_rfc3339("2026-12-26T18:00:00-06:00").expect("a time");
        Panel::new(chats, "app", now)
    }

    fn shown(panel: &Panel) -> Vec<String> {
        panel.rows(80, 20).iter().map(Line::text).collect()
    }

    fn press(panel: &mut Panel, code: KeyCode) -> Did {
        panel.key(KeyEvent::new(code, KeyModifiers::NONE))
    }

    #[test]
    fn the_list_says_which_chat_is_which() {
        let rows = shown(&panel());
        assert!(rows[0].contains("Chats of app"), "{rows:#?}");
        assert!(rows[1].contains("› a new chat"), "{rows:#?}");
        assert!(rows[2].contains("now") && rows[2].ends_with("this chat"));
        // The store says the time in UTC, and the person is six hours behind.
        assert!(rows[3].contains("14:32") && rows[3].ends_with("12 messages"));
        assert!(rows[4].contains("1 earlier version"), "{rows:#?}");
        assert!(rows[5].ends_with("open elsewhere"), "{rows:#?}");
        assert!(rows[6].ends_with("no project"), "{rows:#?}");
        assert!(rows[7].contains("session list"), "{rows:#?}");
    }

    #[test]
    fn only_a_chat_that_can_be_had_is_opened() {
        let mut panel = panel();
        let mut opened = Vec::new();
        for _ in 0..8 {
            match press(&mut panel, KeyCode::Enter) {
                Did::Open(which) => opened.push(which),
                did => assert_eq!(did, Did::Stay),
            }
            press(&mut panel, KeyCode::Down);
        }
        opened.dedup();
        let named = |name: &str| Another::Named(name.to_string());
        // The earlier version is there once Enter has shown it, and the mark
        // had moved past it by then.
        assert_eq!(opened, [Another::New, named("app-2"), named("main")]);
        assert!(shown(&panel).iter().any(|row| row.contains("app-before")));
    }

    #[test]
    fn typing_finds_a_chat_by_its_name_or_what_was_asked() {
        let mut panel = panel();
        for c in "Flag ADD".chars() {
            assert_eq!(press(&mut panel, KeyCode::Char(c)), Did::Stay);
        }
        assert_eq!(shown(&panel).len(), 3, "{:#?}", shown(&panel));
        let found = Another::Named("app-2".to_string());
        assert_eq!(press(&mut panel, KeyCode::Enter), Did::Open(found));
        press(&mut panel, KeyCode::Char('x'));
        assert!(panel.keys().contains("nothing"));
        assert_eq!(press(&mut panel, KeyCode::Enter), Did::Stay);
        assert_eq!(press(&mut panel, KeyCode::Esc), Did::Stay);
        press(&mut panel, KeyCode::Char('x'));
        let clears = KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL);
        assert_eq!(panel.key(clears), Did::Stay);
        assert!(panel.typed.is_empty());
        assert_eq!(press(&mut panel, KeyCode::Esc), Did::Close);
    }

    #[test]
    fn a_long_list_keeps_the_mark_in_view() {
        let chats = (0..40).map(|n| listed(&format!("chat-{n}"), "hi", OpenIn::Nowhere));
        let mut panel = panel();
        panel.chats = chats.collect();
        for _ in 0..30 {
            press(&mut panel, KeyCode::Down);
        }
        let rows: Vec<String> = panel.rows(80, 10).iter().map(Line::text).collect();
        assert_eq!(rows.len(), 10);
        assert!(
            rows.iter().any(|row| row.contains("› chat-29")),
            "{rows:#?}"
        );
        // Also where there is room for little else.
        for most in 1..10 {
            let rows: Vec<String> = panel.rows(80, most).iter().map(Line::text).collect();
            assert_eq!(rows.len(), most, "{rows:#?}");
            let marked = rows.iter().any(|row| row.contains("› chat-29"));
            assert!(marked, "{most}: {rows:#?}");
        }
        assert!(panel.rows(80, 0).is_empty());
    }

    #[test]
    fn a_time_is_as_short_as_it_can_be() {
        let now = DateTime::parse_from_rfc3339("2026-12-27T08:00:00-06:00").expect("a time");
        for (at, short) in [
            ("2026-12-27T13:30:00Z", "07:30"),
            ("2026-12-27 05:59:00", "Sat"),
            ("2026-05-03 12:00:00", "3 May"),
            ("2024-05-03 12:00:00", "May 2024"),
            ("some day", ""),
        ] {
            assert_eq!(used(at, &now), short, "{at}");
        }
    }

    #[test]
    fn the_question_about_leaving_names_what_would_be_lost() {
        let mut errand = Waiting::new(RowId::new(), "/case keep");
        errand.errand = true;
        let leaving = Leaving {
            command: Some("make all".into()),
            questions: 1,
            waiting: vec![Waiting::new(RowId::new(), "and then"), errand].into(),
            ..Leaving::default()
        };
        let rows = leaving_rows("app", Some(&leaving), None, 80);
        let said: Vec<String> = rows.iter().map(Line::text).collect();
        let said = said.join("\n");
        for wanted in [
            "Leave app? A command still runs.",
            "!make all",
            "stays done",
            "1 question",
            "1 message",
            "/case keep",
        ] {
            assert!(said.contains(wanted), "{wanted}: {said}");
        }
        let over = leaving_rows("app", None, None, 80);
        assert!(over[0].text().contains("Nothing runs"));
    }

    #[test]
    fn the_question_about_a_new_place_names_both() {
        let host = Sent::Host("api.example.com".to_string());
        let answering = AnsweredBy::new("far", "a-model", host);
        let place = crate::session::note::new_place(&answering, Some(&Sent::Here)).expect("new");
        let [was, goes] = place_said("release", &place);
        assert_eq!(was, "release was last answered on this machine.");
        assert!(goes.contains("api.example.com (a-model)"), "{goes}");

        let mut place = place;
        place.last = None;
        let [was, _] = place_said("release", &place);
        assert_eq!(
            was,
            "release was answered on this machine, as far as it says."
        );
    }
}
