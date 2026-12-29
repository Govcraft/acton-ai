//! `/settings` on the chat screen.
//!
//! Two things are drawn here. The panel is the list a person moves through
//! with the arrow keys: every setting, its value and where it came from,
//! and under a chosen one the values it takes. It lives in the rows the
//! screen keeps at the bottom and leaves nothing behind when it closes.
//! The lines are what does stay, in the scrollback: that a setting
//! changed, why one did not, and what a change that loosens safety means
//! before the person confirms it.
//!
//! Nothing here changes a setting. A key that chooses a value produces a
//! [`Ask`] for the screen to send to the settings keeper.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::setup::size;
use super::text::{truncate, width, Line, Tone};
use crate::cli::settings::keeper::{
    Change, ChangeId, Changed, FileNews, FromTheFile, Outcome, Pending,
};
use crate::cli::settings::{tilde, Entry, Group, Id, Keep, Kind, Sheet, When};
use crate::clock::EventTime;
use crate::config::{model_name, ConfigFileInvalid};
use crate::facade::ProviderModels;
use crate::providers::{ProviderInfo, ProviderLocation};

/// Something for the settings keeper.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Ask {
    /// The settings as they stand, to show the panel. `open` names the
    /// setting to go straight to.
    Look {
        open: Option<String>,
    },
    Change(Change),
    Confirm(ChangeId),
    Withdraw(ChangeId),
    /// The models each provider's service has, for the list of providers
    /// that is open. The provider registry answers this one.
    Models,
}

/// What `/settings ...` asked for.
///
/// `/settings` alone opens the panel, `/settings NAME` opens it at one
/// setting, and `/settings NAME VALUE` changes one. `--session` keeps the
/// change to this session and `--save` writes it to the configuration
/// file. With neither, the keeper decides: see `Sheet::keeps`.
pub(crate) fn parse(arguments: &str) -> Ask {
    let mut keep = None;
    let mut words = Vec::new();
    for word in arguments.split_whitespace() {
        match word {
            "--save" | "-s" => keep = Some(Keep::Saved),
            "--session" => keep = Some(Keep::ThisChat),
            other => words.push(other),
        }
    }
    match words.as_slice() {
        [] => Ask::Look { open: None },
        [named] => Ask::Look {
            open: Some((*named).to_string()),
        },
        // A name of two words, such as `reasoning effort high`, reads as
        // well as one: the last word is the value.
        [named @ .., value] => Ask::Change(Change {
            named: named.join(" "),
            value: (*value).to_string(),
            keep,
        }),
    }
}

/// The start of the command that changes a setting whose value is typed:
/// a number or a name. `None` for one that is chosen from a list.
pub(crate) fn typed(entry: &Entry) -> Option<String> {
    match entry.kind {
        Kind::Choice(_) | Kind::Fixed(_) => None,
        _ => Some(format!("/settings {} ", entry.word)),
    }
}

/// What a setting is and what it takes, for someone about to type a value.
pub(crate) fn about_lines(entry: &Entry) -> Vec<Line> {
    let saving = match entry.when {
        When::AtOnce => {
            "Works from your next message and is saved for every chat. Add --session to keep \
             it to this one."
        }
        When::NextChat => "Saved, and read when a chat starts: it starts with your next chat.",
    };
    vec![
        Line::plain("  ")
            .with(Tone::Strong, entry.name)
            .with(Tone::Plain, format!("  {}", shown(entry)))
            .with(Tone::Dim, format!("  · {}", entry.source.shown())),
        Line::dim(format!("    {}", entry.about)),
        Line::dim(format!("    Takes {}. {saving}", entry.takes())),
    ]
}

/// What a key did to the panel.
#[derive(Debug, PartialEq)]
pub(crate) enum Did {
    /// It stays open.
    Stay,
    /// It closes.
    Close,
    /// It closes and this is asked of the keeper.
    Ask(Ask),
    /// It closes and the input box starts with this text, for a value that
    /// has to be typed.
    Type(String),
}

/// A value that can be chosen.
#[derive(Debug, Clone, PartialEq)]
struct Choice {
    value: String,
    /// What is said beside it.
    note: String,
    /// The provider whose service has it, for a model that is not in the
    /// configuration.
    of: Option<String>,
}

impl Choice {
    fn new(value: impl Into<String>, note: impl Into<String>) -> Self {
        Self {
            value: value.into(),
            note: note.into(),
            of: None,
        }
    }
}

/// What a provider's service has said of its models.
#[derive(Debug, Clone, PartialEq)]
struct Service {
    provider: String,
    /// Where it is, as the words that follow its name.
    place: String,
    /// `None` while it has not answered.
    said: Option<String>,
}

/// The values under the chosen setting.
#[derive(Debug, Clone, PartialEq)]
struct Choosing {
    /// What can be chosen. The models that services have beyond the
    /// configuration's come last, a provider's together.
    options: Vec<Choice>,
    /// The services that were asked for their models, in the order their
    /// answers are shown in.
    services: Vec<Service>,
    at: usize,
    /// Where the person said to keep the change, with Tab. Until they
    /// do, it is where the highlighted value is kept by default.
    keep: Option<Keep>,
    /// What was typed to shorten the list. `None` for a list where letters
    /// are keys.
    find: Option<String>,
}

impl Choosing {
    /// The words typed, as they are compared.
    fn words(&self) -> Vec<String> {
        let typed = self.find.as_deref().unwrap_or_default().to_lowercase();
        typed.split_whitespace().map(str::to_string).collect()
    }

    /// The options that have every word typed, in their name or in what is
    /// said beside it, with where each is among all.
    fn found(&self) -> Vec<(usize, &Choice)> {
        let words = self.words();
        let has_all = |choice: &Choice| {
            let said = format!("{} {}", choice.value, choice.note).to_lowercase();
            words.iter().all(|word| said.contains(word))
        };
        let options = self.options.iter().enumerate();
        options.filter(|(_, choice)| has_all(choice)).collect()
    }

    /// The highlighted value. There is none when nothing was found.
    fn marked(&self) -> Option<&Choice> {
        let found = self.found();
        let at = found.iter().find(|(index, _)| *index == self.at)?;
        Some(at.1)
    }

    /// Moves the mark among what is shown: `to` is given the place it is at
    /// and the last there is.
    fn go(&mut self, to: impl FnOnce(usize, usize) -> usize) {
        let found: Vec<usize> = self.found().into_iter().map(|(index, _)| index).collect();
        let last = found.len().saturating_sub(1);
        let at = found.iter().position(|index| *index == self.at);
        // A mark on what is no longer shown goes to the first that is.
        let next = at.map_or(0, |at| to(at, last).min(last));
        if let Some(index) = found.get(next) {
            self.at = *index;
        }
    }
}

/// The list of settings, while it is open.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Panel {
    sheet: Sheet,
    /// The entry the mark is on.
    at: usize,
    choosing: Option<Choosing>,
    /// Why the chosen setting cannot be changed, shown until the mark
    /// moves.
    why_not: Option<String>,
    /// The list of providers was just opened, and nobody has asked their
    /// services for more yet.
    to_list: bool,
}

/// What a list of a provider's further models is shown under.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Offer {
    pub(crate) provider: String,
    /// The models that are not in the configuration, by the name that
    /// moves a chat to them, with what is said beside each.
    pub(crate) models: Vec<(String, String)>,
    /// A sentence on the list: how old it is, or why there is none.
    pub(crate) said: String,
}

impl Offer {
    /// What `answer` leaves to choose beyond `providers`, the runtime's.
    pub(crate) fn of(answer: &ProviderModels, providers: &[ProviderInfo], now: EventTime) -> Self {
        let provider = answer.provider.clone();
        let (list, trouble) = match &answer.listed {
            Ok(list) => (Some(list), None),
            Err(none) => (none.last.as_ref(), Some(none)),
        };
        let models: Vec<(String, String)> = list
            .into_iter()
            .flat_map(|list| list.not_added(&provider, providers))
            // What a command cannot name cannot be moved to by one.
            .filter(|model| !model.name.contains(char::is_whitespace))
            .map(|model| {
                let size = model.bytes.map(size);
                let about: Vec<String> = model.label.iter().cloned().chain(size).collect();
                (model_name(&provider, &model.name), about.join(" · "))
            })
            .collect();
        let said = match (trouble, list) {
            (Some(none), Some(list)) => format!("{} This list is {}.", none.why, age(list.at, now)),
            (Some(none), None) => none.why.clone(),
            (None, _) if models.is_empty() => "It has no other models.".to_string(),
            (None, _) => "Not in your configuration yet.".to_string(),
        };
        Self {
            provider,
            models,
            said,
        }
    }
}

/// How long ago `then` was, as a person says it.
fn age(then: EventTime, now: EventTime) -> String {
    let minutes = (now.as_utc() - then.as_utc()).num_minutes();
    match minutes {
        ..=0 => "less than a minute old".to_string(),
        1 => "a minute old".to_string(),
        2..=119 => format!("{minutes} minutes old"),
        _ => format!("{} hours old", minutes / 60),
    }
}

/// The services to ask for their models, each with the words that say
/// where it is, such as ` at api.openai.com`: one for a provider, however many of its models the runtime has.
pub(crate) fn services(providers: &[ProviderInfo]) -> Vec<(String, String)> {
    let mut asked: Vec<(String, String)> = Vec::new();
    for one in providers {
        if asked.iter().any(|(service, _)| *service == one.service) {
            continue;
        }
        let place = match &one.location {
            ProviderLocation::ThisMachine => " on this machine".to_string(),
            elsewhere => elsewhere
                .host()
                .map_or_else(String::new, |host| format!(" at {host}")),
        };
        asked.push((one.service.clone(), place));
    }
    asked
}

impl Panel {
    /// The panel on `sheet`, with the mark on the setting `open` names
    /// when it names one, and that setting's values shown.
    pub(crate) fn new(sheet: Sheet, open: Option<&str>) -> Self {
        let mut panel = Self {
            sheet,
            at: 0,
            choosing: None,
            why_not: None,
            to_list: false,
        };
        // The mark starts on something that can be changed.
        panel.at = panel
            .sheet
            .entries
            .iter()
            .position(Entry::changes)
            .unwrap_or(0);
        if let Some(found) = open.and_then(|named| panel.sheet.find(named)).cloned() {
            panel.at = panel
                .sheet
                .entries
                .iter()
                .position(|entry| entry.id == found.id)
                .unwrap_or(panel.at);
            panel.choose();
        }
        panel
    }

    fn entry(&self) -> Option<&Entry> {
        self.sheet.entries.get(self.at)
    }

    /// Opens the values of the setting the mark is on.
    fn choose(&mut self) -> Option<Did> {
        let entry = self.entry()?.clone();
        let default_note = "what applies when nothing is set";
        match &entry.kind {
            Kind::Fixed(why) => {
                self.why_not = Some(why.clone());
                None
            }
            Kind::Choice(choices) => {
                let mut options: Vec<Choice> = choices
                    .iter()
                    .map(|choice| Choice::new(&choice.value, &choice.note))
                    .collect();
                if entry.resets {
                    options.push(Choice::new("default", default_note));
                }
                // A chat can also move to a model that only a provider's
                // service knows of.
                self.to_list = entry.id == Id::Provider;
                let at = options
                    .iter()
                    .position(|choice| Some(&choice.value) == entry.value.as_ref())
                    .unwrap_or(options.len().saturating_sub(1));
                self.choosing = Some(Choosing {
                    options,
                    services: Vec::new(),
                    at,
                    // A value read when a chat starts can only be saved.
                    keep: (entry.when == When::NextChat).then_some(Keep::Saved),
                    // A provider can have hundreds of models.
                    find: (entry.id == Id::Provider).then(String::new),
                });
                None
            }
            // A number or a name is typed, in the box, where it can be
            // edited like anything else.
            _ => typed(&entry).map(Did::Type),
        }
    }

    /// Whether the services of the providers are to be asked for their
    /// models now. It is so once each time their list is opened.
    pub(crate) fn wants_models(&mut self) -> bool {
        std::mem::take(&mut self.to_list)
    }

    /// The list of providers, while it is what is open.
    fn providers_open(&mut self) -> Option<&mut Choosing> {
        let open = self.entry()?.id == Id::Provider;
        self.choosing.as_mut().filter(|_| open)
    }

    /// These services were asked, each with where it is.
    pub(crate) fn asked(&mut self, services: Vec<(String, String)>) {
        if let Some(choosing) = self.providers_open() {
            choosing.services = services
                .into_iter()
                .map(|(provider, place)| Service {
                    provider,
                    place,
                    said: None,
                })
                .collect();
        }
    }

    /// A service answered. The mark stays on the value it is on.
    pub(crate) fn offered(&mut self, offer: &Offer) {
        let Some(choosing) = self.providers_open() else {
            return;
        };
        let Some(service) = choosing
            .services
            .iter_mut()
            .find(|service| service.provider == offer.provider)
        else {
            return;
        };
        service.said = Some(offer.said.clone());
        let marked = choosing.options.get(choosing.at).cloned();
        choosing
            .options
            .retain(|choice| choice.of.as_ref() != Some(&offer.provider));
        let more = offer.models.iter().map(|(value, note)| Choice {
            of: Some(offer.provider.clone()),
            ..Choice::new(value, note)
        });
        choosing.options.extend(more);
        let order: Vec<String> = choosing
            .services
            .iter()
            .map(|service| service.provider.clone())
            .collect();
        // The configuration's own come before any service's.
        choosing.options.sort_by_key(|choice| {
            choice
                .of
                .as_ref()
                .map(|of| order.iter().position(|o| o == of))
        });
        choosing.at = choosing
            .options
            .iter()
            .position(|choice| Some(choice) == marked.as_ref())
            .unwrap_or(0);
        choosing.go(|at, _| at);
    }

    /// Whether the highlighted value is a model that is not in the
    /// configuration.
    fn on_an_offer(&self) -> bool {
        self.choosing
            .as_ref()
            .and_then(Choosing::marked)
            .is_some_and(|choice| choice.of.is_some())
    }

    /// Where the highlighted value would be kept: where the person said
    /// with Tab, or else where a change to that value is kept by default.
    fn keeping(&self) -> Keep {
        let (Some(choosing), Some(entry)) = (self.choosing.as_ref(), self.entry()) else {
            return Keep::Saved;
        };
        choosing.keep.unwrap_or_else(|| {
            let value = choosing.options.get(choosing.at);
            value.map_or(Keep::Saved, |choice| {
                self.sheet.keeps(entry.word, &choice.value)
            })
        })
    }

    /// Text was pasted while the panel is open. In a list that is searched
    /// by typing its first line is searched for, and elsewhere it does
    /// nothing: a paste chooses no value.
    pub(crate) fn pasted(&mut self, text: &str) {
        let Some(choosing) = self.choosing.as_mut() else {
            return;
        };
        let Some(find) = choosing.find.as_mut() else {
            return;
        };
        let line = text.lines().map(str::trim).find(|line| !line.is_empty());
        let seen = crate::input::only_visible(line.unwrap_or_default());
        // No name is as long as what can be on a clipboard.
        find.extend(seen.chars().take(LONGEST_PASTE));
        choosing.go(|at, _| at);
    }

    /// A key was pressed while the panel is open.
    pub(crate) fn key(&mut self, key: KeyEvent) -> Did {
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        let kept = self.keeping();
        if let Some(choosing) = self.choosing.as_mut() {
            let alt = key.modifiers.contains(KeyModifiers::ALT);
            if let (Some(find), false) = (choosing.find.as_mut(), control || alt) {
                match key.code {
                    KeyCode::Char(typed) => find.push(typed),
                    KeyCode::Backspace => drop(find.pop()),
                    // The first one shows the whole list again.
                    KeyCode::Esc if !find.is_empty() => find.clear(),
                    _ => return self.choosing_key(key, kept),
                }
                choosing.go(|at, _| at);
                return Did::Stay;
            }
            return self.choosing_key(key, kept);
        }

        let last = self.sheet.entries.len().saturating_sub(1);
        let before = self.at;
        match key.code {
            KeyCode::Up | KeyCode::Char('k') => self.at = self.at.saturating_sub(1),
            KeyCode::Char('p') if control => self.at = self.at.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') => self.at = (self.at + 1).min(last),
            KeyCode::Char('n') if control => self.at = (self.at + 1).min(last),
            KeyCode::Home => self.at = 0,
            KeyCode::End => self.at = last,
            KeyCode::Enter | KeyCode::Right => {
                if let Some(did) = self.choose() {
                    return did;
                }
            }
            KeyCode::Esc | KeyCode::Char('q') => return Did::Close,
            KeyCode::Char('c' | 'd') if control => return Did::Close,
            _ => {}
        }
        if self.at != before {
            self.why_not = None;
        }
        Did::Stay
    }

    /// A key that is no letter of a search, while values are shown. The
    /// highlighted one would be kept where `kept` says.
    fn choosing_key(&mut self, key: KeyEvent, kept: Keep) -> Did {
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        let Some(choosing) = self.choosing.as_mut() else {
            return Did::Stay;
        };
        match key.code {
            KeyCode::Up | KeyCode::Char('k') => choosing.go(|at, _| at.saturating_sub(1)),
            KeyCode::Char('p') if control => choosing.go(|at, _| at.saturating_sub(1)),
            KeyCode::Down | KeyCode::Char('j') => choosing.go(|at, _| at + 1),
            KeyCode::Char('n') if control => choosing.go(|at, _| at + 1),
            KeyCode::PageUp => choosing.go(|at, _| at.saturating_sub(PAGE)),
            KeyCode::PageDown => choosing.go(|at, _| at + PAGE),
            KeyCode::Home => choosing.go(|_, _| 0),
            KeyCode::End => choosing.go(|_, last| last),
            KeyCode::Tab | KeyCode::BackTab | KeyCode::Left | KeyCode::Right => {
                let at_once = self
                    .sheet
                    .entries
                    .get(self.at)
                    .is_some_and(|entry| entry.when == When::AtOnce);
                if at_once {
                    choosing.keep = Some(match kept {
                        Keep::ThisChat => Keep::Saved,
                        Keep::Saved => Keep::ThisChat,
                    });
                }
            }
            KeyCode::Enter => {
                let Some(chosen) = choosing.marked().cloned() else {
                    return Did::Stay;
                };
                let Some(entry) = self.entry() else {
                    return Did::Close;
                };
                // What the panel showed is what is asked for. A move to
                // a model that is not in the configuration stays with
                // the session and adds the model, which is what the
                // keeper does when nothing is said.
                let adds = chosen.of.is_some() && kept == Keep::ThisChat;
                return Did::Ask(Ask::Change(Change {
                    named: entry.word.to_string(),
                    value: chosen.value,
                    keep: (!adds).then_some(kept),
                }));
            }
            KeyCode::Esc => self.choosing = None,
            KeyCode::Char('c' | 'd') if control => return Did::Close,
            KeyCode::Char('q') => return Did::Close,
            _ => {}
        }
        Did::Stay
    }

    /// What the row under the panel says the keys do.
    pub(crate) fn keys(&self) -> &'static str {
        match &self.choosing {
            Some(choosing) if choosing.find.is_some() => {
                "type to find · ↑↓ choose · Tab where to keep it · Enter apply · Esc back"
            }
            Some(_) if self.entry().is_some_and(|entry| entry.id.remembered()) => {
                "↑↓ choose · Tab this session or every chat · Enter apply · Esc back"
            }
            Some(_) if self.entry().is_some_and(|entry| entry.when == When::AtOnce) => {
                "↑↓ choose · Tab this chat or every chat · Enter apply · Esc back"
            }
            Some(_) => "↑↓ choose · Enter save · Esc back",
            None => "↑↓ move · Enter change · Esc close",
        }
    }

    /// The panel's rows, in at most `most` of them and `room` columns.
    pub(crate) fn rows(&self, room: usize, most: usize) -> Vec<Line> {
        let Some(choosing) = &self.choosing else {
            return window(self.list_rows(room), most);
        };
        // A list too long for the screen moves under its heading, so that
        // where the choice is kept stays in view.
        let mut foot = self.keeping_rows();
        // What was typed, too.
        if let Some(find) = choosing.find.as_ref().filter(|find| !find.is_empty()) {
            let count = match choosing.found().len() {
                0 => "nothing has that · /model PROVIDER/MODEL takes any name".to_string(),
                found => format!("{found} of {}", choosing.options.len()),
            };
            let row = Line::plain("  Find  ").with(Tone::Accent, find.as_str());
            foot.splice(
                0..0,
                [row.with(Tone::Dim, format!("   {count}")), Line::new()],
            );
        }
        let rows = self.choosing_rows(choosing, room);
        if rows.len() + foot.len() <= most || most < foot.len() + 6 {
            let foot = foot.into_iter().map(|line| (line, false));
            return window(rows.into_iter().chain(foot).collect(), most);
        }
        let mut shown = window(rows, most - foot.len());
        shown.extend(foot);
        shown
    }

    /// The list: a heading, then every setting under its group. Each row
    /// is paired with whether the mark is on it, for [`window`].
    fn list_rows(&self, room: usize) -> Vec<(Line, bool)> {
        let saved = format!("saved in {}", tilde(&self.sheet.file));
        let mut rows = vec![
            (
                spread(
                    Line::plain("  ").with(Tone::Strong, "Settings"),
                    Line::dim(saved),
                    room,
                ),
                false,
            ),
            (Line::new(), false),
        ];
        let columns = Columns::of(&self.sheet, room);
        let mut group: Option<Group> = None;
        for (index, entry) in self.sheet.entries.iter().enumerate() {
            if group != Some(entry.group) {
                group = Some(entry.group);
                rows.push((Line::dim(format!("  {}", entry.group.name())), false));
            }
            let marked = index == self.at;
            rows.push((columns.row(entry, marked), marked));
            if marked {
                if let Some(why) = &self.why_not {
                    for row in Line::of(Tone::Busy, why.as_str())
                        .wrap_with_indent(room.saturating_sub(6), 0)
                    {
                        let mut line = Line::plain("      ");
                        line.0.extend(row.0);
                        rows.push((line, true));
                    }
                }
            }
        }
        rows
    }

    /// One setting and the values it takes.
    fn choosing_rows(&self, choosing: &Choosing, room: usize) -> Vec<(Line, bool)> {
        let Some(entry) = self.entry() else {
            return Vec::new();
        };
        let mut rows = vec![(
            spread(
                Line::plain("  ").with(Tone::Strong, entry.name),
                Line::dim(entry.key_shown().unwrap_or_default()),
                room,
            ),
            false,
        )];
        let when = match (entry.when, entry.id) {
            (When::AtOnce, Id::Approval) => "Takes effect at once.",
            (When::AtOnce, _) => "Takes effect from your next message.",
            (When::NextChat, _) => {
                "Read when a chat starts, so it changes your next chat, not this one."
            }
        };
        for row in
            Line::dim(format!("{} {when}", entry.about)).wrap_with_indent(room.saturating_sub(2), 0)
        {
            let mut line = Line::plain("  ");
            line.0.extend(row.0);
            rows.push((line, false));
        }
        rows.push((Line::new(), false));

        let found = choosing.found();
        let widest = found
            .iter()
            .map(|(_, choice)| width(&choice.value))
            .max()
            .unwrap_or(0);
        // While something is typed, a service that has nothing like it is
        // not shown, unless it may still say so.
        let all = choosing.words().is_empty();
        let has_some = |service: &&Service| {
            let mut offers = found.iter().filter_map(|(_, choice)| choice.of.as_ref());
            all || service.said.is_none() || offers.any(|of| *of == service.provider)
        };
        let mut services = choosing.services.iter().filter(has_some);
        let mut under: Option<&String> = None;
        for (index, Choice { value, note, of }) in &found {
            if of.as_ref() != under {
                under = of.as_ref();
                // Those before it that have nothing to choose.
                for service in services.by_ref() {
                    rows.extend(service.rows(room));
                    if Some(&service.provider) == under {
                        break;
                    }
                }
            }
            let marked = *index == choosing.at;
            let now = entry.value.as_deref() == Some(value.as_str())
                || (entry.value.is_none() && value == "default");
            let mut line = if marked {
                Line::plain("    ")
                    .with(Tone::Accent, "› ")
                    .with(Tone::Strong, value.as_str())
            } else {
                Line::plain("      ").with(Tone::Plain, value.as_str())
            };
            line.push(Tone::Plain, " ".repeat(widest - width(value) + 3));
            let stand_in = self.sheet.stand_in.as_deref();
            let stand_in = stand_in.filter(|_| entry.id == Id::Provider);
            let note = match stand_in {
                Some(by) if now => &format!("{by} answers instead"),
                Some(by) if by == value => {
                    let own = entry.value.as_deref().unwrap_or_default();
                    &format!("answers for {own}")
                }
                _ => note,
            };
            let note = match (now, note.is_empty()) {
                (true, true) => "now".to_string(),
                (true, false) => format!("now · {note}"),
                (false, _) => note.clone(),
            };
            let left = room.saturating_sub(line.width());
            line.push(Tone::Dim, truncate(&note, left));
            rows.push((line, marked));
        }
        for service in services {
            rows.extend(service.rows(room));
        }
        rows.push((Line::new(), false));
        rows
    }

    /// Where the highlighted value is kept, under the values.
    fn keeping_rows(&self) -> Vec<Line> {
        let Some(entry) = self.entry() else {
            return Vec::new();
        };
        let mut rows = vec![Line::dim("  Keep it for")];
        let keeping = self.keeping();
        let file = tilde(&self.sheet.file);
        let every = if self.sheet.file_exists {
            format!("saves to {file}")
        } else {
            format!("creates {file}")
        };
        let kept = |label: &str, note: String, chosen: bool| {
            if chosen {
                Line::plain("    ")
                    .with(Tone::Accent, "› ")
                    .with(Tone::Strong, label)
                    .with(Tone::Dim, format!("   {note}"))
            } else {
                Line::plain("      ")
                    .with(Tone::Plain, label)
                    .with(Tone::Dim, format!("   {note}"))
            }
        };
        if entry.when == When::AtOnce {
            // A setting the session remembers is there again when the
            // session is reopened. Any other ends with the chat.
            let (label, note) = if self.on_an_offer() {
                ("this session", format!("adds the model to {file}"))
            } else if entry.id.remembered() {
                ("this session", "remembered when you reopen it".to_string())
            } else {
                ("this chat ", "nothing is saved".to_string())
            };
            rows.push(kept(label, note, keeping == Keep::ThisChat));
        }
        rows.push(kept("every chat", every, keeping == Keep::Saved));
        rows
    }
}

/// How much of a paste is searched for.
const LONGEST_PASTE: usize = 200;

/// How far a page key moves the mark.
const PAGE: usize = 10;

impl Service {
    /// The rows its models stand under.
    fn rows(&self, room: usize) -> Vec<(Line, bool)> {
        let said = self.said.as_deref().unwrap_or("Asking for its models…");
        let line = Line::of(
            Tone::Dim,
            format!("  More from {}{}. {said}", self.provider, self.place),
        );
        let mut rows = vec![(Line::new(), false)];
        let wrapped = line.wrap_with_indent(room.saturating_sub(2), 2);
        rows.extend(wrapped.into_iter().map(|row| (row, false)));
        rows
    }
}

/// The widths the list's three columns take.
struct Columns {
    name: usize,
    value: usize,
    room: usize,
}

impl Columns {
    fn of(sheet: &Sheet, room: usize) -> Self {
        let name = sheet
            .entries
            .iter()
            .map(|entry| width(entry.name))
            .max()
            .unwrap_or(0);
        let value = sheet
            .entries
            .iter()
            .map(|entry| width(&shown(entry)))
            .max()
            .unwrap_or(0)
            // A narrow terminal gives the value what the source can spare.
            .min(room.saturating_sub(name + 4 + 3 + 12).max(12));
        Self { name, value, room }
    }

    fn row(&self, entry: &Entry, marked: bool) -> Line {
        let mut line = if marked {
            Line::plain("  ")
                .with(Tone::Accent, "› ")
                .with(Tone::Strong, entry.name)
        } else {
            Line::plain("    ").with(Tone::Plain, entry.name)
        };
        line.push(Tone::Plain, " ".repeat(self.name - width(entry.name) + 3));
        let value = truncate(&shown(entry), self.value);
        let pad = self.value.saturating_sub(width(&value)) + 3;
        line.push(
            if entry.changes() {
                Tone::Plain
            } else {
                Tone::Dim
            },
            value,
        );
        line.push(Tone::Plain, " ".repeat(pad));
        let used = line.width();
        line.push(
            Tone::Dim,
            truncate(&entry.source.shown(), self.room.saturating_sub(used)),
        );
        line
    }
}

/// A setting's value for the list, with what is saved for the next chat
/// beside what this one runs with.
fn shown(entry: &Entry) -> String {
    match &entry.next {
        Some(next) => format!("{} · {next} next chat", entry.shown),
        None => entry.shown.clone(),
    }
}

/// Keeps `rows` to `most`, around the marked ones, saying when there is
/// more above or below.
fn window(rows: Vec<(Line, bool)>, most: usize) -> Vec<Line> {
    let most = most.max(3);
    if rows.len() <= most {
        return rows.into_iter().map(|(line, _)| line).collect();
    }
    let first_marked = rows.iter().position(|(_, marked)| *marked).unwrap_or(0);
    let last_marked = rows
        .iter()
        .rposition(|(_, marked)| *marked)
        .unwrap_or(first_marked);
    // The marked rows sit in the middle of what is shown, when there is
    // room on both sides.
    let body = most - 2;
    let middle = (first_marked + last_marked) / 2;
    let start = middle
        .saturating_sub(body / 2)
        .min(rows.len().saturating_sub(body));
    let end = (start + body).min(rows.len());
    let mut out = Vec::with_capacity(most);
    out.push(if start > 0 {
        Line::dim(format!("    ↑ {start} more"))
    } else {
        Line::new()
    });
    out.extend(rows[start..end].iter().map(|(line, _)| line.clone()));
    out.push(if end < rows.len() {
        Line::dim(format!("    ↓ {} more", rows.len() - end))
    } else {
        Line::new()
    });
    out
}

/// `left`, and `right` at the right margin when both fit.
fn spread(mut left: Line, right: Line, room: usize) -> Line {
    let gap = room.saturating_sub(left.width() + right.width());
    if gap < 2 {
        return left;
    }
    left.push(Tone::Plain, " ".repeat(gap));
    left.0.extend(right.0);
    left
}

/// The line a change leaves in the scrollback, and under it when it
/// starts to count if that is not now.
pub(crate) fn changed_lines(changed: &Changed) -> Vec<Line> {
    let mut head = Line::plain("  ")
        .with(Tone::Good, "✓ ")
        .with(Tone::Strong, changed.name)
        .with(Tone::Plain, format!("  {} → {}", changed.from, changed.to));
    let kept = match &changed.saved_to {
        Some(file) => format!("  · saved to {}", tilde(file)),
        None if changed.remembered => "  · this session".to_string(),
        None => "  · this chat".to_string(),
    };
    head.push(Tone::Dim, kept);
    let mut lines = vec![head];
    if changed.in_effect {
        if !changed.mid_turn {
            lines.push(Line::dim("    From your next message."));
        }
    } else {
        lines.push(
            Line::plain("    ")
                .with(Tone::Busy, "Starts with your next chat.")
                .with(Tone::Dim, " This chat keeps what it started with."),
        );
    }
    if let Some(note) = &changed.note {
        lines.push(Line::plain("    ").with(Tone::Busy, note.clone()));
    }
    lines
}

/// What an edit to the configuration file did to the chat.
pub(crate) fn file_lines(news: &FileNews) -> Vec<Line> {
    let mut lines = vec![Line::dim(format!("  {} was edited.", tilde(&news.file)))];
    let head = |tone: Tone, mark: &str, name: &str| {
        Line::plain("  ")
            .with(tone, format!("{mark} "))
            .with(Tone::Strong, name)
    };
    for setting in &news.settings {
        match setting {
            FromTheFile::Taken { name, values } => lines.push(head(Tone::Good, "✓", name).with(
                Tone::Plain,
                values.as_ref().map_or_else(
                    || "  is as the file says now".to_string(),
                    |(from, to)| format!("  {from} → {to}"),
                ),
            )),
            FromTheFile::NextChat { name, value } => lines.push(head(Tone::Dim, "–", name).with(
                Tone::Plain,
                value.as_ref().map_or_else(
                    || "  changes with your next chat".to_string(),
                    |value| format!("  {value} from your next chat"),
                ),
            )),
            FromTheFile::Held {
                name,
                values,
                means,
                command,
            } => {
                lines.push(head(Tone::Busy, "!", name).with(
                    Tone::Plain,
                    values.as_ref().map_or_else(
                        || "  is as it was in this chat".to_string(),
                        |(here, later)| {
                            format!("  {here} in this chat, {later} from your next chat")
                        },
                    ),
                ));
                lines.extend(
                    means
                        .iter()
                        .map(|sentence| Line::plain("    ").with(Tone::Plain, sentence.as_str())),
                );
                if let Some(command) = command {
                    lines.push(
                        Line::dim("    To have it here too, type ")
                            .with(Tone::Accent, command.as_str()),
                    );
                }
            }
        }
    }
    lines
}

/// Why the edited configuration file changes nothing.
pub(crate) fn unusable_lines(invalid: &ConfigFileInvalid) -> Vec<Line> {
    vec![
        Line::plain("  ")
            .with(Tone::Busy, "! ")
            .with(Tone::Strong, tilde(&invalid.file))
            .with(Tone::Plain, " was edited and cannot be used."),
        Line::plain("    ").with(Tone::Plain, invalid.why.as_str()),
        Line::dim("    This chat keeps its settings."),
    ]
}

/// Why a change was not made.
pub(crate) fn refused_lines(why: &str) -> Vec<Line> {
    let mut lines = Vec::new();
    for (index, row) in why.lines().enumerate() {
        lines.push(if index == 0 {
            Line::plain("  ")
                .with(Tone::Bad, "✗ ")
                .with(Tone::Plain, row)
        } else {
            Line::plain("    ").with(Tone::Plain, row)
        });
    }
    lines.push(Line::dim("    Nothing was changed."));
    lines
}

/// What a change that loosens safety means, shown before it is confirmed.
pub(crate) fn pending_lines(pending: &Pending) -> Vec<Line> {
    let mut lines = vec![
        Line::plain("  ")
            .with(Tone::Busy, "! ")
            .with(Tone::Strong, pending.name)
            .with(Tone::Plain, format!("  {} → ", pending.from))
            .with(Tone::Busy, pending.to.as_str()),
        Line::new(),
    ];
    lines.extend(
        pending
            .means
            .iter()
            .map(|sentence| Line::plain("    ").with(Tone::Plain, sentence.as_str())),
    );
    // What became of it is said under this, set apart.
    lines.push(Line::new());
    lines
}

/// What is said when a change that was waiting for its word is dropped.
pub(crate) fn kept_lines(pending: &Pending) -> Vec<Line> {
    vec![Line::plain("  ")
        .with(Tone::Dim, "– ")
        .with(Tone::Strong, pending.name)
        .with(Tone::Dim, format!("  stays {}", pending.from))]
}

/// The whole sheet as lines, for a screen with no panel.
pub(crate) fn sheet_lines(sheet: &Sheet, room: usize) -> Vec<Line> {
    let panel = Panel {
        sheet: sheet.clone(),
        at: usize::MAX,
        choosing: None,
        why_not: None,
        to_list: false,
    };
    panel
        .list_rows(room)
        .into_iter()
        .map(|(line, _)| line)
        .collect()
}

/// The models a service has beyond the configuration's, for a screen with
/// no panel.
pub(crate) fn offer_lines(offer: &Offer, place: &str) -> Vec<Line> {
    let head = format!("  More from {}{place}. {}", offer.provider, offer.said);
    let widest = offer.models.iter().map(|(name, _)| width(name)).max();
    let mut lines = vec![Line::dim(head)];
    lines.extend(offer.models.iter().map(|(name, note)| {
        let pad = widest.unwrap_or(0) - width(name) + 3;
        Line::plain(format!("    {name}{}", " ".repeat(pad))).with(Tone::Dim, note.as_str())
    }));
    lines
}

/// The lines for an outcome that needs no more from the person.
pub(crate) fn outcome_lines(outcome: &Outcome) -> Vec<Line> {
    match outcome {
        Outcome::Changed(changed) => changed_lines(changed),
        Outcome::Refused(why) | Outcome::NotMoved(why) => refused_lines(why),
        Outcome::Pending(pending) => pending_lines(pending),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::overrides::Origins;
    use crate::cli::settings::{sheet, Flags, Launch, Running, Source};
    use crate::config::ApprovalMode;
    use std::path::PathBuf;

    const FILE: &str = r#"
default_provider = "local"

[providers.local]
type = "openai-compatible"
model = "gemma"
base_url = "http://127.0.0.1:1/v1"

[cli]
approval = "ask"
"#;

    fn a_sheet() -> Sheet {
        let config = crate::config::from_str(FILE).expect("a configuration");
        let origins = Origins {
            file: Some(PathBuf::from("/etc/acton/config.toml")),
            in_file: toml::from_str(FILE).expect("TOML"),
            overridden: Vec::new(),
        };
        let running = Running {
            approval: ApprovalMode::Ask,
            sandboxed: true,
            workspace: PathBuf::from("/work/stats"),
            workspace_flag: false,
            window: None,
            summaries: true,
            tool_rounds: 50,
            session: "stats".to_string(),
            session_source: Source::Because("this project".to_string()),
            remembered: crate::config::conversation::ConversationSettings::default(),
            windows: Vec::new(),
            signed_in: None,
            caps_live: false,
            limits_live: crate::config::list::LimitsLive::default(),
        };
        sheet(
            Launch {
                config: &config,
                origins: &origins,
                provider_flag: None,
                approval_flag: None,
                flags: Flags::default(),
                provider_from: None,
            },
            Some(&running),
        )
        .expect("a sheet")
    }

    fn press(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn text(rows: &[Line]) -> Vec<String> {
        rows.iter().map(Line::text).collect()
    }

    #[test]
    fn an_edit_to_the_file_says_what_counts_now_and_what_waits() {
        let values = |here: &str, file: &str| Some((here.to_string(), file.to_string()));
        let news = FileNews {
            file: PathBuf::from("/etc/acton/config.toml"),
            settings: vec![
                FromTheFile::Taken {
                    name: "spend cap".to_string(),
                    values: values("$5.00", "$2.00"),
                },
                FromTheFile::NextChat {
                    name: "model".to_string(),
                    value: Some("qwen".to_string()),
                },
                FromTheFile::NextChat {
                    name: "tool_policy.deny".to_string(),
                    value: None,
                },
                FromTheFile::Held {
                    name: "token cap".to_string(),
                    values: values("1,000 tokens", "9,000 tokens"),
                    means: vec!["The token cap goes up.".to_string()],
                    command: Some("/settings token-cap 9000".to_string()),
                },
            ],
        };
        assert_eq!(
            text(&file_lines(&news)),
            [
                "  /etc/acton/config.toml was edited.",
                "  ✓ spend cap  $5.00 → $2.00",
                "  – model  qwen from your next chat",
                "  – tool_policy.deny  changes with your next chat",
                "  ! token cap  1,000 tokens in this chat, 9,000 tokens from your next chat",
                "    The token cap goes up.",
                "    To have it here too, type /settings token-cap 9000",
            ]
        );
    }

    #[test]
    fn the_command_opens_the_panel_or_changes_one_setting() {
        assert_eq!(parse(""), Ask::Look { open: None });
        assert_eq!(
            parse("effort"),
            Ask::Look {
                open: Some("effort".to_string())
            }
        );
        let change = |named: &str, value: &str, keep| {
            Ask::Change(Change {
                named: named.to_string(),
                value: value.to_string(),
                keep,
            })
        };
        // With no word on where to keep it, the keeper decides.
        assert_eq!(parse("effort high"), change("effort", "high", None));
        assert_eq!(
            parse("effort high --session"),
            change("effort", "high", Some(Keep::ThisChat))
        );
        assert_eq!(
            parse("context 65536 --save"),
            change("context", "65536", Some(Keep::Saved))
        );
        assert_eq!(
            parse("--save reasoning effort high"),
            change("reasoning effort", "high", Some(Keep::Saved))
        );
    }

    #[test]
    fn the_list_shows_each_setting_its_value_and_its_source_in_columns() {
        let panel = Panel::new(a_sheet(), None);
        let rows = text(&panel.rows(79, 40));

        assert!(rows[0].starts_with("  Settings"));
        assert!(rows[0].ends_with("saved in /etc/acton/config.toml"));
        assert!(rows.contains(&"  Model".to_string()));
        // The mark starts on the first setting, and the columns line up.
        let provider = rows
            .iter()
            .find(|row| row.contains("provider "))
            .expect("listed");
        let approval = rows
            .iter()
            .find(|row| row.contains("approval"))
            .expect("listed");
        assert!(provider.starts_with("  › provider"), "{provider}");
        assert!(approval.starts_with("    approval"), "{approval}");
        let column = |row: &str, word: &str| row.find(word).map(|at| width(&row[..at]));
        assert_eq!(
            column(provider, "local"),
            column(approval, "asks before changes")
        );
        assert_eq!(
            column(provider, "config file"),
            column(approval, "config file")
        );
        assert!(rows.iter().all(|row| width(row) <= 79), "{rows:#?}");
    }

    #[test]
    fn a_short_terminal_shows_the_rows_around_the_mark() {
        let mut panel = Panel::new(a_sheet(), None);
        let all = panel.rows(79, 60).len();
        let rows = text(&panel.rows(79, 9));
        assert_eq!(rows.len(), 9);
        assert!(rows[8].contains("more"), "{rows:#?}");

        for _ in 0..all {
            panel.key(press(KeyCode::Down));
        }
        let rows = text(&panel.rows(79, 9));
        assert_eq!(rows.len(), 9);
        assert!(rows[0].contains("↑"), "{rows:#?}");
        assert!(
            rows.iter().any(|row| row.contains("› latest releases")),
            "{rows:#?}"
        );
    }

    #[test]
    fn enter_on_a_setting_lists_its_values_with_the_one_in_effect_marked() {
        let mut panel = Panel::new(a_sheet(), Some("approval"));
        let rows = text(&panel.rows(79, 40));

        assert!(rows[0].ends_with("cli.approval"), "{rows:#?}");
        let said = rows
            .join(" ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        assert!(said.contains("Takes effect at once."), "{rows:#?}");
        let ask = rows
            .iter()
            .find(|row| row.contains("› ask"))
            .expect("marked");
        assert!(ask.contains("now ·"), "{ask}");
        assert_eq!(
            panel.keys(),
            "↑↓ choose · Tab this chat or every chat · Enter apply · Esc back"
        );

        // Down twice to `deny`, which holds the model back more: it
        // would be saved.
        assert_eq!(panel.key(press(KeyCode::Down)), Did::Stay);
        assert_eq!(panel.key(press(KeyCode::Down)), Did::Stay);
        assert!(
            text(&panel.rows(79, 40))
                .iter()
                .any(|row| row.contains("› every chat")),
            "a stricter mode is saved unless the person says otherwise"
        );
        // Up to `auto`, which loosens: it stays with the chat until Tab
        // says to save it.
        assert_eq!(panel.key(press(KeyCode::Up)), Did::Stay);
        assert!(
            text(&panel.rows(79, 40))
                .iter()
                .any(|row| row.contains("› this chat")),
            "a looser mode stays with the chat unless the person says otherwise"
        );
        assert_eq!(panel.key(press(KeyCode::Tab)), Did::Stay);
        assert!(text(&panel.rows(79, 40))
            .iter()
            .any(|row| row.contains("› every chat   creates /etc/acton/config.toml")));
        assert_eq!(
            panel.key(press(KeyCode::Enter)),
            Did::Ask(Ask::Change(Change {
                named: "approval".to_string(),
                value: "auto".to_string(),
                keep: Some(Keep::Saved),
            }))
        );
    }

    #[test]
    fn a_setting_read_when_a_chat_starts_is_only_offered_for_every_chat() {
        let mut panel = Panel::new(a_sheet(), Some("summaries"));
        let rows = text(&panel.rows(79, 40));

        let said = rows
            .join(" ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            said.contains("changes your next chat, not this one"),
            "{rows:#?}"
        );
        assert!(
            !rows.iter().any(|row| row.contains("this chat ")),
            "{rows:#?}"
        );
        assert_eq!(panel.keys(), "↑↓ choose · Enter save · Esc back");
        // Tab has nothing to switch to.
        panel.key(press(KeyCode::Tab));
        panel.key(press(KeyCode::Down));
        assert_eq!(
            panel.key(press(KeyCode::Enter)),
            Did::Ask(Ask::Change(Change {
                named: "summaries".to_string(),
                value: "off".to_string(),
                keep: Some(Keep::Saved),
            }))
        );
    }

    #[test]
    fn a_value_that_is_typed_goes_to_the_input_box() {
        let mut panel = Panel::new(a_sheet(), None);
        // provider, model: a name is typed.
        panel.key(press(KeyCode::Down));
        assert_eq!(
            panel.key(press(KeyCode::Enter)),
            Did::Type("/settings model ".to_string())
        );
    }

    #[test]
    fn a_setting_that_cannot_change_says_why_under_its_row() {
        let mut panel = Panel::new(a_sheet(), None);
        while panel.entry().map(|entry| entry.word) != Some("workspace") {
            panel.key(press(KeyCode::Down));
        }
        assert_eq!(panel.key(press(KeyCode::Enter)), Did::Stay);
        let rows = text(&panel.rows(79, 40));
        assert!(
            rows.iter()
                .any(|row| row.contains("chosen when a chat starts")),
            "{rows:#?}"
        );

        // Moving on takes the reason away.
        panel.key(press(KeyCode::Up));
        assert!(!text(&panel.rows(79, 40))
            .iter()
            .any(|row| row.contains("chosen when a chat starts")));
        assert_eq!(panel.key(press(KeyCode::Esc)), Did::Close);
    }

    #[test]
    fn a_change_says_where_it_was_kept_and_when_it_counts() {
        let here = Changed {
            name: "reasoning effort",
            moves: false,
            from: "the model's own".to_string(),
            to: "high".to_string(),
            saved_to: None,
            in_effect: true,
            mid_turn: false,
            remembered: true,
            note: None,
        };
        assert_eq!(
            text(&changed_lines(&here)),
            [
                "  ✓ reasoning effort  the model's own → high  · this session",
                "    From your next message.",
            ]
        );
        // A change that ends with the chat, as one to approvals does.
        let until_closed = Changed {
            name: "approval",
            moves: false,
            from: "asks".to_string(),
            to: "denies".to_string(),
            saved_to: None,
            in_effect: true,
            mid_turn: true,
            remembered: false,
            note: None,
        };
        assert!(text(&changed_lines(&until_closed))[0].ends_with("· this chat"));

        let later = Changed {
            name: "window",
            moves: false,
            from: "131,072 tokens".to_string(),
            to: "65,536 tokens".to_string(),
            saved_to: Some(PathBuf::from("/etc/acton/config.toml")),
            in_effect: false,
            mid_turn: false,
            remembered: false,
            note: None,
        };
        assert_eq!(
            text(&changed_lines(&later)),
            [
                "  ✓ window  131,072 tokens → 65,536 tokens  · saved to /etc/acton/config.toml",
                "    Starts with your next chat. This chat keeps what it started with.",
            ]
        );
    }

    fn providers_open() -> Panel {
        let mut panel = Panel::new(a_sheet(), Some("provider"));
        assert!(panel.wants_models(), "opening the list asks for more");
        assert!(!panel.wants_models(), "once");
        let services = [
            ("local", " on this machine"),
            ("claude", " at api.anthropic.com"),
        ];
        panel.asked(
            services
                .map(|(a, b)| (a.to_string(), b.to_string()))
                .to_vec(),
        );
        panel
    }

    fn offer(provider: &str, models: &[&str], said: &str) -> Offer {
        Offer {
            provider: provider.to_string(),
            models: models
                .iter()
                .map(|model| (format!("{provider}/{model}"), "4.7 GB".to_string()))
                .collect(),
            said: said.to_string(),
        }
    }

    fn text_of(panel: &Panel, most: usize) -> String {
        let rows: Vec<String> = panel.rows(100, most).iter().map(Line::text).collect();
        rows.join("\n")
    }

    /// Services answer in any order. Their models stand in the order the
    /// services were asked in, and the mark stays where it was.
    #[test]
    fn what_a_service_has_joins_the_list_under_its_provider() {
        let mut panel = providers_open();
        let text = text_of(&panel, 40);
        assert!(
            text.contains("More from claude at api.anthropic.com. Asking for its models…"),
            "{text}"
        );

        panel.offered(&offer(
            "claude",
            &["haiku"],
            "Not in your configuration yet.",
        ));
        panel.key(press(KeyCode::End));
        assert!(text_of(&panel, 40).contains("› claude/haiku"));
        panel.offered(&offer(
            "local",
            &["qwen", "phi"],
            "Not in your configuration yet.",
        ));
        let text = text_of(&panel, 40);
        assert!(text.contains("› claude/haiku"), "the mark stays: {text}");
        let at = |what: &str| text.find(what).unwrap_or_else(|| panic!("{what}: {text}"));
        let order = [
            "More from local",
            "local/qwen",
            "local/phi",
            "More from claude",
            "claude/haiku",
        ];
        assert!(
            order.windows(2).all(|two| at(two[0]) < at(two[1])),
            "{text}"
        );
        assert!(text.contains("adds the model to"), "{text}");

        // One that has nothing says why.
        panel.offered(&offer("local", &[], "It did not answer."));
        let text = text_of(&panel, 40);
        assert!(
            text.contains("on this machine. It did not answer."),
            "{text}"
        );
        assert!(!text.contains("local/qwen"), "{text}");
    }

    /// Enter leaves it to the keeper where such a move is kept, and Tab
    /// saves it as the default.
    #[test]
    fn a_model_that_is_not_configured_is_asked_for_by_its_full_name() {
        for (keys, keep) in [
            (vec![KeyCode::End, KeyCode::Enter], None),
            (
                vec![KeyCode::End, KeyCode::Tab, KeyCode::Enter],
                Some(Keep::Saved),
            ),
        ] {
            let mut panel = providers_open();
            panel.offered(&offer("claude", &["haiku"], ""));
            let last = keys.into_iter().map(|code| panel.key(press(code))).last();
            let wanted = Change {
                named: "provider".to_string(),
                value: "claude/haiku".to_string(),
                keep,
            };
            assert_eq!(last, Some(Did::Ask(Ask::Change(wanted))));
        }
    }

    /// Letters shorten the list to what has them, and the mark is always on
    /// something shown. The first Esc brings the whole list back.
    #[test]
    fn typing_finds_a_model_in_a_long_list() {
        let mut panel = providers_open();
        let kind = |panel: &mut Panel, typed: &str| {
            for letter in typed.chars() {
                assert_eq!(panel.key(press(KeyCode::Char(letter))), Did::Stay);
            }
        };
        kind(&mut panel, "Qjk");
        assert_eq!(panel.key(press(KeyCode::Enter)), Did::Stay, "nothing yet");
        let text = text_of(&panel, 40);
        assert!(text.contains("nothing has that"), "{text}");
        assert!(text.contains("Asking for its models…"), "{text}");

        // An answer that has it is found when it comes.
        panel.offered(&offer("local", &["phi", "qjk-7b", "qjk-70b"], ""));
        panel.offered(&offer(
            "claude",
            &["haiku"],
            "Not in your configuration yet.",
        ));
        let text = text_of(&panel, 40);
        assert!(text.contains("› local/qjk-7b"), "{text}");
        assert!(text.contains("Find  Qjk   2 of "), "{text}");
        assert!(!text.contains("phi") && !text.contains("claude"), "{text}");
        panel.key(press(KeyCode::Down));
        panel.key(press(KeyCode::Down));
        assert!(text_of(&panel, 40).contains("› local/qjk-70b"));

        panel.key(press(KeyCode::Esc));
        let text = text_of(&panel, 40);
        assert!(text.contains("› local/qjk-70b"), "the mark stays: {text}");
        assert!(
            text.contains("claude/haiku") && !text.contains("Find"),
            "{text}"
        );

        kind(&mut panel, "claude haikuu");
        panel.key(press(KeyCode::Backspace));
        let Did::Ask(Ask::Change(change)) = panel.key(press(KeyCode::Enter)) else {
            panic!("the only one left is chosen");
        };
        assert_eq!(change.value, "claude/haiku");
    }

    /// A name that was copied is searched for. The line break behind it does
    /// not choose what it found.
    #[test]
    fn a_pasted_name_is_searched_for() {
        let mut panel = providers_open();
        panel.offered(&offer("local", &["phi", "qwen"], ""));
        panel.pasted("\n  local/\u{200b}qwen\nand more\n");
        let text = text_of(&panel, 40);
        assert!(text.contains("› local/qwen"), "{text}");
        assert!(text.contains("Find  local/qwen   1 of "), "{text}");

        let mut list = Panel::new(a_sheet(), None);
        let before = list.clone();
        list.pasted("effort");
        assert_eq!(list, before, "nothing is searched there");
    }

    /// With more models than rows, the list moves and what the choice
    /// means stays in view.
    #[test]
    fn a_long_list_keeps_where_the_choice_is_kept_in_view() {
        let mut panel = providers_open();
        let names: Vec<String> = (0..300).map(|n| format!("model-{n}")).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        panel.offered(&offer("local", &names, ""));
        for _ in 0..12 {
            panel.key(press(KeyCode::PageDown));
        }
        let text = text_of(&panel, 14);
        assert_eq!(text.lines().count(), 14, "{text}");
        assert!(text.contains("› local/model-119"), "{text}");
        assert!(
            text.contains("Keep it for") && text.contains("every chat"),
            "{text}"
        );
    }

    /// The words on a list come from the answer: its age when the service
    /// gave no new one, and why.
    #[test]
    fn an_old_list_says_how_old_it_is() {
        use crate::facade::{ModelList, NotListed};
        use crate::llm::ListedModel;
        let time = |text: &str| EventTime::parse_rfc3339(text).expect("a time");
        let mut listed = ListedModel::named("qwen").with_label("Qwen 3");
        listed.bytes = Some(4_700_000_000);
        let last = ModelList {
            models: vec![listed, ListedModel::named("two words")],
            at: time("2026-01-01T00:00:00Z"),
            from: ProviderLocation::ThisMachine,
        };
        let answer = ProviderModels {
            provider: "local".to_string(),
            listed: Err(NotListed {
                why: "It is not running.".to_string(),
                remedy: None,
                last: Some(last),
            }),
        };
        let offer = Offer::of(&answer, &[], time("2026-01-01T00:05:00Z"));
        assert_eq!(
            offer.models,
            [("local/qwen".to_string(), "Qwen 3 · 4.7 GB".to_string())]
        );
        assert_eq!(offer.said, "It is not running. This list is 5 minutes old.");
    }
}
