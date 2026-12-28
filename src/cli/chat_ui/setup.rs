//! The first run: choosing a model when none is set up.
//!
//! A chat started at a terminal with no provider configured used to end
//! with an error and a hint, and reaching a prompt took a newcomer several
//! tries. Here the chat shows what [`first_model`](crate::first_model)
//! found on the machine, asks which to use, and hands the choice back to be
//! written as a configuration file.
//!
//! The asking is a small state machine, [`Setup`], with no terminal in it.
//! An actor owns the terminal while it is up, as the chat's screen does
//! after it: keys and the answer of a server that was asked for its models
//! are messages to it, and it draws the machine's rows after each.

use std::io::Stdout;

use acton_reactive::prelude::*;
use crossterm::event::{Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use tokio::sync::{mpsc, watch};

use crate::error::ActonAIError;
use crate::first_model::{
    AddressProblem, Asked, Choice, Choosing, FirstModel, ListedModel, Machine, ModelsListed, Notes,
    Provider, Server, ServerAnswer, Todo,
};
use crate::input::only_visible;

use super::keyboard::read_terminal;
use super::live::{rows_below_the_cursor, Input, TerminalLost, TerminalMode};
use super::painter::Painter;
use super::screen::Frame;
use super::text::{Line, Tone};

/// The most models listed at once. A longer list moves with the choice.
const LIST_ROWS: usize = 8;

/// The rows every step is given, the tallest step's: a list of
/// [`LIST_ROWS`] models with its question above and its keys below.
pub(crate) const FRAME_ROWS: usize = LIST_ROWS + 4;

/// The address offered for a server of the person's own.
const USUAL_SERVER: &str = "http://localhost:8080/v1";

/// What this machine has that a chat could use.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Found {
    /// What was found on it.
    pub machine: Machine,
    /// The file a choice for every project would be written to, as a
    /// person would write its path. `None` when it cannot be offered: the
    /// file is there already, or this system has no place for it.
    pub home: Option<String>,
}

/// The provider as a sentence names it.
#[must_use]
pub(crate) const fn title(provider: &Provider) -> &'static str {
    match provider {
        Provider::Anthropic => "Anthropic",
        Provider::Openai => "OpenAI",
        Provider::Server(Server::Ollama(_)) => "Ollama",
        Provider::Server(Server::OpenaiCompatible(_)) => "your server",
    }
}

/// What the person settled on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chosen {
    /// Who serves the model.
    pub provider: Provider,
    /// The model's name.
    pub model: String,
    /// Whether the choice is for every project on this machine, or for the
    /// folder the chat was started in.
    pub everywhere: bool,
}

/// How the asking ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// A model was chosen.
    Chosen(Chosen),
    /// The person wants to sign in with ChatGPT and use their plan. The
    /// sign-in happens outside this screen, where the terminal can show an
    /// address that can be copied.
    SignIn,
    /// The person left without choosing.
    Left,
}

/// Where in the asking the person is.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Step {
    /// Which provider. `note` says why the last choice went nowhere.
    Provider { at: usize, note: Option<String> },
    /// The address of a server of their own. Nothing typed yet shows an
    /// example, which Enter takes. `note` says what was wrong with the
    /// last address.
    Address { text: String, note: Option<String> },
    /// A server is being asked for its models.
    Looking { server: Server },
    /// Which of a provider's models.
    Model {
        provider: Provider,
        models: Vec<ListedModel>,
        at: usize,
    },
    /// The name of a model, typed.
    Named {
        provider: Provider,
        text: String,
        note: &'static str,
    },
    /// Where the choice is kept.
    Place {
        provider: Provider,
        model: String,
        at: usize,
    },
}

/// The asking itself: what is on the rows, and what each key does to it.
#[derive(Debug)]
pub(crate) struct Setup {
    /// What was found, and which server was asked last. Its rules are the
    /// library's, so every front end keeps them.
    choosing: Choosing,
    /// See [`Found::home`].
    home: Option<String>,
    step: Step,
    /// What the library is to do and was not yet sent.
    todo: Option<Todo>,
    outcome: Option<Outcome>,
}

/// The providers offered, in the order of their rows.
const PROVIDERS: usize = 5;

/// The row of the ChatGPT plan among them.
const PLAN_ROW: usize = 3;

impl Setup {
    pub(crate) fn new(found: Found) -> Self {
        // The choice starts on what works without anything else to do.
        let at = match found.machine.suggested() {
            Some(Provider::Anthropic) => 1,
            Some(Provider::Openai) => 2,
            Some(Provider::Server(_)) | None => 0,
        };
        let mut choosing = Choosing::default();
        choosing.found(found.machine);
        Self {
            choosing,
            home: found.home,
            step: Step::Provider { at, note: None },
            todo: None,
            outcome: None,
        }
    }

    /// How the asking ended, once it has.
    pub(crate) fn outcome(&self) -> Option<&Outcome> {
        self.outcome.as_ref()
    }

    /// What the library is to do, once per asking.
    pub(crate) fn take_todo(&mut self) -> Option<Todo> {
        self.todo.take()
    }

    /// A server answered, or did not.
    pub(crate) fn listed(&mut self, server: &Server, answer: ServerAnswer) {
        // The person may have gone back and asked for something else since.
        if !self.choosing.listed(server.clone(), answer.clone()) {
            return;
        }
        if let (ServerAnswer::Unreachable, Server::OpenaiCompatible(address)) = (&answer, server) {
            // The address is theirs to correct, where they typed it.
            self.step = Step::Address {
                text: address.to_string(),
                note: Some(format!(
                    "No server answers at {address}. Check the address and that the server \
                     is running, then press Enter to try again."
                )),
            };
            return;
        }
        let wants_key = answer == ServerAnswer::WantsKey;
        let models = match answer {
            ServerAnswer::Models(models) => Some(models),
            ServerAnswer::NotAList | ServerAnswer::WantsKey | ServerAnswer::Unreachable => None,
        };
        let provider = Provider::Server(server.clone());
        self.step = match server {
            Server::Ollama(address) => match models {
                Some(models) if !models.is_empty() => Step::Model {
                    provider,
                    models,
                    at: 0,
                },
                Some(_) => Step::Provider {
                    at: 0,
                    note: Some(
                        "Ollama is running and has no models yet. Pull one in another \
                             terminal, for example `ollama pull qwen3`, then press Enter here \
                             to look again."
                            .to_string(),
                    ),
                },
                None => Step::Provider {
                    at: 0,
                    note: Some(format!(
                        "No Ollama server answers at {address}. Start it in another \
                             terminal with `ollama serve`, then press Enter here to look again."
                    )),
                },
            },
            Server::OpenaiCompatible(_) => match models {
                Some(models) if !models.is_empty() => Step::Model {
                    provider,
                    models,
                    at: 0,
                },
                Some(_) => Step::Named {
                    provider,
                    text: String::new(),
                    note: "The server lists no models. Type the name of the one to use.",
                },
                None if wants_key => Step::Named {
                    provider,
                    text: String::new(),
                    note: "The server wants an API key, so it did not list its models. Type \
                               the name of the one to use. The file this writes has no key: put \
                               yours in an environment variable and name that variable as \
                               `api_key_env` under [providers.server] before you chat.",
                },
                None => Step::Named {
                    provider,
                    text: String::new(),
                    note: "The server did not answer with a list of models. Type the name \
                               of the one to use, or press Esc to go back.",
                },
            },
        };
    }

    /// One key.
    pub(crate) fn key(&mut self, key: KeyEvent) {
        if self.outcome.is_some() || key.kind == KeyEventKind::Release {
            return;
        }
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Char('c' | 'd') if control => self.outcome = Some(Outcome::Left),
            KeyCode::Esc => self.back(),
            KeyCode::Up => self.step_by(false),
            KeyCode::Down | KeyCode::Tab => self.step_by(true),
            KeyCode::Enter => self.enter(),
            KeyCode::Backspace => {
                if let Step::Address { text, .. } | Step::Named { text, .. } = &mut self.step {
                    text.pop();
                }
            }
            KeyCode::Char(c) if !control => match &mut self.step {
                Step::Address { text, .. } | Step::Named { text, .. } => {
                    if !c.is_control() {
                        text.push(c);
                    }
                }
                // In a list, `k` and `j` move as the arrows do.
                _ => match c {
                    'k' => self.step_by(false),
                    'j' => self.step_by(true),
                    _ => {}
                },
            },
            _ => {}
        }
    }

    /// Text pasted into a field.
    pub(crate) fn paste(&mut self, pasted: &str) {
        if let Step::Address { text, .. } | Step::Named { text, .. } = &mut self.step {
            // A pasted line often ends in a line break and starts with a
            // space; neither is part of what was meant.
            text.push_str(only_visible(pasted).trim());
        }
    }

    fn step_by(&mut self, down: bool) {
        let (at, count) = match &mut self.step {
            Step::Provider { at, note } => {
                // What was said about the last choice is not about this one.
                *note = None;
                (at, PROVIDERS)
            }
            Step::Model { at, models, .. } => (at, models.len()),
            Step::Place { at, .. } => (at, 2),
            _ => return,
        };
        if count == 0 {
            return;
        }
        *at = if down {
            (*at + 1) % count
        } else {
            (*at + count - 1) % count
        };
    }

    /// Esc goes back to the first question, and leaves from there.
    fn back(&mut self) {
        self.todo = None;
        self.choosing.choose(Choice::LetGo);
        match &self.step {
            Step::Provider { .. } => self.outcome = Some(Outcome::Left),
            Step::Looking {
                server: Server::OpenaiCompatible(address),
            } => {
                self.step = Step::Address {
                    text: address.to_string(),
                    note: None,
                };
            }
            _ => {
                self.step = Step::Provider { at: 0, note: None };
            }
        }
    }

    fn enter(&mut self) {
        let step = self.step.clone();
        match step {
            Step::Provider { at, .. } => self.provider_chosen(at),
            Step::Address { text, .. } => {
                // Nothing typed takes the example that is shown.
                let typed = match text.trim() {
                    "" => USUAL_SERVER,
                    typed => typed,
                };
                self.look(Choice::AskAt(typed.to_owned()));
                if let Asked::Refused(wrong) = self.choosing.view().server {
                    self.step = Step::Address {
                        text,
                        note: Some(what_is_wrong(wrong)),
                    };
                }
            }
            Step::Looking { .. } => {}
            Step::Model {
                provider,
                models,
                at,
            } => {
                if let Some(model) = models.get(at) {
                    self.settle_on(provider, model.name.clone());
                }
            }
            Step::Named { provider, text, .. } => {
                let model = text.trim().to_string();
                if !model.is_empty() {
                    self.settle_on(provider, model);
                }
            }
            Step::Place {
                provider,
                model,
                at,
            } => {
                self.outcome = Some(Outcome::Chosen(Chosen {
                    provider,
                    model,
                    everywhere: at == 0,
                }));
            }
        }
    }

    fn look(&mut self, choice: Choice) {
        self.todo = self.choosing.choose(choice);
        if let Asked::Asking(server) = &self.choosing.view().server {
            self.step = Step::Looking {
                server: server.clone(),
            };
        }
    }

    /// What was found on this machine. The first question is asked after
    /// it was looked at.
    fn machine(&self) -> &Machine {
        static NOT_LOOKED_AT: std::sync::LazyLock<Machine> =
            std::sync::LazyLock::new(Machine::default);
        self.choosing
            .view()
            .machine
            .as_ref()
            .unwrap_or(&NOT_LOOKED_AT)
    }

    /// The model is known. Where to keep the choice is asked only when
    /// there are two places it could go.
    fn settle_on(&mut self, provider: Provider, model: String) {
        if self.home.is_some() {
            self.step = Step::Place {
                provider,
                model,
                at: 0,
            };
        } else {
            self.outcome = Some(Outcome::Chosen(Chosen {
                provider,
                model,
                everywhere: false,
            }));
        }
    }

    fn provider_chosen(&mut self, at: usize) {
        match at {
            0 => {
                let server = Server::Ollama(self.machine().ollama_address.clone());
                match self.machine().ollama.clone() {
                    Some(models) if !models.is_empty() => {
                        self.step = Step::Model {
                            provider: Provider::Server(server),
                            models,
                            at: 0,
                        };
                    }
                    // It may have been started, or given a model, since it
                    // was last asked.
                    _ => self.look(Choice::Ask(server)),
                }
            }
            1 => self.hosted_chosen(at, Provider::Anthropic),
            2 => self.hosted_chosen(at, Provider::Openai),
            PLAN_ROW => self.outcome = Some(Outcome::SignIn),
            _ => {
                self.step = Step::Address {
                    text: String::new(),
                    note: None,
                };
            }
        }
    }

    /// A provider with a key was chosen: it needs the key, and then a
    /// model.
    fn hosted_chosen(&mut self, at: usize, provider: Provider) {
        let known = provider.known_models();
        self.step = if !self.choosing.can_use(&provider) {
            let name = title(&provider);
            let variable = provider.key_variable().unwrap_or_default();
            Step::Provider {
                at,
                note: Some(format!(
                    "{name} needs an API key in {variable}, and this shell has none. Press Esc, \
                     set it, and start the chat again, or choose another."
                )),
            }
        } else if known.is_empty() {
            Step::Named {
                provider,
                text: String::new(),
                note: "Type the name of the OpenAI model to use.",
            }
        } else {
            Step::Model {
                provider,
                models: known.iter().copied().map(ListedModel::named).collect(),
                at: 0,
            }
        };
    }

    /// The rows to show in a window `width` columns wide and `height` rows
    /// high. Every step has as many rows, so the question stays where it
    /// is while the rows under it change.
    pub(crate) fn frame(&self, width: usize, height: usize) -> Frame {
        let width = width.max(1);
        let list_rows = LIST_ROWS.min(height.saturating_sub(6)).max(1);
        let mut rows = Vec::new();
        let mut caret = None;
        let heading = |text: String| Line::of(Tone::Strong, format!("  {text}"));
        let option = |chosen: bool, name: &str, detail: &str, pad: usize| {
            // A name with nothing after it is not padded: a terminal made
            // narrower would wrap the spaces into a row of their own.
            let pad = if detail.is_empty() { 0 } else { pad };
            let mut line = if chosen {
                Line::plain("  ")
                    .with(Tone::Brand, "› ")
                    .with(Tone::Strong, format!("{name:<pad$}"))
            } else {
                Line::plain(format!("    {name:<pad$}"))
            };
            if !detail.is_empty() {
                line.push(Tone::Dim, format!("  {detail}"));
            }
            line
        };
        let said = |note: &str| Line::dim(format!("  {note}")).wrap_with_indent(width, 2);
        let keys = |back: &str| Line::dim(format!("  ↑↓ choose · enter select · esc {back}"));
        // A field shows the end of a text longer than the row, where the
        // typing is.
        let field = |rows: &mut Vec<Line>, text: &str| {
            let room = width.saturating_sub(5).max(1);
            let mut shown: Vec<char> = Vec::new();
            let mut columns = 0;
            for c in text.chars().rev() {
                let wide = super::text::width(c.encode_utf8(&mut [0; 4]));
                if columns + wide > room {
                    break;
                }
                columns += wide;
                shown.push(c);
            }
            let shown: String = shown.into_iter().rev().collect();
            let caret = (rows.len(), 4 + columns);
            rows.push(
                Line::plain("  ")
                    .with(Tone::Brand, "› ")
                    .with(Tone::Plain, shown),
            );
            caret
        };
        match &self.step {
            Step::Provider { at, note } => {
                rows.push(heading("Which model should the chat use?".to_string()));
                rows.push(Line::new());
                let found = self.machine();
                let ollama = match &found.ollama {
                    Some(models) if models.is_empty() => {
                        "running on this machine · no models yet".to_string()
                    }
                    Some(models) if models.len() == 1 => {
                        "running on this machine · 1 model".to_string()
                    }
                    Some(models) => format!("running on this machine · {} models", models.len()),
                    None => "not running on this machine".to_string(),
                };
                let key = |provider: Provider| {
                    let variable = provider.key_variable().unwrap_or_default();
                    if found.has_key(&provider) {
                        format!("{variable} is set")
                    } else {
                        format!("{variable} is not set")
                    }
                };
                let options = [
                    ("Ollama", ollama),
                    ("Anthropic", key(Provider::Anthropic)),
                    ("OpenAI", key(Provider::Openai)),
                    (
                        "ChatGPT",
                        "sign in with your Plus or Pro plan · no API key".to_string(),
                    ),
                    ("Another OpenAI-compatible server…", String::new()),
                ];
                for (row, (name, detail)) in options.iter().enumerate() {
                    rows.push(option(row == *at, name, detail, 9));
                }
                rows.push(Line::new());
                if let Some(note) = note {
                    rows.extend(said(note));
                    rows.push(Line::new());
                }
                rows.push(keys("leave"));
            }
            Step::Address { text, note } => {
                rows.push(heading("Where is the server?".to_string()));
                rows.extend(said(
                    "Its address with the path of its API, as an OpenAI client would be given.",
                ));
                rows.push(Line::new());
                let at = field(&mut rows, text);
                caret = Some(at);
                if text.is_empty() {
                    // An example, where the typing will go. It is not in
                    // the box: the first character typed takes its place.
                    if let Some(row) = rows.last_mut() {
                        row.push(Tone::Dim, USUAL_SERVER);
                    }
                }
                rows.push(Line::new());
                if let Some(note) = note {
                    rows.extend(said(note));
                    rows.push(Line::new());
                }
                rows.push(Line::dim(if text.is_empty() {
                    "  type or paste an address · enter takes the one shown · esc back"
                } else {
                    "  enter continue · esc back"
                }));
            }
            Step::Looking { server } => {
                let asking = match server {
                    Server::Ollama(_) => "Looking for Ollama",
                    Server::OpenaiCompatible(_) => "Asking the server for its models",
                };
                rows.push(heading(asking.to_string()));
                rows.push(Line::dim(format!("  {}", server.address())));
                rows.push(Line::new());
                rows.push(Line::dim("  esc back"));
            }
            Step::Model {
                provider,
                models,
                at,
            } => {
                rows.push(heading(format!("Which model of {}?", title(provider))));
                rows.push(Line::new());
                let pad = models
                    .iter()
                    .map(|model| super::text::width(&model.name))
                    .max()
                    .unwrap_or(0);
                // A long list shows the rows around the choice.
                let first = at
                    .saturating_sub(list_rows - 1)
                    .min(models.len().saturating_sub(list_rows));
                let after = models.len().saturating_sub(first + list_rows);
                for (row, model) in models.iter().enumerate().skip(first).take(list_rows) {
                    let detail = model.bytes.map(size).unwrap_or_default();
                    rows.push(option(row == *at, &model.name, &detail, pad));
                }
                rows.push(match (first, after) {
                    (0, 0) => Line::new(),
                    (above, 0) => Line::dim(format!("    {above} more above")),
                    (0, below) => Line::dim(format!("    {below} more below")),
                    (above, below) => {
                        Line::dim(format!("    {above} more above · {below} more below"))
                    }
                });
                rows.push(keys("back"));
            }
            Step::Named {
                provider,
                text,
                note,
            } => {
                rows.push(heading(format!("Which model of {}?", title(provider))));
                rows.extend(said(note));
                rows.push(Line::new());
                caret = Some(field(&mut rows, text));
                rows.push(Line::new());
                rows.push(Line::dim("  enter continue · esc back"));
            }
            Step::Place { model, at, .. } => {
                rows.push(heading(format!("Keep {model} as the model for what?")));
                rows.push(Line::new());
                let home = self.home.as_deref().unwrap_or_default();
                // Every project comes first: an answer kept for one folder is
                // asked for again in the next.
                rows.push(option(
                    *at == 0,
                    "Every project",
                    &format!("writes {home}"),
                    16,
                ));
                rows.push(option(
                    *at == 1,
                    "This folder",
                    "writes ./acton-ai.toml",
                    16,
                ));
                rows.push(Line::new());
                rows.push(keys("back"));
            }
        }
        let mut rows: Vec<Line> = rows.into_iter().map(|row| row.fit(width)).collect();
        let full = FRAME_ROWS.min(height.max(1));
        // In a window too low for a step, its empty rows go first, from
        // the bottom up: what is asked and what can be chosen stay.
        while rows.len() > full {
            let Some(empty) = rows.iter().rposition(|row| row.width() == 0) else {
                break;
            };
            rows.remove(empty);
            if let Some((row, _)) = caret.as_mut().filter(|(row, _)| *row > empty) {
                *row -= 1;
            }
        }
        while rows.len() < full {
            rows.push(Line::new());
        }
        Frame { rows, caret }
    }
}

/// What to tell the person about an address that cannot be used.
fn what_is_wrong(problem: AddressProblem) -> String {
    let why = match problem {
        AddressProblem::Spaces => "An address has no spaces in it.",
        AddressProblem::SeveralAddresses => "That reads as more than one address.",
        AddressProblem::Scheme => "The address has to start with http:// or https://.",
        AddressProblem::NoHost => "The address names no server.",
        AddressProblem::HoldsSignIn => {
            "An address with a name or password in it is not written to the file."
        }
        AddressProblem::HoldsQuery => "Leave out the part after the ? or #: it can hold a key.",
        AddressProblem::NotAnAddress => "That is not an address a server can be reached at.",
    };
    format!("{why} An address looks like {USUAL_SERVER}.")
}

/// A size on disk in the unit a person would say it in.
pub(super) fn size(bytes: u64) -> String {
    const GB: u64 = 1_000_000_000;
    const MB: u64 = 1_000_000;
    if bytes >= GB {
        // One decimal, rounded.
        let tenths = (bytes + GB / 20) / (GB / 10);
        format!("{}.{} GB", tenths / 10, tenths % 10)
    } else {
        format!("{} MB", ((bytes + MB / 2) / MB).max(1))
    }
}

/// The actor that owns the terminal while the person chooses.
#[acton_actor(no_default)]
struct SetupScreen {
    setup: Setup,
    painter: Painter<Stdout>,
    width: usize,
    height: usize,
    /// Where the outcome goes, once.
    done: Option<mpsc::Sender<Outcome>>,
    /// The actor that asks a server for its models.
    first_model: Option<ActorHandle>,
}

impl Default for SetupScreen {
    fn default() -> Self {
        Self {
            setup: Setup::new(Found::default()),
            painter: Painter::new(std::io::stdout(), (80, 24), FRAME_ROWS, false),
            width: 80,
            height: 24,
            done: None,
            first_model: None,
        }
    }
}

impl SetupScreen {
    /// Brings the terminal up to date, and reports the outcome when there
    /// is one. Returns what the library is to do.
    fn settle(&mut self) -> Option<Todo> {
        if let Some(outcome) = self.setup.outcome() {
            if let Some(done) = self.done.take() {
                // The rows come off the terminal before anyone is told, so
                // what is said about the choice lands where they were.
                self.painter.close();
                self.painter.flush();
                // The one place in the queue is this message's.
                let _ = done.try_send(outcome.clone());
            }
            return None;
        }
        self.painter
            .paint(&self.setup.frame(self.width, self.height));
        self.painter.flush();
        self.setup.take_todo()
    }
}

/// The first rows are due.
#[acton_message]
struct Draw;

fn handle_messages(screen: &mut ManagedActor<Idle, SetupScreen>) {
    screen.mutate_on_sync::<Draw>(|actor, _ctx| {
        actor.model.settle();
    });
    screen.mutate_on::<Input>(|actor, ctx| {
        let model = &mut actor.model;
        for (event, _) in &ctx.message().events {
            match event {
                Event::Key(key) => model.setup.key(*key),
                Event::Paste(text) => model.setup.paste(text),
                Event::Resize(width, height) => {
                    model.width = usize::from(*width).max(1);
                    model.height = usize::from(*height).max(1);
                }
                _ => {}
            }
        }
        model.painter.resized(
            model.width,
            model.height,
            ctx.message().cursor_row.map(usize::from),
        );
        // The answer comes to this mailbox. A key that goes back is not
        // held up by a server that may never answer.
        let todo = model.settle();
        let to = model.first_model.as_ref().map(ActorHandle::reply_address);
        let desk = to.map(|to| actor.handle().create_envelope(Some(to)));
        Reply::pending(async move {
            if let (Some(todo), Some(desk)) = (todo, desk) {
                // The file is written once this screen is off the terminal.
                todo.send(&desk, &Notes::default()).await;
            }
        })
    });
    screen.mutate_on_sync::<ModelsListed>(|actor, ctx| {
        let ModelsListed { server, answer } = ctx.message().clone();
        actor.model.setup.listed(&server, answer);
        actor.model.settle();
    });
    screen.mutate_on_sync::<TerminalLost>(|actor, _ctx| {
        if let Some(done) = actor.model.done.take() {
            let _ = done.try_send(Outcome::Left);
        }
    });
}

/// Asks the person which model to use, on the terminal, under whatever is
/// on it.
///
/// # Errors
///
/// Fails when the terminal cannot be set up.
pub async fn run(
    actors: &mut ActorRuntime,
    first_model: &FirstModel,
    found: Found,
) -> Result<Outcome, ActonAIError> {
    let (width, height) = match crossterm::terminal::size() {
        Ok((width, height)) if width > 0 && height > 0 => (width, height),
        _ => (80, 24),
    };
    let (done, mut heard) = mpsc::channel(1);
    let (open, closed) = watch::channel(());

    let mode = TerminalMode::enter()?;
    let mut screen = actors.new_actor::<SetupScreen>();
    screen.model = SetupScreen {
        setup: Setup::new(found),
        // The question goes where the cursor is and stays there: the
        // painter is told of only as many rows as the question takes, and
        // has none to spare to move it down the window by.
        painter: Painter::new(
            std::io::stdout(),
            (usize::from(width), usize::from(height)),
            rows_below_the_cursor(height).min(FRAME_ROWS),
            crate::cli::output::OutputWriter::use_colors_on_stdout(),
        )
        .with_violet(super::painter::terminal_shows_256_colors()),
        width: usize::from(width),
        height: usize::from(height),
        done: Some(done),
        first_model: Some(first_model.handle().clone()),
    };
    handle_messages(&mut screen);
    let screen = screen.start().await;
    screen.send(Draw).await;
    // Nobody pastes a picture here.
    let (_, asks) = mpsc::unbounded_channel();
    read_terminal(&screen, closed, asks);

    let outcome = heard.recv().await.unwrap_or(Outcome::Left);

    drop(open);
    let _ = screen.stop().await;
    drop(mode);
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::first_model::ServerAddress;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    /// The server that is to be asked for its models now.
    fn lookup(setup: &mut Setup) -> Option<Server> {
        setup.take_todo().map(|todo| match todo {
            Todo::List(server) => server,
            other => panic!("nothing but servers is asked here: {other:?}"),
        })
    }

    fn typed(setup: &mut Setup, text: &str) {
        for c in text.chars() {
            setup.key(key(KeyCode::Char(c)));
        }
    }

    /// The rows with something on them.
    fn rows(setup: &Setup) -> Vec<String> {
        let mut rows: Vec<String> = setup.frame(100, 30).rows.iter().map(Line::text).collect();
        while rows.last().is_some_and(String::is_empty) {
            rows.pop();
        }
        rows
    }

    fn found(machine: Machine) -> Found {
        Found {
            machine,
            home: Some("~/.config/acton-ai/config.toml".to_string()),
        }
    }

    fn local(names: &[&str]) -> Found {
        let models = names
            .iter()
            .map(|name| ListedModel::named(*name).with_bytes(2_500_000_000));
        found(Machine {
            ollama: Some(models.collect()),
            ..Machine::default()
        })
    }

    fn nothing() -> Found {
        found(Machine::default())
    }

    fn ollama() -> Server {
        Server::Ollama(ServerAddress::usual_ollama())
    }

    fn server(address: &str) -> Server {
        Server::OpenaiCompatible(ServerAddress::parse(address).expect("an address"))
    }

    #[test]
    fn the_first_question_says_what_the_machine_has() {
        let setup = Setup::new(local(&["qwen3:4b", "gemma4:26b"]));
        assert_eq!(
            rows(&setup),
            [
                "  Which model should the chat use?",
                "",
                "  › Ollama     running on this machine · 2 models",
                "    Anthropic  ANTHROPIC_API_KEY is not set",
                "    OpenAI     OPENAI_API_KEY is not set",
                "    ChatGPT    sign in with your Plus or Pro plan · no API key",
                "    Another OpenAI-compatible server…",
                "",
                "  ↑↓ choose · enter select · esc leave",
            ]
        );
    }

    #[test]
    fn a_local_model_is_three_presses_of_enter_away() {
        let mut setup = Setup::new(local(&["qwen3:4b", "gemma4:26b"]));
        setup.key(key(KeyCode::Enter));
        assert_eq!(rows(&setup)[0], "  Which model of Ollama?");
        assert_eq!(rows(&setup)[2], "  › qwen3:4b    2.5 GB");
        setup.key(key(KeyCode::Down));
        setup.key(key(KeyCode::Enter));
        assert_eq!(
            rows(&setup),
            [
                "  Keep gemma4:26b as the model for what?",
                "",
                "  › Every project     writes ~/.config/acton-ai/config.toml",
                "    This folder       writes ./acton-ai.toml",
                "",
                "  ↑↓ choose · enter select · esc back",
            ]
        );
        setup.key(key(KeyCode::Enter));
        assert_eq!(
            setup.outcome(),
            Some(&Outcome::Chosen(Chosen {
                provider: Provider::Server(ollama()),
                model: "gemma4:26b".to_string(),
                everywhere: true,
            }))
        );
    }

    #[test]
    fn the_choice_can_be_kept_for_one_folder() {
        let mut setup = Setup::new(local(&["qwen3:4b"]));
        setup.key(key(KeyCode::Enter));
        setup.key(key(KeyCode::Enter));
        setup.key(key(KeyCode::Down));
        setup.key(key(KeyCode::Enter));
        assert!(matches!(
            setup.outcome(),
            Some(Outcome::Chosen(Chosen {
                everywhere: false,
                ..
            }))
        ));
    }

    #[test]
    fn with_one_place_to_keep_the_choice_the_place_is_not_asked() {
        let mut setup = Setup::new(Found {
            home: None,
            ..local(&["qwen3:4b"])
        });
        setup.key(key(KeyCode::Enter));
        setup.key(key(KeyCode::Enter));
        assert!(matches!(
            setup.outcome(),
            Some(Outcome::Chosen(Chosen {
                everywhere: false,
                ..
            }))
        ));
    }

    #[test]
    fn a_provider_without_its_key_says_which_key_and_stays_on_the_question() {
        let mut setup = Setup::new(nothing());
        setup.key(key(KeyCode::Down));
        setup.key(key(KeyCode::Enter));
        assert_eq!(setup.outcome(), None);
        let shown = rows(&setup);
        assert_eq!(shown[3], "  › Anthropic  ANTHROPIC_API_KEY is not set");
        assert!(
            shown[8].starts_with("  Anthropic needs an API key in ANTHROPIC_API_KEY"),
            "{shown:?}"
        );
        // Moving on takes what was said about that choice away.
        setup.key(key(KeyCode::Down));
        setup.key(key(KeyCode::Enter));
        let shown = rows(&setup);
        assert!(
            shown[8].starts_with("  OpenAI needs an API key in OPENAI_API_KEY"),
            "{shown:?}"
        );
        setup.key(key(KeyCode::Up));
        assert_eq!(rows(&setup).len(), 9);
    }

    #[test]
    fn ollama_that_is_not_running_is_looked_for_again_on_enter() {
        let mut setup = Setup::new(nothing());
        assert_eq!(
            rows(&setup)[2],
            "  › Ollama     not running on this machine"
        );
        setup.key(key(KeyCode::Enter));
        let asked = lookup(&mut setup).expect("it is asked again");
        assert_eq!(asked, ollama());
        assert_eq!(rows(&setup)[0], "  Looking for Ollama");
        // Still not there.
        setup.listed(&asked, ServerAnswer::Unreachable);
        let shown = rows(&setup);
        assert!(
            shown[8].starts_with("  No Ollama server answers at http://localhost:11434."),
            "{shown:?}"
        );
        assert_eq!(setup.outcome(), None);

        // Started meanwhile, with nothing pulled.
        setup.key(key(KeyCode::Enter));
        let asked = lookup(&mut setup).expect("asked again");
        setup.listed(&asked, ServerAnswer::Models(Vec::new()));
        let shown = rows(&setup);
        assert_eq!(
            shown[2],
            "  › Ollama     running on this machine · no models yet"
        );
        assert!(shown[8].contains("ollama pull"), "{shown:?}");

        // And with a model.
        setup.key(key(KeyCode::Enter));
        let asked = lookup(&mut setup).expect("asked again");
        setup.listed(
            &asked,
            ServerAnswer::Models(vec![ListedModel::named("qwen3:4b")]),
        );
        assert_eq!(rows(&setup)[2], "  › qwen3:4b");
    }

    #[test]
    fn with_an_openai_key_the_model_is_typed() {
        let mut setup = Setup::new(found(Machine {
            openai_key: true,
            ..Machine::default()
        }));
        // The choice starts on the provider that needs nothing more.
        assert_eq!(rows(&setup)[4], "  › OpenAI     OPENAI_API_KEY is set");
        setup.key(key(KeyCode::Enter));
        // An empty name is not a model.
        setup.key(key(KeyCode::Enter));
        assert_eq!(rows(&setup)[0], "  Which model of OpenAI?");
        typed(&mut setup, "gpt-x");
        setup.key(key(KeyCode::Backspace));
        typed(&mut setup, "y");
        let frame = setup.frame(100, 30);
        assert_eq!(frame.rows[3].text(), "  › gpt-y");
        assert_eq!(frame.caret, Some((3, 9)));
        setup.key(key(KeyCode::Enter));
        setup.key(key(KeyCode::Enter));
        assert_eq!(
            setup.outcome(),
            Some(&Outcome::Chosen(Chosen {
                provider: Provider::Openai,
                model: "gpt-y".to_string(),
                everywhere: true,
            }))
        );
    }

    #[test]
    fn with_an_anthropic_key_its_models_are_listed_newest_first() {
        let mut setup = Setup::new(found(Machine {
            anthropic_key: true,
            ..Machine::default()
        }));
        setup.key(key(KeyCode::Enter));
        let known = Provider::Anthropic.known_models();
        let listed: Vec<String> = rows(&setup)[2..2 + known.len()]
            .iter()
            .map(|row| row.trim_start_matches([' ', '›']).to_string())
            .collect();
        assert_eq!(listed, known);
    }

    #[test]
    fn a_server_of_ones_own_is_asked_for_its_models() {
        let mut setup = Setup::new(nothing());
        setup.key(key(KeyCode::Up));
        setup.key(key(KeyCode::Enter));
        // The example is shown where the typing goes, and is not in the box.
        assert_eq!(rows(&setup)[3], format!("  › {USUAL_SERVER}"));
        assert_eq!(setup.frame(100, 30).caret, Some((3, 4)));
        setup.paste(" http://127.0.0.1:\u{200B}18892/v1/\n\u{FEFF}");
        assert_eq!(rows(&setup)[3], "  › http://127.0.0.1:18892/v1/");
        setup.key(key(KeyCode::Enter));
        let asked = lookup(&mut setup).expect("the server is asked");
        assert_eq!(asked, server("http://127.0.0.1:18892/v1"));
        assert_eq!(lookup(&mut setup), None, "asked once");

        // An answer for an address the person has left is not theirs.
        setup.listed(&server("http://elsewhere/v1"), ServerAnswer::NotAList);
        assert_eq!(rows(&setup)[0], "  Asking the server for its models");

        setup.listed(
            &asked,
            ServerAnswer::Models(vec![ListedModel::named("gemma-4-26b")]),
        );
        assert_eq!(rows(&setup)[2], "  › gemma-4-26b");
        setup.key(key(KeyCode::Enter));
        setup.key(key(KeyCode::Enter));
        assert_eq!(
            setup.outcome(),
            Some(&Outcome::Chosen(Chosen {
                provider: Provider::Server(server("http://127.0.0.1:18892/v1")),
                model: "gemma-4-26b".to_string(),
                everywhere: true,
            }))
        );
    }

    #[test]
    fn a_server_that_lists_nothing_has_its_model_typed() {
        let mut setup = Setup::new(nothing());
        setup.key(key(KeyCode::Up));
        setup.key(key(KeyCode::Enter));
        setup.key(key(KeyCode::Enter));
        let asked = lookup(&mut setup).expect("an address");
        // Going back while it is asked returns to the address as typed.
        setup.key(key(KeyCode::Esc));
        assert_eq!(rows(&setup)[0], "  Where is the server?");
        setup.key(key(KeyCode::Enter));
        let asked_again = lookup(&mut setup).expect("asked again");
        assert_eq!(asked, asked_again);
        setup.listed(&asked, ServerAnswer::NotAList);
        assert!(
            rows(&setup)[1].contains("did not answer"),
            "{:?}",
            rows(&setup)
        );
        typed(&mut setup, "my-model");
        setup.key(key(KeyCode::Enter));
        assert_eq!(rows(&setup)[0], "  Keep my-model as the model for what?");
    }

    #[test]
    fn esc_goes_back_and_then_leaves() {
        let mut setup = Setup::new(local(&["qwen3:4b"]));
        setup.key(key(KeyCode::Enter));
        setup.key(key(KeyCode::Esc));
        assert_eq!(rows(&setup)[0], "  Which model should the chat use?");
        assert_eq!(setup.outcome(), None);
        setup.key(key(KeyCode::Esc));
        assert_eq!(setup.outcome(), Some(&Outcome::Left));

        let mut setup = Setup::new(nothing());
        setup.key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL));
        assert_eq!(setup.outcome(), Some(&Outcome::Left));
    }

    #[test]
    fn a_long_list_of_models_moves_with_the_choice() {
        let names: Vec<String> = (1..=20).map(|n| format!("model-{n:02}")).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let mut setup = Setup::new(local(&names));
        setup.key(key(KeyCode::Enter));
        let shown = rows(&setup);
        assert_eq!(shown.len(), FRAME_ROWS);
        assert_eq!(shown[2 + LIST_ROWS], "    12 more below");
        for _ in 0..10 {
            setup.key(key(KeyCode::Down));
        }
        let shown = rows(&setup);
        assert_eq!(shown[2 + LIST_ROWS], "    3 more above · 9 more below");
        assert_eq!(shown[1 + LIST_ROWS], "  › model-11  2.5 GB");
        // Up from the first row goes to the last.
        let mut setup = Setup::new(local(&names));
        setup.key(key(KeyCode::Enter));
        setup.key(key(KeyCode::Up));
        let shown = rows(&setup);
        assert_eq!(shown[1 + LIST_ROWS], "  › model-20  2.5 GB");
        assert_eq!(shown[2 + LIST_ROWS], "    12 more above");
    }

    #[test]
    fn the_chatgpt_plan_is_chosen_without_a_key_and_ends_the_asking() {
        let mut setup = Setup::new(nothing());
        for _ in 0..PLAN_ROW {
            setup.key(key(KeyCode::Down));
        }
        assert!(rows(&setup)[2 + PLAN_ROW].starts_with("  › ChatGPT"));
        setup.key(key(KeyCode::Enter));
        assert_eq!(setup.outcome(), Some(&Outcome::SignIn));
    }

    #[test]
    fn every_step_has_as_many_rows_and_none_is_wider_than_the_window() {
        let mut setup = Setup::new(local(&["qwen3:4b"]));
        for step in 0..3 {
            for (width, height) in [(100, 30), (30, 30), (60, 8)] {
                let frame = setup.frame(width, height);
                assert_eq!(frame.rows.len(), FRAME_ROWS.min(height), "step {step}");
                for row in frame.rows {
                    assert!(row.width() <= width, "{:?}", row.text());
                }
            }
            setup.key(key(KeyCode::Enter));
        }
    }

    #[test]
    fn a_text_too_long_for_its_field_shows_its_end() {
        let mut setup = Setup::new(nothing());
        setup.key(key(KeyCode::Up));
        setup.key(key(KeyCode::Enter));
        typed(&mut setup, "/a/very/long/path/that/goes/on");
        let frame = setup.frame(20, 30);
        let (row, column) = frame.caret.expect("somewhere to type");
        assert_eq!(frame.rows[row].text(), "  › th/that/goes/on");
        assert_eq!(column, 19, "the caret keeps a column of its own");
    }

    #[test]
    fn a_size_is_said_as_a_person_would() {
        assert_eq!(size(2_497_293_803), "2.5 GB");
        assert_eq!(size(640_000_000), "640 MB");
        assert_eq!(size(1), "1 MB");
    }

    #[test]
    fn a_server_that_wants_a_key_says_so_and_names_the_setting() {
        let mut setup = Setup::new(nothing());
        setup.key(key(KeyCode::Up));
        setup.key(key(KeyCode::Enter));
        setup.key(key(KeyCode::Enter));
        let asked = lookup(&mut setup).expect("an address");
        setup.listed(&asked, ServerAnswer::WantsKey);
        let said = rows(&setup).join(" ");
        assert!(said.contains("wants an API key"), "{said}");
        assert!(said.contains("`api_key_env`"), "{said}");
    }

    fn at_the_address(setup: &mut Setup) {
        setup.key(key(KeyCode::Up));
        setup.key(key(KeyCode::Enter));
    }

    #[test]
    fn enter_on_an_untouched_address_takes_the_example() {
        let mut setup = Setup::new(nothing());
        at_the_address(&mut setup);
        setup.key(key(KeyCode::Enter));
        assert_eq!(lookup(&mut setup), Some(server(USUAL_SERVER)));
    }

    #[test]
    fn typing_an_address_replaces_the_example() {
        let mut setup = Setup::new(nothing());
        at_the_address(&mut setup);
        typed(&mut setup, "http://box:9000/v1");
        assert_eq!(rows(&setup)[3], "  › http://box:9000/v1");
        setup.key(key(KeyCode::Enter));
        assert_eq!(lookup(&mut setup), Some(server("http://box:9000/v1")));
    }

    #[test]
    fn an_address_that_is_not_one_is_said_so_where_it_was_typed() {
        for wrong in [
            "http://localhost:8080/v1http://127.0.0.1:18931/v1",
            "localhost:8080/v1",
            "ftp://box/v1",
            "http://",
            "http://a b/v1",
            "box",
            "http://me:hunter2@box/v1",
            "http://box/v1?key=hunter2",
        ] {
            let mut setup = Setup::new(nothing());
            at_the_address(&mut setup);
            typed(&mut setup, wrong);
            setup.key(key(KeyCode::Enter));
            assert_eq!(lookup(&mut setup), None, "{wrong}");
            let shown = rows(&setup);
            assert_eq!(shown[0], "  Where is the server?", "{wrong}");
            assert_eq!(shown[3], format!("  › {wrong}"), "what was typed stays");
            let said = shown[5..].join(" ");
            let said: Vec<&str> = said.split_whitespace().collect();
            assert!(
                said.join(" ").contains("An address looks like"),
                "{wrong}: {shown:?}"
            );
        }
    }

    #[test]
    fn a_server_that_cannot_be_reached_is_said_so_at_its_address() {
        let mut setup = Setup::new(nothing());
        at_the_address(&mut setup);
        typed(&mut setup, "http://127.0.0.1:1/v1");
        setup.key(key(KeyCode::Enter));
        let asked = lookup(&mut setup).expect("asked");
        setup.listed(&asked, ServerAnswer::Unreachable);
        let shown = rows(&setup);
        assert_eq!(shown[0], "  Where is the server?");
        assert_eq!(shown[3], "  › http://127.0.0.1:1/v1");
        assert!(
            shown[5].starts_with("  No server answers at http://127.0.0.1:1/v1."),
            "{shown:?}"
        );
        // Enter tries the same address again.
        setup.key(key(KeyCode::Enter));
        assert_eq!(lookup(&mut setup), Some(asked));
    }
    #[test]
    fn a_late_answer_does_not_pull_someone_back_who_has_moved_on() {
        let mut setup = Setup::new(local(&["qwen3:4b"]));
        at_the_address(&mut setup);
        typed(&mut setup, "http://127.0.0.1:1/v1");
        setup.key(key(KeyCode::Enter));
        let asked = lookup(&mut setup).expect("asked");
        // They do not wait: back to the address, back to the providers,
        // and on to Ollama's models.
        setup.key(key(KeyCode::Esc));
        setup.key(key(KeyCode::Esc));
        setup.key(key(KeyCode::Enter));
        let before = rows(&setup);
        assert_eq!(before[0], "  Which model of Ollama?");
        for late in [
            ServerAnswer::Unreachable,
            ServerAnswer::NotAList,
            ServerAnswer::WantsKey,
            ServerAnswer::Models(Vec::new()),
        ] {
            setup.listed(&asked, late);
            assert_eq!(rows(&setup), before);
        }
    }
}
