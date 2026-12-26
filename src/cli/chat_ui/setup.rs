//! The first run: choosing a model when none is set up.
//!
//! A chat started at a terminal with no provider configured used to end
//! with an error and a hint, and reaching a prompt took a newcomer several
//! tries. Here the chat looks at what the machine already has (a local
//! Ollama server and its models, API keys in the environment), asks which
//! to use, and hands the choice back to be written as a configuration file.
//!
//! The asking is a small state machine, [`Setup`], with no terminal in it.
//! An actor owns the terminal while it is up, as the chat's screen does
//! after it: keys and the answer of a server being asked for its models are
//! messages to it, and it draws the machine's rows after each.

use std::io::Stdout;
use std::time::Duration;

use acton_reactive::prelude::*;
use crossterm::event::{Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use tokio::sync::{mpsc, watch};

use crate::actor_host::ActorHost;
use crate::cli::first_run::{is_set, ANTHROPIC_KEY, OPENAI_KEY};
use crate::error::ActonAIError;

use super::live::{read_terminal, rows_below_the_cursor, Input, TerminalLost, TerminalMode};
use super::painter::Painter;
use super::screen::Frame;
use super::text::{Line, Tone};

/// How long the Ollama server on this machine has to say what it holds. It
/// is asked before anything is shown, so the wait is the person's.
const LOCAL_ANSWER: Duration = Duration::from_millis(800);

/// How long a server the person named has to list its models.
const SERVER_ANSWER: Duration = Duration::from_secs(4);

/// The most models listed at once. A longer list moves with the choice.
const LIST_ROWS: usize = 8;

/// The rows every step is given, the tallest step's: a list of
/// [`LIST_ROWS`] models with its question above and its keys below.
pub(crate) const FRAME_ROWS: usize = LIST_ROWS + 4;

/// The address offered for a server of the person's own.
const USUAL_SERVER: &str = "http://localhost:8080/v1";

/// The Anthropic models offered, newest and most capable first.
const ANTHROPIC_MODELS: [&str; 3] = ["claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5"];

/// A model a server says it has.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Listed {
    /// The name the server knows it by.
    pub name: String,
    /// Its size on disk, when the server says.
    pub bytes: Option<u64>,
}

/// What this machine has that a chat could use.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Found {
    /// The models of the Ollama server on this machine. `None` when none
    /// answers.
    pub ollama: Option<Vec<Listed>>,
    /// Where that server is, or would be.
    pub ollama_address: String,
    /// Whether `ANTHROPIC_API_KEY` holds something.
    pub anthropic_key: bool,
    /// Whether `OPENAI_API_KEY` holds something.
    pub openai_key: bool,
    /// The file a choice for every project would be written to, as a
    /// person would write its path. `None` when it cannot be offered: the
    /// file is there already, or this system has no place for it.
    pub home: Option<String>,
}

/// Who serves the model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Provider {
    /// The Ollama server at this address.
    Ollama {
        /// Its address, without a path.
        address: String,
    },
    /// Anthropic's API.
    Anthropic,
    /// OpenAI's API.
    Openai,
    /// Another server that speaks OpenAI's API.
    Server {
        /// Its address, with the path its API is under.
        address: String,
    },
}

impl Provider {
    /// The provider as a sentence names it.
    #[must_use]
    pub fn title(&self) -> &'static str {
        match self {
            Self::Ollama { .. } => "Ollama",
            Self::Anthropic => "Anthropic",
            Self::Openai => "OpenAI",
            Self::Server { .. } => "your server",
        }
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

/// What a server asked for its models said.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Heard {
    /// The models it holds.
    Models(Vec<Listed>),
    /// Nothing that reads as a list of models.
    Nothing,
    /// Nothing at all: no server took the request.
    Unreachable,
    /// That it answers only to a key.
    WantsKey,
}

impl From<Option<Vec<Listed>>> for Heard {
    fn from(models: Option<Vec<Listed>>) -> Self {
        models.map_or(Self::Nothing, Self::Models)
    }
}

/// A server to ask for its models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Lookup {
    /// The Ollama server on this machine, which did not answer or had
    /// nothing when it was first asked.
    Ollama { address: String },
    /// A server the person named.
    Server { address: String },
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
    Looking { what: Lookup },
    /// Which of a provider's models.
    Model {
        provider: Provider,
        models: Vec<Listed>,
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
    found: Found,
    step: Step,
    /// A server whose models are wanted and not yet asked for.
    lookup: Option<Lookup>,
    outcome: Option<Outcome>,
}

/// The providers offered, in the order of their rows.
const PROVIDERS: usize = 5;

/// The row of the ChatGPT plan among them.
const PLAN_ROW: usize = 3;

impl Setup {
    pub(crate) fn new(found: Found) -> Self {
        // The choice starts on what works without anything else to do.
        let has_local = found
            .ollama
            .as_ref()
            .is_some_and(|models| !models.is_empty());
        let at = match (has_local, found.anthropic_key, found.openai_key) {
            (true, _, _) => 0,
            (_, true, _) => 1,
            (_, _, true) => 2,
            _ => 0,
        };
        Self {
            found,
            step: Step::Provider { at, note: None },
            lookup: None,
            outcome: None,
        }
    }

    /// How the asking ended, once it has.
    pub(crate) fn outcome(&self) -> Option<&Outcome> {
        self.outcome.as_ref()
    }

    /// A server to ask for its models, once per asking.
    pub(crate) fn take_lookup(&mut self) -> Option<Lookup> {
        self.lookup.take()
    }

    /// A server answered, or did not: `models` is what it listed.
    pub(crate) fn listed(&mut self, what: &Lookup, heard: impl Into<Heard>) {
        // The person may have gone back and asked for something else since.
        if !matches!(&self.step, Step::Looking { what: asked } if asked == what) {
            return;
        }
        let heard = heard.into();
        let wants_key = heard == Heard::WantsKey;
        if let (Heard::Unreachable, Lookup::Server { address }) = (&heard, what) {
            // The address is theirs to correct, where they typed it.
            self.step = Step::Address {
                text: address.clone(),
                note: Some(format!(
                    "No server answers at {address}. Check the address and that the server \
                     is running, then press Enter to try again."
                )),
            };
            return;
        }
        let models = match heard {
            Heard::Models(models) => Some(models),
            Heard::Nothing | Heard::Unreachable | Heard::WantsKey => None,
        };
        self.step = match what {
            Lookup::Ollama { address } => {
                self.found.ollama.clone_from(&models);
                match models {
                    Some(models) if !models.is_empty() => Step::Model {
                        provider: Provider::Ollama {
                            address: address.clone(),
                        },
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
                }
            }
            Lookup::Server { address } => {
                let provider = Provider::Server {
                    address: address.clone(),
                };
                match models {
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
                }
            }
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
            text.extend(pasted.trim().chars().filter(|c| !c.is_control()));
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
        self.lookup = None;
        match &self.step {
            Step::Provider { .. } => self.outcome = Some(Outcome::Left),
            Step::Looking {
                what: Lookup::Server { address },
            } => {
                self.step = Step::Address {
                    text: address.clone(),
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
                match server_address(typed) {
                    Ok(address) => self.look(Lookup::Server { address }),
                    Err(wrong) => {
                        self.step = Step::Address {
                            text,
                            note: Some(wrong),
                        };
                    }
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

    fn look(&mut self, what: Lookup) {
        self.lookup = Some(what.clone());
        self.step = Step::Looking { what };
    }

    /// The model is known. Where to keep the choice is asked only when
    /// there are two places it could go.
    fn settle_on(&mut self, provider: Provider, model: String) {
        if self.found.home.is_some() {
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
        let needs = |name: &str, variable: &str| Step::Provider {
            at,
            note: Some(format!(
                "{name} needs an API key in {variable}, and this shell has none. Press Esc, \
                 set it, and start the chat again, or choose another."
            )),
        };
        match at {
            0 => match self.found.ollama.clone() {
                Some(models) if !models.is_empty() => {
                    self.step = Step::Model {
                        provider: Provider::Ollama {
                            address: self.found.ollama_address.clone(),
                        },
                        models,
                        at: 0,
                    };
                }
                // It may have been started, or given a model, since it was
                // last asked.
                _ => self.look(Lookup::Ollama {
                    address: self.found.ollama_address.clone(),
                }),
            },
            1 if !self.found.anthropic_key => self.step = needs("Anthropic", ANTHROPIC_KEY),
            1 => {
                self.step = Step::Model {
                    provider: Provider::Anthropic,
                    models: ANTHROPIC_MODELS
                        .iter()
                        .map(|name| Listed {
                            name: (*name).to_string(),
                            bytes: None,
                        })
                        .collect(),
                    at: 0,
                };
            }
            2 if !self.found.openai_key => self.step = needs("OpenAI", OPENAI_KEY),
            2 => {
                self.step = Step::Named {
                    provider: Provider::Openai,
                    text: String::new(),
                    note: "Type the name of the OpenAI model to use.",
                };
            }
            PLAN_ROW => self.outcome = Some(Outcome::SignIn),
            _ => {
                self.step = Step::Address {
                    text: String::new(),
                    note: None,
                };
            }
        }
    }

    /// The rows to show in a window `width` columns wide and `height` rows
    /// high. Every step has as many rows, so the question stays where it
    /// is while the rows under it change.
    pub(crate) fn frame(&self, width: usize, height: usize) -> Frame {
        let width = width.max(1);
        let list_rows = LIST_ROWS.min(height.saturating_sub(6)).max(1);
        let mut rows = Vec::new();
        let mut caret = None;
        let title = |text: String| Line::of(Tone::Strong, format!("  {text}"));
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
                rows.push(title("Which model should the chat use?".to_string()));
                rows.push(Line::new());
                let found = &self.found;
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
                let key = |set: bool, variable: &str| {
                    if set {
                        format!("{variable} is set")
                    } else {
                        format!("{variable} is not set")
                    }
                };
                let options = [
                    ("Ollama", ollama),
                    ("Anthropic", key(found.anthropic_key, ANTHROPIC_KEY)),
                    ("OpenAI", key(found.openai_key, OPENAI_KEY)),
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
                rows.push(title("Where is the server?".to_string()));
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
            Step::Looking { what } => {
                let (asking, address) = match what {
                    Lookup::Ollama { address } => ("Looking for Ollama", address),
                    Lookup::Server { address } => ("Asking the server for its models", address),
                };
                rows.push(title(asking.to_string()));
                rows.push(Line::dim(format!("  {address}")));
                rows.push(Line::new());
                rows.push(Line::dim("  esc back"));
            }
            Step::Model {
                provider,
                models,
                at,
            } => {
                rows.push(title(format!("Which model of {}?", provider.title())));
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
                rows.push(title(format!("Which model of {}?", provider.title())));
                rows.extend(said(note));
                rows.push(Line::new());
                caret = Some(field(&mut rows, text));
                rows.push(Line::new());
                rows.push(Line::dim("  enter continue · esc back"));
            }
            Step::Place { model, at, .. } => {
                rows.push(title(format!("Keep {model} as the model for what?")));
                rows.push(Line::new());
                let home = self.found.home.as_deref().unwrap_or_default();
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

/// The address of a server as it is written down, or what is wrong with
/// what was typed: one `http` or `https` address with a host.
fn server_address(typed: &str) -> Result<String, String> {
    let typed = typed.trim().trim_end_matches('/');
    let wrong = |why: &str| Err(format!("{why} An address looks like {USUAL_SERVER}."));
    if typed.chars().any(char::is_whitespace) {
        return wrong("An address has no spaces in it.");
    }
    if typed.matches("://").count() > 1 {
        return wrong("That reads as more than one address.");
    }
    let Ok(parsed) = url::Url::parse(typed) else {
        return wrong("That is not an address a server can be reached at.");
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return wrong("The address has to start with http:// or https://.");
    }
    if parsed.host_str().is_none_or(str::is_empty) {
        return wrong("The address names no server.");
    }
    Ok(typed.to_string())
}

/// A size on disk in the unit a person would say it in.
fn size(bytes: u64) -> String {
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

/// Where the Ollama server on this machine is: `OLLAMA_HOST` as Ollama
/// itself reads it, or its usual address.
fn ollama_address(host: Option<&str>) -> String {
    let host = host
        .map(str::trim)
        .filter(|host| !host.is_empty())
        .unwrap_or("localhost");
    let (scheme, rest) = host.split_once("://").unwrap_or(("http", host));
    let rest = rest.trim_end_matches('/');
    // A server told to listen on every address is reached on this one, and
    // so is one given a port and no host.
    let every = ["0.0.0.0", "[::]"]
        .iter()
        .find_map(|every| rest.strip_prefix(every))
        .filter(|port| port.is_empty() || port.starts_with(':'));
    let rest = match every {
        Some(port) => format!("localhost{port}"),
        None if rest.is_empty() || rest.starts_with(':') => format!("localhost{rest}"),
        None => rest.to_string(),
    };
    if rest
        .rsplit_once(':')
        .is_some_and(|(_, port)| port.parse::<u16>().is_ok())
    {
        format!("{scheme}://{rest}")
    } else {
        format!("{scheme}://{rest}:11434")
    }
}

/// Looks at what this machine has for a chat to use. `home` is where a
/// choice for every project would be written, when that can be offered.
pub(crate) async fn look_around(home: Option<String>) -> Found {
    let ollama_address = ollama_address(std::env::var("OLLAMA_HOST").ok().as_deref());
    Found {
        ollama: ollama_models(&ollama_address).await,
        ollama_address,
        anthropic_key: is_set(ANTHROPIC_KEY),
        openai_key: is_set(OPENAI_KEY),
        home,
    }
}

/// The models an Ollama server holds, or `None` when none answers there.
async fn ollama_models(address: &str) -> Option<Vec<Listed>> {
    // The server is on this machine or one the person named, never behind
    // a proxy set for the wider network.
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(LOCAL_ANSWER)
        .build()
        .ok()?;
    let answer = client
        .get(format!("{address}/api/tags"))
        .send()
        .await
        .ok()?;
    let answer: serde_json::Value = answer.error_for_status().ok()?.json().await.ok()?;
    Some(models_in(&answer, "models", "name"))
}

/// The models a server that speaks OpenAI's API lists, or `None` when it
/// does not answer with a list.
///
/// It is asked without a key. The key in the environment is OpenAI's, and
/// an address someone typed is not sent it.
async fn server_models(address: &str) -> Heard {
    let Ok(client) = reqwest::Client::builder().timeout(SERVER_ANSWER).build() else {
        return Heard::Nothing;
    };
    let Ok(answer) = client.get(format!("{address}/models")).send().await else {
        return Heard::Unreachable;
    };
    if wants_key(answer.status().as_u16()) {
        return Heard::WantsKey;
    }
    let Ok(answer) = answer.error_for_status() else {
        return Heard::Nothing;
    };
    match answer.json::<serde_json::Value>().await {
        Ok(answer) if answer.get("data").is_some() => {
            Heard::Models(models_in(&answer, "data", "id"))
        }
        _ => Heard::Nothing,
    }
}

/// Whether a status says the request lacked a key the server asks for.
fn wants_key(status: u16) -> bool {
    matches!(status, 401 | 403)
}

/// The models in a server's answer: the entries of `list`, each named by
/// its `name` field.
fn models_in(answer: &serde_json::Value, list: &str, name: &str) -> Vec<Listed> {
    answer
        .get(list)
        .and_then(serde_json::Value::as_array)
        .map(|models| {
            models
                .iter()
                // A model that only turns text into numbers cannot chat.
                .filter(|model| !embeds(model, name))
                .filter_map(|model| {
                    Some(Listed {
                        name: plain_name(model.get(name)?.as_str()?)?,
                        bytes: model.get("size").and_then(serde_json::Value::as_u64),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// A model's name as a server gave it, when it is one a person could have
/// typed. A name is shown on the terminal and written to a file, and what
/// a server sends is not trusted with either: one with a control character
/// or a direction override in it is left out of the list.
fn plain_name(name: &str) -> Option<String> {
    (!name.trim().is_empty() && super::text::printable(name) == name).then(|| name.to_string())
}

/// Whether a server's entry is an embedding model, by the family Ollama
/// reports for it or by its name.
fn embeds(model: &serde_json::Value, name: &str) -> bool {
    let family = model
        .pointer("/details/family")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    let name = model
        .get(name)
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    family.contains("bert") || name.to_lowercase().contains("embed")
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
    /// Ends when the asking is over, so a server still being waited for
    /// is let go of.
    leash: Option<watch::Receiver<()>>,
}

impl Default for SetupScreen {
    fn default() -> Self {
        Self {
            setup: Setup::new(Found::default()),
            painter: Painter::new(std::io::stdout(), (80, 24), FRAME_ROWS, false),
            width: 80,
            height: 24,
            done: None,
            leash: None,
        }
    }
}

impl SetupScreen {
    /// Brings the terminal up to date, and reports the outcome when there
    /// is one. Returns a server to ask for its models.
    fn settle(&mut self) -> Option<Lookup> {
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
        self.setup.take_lookup()
    }
}

/// The first rows are due.
#[acton_message]
struct Draw;

/// A server asked for its models has answered, or has not.
#[acton_message]
struct Answered {
    what: Lookup,
    heard: Heard,
}

/// Asks a server for its models off the mailbox: the wait for one that may
/// never answer must not hold up the key that goes back.
///
/// The wait is on the leash: once the person has left or chosen, nobody
/// wants the answer, and stopping the actor must not wait for it.
fn look(screen: &ActorHandle, what: Lookup, leash: Option<watch::Receiver<()>>) {
    let me = screen.clone();
    screen.tracker().spawn(async move {
        let asking = async {
            match &what {
                Lookup::Ollama { address } => ollama_models(address).await.into(),
                Lookup::Server { address } => server_models(address).await,
            }
        };
        let heard = match leash {
            Some(mut leash) => tokio::select! {
                heard = asking => heard,
                // The sender is only ever dropped: this ends when it is.
                _ = leash.changed() => return,
            },
            None => asking.await,
        };
        me.send(Answered { what, heard }).await;
    });
}

fn handle_messages(screen: &mut ManagedActor<Idle, SetupScreen>) {
    screen.mutate_on_sync::<Draw>(|actor, _ctx| {
        actor.model.settle();
    });
    screen.mutate_on_sync::<Input>(|actor, ctx| {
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
        if let Some(what) = model.settle() {
            let leash = actor.model.leash.clone();
            look(actor.handle(), what, leash);
        }
    });
    screen.mutate_on_sync::<Answered>(|actor, ctx| {
        let Answered { what, heard } = ctx.message().clone();
        actor.model.setup.listed(&what, heard);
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
/// Fails when the actors or the terminal cannot be set up.
pub async fn run(found: Found) -> Result<Outcome, ActonAIError> {
    let (_host, mut actors) = ActorHost::launch().await?;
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
        leash: Some(closed.clone()),
    };
    handle_messages(&mut screen);
    let screen = screen.start().await;
    screen.send(Draw).await;
    read_terminal(&screen, closed);

    let outcome = heard.recv().await.unwrap_or(Outcome::Left);

    drop(open);
    let _ = screen.stop().await;
    drop(mode);
    let _ = actors.shutdown_all().await;
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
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

    fn local(names: &[&str]) -> Found {
        Found {
            ollama: Some(
                names
                    .iter()
                    .map(|name| Listed {
                        name: (*name).to_string(),
                        bytes: Some(2_500_000_000),
                    })
                    .collect(),
            ),
            ollama_address: "http://localhost:11434".to_string(),
            home: Some("~/.config/acton-ai/config.toml".to_string()),
            ..Found::default()
        }
    }

    fn nothing() -> Found {
        Found {
            ollama_address: "http://localhost:11434".to_string(),
            home: Some("~/.config/acton-ai/config.toml".to_string()),
            ..Found::default()
        }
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
                provider: Provider::Ollama {
                    address: "http://localhost:11434".to_string()
                },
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
        let asked = setup.take_lookup().expect("it is asked again");
        assert_eq!(
            asked,
            Lookup::Ollama {
                address: "http://localhost:11434".to_string()
            }
        );
        assert_eq!(rows(&setup)[0], "  Looking for Ollama");
        // Still not there.
        setup.listed(&asked, None);
        let shown = rows(&setup);
        assert!(
            shown[8].starts_with("  No Ollama server answers at http://localhost:11434."),
            "{shown:?}"
        );
        assert_eq!(setup.outcome(), None);

        // Started meanwhile, with nothing pulled.
        setup.key(key(KeyCode::Enter));
        let asked = setup.take_lookup().expect("asked again");
        setup.listed(&asked, Some(Vec::new()));
        let shown = rows(&setup);
        assert_eq!(
            shown[2],
            "  › Ollama     running on this machine · no models yet"
        );
        assert!(shown[8].contains("ollama pull"), "{shown:?}");

        // And with a model.
        setup.key(key(KeyCode::Enter));
        let asked = setup.take_lookup().expect("asked again");
        setup.listed(
            &asked,
            Some(vec![Listed {
                name: "qwen3:4b".to_string(),
                bytes: None,
            }]),
        );
        assert_eq!(rows(&setup)[2], "  › qwen3:4b");
    }

    #[test]
    fn with_an_openai_key_the_model_is_typed() {
        let mut setup = Setup::new(Found {
            openai_key: true,
            ..nothing()
        });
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
        let mut setup = Setup::new(Found {
            anthropic_key: true,
            ..nothing()
        });
        setup.key(key(KeyCode::Enter));
        assert_eq!(rows(&setup)[2], format!("  › {}", ANTHROPIC_MODELS[0]));
        assert_eq!(
            ANTHROPIC_MODELS[0],
            crate::cli::first_run::DEFAULT_ANTHROPIC_MODEL
        );
    }

    #[test]
    fn a_server_of_ones_own_is_asked_for_its_models() {
        let mut setup = Setup::new(nothing());
        setup.key(key(KeyCode::Up));
        setup.key(key(KeyCode::Enter));
        // The example is shown where the typing goes, and is not in the box.
        assert_eq!(rows(&setup)[3], format!("  › {USUAL_SERVER}"));
        assert_eq!(setup.frame(100, 30).caret, Some((3, 4)));
        setup.paste(" http://127.0.0.1:18892/v1/\n");
        assert_eq!(rows(&setup)[3], "  › http://127.0.0.1:18892/v1/");
        setup.key(key(KeyCode::Enter));
        let asked = setup.take_lookup().expect("the server is asked");
        assert_eq!(
            asked,
            Lookup::Server {
                address: "http://127.0.0.1:18892/v1".to_string()
            }
        );
        assert_eq!(setup.take_lookup(), None, "asked once");

        // An answer for an address the person has left is not theirs.
        setup.listed(
            &Lookup::Server {
                address: "http://elsewhere/v1".to_string(),
            },
            None,
        );
        assert_eq!(rows(&setup)[0], "  Asking the server for its models");

        setup.listed(
            &asked,
            Some(vec![Listed {
                name: "gemma-4-26b".to_string(),
                bytes: None,
            }]),
        );
        assert_eq!(rows(&setup)[2], "  › gemma-4-26b");
        setup.key(key(KeyCode::Enter));
        setup.key(key(KeyCode::Enter));
        assert_eq!(
            setup.outcome(),
            Some(&Outcome::Chosen(Chosen {
                provider: Provider::Server {
                    address: "http://127.0.0.1:18892/v1".to_string()
                },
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
        let asked = setup.take_lookup().expect("an address");
        // Going back while it is asked returns to the address as typed.
        setup.key(key(KeyCode::Esc));
        assert_eq!(rows(&setup)[0], "  Where is the server?");
        setup.key(key(KeyCode::Enter));
        let asked_again = setup.take_lookup().expect("asked again");
        assert_eq!(asked, asked_again);
        setup.listed(&asked, None);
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
    fn the_local_server_is_found_where_ollama_itself_would_listen() {
        assert_eq!(ollama_address(None), "http://localhost:11434");
        assert_eq!(ollama_address(Some("")), "http://localhost:11434");
        assert_eq!(
            ollama_address(Some("127.0.0.1:11500")),
            "http://127.0.0.1:11500"
        );
        assert_eq!(ollama_address(Some("0.0.0.0")), "http://localhost:11434");
        assert_eq!(
            ollama_address(Some("0.0.0.0:8000")),
            "http://localhost:8000"
        );
        assert_eq!(ollama_address(Some(":11500")), "http://localhost:11500");
        assert_eq!(ollama_address(Some("[::]")), "http://localhost:11434");
        assert_eq!(ollama_address(Some("[::]:8000")), "http://localhost:8000");
        assert_eq!(ollama_address(Some("[::1]")), "http://[::1]:11434");
        assert_eq!(ollama_address(Some("[::1]:8000")), "http://[::1]:8000");
        assert_eq!(ollama_address(Some("http://")), "http://localhost:11434");
        assert_eq!(
            ollama_address(Some("https://box.example/")),
            "https://box.example:11434"
        );
    }

    #[test]
    fn a_servers_answer_is_read_for_names_and_sizes() {
        let tags = serde_json::json!({ "models": [
            { "name": "qwen3:4b", "size": 2_500_000_000_u64 },
            { "no_name": true },
        ]});
        assert_eq!(
            models_in(&tags, "models", "name"),
            [Listed {
                name: "qwen3:4b".to_string(),
                bytes: Some(2_500_000_000)
            }]
        );
        let mixed = serde_json::json!({ "models": [
            { "name": "nomic-embed-text:latest", "size": 274_302_450 },
            { "name": "all-minilm:latest", "details": { "family": "bert" } },
            { "name": "gemma4:26b", "details": { "family": "gemma4" } },
        ]});
        let names: Vec<String> = models_in(&mixed, "models", "name")
            .into_iter()
            .map(|model| model.name)
            .collect();
        assert_eq!(names, ["gemma4:26b"], "embedding models cannot chat");
        let listed = serde_json::json!({ "data": [{ "id": "gemma" }] });
        assert_eq!(
            models_in(&listed, "data", "id"),
            [Listed {
                name: "gemma".to_string(),
                bytes: None
            }]
        );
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
        let asked = setup.take_lookup().expect("an address");
        setup.listed(&asked, Heard::WantsKey);
        let said = rows(&setup).join(" ");
        assert!(said.contains("wants an API key"), "{said}");
        assert!(said.contains("`api_key_env`"), "{said}");
        assert!(wants_key(401) && wants_key(403));
        assert!(!wants_key(404) && !wants_key(200));
    }

    #[test]
    fn a_name_that_could_act_on_the_terminal_is_left_out_of_the_list() {
        let answer = serde_json::json!({ "data": [
            { "id": "fine-model" },
            { "id": "bad\u{1b}[2Jmodel" },
            { "id": "bad\rmodel" },
            { "id": "bad\u{202e}model" },
            { "id": "  " },
        ]});
        let names: Vec<String> = models_in(&answer, "data", "id")
            .into_iter()
            .map(|model| model.name)
            .collect();
        assert_eq!(names, ["fine-model"]);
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
        assert_eq!(
            setup.take_lookup(),
            Some(Lookup::Server {
                address: USUAL_SERVER.to_string()
            })
        );
    }

    #[test]
    fn typing_an_address_replaces_the_example() {
        let mut setup = Setup::new(nothing());
        at_the_address(&mut setup);
        typed(&mut setup, "http://box:9000/v1");
        assert_eq!(rows(&setup)[3], "  › http://box:9000/v1");
        setup.key(key(KeyCode::Enter));
        assert_eq!(
            setup.take_lookup(),
            Some(Lookup::Server {
                address: "http://box:9000/v1".to_string()
            })
        );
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
        ] {
            let mut setup = Setup::new(nothing());
            at_the_address(&mut setup);
            typed(&mut setup, wrong);
            setup.key(key(KeyCode::Enter));
            assert_eq!(setup.take_lookup(), None, "{wrong}");
            let shown = rows(&setup);
            assert_eq!(shown[0], "  Where is the server?", "{wrong}");
            assert_eq!(shown[3], format!("  › {wrong}"), "what was typed stays");
            assert!(
                shown[5].contains("An address looks like"),
                "{wrong}: {shown:?}"
            );
        }
        assert_eq!(
            server_address(" https://box.example/api/v1/ "),
            Ok("https://box.example/api/v1".to_string())
        );
        assert_eq!(
            server_address("http://[::1]:8080/v1"),
            Ok("http://[::1]:8080/v1".to_string())
        );
    }

    #[test]
    fn a_server_that_cannot_be_reached_is_said_so_at_its_address() {
        let mut setup = Setup::new(nothing());
        at_the_address(&mut setup);
        typed(&mut setup, "http://127.0.0.1:1/v1");
        setup.key(key(KeyCode::Enter));
        let asked = setup.take_lookup().expect("asked");
        setup.listed(&asked, Heard::Unreachable);
        let shown = rows(&setup);
        assert_eq!(shown[0], "  Where is the server?");
        assert_eq!(shown[3], "  › http://127.0.0.1:1/v1");
        assert!(
            shown[5].starts_with("  No server answers at http://127.0.0.1:1/v1."),
            "{shown:?}"
        );
        // Enter tries the same address again.
        setup.key(key(KeyCode::Enter));
        assert_eq!(setup.take_lookup(), Some(asked));
    }
    #[test]
    fn a_late_answer_does_not_pull_someone_back_who_has_moved_on() {
        let mut setup = Setup::new(local(&["qwen3:4b"]));
        at_the_address(&mut setup);
        typed(&mut setup, "http://127.0.0.1:1/v1");
        setup.key(key(KeyCode::Enter));
        let asked = setup.take_lookup().expect("asked");
        // They do not wait: back to the address, back to the providers,
        // and on to Ollama's models.
        setup.key(key(KeyCode::Esc));
        setup.key(key(KeyCode::Esc));
        setup.key(key(KeyCode::Enter));
        let before = rows(&setup);
        assert_eq!(before[0], "  Which model of Ollama?");
        for late in [
            Heard::Unreachable,
            Heard::Nothing,
            Heard::WantsKey,
            Heard::Models(Vec::new()),
        ] {
            setup.listed(&asked, late);
            assert_eq!(rows(&setup), before);
        }
    }
}
