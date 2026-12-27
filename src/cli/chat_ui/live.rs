//! The chat with its input box kept at the bottom of the terminal.
//!
//! One actor, the screen, owns the terminal and everything shown on it. The
//! keyboard, the model's stream, the tools, the approval desk and a clock
//! all reach it as messages, so nothing is drawn by two writers and a key
//! pressed while the model is answering is handled between two tokens like
//! any other event. What each message changes is decided by the plain
//! [`Screen`](super::screen::Screen) the actor holds; the handlers here
//! only pass the message in and carry out what it asks for.
//!
//! The loop that runs turns stays outside the actor, as the boundary
//! between the chat and the conversation. It hears from the screen over a
//! channel: a message to send, a request to stop the turn, a request to
//! leave.

use std::collections::HashMap;
use std::io::{Stdout, Write};
use std::sync::Arc;
use std::time::{Duration, Instant};

use acton_reactive::prelude::*;
use crossterm::event::{Event, EventStream};
use futures::StreamExt as _;
use tokio::sync::{mpsc, watch};

use crate::again::{
    AgainErrorKind, PlanTurn, RunPlan, RunsAgain, RunsConfig, RunsFinished, RunsStarted, StartRuns,
    StopRuns, MOST_RUNS,
};
use crate::approval::desk::{Answered, Question};
use crate::attention::{
    Attention, Happened, Happening, Notice, Presence, Standing, StandingChanged, WorkEnd,
};
use crate::case::suggest::SuggestionErrorKind;
use crate::case::{
    size, CaseError, CaseErrorKind, Cases, CasesConfig, CasesError, CasesErrorKind, EarlierCalls,
    Expect, KeepCheck, KeepWritten, Proposal, ProposeCheck, SkipCheck,
};
use crate::cli::chat_changes::ChatChanges;
use crate::cli::chat_records::ChatRecords;
use crate::cli::commands::eval::case::{notes, replaced};
use crate::cli::error::CliError;
use crate::cli::setup;
use crate::cli::turn_shelf;
use crate::conversation::{Added, AnythingToAdd, Conversation, StreamToken, DEFAULT_SYSTEM_PROMPT};
use crate::error::ActonAIError;
use crate::facade::ActonAI;
use crate::memory::{
    claims_a_change_it_did_not_make, note, note::Noted, ContextWindow, MEMORY_UNCHANGED_NOTE,
};
use crate::mention::{
    FilesFound, FindFiles, Looking, PasteRead, ProjectFiles, ReadPaste, StopFinding,
};
use crate::messages::{
    Content, LLMStreamEnd, LLMStreamStart, LLMStreamToolCall, LLMStreamToolResult, Message,
    PlanUpdated, TurnLifecycle,
};
use crate::record::{StoredRecord, TurnEnding, TurnReceipt, WhichTurn};
use crate::remedy::Remedy;
use crate::session::row::LastExchange;
use crate::session::turn::Saved;
use crate::shell::{
    self, CommandEnded, CommandPrinted, CommandStarted, Ending, OutputShown, RunCommand, Shell,
    ShellOptions, StopCommand,
};
use crate::types::{CheckId, MessageId, TurnId};

use super::again::{Ear, Report};
use super::ansi::line_of;
use super::calling::{Calling, KEEP_TITLE, RESTORE_TITLE};
use super::composer::load_history;
use super::painter::Painter;
use super::receipt::{Brief, Plans, Receipt, Spends};
use super::screen::{Effect, Ended, Facts, Screen, FILES_SHOWN, TICK};
use super::settings_view::{self, Ask, Offer};
use super::text::{Line, Tone};
use super::{
    agents_md::{AgentsDesk, FileQuestion, Said, NOT_USED, NO_FILES},
    flush_new_messages, pictures, question, saved_so_far, slash, tell_memory_news, PersistCtx,
    RunOptions, Sent, SettingsDesk, Turn,
};
use crate::cli::settings::keeper::{
    Confirm, FileNews, Look, Outcome, PersonSpoke, SettingChanged, SettingQuestion, Staffed,
    Withdraw,
};
use crate::cli::settings::Sheet;
use crate::cli::typed::{self, TypedJustNow};
use crate::clock::EventTime;
use crate::config::ConfigFileInvalid;
use crate::facade::{ListProviderModels, ProviderModels};

/// How many signals from the screen the loop may have unread. One message
/// is out at a time, so this only bounds repeated presses of a key.
const SIGNALS: usize = 32;

/// How long a stopped turn is given to wind down before its record is
/// taken. Stopping is nearly always immediate; this bounds the rest.
const STOPPED_TURN_WAIT: Duration = Duration::from_secs(2);

/// How long planning the runs of `/again` may take. It copies the files
/// once, and a large repository takes its time.
const PLANNING: Duration = Duration::from_secs(600);

/// What the screen asks of the loop.
#[derive(Debug)]
enum Signal {
    /// A message for the model, or a command.
    Submit(String),
    /// Stop the turn in progress.
    Interrupt,
    /// Leave the chat.
    Quit,
}

/// The screen: the terminal's one owner.
#[acton_actor(no_default)]
struct LiveScreen {
    screen: Screen,
    painter: Painter<Stdout>,
    /// Where signals for the loop go.
    signals: Option<mpsc::Sender<Signal>>,
    /// Who adds what the person sends to the session's file, when it has
    /// one.
    writer: Option<ActorHandle>,
    /// What was sent that it has not been told yet.
    typed: Vec<String>,
    /// Who is waiting for the answer to each question on screen.
    asked: HashMap<u64, OutboundEnvelope>,
    /// Closes when the chat is over, which ends the tasks that watch for
    /// keys and for abandoned calls.
    closed: Option<watch::Receiver<()>>,
    /// What time it is. The times on the status row and the waits around an
    /// approval question are read from here, so a test can move them.
    clock: Arc<dyn Clock>,
    /// The chat's settings: who keeps them, and what the status row needs
    /// to say again when one changes.
    settings: Option<SettingsDesk>,
    /// The setting `/settings NAME` asked to see, until the keeper has
    /// sent the sheet it is found in.
    opening: Option<String>,
    /// What the screen has for the settings keeper that is not sent yet.
    to_ask: Vec<Ask>,
    /// The providers whose services are to be asked for their models.
    to_list: Vec<String>,
    /// Who lists the project's files for `@`.
    files: Option<ActorHandle>,
    /// Messages that wait for a pause of the turn, as they will go in, with
    /// what is to be said of their pictures once they have.
    read_ahead: HashMap<MessageId, (Content, Vec<Line>)>,
    /// What the screen has for them that is not sent yet. Only the newest
    /// question matters.
    to_find: Option<Looking>,
    /// Pastes to ask it about.
    to_read: Vec<ReadPaste>,
    /// Where the loop waits for the end of the person's running command.
    command_over: Option<mpsc::Sender<CommandEnded>>,
    /// Where the loop waits to hear about each instruction file on screen.
    about_files: HashMap<u64, mpsc::Sender<Said>>,
    /// How many instruction files were asked about.
    files_asked: u64,
    /// Who decides when to call the person back, and how this terminal
    /// does it. `None` when the chat is not to.
    calling: Option<(ActorHandle, Calling)>,
    /// What happened that the first of them has not been told yet.
    happened: Vec<Happened>,
}

impl LiveScreen {
    /// The running turn has these messages now.
    fn went_in(&mut self, ids: &[MessageId]) {
        self.screen.went_in(ids);
        for id in ids {
            if let Some((_, said)) = self.read_ahead.remove(id) {
                self.screen.say(said);
            }
        }
    }
}

impl Default for LiveScreen {
    fn default() -> Self {
        Self {
            screen: Screen::new(80, 24, Facts::default(), Vec::new()),
            painter: Painter::new(std::io::stdout(), (80, 24), 24, false),
            signals: None,
            writer: None,
            typed: Vec::new(),
            asked: HashMap::new(),
            closed: None,
            clock: Arc::new(SystemClock),
            settings: None,
            opening: None,
            to_ask: Vec::new(),
            to_list: Vec::new(),
            files: None,
            read_ahead: HashMap::new(),
            to_find: None,
            to_read: Vec::new(),
            command_over: None,
            about_files: HashMap::new(),
            files_asked: 0,
            calling: None,
            happened: Vec::new(),
        }
    }
}

/// What a change to the screen leaves to be sent.
#[derive(Default)]
struct Mail {
    /// Answers to approval questions, each for whoever asked.
    answers: Vec<(OutboundEnvelope, Answered)>,
    /// What to ask the settings keeper, and the envelope its answer comes
    /// back to this actor in.
    asks: Vec<(OutboundEnvelope, Ask)>,
    /// Which providers' models to ask the registry for, in the same way.
    lists: Vec<(OutboundEnvelope, ListProviderModels)>,
    /// What to ask whoever lists the project's files.
    find: Option<(ActorHandle, Looking)>,
    /// Pastes to ask it about, and the envelope its answers come back in.
    pastes: Option<(OutboundEnvelope, Vec<ReadPaste>)>,
    /// What the person sent, for the actor that keeps it.
    typed: Option<(ActorHandle, Vec<String>)>,
    /// What happened, for the actor that decides when to call the person
    /// back.
    happened: Option<(ActorHandle, Vec<Happened>)>,
}

impl Mail {
    /// Sends everything. The keeper's answers arrive as messages of their
    /// own: the screen does not wait for them here.
    async fn send(self) {
        for (asker, answered) in self.answers {
            asker.send(answered).await;
        }
        if let Some((writer, typed)) = self.typed {
            for text in typed {
                writer.send(TypedJustNow { text }).await;
            }
        }
        if let Some((attention, happened)) = self.happened {
            for what in happened {
                // The program holds one conversation.
                let conversation = None;
                attention.send(Happening { conversation, what }).await;
            }
        }
        if let Some((files, looking)) = self.find {
            match looking {
                Looking::For(typed) => {
                    let at_most = FILES_SHOWN;
                    files.send(FindFiles { typed, at_most }).await;
                }
                Looking::Over => files.send(StopFinding).await,
                _ => {}
            }
        }
        if let Some((files, pastes)) = self.pastes {
            for paste in pastes {
                files.send(paste).await;
            }
        }
        for (keeper, ask) in self.asks {
            match ask {
                Ask::Look { .. } => keeper.send(Look).await,
                Ask::Change(change) => keeper.send(change).await,
                Ask::Confirm(ticket) => keeper.send(Confirm { ticket }).await,
                Ask::Withdraw(ticket) => keeper.send(Withdraw { ticket }).await,
                // Kept apart: the registry answers it, not the keeper.
                Ask::Models => {}
            }
        }
        for (registry, wanted) in self.lists {
            registry.send(wanted).await;
        }
    }
}

impl LiveScreen {
    /// Carries out what the last change asked for and brings the terminal
    /// up to date. Returns the answers to send, which the handler awaits.
    /// What there is to ask the settings keeper is kept for [`mail`].
    ///
    /// [`mail`]: Self::mail
    fn settle(&mut self) -> Vec<(OutboundEnvelope, Answered)> {
        let mut answers = Vec::new();
        for effect in self.screen.take_effects() {
            match effect {
                Effect::Print { line, hang } => self.painter.print(&line, hang),
                Effect::Submit(text) => self.signal(Signal::Submit(text)),
                Effect::Interrupt => self.signal(Signal::Interrupt),
                Effect::Quit => self.signal(Signal::Quit),
                Effect::Remember(text) => self.typed.push(text),
                Effect::Answer {
                    ticket,
                    answer,
                    words,
                } => {
                    self.happened.push(Happened::Answered(ticket));
                    if let Some(asker) = self.asked.remove(&ticket) {
                        let mut answered = Answered::new(ticket, answer);
                        answered.words = words;
                        answers.push((asker, answered));
                    }
                }
                Effect::SaidOfFile { ticket, said } => {
                    self.happened.push(Happened::Answered(ticket));
                    if let Some(loops) = self.about_files.remove(&ticket) {
                        // It has room for one, and one is what it gets. A
                        // loop that no longer waits has left the chat.
                        let _ = loops.try_send(said);
                    }
                }
                Effect::Settings(Ask::Models) => {
                    // Each service is asked once, whatever the number of
                    // its models here. It answers this screen.
                    let ai = self.settings.as_ref().and_then(|desk| desk.ai.as_ref());
                    let services = ai.map(|ai| settings_view::services(&ai.providers()));
                    let services = services.unwrap_or_default();
                    let names = services.iter().map(|(name, _)| name.clone());
                    self.to_list.extend(names);
                    self.screen.models_asked(services);
                }
                Effect::Settings(ask) => {
                    if let Ask::Look { open } = &ask {
                        self.opening.clone_from(open);
                    }
                    self.to_ask.push(ask);
                }
                Effect::Files(looking) => self.to_find = Some(looking),
                Effect::ReadPaste(paste) => self.to_read.push(paste),
            }
        }
        match self.screen.cover() {
            // An output is open over the whole window. Lines printed
            // meanwhile wait in the painter for the window to come back.
            Some(rows) => self.painter.cover(&rows),
            None => {
                self.painter.uncover();
                self.painter.paint(&self.screen.frame(self.clock.now()));
                self.painter.flush();
            }
        }
        answers
    }

    /// As [`settle`](Self::settle), with what the change left for the
    /// settings keeper and for the actor that calls the person back. `own` is this actor's handle: the keeper's answers
    /// come back to it as messages.
    fn mail(&mut self, own: &ActorHandle) -> Mail {
        let answers = self.settle();
        let asks = std::mem::take(&mut self.to_ask);
        // The loop only passes `/settings` on when there is a keeper.
        let asks = match &self.settings {
            Some(desk) => asks
                .into_iter()
                .map(|ask| {
                    let keeper = own.create_envelope(Some(desk.keeper.reply_address()));
                    (keeper, ask)
                })
                .collect(),
            None => Vec::new(),
        };
        let to_list = std::mem::take(&mut self.to_list);
        let registry = self.settings.as_ref().and_then(|desk| desk.ai.as_ref());
        let lists = registry.map_or_else(Vec::new, |ai| {
            let to = ai.provider_registry().reply_address();
            to_list
                .into_iter()
                .map(|name| {
                    let registry = own.create_envelope(Some(to.clone()));
                    (registry, ListProviderModels::new(name))
                })
                .collect()
        });
        let happened = std::mem::take(&mut self.happened);
        let happened = self
            .calling
            .as_ref()
            .filter(|_| !happened.is_empty())
            .map(|(attention, _)| (attention.clone(), happened));
        let find = self.files.clone().zip(self.to_find.take());
        let pastes = std::mem::take(&mut self.to_read);
        let files = self.files.as_ref().filter(|_| !pastes.is_empty());
        let pastes = files.map(|files| {
            let files = own.create_envelope(Some(files.reply_address()));
            (files, pastes)
        });
        let typed = std::mem::take(&mut self.typed);
        Mail {
            answers,
            asks,
            lists,
            find,
            pastes,
            typed: self.writer.clone().zip(Some(typed)),
            happened,
        }
    }

    /// Tells the loop something without waiting for it. The loop may be in
    /// the middle of asking this actor a question, so the screen never
    /// waits on the loop. A full queue means the loop already has signals
    /// it has not read, and one more press of the same key says nothing
    /// new; a closed one means the chat is ending.
    fn signal(&self, signal: Signal) {
        if let Some(signals) = &self.signals {
            if let Err(error) = signals.try_send(signal) {
                tracing::debug!(%error, "a signal from the chat screen was not delivered");
            }
        }
    }
}

/// From the loop: it is about to have a command of the person's run, and
/// waits for its end at `over`.
#[acton_message]
struct AwaitsCommand {
    over: mpsc::Sender<CommandEnded>,
}

/// From the loop: a project's instruction file waits for the person's word,
/// which the loop hears at `over`.
#[acton_message]
struct AskAboutFile {
    question: FileQuestion,
    over: mpsc::Sender<Said>,
}

/// What the terminal reported since the screen was last told: keys, pastes
/// and changes of size, each with when it was read. They come together so a
/// burst of keys, such as a paste on a terminal that does not mark pastes,
/// is one change to the screen and one redraw, and the screen never falls
/// behind the keyboard.
#[acton_message]
pub(super) struct Input {
    pub(super) events: Vec<(Event, Instant)>,
    /// The row the terminal says its cursor is on, counted from 0. Asked
    /// when the window changed size, because where a terminal puts its
    /// text in a window of another size is its own choice.
    pub(super) cursor_row: Option<u16>,
}

/// The terminal can no longer be read.
#[acton_message]
pub(super) struct TerminalLost;

/// Time has passed.
#[acton_message]
struct Tick;

/// The loop is ready for the next message.
#[acton_message]
struct Ready;

/// A command of the chat's own has started work that can be stopped.
#[acton_message]
struct Working;

/// A turn is starting.
#[acton_message]
struct TurnBegan;

/// A turn is over. Asked, so that the reply means everything the turn sent
/// the screen before it has been drawn.
#[acton_message]
struct TurnOver {
    ended: Ended,
    /// The messages the turn took in while it ran.
    went_in: Vec<MessageId>,
    /// Why the turn failed, when it did.
    failure: Vec<Line>,
    /// What the turn's record adds to the line under it, when the turn was
    /// recorded.
    brief: Option<Brief>,
    /// What has been spent, now that the turn has been paid for.
    spend: Spends,
    /// What each ChatGPT plan has used, now that the turn is counted.
    plans: Plans,
    /// The setup the turn was made with, in its short form, when the turn
    /// asked a model.
    setup: Option<String>,
    /// What to say under the turn about its setup: that it changed, or
    /// that another provider took over.
    notes: Vec<Line>,
    /// The web pages the turn drew on, listed between the answer and the
    /// line on what the turn took.
    sources: Vec<Line>,
}

/// The screen has drawn the turn.
#[acton_message]
struct Settled;

/// What has been spent so far.
#[acton_message]
struct Spent {
    spend: Spends,
    /// What each provider that is a ChatGPT plan has used.
    plans: Plans,
}

impl Request for TurnOver {
    type Response = Settled;
}

/// Lines from the loop: the outcome of a command, or why a turn failed.
#[acton_message]
struct Say {
    lines: Vec<Line>,
}

/// The chat was opened again, and stopped here the last time.
#[acton_message]
struct Reopened {
    last: LastExchange,
}

/// The pictures of a message that waits for a pause of the turn are read.
#[acton_message]
struct ReadAhead {
    id: MessageId,
    content: Content,
    said: Vec<Line>,
}

/// `/settings` was entered, with what followed it.
#[acton_message]
struct Settings {
    arguments: String,
}

/// The call a question was about has been abandoned.
#[acton_message]
struct Withdrawn {
    ticket: u64,
}

/// The chat is over: give the terminal back.
#[acton_message]
struct Close;

/// The rows at the bottom are gone.
#[acton_message]
struct Closed;

impl Request for Close {
    type Response = Closed;
}

/// Whether this terminal can show the pinned input box.
pub(super) fn usable() -> bool {
    use std::io::IsTerminal as _;

    let classic = std::env::var("ACTON_AI_CHAT_UI").is_ok_and(|ui| ui == "classic");
    let dumb = std::env::var("TERM").is_ok_and(|term| term == "dumb");
    !classic && !dumb && std::io::stdin().is_terminal() && std::io::stdout().is_terminal()
}

/// Makes the window empty for the chat to draw on, when the chat is going
/// to show the pinned input box. A piped run, a `--json` run and the line
/// prompt are sent nothing.
pub(super) fn start_on_an_empty_window() {
    use std::io::Write as _;

    if !usable() {
        return;
    }
    let Ok((_, rows)) = crossterm::terminal::size() else {
        return;
    };
    // A terminal that takes nothing is one the chat is about to find out
    // about on its own.
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(emptied(rows).as_bytes());
    let _ = out.flush();
}

/// What empties a window of `rows` rows without losing what is on it.
///
/// Erasing the screen would do it, and on most terminals what was erased
/// is gone. Moving down as many rows as the window has instead scrolls
/// every row down to the cursor's off the top, into the terminal's own
/// scrollback, where it is still a scroll away. The cursor then goes to
/// the top, and what is left under it, if anything was, is erased.
fn emptied(rows: u16) -> String {
    let mut out = "\n".repeat(usize::from(rows));
    out.push_str("\x1b[H\x1b[J");
    out
}

/// Puts the terminal in the mode the chat needs, and back when dropped,
/// whichever way the chat ends.
pub(super) struct TerminalMode {
    /// Whether the title the terminal had is kept.
    title_kept: bool,
}

impl TerminalMode {
    pub(super) fn enter() -> Result<Self, ActonAIError> {
        crossterm::terminal::enable_raw_mode().map_err(|error| {
            ActonAIError::prompt_failed(format!("the terminal could not be set up: {error}"))
        })?;
        let _ = crossterm::execute!(std::io::stdout(), crossterm::event::EnableBracketedPaste);
        Ok(Self { title_kept: false })
    }

    /// Has the terminal say when its window gains or loses the focus, and
    /// keeps its title when `titled`. Codes it does not know it leaves out.
    fn call_the_person(&mut self, titled: bool) {
        let mut out = std::io::stdout();
        let _ = crossterm::execute!(out, crossterm::event::EnableFocusChange);
        if titled {
            self.title_kept = true;
            let _ = out.write_all(KEEP_TITLE.as_bytes());
            let _ = out.flush();
        }
    }
}

impl Drop for TerminalMode {
    fn drop(&mut self) {
        let _ = crossterm::execute!(
            std::io::stdout(),
            crossterm::event::DisableFocusChange,
            crossterm::event::DisableBracketedPaste,
            crossterm::cursor::Show
        );
        if self.title_kept {
            let mut out = std::io::stdout();
            let _ = out.write_all(RESTORE_TITLE.as_bytes());
            let _ = out.flush();
        }
        let _ = crossterm::terminal::disable_raw_mode();
    }
}

/// How many rows there are from the cursor's row to the last row of the
/// window, both counted: the room the chat starts with. The input box is
/// drawn at the end of it, and what is on the terminal already stays where
/// it is.
///
/// A terminal that does not say where its cursor is gets the whole window,
/// so what is on it moves up into the scrollback to make that true.
pub(super) fn rows_below_the_cursor(height: u16) -> usize {
    let Ok((column, row)) = crossterm::cursor::position() else {
        return usize::from(height);
    };
    // The chat's first line starts a row of its own.
    let row = if column > 0 {
        let _ = std::io::stdout().write_all(b"\r\n");
        row.saturating_add(1)
    } else {
        row
    };
    // A console whose buffer is longer than its window counts rows from the
    // top of the buffer. Then the room is not known, and the box starts
    // under the text and reaches the bottom with it.
    usize::from(height.saturating_sub(row)).max(1)
}

/// Runs the chat with the input box pinned at the bottom.
pub(super) async fn run(
    conv: &Conversation,
    ai: &ActonAI,
    options: RunOptions<'_>,
) -> Result<(), ActonAIError> {
    let RunOptions {
        history_path,
        persist,
        // The answer is styled as it streams here, so there is nothing for
        // the option to turn on. It still means what it did at the line
        // prompt.
        render_markdown: _,
        approvals,
        facts,
        settings,
        records,
        changes,
        agents,
        cases,
        memory,
        notify,
        last,
    } = options;

    // A terminal that reports no size is taken to be the usual one.
    let (width, height) = match crossterm::terminal::size() {
        Ok((width, height)) if width > 0 && height > 0 => (width, height),
        _ => (80, 24),
    };
    let history = history_path
        .as_deref()
        .map(load_history)
        .unwrap_or_default();
    let (signals, mut heard) = mpsc::channel(SIGNALS);
    let (open, closed) = watch::channel(());

    let mut runtime = ai.runtime().clone();
    let mut screen = runtime.new_actor::<LiveScreen>();
    // Where the person's own commands start: where the model's do.
    let workspace = facts.workspace.clone();
    screen.model.screen = Screen::new(usize::from(width), usize::from(height), facts, history)
        .below_other_output()
        .with_plain_answers(!crate::cli::output::OutputWriter::use_colors_on_stdout());
    screen.model.painter = Painter::new(
        std::io::stdout(),
        (usize::from(width), usize::from(height)),
        rows_below_the_cursor(height),
        crate::cli::output::OutputWriter::use_colors_on_stdout(),
    )
    .with_violet(super::painter::terminal_shows_256_colors());
    screen.model.signals = Some(signals);
    let writer = match history_path {
        Some(file) => Some(typed::keep_in(&mut runtime, file, ai.secret_source()).await),
        None => None,
    };
    screen.model.writer = writer.clone();
    screen.model.closed = Some(closed.clone());
    let keeper = settings.as_ref().map(|desk| desk.keeper.clone());
    screen.model.settings = settings;
    // The same files the model's tools can read.
    let files =
        ProjectFiles::start(&mut runtime, ai.project_files().showing_to(screen.handle())).await;
    screen.model.screen.points_at_files();
    screen.model.files = Some(files.clone());
    handle_messages(&mut screen);
    let attention = if notify {
        let attention = Attention::start(&mut runtime).await;
        let calling = Calling::here(workspace.as_deref());
        attention
            .happened(None, Happened::Presence(calling.presence()))
            .await;
        screen.model.calling = Some((attention.handle().clone(), calling));
        screen.handle().subscribe::<Notice>().await;
        screen.handle().subscribe::<StandingChanged>().await;
        Some(attention)
    } else {
        None
    };

    screen.handle().subscribe::<LLMStreamStart>().await;
    screen.handle().subscribe::<LLMStreamEnd>().await;
    screen.handle().subscribe::<LLMStreamToolCall>().await;
    screen.handle().subscribe::<LLMStreamToolResult>().await;
    screen.handle().subscribe::<PlanUpdated>().await;
    screen.handle().subscribe::<TurnLifecycle>().await;
    screen.handle().subscribe::<SettingChanged>().await;
    screen.handle().subscribe::<FileNews>().await;
    screen.handle().subscribe::<ConfigFileInvalid>().await;

    // From here the terminal belongs to the screen, and log lines written
    // to it would land in the middle of the rows it keeps.
    crate::cli::runtime::divert_logs();
    let mut mode = TerminalMode::enter()?;
    if let Some((_, calling)) = &screen.model.calling {
        mode.call_the_person(calling.is_titled());
        screen
            .model
            .painter
            .send_code(&calling.title(Standing::Quiet));
    }
    let screen = screen.start().await;
    if let Some(last) = last {
        screen.send(Reopened { last }).await;
    }
    let mut commands = ShellOptions::new();
    if let Some(workspace) = workspace {
        commands = commands.dir(workspace);
    }
    let shell = Shell::start(&mut runtime, commands).await;
    if let Some(approvals) = &approvals {
        approvals.staff(&screen).await;
    }
    // A change the model proposes to its own settings is asked about
    // here too, by the settings keeper and whatever the approval mode.
    if let Some(keeper) = &keeper {
        keeper
            .send(Staffed {
                person: screen.clone(),
            })
            .await;
    }
    read_terminal(&screen, closed);
    let ticking =
        Interval::new(TICK).map(|every| screen.send_every(Tick, every, Cadence::FixedDelay));

    // Cases are proposed and kept by an actor of their own, from the
    // records of the chat's turns.
    let keeper_of_cases = match &records {
        Some(records) => {
            let mut how = CasesConfig::new(&cases.dataset);
            if !cases.suggest {
                how = how.without_suggestions();
            }
            Some(Cases::start(ai, records.handle(), how).await)
        }
        None => None,
    };

    // The runs of `/again` are made by an actor of their own, from the
    // records of the chat's turns.
    let again = match (&records, &cases.again) {
        (Some(records), Some(desk)) => {
            let mut how = RunsConfig::new(records.again(), desk.config.clone())
                .with_limit_mb(records.limit_mb());
            if let Some(cases) = &keeper_of_cases {
                how = how.reading(records.handle(), cases);
            }
            if let Some(file) = &desk.config_file {
                how = how.config_file(file);
            }
            Some(RunsAgain::start(ai, how).await)
        }
        _ => None,
    };

    let chat = Chat {
        conv,
        ai,
        cases,
        again: again.as_ref(),
        keeper_of_cases: keeper_of_cases.as_ref(),
        screen: &screen,
        shell: &shell,
        files: &files,
        window: ai
            .context_window()
            .as_ref()
            .map(ContextWindow::available_tokens),
        persist,
        keeper: keeper.as_ref(),
        records,
        changes,
        memory,
    };
    let result = chat.run(&mut heard, agents).await;

    if let Some(ticking) = ticking {
        ticking.cancel();
    }
    drop(open);
    // A command of the person's that is still running stops with its shell.
    let _ = shell.stop().await;
    for helper in [&keeper_of_cases, &again].into_iter().flatten() {
        let _ = helper.stop().await;
    }
    let _ = files.stop().await;
    // The reply means the rows are off the terminal. A screen that has
    // stopped has nothing on it to take off.
    let _ = screen.ask(Close).await;
    let _ = screen.stop().await;
    // After the screen, which tells it what was sent. It writes what it was
    // told before it stops.
    if let Some(writer) = writer {
        let _ = writer.stop().await;
    }
    if let Some(attention) = attention {
        let _ = attention.handle().stop().await;
    }
    drop(mode);
    result
}

fn handle_messages(screen: &mut ManagedActor<Idle, LiveScreen>) {
    screen.mutate_on::<Input>(|actor, ctx| {
        let own = actor.handle().clone();
        let model = &mut actor.model;
        model.screen.input(&ctx.message().events);
        let events = ctx.message().events.iter();
        model
            .happened
            .extend(events.filter_map(|(event, _)| said_of_the_person(event)));
        model.painter.resized(
            model.screen.width(),
            model.screen.height(),
            ctx.message().cursor_row.map(usize::from),
        );
        if model.screen.is_asking() {
            // The end of a burst can stay unread in the terminal until the
            // next key arrives, and would then come in with the person's
            // answer. While a question is up nothing typed is kept anyway.
            question::discard_terminal_input();
        }
        Reply::pending(model.mail(&own).send())
    });
    // The project's files that match what is typed after an `@`.
    screen.mutate_on::<FilesFound>(|actor, ctx| {
        let own = actor.handle().clone();
        let now = actor.model.clock.now();
        actor.model.screen.files_found(ctx.message().clone(), now);
        Reply::pending(actor.model.mail(&own).send())
    });
    // What a paste stands for, when it may be a dropped picture.
    screen.mutate_on::<PasteRead>(|actor, ctx| {
        let own = actor.handle().clone();
        let now = actor.model.clock.now();
        actor.model.screen.paste_read(ctx.message(), now);
        Reply::pending(actor.model.mail(&own).send())
    });
    screen.mutate_on_sync::<TerminalLost>(|actor, _ctx| {
        // Nobody is left to answer, and the loop is not to wait for it.
        actor.model.about_files.clear();
        actor.model.signal(Signal::Quit);
    });
    screen.mutate_on::<Tick>(|actor, _ctx| {
        let own = actor.handle().clone();
        let now = actor.model.clock.now();
        let mail = if actor.model.screen.tick(now) {
            actor.model.mail(&own)
        } else {
            Mail::default()
        };
        Reply::pending(mail.send())
    });

    screen.mutate_on::<Ready>(|actor, _ctx| {
        let own = actor.handle().clone();
        let model = &mut actor.model;
        // Work of the chat's own, such as the runs of `/again`, says that
        // it began and not that it ended. A turn has ended before this.
        model
            .happened
            .push(Happened::WorkEnded(if model.screen.work_was_stopped() {
                WorkEnd::Stopped
            } else {
                WorkEnd::Finished
            }));
        model.screen.ready();
        Reply::pending(model.mail(&own).send())
    });
    screen.mutate_on::<Working>(|actor, _ctx| {
        let own = actor.handle().clone();
        actor.model.screen.work_began();
        actor.model.happened.push(Happened::WorkBegan);
        Reply::pending(actor.model.mail(&own).send())
    });
    screen.mutate_on::<TurnBegan>(|actor, _ctx| {
        let own = actor.handle().clone();
        actor.model.screen.turn_began(actor.model.clock.now());
        actor.model.happened.push(Happened::WorkBegan);
        Reply::pending(actor.model.mail(&own).send())
    });
    // The turn asks between two of its steps what the person has written
    // meanwhile, and says which of it is in.
    screen.mutate_on::<AnythingToAdd>(|actor, ctx| {
        let question = ctx.message().clone();
        let mut waiting = actor.model.screen.anything_to_add();
        actor.model.settle();
        let mut unread = Vec::new();
        for (at, one) in waiting.iter_mut().enumerate() {
            match actor.model.read_ahead.get(&one.id) {
                Some((content, _)) => one.content = content.clone(),
                None => unread.push(at),
            }
        }
        let reply = ctx.reply_envelope();
        let files = actor.model.files.clone();
        let screen = actor.handle().clone();
        // Off the mailbox: a picture may take a moment to read, and the
        // screen has keys to answer meanwhile.
        actor.handle().tracker().spawn(async move {
            for at in unread {
                let one = &mut waiting[at];
                let text = one.content.to_text().into_owned();
                let (content, said) = pictures::prepared(files.as_ref(), &text).await;
                one.content = content.clone();
                // Kept, because the turn does not wait long. If this comes
                // too late for it, the next pause has the answer at once.
                let id = one.id.clone();
                screen.send(ReadAhead { id, content, said }).await;
            }
            reply.send(question.answer(waiting)).await;
        });
        Reply::ready()
    });
    screen.mutate_on_sync::<ReadAhead>(|actor, ctx| {
        let ReadAhead { id, content, said } = ctx.message().clone();
        actor.model.read_ahead.insert(id, (content, said));
    });
    screen.mutate_on::<Added>(|actor, ctx| {
        let own = actor.handle().clone();
        let messages = &ctx.message().messages;
        let ids: Vec<_> = messages.iter().map(|one| one.id.clone()).collect();
        actor.model.went_in(&ids);
        // As with a message the loop sends: the model may propose again
        // what the person had said no to before.
        let keeper = actor.model.settings.as_ref().map(|desk| {
            let keeper = desk.keeper.reply_address();
            own.create_envelope(Some(keeper))
        });
        let mail = actor.model.mail(&own);
        Reply::pending(async move {
            if let Some(keeper) = keeper {
                keeper.send(PersonSpoke).await;
            }
            mail.send().await;
        })
    });
    screen.mutate_on::<TurnOver>(|actor, ctx| {
        let TurnOver {
            ended,
            went_in,
            failure,
            brief,
            spend,
            plans,
            setup,
            notes,
            sources,
        } = ctx.message().clone();
        let now = actor.model.clock.now();
        // Nearly always known by now. What the turn took must not go again.
        actor.model.went_in(&went_in);
        // The rest is sent as messages of their own, read anew.
        actor.model.read_ahead.clear();
        let screen = &mut actor.model.screen;
        screen.failed_because(failure);
        if let Some(brief) = brief {
            screen.recorded(brief);
        }
        screen.spent(spend);
        screen.plans(plans);
        if setup.is_some() {
            screen.set_up(setup);
        }
        screen.noted(notes);
        screen.sourced(sources);
        screen.turn_over(ended, now);
        actor.model.happened.push(Happened::WorkEnded(match ended {
            Ended::Completed => WorkEnd::Finished,
            Ended::Failed => WorkEnd::Failed,
            Ended::Stopped => WorkEnd::Stopped,
        }));
        let own = actor.handle().clone();
        let mail = actor.model.mail(&own);
        let reply = ctx.reply_envelope();
        Reply::pending(async move {
            mail.send().await;
            reply.send(Settled).await;
        })
    });
    screen.mutate_on_sync::<Spent>(|actor, ctx| {
        let Spent { spend, plans } = ctx.message().clone();
        actor.model.screen.spent(spend);
        actor.model.screen.plans(plans);
        actor.model.settle();
    });
    screen.mutate_on_sync::<Reopened>(|actor, ctx| {
        actor.model.screen.reopened(&ctx.message().last);
        actor.model.settle();
    });
    screen.mutate_on_sync::<Say>(|actor, ctx| {
        actor.model.screen.say(ctx.message().lines.clone());
        actor.model.settle();
    });
    // `/settings`: the screen asks the keeper and goes on. The sheet, or
    // what became of a change, comes back as a message of its own.
    screen.mutate_on::<Settings>(|actor, ctx| {
        let own = actor.handle().clone();
        let ask = settings_view::parse(&ctx.message().arguments);
        actor.model.screen.settings_asked(ask);
        Reply::pending(actor.model.mail(&own).send())
    });
    screen.mutate_on::<Sheet>(|actor, ctx| {
        let own = actor.handle().clone();
        let open = actor.model.opening.take();
        actor
            .model
            .screen
            .settings_shown(ctx.message().clone(), open.as_deref());
        Reply::pending(actor.model.mail(&own).send())
    });
    // What a provider's service has, for the list of providers.
    screen.mutate_on_sync::<ProviderModels>(|actor, ctx| {
        let desk = actor.model.settings.as_ref();
        let Some(ai) = desk.and_then(|desk| desk.ai.as_ref()) else {
            return;
        };
        let offer = Offer::of(ctx.message(), &ai.providers(), EventTime::wall_clock());
        actor.model.screen.models_offered(&offer);
        actor.model.settle();
    });
    screen.mutate_on::<Outcome>(|actor, ctx| {
        let own = actor.handle().clone();
        actor.model.screen.settings_outcome(ctx.message());
        Reply::pending(actor.model.mail(&own).send())
    });
    // The status row says how calls are approved. It follows the setting
    // as announced, whoever changed it.
    screen.mutate_on_sync::<SettingChanged>(|actor, ctx| {
        let changed = ctx.message();
        let Some(desk) = &actor.model.settings else {
            return;
        };
        if changed.in_effect && changed.key == "default_provider" {
            let model = desk
                .ai
                .as_ref()
                .zip(changed.value.as_deref())
                .and_then(|(ai, provider)| ai.provider_model(provider));
            // The row names a plan by the provider that answers.
            if let Some(provider) = &changed.value {
                actor.model.screen.provider_changed(provider.clone());
            }
            if let Some(model) = model {
                actor.model.screen.model_changed(model);
            }
            if changed.value.is_some() {
                actor.model.settle();
            }
            return;
        }
        if changed.in_effect && changed.key == "budget.total_usd" {
            let cap = changed.value.as_deref().and_then(|cap| cap.parse().ok());
            actor.model.screen.cap_changed(cap);
            actor.model.settle();
            return;
        }
        if changed.in_effect && changed.key.starts_with("budget.providers.") {
            actor.model.screen.provider_caps_changed();
            actor.model.settle();
            return;
        }
        if !(changed.in_effect && changed.key == "cli.approval") {
            return;
        }
        let Some(Ok(mode)) = changed.value.as_deref().map(str::parse) else {
            return;
        };
        let safety = super::safety_summary(desk.sandboxed, mode, desk.allowlist);
        let short = super::safety_in_short(desk.sandboxed, mode, desk.allowlist);
        actor.model.screen.safety_changed(safety, short);
        actor.model.settle();
    });
    screen.mutate_on_sync::<FileNews>(|actor, ctx| {
        let lines = settings_view::file_lines(ctx.message());
        actor.model.screen.say(lines);
        actor.model.settle();
    });
    screen.mutate_on_sync::<ConfigFileInvalid>(|actor, ctx| {
        let lines = settings_view::unusable_lines(ctx.message());
        actor.model.screen.say(lines);
        actor.model.settle();
    });
    screen.mutate_on::<Close>(|actor, ctx| {
        actor.model.painter.close();
        actor.model.painter.flush();
        let reply = ctx.reply_envelope();
        Reply::pending(async move { reply.send(Closed).await })
    });

    screen.mutate_on_sync::<LLMStreamStart>(|actor, _ctx| {
        actor.model.screen.round_began(actor.model.clock.now());
        actor.model.settle();
    });
    screen.mutate_on_sync::<TurnLifecycle>(|actor, ctx| {
        let now = actor.model.clock.now();
        if actor.model.screen.lifecycle(ctx.message(), now) {
            actor.model.settle();
        }
    });
    screen.mutate_on_sync::<LLMStreamEnd>(|actor, ctx| {
        let usage = &ctx.message().usage;
        let sent = usage.input_tokens + usage.cache_read_tokens + usage.cache_creation_tokens;
        actor.model.screen.round_ended(sent, usage.output_tokens);
        actor.model.settle();
    });
    screen.mutate_on_sync::<StreamToken>(|actor, ctx| {
        actor
            .model
            .screen
            .token(&ctx.message().text, actor.model.clock.now());
        actor.model.settle();
    });
    screen.mutate_on_sync::<LLMStreamToolCall>(|actor, ctx| {
        actor
            .model
            .screen
            .tool_called(&ctx.message().tool_call, actor.model.clock.now());
        actor.model.settle();
    });
    screen.mutate_on_sync::<LLMStreamToolResult>(|actor, ctx| {
        let now = actor.model.clock.now();
        actor.model.screen.tool_finished(ctx.message(), now);
        actor.model.settle();
    });
    screen.mutate_on_sync::<PlanUpdated>(|actor, ctx| {
        actor.model.screen.plan_updated(&ctx.message().plan);
        actor.model.settle();
    });

    // A command of the person's own, as the shell reports it.
    screen.mutate_on_sync::<AwaitsCommand>(|actor, ctx| {
        actor.model.command_over = Some(ctx.message().over.clone());
    });
    screen.mutate_on::<CommandStarted>(|actor, ctx| {
        let own = actor.handle().clone();
        let now = actor.model.clock.now();
        actor
            .model
            .screen
            .command_began(&ctx.message().command, now);
        actor.model.happened.push(Happened::WorkBegan);
        Reply::pending(actor.model.mail(&own).send())
    });
    screen.mutate_on::<CommandPrinted>(|actor, ctx| {
        let printed = ctx.message().clone();
        let lines = printed
            .lines
            .into_iter()
            .map(|line| line_of(line, Tone::Plain))
            .collect();
        let partial = printed.partial.map(|line| line_of(line, Tone::Plain));
        actor.model.screen.command_printed(lines, partial);
        actor.model.settle();
        // The shell sends no more of the output until it hears that this
        // is shown. A command that prints without end is then read no
        // faster than the terminal takes it, and a key is never far behind
        // its output in this mailbox.
        let shown = OutputShown { id: printed.id };
        let reply = ctx.reply_envelope();
        Reply::pending(async move { reply.send(shown).await })
    });
    screen.mutate_on::<CommandEnded>(|actor, ctx| {
        let own = actor.handle().clone();
        let now = actor.model.clock.now();
        let ended = ctx.message();
        actor
            .model
            .screen
            .command_ended(&ended.ending, ended.shared, now);
        actor
            .model
            .happened
            .push(Happened::WorkEnded(how_it_ended(&ended.ending)));
        let mail = actor.model.mail(&own);
        // The loop waits for one command at a time, so there is room.
        if let Some(over) = actor.model.command_over.take() {
            let _ = over.try_send(ended.clone());
        }
        Reply::pending(mail.send())
    });

    // A tool call is waiting for a yes. The question goes on screen and the
    // mailbox stays open: the answer is a key like any other, and the
    // asker's envelope is kept until it comes.
    screen.mutate_on::<Question>(|actor, ctx| {
        let own = actor.handle().clone();
        let Question {
            ticket,
            invocation,
            leash,
        } = ctx.message().clone();
        // Only a key pressed after the question is up can answer it: what
        // is still unread in the terminal was typed before.
        question::discard_terminal_input();
        actor.model.asked.insert(ticket, ctx.reply_envelope());
        actor
            .model
            .screen
            .asked(ticket, &invocation, actor.model.clock.now());
        actor.model.happened.push(Happened::Asked(ticket));
        watch_leash(&own, ticket, leash, actor.model.closed.clone());
        Reply::pending(actor.model.mail(&own).send())
    });
    // The model proposes a change to one of its own settings. Asked and
    // answered like a call, by the same keys, with the settings keeper
    // waiting for the answer.
    screen.mutate_on::<SettingQuestion>(|actor, ctx| {
        let own = actor.handle().clone();
        let question = ctx.message().clone();
        question::discard_terminal_input();
        actor
            .model
            .asked
            .insert(question.ticket, ctx.reply_envelope());
        actor
            .model
            .screen
            .asked_setting(&question, actor.model.clock.now());
        actor.model.happened.push(Happened::Asked(question.ticket));
        watch_leash(
            &own,
            question.ticket,
            question.leash,
            actor.model.closed.clone(),
        );
        Reply::pending(actor.model.mail(&own).send())
    });
    // Asked between two turns, by the loop. No call waits meanwhile.
    screen.mutate_on::<AskAboutFile>(|actor, ctx| {
        let own = actor.handle().clone();
        let AskAboutFile { question, over } = ctx.message().clone();
        question::discard_terminal_input();
        actor.model.files_asked += 1;
        // Clear of the approval desk's tickets, which count up from the
        // bottom, and the settings keeper's, which count down from the top.
        let ticket = u64::MAX / 2 + actor.model.files_asked;
        actor.model.about_files.insert(ticket, over);
        actor
            .model
            .screen
            .asked_file(ticket, &question, actor.model.clock.now());
        actor.model.happened.push(Happened::Asked(ticket));
        Reply::pending(actor.model.mail(&own).send())
    });
    screen.mutate_on::<Withdrawn>(|actor, ctx| {
        let own = actor.handle().clone();
        let now = actor.model.clock.now();
        actor.model.screen.withdrawn(ctx.message().ticket, now);
        Reply::pending(actor.model.mail(&own).send())
    });

    // The person is wanted, or the chat stands differently. Neither moves
    // the cursor or changes a row.
    screen.mutate_on_sync::<Notice>(|actor, ctx| {
        let model = &mut actor.model;
        if let Some((_, calling)) = &model.calling {
            model.painter.send_code(&calling.call(ctx.message().about));
        }
    });
    screen.mutate_on_sync::<StandingChanged>(|actor, ctx| {
        let model = &mut actor.model;
        if let Some((_, calling)) = &model.calling {
            let title = calling.title(ctx.message().standing);
            model.painter.send_code(&title);
        }
    });
}

/// What an event from the terminal says about where the person is.
const fn said_of_the_person(event: &Event) -> Option<Happened> {
    match event {
        Event::FocusGained => Some(Happened::Presence(Presence::Here)),
        Event::FocusLost => Some(Happened::Presence(Presence::Away)),
        Event::Key(_) | Event::Paste(_) => Some(Happened::Typed),
        _ => None,
    }
}

/// How a command of the person's own ended.
const fn how_it_ended(ending: &Ending) -> WorkEnd {
    match ending {
        Ending::Exited(Some(0)) => WorkEnd::Finished,
        Ending::Stopped => WorkEnd::Stopped,
        _ => WorkEnd::Failed,
    }
}

/// Takes a question down when the call it is about is abandoned, as a
/// stopped turn does.
fn watch_leash(
    screen: &ActorHandle,
    ticket: u64,
    mut leash: watch::Receiver<()>,
    closed: Option<watch::Receiver<()>>,
) {
    let handle = screen.clone();
    screen.tracker().spawn(async move {
        let abandoned = async {
            let _ = leash.changed().await;
        };
        match closed {
            Some(mut closed) => {
                tokio::select! {
                    () = abandoned => {}
                    _ = closed.changed() => return,
                }
            }
            None => abandoned.await,
        }
        handle.send(Withdrawn { ticket }).await;
    });
}

/// The most events sent to the screen as one change.
const INPUT_BATCH: usize = 4096;

/// Turns what the terminal reports into messages for the screen, until the
/// chat is over or the terminal is gone.
pub(super) fn read_terminal(screen: &ActorHandle, mut closed: watch::Receiver<()>) {
    let handle = screen.clone();
    screen.tracker().spawn(async move {
        let mut terminal = EventStream::new();
        loop {
            let first = tokio::select! {
                _ = closed.changed() => break,
                event = terminal.next() => event,
            };
            let Some(Ok(first)) = first else {
                handle.send(TerminalLost).await;
                break;
            };
            // Everything already waiting goes with it, each stamped as it
            // is read: when a key arrived is what decides whether it
            // answers a question. The rest is taken with the calls that
            // do not wait. Polling the stream for it instead would leave
            // the stream holding a waker that wakes nobody.
            let mut events = vec![(first, Instant::now())];
            let mut lost = false;
            while events.len() < INPUT_BATCH
                && matches!(crossterm::event::poll(Duration::ZERO), Ok(true))
            {
                match crossterm::event::read() {
                    Ok(event) => events.push((event, Instant::now())),
                    Err(_) => {
                        lost = true;
                        break;
                    }
                }
            }
            // Nothing is waiting on the terminal's reader here, so the
            // terminal can be asked a question and its answer read.
            let resized = events
                .iter()
                .any(|(event, _)| matches!(event, Event::Resize(..)));
            let cursor_row = if resized && !lost {
                crossterm::cursor::position().ok().map(|(_, row)| row)
            } else {
                None
            };
            handle.send(Input { events, cursor_row }).await;
            if lost {
                handle.send(TerminalLost).await;
                break;
            }
        }
    });
}

/// Where the loop goes after a message.
enum Next {
    /// On to the next message.
    Go,
    /// Out of the chat.
    Leave,
}

/// The loop that runs turns: the boundary between the screen and the
/// conversation.
struct Chat<'a> {
    conv: &'a Conversation,
    ai: &'a ActonAI,
    screen: &'a ActorHandle,
    /// Runs the commands the person enters with `!`.
    shell: &'a ActorHandle,
    /// Reads the pictures a message names.
    files: &'a ActorHandle,
    /// How many tokens the model's window leaves for messages, when that is
    /// known.
    window: Option<usize>,
    persist: Option<PersistCtx<'a>>,
    /// Who keeps this chat's settings, when `/settings` has anyone to
    /// reach.
    keeper: Option<&'a ActorHandle>,
    /// What keeps a record of each turn, when turns are recorded.
    records: Option<ChatRecords>,
    /// What keeps the files each turn changes.
    changes: Option<ChatChanges>,
    /// Where `/case` keeps cases, and how.
    cases: super::CaseDesk,
    /// Who owns what the model was told of the project's memory, when it
    /// can change that memory.
    memory: Option<ActorHandle>,
    /// The actor that keeps turns as cases, when turns are recorded.
    keeper_of_cases: Option<&'a ActorHandle>,
    /// The actor that runs a turn again, when turns are recorded.
    again: Option<&'a ActorHandle>,
}

/// What the loop carries from one message to the next.
struct Carried {
    /// What `/case` last proposed, and for which turn. `/case keep` means
    /// the last turn, so a later turn makes it stale.
    proposed: Option<(TurnId, CheckId)>,
    /// The turn `/context` last showed, which its `earlier` and `later` go
    /// on from. `None` for the last one.
    looked_at: Option<TurnId>,
    /// Runs `/again` has described and not started. `/again go` starts
    /// them.
    again: Option<RunPlan>,
    /// How far the conversation is saved.
    saved: Saved,
    /// What the last turn took, for `/receipt`.
    receipt: Option<Receipt>,
    /// The project's instruction files, when the chat uses them.
    agents: Option<AgentsDesk>,
}

/// A check as a person writes it.
fn as_json(expect: &Expect) -> String {
    serde_json::to_string(expect).unwrap_or_default()
}

/// What `plan` would do, with the check as a person writes it.
fn brief_of(plan: &RunPlan) -> Vec<Line> {
    super::again::brief(plan, plan.expect.as_ref().map(as_json).as_deref())
}

/// How many of the tool calls a case carries are listed.
const CALLS_LISTED: usize = 8;

/// A proposed case, with what the person needs to know before they keep it
/// and how to do that.
fn shown(proposal: &Proposal) -> Vec<Line> {
    let mut lines = vec![
        Line::dim("    case     ").with(Tone::Plain, proposal.name.clone()),
        Line::dim("    check    ").with(Tone::Plain, as_json(&proposal.expect)),
    ];
    if proposal.failures.is_empty() {
        lines.push(Line::dim("             this turn's answer passes it"));
    } else {
        lines.push(Line::dim("             this turn's answer fails it:"));
        let failures = proposal.failures.iter();
        lines.extend(failures.map(|failure| Line::dim(format!("             {failure}"))));
    }
    let carries = &proposal.carries;
    if !carries.is_empty() {
        let bytes = carries.iter().map(|call| call.bytes).sum();
        let calls = match carries.len() {
            1 => "1 earlier tool call".to_string(),
            count => format!("{count} earlier tool calls"),
        };
        lines.push(Line::dim("    carries  ").with(
            Tone::Plain,
            format!("{calls} with what they returned, {}", size(bytes)),
        ));
        for call in carries.iter().take(CALLS_LISTED) {
            let what = super::text::truncate(&call.headline.text, 48);
            lines.push(Line::dim(format!(
                "               {}  {what}  {}",
                call.tool,
                size(call.bytes)
            )));
        }
        if let Some(more @ 1..) = carries.len().checked_sub(CALLS_LISTED) {
            lines.push(Line::dim(format!("               and {more} more")));
        }
        if proposal.results_replaced > 0 {
            let said = replaced(proposal.results_replaced);
            lines.push(Line::dim(format!("             {said}")));
        }
        lines.push(Line::dim(
            "             They go into cases.jsonl. Read them there before you share it.",
        ));
    }
    if proposal.usage != crate::messages::Usage::default() {
        lines.push(Line::dim(format!(
            "    asked    {} · counted in what you have spent",
            super::receipt::tokens(&proposal.usage)
        )));
    }
    let keep = Line::dim("  Keep it with ").with(Tone::Accent, "/case keep");
    if carries.is_empty() {
        lines.push(keep.with(
            Tone::Dim,
            ", or write your own: /case {\"contains\": \"…\"}",
        ));
    } else {
        lines.push(
            keep.with(Tone::Dim, ", or ")
                .with(Tone::Accent, "/case keep calls")
                .with(
                    Tone::Dim,
                    " without the results; what the calls wrote stays in",
                ),
        );
        lines.push(Line::dim(
            "  Or write your own check: /case {\"contains\": \"…\"}",
        ));
    }
    lines
}

/// Why `/case` kept nothing.
fn not_kept(why: &CasesErrorKind) -> String {
    match why {
        CasesErrorKind::NoCase(why) => format!("The last turn makes no case: {why}."),
        CasesErrorKind::BadCheck(
            why @ CaseError {
                kind: CaseErrorKind::NotChecks { .. },
                ..
            },
        ) => format!("The case was not kept: the case is not one `eval` can run: {why}"),
        why => format!("The case was not kept: {why}"),
    }
}

impl Chat<'_> {
    async fn run(
        &self,
        heard: &mut mpsc::Receiver<Signal>,
        agents: Option<AgentsDesk>,
    ) -> Result<(), ActonAIError> {
        let mut last_message: Option<String> = None;
        let mut carried = Carried {
            proposed: None,
            looked_at: None,
            again: None,
            saved: saved_so_far(self.conv, &self.persist),
            receipt: None,
            agents,
        };
        // A cap that outlives the process can be partly spent already.
        self.screen
            .send(Spent {
                spend: self.spend().await,
                plans: self.plans().await,
            })
            .await;
        // Asked before anything is written, so that the first message goes
        // out with what the person decided.
        self.settle_files(&carried.agents).await;
        loop {
            self.screen.send(Ready).await;
            let text = loop {
                match heard.recv().await {
                    Some(Signal::Submit(text)) => break text,
                    // Nothing is running to stop.
                    Some(Signal::Interrupt) => {}
                    Some(Signal::Quit) | None => return Ok(()),
                }
            };
            // What the person said no to may be proposed again once they
            // have spoken: "all right, do it" has to work.
            if let Some(keeper) = self.keeper {
                keeper.send(PersonSpoke).await;
            }
            // What reaches this point was entered in the input box, by keys
            // or by a paste. Nothing the model or a tool wrote, and nothing
            // read back from a stored session, is ever looked at for a
            // command to run.
            if let Some(command) = shell::command_in(&text) {
                if matches!(
                    self.command(command, heard, &mut carried.saved).await?,
                    Next::Leave
                ) {
                    return Ok(());
                }
                continue;
            }
            let next = match slash::parse(text.trim()) {
                slash::SlashAction::NotSlash => {
                    last_message = Some(text.clone());
                    self.turn(Sent::new(&text), heard, &mut carried).await?
                }
                slash::SlashAction::Retry => match last_message.clone() {
                    Some(previous) => {
                        let sent = Sent::again(self.conv, &previous, &carried.saved);
                        self.turn(sent, heard, &mut carried).await?
                    }
                    None => {
                        self.say(vec![Line::dim("  There is no message to send again.")])
                            .await;
                        Next::Go
                    }
                },
                slash::SlashAction::Help => {
                    self.say(help()).await;
                    Next::Go
                }
                slash::SlashAction::Clear => {
                    super::clear(self.conv, self.memory.as_ref()).await;
                    last_message = None;
                    // The database keeps the earlier messages; deleting
                    // them would be a surprise. New ones start afresh.
                    carried.saved = carried.saved.cleared();
                    self.say(vec![Line::dim(
                        "  The model starts from an empty conversation. Earlier messages stay saved.",
                    )])
                    .await;
                    Next::Go
                }
                slash::SlashAction::History => {
                    self.say(history_lines(&self.conv.history())).await;
                    Next::Go
                }
                action @ (slash::SlashAction::Settings(_) | slash::SlashAction::Model(_)) => {
                    if self.keeper.is_some() {
                        let arguments = slash::settings_arguments(&action);
                        self.screen.send(Settings { arguments }).await;
                    } else {
                        self.say(vec![Line::dim("  This chat has no settings to show.")])
                            .await;
                    }
                    Next::Go
                }
                slash::SlashAction::Receipt => {
                    // With no turn in this sitting, the last one on record
                    // is shown: an earlier sitting's, or a one-shot
                    // message's.
                    if carried.receipt.is_none() {
                        if let Some(records) = &self.records {
                            carried.receipt = records.last().await.map(|last| {
                                Receipt::of(
                                    TurnReceipt::of(&last.turn, &last.record),
                                    Ok(last.file),
                                )
                            });
                        }
                    }
                    let lines = match &carried.receipt {
                        Some(receipt) => receipt.lines(&self.spend().await, &self.plans().await),
                        None if self.records.is_some() => {
                            vec![Line::dim("  No turn of this conversation is on record yet.")]
                        }
                        None => vec![Line::dim(
                            "  Turns are not recorded: record_chat is off under [cli] in your config.",
                        )],
                    };
                    self.say(lines).await;
                    Next::Go
                }
                slash::SlashAction::Case(rest) => {
                    let mut leaving = false;
                    let lines = self.case(rest, heard, &mut carried, &mut leaving).await;
                    self.say(lines).await;
                    if leaving {
                        Next::Leave
                    } else {
                        Next::Go
                    }
                }
                slash::SlashAction::Again(rest) => {
                    let mut leaving = false;
                    let lines = self.again(rest, heard, &mut carried, &mut leaving).await;
                    self.say(lines).await;
                    if leaving {
                        Next::Leave
                    } else {
                        Next::Go
                    }
                }
                slash::SlashAction::Context(rest) => {
                    let lines = self.context(rest, &mut carried).await;
                    self.say(lines).await;
                    Next::Go
                }
                slash::SlashAction::Login => {
                    let mut leaving = false;
                    let lines = self.login(heard, &mut leaving).await;
                    self.say(lines).await;
                    self.tell_settings_who_is_signed_in().await;
                    if leaving {
                        Next::Leave
                    } else {
                        Next::Go
                    }
                }
                slash::SlashAction::Logout => {
                    let lines = self.logout().await;
                    self.say(lines).await;
                    self.tell_settings_who_is_signed_in().await;
                    Next::Go
                }
                slash::SlashAction::TakesNothing(usage) => {
                    self.say(vec![Line::plain("  ").with(Tone::Dim, usage)])
                        .await;
                    Next::Go
                }
                slash::SlashAction::Agents => {
                    self.agents(&carried.agents).await;
                    Next::Go
                }
                slash::SlashAction::Exit => Next::Leave,
                slash::SlashAction::Unknown(name) => {
                    self.say(vec![Line::plain("  ")
                        .with(Tone::Bad, "✗")
                        .with(Tone::Plain, format!(" {name} is not a command. "))
                        .with(Tone::Dim, "/help lists them.")])
                        .await;
                    Next::Go
                }
            };
            if matches!(next, Next::Leave) {
                return Ok(());
            }
        }
    }

    /// Asks about each instruction file that waits for the person's word.
    async fn settle_files(&self, agents: &Option<AgentsDesk>) {
        let Some(desk) = agents else { return };
        while let Some((shown, question)) = desk.next().await {
            let said = self.ask_about(question).await;
            if let Some(note) = desk.answered(shown, said).await {
                self.say(vec![Line::dim(format!("  {note}"))]).await;
            }
        }
    }

    /// Puts one file to the person and waits for their word.
    async fn ask_about(&self, question: FileQuestion) -> Said {
        let (over, mut said) = mpsc::channel(1);
        self.screen.send(AskAboutFile { question, over }).await;
        // Closed without a word: the terminal is gone.
        said.recv().await.unwrap_or(Said::Later)
    }

    /// `/agents`: asks about the project's instruction files again, those
    /// the person has answered about included.
    async fn agents(&self, agents: &Option<AgentsDesk>) {
        let Some(desk) = agents else {
            return self.say(vec![Line::dim(format!("  {NOT_USED}"))]).await;
        };
        let files = match desk.all().await {
            Ok(files) => files,
            Err(why) => return self.say(vec![refused(why)]).await,
        };
        if files.is_empty() {
            self.say(vec![Line::dim(format!("  {NO_FILES}"))]).await;
        }
        for (shown, question) in files {
            let said = self.ask_about(question).await;
            if let Some(note) = desk.answered(shown, said).await {
                self.say(vec![Line::dim(format!("  {note}"))]).await;
            }
        }
    }

    async fn say(&self, lines: Vec<Line>) {
        self.screen.send(Say { lines }).await;
    }

    /// Runs a command of the person's own and puts it in the conversation.
    ///
    /// The shell actor runs it and tells the screen what it prints. This
    /// waits for its end, passing on a request to stop it. The command and
    /// what it printed then join the conversation as something the person
    /// said, and are saved with the session like any message. No request is
    /// made: the model reads the note with the next message.
    async fn command(
        &self,
        command: &str,
        heard: &mut mpsc::Receiver<Signal>,
        saved: &mut Saved,
    ) -> Result<Next, ActonAIError> {
        if command.is_empty() {
            self.say(vec![Line::dim(
                "  Type the command after the !, as in !git status.",
            )])
            .await;
            return Ok(Next::Go);
        }
        // The screen is told first, so it is ready for the command's end
        // whenever that comes.
        let (over, mut outcome) = mpsc::channel(1);
        self.screen.send(AwaitsCommand { over }).await;
        let (columns, rows) = room_for_output();
        let run = RunCommand::new(command, self.screen)
            .room(columns, rows)
            .window(self.window);
        let id = run.id().clone();
        self.shell.send(run).await;
        let shell = self.shell.tracker();

        let mut leaving = false;
        let finished = loop {
            tokio::select! {
                biased;
                finished = outcome.recv() => break finished,
                // A shell that is gone reports nothing more.
                () = shell.wait() => break None,
                signal = heard.recv(), if !leaving => match signal {
                    Some(Signal::Interrupt) => {
                        self.shell.send(StopCommand { id: id.clone() }).await;
                    }
                    Some(Signal::Quit) | None => {
                        leaving = true;
                        self.shell.send(StopCommand { id: id.clone() }).await;
                    }
                    // The screen holds messages back while a command runs.
                    Some(Signal::Submit(_)) => {}
                },
            }
        };
        // There is no word of the end only when the screen or the shell has
        // stopped.
        let Some(finished) = finished else {
            return Ok(Next::Leave);
        };

        // A command that never ran left nothing to tell the model about.
        if let Some(note) = finished.note {
            self.conv.note(note).await;
            self.conv.sync().await?;
            flush_new_messages(self.conv, &self.persist, saved, Turn::added()).await?;
        }
        if finished.ending == Ending::Exited(Some(0))
            && shell::changes_only_its_own_shell(&finished.command)
        {
            self.say(vec![Line::dim(
                "  Each command starts in the chat's working directory, so this does not carry \
                 over to the next one. Put what follows on the same line, as in !cd docs && ls.",
            )])
            .await;
        }
        Ok(if leaving { Next::Leave } else { Next::Go })
    }

    /// Runs one turn and saves what it added to the conversation.
    ///
    /// A turn the model or its provider failed is reported and the chat
    /// goes on. Only a failure to save ends the chat, because carrying on
    /// would lose what is said from here.
    async fn turn(
        &self,
        mut sent: Sent<'_>,
        heard: &mut mpsc::Receiver<Signal>,
        carried: &mut Carried,
    ) -> Result<Next, ActonAIError> {
        let text = sent.text;
        // A file that changed since the last message is shown before this
        // one goes out.
        self.settle_files(&carried.agents).await;
        self.screen.send(TurnBegan).await;
        let files = match &carried.agents {
            Some(desk) => {
                let (files, said) = desk.give(self.conv).await;
                if !said.is_empty() {
                    let said = said.into_iter().map(|line| Line::dim(format!("  {line}")));
                    self.say(said.collect()).await;
                }
                files
            }
            None => Vec::new(),
        };
        let news = tell_memory_news(
            self.conv,
            self.memory.as_ref(),
            &sent,
            &self.persist,
            &mut carried.saved,
        );
        if let Some(said) = news.await? {
            self.say(vec![Line::dim(format!("  {said}"))]).await;
        }

        // One that is sent again has its pictures.
        if !sent.content.has_images() {
            let (content, said) = pictures::prepared(Some(self.files), text).await;
            sent.content = content;
            if !said.is_empty() {
                self.say(said).await;
            }
        }

        let turn = TurnId::new();
        let recorder = match &self.records {
            Some(records) => Some(records.begin(&turn, text, &files).await),
            None => None,
        };
        let mut options = sent
            .options()
            .leave_out_refused_images()
            .stream_to(self.screen)
            .add_from(self.screen)
            .context_sources(files.iter().cloned());
        if let Some(Ok(recorder)) = &recorder {
            options = options.record(recorder).turn_id(turn.clone());
        }
        if let Some(changes) = &self.changes {
            options = changes.keep(&turn, options).await;
        }

        let mut leaving = false;
        let outcome = {
            let work = self.conv.send_with(sent.content.clone(), options);
            tokio::pin!(work);
            loop {
                tokio::select! {
                    outcome = &mut work => break Some(outcome),
                    signal = heard.recv() => match signal {
                        Some(Signal::Interrupt) => break None,
                        Some(Signal::Quit) | None => {
                            leaving = true;
                            break None;
                        }
                        // The screen holds messages back while a turn runs.
                        Some(Signal::Submit(_)) => {}
                    },
                }
            }
        };

        let (ended, ending) = match &outcome {
            Some(Ok(response)) => (Ended::Completed, TurnEnding::answered(response)),
            Some(Err(failure)) => (
                Ended::Failed,
                TurnEnding::Failed {
                    why: failure.to_string(),
                },
            ),
            None => (Ended::Stopped, TurnEnding::Stopped),
        };
        if ending == TurnEnding::Stopped {
            // A stopped turn is still winding down. The conversation says
            // when it is over, so that nothing it did is missing from its
            // record, and no message it took in is sent once more. A tool
            // that takes its time to stop does not hold the screen: the
            // record is then taken as it stands.
            let _ = tokio::time::timeout(STOPPED_TURN_WAIT, self.conv.sync()).await;
        }
        // What the turn's record says, or why there is none. `None` when
        // turns are not recorded.
        let recorded = match (&self.records, recorder) {
            (Some(records), Some(Ok(_))) => Some(records.over(&turn, ending).await),
            (_, Some(Err(why))) => Some(Err(why)),
            _ => None,
        };
        let receipt = recorded.as_ref().map(|recorded| match recorded {
            Ok(recorded) => Receipt::of(recorded.receipt.clone(), Ok(recorded.file.clone())),
            Err(why) => Receipt::unrecorded(&turn, why.clone()),
        });
        let failure = match &outcome {
            Some(Err(failure)) => failure_lines(failure),
            _ => Vec::new(),
        };
        // What the turn was made with, held against the turn before it.
        let (earlier, setups) = match &recorded {
            Some(Ok(recorded)) => (
                recorded.earlier_setup.as_ref(),
                &recorded.receipt.setups[..],
            ),
            _ => (None, &[][..]),
        };
        let mut notes: Vec<Line> = setup::said_of_turn(earlier, setups)
            .into_iter()
            .map(|said| Line::dim(format!("  {said}")))
            .collect();
        // What the turn did is known from its calls, whatever its answer
        // says of them.
        if let (Some(_), Some(Ok(response))) = (&self.memory, &outcome) {
            if claims_a_change_it_did_not_make(response) {
                notes.push(Line::dim(format!("  {MEMORY_UNCHANGED_NOTE}")));
            }
        }
        let went_without = match &outcome {
            Some(Ok(response)) => response.images_left_out.as_ref(),
            _ => None,
        };
        notes.extend(went_without.and_then(pictures::answered_without));
        // The pages the turn drew on, from its calls: the record's when
        // there is one, since a turn that failed or was stopped has no
        // answer to read them from.
        let sources = super::sources::lines(&match (&receipt, &outcome) {
            (Some(receipt), _) if receipt.not_recorded().is_none() => receipt.sources().to_vec(),
            (_, Some(Ok(response))) => crate::tools::sources(&response.tool_calls),
            _ => Vec::new(),
        });
        // Wait for the screen before saving: what the turn sent it is
        // drawn, in order, ahead of anything said about the turn below.
        let _drawn = self
            .screen
            .ask(TurnOver {
                ended,
                went_in: self.conv.ids_added_while_it_worked(),
                failure,
                brief: receipt.as_ref().map(Receipt::brief),
                spend: self.spend().await,
                plans: self.plans().await,
                setup: setups.first().map(|setup| setup.id().short()),
                notes,
                sources,
            })
            .await;
        if let Some(mut receipt) = receipt {
            // The file has been written as the turn went. This waits for
            // its last write, with how the turn ended.
            if let (Some(records), None) = (&self.records, receipt.not_recorded()) {
                match records.kept(&turn).await {
                    Ok(None) => {}
                    Ok(Some(went)) => {
                        self.say(vec![Line::dim(format!("  {went}"))]).await;
                    }
                    Err(why) => receipt = receipt.not_kept(why),
                }
            }
            if let Some(why) = receipt.not_recorded() {
                self.say(vec![Line::dim(format!(
                    "  This turn's record was not kept: {why}"
                ))])
                .await;
            }
            carried.receipt = Some(receipt);
            // `/context earlier` starts from the last turn again.
            carried.looked_at = None;
        }
        let saved = &mut carried.saved;

        match outcome {
            Some(Ok(response)) => {
                let turn = sent.turn(&response.compactions);
                flush_new_messages(self.conv, &self.persist, saved, turn).await?;
                // The model can say goodbye; only the person ends the
                // chat.
                if self.conv.should_exit() {
                    self.conv.clear_exit();
                    self.say(vec![Line::dim("  The chat stays open. Ctrl+D leaves.")])
                        .await;
                }
            }
            Some(Err(_)) => {
                // The message, and any tool calls that finished before the
                // failure, are part of the session.
                flush_new_messages(self.conv, &self.persist, saved, sent.turn(&[])).await?;
            }
            None => flush_new_messages(self.conv, &self.persist, saved, sent.turn(&[])).await?,
        }
        Ok(if leaving { Next::Leave } else { Next::Go })
    }

    /// `/again`: runs the conversation's last recorded turn several more
    /// times beside the chat, each on its own copy of the files, and says
    /// how the runs went. Runs that need a yes are described first and
    /// started with `/again go`.
    async fn again(
        &self,
        rest: &str,
        heard: &mut mpsc::Receiver<Signal>,
        carried: &mut Carried,
        leaving: &mut bool,
    ) -> Vec<Line> {
        let (Some(records), Some(runs)) = (&self.records, self.again) else {
            return vec![Line::dim(
                "  A turn is run again from its record, and turns are not recorded: \
                 record_chat is off under [cli] in your config.",
            )];
        };
        let Some(last) = records.last().await else {
            return vec![Line::dim(
                "  No turn of this conversation is on record yet.",
            )];
        };
        let waiting = carried.again.take().filter(|plan| plan.turn == last.turn);
        let (times, go) = match rest {
            "" => (3, None),
            "go" => match waiting {
                Some(plan) => (plan.times, Some(plan)),
                None => {
                    return vec![Line::dim(
                        "  No runs are waiting to start. /again 5 describes five.",
                    )]
                }
            },
            number => match number.parse::<usize>() {
                Ok(times) if (1..=MOST_RUNS).contains(&times) => (times, None),
                _ => {
                    return vec![refused(format!(
                        "After /again comes how many runs, from 1 to {MOST_RUNS}, or go."
                    ))]
                }
            },
        };
        let described = go.is_some();
        let ask = PlanTurn::of(records.conversation().clone(), last.turn).times(times);
        let plan = match go {
            Some(plan) => plan,
            None => match self.plan_runs(runs, ask.clone()).await {
                Ok(plan) => plan,
                Err(why) => return vec![refused(why)],
            },
        };
        let brief = brief_of(&plan);
        if !described && !plan.needs_yes.is_empty() {
            carried.again = Some(plan);
            return brief;
        }
        if described {
            self.say(vec![Line::dim(format!(
                "  Running, {} at a time. Ctrl+C stops the runs.",
                plan.at_once
            ))])
            .await;
        } else {
            self.say(brief).await;
        }

        // From here Ctrl+C stops the runs, and does not leave the chat.
        self.screen.send(Working).await;
        let (ear, mut reports) = Ear::open(self.ai).await;
        let start = StartRuns::new(plan.batch.clone(), &ear).agreeing_to(plan.needs_yes.clone());
        let over = match runs.ask(start).await {
            Ok(RunsStarted { result: Ok(()), .. }) => {
                self.until_over(runs, &plan, &mut reports, heard, leaving)
                    .await
            }
            Ok(RunsStarted {
                result: Err(why), ..
            }) if why.kind == AgainErrorKind::CheckChanged => {
                let _ = ear.stop().await;
                // What starts is what the person was shown.
                return match self.plan_runs(runs, ask).await {
                    Ok(plan) => {
                        let mut lines = vec![Line::dim(
                            "  The turn's check changed since, so nothing was started. This \
                             is what would run now:",
                        )];
                        lines.extend(brief_of(&plan));
                        carried.again = Some(plan);
                        lines
                    }
                    Err(why) => vec![refused(why)],
                };
            }
            Ok(RunsStarted {
                result: Err(why), ..
            }) => Err(why.to_string()),
            Err(why) => Err(why.to_string()),
        };
        // It has nothing left to hear.
        let _ = ear.stop().await;
        // The runs' spend is on this chat's books.
        self.screen
            .send(Spent {
                spend: self.spend().await,
                plans: self.plans().await,
            })
            .await;
        match over {
            Ok(over) => {
                let home = dirs::home_dir();
                let mut lines =
                    super::again::summary(&over, plan.expect.is_some(), home.as_deref());
                let limit = self.records.as_ref().map_or(0, ChatRecords::limit_mb);
                let made_room = turn_shelf::said_of_runs(over.removed, over.removed_bytes, limit);
                lines.extend(made_room.map(|said| Line::dim(format!("  {said}"))));
                lines
            }
            Err(why) => vec![refused(format!("The runs did not finish: {why}"))],
        }
    }

    /// Has the runs that were asked for planned, or says why there are none.
    async fn plan_runs(&self, runs: &ActorHandle, ask: PlanTurn) -> Result<RunPlan, String> {
        let system = self
            .cases
            .again
            .as_ref()
            .and_then(|desk| desk.config.cli.as_ref()?.default_system_prompt.clone())
            .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_string());
        // Trying the sandbox takes a copy of the files, which can take a
        // while in a large repository.
        let planned = runs.ask_with_timeout(ask.system_if_missing(system), PLANNING);
        match planned.await {
            Ok(planned) => planned
                .result
                .map_err(|why| format!("This turn cannot be run again: {why}")),
            Err(why) => Err(format!("The runs could not be planned: {why}")),
        }
    }

    /// Shows each run as it ends, and stops them all when the person says
    /// so. Returns what they came to.
    async fn until_over(
        &self,
        runs: &ActorHandle,
        plan: &RunPlan,
        reports: &mut mpsc::UnboundedReceiver<Report>,
        heard: &mut mpsc::Receiver<Signal>,
        leaving: &mut bool,
    ) -> Result<RunsFinished, String> {
        let mut stopping = false;
        loop {
            tokio::select! {
                report = reports.recv() => match report {
                    Some(Report::Ran(run)) => self.say(super::again::row(&run)).await,
                    Some(Report::Over(over)) => return Ok(over),
                    None => return Err("the chat is shutting down".to_string()),
                },
                signal = heard.recv(), if !stopping => {
                    match signal {
                        Some(Signal::Interrupt) => {}
                        Some(Signal::Quit) | None => *leaving = true,
                        // The screen holds messages back until the loop is
                        // ready, so none is lost here.
                        Some(Signal::Submit(_)) => continue,
                    }
                    stopping = true;
                    runs.send(StopRuns::new(plan.batch.clone())).await;
                }
            }
        }
    }

    /// `/context`: what a recorded turn's last request carried, led by what
    /// the model no longer has. The last turn, or the one before or after
    /// the turn that was shown. Read from the turns' records, so a chat that
    /// was taken up again shows them too.
    async fn context(&self, rest: &str, carried: &mut Carried) -> Vec<Line> {
        let Some(records) = &self.records else {
            return vec![Line::dim(
                "  What the model was sent is read from a turn's record, and turns are not \
                 recorded: record_chat is off under [cli] in your config.",
            )];
        };
        let shown = carried.looked_at.clone();
        let (which, none) = match (rest, shown) {
            ("", _) | ("summary", None) => (
                Some(WhichTurn::Last),
                "  No turn of this conversation is on record yet.",
            ),
            ("summary", Some(shown)) => (Some(WhichTurn::This(shown)), ""),
            ("earlier", shown) => {
                let from = match shown {
                    Some(shown) => Some(shown),
                    None => records.context(WhichTurn::Last).await.map(|last| last.turn),
                };
                (
                    from.map(WhichTurn::Before),
                    "  No earlier turn of this conversation is on record.",
                )
            }
            ("later", shown) => (
                shown.map(WhichTurn::After),
                "  That was the last turn. There is no later one on record.",
            ),
            (other, _) => {
                return vec![refused(format!(
                    "/context takes nothing, `earlier`, `later` or `summary`, not `{other}`."
                ))]
            }
        };
        let at = match which {
            Some(which) => records.context(which).await,
            None => None,
        };
        let Some(at) = at else {
            return vec![Line::dim(none)];
        };
        carried.looked_at = Some(at.turn.clone());
        if rest == "summary" {
            super::context::summary_lines(&at)
        } else {
            super::context::lines(&at)
        }
    }

    /// `/case`: keeps the conversation's last recorded turn as a test
    /// case. With nothing after it the model is asked to propose the
    /// check, `keep` keeps what it proposed, and anything else is the
    /// checks as the person writes them. Returns what to say, and sets
    /// `leaving` when the person quit while the model was being asked.
    async fn case(
        &self,
        rest: &str,
        heard: &mut mpsc::Receiver<Signal>,
        carried: &mut Carried,
        leaving: &mut bool,
    ) -> Vec<Line> {
        let (Some(records), Some(cases)) = (&self.records, self.keeper_of_cases) else {
            return vec![Line::dim(
                "  A case is made from a turn's record, and turns are not recorded: \
                 record_chat is off under [cli] in your config.",
            )];
        };
        let Some(StoredRecord { turn, .. }) = records.last().await else {
            return vec![Line::dim(
                "  No turn of this conversation is on record yet.",
            )];
        };
        let proposed = carried
            .proposed
            .as_ref()
            .filter(|(proposed_for, _)| *proposed_for == turn)
            .map(|(_, check)| check.clone());

        let kept = match (rest, proposed) {
            ("", _) => {
                let ask = ProposeCheck::for_turn(records.conversation().clone(), turn);
                return self.propose(cases, ask, heard, carried, leaving).await;
            }
            // What a proposal carries was shown with it.
            ("keep", Some(check)) => {
                let keep = KeepCheck::new(check).earlier_calls(EarlierCalls::Keep);
                cases.ask(keep).await
            }
            ("keep calls", Some(check)) => {
                let keep = KeepCheck::new(check).earlier_calls(EarlierCalls::WithoutResults);
                cases.ask(keep).await
            }
            ("keep" | "keep calls", None) => {
                return vec![Line::dim(
                    "  Nothing is proposed for the last turn. /case asks the model for a check.",
                )]
            }
            (written, _) => match serde_json::from_str::<serde_json::Value>(written) {
                Ok(expect) if expect.is_object() => {
                    let of = records.conversation().clone();
                    let keep = KeepWritten::for_turn(of, turn, expect);
                    cases.ask(keep).await
                }
                _ => {
                    return vec![refused(
                    "After /case comes nothing, keep, keep calls, or the checks as JSON, such as \
                         /case {\"contains\": \"5 days\"}"
                        .to_string(),
                )]
                }
            },
        };
        match kept.map(|kept| kept.result) {
            Ok(Ok(kept)) => {
                carried.proposed = None;
                notes(Some((&kept.dataset, &kept.case)), &kept.made)
                    .into_iter()
                    .map(|note| Line::dim(format!("  {note}")))
                    .collect()
            }
            Ok(Err(CasesError {
                kind: CasesErrorKind::CarriesCalls(proposal),
                ..
            })) => {
                let mut lines = vec![Line::dim(
                    "  Nothing is written yet. Tools were called before this turn, and the case \
                     would hold what they were given and returned:",
                )];
                lines.extend(shown(&proposal));
                carried.proposed = Some((proposal.turn, proposal.check));
                lines
            }
            Ok(Err(why)) => vec![refused(not_kept(&why.kind))],
            Err(why) => vec![refused(format!("The case was not kept: {why}"))],
        }
    }

    /// Has the model propose what a case should check, and shows it. Esc or Ctrl+C skips the wait.
    async fn propose(
        &self,
        cases: &ActorHandle,
        ask: ProposeCheck,
        heard: &mut mpsc::Receiver<Signal>,
        carried: &mut Carried,
        leaving: &mut bool,
    ) -> Vec<Line> {
        let own_check = "  Write the check yourself: /case {\"contains\": \"…\"}";
        if !self.cases.suggest {
            return vec![
                Line::dim("  Suggestions are off (suggestions under [cli] in your config)."),
                Line::dim(own_check),
            ];
        }
        self.say(vec![Line::dim(
            "  Asking the model what a right answer must pass. Ctrl+C skips.",
        )])
        .await;

        // From here Ctrl+C stops the asking, and does not leave the chat.
        self.screen.send(Working).await;
        let conversation = ask.conversation.clone();
        let asking = cases.ask(ask);
        tokio::pin!(asking);
        let mut skipped = false;
        let proposed = loop {
            tokio::select! {
                proposed = &mut asking => break proposed,
                // The actor answers once the request has stopped.
                signal = heard.recv(), if !skipped => {
                    match signal {
                        Some(Signal::Interrupt) => {}
                        Some(Signal::Quit) | None => *leaving = true,
                        // The screen holds messages back until the loop is
                        // ready, so none is lost here.
                        Some(Signal::Submit(_)) => continue,
                    }
                    skipped = true;
                    cases.send(SkipCheck::new(conversation.clone())).await;
                },
            }
        };

        let proposal = match proposed.map(|proposed| proposed.result) {
            Ok(Ok(proposal)) => proposal,
            Ok(Err(why)) => {
                let said = match why.kind {
                    CasesErrorKind::Skipped => Line::dim("  Skipped."),
                    kind @ CasesErrorKind::NoCase(_) => return vec![refused(not_kept(&kind))],
                    CasesErrorKind::NoCheck(error) => refused(match error.kind {
                        // A check `eval` cannot read is not offered.
                        SuggestionErrorKind::NotChecks { why } => {
                            format!("The model proposed a check eval does not know: {why}")
                        }
                        kind => format!("The model proposed no check: {kind}"),
                    }),
                    kind => refused(format!("The model was not asked: {kind}")),
                };
                return vec![said, Line::dim(own_check)];
            }
            Err(error) => {
                return vec![
                    refused(format!("The suggestion was lost: {error}")),
                    Line::dim(own_check),
                ];
            }
        };

        let lines = shown(&proposal);
        carried.proposed = Some((proposal.turn, proposal.check));
        lines
    }

    /// `/login`: signs the person in with ChatGPT without leaving the
    /// chat. The browser is theirs, so this waits for them, and Esc gives
    /// the attempt up.
    #[cfg(any(feature = "tls-ring", feature = "fips"))]
    async fn login(&self, heard: &mut mpsc::Receiver<Signal>, leaving: &mut bool) -> Vec<Line> {
        use crate::chatgpt::ChatGptErrorKind as Kind;

        let Some(chatgpt) = self.ai.chatgpt() else {
            return vec![no_plan_here()];
        };
        if let Ok(status) = chatgpt.status().await {
            if status.can_use_plan() {
                let who = status
                    .account
                    .and_then(|account| account.email)
                    .unwrap_or_else(|| "your ChatGPT account".to_string());
                return vec![Line::dim(format!("  Already signed in as {who}. "))
                    .with(Tone::Accent, "/logout")
                    .with(Tone::Dim, " signs out.")];
            }
        }
        let sign_in = match chatgpt.begin_sign_in().await {
            Ok(sign_in) => sign_in,
            Err(error) => return vec![refused(format!("The sign-in could not start: {error}"))],
        };
        // The address goes to the screen and nowhere else: it is not
        // logged, because it names the account by its email.
        // `ACTON_AI_NO_BROWSER` is `login --no-browser` for the chat: for
        // a machine reached over SSH, whose browser is elsewhere.
        let opened = std::env::var_os("ACTON_AI_NO_BROWSER").is_none()
            && crate::cli::commands::login::open_browser(sign_in.url());
        // From here Esc gives the sign-in up, and does not leave the chat.
        // That holds before the words that say so are on the screen.
        self.screen.send(Working).await;
        self.say(vec![
            Line::of(Tone::Strong, "  Continue with ChatGPT"),
            Line::dim(if opened {
                "  Your browser is opening OpenAI's sign-in page. If it does not, open this \
                 address:"
            } else {
                "  Open this address in a browser on this machine to sign in:"
            }),
            // On a row of its own and as an address, so that it reaches
            // the terminal in one piece and can be copied or clicked.
            Line::of(Tone::Link, sign_in.url()),
            Line::dim("  Waiting for you to finish in the browser. Esc cancels."),
        ])
        .await;

        let cancel = sign_in.canceller();
        let finished = sign_in.finished();
        tokio::pin!(finished);
        let mut stopping = false;
        let outcome = loop {
            tokio::select! {
                outcome = &mut finished => break outcome,
                signal = heard.recv(), if !stopping => match signal {
                    Some(Signal::Interrupt) => {
                        stopping = true;
                        cancel.cancel().await;
                    }
                    Some(Signal::Quit) | None => {
                        stopping = true;
                        *leaving = true;
                        cancel.cancel().await;
                    }
                    // The screen holds messages back until the loop is
                    // ready, so none is lost here.
                    Some(Signal::Submit(_)) => {}
                },
            }
        };
        match outcome {
            Ok(account) if !account.plan_enabled => vec![refused(
                "You are signed in, but the sign-in does not include permission to use your \
                 ChatGPT plan. /login again and allow it."
                    .to_string(),
            )],
            Ok(account) => {
                chatgpt.mark_welcomed().await;
                let who = account.email.as_deref().unwrap_or("your ChatGPT account");
                vec![
                    Line::plain("  ")
                        .with(Tone::Good, "✓ ")
                        .with(Tone::Plain, format!("Signed in as {who}.")),
                    Line::dim(format!(
                        "    Requests on your plan count against its limits: {}",
                        crate::chatgpt::CHATGPT_USAGE_URL
                    )),
                ]
            }
            Err(error) => vec![match &error.kind {
                Kind::Cancelled => Line::dim("  The sign-in was cancelled. Nobody is signed in."),
                Kind::Declined => {
                    refused("You declined in the browser, so nobody is signed in.".to_string())
                }
                Kind::TimedOut => refused(
                    "Nobody finished the sign-in in the browser within five minutes, so nobody \
                     is signed in. /login starts again."
                        .to_string(),
                ),
                _ => refused(format!("The sign-in did not finish: {error}")),
            }],
        }
    }

    /// `/logout`: ends the sign-in on this machine and at OpenAI.
    #[cfg(any(feature = "tls-ring", feature = "fips"))]
    async fn logout(&self) -> Vec<Line> {
        let Some(chatgpt) = self.ai.chatgpt() else {
            return vec![no_plan_here()];
        };
        let out = match chatgpt.sign_out().await {
            Ok(out) => out,
            Err(error) => return vec![refused(format!("Signing out failed: {error}"))],
        };
        if !out.was_signed_in {
            return vec![Line::dim("  Nobody was signed in with ChatGPT.")];
        }
        let mut lines = vec![if out.revoked {
            Line::plain("  ").with(Tone::Good, "✓ ").with(
                Tone::Plain,
                "Signed out of ChatGPT. The sign-in is removed from this machine.",
            )
        } else {
            Line::plain(
                "  Signed out on this machine. OpenAI did not confirm that the session is over \
                 on its side: you can disconnect acton-ai in your ChatGPT settings.",
            )
        }];
        lines.push(
            Line::dim("    A provider on your plan cannot answer until you ")
                .with(Tone::Accent, "/login")
                .with(Tone::Dim, " again."),
        );
        lines
    }

    /// After a sign-in or a sign-out: the settings list says whether
    /// someone is signed in, and its keeper is told what is so now.
    async fn tell_settings_who_is_signed_in(&self) {
        #[cfg(any(feature = "tls-ring", feature = "fips"))]
        if let (Some(keeper), Some(chatgpt)) = (self.keeper, self.ai.chatgpt()) {
            if let Ok(status) = chatgpt.status().await {
                keeper
                    .send(crate::cli::settings::keeper::SignedIn {
                        signed_in: status.can_use_plan(),
                    })
                    .await;
            }
        }
    }

    #[cfg(not(any(feature = "tls-ring", feature = "fips")))]
    async fn login(&self, _: &mut mpsc::Receiver<Signal>, _: &mut bool) -> Vec<Line> {
        vec![no_plan_here()]
    }

    #[cfg(not(any(feature = "tls-ring", feature = "fips")))]
    async fn logout(&self) -> Vec<Line> {
        vec![no_plan_here()]
    }

    /// What has been spent, for the status row.
    ///
    /// Against a cap, it is what the cap counts. Without one, it is what
    /// this chat's requests cost, once there are any. Nothing when that is
    /// not known: a provider that answered has no price.
    async fn spend(&self) -> Spends {
        let usage = self.ai.usage().await;
        usage.map_or_else(
            |_| Spends::default(),
            |usage| Spends::of(&usage, self.ai.provider_names()),
        )
    }

    /// What each provider that is a ChatGPT plan has used, for the status
    /// row and the receipt. Empty when no provider is one, and when the
    /// books cannot be read.
    async fn plans(&self) -> Plans {
        let plans: Vec<String> = self
            .ai
            .provider_names()
            .filter(|name| self.ai.uses_chatgpt_plan(name))
            .collect();
        if plans.is_empty() {
            return Plans::new();
        }
        match self.ai.usage().await {
            Ok(usage) => usage.plan_use(plans.iter().map(String::as_str)),
            Err(_) => Plans::new(),
        }
    }
}

/// What `/login` and `/logout` say in a chat none of whose providers is a
/// ChatGPT plan: the sign-in is for those, and the command that adds one is
/// outside the chat.
fn no_plan_here() -> Line {
    Line::dim(format!(
        "  No provider of this chat uses a ChatGPT plan. Leave the chat and run `{} login \
         chatgpt`: it signs you in and adds one to your config.",
        crate::cli::program_name()
    ))
}

/// A line that says something was not done.
fn refused(why: String) -> Line {
    Line::plain("  ")
        .with(Tone::Bad, "✗ ")
        .with(Tone::Plain, why)
}

/// The room a command's output has on the screen, in columns and rows: the
/// window, less the two columns its lines are set in by and the one the
/// screen keeps free. The command lays its output out to fit.
fn room_for_output() -> (u16, u16) {
    let (columns, rows) = match crossterm::terminal::size() {
        Ok((columns, rows)) if columns > 0 && rows > 0 => (columns, rows),
        _ => (80, 24),
    };
    (columns.saturating_sub(3).max(20), rows)
}

/// Why a turn failed, in the words the same failure gets when it ends a
/// one-shot run, and how to send the message again.
fn failure_lines(failure: &ActonAIError) -> Vec<Line> {
    let steps: Vec<_> = failure.remedies().iter().filter_map(step_here).collect();
    let failure = CliError::from(failure.clone());
    let mut lines = vec![Line::plain("  ")
        .with(Tone::Bad, "✗ ")
        .with(Tone::Strong, failure.to_string())];
    // The chat can do what the hint for a script names a command for.
    for (command, does) in &steps {
        lines.push(
            Line::plain("    ")
                .with(Tone::Accent, *command)
                .with(Tone::Plain, format!(" {does}")),
        );
    }
    if let Some(hint) = failure.hint().filter(|_| steps.is_empty()) {
        lines.push(Line::plain("    ").with(Tone::Plain, hint));
    }
    lines.push(
        Line::dim("    Your message is kept. ")
            .with(Tone::Accent, "/retry")
            .with(Tone::Dim, " sends it again."),
    );
    lines
}

/// The command of this chat that takes the step, and what it does. `None`
/// for a step that is taken elsewhere, which the error says in words.
fn step_here(remedy: &Remedy) -> Option<(&'static str, &'static str)> {
    match remedy {
        Remedy::SignIn { .. } => Some(("/login", "signs you in, here.")),
        Remedy::RaiseCap { .. } => Some(("/settings", "shows the cap and raises it, here.")),
        Remedy::PickModel { .. } => Some(("/model", "moves this chat to another of your models.")),
        Remedy::Shorten => Some(("/clear", "starts again, without the earlier messages.")),
        _ => None,
    }
}

fn help() -> Vec<Line> {
    let mut lines = vec![Line::of(Tone::Strong, "  Commands")];
    for &(name, what) in slash::COMMANDS {
        lines.push(
            Line::plain("    ")
                .with(Tone::Accent, format!("{name:<20}"))
                .with(Tone::Plain, what),
        );
    }
    lines.push(Line::new());
    lines.push(Line::of(Tone::Strong, "  Your own commands"));
    for (name, what) in [
        (
            "!command",
            "run it yourself in the chat's working directory: no sandbox, no approval",
        ),
        (
            "",
            "the model reads the command and its output with your next message",
        ),
        ("Esc, Ctrl+C", "stop it and everything it started"),
    ] {
        lines.push(
            Line::plain("    ")
                .with(Tone::Accent, format!("{name:<20}"))
                .with(Tone::Plain, what),
        );
    }
    lines.push(Line::new());
    lines.push(Line::of(Tone::Strong, "  Keys"));
    for (key, what) in [
        (
            "Enter",
            "send the message; while the model works, it goes in at the next step",
        ),
        (
            "Alt+Enter, Ctrl+J",
            "start a new line; so does a \\ at the end of one",
        ),
        ("Esc, Ctrl+C", "stop the turn in progress"),
        ("Ctrl+C", "clear the box; twice on an empty box leaves"),
        ("Up, Down", "earlier messages; Up takes a queued one back"),
        (
            "@",
            "list the project's files; Up and Down choose, Enter picks",
        ),
        ("Tab", "complete a command"),
        ("Ctrl+D", "leave"),
    ] {
        lines.push(
            Line::plain("    ")
                .with(Tone::Accent, format!("{key:<20}"))
                .with(Tone::Plain, what),
        );
    }
    lines
}

fn history_lines(messages: &[Message]) -> Vec<Line> {
    if messages.is_empty() {
        return vec![Line::dim("  No messages yet.")];
    }
    messages
        .iter()
        .enumerate()
        .map(|(index, message)| {
            let text = message.content.to_transcript();
            // A note is listed as what it is, without the lines and words
            // it has for the model.
            let noted = note::read(message)
                .filter(|said| !said.asks)
                .and_then(|said| said.notes.into_iter().next());
            let (who, text) = match noted {
                Some(Noted::Command(ran)) => ("command".to_string(), ran.to_string()),
                Some(Noted::MemoryChanged(changes)) => ("memory".to_string(), changes),
                Some(Noted::Other(other)) => ("note".to_string(), other),
                None => (message.role.to_string(), text.into_owned()),
            };
            let text = text.trim_start().replace('\n', " ");
            Line::dim(format!("  {index:>3} {who:<9} "))
                .with(Tone::Plain, super::text::truncate(&text, 400))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_note_is_listed_as_what_it_is_and_a_question_as_the_users() {
        let ran = format!("{}\n$ ls\n(no output)\n[exit code 0]", shell::NOTE_OPENING);
        let listed = history_lines(&[
            Message::user(note::wrap(&ran)),
            Message::user(note::wrap("It rains outside.")),
            Message::user("Shall I go out?"),
            Message::assistant("Take an umbrella."),
        ]);
        let listed: Vec<String> = listed.iter().map(Line::text).collect();
        assert_eq!(
            listed,
            [
                "    0 command   $ ls (no output) [exit code 0]",
                "    1 note      It rains outside.",
                "    2 user      Shall I go out?",
                "    3 assistant Take an umbrella.",
            ]
        );
    }

    #[test]
    fn a_failure_names_the_command_of_this_chat_that_helps() {
        let shown = |failure: ActonAIError| -> Vec<String> {
            failure_lines(&failure).iter().map(Line::text).collect()
        };
        let cap = shown(ActonAIError::budget_exceeded(
            crate::accounting::BudgetScope::Total,
            1,
            2,
        ));
        assert_eq!(cap[1], "    /settings shows the cap and raises it, here.");
        assert!(cap[2].contains("/retry"), "{cap:?}");

        let sign_in = shown(ActonAIError::sign_in_required(
            "plan",
            "nobody is signed in",
        ));
        assert_eq!(sign_in[1], "    /login signs you in, here.");

        // Taken elsewhere, so the error alone says it.
        let key = shown(
            ActonAIError::provider_error("the API key was refused").with_remedy(Remedy::AddKey {
                provider: "main".to_owned(),
            }),
        );
        assert_eq!(key.len(), 2, "{key:?}");
    }

    #[test]
    fn the_chat_starts_on_an_empty_window_and_what_was_there_is_a_scroll_away() {
        // A shell's lines fill part of the window, or all of it.
        for lines in [3_u16, 10] {
            let mut terminal = vt100::Parser::new(10, 40, 100);
            for n in 1..=lines {
                terminal.process(format!("line {n}\r\n").as_bytes());
            }
            terminal.process(emptied(10).as_bytes());

            let screen = terminal.screen();
            assert_eq!(screen.contents(), "", "{lines} lines");
            assert_eq!(screen.cursor_position(), (0, 0), "{lines} lines");

            // One window's height back, which is all there was.
            terminal.set_scrollback(10);
            let kept = terminal.screen().contents();
            for n in 1..=lines {
                assert!(kept.contains(&format!("line {n}")), "{kept:?}");
            }
        }
    }
    use crate::actor_host::ActorHost;
    use crate::approval::desk::Answer;
    use crate::conversation::Adding;
    use crate::policy::ToolInvocation;
    use crate::types::{CorrelationId, TurnId};
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

    /// A screen actor on a real runtime, drawing to the test's own stdout,
    /// with the loop's end of the channel in hand.
    async fn started(runtime: &mut ActorRuntime) -> (ActorHandle, mpsc::Receiver<Signal>) {
        let (screen, heard, _clock) = started_with_clock(runtime).await;
        (screen, heard)
    }

    /// As [`started`], with the clock the screen reads in hand.
    async fn started_with_clock(
        runtime: &mut ActorRuntime,
    ) -> (ActorHandle, mpsc::Receiver<Signal>, ManualClock) {
        let (signals, heard) = mpsc::channel(SIGNALS);
        let clock = ManualClock::new();
        let mut screen = runtime.new_actor::<LiveScreen>();
        screen.model.signals = Some(signals);
        screen.model.clock = Arc::new(clock.clone());
        handle_messages(&mut screen);
        (screen.start().await, heard, clock)
    }

    /// The end of a turn that was not recorded.
    fn over(ended: Ended) -> TurnOver {
        TurnOver {
            ended,
            went_in: Vec::new(),
            failure: Vec::new(),
            brief: None,
            spend: Spends::default(),
            plans: Plans::new(),
            setup: None,
            notes: Vec::new(),
            sources: Vec::new(),
        }
    }

    fn key(code: KeyCode, at: Instant) -> Input {
        Input {
            events: vec![(Event::Key(KeyEvent::new(code, KeyModifiers::NONE)), at)],
            cursor_row: None,
        }
    }

    async fn type_text(screen: &ActorHandle, text: &str) {
        let at = Instant::now();
        for c in text.chars() {
            screen.send(key(KeyCode::Char(c), at)).await;
        }
    }

    #[acton_actor(no_default)]
    struct HearsWhatHappens {
        heard: mpsc::UnboundedSender<Happened>,
    }

    impl Default for HearsWhatHappens {
        fn default() -> Self {
            Self {
                heard: mpsc::unbounded_channel().0,
            }
        }
    }

    #[tokio::test]
    async fn what_happens_in_the_chat_is_told_to_whoever_calls_the_person() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (heard, mut happened) = mpsc::unbounded_channel();
        let mut listener = runtime.new_actor::<HearsWhatHappens>();
        listener.model.heard = heard;
        listener.mutate_on_sync::<Happening>(|actor, ctx| {
            let _ = actor.model.heard.send(ctx.message().what);
        });
        let listener = listener.start().await;
        let mut screen = runtime.new_actor::<LiveScreen>();
        screen.model.calling = Some((listener, Calling::here(None)));
        handle_messages(&mut screen);
        let screen = screen.start().await;

        screen.send(TurnBegan).await;
        screen
            .send(Input {
                events: vec![(Event::FocusLost, Instant::now())],
                cursor_row: None,
            })
            .await;
        let (over, _said) = mpsc::channel(1);
        let question = FileQuestion {
            why: "The project has instructions.",
            places: vec!["AGENTS.md".to_string()],
            text: vec!["Use tabs.".to_string()],
            whole: None,
            answered: false,
        };
        screen.send(AskAboutFile { question, over }).await;
        let asked = u64::MAX / 2 + 1;
        screen.send(Withdrawn { ticket: asked }).await;
        screen
            .ask(super::tests::over(Ended::Failed))
            .await
            .expect("it answers");
        screen.send(Working).await;
        screen.send(key(KeyCode::Char('c'), Instant::now())).await;
        screen.send(Ready).await;

        for expected in [
            Happened::WorkBegan,
            Happened::Presence(Presence::Away),
            Happened::Asked(asked),
            Happened::Answered(asked),
            Happened::WorkEnded(WorkEnd::Failed),
            Happened::WorkBegan,
            Happened::Typed,
            Happened::WorkEnded(WorkEnd::Finished),
        ] {
            let heard = tokio::time::timeout(Duration::from_secs(20), happened.recv());
            assert_eq!(heard.await.expect("told in time"), Some(expected));
        }
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_typed_message_reaches_the_loop_when_enter_is_pressed() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (screen, mut heard) = started(&mut runtime).await;

        type_text(&screen, "hello").await;
        screen.send(key(KeyCode::Enter, Instant::now())).await;

        assert!(matches!(heard.recv().await, Some(Signal::Submit(text)) if text == "hello"));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_message_entered_during_a_turn_is_sent_when_the_loop_is_ready() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (screen, mut heard) = started(&mut runtime).await;

        type_text(&screen, "first").await;
        screen.send(key(KeyCode::Enter, Instant::now())).await;
        assert!(matches!(heard.recv().await, Some(Signal::Submit(text)) if text == "first"));

        screen.send(TurnBegan).await;
        type_text(&screen, "second").await;
        screen.send(key(KeyCode::Enter, Instant::now())).await;
        screen
            .ask(over(Ended::Completed))
            .await
            .expect("the screen answers");
        assert!(
            heard.try_recv().is_err(),
            "held back until the loop is ready"
        );

        screen.send(Ready).await;
        assert!(matches!(heard.recv().await, Some(Signal::Submit(text)) if text == "second"));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// Asks the screen what a running turn asks it.
    #[acton_actor]
    struct AskingTurn {
        handed: Option<mpsc::Sender<Adding>>,
    }

    #[tokio::test]
    async fn a_waiting_messages_pictures_are_read_once_and_spoken_of_when_it_goes_in() {
        let folder = tempfile::tempdir().expect("a folder");
        std::fs::write(folder.path().join("a.png"), b"\x89PNG\r\n\x1a\n").expect("written");
        std::fs::write(folder.path().join("b.png"), "text").expect("written");
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let config = crate::mention::ProjectFilesConfig::new(folder.path());
        let files = ProjectFiles::start(&mut runtime, config).await;

        let mut screen = runtime.new_actor::<LiveScreen>();
        screen.model.files = Some(files);
        screen.model.screen.turn_began(Instant::now());
        handle_messages(&mut screen);
        let (told, mut stopped) = mpsc::channel(1);
        screen.after_stop(move |actor| {
            let unsaid = actor.model.read_ahead.values();
            let _ = told.try_send(unsaid.map(|(_, said)| said.len()).sum::<usize>());
            Reply::ready()
        });
        let screen = screen.start().await;
        type_text(&screen, "first").await;
        screen.send(key(KeyCode::Enter, Instant::now())).await;
        type_text(&screen, "see @a.png and @b.png ").await;
        screen.send(key(KeyCode::Enter, Instant::now())).await;

        let (hands, mut handed) = mpsc::channel(1);
        let mut turn = runtime.new_actor::<AskingTurn>();
        turn.model.handed = Some(hands);
        turn.mutate_on_sync::<Adding>(|actor, ctx| {
            if let Some(hands) = &actor.model.handed {
                let _ = hands.try_send(ctx.message().clone());
            }
        });
        let turn = turn.start().await;
        let to_screen = turn.create_envelope(Some(screen.reply_address()));
        for ask in 1..=2 {
            // The keys and the question come from two sides, so the message
            // may not be in the queue yet when it is first asked for.
            let handed = loop {
                to_screen.send(AnythingToAdd::new(TurnId::new(), ask)).await;
                let handed = handed.recv().await.expect("the screen answers");
                if !handed.messages.is_empty() {
                    break handed;
                }
                tokio::task::yield_now().await;
            };
            assert_eq!(handed.messages[0].content.images().count(), 1);
            // The second time it is not read again.
            let _ = std::fs::remove_file(folder.path().join("a.png"));
        }
        screen.stop().await.expect("it stops");
        let unsaid = stopped.recv().await;
        assert_eq!(
            unsaid,
            Some(1),
            "it has not gone in, so nothing is said yet"
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_message_the_turn_took_is_not_sent_again_when_only_its_end_says_so() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (screen, mut heard) = started(&mut runtime).await;

        type_text(&screen, "first").await;
        screen.send(key(KeyCode::Enter, Instant::now())).await;
        assert!(matches!(heard.recv().await, Some(Signal::Submit(text)) if text == "first"));
        screen.send(TurnBegan).await;
        for text in ["second", "third"] {
            type_text(&screen, text).await;
            screen.send(key(KeyCode::Enter, Instant::now())).await;
        }
        let (hands, mut handed) = mpsc::channel(1);
        let mut turn = runtime.new_actor::<AskingTurn>();
        turn.model.handed = Some(hands);
        turn.mutate_on_sync::<Adding>(|actor, ctx| {
            if let Some(hands) = &actor.model.handed {
                let _ = hands.try_send(ctx.message().clone());
            }
        });
        let turn = turn.start().await;
        turn.create_envelope(Some(screen.reply_address()))
            .send(AnythingToAdd::new(TurnId::new(), 1))
            .await;
        let handed = handed.recv().await.expect("the screen answers");

        // The turn was stopped right after it took the first of them, and
        // its `Added` has not arrived.
        let mut stopped = over(Ended::Stopped);
        stopped.went_in = vec![handed.messages[0].id.clone()];
        screen.ask(stopped).await.expect("the screen answers");
        screen.send(Ready).await;

        assert!(matches!(heard.recv().await, Some(Signal::Submit(text)) if text == "third"));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn escape_during_a_turn_asks_the_loop_to_stop_it() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (screen, mut heard) = started(&mut runtime).await;

        screen.send(TurnBegan).await;
        screen.send(key(KeyCode::Esc, Instant::now())).await;

        assert!(matches!(heard.recv().await, Some(Signal::Interrupt)));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// Stands where the approval desk does: asks the screen a question and
    /// passes the answer on.
    #[acton_actor]
    struct Desk {
        screen: Option<ActorHandle>,
        answers: Option<mpsc::Sender<Answered>>,
    }

    #[acton_message]
    struct Ask {
        question: Question,
    }

    /// Lets a second pass on the screen with no key pressed.
    async fn pass_time(screen: &ActorHandle) {
        for _ in 0..10 {
            screen.send(Tick).await;
        }
    }

    /// Asked of the desk: has everything it was sent been passed on?
    #[acton_message]
    struct Passed;

    #[acton_message]
    struct PassedOn;

    impl Request for Passed {
        type Response = PassedOn;
    }

    /// Returns once a question sent to the desk is on the screen: the desk
    /// has passed it on, and the screen has handled what it was sent.
    async fn shown(desk: &ActorHandle, screen: &ActorHandle) {
        desk.ask(Passed).await.expect("the desk answers");
        screen
            .ask(over(Ended::Completed))
            .await
            .expect("the screen answers");
    }

    async fn desk(
        runtime: &mut ActorRuntime,
        screen: &ActorHandle,
    ) -> (ActorHandle, mpsc::Receiver<Answered>) {
        let (answers, answered) = mpsc::channel(4);
        let mut desk = runtime.new_actor::<Desk>();
        desk.model.screen = Some(screen.clone());
        desk.model.answers = Some(answers);
        desk.mutate_on::<Ask>(|actor, ctx| {
            let question = ctx.message().question.clone();
            let envelope = actor
                .model
                .screen
                .as_ref()
                .map(|screen| actor.handle().create_envelope(Some(screen.reply_address())));
            Reply::pending(async move {
                if let Some(envelope) = envelope {
                    envelope.send(question).await;
                }
            })
        });
        desk.mutate_on::<Passed>(|_actor, ctx| {
            let reply = ctx.reply_envelope();
            Reply::pending(async move { reply.send(PassedOn).await })
        });
        desk.mutate_on::<Answered>(|actor, ctx| {
            let answers = actor.model.answers.clone();
            let answered = ctx.message().clone();
            Reply::pending(async move {
                if let Some(answers) = answers {
                    let _ = answers.send(answered).await;
                }
            })
        });
        (desk.start().await, answered)
    }

    fn question(ticket: u64) -> (Question, watch::Sender<()>) {
        let (hold, leash) = watch::channel(());
        let question = Question {
            ticket,
            invocation: ToolInvocation {
                tool_name: "bash".to_string(),
                arguments: serde_json::json!({ "command": "ls" }),
                tool_call_id: "call_1".to_string(),
                correlation_id: CorrelationId::new(),
                turn_id: TurnId::new(),
                conversation: None,
                agent: None,
                delegated_by: None,
            },
            leash,
        };
        (question, hold)
    }

    #[tokio::test]
    async fn a_key_pressed_after_the_question_answers_whoever_asked() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (screen, _heard, clock) = started_with_clock(&mut runtime).await;
        let (desk, mut answered) = desk(&mut runtime, &screen).await;

        let (question, hold) = question(7);
        desk.send(Ask { question }).await;
        shown(&desk, &screen).await;
        // Typed ahead, read before the question was shown: not an answer.
        screen
            .send(key(
                KeyCode::Char('a'),
                clock.now() - Duration::from_secs(5),
            ))
            .await;
        // Read, and answered with one key.
        clock.advance(Duration::from_secs(2));
        screen.send(key(KeyCode::Char('y'), clock.now())).await;
        // The key counts once time has passed with no other key.
        pass_time(&screen).await;

        let answer = answered.recv().await.expect("an answer");
        assert_eq!(answer.ticket, 7);
        assert_eq!(answer.answer, Answer::Yes);
        // The call is over, which ends the task watching for it to be
        // abandoned.
        drop(hold);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// The whole way round with the real keeper and the real screen: the
    /// model's proposal goes on the screen, and the key the person
    /// presses there is what changes the setting.
    #[tokio::test]
    async fn a_key_on_the_screen_is_what_makes_a_proposed_change() {
        use crate::cli::settings::keeper::{self, tests::a_sheet, Propose, Reach};
        use crate::cli::settings::Id;

        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (screen, _heard, clock) = started_with_clock(&mut runtime).await;
        let keeper = keeper::start(&mut runtime, a_sheet(), Reach::default()).await;
        keeper
            .send(Staffed {
                person: screen.clone(),
            })
            .await;
        let temperature =
            |sheet: Sheet| sheet.entry(Id::Temperature).expect("listed").shown.clone();

        let (hold, leash) = watch::channel(());
        let asked = keeper.ask(Propose {
            named: "temperature".to_string(),
            value: "0.2".to_string(),
            reason: "steadier answers".to_string(),
            leash,
        });
        tokio::pin!(asked);
        // The first poll sends the proposal. Its answer waits for a key.
        assert!(futures::poll!(&mut asked).is_pending());
        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        assert_eq!(temperature(sheet), "0.7", "asked, and nothing changed");
        screen
            .ask(over(Ended::Completed))
            .await
            .expect("the screen answers");
        assert!(futures::poll!(&mut asked).is_pending());

        clock.advance(Duration::from_secs(2));
        screen.send(key(KeyCode::Char('y'), clock.now())).await;
        pass_time(&screen).await;

        let outcome = asked.await.expect("answered");
        assert!(matches!(outcome, Outcome::Changed(_)), "{outcome:?}");
        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        assert_eq!(temperature(sheet), "0.2");
        drop(hold);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_key_followed_by_more_typing_is_not_an_answer() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (screen, _heard, clock) = started_with_clock(&mut runtime).await;
        let (desk, mut answered) = desk(&mut runtime, &screen).await;

        let (question, hold) = question(8);
        desk.send(Ask { question }).await;
        shown(&desk, &screen).await;
        // "also", begun without seeing the question.
        clock.advance(Duration::from_secs(2));
        for c in "also".chars() {
            screen.send(key(KeyCode::Char(c), clock.now())).await;
            clock.advance(Duration::from_millis(150));
            screen.send(Tick).await;
        }
        pass_time(&screen).await;
        // Then the answer they meant.
        clock.advance(Duration::from_secs(5));
        screen.send(key(KeyCode::Char('n'), clock.now())).await;
        pass_time(&screen).await;

        let answer = answered.recv().await.expect("an answer");
        assert_eq!(answer.ticket, 8);
        assert_eq!(answer.answer, Answer::No, "not the `a` of \"also\"");
        drop(hold);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn an_abandoned_call_is_answered_no_without_a_key() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (screen, _heard) = started(&mut runtime).await;
        let (desk, mut answered) = desk(&mut runtime, &screen).await;

        let (question, hold) = question(9);
        desk.send(Ask { question }).await;
        shown(&desk, &screen).await;
        drop(hold);

        let answer = answered.recv().await.expect("an answer");
        assert_eq!(answer.ticket, 9);
        assert_eq!(answer.answer, Answer::No);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }
}
