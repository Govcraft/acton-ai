//! Interactive terminal UX for `acton-ai chat`.
//!
//! Owns the REPL: line editing + persistent history (via `reedline`), slash
//! commands, streaming display, spinner, and (styled) speaker labels. The
//! chat itself is the library's [`crate::session`], which saves it too. The
//! library-level [`Conversation::run_chat_with`] remains a thin stdin/stdout
//! loop for programmatic use.

mod again;
mod agents_md;
pub(crate) mod ansi;
mod back_view;
pub mod banner;
mod calling;
pub(crate) mod chats;
pub(crate) mod chats_view;
mod clipboard;
pub(crate) mod composer;
mod context;
mod editor;
mod keyboard;
mod keys;
mod line;
#[cfg(all(target_os = "linux", feature = "pictures"))]
mod linux_clipboard;
mod live;
mod markdown;
mod painter;
mod pictures;
pub(crate) mod project;
mod question;
mod receipt;
pub mod render;
mod screen;
pub(crate) mod settings_view;
pub mod setup;
pub(crate) mod skills;
pub mod slash;
mod sources;
pub mod spinner;
pub mod style;
pub(crate) mod task_news;
#[cfg(all(unix, feature = "pictures"))]
mod terminal_clipboard;
pub(crate) mod text;
pub mod tool_render;
mod tool_view;
mod turn_news;
mod viewer;

pub(crate) use agents_md::{left_out, AgentsDesk, FileQuestion, Said};
pub(crate) use back_view::outcome_lines;
pub(crate) use receipt::{grouped, usd};
use std::future::Future;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
pub(crate) use text::printable;

pub(crate) use question::ask_about_file;

use acton_reactive::prelude::*;
use futures::FutureExt as _;
use reedline::{DefaultPrompt, DefaultPromptSegment, Signal};

use crate::approval::desk::Guard;
use crate::cli::agents::AgentDesk;
use crate::cli::output::{fitted, room_on};
use crate::cli::settings::keeper::{AttachChat, Confirm, Look, Outcome, Pending, Withdraw};
use crate::cli::settings::Id;
use crate::cli::stopping::{chat_is_ended, CHAT_SAVES_WITHIN};
use crate::cli::typed::ChatTyped;
use crate::config::conversation::ConversationSettings;
use crate::conversation::Conversation;
use crate::error::ActonAIError;
use crate::facade::ActonAI;
use crate::messages::{Image, Message};
use crate::providers::ProviderInfo;
use crate::session::back::WentBack;
use crate::session::broke_off::Unfinished;
use crate::session::chat::{Clear, CLOSE_LIMIT};
use crate::session::note::NewPlace;
use crate::session::open::OpenedChat;
use crate::session::row::{LastExchange, Question, What};
use crate::session::sessions::{OpenSession, Session, SessionError, Sessions};
use crate::session::view::View;

use self::chats::{Another, TakeAnother};
use self::clipboard::{Clipboard, CopiedRead, NoPicture, ReadCopied, ANSWERS};
use self::line::{Ask, LineChats, Next, Turns};
pub(crate) use self::project::{ProjectSide, TaskSaid};
pub use self::screen::Facts;
use self::screen::{NO_PLAN, NO_PLAN_YET};
use self::skills::Skills;
pub use self::slash::Place;
use self::style::Theme;
use crate::input::{PlanWords, SavedUnsent, Unsent};
use crate::projects::work::{LeaveProject, StopTask};
use crate::tools::present_plan::GO_AHEAD;

/// Options bag for `run`. Passing a struct keeps the signature stable as
/// new toggles land in follow-up PRs.
pub struct RunOptions {
    /// The chat.
    pub(crate) chat: TheChat,
    /// Who keeps what is typed, and what was typed before.
    pub(crate) typed: Option<(ChatTyped, Vec<String>)>,
    /// When true, buffer each turn's response and render it as markdown
    /// once streaming completes. Token-by-token display is suppressed —
    /// the spinner carries the "still working" signal instead.
    pub render_markdown: bool,
    /// What the status row says about the session.
    pub facts: Facts,
    /// The chat's settings, for `/settings`.
    pub settings: Option<SettingsDesk>,
    /// The project's `AGENTS.md` files, which the person is asked about.
    /// `None` in a chat that uses none.
    pub(crate) agents: Option<AgentsDesk>,
    /// The agents the chat can run as. `None` in one that stays with the
    /// agent it has.
    pub(crate) runs_as: Option<AgentDesk>,
    /// What keeps a record of each turn. `None` records nothing.
    pub(in crate::cli) records: Option<crate::cli::chat_records::ChatRecords>,
    /// What `/case` needs to keep a turn as a test case.
    pub cases: CaseDesk,
    /// The chat's [`ProjectMemory`](crate::memory::ProjectMemory), when it
    /// has the tools that change project memory. The model hears from it of
    /// changes made elsewhere, and an answer that speaks of a change none
    /// of the tools made is said so.
    pub memory: Option<ActorHandle>,
    /// Whether the terminal calls the person back when an answer is needed
    /// or long work is done, and its title says how the chat stands. Only
    /// the pinned chat does.
    pub notify: bool,
    /// Where the chat stopped the last time, for one that is opened again.
    pub last: Option<LastExchange>,
    /// What became of going back, in a chat that is opened again for it.
    pub(crate) went_back: Option<WentBack>,
    /// How the other chats are found and opened. `None` in a chat that is
    /// not among them.
    pub(crate) others: Option<chats::Finding>,
    /// What went wrong as the chat was changed, in sentences.
    pub(crate) trouble: Vec<String>,
    /// The project, in the chat with its coordinator. Only the pinned chat
    /// shows it.
    pub(crate) project: Option<ProjectSide>,
}

/// The chat that a screen shows.
#[derive(Debug)]
pub(crate) enum TheChat {
    /// One that is opened for the screen, and closed with it.
    Opens(Box<OpenSession>),
    /// One that runs already. Whoever has it open closes it.
    Runs {
        session: Box<Session>,
        /// Says so to them.
        leave: Leave,
    },
}

/// Has a chat closed that somebody else opened, without waiting for it.
#[derive(Debug)]
pub(crate) struct Leave {
    pub(crate) work: ActorHandle,
    /// The task whose chat it is. `None` for the coordinator's, with which
    /// the whole project is left.
    pub(crate) task: Option<u32>,
}

/// The chat on the screen.
struct OnScreen {
    session: Session,
    leave: Option<Leave>,
}

impl TheChat {
    /// Has the chat run, if it does not yet.
    async fn begin(self, ai: &ActonAI) -> Result<OnScreen, ActonAIError> {
        match self {
            Self::Opens(open) => {
                let sessions = Sessions::start(ai).await;
                let session = open.ask(&sessions).await;
                let failed = |error: SessionError| ActonAIError::prompt_failed(error.to_string());
                Ok(OnScreen {
                    session: session.map_err(failed)?,
                    leave: None,
                })
            }
            Self::Runs { session, leave } => Ok(OnScreen {
                session: *session,
                leave: Some(leave),
            }),
        }
    }
}

impl OnScreen {
    /// Closes the chat, and gives it as it was left. What runs is stopped
    /// and saved, in a hurry when the program `is_cut_off`.
    async fn close(self, is_cut_off: bool) -> View {
        match self.leave {
            _ if is_cut_off => self.session.cut_off(CHAT_SAVES_WITHIN).await,
            None => self.session.close(CLOSE_LIMIT).await,
            Some(Leave { work, task }) => {
                match task {
                    Some(number) => work.send(StopTask { number }).await,
                    None => work.send(LeaveProject).await,
                }
                let closed = self.session.closed();
                match runtime::time::timeout(CLOSE_LIMIT * 2, closed).await {
                    Ok(view) => view,
                    // Nobody is there any more to do it.
                    Err(_) => self.session.close(CLOSE_LIMIT).await,
                }
            }
        }
    }
}

/// How the person left the chat.
#[derive(Debug)]
pub(crate) enum Left {
    /// It is over.
    Over,
    /// They did not: a signal ended the program, or the terminal is gone.
    /// Nothing can be printed.
    CutOff,
    /// The conversation went back, and the chat goes on as another one under
    /// the same name. Open that again.
    WentBack {
        went: Box<WentBack>,
        /// What the chat had chosen for itself.
        settings: Arc<ConversationSettings>,
    },
    /// They changed to another chat, which is open and stays claimed.
    ForAnother {
        chat: Box<OpenedChat>,
        /// Where it goes that is new to it, which they agreed to.
        place: Option<NewPlace>,
        /// What of the one they left was not saved, as a sentence.
        lost: Option<String>,
    },
}

/// Where `/case` keeps cases, and how.
#[derive(Debug, Clone, Default)]
pub struct CaseDesk {
    /// The dataset cases are added to.
    pub dataset: PathBuf,
    /// Whether the model is asked to propose the check.
    pub suggest: bool,
    /// What `/again` needs to start a runtime for each run. `None` when
    /// the chat cannot make runs.
    pub again: Option<std::sync::Arc<AgainDesk>>,
}

/// What a run beside the chat is launched from.
#[derive(Debug, Clone)]
pub struct AgainDesk {
    /// The chat's configuration as it was read, credentials included: a
    /// run reaches the same providers.
    pub config: crate::config::ActonAIConfig,
    /// The file it was read from, when there was one.
    pub config_file: Option<PathBuf>,
}

/// How the screen reaches the chat's settings.
#[derive(Debug, Clone)]
pub struct SettingsDesk {
    /// The actor that keeps them. It answers
    /// [`Look`](crate::cli::settings::keeper::Look) with the sheet and a
    /// change with what became of it.
    pub(crate) keeper: ActorHandle,
    /// Whether commands run in the sandbox, for the status row.
    pub(crate) sandboxed: bool,
    /// Whether an allowlist took the place of asking, for the status row.
    pub(crate) allowlist: bool,
    /// The runtime, which knows its providers and has their services asked
    /// for more models.
    pub(crate) ai: Option<crate::facade::ActonAI>,
}

impl SettingsDesk {
    /// The settings kept by `keeper`.
    #[must_use]
    pub(crate) fn new(keeper: ActorHandle, sandboxed: bool, allowlist: bool) -> Self {
        Self {
            keeper,
            sandboxed,
            allowlist,
            ai: None,
        }
    }

    /// The providers the chat can move to are those of `ai`.
    #[must_use]
    pub(crate) fn with_providers_of(mut self, ai: crate::facade::ActonAI) -> Self {
        self.ai = Some(ai);
        self
    }

    /// The provider the chat is on, where the settings answer.
    async fn provider(&self) -> Option<String> {
        let sheet = self.keeper.ask(Look).await.ok()?;
        Some(sheet.entry(Id::Provider)?.shown.clone())
    }
}

/// How tool calls are held back, in the few words the status row has
/// room for.
///
/// `allowlist` says that the tool policy in force has an `allow` list
/// ([`ApprovalInForce::Allowlist`](crate::safe_defaults::ApprovalInForce)).
/// Nobody is asked then, and the row must not say otherwise. The mode still
/// refuses when it is `deny`.
#[must_use]
pub fn safety_summary(
    sandboxed: bool,
    approval: crate::config::ApprovalMode,
    allowlist: bool,
) -> String {
    let sandbox = if sandboxed {
        "sandbox on"
    } else {
        "sandbox off"
    };
    let approval = match approval {
        crate::config::ApprovalMode::Deny => "refuses changes",
        _ if allowlist => "listed tools run without asking",
        crate::config::ApprovalMode::Ask => "asks before changes",
        crate::config::ApprovalMode::Auto => "changes without asking",
    };
    format!("{sandbox} · {approval}")
}

/// [`safety_summary`] in the few words a narrow window has room for.
#[must_use]
pub fn safety_in_short(
    sandboxed: bool,
    approval: crate::config::ApprovalMode,
    allowlist: bool,
) -> String {
    let sandbox = if sandboxed { "sandbox" } else { "no sandbox" };
    let approval = match approval {
        crate::config::ApprovalMode::Deny => "refuses",
        _ if allowlist => "allowlist",
        crate::config::ApprovalMode::Ask => "asks",
        crate::config::ApprovalMode::Auto => "auto",
    };
    format!("{sandbox} · {approval}")
}

/// Said when words that are on screen are no part of the answer: their
/// request broke off, and another one goes out in its place.
pub(crate) const STARTS_OVER: &str = "that answer broke off; it starts over";

/// What the model is told about the screen its answers appear on.
///
/// A model that takes its reader for a bare terminal avoids tables and
/// code fences, and says it cannot show colour. One that takes its reader
/// to have seen all of a command's output says "as shown above" about
/// lines the screen left out. It is told only when it is true: see
/// [`screen_note`].
pub const SCREEN_NOTE: &str = "\
DISPLAY: Your answers appear in a terminal that formats Markdown: headings, lists, tables, and \
code blocks, colored by language when the fence names one. A shell command's output is shown in \
its own colors, but when it has more than 5 lines the person sees only its first and last \
lines until they press Ctrl+O: put what they must see in your answer. If asked for colored text, write ANSI color codes \
in a code block; never put them in ordinary code.";

/// What a model is told about the pinned screen when colours are off.
/// Its answers are shown as written there, and a command's output is cut
/// short all the same.
pub const PLAIN_SCREEN_NOTE: &str = "\
DISPLAY: Your answers appear in a terminal as plain text, exactly as you write them, without \
colors. When a shell command's output has more than 5 lines the person sees only its first and \
last lines until they press Ctrl+O: put what they must see in your answer.";

/// What to tell the model about the screen an interactive chat is on, when
/// there is something to tell: nothing for the line prompt, which shows a
/// command's output in its own way.
#[must_use]
pub fn screen_note() -> Option<&'static str> {
    // The pinned chat draws on stdout, so that is the stream whose colours
    // the model is told about.
    note_for(
        live::usable(),
        crate::cli::output::OutputWriter::use_colors_on_stdout(),
    )
}

fn note_for(pinned: bool, colors: bool) -> Option<&'static str> {
    match (pinned, colors) {
        (true, true) => Some(SCREEN_NOTE),
        (true, false) => Some(PLAIN_SCREEN_NOTE),
        (false, _) => None,
    }
}

/// Empties the window for an interactive chat to draw on. What was on the
/// screen moves into the terminal's scrollback. Call it before the launch
/// prints anything, so that what the launch says stays on the screen.
/// Does nothing unless the chat is going to show the pinned input box.
pub fn start_on_an_empty_window() {
    live::start_on_an_empty_window();
}

/// Whether this terminal can show the guided setup and the pinned input
/// box: a real terminal on both ends that can move its cursor.
#[must_use]
pub fn pinned() -> bool {
    live::usable()
}

/// What was not sent when the chat was last open. One that is there and
/// cannot be read is `trouble`.
async fn not_sent(typed: Option<&ChatTyped>, trouble: &mut Vec<String>) -> Option<SavedUnsent> {
    match typed?.unsent().await {
        Ok(saved) => saved,
        Err(error) => {
            trouble.push(error.to_string());
            None
        }
    }
}

/// Keeps the pictures that wait for a message at the line prompt in the
/// place of what was `kept`.
async fn keep_pictures(typed: Option<&ChatTyped>, kept: &mut Unsent, pictures: &[Image]) {
    let now = Unsent::default().with_pictures(pictures.iter().cloned());
    if let Some(typed) = typed.filter(|_| now != *kept) {
        typed.keep_unsent(now.clone()).await;
        *kept = now;
    }
}

/// Run the interactive chat REPL.
///
/// Drives a reedline-based input loop, dispatches slash commands, and streams
/// responses through the supplied [`Conversation`]. Returns when the user
/// exits via `/exit`, `Ctrl+D`, or the model calls the exit tool.
///
/// # Errors
///
/// Returns any error raised while streaming an LLM response or while driving
/// the reedline read-loop.
pub(crate) async fn run(
    conv: &Conversation,
    ai: &ActonAI,
    options: RunOptions,
) -> Result<Left, ActonAIError> {
    // A terminal gets the input box pinned at its bottom. Anything else,
    // and a terminal that cannot move its cursor, gets the line prompt.
    if live::usable() {
        return live::run(conv, ai, options).await;
    }
    let RunOptions {
        chat,
        typed,
        render_markdown,
        facts: Facts {
            workspace, place, ..
        },
        settings,
        agents,
        runs_as,
        // The line prompt has nowhere to show a receipt.
        records: _,
        cases: _,
        // The session tells the model of changes, and the turn the person.
        memory: _,
        // It cannot tell when the person leaves.
        notify: _,
        last,
        // It has no `/back`.
        went_back: _,
        others,
        mut trouble,
        // A project's chat opens on the screen only.
        project: _,
    } = options;

    let on_screen = chat.begin(ai).await?;
    let session = on_screen.session.clone();
    // The questions of the chat's calls come here, for as long as this is
    // held.
    let presence = session.attend().await;
    if let Some(desk) = &settings {
        let chat = session.clone();
        desk.keeper.send(AttachChat { chat }).await;
    }

    let theme = Theme::resolve();
    let mut runtime = ai.runtime().clone();
    // A signal ends the chat also while it waits for the person or the model.
    let signal = chat_is_ended().boxed().shared();
    let ends = signal.clone();
    let turns = Turns::start(
        &mut runtime,
        &session,
        &theme,
        render_markdown,
        &agents,
        ends,
    )
    .await;

    let (typed, earlier) = typed.unzip();
    let earlier = earlier.unwrap_or_default();
    let unsent = not_sent(typed.as_ref(), &mut trouble).await;
    let skills = Skills::of(ai);
    let mut editor = editor::build(earlier, skills.clone(), place);
    let _pastes = editor::WholePastes::ask_for();
    let left_prompt = DefaultPrompt::new(
        DefaultPromptSegment::Basic(theme.user_prompt_label.clone()),
        DefaultPromptSegment::Empty,
    );

    if let Some(last) = &last {
        print_last(last, &theme);
    }
    for why in trouble {
        println!("{}{why}{}", theme.warn_open, theme.dim_close);
    }
    let mut others = LineChats::start(&mut runtime, others).await;

    let clipboard = Clipboard::start(&mut runtime).await;
    // The copied pictures that go with the next message.
    let mut copied: Vec<Image> = Vec::new();
    // What is kept of what was not sent. A line that is being written here
    // cannot be seen before it is entered.
    let mut kept = Unsent::default();
    if let Some(saved) = unsent {
        for said in screen::unsent::differences(&saved, workspace.as_deref()) {
            println!("{}{said}{}", theme.dim_open, theme.dim_close);
        }
        println!(
            "{}{}{}",
            theme.dim_open,
            screen::unsent::BACK,
            theme.dim_close
        );
        for image in &saved.unsent.pictures {
            let name = clipboard::name_of(image);
            println!("{}+ {name}{}", theme.dim_open, theme.dim_close);
        }
        editor::write(&mut editor, &saved.unsent.text);
        copied.clone_from(&saved.unsent.pictures);
        kept = saved.unsent;
    }
    let mut is_first = true;

    // Asked before anything is written, so that the first message goes out
    // with what the person decided.
    unless(signal.clone(), turns.settle_files()).await;

    // A change to a setting that waits for the person to type its word.
    let mut awaiting_word: Option<Pending> = None;
    // The chat was to move to another model and did not. What the person
    // had typed before they could read so is not sent to the old one.
    let mut stayed = false;

    let result = loop {
        if !std::mem::take(&mut is_first) {
            keep_pictures(typed.as_ref(), &mut kept, &copied).await;
        }
        // reedline's `read_line` is blocking — move it to a dedicated thread
        // so it doesn't pin a tokio worker. We pass ownership in and back so
        // history state persists across turns.
        let prompt = left_prompt.clone();
        let is_asked = awaiting_word.is_some() || others.asks();
        let read = tokio::task::spawn_blocking(move || {
            let typed_ahead = stayed && crossterm::event::poll(Duration::ZERO).unwrap_or(false);
            let (editor, sig) = editor::read(editor, &prompt, is_asked);
            (editor, sig, typed_ahead)
        });
        let Some(read) = unless(signal.clone(), read).await else {
            // The editor still reads, so it does not put this back.
            let _ = crossterm::terminal::disable_raw_mode();
            break Ok(());
        };

        let (returned, sig) = match read {
            Ok((editor, sig, typed_ahead)) => {
                stayed = typed_ahead;
                (editor, sig)
            }
            Err(join_err) => {
                break Err(ActonAIError::prompt_failed(format!(
                    "reedline read thread panicked: {join_err}"
                )));
            }
        };
        editor = returned;

        let line = match sig {
            Ok(Signal::Success(buffer)) => buffer,
            Ok(Signal::CtrlC) => {
                // At the prompt, Ctrl+C is not "exit" — hint and continue.
                eprintln!(
                    "{}(type /exit or press Ctrl+D to quit){}",
                    theme.dim_open, theme.dim_close
                );
                continue;
            }
            Ok(Signal::CtrlD) => {
                // The box is empty: they may have taken out what came back.
                keep_pictures(typed.as_ref(), &mut kept, &copied).await;
                break Ok(());
            }
            Ok(other) => {
                // `Signal` is `#[non_exhaustive]`; future variants land here.
                tracing::debug!(?other, "reedline returned unhandled signal — continuing");
                continue;
            }
            Err(e) => {
                break Err(ActonAIError::prompt_failed(format!(
                    "reedline read_line failed: {e}"
                )));
            }
        };

        let trimmed = line.trim();
        // Whatever is entered next answers a change that waits for its
        // word: the word confirms it and anything else, an empty line
        // included, leaves the setting as it was.
        if let Some(pending) = awaiting_word.take() {
            if let Some(desk) = &settings {
                let still = confirm_at_the_prompt(desk, &pending, trimmed).await;
                stayed = still || (stayed && !pending.moves);
            }
            continue;
        }
        // The same goes for the question where another chat goes.
        if others.asks() {
            if others.answered(trimmed).await == Next::Exit {
                break Ok(());
            }
            continue;
        }
        // Copied pictures can go without a word.
        if trimmed.is_empty() && copied.is_empty() {
            continue;
        }
        if let Some(typed) = typed.as_ref().filter(|_| !trimmed.is_empty()) {
            typed.keep(trimmed).await;
        }

        // Running a command of the person's own needs the screen that
        // shows it as it runs. Sent on as a message, it would only confuse.
        if crate::shell::command_in(trimmed).is_some() {
            println!(
                "{}(running a command with ! needs the chat's input box, which this terminal \
                 does not get: the line prompt is used when TERM is dumb or \
                 ACTON_AI_CHAT_UI=classic){}",
                theme.dim_open, theme.dim_close
            );
            continue;
        }

        // One may have been added or changed since the last look.
        if trimmed.starts_with('/') {
            skills.look().await;
        }
        let waits = skills.waits(trimmed);
        let action = slash::parse(trimmed);
        if let Some(why) = slash::not_here(&action, place) {
            println!("{why}");
            continue;
        }
        let asks = waits.is_some()
            || skills.started(trimmed).is_some()
            || matches!(
                action,
                slash::SlashAction::NotSlash | slash::SlashAction::Retry
            )
            || matches!(action, slash::SlashAction::Plan(words) if words != PlanWords::TurnOver);
        // A skill of the project is read by the person before the model.
        if let Some((shown, question)) = waits.filter(|_| !stayed) {
            let called = question.called.clone();
            let said = question::ask_about_file(question).await;
            let note = skills.answered(shown, said).await;
            if note.is_some() || said != agents_md::Said::Use {
                let why = note.unwrap_or_else(|| format!("{called} is not used"));
                println!("{}(not sent: {why}){}", theme.dim_open, theme.dim_close);
                continue;
            }
        }
        let started = skills.started(trimmed);
        match action {
            // Typed before the person could read that the chat did not move.
            _ if stayed && asks => {
                let on = match &settings {
                    Some(desk) => desk.provider().await,
                    None => None,
                };
                println!(
                    "{}(not sent, the chat is on {} · ↑ and Enter send it){}",
                    theme.dim_open,
                    on.as_deref().unwrap_or("the model it was on"),
                    theme.dim_close
                );
            }
            slash::SlashAction::NotSlash => {
                let asked = Question::new(trimmed).with_images(std::mem::take(&mut copied));
                if turns.take(Ask::New(asked)).await == Next::Exit {
                    break Ok(());
                }
            }
            slash::SlashAction::Help => {
                match place {
                    Place::Own => println!("{}", slash::HELP_TEXT),
                    _ => {
                        println!("Commands:");
                        for (name, what) in slash::commands(place) {
                            println!("  {name:<18}{what}");
                        }
                    }
                }
                for line in skills.help() {
                    println!("{}", line.text().strip_prefix("  ").unwrap_or_default());
                }
            }
            slash::SlashAction::Clear => {
                // The database still has the earlier rows; truncating would be
                // a destructive surprise. New messages simply start afresh.
                let cleared = match session.running().await {
                    Some(chat) => chat.ask(Clear).await.is_ok_and(|cleared| cleared.done),
                    None => false,
                };
                let said = if cleared {
                    "(history cleared)"
                } else {
                    "(the chat could not start again; it goes on as it was)"
                };
                println!("{}{said}{}", theme.dim_open, theme.dim_close);
            }
            slash::SlashAction::History => {
                let mut messages = conv.history();
                let unfinished = Unfinished::of(&session.view().rows, &messages);
                messages.extend(
                    unfinished
                        .and_then(|unfinished| unfinished.wrote)
                        .map(Message::assistant),
                );
                print_history(&messages, &theme);
            }
            action @ (slash::SlashAction::Settings(_) | slash::SlashAction::Model(_)) => {
                let arguments = slash::settings_arguments(&action);
                (awaiting_word, stayed) = match &settings {
                    Some(desk) => {
                        let stand_in = session.view().stand_in;
                        let stand_in = stand_in.as_deref().map(|by| by.provider.as_str());
                        settings_at_the_prompt(desk, &arguments, stand_in, stayed).await
                    }
                    None => {
                        println!("(this chat has no settings to show)");
                        (None, stayed)
                    }
                };
            }
            slash::SlashAction::Plan(PlanWords::TurnOver) => {
                let guard = session.view().guard.turned_over();
                if !turns.guard(guard).await {
                    continue;
                }
                if guard == Guard::PlanFirst {
                    println!("(a plan first: nothing changes until /go, or your yes to the plan)");
                } else {
                    println!("(no plan first any more)");
                }
            }
            slash::SlashAction::Plan(PlanWords::First(message)) => {
                if !turns.guard(Guard::PlanFirst).await {
                    continue;
                }
                let asked = Question::new(message).with_images(std::mem::take(&mut copied));
                if turns.take(Ask::New(asked)).await == Next::Exit {
                    break Ok(());
                }
            }
            slash::SlashAction::Plan(PlanWords::Unclear) => println!("{}", slash::GO_USAGE),
            slash::SlashAction::Plan(PlanWords::GoAhead { asks }) => {
                let guard = Guard::after_a_yes(asks);
                let view = session.view();
                if view.guard != Guard::PlanFirst {
                    println!("({NO_PLAN})");
                } else if !view.plan_in_answer() {
                    println!("({NO_PLAN_YET})");
                } else if turns.guard(guard).await {
                    let asked = Question::new(GO_AHEAD).with_images(std::mem::take(&mut copied));
                    if turns.take(Ask::New(asked)).await == Next::Exit {
                        break Ok(());
                    }
                }
            }
            slash::SlashAction::Paste("") => {
                let read = clipboard.ask_with_timeout(ReadCopied, ANSWERS).await;
                match read.map_or(Err(NoPicture::TookTooLong), |CopiedRead(found)| found) {
                    Ok(picture) => {
                        let said = picture.line().text();
                        println!(
                            "{}{said} · goes with your next message{}",
                            theme.dim_open, theme.dim_close
                        );
                        copied.push(picture.image);
                    }
                    Err(why) => println!("({})", why.said().trim_end_matches('.')),
                }
            }
            slash::SlashAction::Paste("none") => {
                copied.clear();
                println!("(no picture goes with your next message)");
            }
            slash::SlashAction::Paste(_) => println!("{}", slash::PASTE_USAGE),
            slash::SlashAction::Sessions("") => others.list().await,
            action @ (slash::SlashAction::Sessions(_) | slash::SlashAction::New) => {
                let which = match action {
                    slash::SlashAction::Sessions(name) => Another::Named(name.to_string()),
                    _ => Another::New,
                };
                if others.open(which).await == Next::Exit {
                    break Ok(());
                }
            }
            slash::SlashAction::Receipt => println!(
                "A turn's receipt is shown on the chat screen with the input box, which this \
                 terminal does not have."
            ),
            slash::SlashAction::Back => println!(
                "Going back to an earlier message is done from the chat screen with the input \
                 box, which this terminal does not have."
            ),
            slash::SlashAction::Case(_) => println!(
                "A turn is kept as a case from the chat screen with the input box, which this \
                 terminal does not have. `acton-ai case RECORD` does the same from the shell."
            ),
            slash::SlashAction::Context(_) => println!(
                "What the model was sent is read from a turn's record, and this prompt keeps \
                 none. The chat screen with the input box does."
            ),
            slash::SlashAction::Again(_) => println!(
                "A turn is run again from the chat screen with the input box, which this \
                 terminal does not have. `acton-ai case` and `acton-ai eval chat --trials N` \
                 do the same from the shell."
            ),
            slash::SlashAction::Login | slash::SlashAction::Logout => println!(
                "Signing in and out is done from the chat screen with the input box, which \
                 this terminal does not have. `{program} login chatgpt` and `{program} logout \
                 chatgpt` do the same from the shell.",
                program = crate::cli::program_name()
            ),
            slash::SlashAction::Agent(rest) => {
                let room = room_on(&std::io::stdout());
                let Some(runs_as) = &runs_as else { continue };
                for line in runs_as.told(rest, &session, ai, ask_about_file).await {
                    println!("{}", fitted(&line, room, 0));
                }
            }
            // A project's chat is on the screen only.
            action @ (slash::SlashAction::Tasks(_)
            | slash::SlashAction::Stop(_)
            | slash::SlashAction::Limit(_)) => {
                println!("{}", slash::not_here(&action, place).unwrap_or_default());
            }
            slash::SlashAction::Agents => line::ask_about_files_again(&agents, &skills).await,
            slash::SlashAction::TakesNothing(usage) => println!("{usage}"),
            slash::SlashAction::Exit => break Ok(()),
            slash::SlashAction::Retry if session.view().retry().is_none() => println!(
                "{}(no previous message to retry){}",
                theme.dim_open, theme.dim_close
            ),
            slash::SlashAction::Retry => {
                if turns.take(Ask::Again).await == Next::Exit {
                    break Ok(());
                }
            }
            slash::SlashAction::Unknown(_) if started.is_some() => {
                if let Some(caution) = skills.caution(trimmed) {
                    println!("{}{caution}{}", theme.dim_open, theme.dim_close);
                }
                let mut asked = Question::new(trimmed).with_images(std::mem::take(&mut copied));
                asked.skill = started.map(Arc::new);
                if turns.take(Ask::New(asked)).await == Next::Exit {
                    break Ok(());
                }
            }
            slash::SlashAction::Unknown(name) => {
                println!(
                    "{warn}unknown command: {name}{reset}. Type /help for a list.",
                    warn = theme.warn_open,
                    reset = if theme.colors_enabled { "\x1b[0m" } else { "" },
                );
            }
        }
    };

    let is_cut_off = signal.now_or_never().is_some();
    turns.stop().await;
    let _ = clipboard.stop().await;
    if let Some(typed) = typed {
        typed.stop().await;
    }
    let last = on_screen.close(is_cut_off).await;
    drop(presence);
    if is_cut_off {
        return Ok(was_cut_off(others.handle(), &last).await);
    }
    result?;
    left(others.handle(), &last).await
}

/// What `work` comes to, or `None` when `signal` comes first.
async fn unless<T>(signal: impl Future<Output = ()>, work: impl Future<Output = T>) -> Option<T> {
    tokio::select! {
        biased;
        () = signal => None,
        done = work => Some(done),
    }
}

/// The end of a chat that a signal or a lost terminal ended and that closed
/// as `last`. Stops `others`.
///
/// Nothing is printed, because there may be no terminal to print on. What
/// was not saved is in the log.
async fn was_cut_off(others: &ActorHandle, last: &View) -> Left {
    let _ = others.stop().await;
    if let Some(why) = not_saved(last) {
        tracing::error!(%why, "the chat was cut off");
    }
    Left::CutOff
}

/// How the chat was left that closed as `last`: for the one that `others`
/// has open, when the person agreed to that, and otherwise for good. Stops
/// `others`.
///
/// # Errors
///
/// When something of the chat was not saved and no other chat is there to
/// say so in.
async fn left(others: &ActorHandle, last: &View) -> Result<Left, ActonAIError> {
    let taken = others.ask(TakeAnother).await;
    let _ = others.stop().await;
    let lost = not_saved(last);
    match (taken.ok().and_then(|taken| taken.chat), lost) {
        (Some((chat, place)), lost) => Ok(Left::ForAnother {
            chat: Box::new(chat),
            place,
            lost,
        }),
        (None, Some(why)) => Err(ActonAIError::prompt_failed(why)),
        (None, None) => Ok(Left::Over),
    }
}

/// `/settings` at the line prompt, where there is no panel: the list, one
/// setting, or a change. Returns a change that now waits for its word, and
/// whether the chat is still on a model the person wanted to leave, which
/// it was before this if `stayed`.
///
/// The loop is outside the actors, so it asks the keeper and waits for
/// the answer.
async fn settings_at_the_prompt(
    desk: &SettingsDesk,
    arguments: &str,
    stand_in: Option<&str>,
    stayed: bool,
) -> (Option<Pending>, bool) {
    let print = |lines: Vec<text::Line>| {
        for line in lines {
            println!("{}", line.text());
        }
    };
    match settings_view::parse(arguments) {
        settings_view::Ask::Look { open } => {
            let Ok(sheet) = desk.keeper.ask(Look).await else {
                println!("(the settings did not answer)");
                return (None, stayed);
            };
            match open.as_deref().map(|named| (named, sheet.find(named))) {
                None => {
                    print(settings_view::sheet_lines(&sheet, 100));
                    println!(
                        "\n  Change one with /settings NAME VALUE, which saves it for every \
                         chat. Add --session to keep it to this one."
                    );
                }
                Some((_, Some(entry))) => {
                    print(settings_view::about_lines(entry));
                    if let Some(by) = stand_in.filter(|_| entry.id == Id::Provider) {
                        println!("    Now {by} answers instead of {}.", entry.shown);
                    }
                    if let Some(ai) = desk.ai.as_ref().filter(|_| entry.id == Id::Provider) {
                        models_at_the_prompt(ai, print).await;
                    }
                }
                Some((named, None)) => print(settings_view::refused_lines(&format!(
                    "`{named}` is not a setting. The settings are: {}.",
                    sheet.words().join(", ")
                ))),
            }
            (None, stayed)
        }
        settings_view::Ask::Change(change) => match desk.keeper.ask(change).await {
            Ok(Outcome::Pending(pending)) => {
                print(settings_view::pending_lines(&pending));
                println!(
                    "\n  Type {} and press Enter to confirm. Anything else leaves it as it is.",
                    pending.word.as_str()
                );
                (Some(pending), stayed)
            }
            Ok(outcome) => {
                print(settings_view::outcome_lines(&outcome));
                let moved = matches!(&outcome, Outcome::Changed(changed) if changed.moves);
                (None, outcome.stayed() || (stayed && !moved))
            }
            Err(_) => {
                println!("(the settings did not answer)");
                (None, true)
            }
        },
        // The command never asks for these: they follow a pending change,
        // or a panel that is open.
        settings_view::Ask::Confirm(_)
        | settings_view::Ask::Withdraw(_)
        | settings_view::Ask::Models => (None, stayed),
    }
}

/// Asks every provider's service for its models, all at once, and prints
/// what each has beyond the configuration's.
async fn models_at_the_prompt(ai: &crate::facade::ActonAI, print: impl Fn(Vec<text::Line>)) {
    let services = settings_view::services(&ai.providers());
    let asked = services.iter().map(|(name, place)| async move {
        let answer = ai.list_models(name).await;
        (place, answer)
    });
    for (place, answer) in futures::future::join_all(asked).await {
        match answer {
            Ok(answer) => {
                let now = crate::clock::EventTime::wall_clock();
                let offer = settings_view::Offer::of(&answer, &ai.providers(), now);
                print(settings_view::offer_lines(&offer, place));
            }
            Err(error) => println!("  ({error})"),
        }
    }
    println!("\n  Move this session to one with /model NAME.");
}

/// Carries out a change that waited for its word, when `typed` is that
/// word, and drops it otherwise. Returns whether the chat is still on a
/// model the person wanted to leave.
async fn confirm_at_the_prompt(desk: &SettingsDesk, pending: &Pending, typed: &str) -> bool {
    let ticket = pending.ticket.clone();
    let (lines, stayed) = if typed == pending.word.as_str() {
        match desk.keeper.ask(Confirm { ticket }).await {
            Ok(outcome) => (settings_view::outcome_lines(&outcome), outcome.stayed()),
            Err(_) => (
                settings_view::refused_lines("The settings did not answer."),
                pending.moves,
            ),
        }
    } else {
        desk.keeper.send(Withdraw { ticket }).await;
        (settings_view::kept_lines(pending), pending.moves)
    };
    for line in lines {
        println!("{}", line.text());
    }
    stayed
}

/// What is not in the store of a chat that has closed, and why. `None` when
/// all of it is.
fn not_saved(view: &View) -> Option<String> {
    let why = view.unsaved.why.as_deref();
    if view.unsaved.rows.is_empty() {
        return None;
    }
    let mut asked = None;
    let mut lost = Vec::new();
    for row in view.rows.iter() {
        let unsaved = view.unsaved.rows.contains(&row.id);
        match &row.what {
            What::Question(question) => asked = Some(&question.text),
            What::Answer(_) if unsaved => {
                let to = asked.map(|text| first_words(text)).unwrap_or_default();
                lost.push(format!("\"{to}\" and its answer"));
            }
            What::Command(ran) if unsaved => {
                lost.push(format!("the command `{}`", first_words(&ran.command)));
            }
            _ => {}
        }
    }
    let why = why.unwrap_or("the chat closed before the store had answered");
    let lost = if lost.is_empty() {
        "the end of the chat".to_string()
    } else {
        lost.join(", ")
    };
    Some(format!("failed to save the turn: {why}. Not saved: {lost}"))
}

/// The start of what the person wrote, to know it by.
fn first_words(text: &str) -> String {
    text::truncate(text.trim().lines().next().unwrap_or_default(), 60)
}

/// Shows where a chat that is opened again stopped, a line to each.
fn print_last(last: &LastExchange, theme: &Theme) {
    let said = last.rows.iter().filter_map(|row| match &row.what {
        What::Question(question) => Some(("you", &question.text)),
        What::Answer(answer) => Some(("assistant", &answer.text)),
        _ => None,
    });
    for (who, text) in said.filter(|(_, text)| !text.trim().is_empty()) {
        println!(
            "  {dim}{who}:{reset} {text}",
            dim = theme.dim_open,
            reset = theme.dim_close,
            text = preview(&crate::approval::make_safe(text), 400),
        );
    }
}

/// The model that `provider` serves, for the bottom row. The provider is
/// named too when another one serves a model of that name.
pub(crate) fn who_answers(ai: &ActonAI, provider: &str) -> Option<String> {
    let model = ai.provider_model(provider)?;
    let same = |one: &ProviderInfo| one.model == model && one.name != provider;
    Some(if ai.providers().iter().any(same) {
        format!("{model} from {provider}")
    } else {
        model
    })
}

fn print_history(messages: &[Message], theme: &Theme) {
    if messages.is_empty() {
        println!("{}(no messages yet){}", theme.dim_open, theme.dim_close);
        return;
    }
    for (i, msg) in messages.iter().enumerate() {
        println!(
            "  {dim}[{i}] {role}:{reset} {text}",
            dim = theme.dim_open,
            reset = theme.dim_close,
            role = msg.role,
            text = preview(live::typed_in(&msg.content.to_transcript()), 400),
        );
    }
}

fn preview(s: &str, max: usize) -> String {
    let compact: String = s.chars().map(|c| if c == '\n' { ' ' } else { c }).collect();
    if compact.chars().count() <= max {
        compact
    } else {
        let cut: String = compact.chars().take(max).collect();
        format!("{cut}…")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::EventTime;
    use crate::input::Goes;
    use crate::session::row::{Question, RowId};
    use crate::session::rules::{Event as InRules, Outcome as How, Rules};
    use std::sync::Arc;

    #[test]
    fn the_status_row_does_not_say_it_asks_when_an_allowlist_replaced_asking() {
        use crate::config::ApprovalMode;
        assert_eq!(
            safety_summary(false, ApprovalMode::Ask, false),
            "sandbox off · asks before changes"
        );
        assert_eq!(
            safety_summary(false, ApprovalMode::Ask, true),
            "sandbox off · listed tools run without asking"
        );
        assert_eq!(
            safety_in_short(true, ApprovalMode::Ask, true),
            "sandbox · allowlist"
        );
        for allowlist in [false, true] {
            assert_eq!(
                safety_in_short(true, ApprovalMode::Deny, allowlist),
                "sandbox · refuses"
            );
        }
    }

    #[test]
    fn preview_truncates_and_flattens_newlines() {
        assert_eq!(preview("hello\nworld", 80), "hello world");
        let long: String = "a".repeat(500);
        let got = preview(&long, 10);
        assert_eq!(got.chars().count(), 11); // 10 chars + ellipsis
        assert!(got.ends_with('…'));
    }
    #[test]
    fn leaving_names_what_was_not_saved() {
        let at = EventTime::wall_clock();
        let mut chat = Rules::new(Arc::default());
        let _ = chat.apply(InRules::Submitted {
            row: RowId::new(),
            said: Question::new("What is in here?"),
            goes: Goes::AtTheNextPause,
            at,
        });
        assert_eq!(not_saved(&chat.view()), None);
        let turn = chat.view().turn.expect("a turn runs").turn;
        let _ = chat.apply(InRules::TurnEnded {
            turn,
            outcome: How::answered("Files."),
            at,
        });
        let row = chat.view().unsaved.rows[0].clone();
        let _ = chat.apply(InRules::NotSaved {
            row,
            why: "the disk is full".into(),
            at,
        });
        assert_eq!(
            not_saved(&chat.view()).as_deref(),
            Some(
                "failed to save the turn: the disk is full. Not saved: \"What is in here?\" and \
                 its answer"
            )
        );
    }

    #[test]
    fn the_model_is_told_about_the_screen_it_is_shown_on() {
        assert_eq!(note_for(true, true), Some(SCREEN_NOTE));
        // With colours off the answers are shown as written, and a
        // command's output is still cut short.
        let plain = note_for(true, false).expect("a note");
        assert!(plain.contains("plain text"));
        assert!(!plain.contains("Markdown"));
        // The line prompt shows a command's output in its own way.
        assert_eq!(note_for(false, true), None);
        assert_eq!(note_for(false, false), None);
    }
}
