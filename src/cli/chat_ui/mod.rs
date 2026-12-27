//! Interactive terminal UX for `acton-ai chat`.
//!
//! Owns the REPL: line editing + persistent history (via `reedline`), slash
//! commands, streaming display, spinner, and (styled) speaker labels. The
//! library-level [`Conversation::run_chat_with`] remains a thin stdin/stdout
//! loop for programmatic use; the CLI drives this richer path via the public
//! [`Conversation::send_streaming`] API.

mod again;
mod agents_md;
mod ansi;
pub mod banner;
mod calling;
pub(crate) mod composer;
mod context;
mod editor;
mod highlight;
mod live;
mod markdown;
mod painter;
mod pictures;
mod question;
mod receipt;
pub mod render;
mod screen;
pub(crate) mod settings_view;
pub mod setup;
pub mod slash;
mod sources;
pub mod spinner;
pub mod style;
mod text;
pub mod tool_render;
mod tool_view;
mod turn_news;
mod viewer;

pub(crate) use agents_md::{left_out, AgentsDesk, Around};
use std::io::Write;
use std::path::PathBuf;
pub(crate) use text::printable;

use acton_reactive::prelude::*;
use indicatif::ProgressBar;
use reedline::{DefaultPrompt, DefaultPromptSegment, Signal};

use crate::approval::desk::{Answered, Approvals, Question};
use crate::cli::settings::keeper::{Confirm, Look, Outcome, Pending, Withdraw};
use crate::cli::settings::Id;
use crate::cli::typed::ChatTyped;
use crate::conversation::{Conversation, StreamToken, TurnOptions};
use crate::error::ActonAIError;
use crate::facade::ActonAI;
use crate::memory::{ConversationCleared, NewsForTurn, NewsTold, MEMORY_REPLY};
use crate::messages::{
    Content, LLMStreamStart, LLMStreamToolCall, LLMStreamToolResult, Message, MessageRole,
    PlanUpdated,
};
use crate::secrets::Secrets;
use crate::session::row::{LastExchange, What};
use crate::session::sessions::OpenSession;
use crate::session::turn::{Attempt, Saved};
use crate::types::{ConversationId, TurnId};

pub use self::screen::Facts;
use self::style::Theme;

/// The chat screen: everything that draws during a turn.
///
/// One actor owns the spinner and the per-turn display state, so tokens,
/// tool lines, the plan and an approval question each take the terminal in
/// the order they arrive and never draw over one another.
#[acton_actor]
struct ChatUiActor {
    /// The "thinking…" spinner, while nothing has been drawn this turn.
    spinner: Option<ProgressBar>,
    /// Set when the user cancels a turn, to silence what the still-running
    /// stream sends afterwards. Cleared when the next turn begins.
    muted: bool,
    /// Whether this turn's "Assistant:" label is on screen. It is printed
    /// with the first token, so a turn without text leaves no orphan label.
    label_printed: bool,
    /// The answer as it arrives, read for what a model must not send a
    /// terminal.
    answer: ansi::Unstyled,
}

impl ChatUiActor {
    /// Takes the spinner off its line so something else can be drawn there.
    fn clear_spinner(&mut self) {
        if let Some(spinner) = self.spinner.take() {
            spinner.finish_and_clear();
        }
    }
}

/// A turn is starting: reset the display and show the spinner.
#[acton_message]
struct TurnBegan;

/// A turn is over, one way or the other.
///
/// Asked rather than told: the reply means everything sent to the screen
/// before it has been drawn and the spinner is gone, so the caller may
/// print.
#[acton_message]
struct TurnOver {
    /// The user cancelled, so whatever the stream still sends stays hidden.
    canceled: bool,
}

/// The screen is quiet.
#[acton_message]
struct Settled {
    /// Whether the turn's answer is on screen, which leaves the cursor at
    /// the end of its last line.
    answer_shown: bool,
}

impl Request for TurnOver {
    type Response = Settled;
}

/// Where a chat's turns are saved, passed to [`run`]. When present, each
/// turn is saved as it completes so a Ctrl+C or crash loses at most the
/// in-flight turn.
pub struct PersistCtx<'a> {
    /// The actor that owns the session database for this run. A turn is
    /// one request to it, and it stamps the session's last-active time from
    /// the runtime's own timeline.
    pub store: &'a ActorHandle,
    pub conversation_id: &'a ConversationId,
    pub session_name: &'a str,
    /// How far the conversation is saved as the chat begins.
    pub saved: Saved,
    /// The runtime whose keys and sign-in tokens are taken out of a turn's
    /// messages before they are stored. Asked for each turn, because a
    /// token is renewed while the chat is open.
    pub runtime: Option<&'a ActonAI>,
    /// Secrets to take out besides.
    pub secrets: Secrets,
}

/// How far `conv` is saved as a chat with it begins.
fn saved_so_far(conv: &Conversation, persist: &Option<PersistCtx<'_>>) -> Saved {
    persist
        .as_ref()
        .map_or_else(|| Saved::all_of(&conv.history()), |ctx| ctx.saved.clone())
}

/// Options bag for [`run`]. Passing a struct keeps the signature stable as
/// new toggles land in follow-up PRs.
pub struct RunOptions<'a> {
    /// The chat, to be opened for the pinned input box. Given when
    /// [`pinned`] says that this terminal can show it. Without it the chat
    /// gets the line prompt.
    pub(crate) open: Option<OpenSession>,
    /// Who keeps what is typed, and what was typed before.
    pub(crate) typed: Option<(ChatTyped, Vec<String>)>,
    pub persist: Option<PersistCtx<'a>>,
    /// When true, buffer each turn's response and render it as markdown
    /// once streaming completes. Token-by-token display is suppressed —
    /// the spinner carries the "still working" signal instead.
    pub render_markdown: bool,
    /// The run's approvals, when calls can wait for an answer. The screen
    /// staffs them: it is where the person is.
    pub approvals: Option<Approvals>,
    /// What the status row says about the session.
    pub facts: Facts,
    /// The chat's settings, for `/settings`.
    pub settings: Option<SettingsDesk>,
    /// The project's `AGENTS.md` files, which the person is asked about.
    /// `None` in a chat that uses none.
    pub(crate) agents: Option<AgentsDesk>,
    /// What keeps a record of each turn. `None` records nothing.
    pub(in crate::cli) records: Option<crate::cli::chat_records::ChatRecords>,
    /// What keeps the files each turn changes. `None` keeps none.
    pub(in crate::cli) changes: Option<crate::cli::chat_changes::ChatChanges>,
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
pub async fn run(
    conv: &Conversation,
    ai: &ActonAI,
    mut options: RunOptions<'_>,
) -> Result<(), ActonAIError> {
    // A terminal gets the input box pinned at its bottom. Anything else,
    // and a terminal that cannot move its cursor, gets the line prompt.
    if let Some(open) = options.open.take() {
        return live::run(conv, ai, open, options).await;
    }
    let RunOptions {
        open: _,
        typed,
        persist,
        render_markdown,
        approvals,
        facts: _,
        settings,
        agents,
        // The line prompt has nowhere to show a receipt, and records
        // nothing it could not show.
        records: _,
        changes,
        cases: _,
        memory,
        // It cannot tell when the person leaves.
        notify: _,
        last,
    } = options;

    let theme = Theme::resolve();
    // Chat-UI actor.
    //
    // Receives:
    //   * `TurnBegan` / `TurnOver` from the loop below, around each turn.
    //   * `StreamToken` (sent directly by the conversation's send_streaming
    //     path) — writes the token to stdout and dismisses the spinner on
    //     first arrival.
    //   * `LLMStreamStart`, `LLMStreamToolCall`, `LLMStreamToolResult` and
    //     `PlanUpdated` (broadcast) — the inline lines that show what ran.
    //   * `Question` from the approval desk — asks on the terminal and
    //     replies with the answer.
    let mut actor_runtime = ai.runtime().clone();
    let mut token_actor = actor_runtime.new_actor::<ChatUiActor>();

    token_actor.mutate_on_sync::<TurnBegan>(|actor, _ctx| {
        actor.model.muted = false;
        actor.model.label_printed = false;
        actor.model.answer.end();
        // In streaming mode the first token dismisses it; in render mode it
        // stays up until the turn is over.
        actor.model.spinner = Some(spinner::build("thinking…"));
    });

    token_actor.mutate_on::<TurnOver>(|actor, ctx| {
        if ctx.message().canceled {
            actor.model.muted = true;
        }
        // Empty responses (errors, tools-only turns, canceled) may not emit
        // a `StreamToken`, so the spinner can still be up.
        actor.model.clear_spinner();
        let answer_shown = actor.model.label_printed;
        let reply = ctx.reply_envelope();
        Reply::pending(async move { reply.send(Settled { answer_shown }).await })
    });

    let label_for_actor = theme.assistant_label.clone();
    token_actor.mutate_on_sync::<StreamToken>(move |actor, ctx| {
        if actor.model.muted {
            return;
        }
        actor.model.clear_spinner();
        // Print the "Assistant:" label once per turn, right before the first
        // token. Deferring the label keeps the spinner on a clean line and
        // avoids an orphan label when a turn ends without any tokens.
        if !actor.model.label_printed {
            actor.model.label_printed = true;
            print!("{label_for_actor}");
        }
        // A model's bytes do not reach the terminal as they are: an
        // instruction among them could clear the window or rename it.
        let text = actor.model.answer.take(&ctx.message().text);
        print!("{text}");
        std::io::stdout().flush().ok();
    });

    let theme_for_tool = theme.clone();
    token_actor.mutate_on_sync::<LLMStreamToolCall>(move |actor, ctx| {
        if actor.model.muted {
            return;
        }
        // Stop the spinner (tools fire after initial tokens may have streamed
        // or, for tools-first turns, before any tokens) so the inline line
        // isn't overlapped by the spinner animation.
        actor.model.clear_spinner();
        tool_render::render_tool_call(&ctx.message().tool_call, &theme_for_tool);
    });

    // The model's plan, rendered as a checklist whenever it publishes one.
    // Same shape as the tool-call handler above: stop the spinner so the
    // block lands on a clean line, and stay silent on a cancelled turn.
    let theme_for_plan = theme.clone();
    token_actor.mutate_on_sync::<PlanUpdated>(move |actor, ctx| {
        if actor.model.muted {
            return;
        }
        actor.model.clear_spinner();
        tool_render::render_plan(&ctx.message().plan, &theme_for_plan);
    });

    let theme_for_result = theme.clone();
    token_actor.mutate_on_sync::<LLMStreamToolResult>(move |actor, ctx| {
        if actor.model.muted {
            return;
        }
        let msg = ctx.message();
        tool_render::render_tool_result(
            &msg.tool_name,
            msg.success,
            &msg.summary,
            &theme_for_result,
        );
        if let Some(hint) = screen::search_setup_hint(&msg.into()) {
            tool_render::render_search_hint(&hint, &theme_for_result);
        }
    });

    // On each new round AFTER the first of a turn, emit a blank line so
    // the model's follow-up response is visually separated from the
    // preceding tool result. We key on `label_printed` — it is set when the
    // token handler emits the turn's "Assistant:" label, so a subsequent
    // `LLMStreamStart` means we're already mid-turn and need a round
    // separator.
    token_actor.mutate_on_sync::<LLMStreamStart>(|actor, _ctx| {
        if actor.model.muted {
            return;
        }
        if actor.model.label_printed {
            println!();
            std::io::stdout().flush().ok();
        }
    });

    // A tool call is waiting for a yes. The screen holds its mailbox while
    // the question is up, so nothing else draws until the person answers or
    // the call is abandoned.
    token_actor.mutate_on::<Question>(|actor, ctx| {
        actor.model.clear_spinner();
        let Question {
            ticket,
            invocation,
            leash,
        } = ctx.message().clone();
        let reply = ctx.reply_envelope();
        Reply::pending(async move {
            let (answer, words) = question::ask(&invocation, leash).await;
            let mut answered = Answered::new(ticket, answer);
            answered.words = words;
            reply.send(answered).await;
        })
    });

    // Subscribe to broadcast events BEFORE starting. `StreamToken` is sent
    // point-to-point via the handle returned below, so it doesn't need a
    // broadcast subscription.
    token_actor.handle().subscribe::<LLMStreamStart>().await;
    token_actor.handle().subscribe::<LLMStreamToolCall>().await;
    token_actor
        .handle()
        .subscribe::<LLMStreamToolResult>()
        .await;
    token_actor.handle().subscribe::<PlanUpdated>().await;

    let token_handle = token_actor.start().await;
    if let Some(approvals) = &approvals {
        approvals.staff(&token_handle).await;
    }

    let (typed, earlier) = typed.unzip();
    let earlier = earlier.unwrap_or_default();
    let mut editor = editor::build(earlier);
    let left_prompt = DefaultPrompt::new(
        DefaultPromptSegment::Basic(theme.user_prompt_label.clone()),
        DefaultPromptSegment::Empty,
    );

    if let Some(last) = &last {
        print_last(last, &theme);
    }

    // Asked before anything is written, so that the first message goes out
    // with what the person decided.
    settle_files(&agents, &theme).await;

    let mut last_user_message: Option<String> = None;
    let mut saved = saved_so_far(conv, &persist);
    // A change to a setting that waits for the person to type its word.
    let mut awaiting_word: Option<Pending> = None;

    let result = loop {
        // reedline's `read_line` is blocking — move it to a dedicated thread
        // so it doesn't pin a tokio worker. We pass ownership in and back so
        // history state persists across turns.
        let prompt = left_prompt.clone();
        let read = tokio::task::spawn_blocking(move || {
            let sig = editor.read_line(&prompt);
            (editor, sig)
        })
        .await;

        let (returned, sig) = match read {
            Ok(pair) => pair,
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
            Ok(Signal::CtrlD) => break Ok(()),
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
                confirm_at_the_prompt(desk, &pending, trimmed).await;
            }
            continue;
        }
        if trimmed.is_empty() {
            continue;
        }
        if let Some(typed) = &typed {
            typed.keep(trimmed).await;
        }

        let turn_ctx = TurnContext {
            conv,
            token_handle: &token_handle,
            theme: &theme,
            render_markdown,
            memory: memory.as_ref(),
            changes: changes.as_ref(),
        };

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

        match slash::parse(trimmed) {
            slash::SlashAction::NotSlash => {
                last_user_message = Some(trimmed.to_string());
                let sent = Sent::new(trimmed);
                let saved = &mut saved;
                match take_turn(&turn_ctx, &sent, &persist, saved, &agents).await {
                    Ok(Next::Prompt) => {}
                    Ok(Next::Exit) => break Ok(()),
                    Err(error) => break Err(error),
                }
            }
            slash::SlashAction::Help => println!("{}", slash::HELP_TEXT),
            slash::SlashAction::Clear => {
                clear(conv, memory.as_ref()).await;
                last_user_message = None;
                // The DB still has historical rows; truncating would be a
                // destructive surprise. New messages simply start fresh.
                saved = saved.cleared();
                println!("{}(history cleared){}", theme.dim_open, theme.dim_close);
            }
            slash::SlashAction::History => print_history(&conv.history(), &theme),
            action @ (slash::SlashAction::Settings(_) | slash::SlashAction::Model(_)) => {
                let arguments = slash::settings_arguments(&action);
                awaiting_word = match &settings {
                    Some(desk) => settings_at_the_prompt(desk, &arguments).await,
                    None => {
                        println!("(this chat has no settings to show)");
                        None
                    }
                };
            }
            slash::SlashAction::Receipt => println!(
                "A turn's receipt is shown on the chat screen with the input box, which this \
                 terminal does not have."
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
            slash::SlashAction::Agents => ask_about_files_again(&agents).await,
            slash::SlashAction::TakesNothing(usage) => println!("{usage}"),
            slash::SlashAction::Exit => break Ok(()),
            slash::SlashAction::Retry => match last_user_message.clone() {
                Some(prev) => {
                    let sent = Sent::again(conv, &prev, &saved);
                    let saved = &mut saved;
                    match take_turn(&turn_ctx, &sent, &persist, saved, &agents).await {
                        Ok(Next::Prompt) => {}
                        Ok(Next::Exit) => break Ok(()),
                        Err(error) => break Err(error),
                    }
                }
                None => println!(
                    "{}(no previous message to retry){}",
                    theme.dim_open, theme.dim_close
                ),
            },
            slash::SlashAction::Unknown(name) => {
                println!(
                    "{warn}unknown command: {name}{reset}. Type /help for a list.",
                    warn = theme.warn_open,
                    reset = if theme.colors_enabled { "\x1b[0m" } else { "" },
                );
            }
        }
    };

    let _ = token_handle.stop().await;
    if let Some(typed) = typed {
        typed.stop().await;
    }
    result
}

/// `/settings` at the line prompt, where there is no panel: the list, one
/// setting, or a change. Returns a change that now waits for its word.
///
/// The loop is outside the actors, so it asks the keeper and waits for
/// the answer.
async fn settings_at_the_prompt(desk: &SettingsDesk, arguments: &str) -> Option<Pending> {
    let print = |lines: Vec<text::Line>| {
        for line in lines {
            println!("{}", line.text());
        }
    };
    match settings_view::parse(arguments) {
        settings_view::Ask::Look { open } => {
            let Ok(sheet) = desk.keeper.ask(Look).await else {
                println!("(the settings did not answer)");
                return None;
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
                    if let Some(ai) = desk.ai.as_ref().filter(|_| entry.id == Id::Provider) {
                        models_at_the_prompt(ai, print).await;
                    }
                }
                Some((named, None)) => print(settings_view::refused_lines(&format!(
                    "`{named}` is not a setting. The settings are: {}.",
                    sheet.words().join(", ")
                ))),
            }
            None
        }
        settings_view::Ask::Change(change) => match desk.keeper.ask(change).await {
            Ok(Outcome::Pending(pending)) => {
                print(settings_view::pending_lines(&pending));
                println!(
                    "\n  Type {} and press Enter to confirm. Anything else leaves it as it is.",
                    pending.word.as_str()
                );
                Some(pending)
            }
            Ok(outcome) => {
                print(settings_view::outcome_lines(&outcome));
                None
            }
            Err(_) => {
                println!("(the settings did not answer)");
                None
            }
        },
        // The command never asks for these: they follow a pending change,
        // or a panel that is open.
        settings_view::Ask::Confirm(_)
        | settings_view::Ask::Withdraw(_)
        | settings_view::Ask::Models => None,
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
/// word, and drops it otherwise.
async fn confirm_at_the_prompt(desk: &SettingsDesk, pending: &Pending, typed: &str) {
    let lines = if typed == pending.word.as_str() {
        let ticket = pending.ticket.clone();
        match desk.keeper.ask(Confirm { ticket }).await {
            Ok(outcome) => settings_view::outcome_lines(&outcome),
            Err(_) => settings_view::refused_lines("The settings did not answer."),
        }
    } else {
        let ticket = pending.ticket.clone();
        desk.keeper.send(Withdraw { ticket }).await;
        settings_view::kept_lines(pending)
    };
    for line in lines {
        println!("{}", line.text());
    }
}

/// A message on its way to the model: new, or sent again with `/retry`
/// after its turn failed or was stopped.
#[derive(Debug, Clone)]
pub(crate) struct Sent {
    /// The message as it is sent: the text, and any pictures it names.
    pub(crate) content: Content,
    /// Whether the message is already at the end of the conversation,
    /// saved and unanswered. It is then answered where it stands, and
    /// neither the conversation nor the database gets it a second time.
    kept: bool,
}

impl Sent {
    /// A message the person has just entered.
    pub(crate) fn new(text: &str) -> Self {
        Self {
            content: text.into(),
            kept: false,
        }
    }

    /// `text` sent again. `saved` is how much of the conversation has been
    /// saved: a message that is its last, and saved, is not added again.
    pub(crate) fn again(conv: &Conversation, text: &str, saved: &Saved) -> Self {
        let history = conv.history();
        // With the pictures it was sent with, whatever has become of their
        // files.
        let asked = history
            .iter()
            .rfind(|message| message.role == MessageRole::User && message.text() == text)
            .cloned()
            .unwrap_or_else(|| Message::user(text));
        let kept = saved.awaits_answer(&history, &conv.added_while_it_worked(), &asked);
        Self {
            content: if kept { asked.content } else { text.into() },
            kept,
        }
    }

    /// How the conversation is asked to take the message.
    pub(crate) fn options(&self) -> TurnOptions {
        if self.kept {
            TurnOptions::new().again()
        } else {
            TurnOptions::new()
        }
    }

    /// What the turn leaves to save, with the summaries it made.
    pub(crate) fn turn<'r>(&self, records: &'r [crate::memory::CompactionRecord]) -> Turn<'r> {
        Turn {
            records,
            attempt: if self.kept {
                Attempt::Again
            } else {
                Attempt::First
            },
        }
    }
}

/// What a turn leaves to save.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Turn<'a> {
    /// The summaries the turn made.
    records: &'a [crate::memory::CompactionRecord],
    /// Whether its message is saved already.
    attempt: Attempt,
}

impl Turn<'_> {
    /// What was added to the conversation outside a turn of the model's,
    /// such as the note about a command the person ran.
    pub(crate) fn added() -> Self {
        Self {
            records: &[],
            attempt: Attempt::First,
        }
    }
}

/// Empties the conversation. The model then knows its system prompt and
/// nothing else, so what it heard of memory since is news to it again.
pub(crate) async fn clear(conv: &Conversation, memory: Option<&ActorHandle>) {
    conv.clear().await;
    if let Some(memory) = memory {
        memory.send(ConversationCleared).await;
    }
}

/// Tells the model what changed in the project's memory since it last
/// heard, ahead of a message about to be sent, and gives the line that says
/// so to the person.
///
/// The model gets it as a note of its own, saved with the session like any
/// message and marked as something the person did not say. A message sent
/// again where it stands is the last thing in the conversation, so nothing
/// is put after it; the news waits for the next one.
async fn tell_memory_news(
    conv: &Conversation,
    memory: Option<&ActorHandle>,
    sent: &Sent,
    persist: &Option<PersistCtx<'_>>,
    saved: &mut Saved,
) -> Result<Option<String>, ActonAIError> {
    let Some(memory) = memory.filter(|_| !sent.kept) else {
        return Ok(None);
    };
    let found = match memory.ask_with_timeout(NewsForTurn, MEMORY_REPLY).await {
        Ok(found) => found.result.map_err(|error| error.to_string()),
        Err(error) => Err(error.to_string()),
    };
    match found {
        Ok(None) => Ok(None),
        Ok(Some(news)) => {
            let said = crate::cli::project_memory::news(&news);
            conv.note(news.text.clone()).await;
            conv.sync().await?;
            memory.send(NewsTold { news }).await;
            flush_new_messages(conv, persist, saved, Turn::added()).await?;
            Ok(Some(said))
        }
        // The message goes out without the news, which is asked for again
        // with the next one.
        Err(error) => Ok(Some(format!(
            "Memory could not be checked for changes: {error}"
        ))),
    }
}

/// Asks about each instruction file that waits for the person's word.
async fn settle_files(agents: &Option<AgentsDesk>, theme: &Theme) {
    let Some(desk) = agents else { return };
    while let Some((shown, file)) = desk.next().await {
        let said = question::ask_about_file(file).await;
        if let Some(note) = desk.answered(shown, said).await {
            println!("{}{note}{}", theme.dim_open, theme.dim_close);
        }
    }
}

/// `/agents` at the line prompt: asks about the project's files again,
/// those the person has answered about included.
async fn ask_about_files_again(agents: &Option<AgentsDesk>) {
    let Some(desk) = agents else {
        println!("{}", agents_md::NOT_USED);
        return;
    };
    let files = match desk.all().await {
        Ok(files) => files,
        Err(why) => {
            println!("{why}");
            return;
        }
    };
    if files.is_empty() {
        println!("{}", agents_md::NO_FILES);
    }
    for (shown, file) in files {
        let said = question::ask_about_file(file).await;
        if let Some(note) = desk.answered(shown, said).await {
            println!("{note}");
        }
    }
}

/// Where the loop goes after a turn.
enum Next {
    /// Back to the prompt for the next message.
    Prompt,
    /// The model ended the conversation.
    Exit,
}

/// Runs one turn and saves what it added to the conversation.
///
/// A turn the model or its provider failed is reported and the chat goes on:
/// the person is still at the terminal, and a server that was down may be
/// back for the next message. Only a failure to save ends the chat, because
/// carrying on would lose what is said from here.
async fn take_turn(
    ctx: &TurnContext<'_>,
    sent: &Sent,
    persist: &Option<PersistCtx<'_>>,
    saved: &mut Saved,
    agents: &Option<AgentsDesk>,
) -> Result<Next, ActonAIError> {
    settle_files(agents, ctx.theme).await;
    let files = match agents {
        Some(desk) => {
            let (files, said) = desk.give(ctx.conv).await;
            for line in said {
                println!("{}{line}{}", ctx.theme.dim_open, ctx.theme.dim_close);
            }
            files
        }
        None => Vec::new(),
    };
    if let Some(said) = tell_memory_news(ctx.conv, ctx.memory, sent, persist, saved).await? {
        println!("{}{said}{}", ctx.theme.dim_open, ctx.theme.dim_close);
    }
    let outcome = match send_turn(ctx, sent, files).await {
        Ok(outcome) => outcome,
        Err(failure) => {
            // The message, and any tool calls that finished before the
            // failure, are part of the session.
            flush_new_messages(ctx.conv, persist, saved, sent.turn(&[])).await?;
            report_failed_turn(failure, ctx.theme);
            return Ok(Next::Prompt);
        }
    };
    let records: &[crate::memory::CompactionRecord] = match &outcome {
        TurnOutcome::Completed(records) => records,
        _ => &[],
    };
    flush_new_messages(ctx.conv, persist, saved, sent.turn(records)).await?;
    if matches!(outcome, TurnOutcome::Completed(_)) && ctx.conv.should_exit() {
        return Ok(Next::Exit);
    }
    Ok(Next::Prompt)
}

/// Says why a turn failed, in the words the same failure gets when it ends
/// a one-shot run, and how to send the message again.
fn report_failed_turn(failure: ActonAIError, theme: &Theme) {
    let failure = crate::cli::error::CliError::from(failure);
    let writer = crate::cli::output::OutputWriter::new(crate::cli::output::OutputMode::Plain);
    let _ = writer.error_with_hint(&failure.to_string(), failure.hint().as_deref());
    eprintln!(
        "{}(still in the chat; /retry sends your message again){}",
        theme.dim_open, theme.dim_close
    );
}

/// Outcome of a single chat turn, distinguishing normal completion from a
/// user-initiated cancel.
///
/// A completed turn carries the compactions the prompt loop performed, so the
/// REPL can persist each summary where it happened and the stored session
/// records that — and what — the model was told it forgot.
#[derive(Debug, Clone, PartialEq, Eq)]
enum TurnOutcome {
    Completed(Vec<crate::memory::CompactionRecord>),
    Canceled,
}

/// Print the assistant prefix, show a spinner until the first token arrives,
/// stream the response (racing against `Ctrl+C`), and close with a newline.
///
/// In `render_markdown` mode, tokens aren't displayed as they arrive — the
/// spinner carries the waiting signal, and the full response is rendered
/// through `termimad` when the stream ends.
///
/// Returns whether the turn completed normally or was canceled mid-stream.
/// All per-turn state that `send_turn` needs. Bundled into one struct so the
/// signature stays tidy as follow-up UX toggles land.
struct TurnContext<'a> {
    conv: &'a Conversation,
    token_handle: &'a ActorHandle,
    theme: &'a Theme,
    render_markdown: bool,
    /// Whom to ask what changed in the project's memory.
    memory: Option<&'a ActorHandle>,
    /// What keeps the files the turn changes.
    changes: Option<&'a crate::cli::chat_changes::ChatChanges>,
}

async fn send_turn(
    ctx: &TurnContext<'_>,
    sent: &Sent,
    files: Vec<crate::audit::ContextSource>,
) -> Result<TurnOutcome, ActonAIError> {
    // Reset the screen for this turn: the label is due again, a previous
    // cancel no longer silences output, and the spinner goes up.
    ctx.token_handle.send(TurnBegan).await;

    // Race the stream against a SIGINT. Reedline releases raw-mode at the
    // prompt, so Ctrl+C during streaming delivers a real SIGINT that
    // `tokio::signal::ctrl_c()` resolves on.
    //
    // In render mode we use the non-streaming `send` path so tokens never
    // reach the actor (nothing to display live). Tool-call events still
    // broadcast and render inline via the existing subscriber.
    let mut options = sent.options().context_sources(files);
    if let Some(changes) = ctx.changes {
        options = changes.keep(&TurnId::new(), options).await;
    }
    let outcome = if ctx.render_markdown {
        tokio::select! {
            res = ctx.conv.send_with(sent.content.clone(), options) => TurnSelectResult::Done(Box::new(res)),
            _ = tokio::signal::ctrl_c() => TurnSelectResult::Canceled,
        }
    } else {
        tokio::select! {
            res = ctx.conv.send_with(sent.content.clone(), options.stream_to(ctx.token_handle)) => TurnSelectResult::Done(Box::new(res)),
            _ = tokio::signal::ctrl_c() => TurnSelectResult::Canceled,
        }
    };

    // Wait for the screen to settle before printing here: what the turn
    // already sent it is drawn, and the spinner is down. A screen that has
    // stopped has nothing left to draw either.
    let canceled = matches!(outcome, TurnSelectResult::Canceled);
    let settled = ctx.token_handle.ask(TurnOver { canceled }).await;

    match outcome {
        TurnSelectResult::Done(res) => {
            let response = match *res {
                Ok(response) => response,
                Err(failure) => {
                    // An answer cut short leaves the cursor at its end. The
                    // report of the failure starts on a line of its own.
                    if settled.is_ok_and(|settled| settled.answer_shown) {
                        println!();
                    }
                    return Err(failure);
                }
            };
            if ctx.render_markdown {
                // Render header + markdown as one block. Same bold-magenta
                // label as streaming mode keeps the UX recognisable.
                print!("{}", ctx.theme.assistant_label);
                std::io::stdout().flush().ok();
                println!();
                render::render_to_stdout(&ansi::plain(&response.text));
            } else {
                println!();
            }
            Ok(TurnOutcome::Completed(response.compactions))
        }
        TurnSelectResult::Canceled => {
            eprintln!(
                "\n{}^C canceled{}",
                ctx.theme.warn_open,
                if ctx.theme.colors_enabled {
                    "\x1b[0m"
                } else {
                    ""
                },
            );
            Ok(TurnOutcome::Canceled)
        }
    }
}

/// Intermediate enum used inside `send_turn` — kept private so the public
/// surface only exposes the broader `TurnOutcome`.
enum TurnSelectResult {
    Done(Box<Result<crate::stream::CollectedResponse, ActonAIError>>),
    Canceled,
}

/// Saves what a turn added to the conversation: the message that was sent,
/// the summaries the turn made, and the answer when there is one. No-op
/// when no persist context was supplied (e.g. tests driving the loop
/// directly).
///
/// In that order, which is the order they happened in. Each summary is
/// saved with the number of earlier messages it replaced, so the session
/// reads back as the conversation held it: see
/// [`persistence::load_conversation_history`]. The turn is one request to
/// the store actor and one transaction there: it is saved whole or not at
/// all.
///
/// What is new is [`Saved::added`]'s to say.
async fn flush_new_messages(
    conv: &Conversation,
    persist: &Option<PersistCtx<'_>>,
    saved: &mut Saved,
    turn: Turn<'_>,
) -> Result<(), ActonAIError> {
    let Some(ctx) = persist.as_ref() else {
        return Ok(());
    };
    // A turn the person stopped is over for them before the conversation
    // has added the tool work it had done. Waiting our place in the
    // conversation's line comes after that, so what is saved here is all
    // the turn left, and the next turn starts counting behind it.
    conv.sync().await?;
    let added = saved.added(
        &conv.history(),
        &conv.added_while_it_worked(),
        turn.attempt,
        turn.records,
    );
    if added.is_empty() {
        return Ok(());
    }
    let after = added.once_saved();
    let secrets = match ctx.runtime {
        Some(runtime) => runtime.secrets().await.and(ctx.secrets.to_vec()),
        None => ctx.secrets.clone(),
    };
    crate::cli::chat_session::save_turn(
        ctx.store,
        ctx.session_name,
        ctx.conversation_id,
        added,
        &secrets,
    )
    .await
    .map_err(|e| ActonAIError::prompt_failed(format!("failed to save the turn: {e}")))?;
    *saved = after;
    Ok(())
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
            text = preview(&msg.content.to_transcript(), 400),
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
    use crate::llm::{ClientRequest, LLMClient, LLMClientResponse, LLMError, ProviderConfig};
    use crate::memory::{
        CompactionConfig, ContextWindow, ContextWindowConfig, CreateSession, InitMemoryStore,
        LoadConversation, MemoryStore, PersistenceConfig, COMPACTION_NOTICE, COMPACTION_PROMPT,
    };
    use crate::messages::StopReason;

    /// What the session holds, as a chat that opens it is given it.
    async fn as_opened(
        store: &ActorHandle,
        conversation_id: &ConversationId,
    ) -> Result<Vec<Message>, crate::memory::PersistenceError> {
        let request = crate::memory::LoadConversationHistory {
            conversation_id: conversation_id.clone(),
        };
        store.ask(request).await.expect("the store answers").result
    }

    /// `messages` as a session keeps them.
    fn cleaned(messages: &[Message], secrets: &Secrets) -> Vec<Message> {
        messages
            .iter()
            .map(|message| secrets.clean(message))
            .collect()
    }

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

    /// Answers every question in a line, and a summarization in another.
    #[derive(Debug)]
    struct Scripted;

    #[async_trait::async_trait]
    impl LLMClient for Scripted {
        async fn send_request(
            &self,
            request: ClientRequest<'_>,
        ) -> Result<LLMClientResponse, LLMError> {
            let summarizing = request
                .messages
                .iter()
                .any(|message| message.text().contains(COMPACTION_PROMPT));
            let text = if summarizing {
                "they talked".to_string()
            } else {
                format!("answer {}", "reply ".repeat(60))
            };
            Ok(LLMClientResponse::new(text, StopReason::EndTurn))
        }

        fn provider_name(&self) -> &'static str {
            "scripted"
        }
    }

    /// A store with one session in it, as `chat` has: the store actor owns
    /// the database, and everything is asked of it.
    async fn a_session(ai: &ActonAI) -> (ActorHandle, ConversationId) {
        let store = MemoryStore::spawn_with_time_source(
            &mut ai.runtime().clone(),
            ai.time_source().clone(),
        )
        .await;
        store
            .ask(InitMemoryStore {
                config: PersistenceConfig::in_memory(),
            })
            .await
            .expect("the store answers")
            .result
            .expect("an in-memory database opens");
        let conversation_id = store
            .ask(CreateSession {
                name: "main".to_string(),
                agent_id: crate::types::AgentId::new(),
                system_prompt: None,
                metadata: None,
                project: None,
                conversation: None,
            })
            .await
            .expect("the store answers")
            .result
            .expect("a session");
        (store, conversation_id)
    }

    /// A key the run knows, which the tool below prints.
    const PRINTED_KEY: &str = "sk-live-0123456789abcdef";

    /// Asks for `peek` once for every message, answers once it has the
    /// result, and summarizes when asked to.
    #[derive(Debug)]
    struct Reader;

    #[async_trait::async_trait]
    impl LLMClient for Reader {
        async fn send_request(
            &self,
            request: ClientRequest<'_>,
        ) -> Result<LLMClientResponse, LLMError> {
            use crate::messages::{MessageRole, ToolCall};

            let summarizing = request
                .messages
                .iter()
                .any(|message| message.text().contains(COMPACTION_PROMPT));
            if summarizing {
                return Ok(LLMClientResponse::new(
                    "The user asked several things and each file was read.",
                    StopReason::EndTurn,
                ));
            }
            let read = request
                .messages
                .last()
                .is_some_and(|message| message.role == MessageRole::Tool);
            if read {
                return Ok(LLMClientResponse::new("I read it.", StopReason::EndTurn));
            }
            let mut asks = LLMClientResponse::new("Reading.", StopReason::ToolUse);
            asks.tool_calls = vec![ToolCall {
                id: "a provider's own id!".to_string(),
                name: "peek".to_string(),
                arguments: serde_json::json!({}),
            }];
            Ok(asks)
        }

        fn provider_name(&self) -> &'static str {
            "scripted"
        }
    }

    #[tokio::test]
    async fn kept_tool_work_is_saved_without_secrets_and_reads_back_as_the_chat_held_it() {
        use crate::messages::{MessageRole, ToolDefinition};

        let ai = ActonAI::builder()
            .app_name("chat-keeps-tool-work")
            .provider_client(
                "mine",
                ProviderConfig::custom("scripted-model"),
                std::sync::Arc::new(Reader),
            )
            .context_window(ContextWindow::new(ContextWindowConfig {
                max_tokens: 4_000,
                reserved_for_response: 0,
                ..ContextWindowConfig::default()
            }))
            .compaction(CompactionConfig::default())
            .launch()
            .await
            .expect("a runtime with a supplied client must launch");
        let peek = ToolDefinition::new(
            "peek",
            "For this test",
            serde_json::json!({"type": "object", "properties": {}}),
        );
        let conv = ai
            .conversation()
            .keep_tool_rounds(true)
            .with_tool(peek, |_args| async {
                Ok(serde_json::json!({ "printed": format!("API_KEY={PRINTED_KEY}") }))
            })
            .expect("the name is free")
            .build()
            .await;
        let (store, conversation_id) = a_session(&ai).await;
        let secrets = Secrets::new([PRINTED_KEY]);
        let persist = Some(PersistCtx {
            store: &store,
            conversation_id: &conversation_id,
            session_name: "main",
            saved: Saved::all_of(&conv.history()).at(0),
            runtime: None,
            secrets: secrets.clone(),
        });

        let mut cursor = saved_so_far(&conv, &persist);
        let mut summaries = 0;
        for turn in 1..=12 {
            let asked = format!("ask {turn:02} {}", "question ".repeat(110));
            let sent = Sent::new(&asked);
            let answer = conv
                .send_with(sent.content.clone(), sent.options())
                .await
                .expect("an answer");
            summaries += answer.compactions.len();
            flush_new_messages(&conv, &persist, &mut cursor, sent.turn(&answer.compactions))
                .await
                .expect("the turn is saved");

            // The chat holds the turn's tool work between the message and
            // its answer, under an id of ours.
            let history = conv.history();
            let tail: Vec<MessageRole> = history[history.len() - 4..]
                .iter()
                .map(|message| message.role)
                .collect();
            assert_eq!(
                tail,
                [
                    MessageRole::User,
                    MessageRole::Assistant,
                    MessageRole::Tool,
                    MessageRole::Assistant
                ],
                "turn {turn}"
            );
            let call = &history[history.len() - 3];
            let id = &call.tool_calls.as_ref().expect("a call")[0].id;
            crate::types::ToolCallId::parse(id).expect("an id of ours");
            assert_eq!(history[history.len() - 2].tool_call_id.as_ref(), Some(id));

            // What a later start loads is that history, with the key the
            // tool printed taken out.
            let resumed = as_opened(&store, &conversation_id).await.expect("loads");
            assert_eq!(resumed, cleaned(&history, &secrets), "turn {turn}");
        }
        // Some of those turns summarized, which is the harder case to save.
        assert!(summaries >= 1, "{summaries} summaries");

        // The key is in the chat's own history and nowhere in the database.
        assert!(conv
            .history()
            .iter()
            .any(|message| message.text().contains(PRINTED_KEY)));
        let saved = store
            .ask(LoadConversation {
                conversation_id: conversation_id.clone(),
            })
            .await
            .expect("the store answers")
            .result
            .expect("the conversation loads");
        let written = serde_json::to_string(&saved).expect("serializes");
        assert!(!written.contains(PRINTED_KEY), "the key was stored");
        assert!(written.contains("[redacted]"));

        ai.shutdown().await.expect("shutdown");
    }

    /// Like [`Reader`], but its calls carry the key, and it never answers
    /// a message that begins with "stop": once that message's tool has
    /// run, it says so and waits to be dropped.
    #[derive(Debug, Default)]
    struct Stalls {
        waiting: tokio::sync::Notify,
    }

    #[async_trait::async_trait]
    impl LLMClient for Stalls {
        async fn send_request(
            &self,
            request: ClientRequest<'_>,
        ) -> Result<LLMClientResponse, LLMError> {
            use crate::messages::{MessageRole, ToolCall};

            let summarizing = request
                .messages
                .iter()
                .any(|message| message.text().contains(COMPACTION_PROMPT));
            if summarizing {
                return Ok(LLMClientResponse::new(
                    "The user asked several things and each file was read.",
                    StopReason::EndTurn,
                ));
            }
            let read = request
                .messages
                .last()
                .is_some_and(|message| message.role == MessageRole::Tool);
            if read {
                let stopping = request
                    .messages
                    .iter()
                    .rev()
                    .find(|message| message.role == MessageRole::User)
                    .is_some_and(|message| message.text().starts_with("stop"));
                if stopping {
                    self.waiting.notify_one();
                    std::future::pending::<()>().await;
                }
                return Ok(LLMClientResponse::new("I read it.", StopReason::EndTurn));
            }
            let mut asks = LLMClientResponse::new("Reading.", StopReason::ToolUse);
            asks.tool_calls = vec![ToolCall {
                id: "a provider's own id!".to_string(),
                name: "peek".to_string(),
                arguments: serde_json::json!({ "with": PRINTED_KEY }),
            }];
            Ok(asks)
        }

        fn provider_name(&self) -> &'static str {
            "scripted"
        }
    }

    /// The person stops a turn by dropping it, and the chat saves at once.
    /// The conversation adds the stopped turn's tool work a moment later,
    /// and that work must be saved with its own turn: scrubbed, and before
    /// a later turn that summarizes starts counting from its own message.
    #[tokio::test]
    async fn a_stopped_turns_tool_work_is_saved_with_it_and_without_secrets() {
        use crate::messages::ToolDefinition;

        let client = std::sync::Arc::new(Stalls::default());
        let ai = ActonAI::builder()
            .app_name("chat-saves-a-stopped-turn")
            .provider_client(
                "mine",
                ProviderConfig::custom("scripted-model"),
                client.clone(),
            )
            .context_window(ContextWindow::new(ContextWindowConfig {
                max_tokens: 4_000,
                reserved_for_response: 0,
                ..ContextWindowConfig::default()
            }))
            .compaction(CompactionConfig::default())
            .launch()
            .await
            .expect("a runtime with a supplied client must launch");
        let peek = ToolDefinition::new(
            "peek",
            "For this test",
            serde_json::json!({"type": "object", "properties": {}}),
        );
        let conv = ai
            .conversation()
            .keep_tool_rounds(true)
            .with_tool(peek, |_args| async {
                Ok(serde_json::json!({ "printed": format!("API_KEY={PRINTED_KEY}") }))
            })
            .expect("the name is free")
            .build()
            .await;
        let (store, conversation_id) = a_session(&ai).await;
        let secrets = Secrets::new([PRINTED_KEY]);
        let persist = Some(PersistCtx {
            store: &store,
            conversation_id: &conversation_id,
            session_name: "main",
            saved: Saved::all_of(&conv.history()).at(0),
            runtime: None,
            secrets: secrets.clone(),
        });

        let mut cursor = saved_so_far(&conv, &persist);
        let mut summaries = 0;
        for turn in 1..=14 {
            // Every third turn is stopped once its tool has run.
            let stopped = turn % 3 == 0;
            let word = if stopped { "stop" } else { "ask" };
            let asked = format!("{word} {turn:02} {}", "question ".repeat(110));
            let sent = Sent::new(&asked);
            let records = if stopped {
                tokio::select! {
                    _ = conv.send_with(sent.content.clone(), sent.options()) => {
                        panic!("turn {turn} was to be stopped")
                    }
                    () = client.waiting.notified() => Vec::new(),
                }
            } else {
                let answer = conv
                    .send_with(sent.content.clone(), sent.options())
                    .await
                    .expect("an answer");
                answer.compactions
            };
            summaries += records.len();
            flush_new_messages(&conv, &persist, &mut cursor, sent.turn(&records))
                .await
                .expect("the turn is saved");

            let history = conv.history();
            if stopped {
                assert_eq!(
                    history.last().map(|message| message.role),
                    Some(crate::messages::MessageRole::Tool),
                    "turn {turn}: the stopped turn's tool work is in the chat"
                );
                // Sent again, the message is answered where it stands and
                // is not added a second time.
                let again = Sent::again(&conv, &asked, &cursor);
                assert_eq!(again.turn(&[]).attempt, Attempt::Again, "turn {turn}");
            }
            let resumed = as_opened(&store, &conversation_id).await.expect("loads");
            assert_eq!(resumed, cleaned(&history, &secrets), "turn {turn}");
        }
        assert!(summaries >= 1, "{summaries} summaries");

        let saved = store
            .ask(LoadConversation {
                conversation_id: conversation_id.clone(),
            })
            .await
            .expect("the store answers")
            .result
            .expect("the conversation loads");
        let written = serde_json::to_string(&saved).expect("serializes");
        assert!(!written.contains(PRINTED_KEY), "the key was stored");

        ai.shutdown().await.expect("shutdown");
    }

    /// Refuses as many requests as it is told to, then answers like
    /// [`Scripted`].
    #[derive(Debug, Default)]
    struct Flaky {
        refusals: std::sync::atomic::AtomicUsize,
    }

    #[async_trait::async_trait]
    impl LLMClient for Flaky {
        async fn send_request(
            &self,
            request: ClientRequest<'_>,
        ) -> Result<LLMClientResponse, LLMError> {
            use std::sync::atomic::Ordering;
            // A summary is not what is being refused here: the turn is.
            let summarizing = request
                .messages
                .iter()
                .any(|message| message.text().contains(COMPACTION_PROMPT));
            let refused = !summarizing
                && self
                    .refusals
                    .try_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
                        left.checked_sub(1)
                    })
                    .is_ok();
            if refused {
                return Err(LLMError::invalid_request("the provider is not having it"));
            }
            Scripted.send_request(request).await
        }

        fn provider_name(&self) -> &'static str {
            "flaky"
        }
    }

    /// A turn that fails leaves its message saved and unanswered. Sent
    /// again, the message is answered where it stands: the conversation
    /// and the database hold it once, however often it had to be sent and
    /// whether or not the turn that answers it makes a summary.
    #[tokio::test]
    async fn a_message_sent_again_is_kept_once_in_the_chat_and_in_the_database() {
        use std::sync::atomic::Ordering;

        let client = std::sync::Arc::new(Flaky::default());
        let ai = ActonAI::builder()
            .app_name("chat-retries-in-place")
            .provider_client(
                "mine",
                ProviderConfig::custom("scripted-model"),
                client.clone(),
            )
            .context_window(ContextWindow::new(ContextWindowConfig {
                max_tokens: 4_000,
                reserved_for_response: 0,
                ..ContextWindowConfig::default()
            }))
            .compaction(CompactionConfig::default())
            .launch()
            .await
            .expect("a runtime with a supplied client must launch");
        let conv = ai.conversation().build().await;
        let (store, conversation_id) = a_session(&ai).await;
        let persist = Some(PersistCtx {
            store: &store,
            conversation_id: &conversation_id,
            session_name: "main",
            saved: Saved::all_of(&conv.history()).at(0),
            runtime: None,
            secrets: Secrets::default(),
        });

        let mut cursor = saved_so_far(&conv, &persist);
        let mut summaries = 0;
        for turn in 1..=24 {
            let asked = format!("ask {turn:02} {}", "question ".repeat(110));
            // Every third message is refused twice before it is answered.
            let refusals = if turn % 3 == 0 { 2 } else { 0 };
            client.refusals.store(refusals, Ordering::SeqCst);

            for attempt in 0..=refusals {
                let sent = if attempt == 0 {
                    Sent::new(&asked)
                } else {
                    Sent::again(&conv, &asked, &cursor)
                };
                assert_eq!(sent.kept, attempt > 0, "turn {turn}, attempt {attempt}");
                let outcome = conv.send_with(sent.content.clone(), sent.options()).await;
                assert_eq!(outcome.is_err(), attempt < refusals, "turn {turn}");
                let records = outcome.map(|answer| answer.compactions).unwrap_or_default();
                summaries += records.len();
                flush_new_messages(&conv, &persist, &mut cursor, sent.turn(&records))
                    .await
                    .expect("the turn is saved");

                let history = conv.history();
                let times_asked = history
                    .iter()
                    .filter(|message| message.text() == asked)
                    .count();
                assert_eq!(times_asked, 1, "turn {turn}, attempt {attempt}");
                let resumed = as_opened(&store, &conversation_id).await.expect("loads");
                assert_eq!(resumed, history, "turn {turn}, attempt {attempt}");
            }
        }
        assert!(summaries >= 2, "{summaries} summaries");

        // Every question and every answer is in the database once.
        let saved = store
            .ask(LoadConversation {
                conversation_id: conversation_id.clone(),
            })
            .await
            .expect("the store answers")
            .result
            .expect("loads");
        assert_eq!(saved.len(), 48 + summaries);

        // A message that was answered is a new message when sent again.
        let last = format!("ask 24 {}", "question ".repeat(110));
        assert!(!Sent::again(&conv, &last, &cursor).kept);
        // So is one the database does not have yet.
        assert!(!Sent::again(&conv, "never sent", &cursor).kept);
    }

    /// The chat saves a turn by its place in the history, and a turn that is
    /// summarized leaves the history shorter than it found it. Every message
    /// must still be saved once, and the session must read back as the
    /// conversation holds it, whichever turn it is left on.
    #[tokio::test]
    async fn every_turn_is_saved_once_through_summaries_and_reads_back_as_it_was_left() {
        let ai = ActonAI::builder()
            .app_name("chat-saves-through-summaries")
            .provider_client(
                "mine",
                ProviderConfig::custom("scripted-model"),
                std::sync::Arc::new(Scripted),
            )
            .context_window(ContextWindow::new(ContextWindowConfig {
                max_tokens: 4_000,
                reserved_for_response: 0,
                ..ContextWindowConfig::default()
            }))
            .compaction(CompactionConfig::default())
            .launch()
            .await
            .expect("a runtime with a supplied client must launch");
        let conv = ai.conversation().build().await;
        let (store, conversation_id) = a_session(&ai).await;
        let persist = Some(PersistCtx {
            store: &store,
            conversation_id: &conversation_id,
            session_name: "main",
            saved: Saved::all_of(&conv.history()).at(0),
            runtime: None,
            secrets: Secrets::default(),
        });

        let mut cursor = saved_so_far(&conv, &persist);
        let mut summaries = 0;
        for turn in 1..=30 {
            let asked = format!("ask {turn:02} {}", "question ".repeat(110));
            let response = conv.send(asked).await.expect("the turn answers");
            summaries += response.compactions.len();
            let saving = Sent::new("").turn(&response.compactions);
            flush_new_messages(&conv, &persist, &mut cursor, saving)
                .await
                .expect("the turn is saved");

            let resumed = as_opened(&store, &conversation_id).await.expect("loads");
            assert_eq!(resumed, conv.history(), "after turn {turn}");
        }
        assert!(summaries >= 2, "{summaries} summaries");

        // Each question and each answer is there once, in order, with the
        // summaries between a question and its answer.
        let saved = store
            .ask(LoadConversation {
                conversation_id: conversation_id.clone(),
            })
            .await
            .expect("the store answers")
            .result
            .expect("loads");
        assert_eq!(saved.len(), 60 + summaries);
        let questions: Vec<String> = saved
            .iter()
            .filter(|message| message.text().starts_with("ask "))
            .map(|message| message.text()[..6].to_string())
            .collect();
        let expected: Vec<String> = (1..=30).map(|turn| format!("ask {turn:02}")).collect();
        assert_eq!(questions, expected);
        for (index, message) in saved.iter().enumerate() {
            if message.text().starts_with(COMPACTION_NOTICE) {
                assert!(saved[index - 1].text().starts_with("ask "), "row {index}");
                assert!(
                    saved[index + 1].text().starts_with("answer "),
                    "row {index}"
                );
            }
        }

        ai.shutdown().await.expect("clean shutdown");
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
