//! Interactive terminal UX for `acton-ai chat`.
//!
//! Owns the REPL: line editing + persistent history (via `reedline`), slash
//! commands, streaming display, spinner, and (styled) speaker labels. The
//! library-level [`Conversation::run_chat_with`] remains a thin stdin/stdout
//! loop for programmatic use; the CLI drives this richer path via the public
//! [`Conversation::send_streaming`] API.

pub mod banner;
mod question;
pub mod render;
pub mod slash;
pub mod spinner;
pub mod style;
pub mod tool_render;

use std::io::Write;
use std::path::{Path, PathBuf};

use acton_reactive::prelude::*;
use indicatif::ProgressBar;
use libsql::Connection;
use reedline::{DefaultPrompt, DefaultPromptSegment, FileBackedHistory, Reedline, Signal};

use crate::cli::approval::{Answered, Approvals, Question};
use crate::conversation::{Conversation, StreamToken};
use crate::error::ActonAIError;
use crate::facade::ActonAI;
use crate::memory::persistence;
use crate::messages::{
    LLMStreamStart, LLMStreamToolCall, LLMStreamToolResult, Message, PlanUpdated,
};
use crate::types::ConversationId;

use self::style::Theme;

/// Number of lines kept in the persistent reedline history file.
const HISTORY_SIZE: usize = 1000;

/// Resolve the on-disk reedline history file for the given session, creating
/// parent directories if necessary. Returns `None` when the platform has no
/// stable data directory.
#[must_use]
pub fn history_path_for_session(session: &str) -> Option<PathBuf> {
    let data_dir = dirs::data_dir()?;
    let dir = data_dir.join("acton-ai").join("history");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir.join(format!("{}.txt", sanitize_session_for_path(session))))
}

/// Replace any character that is not alphanumeric, dash, or underscore with
/// `_` so a session name is safe to use as a file-name fragment.
fn sanitize_session_for_path(session: &str) -> String {
    session
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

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
struct Settled;

impl Request for TurnOver {
    type Response = Settled;
}

/// Per-session persistence handles passed to [`run`]. When present, each turn
/// is flushed to the database as it completes so a Ctrl+C or crash loses at
/// most the in-flight turn.
pub struct PersistCtx<'a> {
    pub conn: &'a Connection,
    pub conversation_id: &'a ConversationId,
    pub session_name: &'a str,
    /// Where `last_active` is read from — the runtime's own timeline.
    pub time: &'a crate::clock::TimeSource,
}

/// Options bag for [`run`]. Passing a struct keeps the signature stable as
/// new toggles land in follow-up PRs.
pub struct RunOptions<'a> {
    pub history_path: Option<PathBuf>,
    pub persist: Option<PersistCtx<'a>>,
    /// When true, buffer each turn's response and render it as markdown
    /// once streaming completes. Token-by-token display is suppressed —
    /// the spinner carries the "still working" signal instead.
    pub render_markdown: bool,
    /// The run's approvals, when calls can wait for an answer. The screen
    /// staffs them: it is where the person is.
    pub approvals: Option<Approvals>,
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
    options: RunOptions<'_>,
) -> Result<(), ActonAIError> {
    let RunOptions {
        history_path,
        persist,
        render_markdown,
        approvals,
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
        let reply = ctx.reply_envelope();
        Reply::pending(async move { reply.send(Settled).await })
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
        print!("{}", ctx.message().text);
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
            let answer = question::ask(&invocation, leash).await;
            reply.send(Answered { ticket, answer }).await;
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

    let mut editor = build_editor(history_path.as_deref());
    let left_prompt = DefaultPrompt::new(
        DefaultPromptSegment::Basic(theme.user_prompt_label.clone()),
        DefaultPromptSegment::Empty,
    );

    let mut last_user_message: Option<String> = None;
    // Index of the next history message to flush. Reset to 0 on /clear.
    let mut persist_cursor: usize = conv.len();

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
        if trimmed.is_empty() {
            continue;
        }

        let turn_ctx = TurnContext {
            conv,
            token_handle: &token_handle,
            theme: &theme,
            render_markdown,
        };

        match slash::parse(trimmed) {
            slash::SlashAction::NotSlash => {
                last_user_message = Some(trimmed.to_string());
                let outcome = send_turn(&turn_ctx, trimmed).await?;
                if let TurnOutcome::Completed(ref records) = outcome {
                    persist_compactions(records, &persist).await?;
                }
                flush_new_messages(conv, &persist, &mut persist_cursor).await?;
                if matches!(outcome, TurnOutcome::Canceled) {
                    // Stream aborted by Ctrl+C — loop back to the prompt.
                    continue;
                }
                if conv.should_exit() {
                    break Ok(());
                }
            }
            slash::SlashAction::Help => println!("{}", slash::HELP_TEXT),
            slash::SlashAction::Clear => {
                conv.clear().await;
                last_user_message = None;
                // The DB still has historical rows; truncating would be a
                // destructive surprise. New messages simply start fresh.
                persist_cursor = 0;
                println!("{}(history cleared){}", theme.dim_open, theme.dim_close);
            }
            slash::SlashAction::History => print_history(&conv.history(), &theme),
            slash::SlashAction::Exit => break Ok(()),
            slash::SlashAction::Retry => match last_user_message.clone() {
                Some(prev) => {
                    let outcome = send_turn(&turn_ctx, &prev).await?;
                    if let TurnOutcome::Completed(ref records) = outcome {
                        persist_compactions(records, &persist).await?;
                    }
                    flush_new_messages(conv, &persist, &mut persist_cursor).await?;
                    if matches!(outcome, TurnOutcome::Canceled) {
                        continue;
                    }
                    if conv.should_exit() {
                        break Ok(());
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
    result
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
}

async fn send_turn(ctx: &TurnContext<'_>, content: &str) -> Result<TurnOutcome, ActonAIError> {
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
    let outcome = if ctx.render_markdown {
        tokio::select! {
            res = ctx.conv.send(content) => TurnSelectResult::Done(Box::new(res)),
            _ = tokio::signal::ctrl_c() => TurnSelectResult::Canceled,
        }
    } else {
        tokio::select! {
            res = ctx.conv.send_streaming(content, ctx.token_handle) => TurnSelectResult::Done(Box::new(res)),
            _ = tokio::signal::ctrl_c() => TurnSelectResult::Canceled,
        }
    };

    // Wait for the screen to settle before printing here: what the turn
    // already sent it is drawn, and the spinner is down. A screen that has
    // stopped has nothing left to draw either.
    let canceled = matches!(outcome, TurnSelectResult::Canceled);
    let _ = ctx.token_handle.ask(TurnOver { canceled }).await;

    match outcome {
        TurnSelectResult::Done(res) => {
            let res = *res;
            let response = res?;
            if ctx.render_markdown {
                // Render header + markdown as one block. Same bold-magenta
                // label as streaming mode keeps the UX recognisable.
                print!("{}", ctx.theme.assistant_label);
                std::io::stdout().flush().ok();
                println!();
                render::render_to_stdout(&response.text);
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

/// Persist the compaction summaries a turn produced, ahead of the turn's own
/// rows: each summary stands in for history *older* than the turn, so that is
/// where it reads correctly on reload. No-op when no persist context was
/// supplied (e.g. tests driving the loop directly).
async fn persist_compactions(
    records: &[crate::memory::CompactionRecord],
    persist: &Option<PersistCtx<'_>>,
) -> Result<(), ActonAIError> {
    let Some(ctx) = persist.as_ref() else {
        return Ok(());
    };
    for record in records {
        persistence::save_message(ctx.conn, ctx.conversation_id, &record.as_message())
            .await
            .map_err(|e| {
                ActonAIError::prompt_failed(format!("failed to save compaction summary: {e}"))
            })?;
    }
    Ok(())
}

/// Persist messages added since the last flush. No-op when no persist
/// context was supplied (e.g. tests driving the loop directly).
async fn flush_new_messages(
    conv: &Conversation,
    persist: &Option<PersistCtx<'_>>,
    cursor: &mut usize,
) -> Result<(), ActonAIError> {
    let Some(ctx) = persist.as_ref() else {
        return Ok(());
    };
    let history = conv.history();
    if history.len() <= *cursor {
        return Ok(());
    }
    for msg in &history[*cursor..] {
        persistence::save_message(ctx.conn, ctx.conversation_id, msg)
            .await
            .map_err(|e| ActonAIError::prompt_failed(format!("failed to save message: {e}")))?;
    }
    persistence::touch_session(ctx.conn, ctx.session_name, ctx.time.now())
        .await
        .map_err(|e| ActonAIError::prompt_failed(format!("failed to touch session: {e}")))?;
    *cursor = history.len();
    Ok(())
}

fn build_editor(history_path: Option<&Path>) -> Reedline {
    let editor = Reedline::create();
    let Some(path) = history_path else {
        return editor;
    };
    match FileBackedHistory::with_file(HISTORY_SIZE, path.to_path_buf()) {
        Ok(history) => editor.with_history(Box::new(history)),
        Err(e) => {
            tracing::warn!(
                path = %path.display(),
                error = %e,
                "failed to open reedline history file — continuing without persistence",
            );
            editor
        }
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

    #[test]
    fn sanitize_session_rejects_path_separators() {
        assert_eq!(sanitize_session_for_path("main"), "main");
        assert_eq!(sanitize_session_for_path("foo/bar"), "foo_bar");
        assert_eq!(sanitize_session_for_path("../etc"), "___etc");
        assert_eq!(sanitize_session_for_path("work-1_2"), "work-1_2");
    }

    #[test]
    fn preview_truncates_and_flattens_newlines() {
        assert_eq!(preview("hello\nworld", 80), "hello world");
        let long: String = "a".repeat(500);
        let got = preview(&long, 10);
        assert_eq!(got.chars().count(), 11); // 10 chars + ellipsis
        assert!(got.ends_with('…'));
    }
}
