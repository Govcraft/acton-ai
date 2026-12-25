//! Startup banner and exit summary for the interactive chat REPL.
//!
//! Output goes to stderr so stdout remains a clean stream of assistant text
//! suitable for piping. Both helpers no-op when stderr is not a terminal or
//! colours are disabled via `NO_COLOR` — matching the ambient gating the rest
//! of the chat UX uses.

use std::time::Duration;

use crate::cli::chat_ui::style::Theme;
use crate::cli::output::OutputWriter;

/// Compact package version pulled from the crate so the banner stays accurate
/// without touching build scripts.
const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Information the banner needs from the caller. Kept as plain data so the
/// banner remains trivially testable and free of runtime dependencies.
#[derive(Debug, Clone)]
pub struct BannerInfo<'a> {
    pub session: &'a str,
    /// "created" or "resumed" — matches the log origin used at
    /// `src/cli/commands/chat.rs:87-96`.
    pub origin: &'a str,
    pub provider: &'a str,
    /// Number of messages already in the conversation history.
    pub history_len: usize,
    /// Total number of providers configured (1 when only the default is set).
    pub provider_count: usize,
    /// The directory the file and shell tools are confined to.
    pub workspace: &'a std::path::Path,
    /// What happens when the model asks for a tool that can change something.
    pub approval: crate::config::ApprovalMode,
    /// Whether shell commands and file writes run in the process sandbox.
    pub sandboxed: bool,
    /// How many `AGENTS.md` files joined the system prompt.
    pub instruction_files: usize,
}

/// Says what the sandbox does on this build, not what was asked of it.
fn sandbox_label(sandboxed: bool) -> &'static str {
    match (
        sandboxed,
        cfg!(all(target_os = "linux", feature = "sandbox-hardening")),
    ) {
        (false, _) => "off",
        (true, true) => "on",
        (true, false) => "on (no kernel enforcement on this platform)",
    }
}

/// Print the banner on stderr. Suppressed when stderr is not a TTY, `NO_COLOR`
/// is set, or the caller has asked for quiet output.
pub fn print_startup(info: &BannerInfo<'_>, output: &OutputWriter, theme: &Theme) {
    if output.is_quiet() || !OutputWriter::use_colors() {
        return;
    }

    let accent = theme.accent_open;
    let dim_on = theme.dim_open;
    let dim_off = theme.dim_close;
    let reset = if theme.colors_enabled { "\x1b[0m" } else { "" };

    eprintln!(
        "{accent}acton-ai {VERSION}{reset}  {dim_on}|{dim_off}  \
         session={bold}{session}{reset} ({origin}, {len} msg){dim_on}  |  {dim_off}\
         provider={bold}{provider}{reset}{extra}",
        bold = accent,
        session = info.session,
        origin = info.origin,
        len = info.history_len,
        provider = info.provider,
        extra = if info.provider_count > 1 {
            format!("{dim_on} (+{} more){dim_off}", info.provider_count - 1)
        } else {
            String::new()
        },
    );
    eprintln!(
        "{dim_on}workspace={dim_off}{workspace}{dim_on}  |  approval={dim_off}{approval}\
         {dim_on}  |  sandbox={dim_off}{sandbox}{agents}",
        workspace = info.workspace.display(),
        approval = info.approval,
        sandbox = sandbox_label(info.sandboxed),
        agents = match info.instruction_files {
            0 => String::new(),
            1 => format!("{dim_on}  |  {dim_off}AGENTS.md"),
            n => format!("{dim_on}  |  {dim_off}AGENTS.md x{n}"),
        },
    );
    eprintln!("{dim_on}Type {dim_off}/help{dim_on} for commands, Ctrl+D to exit.{dim_off}");
}

/// Print the exit summary on stderr. Shown on clean exit, suppressed when
/// quiet or stderr is not a TTY.
pub fn print_exit_summary(
    session: &str,
    history_len: usize,
    elapsed: Duration,
    output: &OutputWriter,
) {
    if output.is_quiet() || !OutputWriter::use_colors() {
        return;
    }

    eprintln!(
        "\x1b[2m{}\x1b[0m",
        exit_summary(&crate::cli::program_name(), session, history_len, elapsed),
    );
}

/// The exit summary's words: what was saved, and the command that picks
/// the session up again in the program that was just left.
fn exit_summary(program: &str, session: &str, history_len: usize, elapsed: Duration) -> String {
    format!(
        "Session '{session}' saved ({history_len} messages, {dur}). \
         Resume with: {program} chat --session {session}",
        dur = format_duration(elapsed),
    )
}

/// Human-friendly duration rendering for the exit summary.
fn format_duration(d: Duration) -> String {
    let total = d.as_secs();
    if total < 60 {
        format!("{total}s")
    } else if total < 3600 {
        format!("{}m{:02}s", total / 60, total % 60)
    } else {
        format!("{}h{:02}m", total / 3600, (total % 3600) / 60)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_exit_summary_names_the_program_that_was_running() {
        let summary = exit_summary("acton-ai-dev", "work", 12, Duration::from_secs(95));

        assert_eq!(
            summary,
            "Session 'work' saved (12 messages, 1m35s). \
             Resume with: acton-ai-dev chat --session work"
        );
    }

    #[test]
    fn duration_under_a_minute_renders_seconds() {
        assert_eq!(format_duration(Duration::from_secs(0)), "0s");
        assert_eq!(format_duration(Duration::from_secs(42)), "42s");
    }

    #[test]
    fn duration_minutes_zero_pad_seconds() {
        assert_eq!(format_duration(Duration::from_secs(60)), "1m00s");
        assert_eq!(format_duration(Duration::from_secs(135)), "2m15s");
    }

    #[test]
    fn duration_hours_are_rendered() {
        assert_eq!(format_duration(Duration::from_secs(3600)), "1h00m");
        assert_eq!(format_duration(Duration::from_secs(3720)), "1h02m");
    }
}
