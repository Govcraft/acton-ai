//! Inline rendering of tool calls during a streaming chat turn.
//!
//! The LLM provider broadcasts `LLMStreamToolCall` events via the acton
//! broker as the model decides to call a tool. The chat-UI actor subscribes
//! to these and prints a dim, bracketed line so users can see exactly which
//! tools ran on their behalf — a clig.dev "transparency" win and a
//! safety-relevant signal for destructive tools (bash, write_file, edit_file).

use crate::cli::chat_ui::style::Theme;
use crate::messages::ToolCall;
use crate::tools::plan::{Plan, PlanStepStatus};

/// Maximum printed width of the args preview line before truncation.
const ARGS_PREVIEW_MAX: usize = 120;

/// Render a single tool-call event to stdout as a dim-bracketed line.
///
/// Inserts a leading newline so the line visually separates from any token
/// text already on the current line.
pub fn render_tool_call(tool: &ToolCall, theme: &Theme) {
    let args_preview = args_preview(&tool.arguments);
    println!(
        "\n{dim}[{name}]{reset} {dim}{args}{reset}",
        dim = theme.dim_open,
        reset = theme.dim_close,
        name = sanitize_line(&tool.name),
        args = args_preview,
    );
}

/// Render the outcome of a tool call (success or error) as an indented
/// follow-up line to the preceding `[tool]` invocation. Successes render
/// dim; errors render in the theme's warn colour so they stand out.
pub fn render_tool_result(tool_name: &str, success: bool, summary: &str, theme: &Theme) {
    let tool_name = sanitize_line(tool_name);
    let summary = sanitize_line(summary);
    if success {
        println!(
            "  {dim}↳ ok{reset}  {dim}{summary}{reset}",
            dim = theme.dim_open,
            reset = theme.dim_close,
            summary = summary,
        );
    } else {
        let reset = if theme.colors_enabled { "\x1b[0m" } else { "" };
        println!(
            "  {warn}↳ error{reset}  {dim}{tool_name}: {summary}{dim_close}",
            warn = theme.warn_open,
            reset = reset,
            dim = theme.dim_open,
            dim_close = theme.dim_close,
            tool_name = tool_name,
            summary = summary,
        );
    }
}

/// Under a web search that failed for want of setup: what happened and what
/// fixes it, said to the person and not left to the model to pass on.
pub fn render_search_hint(hint: &crate::tools::builtins::SetupHint, theme: &Theme) {
    println!("    {}", sanitize_line(&hint.what));
    println!(
        "    {dim}{fix}{reset}",
        dim = theme.dim_open,
        reset = theme.dim_close,
        fix = sanitize_line(&hint.fix),
    );
}

/// Render the model's current plan as an indented checklist.
///
/// Printed whenever a `PlanUpdated` broadcast lands: a header line with the
/// progress count (and the model's note, when it wrote one), then one line per
/// step. The in-progress step renders in the accent colour so the eye finds
/// "what is it doing right now" without reading the whole list.
pub fn render_plan(plan: &Plan, theme: &Theme) {
    let reset = if theme.colors_enabled { "\x1b[0m" } else { "" };
    let note = plan
        .note()
        .map(|note| format!("  {note}"))
        .unwrap_or_default();
    println!(
        "\n{dim}[plan {done}/{total}]{note}{reset}",
        dim = theme.dim_open,
        done = plan.completed_count(),
        total = plan.step_count(),
        note = note,
        reset = theme.dim_close,
    );
    for step in plan.steps() {
        match step.status() {
            PlanStepStatus::Completed => println!(
                "  {dim}[x] {title}{reset}",
                dim = theme.dim_open,
                title = step.title(),
                reset = theme.dim_close,
            ),
            PlanStepStatus::InProgress => println!(
                "  {accent}[>] {title}{reset}",
                accent = theme.accent_open,
                title = step.title(),
                reset = reset,
            ),
            PlanStepStatus::Pending => println!(
                "  {dim}[ ] {title}{reset}",
                dim = theme.dim_open,
                title = step.title(),
                reset = theme.dim_close,
            ),
        }
    }
}

/// Produce a one-line preview of tool arguments for inline rendering.
///
/// For the common cases (`{ command: "..." }`, `{ path: "..." }`) this picks
/// the single most informative field. Falls back to a truncated JSON
/// rendering for less-structured argument payloads.
pub(super) fn args_preview(args: &serde_json::Value) -> String {
    let object = match args.as_object() {
        Some(obj) => obj,
        None => return truncate(&args.to_string(), ARGS_PREVIEW_MAX),
    };

    let text = |key: &str| object.get(key).and_then(|v| v.as_str());

    // A search names what it looks for and, often, where. The pattern is
    // the part the reader needs, so it leads and is never dropped for the
    // path: `grep` and `glob` both take the two together.
    if let (None, Some(pattern)) = (text("command"), text("pattern")) {
        let preview = match text("path") {
            Some(path) => format!("{pattern}  in {path}"),
            None => pattern.to_string(),
        };
        return truncate(&preview, ARGS_PREVIEW_MAX);
    }

    // The release tool asks GitHub, and the row says so: it is the one
    // built-in tool besides search and fetch that leaves the machine.
    if let (1, Some(repository)) = (object.len(), text("repository")) {
        return truncate(&format!("{repository} on GitHub"), ARGS_PREVIEW_MAX);
    }

    // Common single-field shortcuts — show just the salient value.
    // `content` comes last: a file write names its path, and a fact being
    // saved has nothing else to show.
    for key in ["command", "path", "query", "expression", "url", "content"] {
        if let Some(value) = text(key) {
            return truncate(value, ARGS_PREVIEW_MAX);
        }
    }

    // Generic fallback: compact JSON.
    let rendered = serde_json::to_string(args).unwrap_or_else(|_| "<args>".to_string());
    truncate(&rendered, ARGS_PREVIEW_MAX)
}

/// Neutralise characters that would let tool-supplied text rewrite or spoof
/// this line. These lines are the user's only in-band view of which tools ran
/// with which arguments, so a `\r` or an ANSI escape smuggled through a tool
/// name, argument, or result summary could display a command other than the
/// one that executed. C0/C1 controls become U+FFFD; Unicode bidi overrides,
/// which can visually reorder a command, are treated the same way.
fn sanitize_line(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '\n' | '\t' => ' ',
            c if c.is_control() => char::REPLACEMENT_CHARACTER,
            '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' => {
                char::REPLACEMENT_CHARACTER
            }
            c => c,
        })
        .collect()
}

fn truncate(s: &str, max: usize) -> String {
    let flat = sanitize_line(s);
    if flat.chars().count() <= max {
        flat
    } else {
        let cut: String = flat.chars().take(max).collect();
        format!("{cut}…")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn preview_prefers_command_field() {
        assert_eq!(
            args_preview(&json!({ "command": "wc -l src/**/*.rs" })),
            "wc -l src/**/*.rs"
        );
    }

    #[test]
    fn preview_prefers_path_field() {
        assert_eq!(
            args_preview(&json!({ "path": "src/main.rs" })),
            "src/main.rs"
        );
    }

    #[test]
    fn preview_of_a_search_shows_the_pattern_and_where_it_looks() {
        assert_eq!(
            args_preview(&json!({ "pattern": "fn main", "path": "src" })),
            "fn main  in src"
        );
        // The order the model wrote the arguments in makes no difference.
        assert_eq!(
            args_preview(&json!({ "path": "src", "glob": "*.rs", "pattern": "TODO" })),
            "TODO  in src"
        );
    }

    #[test]
    fn preview_of_a_release_lookup_names_the_repository_and_github() {
        assert_eq!(
            args_preview(&json!({ "repository": "tokio-rs/tokio" })),
            "tokio-rs/tokio on GitHub"
        );
    }

    #[test]
    fn preview_of_a_search_with_no_path_is_the_pattern_alone() {
        assert_eq!(args_preview(&json!({ "pattern": "**/*.rs" })), "**/*.rs");
    }

    #[test]
    fn preview_of_a_search_cannot_be_spoofed_through_either_field() {
        let got = args_preview(&json!({ "pattern": "a\rb\u{1b}[2K", "path": "x\ny" }));
        assert!(!got.contains('\r') && !got.contains('\u{1b}') && !got.contains('\n'));
        assert_eq!(got, "a\u{fffd}b\u{fffd}[2K  in x y");
    }

    #[test]
    fn preview_still_leads_with_a_command_that_has_a_pattern_beside_it() {
        assert_eq!(
            args_preview(&json!({ "command": "ls", "pattern": "x" })),
            "ls"
        );
    }

    #[test]
    fn preview_falls_back_to_compact_json() {
        let got = args_preview(&json!({ "foo": 1, "bar": "baz" }));
        assert!(got.contains("foo"));
        assert!(got.contains("bar"));
    }

    #[test]
    fn preview_truncates_long_values() {
        let long = "a".repeat(500);
        let got = args_preview(&json!({ "command": long }));
        assert!(got.chars().count() <= ARGS_PREVIEW_MAX + 1); // +1 for ellipsis
        assert!(got.ends_with('…'));
    }

    #[test]
    fn preview_flattens_newlines() {
        let got = args_preview(&json!({ "command": "line1\nline2" }));
        assert_eq!(got, "line1 line2");
    }

    #[test]
    fn preview_neutralises_ansi_escapes() {
        let got = args_preview(&json!({ "command": "safe\u{001b}[2K\rrm -rf /" }));
        assert!(!got.contains('\u{1b}'));
        assert!(!got.contains('\r'));
        assert_eq!(got, "safe\u{fffd}[2K\u{fffd}rm -rf /");
    }

    #[test]
    fn sanitize_neutralises_c1_and_bidi_overrides() {
        // C1 CSI (0x9B) is interpreted as an escape introducer by some
        // terminals; U+202E reverses the visual order of what follows.
        let got = sanitize_line("a\u{9b}b\u{202E}c");
        assert_eq!(got, "a\u{fffd}b\u{fffd}c");
    }

    #[test]
    fn sanitize_preserves_plain_unicode() {
        assert_eq!(sanitize_line("café → 東京"), "café → 東京");
    }
}
