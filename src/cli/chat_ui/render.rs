//! Buffered markdown rendering for `--render` mode.
//!
//! Streaming tokens one at a time makes inline markdown rendering (code
//! fences, lists, headings) nearly impossible without heavy buffering. The
//! pragmatic compromise here: when `--render` is enabled, the chat loop
//! buffers the full response and renders it via [`termimad`] once the stream
//! ends. Users see the spinner throughout the turn, then the formatted
//! result. Tool-call lines still render inline via the existing
//! `LLMStreamToolCall` handler, so long tool-heavy turns don't look hung.
//!
//! When stdout is piped or colours are disabled the renderer falls back to
//! plain text, so scripts consuming `acton-ai chat --render > file.md` still
//! get raw markdown on disk.

use crate::cli::output::OutputWriter;

/// Render markdown text to stdout. Falls back to writing the text verbatim
/// when stdout isn't a terminal or colours are off, so pipes and
/// `NO_COLOR=1` keep clean output.
pub fn render_to_stdout(markdown: &str) {
    if !OutputWriter::stdout_is_tty() || !OutputWriter::use_colors() {
        // Plain write — no ANSI, no reflow. Matches what a user piping to
        // `less -R` or a file expects.
        println!("{markdown}");
        return;
    }

    let skin = termimad::MadSkin::default_dark();
    skin.print_text(markdown);
}

/// Markdown as styled text for a terminal `width` columns wide, for a
/// caller that does its own writing. Plain when colours are off.
///
/// The text is a model's, so control characters are taken out of it first:
/// the only escape sequences in what comes back are the renderer's own.
pub(super) fn render_to_string(markdown: &str) -> String {
    let markdown = &super::text::printable_lines(markdown);
    if !OutputWriter::use_colors() {
        return markdown.to_string();
    }
    let width = crossterm::terminal::size().map_or(80, |(width, _)| usize::from(width));
    let skin = termimad::MadSkin::default_dark();
    skin.text(markdown, Some(width.saturating_sub(1).max(20)))
        .to_string()
}
