//! Output formatting for the CLI.
//!
//! Handles JSON vs plain text output, NO_COLOR support, and stdout/stderr separation.

use crate::cli::chat_ui::text::width;
use crate::messages::StopReason;
use crate::stream::CollectedResponse;
use serde::Serialize;
use std::io::{self, IsTerminal, Write};
use std::sync::{Arc, Mutex, PoisonError};

/// Said after an answer that the token limit ended.
const CUT_OFF: &str =
    "the answer is not complete: it reached its token limit. Raise max_tokens in \
    the configuration, or pass --max-tokens";

/// Said under an answer in the chat that the token limit ended.
pub(super) const CUT_OFF_IN_CHAT: &str =
    "This answer is not complete: it reached its token limit (max_tokens).";

/// Fields shared by single-shot chat and job JSON responses.
///
/// The final round determines the stop reason. Usage covers the entire turn,
/// including tool rounds, independently of each command's stream event count.
#[derive(Serialize)]
pub(super) struct ResponseMetadata {
    #[serde(rename = "schemaVersion")]
    schema_version: u32,
    stop_reason: StopReason,
    /// Input the provider's prompt cache did not serve.
    input_tokens: u64,
    /// Input served from the provider's prompt cache. It is not part of
    /// `input_tokens`, so a turn that reused a long prompt shows most of
    /// what it sent here.
    cache_read_tokens: u64,
    /// Input written into the provider's prompt cache, apart from
    /// `input_tokens` as well.
    cache_creation_tokens: u64,
    output_tokens: u64,
    reasoning_tokens: u64,
}

impl From<&CollectedResponse> for ResponseMetadata {
    fn from(response: &CollectedResponse) -> Self {
        Self {
            schema_version: 2,
            stop_reason: response.stop_reason,
            input_tokens: response.usage.input_tokens,
            cache_read_tokens: response.usage.cache_read_tokens,
            cache_creation_tokens: response.usage.cache_creation_tokens,
            output_tokens: response.usage.output_tokens,
            reasoning_tokens: response.usage.reasoning_tokens,
        }
    }
}

/// Output mode for CLI responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputMode {
    /// Human-readable plain text output.
    Plain,
    /// Machine-readable JSON output (one JSON object per line).
    Json,
}

/// Writer that respects output mode and stream separation.
///
/// - LLM response text goes to stdout.
/// - All diagnostics and progress go to stderr.
#[derive(Debug, Clone)]
pub struct OutputWriter {
    mode: OutputMode,
    quiet: bool,
    /// Where everything goes instead, for a command that is done inside a
    /// chat.
    kept: Option<Arc<Mutex<String>>>,
}

impl OutputWriter {
    /// Creates a new output writer with the given mode. Non-quiet by default.
    #[must_use]
    pub fn new(mode: OutputMode) -> Self {
        Self {
            mode,
            quiet: false,
            kept: None,
        }
    }

    /// A writer whose plain text is kept, and not written anywhere, for a
    /// chat that has the terminal.
    pub(super) fn keeping() -> Self {
        Self {
            kept: Some(Arc::default()),
            ..Self::new(OutputMode::Plain)
        }
    }

    /// What was written to a [keeping](Self::keeping) writer.
    pub(super) fn into_kept(self) -> String {
        let kept = self.kept.as_ref().map(|kept| kept.lock());
        let mut kept = match kept {
            Some(kept) => kept.unwrap_or_else(PoisonError::into_inner),
            None => return String::new(),
        };
        std::mem::take(&mut *kept)
    }

    /// Takes `text` where it is kept. Returns whether it is.
    fn keeps(&self, text: &str, end: &str) -> bool {
        let Some(kept) = &self.kept else {
            return false;
        };
        let mut kept = kept.lock().unwrap_or_else(PoisonError::into_inner);
        kept.push_str(text);
        kept.push_str(end);
        true
    }

    /// Returns the output mode.
    #[must_use]
    pub fn mode(&self) -> OutputMode {
        self.mode
    }

    /// Mark this writer as quiet — commands should suppress banners,
    /// spinners, and other chrome on stderr. The `error()` channel still
    /// surfaces (failures are never silent).
    #[must_use]
    pub fn with_quiet(mut self, quiet: bool) -> Self {
        self.quiet = quiet;
        self
    }

    /// Whether quiet mode is in effect.
    #[must_use]
    pub fn is_quiet(&self) -> bool {
        self.quiet
    }

    /// Returns true if stdout is a terminal.
    #[must_use]
    pub fn stdout_is_tty() -> bool {
        io::stdout().is_terminal()
    }

    /// Returns true if stdin is a terminal.
    #[must_use]
    pub fn stdin_is_tty() -> bool {
        io::stdin().is_terminal()
    }

    /// Returns true if colours should be used.
    ///
    /// Follows the convention used by `clicolor.org` + NO_COLOR:
    ///
    ///   * `CLICOLOR_FORCE=1` (or any non-`0` value) forces colours on even
    ///     when stderr isn't a TTY.
    ///   * `NO_COLOR` set (to any value) forces colours off.
    ///   * `CLICOLOR=0` forces colours off.
    ///   * Otherwise, colours are on iff stderr is a terminal.
    #[must_use]
    pub fn use_colors() -> bool {
        colors_for(io::stderr().is_terminal(), |name| std::env::var(name).ok())
    }

    /// Returns true if the pinned chat should use colours.
    ///
    /// The pinned chat draws on stdout, so it is stdout that has to be a
    /// terminal: `acton-ai chat 2>log` is still a chat on a terminal, and
    /// its answers keep their formatting. `NO_COLOR`, `CLICOLOR` and
    /// `CLICOLOR_FORCE` decide first, as for [`use_colors`](Self::use_colors),
    /// which goes on judging what is written to stderr.
    #[must_use]
    pub fn use_colors_on_stdout() -> bool {
        colors_for(io::stdout().is_terminal(), |name| std::env::var(name).ok())
    }

    /// Write a response to stdout.
    ///
    /// In JSON mode, serializes the value as a JSON line.
    /// In plain mode, writes the text directly.
    pub fn write_response(&self, text: &str) -> io::Result<()> {
        if self.keeps(text, "") {
            return Ok(());
        }
        let mut stdout = io::stdout().lock();
        match self.mode {
            OutputMode::Plain => {
                write!(stdout, "{text}")?;
                stdout.flush()
            }
            OutputMode::Json => {
                // In JSON mode, response text is part of a larger envelope
                // written via write_json
                write!(stdout, "{text}")?;
                stdout.flush()
            }
        }
    }

    /// Write a complete line to stdout (adds newline).
    pub fn write_line(&self, text: &str) -> io::Result<()> {
        if self.keeps(text, "\n") {
            return Ok(());
        }
        let mut stdout = io::stdout().lock();
        writeln!(stdout, "{text}")?;
        stdout.flush()
    }

    /// Write a JSON value to stdout as a single line.
    pub fn write_json<T: Serialize>(&self, value: &T) -> io::Result<()> {
        let json = serde_json::to_string(value)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let mut stdout = io::stdout().lock();
        writeln!(stdout, "{json}")?;
        stdout.flush()
    }

    /// Write a status/diagnostic message to stderr. On a terminal a long line
    /// is broken between words.
    pub fn status(&self, msg: &str) -> io::Result<()> {
        if self.keeps(msg, "\n") {
            return Ok(());
        }
        let mut stderr = io::stderr().lock();
        writeln!(stderr, "{}", fitted(msg, room_on(&stderr), 0))?;
        stderr.flush()
    }

    /// Write a model's answer to stdout. That it was cut off is said on
    /// stderr, since the text itself does not show it: an answer can stop
    /// at the end of a sentence too.
    pub(super) fn write_answer(&self, response: &CollectedResponse) -> io::Result<()> {
        self.write_line(&response.text)?;
        self.say_if_cut_off(response)
    }

    /// Says on stderr that an answer that is written was cut off, if it was.
    pub(super) fn say_if_cut_off(&self, response: &CollectedResponse) -> io::Result<()> {
        if response.is_truncated() && !self.is_quiet() {
            self.status(CUT_OFF)?;
        }
        Ok(())
    }

    /// Write an error message to stderr, styled with bold-red `error:` when
    /// colours are enabled.
    pub fn error(&self, msg: &str) -> io::Result<()> {
        self.error_with_hint(msg, None)
    }

    /// Write an error message followed by an optional dim-styled hint line.
    pub fn error_with_hint(&self, msg: &str, hint: Option<&str>) -> io::Result<()> {
        let mut stderr = io::stderr().lock();
        let room = room_on(&stderr);
        let msg = fitted(msg, room, "error: ".len());
        let hint = hint.map(|hint| fitted(hint, room, "  hint: ".len()));
        if Self::use_colors() {
            writeln!(stderr, "\x1b[1;31merror:\x1b[0m {msg}")?;
            if let Some(h) = hint {
                writeln!(stderr, "  \x1b[2mhint: {h}\x1b[0m")?;
            }
        } else {
            writeln!(stderr, "error: {msg}")?;
            if let Some(h) = hint {
                writeln!(stderr, "  hint: {h}")?;
            }
        }
        stderr.flush()
    }
}

/// How many columns there are to write in on `stream`. `None` when it is no
/// terminal: in a file or a pipe nothing has to fit.
pub(super) fn room_on(stream: &impl IsTerminal) -> Option<usize> {
    if !stream.is_terminal() {
        return None;
    }
    let (columns, _) = crossterm::terminal::size().ok()?;
    // Some terminals say 0 when they don't know.
    Some(usize::from(columns)).filter(|columns| *columns > 0)
}

/// `text` with every line that is wider than `room` broken between words.
/// What goes on is indented like the line it is from. The first line begins
/// `used` columns in. A word wider than a line stays whole, so that a path or
/// an address can be copied.
pub(super) fn fitted(text: &str, room: Option<usize>, used: usize) -> String {
    let Some(room) = room else {
        return text.to_string();
    };
    let mut fits = String::with_capacity(text.len());
    for (at, line) in text.split('\n').enumerate() {
        let mut taken = if at == 0 { used } else { 0 };
        if at > 0 {
            fits.push('\n');
        }
        if taken + width(line) <= room {
            fits.push_str(line);
            continue;
        }
        let indent = &line[..line.len() - line.trim_start().len()];
        let first = taken + width(indent);
        fits.push_str(indent);
        taken = first;
        // Between the words of one line everything stays as it was.
        for piece in line[indent.len()..].split_inclusive(' ') {
            let word = piece.trim_end();
            if taken + width(word) > room && taken > first {
                fits.truncate(fits.trim_end_matches(' ').len());
                fits.push('\n');
                fits.push_str(indent);
                taken = width(indent);
            }
            fits.push_str(piece);
            taken += width(piece);
        }
    }
    fits
}

/// The colour rule, for a stream that is or is not a terminal. `env` reads
/// an environment variable, so a test can answer for the environment.
fn colors_for(terminal: bool, env: impl Fn(&str) -> Option<String>) -> bool {
    if env("CLICOLOR_FORCE").is_some_and(|v| v != "0" && !v.is_empty()) {
        return true;
    }
    if env("NO_COLOR").is_some() {
        return false;
    }
    if env("CLICOLOR").as_deref() == Some("0") {
        return false;
    }
    terminal
}

#[cfg(test)]
mod fitting_tests {
    use super::fitted;

    #[test]
    fn a_long_line_is_broken_between_words() {
        let fit = |text| fitted(text, Some(20), 0);
        assert_eq!(fit("short enough"), "short enough");
        assert_eq!(
            fit("one two three four five six seven"),
            "one two three four\nfive six seven"
        );
        assert_eq!(
            fit("head:\n  one two three four five"),
            "head:\n  one two three four\n  five"
        );
        let path = "'/a/folder/with/a/long/name' stays";
        assert_eq!(fit(path), "'/a/folder/with/a/long/name'\nstays");
        assert_eq!(fitted(path, None, 0), path);
    }

    #[test]
    fn the_first_line_leaves_room_for_what_is_before_it() {
        assert_eq!(
            fitted("one two three four", Some(20), 7),
            "one two three\nfour"
        );
    }
}

#[cfg(test)]
mod color_tests {
    use super::colors_for;

    fn with(set: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |name| {
            set.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_string())
        }
    }

    /// The stream that is drawn on decides, and what the person set in the
    /// environment decides before it.
    #[test]
    fn the_stream_decides_unless_the_environment_does() {
        assert!(colors_for(true, with(&[])));
        assert!(!colors_for(false, with(&[])));
        assert!(!colors_for(true, with(&[("NO_COLOR", "1")])));
        assert!(!colors_for(true, with(&[("NO_COLOR", "")])));
        assert!(!colors_for(true, with(&[("CLICOLOR", "0")])));
        assert!(colors_for(false, with(&[("CLICOLOR_FORCE", "1")])));
        assert!(colors_for(
            false,
            with(&[("CLICOLOR_FORCE", "1"), ("NO_COLOR", "1")])
        ));
        assert!(!colors_for(false, with(&[("CLICOLOR_FORCE", "0")])));
    }
}
