//! Text files with settings at the top: Markdown with YAML between two `---`
//! lines and free text below, as an [agent](crate::agents) and a
//! [project](crate::projects) are kept.
//!
//! A person may write one by hand, so a change made through a form touches
//! only the lines of the settings that changed. Comments, blank lines and
//! settings that nobody here knows stay.

use std::ops::Range;

use serde_yaml::{Mapping, Value};

const FENCE: &str = "---";

/// Why a text has no settings that can be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum NoSettings {
    /// It doesn't begin with a line `---`.
    NoBeginning,
    /// There is no second line `---`.
    NoEnd,
    /// They are no YAML.
    NotReadable {
        /// The line of the file, counted from 1, when that is known.
        line: Option<usize>,
        /// What the reader said.
        reason: String,
    },
}

/// The text of a new file.
pub(crate) fn new_file(
    settings: impl IntoIterator<Item = (&'static str, Option<String>)>,
    body: &str,
) -> String {
    let settings = settings.into_iter();
    let settings: String = settings
        .filter_map(|(name, value)| Some(format!("{name}: {}\n", value?)))
        .collect();
    format!("{FENCE}\n{settings}{FENCE}\n{}", ended(body, "\n"))
}

/// `body` as it stands below the settings.
fn ended(body: &str, line_end: &str) -> String {
    match body.trim() {
        "" => String::new(),
        body => format!("{}{line_end}", lines(body, line_end)),
    }
}

/// The settings nobody took, by name.
pub(crate) fn names_in(settings: &Mapping) -> Vec<String> {
    let names = settings.iter().map(|(name, _)| match name {
        Value::String(name) => name.clone(),
        other => format!("{other:?}"),
    });
    names.collect()
}

/// Whether two texts say the same, however their lines end.
pub(crate) fn is_same_text(one: &str, other: &str) -> bool {
    lines(one.trim(), "\n") == lines(other.trim(), "\n")
}

/// Names as YAML writes them in a line.
pub(crate) fn list<S: AsRef<str>>(names: &[S]) -> String {
    let names: Vec<_> = names.iter().map(|name| scalar(name.as_ref())).collect();
    format!("[{}]", names.join(", "))
}

/// A list of texts, or texts in one line with commas between them, as other
/// programs write it. `None` for anything else.
pub(crate) fn list_in(value: &Value) -> Option<Vec<String>> {
    match value {
        Value::String(names) => {
            let names = names.split(',').map(|name| name.trim().to_string());
            Some(names.collect())
        }
        Value::Sequence(names) => names
            .iter()
            .map(|name| name.as_str().map(|name| name.trim().to_string()))
            .collect(),
        _ => None,
    }
}

/// One line of text. `None` when the value is something else.
pub(crate) fn line_in(value: &Value) -> Option<String> {
    match value {
        // A folded text ends with a line break.
        Value::String(text) => Some(text.trim().to_string()),
        Value::Number(number) => Some(number.to_string()),
        _ => None,
    }
}

/// Whether `text` can stand in one line.
pub(crate) fn is_line(text: &str) -> bool {
    !text.chars().any(char::is_control)
}

/// `text` with `line_end` after every line but the last.
fn lines(text: &str, line_end: &str) -> String {
    text.lines().collect::<Vec<_>>().join(line_end)
}

/// Text as YAML writes it in a line, in quotes only where it needs them.
pub(crate) fn scalar(text: &str) -> String {
    let plain = serde_yaml::to_string(text).unwrap_or_default();
    let plain = plain.trim_end();
    // In a list, and beside a comment, these end a text without quotes.
    let is_safe = !plain.contains(['\n', ',', '[', ']', '{', '}', '#']);
    if is_safe || plain.starts_with(['"', '\'']) && !plain.contains('\n') {
        plain.to_string()
    } else {
        // JSON's strings are YAML's as well.
        serde_json::Value::from(text).to_string()
    }
}

/// The parts of a file, which joined together are the file.
pub(crate) struct Parts<'a> {
    /// The first `---` with its line end.
    pub(crate) open: &'a str,
    /// The lines between.
    pub(crate) settings: &'a str,
    /// The second `---` with its line end.
    pub(crate) close: &'a str,
    /// Everything after it.
    pub(crate) body: &'a str,
}

impl<'a> Parts<'a> {
    pub(crate) fn of(text: &'a str) -> Result<Self, NoSettings> {
        let is_fence = |line: &str| line.trim_end() == FENCE;
        let mark = text.len() - text.trim_start_matches('\u{feff}').len();
        let first = text[mark..].split_inclusive('\n').next().unwrap_or("");
        if !is_fence(first) {
            return Err(NoSettings::NoBeginning);
        }
        let start = mark + first.len();
        let mut at = start;
        for line in text[start..].split_inclusive('\n') {
            let end = at + line.len();
            if is_fence(line) {
                return Ok(Self {
                    open: &text[..start],
                    settings: &text[start..at],
                    close: &text[at..end],
                    body: &text[end..],
                });
            }
            at = end;
        }
        Err(NoSettings::NoEnd)
    }

    /// What stands below the settings.
    pub(crate) fn instructions(&self) -> &'a str {
        self.body.trim()
    }

    pub(crate) fn settings(&self) -> Result<Mapping, NoSettings> {
        let read: Result<Option<Mapping>, _> = serde_yaml::from_str(self.settings);
        read.map(Option::unwrap_or_default).map_err(|error| {
            // The first line of the settings is the second of the file.
            let reason = error.to_string();
            let line = error.location().map(|at| at.line());
            let line = opened_in(&reason).or(line).map(|line| line + 1);
            // It counts from where the settings begin, which nobody sees.
            let reason = reason.split(" at line ").next().unwrap_or("").to_string();
            NoSettings::NotReadable { line, reason }
        })
    }

    /// Which line of the file sets `name`, counted from 1.
    pub(crate) fn line_of(&self, name: &str) -> Option<usize> {
        let block = Self::block_in(self.settings, name)?;
        Some(self.settings[..block.start].lines().count() + 2)
    }

    /// The file with each of `changed` in its settings, or taken out where
    /// there is no value, and with `body` when that is another. No other
    /// line is touched. `known` are the settings in the order of a new file.
    pub(crate) fn with(
        &self,
        known: &[&str],
        changed: impl IntoIterator<Item = (&'static str, Option<String>)>,
        body: Option<&str>,
    ) -> String {
        let line_end = match self.open.ends_with("\r\n") {
            true => "\r\n",
            false => "\n",
        };
        let mut settings = self.settings.to_string();
        for (name, value) in changed {
            set(&mut settings, known, name, value.as_deref(), line_end);
        }
        let body = body.map_or_else(|| self.body.to_string(), |body| ended(body, line_end));
        format!("{}{settings}{}{body}", self.open, self.close)
    }

    /// The lines that set `name`: the one it is in, and those that go on
    /// with its value.
    fn block_in(settings: &str, name: &str) -> Option<Range<usize>> {
        let mut at = 0;
        let mut found: Option<Range<usize>> = None;
        for line in settings.split_inclusive('\n') {
            let end = at + line.len();
            match &mut found {
                None => {
                    let rest = line.strip_prefix(name).map(str::trim_start);
                    if rest.is_some_and(|rest| rest.starts_with(':')) {
                        found = Some(at..end);
                    }
                }
                // A list may stand as far out as the name of its setting.
                Some(block) if line.starts_with([' ', '\t']) || line.starts_with("- ") => {
                    block.end = end;
                }
                // What comes after a blank line or a comment may still
                // belong to the value, and they do then too.
                Some(_) if line.trim().is_empty() || line.starts_with('#') => {}
                Some(_) => break,
            }
            at = end;
        }
        found
    }
}

/// The line in which something was opened that has no end, such as a list
/// without its `]`. The reader notices that further down, and says both.
fn opened_in(reason: &str) -> Option<usize> {
    let (what, opened) = reason.split_once(", while ")?;
    // Anything else is wrong where it was noticed.
    let (_, at) = opened.rsplit_once(" at line ")?;
    let number = at.split_whitespace().next()?;
    what.contains("expected").then(|| number.parse().ok())?
}

/// Writes `value` for `name` in the lines `settings`, or takes the setting
/// out.
fn set(settings: &mut String, known: &[&str], name: &str, value: Option<&str>, line_end: &str) {
    let block = Parts::block_in(settings, name);
    let line = |note: &str| match value {
        Some(value) => format!("{name}: {value}{note}{line_end}"),
        None => String::new(),
    };
    match block {
        Some(block) => {
            let was = &settings[block.clone()];
            let note = if was.trim_end().contains('\n') {
                ""
            } else {
                note_in(was)
            };
            let line = line(note);
            settings.replace_range(block, &line);
        }
        None => {
            // After the settings that come before it in a new file.
            let before = known.iter().take_while(|known| **known != name);
            let after = before
                .filter_map(|known| Parts::block_in(settings, known))
                .map(|block| block.end)
                .max();
            settings.insert_str(after.unwrap_or(0), &line(""));
        }
    }
}

/// The comment at the end of a line, with the space before it.
fn note_in(line: &str) -> &str {
    let line = line.trim_end();
    let mut quote = None;
    let mut before = None;
    for (at, c) in line.char_indices() {
        match (quote, c) {
            (None, '#') if before.is_some_and(char::is_whitespace) => {
                return &line[line[..at].trim_end().len()..];
            }
            // A quote opens a text only where the text begins.
            (None, '"' | '\'') if before.is_none_or(|b| b.is_whitespace() || b == '[') => {
                quote = Some(c);
            }
            (Some(open), _) if c == open && before != Some('\\') => quote = None,
            _ => {}
        }
        before = Some(c);
    }
    ""
}
