//! What a question is sent with, besides the conversation before it.

use std::fmt;

use crate::agents::RanAs;
use crate::agreements::FileShown;
use crate::instructions::FILE_HEADING;
use crate::llm::SamplingParams;
use crate::memory::facts::PROMPT_FACTS_HEADER;
use crate::prompt::today::without_date;

/// What a question is sent with, besides the conversation before it.
///
/// An open chat says it of its next question: see
/// [`NextIsSentWith`](crate::session::next::NextIsSentWith). A program
/// without one makes it itself.
#[derive(Clone, PartialEq)]
#[non_exhaustive]
pub struct SentWith {
    /// The provider, by its name in the runtime.
    pub provider: String,
    /// The sampling settings, those of the provider's configuration among
    /// them.
    pub sampling: SamplingParams,
    /// The most tool rounds an answer may take.
    pub max_tool_rounds: usize,
    /// The whole system message. `None` when there is none.
    pub system: Option<String>,
    /// What the system message is made of, in order. Together the parts have
    /// all of it but the empty lines between them.
    pub parts: Vec<PromptPart>,
    /// The agent it runs as, if any.
    pub agent: Option<RanAs>,
    /// The instruction files that are not in it because the person is yet to
    /// be asked about them.
    pub waiting: Vec<FileShown>,
}

/// A part of a system message.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct PromptPart {
    /// Whose it is.
    pub from: PromptFrom,
    /// The text.
    pub text: String,
}

/// Whose a part of a system message is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PromptFrom {
    /// The chat's own prompt.
    Prompt,
    /// Instruction files, such as `AGENTS.md`.
    Instructions,
    /// Facts from the project's memory.
    Memory,
    /// The line with the day's date.
    Date,
}

// The prompt and the extra request fields are the person's, and nobody who
// prints this for a log means to print those.
impl fmt::Debug for SentWith {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SentWith")
            .field("provider", &self.provider)
            .field("max_tool_rounds", &self.max_tool_rounds)
            .field("has_system", &self.system.is_some())
            .field("waiting", &self.waiting.len())
            .finish_non_exhaustive()
    }
}

impl SentWith {
    /// A question put to `provider` with these settings and no prompt.
    #[must_use]
    pub fn new(
        provider: impl Into<String>,
        sampling: SamplingParams,
        max_tool_rounds: usize,
    ) -> Self {
        Self {
            provider: provider.into(),
            sampling,
            max_tool_rounds,
            system: None,
            parts: Vec::new(),
            agent: None,
            waiting: Vec::new(),
        }
    }

    /// The same with the whole system message `system`, date and all. What
    /// this library wrote in it of instruction files and memory is told
    /// apart by its headings.
    #[must_use]
    pub fn with_system(self, system: impl Into<String>) -> Self {
        let system = system.into();
        let (given, facts) = by_heading(&system);
        let (given, facts) = (given.to_string(), facts.to_string());
        self.with_system_of(system, &given, &facts)
    }

    /// The text of the part that is `from`, or nothing.
    pub(super) fn part(&self, from: PromptFrom) -> &str {
        let part = self.parts.iter().find(|part| part.from == from);
        part.map_or("", |part| &part.text)
    }

    /// The same with `system`, which ends with these instructions and then
    /// these facts, and perhaps the date.
    pub(crate) fn with_system_of(mut self, system: String, given: &str, facts: &str) -> Self {
        let undated = without_date(&system);
        let date = system[undated.len()..].trim();
        let (rest, facts) = split_end(undated, facts);
        let (own, given) = split_end(rest, given);
        self.parts = [
            (PromptFrom::Prompt, own.trim_end()),
            (PromptFrom::Instructions, given),
            (PromptFrom::Memory, facts),
            (PromptFrom::Date, date),
        ]
        .into_iter()
        .filter(|(_, text)| !text.is_empty())
        .map(|(from, text)| PromptPart {
            from,
            text: text.to_string(),
        })
        .collect();
        self.system = Some(system);
        self
    }
}

/// The instructions and the facts in a system message, found by the
/// headings they are written under.
pub(super) fn by_heading(system: &str) -> (&str, &str) {
    let undated = without_date(system);
    let (rest, facts) = match paragraph(undated, PROMPT_FACTS_HEADER, |text, of| text.rfind(of)) {
        Some(at) => undated.split_at(at),
        None => (undated, ""),
    };
    let rest = rest.trim_end();
    let given =
        paragraph(rest, FILE_HEADING, |text, of| text.find(of)).map_or("", |at| &rest[at..]);
    (given, facts)
}

/// Where a paragraph of `text` begins with `heading`, as `find` looks for it.
fn paragraph(text: &str, heading: &str, find: fn(&str, &str) -> Option<usize>) -> Option<usize> {
    if let Some(at) = find(text, &format!("\n\n{heading}")) {
        return Some(at + 2);
    }
    text.starts_with(heading).then_some(0)
}

/// `text` without `end`, and that end. The whole text when it has another.
fn split_end<'a>(text: &'a str, end: &str) -> (&'a str, &'a str) {
    let text = text.trim_end();
    match text.strip_suffix(end.trim_end()) {
        Some(before) => (before.trim_end(), &text[before.len()..]),
        None => (text, ""),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parts(system: &str, given: &str, facts: &str) -> Vec<(PromptFrom, String)> {
        let sent = SentWith::new("local", SamplingParams::default(), 10);
        let sent = sent.with_system_of(system.to_string(), given, facts);
        assert_eq!(sent.system.as_deref(), Some(system));
        let parts = sent.parts.into_iter();
        parts.map(|part| (part.from, part.text)).collect()
    }

    #[test]
    fn a_system_message_comes_apart_where_it_was_put_together() {
        use PromptFrom::{Date, Instructions, Memory, Prompt};
        let date = "Today's date is Sunday, 2026-12-27. Your training data ends before.";
        let whole = format!("Be brief.\n\nUse tabs.\n\n- a fact\n\n{date}");
        assert_eq!(
            parts(&whole, "Use tabs.\n", "- a fact"),
            [
                (Prompt, "Be brief.".to_string()),
                (Instructions, "Use tabs.".to_string()),
                (Memory, "- a fact".to_string()),
                (Date, date.to_string()),
            ]
        );
        assert_eq!(parts(date, "", ""), [(Date, date.to_string())]);
        assert_eq!(
            parts("Be brief.", "", ""),
            [(Prompt, "Be brief.".to_string())]
        );
        assert_eq!(
            parts("Use tabs.", "Use tabs.", ""),
            [(Instructions, "Use tabs.".to_string())]
        );
    }
}
