//! What an agent's file says, and how to change it without losing the rest.
//!
//! The file is Markdown: settings between two `---` lines, and the agent's
//! instructions below them. A person may write it by hand, so a change made
//! through a form touches only the lines of the settings that changed.
//! Comments, blank lines and settings that are not known here stay.

use std::fmt;

use serde::{Deserialize, Serialize};
use serde_yaml::Value;

use crate::config::conversation::{ConversationSettings, Finds};
use crate::front_matter::{self, is_line, is_same_text, scalar, NoSettings, Parts};
use crate::llm::ReasoningEffort;
use crate::providers::ProviderInfo;
use crate::types::AgentFileId;

const NAME: &str = "name";
const DESCRIPTION: &str = "description";
const PROVIDER: &str = "provider";
const EFFORT: &str = "effort";
const TOOLS: &str = "tools";
/// Every setting that is known here, in the order a new file gets them.
const KNOWN: [&str; 5] = [NAME, DESCRIPTION, PROVIDER, EFFORT, TOOLS];

/// The most characters of a name, which is part of a path and is typed.
const MOST_IN_A_NAME: usize = 64;
/// The most characters of a description, which whoever picks an agent reads.
const MOST_IN_A_DESCRIPTION: usize = 1024;

/// Who an agent is, as its file says.
///
/// ```
/// use acton_ai::agents::AgentFile;
///
/// let text = "---
/// name: reviewer
/// description: Looks for faults in a change. Never edits.
/// provider: chatgpt/gpt-6-luna # the second opinion
/// tools: [read_file, grep]
/// ---
/// Name the line and the input that breaks it.
/// ";
/// let mut agent = AgentFile::parse(text, "reviewer")?;
/// assert_eq!(agent.provider.as_deref(), Some("chatgpt/gpt-6-luna"));
///
/// agent.provider = Some("local".to_string());
/// let changed = agent.written_into(text)?;
/// assert!(changed.contains("provider: local # the second opinion\n"));
/// # Ok::<(), acton_ai::agents::AgentFileError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AgentFile {
    /// What the agent is called: lowercase letters, digits and single `-`
    /// between them.
    pub name: String,
    /// What it is good at, in a line. Whoever picks an agent for a task
    /// reads it, a person or a model.
    pub description: String,
    /// The provider it works with, by its name in the configuration: a
    /// `[providers.NAME]`, or `NAME/MODEL` for a further model of one.
    /// `None` says nothing about it: a chat stays on the one it is on.
    ///
    /// It is a name and never an address, so a file that came with a
    /// repository can't say where a conversation is sent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    /// How much its model reasons. `None` leaves it to the provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<ReasoningEffort>,
    /// The tools it may use, by name. `None` for all that a chat has, and
    /// an empty list for none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<String>>,
    /// What it is told to be and do.
    #[serde(default)]
    pub instructions: String,
    /// The settings in the file that mean nothing here, by name. They stay
    /// in the file. A front end says that they have no effect, since
    /// somebody wrote them to have one.
    #[serde(skip)]
    pub unknown: Vec<String>,
}

impl AgentFile {
    /// An agent that has nothing but a name and a description yet.
    #[must_use]
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            provider: None,
            effort: None,
            tools: None,
            instructions: String::new(),
            unknown: Vec::new(),
        }
    }

    /// Reads the text of a file. `called` is the name an agent has whose
    /// file sets none: the file's own, without `.md`.
    ///
    /// # Errors
    ///
    /// Says what is wrong, and in which line when that is known.
    pub fn parse(text: &str, called: &str) -> Result<Self, AgentFileError> {
        let parts = Parts::of(text)?;
        let mut settings = parts.settings()?;
        let mut take = |name: &'static str| {
            let value = settings.remove(name).filter(|value| !value.is_null());
            (value, parts.line_of(name))
        };
        let agent = Self {
            name: match take(NAME) {
                (Some(value), line) => one_line(NAME, &value, line)?,
                (None, _) => called.to_string(),
            },
            description: match take(DESCRIPTION) {
                (Some(value), line) => one_line(DESCRIPTION, &value, line)?,
                (None, _) => {
                    return Err(AgentFileErrorKind::Missing {
                        setting: DESCRIPTION,
                    }
                    .into())
                }
            },
            provider: match take(PROVIDER) {
                (Some(value), line) => Some(one_line(PROVIDER, &value, line)?),
                (None, _) => None,
            },
            effort: match take(EFFORT) {
                (Some(value), line) => Some(effort(&value, line)?),
                (None, _) => None,
            },
            tools: match take(TOOLS) {
                (Some(value), line) => Some(tools(&value, line)?),
                (None, _) => None,
            },
            instructions: parts.instructions().to_string(),
            unknown: front_matter::names_in(&settings),
        };
        agent.check().map_err(|kind| {
            let line = kind.setting().and_then(|name| parts.line_of(name));
            AgentFileError { line, kind }
        })?;
        Ok(agent)
    }

    /// The text of a new file.
    ///
    /// # Errors
    ///
    /// When something in it can't be, such as a name with a space.
    pub fn to_text(&self) -> Result<String, AgentFileError> {
        let settings = KNOWN.map(|name| (name, self.written(name)));
        self.read_back(front_matter::new_file(settings, &self.instructions))
    }

    /// `text` with this agent in it: what a form saves over the file that it
    /// was filled from. Only the lines of settings that are different, and
    /// the instructions when they are, are written anew.
    ///
    /// # Errors
    ///
    /// When `text` is no agent's file, when something in the agent can't be,
    /// or when the settings are laid out in a way that can't be changed line
    /// by line. The person then changes the text itself.
    pub fn written_into(&self, text: &str) -> Result<String, AgentFileError> {
        // One that sets no name is called after its file, which is renamed.
        let was = Self::parse(text, &self.name)?;
        let parts = Parts::of(text)?;
        let changed = KNOWN.map(|name| (name, self.written(name)));
        let changed = changed.into_iter();
        let changed = changed.filter(|(name, now)| *now != was.written(name));
        let has_others = self.instructions.trim() != was.instructions;
        let body = has_others.then_some(self.instructions.as_str());
        self.read_back(parts.with(&KNOWN, changed, body))
    }

    /// Names this version of the agent. It is made of all that the file says
    /// and has a meaning here, so it is the same wherever the file is and
    /// changes with any of it.
    #[must_use]
    pub fn id(&self) -> AgentFileId {
        // A field that is not set is left out, so one that is added later
        // changes no id.
        let says = serde_json::to_vec(self).unwrap_or_default();
        AgentFileId::of(&says)
    }

    /// Whether it may use the tool `name`, as far as its file says.
    #[must_use]
    pub fn may_use(&self, name: &str) -> bool {
        let named = self.tools.as_ref();
        named.is_none_or(|tools| tools.iter().any(|tool| tool == name))
    }

    /// The provider it names, among `providers`, those of a runtime. `None`
    /// when it names none, and when the one it names is not there.
    ///
    /// A further model of a provider, `chatgpt/gpt-6-luna`, is described by
    /// that provider until it is [added](crate::facade::ActonAI::add_model).
    /// Whether the model takes the agent's effort is not looked at.
    #[must_use]
    pub fn provider_among(&self, providers: &[ProviderInfo]) -> Option<ProviderInfo> {
        self.provider.as_ref()?;
        let of_any_effort = Self {
            effort: None,
            ..self.clone()
        };
        let own = ConversationSettings::default().running_as(&of_any_effort, providers);
        let finds = Finds::new(providers);
        finds.answering(&own.ok()?.opens_on(&finds))
    }

    /// The system prompt of a chat that runs as this agent: the chat's own
    /// `prompt`, and then who it is and what it is told.
    #[must_use]
    pub fn after(&self, prompt: &str) -> String {
        let parts = [
            prompt.trim_end().to_string(),
            format!(
                "# Your role\n\nYou are the agent `{}`: {}",
                self.name, self.description
            ),
            self.instructions.trim().to_string(),
        ];
        let said = parts.into_iter().filter(|part| !part.is_empty());
        said.collect::<Vec<_>>().join("\n\n")
    }

    /// `text`, when it reads as this agent.
    fn read_back(&self, text: String) -> Result<String, AgentFileError> {
        self.check().map_err(AgentFileError::from)?;
        let same = Self::parse(&text, &self.name).is_ok_and(|read| {
            // A line ends as the others in the file do.
            let instructions = is_same_text(&read.instructions, &self.instructions);
            // What is not known stays, whatever the form made of it.
            let agent = Self {
                instructions: read.instructions.clone(),
                unknown: read.unknown.clone(),
                ..self.clone()
            };
            instructions && read == agent
        });
        if same {
            Ok(text)
        } else {
            Err(AgentFileErrorKind::LaidOutOtherwise.into())
        }
    }

    /// What the file says for a setting, as it is written there.
    fn written(&self, setting: &str) -> Option<String> {
        match setting {
            NAME => Some(scalar(&self.name)),
            DESCRIPTION => Some(scalar(&self.description)),
            PROVIDER => self.provider.as_deref().map(scalar),
            EFFORT => self.effort.map(|effort| scalar(effort.as_str())),
            TOOLS => self.tools.as_deref().map(front_matter::list),
            _ => None,
        }
    }

    /// Whether an agent can be so.
    fn check(&self) -> Result<(), AgentFileErrorKind> {
        let wrong = |setting, expects| Err(AgentFileErrorKind::Wrong { setting, expects });
        if !is_name(&self.name) {
            return wrong(NAME, Expects::Name);
        }
        if self.description.trim().is_empty() {
            return Err(AgentFileErrorKind::Missing {
                setting: DESCRIPTION,
            });
        }
        if self.description.chars().count() > MOST_IN_A_DESCRIPTION || !is_line(&self.description) {
            return wrong(DESCRIPTION, Expects::Line);
        }
        if let Some(provider) = &self.provider {
            if provider.trim().is_empty() || !is_line(provider) {
                return wrong(PROVIDER, Expects::Line);
            }
            if provider.contains("://") {
                return wrong(PROVIDER, Expects::Provider);
            }
        }
        let names = self.tools.iter().flatten();
        let mut names = names.filter(|tool| !is_tool(tool));
        if names.next().is_some() {
            return wrong(TOOLS, Expects::Tools);
        }
        Ok(())
    }
}

/// What a person types in the place of an agent's name for a chat that is to
/// run as none. No agent can be called that.
pub const NO_AGENT: &str = "none";

/// Whether `name` can be an agent's: what can be typed after `--agent` and
/// be a file's name everywhere, and is not [`NO_AGENT`].
#[must_use]
pub fn is_name(name: &str) -> bool {
    let parts = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit();
    name.len() <= MOST_IN_A_NAME
        && name != NO_AGENT
        && name
            .split('-')
            .all(|part| !part.is_empty() && part.chars().all(parts))
}

/// A tool's name, by the rule the providers have for one.
fn is_tool(name: &str) -> bool {
    let fits = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.');
    !name.is_empty() && name.chars().all(fits)
}

// =============================================================================
// Reading a setting
// =============================================================================

fn wrong(setting: &'static str, expects: Expects, line: Option<usize>) -> AgentFileError {
    AgentFileError {
        line,
        kind: AgentFileErrorKind::Wrong { setting, expects },
    }
}

fn one_line(
    setting: &'static str,
    value: &Value,
    line: Option<usize>,
) -> Result<String, AgentFileError> {
    front_matter::line_in(value).ok_or_else(|| wrong(setting, Expects::Line, line))
}

fn effort(value: &Value, line: Option<usize>) -> Result<ReasoningEffort, AgentFileError> {
    let level = value.as_str().and_then(|said| {
        let mut levels = ReasoningEffort::ALL.into_iter();
        levels.find(|level| level.as_str() == said.trim())
    });
    level.ok_or_else(|| wrong(EFFORT, Expects::Effort, line))
}

fn tools(value: &Value, line: Option<usize>) -> Result<Vec<String>, AgentFileError> {
    let names = front_matter::list_in(value);
    names
        .filter(|names| names.iter().all(|name| is_tool(name)))
        .ok_or_else(|| wrong(TOOLS, Expects::Tools, line))
}

// =============================================================================
// What can be wrong
// =============================================================================

/// Why a text is not an agent's file.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct AgentFileError {
    /// The line it is in, counted from 1, when that is known.
    pub line: Option<usize>,
    /// What is wrong.
    pub kind: AgentFileErrorKind,
}

/// What is wrong with an agent's file.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AgentFileErrorKind {
    /// It does not begin with a line `---`, so it has no settings.
    NoSettings,
    /// The settings do not end: there is no second line `---`.
    NotClosed,
    /// The settings can't be read as YAML.
    NotReadable {
        /// What the reader said.
        reason: String,
    },
    /// A setting has to be there.
    Missing {
        /// Which one.
        setting: &'static str,
    },
    /// A setting has a value it can't have.
    Wrong {
        /// Which one.
        setting: &'static str,
        /// What it takes.
        expects: Expects,
    },
    /// The file can be read, and its settings are laid out in a way that
    /// can't be changed one by one. The text itself can.
    LaidOutOtherwise,
}

/// What a setting takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Expects {
    /// Lowercase letters, digits and single `-` between them.
    Name,
    /// Text in one line, and not too long.
    Line,
    /// One of the [reasoning efforts](ReasoningEffort::ALL).
    Effort,
    /// The names of tools.
    Tools,
    /// The name of a provider in the configuration, and not an address.
    Provider,
}

impl AgentFileErrorKind {
    const fn setting(&self) -> Option<&'static str> {
        match self {
            Self::Missing { setting } | Self::Wrong { setting, .. } => Some(setting),
            _ => None,
        }
    }
}

impl From<AgentFileErrorKind> for AgentFileError {
    fn from(kind: AgentFileErrorKind) -> Self {
        Self { line: None, kind }
    }
}

impl From<NoSettings> for AgentFileError {
    fn from(why: NoSettings) -> Self {
        match why {
            NoSettings::NoBeginning => Self {
                line: Some(1),
                kind: AgentFileErrorKind::NoSettings,
            },
            NoSettings::NoEnd => AgentFileErrorKind::NotClosed.into(),
            NoSettings::NotReadable { line, reason } => Self {
                line,
                kind: AgentFileErrorKind::NotReadable { reason },
            },
        }
    }
}

impl fmt::Display for Expects {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Name => write!(
                f,
                "lowercase letters, digits and single hyphens between them, \
                 at most {MOST_IN_A_NAME} characters, and not `{NO_AGENT}`"
            ),
            Self::Line => f.write_str("a short text in one line"),
            Self::Effort => {
                let levels = ReasoningEffort::ALL.map(ReasoningEffort::as_str);
                write!(f, "one of {}", levels.join(", "))
            }
            Self::Tools => f.write_str("a list of tool names, such as [read_file, grep]"),
            Self::Provider => f.write_str("the name of one of your providers, not an address"),
        }
    }
}

impl fmt::Display for AgentFileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(line) = self.line {
            write!(f, "line {line}: ")?;
        }
        match &self.kind {
            AgentFileErrorKind::NoSettings => {
                f.write_str("the file has to begin with its settings, between two lines `---`")
            }
            AgentFileErrorKind::NotClosed => {
                f.write_str("the settings have no end: a second line `---` is missing")
            }
            AgentFileErrorKind::NotReadable { reason } => {
                write!(f, "the settings can't be read: {reason}")
            }
            AgentFileErrorKind::Missing { setting } => write!(f, "`{setting}` is missing"),
            AgentFileErrorKind::Wrong { setting, expects } => {
                write!(f, "`{setting}` takes {expects}")
            }
            AgentFileErrorKind::LaidOutOtherwise => f.write_str(
                "the settings are laid out in a way that can't be changed one by one: \
                 change the text itself",
            ),
        }
    }
}

impl std::error::Error for AgentFileError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::ProviderConfig;

    const REVIEWER: &str = "---
# Mine. Do not lose this line.
name: reviewer
description: \"Looks for faults: all of them\" # shown in the picker

provider: chatgpt/gpt-6-luna
color: red
tools:
  - read_file
  # no shell
  - grep

# The end.
---

Name the line.

Leave style alone.
";

    fn reviewer() -> AgentFile {
        AgentFile::parse(REVIEWER, "x").expect("it reads")
    }

    #[test]
    fn a_file_says_who_the_agent_is() {
        let agent = reviewer();
        assert_eq!(agent.name, "reviewer");
        assert_eq!(agent.description, "Looks for faults: all of them");
        assert_eq!(agent.provider.as_deref(), Some("chatgpt/gpt-6-luna"));
        assert_eq!(agent.effort, None);
        assert_eq!(agent.tools, Some(vec!["read_file".into(), "grep".into()]));
        assert_eq!(agent.instructions, "Name the line.\n\nLeave style alone.");
        assert_eq!(agent.unknown, ["color"]);
    }

    #[test]
    fn its_provider_is_looked_up_whatever_its_effort() {
        let hosted = ProviderInfo::of("chatgpt", &ProviderConfig::openai("k").with_model("gpt"));
        let there = [hosted];
        let named = |provider: Option<&str>| AgentFile {
            provider: provider.map(str::to_string),
            effort: Some(ReasoningEffort::High),
            ..AgentFile::new("reviewer", "Looks")
        };
        let found = named(Some("chatgpt/gpt-6-luna")).provider_among(&there);
        assert_eq!(
            found
                .expect("a further model of one that is there")
                .location,
            there[0].location
        );
        assert!(named(Some("chatgpt")).provider_among(&there).is_some());
        assert_eq!(named(Some("gone")).provider_among(&there), None);
        assert_eq!(named(None).provider_among(&there), None);
    }

    #[test]
    fn what_is_wrong_is_said_with_the_line_it_is_in() {
        let line = |settings: &str| {
            let text = format!("---\nname: a\ndescription: x\n{settings}\neffort: low\n---\n");
            let error = AgentFile::parse(&text, "a").expect_err("it is wrong");
            error.line
        };
        // The reader notices these three in the line after.
        assert_eq!(line("tools: [glob, grep"), Some(4));
        assert_eq!(line("tools: \"glob"), Some(4));
        assert_eq!(line("just words"), Some(4));
        assert_eq!(line("tools: a: b"), Some(4));
        assert_eq!(line("color: red\n\ttools: glob"), Some(5));
        assert_eq!(line("provider: https://models.example.com"), Some(4));
    }

    #[test]
    fn nobody_is_called_none() {
        assert!(!is_name(NO_AGENT) && is_name("none-of-it"));
        let error = AgentFile::new(NO_AGENT, "x").to_text().expect_err("no");
        assert!(error.to_string().contains("and not `none`"), "{error}");
    }

    #[test]
    fn a_file_without_a_name_is_called_after_itself() {
        let text = "---\ndescription: x\ntools: Read, Grep\n---";
        let agent = AgentFile::parse(text, "scout").expect("it reads");
        assert_eq!(agent.name, "scout");
        assert_eq!(agent.tools, Some(vec!["Read".into(), "Grep".into()]));
        assert_eq!(agent.instructions, "");
        // A form that changes something else adds no name.
        let changed = AgentFile {
            description: "y".into(),
            ..agent
        };
        let text = changed.written_into(text).expect("it is written");
        assert_eq!(text, "---\ndescription: y\ntools: Read, Grep\n---");
    }

    #[test]
    fn a_form_changes_the_lines_it_changed_and_no_other() {
        assert_eq!(reviewer().written_into(REVIEWER).as_deref(), Ok(REVIEWER));

        let mut agent = reviewer();
        agent.description = "Finds faults, all of them".into();
        agent.effort = Some(ReasoningEffort::High);
        agent.tools = Some(vec!["grep".into()]);
        let text = agent.written_into(REVIEWER).expect("it is written");
        let expected = REVIEWER
            .replace(
                "\"Looks for faults: all of them\"",
                "\"Finds faults, all of them\"",
            )
            .replace("gpt-6-luna\n", "gpt-6-luna\neffort: high\n")
            .replace(
                "tools:\n  - read_file\n  # no shell\n  - grep\n",
                "tools: [grep]\n",
            );
        assert_eq!(text, expected);

        agent.tools = None;
        agent.provider = None;
        agent.instructions = "Be brief.".into();
        let text = agent.written_into(&text).expect("it is written");
        assert!(!text.contains("tools") && !text.contains("provider"));
        assert!(text.ends_with("# The end.\n---\nBe brief.\n"), "{text}");
        assert!(text.contains("color: red\n"));
    }

    #[test]
    fn line_ends_stay_as_they_were() {
        let text = REVIEWER.replace('\n', "\r\n");
        let mut agent = AgentFile::parse(&text, "x").expect("it reads");
        assert_eq!(agent.written_into(&text).as_deref(), Ok(text.as_str()));
        agent.instructions = "One.\nTwo.".into();
        agent.effort = Some(ReasoningEffort::Low);
        let changed = agent.written_into(&text).expect("it is written");
        assert_eq!(
            changed.matches('\n').count(),
            changed.matches("\r\n").count()
        );
    }

    /// Whatever a person types in a form, the file says just that.
    #[test]
    fn what_was_written_reads_back() {
        for text in [
            "plain",
            "yes",
            "12",
            "null",
            "~",
            "a: b",
            "a #b",
            "'",
            "\"",
            "- x",
            "é",
            "[a",
            "a, b",
            "{x}",
            "back\\slash",
            "it's \"it\" # no note",
            "|",
            ">",
            "&a",
            "*a",
            "!a",
            "%",
            "@",
            "`",
        ] {
            let mut agent = AgentFile::new("a", text);
            agent.provider = Some(text.to_string());
            agent.tools = Some(vec!["no".into(), "1".into(), "-".into()]);
            let new = agent
                .to_text()
                .unwrap_or_else(|why| panic!("{text}: {why}"));
            assert_eq!(AgentFile::parse(&new, "a").as_ref(), Ok(&agent), "{new}");

            let before = AgentFile::new("a", "x # y").to_text().expect("written");
            let before = before.replace("\n---\n", " # note\n---\n");
            let over = agent.written_into(&before);
            let over = over.unwrap_or_else(|why| panic!("{text}: {why}"));
            assert!(over.contains(" # note\n"), "{over}");
        }
    }

    #[test]
    fn what_is_wrong_is_said_with_its_line() {
        let says = |text: &str| {
            AgentFile::parse(text, "a")
                .expect_err("it is refused")
                .to_string()
        };
        assert!(says("Just text.").starts_with("line 1: the file has to begin"));
        assert!(says("---\nname: a\n").contains("no end"));
        assert_eq!(says("---\nname: a\n---\n"), "`description` is missing");
        assert_eq!(
            says("---\n---\n"),
            "`description` is missing",
            "no settings at all"
        );
        assert!(says("---\n\ndescription: x\nname: Two Words\n---\n")
            .starts_with("line 4: `name` takes lowercase"));
        assert!(says("---\ndescription: x\neffort: enormous\n---\n")
            .starts_with("line 3: `effort` takes one of none, minimal"));
        assert!(says("---\ndescription: x\ntools: {a: b}\n---\n").starts_with("line 3: `tools`"));
        let broken = says("---\ndescription: x\nname: [a\n---\n");
        assert!(broken.starts_with("line "), "{broken}");
        assert!(!broken.contains(" at line "), "{broken}");
        assert!(says("---\n- a\n---\n").contains("can't be read"));
    }

    #[test]
    fn settings_laid_out_otherwise_are_left_to_the_person() {
        let text = "---\n{name: a, description: x}\n---\n";
        let mut agent = AgentFile::parse(text, "a").expect("it reads");
        assert_eq!(agent.written_into(text).as_deref(), Ok(text));
        agent.description = "y".into();
        let refused = agent.written_into(text).expect_err("it can't be done");
        assert_eq!(refused.kind, AgentFileErrorKind::LaidOutOtherwise);
        let quoted = "---\n\"description\": x\n---\n";
        assert!(agent.written_into(quoted).is_err());
    }

    #[test]
    fn a_name_can_be_typed_and_be_a_files() {
        for name in ["a", "a-b", "gpt-6-reviewer", "9"] {
            assert!(is_name(name), "{name}");
        }
        let long = "a".repeat(MOST_IN_A_NAME + 1);
        for name in [
            "", "-", "a-", "-a", "a--b", "A", "a b", "a/b", "..", "é", &long,
        ] {
            assert!(!is_name(name), "{name}");
        }
        assert!(AgentFile::new("a b", "x").to_text().is_err());
        assert!(AgentFile::new("a", "x\ny").to_text().is_err());
    }
}
