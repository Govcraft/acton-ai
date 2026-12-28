//! What a held change means, in words a person reads without knowing the
//! configuration file.
//!
//! Every key of [`CLASSES`](crate::config::project_config::CLASSES) whose
//! change can loosen something by itself has a row here, which a test
//! checks. Whether it does loosen is decided in
//! [`loosening`](crate::config::loosening).

use crate::config::list::{exact_dollars, grouped, number, price_shown, price_typed};

/// What is said about a change to one key. `{0}` and `{1}` stand for the
/// names the file chose, such as a provider's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Says {
    /// A whole sentence.
    This(&'static str),
    /// A sentence up to the entries that a list gains or loses.
    Entries(&'static str),
    /// A limit: what it is called, what it counts, and what it means that
    /// it is taken away.
    Limit(&'static str, Unit, &'static str),
}

/// What a limit counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Unit {
    Dollars,
    Tokens,
    Milliseconds,
    Megabytes,
    Times,
}

use Says::{Entries, Limit, This};
use Unit::{Dollars, Megabytes, Milliseconds, Times, Tokens};

/// What is said for each key. `*` stands for a name the file chose.
const WORDS: &[(&str, Says)] = &[
    (
        "audit.durability",
        This("How carefully the audit record is written to disk changes."),
    ),
    (
        "audit.enabled",
        This("The audit record is switched off, so tool calls are no longer written down."),
    ),
    (
        "audit.path",
        This("Where the audit record is written changes."),
    ),
    (
        "audit.redact_patterns",
        Entries("The audit record no longer hides values under these names:"),
    ),
    (
        "budget.allow_unpriced",
        This("A provider without prices may be used, and no cap in dollars counts what it costs."),
    ),
    (
        "budget.chatgpt_tokens",
        Limit(
            "The token cap on the ChatGPT sign-in",
            Tokens,
            "is taken away, so it no longer stops the providers that use your plan.",
        ),
    ),
    (
        "budget.ledger",
        This(
            "Where spending is written down changes, so what was spent before may no longer \
             count toward a cap.",
        ),
    ),
    (
        "budget.provider_tokens.*",
        Limit(
            "The token cap on {0}",
            Tokens,
            "is taken away, so no number of tokens stops a run there.",
        ),
    ),
    (
        "budget.providers.*",
        Limit(
            "The spend cap on {0}",
            Dollars,
            "is taken away, so it no longer stops a run there.",
        ),
    ),
    (
        "budget.total_usd",
        Limit(
            "The spend cap",
            Dollars,
            "is taken away, so no amount stops a run.",
        ),
    ),
    (
        "introspection.enabled",
        This(
            "A control socket is opened, through which other programs on this machine can \
             watch runs, pause them and resume them.",
        ),
    ),
    (
        "introspection.socket_mode",
        This("Which accounts on this machine can use the control socket changes."),
    ),
    (
        "introspection.socket_path",
        This("Where the control socket is opened changes."),
    ),
    (
        "jobs.*.tools",
        Entries("The job {0} may also use these tools without asking:"),
    ),
    (
        "mcp_servers.*.args",
        This("The program of the MCP server {0} is started with other arguments."),
    ),
    (
        "mcp_servers.*.auth_token_env",
        This("Another environment variable is sent to the MCP server {0} as its key."),
    ),
    (
        "mcp_servers.*.command",
        This("The MCP server {0} starts a program that it did not start before."),
    ),
    (
        "mcp_servers.*.cwd",
        This("The program of the MCP server {0} is started in another folder."),
    ),
    (
        "mcp_servers.*.enabled_tools",
        This("Which tools of the MCP server {0} the model can use changes."),
    ),
    (
        "mcp_servers.*.env.*",
        This("The program of the MCP server {0} is given another value for {1}."),
    ),
    (
        "mcp_servers.*.events.*.arguments.*",
        This("What the MCP server {0} is given as {2} for the events {1} changes."),
    ),
    (
        "mcp_servers.*.events.*.cursor_file",
        This(
            "The file that keeps how far the events {1} of the MCP server {0} were read \
             changes.",
        ),
    ),
    (
        "mcp_servers.*.events.*.mode",
        This("The way the events {1} of the MCP server {0} are received changes."),
    ),
    (
        "mcp_servers.*.events.*.name",
        This("Which events of the MCP server {0} are received as {1} changes."),
    ),
    (
        "mcp_servers.*.events.*.webhook.listen",
        This(
            "The address at which this machine listens for the events {1} of the MCP server \
             {0} changes.",
        ),
    ),
    (
        "mcp_servers.*.events.*.webhook.url",
        This("The address to which the MCP server {0} sends the events {1} changes."),
    ),
    (
        "mcp_servers.*.inherit_env",
        Entries("The program of the MCP server {0} also gets these environment variables:"),
    ),
    (
        "mcp_servers.*.url",
        This("The MCP server {0} is reached at an address that was not used for it before."),
    ),
    (
        "providers.*.api_key_env",
        This("Another environment variable is sent to the provider {0} as its key."),
    ),
    (
        "providers.*.api_key_file",
        This("What another file holds is sent to the provider {0} as its key."),
    ),
    (
        "sandbox.enabled",
        This(
            "The sandbox is switched off, so a command can reach every file and variable that \
             you can.",
        ),
    ),
    (
        "sandbox.env_allowlist",
        Entries("Commands in the sandbox also get these environment variables:"),
    ),
    (
        "sandbox.hardening",
        This("How strictly the sandbox holds a command back changes."),
    ),
    (
        "sandbox.limits.max_execution_ms",
        Limit(
            "The time a command in the sandbox may take",
            Milliseconds,
            "is no longer set, so the built-in limit holds.",
        ),
    ),
    (
        "sandbox.limits.max_memory_mb",
        Limit(
            "The memory a command in the sandbox may use",
            Megabytes,
            "is no longer set, so the built-in limit holds.",
        ),
    ),
    (
        "sandbox.paths.read_exec",
        Entries("Commands in the sandbox may also read and run what is in:"),
    ),
    (
        "sandbox.paths.read_write",
        Entries("Commands in the sandbox may also read and change what is in:"),
    ),
    (
        "skills.folders",
        This("The chat also reads the skill folders ~/.agents/skills and .agents/skills."),
    ),
    (
        "telemetry.headers.*",
        This("What is sent as {0} with the record of each run changes."),
    ),
    (
        "telemetry.otlp_endpoint",
        This("A record of each run is sent to an address that did not get it before."),
    ),
    (
        "tool_policy.allow",
        This("Which tools may run without asking you changes."),
    ),
    (
        "tool_policy.deny",
        Entries("These tools are no longer refused:"),
    ),
    (
        "tool_policy.per_turn_caps.*",
        Limit(
            "How often {0} may be used in one turn",
            Times,
            "is no longer limited.",
        ),
    ),
    (
        "web_search.api_key_env",
        This("Another environment variable is sent to the search service as its key."),
    ),
    (
        "web_search.base_url",
        This("What is searched for is sent to another address."),
    ),
    (
        "web_search.latest_release",
        This("The model can ask GitHub for a project's latest release without asking you."),
    ),
    (
        "web_search.provider",
        This("What is searched for is sent to another service."),
    ),
];

/// What is said about a change to `key`, with the names in it filled in.
pub(crate) struct Words {
    says: Says,
    names: Vec<String>,
}

impl Words {
    /// The words for `key`. A key that has none is one this version does
    /// not know, and is called by its name in the file.
    pub(crate) fn of(key: &[String]) -> Self {
        // A key inside a value that is a table of its own is spoken of as
        // that value is.
        let found = (1..=key.len()).rev().find_map(|length| {
            WORDS
                .iter()
                .find_map(|(pattern, says)| Some((*says, names_in(pattern, &key[..length])?)))
        });
        let (says, names) =
            found.unwrap_or_else(|| (This("The setting {0} changes."), vec![key.join(".")]));
        Self { says, names }
    }

    /// The sentence for a change that is told whole.
    pub(crate) fn changed(&self) -> String {
        match self.says {
            This(sentence) => self.filled(sentence),
            Entries(before) => self.filled(before.trim_end_matches(':')) + " others.",
            Limit(what, _, _) => self.filled(what) + " changes.",
        }
    }

    /// The sentence for the entries a list gains or loses.
    pub(crate) fn entries(&self, entries: &[&String]) -> String {
        let entries: Vec<String> = entries.iter().map(|one| told(one)).collect();
        match self.says {
            Entries(before) => format!("{} {}.", self.filled(before), entries.join(", ")),
            _ => self.changed(),
        }
    }

    /// The sentence for a limit that goes up.
    pub(crate) fn raised(&self, from: f64, to: f64) -> String {
        match self.says {
            Limit(what, unit, _) => format!(
                "{} goes up from {} to {}.",
                self.filled(what),
                unit.shown(from),
                unit.shown(to)
            ),
            _ => self.changed(),
        }
    }

    /// The sentence for a limit that is taken away.
    pub(crate) fn unlimited(&self) -> String {
        match self.says {
            Limit(what, _, gone) => format!("{} {gone}", self.filled(what)),
            _ => self.changed(),
        }
    }

    /// `text` with the names in their places, each filled in once, so a
    /// name that looks like a place is left as it is.
    fn filled(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut rest = text;
        while let Some(at) = rest.find('{') {
            out.push_str(&rest[..at]);
            let place = rest.as_bytes()[at + 1];
            let name = self.names.get(usize::from(place.wrapping_sub(b'0')));
            out.push_str(&name.map(|name| told(name)).unwrap_or_default());
            rest = &rest[at + 3..];
        }
        out.push_str(rest);
        out
    }
}

/// The word and the sentence for a price of the provider `name` that goes
/// down, or is taken away, while a cap in dollars counts what it uses.
/// The amounts are for input and output; where neither is lower, it is
/// the price of cached input that is.
pub(crate) fn price_down(name: &str, old: (f64, f64), new: Option<(f64, f64)>) -> (String, String) {
    let name = told(name);
    let Some(new) = new else {
        return (
            "none".to_string(),
            format!(
                "The price of {name} is taken away, so what is used there no longer counts \
                 toward a cap in dollars."
            ),
        );
    };
    let less = "so the same use counts for less against a cap in dollars.";
    let said = if new.0 < old.0 || new.1 < old.1 {
        format!(
            "The price of {name} goes from {} to {}, {less}",
            price_shown(old.0, old.1),
            price_shown(new.0, new.1)
        )
    } else {
        format!("The price of cached input on {name} goes down, {less}")
    };
    (price_typed(new.0, new.1), said)
}

/// A name from the file as a sentence shows it. One that holds more than
/// letters, digits and what a path is written with stands in quotation
/// marks, so that it cannot be read as part of the sentence, and what a
/// screen would not draw is shown as the approval question shows it.
pub(crate) fn told(name: &str) -> String {
    let plain = |c: char| c.is_alphanumeric() || "/\\~.-_*:@+$".contains(c);
    if !name.is_empty() && name.chars().all(plain) {
        return name.to_string();
    }
    let seen = crate::approval::make_safe(name)
        .replace('\n', "\u{FFFD}")
        .replace('"', "\\\"");
    format!("\"{seen}\"")
}

/// The names `key` has where `pattern` has a `*`, when it fits.
fn names_in(pattern: &str, key: &[String]) -> Option<Vec<String>> {
    let parts: Vec<&str> = pattern.split('.').collect();
    if parts.len() != key.len() {
        return None;
    }
    let mut names = Vec::new();
    for (part, given) in parts.into_iter().zip(key) {
        if part == "*" {
            names.push(given.clone());
        } else if part != given {
            return None;
        }
    }
    Some(names)
}

impl Unit {
    fn shown(self, amount: f64) -> String {
        // A limit is a whole number, except in dollars and seconds.
        let whole = || grouped(amount.max(0.0) as u64);
        match self {
            Self::Dollars => exact_dollars(amount),
            Self::Tokens => format!("{} tokens", whole()),
            Self::Milliseconds => format!("{} seconds", number(amount / 1000.0)),
            Self::Megabytes => format!("{} MB", whole()),
            Self::Times => format!("{} times", whole()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::project_config::{Looser, CLASSES};

    fn key(name: &str) -> Vec<String> {
        name.split('.').map(str::to_string).collect()
    }

    /// Every key whose change can loosen something by itself has words of
    /// the kind its change is told with, and no other key has any.
    #[test]
    fn every_change_that_is_held_has_its_words() {
        for (pattern, _, looser) in CLASSES {
            let row = WORDS.iter().find(|(name, _)| name == pattern);
            let fits = match looser {
                // Where a conversation goes, the approval mode and a price
                // are told by what the values are.
                Looser::Never | Looser::Sent | Looser::Approval | Looser::Cheaper => row.is_none(),
                Looser::Any | Looser::Given | Looser::Off | Looser::On => {
                    matches!(row, Some((_, This(_))))
                }
                Looser::Raised => matches!(row, Some((_, Limit(..)))),
                Looser::Grown | Looser::Shrunk => matches!(row, Some((_, Entries(_)))),
            };
            assert!(fits, "{pattern} is {looser:?}: {row:?}");
        }
        for (name, _) in WORDS {
            assert!(
                CLASSES.iter().any(|(pattern, _, _)| pattern == name),
                "{name} is no key"
            );
        }
    }

    /// No sentence shows a key, a mark around a name or a place left open.
    #[test]
    fn a_sentence_names_things_and_shows_no_key() {
        for (pattern, says) in WORDS {
            let mut count = 0;
            let given: Vec<String> = pattern
                .split('.')
                .map(|part| {
                    if part == "*" {
                        count += 1;
                        format!("name{count}")
                    } else {
                        part.to_string()
                    }
                })
                .collect();
            let words = Words::of(&given);
            let entry = "entry".to_string();
            let sentences = match says {
                This(_) => vec![words.changed()],
                Entries(_) => vec![words.entries(&[&entry])],
                Limit(..) => vec![words.raised(1.0, 2.0), words.unlimited()],
            };
            for said in sentences {
                assert!(said.ends_with('.'), "{said}");
                for mark in ['`', '_', '{', '}'] {
                    assert!(!said.contains(mark), "{said}");
                }
                for number in 1..=count {
                    assert!(said.contains(&format!("name{number}")), "{said}");
                }
            }
        }
    }

    #[test]
    fn a_limit_is_told_in_what_it_counts() {
        let said = |name: &str, from: f64, to: f64| Words::of(&key(name)).raised(from, to);
        assert_eq!(
            said("budget.total_usd", 0.2, 2.5),
            "The spend cap goes up from $0.20 to $2.50."
        );
        assert_eq!(
            said("budget.total_usd", 0.001, 0.002),
            "The spend cap goes up from $0.001 to $0.002."
        );
        assert_eq!(
            said("budget.provider_tokens.local", 100_000.0, 2_000_000.0),
            "The token cap on local goes up from 100,000 tokens to 2,000,000 tokens."
        );
        assert_eq!(
            said("budget.chatgpt_tokens", 100_000.0, 2_000_000.0),
            "The token cap on the ChatGPT sign-in goes up from 100,000 tokens to 2,000,000 \
             tokens."
        );
        assert_eq!(
            said("sandbox.limits.max_execution_ms", 30_000.0, 90_500.0),
            "The time a command in the sandbox may take goes up from 30 seconds to 90.5 seconds."
        );
        assert_eq!(
            said("tool_policy.per_turn_caps.bash", 5.0, 20.0),
            "How often bash may be used in one turn goes up from 5 times to 20 times."
        );
    }

    #[test]
    fn a_name_that_could_be_read_as_the_sentence_is_marked() {
        for plain in ["~/.cache/uv", "C:\\work", "mcp__docs__*", "PATH", "größe"] {
            assert_eq!(told(plain), plain);
        }
        assert_eq!(told("My files, old"), "\"My files, old\"");
        assert_eq!(told("a\" and \"b"), "\"a\\\" and \\\"b\"");
        assert_eq!(told("x\u{202E}y\nz"), "\"x\u{FFFD}y\u{FFFD}z\"");
        assert_eq!(told(""), "\"\"");
        let (one, other) = ("~/a, b".to_string(), "~/c".to_string());
        assert_eq!(
            Words::of(&key("sandbox.paths.read_write")).entries(&[&one, &other]),
            "Commands in the sandbox may also read and change what is in: \"~/a, b\", ~/c."
        );
        let odd = ["budget", "providers", "is off. Nothing"].map(str::to_string);
        assert!(Words::of(&odd)
            .unlimited()
            .starts_with("The spend cap on \"is off. Nothing\" is taken away"));
    }

    #[test]
    fn a_name_that_looks_like_a_place_is_left_as_it_is() {
        let odd = vec![
            "mcp_servers".to_string(),
            "{1}".to_string(),
            "env".to_string(),
            "HOME".to_string(),
        ];
        assert_eq!(
            Words::of(&odd).changed(),
            "The program of the MCP server \"{1}\" is given another value for HOME."
        );
        assert_eq!(
            Words::of(&key("later.unknown")).changed(),
            "The setting later.unknown changes."
        );
    }
}
