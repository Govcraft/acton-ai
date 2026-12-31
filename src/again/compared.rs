//! What sets the two sets of runs of a compared plan apart.

use std::collections::BTreeSet;
use std::fmt;

use serde_json::Value;

use super::launch::Side;
use super::sent::by_heading;
use super::{PromptFrom, SentWith};
use crate::agents::RanAs;
use crate::config::scrub::scrub_extra_body;
use crate::llm::{ReasoningEffort, SamplingParams};
use crate::prompt::today::without_date;
use crate::providers::ProviderLocation;
use crate::secrets::Secrets;

/// The second set of runs of a plan, which are sent the turn as a chat is
/// set now. The rest of [`RunPlan`](super::RunPlan) is of the first set,
/// which is sent it as it is recorded, or of both.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Compared {
    /// What the second set is sent otherwise than the first. Never empty.
    pub differs: Vec<Difference>,
    /// The provider the second set asks. Nothing stands in for it.
    pub provider: String,
    /// Its model.
    pub model: String,
    /// Where the second set is sent.
    pub location: ProviderLocation,
    /// Whether that provider has a price for its tokens.
    pub priced: bool,
    /// What the turn's own tokens would cost there, in millionths of a
    /// dollar. It is a guess at what one run costs, since models count
    /// tokens differently. `None` without a price.
    pub cost_microusd: Option<u64>,
}

impl Compared {
    /// Whether the second set reasons with more effort than the first, so
    /// that its runs can take much longer.
    ///
    /// Where a set names no effort its service decides, and that counts as
    /// medium.
    #[must_use]
    pub fn raises_effort(&self) -> bool {
        let level = |name: &Option<String>| match name {
            Some(name) => ReasoningEffort::from_name(name),
            None => Some(ReasoningEffort::Medium),
        };
        self.differs.iter().any(|difference| match difference {
            Difference::Setting { name, from, to } if name == "reasoning_effort" => {
                matches!((level(from), level(to)), (Some(from), Some(to)) if from < to)
            }
            _ => false,
        })
    }
}

/// One thing that the two sets of runs are sent differently.
///
/// The keys and tokens the runtime knows are taken out of every text.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Difference {
    /// Another agent, or none, by name. What it says and sets is among the
    /// others, and it is never the only one: a name alone sends nothing.
    Agent {
        /// Of the runs as recorded.
        from: Option<String>,
        /// Of the runs as set now.
        to: Option<String>,
    },
    /// Another provider, by its name in the runtime.
    Provider {
        /// Of the runs as recorded.
        from: String,
        /// Of the runs as set now.
        to: String,
    },
    /// Another model.
    Model {
        /// Of the runs as recorded.
        from: String,
        /// Of the runs as set now.
        to: String,
    },
    /// Another text in a part of the system message, the date among them.
    Prompt(PromptChange),
    /// Another sampling setting, such as `reasoning_effort` or
    /// `temperature`, by the name it has in the configuration.
    Setting {
        /// Which.
        name: String,
        /// Its value in the runs as recorded. `None` where it is not sent.
        from: Option<String>,
        /// Its value in the runs as set now.
        to: Option<String>,
    },
    /// Another limit on tool rounds.
    ToolRounds {
        /// Of the runs as recorded.
        from: usize,
        /// Of the runs as set now.
        to: usize,
    },
}

/// A part of the system message that is not what it was.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct PromptChange {
    /// Which part.
    pub part: PromptFrom,
    /// Its text as recorded. Empty when there was none.
    pub from: String,
    /// Its text as set now. Empty when there is none.
    pub to: String,
}

// Whoever prints a plan for a log doesn't mean to print the prompt.
impl fmt::Debug for PromptChange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PromptChange")
            .field("part", &self.part)
            .field("from_bytes", &self.from.len())
            .field("to_bytes", &self.to.len())
            .finish()
    }
}

/// How the runs as `now` differ from those as `recorded`, which is `next`
/// put to the provider of `now`. Everything of `recorded` is on record.
pub(super) fn differences(
    recorded: &Side,
    now: &Side,
    next: &SentWith,
    secrets: &Secrets,
) -> Vec<Difference> {
    let clean = |text: &str| {
        let cleaned = secrets.taken_out_of(text);
        cleaned.unwrap_or_else(|| text.to_string())
    };
    let mut differs = Vec::new();
    let (was, is) = (&recorded.provider, &now.provider);
    if was.name != is.name {
        differs.push(Difference::Provider {
            from: was.name.clone(),
            to: is.name.clone(),
        });
    }
    if was.model != is.model {
        differs.push(Difference::Model {
            from: was.model.clone(),
            to: is.model.clone(),
        });
    }
    let system = recorded.sent.system.as_deref().unwrap_or_default();
    differs.extend(prompt_changes(system, next, &clean));
    let sampling = recorded.sent.sampling.clone().unwrap_or_default();
    differs.extend(settings(&sampling, &next.sampling, &clean));
    if let Some(from) = recorded.sent.max_rounds {
        let to = next.max_tool_rounds;
        if from != to {
            differs.push(Difference::ToolRounds { from, to });
        }
    }
    let name = |agent: &Option<RanAs>| agent.as_ref().map(|agent| agent.name.clone());
    let (from, to) = (name(&recorded.sent.agent), name(&next.agent));
    if from != to && !differs.is_empty() {
        differs.insert(0, Difference::Agent { from, to });
    }
    differs
}

/// The parts that the recorded message `system` has otherwise than `next`.
/// Its record had the keys taken out, so they are out of both before the
/// two are compared.
fn prompt_changes(
    system: &str,
    next: &SentWith,
    clean: &impl Fn(&str) -> String,
) -> Vec<Difference> {
    use PromptFrom::{Date, Instructions, Memory, Prompt};
    let part = |from| clean(next.part(from));
    let system = clean(system);
    let (given, facts) = by_heading(&system);
    // A part that is there word for word is that part, whatever it says. The
    // headings only find one that changed.
    let undated = without_date(&system).trim_end();
    let as_now = |rest: &str, now: &str| !now.is_empty() && rest.ends_with(now);
    let memory = part(Memory);
    let facts = if as_now(undated, &memory) {
        &memory
    } else {
        facts
    };
    let rest = undated.strip_suffix(facts).unwrap_or(undated).trim_end();
    let files = part(Instructions);
    let given = if as_now(rest, &files) {
        &files
    } else if rest == part(Prompt) {
        ""
    } else {
        given
    };
    let was = SentWith::new("", SamplingParams::default(), 0);
    let was = was.with_system_of(system.clone(), given, facts);
    [Prompt, Instructions, Memory, Date]
        .into_iter()
        .map(|from| PromptChange {
            part: from,
            from: was.part(from).to_string(),
            to: part(from),
        })
        .filter(|change| change.from != change.to)
        .map(Difference::Prompt)
        .collect()
}

/// The sampling settings that are not the same, by name.
fn settings(
    was: &SamplingParams,
    is: &SamplingParams,
    clean: &impl Fn(&str) -> String,
) -> Vec<Difference> {
    let read = |params: &SamplingParams| {
        let mut shown = params.clone();
        // An application can put a key of its own among these.
        shown.extra_body = scrub_extra_body(&params.extra_body);
        serde_json::to_value(shown).unwrap_or_default()
    };
    let (was, is) = (read(was), read(is));
    let names = [&was, &is].into_iter().filter_map(Value::as_object);
    let names: BTreeSet<&String> = names.flat_map(|settings| settings.keys()).collect();
    let said = |value: &Value| match value {
        Value::Null => None,
        Value::String(text) => Some(clean(text)),
        other => Some(clean(&other.to_string())),
    };
    names
        .into_iter()
        .filter(|name| was[name.as_str()] != is[name.as_str()])
        .map(|name| Difference::Setting {
            name: name.clone(),
            from: said(&was[name.as_str()]),
            to: said(&is[name.as_str()]),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::ReasoningEffort;
    use crate::memory::facts::PROMPT_FACTS_HEADER;

    const KEY: &str = "sk-made-up-0123456789";

    fn next(own: &str, given: &str, facts: &str, date: &str) -> SentWith {
        let parts = [own, given, facts, date];
        let parts = parts.into_iter().filter(|part| !part.is_empty());
        let system = parts.collect::<Vec<_>>().join("\n\n");
        let sent = SentWith::new("local", SamplingParams::default(), 10);
        sent.with_system_of(system, given, facts)
    }

    fn changed(was: &SentWith, is: &SentWith) -> Vec<(PromptFrom, String, String)> {
        let secrets = Secrets::new([KEY]);
        let clean = |text: &str| secrets.taken_out_of(text).unwrap_or(text.to_string());
        let system = was.system.as_deref().expect("it has one");
        // As the writer of records leaves it.
        let changes = prompt_changes(&clean(system), is, &clean);
        let changes = changes.into_iter().map(|difference| match difference {
            Difference::Prompt(change) => (change.part, change.from, change.to),
            other => panic!("{other:?}"),
        });
        changes.collect()
    }

    #[test]
    fn effort_goes_up_only_from_a_lower_level() {
        let raises = |from: Option<&str>, to: Option<&str>| {
            let setting = Difference::Setting {
                name: "reasoning_effort".to_string(),
                from: from.map(str::to_string),
                to: to.map(str::to_string),
            };
            let compared = Compared {
                differs: vec![setting],
                provider: "local".to_string(),
                model: "small".to_string(),
                location: ProviderLocation::ThisMachine,
                priced: false,
                cost_microusd: None,
            };
            compared.raises_effort()
        };
        assert!(raises(Some("low"), Some("high")) && raises(None, Some("high")));
        assert!(raises(Some("low"), None));
        for (from, to) in [
            (Some("high"), Some("low")),
            (None, Some("low")),
            (Some("high"), None),
            (Some("low"), Some("its own")),
        ] {
            assert!(!raises(from, to), "{from:?} {to:?}");
        }
    }

    #[test]
    fn a_changed_part_of_the_prompt_is_named_alone_with_both_texts() {
        use PromptFrom::{Date, Instructions, Memory, Prompt};
        let own = "Be brief.";
        let files = "## AGENTS.md instructions from /w/AGENTS.md\n\nUse tabs.\n\n## Tests\n\nAll.";
        let other_files = "## AGENTS.md instructions from /w/AGENTS.md\n\nUse spaces.";
        let facts = format!("{PROMPT_FACTS_HEADER}\n- [a1] It is small.");
        let other_facts = format!("{PROMPT_FACTS_HEADER}\nNothing is saved yet.");
        let day = "Today's date is Saturday, 2026-12-26. Your training data ends before.";
        let later = "Today's date is Sunday, 2026-12-27. Your training data ends before.";
        let was = next(own, files, &facts, day);

        assert_eq!(changed(&was, &was), []);
        let say = |part, from: &str, to: &str| (part, from.to_string(), to.to_string());
        for (is, wanted) in [
            (next(own, files, &facts, later), vec![say(Date, day, later)]),
            (
                next("Be kind.", files, &facts, day),
                vec![say(Prompt, own, "Be kind.")],
            ),
            (
                next(own, other_files, &facts, day),
                vec![say(Instructions, files, other_files)],
            ),
            (
                next(own, files, &other_facts, day),
                vec![say(Memory, &facts, &other_facts)],
            ),
            (
                next("Be kind.", "", "", day),
                vec![
                    say(Prompt, own, "Be kind."),
                    say(Instructions, files, ""),
                    say(Memory, &facts, ""),
                ],
            ),
        ] {
            assert_eq!(changed(&was, &is), wanted);
            let back = wanted.into_iter().map(|(part, from, to)| (part, to, from));
            assert_eq!(changed(&is, &was), back.collect::<Vec<_>>());
        }
        // A prompt of the person's own that is written like a file's text.
        let odd = next(files, "", "", day);
        assert_eq!(changed(&odd, &odd), []);
        // An application that gives one text without its parts.
        let whole = was.system.clone().expect("it has one");
        let whole = SentWith::new("local", SamplingParams::default(), 10).with_system(whole);
        assert_eq!(changed(&was, &whole), []);
    }

    #[test]
    fn no_difference_shows_a_key() {
        let was = next(&format!("Use {KEY}."), "", "", "");
        assert_eq!(changed(&was, &was), []);
        let is = next(&format!("Try {KEY}."), "", "", "");
        let [(_, from, to)] = &changed(&was, &is)[..] else {
            panic!("one part changed");
        };
        assert_eq!((&**from, &**to), ("Use [redacted].", "Try [redacted]."));
        let change = PromptChange {
            part: PromptFrom::Prompt,
            from: from.clone(),
            to: to.clone(),
        };
        assert!(!format!("{change:?}").contains("Use"));
    }

    #[test]
    fn a_setting_is_named_with_what_it_was_and_what_it_is() {
        let was = SamplingParams {
            temperature: Some(0.5),
            seed: Some(7),
            ..SamplingParams::default()
        };
        let is = SamplingParams {
            reasoning_effort: Some(ReasoningEffort::High),
            seed: Some(7),
            ..SamplingParams::default()
        };
        let set = |name: &str, from: Option<&str>, to: Option<&str>| Difference::Setting {
            name: name.to_string(),
            from: from.map(str::to_string),
            to: to.map(str::to_string),
        };
        let as_written = |text: &str| text.to_string();
        assert_eq!(
            settings(&was, &is, &as_written),
            [
                set("reasoning_effort", None, Some("high")),
                set("temperature", Some("0.5"), None),
            ]
        );
        assert_eq!(settings(&is, &is, &as_written), []);
    }
}
