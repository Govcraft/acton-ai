//! What `--model` names: a model to compare, and what it is asked with.
//!
//! `luna` is a provider of the configuration, or the model one of them asks.
//! `luna,effort=high` is the same one, asked with more effort. Names of
//! models can hold commas, slashes and equals signs themselves, so the
//! longest beginning that the configuration knows is the name, and only what
//! comes after it is read as settings.

use std::fmt::Write as _;

use crate::cli::commands::sampling::{finite_number, parse_effort};
use crate::cli::error::{closest_match, CliError};
use crate::eval::Candidate;
use crate::llm::SamplingParams;
use crate::providers::ProviderInfo;

/// The settings that can follow a name.
const SETTINGS: &str = "effort, temperature and max_tokens";

/// Reads one `--model`, given what the configuration has.
pub(super) fn candidate(text: &str, providers: &[ProviderInfo]) -> Result<Candidate, CliError> {
    let (provider, name, settings) = split(text.trim(), providers)?;
    let refused = |what: String| CliError::request(format!("--model '{text}': {what}"));

    let mut label = name.to_string();
    let mut sampling = SamplingParams::default();
    let mut most_tokens = None;
    let mut named = Vec::new();
    for setting in settings.split(',').filter(|it| !it.trim().is_empty()) {
        let (key, value) = setting
            .split_once('=')
            .map(|(key, value)| (key.trim(), value.trim()))
            .ok_or_else(|| {
                refused(format!(
                    "'{}' is no setting. A name can be followed by {SETTINGS}, such as \
                     {name},effort=high",
                    setting.trim()
                ))
            })?;
        if named.contains(&key) {
            return Err(refused(format!("{key} is there twice")));
        }
        let wrong = |why: &dyn std::fmt::Display| refused(format!("{key} is '{value}': {why}"));
        match key {
            "effort" => {
                let effort = parse_effort(value).map_err(|why| wrong(&why))?;
                sampling.reasoning_effort = Some(effort);
            }
            "temperature" => {
                let temperature = finite_number(value).map_err(|why| wrong(&why))?;
                sampling.temperature = Some(temperature);
            }
            "max_tokens" => {
                let most = value.parse::<u32>().ok().filter(|most| *most > 0);
                let most = most.ok_or_else(|| wrong(&"expected a whole number, 1 or more"))?;
                most_tokens = Some(most);
            }
            _ => {
                return Err(refused(format!(
                    "'{key}' is not a setting of one model. Those are {SETTINGS}. The other \
                     flags hold for every model"
                )))
            }
        }
        named.push(key);
        let _ = write!(label, ", {key}={value}");
    }
    let candidate = Candidate::new(label).provider(provider).sampling(sampling);
    Ok(match most_tokens {
        Some(most) => candidate.max_tokens(most),
        None => candidate,
    })
}

/// Parts `text` into the provider it names, the name as it was written, and
/// the settings after it.
fn split<'a>(
    text: &'a str,
    providers: &'a [ProviderInfo],
) -> Result<(&'a str, &'a str, &'a str), CliError> {
    let ends = text.match_indices(',').map(|(at, _)| at);
    let mut ends: Vec<usize> = ends.chain([text.len()]).collect();
    ends.reverse();
    for end in ends {
        let name = text[..end].trim_end();
        if let Some(provider) = provider_of(name, providers)? {
            return Ok((provider, name, &text[end..]));
        }
    }
    let known: Vec<String> = providers.iter().map(|it| it.name.clone()).collect();
    let name = text.split(',').next().unwrap_or(text).trim();
    let advice = match closest_match(name, &known, 0.8) {
        Some(close) => format!("Did you mean '{close}'?"),
        None => format!("It has: {}", known.join(", ")),
    };
    Err(CliError::request(format!(
        "--model '{text}': the configuration has no provider or model '{name}'. {advice}"
    )))
}

/// The provider that `name` means: the one of that name, or else the only one
/// that asks a model of that name.
fn provider_of<'a>(name: &str, providers: &'a [ProviderInfo]) -> Result<Option<&'a str>, CliError> {
    if let Some(provider) = providers.iter().find(|it| it.name == name) {
        return Ok(Some(&provider.name));
    }
    let asks: Vec<&str> = providers
        .iter()
        .filter(|it| it.model == name)
        .map(|it| it.name.as_str())
        .collect();
    match asks.as_slice() {
        [] => Ok(None),
        [only] => Ok(Some(only)),
        several => Err(CliError::request(format!(
            "--model '{name}': more than one provider asks this model. Name the provider: {}",
            several.join(" or ")
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn providers() -> Vec<ProviderInfo> {
        let entry = |name: &str, model: &str| {
            format!("[providers.{name:?}]\ntype = \"ollama\"\nmodel = {model:?}\n")
        };
        let file = [
            entry("gemma", "gemma4:26b"),
            entry("luna", "gpt-5.6-luna"),
            entry("router", "meta/llama-4"),
            "[providers.router.models.\"qwen/qwen3,fast=1\"]\n".to_string(),
            "[providers.router.models.\"luna\"]\n".to_string(),
            entry("odd,effort=high", "m"),
            entry("one", "twice"),
            entry("two", "twice"),
        ];
        let config = crate::config::from_str(&file.concat()).expect("a configuration");
        config.provider_infos()
    }

    /// The provider and the settings `text` comes to, and its label.
    fn read(text: &str) -> Result<Candidate, String> {
        candidate(text, &providers()).map_err(|error| error.to_string())
    }

    #[test]
    fn a_name_is_a_provider_first_and_then_the_model_of_one() {
        let means = |text| {
            let providers = providers();
            split(text, &providers).map(|it| it.0.to_string()).ok()
        };
        assert_eq!(means("gemma").as_deref(), Some("gemma"));
        assert_eq!(means("gemma4:26b").as_deref(), Some("gemma"));
        // Also the model of another provider.
        assert_eq!(means("luna").as_deref(), Some("luna"));
        assert_eq!(means("router/luna").as_deref(), Some("router/luna"));
        assert_eq!(means("meta/llama-4").as_deref(), Some("router"));
        let refused = read("twice").expect_err("two ask it");
        assert!(refused.contains("one or two"), "{refused}");
    }

    #[test]
    fn commas_and_equals_signs_can_be_part_of_a_name() {
        let parts = |text| {
            let providers = providers();
            let (provider, name, settings) = split(text, &providers).expect("it is known");
            [provider, name, settings].map(ToString::to_string)
        };
        assert_eq!(
            parts("router/qwen/qwen3,fast=1,effort=low"),
            [
                "router/qwen/qwen3,fast=1",
                "router/qwen/qwen3,fast=1",
                ",effort=low"
            ]
        );
        assert_eq!(
            parts("qwen/qwen3,fast=1"),
            ["router/qwen/qwen3,fast=1", "qwen/qwen3,fast=1", ""]
        );
        assert_eq!(
            parts("odd,effort=high"),
            ["odd,effort=high", "odd,effort=high", ""]
        );
    }

    #[test]
    fn settings_after_the_name_are_the_candidates_own() {
        let sampling = SamplingParams {
            reasoning_effort: Some(crate::llm::ReasoningEffort::High),
            temperature: Some(0.2),
            ..SamplingParams::default()
        };
        let expected = Candidate::new("luna, effort=high, temperature=0.2, max_tokens=900")
            .provider("luna")
            .sampling(sampling)
            .max_tokens(900);
        let read = read("luna, effort=high,temperature=0.2, max_tokens=900").expect("it reads");
        assert_eq!(format!("{read:?}"), format!("{expected:?}"));
    }

    #[test]
    fn what_cannot_be_read_is_said_in_words() {
        for (text, says) in [
            ("lunar", "Did you mean 'luna'?"),
            ("nothing-like-it", "It has: "),
            ("luna,high", "'high' is no setting"),
            ("luna,top_k=3", "'top_k' is not a setting of one model"),
            ("luna,effort=high,effort=low", "effort is there twice"),
            ("luna,effort=huge", "effort is 'huge'"),
            ("luna,temperature=warm", "temperature is 'warm'"),
            ("luna,max_tokens=0", "max_tokens is '0'"),
        ] {
            let refused = read(text).expect_err("it is refused");
            assert!(refused.contains(says), "{refused}");
        }
    }
}
