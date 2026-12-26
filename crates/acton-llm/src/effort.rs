//! Which reasoning levels a model takes.
//!
//! Levels differ by model, and services differ in what they do with one a
//! model lacks: Anthropic and OpenAI refuse the request, Ollama goes on with
//! the model's own default and says nothing. So the levels are known here:
//!
//! - **Anthropic**, from the
//!   [effort documentation](https://platform.claude.com/docs/en/build-with-claude/effort)
//!   and the rules for
//!   [turning thinking off](https://platform.claude.com/docs/en/build-with-claude/thinking/turn-off/troubleshooting).
//!   They follow from the version in the model's name, so a request is
//!   checked before it is sent.
//! - **OpenAI**, from each [model's page](https://developers.openai.com/api/docs/models).
//!   They only decide what is offered. OpenAI refuses what a model lacks.
//! - **Ollama** says it itself, for each model: see
//!   [`efforts_from_ollama_show`].

use crate::config::ReasoningEffort::{self, High, Low, Max, Medium, Minimal, None as Off, XHigh};
use crate::config::{ProviderConfig, ProviderType};
use crate::error::LLMError;
use crate::limits::{host_of, without_snapshot_date, OPENAI_API_HOST};
use serde_json::Value;

/// What a Claude model takes, by its name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ClaudeEffort {
    /// The levels, least first. [`ReasoningEffort::None`] is among them
    /// when the model's thinking can be turned off.
    pub(crate) levels: &'static [ReasoningEffort],
    /// Whether the model has adaptive thinking, which a request asks for
    /// together with a level: some models do not think unless asked.
    pub(crate) adaptive: bool,
}

/// Reads a Claude model's name, which a cloud platform or a gateway may
/// have put something in front of.
///
/// A name that says nothing of a version gets every level the service has.
/// The service then refuses what the model lacks.
pub(crate) fn claude_effort(model: &str) -> ClaudeEffort {
    let takes = |levels, adaptive| ClaudeEffort { levels, adaptive };
    let unknown = takes(&[Off, Low, Medium, High, XHigh, Max], false);
    let Some((_, name)) = model.rsplit_once("claude-") else {
        return unknown;
    };
    let mut parts = name.split(['-', '.', '@', ':']);
    let family = parts.next().unwrap_or_default();
    if family.parse::<u32>().is_ok() {
        // `claude-3-7-sonnet` and older are named the other way round.
        return takes(&[], false);
    }
    if name == "mythos-preview" {
        return takes(&[Low, Medium, High, Max], true);
    }
    // A date is no part of the version.
    let mut number = || parts.next()?.parse::<u32>().ok().filter(|part| *part < 100);
    let Some(major) = number() else {
        return unknown;
    };
    match (family, (major, number().unwrap_or(0))) {
        ("opus", (4, 5)) => takes(&[Off, Low, Medium, High], false),
        (_, version) if version < (4, 6) => takes(&[], false),
        (_, (4, 6)) => takes(&[Off, Low, Medium, High, Max], true),
        ("opus" | "sonnet", version) if version < (5, 5) => {
            takes(&[Off, Low, Medium, High, XHigh, Max], true)
        }
        ("haiku", (5, 5)) => takes(&[Off, Low, Medium, High, XHigh, Max], true),
        _ => takes(&[Low, Medium, High, XHigh, Max], true),
    }
}

/// The levels OpenAI's page for `model` lists.
fn openai_efforts(model: &str) -> Option<&'static [ReasoningEffort]> {
    Some(match model {
        "gpt-6.3-astra" | "gpt-6.2-astra" | "gpt-6.2-sol" | "gpt-6.1-sol" | "gpt-6-astra" => {
            &[Low, Medium, High, XHigh, Max]
        }
        "gpt-6.1-terra" | "gpt-6-luna" | "gpt-5.6-sol" | "gpt-5.6-terra" | "gpt-5.6-luna" => {
            &[Off, Low, Medium, High, XHigh, Max]
        }
        "gpt-5.5" | "gpt-5.4" | "gpt-5.4-mini" | "gpt-5.4-nano" | "gpt-5.2" => {
            &[Off, Low, Medium, High, XHigh]
        }
        "gpt-5.3-codex" => &[Low, Medium, High, XHigh],
        "gpt-5.1" => &[Off, Low, Medium, High],
        "gpt-5" => &[Minimal, Low, Medium, High],
        "gpt-5-pro" => &[High],
        _ => return None,
    })
}

/// Reads the levels a model takes from Ollama's `POST /api/show` reply.
///
/// `None` when the server names no levels: it is an older one, or the model
/// only thinks or does not, and then takes any level as "think".
#[must_use]
pub fn efforts_from_ollama_show(body: &Value) -> Option<Vec<ReasoningEffort>> {
    let values = body["thinking"]["values"].as_array()?;
    let taken = |level: &ReasoningEffort| match level {
        Off => values.contains(&Value::Bool(false)),
        level => values
            .iter()
            .any(|value| value.as_str() == Some(level.as_str())),
    };
    let on = values.contains(&Value::Bool(true));
    let levels: Vec<ReasoningEffort> = ReasoningEffort::ALL.into_iter().filter(taken).collect();
    let named = levels.iter().any(|level| *level != Off);
    (named || !on).then_some(levels)
}

/// Says that `model` lacks `effort`, and what it takes instead.
///
/// [`ReasoningEffort::None`] on a model with no levels at all is no error:
/// there is no reasoning to turn off.
///
/// # Errors
///
/// Returns [`LLMErrorKind::InvalidConfig`](crate::LLMErrorKind::InvalidConfig)
/// when `effort` is not in `levels`.
pub fn check_effort(
    model: &str,
    levels: &[ReasoningEffort],
    effort: ReasoningEffort,
) -> Result<(), LLMError> {
    if levels.contains(&effort) || (levels.is_empty() && effort == Off) {
        return Ok(());
    }
    let named: Vec<&str> = levels.iter().map(|level| level.as_str()).collect();
    let reason = match named.split_last() {
        None => format!("{model} takes no reasoning effort. Take the setting out"),
        Some((&"none", [])) => format!("{model} does not reason. Take the setting out"),
        Some((only, [])) => format!("{model} has no `{effort}`. It takes {only}"),
        Some((last, rest)) => format!(
            "{model} has no `{effort}`. It takes {} or {last}",
            rest.join(", ")
        ),
    };
    Err(LLMError::invalid_config("reasoning_effort", reason))
}

impl ProviderConfig {
    /// The reasoning levels to offer for this provider's model, least
    /// first. Empty when it takes none.
    ///
    /// For a model whose levels are not known, every level there is: the
    /// server decides. A client the application supplied is offered none,
    /// since only the application knows what it sends.
    #[must_use]
    pub fn reasoning_efforts(&self) -> Vec<ReasoningEffort> {
        let openai = || openai_efforts(without_snapshot_date(&self.model).unwrap_or(&self.model));
        match &self.provider_type {
            ProviderType::Anthropic => claude_effort(&self.model).levels.to_vec(),
            ProviderType::ChatGptPlan { .. } => {
                openai().map_or_else(|| ReasoningEffort::ALL.to_vec(), <[_]>::to_vec)
            }
            ProviderType::OpenAI { base_url }
                if host_of(base_url).as_deref() == Some(OPENAI_API_HOST) =>
            {
                openai().map_or_else(|| ReasoningEffort::ALL.to_vec(), <[_]>::to_vec)
            }
            ProviderType::OpenAI { .. } | ProviderType::Ollama { .. } => {
                ReasoningEffort::ALL.to_vec()
            }
            ProviderType::Custom => Vec::new(),
        }
    }

    /// Checks the configured reasoning effort against the model and the
    /// fallback model, where their levels are known for certain.
    ///
    /// # Errors
    ///
    /// Returns an error that names the model and the levels it takes.
    pub fn check_reasoning_effort(&self) -> Result<(), LLMError> {
        let (Some(effort), ProviderType::Anthropic) =
            (self.sampling.reasoning_effort, &self.provider_type)
        else {
            return Ok(());
        };
        std::iter::once(&self.model)
            .chain(&self.fallback_model)
            .try_for_each(|model| check_effort(model, claude_effort(model).levels, effort))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn levels(model: &str) -> Vec<&'static str> {
        claude_effort(model)
            .levels
            .iter()
            .map(|level| level.as_str())
            .collect()
    }

    #[test]
    fn a_claude_models_levels_follow_from_its_version() {
        let five = ["low", "medium", "high", "xhigh", "max"];
        for model in [
            "claude-fable-5-2",
            "claude-mythos-5",
            "claude-opus-5-6",
            "claude-opus-5-5",
            "claude-sonnet-5-6",
            "claude-sonnet-5-5",
            "claude-opus-6",
        ] {
            assert_eq!(levels(model), five, "{model}");
        }
        for model in [
            "claude-opus-5",
            "claude-opus-4-8",
            "claude-opus-4-7",
            "claude-sonnet-5",
            "claude-haiku-5-5",
        ] {
            assert_eq!(levels(model)[0], "none", "{model}");
            assert_eq!(levels(model)[1..], five, "{model}");
        }
        for model in [
            "claude-opus-4-6",
            "claude-sonnet-4-6",
            "us.anthropic.claude-opus-4-6-v1:0",
            "anthropic/claude-opus-4.6",
        ] {
            assert_eq!(
                levels(model),
                ["none", "low", "medium", "high", "max"],
                "{model}"
            );
        }
        assert_eq!(
            levels("claude-opus-4-5-20251101"),
            ["none", "low", "medium", "high"]
        );
        for model in [
            "claude-haiku-4-5",
            "claude-sonnet-4-5-20250929",
            "claude-sonnet-4-20250514",
            "claude-3-5-sonnet-20241022",
        ] {
            assert!(levels(model).is_empty(), "{model}");
        }
        assert_eq!(levels("our-own-alias").len(), 6);
    }

    #[test]
    fn a_level_a_model_lacks_is_named_with_those_it_has() {
        let said = |model: &str, effort| {
            check_effort(model, claude_effort(model).levels, effort)
                .expect_err("refused")
                .to_string()
        };
        assert!(said("claude-opus-4-6", XHigh)
            .contains("claude-opus-4-6 has no `xhigh`. It takes none, low, medium, high or max"));
        assert!(said("claude-haiku-4-5", High).contains("takes no reasoning effort"));
        assert!(check_effort("m", &[], Off).is_ok());
        assert!(check_effort("m", &[Off], High)
            .expect_err("refused")
            .to_string()
            .contains("m does not reason"));
    }

    #[test]
    fn a_fallback_model_has_to_take_the_level_too() {
        let mut config = ProviderConfig::anthropic("key")
            .with_model("claude-opus-5-6")
            .with_fallback_model("claude-haiku-4-5");
        assert!(config.check_reasoning_effort().is_ok());
        config.sampling.reasoning_effort = Some(Max);
        let refused = config.check_reasoning_effort().expect_err("refused");
        assert!(refused.to_string().contains("claude-haiku-4-5"));
    }

    #[test]
    fn openais_levels_are_offered_only_for_its_own_models() {
        let offered = |config: ProviderConfig| config.reasoning_efforts();
        assert_eq!(
            offered(ProviderConfig::openai("key").with_model("gpt-5.2-2025-12-11")),
            [Off, Low, Medium, High, XHigh]
        );
        assert_eq!(
            offered(ProviderConfig::openai("key").with_model("a-new-model")),
            ReasoningEffort::ALL
        );
        assert_eq!(
            offered(ProviderConfig::openai_compatible(
                "http://localhost/v1",
                "gpt-5.2"
            )),
            ReasoningEffort::ALL
        );
        assert!(offered(ProviderConfig::custom("anything")).is_empty());
    }

    #[test]
    fn ollama_names_a_models_levels_itself() {
        let read =
            |values: Value| efforts_from_ollama_show(&json!({"thinking": {"values": values}}));
        assert_eq!(
            read(json!(["low", "medium", "high"])),
            Some(vec![Low, Medium, High])
        );
        assert_eq!(
            read(json!([false, "low", "max"])),
            Some(vec![Off, Low, Max])
        );
        assert_eq!(read(json!([true, false])), None);
        assert_eq!(read(json!([false])), Some(vec![Off]));
        assert_eq!(efforts_from_ollama_show(&json!({})), None);
    }
}
