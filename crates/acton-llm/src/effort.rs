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

use crate::claude::{claude_name, ClaudeName};
use crate::config::ReasoningEffort::{self, High, Low, Max, Medium, Minimal, None as Off, XHigh};
use crate::config::{ProviderConfig, ProviderType};
use crate::error::LLMError;
use crate::limits::{host_of, is_openai_host, without_snapshot_date};
use serde_json::Value;

/// What a server says its model does when a request names no effort.
///
/// It is the server's answer about the model as it runs it: the same model
/// can think unasked on one server and not on another. Read with
/// [`thinking_from_ollama_show`], [`thinking_from_model_list`],
/// [`thinking_from_lmstudio_models`] and, for llama.cpp,
/// [`thinking_from_prompts`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ThinkingDefault {
    /// What a request that names no effort gets. `None` when the server
    /// does not say.
    pub unset: Option<Unset>,
    /// Whether [`ReasoningEffort::None`] turns the thinking off. `false`
    /// for a model that always thinks, which may refuse such a request.
    pub can_turn_off: bool,
    /// The levels a model thinks at, with those that do the same standing
    /// together, least first. One group is a model that only thinks or does
    /// not, and no group one for which an effort does nothing. `None` when
    /// the server does not say.
    pub alike: Option<Vec<Vec<ReasoningEffort>>>,
}

/// What a request that names no effort gets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Unset {
    /// The model does not think.
    Off,
    /// The model thinks, and has no levels to choose from.
    On,
    /// The model thinks at this level.
    At(ReasoningEffort),
}

impl ThinkingDefault {
    /// Whether the server says that these two levels do the same.
    #[must_use]
    pub fn same(&self, one: ReasoningEffort, other: ReasoningEffort) -> bool {
        let together = |group: &Vec<_>| group.contains(&one) && group.contains(&other);
        one == other || self.alike.iter().flatten().any(together)
    }

    /// Reads a list of what a model can be asked for and the one it does
    /// unasked, where `off` and `on` stand for thinking without a level.
    fn read(values: &Value, default: &Value) -> Option<Self> {
        let is_off = |value: &Value| *value == Value::Bool(false) || value.as_str() == Some("off");
        let is_on = |value: &Value| *value == Value::Bool(true) || value.as_str() == Some("on");
        let values = values.as_array()?;
        let on_or_off = values.iter().all(|value| is_on(value) || is_off(value));
        Some(Self {
            unset: match default {
                default if is_off(default) => Some(Unset::Off),
                default if is_on(default) => on_or_off.then_some(Unset::On),
                default => level(default).map(|level| match level {
                    Off => Unset::Off,
                    level => Unset::At(level),
                }),
            },
            can_turn_off: values.iter().any(is_off),
            alike: on_or_off.then(|| {
                let on = values.iter().any(is_on);
                on.then(|| LEVELS_OF_THOUGHT.to_vec()).into_iter().collect()
            }),
        })
    }
}

fn level(value: &Value) -> Option<ReasoningEffort> {
    let name = value.as_str()?;
    ReasoningEffort::ALL
        .into_iter()
        .find(|level| level.as_str() == name)
}

/// Reads what a model does unasked from Ollama's `POST /api/show` reply:
/// `thinking.values` and `thinking.default`.
#[must_use]
pub fn thinking_from_ollama_show(body: &Value) -> Option<ThinkingDefault> {
    let thinking = &body["thinking"];
    ThinkingDefault::read(&thinking["values"], &thinking["default"])
}

/// Reads the same for `model` from LM Studio's `GET /api/v1/models` reply:
/// `capabilities.reasoning`.
#[must_use]
pub fn thinking_from_lmstudio_models(body: &Value, model: &str) -> Option<ThinkingDefault> {
    let entry = body["models"].as_array()?.iter().find(|entry| {
        let instances = entry["loaded_instances"].as_array().into_iter().flatten();
        entry["key"].as_str() == Some(model)
            || instances
                .into_iter()
                .any(|instance| instance["id"].as_str() == Some(model))
    })?;
    let reasoning = &entry["capabilities"]["reasoning"];
    ThinkingDefault::read(&reasoning["allowed_options"], &reasoning["default"])
}

/// Reads the same for `model` from the model list of a gateway that states
/// it, as OpenRouter does: `reasoning.default_enabled`, `default_effort`
/// and `mandatory`.
#[must_use]
pub fn thinking_from_model_list(body: &Value, model: &str) -> Option<ThinkingDefault> {
    let entry = crate::limits::listed(body, model)?;
    let reasoning = entry["reasoning"].as_object()?;
    let says = |field: &str| reasoning.get(field).and_then(Value::as_bool);
    let always = says("mandatory") == Some(true);
    let thinks = if always {
        Some(true)
    } else {
        says("default_enabled")
    };
    let at = reasoning.get("default_effort").and_then(level);
    Some(ThinkingDefault {
        unset: match thinks {
            Some(false) => Some(Unset::Off),
            Some(true) => at.filter(|level| *level != Off).map(Unset::At),
            None => None,
        },
        can_turn_off: !always,
        alike: None,
    })
}

/// Reads the same from the prompts a server renders for one short message:
/// `render` gives the prompt for an effort, or for none named, and `None`
/// where the server refuses to.
///
/// llama.cpp turns an effort into a different prompt and does nothing else
/// with it, so two efforts with one prompt do the same.
#[must_use]
pub fn thinking_from_prompts(
    render: impl Fn(Option<ReasoningEffort>) -> Option<String>,
) -> Option<ThinkingDefault> {
    let unset = render(None)?;
    let off = render(Some(Off));
    let mut alike: Vec<(String, Vec<ReasoningEffort>)> = Vec::new();
    for level in LEVELS_OF_THOUGHT {
        let Some(prompt) = render(Some(level)).filter(|prompt| off.as_ref() != Some(prompt)) else {
            continue;
        };
        match alike.iter_mut().find(|(other, _)| *other == prompt) {
            Some((_, group)) => group.push(level),
            None => alike.push((prompt, vec![level])),
        }
    }
    let at = alike.iter().find(|(prompt, _)| *prompt == unset);
    let does = if off.as_ref() == Some(&unset) {
        // Where nothing changes the prompt, it tells nothing either.
        (!alike.is_empty()).then_some(Unset::Off)
    } else {
        at.map(|(_, group)| match alike.len() {
            1 => Unset::On,
            _ => Unset::At(group[0]),
        })
    };
    Some(ThinkingDefault {
        unset: does,
        can_turn_off: off.is_some() && !alike.is_empty(),
        alike: Some(alike.into_iter().map(|(_, group)| group).collect()),
    })
}

/// Every level but the one that turns thinking off.
const LEVELS_OF_THOUGHT: [ReasoningEffort; 6] = [Minimal, Low, Medium, High, XHigh, Max];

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

/// Which levels a Claude model takes.
///
/// A name that says nothing of a version gets every level the service has.
/// The service then refuses what the model lacks.
pub(crate) fn claude_effort(model: &str) -> ClaudeEffort {
    let takes = |levels, adaptive| ClaudeEffort { levels, adaptive };
    let (family, version) = match claude_name(model) {
        ClaudeName::Unknown => return takes(&[Off, Low, Medium, High, XHigh, Max], false),
        ClaudeName::Old => return takes(&[], false),
        ClaudeName::MythosPreview => return takes(&[Low, Medium, High, Max], true),
        ClaudeName::Version(family, version) => (family, version),
    };
    match (family, version) {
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
                if host_of(base_url).is_some_and(|host| is_openai_host(&host)) =>
            {
                openai().map_or_else(|| ReasoningEffort::ALL.to_vec(), <[_]>::to_vec)
            }
            ProviderType::OpenAI { .. } | ProviderType::Ollama { .. } => {
                ReasoningEffort::ALL.to_vec()
            }
            ProviderType::Custom => Vec::new(),
        }
    }

    /// The levels known for certain of a model at this provider: those its
    /// server `named`, or those the service documents and holds a request
    /// to. `None` when only the service can say.
    #[must_use]
    pub fn certain_efforts<'a>(
        &self,
        model: &str,
        named: Option<&'a [ReasoningEffort]>,
    ) -> Option<&'a [ReasoningEffort]> {
        named.or_else(|| match self.provider_type {
            ProviderType::Anthropic => Some(claude_effort(model).levels),
            _ => None,
        })
    }
}

/// A model and the levels it is known to take. `None` when they are not
/// known.
pub type ModelEfforts<'a> = (&'a str, Option<&'a [ReasoningEffort]>);

/// Checks the effort a provider is configured with, and says in words what
/// becomes of it where it is not sent as it is.
///
/// - The model has levels and lacks this one: an error, since it is most
///   likely a mistake.
/// - The model takes no effort at all: nothing is sent, and a notice says
///   so. See [`takes_no_effort`].
/// - The fallback model lacks it: a notice says what is sent instead. See
///   [`fallback_effort`].
///
/// # Errors
///
/// Returns [`LLMErrorKind::InvalidConfig`](crate::LLMErrorKind::InvalidConfig)
/// that names the model and the levels it takes.
pub fn check_configured_effort(
    effort: ReasoningEffort,
    (model, levels): ModelEfforts<'_>,
    fallback: Option<ModelEfforts<'_>>,
) -> Result<Vec<String>, LLMError> {
    let mut notices = Vec::new();
    match levels {
        Some(levels) if takes_no_effort(levels) => {
            if effort != Off {
                notices.push(format!(
                    "{model} takes no reasoning effort, so `reasoning_effort = \"{effort}\"` is \
                     not sent to it."
                ));
            }
        }
        Some(levels) => check_effort(model, levels, effort)?,
        None => {}
    }
    if let Some((model, Some(levels))) = fallback {
        match fallback_effort(levels, effort) {
            Some(same) if same == effort => {}
            Some(other) => notices.push(format!(
                "The fallback model {model} has no reasoning effort `{effort}`. Requests to it \
                 are sent with `{other}`."
            )),
            None if takes_no_effort(levels) && effort == Off => {}
            None => notices.push(format!(
                "The fallback model {model} does not take the reasoning effort `{effort}` or a \
                 lower one. Requests to it carry none."
            )),
        }
    }
    Ok(notices)
}

/// Whether a model with these levels has none to choose from.
#[must_use]
pub fn takes_no_effort(levels: &[ReasoningEffort]) -> bool {
    levels.iter().all(|level| *level == Off)
}

/// The effort to send a fallback model in place of `effort`: the highest it
/// has that is not above it.
///
/// Nobody chose the fallback model for this request, so it never refuses.
#[must_use]
pub fn fallback_effort(
    levels: &[ReasoningEffort],
    effort: ReasoningEffort,
) -> Option<ReasoningEffort> {
    levels
        .iter()
        .copied()
        .filter(|level| *level <= effort)
        .max()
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
    fn a_configured_level_is_refused_only_by_a_model_that_has_others() {
        let known = |model| (model, Some(claude_effort(model).levels));
        let check = |model, effort, fallback: Option<&'static str>| {
            check_configured_effort(effort, known(model), fallback.map(known))
        };
        assert_eq!(check("claude-opus-5-6", Max, None), Ok(Vec::new()));
        assert!(check("claude-opus-4-6", XHigh, None).is_err());

        let said = check("claude-haiku-4-5", High, None).expect("it starts");
        assert!(said[0].contains("claude-haiku-4-5 takes no reasoning effort"));
        assert_eq!(check("claude-haiku-4-5", Off, None), Ok(Vec::new()));

        // A fallback model gets what it has.
        let said = check("claude-opus-5-6", XHigh, Some("claude-opus-4-6")).expect("it starts");
        assert!(said[0].contains("claude-opus-4-6") && said[0].contains("sent with `high`"));
        let said = check("claude-opus-5-6", XHigh, Some("claude-haiku-4-5")).expect("it starts");
        assert!(said[0].contains("claude-haiku-4-5") && said[0].contains("carry none"));
        assert_eq!(
            check("claude-opus-5-6", High, Some("claude-opus-4-6")),
            Ok(Vec::new())
        );

        let unknown = check_configured_effort(Max, ("m", None), Some(("n", None)));
        assert_eq!(unknown, Ok(Vec::new()));
    }

    #[test]
    fn a_fallback_model_gets_the_highest_level_not_above_the_one_asked() {
        let of = |model, effort| fallback_effort(claude_effort(model).levels, effort);
        assert_eq!(of("claude-opus-4-6", Max), Some(Max));
        assert_eq!(of("claude-opus-4-5", Max), Some(High));
        assert_eq!(of("claude-opus-5-6", Off), None);
        assert_eq!(of("claude-haiku-4-5", Max), None);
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

    fn says(unset: Option<Unset>, can_turn_off: bool) -> Option<ThinkingDefault> {
        Some(ThinkingDefault {
            unset,
            can_turn_off,
            alike: None,
        })
    }

    /// The same for a model that only thinks or does not.
    fn on_or_off(unset: Option<Unset>, can_turn_off: bool) -> Option<ThinkingDefault> {
        Some(ThinkingDefault {
            alike: Some(vec![LEVELS_OF_THOUGHT.to_vec()]),
            ..says(unset, can_turn_off)?
        })
    }

    #[test]
    fn llama_cpp_shows_it_in_the_prompts_it_renders() {
        // As Gemma's template does under `--reasoning off`.
        let gemma = |effort| match effort {
            None | Some(Off) => Some("plain".to_string()),
            Some(_) => Some("think".to_string()),
        };
        assert_eq!(
            thinking_from_prompts(gemma),
            on_or_off(Some(Unset::Off), true)
        );
        // The same without the flag.
        let thinks = |effort| match effort {
            Some(Off) => Some("plain".to_string()),
            _ => Some("think".to_string()),
        };
        assert_eq!(
            thinking_from_prompts(thinks),
            on_or_off(Some(Unset::On), true)
        );

        // Levels, some of them one and the same, and medium unasked.
        let levels = |effort| match effort {
            Some(Off) => None,
            Some(Minimal | Low) => Some("low".to_string()),
            None | Some(Medium) => Some("medium".to_string()),
            Some(_) => Some("high".to_string()),
        };
        let read = thinking_from_prompts(levels).expect("rendered");
        assert_eq!(read.unset, Some(Unset::At(Medium)));
        assert!(!read.can_turn_off);
        assert!(read.same(Minimal, Low) && read.same(High, Max) && !read.same(Low, Medium));

        // A template that knows nothing of thinking.
        let read = thinking_from_prompts(|_| Some("same".to_string())).expect("rendered");
        assert_eq!((read.unset, read.alike), (None, Some(Vec::new())));
        // A server that renders nothing.
        assert_eq!(thinking_from_prompts(|_| None), None);
    }

    #[test]
    fn ollama_says_what_a_model_does_unasked() {
        let shown = |values: Value, default: Value| {
            thinking_from_ollama_show(&json!({"thinking": {"values": values, "default": default}}))
        };
        assert_eq!(
            shown(json!([false, true]), json!(true)),
            on_or_off(Some(Unset::On), true)
        );
        assert_eq!(
            shown(json!([false, true]), json!(false)),
            on_or_off(Some(Unset::Off), true)
        );
        assert_eq!(
            shown(json!(["low", "medium", "high"]), json!("medium")),
            says(Some(Unset::At(Medium)), false)
        );
        // On, at a level it does not name.
        assert_eq!(
            shown(json!([false, "low", "high"]), json!(true)),
            says(None, true)
        );
        assert_eq!(thinking_from_ollama_show(&json!({})), None);
    }

    #[test]
    fn lm_studio_says_it_for_a_model_by_its_key_or_its_instance() {
        let body = json!({"models": [
            {"key": "deepseek-r1", "loaded_instances": [],
             "capabilities": {"reasoning": {"allowed_options": ["on"], "default": "on"}}},
            {"key": "google/gemma-4-26b-a4b", "loaded_instances": [{"id": "gemma"}],
             "capabilities": {"reasoning": {"allowed_options": ["off", "on"], "default": "off"}}},
            {"key": "plain", "loaded_instances": [], "capabilities": {"vision": false}},
        ]});
        let read = |model| thinking_from_lmstudio_models(&body, model);
        assert_eq!(read("deepseek-r1"), on_or_off(Some(Unset::On), false));
        assert_eq!(read("gemma"), on_or_off(Some(Unset::Off), true));
        assert_eq!(read("google/gemma-4-26b-a4b"), read("gemma"));
        assert_eq!(read("plain"), None);
        assert_eq!(read("absent"), None);
    }

    #[test]
    fn a_gateways_model_list_says_it_too() {
        let read = |reasoning: Value| {
            let body = json!({"data": [{"id": "a/b", "reasoning": reasoning}]});
            thinking_from_model_list(&body, "a/b")
        };
        assert_eq!(
            read(json!({"default_enabled": false, "default_effort": "medium"})),
            says(Some(Unset::Off), true)
        );
        assert_eq!(
            read(json!({"mandatory": true, "default_effort": "high"})),
            says(Some(Unset::At(High)), false)
        );
        assert_eq!(read(json!({"default_enabled": true})), says(None, true));
        assert_eq!(read(json!({})), says(None, true));
        assert_eq!(read(Value::Null), None);
    }
}
