//! Which of OpenAI's two APIs a provider is spoken to in, and the settings
//! that API has no field for.
//!
//! A setting with no field is refused by name instead of being left out:
//! someone who set a seed for an evaluation must not learn afterwards that
//! none was sent. The check needs nothing but the configuration, so a
//! caller can make it before there is any work to lose.

use crate::config::{ProviderConfig, ProviderType, SamplingParams};
use crate::limits::{host_of, is_openai_host};
use crate::{ExtraBody, LLMError};
use serde::{Deserialize, Serialize};
use std::fmt;

/// One of the two APIs OpenAI answers prompts on.
///
/// Other servers speak Chat Completions too, and some of them Responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum OpenAiApi {
    /// `POST /v1/responses`. Every current OpenAI model takes it, and with
    /// it a reasoning model can call tools and be handed its reasoning back.
    Responses,
    /// `POST /v1/chat/completions`, the API that compatible servers copy.
    ChatCompletions,
}

impl OpenAiApi {
    /// The API as a configuration writes it.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Responses => "responses",
            Self::ChatCompletions => "chat-completions",
        }
    }
}

impl fmt::Display for OpenAiApi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Which settings a provider's API has no field for.
///
/// Taken from a configuration with [`ProviderConfig::setting_rules`]. It
/// holds no key and no address, so it can be kept where the configuration
/// should not be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SettingRules(Rules);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Rules {
    /// Whatever is set is sent, or left out where the provider's own
    /// documentation says so.
    Open,
    /// The Responses API with a key.
    Responses,
    /// The Responses API on a ChatGPT plan, which takes less.
    Plan,
}

/// The fields the plan route refuses, as OpenAI lists them, and the ones
/// its client sets itself. An extra body may name none of them.
const CLOSED_ON_A_PLAN: &[&str] = &[
    "background",
    "conversation",
    "max_output_tokens",
    "max_tool_calls",
    "metadata",
    "moderation",
    "multi_agent",
    "prompt",
    "prompt_cache_retention",
    "safety_identifier",
    "temperature",
    "top_logprobs",
    "top_p",
    "truncation",
    "user",
    "previous_response_id",
    "store",
    "stream",
    "input",
    "instructions",
    "reasoning",
    "text",
];

/// The fields of a Responses request that an extra body may not name: what
/// carries the history, the reply's limit, and what would have OpenAI keep
/// the conversation or answer later.
const SET_BY_THE_CLIENT: &[&str] = &[
    "background",
    "conversation",
    "input",
    "instructions",
    "max_output_tokens",
    "previous_response_id",
    "store",
];

impl Default for SettingRules {
    /// No rules: whatever is set is passed on. For a client the application
    /// supplied, since only the application knows what it sends.
    fn default() -> Self {
        Self(Rules::Open)
    }
}

impl SettingRules {
    /// Checks the sampling settings of a request.
    ///
    /// # Errors
    ///
    /// [`LLMErrorKind::InvalidConfig`](crate::LLMErrorKind::InvalidConfig)
    /// with the first setting the provider's API has no field for, and what
    /// to do about it.
    pub fn check(self, sampling: &SamplingParams) -> Result<(), LLMError> {
        // An empty list of stop sequences takes a configured one back.
        let stops = sampling
            .stop_sequences
            .as_ref()
            .is_some_and(|stops| self.0 == Rules::Plan || !stops.is_empty());
        let without_a_field = [
            ("frequency_penalty", sampling.frequency_penalty.is_some()),
            ("presence_penalty", sampling.presence_penalty.is_some()),
            ("seed", sampling.seed.is_some()),
            ("stop_sequences", stops),
        ];
        let closed_on_a_plan = [
            ("temperature", sampling.temperature.is_some()),
            ("top_p", sampling.top_p.is_some()),
            ("top_k", sampling.top_k.is_some()),
        ];
        let mut set = closed_on_a_plan
            .into_iter()
            .filter(|_| self.0 == Rules::Plan)
            .chain(without_a_field)
            .filter_map(|(name, set)| set.then_some(name));
        if self.0 != Rules::Open {
            if let Some(name) = set.next() {
                return Err(self.refusal(name));
            }
        }
        self.check_extra(&sampling.extra_body)
    }

    /// Checks the fields of an extra body.
    fn check_extra(self, extra: &ExtraBody) -> Result<(), LLMError> {
        let closed = match self.0 {
            Rules::Open => return Ok(()),
            Rules::Responses => SET_BY_THE_CLIENT,
            Rules::Plan => CLOSED_ON_A_PLAN,
        };
        match extra
            .as_object()
            .keys()
            .find(|key| closed.contains(&key.as_str()))
        {
            None => Ok(()),
            Some(key) if self.0 == Rules::Plan => Err(self.refusal(&format!("extra_body.{key}"))),
            Some(key) => {
                let setting = format!("extra_body.{key}");
                let reason = format!(
                    "`{setting}` is set, and acton-ai sets that field of a Responses request \
                     itself; remove it"
                );
                Err(LLMError::invalid_config(setting, reason))
            }
        }
    }

    /// What to tell someone who set `setting`.
    fn refusal(self, setting: &str) -> LLMError {
        let reason = if self.0 == Rules::Plan {
            format!(
                "`{setting}` is set, and ChatGPT plan usage (provider type `chatgpt`) does not \
                 accept it; remove it for this provider, or use a provider with an API key"
            )
        } else {
            format!(
                "`{setting}` is set, and OpenAI's Responses API has no such setting. Remove it, \
                 or add this line to the provider's settings to use Chat Completions, which \
                 has it: api = \"chat-completions\""
            )
        };
        LLMError::invalid_config(setting, reason)
    }
}

impl ProviderConfig {
    /// Which of OpenAI's APIs requests to this provider go to.
    ///
    /// It is [`api`](Self::api) where that is set. Otherwise OpenAI's own
    /// hosts, the regional ones included, are sent Responses requests, and
    /// any other server Chat Completions. `None` for a provider that speaks
    /// neither, and for a ChatGPT plan, which leaves no choice.
    #[must_use]
    pub fn openai_api(&self) -> Option<OpenAiApi> {
        let ProviderType::OpenAI { base_url } = &self.provider_type else {
            return None;
        };
        Some(self.api.unwrap_or_else(|| {
            if host_of(base_url).is_some_and(|host| is_openai_host(&host)) {
                OpenAiApi::Responses
            } else {
                OpenAiApi::ChatCompletions
            }
        }))
    }

    /// Which settings this provider's API has no field for.
    #[must_use]
    pub fn setting_rules(&self) -> SettingRules {
        SettingRules(if self.provider_type.is_chatgpt_plan() {
            Rules::Plan
        } else if self.openai_api() == Some(OpenAiApi::Responses) {
            Rules::Responses
        } else {
            Rules::Open
        })
    }

    /// Checks that this provider's API takes what the configuration sets.
    ///
    /// # Errors
    ///
    /// [`LLMErrorKind::InvalidConfig`](crate::LLMErrorKind::InvalidConfig)
    /// with the first setting it does not take.
    pub fn check_settings(&self) -> Result<(), LLMError> {
        if self.api.is_some() && self.openai_api().is_none() {
            return Err(LLMError::invalid_config(
                "api",
                "`api` chooses between OpenAI's two APIs, and this provider is of another type; \
                 remove it",
            ));
        }
        let rules = self.setting_rules();
        if rules.0 == Rules::Responses && self.reasoning_field.is_some() {
            return Err(LLMError::invalid_config(
                "reasoning_field",
                "`reasoning_field` is for Chat Completions. The Responses API is handed the \
                 model's reasoning back without it; remove it, or set api = \"chat-completions\"",
            ));
        }
        rules.check(&self.sampling)?;
        rules.check_extra(&self.extra_body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LLMErrorKind;
    use serde_json::json;

    fn refused(result: Result<(), LLMError>) -> (String, String) {
        match result.expect_err("refused").kind {
            LLMErrorKind::InvalidConfig { field, reason } => (field, reason),
            other => panic!("another error: {other:?}"),
        }
    }

    #[test]
    fn the_host_decides_which_api_is_used() {
        let at = |url: &str| {
            ProviderConfig::openai_compatible(url, "gpt-6")
                .openai_api()
                .expect("one of the two")
        };
        for url in [
            "https://api.openai.com/v1",
            "https://API.OpenAI.com:443/v1/",
            "https://eu.api.openai.com/v1",
            "https://us.api.openai.com/v1",
        ] {
            assert_eq!(at(url), OpenAiApi::Responses, "{url}");
        }
        for url in [
            "http://localhost:8080/v1",
            "https://openrouter.ai/api/v1",
            // The name stands in the address and is not its host.
            "https://proxy.example/api.openai.com/v1",
            "https://api.openai.com@proxy.example/v1",
            "https://api.openai.com.example/v1",
            "https://myapi.openai.com/v1",
        ] {
            assert_eq!(at(url), OpenAiApi::ChatCompletions, "{url}");
        }
        assert_eq!(
            ProviderConfig::openai("key").openai_api(),
            Some(OpenAiApi::Responses)
        );
        assert_eq!(ProviderConfig::anthropic("key").openai_api(), None);
        assert_eq!(ProviderConfig::chatgpt_plan("m").openai_api(), None);
    }

    #[test]
    fn the_setting_overrides_the_host() {
        let openai = ProviderConfig::openai("key").with_api(OpenAiApi::ChatCompletions);
        assert_eq!(openai.openai_api(), Some(OpenAiApi::ChatCompletions));
        let own = ProviderConfig::openai_compatible("http://localhost:8080/v1", "m")
            .with_api(OpenAiApi::Responses);
        assert_eq!(own.openai_api(), Some(OpenAiApi::Responses));

        let (field, _) = refused(
            ProviderConfig::anthropic("key")
                .with_api(OpenAiApi::Responses)
                .check_settings(),
        );
        assert_eq!(field, "api");
    }

    #[test]
    fn a_setting_responses_has_no_field_for_is_named_with_the_way_out() -> Result<(), LLMError> {
        let base = SamplingParams::default;
        for (name, sampling) in [
            ("seed", base().with_seed(7)),
            ("frequency_penalty", base().with_frequency_penalty(0.5)),
            ("presence_penalty", base().with_presence_penalty(0.5)),
            (
                "stop_sequences",
                base().with_stop_sequences(vec!["END".into()]),
            ),
        ] {
            let config = ProviderConfig::openai("key").with_sampling(sampling);
            let (field, reason) = refused(config.check_settings());
            assert_eq!(field, name);
            assert!(reason.contains("api = \"chat-completions\""), "{reason}");
            config
                .with_api(OpenAiApi::ChatCompletions)
                .check_settings()?;
        }
        // What it does take, and a list of stops that is only taken back.
        ProviderConfig::openai("key")
            .with_sampling(
                base()
                    .with_temperature(0.2)
                    .with_top_p(0.9)
                    .with_stop_sequences(Vec::new())
                    .with_extra_body(json!({"text": {"verbosity": "low"}}))?,
            )
            .check_settings()
    }

    #[test]
    fn an_extra_field_the_client_sets_itself_is_refused() -> Result<(), LLMError> {
        let sampling = SamplingParams::default().with_extra_body(json!({"store": true}))?;
        let rules = ProviderConfig::openai("key").setting_rules();
        assert_eq!(refused(rules.check(&sampling)).0, "extra_body.store");
        ProviderConfig::openai_compatible("http://localhost:8080/v1", "m")
            .setting_rules()
            .check(&sampling)
    }
}
