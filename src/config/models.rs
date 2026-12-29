//! Further models under one provider.
//!
//! A `[providers.NAME]` entry names one model, its main one. Each table
//! under `[providers.NAME.models]` adds another, reached at the same address
//! with the same key or sign-in:
//!
//! ```toml
//! [providers.claude]
//! type = "anthropic"
//! model = "claude-sonnet-5-6"
//!
//! [providers.claude.models."claude-opus-5-6"]
//! reasoning_effort = "high"
//! pricing = { input_per_mtok = 4.0, output_per_mtok = 20.0 }
//! ```
//!
//! A further model is called `claude/claude-opus-5-6` wherever a provider's
//! name is taken. Inside a runtime it is a provider of its own, so what is
//! kept by provider name, which is nearly everything, is kept by model.
//! [`ActonAIConfig::expanded`] makes one configuration into the other, and
//! is the only place that does. What the file says is never expanded in the
//! file.
//!
//! Which entry a model came from is known from where it was written, never
//! from cutting its name at the slash: an entry may be called `a/b`.

use super::types::{finite_sample, ActonAIConfig, NamedProviderConfig, PricingFileConfig};
use super::written::written_key;
use crate::error::ActonAIError;
use crate::llm::{ExtraBody, ReasoningEffort, SamplingParams};
use crate::providers::{sort_for_a_picker, ProviderInfo};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Stands between the name of an entry and that of one of its models.
const SEPARATOR: char = '/';

/// One further model of a provider, from `[providers.NAME.models."MODEL"]`.
///
/// What it leaves out is the provider's, but for its price and its window:
/// those are facts about one model, and are unknown until they are given.
/// The address, the key, the sign-in, `type`, `api` and `failover` belong to
/// the provider and are not taken here.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct ModelFileConfig {
    /// The most tokens it may write in one reply.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// How long a request may take, in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
    /// How varied its wording is.
    #[serde(
        default,
        deserialize_with = "finite_sample",
        skip_serializing_if = "Option::is_none"
    )]
    pub temperature: Option<f64>,
    /// Limits sampling to the top K tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    /// Nucleus sampling threshold.
    #[serde(
        default,
        deserialize_with = "finite_sample",
        skip_serializing_if = "Option::is_none"
    )]
    pub top_p: Option<f64>,
    /// Penalizes tokens based on frequency.
    #[serde(
        default,
        deserialize_with = "finite_sample",
        skip_serializing_if = "Option::is_none"
    )]
    pub frequency_penalty: Option<f64>,
    /// Penalizes tokens based on presence.
    #[serde(
        default,
        deserialize_with = "finite_sample",
        skip_serializing_if = "Option::is_none"
    )]
    pub presence_penalty: Option<f64>,
    /// Seed for deterministic generation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Sequences that make it stop generating.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_sequences: Option<Vec<String>>,
    /// How much it reasons before it answers. One the model does not take
    /// refuses the launch. The provider's is left out where this model does
    /// not take it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    /// More JSON fields for its requests, laid over the provider's one
    /// top-level key at a time.
    #[serde(default, skip_serializing_if = "ExtraBody::is_empty")]
    pub extra_body: ExtraBody,
    /// The size of its context window in tokens. Never the provider's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window_tokens: Option<usize>,
    /// What its tokens cost. Never the provider's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pricing: Option<PricingFileConfig>,
}

impl ModelFileConfig {
    /// The sampling settings it names, as a request carries them.
    pub(crate) fn sampling(&self) -> SamplingParams {
        SamplingParams {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            frequency_penalty: self.frequency_penalty,
            presence_penalty: self.presence_penalty,
            seed: self.seed,
            stop_sequences: self.stop_sequences.clone(),
            reasoning_effort: self.reasoning_effort,
            ..SamplingParams::default()
        }
    }

    /// Takes out every sampling default of its own.
    pub(crate) fn clear_sampling(&mut self) {
        self.temperature = None;
        self.top_k = None;
        self.top_p = None;
        self.frequency_penalty = None;
        self.presence_penalty = None;
        self.seed = None;
        self.stop_sequences = None;
        self.reasoning_effort = None;
    }
}

/// What a further model is called as a provider of the runtime.
#[must_use]
pub fn model_name(entry: &str, model: &str) -> String {
    format!("{entry}{SEPARATOR}{model}")
}

/// Where the settings of one provider of a runtime are written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Place {
    /// The entry under `[providers]`.
    pub(crate) entry: String,
    /// The model's table under it, for a further model.
    pub(crate) model: Option<String>,
}

impl Place {
    /// The key of `field` in the table that is this provider's own.
    pub(crate) fn key(&self, field: &str) -> Vec<String> {
        let mut key = vec!["providers".to_string(), self.entry.clone()];
        if let Some(model) = &self.model {
            key.extend(["models".to_string(), model.clone()]);
        }
        key.push(field.to_string());
        key
    }

    /// The key of `field` in the entry, which a further model shares.
    pub(crate) fn entry_key(&self, field: &str) -> Vec<String> {
        ["providers", &self.entry, field]
            .map(str::to_string)
            .to_vec()
    }
}

/// The table that holds the price of the provider `name`, as a person
/// writes it. `entry` is the entry it belongs to, its own name for one that
/// is no further model.
pub(crate) fn price_table(entry: &str, name: &str) -> String {
    format!("[{}]", written_key(&price_key(entry, name)))
}

/// The key of the price of the provider `name`, which belongs to `entry`.
pub(crate) fn price_key(entry: &str, name: &str) -> Vec<String> {
    let model = name
        .strip_prefix(entry)
        .and_then(|rest| rest.strip_prefix(SEPARATOR));
    let (entry, model) = match model {
        Some(model) => (entry, Some(model.to_string())),
        None => (name, None),
    };
    let entry = entry.to_string();
    Place { entry, model }.key("pricing")
}

/// The provider a key of the configuration is about, by the name it has in
/// a runtime, and what of it the key names: nothing for its whole table.
pub(crate) fn provider_of(key: &[String]) -> Option<(String, &[String])> {
    match key {
        [first, entry, models, model, rest @ ..] if first == "providers" && models == "models" => {
            Some((model_name(entry, model), rest))
        }
        [first, entry, rest @ ..] if first == "providers" => Some((entry.clone(), rest)),
        _ => None,
    }
}

impl NamedProviderConfig {
    /// The further model `model` of this entry as a provider of its own,
    /// with the effort it did not take over because the model has no such
    /// level.
    fn with_model(
        &self,
        entry: &str,
        model: &str,
        own: &ModelFileConfig,
    ) -> (Self, Option<ReasoningEffort>) {
        let name = model_name(entry, model);
        let mut one = Self {
            model: model.to_string(),
            timeout_secs: own.timeout_secs.or(self.timeout_secs),
            max_tokens: own.max_tokens.or(self.max_tokens),
            temperature: own.temperature.or(self.temperature),
            top_k: own.top_k.or(self.top_k),
            top_p: own.top_p.or(self.top_p),
            frequency_penalty: own.frequency_penalty.or(self.frequency_penalty),
            presence_penalty: own.presence_penalty.or(self.presence_penalty),
            seed: own.seed.or(self.seed),
            stop_sequences: own
                .stop_sequences
                .clone()
                .or_else(|| self.stop_sequences.clone()),
            reasoning_effort: own.reasoning_effort,
            extra_body: self.extra_body.merge_with(&own.extra_body),
            context_window_tokens: own.context_window_tokens,
            pricing: own.pricing.clone(),
            // A chain that comes back to the model that failed is none.
            failover: self
                .failover
                .iter()
                .filter(|other| **other != name)
                .cloned()
                .collect(),
            fallback_model: self
                .fallback_model
                .clone()
                .filter(|fallback| fallback != model),
            models: BTreeMap::new(),
            ..self.clone()
        };
        let mut lacks = None;
        if let (None, Some(effort)) = (own.reasoning_effort, self.reasoning_effort) {
            if one.offers(effort) {
                one.reasoning_effort = Some(effort);
            } else {
                lacks = Some(effort);
            }
        }
        (one, lacks)
    }

    /// Whether this entry's model has the level `effort`. No key is read
    /// to answer it.
    fn offers(&self, effort: ReasoningEffort) -> bool {
        let keyless = Self {
            api_key: None,
            api_key_env: None,
            api_key_file: None,
            ..self.clone()
        };
        let levels = keyless.reasoning_efforts();
        crate::providers::check_effort(&self.model, &levels, effort).is_ok()
    }
}

impl ActonAIConfig {
    /// Takes out the prices of every provider and model that `other` has no
    /// price for, for a runtime that counts on `other`'s books.
    pub(crate) fn priced_as_in(&mut self, other: &crate::facade::ActonAI) {
        for (name, provider) in &mut self.providers {
            if !other.is_priced(name) {
                provider.pricing = None;
            }
            for (model, own) in &mut provider.models {
                if !other.is_priced(&model_name(name, model)) {
                    own.pricing = None;
                }
            }
        }
    }

    /// This configuration with each further model as a provider of its own,
    /// and no `models` tables: the providers a runtime has.
    ///
    /// One without such tables is returned as it is. An entry that already
    /// has a model's name keeps it; [`check_models`](Self::check_models)
    /// refuses the two together.
    #[must_use]
    pub(crate) fn expanded(mut self) -> Self {
        if self.providers.values().all(|entry| entry.models.is_empty()) {
            return self;
        }
        // The only entry answers by default, and is not the only provider
        // once its models are providers too.
        self.default_provider = self.effective_default().map(str::to_string);
        let further: Vec<(String, NamedProviderConfig)> = self
            .further_models()
            .map(|(entry, model, held, own)| {
                (
                    model_name(entry, model),
                    held.with_model(entry, model, own).0,
                )
            })
            .collect();
        for entry in self.providers.values_mut() {
            entry.models.clear();
        }
        for (name, one) in further {
            self.providers.entry(name).or_insert(one);
        }
        self
    }

    /// The providers a runtime launched with this configuration has, as
    /// [`ActonAI::providers`](crate::facade::ActonAI::providers) lists them,
    /// for a picker that is shown before a launch.
    ///
    /// Nothing is started and nobody is asked. So no context window is
    /// known, and a model on an Ollama server is listed with every reasoning
    /// effort. A provider the program adds itself is not here.
    #[must_use]
    pub fn provider_infos(&self) -> Vec<ProviderInfo> {
        let default = self.effective_default().map(str::to_string);
        let services = self.services();
        let mut providers: Vec<ProviderInfo> = self
            .clone()
            .expanded()
            .providers
            .into_iter()
            .map(|(name, held)| {
                let mut info = ProviderInfo::of(name, &held.to_provider_config());
                info.is_default = default.as_ref() == Some(&info.name);
                if let Some(service) = services.get(&info.name) {
                    info.service.clone_from(service);
                }
                info
            })
            .collect();
        sort_for_a_picker(&mut providers);
        providers
    }

    /// The entry each further model belongs to, by the model's name as a
    /// provider.
    pub(crate) fn services(&self) -> BTreeMap<String, String> {
        self.further_models()
            .map(|(entry, model, ..)| (model_name(entry, model), entry.to_string()))
            .filter(|(name, _)| !self.providers.contains_key(name))
            .collect()
    }

    /// The models whose provider has an effort they do not take, with that
    /// effort. They are asked without one.
    pub(crate) fn efforts_left_out(&self) -> Vec<(String, ReasoningEffort)> {
        self.further_models()
            .filter_map(|(entry, model, held, own)| {
                let effort = held.with_model(entry, model, own).1?;
                Some((model_name(entry, model), effort))
            })
            .collect()
    }

    /// The provider `name` of a runtime launched with this configuration:
    /// an entry, or one of an entry's further models with what it takes
    /// from the entry filled in.
    pub(crate) fn provider_named(&self, name: &str) -> Option<NamedProviderConfig> {
        let place = self.place(name)?;
        let held = self.providers.get(&place.entry)?;
        match &place.model {
            None => Some(held.clone()),
            Some(model) => {
                let own = held.models.get(model)?;
                Some(held.with_model(&place.entry, model, own).0)
            }
        }
    }

    /// Where the provider `name` of a runtime is written, or `None` when it
    /// is not in this configuration. A whole name is looked for first.
    pub(crate) fn place(&self, name: &str) -> Option<Place> {
        if self.providers.contains_key(name) {
            return Some(Place {
                entry: name.to_string(),
                model: None,
            });
        }
        self.further_models()
            .find(|(entry, model, ..)| model_name(entry, model) == name)
            .map(|(entry, model, ..)| Place {
                entry: entry.to_string(),
                model: Some(model.to_string()),
            })
    }

    /// Sets the most tokens the provider `name` may write in one reply.
    pub(crate) fn limit_answers(&mut self, name: &str, most: u32) {
        let Some(place) = self.place(name) else {
            return;
        };
        let Some(held) = self.providers.get_mut(&place.entry) else {
            return;
        };
        match place.model {
            None => held.max_tokens = Some(most),
            Some(model) => {
                if let Some(own) = held.models.get_mut(&model) {
                    own.max_tokens = Some(most);
                }
            }
        }
    }

    /// Sets the most tokens per reply for one run, when there is a `limit`:
    /// for the `provider` the run asks, or the default one, and for those
    /// that take over from it.
    ///
    /// The limit is read when the provider's client and the context reserve
    /// are built, so it is set here before the launch. Context window sizes
    /// and other providers are left alone.
    pub(crate) fn limit_answers_of(&mut self, provider: Option<&str>, limit: Option<u32>) {
        let Some(limit) = limit else { return };
        // Launch reports ambiguous defaults and unknown provider names.
        let name = provider.or_else(|| self.effective_default());
        let Some(name) = name.map(str::to_owned) else {
            return;
        };
        let Some(selected) = self.provider_named(&name) else {
            return;
        };
        self.limit_answers(&name, limit);
        for backup in &selected.failover {
            self.limit_answers(backup, limit);
        }
    }

    /// Refuses a `models` table that no runtime could be launched with: a
    /// model without a name, or one whose name as a provider is taken.
    ///
    /// # Errors
    ///
    /// Names what clashes, and where it is written.
    pub(crate) fn check_models(&self) -> Result<(), ActonAIError> {
        let mut taken: BTreeMap<String, String> = self
            .providers
            .keys()
            .map(|name| {
                (
                    name.clone(),
                    format!("[{}]", written_key(&["providers", name])),
                )
            })
            .collect();
        for (entry, model, ..) in self.further_models() {
            let written = format!("[{}]", written_key(&["providers", entry, "models", model]));
            let refused = |reason: String| Err(ActonAIError::configuration("providers", reason));
            if model.trim().is_empty() {
                return refused(format!("{written} names no model"));
            }
            let name = model_name(entry, model);
            if let Some(other) = taken.insert(name.clone(), written.clone()) {
                return refused(format!(
                    "{other} and {written} would both be called '{name}'; rename one of the \
                     entries"
                ));
            }
        }
        Ok(())
    }

    /// Every further model: its entry's name, its own, the entry, and what
    /// its table says.
    fn further_models(
        &self,
    ) -> impl Iterator<Item = (&str, &str, &NamedProviderConfig, &ModelFileConfig)> {
        self.providers.iter().flat_map(|(entry, held)| {
            held.models
                .iter()
                .map(move |(model, own)| (entry.as_str(), model.as_str(), held, own))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::from_str;

    const FILE: &str = r#"
[providers.claude]
type = "anthropic"
model = "claude-sonnet-5-6"
api_key_env = "SOME_KEY"
max_tokens = 1000
temperature = 0.2
reasoning_effort = "high"
context_window_tokens = 200000
failover = ["claude/claude-haiku-4-5", "local"]
pricing = { input_per_mtok = 3.0, output_per_mtok = 15.0 }
extra_body = { a = 1, b = 2 }

[providers.claude.models."claude-haiku-4-5"]

[providers.claude.models."claude-opus-5-6"]
max_tokens = 64
context_window_tokens = 500000
pricing = { input_per_mtok = 4.0, output_per_mtok = 20.0 }
extra_body = { b = 3 }

[providers.local]
type = "ollama"
model = "gemma"
"#;

    fn read(text: &str) -> ActonAIConfig {
        from_str(text).expect("a configuration")
    }

    #[test]
    fn a_further_model_is_a_provider_with_what_it_does_not_say_from_its_entry() {
        let config = read(FILE).expanded();
        assert_eq!(config.providers.len(), 4);
        assert!(config.providers["claude"].models.is_empty());

        let opus = &config.providers["claude/claude-opus-5-6"];
        assert_eq!(opus.model, "claude-opus-5-6");
        assert_eq!(opus.provider_type, "anthropic");
        assert_eq!(opus.api_key_env.as_deref(), Some("SOME_KEY"));
        assert_eq!(opus.max_tokens, Some(64));
        assert_eq!(opus.temperature, Some(0.2));
        assert_eq!(opus.reasoning_effort, Some(ReasoningEffort::High));
        assert_eq!(opus.context_window_tokens, Some(500_000));
        assert_eq!(opus.pricing.as_ref().map(|p| p.input_per_mtok), Some(4.0));
        assert_eq!(opus.extra_body.as_object()["a"], 1);
        assert_eq!(opus.extra_body.as_object()["b"], 3);
    }

    /// A picker shown before a launch lists what a runtime will.
    #[test]
    fn the_providers_are_known_before_a_launch() {
        let config = read(&format!("default_provider = \"local\"\n{FILE}"));
        let infos = config.provider_infos();
        let shown: Vec<_> = infos
            .iter()
            .map(|one| (one.name.as_str(), one.service.as_str(), one.is_default))
            .collect();
        assert_eq!(
            shown,
            [
                ("local", "local", true),
                ("claude", "claude", false),
                ("claude/claude-haiku-4-5", "claude", false),
                ("claude/claude-opus-5-6", "claude", false),
            ]
        );
        assert_eq!(infos[3].model, "claude-opus-5-6");
        assert!(infos[3].reasoning_efforts.contains(&ReasoningEffort::High));
        assert_eq!(infos[3].context_window, None);
        assert!(infos[0].location.hosted_host().is_none());
        assert!(infos[1].location.hosted_host().is_some());
    }

    /// The price and the window of one model are not those of another.
    #[test]
    fn a_price_and_a_window_are_never_taken_from_the_entry() {
        let config = read(FILE).expanded();
        let haiku = &config.providers["claude/claude-haiku-4-5"];
        assert_eq!(haiku.pricing, None);
        assert_eq!(haiku.context_window_tokens, None);
        assert_eq!(haiku.max_tokens, Some(1000));
    }

    #[test]
    fn an_effort_of_the_entry_that_a_model_lacks_is_left_out() {
        let config = read(FILE);
        assert_eq!(
            config.efforts_left_out(),
            [("claude/claude-haiku-4-5".to_string(), ReasoningEffort::High)]
        );
        let haiku = &config.expanded().providers["claude/claude-haiku-4-5"];
        assert_eq!(haiku.reasoning_effort, None);
    }

    /// A model takes its entry's chain without itself in it.
    #[test]
    fn a_model_does_not_fail_over_to_itself() {
        let config = read(FILE).expanded();
        assert_eq!(
            config.providers["claude/claude-haiku-4-5"].failover,
            ["local"]
        );
        assert_eq!(
            config.providers["claude/claude-opus-5-6"].failover,
            ["claude/claude-haiku-4-5", "local"]
        );
    }

    #[test]
    fn a_file_without_further_models_is_left_as_it_is() {
        let text = "[providers.a]\ntype = \"ollama\"\nmodel = \"m\"\n\
                    [providers.\"a/b\"]\ntype = \"ollama\"\nmodel = \"m\"\n";
        let config = read(text);
        let before = toml::Table::try_from(&config).expect("it is written");
        assert_eq!(config.services(), BTreeMap::new());
        let after = toml::Table::try_from(config.expanded()).expect("it is written");
        assert_eq!(before, after);
        assert!(!before["providers"]["a"]
            .as_table()
            .unwrap()
            .contains_key("models"));
    }

    /// One entry with several models is still the only provider set up.
    #[test]
    fn the_only_entry_answers_with_its_main_model() {
        let config = read(
            "[providers.plan]\ntype = \"chatgpt\"\nmodel = \"m\"\n\
             [providers.plan.models.other]\n",
        );
        assert_eq!(config.effective_default(), Some("plan"));
        assert_eq!(config.expanded().effective_default(), Some("plan"));
    }

    #[test]
    fn a_whole_name_is_looked_for_first_and_a_slash_in_a_model_is_its_own() {
        let config = read(
            "[providers.\"a/b\"]\ntype = \"ollama\"\nmodel = \"m\"\n\
             [providers.router]\ntype = \"openai-compatible\"\nmodel = \"m\"\n\
             [providers.router.models.\"meta/llama-4\"]\n",
        );
        let place = config.place("a/b").expect("an entry");
        assert_eq!((place.entry.as_str(), place.model), ("a/b", None));
        let place = config.place("router/meta/llama-4").expect("a model");
        assert_eq!(
            place.key("temperature").join("|"),
            "providers|router|models|meta/llama-4|temperature"
        );
        assert_eq!(config.services()["router/meta/llama-4"], "router");
        assert!(!config.services().contains_key("a/b"));
        assert_eq!(config.place("router/other"), None);
    }

    #[test]
    fn two_providers_of_one_name_are_refused_and_both_are_named() {
        let entry =
            |name: &str| format!("[providers.{name:?}]\ntype = \"ollama\"\nmodel = \"m\"\n");
        let text = format!("{}[providers.a.models.b]\n{}", entry("a"), entry("a/b"));
        let refused = from_str(&text).expect_err("a clash").to_string();
        assert!(refused.contains("[providers.\"a/b\"]"), "{refused}");
        assert!(refused.contains("[providers.a.models.b]"), "{refused}");

        let text = format!("{}[providers.a.models.\" \"]\n", entry("a"));
        assert!(from_str(&text)
            .expect_err("no name")
            .to_string()
            .contains("names no model"));
    }

    #[test]
    fn what_belongs_to_the_entry_is_refused_in_a_models_table() {
        for key in [
            "type = \"openai\"",
            "base_url = \"http://elsewhere\"",
            "api_key_env = \"K\"",
            "api = \"responses\"",
            "failover = [\"a\"]",
            "model = \"m\"",
        ] {
            let text = format!(
                "[providers.a]\ntype = \"ollama\"\nmodel = \"m\"\n[providers.a.models.b]\n{key}\n"
            );
            let refused = from_str(&text).expect_err(key).to_string();
            assert!(refused.contains("providers.a.models.b"), "{refused}");
        }
    }

    #[test]
    fn the_answers_of_the_provider_in_use_are_limited_wherever_it_is_written() {
        let mut config = read(FILE);
        config.limit_answers("claude/claude-opus-5-6", 7);
        config.limit_answers("nobody", 7);
        let all = config.expanded().providers;
        assert_eq!(all["claude/claude-opus-5-6"].max_tokens, Some(7));
        assert_eq!(all["claude"].max_tokens, Some(1000));
    }

    #[test]
    fn a_price_is_asked_for_in_the_table_it_belongs_in() {
        assert_eq!(price_table("a", "a"), "[providers.a.pricing]");
        assert_eq!(price_table("a/b", "a/b"), "[providers.\"a/b\".pricing]");
        assert_eq!(
            price_table("a", "a/x.1"),
            "[providers.a.models.\"x.1\".pricing]"
        );
        assert_eq!(
            price_table("my key", r#"my key/a "b""#),
            r#"[providers."my key".models.'a "b"'.pricing]"#
        );
    }
}
