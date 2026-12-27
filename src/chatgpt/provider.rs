//! What a configuration needs before the ChatGPT plan can answer.
//!
//! Signing in makes the plan usable and changes no configuration. An
//! application that keeps its providers in one also needs a provider of
//! `type = "chatgpt"` there. Whether there is one, what a new one may be
//! called, and whether a budget lets it start are the same questions for
//! every application, and they are answered here.
//!
//! Nothing here reads or writes a file or asks a person. The answer is a
//! list of [`SettingChange`]s, and each application saves them where it
//! keeps its own settings.

use crate::config::{ActonAIConfig, NamedProviderConfig, SettingChange};
use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroU64;

/// Whether `config` would refuse to start with a provider called `name`
/// that uses the plan, for want of a cap in tokens.
///
/// It does when it has a budget in dollars: the plan has no price, so that
/// budget cannot cover it. A cap in tokens on the provider or on the whole
/// sign-in does, and so does `allow_unpriced = true`.
#[must_use]
pub fn needs_token_cap(config: &ActonAIConfig, name: &str) -> bool {
    config.budget.as_ref().is_some_and(|budget| {
        (budget.total_usd.is_some() || !budget.providers.is_empty())
            && budget.allow_unpriced != Some(true)
            && budget.chatgpt_tokens.is_none()
            && !budget.provider_tokens.contains_key(name)
    })
}

/// The provider that uses the plan in a configuration: the one there is, or
/// the one that would be added.
///
/// ```rust
/// use acton_ai::chatgpt::{PlanProvider, PlanProviderChoice};
///
/// let config = acton_ai::config::from_str("[budget]\ntotal_usd = 5.0\n")?;
/// let provider = PlanProvider::of(&config);
/// assert_eq!((provider.name(), provider.model()), ("chatgpt", None));
///
/// // Ask the person for a model, and for a cap where one is needed.
/// let mut choice = PlanProviderChoice::new("gpt-5.2");
/// if provider.needs_token_cap() {
///     choice = choice.token_cap(2_000_000.try_into()?);
/// }
/// let change = provider.change(&choice)?;
/// assert_eq!(change.changes.len(), 3); // the type, the model and the cap
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanProvider {
    name: String,
    model: Option<String>,
    /// Whether it is the default already, or will be by being alone.
    default: bool,
    default_provider: Option<String>,
    needs_token_cap: bool,
    chatgpt_tokens: Option<u64>,
    own_token_caps: BTreeMap<String, u64>,
}

impl PlanProvider {
    /// Reads `config` for a provider that uses the plan. Where there are
    /// several, it is the first by name.
    #[must_use]
    pub fn of(config: &ActonAIConfig) -> Self {
        let present = config
            .providers
            .iter()
            .filter(|(_, provider)| provider.uses_chatgpt_plan())
            .min_by_key(|(name, _)| name.as_str());
        let (name, model) = match present {
            Some((name, provider)) => (name.clone(), Some(provider.model.clone())),
            None => (free_name(config), None),
        };
        let default_provider = config.effective_default().map(str::to_owned);
        let on_sign_in = |other: &String| {
            *other == name
                || config
                    .providers
                    .get(other)
                    .is_some_and(NamedProviderConfig::uses_chatgpt_plan)
        };
        let budget = config.budget.as_ref();
        Self {
            default: config.providers.is_empty() || default_provider.as_ref() == Some(&name),
            // One that is there already is for a launch to judge, which
            // sees every setting beside it.
            needs_token_cap: model.is_none() && needs_token_cap(config, &name),
            chatgpt_tokens: budget.and_then(|budget| budget.chatgpt_tokens),
            own_token_caps: budget
                .into_iter()
                .flat_map(|budget| &budget.provider_tokens)
                .filter(|(other, _)| on_sign_in(other))
                .map(|(other, cap)| (other.clone(), *cap))
                .collect(),
            default_provider,
            name,
            model,
        }
    }

    /// Its name. For one that would be added, a name no other provider has.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The model it has, or `None` when no provider uses the plan yet.
    #[must_use]
    pub fn model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    /// Whether it answers when no provider is named: because the
    /// configuration says so, or because it would be the only one.
    #[must_use]
    pub const fn is_default(&self) -> bool {
        self.default
    }

    /// The provider that answers now when none is named.
    #[must_use]
    pub fn default_provider(&self) -> Option<&str> {
        self.default_provider.as_deref()
    }

    /// Whether it cannot be added without a cap in tokens: see
    /// [`needs_token_cap`].
    #[must_use]
    pub const fn needs_token_cap(&self) -> bool {
        self.needs_token_cap
    }

    /// The changes that add the provider, or give the one there is another
    /// model.
    ///
    /// # Errors
    ///
    /// [`PlanProviderErrorKind::NeedsTokenCap`] when the configuration
    /// would not start with the provider and `choice` has no cap.
    pub fn change(
        &self,
        choice: &PlanProviderChoice,
    ) -> Result<PlanProviderChange, PlanProviderError> {
        let token_cap = choice.token_cap.map(NonZeroU64::get);
        if self.needs_token_cap && token_cap.is_none() {
            return Err(PlanProviderError::new(
                PlanProviderErrorKind::NeedsTokenCap {
                    provider: self.name.clone(),
                },
            ));
        }
        let name = self.name.as_str();
        let mut changes = vec![
            SettingChange::set(["providers", name, "type"], "chatgpt"),
            SettingChange::set(["providers", name, "model"], choice.model.as_str()),
        ];
        // The default needs no line saying so twice.
        if choice.make_default && !self.default {
            changes.push(SettingChange::set(["default_provider"], name));
        }
        if let Some(tokens) = token_cap {
            // TOML's integers are signed. A cap past that is past any use.
            let tokens = i64::try_from(tokens).unwrap_or(i64::MAX);
            changes.push(SettingChange::set(["budget", "chatgpt_tokens"], tokens));
        }
        Ok(PlanProviderChange {
            changes,
            name: self.name.clone(),
            model: choice.model.clone(),
            default: self.default || choice.make_default,
            token_cap,
            previous_token_cap: token_cap.and(self.chatgpt_tokens),
            lower_token_caps: self
                .own_token_caps
                .iter()
                .filter(|(_, cap)| token_cap.is_some_and(|tokens| **cap < tokens))
                .map(|(other, cap)| (other.clone(), *cap))
                .collect(),
        })
    }
}

/// A name for the plan's provider that `config` does not use.
fn free_name(config: &ActonAIConfig) -> String {
    ["chatgpt".to_owned(), "chatgpt-plan".to_owned()]
        .into_iter()
        .chain((2_u64..).map(|number| format!("chatgpt-plan-{number}")))
        .find(|name| !config.providers.contains_key(name))
        .unwrap_or_default()
}

/// What a person settled on for the provider that uses their plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanProviderChoice {
    model: String,
    make_default: bool,
    token_cap: Option<NonZeroU64>,
}

impl PlanProviderChoice {
    /// The provider is to use `model`.
    #[must_use]
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            make_default: false,
            token_cap: None,
        }
    }

    /// The same, for a model that was typed or came from elsewhere, and
    /// that `models`, the ones on the plan, has to list. An empty list is
    /// one that could not be read, and refuses nothing.
    ///
    /// # Errors
    ///
    /// [`PlanProviderErrorKind::ModelNotOnPlan`] when it does not.
    pub fn one_of(models: &[String], model: impl Into<String>) -> Result<Self, PlanProviderError> {
        let model = model.into();
        if models.is_empty() || models.contains(&model) {
            return Ok(Self::new(model));
        }
        Err(PlanProviderError::new(
            PlanProviderErrorKind::ModelNotOnPlan {
                model,
                models: models.to_vec(),
            },
        ))
    }

    /// Whether it is to answer when no provider is named.
    #[must_use]
    pub const fn make_default(mut self, make_default: bool) -> Self {
        self.make_default = make_default;
        self
    }

    /// Caps what every provider on the sign-in uses together at this many
    /// tokens.
    #[must_use]
    pub const fn token_cap(mut self, tokens: NonZeroU64) -> Self {
        self.token_cap = Some(tokens);
        self
    }

    /// The model.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }
}

/// The changes to a configuration, and what they come to.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PlanProviderChange {
    /// What to change. The changes belong together: save all or none.
    pub changes: Vec<SettingChange>,
    /// The provider's name.
    pub name: String,
    /// The model it has afterwards.
    pub model: String,
    /// Whether it answers afterwards when no provider is named.
    pub default: bool,
    /// The cap on the whole sign-in, when the changes set one.
    pub token_cap: Option<u64>,
    /// The cap that one replaces.
    pub previous_token_cap: Option<u64>,
    /// Providers on the sign-in with a lower cap of their own, which still
    /// holds them. The new number is not all there is, so say these too.
    pub lower_token_caps: BTreeMap<String, u64>,
}

/// Why a provider that uses the plan was not set up.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanProviderError {
    /// The specific error that occurred
    pub kind: PlanProviderErrorKind,
}

/// Specific reasons.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum PlanProviderErrorKind {
    /// The model is not one of the plan's.
    ModelNotOnPlan {
        /// The model that was asked for
        model: String,
        /// The models on the plan
        models: Vec<String>,
    },
    /// The configuration has a budget in dollars, which cannot cover the
    /// plan, so the provider needs a cap in tokens.
    NeedsTokenCap {
        /// The provider that would be added
        provider: String,
    },
}

impl PlanProviderError {
    /// Creates an error of the given kind.
    #[must_use]
    pub const fn new(kind: PlanProviderErrorKind) -> Self {
        Self { kind }
    }
}

impl fmt::Display for PlanProviderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            PlanProviderErrorKind::ModelNotOnPlan { model, models } => write!(
                f,
                "`{model}` is not a model on your plan. Models on your plan: {}",
                models.join(", ")
            ),
            PlanProviderErrorKind::NeedsTokenCap { provider } => write!(
                f,
                "the budget is in dollars, and a ChatGPT plan has no price, so provider \
                 `{provider}` needs a cap in tokens"
            ),
        }
    }
}

impl std::error::Error for PlanProviderError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(toml: &str) -> ActonAIConfig {
        crate::config::from_str(toml).expect("the config parses")
    }

    fn cap(tokens: u64) -> NonZeroU64 {
        NonZeroU64::new(tokens).expect("not zero")
    }

    /// `toml` with the changes made to it, as a file would have them.
    fn after(toml: &str, change: &PlanProviderChange) -> String {
        let edits: Vec<_> = change
            .changes
            .iter()
            .flat_map(SettingChange::edits)
            .collect();
        crate::config::config_file::edited(toml, &edits).expect("the changes apply")
    }

    #[test]
    fn a_config_with_no_provider_gets_one_that_is_the_default_by_being_alone() {
        let provider = PlanProvider::of(&config(""));
        assert_eq!((provider.name(), provider.model()), ("chatgpt", None));
        assert!(provider.is_default());

        let choice = PlanProviderChoice::new("gpt-a").make_default(true);
        let change = provider.change(&choice).expect("nothing is missing");
        assert!(change.default);
        assert_eq!(change.changes.len(), 2, "no line for the default");
    }

    #[test]
    fn a_provider_that_already_uses_the_plan_is_found_under_any_name() {
        let toml = "[providers.work]\ntype = \"chatgpt\"\nmodel = \"gpt-a\"\n\
                    [providers.local]\ntype = \"ollama\"\nmodel = \"m\"\n\
                    [budget]\ntotal_usd = 5.0\n";
        let provider = PlanProvider::of(&config(toml));
        assert_eq!((provider.name(), provider.model()), ("work", Some("gpt-a")));
        assert!(!provider.is_default());
        assert!(!provider.needs_token_cap(), "it is there already");

        let choice = PlanProviderChoice::new("gpt-b").make_default(true);
        let change = provider.change(&choice).expect("nothing is missing");
        let written = config(&after(toml, &change));
        assert_eq!(written.providers["work"].model, "gpt-b");
        assert_eq!(written.default_provider.as_deref(), Some("work"));
    }

    #[test]
    fn the_new_provider_never_takes_a_name_that_is_in_use() {
        let mut toml = String::new();
        for (taken, free) in [
            ("chatgpt", "chatgpt-plan"),
            ("chatgpt-plan", "chatgpt-plan-2"),
            ("chatgpt-plan-2", "chatgpt-plan-3"),
        ] {
            toml += &format!("[providers.{taken}]\ntype = \"ollama\"\nmodel = \"m\"\n");
            let provider = PlanProvider::of(&config(&toml));
            assert_eq!((provider.name(), provider.model()), (free, None));
        }
    }

    #[test]
    fn the_changes_hold_a_type_and_a_model_and_never_a_secret() {
        let toml = "[providers.local]\ntype = \"ollama\"\nmodel = \"m\"\n";
        let provider = PlanProvider::of(&config(toml));
        assert_eq!(provider.default_provider(), Some("local"));
        let choice = PlanProviderChoice::new("gpt-a");
        assert_eq!(provider.change(&choice).unwrap().changes.len(), 2);

        let change = provider.change(&choice.make_default(true)).unwrap();
        let text = after(toml, &change);
        let written: toml::Value = toml::from_str(&text).unwrap();
        assert_eq!(written["default_provider"].as_str(), Some("chatgpt"));
        let table = written["providers"]["chatgpt"].as_table().unwrap();
        assert_eq!(table.len(), 2, "{text}");
    }

    #[test]
    fn a_dollar_budget_needs_a_token_cap_for_the_plan_unless_something_covers_it() {
        for (toml, needed) in [
            ("", false),
            ("[budget]\ntotal_usd = 5.0\n", true),
            ("[budget.providers]\nother = 1.0\n", true),
            ("[budget]\ntotal_usd = 5.0\nallow_unpriced = true\n", false),
            (
                "[budget]\ntotal_usd = 5.0\n[budget.provider_tokens]\nchatgpt = 10\n",
                false,
            ),
            // A token cap on another provider covers only that one.
            (
                "[budget]\ntotal_usd = 5.0\n[budget.provider_tokens]\nother = 10\n",
                true,
            ),
            ("[budget.provider_tokens]\nother = 10\n", false),
            // One on the whole sign-in covers whatever is on it.
            ("[budget]\ntotal_usd = 5.0\nchatgpt_tokens = 10\n", false),
        ] {
            let provider = PlanProvider::of(&config(toml));
            assert_eq!(provider.needs_token_cap(), needed, "{toml}");
            let change = provider.change(&PlanProviderChoice::new("gpt-a"));
            assert_eq!(change.is_err(), needed, "{toml}");
        }
    }

    #[test]
    fn the_cap_is_set_for_the_whole_sign_in() {
        let toml = "[budget]\ntotal_usd = 5.0\n";
        let choice = PlanProviderChoice::new("gpt-a").token_cap(cap(2_000_000));
        let change = PlanProvider::of(&config(toml)).change(&choice).unwrap();

        let written = config(&after(toml, &change));
        assert!(!needs_token_cap(&written, "chatgpt"));
        assert_eq!(written.budget.unwrap().chatgpt_tokens, Some(2_000_000));
        assert_eq!(change.previous_token_cap, None);
    }

    /// The new number may not be all there is.
    #[test]
    fn a_change_of_the_cap_names_the_old_one_and_every_lower_one() {
        let held = "[providers.fast]\ntype = \"chatgpt\"\nmodel = \"a\"\n\
                    [providers.careful]\ntype = \"chatgpt\"\nmodel = \"b\"\n\
                    [providers.local]\ntype = \"ollama\"\nmodel = \"m\"\n\
                    [budget]\nchatgpt_tokens = 1000000\n\
                    [budget.provider_tokens]\nfast = 500000\ncareful = 9000000\nlocal = 10\n";
        let provider = PlanProvider::of(&config(held));
        let choice = PlanProviderChoice::new("a");

        let change = provider.change(&choice).unwrap();
        assert_eq!((change.token_cap, change.previous_token_cap), (None, None));
        assert!(change.lower_token_caps.is_empty(), "no cap was touched");

        let change = provider.change(&choice.token_cap(cap(2_000_000))).unwrap();
        assert_eq!(change.token_cap, Some(2_000_000));
        assert_eq!(change.previous_token_cap, Some(1_000_000));
        assert_eq!(
            change.lower_token_caps,
            BTreeMap::from([("fast".to_owned(), 500_000)])
        );
    }

    #[test]
    fn a_model_has_to_be_on_the_plan_when_the_list_is_known() {
        let models = ["gpt-a".to_owned(), "gpt-b".to_owned()];
        assert_eq!(
            PlanProviderChoice::one_of(&models, "gpt-b")
                .unwrap()
                .model(),
            "gpt-b"
        );
        PlanProviderChoice::one_of(&[], "gpt-c").expect("the list could not be read");
        let error = PlanProviderChoice::one_of(&models, "gpt-c").expect_err("it is not");
        assert_eq!(
            error.to_string(),
            "`gpt-c` is not a model on your plan. Models on your plan: gpt-a, gpt-b"
        );
    }
}
