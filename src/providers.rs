//! What a runtime's providers are, for a front end that lets a person pick
//! one.
//!
//! A model picker needs four answers for every configured provider: its
//! name and model, whether a conversation sent to it stays on this machine, goes to
//! another on a private network or leaves for a host beyond it, how large its model's context window is, and which reasoning
//! efforts a request to it carries. [`ActonAI::providers`] gives them, read
//! from the runtime that is running rather than from a config file, so they
//! describe what the next request will do.
//!
//! ```rust,ignore
//! for provider in runtime.providers() {
//!     println!("{} ({})", provider.name, provider.model);
//! }
//! runtime.conversation().build().await.set_provider("big").await?;
//! ```
//!
//! [`ActonAI::providers`]: crate::facade::ActonAI::providers

use crate::llm::{ProviderConfig, ProviderType, ReasoningEffort, ThinkingDefault};
use crate::memory::ContextWindowSource;
use crate::messages::Message;
use serde::{Deserialize, Serialize};

mod moving;

pub use moving::MoveMeans;

/// A configured provider, as someone choosing between providers sees it.
///
/// No key is in it, nor the provider's address: only the host a
/// conversation is sent to when that is not this machine or network.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ProviderInfo {
    /// The name it has in the configuration, which
    /// [`Conversation::set_provider`](crate::conversation::Conversation::set_provider)
    /// and [`PromptBuilder::provider`](crate::prompt::PromptBuilder::provider)
    /// take.
    pub name: String,
    /// The model it serves.
    pub model: String,
    /// The provider entry it is reached through: another provider's name
    /// for one of the entry's further models, and its own name for any
    /// other. Those with the same service share an address, a key and the
    /// caps on that name, so a picker shows them together.
    pub service: String,
    /// Whether it is the provider a prompt goes to when none is named.
    pub is_default: bool,
    /// Where a conversation sent to it goes.
    pub location: ProviderLocation,
    /// The size of its model's context window in tokens, and how the
    /// runtime found it. `None` for a runtime launched without context
    /// windows.
    pub context_window: Option<(usize, ContextWindowSource)>,
    /// The reasoning efforts to offer for its model, least first. Empty
    /// when the model takes none, so a picker shows no effort control.
    ///
    /// They are the model's own where they are known: from the makers'
    /// documentation for Anthropic and OpenAI, and from the server for
    /// Ollama. For any other model it is every level there is, and the
    /// server decides.
    pub reasoning_efforts: Vec<ReasoningEffort>,
    /// What the model does when no reasoning effort is set, when its server
    /// says. Ollama, LM Studio and OpenRouter do. A server is asked for it
    /// along with the size of the context window, so a provider whose size
    /// is configured may have none.
    pub thinking: Option<ThinkingDefault>,
    /// Whether it is a person's ChatGPT plan, reached with a sign-in. Its
    /// requests count against the plan's limits and have no price, so a
    /// front end shows tokens for it, not dollars.
    pub uses_chatgpt_plan: bool,
}

impl ProviderInfo {
    /// The provider that `config` would be under `name`, for one that is not
    /// part of a runtime yet: a model from the list of a ChatGPT plan before
    /// it is added, or an entry a person is still filling in.
    ///
    /// Nobody is asked, so what only a server can say is not known: the
    /// context window, and which efforts a model on an Ollama server takes.
    ///
    /// ```rust
    /// use acton_ai::llm::ProviderConfig;
    /// use acton_ai::providers::ProviderInfo;
    ///
    /// let info = ProviderInfo::of("plan", &ProviderConfig::chatgpt_plan("gpt-5.2"));
    /// assert!(info.uses_chatgpt_plan && !info.takes_temperature(0.7));
    /// ```
    #[must_use]
    pub fn of(name: impl Into<String>, config: &ProviderConfig) -> Self {
        let facts = ProviderFacts::of(config);
        let name = name.into();
        Self {
            service: name.clone(),
            name,
            model: config.model.clone(),
            is_default: false,
            location: facts.location,
            context_window: None,
            reasoning_efforts: facts.reasoning_efforts,
            thinking: None,
            uses_chatgpt_plan: facts.chatgpt_plan,
        }
    }

    /// Whether a request to this provider can carry `effort`.
    ///
    /// Turning reasoning off fits a model that takes no effort at all:
    /// there is nothing to turn off. A front end asks this before a person
    /// moves a conversation with an effort of its own to another provider,
    /// where it would otherwise fail at the next message.
    ///
    /// # Errors
    ///
    /// Says in a sentence without its full stop what the model takes
    /// instead.
    pub fn check_effort(&self, effort: ReasoningEffort) -> Result<(), String> {
        check_effort(&self.model, &self.reasoning_efforts, effort)
    }

    /// Whether the model has no effort to choose, so that a front end shows
    /// no control for it. True as well where the only choice is not to
    /// reason.
    #[must_use]
    pub fn takes_no_effort(&self) -> bool {
        takes_no_effort(&self.reasoning_efforts)
    }
}

/// Whether a request to `model`, which takes the reasoning efforts
/// `levels`, can carry `effort`.
///
/// The check of [`ProviderInfo::check_effort`] for a model that is no
/// provider of the runtime yet, such as one from the list of a ChatGPT plan.
///
/// ```rust
/// use acton_ai::llm::ReasoningEffort::{High, Low, Medium};
/// use acton_ai::providers::check_effort;
///
/// assert!(check_effort("m", &[Low, High], High).is_ok());
/// let why = check_effort("m", &[Low, High], Medium).expect_err("not a level");
/// assert!(why.contains("low"));
/// ```
///
/// # Errors
///
/// Says in a sentence without its full stop what the model takes instead.
pub fn check_effort(
    model: &str,
    levels: &[ReasoningEffort],
    effort: ReasoningEffort,
) -> Result<(), String> {
    acton_llm::check_effort(model, levels, effort).map_err(|error| effort_reason(&error))
}

/// Whether a model that takes the efforts `levels` has none to choose, so
/// that a front end shows no control for it. True as well where the only
/// choice is not to reason.
#[must_use]
pub fn takes_no_effort(levels: &[ReasoningEffort]) -> bool {
    acton_llm::takes_no_effort(levels)
}

/// Why an effort does not fit, without the setting's name before it.
pub(crate) fn effort_reason(error: &crate::llm::LLMError) -> String {
    match &error.kind {
        crate::llm::LLMErrorKind::InvalidConfig { reason, .. } => reason.clone(),
        _ => error.to_string(),
    }
}

/// Where a conversation sent to a provider goes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ProviderLocation {
    /// This machine: a loopback or unspecified address, `localhost`, or a
    /// name under `.localhost`. The conversation stays here.
    ThisMachine,
    /// Another machine on a private network: a private or link-local
    /// address, a bare host name, or a name under `.local` or `.internal`.
    ///
    /// Judged from the address alone. A private address can still be
    /// somebody else's machine.
    PrivateNetwork {
        /// The machine, without scheme, port, path or anything before an
        /// `@`.
        host: String,
    },
    /// A host beyond this machine and network, named as a person would
    /// recognise it: `api.anthropic.com`.
    Hosted {
        /// The host, without scheme, port, path or anything before an `@`.
        host: String,
    },
    /// A client the application supplied itself, without saying where it
    /// sends a conversation. To say it, give its configuration the address,
    /// with [`ProviderConfig::with_base_url`].
    Unknown,
}

impl ProviderLocation {
    /// Where the provider configured as `config` sends a conversation.
    #[must_use]
    pub fn of(config: &ProviderConfig) -> Self {
        if matches!(config.provider_type, ProviderType::Custom) && config.base_url.is_empty() {
            return Self::Unknown;
        }
        Self::at(&config.base_url)
    }

    /// Where a request to `address` goes.
    #[must_use]
    pub fn at(address: &str) -> Self {
        let after_scheme = address.split_once("://").map_or(address, |(_, rest)| rest);
        let authority = after_scheme
            .split(['/', '?', '#'])
            .next()
            .unwrap_or_default();
        // What stands before an `@` is a name and perhaps a password. It
        // is no part of where the request goes and is never repeated.
        let authority = authority
            .rsplit_once('@')
            .map_or(authority, |(_, host)| host);
        let host = match authority.strip_prefix('[') {
            // An IPv6 address in brackets, with or without a port.
            Some(rest) => rest.split(']').next().unwrap_or_default(),
            None => authority
                .rsplit_once(':')
                .map_or(authority, |(host, _)| host),
        };
        let host = host.to_string();
        match host.parse::<std::net::IpAddr>() {
            Ok(ip) if ip.is_loopback() || ip.is_unspecified() => Self::ThisMachine,
            Ok(std::net::IpAddr::V4(ip)) if ip.is_private() || ip.is_link_local() => {
                Self::PrivateNetwork { host }
            }
            // The addresses set aside for a site's own use, `fc00::/7`.
            Ok(std::net::IpAddr::V6(ip)) if (ip.segments()[0] & 0xfe00) == 0xfc00 => {
                Self::PrivateNetwork { host }
            }
            Ok(_) => Self::Hosted { host },
            Err(_) => {
                let name = host.to_ascii_lowercase();
                if name == "localhost" || name.ends_with(".localhost") {
                    Self::ThisMachine
                } else if name.ends_with(".local")
                    || name.ends_with(".internal")
                    || !name.contains('.')
                {
                    Self::PrivateNetwork { host }
                } else {
                    Self::Hosted { host }
                }
            }
        }
    }

    /// The machine a conversation is sent to when that is not this one:
    /// the host on a private network or beyond it.
    #[must_use]
    pub fn host(&self) -> Option<&str> {
        match self {
            Self::PrivateNetwork { host } | Self::Hosted { host } => Some(host),
            Self::ThisMachine | Self::Unknown => None,
        }
    }

    /// The host a conversation leaves this machine and network for, when
    /// it does. `None` for a machine on a private network.
    #[must_use]
    pub fn hosted_host(&self) -> Option<&str> {
        match self {
            Self::Hosted { host } => Some(host),
            Self::ThisMachine | Self::PrivateNetwork { .. } | Self::Unknown => None,
        }
    }
}

/// Puts providers in the order a person chooses from: the default first,
/// then by entry, each entry's own model before its further ones.
pub(crate) fn sort_for_a_picker(providers: &mut [ProviderInfo]) {
    providers.sort_unstable_by(|one, other| {
        let key = |info: &ProviderInfo| (!info.is_default, info.name != info.service);
        let (first, further) = key(one);
        let (first_other, further_other) = key(other);
        (first, &one.service, further, &one.name).cmp(&(
            first_other,
            &other.service,
            further_other,
            &other.name,
        ))
    });
}

/// What the launch keeps of a provider for [`ProviderInfo`]: the parts that
/// do not change while the runtime runs.
#[derive(Debug, Clone)]
pub(crate) struct ProviderFacts {
    pub(crate) location: ProviderLocation,
    pub(crate) reasoning_efforts: Vec<ReasoningEffort>,
    pub(crate) thinking: Option<ThinkingDefault>,
    pub(crate) chatgpt_plan: bool,
    /// Whether the configured reasoning effort is left out, because the
    /// model takes none.
    pub(crate) leaves_effort_out: bool,
    /// Which of OpenAI's APIs it is asked on, when it is one of them.
    pub(crate) api: Option<acton_llm::OpenAiApi>,
    /// The settings its API has no field for.
    pub(crate) rules: acton_llm::SettingRules,
    /// When it is left alone for its failures.
    pub(crate) breaker: acton_llm::CircuitBreakerConfig,
    /// Which reasoning goes back to this provider.
    reasoning: ReasoningTaken,
}

/// Which model's reasoning a provider is sent back.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ReasoningTaken {
    /// What goes by the name its model has here. A model that is not listed
    /// is sent none.
    From(Vec<(String, String)>),
    /// A client the application supplied decides that itself.
    ByItsClient,
}

impl ProviderFacts {
    /// Whether a model of this provider is sent `state` with its message:
    /// the configured one, or the fallback for a rate limit.
    pub(crate) fn takes_reasoning(&self, state: &acton_llm::ReasoningState) -> bool {
        match &self.reasoning {
            ReasoningTaken::From(origins) => {
                origins.iter().any(|(_, origin)| *origin == state.provider)
            }
            ReasoningTaken::ByItsClient => true,
        }
    }

    /// `messages` as a request to `model` carries them: with the reasoning
    /// that goes back to that model, and no other.
    pub(crate) fn messages_for(&self, model: &str, mut messages: Vec<Message>) -> Vec<Message> {
        if let ReasoningTaken::From(origins) = &self.reasoning {
            for message in &mut messages {
                message.reasoning_state.take_if(|state| {
                    !origins
                        .iter()
                        .any(|(name, origin)| name == model && *origin == state.provider)
                });
            }
        }
        messages
    }

    /// Takes over what the server says of its model's thinking, which it
    /// knows better than any list.
    pub(crate) fn learn(
        &mut self,
        levels: Option<Vec<ReasoningEffort>>,
        thinking: Option<ThinkingDefault>,
    ) {
        if let Some(levels) = levels {
            self.leaves_effort_out = takes_no_effort(&levels);
            self.reasoning_efforts = levels;
        }
        self.thinking = thinking;
    }

    pub(crate) fn of(config: &ProviderConfig) -> Self {
        let configured = std::iter::once(config.clone());
        let fallback = config
            .fallback_model
            .iter()
            .map(|model| config.clone().with_model(model));
        let origins = configured
            .chain(fallback)
            .filter_map(|config| {
                let origin = config.reasoning_origin()?;
                Some((config.model, origin))
            })
            .collect();
        Self {
            location: ProviderLocation::of(config),
            reasoning_efforts: config.reasoning_efforts(),
            thinking: None,
            chatgpt_plan: config.provider_type.is_chatgpt_plan(),
            leaves_effort_out: false,
            breaker: config.circuit_breaker,
            api: config.openai_api(),
            rules: config.setting_rules(),
            reasoning: match config.provider_type {
                crate::llm::ProviderType::Custom => ReasoningTaken::ByItsClient,
                _ => ReasoningTaken::From(origins),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_address_on_this_machine_stays_here() {
        for address in [
            "http://127.0.0.1:8080/v1",
            "http://localhost:11434",
            "http://[::1]:8080/v1",
            "http://0.0.0.0:8000/v1",
            "http://models.localhost/v1",
        ] {
            let location = ProviderLocation::at(address);
            assert_eq!(location, ProviderLocation::ThisMachine, "{address}");
            assert_eq!(location.host(), None);
        }
    }

    #[test]
    fn another_machine_on_the_network_is_named_and_is_not_hosted() {
        for (address, host) in [
            ("http://192.168.1.20/v1", "192.168.1.20"),
            ("http://10.0.0.4:9000", "10.0.0.4"),
            ("http://169.254.3.4/v1", "169.254.3.4"),
            ("http://someone:a-password@archie:18892/v1", "archie"),
            ("http://gpu.local/v1", "gpu.local"),
            ("https://models.corp.internal/v1", "models.corp.internal"),
            ("http://[fd00::1]/v1", "fd00::1"),
        ] {
            let location = ProviderLocation::at(address);
            assert_eq!(
                location,
                ProviderLocation::PrivateNetwork {
                    host: host.to_string()
                },
                "{address}"
            );
            assert_eq!(location.host(), Some(host));
            assert_eq!(location.hosted_host(), None, "{address}");
        }
    }

    #[test]
    fn an_address_beyond_it_is_named_by_its_host_alone() {
        let location =
            ProviderLocation::at("https://someone:a-password@api.example.com:8443/v1?x=1");
        assert_eq!(location.hosted_host(), Some("api.example.com"));
        assert_eq!(location.host(), Some("api.example.com"));
        assert!(!format!("{location:?}").contains("a-password"));
        assert_eq!(
            ProviderLocation::at("https://api.anthropic.com").hosted_host(),
            Some("api.anthropic.com")
        );
        assert_eq!(
            ProviderLocation::at("https://8.8.8.8/v1").hosted_host(),
            Some("8.8.8.8")
        );
    }

    #[test]
    fn a_supplied_client_is_not_guessed_at() {
        let config = ProviderConfig::custom("anything");
        assert_eq!(ProviderLocation::of(&config), ProviderLocation::Unknown);
        assert!(config.reasoning_efforts().is_empty());
    }

    #[test]
    fn a_supplied_client_can_say_where_it_sends_to() {
        let at = |address| {
            let config = ProviderConfig::custom("anything").with_base_url(address);
            ProviderLocation::of(&config)
        };
        assert_eq!(at("http://localhost:9000"), ProviderLocation::ThisMachine);
        assert_eq!(
            at("https://models.example.com/v1").hosted_host(),
            Some("models.example.com")
        );
    }

    #[test]
    fn a_provider_says_whether_an_effort_fits_its_model() {
        use ReasoningEffort::{High, Low, Medium, None as Off};
        let taking = |efforts: &[ReasoningEffort]| ProviderInfo {
            name: "big".to_string(),
            model: "opus".to_string(),
            service: "big".to_string(),
            is_default: true,
            location: ProviderLocation::Unknown,
            context_window: None,
            reasoning_efforts: efforts.to_vec(),
            thinking: None,
            uses_chatgpt_plan: false,
        };
        let some = taking(&[Low, Medium]);
        assert_eq!(some.check_effort(Low), Ok(()));
        assert_eq!(
            some.check_effort(High),
            Err("opus has no `high`. It takes low or medium".to_string())
        );
        assert!(!some.takes_no_effort());
        for none in [taking(&[]), taking(&[Off])] {
            assert!(none.takes_no_effort());
            assert_eq!(none.check_effort(Off), Ok(()));
            assert!(none.check_effort(Low).is_err());
        }
    }
}
