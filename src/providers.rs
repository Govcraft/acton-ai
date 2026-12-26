//! What a runtime's providers are, for a front end that lets a person pick
//! one.
//!
//! A model picker needs four answers for every configured provider: its
//! name and model, whether a conversation sent to it leaves this machine or
//! network, how large its model's context window is, and which reasoning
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

use crate::llm::{ProviderConfig, ProviderType, ReasoningEffort};
use crate::memory::ContextWindowSource;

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
    /// Whether it is the provider a prompt goes to when none is named.
    pub is_default: bool,
    /// Where a conversation sent to it goes.
    pub location: ProviderLocation,
    /// The size of its model's context window in tokens, and how the
    /// runtime found it. `None` for a runtime launched without context
    /// windows.
    pub context_window: Option<(usize, ContextWindowSource)>,
    /// The reasoning efforts a request to it can carry, least first. Empty
    /// when its client sends none, so a picker shows no effort control.
    ///
    /// This is what the client sends, not what the model honours: a server
    /// that knows nothing of reasoning effort ignores it.
    pub reasoning_efforts: Vec<ReasoningEffort>,
}

/// Where a conversation sent to a provider goes.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProviderLocation {
    /// This machine, or a private network: a loopback, private or
    /// link-local address, a bare host name, or a name under `.local`,
    /// `.localhost` or `.internal`.
    ///
    /// Judged from the address alone. A private address can still be
    /// somebody else's machine.
    Near,
    /// A host beyond this machine and network, named as a person would
    /// recognise it: `api.anthropic.com`.
    Hosted {
        /// The host, without scheme, port, path or anything before an `@`.
        host: String,
    },
    /// A client the application supplied itself. Only the application
    /// knows where it sends a conversation.
    Unknown,
}

impl ProviderLocation {
    /// Where the provider configured as `config` sends a conversation.
    #[must_use]
    pub fn of(config: &ProviderConfig) -> Self {
        if matches!(config.provider_type, ProviderType::Custom) {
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
        let near = match host.parse::<std::net::IpAddr>() {
            Ok(std::net::IpAddr::V4(ip)) => {
                ip.is_loopback() || ip.is_private() || ip.is_link_local() || ip.is_unspecified()
            }
            Ok(std::net::IpAddr::V6(ip)) => {
                ip.is_loopback() || ip.is_unspecified() || (ip.segments()[0] & 0xfe00) == 0xfc00
            }
            Err(_) => {
                let name = host.to_ascii_lowercase();
                name == "localhost"
                    || name.ends_with(".localhost")
                    || name.ends_with(".local")
                    || name.ends_with(".internal")
                    || !name.contains('.')
            }
        };
        if near {
            Self::Near
        } else {
            Self::Hosted {
                host: host.to_string(),
            }
        }
    }

    /// The host a conversation leaves for, when it leaves.
    #[must_use]
    pub fn host(&self) -> Option<&str> {
        match self {
            Self::Hosted { host } => Some(host),
            Self::Near | Self::Unknown => None,
        }
    }
}

/// The reasoning efforts a request to a provider of this type can carry,
/// least first.
#[must_use]
pub fn reasoning_efforts(provider_type: &ProviderType) -> Vec<ReasoningEffort> {
    match provider_type {
        // The Messages client sends no reasoning effort.
        ProviderType::Anthropic => Vec::new(),
        ProviderType::OpenAI { .. }
        | ProviderType::Ollama { .. }
        | ProviderType::ChatGptPlan { .. } => vec![
            ReasoningEffort::None,
            ReasoningEffort::Minimal,
            ReasoningEffort::Low,
            ReasoningEffort::Medium,
            ReasoningEffort::High,
        ],
        // Whether a supplied client sends one is the application's to
        // know, and a kind of provider added later says so here itself.
        _ => Vec::new(),
    }
}

/// What the launch keeps of a provider for [`ProviderInfo`]: the parts that
/// do not change while the runtime runs.
#[derive(Debug, Clone)]
pub(crate) struct ProviderFacts {
    pub(crate) location: ProviderLocation,
    pub(crate) reasoning_efforts: Vec<ReasoningEffort>,
}

impl ProviderFacts {
    pub(crate) fn of(config: &ProviderConfig) -> Self {
        Self {
            location: ProviderLocation::of(config),
            reasoning_efforts: reasoning_efforts(&config.provider_type),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_address_on_this_machine_or_network_is_near() {
        for address in [
            "http://127.0.0.1:8080/v1",
            "http://localhost:11434",
            "http://[::1]:8080/v1",
            "http://192.168.1.20/v1",
            "http://10.0.0.4:9000",
            "http://archie:18892/v1",
            "http://gpu.local/v1",
            "https://models.corp.internal/v1",
            "http://[fd00::1]/v1",
        ] {
            assert_eq!(
                ProviderLocation::at(address),
                ProviderLocation::Near,
                "{address}"
            );
        }
    }

    #[test]
    fn an_address_beyond_it_is_named_by_its_host_alone() {
        let location =
            ProviderLocation::at("https://someone:a-password@api.example.com:8443/v1?x=1");
        assert_eq!(location.host(), Some("api.example.com"));
        assert!(!format!("{location:?}").contains("a-password"));
        assert_eq!(
            ProviderLocation::at("https://api.anthropic.com").host(),
            Some("api.anthropic.com")
        );
        assert_eq!(
            ProviderLocation::at("https://8.8.8.8/v1").host(),
            Some("8.8.8.8")
        );
    }

    #[test]
    fn a_supplied_client_is_not_guessed_at() {
        let config = ProviderConfig::custom("anything");
        assert_eq!(ProviderLocation::of(&config), ProviderLocation::Unknown);
        assert!(reasoning_efforts(&config.provider_type).is_empty());
    }

    #[test]
    fn the_messages_client_takes_no_effort_and_the_others_take_all() {
        assert!(reasoning_efforts(&ProviderType::Anthropic).is_empty());
        let efforts = reasoning_efforts(&ProviderType::OpenAI {
            base_url: "http://localhost/v1".to_string(),
        });
        assert_eq!(efforts.first(), Some(&ReasoningEffort::None));
        assert_eq!(efforts.last(), Some(&ReasoningEffort::High));
        assert_eq!(efforts.len(), 5);
    }
}
