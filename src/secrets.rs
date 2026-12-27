//! The keys and tokens a runtime knows, for keeping them out of what is
//! written down.
//!
//! A command can print the very key a run is using, a person can paste one
//! into a message, and a model can repeat what it was shown. Whoever saves
//! a conversation goes through it first and takes them out.
//! [`ActonAI::secrets`] gives the ones of a runtime as they are now, and
//! [`Secrets`] does the taking out: from a text, or from a whole message
//! with its tool calls. Every message is treated the same way, whoever
//! wrote it.
//!
//! ```
//! use acton_ai::secrets::Secrets;
//!
//! let secrets = Secrets::new(["sk-made-up-0123456789"]);
//! assert_eq!(
//!     secrets.taken_out_of("KEY=sk-made-up-0123456789").as_deref(),
//!     Some("KEY=[redacted]"),
//! );
//! assert_eq!(secrets.taken_out_of("nothing to see"), None);
//! ```
//!
//! Only what is known is found. Another secret that a command printed or a
//! file held stays as it is.
//!
//! It is a value and holds no state that changes, so it is not an actor.
//! Sign-in tokens are replaced about once an hour: ask for the secrets each
//! time something is saved, and do not keep them. What is kept is a
//! [`SecretSource`], which is asked.
//!
//! [`ActonAI::secrets`]: crate::facade::ActonAI::secrets

use crate::config::redact::REDACTED;
use crate::config::{ActonAIConfig, NamedProviderConfig, WebSearchFileConfig};
use crate::llm::ProviderConfig;
use crate::messages::{Content, ContentPart, Message};
use crate::providers::ProviderLocation;
use crate::record::writer::LiveSecrets;
use crate::tools::builtins::SearchProvider;
use serde_json::Value;
use std::sync::Arc;

/// The shortest secret that is looked for. Replacing every `x` would say
/// more about a key than the key does.
const SHORTEST: usize = 8;

/// The longest key that can still be a word somebody made up.
const LONGEST_MADE_UP: usize = 24;

/// What people and the guides of local servers write where a key is asked
/// for and none is needed. Shorter ones, such as `ollama` or `none`, are
/// never looked for.
const PLACEHOLDERS: [&str; 8] = [
    "lm-studio",
    "no-key-needed",
    "no-key-required",
    "not-needed",
    "not-required",
    "not_needed",
    "placeholder",
    "sk-no-key-required",
];

/// Keys and tokens that must not be written down. See the
/// [module documentation](self).
#[derive(Clone, Default, PartialEq, Eq)]
pub struct Secrets {
    /// The longest first, so that one that begins with another is replaced
    /// whole.
    known: Arc<[String]>,
}

impl std::fmt::Debug for Secrets {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Secrets({} known)", self.known.len())
    }
}

impl Secrets {
    /// These secrets. One shorter than eight characters is left out: it is
    /// no key, and taking it out would eat the text.
    #[must_use]
    pub fn new(known: impl IntoIterator<Item = impl Into<String>>) -> Self {
        let mut known: Vec<String> = known
            .into_iter()
            .map(Into::into)
            .filter(|secret: &String| secret.len() >= SHORTEST)
            .collect();
        known.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        known.dedup();
        Self {
            known: known.into(),
        }
    }

    /// The keys a runtime is launched with: those of its providers, and of
    /// its search service when one is set. A search section that cannot be
    /// resolved is the launch's to report.
    ///
    /// A provider's key that is no secret is left out: see [`is_made_up`].
    pub(crate) fn at_launch<'a>(
        providers: impl IntoIterator<Item = &'a ProviderConfig>,
        search: Option<&WebSearchFileConfig>,
    ) -> Self {
        let search = search.cloned().unwrap_or_default();
        let search = SearchProvider::from_config(&search, |name| std::env::var(name).ok()).ok();
        let search = search
            .as_ref()
            .and_then(SearchProvider::api_key)
            .map(str::to_string);
        Self::new(
            providers
                .into_iter()
                .filter(|config| !is_made_up(&config.api_key, &ProviderLocation::of(config)))
                .map(|config| config.api_key.clone())
                .chain(search),
        )
    }

    /// These secrets and `more`.
    #[must_use]
    pub fn and(&self, more: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self::new(
            self.known
                .iter()
                .cloned()
                .chain(more.into_iter().map(Into::into)),
        )
    }

    /// The secrets themselves, for a writer that has its own way of finding
    /// them.
    pub(crate) fn to_vec(&self) -> Vec<String> {
        self.known.to_vec()
    }

    /// `text` with every known secret replaced. `None` when it holds none,
    /// which is nearly always.
    #[must_use]
    pub fn taken_out_of(&self, text: &str) -> Option<String> {
        self.known
            .iter()
            .fold(None, |cleaned: Option<String>, secret| {
                let so_far = cleaned.as_deref().unwrap_or(text);
                if so_far.contains(secret.as_str()) {
                    Some(so_far.replace(secret.as_str(), REDACTED))
                } else {
                    cleaned
                }
            })
    }

    /// As [`taken_out_of`](Self::taken_out_of), for a piece of a longer text
    /// that was cut before it, after it or both. A cut can fall inside a
    /// secret, so what the piece begins or ends with there is replaced too
    /// when it is part of one. Fewer than eight characters are left.
    pub(crate) fn taken_out_of_piece(&self, text: &str, cut: Cut) -> Option<String> {
        if cut.before
            && cut.after
            && text.len() >= SHORTEST
            && self.known.iter().any(|secret| secret.contains(text))
        {
            return Some(REDACTED.to_string());
        }
        let ends = |parts: &dyn Fn(&str, usize) -> bool| {
            let longest = |secret: &String| {
                (SHORTEST..=secret.len().min(text.len()))
                    .rev()
                    .find(|length| parts(secret, *length))
            };
            self.known.iter().filter_map(longest).max().unwrap_or(0)
        };
        let after = ends(&|secret, length| {
            let part = secret.get(..length);
            cut.after && part.is_some_and(|part| text.ends_with(part))
        });
        let before = ends(&|secret, length| {
            let part = secret.get(secret.len() - length..);
            cut.before && part.is_some_and(|part| text.starts_with(part))
        });
        if before == 0 && after == 0 {
            return self.taken_out_of(text);
        }
        let inner = text.get(before..text.len() - after).unwrap_or_default();
        let inner = self
            .taken_out_of(inner)
            .unwrap_or_else(|| inner.to_string());
        let mark = |cut: usize| if cut > 0 { REDACTED } else { "" };
        Some(format!("{}{inner}{}", mark(before), mark(after)))
    }

    /// Whether a known secret stands in one of the texts of `value`: in a
    /// text or in the name of a field. One written into a pattern counts
    /// too, where a backslash can stand before any sign that is no letter.
    pub(crate) fn are_in(&self, value: &Value) -> bool {
        match value {
            Value::String(text) => self.are_in_text(text),
            Value::Array(items) => items.iter().any(|item| self.are_in(item)),
            Value::Object(fields) => fields
                .iter()
                .any(|(name, field)| self.are_in_text(name) || self.are_in(field)),
            Value::Null | Value::Bool(_) | Value::Number(_) => false,
        }
    }

    /// As [`are_in`](Self::are_in), for one text.
    pub(crate) fn are_in_text(&self, text: &str) -> bool {
        let holds = |text: &str| self.known.iter().any(|secret| text.contains(&**secret));
        holds(text) || (text.contains('\\') && holds(&text.replace('\\', "")))
    }

    /// `message` as it can be saved: every known secret replaced in its
    /// text and in the arguments of its tool calls, down to the names of
    /// their fields.
    ///
    /// The reasoning a provider wants handed back can be signed, and a
    /// provider refuses it when a word of it was changed. Where it holds a
    /// secret it is left out whole.
    ///
    /// Everything else stays as it is, so a model gets its tool work back
    /// when the chat is opened again.
    #[must_use]
    pub fn clean(&self, message: &Message) -> Message {
        let mut cleaned = message.clone();
        if self.known.is_empty() {
            return cleaned;
        }
        let clean = |text: &str| self.taken_out_of(text);
        if clean(&message.text()).is_some() {
            let mut content = Content::default();
            for part in message.content.parts() {
                match part {
                    ContentPart::Text(text) => {
                        content.push_text(clean(text).unwrap_or_else(|| text.clone()));
                    }
                    other => content.push(other.clone()),
                }
            }
            cleaned.content = content;
        }
        for call in cleaned.tool_calls.iter_mut().flatten() {
            clean_value(&mut call.arguments, &clean);
        }
        let told = cleaned.reasoning_state.iter_mut().any(|state| {
            clean(&state.text).is_some()
                || state.items.iter_mut().any(|item| {
                    let before = item.clone();
                    clean_value(item, &clean);
                    *item != before
                })
        });
        if told {
            cleaned.reasoning_state = None;
        }
        cleaned
    }
}

/// Where a piece of a longer text was cut off.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Cut {
    /// More of the same text stood before it.
    pub(crate) before: bool,
    /// More of the same text comes after it.
    pub(crate) after: bool,
}

/// Where the secrets are asked for, each time something is written down.
///
/// Whoever writes for longer than a moment holds this and not [`Secrets`]:
/// the keys of a runtime stay the same, but sign-in tokens are replaced
/// about once an hour. [`ActonAI::secret_source`] gives that of a runtime.
/// A program that writes without one makes it from the person's
/// configuration with [`from_config`](Self::from_config).
///
/// The default knows none. It is for a test, or for a program that has no
/// keys.
///
/// [`ActonAI::secret_source`]: crate::facade::ActonAI::secret_source
#[derive(Debug, Clone, Default)]
pub struct SecretSource {
    keys: Secrets,
    sign_in: LiveSecrets,
}

impl SecretSource {
    pub(crate) fn new(keys: Secrets, sign_in: LiveSecrets) -> Self {
        Self { keys, sign_in }
    }

    /// The keys `config` names, read as a launch reads them: from the
    /// environment, from a key file, or as written.
    #[must_use]
    pub fn from_config(config: &ActonAIConfig) -> Self {
        let providers: Vec<ProviderConfig> = config
            .providers
            .values()
            .map(NamedProviderConfig::to_provider_config)
            .collect();
        Secrets::at_launch(&providers, config.web_search.as_ref()).into()
    }

    /// The tokens of this ChatGPT sign-in too.
    #[cfg(any(feature = "tls-ring", feature = "fips"))]
    #[must_use]
    pub fn with_sign_in(mut self, chatgpt: crate::chatgpt::ChatGpt) -> Self {
        self.sign_in = LiveSecrets::from(chatgpt);
        self
    }

    /// The secrets as they are at this moment. Sign-in tokens are read from
    /// the disk.
    #[must_use = "the secrets are taken out of nothing by themselves"]
    pub async fn now(&self) -> Secrets {
        self.keys.and(self.sign_in.now().await)
    }
}

impl From<Secrets> for SecretSource {
    /// These, and no others later.
    fn from(keys: Secrets) -> Self {
        Self::new(keys, LiveSecrets::default())
    }
}

/// Whether a provider's key is a word somebody put there because the
/// server asks for none, such as `lm-studio` or `not-needed`.
///
/// Such a word is no secret, and people use it when they talk about the
/// server. On this machine it is any short one made of lowercase letters,
/// dashes and underscores: a key that was generated has a digit or a
/// capital in it. On a private network it is only one of [`PLACEHOLDERS`],
/// because a server there can check its key, and somebody may have chosen a
/// plain word for it. Anywhere else every key is a secret.
fn is_made_up(key: &str, location: &ProviderLocation) -> bool {
    match location {
        ProviderLocation::ThisMachine => {
            PLACEHOLDERS.contains(&key)
                || (key.len() <= LONGEST_MADE_UP
                    && key
                        .bytes()
                        .all(|byte| byte.is_ascii_lowercase() || matches!(byte, b'-' | b'_')))
        }
        ProviderLocation::PrivateNetwork { .. } => PLACEHOLDERS.contains(&key),
        _ => false,
    }
}

/// Applies `clean` to every text in a value: each text, and each name of
/// a field. `clean` gives `None` for a text it leaves as it is.
pub(crate) fn clean_value(value: &mut Value, clean: &impl Fn(&str) -> Option<String>) {
    match value {
        Value::String(text) => {
            if let Some(cleaned) = clean(text) {
                *text = cleaned;
            }
        }
        Value::Array(items) => {
            for item in items {
                clean_value(item, clean);
            }
        }
        Value::Object(fields) => {
            *fields = std::mem::take(fields)
                .into_iter()
                .map(|(name, mut field)| {
                    clean_value(&mut field, clean);
                    (clean(&name).unwrap_or(name), field)
                })
                .collect();
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: &str = "sk-made-up-0123456789abcdef";

    #[test]
    fn a_secret_a_cut_falls_into_is_taken_out_on_both_sides() {
        let secrets = Secrets::new(["sk-made-up", KEY]);
        let piece = |text: &str, before, after| {
            let cleaned = secrets.taken_out_of_piece(text, Cut { before, after });
            cleaned.unwrap_or_else(|| text.to_string())
        };
        for cut in SHORTEST..KEY.len() {
            let start = format!("KEY={}", &KEY[..cut]);
            assert_eq!(piece(&start, false, true), "KEY=[redacted]", "{cut}");
            let end = format!("{} is it", &KEY[KEY.len() - cut..]);
            assert_eq!(piece(&end, true, false), "[redacted] is it", "{cut}");
        }
        assert_eq!(piece(&KEY[2..12], true, true), "[redacted]");
        let several = format!("{} {KEY} é {}", &KEY[9..], &KEY[..9]);
        assert_eq!(
            piece(&several, true, true),
            "[redacted] [redacted] é [redacted]"
        );
        // Where nothing was cut, a part of a secret is a text of its own.
        assert_eq!(piece(&KEY[..9], true, false), &KEY[..9]);
        assert_eq!(piece(&KEY[11..], false, true), &KEY[11..]);
        // Too little of it to say anything.
        assert_eq!(piece("KEY=sk-made", false, true), "KEY=sk-made");
    }

    #[test]
    fn a_secret_that_begins_with_another_is_replaced_whole() {
        let secrets = Secrets::new(["sk-made-up", KEY]);
        assert_eq!(
            secrets.taken_out_of(&format!("a {KEY} b sk-made-up c")),
            Some("a [redacted] b [redacted] c".to_string())
        );
    }

    #[test]
    fn what_is_too_short_to_be_a_key_is_left_alone() {
        let secrets = Secrets::new(["ollama", ""]);
        assert_eq!(secrets, Secrets::default());
        assert_eq!(secrets.taken_out_of("ollama is up"), None);
        assert_eq!(secrets.and([KEY]), Secrets::new([KEY]));
    }

    #[test]
    fn a_word_given_to_a_server_of_ones_own_is_no_secret() {
        let provider = |address: &str, key: &str| {
            let mut config = ProviderConfig::openai_compatible(address, "m");
            config.api_key = key.to_string();
            config
        };
        // A service that needs no key, whatever the environment holds.
        let search = WebSearchFileConfig {
            provider: Some("duckduckgo".to_string()),
            ..WebSearchFileConfig::default()
        };
        let known = |address: &str, key: &str| {
            Secrets::at_launch([&provider(address, key)], Some(&search)).to_vec()
        };
        let near = "http://127.0.0.1:1234/v1";
        let network = "http://192.168.1.20:8080/v1";
        for word in PLACEHOLDERS {
            for address in [near, network] {
                assert!(known(address, word).is_empty(), "{word} at {address}");
            }
            // Beyond one's own network somebody checks it.
            assert_eq!(known("https://api.example.com/v1", word), [word]);
        }
        // A server on the network may check the plain word it was given.
        assert!(known(near, "open-sesame").is_empty());
        assert_eq!(known(network, "open-sesame"), ["open-sesame"]);
        // A key that was generated is one, wherever it is used.
        for key in [
            KEY,
            "abcdefgh1",
            "abcdefghI",
            "correct-horse-battery-staple",
        ] {
            for address in [near, network] {
                assert_eq!(known(address, key), [key]);
            }
        }
    }

    #[test]
    fn reasoning_that_holds_a_secret_is_left_out_and_any_other_kept() {
        let reasoned = |text: &str| {
            let mut message = Message::assistant("Done.");
            message.reasoning_state = Some(acton_llm::ReasoningState::new(
                "p",
                vec![serde_json::json!({ "thinking": text, "signature": "s" })],
            ));
            message
        };
        let secrets = Secrets::new([KEY]);

        let kept = reasoned("They want a list.");
        assert_eq!(secrets.clean(&kept), kept);
        let told = secrets.clean(&reasoned(&format!("The key is {KEY}.")));
        assert_eq!(told, Message::assistant("Done."));
        // Some providers send only the part a person can read.
        let mut readable = reasoned("They want a list.");
        if let Some(state) = &mut readable.reasoning_state {
            state.text = format!("The key is {KEY}.");
        }
        assert_eq!(secrets.clean(&readable), Message::assistant("Done."));
    }

    #[test]
    fn nothing_prints_a_secret() {
        assert_eq!(format!("{:?}", Secrets::new([KEY])), "Secrets(1 known)");
    }
}
