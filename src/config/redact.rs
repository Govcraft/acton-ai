//! Takes credentials out of configuration before it is printed or stored.
//!
//! A config has fields that are credentials by name, and those are replaced
//! outright where the config is scrubbed. This module covers the places a
//! credential can hide in a field that is not one: a URL with a password in
//! it, a command-line argument, a provider-specific request field.
//!
//! The rules are deliberately about shape and name, and they err towards
//! removing too much. A long run of mixed letters and digits is taken for a
//! credential wherever it stands. What the rules cannot see is a secret
//! with nothing to mark it: a short or word-like value given as a bare
//! argument. The documentation says to keep secrets in environment
//! variables for that reason.

use crate::messages::{Content, ContentPart, Message};
use serde_json::Value;

/// What a removed value is replaced with.
pub(crate) const REDACTED: &str = "[redacted]";

/// The keys a runtime calls its services with, for whoever writes down what
/// it did: a shell command can print one, and its output is recorded.
#[derive(Clone, Default)]
pub(crate) struct Keys(Vec<String>);

impl Keys {
    /// The providers' keys, and the search service's when one is set. A
    /// search section that cannot be resolved is the launch's to report.
    pub(crate) fn of(
        providers: impl IntoIterator<Item = String>,
        search: Option<&crate::config::WebSearchFileConfig>,
    ) -> Self {
        let mut keys: Vec<String> = providers.into_iter().collect();
        let search = search.cloned().unwrap_or_default();
        if let Ok(provider) = crate::tools::builtins::SearchProvider::from_config(&search, |name| {
            std::env::var(name).ok()
        }) {
            keys.extend(provider.api_key().map(str::to_string));
        }
        keys.retain(|key| !key.is_empty());
        keys.sort();
        keys.dedup();
        Self(keys)
    }

    /// The keys themselves.
    pub(crate) fn to_vec(&self) -> Vec<String> {
        self.0.clone()
    }
}

/// Says how many there are and nothing about them.
impl std::fmt::Debug for Keys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Keys({} {REDACTED})", self.0.len())
    }
}

/// Words that mark a name as holding a credential.
const SECRET_WORDS: [&str; 24] = [
    "key",
    "apikey",
    "token",
    "secret",
    "secrets",
    "password",
    "passwords",
    "passwd",
    "passphrase",
    "pass",
    "pwd",
    "pw",
    "cred",
    "creds",
    "jwt",
    "auth",
    "authorization",
    "credential",
    "credentials",
    "bearer",
    "signature",
    "sig",
    "cookie",
    "pat",
];

/// How well-known credentials begin.
const TOKEN_PREFIXES: [&str; 13] = [
    // A JSON Web Token: base64 of `{"`.
    "eyJ",
    "sk-",
    "sk_",
    "ghp_",
    "gho_",
    "ghs_",
    "ghu_",
    "github_pat_",
    "glpat-",
    "xoxb-",
    "xoxp-",
    "xoxa-",
    "AKIA",
];

/// Whether a field, flag or query parameter is named like a credential.
///
/// The name is split into words at punctuation and at a change to upper
/// case, so `api_key`, `x-api-key` and `apiKey` all match on `key`, while
/// `max_tokens` and `top_k` do not match anything.
pub(crate) fn is_secret_name(name: &str) -> bool {
    let mut word = String::new();
    let mut words: Vec<String> = Vec::new();
    let mut previous_lower = false;
    for c in name.chars() {
        let boundary = !c.is_alphanumeric() || (c.is_uppercase() && previous_lower);
        if boundary && !word.is_empty() {
            words.push(std::mem::take(&mut word));
        }
        if c.is_alphanumeric() {
            word.extend(c.to_lowercase());
        }
        previous_lower = c.is_lowercase();
    }
    if !word.is_empty() {
        words.push(word);
    }
    words
        .iter()
        .any(|word| SECRET_WORDS.contains(&word.as_str()))
}

/// Whether a value begins the way a well-known credential does.
fn looks_like_a_token(value: &str) -> bool {
    let value = value.trim();
    let bearer = value
        .get(..7)
        .is_some_and(|start| start.eq_ignore_ascii_case("bearer "));
    bearer
        || TOKEN_PREFIXES
            .iter()
            .any(|prefix| value.starts_with(prefix) && value.len() > prefix.len() + 8)
}

/// Whether a value has the look of a generated credential: letters, digits,
/// `-` and `_` only, with letters and digits mixed together through most of
/// it.
///
/// The value is read in the pieces between `-` and `_`, and only pieces
/// holding both a letter and a digit count. That is what tells a key from a
/// name: `claude-sonnet-4-20250514` and `x86_64-unknown-linux-gnu` have
/// almost none, a hex digest or a random token is one long piece of it.
/// Paths, hosts and package names have other punctuation and never match.
/// Identifiers such as UUIDs and commit hashes do match, and are removed
/// with the rest: losing one from a printed config costs less than printing
/// a key.
fn looks_generated(value: &str) -> bool {
    const SHORTEST: usize = 20;
    const FEWEST_MIXED: usize = 16;

    if value.len() < SHORTEST
        || !value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return false;
    }
    let mixed: usize = value
        .split(['-', '_'])
        .filter(|piece| {
            piece.chars().any(|c| c.is_ascii_digit())
                && piece.chars().any(|c| c.is_ascii_alphabetic())
        })
        .map(str::len)
        .sum();
    mixed >= FEWEST_MIXED
}

/// Removes the credentials a URL can carry: the user and password before
/// the host, the value of any query parameter named like a credential, and
/// any part of the path that is a credential by its look or by the name of
/// the part before it, as in `/token/abc`.
///
/// Text that is not a URL is returned unchanged, so this is safe to call on
/// a field that only sometimes holds one.
pub(crate) fn url(text: &str) -> String {
    url_without(text, Generated::Removed)
}

/// What becomes of a value that only looks generated: a UUID, a hash, or a
/// key with nothing else to mark it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Generated {
    /// It is removed. Right for a printed config, where losing an id costs
    /// less than printing a key.
    Removed,
    /// It stays. Right for text that has to keep meaning what it meant,
    /// where an order number is as likely as a key.
    Kept,
}

/// [`url`], with a say over values that only look generated.
fn url_without(text: &str, generated: Generated) -> String {
    let removed = |value: &str| generated == Generated::Removed && looks_generated(value);
    let Ok(mut parsed) = url::Url::parse(text) else {
        return text.to_string();
    };
    let mut changed = false;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        // Both go: a token is as often the user name as the password.
        let cleared = parsed.set_password(None).is_ok() && parsed.set_username("redacted").is_ok();
        if !cleared {
            return REDACTED.to_string();
        }
        changed = true;
    }
    if let Some(segments) = parsed.path_segments() {
        let segments: Vec<String> = segments.map(str::to_string).collect();
        let mut after_secret_name = false;
        let cleaned: Vec<String> = segments
            .iter()
            .map(|segment| {
                let secret = !segment.is_empty()
                    && (after_secret_name || looks_like_a_token(segment) || removed(segment));
                after_secret_name = is_secret_name(segment);
                if secret {
                    "redacted".to_string()
                } else {
                    segment.clone()
                }
            })
            .collect();
        if cleaned != segments {
            match parsed.path_segments_mut() {
                Ok(mut path) => {
                    path.clear().extend(&cleaned);
                }
                Err(()) => return REDACTED.to_string(),
            }
            changed = true;
        }
    }
    if parsed.query().is_some() {
        let mut query_changed = false;
        let pairs: Vec<(String, String)> = parsed
            .query_pairs()
            .map(|(name, value)| {
                if is_secret_name(&name) || looks_like_a_token(&value) || removed(&value) {
                    query_changed = true;
                    (name.into_owned(), REDACTED.to_string())
                } else {
                    (name.into_owned(), value.into_owned())
                }
            })
            .collect();
        if query_changed {
            parsed.query_pairs_mut().clear().extend_pairs(pairs);
            changed = true;
        }
    }
    if changed {
        parsed.to_string()
    } else {
        // Untouched text is returned as written, not as the parser would
        // spell it.
        text.to_string()
    }
}

/// Removes credentials from a command's arguments.
///
/// Covers `--token VALUE`, `--token=VALUE`, `NAME=VALUE` with a name like a
/// credential, at any depth as in `--env=API_KEY=VALUE`, a header such as
/// `Authorization: Bearer VALUE`, a URL with credentials in it, and a value
/// that looks like a credential on its own.
pub(crate) fn arguments(arguments: &[String]) -> Vec<String> {
    let mut cleaned = Vec::with_capacity(arguments.len());
    let mut value_of_secret_flag = false;
    for argument in arguments {
        if value_of_secret_flag {
            value_of_secret_flag = false;
            cleaned.push(REDACTED.to_string());
            continue;
        }
        if argument.starts_with('-') && !argument.contains('=') && is_secret_name(argument) {
            value_of_secret_flag = true;
            cleaned.push(argument.clone());
            continue;
        }
        cleaned.push(argument_alone(argument));
    }
    cleaned
}

/// One argument, read without its neighbours.
fn argument_alone(argument: &str) -> String {
    if looks_like_a_token(argument) || looks_generated(argument) {
        return REDACTED.to_string();
    }
    // Before anything is split at `=`: a URL's query is full of them, and
    // its user and password come before the first.
    if is_a_url(argument) {
        return url(argument);
    }
    if let Some((name, value)) = header(argument) {
        return if is_secret_name(name) || looks_like_a_token(value) || looks_generated(value) {
            format!("{name}: {REDACTED}")
        } else {
            argument.to_string()
        };
    }
    if let Some((name, value)) = argument.split_once('=') {
        return if is_secret_name(name) {
            format!("{name}={REDACTED}")
        } else {
            // The value can be a whole argument of its own.
            format!("{name}={}", argument_alone(value))
        };
    }
    argument.to_string()
}

/// Whether text is a URL with a host, as opposed to anything else with a
/// colon in it.
fn is_a_url(text: &str) -> bool {
    url::Url::parse(text).is_ok_and(|parsed| parsed.has_host())
}

/// Reads `Name: value`, the way an HTTP header is written on a command
/// line.
fn header(argument: &str) -> Option<(&str, &str)> {
    let (name, value) = argument.split_once(':')?;
    let named = !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
    let value = value.strip_prefix(' ')?.trim();
    (named && !value.is_empty()).then_some((name, value))
}

/// Text with the credentials taken out of it, and what was found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Prose {
    /// The text, with each credential replaced by [`REDACTED`].
    pub(crate) text: String,
    /// How many values were replaced.
    pub(crate) removed: usize,
    /// How many values were left that only look generated: an id, a hash,
    /// or a key with nothing else to mark it.
    pub(crate) generated: usize,
}

/// Names that hold a credential when written `name: value`, even as a
/// single word. Other single words, `key` or `token`, are too often prose.
const SECRET_LABELS: [&str; 5] = [
    "authorization",
    "password",
    "passwd",
    "passphrase",
    "cookie",
];

/// Whether a value reads as an ordinary word: letters only, all in one
/// case or with a capital at the front. A credential has a digit in it, or
/// `=`, `+` or `/`, or capitals part of the way through.
fn reads_as_a_word(value: &str) -> bool {
    let letter = |c: char| c.is_alphabetic() || c == '-';
    let Some(first) = value.chars().next().filter(|c| c.is_alphabetic()) else {
        return false;
    };
    let rest = &value[first.len_utf8()..];
    value.chars().all(letter)
        && (rest.chars().all(|c| c.is_lowercase() || c == '-')
            || value.chars().all(|c| c.is_uppercase() || c == '-'))
}

/// Removes credentials from text a person or a program wrote, and leaves
/// the rest exactly as it was.
///
/// Removed: each of `known` wherever it appears, a value after `Bearer` or
/// `Basic` unless it reads as a word and no `Authorization` label comes
/// first, a value that begins the way a well-known credential does,
/// `NAME=VALUE` and `"name": "value"` with a name like a credential,
/// `name: value` where the name is unmistakable, and the credentials a URL
/// carries. A value that only looks generated is kept and counted: in a
/// customer's message it is as likely an order number as a key.
///
/// This finds what is marked as a credential. A password with nothing to
/// mark it, and private data of any kind, pass through.
pub(crate) fn prose(text: &str, known: &[String]) -> Prose {
    use regex::{Captures, Regex};
    use std::sync::LazyLock;

    static SCHEME: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(authorization\s*[:=]\s*)?((?:bearer|basic)\s+)([A-Za-z0-9._~+/=-]{8,})")
            .expect("a valid pattern")
    });
    static QUOTED: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r#"("([^"\\]{1,64})"\s*:\s*")([^"\\]+)(")"#).expect("a valid pattern")
    });
    static LABELLED: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"\b([A-Za-z][A-Za-z0-9_-]*)(\s*:[ \t]*)([^\s,;]+)").expect("a valid pattern")
    });
    static WORD: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#"[^\s"'`<>()\[\]{},;]+"#).expect("a valid pattern"));

    let mut removed = 0;
    let mut generated = 0;
    let mut cleaned = text.to_string();
    for secret in known.iter().filter(|secret| secret.len() >= 8) {
        removed += cleaned.matches(secret.as_str()).count();
        cleaned = cleaned.replace(secret.as_str(), REDACTED);
    }
    let cleaned = SCHEME.replace_all(&cleaned, |found: &Captures<'_>| {
        // A full stop after the value ends the sentence, not the value.
        let value = found[3].trim_end_matches('.');
        // "A basic question" and "bearer instruments" are English. What
        // follows the word is a credential when a header says so, or when
        // it does not read as a word.
        if found.get(1).is_none() && reads_as_a_word(value) {
            return found[0].to_string();
        }
        removed += 1;
        let label = found.get(1).map_or("", |label| label.as_str());
        let stop = &found[3][value.len()..];
        format!("{label}{}{REDACTED}{stop}", &found[2])
    });
    let cleaned = QUOTED.replace_all(&cleaned, |found: &Captures<'_>| {
        if is_secret_name(&found[2]) && &found[3] != REDACTED {
            removed += 1;
            format!("{}{REDACTED}{}", &found[1], &found[4])
        } else {
            found[0].to_string()
        }
    });
    let cleaned = LABELLED.replace_all(&cleaned, |found: &Captures<'_>| {
        let (name, value) = (&found[1], &found[3]);
        let unmistakable = SECRET_LABELS.contains(&name.to_lowercase().as_str())
            || (is_secret_name(name) && name.contains(['-', '_']));
        let scheme = value.eq_ignore_ascii_case("bearer") || value.eq_ignore_ascii_case("basic");
        // `https://host` is a word with a colon in it, not a label.
        if unmistakable && !scheme && value != REDACTED && !value.starts_with("//") {
            removed += 1;
            format!("{name}{}{REDACTED}", &found[2])
        } else {
            found[0].to_string()
        }
    });
    let cleaned = WORD.replace_all(&cleaned, |found: &Captures<'_>| {
        let word = &found[0];
        if word.contains(REDACTED) {
            return word.to_string();
        }
        if is_a_url(word) {
            let without = url_without(word, Generated::Kept);
            if without != word {
                removed += 1;
            }
            return without;
        }
        if let Some((name, value)) = word.split_once('=') {
            if is_secret_name(name) && !value.is_empty() {
                removed += 1;
                return format!("{name}={REDACTED}");
            }
        }
        // A sentence ends its last word with punctuation that is not part
        // of the value.
        let value = word.trim_end_matches(['.', ':', '!', '?']);
        if looks_like_a_token(value) {
            removed += 1;
            return format!("{REDACTED}{}", &word[value.len()..]);
        }
        if looks_generated(value) {
            generated += 1;
        }
        word.to_string()
    });
    Prose {
        text: cleaned.into_owned(),
        removed,
        generated,
    }
}

/// Removes credentials from a JSON value, at any depth: the value of every
/// field named like a credential, and every string that begins the way a
/// well-known credential does or is a URL carrying one.
pub(crate) fn json(value: &mut Value) {
    match value {
        Value::Object(fields) => {
            for (name, field) in fields.iter_mut() {
                if is_secret_name(name) && !field.is_null() {
                    *field = Value::String(REDACTED.to_string());
                } else {
                    json(field);
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(json),
        Value::String(text) => {
            if looks_like_a_token(text) {
                *text = REDACTED.to_string();
            } else {
                *text = url(text);
            }
        }
        _ => {}
    }
}

/// The shortest secret that is looked for in what a tool returned.
/// Replacing every `x` would say more about a key than the key does.
const SHORTEST_KNOWN_SECRET: usize = 8;

/// Those of the secrets a run knows that are long enough to look for.
fn long_enough(known: &[String]) -> Vec<&str> {
    known
        .iter()
        .map(String::as_str)
        .filter(|secret| secret.len() >= SHORTEST_KNOWN_SECRET)
        .collect()
}

/// A turn's messages as a session stores them: every occurrence of a secret
/// the run knows, such as a provider's key or a saved sign-in token, is
/// replaced with [`REDACTED`].
///
/// A command such as `env` can print the very key the run is using, and a
/// kept tool result, or the note of a command the person ran, would put it
/// in the session database. This is the same replacement a run record gets
/// when it is written. It covers the text of every message, a tool result's
/// included, and the arguments of a call. Messages with nothing of the kind
/// are returned as they are.
pub(crate) fn stored(messages: &[Message], known: &[String]) -> Vec<Message> {
    let known = long_enough(known);
    if known.is_empty() {
        return messages.to_vec();
    }
    let clean = |text: &str| without(text, &known);
    messages
        .iter()
        .map(|message| {
            let holds = |text: &str| known.iter().any(|secret| text.contains(secret));
            let mut stored = message.clone();
            if holds(&message.text()) {
                let mut content = Content::default();
                for part in message.content.parts() {
                    match part {
                        ContentPart::Text(text) => content.push_text(clean(text)),
                        other => content.push(other.clone()),
                    }
                }
                stored.content = content;
            }
            for call in stored.tool_calls.iter_mut().flatten() {
                clean_value(&mut call.arguments, &holds, &clean);
            }
            stored
        })
        .collect()
}

/// One text as a session stores it. See [`stored`].
pub(crate) fn stored_text(text: &str, known: &[String]) -> String {
    without(text, &long_enough(known))
}

/// `text` with each of the `known` secrets in it replaced.
fn without(text: &str, known: &[&str]) -> String {
    known.iter().fold(text.to_string(), |text, secret| {
        text.replace(secret, REDACTED)
    })
}

/// Cleans every string in `value`, keys included.
fn clean_value(value: &mut Value, holds: &impl Fn(&str) -> bool, clean: &impl Fn(&str) -> String) {
    match value {
        Value::String(text) if holds(text) => *text = clean(text),
        Value::Array(items) => {
            for item in items {
                clean_value(item, holds, clean);
            }
        }
        Value::Object(fields) => {
            let cleaned = std::mem::take(fields)
                .into_iter()
                .map(|(name, mut field)| {
                    clean_value(&mut field, holds, clean);
                    (if holds(&name) { clean(&name) } else { name }, field)
                })
                .collect();
            *fields = cleaned;
        }
        _ => {}
    }
}

/// A value that is used as it is and never printed.
///
/// The word a person types to let a loosening through is for their eyes
/// on their screen. A type that holds it derives `Debug` like any other,
/// and a log line or a failed assertion that printed it would put it
/// where a model, or anyone reading the log, could pick it up. Wrapped in
/// this, it prints as `…`.
#[derive(Clone, Default, PartialEq, Eq)]
pub(crate) struct Unprinted<T>(pub(crate) T);

impl<T> std::fmt::Debug for Unprinted<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("…")
    }
}

impl<T> std::ops::Deref for Unprinted<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> From<T> for Unprinted<T> {
    fn from(value: T) -> Self {
        Self(value)
    }
}

impl PartialEq<&str> for Unprinted<String> {
    fn eq(&self, other: &&str) -> bool {
        self.0 == *other
    }
}

impl PartialEq<str> for Unprinted<String> {
    fn eq(&self, other: &str) -> bool {
        self.0 == other
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json as value;

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_string()).collect()
    }

    fn cleaned(text: &str) -> String {
        prose(text, &[]).text
    }

    #[test]
    fn prose_loses_what_is_marked_as_a_credential_and_nothing_else() {
        for (written, wanted) in [
            (
                "curl -H 'Authorization: Bearer abc123def456ghi' https://api.example.com/v1",
                "curl -H 'Authorization: Bearer [redacted]' https://api.example.com/v1",
            ),
            (
                "Authorization: Basic dXNlcjpwYXNzd29yZA== and authorization: bearer plainlookingword",
                "Authorization: Basic [redacted] and authorization: bearer [redacted]",
            ),
            (
                "It sent Bearer AbCdEfGhIjKlMnOp, then basic dXNlcjpwYXNz.",
                "It sent Bearer [redacted], then basic [redacted].",
            ),
            (
                "It says 401 for Bearer abc123def456ghi789. Then it stops.",
                "It says 401 for Bearer [redacted]. Then it stops.",
            ),
            (
                "My key is sk-live-0123456789abcdef. Why is it refused?",
                "My key is [redacted]. Why is it refused?",
            ),
            (
                "export API_KEY=hunter2hunter2 && ./deploy --token=abcd1234",
                "export API_KEY=[redacted] && ./deploy --token=[redacted]",
            ),
            (
                r#"{"user": "ada", "password": "correct horse", "note": "hi"}"#,
                r#"{"user": "ada", "password": "[redacted]", "note": "hi"}"#,
            ),
            (
                "x-api-key: 9f8e7d6c\npassword: hunter2\nsubject: hello",
                "x-api-key: [redacted]\npassword: [redacted]\nsubject: hello",
            ),
            (
                "clone https://ada:s3cret@git.example.com/repo.git?ref=main please",
                "clone https://redacted@git.example.com/repo.git?ref=main please",
            ),
        ] {
            assert_eq!(cleaned(written), wanted);
        }
    }

    #[test]
    fn prose_that_only_mentions_credentials_is_left_as_written() {
        for written in [
            "I have a basic question about billing.",
            "Basic understanding of bearer instruments is assumed. BASIC PROGRAMMING too.",
            "The bearer certificates-of-deposit desk said so.",
            "The key: understanding recursion. What is a token: a unit of text?",
            "Reset my password please, the auth page says max_tokens=100.",
            "Why does https://shop.example.com/orders/1234?page=2 time out?",
            "Use claude-sonnet-4-20250514 on x86_64-unknown-linux-gnu.",
            "line one\n\tline two  with   spaces\n",
        ] {
            assert_eq!(prose(written, &[]).removed, 0, "{written}");
            assert_eq!(cleaned(written), written);
        }
    }

    #[test]
    fn a_value_that_only_looks_generated_is_kept_and_counted() {
        let order = "Where is order 3f2c9a7e-51b4-4c8d-9e2a-7b6d5c4f3a21? \
                     See https://shop.example.com/orders/3f2c9a7e51b44c8d9e2a7b6d5c4f3a21";

        let found = prose(order, &[]);

        assert_eq!(found.text, order);
        assert_eq!(found.removed, 0);
        // The id on its own. The one inside the URL is part of a longer word.
        assert_eq!(found.generated, 1);
    }

    #[test]
    fn a_known_secret_is_removed_wherever_it_stands() {
        let known = strings(&["plainlookingsecret"]);

        let found = prose(
            "it printed plainlookingsecret twice: plainlookingsecret",
            &known,
        );

        assert_eq!(found.text, "it printed [redacted] twice: [redacted]");
        assert_eq!(found.removed, 2);
    }

    #[test]
    fn names_are_read_a_word_at_a_time() {
        for secret in [
            "api_key",
            "x-api-key",
            "apiKey",
            "API_KEY",
            "--token",
            "access_token",
            "Authorization",
            "client_secret",
            "GITHUB_PAT",
        ] {
            assert!(is_secret_name(secret), "{secret}");
        }
        for plain in ["max_tokens", "top_k", "keyword", "model", "author", "path"] {
            assert!(!is_secret_name(plain), "{plain}");
        }
    }

    #[test]
    fn a_url_loses_its_user_password_and_secret_parameters() {
        assert_eq!(
            url("https://alice:hunter2@example.com/v1?api-version=2&api_key=abc"),
            "https://redacted@example.com/v1?api-version=2&api_key=%5Bredacted%5D"
        );
        assert_eq!(
            url("https://tokenasuser@example.com/mcp"),
            "https://redacted@example.com/mcp"
        );
    }

    #[test]
    fn a_plain_url_and_plain_text_come_back_as_written() {
        for text in [
            "http://localhost:11434/v1",
            "https://example.com/v1?api-version=2024-10-01",
            "not a url",
            "@scope/package",
        ] {
            assert_eq!(url(text), text);
        }
    }

    #[test]
    fn arguments_lose_the_values_of_secret_flags() {
        let cleaned = arguments(&strings(&[
            "-y",
            "@modelcontextprotocol/server-github",
            "--token",
            "abc123",
            "--api-key=def456",
            "PASSWORD=ghi789",
            "--region=eu",
            "https://bob:pw@example.com/db",
            "ghp_0123456789abcdefghij",
        ]));

        assert_eq!(
            cleaned,
            strings(&[
                "-y",
                "@modelcontextprotocol/server-github",
                "--token",
                "[redacted]",
                "--api-key=[redacted]",
                "PASSWORD=[redacted]",
                "--region=eu",
                "https://redacted@example.com/db",
                "[redacted]",
            ])
        );
    }

    #[test]
    fn a_header_given_as_an_argument_loses_its_credential() {
        let cleaned = arguments(&strings(&[
            "--header",
            "Authorization: Bearer abc123",
            "--header=X-Api-Key: def456",
            "-H",
            "Accept: application/json",
            "-H",
            "X-Session: 9f8e7d6c5b4a39281706f5e4d3c2b1a0",
        ]));

        assert_eq!(
            cleaned,
            strings(&[
                "--header",
                "Authorization: [redacted]",
                "--header=X-Api-Key: [redacted]",
                "-H",
                "Accept: application/json",
                "-H",
                "X-Session: [redacted]",
            ])
        );
    }

    #[test]
    fn a_named_value_inside_a_flag_value_is_still_found() {
        let cleaned = arguments(&strings(&[
            "--env=API_KEY=abc123",
            "--env=REGION=eu",
            "-e",
            "DB_PASSWORD=hunter2",
            "--set=db.url=postgres://app:hunter2@db.internal/app?sslmode=require",
        ]));

        assert_eq!(
            cleaned,
            strings(&[
                "--env=API_KEY=[redacted]",
                "--env=REGION=eu",
                "-e",
                "DB_PASSWORD=[redacted]",
                "--set=db.url=postgres://redacted@db.internal/app?sslmode=require",
            ])
        );
    }

    #[test]
    fn short_words_for_a_password_mark_the_next_argument() {
        let cleaned = arguments(&strings(&[
            "--pass",
            "hunter2",
            "--passphrase",
            "correct horse",
            "--pw=hunter2",
            "--compass",
            "north",
        ]));

        assert_eq!(
            cleaned,
            strings(&[
                "--pass",
                "[redacted]",
                "--passphrase",
                "[redacted]",
                "--pw=[redacted]",
                "--compass",
                "north",
            ])
        );
    }

    #[test]
    fn a_credential_in_a_url_path_is_removed() {
        // By its look.
        assert_eq!(
            url("https://hooks.example.com/services/T01ABCDEF/B02GHIJKL/a1B2c3D4e5F6g7H8i9J0k1L2"),
            "https://hooks.example.com/services/T01ABCDEF/B02GHIJKL/redacted"
        );
        assert_eq!(
            url("https://mcp.example.com/sk-0123456789abcdef/sse"),
            "https://mcp.example.com/redacted/sse"
        );
        // By the name of the part before it.
        assert_eq!(
            url("https://mcp.example.com/token/abc123/sse"),
            "https://mcp.example.com/token/redacted/sse"
        );
        // And in an argument, where the same URL is one value among others.
        assert_eq!(
            arguments(&strings(&["--url", "https://mcp.example.com/key/abc123"])),
            strings(&["--url", "https://mcp.example.com/key/redacted"])
        );
    }

    #[test]
    fn a_long_generated_value_is_removed_and_ordinary_arguments_stay() {
        let kept = strings(&[
            "-y",
            "@modelcontextprotocol/server-sequential-thinking",
            "mcp-server-sequential-thinking-v2",
            "--root=/srv/projects/2026/reports",
            "/usr/local/lib/node_modules/server/index.js",
            "--port=8080",
            "postgres",
            "claude-sonnet-4-20250514",
            "--model=llama3-70b-8192-instruct-q4_K_M",
            "x86_64-unknown-linux-gnu",
            "2026-12-25T06-00-00Z",
        ]);
        assert_eq!(arguments(&kept), kept);

        assert_eq!(
            arguments(&strings(&[
                "9f8e7d6c5b4a39281706f5e4d3c2b1a0",
                "123e4567-e89b-12d3-a456-426614174000",
                "a1B2c3D4e5F6g7H8i9J0",
                "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.c2lnbmF0dXJl",
            ])),
            strings(&["[redacted]", "[redacted]", "[redacted]", "[redacted]"])
        );
    }

    #[test]
    fn json_loses_secret_fields_at_any_depth_and_keeps_the_rest() {
        let mut body = value!({
            "max_tokens": 100,
            "metadata": { "api_key": "abc", "user": "u1" },
            "headers": [{ "Authorization": "Bearer xyz" }, "Bearer loose"],
            "endpoint": "https://u:p@example.com/x",
        });

        json(&mut body);

        assert_eq!(
            body,
            value!({
                "max_tokens": 100,
                "metadata": { "api_key": "[redacted]", "user": "u1" },
                "headers": [{ "Authorization": "[redacted]" }, "[redacted]"],
                "endpoint": "https://redacted@example.com/x",
            })
        );
    }

    #[test]
    fn stored_tool_work_loses_every_secret_the_run_knows() {
        use crate::messages::ToolCall;

        let key = "sk-live-0123456789abcdef".to_string();
        let token = "tok_ABCDEFGH12345678".to_string();
        let round = vec![
            Message::user("print the environment"),
            Message::assistant_with_tools(
                format!("Running it with {key}."),
                vec![ToolCall {
                    id: "call_1".to_string(),
                    name: "bash".to_string(),
                    arguments: serde_json::json!({
                        "command": format!("curl -H 'Authorization: Bearer {token}' host"),
                        "env": { "KEY": [key.clone()] },
                    }),
                }],
            ),
            Message::tool("call_1", format!("API_KEY={key}\nHOME=/home/me\nT={token}")),
            Message::assistant("Done."),
        ];

        let stored = stored(&round, &[key.clone(), token.clone(), "short".to_string()]);

        let written = serde_json::to_string(&stored).expect("serializes");
        assert!(
            !written.contains(&key) && !written.contains(&token),
            "{written}"
        );
        assert_eq!(
            stored[2].text(),
            format!("API_KEY={REDACTED}\nHOME=/home/me\nT={REDACTED}")
        );
        let call = &stored[1].tool_calls.as_ref().expect("the call stays")[0];
        assert_eq!(call.id, "call_1");
        assert_eq!(call.arguments["env"]["KEY"][0], REDACTED);
        assert_eq!(stored[2].tool_call_id.as_deref(), Some("call_1"));
        // What holds no secret is stored as it was, and a secret too short
        // to be one is not looked for.
        assert_eq!(stored[0], round[0]);
        assert_eq!(stored[3], round[3]);
        assert_eq!(super::stored(&round, &[]), round);
    }
}
