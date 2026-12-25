//! Takes credentials out of configuration before it is printed or stored.
//!
//! A config has fields that are credentials by name, and those are replaced
//! outright where the config is scrubbed. This module covers the places a
//! credential can hide in a field that is not one: a URL with a password in
//! it, a command-line argument, a provider-specific request field.
//!
//! The rules are deliberately about shape and name, and they err towards
//! removing too much. What they cannot see is a secret with nothing to mark
//! it, such as a bare positional argument. The documentation says to keep
//! secrets in environment variables for that reason.

use serde_json::Value;

/// What a removed value is replaced with.
pub(super) const REDACTED: &str = "[redacted]";

/// Words that mark a name as holding a credential.
const SECRET_WORDS: [&str; 16] = [
    "key",
    "apikey",
    "token",
    "secret",
    "password",
    "passwd",
    "pwd",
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
const TOKEN_PREFIXES: [&str; 12] = [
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
pub(super) fn is_secret_name(name: &str) -> bool {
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

/// Removes the credentials a URL can carry: the user and password before
/// the host, and the value of any query parameter named like a credential.
///
/// Text that is not a URL is returned unchanged, so this is safe to call on
/// a field that only sometimes holds one.
pub(super) fn url(text: &str) -> String {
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
    if parsed.query().is_some() {
        let pairs: Vec<(String, String)> = parsed
            .query_pairs()
            .map(|(name, value)| {
                if is_secret_name(&name) || looks_like_a_token(&value) {
                    changed = true;
                    (name.into_owned(), REDACTED.to_string())
                } else {
                    (name.into_owned(), value.into_owned())
                }
            })
            .collect();
        if changed {
            parsed.query_pairs_mut().clear().extend_pairs(pairs);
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
/// credential, a URL with credentials in it, and a value that begins the way
/// a well-known credential does.
pub(super) fn arguments(arguments: &[String]) -> Vec<String> {
    let mut cleaned = Vec::with_capacity(arguments.len());
    let mut value_of_secret_flag = false;
    for argument in arguments {
        if value_of_secret_flag {
            value_of_secret_flag = false;
            cleaned.push(REDACTED.to_string());
            continue;
        }
        if looks_like_a_token(argument) {
            cleaned.push(REDACTED.to_string());
            continue;
        }
        if let Some((name, value)) = argument.split_once('=') {
            if is_secret_name(name) || looks_like_a_token(value) {
                cleaned.push(format!("{name}={REDACTED}"));
            } else {
                cleaned.push(format!("{name}={}", url(value)));
            }
            continue;
        }
        if argument.starts_with('-') && is_secret_name(argument) {
            value_of_secret_flag = true;
            cleaned.push(argument.clone());
            continue;
        }
        cleaned.push(url(argument));
    }
    cleaned
}

/// Removes credentials from a JSON value, at any depth: the value of every
/// field named like a credential, and every string that begins the way a
/// well-known credential does or is a URL carrying one.
pub(super) fn json(value: &mut Value) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json as value;

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_string()).collect()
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
}
