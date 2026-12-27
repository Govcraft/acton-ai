//! What a service says about which models it has.

use crate::limits::{host_of, is_openai_host};
#[cfg(feature = "transport")]
use crate::LLMError;
use serde_json::Value;
#[cfg(feature = "transport")]
use std::time::Duration;

/// How long a service may take to list its models. A person waits for it.
#[cfg(feature = "transport")]
pub(crate) const LIST_TIMEOUT: Duration = Duration::from_secs(15);

/// A model a service says it has.
///
/// [`LLMClient::available_models`](crate::LLMClient::available_models)
/// returns these.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ListedModel {
    /// The name to send as the model of a request.
    pub name: String,
    /// The name to show a person, when the service has another one.
    pub label: Option<String>,
    /// Its size on disk, when the server says.
    pub bytes: Option<u64>,
}

impl ListedModel {
    /// A model by its name, with nothing else known about it.
    #[must_use]
    pub fn named(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            label: None,
            bytes: None,
        }
    }

    /// With the name to show a person. One that says the same as the name
    /// is dropped.
    #[must_use]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        let label = label.into();
        self.label = (!label.trim().is_empty() && label != self.name).then_some(label);
        self
    }

    /// With its size on disk.
    #[must_use]
    pub const fn with_bytes(mut self, bytes: u64) -> Self {
        self.bytes = Some(bytes);
        self
    }
}

/// Reads the models that can chat out of a service's answer: the entries of
/// the array `list`, each named by its field `name`.
///
/// `None` when the answer has no such array. An embedding model is left out.
/// The names are as the service gave them: a program that shows one or writes
/// it to a file checks it first.
#[must_use]
pub fn models_in(answer: &Value, list: &str, name: &str) -> Option<Vec<ListedModel>> {
    let models = answer.get(list)?.as_array()?;
    Some(
        models
            .iter()
            .filter(|model| !embeds(model, name))
            .filter_map(|model| {
                let label = model.get("display_name").and_then(Value::as_str);
                let mut listed =
                    ListedModel::named(model.get(name)?.as_str()?).with_label(label.unwrap_or(""));
                listed.bytes = model.get("size").and_then(Value::as_u64);
                Some(listed)
            })
            .collect(),
    )
}

/// Reads the list of models out of a successful answer.
#[cfg(feature = "transport")]
pub(crate) async fn read_models(
    response: reqwest::Response,
    list: &str,
    name: &str,
) -> Result<Vec<ListedModel>, LLMError> {
    let answer: Value = response
        .json()
        .await
        .map_err(|e| LLMError::parse_error(format!("the list of models was not readable: {e}")))?;
    models_in(&answer, list, name)
        .ok_or_else(|| LLMError::parse_error("the server answered with no list of models"))
}

/// Why a question for the models got no answer.
#[cfg(feature = "transport")]
pub(crate) fn not_listed(error: reqwest::Error) -> LLMError {
    if error.is_timeout() {
        LLMError::timeout(LIST_TIMEOUT)
    } else if error.is_connect() {
        LLMError::connection_failed(format!("request failed: {error}"))
    } else {
        LLMError::network(format!("request failed: {error}"))
    }
}

/// Whether a server's entry is an embedding model, by the family Ollama
/// reports for it or by its name.
fn embeds(model: &Value, name: &str) -> bool {
    let family = model
        .pointer("/details/family")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let name = model.get(name).and_then(Value::as_str).unwrap_or_default();
    family.contains("bert") || name.to_lowercase().contains("embed")
}

/// Whether the service at `base_url` can chat with `model`, as far as the
/// name says.
///
/// OpenAI's own list names every model it has, those for pictures, speech
/// and moderation among them, and says nothing of what each is for. Any
/// other service is taken at its word.
#[cfg_attr(not(feature = "transport"), expect(dead_code))]
pub(crate) fn chats(base_url: &str, model: &str) -> bool {
    const OTHER_WORK: &[&str] = &[
        "image",
        "dall-e",
        "sora",
        "tts",
        "whisper",
        "transcribe",
        "audio",
        "realtime",
        "moderation",
        "instruct",
        "babbage",
        "davinci",
    ];
    !host_of(base_url).is_some_and(|host| is_openai_host(&host))
        || !OTHER_WORK.iter().any(|work| model.contains(work))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn an_answer_is_read_for_names_labels_and_sizes() {
        let tags = json!({"models": [
            {"name": "qwen3:4b", "size": 2_600_000_000_u64},
            {"size": 1},
            {"name": "nomic-embed-text:latest", "size": 2},
            {"name": "all-minilm", "details": {"family": "bert"}},
        ]});
        assert_eq!(
            models_in(&tags, "models", "name"),
            Some(vec![
                ListedModel::named("qwen3:4b").with_bytes(2_600_000_000)
            ])
        );
        let listed = json!({"data": [{"id": "gemma"}, {"id": "a", "display_name": "A"},
                                     {"id": "b", "display_name": "b"}]});
        assert_eq!(
            models_in(&listed, "data", "id"),
            Some(vec![
                ListedModel::named("gemma"),
                ListedModel::named("a").with_label("A"),
                ListedModel::named("b"),
            ])
        );
        assert_eq!(models_in(&json!([]), "data", "id"), None);
    }

    #[test]
    fn openais_models_for_other_work_are_known_by_name() {
        let openai = "https://api.openai.com/v1";
        for (model, chat) in [
            ("gpt-6-luna", true),
            ("gpt-image-2", false),
            ("whisper-1", false),
            ("gpt-4o-mini-tts", false),
            ("omni-moderation-latest", false),
        ] {
            assert_eq!(chats(openai, model), chat, "{model}");
        }
        assert!(chats("http://localhost:1234/v1", "llama-3-instruct"));
    }
}
