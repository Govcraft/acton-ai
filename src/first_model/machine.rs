//! What a machine has that a first setup can use, and what a server says
//! it serves.

use std::time::Duration;

use super::address::ServerAddress;

/// How long the Ollama server of this machine has to answer. A person is
/// usually waiting for this before they are shown anything.
const LOCAL_ANSWER: Duration = Duration::from_millis(800);

/// How long another server has to list its models.
const SERVER_ANSWER: Duration = Duration::from_secs(4);

/// The Anthropic models offered, the most capable first.
const ANTHROPIC_MODELS: [&str; 3] = ["claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5"];

/// A server a person runs or can reach, and which API it speaks.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Server {
    /// An Ollama server, by its own address, without the path of an API.
    Ollama(ServerAddress),
    /// A server that speaks OpenAI's API, by the address an OpenAI client
    /// is given: with the path the API is under.
    OpenaiCompatible(ServerAddress),
}

impl Server {
    /// Where it is.
    #[must_use]
    pub const fn address(&self) -> &ServerAddress {
        match self {
            Self::Ollama(address) | Self::OpenaiCompatible(address) => address,
        }
    }
}

/// Who serves the model of a first setup.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Provider {
    /// Anthropic's API, with the key in an environment variable.
    Anthropic,
    /// OpenAI's API, with the key in an environment variable.
    Openai,
    /// A server the person runs or can reach. No key is sent to it.
    Server(Server),
}

impl Provider {
    /// The environment variable this provider's key is read from, if it
    /// needs one.
    #[must_use]
    pub const fn key_variable(&self) -> Option<&'static str> {
        match self {
            Self::Anthropic => Some("ANTHROPIC_API_KEY"),
            Self::Openai => Some("OPENAI_API_KEY"),
            Self::Server(_) => None,
        }
    }

    /// The models to offer without asking anyone, the most capable first.
    ///
    /// Empty when there is no list to offer: a server is asked with
    /// [`FirstModel::models_of`](super::FirstModel::models_of), and an
    /// OpenAI model is named by the person.
    #[must_use]
    pub const fn known_models(&self) -> &'static [&'static str] {
        match self {
            Self::Anthropic => &ANTHROPIC_MODELS,
            Self::Openai | Self::Server(_) => &[],
        }
    }
}

/// A model a server says it has.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ListedModel {
    /// The name the server knows it by. It has no control character and no
    /// character that cannot be seen: a model named with one is left out.
    pub name: String,
    /// Its size on disk, when the server says.
    pub bytes: Option<u64>,
}

impl ListedModel {
    /// A model by its name, of unknown size.
    #[must_use]
    pub fn named(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            bytes: None,
        }
    }
}

/// What a server said when it was asked for its models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServerAnswer {
    /// The models it lists that can chat. Empty when it lists none.
    Models(Vec<ListedModel>),
    /// It answered with something that is not a list of models.
    NotAList,
    /// It answers only to a key. None was sent.
    WantsKey,
    /// Nothing answered at its address in time.
    Unreachable,
}

/// What this machine has that a model can be served from.
///
/// With [`FirstModel::look_around`](super::FirstModel::look_around) it is
/// what was found. [`Machine::default`] is a machine with nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Machine {
    /// Where the Ollama server is, or would be.
    pub ollama_address: ServerAddress,
    /// Its models. `None` when no Ollama server answers there.
    pub ollama: Option<Vec<ListedModel>>,
    /// Whether `ANTHROPIC_API_KEY` holds something in this process.
    pub anthropic_key: bool,
    /// Whether `OPENAI_API_KEY` holds something in this process.
    pub openai_key: bool,
}

impl Default for Machine {
    fn default() -> Self {
        Self {
            ollama_address: ServerAddress::usual_ollama(),
            ollama: None,
            anthropic_key: false,
            openai_key: false,
        }
    }
}

impl Machine {
    /// Whether what `provider` needs from the environment is there. A
    /// variable that is not set in this process may be set elsewhere, such
    /// as in the person's shell.
    #[must_use]
    pub const fn has_key(&self, provider: &Provider) -> bool {
        match provider {
            Provider::Anthropic => self.anthropic_key,
            Provider::Openai => self.openai_key,
            Provider::Server(_) => true,
        }
    }

    /// The provider that works with nothing else to do: a model on this
    /// machine first, then a key that is set. `None` when there is none.
    #[must_use]
    pub fn suggested(&self) -> Option<Provider> {
        if self.ollama.as_ref().is_some_and(|found| !found.is_empty()) {
            Some(Provider::Server(Server::Ollama(
                self.ollama_address.clone(),
            )))
        } else if self.anthropic_key {
            Some(Provider::Anthropic)
        } else if self.openai_key {
            Some(Provider::Openai)
        } else {
            None
        }
    }
}

/// Whether a provider's key is in the environment of this process.
pub(crate) fn key_is_set(provider: &Provider) -> bool {
    provider
        .key_variable()
        .is_some_and(|name| std::env::var(name).is_ok_and(|value| !value.trim().is_empty()))
}

/// Looks at the environment, and asks the Ollama server for its models.
pub(super) async fn look_around() -> Machine {
    let ollama_address = ServerAddress::ollama(std::env::var("OLLAMA_HOST").ok().as_deref());
    let server = Server::Ollama(ollama_address.clone());
    Machine {
        ollama: match models_of(&server).await {
            ServerAnswer::Models(models) => Some(models),
            _ => None,
        },
        ollama_address,
        anthropic_key: key_is_set(&Provider::Anthropic),
        openai_key: key_is_set(&Provider::Openai),
    }
}

/// Asks a server for its models.
///
/// It is asked without a key. The key in the environment is OpenAI's, and
/// an address someone typed is not sent it.
pub(super) async fn models_of(server: &Server) -> ServerAnswer {
    let client = reqwest::Client::builder();
    let (client, address, list, name) = match server {
        // On this machine or one the person named, never behind a proxy
        // set for the wider network.
        Server::Ollama(address) => (
            client.no_proxy().timeout(LOCAL_ANSWER),
            format!("{address}/api/tags"),
            "models",
            "name",
        ),
        Server::OpenaiCompatible(address) => (
            client.timeout(SERVER_ANSWER),
            format!("{address}/models"),
            "data",
            "id",
        ),
    };
    let Ok(client) = client.build() else {
        return ServerAnswer::Unreachable;
    };
    let Ok(answer) = client.get(address).send().await else {
        return ServerAnswer::Unreachable;
    };
    if matches!(answer.status().as_u16(), 401 | 403) {
        return ServerAnswer::WantsKey;
    }
    let Ok(answer) = answer.error_for_status() else {
        return ServerAnswer::NotAList;
    };
    match answer.json::<serde_json::Value>().await {
        Ok(answer) if answer.get(list).is_some() => {
            ServerAnswer::Models(models_in(&answer, list, name))
        }
        _ => ServerAnswer::NotAList,
    }
}

/// The models in a server's answer: the entries of `list`, each named by
/// its `name` field.
fn models_in(answer: &serde_json::Value, list: &str, name: &str) -> Vec<ListedModel> {
    answer
        .get(list)
        .and_then(serde_json::Value::as_array)
        .map(|models| {
            models
                .iter()
                // A model that only turns text into numbers cannot chat.
                .filter(|model| !embeds(model, name))
                .filter_map(|model| {
                    Some(ListedModel {
                        name: plain_name(model.get(name)?.as_str()?)?,
                        bytes: model.get("size").and_then(serde_json::Value::as_u64),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// A model's name as a server gave it, when it is one a person could have
/// typed. A name is shown to a person and written to a file, and what a
/// server sends is not trusted with either.
fn plain_name(name: &str) -> Option<String> {
    let unseen = |c: char| c.is_control() || crate::approval::cannot_be_seen(c);
    (!name.trim().is_empty() && !name.contains(unseen)).then(|| name.to_owned())
}

/// Whether a server's entry is an embedding model, by the family Ollama
/// reports for it or by its name.
fn embeds(model: &serde_json::Value, name: &str) -> bool {
    let family = model
        .pointer("/details/family")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    let name = model
        .get(name)
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    family.contains("bert") || name.to_lowercase().contains("embed")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_works_right_away_is_suggested() {
        let mut machine = Machine::default();
        assert_eq!(machine.suggested(), None);
        machine.ollama = Some(Vec::new());
        assert_eq!(machine.suggested(), None, "it has no model to use");
        machine.openai_key = true;
        assert_eq!(machine.suggested(), Some(Provider::Openai));
        machine.anthropic_key = true;
        assert_eq!(machine.suggested(), Some(Provider::Anthropic));
        machine.ollama = Some(vec![ListedModel::named("qwen3:4b")]);
        assert_eq!(
            machine.suggested(),
            Some(Provider::Server(Server::Ollama(
                ServerAddress::usual_ollama()
            )))
        );
    }

    #[test]
    fn a_servers_answer_is_read_for_names_and_sizes() {
        let tags = serde_json::json!({"models": [
            {"name": "qwen3:4b", "size": 2_600_000_000_u64},
            {"size": 1},
            {"name": "nomic-embed-text:latest", "size": 2},
            {"name": "all-minilm", "details": {"family": "bert"}},
        ]});
        assert_eq!(
            models_in(&tags, "models", "name"),
            [ListedModel {
                name: "qwen3:4b".to_owned(),
                bytes: Some(2_600_000_000),
            }]
        );
        let listed = serde_json::json!({"object": "list", "data": [{"id": "gemma"}]});
        assert_eq!(
            models_in(&listed, "data", "id"),
            [ListedModel::named("gemma")]
        );
        assert!(models_in(&serde_json::json!([]), "data", "id").is_empty());
    }

    #[test]
    fn a_name_that_does_not_read_as_it_is_is_left_out() {
        let answer = serde_json::json!({"data": [
            {"id": "good"},
            {"id": "\u{1b}[2Jbad"},
            {"id": "bad\u{202e}der"},
            {"id": "hid\u{200b}den"},
            {"id": " "},
        ]});
        assert_eq!(
            models_in(&answer, "data", "id"),
            [ListedModel::named("good")]
        );
    }
}
