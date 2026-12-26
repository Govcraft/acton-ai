//! The configuration a first setup writes.

use std::fmt;
use std::io::{ErrorKind, Write as _};
use std::path::{Path, PathBuf};

use super::machine::{Provider, Server};
use crate::config::{ActonAIConfig, NamedProviderConfig};

/// How long a request to a server of the person's own may take: it may
/// have to load its model first.
const SERVER_TIMEOUT_SECS: u64 = 300;

/// A configuration with one provider and one model, the smallest that
/// runs.
///
/// It names the environment variable a key is read from. It never holds a
/// key, and there is no way to give it one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Starter {
    provider: Provider,
    model: String,
}

/// The comments written around a starter's settings, in the front end's
/// own words.
///
/// Every line that is not empty has to start with `#`: a note cannot set
/// anything.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Notes {
    /// What is written above the settings.
    pub above: String,
    /// What is written below them.
    pub below: String,
}

/// Why a starter was not written.
///
/// Marked `#[non_exhaustive]`: match with a wildcard arm.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CreateError {
    /// Something is at this path already. It was left as it is.
    AlreadyThere(PathBuf),
    /// A line of the [`Notes`] is not a comment. Nothing was written.
    NotAComment {
        /// The line.
        line: String,
    },
    /// The system refused.
    Io {
        /// The file that was to be written.
        file: PathBuf,
        /// What the system said.
        reason: String,
    },
    /// The actors have stopped. Nothing is known of the file.
    Stopped,
}

impl fmt::Display for CreateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyThere(file) => write!(f, "{} already exists", file.display()),
            Self::NotAComment { line } => {
                write!(f, "a note has a line that is not a comment: {line}")
            }
            Self::Io { file, reason } => {
                write!(f, "could not write {}: {reason}", file.display())
            }
            Self::Stopped => f.write_str("the actors have stopped"),
        }
    }
}

impl std::error::Error for CreateError {}

impl Starter {
    /// A configuration for one model of one provider. `None` when the
    /// model has no name.
    ///
    /// # Example
    ///
    /// ```rust
    /// use acton_ai::first_model::{Provider, Starter};
    ///
    /// let starter = Starter::new(Provider::Anthropic, "claude-opus-5-6").expect("a model");
    /// assert_eq!(
    ///     starter.to_toml(),
    ///     r#"default_provider = "anthropic"
    ///
    /// [providers.anthropic]
    /// type = "anthropic"
    /// model = "claude-opus-5-6"
    /// api_key_env = "ANTHROPIC_API_KEY"
    /// "#
    /// );
    /// ```
    #[must_use]
    pub fn new(provider: Provider, model: &str) -> Option<Self> {
        let model = model.trim();
        (!model.is_empty()).then(|| Self {
            provider,
            model: model.to_owned(),
        })
    }

    /// The configuration the environment settles without asking anyone:
    /// Anthropic's most capable model when `ANTHROPIC_API_KEY` is set.
    ///
    /// `None` in every other case. An OpenAI key alone does not say which
    /// model to use, and none is guessed.
    #[must_use]
    pub fn from_environment() -> Option<Self> {
        Self::settled_by(super::machine::key_is_set)
    }

    pub(crate) fn settled_by(has_key: impl Fn(&Provider) -> bool) -> Option<Self> {
        let provider = Provider::Anthropic;
        let model = provider.known_models().first()?;
        has_key(&provider)
            .then(|| Self::new(provider, model))
            .flatten()
    }

    /// Who serves the model.
    #[must_use]
    pub const fn provider(&self) -> &Provider {
        &self.provider
    }

    /// The model's name.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    /// The name the provider has in the configuration.
    #[must_use]
    pub const fn provider_name(&self) -> &'static str {
        match self.provider {
            Provider::Anthropic => "anthropic",
            Provider::Openai => "openai",
            Provider::Server(Server::Ollama(_)) => "ollama",
            Provider::Server(Server::OpenaiCompatible(_)) => "server",
        }
    }

    /// The configuration itself, for a run that writes no file.
    #[must_use]
    pub fn to_config(&self) -> ActonAIConfig {
        let mut config = ActonAIConfig::default();
        let name = self.provider_name().to_owned();
        config.providers.insert(name.clone(), self.named_provider());
        config.default_provider = Some(name);
        config
    }

    fn named_provider(&self) -> NamedProviderConfig {
        let model = self.model.as_str();
        match &self.provider {
            Provider::Anthropic => NamedProviderConfig::anthropic(model),
            Provider::Openai => NamedProviderConfig::openai(model),
            Provider::Server(server) => {
                let mut provider = NamedProviderConfig::ollama(model);
                if matches!(server, Server::OpenaiCompatible(_)) {
                    provider.provider_type = "openai-compatible".to_owned();
                }
                provider.base_url = Some(server.address().to_string());
                provider.timeout_secs = Some(SERVER_TIMEOUT_SECS);
                provider
            }
        }
    }

    /// The settings as a configuration file holds them, with no comments.
    #[must_use]
    pub fn to_toml(&self) -> String {
        let name = self.provider_name();
        let provider = self.named_provider();
        // Through the TOML serializer, so that a model's name cannot break
        // out of its string.
        let line = |key: &str, value: toml::Value| format!("{key} = {value}\n");
        let text = |key: &str, value: &Option<String>| {
            value
                .clone()
                .map(|value| line(key, value.into()))
                .unwrap_or_default()
        };
        let timeout = provider
            .timeout_secs
            .and_then(|seconds| i64::try_from(seconds).ok())
            .map(|seconds| line("timeout_secs", seconds.into()))
            .unwrap_or_default();
        format!(
            "default_provider = \"{name}\"\n\n[providers.{name}]\n{}{}{}{}{timeout}",
            line("type", provider.provider_type.into()),
            line("model", provider.model.into()),
            text("api_key_env", &provider.api_key_env),
            text("base_url", &provider.base_url),
        )
    }

    /// The whole file: the settings with the notes around them.
    ///
    /// # Errors
    ///
    /// [`CreateError::NotAComment`] when a note would set something.
    pub fn file_text(&self, notes: &Notes) -> Result<String, CreateError> {
        let Notes { above, below } = notes;
        // A carriage return alone is not a line break to TOML, which
        // refuses it in a comment: read back, such a file would not load.
        if let Some(line) = above
            .split('\n')
            .chain(below.split('\n'))
            .map(|line| line.strip_suffix('\r').unwrap_or(line))
            .find(|line| {
                let line = line.trim();
                !(line.is_empty() || line.starts_with('#'))
                    || line.contains(|c: char| c.is_control() && c != '\t')
            })
        {
            return Err(CreateError::NotAComment {
                line: line.to_owned(),
            });
        }
        let block = |note: &str| {
            let note = note.trim_end();
            (!note.is_empty()).then(|| format!("{note}\n"))
        };
        Ok([block(above), Some(self.to_toml()), block(below)]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join("\n"))
    }

    /// Writes the configuration to a file that is not there yet, for its
    /// owner only, and returns the text it wrote. Folders on the way to it
    /// are made.
    ///
    /// This waits for the disk. In an actor or another async task, use
    /// [`FirstModel::create`](super::FirstModel::create).
    ///
    /// # Errors
    ///
    /// [`CreateError::AlreadyThere`] when anything is at `file`: it is
    /// never replaced, even if it appeared a moment ago. Otherwise what
    /// [`file_text`](Self::file_text) refuses, or what the system does.
    pub fn create(&self, file: &Path, notes: &Notes) -> Result<String, CreateError> {
        let text = self.file_text(notes)?;
        let failed = |error: std::io::Error| match error.kind() {
            ErrorKind::AlreadyExists => CreateError::AlreadyThere(file.to_path_buf()),
            _ => CreateError::Io {
                file: file.to_path_buf(),
                reason: error.to_string(),
            },
        };
        if let Some(folder) = file.parent().filter(|path| !path.as_os_str().is_empty()) {
            crate::owner_only::create_dir_all(folder).map_err(|error| CreateError::Io {
                file: file.to_path_buf(),
                reason: error.to_string(),
            })?;
        }
        let mut created = crate::owner_only::options()
            .write(true)
            .create_new(true)
            .open(file)
            .map_err(failed)?;
        if let Err(error) = created
            .write_all(text.as_bytes())
            .and_then(|()| created.sync_all())
        {
            drop(created);
            // Half a file would stand in the way of the next try. It is
            // the one made here a moment ago.
            let _ = std::fs::remove_file(file);
            return Err(failed(error));
        }
        Ok(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::first_model::ServerAddress;

    fn all() -> Vec<Starter> {
        let address = |text: &str| ServerAddress::parse(text).unwrap();
        [
            Provider::Anthropic,
            Provider::Openai,
            Provider::Server(Server::Ollama(address("http://localhost:11500"))),
            Provider::Server(Server::OpenaiCompatible(address(
                "http://127.0.0.1:18892/v1",
            ))),
        ]
        .into_iter()
        .map(|provider| Starter::new(provider, "a-model").unwrap())
        .collect()
    }

    #[test]
    fn the_file_says_what_the_configuration_does_and_holds_no_key() {
        for starter in all() {
            let read = crate::config::from_str(&starter.to_toml()).unwrap();
            let built = starter.to_config();
            assert_eq!(
                serde_json::to_value(&read).unwrap(),
                serde_json::to_value(&built).unwrap()
            );
            assert_eq!(
                read.default_provider.as_deref(),
                Some(starter.provider_name())
            );
            let provider = &read.providers[starter.provider_name()];
            assert_eq!(provider.model, "a-model");
            assert_eq!(provider.api_key, None);
            assert_eq!(
                provider.api_key_env.as_deref(),
                starter.provider().key_variable()
            );
        }
    }

    #[test]
    fn a_server_is_written_at_its_address_with_time_to_load_a_model() {
        let kinds: Vec<_> = all()
            .iter()
            .map(|starter| {
                let provider = starter.named_provider();
                (
                    provider.provider_type,
                    provider.base_url,
                    provider.timeout_secs,
                )
            })
            .collect();
        let row = |kind: &str, address: Option<&str>, timeout| {
            (kind.to_owned(), address.map(str::to_owned), timeout)
        };
        assert_eq!(
            kinds,
            [
                row("anthropic", None, None),
                row("openai", None, None),
                row("ollama", Some("http://localhost:11500"), Some(300)),
                row(
                    "openai-compatible",
                    Some("http://127.0.0.1:18892/v1"),
                    Some(300)
                ),
            ]
        );
    }

    #[test]
    fn a_model_name_cannot_set_anything_and_must_be_a_name() {
        let name = "x\"\n[tool_policy]\nallow = [\"*\"]\n#";
        let starter = Starter::new(Provider::Openai, name).unwrap();
        let read = crate::config::from_str(&starter.to_toml()).unwrap();
        assert!(read.tool_policy.is_none());
        assert_eq!(read.providers["openai"].model, name);

        assert_eq!(Starter::new(Provider::Openai, " "), None);
    }

    #[test]
    fn only_an_anthropic_key_settles_a_model_unasked() {
        let settled = |variable: &str| {
            Starter::settled_by(|provider| provider.key_variable() == Some(variable))
        };
        let starter = settled("ANTHROPIC_API_KEY").unwrap();
        assert_eq!(starter.provider(), &Provider::Anthropic);
        assert_eq!(starter.model(), Provider::Anthropic.known_models()[0]);
        assert_eq!(settled("OPENAI_API_KEY"), None);
        assert_eq!(settled(""), None);
    }

    #[test]
    fn notes_are_comments_and_nothing_else() {
        let starter = &all()[0];
        let notes = |above: &str, below: &str| Notes {
            above: above.to_owned(),
            below: below.to_owned(),
        };
        let text = starter
            .file_text(&notes("# Mine.\n", "# More.\n#\n\n# Last."))
            .unwrap();
        assert_eq!(
            text,
            format!("# Mine.\n\n{}\n# More.\n#\n\n# Last.\n", starter.to_toml())
        );
        assert_eq!(
            starter.file_text(&Notes::default()).unwrap(),
            starter.to_toml()
        );
        for bad in ["# ok\n[cli]\napproval = \"auto\"", "# a\rb", "x = 1"] {
            for notes in [notes(bad, ""), notes("", bad)] {
                assert!(matches!(
                    starter.file_text(&notes),
                    Err(CreateError::NotAComment { .. })
                ));
            }
        }
    }

    #[test]
    fn a_file_is_made_with_its_folders_and_never_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("app/config.toml");
        let starter = &all()[0];
        let text = starter.create(&file, &Notes::default()).unwrap();
        assert_eq!(std::fs::read_to_string(&file).unwrap(), text);

        std::fs::write(&file, "mine").unwrap();
        assert_eq!(
            starter.create(&file, &Notes::default()),
            Err(CreateError::AlreadyThere(file.clone()))
        );
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "mine");
    }

    #[cfg(unix)]
    #[test]
    fn a_file_is_its_owners_and_a_link_to_nowhere_is_not_followed() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("config.toml");
        let starter = &all()[0];
        starter.create(&file, &Notes::default()).unwrap();
        let mode = std::fs::metadata(&file).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);

        let link = dir.path().join("link.toml");
        let elsewhere = dir.path().join("elsewhere.toml");
        std::os::unix::fs::symlink(&elsewhere, &link).unwrap();
        assert_eq!(
            starter.create(&link, &Notes::default()),
            Err(CreateError::AlreadyThere(link))
        );
        assert!(!elsewhere.exists());
    }
}
