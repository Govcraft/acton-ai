//! What happens when the CLI is run with no provider configured.
//!
//! A first run should either work or say exactly what to do next. With an
//! Anthropic API key in the environment it works: the key is enough to pick
//! a provider and a model. Otherwise the error names the one command that
//! fixes it, [`init`](crate::cli::commands::init).

use std::path::Path;

use crate::cli::chat_ui::{self, banner, setup};
use crate::cli::commands::init::{self, Starter};
use crate::cli::error::CliError;
use crate::config::{ActonAIConfig, NamedProviderConfig};

/// The model a zero-configuration run uses with an Anthropic key.
pub(crate) const DEFAULT_ANTHROPIC_MODEL: &str = "claude-opus-5-6";

/// The environment variable each hosted provider's key is read from.
pub(crate) const ANTHROPIC_KEY: &str = "ANTHROPIC_API_KEY";
pub(crate) const OPENAI_KEY: &str = "OPENAI_API_KEY";

/// Whether an environment variable holds something usable.
pub(crate) fn is_set(name: &str) -> bool {
    std::env::var(name).is_ok_and(|value| !value.trim().is_empty())
}

/// Fills in a provider for a config that names none.
///
/// # Errors
///
/// Returns [`CliError::no_provider`] when the environment does not settle
/// both a provider and a model.
pub(crate) fn provider_from_environment(config: &mut ActonAIConfig) -> Result<(), CliError> {
    let chosen = choose(config, is_set)?;
    // One line, once per run, because this decides who gets billed. Follows
    // `--quiet` by way of the log filter.
    if tracing::enabled!(tracing::Level::WARN) {
        eprintln!(
            "note: no provider configured; using {chosen}. Run `{} init` to choose another.",
            crate::cli::program_name()
        );
    }
    Ok(())
}

/// As [`provider_from_environment`], without saying anything: for a command
/// that only reports what a run would use. Returns the variable that
/// settled it, and leaves the config alone when nothing does.
pub(crate) fn provider_a_run_would_use(config: &mut ActonAIConfig) -> Option<&'static str> {
    choose(config, is_set).ok().map(|_| ANTHROPIC_KEY)
}

/// Whether a run with this config can settle on a provider, without
/// choosing one or saying anything. For a caller that has something to do
/// before the launch only when the launch can go ahead.
///
/// # Errors
///
/// Returns [`CliError::no_provider`] exactly when
/// [`provider_from_environment`] would.
pub(crate) fn can_settle(config: &ActonAIConfig) -> Result<(), CliError> {
    settles(config, is_set)
}

fn settles(config: &ActonAIConfig, is_set: impl Fn(&str) -> bool) -> Result<(), CliError> {
    if config.providers.is_empty() && !is_set(ANTHROPIC_KEY) {
        return Err(CliError::no_provider(is_set(OPENAI_KEY)));
    }
    Ok(())
}

/// The file a choice made for one folder is written to, as it is named to
/// the person.
const LOCAL_FILE: &str = "./acton-ai.toml";

/// Whether a chat with no provider can ask the person for one instead of
/// refusing to start.
///
/// It can when somebody is at a terminal that can show the question, and
/// nothing on the command line already said where the provider comes
/// from. A folder that has a configuration file is not asked either: the
/// answer would have to change a file the person wrote.
pub(crate) fn can_ask(explicit_config: bool, provider_named: bool) -> bool {
    !explicit_config
        && !provider_named
        && chat_ui::pinned()
        && init::target_path(false).is_ok_and(|local| !local.exists())
}

/// Asks the person at the terminal which model the chat should use, and
/// writes their answer down as a starter configuration.
///
/// Returns `false` when they left without choosing. Call it only when
/// [`can_ask`] says so.
///
/// # Errors
///
/// Fails when the terminal cannot show the question or the file cannot
/// be written.
pub(crate) async fn ask(
    output: &crate::cli::output::OutputWriter,
    source: crate::cli::overrides::ConfigSource<'_>,
) -> Result<bool, CliError> {
    // A choice for every project goes where no file is yet. One that is
    // there and names no provider is the person's, and is left alone.
    let everywhere = init::target_path(true).ok().filter(|path| !path.exists());
    chat_ui::start_on_an_empty_window();
    banner::print_welcome();
    let found = setup::look_around(everywhere.as_deref().map(banner::from_home)).await;
    let chosen = match setup::run(found).await? {
        setup::Outcome::Chosen(chosen) => chosen,
        setup::Outcome::SignIn => return with_the_plan(output, source).await,
        setup::Outcome::Left => {
            banner::print_left(&crate::cli::program_name());
            return Ok(false);
        }
    };
    let wrote = init::write_starter(&starter(&chosen), chosen.everywhere)?;
    // The chat draws on an empty window, with this line above its banner.
    chat_ui::start_on_an_empty_window();
    banner::print_chosen(
        &chosen.model,
        chosen.provider.title(),
        &file_named(&wrote, chosen.everywhere),
    );
    Ok(true)
}

/// The person chose their ChatGPT plan. The sign-in is `login chatgpt`'s,
/// on the terminal as it is: it prints an address that has to be copied
/// when no browser opens, and asks which model.
///
/// Returns `false` when they are signed in and no provider was written,
/// so there is still nothing to chat with.
async fn with_the_plan(
    output: &crate::cli::output::OutputWriter,
    source: crate::cli::overrides::ConfigSource<'_>,
) -> Result<bool, CliError> {
    chat_ui::start_on_an_empty_window();
    let Some(chosen) = crate::cli::commands::login::first_run(output, source).await? else {
        banner::print_left(&crate::cli::program_name());
        return Ok(false);
    };
    chat_ui::start_on_an_empty_window();
    banner::print_chosen(
        &chosen.model,
        "your ChatGPT plan",
        &banner::from_home(&chosen.file),
    );
    Ok(true)
}

fn file_named(wrote: &Path, everywhere: bool) -> String {
    if everywhere {
        banner::from_home(wrote)
    } else {
        LOCAL_FILE.to_string()
    }
}

/// The starter configuration for a choice. It names the environment
/// variable a key is read from, never a key.
fn starter(chosen: &setup::Chosen) -> Starter {
    let model = chosen.model.clone();
    match &chosen.provider {
        setup::Provider::Ollama { address } => Starter {
            name: "ollama",
            kind: "ollama",
            model,
            key_variable: None,
            // The address is the server's own: its client adds the path.
            base_url: Some(address.clone()),
            timeout_secs: Some(LOCAL_TIMEOUT_SECS),
        },
        setup::Provider::Anthropic => Starter {
            name: "anthropic",
            kind: "anthropic",
            model,
            key_variable: Some(ANTHROPIC_KEY),
            base_url: None,
            timeout_secs: None,
        },
        setup::Provider::Openai => Starter {
            name: "openai",
            kind: "openai",
            model,
            key_variable: Some(OPENAI_KEY),
            base_url: None,
            timeout_secs: None,
        },
        // The key in the environment is OpenAI's. A server of the
        // person's own is not sent it unless they say so in the file.
        setup::Provider::Server { address } => Starter {
            name: "server",
            kind: "openai-compatible",
            model,
            key_variable: None,
            base_url: Some(address.clone()),
            timeout_secs: Some(LOCAL_TIMEOUT_SECS),
        },
    }
}

/// How long a request to a server of the person's own may take: it may
/// have to load its model first.
const LOCAL_TIMEOUT_SECS: u32 = 300;

/// The decision, with the environment passed in so it can be tested.
fn choose(config: &mut ActonAIConfig, is_set: impl Fn(&str) -> bool) -> Result<String, CliError> {
    if is_set(ANTHROPIC_KEY) {
        config.providers.insert(
            "anthropic".to_string(),
            NamedProviderConfig::anthropic(DEFAULT_ANTHROPIC_MODEL),
        );
        config.default_provider = Some("anthropic".to_string());
        return Ok(format!(
            "Anthropic ({ANTHROPIC_KEY}) with {DEFAULT_ANTHROPIC_MODEL}"
        ));
    }
    Err(CliError::no_provider(is_set(OPENAI_KEY)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_anthropic_key_is_enough_to_run() {
        let mut config = ActonAIConfig::default();
        let chosen = choose(&mut config, |name| name == ANTHROPIC_KEY).expect("a provider");

        assert!(chosen.contains(DEFAULT_ANTHROPIC_MODEL));
        assert_eq!(config.default_provider.as_deref(), Some("anthropic"));
        let provider = &config.providers["anthropic"];
        assert_eq!(provider.model, DEFAULT_ANTHROPIC_MODEL);
        assert_eq!(provider.api_key_env.as_deref(), Some(ANTHROPIC_KEY));
        assert_eq!(
            provider.api_key, None,
            "the key is never copied into config"
        );
    }

    #[test]
    fn whether_a_provider_can_be_settled_is_known_without_choosing_one() {
        let empty = ActonAIConfig::default();
        assert!(settles(&empty, |_| false).is_err());
        assert!(settles(&empty, |name| name == OPENAI_KEY).is_err());
        assert!(settles(&empty, |name| name == ANTHROPIC_KEY).is_ok());
        assert!(empty.providers.is_empty(), "nothing was chosen");

        // The same answer as the choice itself gives.
        let mut chosen = ActonAIConfig::default();
        assert!(choose(&mut chosen, |_| false).is_err());
        assert!(settles(&chosen, |_| false).is_err());
        assert!(choose(&mut chosen, |name| name == ANTHROPIC_KEY).is_ok());
        assert!(
            settles(&chosen, |_| false).is_ok(),
            "a provider is configured"
        );
    }

    #[test]
    fn no_key_says_to_run_init() {
        let error = choose(&mut ActonAIConfig::default(), |_| false).expect_err("no provider");

        assert!(error.to_string().contains("no model provider"), "{error}");
        let hint = error.hint_for("acton-ai").expect("a next step");
        assert!(hint.contains("acton-ai init"), "{hint}");
        assert!(
            !hint.contains("ollama()"),
            "no Rust builder methods: {hint}"
        );
    }

    #[test]
    fn an_openai_key_alone_asks_for_the_model_instead_of_guessing_one() {
        let error =
            choose(&mut ActonAIConfig::default(), |name| name == OPENAI_KEY).expect_err("no model");

        let hint = error.hint().expect("a next step");
        assert!(
            hint.contains("--provider openai") && hint.contains("--model"),
            "{hint}"
        );
    }
    fn chosen(provider: setup::Provider) -> setup::Chosen {
        setup::Chosen {
            provider,
            model: "a-model".to_string(),
            everywhere: false,
        }
    }

    /// The configuration a choice's starter file is read back as.
    fn read_back(provider: setup::Provider) -> ActonAIConfig {
        let written = init::render_starter(&starter(&chosen(provider)));
        crate::config::from_str(&written).expect("the starter file is a configuration")
    }

    #[test]
    fn a_choice_of_ollama_is_written_with_the_address_it_was_found_at() {
        let config = read_back(setup::Provider::Ollama {
            address: "http://localhost:11500".to_string(),
        });
        assert_eq!(config.default_provider.as_deref(), Some("ollama"));
        let provider = &config.providers["ollama"];
        assert_eq!(provider.provider_type, "ollama");
        assert_eq!(provider.model, "a-model");
        assert_eq!(provider.base_url.as_deref(), Some("http://localhost:11500"));
        assert_eq!(provider.api_key_env, None);
        assert!(settles(&config, |_| false).is_ok());
    }

    #[test]
    fn a_hosted_choice_names_the_variable_its_key_is_in_and_no_key() {
        for (provider, name, variable) in [
            (setup::Provider::Anthropic, "anthropic", ANTHROPIC_KEY),
            (setup::Provider::Openai, "openai", OPENAI_KEY),
        ] {
            let config = read_back(provider);
            let provider = &config.providers[name];
            assert_eq!(provider.provider_type, name);
            assert_eq!(provider.api_key_env.as_deref(), Some(variable));
            assert_eq!(provider.api_key, None);
            assert_eq!(provider.base_url, None);
        }
    }

    #[test]
    fn a_server_of_ones_own_is_written_without_a_key() {
        let config = read_back(setup::Provider::Server {
            address: "http://127.0.0.1:18892/v1".to_string(),
        });
        assert_eq!(config.default_provider.as_deref(), Some("server"));
        let provider = &config.providers["server"];
        assert_eq!(provider.provider_type, "openai-compatible");
        assert_eq!(
            provider.base_url.as_deref(),
            Some("http://127.0.0.1:18892/v1")
        );
        assert_eq!(provider.api_key_env, None);
        assert_eq!(provider.api_key, None);
    }

    #[test]
    fn the_file_is_named_as_the_person_would_find_it() {
        assert_eq!(
            file_named(Path::new("acton-ai.toml"), false),
            "./acton-ai.toml"
        );
    }
}
