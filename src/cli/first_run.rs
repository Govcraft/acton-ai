//! What happens when the CLI is run with no provider configured.
//!
//! A first run should either work or say exactly what to do next. With an
//! Anthropic API key in the environment it works: the key is enough to pick
//! a provider and a model. Otherwise the error names the one command that
//! fixes it, [`init`](crate::cli::commands::init).

use std::path::{Path, PathBuf};

use acton_reactive::prelude::ActorRuntime;

use crate::actor_host::ActorHost;
use crate::cli::chat_ui::{self, banner, setup};
use crate::cli::commands::init;
use crate::cli::error::CliError;
use crate::config::records::ConfigRecords;
use crate::config::ActonAIConfig;
use crate::first_model::{key_is_set, FirstModel, Provider, Starter};

/// Fills in a provider for a config that names none.
///
/// # Errors
///
/// Returns [`CliError::no_provider`] when the environment does not settle
/// both a provider and a model.
pub(crate) fn provider_from_environment(config: &mut ActonAIConfig) -> Result<(), CliError> {
    let chosen = choose(config, key_is_set)?;
    // One line, once per run, because this decides who gets billed. Follows
    // `--quiet` by way of the log filter.
    if tracing::enabled!(tracing::Level::WARN) {
        let variable = chosen.provider().key_variable().unwrap_or_default();
        eprintln!(
            "note: no provider configured; using {} ({variable}) with {}. Run `{} init` to choose another.",
            setup::title(chosen.provider()),
            chosen.model(),
            crate::cli::program_name()
        );
    }
    Ok(())
}

/// As [`provider_from_environment`], without saying anything: for a command
/// that only reports what a run would use. Returns the variable that
/// settled it, and leaves the config alone when nothing does.
pub(crate) fn provider_a_run_would_use(config: &mut ActonAIConfig) -> Option<&'static str> {
    choose(config, key_is_set)
        .ok()
        .and_then(|starter| starter.provider().key_variable())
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
    settles(config, key_is_set)
}

fn settles(config: &ActonAIConfig, has_key: impl Fn(&Provider) -> bool) -> Result<(), CliError> {
    if config.providers.is_empty() && Starter::settled_by(&has_key).is_none() {
        return Err(CliError::no_provider(has_key(&Provider::Openai)));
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
    let (_host, mut actors) = ActorHost::launch().await?;
    let first_model = FirstModel::start(&mut actors).await;
    let answer = choose_and_write(&mut actors, &first_model, everywhere, &source.records()).await;
    let _ = actors.shutdown_all().await;
    let (chosen, wrote) = match answer? {
        Answer::Written(chosen, wrote) => (chosen, wrote),
        Answer::SignIn => return with_the_plan(output, source).await,
        Answer::Left => {
            banner::print_left(&crate::cli::program_name());
            return Ok(false);
        }
    };
    // The chat draws on an empty window, with this line above its banner.
    chat_ui::start_on_an_empty_window();
    banner::print_chosen(
        &chosen.model,
        setup::title(&chosen.provider),
        &file_named(&wrote, chosen.everywhere),
    );
    Ok(true)
}

/// How the first question ended.
enum Answer {
    /// A model was chosen, and written to this file.
    Written(setup::Chosen, PathBuf),
    /// The person wants to sign in with ChatGPT.
    SignIn,
    /// They left without choosing.
    Left,
}

/// Looks at the machine, asks, and writes the answer down.
async fn choose_and_write(
    actors: &mut ActorRuntime,
    first_model: &FirstModel,
    everywhere: Option<PathBuf>,
    records: &ConfigRecords,
) -> Result<Answer, CliError> {
    let found = setup::Found {
        machine: first_model.look_around().await?,
        home: everywhere.as_deref().map(banner::from_home),
    };
    let chosen = match setup::run(actors, first_model, found).await? {
        setup::Outcome::Chosen(chosen) => chosen,
        setup::Outcome::SignIn => return Ok(Answer::SignIn),
        setup::Outcome::Left => return Ok(Answer::Left),
    };
    let starter = Starter::new(chosen.provider.clone(), &chosen.model)
        .ok_or_else(|| CliError::request("the model has no name"))?;
    let file = init::target_path(chosen.everywhere)?;
    let text = first_model
        .create(&file, &starter, init::notes())
        .await
        .map_err(init::not_written)?;
    init::agree(records, &file, &text);
    Ok(Answer::Written(chosen, file))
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

/// The decision, with the environment passed in so it can be tested.
fn choose(
    config: &mut ActonAIConfig,
    has_key: impl Fn(&Provider) -> bool,
) -> Result<Starter, CliError> {
    let Some(starter) = Starter::settled_by(&has_key) else {
        return Err(CliError::no_provider(has_key(&Provider::Openai)));
    };
    let ActonAIConfig {
        providers,
        default_provider,
        ..
    } = starter.to_config();
    config.providers.extend(providers);
    config.default_provider = default_provider;
    Ok(starter)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_anthropic_key_is_enough_to_run() {
        let mut config = ActonAIConfig::default();
        let chosen =
            choose(&mut config, |provider| *provider == Provider::Anthropic).expect("a provider");

        assert_eq!(config.default_provider.as_deref(), Some("anthropic"));
        let provider = &config.providers["anthropic"];
        assert_eq!(provider.model, chosen.model());
        assert_eq!(provider.api_key_env.as_deref(), Some("ANTHROPIC_API_KEY"));
        assert_eq!(
            provider.api_key, None,
            "the key is never copied into config"
        );
    }

    #[test]
    fn whether_a_provider_can_be_settled_is_known_without_choosing_one() {
        let empty = ActonAIConfig::default();
        assert!(settles(&empty, |_| false).is_err());
        assert!(settles(&empty, |provider| *provider == Provider::Openai).is_err());
        assert!(settles(&empty, |provider| *provider == Provider::Anthropic).is_ok());
        assert!(empty.providers.is_empty(), "nothing was chosen");

        // The same answer as the choice itself gives.
        let mut chosen = ActonAIConfig::default();
        assert!(choose(&mut chosen, |_| false).is_err());
        assert!(settles(&chosen, |_| false).is_err());
        assert!(choose(&mut chosen, |provider| *provider == Provider::Anthropic).is_ok());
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
        let error = choose(&mut ActonAIConfig::default(), |provider| {
            *provider == Provider::Openai
        })
        .expect_err("no model");

        let hint = error.hint().expect("a next step");
        assert!(
            hint.contains("--provider openai") && hint.contains("--model"),
            "{hint}"
        );
    }
    #[test]
    fn the_file_is_named_as_the_person_would_find_it() {
        assert_eq!(
            file_named(Path::new("acton-ai.toml"), false),
            "./acton-ai.toml"
        );
    }
}
