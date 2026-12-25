//! What happens when the CLI is run with no provider configured.
//!
//! A first run should either work or say exactly what to do next. With an
//! Anthropic API key in the environment it works: the key is enough to pick
//! a provider and a model. Otherwise the error names the one command that
//! fixes it, [`init`](crate::cli::commands::init).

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
}
