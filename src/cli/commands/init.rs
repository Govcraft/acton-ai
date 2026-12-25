//! The `init` command — write a starter configuration file.
//!
//! Picks a provider from the flags, or from whichever API key is in the
//! environment, and writes the smallest config that runs. The file never
//! contains a key: it names the environment variable to read one from.

use crate::cli::error::CliError;
use crate::cli::first_run::{is_set, ANTHROPIC_KEY, DEFAULT_ANTHROPIC_MODEL, OPENAI_KEY};
use crate::cli::output::{OutputMode, OutputWriter};
use crate::config;
use serde::Serialize;
use std::path::{Path, PathBuf};

/// A provider `init` knows how to write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitProvider {
    /// Anthropic's API, keyed by ANTHROPIC_API_KEY.
    Anthropic,
    /// OpenAI's API, keyed by OPENAI_API_KEY.
    Openai,
    /// A local Ollama server.
    Ollama,
}

impl InitProvider {
    fn name(self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic",
            Self::Openai => "openai",
            Self::Ollama => "ollama",
        }
    }

    /// Reads the value of the global `--provider` flag, which for every
    /// other command names a provider the config already defines.
    fn parse(name: &str) -> Result<Self, CliError> {
        match name {
            "anthropic" => Ok(Self::Anthropic),
            "openai" => Ok(Self::Openai),
            "ollama" => Ok(Self::Ollama),
            other => Err(CliError::request(format!(
                "init cannot write a config for provider '{other}'; use anthropic, openai or ollama"
            ))),
        }
    }
}

/// Options for the init command.
#[derive(Debug, clap::Args)]
pub struct InitArgs {
    /// Model to use. Required for openai and ollama.
    #[arg(long)]
    pub model: Option<String>,

    /// Write ~/.config/acton-ai/config.toml instead of ./acton-ai.toml.
    #[arg(long)]
    pub global: bool,

    /// Replace a config file that already exists.
    #[arg(long)]
    pub force: bool,
}

#[derive(Debug, Serialize)]
struct InitReport {
    path: String,
    provider: &'static str,
    model: String,
}

/// Execute the init command.
///
/// `provider` is the global `--provider` flag: anthropic, openai or ollama.
/// Without it, the API key in the environment picks.
pub fn execute(
    args: &InitArgs,
    output: &OutputWriter,
    provider: Option<&str>,
) -> Result<(), CliError> {
    let provider = provider.map(InitProvider::parse).transpose()?;
    let (provider, model) = choose(provider, args, is_set)?;
    let path = target_path(args.global)?;
    write(&path, &render(provider, &model), args.force)?;

    match output.mode() {
        OutputMode::Json => output.write_json(&InitReport {
            path: path.display().to_string(),
            provider: provider.name(),
            model,
        })?,
        OutputMode::Plain => {
            output.write_line(&format!(
                "Wrote {} for {} with {model}.",
                path.display(),
                provider.name()
            ))?;
            if let Some(variable) = key_variable(provider) {
                if !is_set(variable) {
                    output.write_line(&format!("Set {variable} before the first run."))?;
                }
            }
            output.write_line(&format!("Next: {} chat", crate::cli::program_name()))?;
        }
    }
    Ok(())
}

fn key_variable(provider: InitProvider) -> Option<&'static str> {
    match provider {
        InitProvider::Anthropic => Some(ANTHROPIC_KEY),
        InitProvider::Openai => Some(OPENAI_KEY),
        InitProvider::Ollama => None,
    }
}

/// Settles the provider and model, with the environment passed in.
fn choose(
    provider: Option<InitProvider>,
    args: &InitArgs,
    is_set: impl Fn(&str) -> bool,
) -> Result<(InitProvider, String), CliError> {
    let provider = match provider {
        Some(provider) => provider,
        None if is_set(ANTHROPIC_KEY) => InitProvider::Anthropic,
        None if is_set(OPENAI_KEY) => InitProvider::Openai,
        None => {
            return Err(CliError::request(
                "no API key found in the environment to pick a provider from; \
                 pass --provider anthropic, openai or ollama",
            ))
        }
    };
    let model = match (args.model.as_deref().map(str::trim), provider) {
        (Some(model), _) if !model.is_empty() => model.to_string(),
        (_, InitProvider::Anthropic) => DEFAULT_ANTHROPIC_MODEL.to_string(),
        (_, InitProvider::Openai) => {
            return Err(CliError::request(
                "pass --model with the OpenAI model to use; init does not guess one",
            ))
        }
        (_, InitProvider::Ollama) => {
            return Err(CliError::request(
                "pass --model with a model you have pulled; `ollama list` shows them",
            ))
        }
    };
    Ok((provider, model))
}

pub(crate) fn target_path(global: bool) -> Result<PathBuf, CliError> {
    if !global {
        return Ok(PathBuf::from("acton-ai.toml"));
    }
    config::xdg_config_dir()
        .map(|dir| dir.join("config.toml"))
        .ok_or_else(|| {
            CliError::request("this platform has no user configuration directory for --global")
        })
}

fn write(path: &Path, contents: &str, force: bool) -> Result<(), CliError> {
    if path.exists() && !force {
        return Err(CliError::request(format!(
            "{} already exists; pass --force to replace it",
            path.display()
        )));
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, contents)?;
    Ok(())
}

/// The file `init` writes. Quoting goes through the TOML serializer so a
/// model name cannot break out of its string.
fn render(provider: InitProvider, model: &str) -> String {
    let name = provider.name();
    let model = toml::Value::String(model.to_string());
    let key_line = key_variable(provider)
        .map(|variable| format!("api_key_env = \"{variable}\"\n"))
        .unwrap_or_default();
    let ollama_lines = if provider == InitProvider::Ollama {
        "base_url = \"http://localhost:11434\"\ntimeout_secs = 300\n"
    } else {
        ""
    };
    format!(
        r#"# Acton AI configuration, written by `acton-ai init`.
# `acton-ai config` shows the values in effect and where they came from.

default_provider = "{name}"

[providers.{name}]
type = "{name}"
model = {model}
{key_line}{ollama_lines}
# The CLI confines its file and shell tools to the directory it runs in, runs
# shell commands in a sandbox, and asks before a tool changes anything. A run
# with nobody to ask refuses those tools unless they are approved here.
#
# [cli]
# approval = "ask"     # "ask", "auto" or "deny"; --approval overrides it
# agents_md = true     # add the project's AGENTS.md files to the system prompt
# memory = true        # let chats keep facts about a project; see `memory list`
#
# [tool_policy]
# allow = ["read_file", "glob", "grep", "bash"]   # these never wait for approval
# deny = ["web_fetch"]
#
# [sandbox]
# enabled = false      # run shell commands without the sandbox
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(model: Option<&str>) -> InitArgs {
        InitArgs {
            model: model.map(str::to_string),
            global: false,
            force: false,
        }
    }

    #[test]
    fn the_key_in_the_environment_picks_the_provider() {
        let (provider, model) =
            choose(None, &args(None), |name| name == ANTHROPIC_KEY).expect("anthropic");
        assert_eq!(provider, InitProvider::Anthropic);
        assert_eq!(model, DEFAULT_ANTHROPIC_MODEL);
    }

    #[test]
    fn a_provider_without_a_known_default_model_must_be_told_one() {
        for provider in [InitProvider::Openai, InitProvider::Ollama] {
            let error = choose(Some(provider), &args(None), |_| false).expect_err("needs a model");
            assert!(error.to_string().contains("--model"), "{error}");
            let (_, model) =
                choose(Some(provider), &args(Some("some-model")), |_| false).expect("a model");
            assert_eq!(model, "some-model");
        }
    }

    #[test]
    fn no_key_and_no_flag_asks_for_a_provider() {
        let error = choose(None, &args(None), |_| false).expect_err("nothing to go on");
        assert!(error.to_string().contains("--provider"), "{error}");
    }

    #[test]
    fn only_providers_init_can_write_are_accepted() {
        assert_eq!(
            InitProvider::parse("openai").expect("known"),
            InitProvider::Openai
        );
        let error = InitProvider::parse("local").expect_err("not one init writes");
        assert!(
            error.to_string().contains("anthropic, openai or ollama"),
            "{error}"
        );
    }

    #[test]
    fn every_written_file_loads_and_holds_no_key() {
        for (provider, model) in [
            (InitProvider::Anthropic, DEFAULT_ANTHROPIC_MODEL),
            (InitProvider::Openai, "a-model"),
            (InitProvider::Ollama, "qwen2.5:7b"),
        ] {
            let text = render(provider, model);
            let loaded = config::from_str(&text).expect("the written file parses");

            assert_eq!(loaded.default_provider.as_deref(), Some(provider.name()));
            let entry = &loaded.providers[provider.name()];
            assert_eq!(entry.model, model);
            assert_eq!(entry.api_key, None);
            assert_eq!(entry.api_key_env.as_deref(), key_variable(provider));
        }
    }

    #[test]
    fn a_model_name_cannot_inject_configuration() {
        let text = render(
            InitProvider::Ollama,
            "x\"\n[tool_policy]\nallow = [\"*\"]\n#",
        );
        let loaded = config::from_str(&text).expect("still one string");
        assert!(loaded.tool_policy.is_none());
    }

    #[test]
    fn an_existing_file_is_kept_unless_forced() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let path = dir.path().join("acton-ai.toml");
        std::fs::write(&path, "mine").expect("seed");

        let error = write(&path, "new", false).expect_err("must not overwrite");
        assert!(error.to_string().contains("--force"), "{error}");
        assert_eq!(std::fs::read_to_string(&path).expect("read"), "mine");

        write(&path, "new", true).expect("forced");
        assert_eq!(std::fs::read_to_string(&path).expect("read"), "new");
    }
}
