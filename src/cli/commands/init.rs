//! The `init` command — write a starter configuration file.
//!
//! Picks a provider from the flags, or from whichever API key is in the
//! environment, and writes the smallest config that runs. The file never
//! contains a key: it names the environment variable to read one from.

use crate::cli::error::CliError;
use crate::cli::output::{OutputMode, OutputWriter};
use crate::config;
use crate::config::records::ConfigRecords;
use crate::first_model::{
    key_is_set, CreateError, Notes, Provider, Server, ServerAddress, Starter,
};
use serde::Serialize;
use std::io::Write as _;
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

    /// The provider as the library knows it. Ollama is written with its
    /// usual address, whatever this shell says about where it listens.
    fn provider(self) -> Provider {
        match self {
            Self::Anthropic => Provider::Anthropic,
            Self::Openai => Provider::Openai,
            Self::Ollama => Provider::Server(Server::Ollama(ServerAddress::usual_ollama())),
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
    let (provider, model) = choose(provider, args, key_is_set)?;
    let starter = starter(provider, &model)?;
    let path = target_path(args.global)?;
    write(&ConfigRecords::own(), &path, &starter, args.force)?;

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
            let provider = provider.provider();
            if let Some(variable) = provider.key_variable() {
                if !key_is_set(&provider) {
                    output.write_line(&format!("Set {variable} before the first run."))?;
                }
            }
            output.write_line(&format!("Next: {} chat", crate::cli::program_name()))?;
        }
    }
    Ok(())
}

fn starter(provider: InitProvider, model: &str) -> Result<Starter, CliError> {
    Starter::new(provider.provider(), model)
        .ok_or_else(|| CliError::request("pass --model with the name of a model"))
}

/// Settles the provider and model, with the environment passed in.
fn choose(
    provider: Option<InitProvider>,
    args: &InitArgs,
    has_key: impl Fn(&Provider) -> bool,
) -> Result<(InitProvider, String), CliError> {
    let provider = match provider {
        Some(provider) => provider,
        None if has_key(&Provider::Anthropic) => InitProvider::Anthropic,
        None if has_key(&Provider::Openai) => InitProvider::Openai,
        None => {
            return Err(CliError::request(
                "no API key found in the environment to pick a provider from; \
                 pass --provider anthropic, openai or ollama",
            ))
        }
    };
    let model = match (args.model.as_deref().map(str::trim), provider) {
        (Some(model), _) if !model.is_empty() => model.to_string(),
        (_, InitProvider::Anthropic) => Provider::Anthropic.known_models()[0].to_string(),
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

/// Where a configuration is written: the folder the program runs in, or
/// the person's own configuration directory.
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

fn write(
    records: &ConfigRecords,
    path: &Path,
    starter: &Starter,
    force: bool,
) -> Result<(), CliError> {
    let text = if force {
        // The library only creates a file. Replacing one is what the
        // person asked for by name here.
        let text = starter.file_text(&notes()).map_err(not_written)?;
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            crate::owner_only::create_dir_all(parent)?;
        }
        let mut file = crate::owner_only::options()
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        file.write_all(text.as_bytes())?;
        text
    } else {
        starter.create(path, &notes()).map_err(not_written)?
    };
    agree(records, path, &text);
    Ok(())
}

/// Remembers a file as agreed to. It was written because the person asked
/// for it, so it is theirs. A folder's file that was not agreed to would
/// otherwise hold back the provider it was just given.
pub(crate) fn agree(records: &ConfigRecords, path: &Path, text: &str) {
    let _ = crate::config::project_config::remember(records, path, text);
}

/// Why a file was not written, with what to do about it.
pub(crate) fn not_written(error: CreateError) -> CliError {
    match error {
        CreateError::AlreadyThere(path) => CliError::request(format!(
            "{} already exists; pass --force to replace it",
            path.display()
        )),
        other => CliError::request(other.to_string()),
    }
}

/// What this program writes around the settings.
pub(crate) fn notes() -> Notes {
    Notes {
        above: ABOVE.to_string(),
        below: BELOW.to_string(),
    }
}

const ABOVE: &str = "\
# Acton AI configuration, written by `acton-ai init`.
# `acton-ai config` shows the values in effect and where they came from.
";

const BELOW: &str = r#"# The CLI confines its file and shell tools to the directory it runs in, runs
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
# deny = ["web_fetch", "web_search"]
#
# [web_search]
# provider = "brave"   # brave, tavily, searxng or duckduckgo; the model's
#                      # queries are sent to this service. Unset, a
#                      # BRAVE_API_KEY or TAVILY_API_KEY chooses it, and
#                      # without one DuckDuckGo is tried, which often refuses.
# latest_release = false   # do not offer the tool that asks GitHub's public
#                          # API for a project's latest release
#
# [skills]
# paths = ["skills"]   # more folders with skills
# folders = false      # chats do not read ~/.agents/skills and the project's
#                      # .agents/skills
#
# [sandbox]
# enabled = false      # run shell commands without the sandbox
"#;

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
        let (provider, model) = choose(None, &args(None), |provider| {
            *provider == Provider::Anthropic
        })
        .expect("anthropic");
        assert_eq!(provider, InitProvider::Anthropic);
        assert_eq!(model, Provider::Anthropic.known_models()[0]);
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
            (
                InitProvider::Anthropic,
                Provider::Anthropic.known_models()[0],
            ),
            (InitProvider::Openai, "a-model"),
            (InitProvider::Ollama, "qwen2.5:7b"),
        ] {
            let text = starter(provider, model)
                .and_then(|starter| starter.file_text(&notes()).map_err(not_written))
                .expect("a file");
            let loaded = config::from_str(&text).expect("the written file parses");

            assert_eq!(loaded.default_provider.as_deref(), Some(provider.name()));
            let entry = &loaded.providers[provider.name()];
            assert_eq!(entry.model, model);
            assert_eq!(entry.api_key, None);
            assert_eq!(
                entry.api_key_env.as_deref(),
                provider.provider().key_variable()
            );
        }
    }

    #[test]
    fn an_existing_file_is_kept_unless_forced() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let path = dir.path().join("acton-ai.toml");
        std::fs::write(&path, "mine").expect("seed");

        let new = starter(InitProvider::Openai, "a-model").expect("a starter");
        let records = ConfigRecords::kept_in(&dir.path().join("records"));
        let error = write(&records, &path, &new, false).expect_err("must not overwrite");
        assert!(error.to_string().contains("--force"), "{error}");
        assert_eq!(std::fs::read_to_string(&path).expect("read"), "mine");

        write(&records, &path, &new, true).expect("forced");
        assert_eq!(
            std::fs::read_to_string(&path).expect("read"),
            new.file_text(&notes()).expect("a file")
        );
    }
}
