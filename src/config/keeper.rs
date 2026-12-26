//! The actor that holds a runtime's configuration.
//!
//! One keeper is started with every runtime, before the actors that the
//! configuration shapes. It holds what the configuration said, with every
//! credential taken out, and the file it was read from when there was one.
//! Anything outside the runtime that wants to know what it runs on (a
//! settings screen, a command, a tool the model calls) asks the keeper
//! instead of reading a file that may not be the one in use.
//!
//! ```rust,ignore
//! let settings = runtime.settings().await?;
//! println!("from {:?}, revision {}", settings.file, settings.revision);
//! for setting in &settings.entries {
//!     println!("{} = {}", setting.key, setting.value);
//! }
//! ```
//!
//! It answers reads today. It is where a change to a setting will be
//! checked, written to the file and announced, so that the actors using a
//! value replace it while the runtime runs.
//!
//! # What it holds, and what it does not
//!
//! The keeper holds the configuration as it was given to the builder:
//! [`from_config_file`](crate::facade::ActonAIBuilder::from_config_file),
//! [`from_config`](crate::facade::ActonAIBuilder::from_config) or
//! [`apply_config`](crate::facade::ActonAIBuilder::apply_config). A value
//! the program then set on the builder itself, such as another default
//! provider, is the program's and is not listed.
//!
//! It holds no key. An `api_key` written into the file is listed as
//! `[redacted]`, which says that one is set and nothing else; a password
//! inside an address, an MCP server's environment and telemetry headers are
//! treated the same way. A key therefore cannot leave in a message.

use std::path::PathBuf;

use acton_reactive::prelude::*;

use super::ActonAIConfig;

/// Asks a runtime's configuration keeper for the settings it holds.
///
/// Answered with [`Settings`]. From outside the actor system use
/// [`ActonAI::settings`](crate::facade::ActonAI::settings), which sends
/// this.
#[acton_message]
pub struct ReadSettings;

impl Request for ReadSettings {
    type Response = Settings;
}

/// What a runtime's configuration said, as its keeper holds it.
#[acton_message]
#[non_exhaustive]
pub struct Settings {
    /// Goes up by one with every change the keeper applies. Two answers
    /// with the same revision hold the same settings.
    pub revision: u64,
    /// The file the configuration was read from, when it came from one.
    /// `None` for a configuration the program built itself.
    pub file: Option<PathBuf>,
    /// Every key the configuration set, in the order of their names.
    pub entries: Vec<Setting>,
}

impl Settings {
    /// The value of `key`, written as in a TOML file, when the
    /// configuration set it.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&str> {
        self.entries
            .binary_search_by(|setting| setting.key.as_str().cmp(key))
            .ok()
            .map(|at| self.entries[at].value.as_str())
    }
}

/// One key of the configuration and its value.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Setting {
    /// The key as a path through the file's tables:
    /// `providers.local.temperature`.
    pub key: String,
    /// The value as a TOML file writes it: `0.2`, `"auto"`, `["a", "b"]`.
    /// A credential is `"[redacted]"`.
    pub value: String,
}

/// What the builder hands the keeper it starts.
#[derive(Debug, Clone, Default)]
pub(crate) struct Kept {
    /// The configuration with its credentials taken out.
    pub(crate) shown: ActonAIConfig,
    pub(crate) file: Option<PathBuf>,
}

impl Kept {
    /// `config` as the keeper may hold it: without a credential.
    pub(crate) fn of(config: &ActonAIConfig, file: Option<PathBuf>) -> Self {
        Self {
            shown: crate::cli::commands::config::scrub_secrets(config.clone()),
            file,
        }
    }
}

/// The keeper's state. One actor owns it; a change will arrive as a
/// message and be applied in a `mutate_on` handler.
#[acton_actor]
pub(crate) struct ConfigKeeper {
    revision: u64,
    file: Option<PathBuf>,
    entries: Vec<Setting>,
}

impl ConfigKeeper {
    /// Starts the keeper of `runtime` holding `kept`.
    pub(crate) async fn spawn(runtime: &mut ActorRuntime, kept: Kept) -> ActorHandle {
        let mut keeper = runtime.new_actor_with_name::<Self>("config_keeper".to_string());
        keeper.model.file = kept.file;
        keeper.model.entries = entries(&kept.shown);
        keeper.act_on::<ReadSettings>(|actor, ctx| {
            let reply = ctx.reply_envelope();
            let settings = Settings {
                revision: actor.model.revision,
                file: actor.model.file.clone(),
                entries: actor.model.entries.clone(),
            };
            Reply::pending(async move { reply.send(settings).await })
        });
        keeper.start().await
    }
}

/// Every key `config` sets, flattened to paths and sorted by them.
fn entries(config: &ActonAIConfig) -> Vec<Setting> {
    // A configuration that was read from TOML is written as TOML again.
    // Should one hold something TOML cannot say, it lists nothing rather
    // than something wrong.
    let Ok(toml::Value::Table(table)) = toml::Value::try_from(config) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    flatten("", &table, &mut found);
    found.sort_by(|a, b| a.key.cmp(&b.key));
    found
}

/// The top-level maps a configuration writes out even when the file never
/// named them.
fn is_always_there(name: &str) -> bool {
    matches!(name, "providers" | "mcp_servers")
}

fn flatten(under: &str, table: &toml::Table, found: &mut Vec<Setting>) {
    for (name, value) in table {
        let key = if under.is_empty() {
            name.clone()
        } else {
            format!("{under}.{name}")
        };
        match value {
            toml::Value::Table(inner) if !inner.is_empty() => flatten(&key, inner, found),
            // The two maps every configuration has, named or not, say
            // nothing when empty.
            toml::Value::Table(_) if under.is_empty() && is_always_there(name) => {}
            // Any other section that is there and empty still says
            // something: `[sandbox]` with nothing under it turns the
            // sandbox's defaults on.
            toml::Value::Table(_) => found.push(Setting {
                key,
                value: "{}".to_string(),
            }),
            other => found.push(Setting {
                key,
                value: other.to_string(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actor_host::ActorHost;

    const FILE: &str = r#"
default_provider = "local"

[providers.local]
type = "openai-compatible"
model = "gemma"
base_url = "http://someone:hunter2@127.0.0.1:8080/v1"
temperature = 0.2

[providers.claude]
type = "anthropic"
model = "claude-opus-5-6"
api_key = "sk-ant-not-a-real-key"

[budget]
total_usd = 5.0

[tool_policy]
deny = ["bash"]
"#;

    /// The places a credential can hide that are not named for one.
    const ELSEWHERE: &str = r#"
[web_search]
provider = "searxng"
base_url = "https://searcher:hunter3@search.example.com"

[persistence]
db_path = "sessions/chat.db"

[mcp_servers.docs]
url = "https://mcp.example.com/sse"

[mcp_servers.docs.events.changes]
name = "changes"
mode = "webhook"
arguments = { api_key = "hunter4", topic = "docs" }
webhook = { url = "https://hook:hunter5@hooks.example.com/in", listen = "127.0.0.1:9000" }
"#;

    async fn asked(kept: Kept) -> Settings {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let keeper = ConfigKeeper::spawn(&mut runtime, kept).await;
        let settings = keeper.ask(ReadSettings).await.expect("the keeper answers");
        runtime.shutdown_all().await.expect("a clean shutdown");
        settings
    }

    #[tokio::test]
    async fn the_keeper_lists_what_the_configuration_said() {
        let config = crate::config::from_str(FILE).expect("a configuration");
        let file = PathBuf::from("/somewhere/acton-ai.toml");
        let settings = asked(Kept::of(&config, Some(file.clone()))).await;

        assert_eq!(settings.revision, 0);
        assert_eq!(settings.file, Some(file));
        assert_eq!(settings.get("default_provider"), Some("\"local\""));
        assert_eq!(settings.get("providers.local.temperature"), Some("0.2"));
        assert_eq!(settings.get("budget.total_usd"), Some("5.0"));
        assert_eq!(settings.get("tool_policy.deny"), Some("[\"bash\"]"));
        assert_eq!(settings.get("providers.local.top_p"), None, "not set");
        let keys: Vec<&str> = settings
            .entries
            .iter()
            .map(|one| one.key.as_str())
            .collect();
        let mut sorted = keys.clone();
        sorted.sort_unstable();
        assert_eq!(keys, sorted, "`get` searches a sorted list");
    }

    #[tokio::test]
    async fn the_keeper_holds_no_credential() {
        let config =
            crate::config::from_str(&format!("{FILE}{ELSEWHERE}")).expect("a configuration");
        let settings = asked(Kept::of(&config, None)).await;

        let all = format!("{settings:?}");
        assert!(!all.contains("sk-ant-not-a-real-key"), "{all}");
        assert!(!all.contains("hunter2"), "{all}");
        // Nor the ones in an address or a free-form value elsewhere.
        for secret in ["hunter3", "hunter4", "hunter5"] {
            assert!(!all.contains(secret), "{secret} in {all}");
        }
        // What is no credential stays as it was written.
        assert_eq!(
            settings.get("persistence.db_path"),
            Some("\"sessions/chat.db\"")
        );
        assert_eq!(
            settings.get("mcp_servers.docs.events.changes.arguments.topic"),
            Some("\"docs\"")
        );
        assert!(
            settings
                .get("web_search.base_url")
                .is_some_and(|address| address.contains("search.example.com")),
            "{all}"
        );
        // That a key is set is still said.
        assert_eq!(
            settings.get("providers.claude.api_key"),
            Some("\"[redacted]\"")
        );
        assert_eq!(settings.file, None);
    }

    /// A runtime answers for the file it was launched from, and a program
    /// that loaded the file itself can say which it was.
    #[tokio::test]
    async fn a_runtime_says_which_file_it_runs_on() {
        let folder = tempfile::tempdir().expect("a folder");
        let path = folder.path().join("team.toml");
        let text = FILE
            .replace("8080", "1")
            .replace("total_usd = 5.0", "total_usd = 5.0\nallow_unpriced = true");
        std::fs::write(&path, text).expect("written");

        let runtime = crate::facade::ActonAI::builder()
            .app_name("settings-read")
            .from_config_file(&path)
            .expect("a configuration")
            .launch()
            .await
            .expect("the runtime starts");
        let settings = runtime.settings().await.expect("settings");
        runtime.shutdown().await.expect("a clean shutdown");

        assert_eq!(settings.file.as_deref(), Some(path.as_path()));
        assert_eq!(settings.get("providers.local.model"), Some("\"gemma\""));
        assert!(!format!("{settings:?}").contains("sk-ant-not-a-real-key"));

        let config = crate::config::from_path(&path).expect("a configuration");
        let runtime = crate::facade::ActonAI::builder()
            .app_name("settings-read-applied")
            .config_file(&path)
            .apply_config(config)
            .expect("a configuration")
            .launch()
            .await
            .expect("the runtime starts");
        let settings = runtime.settings().await.expect("settings");
        runtime.shutdown().await.expect("a clean shutdown");
        assert_eq!(settings.file.as_deref(), Some(path.as_path()));
    }

    #[tokio::test]
    async fn a_runtime_with_no_configuration_lists_nothing() {
        let settings = asked(Kept::default()).await;
        assert!(settings.entries.is_empty(), "{settings:?}");
    }
}
