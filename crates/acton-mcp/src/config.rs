use crate::events::EventSubscription;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap},
    path::PathBuf,
    time::Duration,
};

/// Configuration for a single external MCP server.
///
/// Exactly one transport must be selected: `command` (stdio child process) or
/// `url` (streamable HTTP). Setting both, or neither, is rejected at launch
/// with an error naming the server.
///
/// # TOML
///
/// ```toml
/// [mcp_servers.filesystem]
/// command = "npx"
/// args = ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
/// env = { RUST_LOG = "info" }
/// inherit_env = ["GITHUB_TOKEN"]
/// tool_timeout_secs = 60
/// enabled_tools = ["read_file", "list_directory"]
///
/// [mcp_servers.linear]
/// url = "https://mcp.linear.app/mcp"
/// auth_token_env = "LINEAR_MCP_TOKEN"
/// ```
///
/// # Programmatic
///
/// ```rust
/// use acton_mcp::McpServerConfig;
///
/// let fs = McpServerConfig::stdio("npx")
///     .with_args(["-y", "@modelcontextprotocol/server-filesystem", "/tmp"])
///     .with_tool_timeout_secs(60);
///
/// let linear = McpServerConfig::http("https://mcp.linear.app/mcp")
///     .with_auth_token_env("LINEAR_MCP_TOKEN");
/// # assert_eq!(fs.command.as_deref(), Some("npx"));
/// # assert_eq!(linear.auth_token_env.as_deref(), Some("LINEAR_MCP_TOKEN"));
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct McpServerConfig {
    /// Program to spawn for a stdio server. Mutually exclusive with `url`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,

    /// Arguments passed to `command`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,

    /// Extra environment variables for the spawned child process.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub env: HashMap<String, String>,

    /// Names of environment variables the spawned child process is given
    /// even when the embedding application withholds them.
    ///
    /// A child process starts with this process's environment. An
    /// application can name variables that hold its own secrets with
    /// [`with_withheld_env`](Self::with_withheld_env), and the child then
    /// starts without them. A server that needs one of them says so here.
    /// A variable set in `env` is always given, with the value set there.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inherit_env: Vec<String>,

    /// Names of environment variables the embedding application does not
    /// want a spawned child process to have. Set in code only, never read
    /// from or written to a file. See [`inherit_env`](Self::inherit_env).
    #[serde(skip)]
    pub withheld_env: Vec<String>,

    /// Working directory for the spawned child process.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<PathBuf>,

    /// Streamable-HTTP endpoint. Mutually exclusive with `command`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,

    /// Name of an environment variable holding a bearer token for `url`.
    ///
    /// When set, the variable must resolve to a non-empty value; the
    /// connection fails rather than silently proceeding unauthenticated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_token_env: Option<String>,

    /// Per-call timeout in seconds. Defaults to
    /// [`DEFAULT_MCP_TOOL_TIMEOUT_SECS`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_timeout_secs: Option<u64>,

    /// Allowlist of remote (unprefixed) tool names to expose.
    ///
    /// `None` exposes every discovered tool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled_tools: Option<Vec<String>>,

    /// Opt-in SEP-3415 subscriptions, keyed by a local name. Empty keeps
    /// the original MCP initialization and tool-only behavior.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub events: BTreeMap<String, EventSubscription>,
}

/// Default per-call timeout applied when a server sets no `tool_timeout_secs`.
pub const DEFAULT_MCP_TOOL_TIMEOUT_SECS: u64 = 60;

impl McpServerConfig {
    /// Creates a stdio (child process) server configuration.
    #[must_use]
    pub fn stdio(command: impl Into<String>) -> Self {
        Self {
            command: Some(command.into()),
            ..Self::default()
        }
    }

    /// Creates a streamable-HTTP server configuration.
    #[must_use]
    pub fn http(url: impl Into<String>) -> Self {
        Self {
            url: Some(url.into()),
            ..Self::default()
        }
    }

    /// Appends command-line arguments for a stdio server.
    #[must_use]
    pub fn with_args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.args.extend(args.into_iter().map(Into::into));
        self
    }

    /// Sets one environment variable for a stdio server.
    #[must_use]
    pub fn with_env_var(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.env.insert(key.into(), value.into());
        self
    }

    /// Names environment variables a stdio server is given even when the
    /// application withholds them. See [`inherit_env`](Self::inherit_env).
    #[must_use]
    pub fn with_inherit_env<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.inherit_env.extend(names.into_iter().map(Into::into));
        self
    }

    /// Names environment variables a stdio server is started without,
    /// unless [`inherit_env`](Self::inherit_env) or `env` names them too.
    ///
    /// This replaces the names given before. The same names apply every
    /// time the server is started, a restart included.
    #[must_use]
    pub fn with_withheld_env<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.withheld_env = names.into_iter().map(Into::into).collect();
        self
    }

    /// The variables a stdio server is started without: the withheld ones
    /// that neither [`inherit_env`](Self::inherit_env) nor `env` names.
    /// In name order, each once. Empty for an HTTP server, which is not a
    /// process of ours.
    #[must_use]
    pub fn env_kept_from_child(&self) -> Vec<String> {
        if self.command.is_none() {
            return Vec::new();
        }
        let mut names: Vec<String> = self
            .withheld_env
            .iter()
            .filter(|name| !self.inherit_env.contains(name) && !self.env.contains_key(*name))
            .cloned()
            .collect();
        names.sort();
        names.dedup();
        names
    }

    /// One sentence that tells a person which variables `server` is
    /// started without and the exact line that gives them back, or `None`
    /// when it is started with everything.
    #[must_use]
    pub fn withheld_env_hint(&self, server: &str) -> Option<String> {
        let kept = self.env_kept_from_child();
        if kept.is_empty() {
            return None;
        }
        let quoted: Vec<String> = kept.iter().map(|name| format!("\"{name}\"")).collect();
        let (noun, verb, pronoun) = if kept.len() == 1 {
            ("variable", "holds", "it")
        } else {
            ("variables", "hold", "them")
        };
        Some(format!(
            "MCP server '{server}' is started without the environment {noun} {}, which {verb} \
             a key this application uses. If the server needs {pronoun}, add \
             `inherit_env = [{}]` under `[mcp_servers.{server}]`.",
            kept.join(", "),
            quoted.join(", "),
        ))
    }

    /// Sets the working directory for a stdio server.
    #[must_use]
    pub fn with_cwd(mut self, cwd: impl Into<PathBuf>) -> Self {
        self.cwd = Some(cwd.into());
        self
    }

    /// Sets the environment variable holding the bearer token for an HTTP server.
    #[must_use]
    pub fn with_auth_token_env(mut self, var: impl Into<String>) -> Self {
        self.auth_token_env = Some(var.into());
        self
    }

    /// Sets the per-call timeout in seconds.
    #[must_use]
    pub fn with_tool_timeout_secs(mut self, secs: u64) -> Self {
        self.tool_timeout_secs = Some(secs);
        self
    }

    /// Restricts the exposed tools to the given remote names.
    #[must_use]
    pub fn with_enabled_tools<I, S>(mut self, tools: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.enabled_tools = Some(tools.into_iter().map(Into::into).collect());
        self
    }

    /// Subscribe to one upstream event under a stable, local name.
    #[must_use]
    pub fn with_event(mut self, alias: impl Into<String>, event: EventSubscription) -> Self {
        self.events.insert(alias.into(), event);
        self
    }

    /// The resolved per-call timeout.
    #[must_use]
    pub fn tool_timeout(&self) -> Duration {
        Duration::from_secs(
            self.tool_timeout_secs
                .unwrap_or(DEFAULT_MCP_TOOL_TIMEOUT_SECS),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_withheld_variable_is_kept_from_a_child_unless_the_server_asks_for_it() {
        let config = McpServerConfig::stdio("server")
            .with_withheld_env(["B_KEY", "A_KEY", "SET_KEY", "ASKED_KEY", "A_KEY"])
            .with_env_var("SET_KEY", "mine")
            .with_inherit_env(["ASKED_KEY"]);

        assert_eq!(config.env_kept_from_child(), ["A_KEY", "B_KEY"]);
    }

    #[test]
    fn nothing_is_kept_from_an_http_server() {
        let config = McpServerConfig::http("https://example.test/mcp").with_withheld_env(["A_KEY"]);

        assert!(config.env_kept_from_child().is_empty());
        assert_eq!(config.withheld_env_hint("remote"), None);
    }

    #[test]
    fn the_hint_names_the_server_the_variable_and_the_line_to_add() {
        let one = McpServerConfig::stdio("server").with_withheld_env(["A_KEY"]);
        assert_eq!(
            one.withheld_env_hint("files").as_deref(),
            Some(
                "MCP server 'files' is started without the environment variable A_KEY, which \
                 holds a key this application uses. If the server needs it, add \
                 `inherit_env = [\"A_KEY\"]` under `[mcp_servers.files]`."
            )
        );

        let two = McpServerConfig::stdio("server").with_withheld_env(["A_KEY", "B_KEY"]);
        let hint = two.withheld_env_hint("files").unwrap();
        assert!(
            hint.contains("variables A_KEY, B_KEY, which hold"),
            "{hint}"
        );
        assert!(
            hint.contains("`inherit_env = [\"A_KEY\", \"B_KEY\"]`"),
            "{hint}"
        );

        let asked = one.with_inherit_env(["A_KEY"]);
        assert_eq!(asked.withheld_env_hint("files"), None);
    }

    #[test]
    fn inherit_env_is_read_from_a_file_and_the_withheld_names_never_are() {
        let config: McpServerConfig = serde_json::from_value(serde_json::json!({
            "command": "server",
            "inherit_env": ["A_KEY"],
            "withheld_env": ["B_KEY"],
        }))
        .unwrap();
        assert_eq!(config.inherit_env, ["A_KEY"]);
        assert!(config.withheld_env.is_empty());

        let written = serde_json::to_string(&config.with_withheld_env(["B_KEY"])).unwrap();
        assert!(written.contains("inherit_env"), "{written}");
        assert!(!written.contains("B_KEY"), "{written}");
    }
}
