//! Configuration file loading.
//!
//! This module handles loading acton-ai configuration from TOML files
//! at XDG-compliant locations.

use crate::config::types::ActonAIConfig;
use crate::error::{ActonAIError, ActonAIErrorKind};
use std::path::{Path, PathBuf};

/// Default configuration file name for project-local config.
const LOCAL_CONFIG_NAME: &str = "acton-ai.toml";

/// Default configuration file name within XDG config directory.
const XDG_CONFIG_NAME: &str = "config.toml";

/// Application name for XDG directory lookup.
const APP_NAME: &str = "acton-ai";

/// Loads configuration from the default search paths.
///
/// Search order:
/// 1. `./acton-ai.toml` (project-local)
/// 2. `~/.config/acton-ai/config.toml` (XDG config)
///
/// Returns an empty configuration if no config file is found.
///
/// # Errors
///
/// Returns an error if a config file exists but cannot be parsed.
///
/// # Example
///
/// ```rust,ignore
/// use acton_ai::config::load;
///
/// let config = load()?;
/// if config.is_empty() {
///     println!("No configuration file found, using defaults");
/// }
/// ```
pub fn load() -> Result<ActonAIConfig, ActonAIError> {
    // Try project-local config first
    let local_path = PathBuf::from(LOCAL_CONFIG_NAME);
    if local_path.exists() {
        return from_path(&local_path);
    }

    // Try XDG config directory
    if let Some(config_dir) = dirs::config_dir() {
        let xdg_path = config_dir.join(APP_NAME).join(XDG_CONFIG_NAME);
        if xdg_path.exists() {
            return from_path(&xdg_path);
        }
    }

    // No config file found - return empty config
    Ok(ActonAIConfig::default())
}

/// Loads configuration from a specific file path.
///
/// # Arguments
///
/// * `path` - Path to the TOML configuration file
///
/// # Errors
///
/// Returns an error if:
/// - The file cannot be read
/// - The file contains invalid TOML
/// - The TOML doesn't match the expected schema
///
/// # Example
///
/// ```rust,ignore
/// use acton_ai::config::from_path;
/// use std::path::Path;
///
/// let config = from_path(Path::new("/etc/acton-ai/config.toml"))?;
/// ```
pub fn from_path(path: &Path) -> Result<ActonAIConfig, ActonAIError> {
    let contents = std::fs::read_to_string(path).map_err(|e| {
        ActonAIError::new(ActonAIErrorKind::Configuration {
            field: "config_file".to_string(),
            reason: format!("failed to read '{}': {}", path.display(), e),
        })
    })?;

    from_str(&contents).map_err(|e| {
        ActonAIError::new(ActonAIErrorKind::Configuration {
            field: "config_file".to_string(),
            reason: format!("failed to parse '{}': {}", path.display(), e),
        })
    })
}

/// Parses configuration from a TOML string.
///
/// # Arguments
///
/// * `toml_str` - TOML configuration content
///
/// # Errors
///
/// Returns an error if the TOML is invalid or doesn't match the schema.
///
/// # Example
///
/// ```rust,ignore
/// use acton_ai::config::from_str;
///
/// let toml = r#"
/// default_provider = "ollama"
///
/// [providers.ollama]
/// type = "ollama"
/// model = "qwen2.5:7b"
/// "#;
///
/// let config = from_str(toml)?;
/// ```
pub fn from_str(toml_str: &str) -> Result<ActonAIConfig, ActonAIError> {
    // No line of the source is echoed: it could hold a credential. A
    // schema error is reported by its path, and one of syntax by its line.
    let read = serde_path_to_error::deserialize(toml::Deserializer::new(toml_str));
    let config: ActonAIConfig = read.map_err(|e| {
        let reason = if e.path().iter().next().is_some() {
            format!("invalid TOML at {}: {}", e.path(), e.inner().message())
        } else {
            invalid_toml(toml_str, e.inner())
        };
        ActonAIError::new(ActonAIErrorKind::Configuration {
            field: "config".to_string(),
            reason,
        })
    })?;
    config.check_models()?;
    Ok(config)
}

/// What is wrong with `text`, by the number of the line and not by what
/// the line says.
pub(crate) fn invalid_toml(text: &str, error: &toml::de::Error) -> String {
    let line = error.span().map_or_else(String::new, |span| {
        let before = &text.as_bytes()[..span.start.min(text.len())];
        let line = 1 + before.iter().filter(|byte| **byte == b'\n').count();
        format!(" at line {line}")
    });
    let what = error.message().replace('\n', ", ");
    format!("invalid TOML{line}: {what}")
}

/// Returns the paths that would be searched for configuration files.
///
/// This is useful for diagnostics and user guidance.
///
/// # Example
///
/// ```rust,ignore
/// use acton_ai::config::search_paths;
///
/// for path in search_paths() {
///     println!("Would check: {}", path.display());
/// }
/// ```
#[must_use]
pub fn search_paths() -> Vec<PathBuf> {
    let mut paths = vec![PathBuf::from(LOCAL_CONFIG_NAME)];

    if let Some(config_dir) = dirs::config_dir() {
        paths.push(config_dir.join(APP_NAME).join(XDG_CONFIG_NAME));
    }

    paths
}

/// Returns the path to the XDG config directory for acton-ai.
///
/// This is `~/.config/acton-ai` on most systems.
///
/// # Example
///
/// ```rust,ignore
/// use acton_ai::config::xdg_config_dir;
///
/// if let Some(dir) = xdg_config_dir() {
///     println!("Config directory: {}", dir.display());
/// }
/// ```
#[must_use]
pub fn xdg_config_dir() -> Option<PathBuf> {
    dirs::config_dir().map(|p| p.join(APP_NAME))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::TempDir;

    #[test]
    fn load_returns_empty_when_no_config() {
        // This test depends on no config file existing in the test directory
        // which should be true in a clean test environment
        let config = load().unwrap();
        // We can't assert it's empty since the user might have a config file
        // Just verify it doesn't error
        let _ = config;
    }

    #[test]
    fn a_syntax_error_names_the_line_and_does_not_quote_it() {
        let text = "[providers.x]\napi_key = \"sk-canary\nmodel = 1\n";
        let why = from_str(text).expect_err("no closing quote").to_string();
        assert!(why.contains("at line 2"), "{why}");
        assert!(!why.contains("canary"), "{why}");
    }

    #[test]
    fn from_str_parses_valid_toml() {
        let toml = r#"
default_provider = "ollama"

[providers.ollama]
type = "ollama"
model = "qwen2.5:7b"
base_url = "http://localhost:11434"
        "#;

        let config = from_str(toml).unwrap();

        assert_eq!(config.default_provider, Some("ollama".to_string()));
        assert!(config.providers.contains_key("ollama"));
    }

    #[test]
    fn from_str_parses_multiple_providers() {
        let toml = r#"
default_provider = "ollama"

[providers.claude]
type = "anthropic"
model = "claude-sonnet-4-20250514"
api_key_env = "ANTHROPIC_API_KEY"

[providers.ollama]
type = "ollama"
model = "qwen2.5:7b"

[providers.fast]
type = "openai"
model = "gpt-4o-mini"
api_key_env = "OPENAI_API_KEY"
        "#;

        let config = from_str(toml).unwrap();

        assert_eq!(config.provider_count(), 3);
        assert!(config.providers.contains_key("claude"));
        assert!(config.providers.contains_key("ollama"));
        assert!(config.providers.contains_key("fast"));
    }

    #[test]
    fn from_str_handles_rate_limit() {
        let toml = r#"
            [providers.ollama]
            type = "ollama"
            model = "qwen2.5:7b"

            [providers.ollama.rate_limit]
            requests_per_minute = 1000
            tokens_per_minute = 1000000
        "#;

        let config = from_str(toml).unwrap();
        let ollama = config.providers.get("ollama").unwrap();

        assert!(ollama.rate_limit.is_some());
        let rate_limit = ollama.rate_limit.as_ref().unwrap();
        assert_eq!(rate_limit.requests_per_minute, 1000);
        assert_eq!(rate_limit.tokens_per_minute, 1_000_000);
    }

    #[test]
    fn from_str_error_on_invalid_toml() {
        let invalid = "this is not valid toml [[[";

        let result = from_str(invalid);

        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.is_configuration());
    }

    #[test]
    fn from_path_reads_file() {
        let temp_dir = TempDir::new().unwrap();
        let config_path = temp_dir.path().join("config.toml");

        let mut file = std::fs::File::create(&config_path).unwrap();
        writeln!(
            file,
            r#"
            [providers.test]
            type = "ollama"
            model = "test-model"
        "#
        )
        .unwrap();

        let config = from_path(&config_path).unwrap();

        assert!(config.providers.contains_key("test"));
    }

    #[test]
    fn from_path_error_on_missing_file() {
        let result = from_path(Path::new("/nonexistent/path/config.toml"));

        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.is_configuration());
    }

    #[test]
    fn parses_stdio_and_http_mcp_servers() {
        let config = from_str(
            r#"
            [providers.test]
            type = "ollama"
            model = "qwen2.5:7b"

            [mcp_servers.filesystem]
            command = "npx"
            args = ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
            env = { RUST_LOG = "info" }
            cwd = "/srv"
            tool_timeout_secs = 45
            enabled_tools = ["read_file"]

            [mcp_servers.linear]
            url = "https://mcp.linear.app/mcp"
            auth_token_env = "LINEAR_MCP_TOKEN"
            "#,
        )
        .unwrap();

        assert_eq!(config.mcp_servers.len(), 2);

        let fs = &config.mcp_servers["filesystem"];
        assert_eq!(fs.command.as_deref(), Some("npx"));
        assert_eq!(fs.args.len(), 3);
        assert_eq!(fs.env.get("RUST_LOG").map(String::as_str), Some("info"));
        assert_eq!(fs.cwd.as_deref(), Some(Path::new("/srv")));
        assert_eq!(fs.tool_timeout(), std::time::Duration::from_secs(45));
        assert_eq!(
            fs.enabled_tools.as_deref(),
            Some(["read_file".to_string()].as_slice())
        );
        assert!(fs.url.is_none());

        let linear = &config.mcp_servers["linear"];
        assert_eq!(linear.url.as_deref(), Some("https://mcp.linear.app/mcp"));
        assert_eq!(linear.auth_token_env.as_deref(), Some("LINEAR_MCP_TOKEN"));
        assert!(linear.command.is_none());
        // No explicit timeout falls back to the documented default.
        assert_eq!(
            linear.tool_timeout(),
            std::time::Duration::from_secs(crate::config::DEFAULT_MCP_TOOL_TIMEOUT_SECS)
        );
    }

    #[test]
    fn a_config_without_mcp_servers_has_none() {
        let config = from_str(
            r#"
            [providers.test]
            type = "ollama"
            model = "qwen2.5:7b"
            "#,
        )
        .unwrap();

        assert!(config.mcp_servers.is_empty());
    }

    #[test]
    fn search_paths_includes_local() {
        let paths = search_paths();

        assert!(!paths.is_empty());
        assert!(paths
            .iter()
            .any(|p| p.file_name() == Some(std::ffi::OsStr::new(LOCAL_CONFIG_NAME))));
    }

    #[test]
    fn xdg_config_dir_returns_path() {
        // This test may fail if XDG dirs aren't available, but that's rare
        if let Some(dir) = xdg_config_dir() {
            assert!(dir.ends_with(APP_NAME));
        }
    }
}
