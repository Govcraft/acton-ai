//! Glob pattern matching built-in tool.
//!
//! Finds files matching a glob pattern.

use crate::tools::security::PathValidator;
use crate::tools::{ToolConfig, ToolError, ToolExecutionFuture, ToolExecutorTrait};
use glob::glob as glob_match;
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::{Component, Path, PathBuf};

/// Glob pattern matching tool executor.
///
/// Finds files matching a glob pattern like `**/*.rs`.
#[derive(Debug, Default, Clone)]
pub struct GlobTool {
    /// The one directory this tool may touch, when it is confined to one.
    ///
    /// `None` keeps the historical behaviour: the process working directory
    /// and the system temp directory. A host serving more than one workspace
    /// sets this per workspace so the boundary is the workspace's, not the
    /// daemon's.
    root: Option<PathBuf>,
}

/// Arguments for the glob tool.
#[derive(Debug, Deserialize)]
struct GlobArgs {
    /// Glob pattern to match (e.g., "**/*.rs")
    pattern: String,
    /// Base directory (default: current working directory)
    #[serde(default)]
    path: Option<String>,
}

/// Maximum number of results to return.
const MAX_RESULTS: usize = 1000;

impl GlobTool {
    /// Creates a new glob tool.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Confines this tool to `root` and nothing else.
    #[must_use]
    pub fn with_root(mut self, root: PathBuf) -> Self {
        self.root = Some(root);
        self
    }

    /// The directory this tool is confined to, if any.
    #[must_use]
    pub fn root(&self) -> Option<&Path> {
        self.root.as_deref()
    }

    /// The validator this tool's calls are checked against.
    fn validator(&self) -> PathValidator {
        super::scoped_validator(self.root.as_ref())
    }

    /// Returns the tool configuration for registration.
    #[must_use]
    pub fn config() -> ToolConfig {
        use crate::messages::ToolDefinition;

        ToolConfig::new(ToolDefinition {
            // A pure read (or pure computation): running it twice with the same
            // arguments observes, never mutates, so checkpoint resume may safely
            // re-run it after a crash left its first execution uncertain.
            idempotent: true,
            parallel: true,
            name: "glob".to_string(),
            description: "Find files matching a glob pattern (e.g., **/*.rs). Returns up to 1000 matching paths.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern to match (e.g., '**/*.rs', 'src/**/*.ts')"
                    },
                    "path": {
                        "type": "string",
                        "description": "Base directory to search in (default: current working directory)"
                    }
                },
                "required": ["pattern"]
            }),
        })
    }
}

impl ToolExecutorTrait for GlobTool {
    fn execute(&self, args: Value) -> ToolExecutionFuture {
        // Built here, not inside the future: the block is `move` and
        // does not capture `self`.
        let validator = self.validator();
        let root = self.root.clone();
        Box::pin(async move {
            let args: GlobArgs = serde_json::from_value(args).map_err(|e| {
                ToolError::validation_failed("glob", format!("invalid arguments: {e}"))
            })?;

            // Determine and validate base path
            let base_path = match &args.path {
                Some(p) => {
                    let path = super::named_path("glob", root.as_deref(), p)?;
                    let path = path.as_path();
                    // Validate the base path using PathValidator for security
                    validator
                        .validate_directory(path)
                        .map_err(|e| ToolError::validation_failed("glob", e.to_string()))?
                }
                // Unqualified, the search starts where the tool is
                // confined; only an unconfined tool falls back to whatever
                // directory the host process happens to be in.
                None => match root {
                    Some(root) => root,
                    None => std::env::current_dir().map_err(|e| {
                        ToolError::execution_failed(
                            "glob",
                            format!("failed to get current directory: {e}"),
                        )
                    })?,
                },
            };

            // The pattern is read from the base path and stays under it.
            // Joining an absolute pattern would replace the base, and `..`
            // would climb out of it.
            let leaves_base = Path::new(&args.pattern).components().any(|part| {
                matches!(
                    part,
                    Component::ParentDir | Component::RootDir | Component::Prefix(_)
                )
            });
            if leaves_base {
                return Err(ToolError::validation_failed(
                    "glob",
                    "pattern must be relative and must not contain '..'; \
                     name the directory to search with 'path'",
                ));
            }

            // Construct the full pattern
            let full_pattern = base_path.join(&args.pattern);
            let pattern_str = full_pattern.to_string_lossy();

            // Execute glob
            let paths = glob_match(&pattern_str).map_err(|e| {
                ToolError::validation_failed("glob", format!("invalid glob pattern: {e}"))
            })?;

            let mut matches: Vec<String> = Vec::new();
            let mut truncated = false;

            for entry in paths {
                if matches.len() >= MAX_RESULTS {
                    truncated = true;
                    break;
                }

                match entry {
                    // A match is reported only if the tool may touch it.
                    // A pattern can reach through a symlink to somewhere
                    // else, or into a directory the validator denies.
                    Ok(path) => {
                        if validator.validate(&path).is_ok() {
                            matches.push(path.to_string_lossy().to_string());
                        }
                    }
                    Err(e) => {
                        // Log but continue on permission errors, etc.
                        tracing::debug!("glob entry error: {e}");
                    }
                }
            }

            // Sort results for deterministic output
            matches.sort();

            Ok(json!({
                "matches": matches,
                "count": matches.len(),
                "truncated": truncated,
                "pattern": args.pattern,
                "base_path": base_path.to_string_lossy()
            }))
        })
    }

    fn validate_args(&self, args: &Value) -> Result<(), ToolError> {
        let args: GlobArgs = serde_json::from_value(args.clone())
            .map_err(|e| ToolError::validation_failed("glob", format!("invalid arguments: {e}")))?;

        if args.pattern.is_empty() {
            return Err(ToolError::validation_failed(
                "glob",
                "pattern cannot be empty",
            ));
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    /// An absolute path that exists on no platform. A bare `/nonexistent`
    /// would not even be absolute on Windows (no drive prefix) and would
    /// fail validation before path resolution.
    fn missing_path() -> std::path::PathBuf {
        std::env::temp_dir()
            .join("acton-ai-definitely-missing")
            .join("target")
    }

    #[tokio::test]
    async fn glob_finds_files() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("file1.txt"), "content").unwrap();
        fs::write(dir.path().join("file2.txt"), "content").unwrap();
        fs::write(dir.path().join("file.rs"), "content").unwrap();

        let tool = GlobTool::new();
        let result = tool
            .execute(json!({
                "pattern": "*.txt",
                "path": dir.path().to_str().unwrap()
            }))
            .await
            .unwrap();

        assert_eq!(result["count"], 2);

        let matches = result["matches"].as_array().unwrap();
        let match_strs: Vec<&str> = matches.iter().map(|m| m.as_str().unwrap()).collect();

        assert!(match_strs.iter().any(|m| m.ends_with("file1.txt")));
        assert!(match_strs.iter().any(|m| m.ends_with("file2.txt")));
        assert!(!match_strs.iter().any(|m| m.ends_with("file.rs")));
    }

    #[tokio::test]
    async fn glob_recursive() {
        let dir = TempDir::new().unwrap();
        let subdir = dir.path().join("subdir");
        fs::create_dir(&subdir).unwrap();

        fs::write(dir.path().join("top.txt"), "content").unwrap();
        fs::write(subdir.join("nested.txt"), "content").unwrap();

        let tool = GlobTool::new();
        let result = tool
            .execute(json!({
                "pattern": "**/*.txt",
                "path": dir.path().to_str().unwrap()
            }))
            .await
            .unwrap();

        assert_eq!(result["count"], 2);

        let matches = result["matches"].as_array().unwrap();
        let match_strs: Vec<&str> = matches.iter().map(|m| m.as_str().unwrap()).collect();

        assert!(match_strs.iter().any(|m| m.ends_with("top.txt")));
        assert!(match_strs.iter().any(|m| m.ends_with("nested.txt")));
    }

    #[tokio::test]
    async fn glob_no_matches() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("file.txt"), "content").unwrap();

        let tool = GlobTool::new();
        let result = tool
            .execute(json!({
                "pattern": "*.rs",
                "path": dir.path().to_str().unwrap()
            }))
            .await
            .unwrap();

        assert_eq!(result["count"], 0);
        assert!(result["matches"].as_array().unwrap().is_empty());
        assert!(!result["truncated"].as_bool().unwrap());
    }

    #[tokio::test]
    async fn glob_invalid_pattern() {
        let dir = TempDir::new().unwrap();

        let tool = GlobTool::new();
        let result = tool
            .execute(json!({
                "pattern": "[invalid",
                "path": dir.path().to_str().unwrap()
            }))
            .await;

        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("invalid glob pattern"));
    }

    #[tokio::test]
    async fn glob_relative_path_rejected() {
        let tool = GlobTool::new();
        let result = tool
            .execute(json!({
                "pattern": "*.txt",
                "path": "relative/path"
            }))
            .await;

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("absolute"));
    }

    #[tokio::test]
    async fn glob_directory_not_found() {
        let tool = GlobTool::new();
        let result = tool
            .execute(json!({
                "pattern": "*.txt",
                "path": missing_path()
            }))
            .await;

        assert!(result.is_err());
        // PathValidator returns "cannot resolve path" for non-existent directories
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("cannot resolve path"));
    }

    #[test]
    fn config_has_correct_schema() {
        let config = GlobTool::config();
        assert_eq!(config.definition.name, "glob");
        assert!(config.definition.description.contains("glob pattern"));

        let schema = &config.definition.input_schema;
        assert!(schema["properties"]["pattern"].is_object());
        assert!(schema["properties"]["path"].is_object());
        assert!(schema["required"]
            .as_array()
            .unwrap()
            .contains(&json!("pattern")));
    }

    /// A workspace beside a directory it must not list.
    fn workspace_with_a_neighbour() -> (TempDir, PathBuf, PathBuf) {
        let dir = TempDir::new().unwrap();
        let workspace = dir.path().join("workspace");
        let outside = dir.path().join("outside");
        fs::create_dir_all(&workspace).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("secret.txt"), "content").unwrap();
        fs::write(workspace.join("inside.txt"), "content").unwrap();
        (dir, workspace, outside)
    }

    #[tokio::test]
    async fn glob_refuses_a_pattern_that_climbs_out_of_the_root() {
        let (_dir, workspace, _outside) = workspace_with_a_neighbour();
        let tool = GlobTool::new().with_root(workspace);

        let error = tool
            .execute(json!({ "pattern": "../outside/*.txt" }))
            .await
            .unwrap_err();

        assert!(error.to_string().contains("must be relative"), "{error}");
    }

    #[tokio::test]
    async fn glob_refuses_an_absolute_pattern() {
        let (_dir, workspace, outside) = workspace_with_a_neighbour();
        let tool = GlobTool::new().with_root(workspace);
        let pattern = outside.join("*.txt");

        let error = tool
            .execute(json!({ "pattern": pattern.to_str().unwrap() }))
            .await
            .unwrap_err();

        assert!(error.to_string().contains("must be relative"), "{error}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn glob_does_not_list_through_a_symlink_that_leaves_the_root() {
        let (_dir, workspace, outside) = workspace_with_a_neighbour();
        std::os::unix::fs::symlink(&outside, workspace.join("linked-dir")).unwrap();
        let tool = GlobTool::new().with_root(workspace);

        let result = tool
            .execute(json!({ "pattern": "**/*.txt" }))
            .await
            .unwrap();

        let matches = result["matches"].as_array().unwrap();
        assert_eq!(matches.len(), 1, "{matches:?}");
        assert!(matches[0].as_str().unwrap().ends_with("inside.txt"));
    }

    #[tokio::test]
    async fn glob_lists_a_workspace_whose_own_path_looks_denied() {
        let dir = TempDir::new().unwrap();
        for name in ["site.github.io", ".environments", "notes..old"] {
            let workspace = dir.path().join(name).join("project");
            fs::create_dir_all(workspace.join("src")).unwrap();
            fs::write(workspace.join("src").join("inside.txt"), "content").unwrap();
            fs::write(workspace.join(".env"), "KEY=value").unwrap();
            let tool = GlobTool::new().with_root(workspace);

            let all = tool
                .execute(json!({ "pattern": "**/*.txt" }))
                .await
                .unwrap();
            let under = tool
                .execute(json!({ "pattern": "*.txt", "path": "src" }))
                .await
                .unwrap();
            let env = tool.execute(json!({ "pattern": ".env*" })).await.unwrap();

            assert_eq!(all["count"], 1, "{name}: {all}");
            assert_eq!(under["count"], 1, "{name}: {under}");
            assert_eq!(env["count"], 0, "{name}: {env}");
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn glob_does_not_list_a_link_to_a_denied_file() {
        let (_dir, workspace, _outside) = workspace_with_a_neighbour();
        fs::write(workspace.join(".env"), "KEY=value").unwrap();
        std::os::unix::fs::symlink(workspace.join(".env"), workspace.join("notes.txt")).unwrap();
        let tool = GlobTool::new().with_root(workspace);

        let listed = tool.execute(json!({ "pattern": "*.txt" })).await.unwrap();

        let matches = listed["matches"].as_array().unwrap();
        assert_eq!(matches.len(), 1, "{matches:?}");
        assert!(matches[0].as_str().unwrap().ends_with("inside.txt"));
    }

    #[tokio::test]
    async fn glob_does_not_list_what_the_validator_denies() {
        let (_dir, workspace, _outside) = workspace_with_a_neighbour();
        fs::create_dir_all(workspace.join(".git")).unwrap();
        fs::write(workspace.join(".git").join("config"), "content").unwrap();
        fs::write(workspace.join(".env"), "KEY=value").unwrap();
        let tool = GlobTool::new().with_root(workspace);

        let listed = tool.execute(json!({ "pattern": ".git/*" })).await.unwrap();
        let env = tool.execute(json!({ "pattern": ".env*" })).await.unwrap();

        assert_eq!(listed["count"], 0, "{listed}");
        assert_eq!(env["count"], 0, "{env}");
    }
}
