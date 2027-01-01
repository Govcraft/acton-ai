//! Read file built-in tool.
//!
//! Reads file contents and returns them with line numbers.

use super::edit_feedback::NUMBER_WIDTH;
use crate::known_files::{hash_of, How, Knows, Seen, LONGEST_LINE};
use crate::tools::security::{PathValidator, Spot};
use crate::tools::{ToolConfig, ToolError, ToolExecutionFuture, ToolExecutorTrait};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// Read file tool executor.
///
/// Reads file contents with optional offset and limit,
/// returning content with line numbers.
#[derive(Debug, Default, Clone)]
pub struct ReadFileTool {
    /// The one directory this tool may touch, when it is confined to one.
    ///
    /// `None` keeps the historical behaviour: the process working directory
    /// and the system temp directory. A host serving more than one workspace
    /// sets this per workspace so the boundary is the workspace's, not the
    /// daemon's.
    root: Option<PathBuf>,
    /// Folders this tool is kept out of, wherever they lie.
    kept_out: Vec<PathBuf>,
    /// Folders it reads beside its root.
    also_read: Vec<PathBuf>,
}

/// Arguments for the read_file tool.
#[derive(Debug, Deserialize)]
struct ReadFileArgs {
    /// Absolute path to the file to read
    path: String,
    /// Line number to start from (1-indexed)
    #[serde(default)]
    offset: Option<usize>,
    /// Maximum number of lines to read
    #[serde(default)]
    limit: Option<usize>,
    /// Set by the prompt loop, never by the model: there when the chat
    /// keeps what it knows of its files.
    #[serde(rename = "_known", default)]
    known: Option<Knows>,
}

/// Result of reading a file.
#[derive(Debug, Serialize)]
struct ReadFileResult {
    /// File content with line numbers
    content: String,
    /// Total number of lines in the file
    total_lines: usize,
    /// Starting line number (1-indexed)
    start_line: usize,
    /// Ending line number (1-indexed, inclusive)
    end_line: usize,
    /// Whether the file was truncated
    truncated: bool,
}

/// The tool's name, as the model calls it.
pub(crate) const READ_FILE_TOOL: &str = "read_file";

impl ReadFileTool {
    /// Creates a new read file tool.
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

    /// Keeps this tool out of `folders`, even inside its root: where a
    /// sign-in is stored, say.
    #[must_use]
    pub fn with_kept_out(mut self, folders: Vec<PathBuf>) -> Self {
        self.kept_out = folders;
        self
    }

    /// Has this tool read in `folders` too. A relative path still means one
    /// in its root.
    #[must_use]
    pub fn with_also_read(mut self, folders: Vec<PathBuf>) -> Self {
        self.also_read = folders;
        self
    }

    /// The directory this tool is confined to, if any.
    #[must_use]
    pub fn root(&self) -> Option<&Path> {
        self.root.as_deref()
    }

    /// The validator this tool's calls are checked against.
    fn validator(&self) -> PathValidator {
        super::reading_validator(self.root.as_ref(), &self.also_read)
            .with_kept_out(self.kept_out.clone())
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
            name: "read_file".to_string(),
            description: "Read file contents with optional line offset and limit. Returns content with line numbers.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute path to the file to read"
                    },
                    "offset": {
                        "type": "integer",
                        "description": "Line number to start from (1-indexed, default: 1)",
                        "minimum": 1
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of lines to read (default: 2000)",
                        "minimum": 1
                    }
                },
                "required": ["path"]
            }),
        })
    }

    /// Reads and formats file content with line numbers.
    fn with_line_numbers(
        content: &str,
        offset: Option<usize>,
        limit: Option<usize>,
    ) -> ReadFileResult {
        // Default values
        let start_line = offset.unwrap_or(1).max(1);
        let max_lines = limit.unwrap_or(2000);

        let all_lines: Vec<&str> = content.lines().collect();
        let total_lines = all_lines.len();

        // Calculate range (convert to 0-indexed)
        let start_idx = (start_line - 1).min(total_lines);
        let end_idx = (start_idx + max_lines).min(total_lines);

        // Format lines with numbers
        let mut formatted = String::new();
        let line_num_width = end_idx.to_string().len().max(NUMBER_WIDTH);

        for (idx, line) in all_lines
            .iter()
            .enumerate()
            .skip(start_idx)
            .take(end_idx - start_idx)
        {
            let line_num = idx + 1;
            let truncated_line = if line.len() > LONGEST_LINE {
                format!("{}...", &line[..line.floor_char_boundary(LONGEST_LINE)])
            } else {
                line.to_string()
            };
            formatted.push_str(&format!(
                "{:>width$}\t{}\n",
                line_num,
                truncated_line,
                width = line_num_width
            ));
        }

        let truncated = end_idx < total_lines;
        let actual_end = if end_idx > start_idx {
            end_idx
        } else {
            start_line
        };

        ReadFileResult {
            content: formatted,
            total_lines,
            start_line,
            end_line: actual_end,
            truncated,
        }
    }
}

/// Which lines of `content` somebody has seen who was shown `result`.
fn shown(content: &str, result: &ReadFileResult) -> How {
    let count = |number: usize| u64::try_from(number).unwrap_or(u64::MAX);
    let (first, last) = (result.start_line, result.end_line.min(result.total_lines));
    let lines = content.lines().enumerate().take(last).skip(first - 1);
    let cut = lines.filter(|(_, line)| line.len() > LONGEST_LINE);
    How::Read {
        cut: cut.map(|(at, _)| count(at + 1)).collect(),
        first: count(first),
        last: count(last),
        of: count(result.total_lines),
    }
}

fn not_read(why: &dyn std::fmt::Display) -> ToolError {
    ToolError::execution_failed("read_file", format!("failed to read file: {why}"))
}

impl ToolExecutorTrait for ReadFileTool {
    fn may_change(&self, _args: &serde_json::Value) -> crate::tools::MayChange {
        crate::tools::MayChange::Nothing
    }

    fn execute(&self, args: Value) -> ToolExecutionFuture {
        // Built here, not inside the future: the block is `move` and
        // does not capture `self`.
        let validator = self.validator();
        let root = self.root.clone();
        Box::pin(async move {
            let args: ReadFileArgs = serde_json::from_value(args).map_err(|e| {
                ToolError::validation_failed("read_file", format!("invalid arguments: {e}"))
            })?;

            // Relative to the root for a confined tool; absolute otherwise.
            let path = super::named_path("read_file", root.as_deref(), &args.path)?;
            let path = path.as_path();

            let canonical_path = validator
                .validate_file(path)
                .map_err(|e| ToolError::validation_failed("read_file", e.to_string()))?;

            let content = super::at_spot(&validator, &canonical_path, Spot::read)
                .await
                .map_err(|e| not_read(&e))?;

            // Check if file is likely binary
            let sample = &content[..content.len().min(8192)];
            let null_count = sample.iter().filter(|&&b| b == 0).count();
            if null_count > sample.len() / 10 {
                return Err(ToolError::execution_failed(
                    "read_file",
                    "file appears to be binary; use a different tool for binary files",
                ));
            }
            let content = String::from_utf8(content)
                .map_err(|_| not_read(&"stream did not contain valid UTF-8"))?;

            let result = Self::with_line_numbers(&content, args.offset, args.limit);
            let seen = args.known.is_some().then(|| Seen {
                path: canonical_path,
                hash: hash_of(content.as_bytes()),
                how: shown(&content, &result),
            });

            let mut result = json!({
                "content": result.content,
                "total_lines": result.total_lines,
                "start_line": result.start_line,
                "end_line": result.end_line,
                "truncated": result.truncated
            });
            if let Some(seen) = seen {
                seen.put_into(&mut result);
            }
            Ok(result)
        })
    }

    fn validate_args(&self, args: &Value) -> Result<(), ToolError> {
        let args: ReadFileArgs = serde_json::from_value(args.clone()).map_err(|e| {
            ToolError::validation_failed("read_file", format!("invalid arguments: {e}"))
        })?;

        if args.path.is_empty() {
            return Err(ToolError::validation_failed(
                "read_file",
                "path cannot be empty",
            ));
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    /// An absolute path that exists on no platform. A bare `/nonexistent`
    /// would not even be absolute on Windows (no drive prefix) and would
    /// fail validation before path resolution.
    fn missing_path() -> std::path::PathBuf {
        std::env::temp_dir()
            .join("acton-ai-definitely-missing")
            .join("target")
    }

    #[test]
    fn a_long_line_is_cut_between_two_letters() {
        // The 2,000th byte is in the middle of a letter.
        let line = format!("a{}", "é".repeat(1500));
        let read = ReadFileTool::with_line_numbers(&line, None, None);
        assert!(read.content.ends_with("é...\n"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn read_file_does_not_read_a_denied_file_through_a_link_to_it() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        std::fs::create_dir(root.join(".git")).unwrap();
        std::fs::write(root.join(".git/config"), "token = from-git").unwrap();
        std::fs::write(root.join(".env"), "KEY=from-env").unwrap();
        std::os::unix::fs::symlink(root.join(".git/config"), root.join("settings.txt")).unwrap();
        std::os::unix::fs::symlink(root.join(".env"), root.join("notes.txt")).unwrap();
        let tool = ReadFileTool::new().with_root(root);

        for name in ["settings.txt", "notes.txt"] {
            let refused = tool.execute(json!({ "path": name })).await;
            let error = refused.expect_err(name).to_string();
            assert!(error.contains("denied pattern"), "{name}: {error}");
        }
    }

    #[tokio::test]
    async fn read_file_basic() {
        let mut file = NamedTempFile::new().unwrap();
        writeln!(file, "line 1").unwrap();
        writeln!(file, "line 2").unwrap();
        writeln!(file, "line 3").unwrap();

        let tool = ReadFileTool::new();
        let result = tool
            .execute(json!({
                "path": file.path().to_str().unwrap()
            }))
            .await
            .unwrap();

        assert!(result["content"].as_str().unwrap().contains("line 1"));
        assert!(result["content"].as_str().unwrap().contains("line 2"));
        assert!(result["content"].as_str().unwrap().contains("line 3"));
        assert_eq!(result["total_lines"], 3);
        assert!(!result["truncated"].as_bool().unwrap());
    }

    #[tokio::test]
    async fn read_file_with_offset() {
        let mut file = NamedTempFile::new().unwrap();
        for i in 1..=10 {
            writeln!(file, "line {i}").unwrap();
        }

        let tool = ReadFileTool::new();
        let result = tool
            .execute(json!({
                "path": file.path().to_str().unwrap(),
                "offset": 5
            }))
            .await
            .unwrap();

        let content = result["content"].as_str().unwrap();
        // Note: We check for "line 1\n" to avoid matching "line 10" which contains "line 1"
        assert!(!content.contains("line 1\n"));
        assert!(!content.contains("line 4\n"));
        assert!(content.contains("line 5"));
        assert!(content.contains("line 10"));
        assert_eq!(result["start_line"], 5);
    }

    #[tokio::test]
    async fn read_file_with_limit() {
        let mut file = NamedTempFile::new().unwrap();
        for i in 1..=10 {
            writeln!(file, "line {i}").unwrap();
        }

        let tool = ReadFileTool::new();
        let result = tool
            .execute(json!({
                "path": file.path().to_str().unwrap(),
                "limit": 3
            }))
            .await
            .unwrap();

        let content = result["content"].as_str().unwrap();
        assert!(content.contains("line 1"));
        assert!(content.contains("line 3"));
        assert!(!content.contains("line 4"));
        assert!(result["truncated"].as_bool().unwrap());
    }

    #[tokio::test]
    async fn read_file_not_found() {
        let tool = ReadFileTool::new();
        let result = tool
            .execute(json!({
                "path": missing_path()
            }))
            .await;

        assert!(result.is_err());
        // PathValidator returns "cannot resolve path" for non-existent files
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("cannot resolve path"));
    }

    #[tokio::test]
    async fn a_projects_ordinary_dotfiles_can_be_read() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(".github/workflows")).unwrap();
        let tool = ReadFileTool::new().with_root(dir.path().to_path_buf());
        for name in [".github/workflows/ci.yml", ".gitignore", ".env.example"] {
            std::fs::write(dir.path().join(name), "ordinary").unwrap();
            let read = tool.execute(json!({ "path": name })).await;
            assert!(read.unwrap().to_string().contains("ordinary"), "{name}");
        }
    }

    #[tokio::test]
    async fn read_file_relative_path_rejected() {
        let tool = ReadFileTool::new();
        let result = tool
            .execute(json!({
                "path": "relative/path.txt"
            }))
            .await;

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("absolute"));
    }

    #[test]
    fn config_has_correct_schema() {
        let config = ReadFileTool::config();
        assert_eq!(config.definition.name, "read_file");
        assert!(config.definition.description.contains("Read file"));

        let schema = &config.definition.input_schema;
        assert!(schema["properties"]["path"].is_object());
        assert!(schema["properties"]["offset"].is_object());
        assert!(schema["properties"]["limit"].is_object());
    }
}
