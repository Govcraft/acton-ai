//! Grep content search built-in tool.
//!
//! Searches file contents with regex support.

use super::search::{walk, Limits, Omitted, Scope, INCLUDE_IGNORED};
use crate::tools::security::PathValidator;
use crate::tools::{ToolConfig, ToolError, ToolExecutionFuture, ToolExecutorTrait};
use globset::{GlobBuilder, GlobMatcher};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// Grep content search tool executor.
///
/// Searches file contents using regex patterns.
#[derive(Debug, Default, Clone)]
pub struct GrepTool {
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

/// Arguments for the grep tool.
#[derive(Debug, Deserialize)]
struct GrepArgs {
    /// Regex pattern to search for
    pattern: String,
    /// File or directory to search in (default: current directory)
    #[serde(default)]
    path: Option<String>,
    /// File glob pattern to filter files (e.g., "*.rs")
    #[serde(default)]
    glob: Option<String>,
    /// Number of context lines before and after each match
    #[serde(default)]
    context_lines: Option<usize>,
    /// Case insensitive search
    #[serde(default)]
    ignore_case: Option<bool>,
    /// Search ignored files too
    #[serde(default)]
    include_ignored: Option<bool>,
}

/// A single match result.
#[derive(Debug, Serialize)]
struct GrepMatch {
    /// File path
    file: String,
    /// Line number (1-indexed)
    line: usize,
    /// Matched line content
    content: String,
    /// Context lines before the match
    #[serde(skip_serializing_if = "Vec::is_empty")]
    before: Vec<String>,
    /// Context lines after the match
    #[serde(skip_serializing_if = "Vec::is_empty")]
    after: Vec<String>,
}

/// Maximum number of matches to return.
const MAX_MATCHES: usize = 500;

/// Maximum file size to search (10MB).
const MAX_FILE_SIZE: u64 = 10 * 1024 * 1024;

impl GrepTool {
    /// Creates a new grep tool.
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
            name: "grep".to_string(),
            description: "Search file contents using regex patterns. Returns matching lines with optional context. Skips hidden files and files that .gitignore excludes. Stops after 20 seconds, so search the smallest directory that fits.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regex pattern to search for"
                    },
                    "path": {
                        "type": "string",
                        "description": "File or directory to search in (default: current directory)"
                    },
                    "glob": {
                        "type": "string",
                        "description": "Which files to search, by name (e.g., '*.rs', '*.{ts,tsx}') or, with a slash, by path below the search directory (e.g., 'src/**/*.rs')"
                    },
                    "context_lines": {
                        "type": "integer",
                        "description": "Number of context lines before and after each match",
                        "minimum": 0,
                        "maximum": 10
                    },
                    "ignore_case": {
                        "type": "boolean",
                        "description": "Case insensitive search (default: false)"
                    },
                    "include_ignored": {
                        "type": "boolean",
                        "description": INCLUDE_IGNORED
                    }
                },
                "required": ["pattern"]
            }),
        })
    }

    /// Searches the `content` of one file for matches.
    fn search_file(
        path: &Path,
        content: &str,
        regex: &Regex,
        context_lines: usize,
    ) -> Vec<GrepMatch> {
        let lines: Vec<&str> = content.lines().collect();
        let mut matches = Vec::new();

        for (idx, line) in lines.iter().enumerate() {
            if regex.is_match(line) {
                let before: Vec<String> = if context_lines > 0 && idx > 0 {
                    let start = idx.saturating_sub(context_lines);
                    lines[start..idx].iter().map(|s| (*s).to_string()).collect()
                } else {
                    Vec::new()
                };

                let after: Vec<String> = if context_lines > 0 {
                    let end = (idx + 1 + context_lines).min(lines.len());
                    lines[idx + 1..end]
                        .iter()
                        .map(|s| (*s).to_string())
                        .collect()
                } else {
                    Vec::new()
                };

                matches.push(GrepMatch {
                    file: path.to_string_lossy().to_string(),
                    line: idx + 1,
                    content: (*line).to_string(),
                    before,
                    after,
                });
            }
        }

        matches
    }

    /// Searches one file, or every file under a directory.
    fn search(
        search_path: &Path,
        regex: &Regex,
        filter: Option<&FileFilter>,
        context_lines: usize,
        include_ignored: bool,
        validator: &PathValidator,
        limits: &Limits,
    ) -> Value {
        let mut matches = Vec::new();
        let mut files_searched = 0;
        let mut truncated = false;
        let mut omitted = Omitted::default();

        if search_path.is_file() {
            let spot = validator.spot(search_path);
            if let Some(content) = spot.and_then(|spot| spot.read_text().ok()) {
                matches = Self::search_file(search_path, &content, regex, context_lines);
                files_searched = 1;
            }
        } else {
            // Hidden directories are not entered: a file under `.git` is as
            // hidden as one named `.env`.
            let scope = Scope {
                start: search_path,
                depth: None,
                follow_links: false,
                hidden: false,
                ignored: include_ignored,
                kept_out: validator.kept_out(),
            };
            let files;
            // On a slow disk finding the files can take all the time there
            // is, and a list of files nobody read answers nothing.
            (files, omitted) = walk(&scope, &limits.first_half(), |entry| {
                !entry.file_type().is_some_and(|kind| kind.is_dir())
                    && filter.is_none_or(|filter| filter.covers(search_path, entry.path()))
            });
            for file in &files {
                if limits.reached() {
                    omitted.ran_out_of_time = true;
                    break;
                }
                let Some(content) = Self::searchable(file, validator) else {
                    continue;
                };
                files_searched += 1;
                // Text that isn't UTF-8 is searched for nothing.
                let content = String::from_utf8(content).unwrap_or_default();
                let found = Self::search_file(file, &content, regex, context_lines);
                let room = MAX_MATCHES - matches.len();
                truncated = found.len() > room;
                matches.extend(found.into_iter().take(room));
                if truncated {
                    break;
                }
            }
        }

        let mut result = json!({
            "matches": matches,
            "count": matches.len(),
            "files_searched": files_searched,
            "truncated": truncated,
        });
        omitted.describe_in(&mut result);
        result
    }

    /// What is in `path` if it is a text file this search may read.
    fn searchable(path: &Path, validator: &PathValidator) -> Option<Vec<u8>> {
        if !path.is_file() {
            return None;
        }
        // Every file is checked, not only the place the walk began. A
        // symlink inside the boundary can point anywhere, and reading
        // through it would read its target.
        let checked = validator.validate(path).ok()?;
        let spot = validator.spot(&checked)?;
        let is_small = std::fs::metadata(&checked).is_ok_and(|about| about.len() <= MAX_FILE_SIZE);
        let content = is_small.then(|| spot.read().ok()).flatten()?;
        (!looks_binary(&content)).then_some(content)
    }
}

/// A quick guess from the start of a file: text has few null bytes.
fn looks_binary(content: &[u8]) -> bool {
    let sample = &content[..content.len().min(8192)];
    let nulls = sample.iter().filter(|&&byte| byte == 0).count();
    nulls > sample.len() / 10
}

/// Which files a search covers, from the `glob` argument.
#[derive(Debug)]
struct FileFilter {
    glob: GlobMatcher,
    /// A pattern with a slash is about the path below the search directory,
    /// one without is about the file's name wherever it is.
    whole_path: bool,
}

impl FileFilter {
    fn new(pattern: &str) -> Result<Self, ToolError> {
        let glob = GlobBuilder::new(pattern)
            .literal_separator(true)
            .build()
            .map_err(|e| ToolError::validation_failed("grep", format!("invalid glob: {e}")))?;
        Ok(Self {
            glob: glob.compile_matcher(),
            whole_path: pattern.contains('/'),
        })
    }

    fn covers(&self, start: &Path, file: &Path) -> bool {
        let subject = if self.whole_path {
            file.strip_prefix(start).ok()
        } else {
            file.file_name().map(Path::new)
        };
        subject.is_some_and(|subject| self.glob.is_match(subject))
    }
}

impl ToolExecutorTrait for GrepTool {
    fn may_change(&self, _args: &serde_json::Value) -> crate::tools::MayChange {
        crate::tools::MayChange::Nothing
    }

    fn execute(&self, args: Value) -> ToolExecutionFuture {
        // Built here, not inside the future: the block is `move` and
        // does not capture `self`.
        let validator = self.validator();
        let root = self.root.clone();
        Box::pin(async move {
            let args: GrepArgs = serde_json::from_value(args).map_err(|e| {
                ToolError::validation_failed("grep", format!("invalid arguments: {e}"))
            })?;

            // Build regex
            let pattern = if args.ignore_case.unwrap_or(false) {
                format!("(?i){}", args.pattern)
            } else {
                args.pattern.clone()
            };

            let regex = Regex::new(&pattern).map_err(|e| {
                ToolError::validation_failed("grep", format!("invalid regex pattern: {e}"))
            })?;

            // Determine and validate search path
            let search_path = match &args.path {
                Some(p) => {
                    let path = super::named_path("grep", root.as_deref(), p)?;
                    let path = path.as_path();
                    // Validate the search path using PathValidator for security
                    validator
                        .validate(path)
                        .map_err(|e| ToolError::validation_failed("grep", e.to_string()))?
                }
                // Unqualified, the search starts where the tool is
                // confined; only an unconfined tool falls back to whatever
                // directory the host process happens to be in.
                None => match root {
                    Some(root) => root,
                    None => std::env::current_dir().map_err(|e| {
                        ToolError::execution_failed(
                            "grep",
                            format!("failed to get current directory: {e}"),
                        )
                    })?,
                },
            };

            let context_lines = args.context_lines.unwrap_or(0).min(10);
            let filter = args.glob.as_deref().map(FileFilter::new).transpose()?;
            let include_ignored = args.include_ignored.unwrap_or(false);

            super::search::run("grep", move |limits| {
                let mut result = Self::search(
                    &search_path,
                    &regex,
                    filter.as_ref(),
                    context_lines,
                    include_ignored,
                    &validator,
                    limits,
                );
                result["pattern"] = json!(args.pattern);
                result
            })
            .await
        })
    }

    fn validate_args(&self, args: &Value) -> Result<(), ToolError> {
        let args: GrepArgs = serde_json::from_value(args.clone())
            .map_err(|e| ToolError::validation_failed("grep", format!("invalid arguments: {e}")))?;

        if args.pattern.is_empty() {
            return Err(ToolError::validation_failed(
                "grep",
                "pattern cannot be empty",
            ));
        }

        // Validate regex
        let pattern = if args.ignore_case.unwrap_or(false) {
            format!("(?i){}", args.pattern)
        } else {
            args.pattern
        };

        Regex::new(&pattern).map_err(|e| {
            ToolError::validation_failed("grep", format!("invalid regex pattern: {e}"))
        })?;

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
    async fn grep_finds_matches() {
        let dir = TempDir::new().unwrap();
        fs::write(
            dir.path().join("test.txt"),
            "hello world\nfoo bar\nhello again",
        )
        .unwrap();

        let tool = GrepTool::new();
        let result = tool
            .execute(json!({
                "pattern": "hello",
                "path": dir.path().to_str().unwrap()
            }))
            .await
            .unwrap();

        assert_eq!(result["count"], 2);

        let matches = result["matches"].as_array().unwrap();
        assert!(matches[0]["content"].as_str().unwrap().contains("hello"));
        assert!(matches[1]["content"].as_str().unwrap().contains("hello"));
    }

    #[tokio::test]
    async fn grep_with_context() {
        let dir = TempDir::new().unwrap();
        fs::write(
            dir.path().join("test.txt"),
            "line 1\nline 2\nmatch here\nline 4\nline 5",
        )
        .unwrap();

        let tool = GrepTool::new();
        let result = tool
            .execute(json!({
                "pattern": "match",
                "path": dir.path().to_str().unwrap(),
                "context_lines": 2
            }))
            .await
            .unwrap();

        assert_eq!(result["count"], 1);

        let matches = result["matches"].as_array().unwrap();
        let m = &matches[0];

        assert_eq!(m["line"], 3);
        assert_eq!(m["before"].as_array().unwrap().len(), 2);
        assert_eq!(m["after"].as_array().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn grep_case_insensitive() {
        let dir = TempDir::new().unwrap();
        fs::write(
            dir.path().join("test.txt"),
            "Hello World\nHELLO WORLD\nhello world",
        )
        .unwrap();

        let tool = GrepTool::new();
        let result = tool
            .execute(json!({
                "pattern": "hello",
                "path": dir.path().to_str().unwrap(),
                "ignore_case": true
            }))
            .await
            .unwrap();

        assert_eq!(result["count"], 3);
    }

    #[tokio::test]
    async fn grep_with_glob_filter() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("test.rs"), "fn main() {}").unwrap();
        fs::write(dir.path().join("test.txt"), "fn main() {}").unwrap();

        let tool = GrepTool::new();
        let result = tool
            .execute(json!({
                "pattern": "fn main",
                "path": dir.path().to_str().unwrap(),
                "glob": "*.rs"
            }))
            .await
            .unwrap();

        assert_eq!(result["count"], 1);

        let matches = result["matches"].as_array().unwrap();
        assert!(matches[0]["file"].as_str().unwrap().ends_with(".rs"));
    }

    #[tokio::test]
    async fn grep_regex_pattern() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("test.txt"), "foo123\nbar456\nbaz789").unwrap();

        let tool = GrepTool::new();
        let result = tool
            .execute(json!({
                "pattern": "\\d{3}$",
                "path": dir.path().to_str().unwrap()
            }))
            .await
            .unwrap();

        assert_eq!(result["count"], 3);
    }

    #[tokio::test]
    async fn grep_no_matches() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("test.txt"), "hello world").unwrap();

        let tool = GrepTool::new();
        let result = tool
            .execute(json!({
                "pattern": "xyz",
                "path": dir.path().to_str().unwrap()
            }))
            .await
            .unwrap();

        assert_eq!(result["count"], 0);
        assert!(!result["truncated"].as_bool().unwrap());
    }

    #[tokio::test]
    async fn grep_invalid_regex() {
        let tool = GrepTool::new();
        let result = tool
            .execute(json!({
                "pattern": "[invalid"
            }))
            .await;

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("invalid regex"));
    }

    #[tokio::test]
    async fn grep_relative_path_rejected() {
        let tool = GrepTool::new();
        let result = tool
            .execute(json!({
                "pattern": "test",
                "path": "relative/path"
            }))
            .await;

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("absolute"));
    }

    #[tokio::test]
    async fn grep_path_not_found() {
        let tool = GrepTool::new();
        let result = tool
            .execute(json!({
                "pattern": "test",
                "path": missing_path()
            }))
            .await;

        assert!(result.is_err());
        // PathValidator returns "cannot resolve path" for non-existent paths
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("cannot resolve path"));
    }

    #[test]
    fn a_glob_picks_files_by_name_or_by_path() {
        let start = Path::new("work");
        let covers = |glob: &str, file: &str| {
            FileFilter::new(glob)
                .unwrap()
                .covers(start, &start.join(file))
        };
        assert!(covers("*.rs", "src/main.rs"));
        assert!(!covers("*.rs", "src/main.txt"));
        assert!(covers("Cargo.toml", "crates/a/Cargo.toml"));
        assert!(!covers("Cargo.toml", "Cargo.lock"));
        // The tool's own description offers braces.
        assert!(covers("*.{ts,tsx}", "app/page.tsx"));
        assert!(!covers("*.{ts,tsx}", "app/page.js"));
        assert!(covers("src/**/*.rs", "src/cli/run.rs"));
        assert!(!covers("src/**/*.rs", "tests/run.rs"));
        assert!(covers("**/*.rs", "main.rs"));
    }

    #[tokio::test]
    async fn grep_says_when_it_left_ignored_files_out() {
        let dir = TempDir::new().unwrap();
        fs::create_dir(dir.path().join(".git")).unwrap();
        fs::write(dir.path().join(".gitignore"), "*.log\n").unwrap();
        fs::write(dir.path().join("run.log"), "needle").unwrap();
        let search = |include_ignored: bool| {
            GrepTool::new().execute(json!({
                "pattern": "needle",
                "path": dir.path().to_str().unwrap(),
                "include_ignored": include_ignored,
            }))
        };

        let result = search(false).await.unwrap();
        assert_eq!(result["count"], 0);
        assert_eq!(result["ignored_files_skipped"], true);

        let result = search(true).await.unwrap();
        assert_eq!(result["count"], 1);
        assert!(result["ignored_files_skipped"].is_null());
    }

    #[test]
    fn config_has_correct_schema() {
        let config = GrepTool::config();
        assert_eq!(config.definition.name, "grep");
        assert!(config.definition.description.contains("regex"));

        let schema = &config.definition.input_schema;
        assert!(schema["properties"]["pattern"].is_object());
        assert!(schema["properties"]["path"].is_object());
        assert!(schema["properties"]["glob"].is_object());
        assert!(schema["properties"]["context_lines"].is_object());
        assert!(schema["properties"]["ignore_case"].is_object());
    }

    /// A workspace beside a directory it must not read.
    fn workspace_with_a_neighbour() -> (TempDir, PathBuf, PathBuf) {
        let dir = TempDir::new().unwrap();
        let workspace = dir.path().join("workspace");
        let outside = dir.path().join("outside");
        fs::create_dir_all(&workspace).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("secret.txt"), "needle outside").unwrap();
        fs::write(workspace.join("inside.txt"), "needle inside").unwrap();
        (dir, workspace, outside)
    }

    fn files_matched(result: &Value) -> Vec<String> {
        result["matches"]
            .as_array()
            .unwrap()
            .iter()
            .map(|found| found["file"].as_str().unwrap().to_string())
            .collect()
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grep_does_not_read_through_a_symlink_that_leaves_the_root() {
        let (_dir, workspace, outside) = workspace_with_a_neighbour();
        std::os::unix::fs::symlink(outside.join("secret.txt"), workspace.join("link.txt")).unwrap();
        std::os::unix::fs::symlink(&outside, workspace.join("linked-dir")).unwrap();

        let tool = GrepTool::new().with_root(workspace.clone());
        let result = tool.execute(json!({ "pattern": "needle" })).await.unwrap();

        let files = files_matched(&result);
        assert_eq!(files.len(), 1, "{files:?}");
        assert!(files[0].ends_with("inside.txt"), "{files:?}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grep_does_not_read_a_denied_file_through_a_link_to_it() {
        let (_dir, workspace, _outside) = workspace_with_a_neighbour();
        fs::write(workspace.join(".env"), "needle in env").unwrap();
        std::os::unix::fs::symlink(workspace.join(".env"), workspace.join("notes.txt")).unwrap();

        let tool = GrepTool::new().with_root(workspace.clone());
        let walked = tool.execute(json!({ "pattern": "needle" })).await.unwrap();
        let named = tool
            .execute(json!({ "pattern": "needle", "path": "notes.txt" }))
            .await;

        let files = files_matched(&walked);
        assert_eq!(files.len(), 1, "{files:?}");
        assert!(files[0].ends_with("inside.txt"), "{files:?}");
        assert!(named.is_err(), "{named:?}");
    }

    #[tokio::test]
    async fn grep_searches_a_workspace_whose_own_path_looks_denied() {
        let dir = TempDir::new().unwrap();
        for name in ["site.github.io", ".environments", "notes..old"] {
            let workspace = dir.path().join(name).join("project");
            fs::create_dir_all(workspace.join("src")).unwrap();
            fs::write(workspace.join("src").join("inside.txt"), "needle").unwrap();
            fs::write(workspace.join(".env"), "needle in env").unwrap();

            let tool = GrepTool::new().with_root(workspace.clone());
            let all = tool.execute(json!({ "pattern": "needle" })).await.unwrap();
            let under = tool
                .execute(json!({ "pattern": "needle", "path": "src" }))
                .await
                .unwrap();

            for result in [all, under] {
                let files = files_matched(&result);
                assert_eq!(files.len(), 1, "{name}: {files:?}");
                assert!(files[0].ends_with("inside.txt"), "{name}: {files:?}");
            }
        }
    }

    #[tokio::test]
    async fn grep_does_not_search_inside_hidden_directories() {
        let (_dir, workspace, _outside) = workspace_with_a_neighbour();
        fs::create_dir_all(workspace.join(".git")).unwrap();
        fs::write(workspace.join(".git").join("config"), "needle in git").unwrap();
        fs::create_dir_all(workspace.join("src").join(".cache")).unwrap();
        fs::write(
            workspace.join("src").join(".cache").join("entry"),
            "needle cached",
        )
        .unwrap();

        let tool = GrepTool::new().with_root(workspace.clone());
        let result = tool.execute(json!({ "pattern": "needle" })).await.unwrap();

        let files = files_matched(&result);
        assert_eq!(files.len(), 1, "{files:?}");
        assert!(files[0].ends_with("inside.txt"), "{files:?}");
    }
}
