//! Write file built-in tool.
//!
//! Writes content to a file, creating parent directories if needed.

use super::edit_feedback::{garbled_end, numbered_as_read};
use crate::known_files::{hash_of, How, Knows, Seen};
use crate::tools::security::{PathValidator, Spot};
use crate::tools::{MayChange, ToolConfig, ToolError, ToolExecutionFuture, ToolExecutorTrait};
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// Write file tool executor.
///
/// Writes content to a file, creating parent directories as needed.
#[derive(Debug, Default, Clone)]
pub struct WriteFileTool {
    /// The one directory this tool may touch, when it is confined to one.
    ///
    /// `None` keeps the historical behaviour: the process working directory
    /// and the system temp directory. A host serving more than one workspace
    /// sets this per workspace so the boundary is the workspace's, not the
    /// daemon's.
    root: Option<PathBuf>,
    /// Folders this tool is kept out of, wherever they lie.
    kept_out: Vec<PathBuf>,
    /// Folders this tool refuses and a shell command can reach.
    shielded: Vec<PathBuf>,
    /// Files and folders this tool may not change, and others may read.
    unwritable: Vec<PathBuf>,
}

/// Arguments for the write_file tool.
#[derive(Debug, Deserialize)]
struct WriteFileArgs {
    /// Absolute path to the file to write
    path: String,
    /// Content to write to the file
    content: String,
    /// Set by the prompt loop, never by the model: how often this very
    /// call has been made before in the turn.
    #[serde(rename = "_sent_before", default)]
    sent_before: Option<u32>,
    /// Set by the prompt loop, never by the model: what the chat knows
    /// of the file. Without it any file is replaced.
    #[serde(rename = "_known", default)]
    known: Option<Knows>,
}

impl WriteFileArgs {
    fn parse(args: Value) -> Result<Self, ToolError> {
        serde_json::from_value(args).map_err(|e| {
            ToolError::validation_failed("write_file", format!("invalid arguments: {e}"))
        })
    }

    /// Whether the call ran its arguments together, and would put its own
    /// syntax at the end of the file, or has the line numbers that
    /// `read_file` shows. A file can really be like that, so it is refused
    /// once: sent again, it is written. Only where the turn
    /// counts the calls: one nobody counted would be refused every time, so
    /// it is written as it is.
    fn garbled(&self) -> Option<ToolError> {
        if self.sent_before != Some(0) {
            return None;
        }
        let why = garbled_end("content", &self.content, &["path", "content"])
            .or_else(|| numbered_as_read("content", &self.content))?;
        Some(ToolError::execution_failed("write_file", why))
    }

    /// Why the file is not replaced, which holds `now`. Nothing is lost when
    /// that is what it will hold.
    fn unread(&self, now: &[u8]) -> Option<String> {
        let knows = self.known.as_ref()?;
        (now != self.content.as_bytes())
            .then(|| knows.refuses(&self.path, now))
            .flatten()
    }
}

/// What a call did with its file.
enum Written {
    /// The file has the text, and had another or none before.
    Anew,
    /// The file had this very text, and was left alone.
    AsItWas,
    /// The file stays as it is, and this is why.
    Refused(String),
}

/// Said beside the result when the file had the text before the call. A model
/// that is stuck can send the same file over and over, and a plain success
/// gives it no reason to stop.
const NOTHING_CHANGED: &str = "The file had exactly this text already. Nothing changed.";

/// The tool's name, as the model calls it.
pub(crate) const WRITE_FILE_TOOL: &str = "write_file";

impl WriteFileTool {
    /// Creates a new write file tool.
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

    /// Has this tool refuse `folders` as well, which a shell command can
    /// reach: they do not explain why the system refused a write.
    #[must_use]
    pub fn with_shielded(mut self, folders: Vec<PathBuf>) -> Self {
        self.shielded = folders;
        self
    }

    /// Has this tool refuse to change `paths`, which may be read: the
    /// person's own settings, say.
    #[must_use]
    pub fn with_unwritable(mut self, paths: Vec<PathBuf>) -> Self {
        self.unwritable = paths;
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
            .with_kept_out(self.kept_out.clone())
            .with_kept_out(self.shielded.clone())
            .with_unwritable(self.unwritable.clone())
    }

    /// Why a call with `args`, which say what the chat [knows](Knows), will
    /// not replace `file`. `None` also when that can't be told yet: the call
    /// looks again when it runs.
    pub(crate) fn unread(args: Value, file: &Path) -> Option<ToolError> {
        let args = WriteFileArgs::parse(args).ok()?;
        // A pipe would keep whoever reads it waiting.
        if !std::fs::symlink_metadata(file).ok()?.is_file() {
            return None;
        }
        let why = args.unread(&std::fs::read(file).ok()?)?;
        Some(ToolError::execution_failed("write_file", why))
    }

    /// Returns the tool configuration for registration.
    #[must_use]
    pub fn config() -> ToolConfig {
        use crate::messages::ToolDefinition;

        ToolConfig::new(ToolDefinition {
            idempotent: false,
            parallel: false,
            name: "write_file".to_string(),
            description: "Write content to a file, creating parent directories if needed. Overwrites existing files.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute path to the file to write"
                    },
                    "content": {
                        "type": "string",
                        "description": "Content to write to the file"
                    }
                },
                "required": ["path", "content"]
            }),
        })
        .with_sandbox(true) // File writes require sandbox for security
    }
}

impl ToolExecutorTrait for WriteFileTool {
    fn may_change(&self, args: &Value) -> MayChange {
        // A call that is refused changes nothing.
        serde_json::from_value::<WriteFileArgs>(args.clone())
            .ok()
            .and_then(|args| {
                super::file_to_write(
                    "write_file",
                    self.root.as_deref(),
                    &self.validator(),
                    &args.path,
                )
                .ok()
            })
            .map_or(MayChange::Nothing, MayChange::File)
    }

    fn cannot_work(&self, args: &Value) -> Option<ToolError> {
        match WriteFileArgs::parse(args.clone()) {
            Ok(args) => args.garbled(),
            Err(refused) => Some(refused),
        }
    }

    fn execute(&self, args: Value) -> ToolExecutionFuture {
        // Built here, not inside the future: the block is `move` and
        // does not capture `self`.
        let validator = self.validator();
        let root = self.root.clone();
        let kept_out = self.kept_out.clone();
        Box::pin(async move {
            let args = WriteFileArgs::parse(args)?;
            if let Some(refused) = args.garbled() {
                return Err(refused);
            }

            let validated_path =
                super::file_to_write("write_file", root.as_deref(), &validator, &args.path)?;

            let refused = |path: &std::path::Path, what: &str, error: &std::io::Error| {
                let why = super::write_refused(&kept_out, path, what, error);
                ToolError::execution_failed("write_file", why)
            };

            // Create parent directories if they don't exist
            let folder = validated_path.parent().unwrap_or(&validated_path);
            super::at_spot(&validator, &validated_path, Spot::make_folders)
                .await
                .map_err(|e| refused(folder, "failed to create parent directories", &e))?;

            // Write the file
            let bytes_written = args.content.len();
            let mut result = json!({
                "success": true,
                "path": args.path,
                "bytes_written": bytes_written
            });
            if args.known.is_some() {
                let seen = Seen {
                    path: validated_path.clone(),
                    hash: hash_of(args.content.as_bytes()),
                    how: How::Written,
                };
                seen.put_into(&mut result);
            }
            let written = super::at_spot(&validator, &validated_path, move |spot| {
                let content = args.content.as_bytes();
                if spot.holds(content) {
                    return Ok(Written::AsItWas);
                }
                let refused = match args.known {
                    Some(_) => spot.write_unless(content, |now| args.unread(now))?,
                    None => spot.write(content).map(|()| None)?,
                };
                Ok(refused.map_or(Written::Anew, Written::Refused))
            })
            .await
            .map_err(|e| refused(&validated_path, "failed to write file", &e))?;
            match written {
                Written::Refused(why) => {
                    return Err(ToolError::execution_failed("write_file", why))
                }
                Written::AsItWas => result["note"] = json!(NOTHING_CHANGED),
                Written::Anew => {}
            }
            Ok(result)
        })
    }

    fn validate_args(&self, args: &Value) -> Result<(), ToolError> {
        let args = WriteFileArgs::parse(args.clone())?;

        if args.path.is_empty() {
            return Err(ToolError::validation_failed(
                "write_file",
                "path cannot be empty",
            ));
        }

        Ok(())
    }

    fn requires_sandbox(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[tokio::test]
    async fn a_file_that_had_the_text_already_is_left_alone_and_the_answer_says_so() {
        let dir = TempDir::new().expect("a folder");
        let path = dir.path().join("empty.txt");
        let tool = WriteFileTool::new();
        // An empty file that is made is something new.
        for content in ["", "one\n"] {
            let args = json!({ "path": path, "content": content });
            let first = tool.execute(args.clone()).await.expect("written");
            assert_eq!(first.get("note"), None, "{first}");
            let when = || std::fs::metadata(&path).and_then(|about| about.modified());
            let before = when().expect("a time");

            let again = tool.execute(args).await.expect("a success");

            assert_eq!(again["note"], json!(NOTHING_CHANGED));
            assert_eq!(again["success"], json!(true));
            assert_eq!(when().expect("a time"), before);
        }
    }

    #[tokio::test]
    async fn write_file_basic() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("test.txt");

        let tool = WriteFileTool::new();
        let result = tool
            .execute(json!({
                "path": path.to_str().unwrap(),
                "content": "hello world"
            }))
            .await
            .unwrap();

        assert!(result["success"].as_bool().unwrap());
        assert_eq!(result["bytes_written"], 11);

        let content = std::fs::read_to_string(&path).unwrap();
        assert_eq!(content, "hello world");
    }

    #[tokio::test]
    async fn content_that_ends_with_the_start_of_the_next_argument_is_not_written() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("nested").join("page.html");

        let tool = WriteFileTool::new();
        // In a turn, which counts its calls, each of these is the first.
        let first = |sent| super::super::edit_file::mark_sent_before(WRITE_FILE_TOOL, sent, &[]);
        let error = tool
            .execute(first(json!({
                "path": path.to_str().unwrap(),
                "content": "<p>hello</p>\",\"path\":\""
            })))
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("ran two arguments together"), "{error}");
        assert!(!path.parent().unwrap().exists(), "nothing was created");

        // A file can really end that way. Sent again, it is written.
        let sent = json!({"path": path.to_str().unwrap(), "content": "see also, path:"});
        assert!(tool.execute(first(sent.clone())).await.is_err());
        let call = crate::messages::ToolCall {
            id: "1".to_string(),
            name: WRITE_FILE_TOOL.to_string(),
            arguments: sent.clone(),
        };
        let turn = [crate::messages::Message::assistant_with_tools(
            "",
            vec![call],
        )];
        let again = super::super::edit_file::mark_sent_before(WRITE_FILE_TOOL, sent, &turn);
        assert_eq!(again["_sent_before"], 1);
        tool.execute(again)
            .await
            .expect("the second time it is written");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "see also, path:");

        // A call nobody counted is written the first time: the tool could
        // not tell a second one from it.
        let uncounted = dir.path().join("uncounted.txt");
        tool.execute(json!({"path": uncounted.to_str().unwrap(), "content": "see also, path:"}))
            .await
            .expect("written without a count");
        assert_eq!(
            std::fs::read_to_string(&uncounted).unwrap(),
            "see also, path:"
        );

        // So are the numbers of a reading, which a file can have too.
        let numbered = json!({
            "path": uncounted.to_str().unwrap(),
            "content": "   1\ta\n   2\tb\n"
        });
        let error = tool.execute(first(numbered.clone())).await.unwrap_err();
        assert!(error.to_string().contains("read_file"), "{error}");
        let again = super::super::edit_file::with_sent_before(numbered, Some(1));
        tool.execute(again).await.expect("written the second time");

        // A file about the tool's arguments is written as it is.
        let content = "fields:\n  - path: where to write\n  - content: what to write\npath:\n";
        tool.execute(json!({"path": path.to_str().unwrap(), "content": content}))
            .await
            .expect("the file is written");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), content);
    }

    #[tokio::test]
    async fn write_file_creates_directories() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("nested").join("deep").join("test.txt");

        let tool = WriteFileTool::new();
        let result = tool
            .execute(json!({
                "path": path.to_str().unwrap(),
                "content": "nested content"
            }))
            .await
            .unwrap();

        assert!(result["success"].as_bool().unwrap());
        assert!(path.exists());

        let content = std::fs::read_to_string(&path).unwrap();
        assert_eq!(content, "nested content");
    }

    #[tokio::test]
    async fn write_file_overwrites_existing() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("test.txt");

        std::fs::write(&path, "original content").unwrap();

        let tool = WriteFileTool::new();
        let result = tool
            .execute(json!({
                "path": path.to_str().unwrap(),
                "content": "new content"
            }))
            .await
            .unwrap();

        assert!(result["success"].as_bool().unwrap());

        let content = std::fs::read_to_string(&path).unwrap();
        assert_eq!(content, "new content");
    }

    #[tokio::test]
    async fn write_file_relative_path_rejected() {
        let tool = WriteFileTool::new();
        let result = tool
            .execute(json!({
                "path": "relative/path.txt",
                "content": "test"
            }))
            .await;

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("absolute"));
    }

    #[tokio::test]
    async fn write_file_empty_content_allowed() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("empty.txt");

        let tool = WriteFileTool::new();
        let result = tool
            .execute(json!({
                "path": path.to_str().unwrap(),
                "content": ""
            }))
            .await
            .unwrap();

        assert!(result["success"].as_bool().unwrap());
        assert_eq!(result["bytes_written"], 0);

        let content = std::fs::read_to_string(&path).unwrap();
        assert!(content.is_empty());
    }

    #[test]
    fn config_has_correct_schema() {
        let config = WriteFileTool::config();
        assert_eq!(config.definition.name, "write_file");
        assert!(config.definition.description.contains("Write content"));

        let schema = &config.definition.input_schema;
        assert!(schema["properties"]["path"].is_object());
        assert!(schema["properties"]["content"].is_object());
        assert!(schema["required"]
            .as_array()
            .unwrap()
            .contains(&json!("path")));
        assert!(schema["required"]
            .as_array()
            .unwrap()
            .contains(&json!("content")));
    }

    #[test]
    fn write_file_requires_sandbox() {
        let tool = WriteFileTool::new();
        assert!(tool.requires_sandbox());
    }

    #[test]
    fn write_file_config_is_sandboxed() {
        let config = WriteFileTool::config();
        assert!(config.sandboxed, "write_file tool should require sandbox");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_folder_that_a_command_swaps_for_a_link_leads_nowhere() {
        let dir = TempDir::new().unwrap();
        let top = dir.path().canonicalize().unwrap();
        let (root, outside) = (top.join("root"), top.join("outside"));
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::create_dir(&outside).unwrap();
        std::os::unix::fs::symlink(&outside, root.join("link")).unwrap();

        // What a command in the background can do all the time.
        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (is_done, at) = (done.clone(), root.clone());
        let swapping = std::thread::spawn(move || {
            while !is_done.load(std::sync::atomic::Ordering::Relaxed) {
                for (from, to) in [
                    ("src", "was"),
                    ("link", "src"),
                    ("src", "link"),
                    ("was", "src"),
                ] {
                    let _ = std::fs::rename(at.join(from), at.join(to));
                }
            }
        });
        let tool = WriteFileTool::new().with_root(root.clone());
        let mut written = 0;
        for number in 0..2000 {
            let args = json!({"path": format!("src/{number}.txt"), "content": "x"});
            written += usize::from(tool.execute(args).await.is_ok());
        }
        done.store(true, std::sync::atomic::Ordering::Relaxed);
        swapping.join().unwrap();
        assert_eq!(std::fs::read_dir(&outside).unwrap().count(), 0);
        assert!(written > 0, "some are written where they belong");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn write_file_does_not_follow_a_dangling_symlink_out_of_its_root() {
        let dir = TempDir::new().unwrap();
        let workspace = dir.path().join("workspace");
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        let target = outside.join("created-outside.txt");
        std::os::unix::fs::symlink(&target, workspace.join("notes.txt")).unwrap();

        let tool = WriteFileTool::new().with_root(workspace);
        let result = tool
            .execute(json!({ "path": "notes.txt", "content": "escaped" }))
            .await;

        assert!(result.is_err(), "{result:?}");
        assert!(!target.exists(), "the write landed outside the root");
    }
}
