//! Edit file built-in tool.
//!
//! Makes targeted string replacements in files. An edit that cannot be made
//! is answered with what the file holds instead, so the model has something
//! to act on; those answers are written in [`edit_feedback`](super::edit_feedback).

use super::edit_feedback;
use crate::known_files::{hash_of, How, Knows, Seen};
use crate::messages::Message;
use crate::tools::security::{PathValidator, Spot};
use crate::tools::{MayChange, ToolConfig, ToolError, ToolExecutionFuture, ToolExecutorTrait};
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The longest the diff of an edit may take to work out.
const DIFF_TIME_LIMIT: Duration = Duration::from_millis(500);

/// Edit file tool executor.
///
/// Makes targeted string replacements in files.
#[derive(Debug, Default, Clone)]
pub struct EditFileTool {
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

/// Arguments for the edit_file tool.
#[derive(Debug, Deserialize)]
struct EditFileArgs {
    /// Absolute path to the file to edit
    path: String,
    /// Exact string to find and replace
    old_string: String,
    /// Replacement string
    new_string: String,
    /// Replace all occurrences (default: false)
    #[serde(default)]
    replace_all: bool,
    /// Set by the prompt loop, never by the model: how often this very
    /// call has been made before in the turn.
    #[serde(rename = "_sent_before", default)]
    sent_before: Option<u32>,
    /// Set by the prompt loop, never by the model: there when the chat
    /// keeps what it knows of its files.
    #[serde(rename = "_known", default)]
    known: Option<Knows>,
}

impl EditFileArgs {
    /// The call's arguments, or why no file can be edited with them.
    ///
    /// Everything that looks at a call comes through here: an empty
    /// `old_string` is found between all the characters of a file, and
    /// `replace_all` would put the new text in each of those places.
    fn parse(args: Value) -> Result<Self, ToolError> {
        let args: Self = serde_json::from_value(args).map_err(|e| {
            ToolError::validation_failed("edit_file", format!("invalid arguments: {e}"))
        })?;
        if args.old_string.is_empty() {
            return Err(ToolError::validation_failed("edit_file", NO_PLACE));
        }
        Ok(args)
    }

    /// Whether the call ran two arguments together, and would put its own
    /// syntax in the file, or has the line numbers that `read_file` shows.
    /// Text can really be like that, so it is refused once: not when the text
    /// it replaces is the same way, and not when
    /// the model sends the call again. The answer promises that, so it is
    /// given only where the turn counts the calls. A call nobody counted is
    /// applied as it is: refused, it would be refused every time.
    fn garbled(&self) -> Option<ToolError> {
        let ends = |name, text: &str| {
            edit_feedback::garbled_end(name, text, &ARGUMENTS)
                .or_else(|| edit_feedback::numbered_as_read(name, text))
        };
        if self.sent_before != Some(0) || ends("old_string", &self.old_string).is_some() {
            return None;
        }
        let why = ends("new_string", &self.new_string)?;
        Some(ToolError::execution_failed("edit_file", why))
    }

    /// In how many places of `content` the text is replaced, or why it is in
    /// none: the file doesn't have it, or not only once.
    fn places_in(&self, content: &str) -> Result<usize, ToolError> {
        let why = match content.matches(&self.old_string).count() {
            0 => edit_feedback::not_found(content, &self.old_string, &self.new_string),
            several if several > 1 && !self.replace_all => {
                edit_feedback::ambiguous(content, &self.old_string, several)
            }
            places => return Ok(places),
        };
        Err(ToolError::execution_failed("edit_file", why))
    }
}

/// What is said to an edit with an empty `old_string`.
const NO_PLACE: &str = "old_string is empty, so it names no place in the file. \
     Nothing was changed. Read the file first. To add text at its end, give its \
     last line as old_string, and that line followed by the new text as \
     new_string. To fill an empty file, use write_file";

/// The tool's name, as the model calls it.
pub(crate) const EDIT_FILE_TOOL: &str = "edit_file";

/// The argument key the prompt loop counts an edit sent again under.
///
/// Underscore-prefixed so it reads as internal: the model never supplies it,
/// and the input schema does not advertise it.
pub(crate) const EDIT_SENT_BEFORE_ARG: &str = "_sent_before";

/// The names of the tool's arguments, as a garbled call can leave them at
/// the end of a text.
const ARGUMENTS: [&str; 4] = ["old_string", "new_string", "replace_all", "path"];

/// How often the turn has already made this very call to `tool`.
///
/// Pure. `messages` is the turn so far. The tool keeps nothing between
/// calls, and the turn is what knows that an edit is a repeat: with the
/// count the tool can answer a repeat differently from the first time. A
/// count the model wrote into its own arguments is not part of the call.
pub(crate) fn sent_before(tool: &str, arguments: &Value, messages: &[Message]) -> usize {
    let wanted = with_sent_before(arguments.clone(), None);
    messages
        .iter()
        .filter_map(|message| message.tool_calls.as_ref())
        .flatten()
        .filter(|call| {
            call.name == tool && with_sent_before(call.arguments.clone(), None) == wanted
        })
        .count()
}

/// The arguments the built-in tool is run with: the call's own, and the
/// turn's count beside them.
///
/// Only the built-in `edit_file` and `write_file` are handed this, and only
/// as they are run. The approval question, a hook, the policy, the audit
/// trail and the run record all see the call the model made. The count is
/// the prompt loop's alone: one that arrives in the model's own arguments is
/// removed.
///
/// `None` is a call nobody counted, which is not the same as a first call:
/// the tool then has no way to tell a repeat, and must not ask for one.
pub(crate) fn with_sent_before(mut arguments: Value, before: Option<usize>) -> Value {
    if let Value::Object(map) = &mut arguments {
        map.remove(EDIT_SENT_BEFORE_ARG);
        if let Some(before) = before {
            map.insert(EDIT_SENT_BEFORE_ARG.to_string(), json!(before));
        }
    }
    arguments
}

/// What the tool is run with when the turn so far is `messages`.
#[cfg(test)]
pub(crate) fn mark_sent_before(tool: &str, arguments: Value, messages: &[Message]) -> Value {
    let before = sent_before(tool, &arguments, messages);
    with_sent_before(arguments, Some(before))
}

#[cfg(test)]
fn mark_repeated_edit(arguments: Value, messages: &[Message]) -> Value {
    mark_sent_before(EDIT_FILE_TOOL, arguments, messages)
}

impl EditFileTool {
    /// Creates a new edit file tool.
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

    /// Why a call with `args` finds no place for its text in `file` as it is
    /// now. `None` also when that can't be told yet: the call looks again
    /// when it runs.
    ///
    /// The answer shows lines of the file, so this is for one that the model
    /// has read.
    pub(crate) fn finds_no_place(args: Value, file: &Path) -> Option<ToolError> {
        let args = EditFileArgs::parse(args).ok()?;
        // A pipe would keep whoever reads it waiting.
        if !std::fs::symlink_metadata(file).ok()?.is_file() {
            return None;
        }
        args.places_in(&std::fs::read_to_string(file).ok()?).err()
    }

    /// Returns the tool configuration for registration.
    #[must_use]
    pub fn config() -> ToolConfig {
        use crate::messages::ToolDefinition;

        ToolConfig::new(ToolDefinition {
            idempotent: false,
            parallel: false,
            name: "edit_file".to_string(),
            description: "Make targeted string replacements in a file. The old_string must be found exactly once unless replace_all is true.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute path to the file to edit"
                    },
                    "old_string": {
                        "type": "string",
                        "description": "Exact string to find and replace"
                    },
                    "new_string": {
                        "type": "string",
                        "description": "Replacement string"
                    },
                    "replace_all": {
                        "type": "boolean",
                        "description": "Replace all occurrences (default: false, which requires exactly one match)"
                    }
                },
                "required": ["path", "old_string", "new_string"]
            }),
        })
        .with_sandbox(true) // File edits require sandbox for security
    }

    /// The change as a unified diff: the lines that changed, three lines
    /// around each place, and where in the file they are.
    fn generate_diff(old_content: &str, new_content: &str, path: &str) -> String {
        // Bounded, so an edit that touches most lines of a very large file
        // cannot hold the turn up. Past the limit the diff is coarser, never
        // wrong: it still turns the old text into the new.
        similar::TextDiff::configure()
            .timeout(DIFF_TIME_LIMIT)
            .diff_lines(old_content, new_content)
            .unified_diff()
            .context_radius(3)
            .header(path, path)
            .to_string()
    }
}

impl ToolExecutorTrait for EditFileTool {
    fn may_change(&self, args: &Value) -> MayChange {
        // A call that is refused changes nothing.
        EditFileArgs::parse(args.clone())
            .ok()
            .and_then(|args| {
                super::file_to_write(
                    "edit_file",
                    self.root.as_deref(),
                    &self.validator(),
                    &args.path,
                )
                .ok()
            })
            .map_or(MayChange::Nothing, MayChange::File)
    }

    fn cannot_work(&self, args: &Value) -> Option<ToolError> {
        let args = match EditFileArgs::parse(args.clone()) {
            Ok(args) => args,
            Err(refused) => return Some(refused),
        };
        if args.old_string == args.new_string {
            // Where the text is would take a look at the file.
            let why = edit_feedback::identical_unread(args.sent_before.unwrap_or(0));
            return Some(ToolError::execution_failed("edit_file", why));
        }
        args.garbled()
    }

    fn execute(&self, args: Value) -> ToolExecutionFuture {
        // Built here, not inside the future: the block is `move` and
        // does not capture `self`.
        let validator = self.validator();
        let root = self.root.clone();
        let kept_out = self.kept_out.clone();
        Box::pin(async move {
            let args = EditFileArgs::parse(args)?;

            // Relative to the root for a confined tool; absolute otherwise.
            let path = super::named_path("edit_file", root.as_deref(), &args.path)?;
            let path = path.as_path();

            let canonical_path = validator
                .validate_file(path)
                .map_err(|e| ToolError::validation_failed("edit_file", e.to_string()))?;

            // Read the file
            let content = super::at_spot(&validator, &canonical_path, Spot::read_text)
                .await
                .map_err(|e| {
                    ToolError::execution_failed("edit_file", format!("failed to read file: {e}"))
                })?;

            // Each refusal says what the file holds, not only that the edit
            // could not be made.
            if args.old_string == args.new_string {
                let answer = match args.sent_before.unwrap_or(0) {
                    0 => edit_feedback::identical(&content, &args.old_string),
                    before => edit_feedback::identical_again(&content, &args.old_string, before),
                };
                return Err(ToolError::execution_failed("edit_file", answer));
            }

            if let Some(refused) = args.garbled() {
                return Err(refused);
            }

            let match_count = args.places_in(&content)?;

            // Perform replacement
            let new_content = if args.replace_all {
                content.replace(&args.old_string, &args.new_string)
            } else {
                content.replacen(&args.old_string, &args.new_string, 1)
            };

            // Generate diff
            let diff = Self::generate_diff(&content, &new_content, &args.path);

            let seen = args.known.is_some().then(|| Seen {
                path: canonical_path.clone(),
                hash: hash_of(new_content.as_bytes()),
                how: How::Edited {
                    was: hash_of(content.as_bytes()),
                },
            });

            // Write the file
            let written = new_content.clone().into_bytes();
            super::at_spot(&validator, &canonical_path, move |spot| {
                spot.write(&written)
            })
            .await
            .map_err(|e| {
                ToolError::execution_failed(
                    "edit_file",
                    super::write_refused(&kept_out, &canonical_path, "failed to write file", &e),
                )
            })?;

            let mut result = json!({
                "success": true,
                "path": args.path,
                "replacements": match_count,
                "diff": diff
            });
            if let Some(seen) = seen {
                seen.put_into(&mut result);
            }
            // Replacing every match can reach into words that were not meant.
            if args.replace_all && match_count > 1 {
                if let Some(warning) = edit_feedback::inside_longer_words(
                    &content,
                    &new_content,
                    &args.old_string,
                    &args.new_string,
                ) {
                    result["warning"] = Value::String(warning);
                }
            }
            Ok(result)
        })
    }

    fn validate_args(&self, args: &Value) -> Result<(), ToolError> {
        let args = EditFileArgs::parse(args.clone())?;

        if args.path.is_empty() {
            return Err(ToolError::validation_failed(
                "edit_file",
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
    use std::fs;

    /// It would be found between all the characters of the file.
    #[tokio::test]
    async fn an_empty_old_string_is_refused_and_the_file_stays_as_it_was() {
        let dir = tempfile::TempDir::new().expect("a folder");
        let file = dir.path().join("README.md");
        let tool = EditFileTool::new();
        for (holds, replace_all) in [("# Brand\n", true), ("# Brand\n", false), ("", false)] {
            fs::write(&file, holds).expect("the file");
            let args = json!({
                "path": file, "old_string": "", "new_string": "x", "replace_all": replace_all
            });

            let said = [
                tool.execute(args.clone()).await.expect_err("a refusal"),
                tool.validate_args(&args).expect_err("a refusal"),
                tool.cannot_work(&args).expect("a refusal"),
            ];

            for said in said.map(|refused| refused.to_string()) {
                assert!(said.contains("names no place in the file"), "{said}");
                assert!(said.contains("last line as old_string"), "{said}");
            }
            assert_eq!(tool.may_change(&args), MayChange::Nothing);
            assert_eq!(fs::read_to_string(&file).expect("the file"), holds);
        }
    }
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
    async fn edit_file_single_replacement() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("test.txt");
        fs::write(&path, "hello world").unwrap();

        let tool = EditFileTool::new();
        let result = tool
            .execute(json!({
                "path": path.to_str().unwrap(),
                "old_string": "world",
                "new_string": "rust"
            }))
            .await
            .unwrap();

        assert!(result["success"].as_bool().unwrap());
        assert_eq!(result["replacements"], 1);

        let content = fs::read_to_string(&path).unwrap();
        assert_eq!(content, "hello rust");
    }

    #[tokio::test]
    async fn edit_file_replace_all() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("test.txt");
        fs::write(&path, "foo foo foo").unwrap();

        let tool = EditFileTool::new();
        let result = tool
            .execute(json!({
                "path": path.to_str().unwrap(),
                "old_string": "foo",
                "new_string": "bar",
                "replace_all": true
            }))
            .await
            .unwrap();

        assert!(result["success"].as_bool().unwrap());
        assert_eq!(result["replacements"], 3);

        let content = fs::read_to_string(&path).unwrap();
        assert_eq!(content, "bar bar bar");
    }

    #[tokio::test]
    async fn edit_file_multiline_replacement() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("test.txt");
        fs::write(&path, "line1\nold content\nline3").unwrap();

        let tool = EditFileTool::new();
        let result = tool
            .execute(json!({
                "path": path.to_str().unwrap(),
                "old_string": "old content",
                "new_string": "new content\nwith multiple lines"
            }))
            .await
            .unwrap();

        assert!(result["success"].as_bool().unwrap());

        let content = fs::read_to_string(&path).unwrap();
        assert_eq!(content, "line1\nnew content\nwith multiple lines\nline3");
    }

    #[tokio::test]
    async fn edit_file_ambiguous_without_replace_all() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("test.txt");
        fs::write(&path, "foo foo foo").unwrap();

        let tool = EditFileTool::new();
        let result = tool
            .execute(json!({
                "path": path.to_str().unwrap(),
                "old_string": "foo",
                "new_string": "bar"
            }))
            .await;

        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("3 times"));
        assert!(err.contains("replace_all"));
    }

    #[tokio::test]
    async fn edit_file_not_found_in_content() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("test.txt");
        fs::write(&path, "hello world").unwrap();

        let tool = EditFileTool::new();
        let result = tool
            .execute(json!({
                "path": path.to_str().unwrap(),
                "old_string": "xyz",
                "new_string": "abc"
            }))
            .await;

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("not found"));
    }

    #[tokio::test]
    async fn the_same_no_change_edit_again_is_answered_with_the_count_and_the_lines() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("test.txt");
        fs::write(&path, "one\nhello world\nthree\n").unwrap();
        let sent = json!({
            "path": path.to_str().unwrap(),
            "old_string": "hello world",
            "new_string": "hello world"
        });
        let call = |id: &str| crate::messages::ToolCall {
            id: id.to_string(),
            name: "edit_file".to_string(),
            arguments: sent.clone(),
        };
        let tool = EditFileTool::new();

        // The first time, nothing in the turn matches and nothing is marked.
        assert_eq!(
            mark_repeated_edit(sent.clone(), &[])[EDIT_SENT_BEFORE_ARG],
            0
        );
        let first = tool.execute(sent.clone()).await.unwrap_err().to_string();
        assert!(first.contains("would change nothing"), "{first}");

        // Sent again, the turn holds the call once, then twice.
        let mut turn = vec![Message::assistant_with_tools("", vec![call("1")])];
        let marked = mark_repeated_edit(sent.clone(), &turn);
        assert_eq!(marked[EDIT_SENT_BEFORE_ARG], 1);
        let second = tool.execute(marked).await.unwrap_err().to_string();
        assert!(second.contains("refused 2 times now"), "{second}");
        assert!(second.contains("   2\thello world"), "{second}");

        turn.push(Message::assistant_with_tools("", vec![call("2")]));
        let third = tool
            .execute(mark_repeated_edit(sent.clone(), &turn))
            .await
            .unwrap_err()
            .to_string();
        assert!(third.contains("refused 3 times now"), "{third}");

        // Another edit, or another tool with the same arguments, is no repeat.
        let mut other = sent.clone();
        other["new_string"] = json!("hello there");
        assert_eq!(sent_before(EDIT_FILE_TOOL, &other, &turn), 0);
        let read = crate::messages::ToolCall {
            name: "read_file".to_string(),
            ..call("3")
        };
        let turn = [Message::assistant_with_tools("", vec![read])];
        assert_eq!(sent_before(EDIT_FILE_TOOL, &sent, &turn), 0);

        // A model cannot set the count itself.
        let mut claimed = sent.clone();
        claimed[EDIT_SENT_BEFORE_ARG] = json!(9);
        assert_eq!(
            mark_repeated_edit(claimed.clone(), &[])[EDIT_SENT_BEFORE_ARG],
            0
        );
        assert_eq!(with_sent_before(claimed, None), sent);
    }

    /// Called outside a turn that counts, by an application's own wrapper
    /// or a turn that runs elsewhere, the tool is not told whether a call
    /// is a repeat. It cannot ask for the call to be sent again, because
    /// it would not know the second one from the first.
    #[tokio::test]
    async fn a_call_nobody_counted_is_applied_whatever_its_ending() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("page.html");
        fs::write(&path, "<tr><td>plain</td></tr>\n").unwrap();
        let sent = json!({
            "path": path.to_str().unwrap(),
            "old_string": "<td>plain</td>",
            "new_string": "<td>creative</td>,old_string:"
        });

        EditFileTool::new()
            .execute(sent)
            .await
            .expect("applied the first time");
        assert!(fs::read_to_string(&path)
            .unwrap()
            .contains("</td>,old_string:"));
    }

    #[tokio::test]
    async fn a_call_that_ran_two_arguments_together_changes_nothing() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("page.html");
        let page = "<tr><td>plain</td></tr>\n";
        fs::write(&path, page).unwrap();

        let tool = EditFileTool::new();
        let garbled = json!({
            "path": path.to_str().unwrap(),
            "old_string": "<td>plain</td>",
            "new_string": "<td>creative</td>,old_string:"
        });
        // In a turn, which counts its calls, this is the first.
        let error = tool
            .execute(mark_repeated_edit(garbled.clone(), &[]))
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("ran two arguments together"), "{error}");
        assert_eq!(fs::read_to_string(&path).unwrap(), page);

        // Text can really end that way. Sent again, the edit is made.
        let call = crate::messages::ToolCall {
            id: "1".to_string(),
            name: "edit_file".to_string(),
            arguments: garbled.clone(),
        };
        let turn = [Message::assistant_with_tools("", vec![call])];
        assert!(
            error.contains("send this same call again and it will be applied"),
            "{error}"
        );
        tool.execute(mark_repeated_edit(garbled, &turn))
            .await
            .expect("the second time it is applied");
        assert!(fs::read_to_string(&path)
            .unwrap()
            .contains("</td>,old_string:"));

        // So is an edit of text that already ends that way: the first time.
        fs::write(&path, "call(a, path:\n").unwrap();
        tool.execute(json!({
            "path": path.to_str().unwrap(),
            "old_string": "call(a, path:",
            "new_string": "call(b, path:"
        }))
        .await
        .expect("the edit is made");
        fs::write(&path, page).unwrap();

        // Code that names the tool's arguments is text like any other.
        let code = "let edit = json!({\"path\": p, \"old_string\": a, \"new_string\": b});";
        tool.execute(json!({
            "path": path.to_str().unwrap(),
            "old_string": "<td>plain</td>",
            "new_string": code
        }))
        .await
        .expect("the edit is made");
        assert!(fs::read_to_string(&path).unwrap().contains(code));
    }

    #[tokio::test]
    async fn edit_file_same_string_rejected() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("test.txt");
        fs::write(&path, "hello world").unwrap();

        let tool = EditFileTool::new();
        let result = tool
            .execute(json!({
                "path": path.to_str().unwrap(),
                "old_string": "hello",
                "new_string": "hello"
            }))
            .await;

        let error = result.expect_err("an edit that changes nothing is refused");
        let message = error.to_string();
        assert!(message.contains("would change nothing"), "{message}");
        assert!(message.contains("at line 1"), "{message}");
        assert_eq!(fs::read_to_string(&path).unwrap(), "hello world");
    }

    #[tokio::test]
    async fn text_that_is_not_there_is_answered_with_what_is() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("test.py");
        fs::write(&path, "def area(w, h):\n\treturn w * h\n").unwrap();

        let error = EditFileTool::new()
            .execute(json!({
                "path": path.to_str().unwrap(),
                "old_string": "def area(w, h):\n    return w * h",
                "new_string": "def area(w, h):\n    return abs(w * h)"
            }))
            .await
            .expect_err("the indentation differs");

        let message = error.to_string();
        assert!(
            message.contains("lines 1 to 2 have the same text"),
            "{message}"
        );
        assert!(message.contains("   2\t\treturn w * h"), "{message}");
        assert!(
            !message.contains("check the input arguments"),
            "the answer ends with what to do, not with stock words: {message}"
        );
    }

    #[tokio::test]
    async fn text_close_to_part_of_a_long_line_is_answered_with_that_part() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("essay.tex");
        let filler = "Nothing of note happens in this sentence at all. ".repeat(20);
        fs::write(
            &path,
            format!("{filler}The committee met on a Tuesday in the old hall. {filler}\n"),
        )
        .unwrap();

        let error = EditFileTool::new()
            .execute(json!({
                "path": path.to_str().unwrap(),
                "old_string": "The committee met on a Thursday in the old hall.",
                "new_string": "The committee met in the old hall."
            }))
            .await
            .expect_err("the file says Tuesday");

        let message = error.to_string();
        assert!(
            message.contains("The closest text is at line 1:"),
            "{message}"
        );
        assert!(
            message.contains("The committee met on a Tuesday in the old hall."),
            "{message}"
        );
        assert!(
            !message.contains("nothing in the file is close"),
            "{message}"
        );
    }

    #[tokio::test]
    async fn a_line_break_sent_as_a_backslash_and_a_letter_is_answered_with_that() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("test.txt");
        fs::write(&path, "first\nsecond\nthird\n").unwrap();

        let error = EditFileTool::new()
            .execute(json!({
                "path": path.to_str().unwrap(),
                "old_string": "first\\nsecond",
                "new_string": "first\\n2nd"
            }))
            .await
            .expect_err("the file has a line break, not a backslash and an n");

        let message = error.to_string();
        assert!(
            message.contains("a backslash followed by the letter n where the file has none"),
            "{message}"
        );
        assert!(message.contains("the text is at lines 1 to 2"), "{message}");
    }

    #[tokio::test]
    async fn text_found_twice_is_answered_with_the_lines() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("test.txt");
        fs::write(&path, "x = 1\ny = 2\nx = 1\n").unwrap();

        let error = EditFileTool::new()
            .execute(json!({
                "path": path.to_str().unwrap(),
                "old_string": "x = 1",
                "new_string": "x = 3"
            }))
            .await
            .expect_err("two matches and no replace_all");

        assert!(
            error
                .to_string()
                .contains("found 2 times, at lines 1 and 3"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn replace_all_warns_when_it_also_changed_longer_words() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("test.txt");
        fs::write(&path, "wide margin\nlinewidth and wide\nwidely\n").unwrap();

        let result = EditFileTool::new()
            .execute(json!({
                "path": path.to_str().unwrap(),
                "old_string": "wide",
                "new_string": "narrow",
                "replace_all": true
            }))
            .await
            .expect("the edit is made");

        assert_eq!(result["replacements"], 3);
        let warning = result["warning"].as_str().expect("a warning");
        assert!(warning.starts_with("1 of the 3 replacements"), "{warning}");
        assert!(
            warning.contains("line 3 \"widely\" became \"narrowly\""),
            "{warning}"
        );
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "narrow margin\nlinewidth and narrow\nnarrowly\n",
            "the warning does not undo the edit"
        );
    }

    #[tokio::test]
    async fn replace_all_of_whole_words_carries_no_warning() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("test.txt");
        fs::write(&path, "foo foo foo").unwrap();

        let result = EditFileTool::new()
            .execute(json!({
                "path": path.to_str().unwrap(),
                "old_string": "foo",
                "new_string": "bar",
                "replace_all": true
            }))
            .await
            .unwrap();

        assert!(result.get("warning").is_none(), "{result}");
    }

    #[tokio::test]
    async fn edit_file_not_exists() {
        let tool = EditFileTool::new();
        let result = tool
            .execute(json!({
                "path": missing_path(),
                "old_string": "old",
                "new_string": "new"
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
    async fn edit_file_relative_path_rejected() {
        let tool = EditFileTool::new();
        let result = tool
            .execute(json!({
                "path": "relative/path.txt",
                "old_string": "old",
                "new_string": "new"
            }))
            .await;

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("absolute"));
    }

    #[tokio::test]
    async fn edit_file_generates_diff() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("test.txt");
        fs::write(&path, "line1\nold\nline3").unwrap();

        let tool = EditFileTool::new();
        let result = tool
            .execute(json!({
                "path": path.to_str().unwrap(),
                "old_string": "old",
                "new_string": "new"
            }))
            .await
            .unwrap();

        let diff = result["diff"].as_str().unwrap();
        assert!(diff.contains("-old"));
        assert!(diff.contains("+new"));
    }

    #[test]
    fn the_diff_shows_only_what_changed_and_where() {
        // Twenty lines, one of them replaced by two. A line-by-line
        // comparison would call every line after it changed.
        let old: String = (1..=20).map(|n| format!("line {n}\n")).collect();
        let new = old.replace("line 10\n", "line ten\nand a half\n");

        let diff = EditFileTool::generate_diff(&old, &new, "notes.txt");

        assert_eq!(
            diff,
            "--- notes.txt\n+++ notes.txt\n@@ -7,7 +7,8 @@\n line 7\n line 8\n line 9\n\
             -line 10\n+line ten\n+and a half\n line 11\n line 12\n line 13\n"
        );
    }

    #[test]
    fn config_has_correct_schema() {
        let config = EditFileTool::config();
        assert_eq!(config.definition.name, "edit_file");
        assert!(config.definition.description.contains("replacement"));

        let schema = &config.definition.input_schema;
        assert!(schema["properties"]["path"].is_object());
        assert!(schema["properties"]["old_string"].is_object());
        assert!(schema["properties"]["new_string"].is_object());
        assert!(schema["properties"]["replace_all"].is_object());
    }

    #[test]
    fn edit_file_requires_sandbox() {
        let tool = EditFileTool::new();
        assert!(tool.requires_sandbox());
    }

    #[test]
    fn edit_file_config_is_sandboxed() {
        let config = EditFileTool::config();
        assert!(config.sandboxed, "edit_file tool should require sandbox");
    }
}
