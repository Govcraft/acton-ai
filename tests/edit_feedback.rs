//! End-to-end tests for what `edit_file` tells the model about an edit it
//! could not make.
//!
//! These drive the real stack against the scripted server in [`mock_llm`]: a
//! model that sends an edit the file does not allow has to read, in that
//! call's result, enough about the file to send a better one.

mod mock_llm;

use std::sync::{Arc, Mutex};

use acton_ai::prelude::*;
use acton_ai::tools::{ToolError, ToolExecutionFuture, ToolExecutorTrait};
use mock_llm::{tool_results, MockServer, Round};
use serde_json::{json, Value};
use tempfile::TempDir;

/// A runtime pointed at `server` with only the `edit_file` built-in enabled.
async fn runtime_with_edit_file(server: &MockServer, app_name: &str) -> ActonAI {
    ActonAI::builder()
        .app_name(app_name)
        .provider(ProviderConfig::openai_compatible(
            server.base_url().to_string(),
            "mock-model",
        ))
        .with_builtin_tools(&["edit_file"])
        .launch()
        .await
        .expect("launching the runtime must succeed")
}

/// The model gets the indentation wrong, is shown the lines as the file has
/// them, and its second edit goes through.
#[tokio::test]
async fn an_edit_with_the_wrong_indentation_is_answered_with_the_files_own_lines() {
    let dir = TempDir::new().expect("a temporary directory");
    let path = dir.path().join("area.py");
    std::fs::write(&path, "def area(w, h):\n    return w * h\n").expect("the file is written");
    let path_text = path.to_str().expect("a UTF-8 path");

    let server = MockServer::start(vec![
        Round::tool_call(
            "call_1",
            "edit_file",
            json!({
                "path": path_text,
                "old_string": "def area(w, h):\n  return w * h",
                "new_string": "def area(w, h):\n  return abs(w * h)",
            }),
        ),
        Round::tool_call(
            "call_2",
            "edit_file",
            json!({
                "path": path_text,
                "old_string": "    return w * h",
                "new_string": "    return abs(w * h)",
            }),
        ),
        Round::text("Fixed."),
    ])
    .await;
    let ai = runtime_with_edit_file(&server, "edit-feedback-whitespace").await;

    ai.prompt("Make the area never negative.")
        .collect()
        .await
        .expect("the prompt must complete");

    let requests = server.requests();
    let refused = tool_results(&requests[1])[0];
    assert!(
        refused.contains("lines 1 to 2 have the same text with different whitespace"),
        "{refused}"
    );
    assert!(refused.contains("   2\t    return w * h"), "{refused}");

    assert_eq!(
        std::fs::read_to_string(&path).expect("the file is read"),
        "def area(w, h):\n    return abs(w * h)\n"
    );

    ai.shutdown().await.expect("clean shutdown");
}

/// The model sends the same text as old and new. It is told that nothing
/// would change and where the text already is, and the file is left alone.
#[tokio::test]
async fn an_edit_that_changes_nothing_is_answered_with_where_the_text_is() {
    let dir = TempDir::new().expect("a temporary directory");
    let path = dir.path().join("notes.txt");
    std::fs::write(&path, "first\nsecond\nthird\n").expect("the file is written");

    let server = MockServer::start(vec![
        Round::tool_call(
            "call_1",
            "edit_file",
            json!({
                "path": path.to_str().expect("a UTF-8 path"),
                "old_string": "second",
                "new_string": "second",
            }),
        ),
        Round::text("Nothing to do."),
    ])
    .await;
    let ai = runtime_with_edit_file(&server, "edit-feedback-identical").await;

    ai.prompt("Tidy the notes.")
        .collect()
        .await
        .expect("the prompt must complete");

    let requests = server.requests();
    let refused = tool_results(&requests[1])[0];
    assert!(refused.contains("would change nothing"), "{refused}");
    assert!(
        refused.contains("The file has that text at line 2"),
        "{refused}"
    );
    assert_eq!(
        std::fs::read_to_string(&path).expect("the file is read"),
        "first\nsecond\nthird\n"
    );

    ai.shutdown().await.expect("clean shutdown");
}

/// A runtime that asks about every edit, and what it asked about.
async fn runtime_that_asks(
    server: &MockServer,
    app_name: &str,
) -> (ActonAI, Arc<Mutex<Vec<ToolInvocation>>>) {
    let asked: Arc<Mutex<Vec<ToolInvocation>>> = Arc::default();
    let seen = asked.clone();
    let ai = ActonAI::builder()
        .app_name(app_name)
        .provider(ProviderConfig::openai_compatible(
            server.base_url().to_string(),
            "mock-model",
        ))
        .with_builtin_tools(&["edit_file", "write_file", "bash", "web_fetch"])
        .with_tool_executor(
            ToolDefinition::new("ship", "Ships it", json!({"type": "object"})),
            Ship,
        )
        .on_tool_approval(move |call: ToolInvocation| {
            seen.lock().expect("unpoisoned").push(call);
            async { ApprovalDecision::Approve }
        })
        .launch()
        .await
        .expect("launching the runtime must succeed");
    (ai, asked)
}

/// A program's own tool, with a validator.
#[derive(Debug)]
struct Ship;

impl ToolExecutorTrait for Ship {
    fn execute(&self, _args: Value) -> ToolExecutionFuture {
        Box::pin(async { Ok(json!("shipped")) })
    }

    fn validate_args(&self, args: &Value) -> Result<(), ToolError> {
        let named = args["to"].is_string().then_some(());
        named.ok_or_else(|| ToolError::validation_failed("ship", "say where to"))
    }
}

/// The turn counts an edit that is sent again as it was, so that the tool
/// can answer the repeat differently. The count is the tool's alone: the
/// person is asked about the call as the model made it.
#[tokio::test]
async fn an_edit_that_looks_garbled_is_asked_about_when_it_is_sent_again() {
    let dir = TempDir::new().expect("a temporary directory");
    let path = dir.path().join("calc.py");
    std::fs::write(&path, "a\nb\n").expect("the file is written");
    let path_text = path.to_str().expect("a UTF-8 path");
    let edit = json!({"path": path_text, "old_string": "b", "new_string": "c,old_string:"});
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "edit_file", edit.clone()),
        Round::tool_call("call_2", "edit_file", edit.clone()),
        Round::text("done"),
    ])
    .await;
    let (ai, asked) = runtime_that_asks(&server, "edit-feedback-asked-again").await;

    ai.prompt("please").collect().await.expect("the turn ends");

    let requests = server.requests();
    let first = tool_results(&requests[1])[0];
    assert!(first.contains("ran two arguments together"), "{first}");
    let asked = asked.lock().expect("unpoisoned");
    assert_eq!(asked.len(), 1, "about the second alone");
    assert_eq!(asked[0].arguments, edit, "the call as the model made it");
    assert_eq!(
        std::fs::read_to_string(&path).expect("the file is read"),
        "a\nc,old_string:\n"
    );
}

/// The person is not asked to allow a call that fails whatever they say. The
/// model gets the tool's answer at once, and another one when it sends the
/// same edit again.
#[tokio::test]
async fn nobody_is_asked_about_a_call_that_cannot_work() {
    let dir = TempDir::new().expect("a temporary directory");
    let path = dir.path().join("calc.py");
    std::fs::write(&path, "a\nb\n").expect("the file is written");
    let path_text = path.to_str().expect("a UTF-8 path");
    let same = json!({"path": path_text, "old_string": "b", "new_string": "b"});
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "edit_file", same.clone()),
        Round::tool_call("call_2", "edit_file", same),
        Round::tool_call("call_3", "bash", json!({"command": ""})),
        Round::tool_call("call_4", "web_fetch", json!({"url": "ftp://example.com"})),
        Round::tool_call("call_5", "write_file", json!({"path": path_text})),
        Round::tool_call("call_6", "ship", json!({})),
        Round::tool_call("call_7", "ship", json!({"to": "production"})),
        Round::text("done"),
    ])
    .await;
    let (ai, asked) = runtime_that_asks(&server, "edit-feedback-not-asked").await;

    let answer = ai.prompt("please").collect().await.expect("the turn ends");

    let requests = server.requests();
    let told = tool_results(&requests[7]);
    for (told, wanted) in told.iter().zip([
        "Error: ",
        "The same edit again, refused 2 times now",
        "command cannot be empty",
        "unsupported URL scheme: ftp",
        "missing field `content`",
        "say where to",
        "shipped",
    ]) {
        assert!(told.contains(wanted), "{wanted}: {told}");
    }
    assert!(told[0].contains("so this edit would change nothing"));
    assert!(!told[0].contains("not executed"), "{}", told[0]);
    let asked = asked.lock().expect("unpoisoned");
    let asked: Vec<_> = asked.iter().map(|call| &call.tool_call_id).collect();
    assert_eq!(asked, ["call_7"]);
    assert_eq!(answer.tool_calls.len(), 7);
    let failed = answer.tool_calls.iter().filter(|call| call.result.is_err());
    assert_eq!(failed.count(), 6);
    assert_eq!(
        std::fs::read_to_string(&path).expect("the file is read"),
        "a\nb\n"
    );
}

/// An empty `old_string` is found between all the characters of a file. The
/// file stays as it was, and the model is told how to add to its end.
#[tokio::test]
async fn an_edit_with_an_empty_old_string_leaves_the_file_as_it_was() {
    let dir = TempDir::new().expect("a temporary directory");
    let path = dir.path().join("README.md");
    std::fs::write(&path, "# Brand\n").expect("the file is written");
    let edit = |id: &str, old: &str, new: &str, all: bool| {
        let arguments =
            json!({"path": path, "old_string": old, "new_string": new, "replace_all": all});
        Round::tool_call(id, "edit_file", arguments)
    };
    let server = MockServer::start(vec![
        edit("call_1", "", "More.\n", true),
        edit("call_2", "", "More.\n", false),
        edit("call_3", "# Brand\n", "# Brand\nMore.\n", false),
        Round::text("Added."),
    ])
    .await;
    let ai = runtime_with_edit_file(&server, "edit-feedback-empty").await;

    ai.prompt("Add a line.")
        .collect()
        .await
        .expect("the prompt must complete");

    let requests = server.requests();
    for refused in &tool_results(&requests[2])[..2] {
        assert!(refused.contains("names no place in the file"), "{refused}");
        assert!(refused.contains("last line as old_string"), "{refused}");
    }
    assert_eq!(
        std::fs::read_to_string(&path).expect("the file is read"),
        "# Brand\nMore.\n"
    );
}
