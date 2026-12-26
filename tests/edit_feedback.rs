//! End-to-end tests for what `edit_file` tells the model about an edit it
//! could not make.
//!
//! These drive the real stack against the scripted server in [`mock_llm`]: a
//! model that sends an edit the file does not allow has to read, in that
//! call's result, enough about the file to send a better one.

mod mock_llm;

use acton_ai::prelude::*;
use mock_llm::{tool_results, MockServer, Round};
use serde_json::json;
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

/// The turn counts an edit that is sent again as it was, so that the tool
/// can answer the repeat differently. The count is the tool's alone: the
/// person is asked about the second call in the same words as the first.
#[tokio::test]
async fn an_edit_sent_again_is_asked_about_as_it_was_the_first_time() {
    use acton_ai::approval::question_parts;
    use std::sync::{Arc, Mutex};

    let dir = TempDir::new().expect("a temporary directory");
    let path = dir.path().join("calc.py");
    std::fs::write(&path, "a\nb\n").expect("the file is written");
    let path_text = path.to_str().expect("a UTF-8 path");
    let edit = json!({"path": path_text, "old_string": "b", "new_string": "b"});

    let server = MockServer::start(vec![
        Round::tool_call("call_1", "edit_file", edit.clone()),
        Round::tool_call("call_2", "edit_file", edit.clone()),
        Round::text("done"),
    ])
    .await;
    let asked: Arc<Mutex<Vec<ToolInvocation>>> = Arc::default();
    let seen = asked.clone();
    let ai = ActonAI::builder()
        .app_name("edit-feedback-asked-again")
        .provider(ProviderConfig::openai_compatible(
            server.base_url().to_string(),
            "mock-model",
        ))
        .with_builtin_tools(&["edit_file"])
        .on_tool_approval(move |call: ToolInvocation| {
            seen.lock().expect("unpoisoned").push(call);
            async { ApprovalDecision::Approve }
        })
        .launch()
        .await
        .expect("launching the runtime must succeed");

    ai.prompt("please").collect().await.expect("the turn ends");

    let asked = asked.lock().expect("unpoisoned");
    assert_eq!(asked.len(), 2);
    assert_eq!(asked[0].arguments, edit, "the call as the model made it");
    assert_eq!(asked[1].arguments, edit, "and the same the second time");
    let (first, second) = (question_parts(&asked[0]), question_parts(&asked[1]));
    assert_eq!(first.fields_text(), format!("path: {path_text}"));
    assert_eq!(second.fields_text(), first.fields_text());
    assert_eq!(
        format!("{:?}", second.change),
        format!("{:?}", first.change)
    );

    // The tool did hear that it was a repeat, and said so to the model.
    let requests = server.requests();
    let first_answer = tool_results(&requests[1])[0];
    assert!(
        first_answer.contains("would change nothing"),
        "{first_answer}"
    );
    let second_answer = tool_results(&requests[2])[1];
    assert!(
        second_answer.contains("The same edit again, refused 2 times now"),
        "{second_answer}"
    );
}
