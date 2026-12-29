//! `chat -m`: what one message leaves in its session for the next one, its
//! tool work and a turn that failed included.
#![cfg(unix)]

mod mock_llm;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::{routing::post, Json, Router};
use mock_llm::{tool_results, MockServer, RefusedAddress, Round};
use serde_json::{json, Value};
use std::path::Path;
use std::process::{Output, Stdio};
use std::sync::Arc;
use tokio::sync::mpsc;

fn configure(dir: &Path, provider: &str) {
    std::fs::write(dir.join("acton-ai.toml"), provider).expect("the config is written");
}

/// Sends one message to the session `s`.
async fn chat(dir: &Path, more: &[&str], message: &str) -> Output {
    let args = [&["chat", "--session", "s"], more, &["-m", message]].concat();
    acton_ai(dir, &args).await
}

async fn acton_ai(dir: &Path, args: &[&str]) -> Output {
    tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir)
        .args(["--config", "acton-ai.toml"])
        .args(args)
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .env_remove("ANTHROPIC_API_KEY")
        .env_remove("OPENAI_API_KEY")
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .expect("the binary runs")
}

fn a_sum(id: &str) -> Round {
    Round::tool_call(id, "calculate", json!({"expression": "20 + 22"}))
}

#[tokio::test]
async fn the_next_message_is_sent_with_the_tool_work_of_the_last() {
    for (flag, kept) in [(&[][..], 1), (&["--no-tool-history"][..], 0)] {
        let dir = tempfile::tempdir().expect("a folder");
        let server = MockServer::start(vec![
            a_sum("one"),
            Round::text("It is 42."),
            Round::text("Still 42."),
            Round::text("Yes."),
        ])
        .await;
        configure(
            dir.path(),
            &format!(
                "{}\ncontext_window_tokens = 100000\n",
                server.provider_toml("local", "m")
            ),
        );
        for (message, first) in [("Add them.", true), ("And now?", false), ("Sure?", false)] {
            let mut more = flag.to_vec();
            more.extend(first.then_some("--create"));
            let output = chat(dir.path(), &more, message).await;
            assert!(output.status.success(), "{output:?}");
        }

        let requests = server.requests();
        assert_eq!(requests.len(), 4);
        // Saved once: the third message does not find it twice.
        for request in &requests[2..] {
            assert_eq!(tool_results(request).len(), kept, "{request}");
        }
        let said = requests[3].to_string();
        assert_eq!(said.matches("Add them.").count(), 1, "{said}");
        assert_eq!(said.matches("It is 42.").count(), 1, "{said}");
    }
}

/// A stand-in for Anthropic that refuses two messages of one role in a row.
/// It answers a request by what `says` makes of its messages, and refuses
/// where that is nothing.
struct Strict {
    toml: String,
    asked: mpsc::UnboundedReceiver<Vec<Value>>,
}

impl Strict {
    async fn start(says: impl Fn(&str) -> Option<Value> + Send + Sync + 'static) -> Self {
        let (tx, asked) = mpsc::unbounded_channel();
        let says = Arc::new(says);
        let handler = move |Json(body): Json<Value>| {
            let messages = body["messages"].as_array().cloned().unwrap_or_default();
            let reply = answer(&messages, &*says);
            tx.send(messages).expect("the test listens");
            async move { reply }
        };
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a port");
        let address = socket.local_addr().expect("an address");
        let router = Router::new().route("/v1/messages", post(handler));
        tokio::spawn(async move { axum::serve(socket, router).await });
        Self {
            toml: format!(
                r#"
                [providers.claude]
                type = "anthropic"
                model = "claude-opus-5-6"
                api_key = "sk-test"
                base_url = "http://{address}"
                "#
            ),
            asked,
        }
    }

    /// The messages of the requests since the last look.
    fn asked(&mut self) -> Vec<Vec<Value>> {
        std::iter::from_fn(|| self.asked.try_recv().ok()).collect()
    }
}

fn answer(messages: &[Value], says: &dyn Fn(&str) -> Option<Value>) -> Response {
    let refuse = |why: &str| {
        let error = json!({"type": "invalid_request_error", "message": why});
        let body = Json(json!({"type": "error", "error": error}));
        (StatusCode::BAD_REQUEST, body).into_response()
    };
    if messages
        .windows(2)
        .any(|pair| pair[0]["role"] == pair[1]["role"])
    {
        return refuse("roles must alternate");
    }
    let last = messages.last().map(Value::to_string).unwrap_or_default();
    let Some(block) = says(&last) else {
        return refuse("down for the test");
    };
    let is_call = block["type"] == "tool_use";
    let (start, delta) = if is_call {
        let mut start = block.clone();
        start["input"] = json!({});
        let input = block["input"].to_string();
        (
            start,
            json!({"type": "input_json_delta", "partial_json": input}),
        )
    } else {
        (
            json!({"type": "text", "text": ""}),
            json!({"type": "text_delta", "text": block["text"]}),
        )
    };
    let reason = if is_call { "tool_use" } else { "end_turn" };
    let events: String = [
        json!({"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 1}}}),
        json!({"type": "content_block_start", "index": 0, "content_block": start}),
        json!({"type": "content_block_delta", "index": 0, "delta": delta}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "message_delta", "delta": {"stop_reason": reason},
               "usage": {"output_tokens": 1}}),
        json!({"type": "message_stop"}),
    ]
    .iter()
    .map(|event| {
        format!(
            "event: {}\ndata: {event}\n\n",
            event["type"].as_str().unwrap_or("")
        )
    })
    .collect();
    ([("content-type", "text/event-stream")], events).into_response()
}

fn call() -> Value {
    json!({"type": "tool_use", "id": "toolu_1", "name": "calculate",
           "input": {"expression": "20 + 22"}})
}

fn text(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

/// Runs `Add them.`, which fails, then `then`, which is answered. Gives the
/// messages of the last request.
async fn after_a_failure(works_first: bool, then: &str) -> Vec<Value> {
    let dir = tempfile::tempdir().expect("a folder");
    // Down until the test says otherwise: a turn that begins with tool
    // work fails when the result comes back.
    let up = dir.path().join("up");
    let is_up = up.clone();
    let mut claude = Strict::start(move |last| {
        if is_up.exists() {
            Some(text("It is 42."))
        } else if works_first && !last.contains("tool_result") {
            Some(call())
        } else {
            None
        }
    })
    .await;
    configure(dir.path(), &claude.toml);

    let failed = chat(dir.path(), &["--create"], "Add them.").await;
    assert!(!failed.status.success(), "{failed:?}");
    let error = String::from_utf8_lossy(&failed.stderr).into_owned();
    assert!(error.contains("down for the test"), "{error}");
    claude.asked();

    std::fs::write(up, "").expect("the server is up");
    let answered = chat(dir.path(), &[], then).await;
    assert!(answered.status.success(), "{answered:?}");
    claude.asked().pop().expect("a request")
}

fn shape(messages: &[Value]) -> Vec<(&str, Vec<&str>)> {
    messages
        .iter()
        .map(|message| {
            let blocks = match &message["content"] {
                Value::Array(blocks) => blocks
                    .iter()
                    .map(|block| block["type"].as_str().unwrap_or(""))
                    .collect(),
                _ => vec!["text"],
            };
            (message["role"].as_str().unwrap_or(""), blocks)
        })
        .collect()
}

#[tokio::test]
async fn the_same_message_again_is_answered_where_it_stands() {
    let messages = after_a_failure(false, "Add them.").await;
    assert_eq!(shape(&messages), [("user", vec!["text"])]);
    assert_eq!(json!(messages).to_string().matches("Add them.").count(), 1);

    // The work of the failed turn is not done a second time.
    let messages = after_a_failure(true, "Add them.").await;
    assert_eq!(json!(messages).to_string().matches("Add them.").count(), 1);
    assert_eq!(
        shape(&messages),
        [
            ("user", vec!["text"]),
            ("assistant", vec!["tool_use"]),
            ("user", vec!["tool_result"]),
        ]
    );
}

#[tokio::test]
async fn another_message_follows_the_unanswered_one_with_the_roles_in_order() {
    for works_first in [false, true] {
        // The stand-in refuses two messages of one role in a row.
        let messages = after_a_failure(works_first, "Never mind, say hello.").await;
        let said = json!(messages).to_string();
        assert!(said.contains("Add them."), "{said}");
        assert!(said.contains("Never mind, say hello."), "{said}");
        assert_eq!(said.contains("tool_result"), works_first, "{said}");
    }
}

/// The audit trail names a chat as the session database does, each time the
/// chat is opened.
#[tokio::test]
async fn the_audit_trail_has_the_id_the_session_has() {
    let dir = tempfile::tempdir().expect("a folder");
    let server = MockServer::start(vec![a_sum("one"), Round::text("42"), Round::text("ok")]).await;
    let trail = dir.path().join("audit.jsonl");
    let provider = server.provider_toml("mock", "scripted");
    let config = format!("{provider}\n[audit]\npath = {trail:?}\n");
    configure(dir.path(), &config);

    for message in ["Add 20 and 22.", "Thanks."] {
        let output = chat(dir.path(), &["--create"], message).await;
        assert!(output.status.success(), "{output:?}");
    }
    let shown = acton_ai(dir.path(), &["--json", "session", "show", "s"]).await;
    assert!(shown.status.success(), "{shown:?}");

    let shown: Value = serde_json::from_slice(&shown.stdout).expect("JSON");
    let session = shown["conversation_id"].as_str().expect("an ID");
    let trail = std::fs::read_to_string(&trail).expect("a trail");
    let entries: Vec<Value> = trail
        .lines()
        .map(|line| serde_json::from_str(line).expect("an entry"))
        .collect();
    let named: Vec<&str> = entries
        .iter()
        .filter_map(|entry| entry["conversation_id"].as_str())
        .collect();
    assert!(named.len() >= 3, "a call and two turns: {trail}");
    assert!(named.iter().all(|id| *id == session), "{session}: {trail}");
}

/// Nobody may be there to read that a model was not shown the image, so
/// the command fails instead of going on without it.
#[tokio::test]
async fn an_image_the_model_does_not_take_fails_the_command() {
    let dir = tempfile::tempdir().expect("a folder");
    let refused = || Round::refused(500, "image input is not supported");
    let server = MockServer::start(vec![refused(), Round::text("I see nothing.")]).await;
    configure(dir.path(), &server.provider_toml("local", "m"));
    let png = b"\x89PNG\r\n\x1a\nand so on";
    std::fs::write(dir.path().join("shot.png"), png).expect("the image is written");

    let more = ["--create", "--image", "shot.png"];
    let output = chat(dir.path(), &more, "What is this?").await;

    assert!(!output.status.success(), "{output:?}");
    let said = String::from_utf8_lossy(&output.stderr);
    assert!(said.contains("image input is not supported"), "{said}");
    assert!(output.stdout.is_empty(), "{output:?}");
    assert_eq!(server.requests().len(), 1);
}

/// The log says nothing beside it, and the answer is all there is on stdout.
#[tokio::test]
async fn who_answers_instead_is_said_in_a_line_and_so_is_that_nothing_was_sent() {
    let refuses = MockServer::start(vec![Round::refused(401, "no such key")]).await;
    let backup = MockServer::start(vec![Round::text("Here I am.")]).await;
    let dir = tempfile::tempdir().expect("a folder");
    let of = |server: &MockServer, name, model| {
        let provider = server.provider_toml(name, model);
        format!("{provider}\ncontext_window_tokens = 100000\n")
    };
    let first = of(&refuses, "first", "large");
    let chain = |last: &str| {
        format!("default_provider = \"first\"\n{first}\nfailover = [\"gemma\"]\n{last}")
    };
    configure(dir.path(), &chain(&of(&backup, "gemma", "small")));

    let output = chat(dir.path(), &["--create"], "Hello?").await;
    assert!(output.status.success(), "{output:?}");
    assert_eq!(String::from_utf8_lossy(&output.stdout), "Here I am.\n");
    let said = String::from_utf8_lossy(&output.stderr);
    let line = "'first' refused the API key; 'gemma' answers instead";
    assert_eq!(said.matches(line).count(), 1, "{said}");
    assert!(!said.contains("WARN") && !said.contains("ERROR"), "{said}");

    let gone = format!(
        "[providers.first]\ntype = \"openai\"\nmodel = \"m\"\nbase_url = \"http://{}/v1\"\n\
         context_window_tokens = 100000\n",
        RefusedAddress::hold().address()
    );
    configure(dir.path(), &gone);
    let output = chat(dir.path(), &[], "And now?").await;
    assert!(!output.status.success(), "{output:?}");
    let said = String::from_utf8_lossy(&output.stderr);
    let line = "Nothing was sent to the model, so this cost nothing.";
    assert_eq!(said.matches(line).count(), 1, "{said}");
    // What ended the command is in the log too, in the client's own words.
    assert_eq!(said.matches("ERROR").count(), 1, "{said}");
}
