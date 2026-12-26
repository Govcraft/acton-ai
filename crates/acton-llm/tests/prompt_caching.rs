#![cfg(feature = "transport")]

//! What the Anthropic client asks to have cached.

use acton_llm::{
    build_client, ClientRequest, LLMError, Message, ProviderConfig, SamplingParams, ToolCall,
    ToolDefinition,
};
use axum::{routing::post, Json, Router};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::mpsc;

/// What `config` sends for `messages`, as the server received it.
async fn sent(
    config: ProviderConfig,
    messages: &[Message],
    tools: Option<&[ToolDefinition]>,
    sampling: Option<&SamplingParams>,
) -> Result<Value, LLMError> {
    let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", socket.local_addr().unwrap());
    let (tx, mut bodies) = mpsc::channel(1);
    let router = Router::new().route(
        "/v1/messages",
        post(move |Json(body): Json<Value>| {
            let tx = tx.clone();
            async move {
                tx.send(body).await.unwrap();
                Json(json!({
                    "id": "msg_1",
                    "model": "claude",
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "Done."}],
                    "usage": {"input_tokens": 1, "output_tokens": 2}
                }))
            }
        }),
    );
    let server = tokio::spawn(async move {
        axum::serve(socket, router).await.unwrap();
    });
    let client = build_client(&config.with_base_url(base))?;
    let mut request = ClientRequest::new(messages);
    request.tools = tools;
    request.sampling = sampling;
    client.send_request(request).await?;
    server.abort();
    Ok(bodies.recv().await.unwrap())
}

fn claude() -> ProviderConfig {
    ProviderConfig::anthropic("key")
}

fn tools() -> Vec<ToolDefinition> {
    ["glob", "read_file"]
        .map(|name| ToolDefinition {
            name: name.to_string(),
            description: format!("Runs {name}."),
            input_schema: json!({"type": "object"}),
            idempotent: false,
            parallel: false,
        })
        .to_vec()
}

/// A question that was answered, and a second one in its first tool round.
fn second_turn() -> Vec<Message> {
    let call = |id: &str| ToolCall {
        id: id.to_string(),
        name: "glob".to_string(),
        arguments: json!({}),
    };
    vec![
        Message::system("Be brief."),
        Message::user("First question."),
        Message::assistant("First answer."),
        Message::user("Second question."),
        Message::assistant_with_tools("", vec![call("a"), call("b")]),
        Message::tool("a", "one"),
        Message::tool("b", "two"),
    ]
}

/// Every place in `value` that carries a mark, as a path.
fn marks(value: &Value) -> Vec<String> {
    fn walk(value: &Value, path: &str, found: &mut Vec<String>) {
        match value {
            Value::Object(fields) => {
                if let Some(mark) = fields.get("cache_control") {
                    assert_eq!(*mark, json!({"type": "ephemeral"}), "at {path}");
                    found.push(path.to_string());
                }
                for (key, inner) in fields {
                    walk(inner, &format!("{path}/{key}"), found);
                }
            }
            Value::Array(items) => {
                for (index, inner) in items.iter().enumerate() {
                    walk(inner, &format!("{path}/{index}"), found);
                }
            }
            _ => {}
        }
    }
    let mut found = Vec::new();
    walk(value, "", &mut found);
    found.sort();
    found
}

#[tokio::test]
async fn a_turn_with_tools_marks_the_tools_the_system_prompt_and_the_history(
) -> Result<(), LLMError> {
    let body = sent(claude(), &second_turn(), Some(&tools()), None).await?;

    assert_eq!(
        marks(&body),
        [
            // The question this turn began with.
            "/messages/2/content/0",
            // The end of the request: the last of two tool results.
            "/messages/4/content/1",
            "/system/0",
            "/tools/1",
        ]
    );
    assert_eq!(body["system"][0]["text"], "Be brief.");
    assert_eq!(
        body["messages"][2]["content"][0]["text"],
        "Second question."
    );
    Ok(())
}

#[tokio::test]
async fn a_new_question_also_marks_the_one_before_it() -> Result<(), LLMError> {
    let messages = &second_turn()[..4];
    let body = sent(claude(), messages, None, None).await?;

    assert_eq!(
        marks(&body),
        [
            "/messages/0/content/0",
            "/messages/2/content/0",
            "/system/0"
        ]
    );
    Ok(())
}

#[tokio::test]
async fn a_request_that_is_likely_sent_once_does_not_pay_for_a_write() -> Result<(), LLMError> {
    let messages = &second_turn()[..2];
    let body = sent(claude(), messages, None, None).await?;

    assert_eq!(marks(&body), ["/system/0"]);
    assert_eq!(body["messages"][0]["content"], "First question.");
    Ok(())
}

#[tokio::test]
async fn caching_turned_off_sends_the_request_as_it_was() -> Result<(), LLMError> {
    let config = claude().without_prompt_caching();
    let body = sent(config, &second_turn(), Some(&tools()), None).await?;

    assert!(marks(&body).is_empty(), "{body:#}");
    assert_eq!(body["system"], "Be brief.");
    assert_eq!(body["messages"][0]["content"], "First question.");
    Ok(())
}

#[tokio::test]
async fn a_callers_own_cache_control_is_the_only_one() -> Result<(), LLMError> {
    let own = json!({"cache_control": {"type": "ephemeral"}});
    let sampling = SamplingParams::new().with_extra_body(own)?;
    let body = sent(claude(), &second_turn(), Some(&tools()), Some(&sampling)).await?;

    // The top of the request, and nowhere below it.
    assert_eq!(marks(&body), [""]);
    Ok(())
}

#[tokio::test]
async fn a_blank_system_prompt_is_not_marked() -> Result<(), LLMError> {
    // The service refuses a mark on an empty text block.
    let messages = [
        Message::system("  "),
        Message::user("Hello."),
        Message::assistant("Hi."),
        Message::user("Bye."),
    ];
    let body = sent(claude(), &messages, None, None).await?;

    assert_eq!(
        marks(&body),
        ["/messages/0/content/0", "/messages/2/content/0"]
    );
    Ok(())
}
