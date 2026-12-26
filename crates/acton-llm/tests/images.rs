#![cfg(feature = "transport")]

//! What each client puts on the wire for a message that carries an image.

use acton_llm::{
    build_client, ClientRequest, Content, Image, ImageDetail, LLMError, LLMErrorKind, Message,
    ProviderConfig, ToolCall,
};
use axum::{routing::post, Json, Router};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::mpsc;

const PNG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
const PNG_BASE64: &str = "iVBORw0KGgo=";

/// A server that answers both wire formats and hands back each request body.
async fn capture() -> (String, mpsc::Receiver<Value>, tokio::task::JoinHandle<()>) {
    let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", socket.local_addr().unwrap());
    let (tx, rx) = mpsc::channel(4);
    let openai_tx = tx.clone();
    let router = Router::new()
        .route(
            "/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let tx = openai_tx.clone();
                async move {
                    tx.send(body).await.unwrap();
                    Json(json!({
                        "id": "completion",
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "A chart."},
                            "finish_reason": "stop"
                        }]
                    }))
                }
            }),
        )
        .route(
            "/v1/messages",
            post(move |Json(body): Json<Value>| {
                let tx = tx.clone();
                async move {
                    tx.send(body).await.unwrap();
                    Json(json!({
                        "id": "msg_1",
                        "model": "claude",
                        "stop_reason": "end_turn",
                        "content": [{"type": "text", "text": "A chart."}],
                        "usage": {"input_tokens": 1, "output_tokens": 2}
                    }))
                }
            }),
        );
    let server = tokio::spawn(async move {
        axum::serve(socket, router).await.unwrap();
    });
    (base, rx, server)
}

/// Without cache marks, which would only be in the way here.
fn claude(base: &str) -> ProviderConfig {
    ProviderConfig::anthropic("key")
        .with_base_url(base)
        .without_prompt_caching()
}

fn question() -> Vec<Message> {
    vec![
        Message::system("Be brief."),
        Message::user(
            Content::new()
                .image(Image::from_bytes("image/png", &PNG).with_detail(ImageDetail::Low))
                .image(Image::from_url("https://example.com/b.jpg"))
                .text("Which is larger?"),
        ),
    ]
}

fn screenshot_round() -> Vec<Message> {
    vec![
        Message::user("Take a screenshot."),
        Message::assistant_with_tools(
            "",
            vec![
                ToolCall {
                    id: "tc_1".to_string(),
                    name: "screenshot".to_string(),
                    arguments: json!({}),
                },
                ToolCall {
                    id: "tc_2".to_string(),
                    name: "title".to_string(),
                    arguments: json!({}),
                },
            ],
        ),
        Message::tool("tc_1", Image::from_bytes("image/png", &PNG)),
        Message::tool("tc_2", "Home"),
    ]
}

#[tokio::test]
async fn anthropic_sends_images_as_blocks_in_order() -> Result<(), LLMError> {
    let (base, mut bodies, server) = capture().await;
    let client = build_client(&claude(&base))?;

    let reply = client.send_request(ClientRequest::new(&question())).await?;
    let body = bodies.recv().await.unwrap();
    server.abort();

    assert_eq!(reply.content, "A chart.");
    assert_eq!(body["system"], "Be brief.");
    assert_eq!(
        body["messages"],
        json!([{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": PNG_BASE64},
                },
                {"type": "image", "source": {"type": "url", "url": "https://example.com/b.jpg"}},
                {"type": "text", "text": "Which is larger?"},
            ],
        }])
    );
    Ok(())
}

#[tokio::test]
async fn anthropic_keeps_a_tool_image_inside_its_result() -> Result<(), LLMError> {
    let (base, mut bodies, server) = capture().await;
    let client = build_client(&claude(&base))?;

    client
        .send_request(ClientRequest::new(&screenshot_round()))
        .await?;
    let body = bodies.recv().await.unwrap();
    server.abort();

    assert_eq!(body["messages"][0]["content"], "Take a screenshot.");
    assert_eq!(
        body["messages"][2],
        json!({
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "tc_1",
                    "content": [{
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": PNG_BASE64},
                    }],
                },
                {"type": "tool_result", "tool_use_id": "tc_2", "content": "Home"},
            ],
        })
    );
    Ok(())
}

#[tokio::test]
async fn openai_sends_images_as_image_url_parts_and_text_as_a_string() -> Result<(), LLMError> {
    let (base, mut bodies, server) = capture().await;
    let config = ProviderConfig::openai_compatible(format!("{base}/v1"), "local");
    let client = build_client(&config)?;

    for stream in [false, true] {
        let messages = question();
        let request = ClientRequest::new(&messages);
        if stream {
            // The capture server does not stream. The request is what matters.
            drop(client.send_streaming_request(request).await?);
        } else {
            client.send_request(request).await?;
        }
        let body = bodies.recv().await.unwrap();

        assert_eq!(
            body["messages"],
            json!([
                {"role": "system", "content": "Be brief."},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": format!("data:image/png;base64,{PNG_BASE64}"),
                                "detail": "low",
                            },
                        },
                        {"type": "image_url", "image_url": {"url": "https://example.com/b.jpg"}},
                        {"type": "text", "text": "Which is larger?"},
                    ],
                },
            ])
        );
    }
    server.abort();
    Ok(())
}

#[tokio::test]
async fn openai_moves_a_tool_image_to_a_user_message_after_the_results() -> Result<(), LLMError> {
    let (base, mut bodies, server) = capture().await;
    let config = ProviderConfig::openai_compatible(format!("{base}/v1"), "local");
    let client = build_client(&config)?;

    client
        .send_request(ClientRequest::new(&screenshot_round()))
        .await?;
    let body = bodies.recv().await.unwrap();
    server.abort();

    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 5);
    assert_eq!(
        messages[2],
        json!({
            "role": "tool",
            "tool_call_id": "tc_1",
            "content": "The tool returned an image. It follows in the next message.",
        })
    );
    // Both results first: nothing may come between a round's tool messages.
    assert_eq!(
        messages[3],
        json!({"role": "tool", "tool_call_id": "tc_2", "content": "Home"})
    );
    assert_eq!(
        messages[4],
        json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Image returned by tool call tc_1:"},
                {
                    "type": "image_url",
                    "image_url": {"url": format!("data:image/png;base64,{PNG_BASE64}")},
                },
            ],
        })
    );
    Ok(())
}

#[tokio::test]
async fn an_image_no_provider_takes_is_refused_before_anything_is_sent() -> Result<(), LLMError> {
    let (base, mut bodies, server) = capture().await;
    let unsupported = [Message::user(Image::from_bytes("image/tiff", &[1, 2, 3]))];
    let misplaced = [
        Message::system(Content::from("Look.").image(Image::from_bytes("image/png", &PNG))),
        Message::user("Hello"),
    ];

    for config in [
        claude(&base),
        ProviderConfig::openai_compatible(format!("{base}/v1"), "local"),
    ] {
        let client = build_client(&config)?;
        for messages in [&unsupported[..], &misplaced[..]] {
            for stream in [false, true] {
                let request = ClientRequest::new(messages);
                let error = if stream {
                    client.send_streaming_request(request).await.err()
                } else {
                    client.send_request(request).await.err()
                }
                .expect("the request must be refused");
                assert!(
                    matches!(error.kind, LLMErrorKind::InvalidRequest { .. }),
                    "{error}"
                );
            }
        }
    }
    server.abort();
    assert!(bodies.try_recv().is_err(), "nothing may reach the server");
    Ok(())
}
