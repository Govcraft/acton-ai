//! A request in the shape the Responses API takes.

use crate::config::ResponseFormat;
use crate::content::{Content, ContentPart, Image, ImageDetail};
use crate::messages::{Message, MessageRole, ToolChoice, ToolDefinition};
use serde_json::{json, Value};

/// The namespace every function tool is sent in on the plan route.
pub(super) const TOOL_NAMESPACE: &str = "tools";

/// What the model is told the namespace holds.
const TOOL_NAMESPACE_DESCRIPTION: &str = "The tools available in this session.";

/// What a tool result says when the tool returned an image and nothing else.
const IMAGE_ONLY_TOOL_RESULT: &str = "The tool returned an image. It follows in the next message.";

/// The function tools one by one, as a route with an API key takes them.
///
/// `strict` is said, because a tool that leaves it out is held to OpenAI's
/// strict rules for schemas, and a tool here may have any schema.
pub(super) fn functions_of(tools: &[ToolDefinition]) -> Value {
    tools
        .iter()
        .map(|tool| {
            json!({
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
                "strict": false,
            })
        })
        .collect()
}

/// All function tools, as the one namespace the plan route wants them in.
pub(super) fn namespace_of(tools: &[ToolDefinition]) -> Value {
    let functions: Vec<Value> = tools
        .iter()
        .map(|tool| {
            json!({
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            })
        })
        .collect();
    json!({
        "type": "namespace",
        "name": TOOL_NAMESPACE,
        "description": TOOL_NAMESPACE_DESCRIPTION,
        "tools": functions,
    })
}

pub(super) fn tool_choice(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::Any => json!("required"),
        ToolChoice::Tool(name) => json!({ "type": "function", "name": name }),
        ToolChoice::None => json!("none"),
    }
}

/// A structured-output format in the shape the Responses API takes, which
/// names the schema beside its type and not in an object of its own.
pub(super) fn text_format(format: &ResponseFormat) -> Value {
    match format {
        ResponseFormat::JsonSchema { json_schema } => json!({
            "type": "json_schema",
            "name": json_schema.name,
            "schema": json_schema.schema,
        }),
    }
}

/// A message's content as a string, or as parts when it has an image.
fn input_content(content: &Content) -> Value {
    if !content.has_images() {
        return json!(content.to_text());
    }
    Value::Array(
        content
            .parts()
            .iter()
            .filter_map(|part| match part {
                ContentPart::Text(text) if text.trim().is_empty() => None,
                ContentPart::Text(text) => Some(json!({ "type": "input_text", "text": text })),
                ContentPart::Image(image) => Some(input_image(image)),
            })
            .collect(),
    )
}

fn input_image(image: &Image) -> Value {
    let mut part = json!({ "type": "input_image", "image_url": image.to_url() });
    if let Some(detail) = image.detail.map(ImageDetail::as_str) {
        part["detail"] = json!(detail);
    }
    part
}

/// Sends the images a round's tools returned as one user message.
fn flush_tool_images(input: &mut Vec<Value>, images: &mut Vec<Value>) {
    if !images.is_empty() {
        input.push(json!({ "role": "user", "content": std::mem::take(images) }));
    }
}

/// Turns a history into the `instructions` and `input` of a request.
///
/// The system messages a history opens with become the instructions. One
/// that comes later is sent as a developer message where it stands, since
/// this route refuses a system item.
///
/// A tool's result is text here. An image a tool returned is sent in a
/// user message after the last result of its round, where the model sees
/// it before it answers.
///
/// `origin` is the provider whose reasoning may be handed back, and
/// `namespace` the one its tools are sent in, if any.
pub(super) fn convert_messages(
    messages: &[Message],
    origin: &str,
    namespace: Option<&str>,
) -> (Option<String>, Vec<Value>) {
    let history = crate::sanitize::sanitize_history(messages);
    let opening = history
        .iter()
        .take_while(|message| message.role == MessageRole::System)
        .count();
    let instructions: Vec<_> = history[..opening]
        .iter()
        .map(|message| message.text().into_owned())
        .filter(|text| !text.trim().is_empty())
        .collect();
    let instructions = (!instructions.is_empty()).then(|| instructions.join("\n\n"));

    let mut input = Vec::with_capacity(history.len());
    let mut tool_images = Vec::new();
    for message in &history[opening..] {
        if message.role != MessageRole::Tool {
            flush_tool_images(&mut input, &mut tool_images);
        }
        match message.role {
            MessageRole::System => {
                input.push(json!({ "role": "developer", "content": message.text() }));
            }
            MessageRole::User => {
                input.push(json!({ "role": "user", "content": input_content(&message.content) }));
            }
            MessageRole::Assistant => {
                // The reasoning this route returned with the reply goes
                // back first, where it stood in the output: before the
                // text and the calls it led to. Another provider's is not
                // sent here.
                if let Some(state) = message
                    .reasoning_state
                    .as_ref()
                    .filter(|state| state.provider == origin)
                {
                    input.extend(state.items.iter().cloned());
                }
                if !message.content.is_empty() {
                    input.push(json!({ "role": "assistant", "content": message.text() }));
                }
                for call in message.tool_calls.iter().flatten() {
                    let mut item = json!({
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.name,
                        "arguments": call.arguments.to_string(),
                    });
                    if let Some(namespace) = namespace {
                        item["namespace"] = json!(namespace);
                    }
                    input.push(item);
                }
            }
            MessageRole::Tool => {
                let call_id = message.tool_call_id.as_deref().unwrap_or_default();
                let mut images = message.content.images().peekable();
                if images.peek().is_some() {
                    tool_images.push(json!({
                        "type": "input_text",
                        "text": format!("Image returned by tool call {call_id}:"),
                    }));
                    tool_images.extend(images.map(input_image));
                }
                let text = message.text();
                input.push(json!({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": if text.trim().is_empty() { IMAGE_ONLY_TOOL_RESULT } else { &*text },
                }));
            }
        }
    }
    flush_tool_images(&mut input, &mut tool_images);
    (instructions, input)
}
