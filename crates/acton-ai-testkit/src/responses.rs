//! The scripted rounds in the shape of OpenAI's Responses API.

use crate::{Round, ScriptedToolCall};
use serde_json::{json, Value};

/// Fields of Chat Completions that a Responses request has no place for.
/// OpenAI refuses a request that carries one, and so does the server.
const CHAT_COMPLETIONS_ONLY: &[&str] = &[
    "frequency_penalty",
    "logit_bias",
    "logprobs",
    "max_completion_tokens",
    "max_tokens",
    "messages",
    "n",
    "presence_penalty",
    "reasoning_effort",
    "response_format",
    "seed",
    "stop",
];

/// The error OpenAI answers a request with that carries a field the API
/// does not have.
pub(crate) fn objection(body: &Value) -> Option<Value> {
    let field = CHAT_COMPLETIONS_ONLY
        .iter()
        .find(|field| body.get(**field).is_some())?;
    Some(json!({"error": {
        "message": format!("Unknown parameter: '{field}'."),
        "type": "invalid_request_error",
        "param": field,
        "code": "unknown_parameter",
    }}))
}

impl ScriptedToolCall {
    fn item(&self) -> Value {
        json!({
            "type": "function_call",
            "id": format!("fc_{}", self.id),
            "call_id": self.id,
            "name": self.name,
            "arguments": self.arguments,
        })
    }
}

impl Round {
    /// The round as one response object.
    pub(crate) fn to_response(&self) -> Value {
        let mut output = Vec::new();
        if let Some((text, _)) = &self.reasoning {
            output.push(json!({
                "type": "reasoning",
                "id": "rs_mock",
                "summary": [{"type": "summary_text", "text": text}],
                // Sealed, as it is for a client that has nothing stored.
                "encrypted_content": "sealed-by-the-mock-server",
            }));
        }
        if let Some(text) = self.whole_text() {
            output.push(json!({
                "type": "message",
                "id": "msg_mock",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }));
        }
        output.extend(self.tool_calls.iter().map(ScriptedToolCall::item));

        let cut_off = self.finish_reason() == "length";
        json!({
            "id": "resp_mock",
            "object": "response",
            "status": if cut_off { "incomplete" } else { "completed" },
            "incomplete_details": cut_off.then(|| json!({"reason": "max_output_tokens"})),
            "output": output,
            "usage": self.usage.map(|usage| json!({
                "input_tokens": usage.prompt_tokens,
                "input_tokens_details": {"cached_tokens": usage.cached_tokens},
                "output_tokens": usage.completion_tokens,
                "output_tokens_details": {
                    "reasoning_tokens": self.reasoning.as_ref().map_or(0, |(_, tokens)| *tokens),
                },
                "total_tokens": usage.prompt_tokens + usage.completion_tokens,
            })),
        })
    }

    /// The round as the events of a stream, in the order they go out.
    pub(crate) fn response_events(&self) -> Vec<String> {
        let mut events = vec![json!({
            "type": "response.created",
            "response": {"id": "resp_mock", "status": "in_progress"},
        })];
        let response = self.to_response();
        let reasoning = self.reasoning.iter().map(
            |(text, _)| json!({"type": "response.reasoning_summary_text.delta", "delta": text}),
        );
        events.extend(reasoning);
        events.extend(
            self.text
                .iter()
                .map(|piece| json!({"type": "response.output_text.delta", "delta": piece})),
        );
        if let Some(message) = &self.mid_stream_error {
            events.push(json!({
                "type": "response.failed",
                "response": {
                    "id": "resp_mock",
                    "status": "failed",
                    "error": {"code": "server_error", "message": message},
                },
            }));
        } else if !self.breaks_off {
            events.extend(
                response["output"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|item| json!({"type": "response.output_item.done", "item": item})),
            );
            let kind = format!(
                "response.{}",
                response["status"].as_str().unwrap_or_default()
            );
            events.push(json!({"type": kind, "response": response}));
        }
        events
            .iter()
            .map(|event| {
                let kind = event["type"].as_str().unwrap_or_default();
                format!("event: {kind}\ndata: {event}\n\n")
            })
            .collect()
    }
}
