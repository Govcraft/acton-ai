//! A reply, read from the stream it arrives in or from its one JSON body.

use super::failure::in_band_failure;
use crate::client::LLMStreamEvent;
use crate::error::{BrokenCall, LLMError};
use crate::messages::{ReasoningState, StopReason, ToolCall, Usage};
use serde::Deserialize;
use serde_json::{Map, Value};

/// Usage as the Responses API reports it.
#[derive(Debug, Default, Deserialize)]
struct ResponsesUsage {
    #[serde(default)]
    input_tokens: u64,
    #[serde(default)]
    output_tokens: u64,
    #[serde(default)]
    input_tokens_details: Option<InputDetails>,
    #[serde(default)]
    output_tokens_details: Option<OutputDetails>,
}

#[derive(Debug, Default, Deserialize)]
struct InputDetails {
    #[serde(default)]
    cached_tokens: u64,
}

#[derive(Debug, Default, Deserialize)]
struct OutputDetails {
    #[serde(default)]
    reasoning_tokens: u64,
}

impl ResponsesUsage {
    /// `input_tokens` counts cached tokens here, so they are taken out to
    /// mean what [`Usage::input_tokens`] means for every provider.
    fn to_usage(&self) -> Usage {
        let cache_read = self
            .input_tokens_details
            .as_ref()
            .map_or(0, |details| details.cached_tokens);
        Usage {
            input_tokens: self.input_tokens.saturating_sub(cache_read),
            output_tokens: self.output_tokens,
            reasoning_tokens: self
                .output_tokens_details
                .as_ref()
                .map_or(0, |details| details.reasoning_tokens),
            cache_read_tokens: cache_read,
            cache_creation_tokens: 0,
        }
    }
}

fn usage_of(response: &Value) -> Usage {
    response
        .get("usage")
        .and_then(|usage| ResponsesUsage::deserialize(usage).ok())
        .unwrap_or_default()
        .to_usage()
}

/// One reply as it streams in: what has been seen, and whether it is over.
#[derive(Debug)]
pub(super) struct Reply {
    /// The provider the reply's reasoning is marked with.
    origin: String,
    started: bool,
    called_a_tool: bool,
    /// The reasoning items of the reply, kept to be handed back.
    reasoning: Vec<Value>,
    /// A call that did not parse. The end of the response says whether the
    /// token limit was the reason.
    broken: Option<BrokenCall>,
    /// A terminal event arrived. Nothing after it is read.
    pub(super) over: bool,
}

pub(super) type Event = Result<LLMStreamEvent, LLMError>;

impl Reply {
    pub(super) fn new(origin: &str) -> Self {
        Self {
            origin: origin.to_owned(),
            started: false,
            called_a_tool: false,
            reasoning: Vec::new(),
            broken: None,
            over: false,
        }
    }

    /// What one line of the stream means. Lines that are not `data:` say
    /// nothing this client needs: the event's name is also in its data.
    pub(super) fn read_line(&mut self, line: &str) -> Vec<Event> {
        let Some(data) = line.strip_prefix("data:").map(str::trim) else {
            return Vec::new();
        };
        if self.over || data.is_empty() || data == "[DONE]" {
            return Vec::new();
        }
        match serde_json::from_str::<Value>(data) {
            Ok(event) => self.read(&event),
            Err(e) => vec![Err(LLMError::parse_error(format!(
                "failed to parse a stream event: {e}"
            )))],
        }
    }

    fn read(&mut self, event: &Value) -> Vec<Event> {
        let kind = event
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let response = event.get("response").unwrap_or(&Value::Null);
        let delta = || {
            event
                .get("delta")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
                .map(str::to_owned)
        };
        match kind {
            "response.created" | "response.in_progress" if !self.started => {
                self.started = true;
                let id = response
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                vec![Ok(LLMStreamEvent::Start { id: id.to_owned() })]
            }
            // A refusal is the model's answer, in its own channel. Shown as
            // the answer, so that a refused request is not an empty reply.
            "response.output_text.delta" | "response.refusal.delta" => delta()
                .map(|text| Ok(LLMStreamEvent::Token { text }))
                .into_iter()
                .collect(),
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => delta()
                .map(|text| Ok(LLMStreamEvent::Reasoning { text }))
                .into_iter()
                .collect(),
            "response.output_item.done" => {
                self.read_item(event.get("item").unwrap_or(&Value::Null))
            }
            "response.completed" => self.ended("completed", response),
            "response.incomplete" => self.ended("incomplete", response),
            "response.failed" => self.ended("failed", response),
            "error" => {
                self.over = true;
                vec![Err(in_band_failure(Some(event)))]
            }
            _ => Vec::new(),
        }
    }

    /// What the end of a response means. `status` is how it ended, and
    /// `response` the whole of it.
    fn ended(&mut self, status: &str, response: &Value) -> Vec<Event> {
        self.over = true;
        let reason = response
            .pointer("/incomplete_details/reason")
            .and_then(Value::as_str)
            .unwrap_or("no reason given");
        let reached_limit = status == "incomplete" && reason == "max_output_tokens";
        // A response that failed has a reason of its own.
        let broken = self.broken.take().filter(|_| status != "failed");
        if let Some(broken) = broken {
            return vec![Err(broken.error(reached_limit, usage_of(response)))];
        }
        match status {
            "completed" => {
                let stop_reason = if self.called_a_tool {
                    StopReason::ToolUse
                } else {
                    StopReason::EndTurn
                };
                let mut events = Vec::with_capacity(2);
                // Only with calls is there a next request of the turn to
                // hand the reasoning back on.
                let items = std::mem::take(&mut self.reasoning);
                if self.called_a_tool && !items.is_empty() {
                    events.push(Ok(LLMStreamEvent::ReasoningState {
                        state: ReasoningState::new(&self.origin, items),
                    }));
                }
                events.push(Ok(LLMStreamEvent::End {
                    stop_reason,
                    usage: usage_of(response),
                }));
                events
            }
            "incomplete" => {
                if reached_limit {
                    vec![Ok(LLMStreamEvent::End {
                        stop_reason: StopReason::MaxTokens,
                        usage: usage_of(response),
                    })]
                } else {
                    vec![Err(LLMError::stream_error(format!(
                        "the reply was left incomplete: {reason}"
                    )))]
                }
            }
            "failed" => {
                vec![Err(in_band_failure(response.get("error")))]
            }
            other => vec![Err(LLMError::parse_error(format!(
                "the response has no end this client knows: `{other}`"
            )))],
        }
    }

    /// Reads a reply that was not streamed: the response as one object, with
    /// everything the stream would have said of it.
    pub(super) fn read_whole(&mut self, response: &Value) -> Vec<Event> {
        let text = |value: &Value, name: &str| {
            value
                .get(name)
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
                .map(str::to_owned)
        };
        let list = |value: &Value, name: &str| {
            value
                .get(name)
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default()
        };
        let mut events = vec![Ok(LLMStreamEvent::Start {
            id: text(response, "id").unwrap_or_default(),
        })];
        for item in list(response, "output") {
            // A refusal is the model's answer, as it is in a stream.
            events.extend(
                list(&item, "content")
                    .iter()
                    .filter(|_| item["type"] == "message")
                    .filter_map(|part| text(part, "text").or_else(|| text(part, "refusal")))
                    .map(|text| Ok(LLMStreamEvent::Token { text })),
            );
            events.extend(
                list(&item, "summary")
                    .iter()
                    .filter_map(|part| text(part, "text"))
                    .map(|text| Ok(LLMStreamEvent::Reasoning { text })),
            );
            events.extend(self.read_item(&item));
        }
        let status = text(response, "status").unwrap_or_default();
        events.extend(self.ended(&status, response));
        events
    }

    /// A finished output item. Only a function call matters here: text
    /// already arrived as deltas.
    fn read_item(&mut self, item: &Value) -> Vec<Event> {
        let kind = item.get("type").and_then(Value::as_str);
        if kind == Some("reasoning") {
            // With `store` false the item carries its reasoning in a form
            // only the API reads, and takes it back as it is. One without
            // that has nothing to hand back, and its id means nothing to a
            // route that stores no response.
            if item
                .get("encrypted_content")
                .and_then(Value::as_str)
                .is_some_and(|content| !content.is_empty())
            {
                self.reasoning.push(item.clone());
            }
            return Vec::new();
        }
        if kind != Some("function_call") {
            return Vec::new();
        }
        let field = |name: &str| item.get(name).and_then(Value::as_str).unwrap_or_default();
        let name = field("name");
        let raw = field("arguments");
        let arguments = if raw.trim().is_empty() {
            Ok(Value::Object(Map::new()))
        } else {
            serde_json::from_str(raw)
        };
        let arguments = match arguments {
            Ok(arguments) => arguments,
            Err(why) => {
                self.broken
                    .get_or_insert_with(|| BrokenCall::new(name, raw, why));
                return Vec::new();
            }
        };
        self.called_a_tool = true;
        vec![Ok(LLMStreamEvent::ToolCall {
            tool_call: ToolCall {
                id: field("call_id").to_owned(),
                name: name.to_owned(),
                arguments,
            },
        })]
    }

    /// What to say when the stream ended. A reply counts only once
    /// `response.completed` has arrived.
    pub(super) fn at_end(&mut self) -> Option<Event> {
        if self.over {
            return None;
        }
        self.over = true;
        if let Some(broken) = self.broken.take() {
            return Some(Err(broken.error(false, Usage::default())));
        }
        Some(Err(LLMError::stream_error(
            "the stream ended before the reply was complete",
        )))
    }
}
