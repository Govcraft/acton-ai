//! An answer Claude has to give in a fixed form.
//!
//! [`ToolChoice::Tool`] and [`ToolChoice::Any`] promise the caller a tool
//! call. The newest models refuse a request that forces one, whatever else
//! is in it:
//! [forcing tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools#forcing-tool-use).
//! What they have in its place is
//! [structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs):
//! the reply is JSON that is held to a schema.
//!
//! So on those models the arguments of the call are asked for as the reply
//! itself, and the reply is handed on as the call. Whoever sent the request
//! reads the same thing from every model.

use super::{schema, ApiToolChoice, MessagesResponse, ResponseContentBlock, StreamEvent};
use crate::claude::{claude_name, ClaudeName};
use crate::config::{JsonSchemaFormat, ResponseFormat};
use crate::error::{LLMError, LLMErrorKind};
use crate::messages::{ToolCall, ToolChoice, ToolDefinition};
use futures::StreamExt;
use mti::prelude::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// The stop reason of a reply that could not be made to fit its schema. The
/// service says to
/// [discard it](https://platform.claude.com/docs/en/build-with-claude/structured-outputs/troubleshooting#schema-enforcement-failed)
/// and to run none of its calls.
pub(super) const SCHEMA_ENFORCEMENT_FAILED: &str = "schema_enforcement_failed";

/// Whether `error` is the service's refusal of a schema that has an accepted
/// form and is still
/// [too complex](https://platform.claude.com/docs/en/build-with-claude/structured-outputs/troubleshooting#the-schema-is-too-complex)
/// for it. Its limits depend on the whole request, so only it can tell.
pub(super) fn too_complex(error: &LLMError) -> bool {
    matches!(
        &error.kind,
        LLMErrorKind::InvalidRequest { reason }
            if reason.contains("Schema is too complex for compilation")
    )
}

/// The one field of a reply that chooses between tools.
const CALL: &str = "call";

/// Whether the service refuses a request that forces `model` to call a tool.
///
/// A model newer than those documented is taken to be like the newest.
fn refuses_a_forced_call(model: &str) -> bool {
    match claude_name(model) {
        ClaudeName::Version("fable" | "mythos", version) => version >= (5, 1),
        ClaudeName::Version("opus" | "sonnet", version) => version >= (5, 5),
        ClaudeName::Version(_, version) => version > (5, 5),
        ClaudeName::Unknown | ClaudeName::Old | ClaudeName::MythosPreview => false,
    }
}

/// Whether `model` can hold its reply to a schema. For a name that says
/// nothing of a version the service decides.
fn holds_to_a_schema(model: &str) -> bool {
    match claude_name(model) {
        ClaudeName::Unknown | ClaudeName::MythosPreview => true,
        ClaudeName::Old => false,
        ClaudeName::Version("sonnet", version) => version >= (4, 6),
        ClaudeName::Version(_, version) => version >= (4, 5),
    }
}

/// How a reply is read as a tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Answer {
    /// It is the arguments of this tool.
    Arguments(String),
    /// It names one of these tools beside the arguments.
    Choice(Vec<String>),
}

/// What a request asks of the form of its reply.
#[derive(Debug)]
pub(super) struct Form {
    pub(super) tool_choice: Option<ApiToolChoice>,
    /// The schema for `output_config.format`.
    pub(super) schema: Option<Value>,
    /// Set when the reply stands for a tool call.
    pub(super) answer: Option<Answer>,
}

impl Form {
    pub(super) fn of(
        model: &str,
        tools: &[ToolDefinition],
        choice: Option<&ToolChoice>,
        format: Option<&ResponseFormat>,
    ) -> Self {
        let forced = match choice {
            Some(ToolChoice::Tool(name)) => tools.iter().find(|tool| tool.name == *name),
            Some(ToolChoice::Any) => tools.first(),
            Some(ToolChoice::Auto | ToolChoice::None) | None => None,
        };
        if let Some(tool) = forced.filter(|_| refuses_a_forced_call(model)) {
            let offered = match choice {
                Some(ToolChoice::Any) => tools,
                _ => std::slice::from_ref(tool),
            };
            return match asked_as_the_reply(offered) {
                // The tools stay in the request, where the conversation
                // and Claude's earlier thinking need them, but the reply is
                // to be the answer and no call.
                Some((schema, answer)) => Self {
                    tool_choice: Some(ApiToolChoice::None),
                    schema: Some(schema),
                    answer: Some(answer),
                },
                None => Self::left_to_claude(),
            };
        }
        let ResponseFormat::JsonSchema {
            json_schema: JsonSchemaFormat { schema, .. },
        } = match format.filter(|_| holds_to_a_schema(model)) {
            Some(format) => format,
            None => {
                return Self {
                    tool_choice: choice.map(ApiToolChoice::from),
                    schema: None,
                    answer: None,
                }
            }
        };
        // A schema without an accepted form goes as it is: the service says
        // what is wrong with it, and only the caller can change it.
        Self {
            tool_choice: choice.map(ApiToolChoice::from),
            schema: Some(schema::accepted(schema).unwrap_or_else(|| schema.clone())),
            answer: None,
        }
    }

    /// The most that is left of a forced call when there is no schema to
    /// ask for it with: the tools are offered and Claude decides.
    pub(super) const fn left_to_claude() -> Self {
        Self {
            tool_choice: Some(ApiToolChoice::Auto),
            schema: None,
            answer: None,
        }
    }

    /// Puts the schema into `output_config`, the caller's own included.
    ///
    /// A format the caller wrote there stays, but not in place of a tool
    /// call: the reply is then read as that call.
    pub(super) fn put_into(&self, output_config: &mut Option<Value>) {
        let Some(schema) = &self.schema else {
            return;
        };
        let format = json!({ "type": "json_schema", "schema": schema });
        match output_config {
            Some(Value::Object(theirs)) if self.answer.is_some() => {
                theirs.insert("format".to_string(), format);
            }
            Some(Value::Object(theirs)) => {
                theirs.entry("format").or_insert(format);
            }
            Some(_) => {}
            None => *output_config = Some(json!({ "format": format })),
        }
    }
}

/// The schema of a reply that stands for a call to one of `tools`.
fn asked_as_the_reply(tools: &[ToolDefinition]) -> Option<(Value, Answer)> {
    if let [tool] = tools {
        let schema = schema::accepted(&tool.input_schema)?;
        return Some((schema, Answer::Arguments(tool.name.clone())));
    }
    let branches: Option<Vec<Value>> = tools
        .iter()
        .map(|tool| {
            Some(json!({
                "type": "object",
                "description": tool.description,
                "properties": {
                    "name": { "type": "string", "enum": [tool.name] },
                    "arguments": schema::accepted(&tool.input_schema)?,
                },
                "required": ["name", "arguments"],
                "additionalProperties": false,
            }))
        })
        .collect();
    let schema = json!({
        "type": "object",
        "properties": { CALL: { "anyOf": branches? } },
        "required": [CALL],
        "additionalProperties": false,
    });
    let names = tools.iter().map(|tool| tool.name.clone()).collect();
    Some((schema, Answer::Choice(names)))
}

impl Answer {
    /// The call `text` stands for. `None` when it is no answer: Claude can
    /// decline in words, and a reply can end before it is whole.
    fn call(&self, text: &str) -> Option<ToolCall> {
        let mut reply: Value = serde_json::from_str(text).ok()?;
        let (name, arguments) = match self {
            Self::Arguments(name) => (name, reply),
            Self::Choice(names) => {
                let mut call = reply.get_mut(CALL)?.take();
                let said = call.get("name")?.as_str()?;
                // Some models keep a value of a list only up to its case.
                let name = names
                    .iter()
                    .find(|name| *name == said)
                    .or_else(|| names.iter().find(|name| name.eq_ignore_ascii_case(said)))?;
                (name, call.get_mut("arguments")?.take())
            }
        };
        arguments.is_object().then(|| ToolCall {
            id: "call".create_type_id::<V7>().to_string(),
            name: name.clone(),
            arguments,
        })
    }

    /// Reads a whole reply as the call it stands for. Text before the last
    /// block is what Claude said on the way.
    pub(super) fn read(&self, response: &mut MessagesResponse) {
        let last = response.content.iter_mut().rev().find_map(|block| {
            let ResponseContentBlock::Text { text } = block else {
                return None;
            };
            let call = self.call(text);
            Some((block, call))
        });
        if let Some((block, Some(call))) = last {
            *block = ResponseContentBlock::ToolUse {
                id: call.id,
                name: call.name,
                input: call.arguments,
            };
            called(&mut response.stop_reason);
        }
    }
}

/// A reply that ended with its answer ended with a call.
fn called(stop_reason: &mut Option<String>) {
    if stop_reason.as_deref() == Some("end_turn") {
        *stop_reason = Some("tool_use".to_string());
    }
}

/// Reads a reply that is still being written as the call it stands for.
///
/// Its text is held back until the reply is over, since only then it is
/// known to be the answer. It comes just before the end, as a call, or as
/// text when it is none.
pub(super) fn read_stream(
    answer: Option<Answer>,
    stream: impl futures::Stream<Item = Result<StreamEvent, LLMError>>,
) -> impl futures::Stream<Item = Result<StreamEvent, LLMError>> {
    stream
        .scan(BTreeMap::new(), move |held, event| {
            let events = match (&answer, event) {
                (Some(answer), Ok(event)) => answer.hold_or_pass(held, event),
                (_, event) => vec![event],
            };
            futures::future::ready(Some(futures::stream::iter(events)))
        })
        .flatten()
}

impl Answer {
    fn hold_or_pass(
        &self,
        held: &mut BTreeMap<usize, String>,
        event: StreamEvent,
    ) -> Vec<Result<StreamEvent, LLMError>> {
        match event {
            StreamEvent::ContentBlockStart {
                index, block_type, ..
            } if block_type == "text" => {
                held.insert(index, String::new());
                Vec::new()
            }
            StreamEvent::ContentBlockDelta {
                index,
                text: Some(more),
                ..
            } => {
                held.entry(index).or_default().push_str(&more);
                Vec::new()
            }
            StreamEvent::ContentBlockStop { index } if held.contains_key(&index) => Vec::new(),
            StreamEvent::MessageDelta {
                stop_reason: Some(stop_reason),
                usage,
            } => {
                let mut stop_reason = Some(stop_reason);
                let mut held = std::mem::take(held);
                let mut events = Vec::new();
                if stop_reason.as_deref() != Some(SCHEMA_ENFORCEMENT_FAILED) {
                    let last = held.last_key_value();
                    let call = last.and_then(|(index, text)| Some((*index, self.call(text)?)));
                    if let Some((index, _)) = &call {
                        held.remove(index);
                        called(&mut stop_reason);
                    }
                    events.extend(held.into_iter().flat_map(|(index, text)| said(index, text)));
                    events.extend(call.into_iter().flat_map(|(index, call)| made(index, call)));
                }
                events.push(StreamEvent::MessageDelta { stop_reason, usage });
                events.into_iter().map(Ok).collect()
            }
            other => vec![Ok(other)],
        }
    }
}

/// The events of a text block that arrives in one piece.
fn said(index: usize, text: String) -> [StreamEvent; 1] {
    [StreamEvent::ContentBlockDelta {
        index,
        delta_type: "text_delta".to_string(),
        text: Some(text),
        thinking: None,
        signature: None,
        partial_json: None,
    }]
}

/// The events of a tool call that arrives in one piece.
fn made(index: usize, call: ToolCall) -> [StreamEvent; 3] {
    [
        StreamEvent::ContentBlockStart {
            index,
            block_type: "tool_use".to_string(),
            tool_id: Some(call.id),
            tool_name: Some(call.name),
            thinking: None,
            reasoning_block: None,
        },
        StreamEvent::ContentBlockDelta {
            index,
            delta_type: "input_json_delta".to_string(),
            text: None,
            thinking: None,
            signature: None,
            partial_json: Some(call.arguments.to_string()),
        },
        StreamEvent::ContentBlockStop { index },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_models_that_refuse_a_forced_call_are_those_documented_and_newer_ones() {
        for model in [
            "claude-fable-5-1",
            "claude-fable-5-2",
            "claude-mythos-5-2",
            "claude-opus-5-5",
            "claude-opus-5-6",
            "claude-sonnet-5-5",
            "us.anthropic.claude-sonnet-5-6-v1:0",
            "claude-opus-6",
            "claude-haiku-6",
        ] {
            assert!(refuses_a_forced_call(model), "{model}");
            assert!(holds_to_a_schema(model), "{model}");
        }
        for model in [
            "claude-fable-5",
            "claude-opus-5",
            "claude-sonnet-5",
            "claude-haiku-5-5",
            "claude-haiku-4-5-20251001",
            "our-own-alias",
        ] {
            assert!(!refuses_a_forced_call(model), "{model}");
            assert!(holds_to_a_schema(model), "{model}");
        }
        for model in [
            "claude-sonnet-4-5",
            "claude-opus-4-1",
            "claude-3-7-sonnet-20250219",
        ] {
            assert!(!holds_to_a_schema(model), "{model}");
        }
    }

    #[test]
    fn only_a_whole_answer_is_read_as_a_call() {
        let one = Answer::Arguments("record".to_string());
        let call = one.call(r#"{"n":1}"#).expect("an answer");
        assert_eq!(
            (call.name.as_str(), &call.arguments),
            ("record", &json!({"n": 1}))
        );
        for text in ["", "I can't help with that.", r#"{"n":"#, "[1]"] {
            assert_eq!(one.call(text), None, "{text}");
        }

        let either = Answer::Choice(vec!["move".to_string(), "stop".to_string()]);
        let call = either
            .call(r#"{"call":{"name":"Stop","arguments":{}}}"#)
            .expect("an answer");
        assert_eq!((call.name.as_str(), &call.arguments), ("stop", &json!({})));
        for text in [r#"{"call":{"name":"jump","arguments":{}}}"#, r#"{"n":1}"#] {
            assert_eq!(either.call(text), None, "{text}");
        }
    }
}
