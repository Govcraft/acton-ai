//! What was said before a case's input, tool calls and their results
//! included.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{CaseError, CaseErrorKind};
use crate::approval::{headline, Headline};
use crate::messages::{Message, ToolCall};

/// One earlier message of the conversation a case goes on from.
///
/// A dataset has it in one of four shapes:
///
/// ```json
/// {"role": "user", "content": "What is in a.txt?"}
/// {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "name": "read_file", "arguments": {"path": "a.txt"}}]}
/// {"role": "tool", "tool_call_id": "call_1", "content": "hello"}
/// {"role": "assistant", "content": "It says hello."}
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Said {
    /// Who said it.
    pub role: Speaker,
    /// What was said, or what a tool returned.
    pub content: String,
    /// The tools the model called with this message. Empty for any other
    /// speaker.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<SaidCall>,
    /// The call this is the result of, for a message of
    /// [`Speaker::Tool`] and no other.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Said {
    /// A message of `role`, with no tool calls.
    #[must_use]
    pub fn new(role: Speaker, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    /// What the call `id` returned.
    #[must_use]
    pub fn result(id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            tool_call_id: Some(id.into()),
            ..Self::new(Speaker::Tool, content)
        }
    }

    /// The message with `calls` in it.
    #[must_use]
    pub fn calling(mut self, calls: impl IntoIterator<Item = SaidCall>) -> Self {
        self.tool_calls.extend(calls);
        self
    }

    /// The message as a request sends it.
    #[must_use]
    pub fn to_message(&self) -> Message {
        let content = self.content.clone();
        match self.role {
            Speaker::User => Message::user(content),
            Speaker::Assistant if self.tool_calls.is_empty() => Message::assistant(content),
            Speaker::Assistant => {
                let calls = self.tool_calls.iter().map(SaidCall::to_call).collect();
                Message::assistant_with_tools(content, calls)
            }
            Speaker::Tool => Message::tool(self.tool_call_id.clone().unwrap_or_default(), content),
        }
    }
}

/// Who said an earlier message. The system prompt is the setup's, not the
/// case's, so it is no part of a case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum Speaker {
    /// The person.
    User,
    /// The model.
    Assistant,
    /// A tool the model called.
    Tool,
}

/// A tool call of an earlier message.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct SaidCall {
    /// The call's ID, which its result names.
    pub id: String,
    /// The tool.
    pub name: String,
    /// What the tool was given.
    pub arguments: Value,
}

impl SaidCall {
    /// The call `id` of the tool `name`.
    #[must_use]
    pub fn new(id: impl Into<String>, name: impl Into<String>, arguments: Value) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments,
        }
    }

    fn to_call(&self) -> ToolCall {
        ToolCall {
            id: self.id.clone(),
            name: self.name.clone(),
            arguments: self.arguments.clone(),
        }
    }
}

/// An earlier tool call that a case holds, for the person to see before the
/// case is written.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Carried {
    /// The tool.
    pub tool: String,
    /// What the call did.
    pub headline: Headline,
    /// How many bytes of the call the case holds: what the tool was given
    /// and what it returned.
    pub bytes: usize,
}

/// The tool calls of `history`, oldest first.
pub(super) fn carried_in(history: &[Said]) -> Vec<Carried> {
    let mut carried: Vec<Carried> = Vec::new();
    let mut open: HashMap<&str, usize> = HashMap::new();
    for said in history {
        for call in &said.tool_calls {
            open.insert(&call.id, carried.len());
            carried.push(Carried {
                tool: call.name.clone(),
                headline: headline(&call.arguments),
                bytes: call.arguments.to_string().len(),
            });
        }
        let answers = said.tool_call_id.as_deref();
        if let Some(at) = answers.and_then(|id| open.remove(id)) {
            carried[at].bytes += said.content.len();
        }
    }
    carried
}

/// The first call with another message between it and its result. Providers
/// want the results of a message's calls directly after it.
fn parted(history: &[Said]) -> Option<&SaidCall> {
    let mut open: Vec<&SaidCall> = Vec::new();
    for (at, said) in history.iter().enumerate() {
        if said.role == Speaker::Tool {
            open.retain(|call| Some(&call.id) != said.tool_call_id.as_ref());
            continue;
        }
        let answered_later = |call: &SaidCall| {
            let mut later = history[at..].iter();
            later.any(|said| said.tool_call_id.as_ref() == Some(&call.id))
        };
        if let Some(call) = open.drain(..).find(|call| answered_later(call)) {
            return Some(call);
        }
        open.extend(&said.tool_calls);
    }
    None
}

/// What does not fit together in a history: a provider refuses a request
/// with it, and the clients leave it out without a word.
#[derive(Debug, Default)]
struct Loose {
    /// The results that answer no call before them, by their place.
    results: Vec<usize>,
    /// The calls that nothing answers, by their message's place and their
    /// own in it.
    calls: Vec<(usize, usize)>,
}

impl Loose {
    fn of(history: &[Said]) -> Self {
        let mut loose = Self::default();
        let mut open: HashMap<&str, (usize, usize)> = HashMap::new();
        for (at, said) in history.iter().enumerate() {
            for (n, call) in said.tool_calls.iter().enumerate() {
                // The ID is taken: only the later of the two can be
                // answered.
                loose.calls.extend(open.insert(&call.id, (at, n)));
            }
            if said.role == Speaker::Tool {
                let answers = said.tool_call_id.as_deref();
                if answers.and_then(|id| open.remove(id)).is_none() {
                    loose.results.push(at);
                }
            }
        }
        loose.calls.extend(open.into_values());
        loose.calls.sort_unstable();
        loose
    }
}

/// Refuses a history a provider would refuse, or that would be sent with
/// a part of it missing.
pub(super) fn check(history: &[Said]) -> Result<(), CaseErrorKind> {
    for said in history {
        let belongs = match said.role {
            Speaker::User => said.tool_calls.is_empty() && said.tool_call_id.is_none(),
            Speaker::Assistant => said.tool_call_id.is_none(),
            Speaker::Tool => said.tool_calls.is_empty() && said.tool_call_id.is_some(),
        };
        if !belongs {
            return Err(CaseErrorKind::CallOutOfPlace { role: said.role });
        }
    }
    if let Some(call) = parted(history) {
        return Err(CaseErrorKind::ResultNotNext {
            id: call.id.clone(),
            tool: call.name.clone(),
        });
    }
    let loose = Loose::of(history);
    if let Some(at) = loose.results.first() {
        return Err(CaseErrorKind::ResultWithoutCall {
            id: history[*at].tool_call_id.clone().unwrap_or_default(),
        });
    }
    if let Some((at, n)) = loose.calls.first() {
        let call = &history[*at].tool_calls[*n];
        return Err(CaseErrorKind::CallWithoutResult {
            id: call.id.clone(),
            tool: call.name.clone(),
        });
    }
    Ok(())
}

/// What a turn was sent before its own message: `before` without the
/// system prompt, which is the setup's, and without what the clients leave
/// out of a request.
pub(super) fn of_messages(before: &[Value]) -> Result<Vec<Said>, CaseError> {
    let mut history = Vec::new();
    for message in before {
        let content = &message["content"];
        let said = match message["role"].as_str() {
            Some("system") => continue,
            Some("user") => Said::new(Speaker::User, text_of(content)),
            Some("assistant") => Said::new(Speaker::Assistant, text_of(content)).calling(
                message["tool_calls"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|call| {
                        let (id, name) = (call["id"].as_str()?, call["name"].as_str()?);
                        Some(SaidCall::new(id, name, call["arguments"].clone()))
                    }),
            ),
            Some("tool") => Said {
                role: Speaker::Tool,
                content: result_of(content),
                tool_calls: Vec::new(),
                tool_call_id: message["tool_call_id"].as_str().map(str::to_string),
            },
            other => {
                return Err(CaseError::new(CaseErrorKind::RoleNotKept {
                    role: other.map(str::to_string),
                }))
            }
        };
        history.push(said);
    }
    let loose = Loose::of(&history);
    for (at, n) in loose.calls.iter().rev() {
        history[*at].tool_calls.remove(*n);
    }
    for at in loose.results.iter().rev() {
        history.remove(*at);
    }
    history.retain(|said| {
        said.role == Speaker::Tool || !said.content.is_empty() || !said.tool_calls.is_empty()
    });
    Ok(history)
}

/// The text of a recorded message: its content when that is text, or its
/// text parts joined. Images are counted apart and a case cannot hold them.
pub(crate) fn text_of(content: &Value) -> String {
    parts_of(content, None)
}

/// The text of a tool's result, with a word in the place of each image.
fn result_of(content: &Value) -> String {
    parts_of(content, Some("[image]"))
}

fn parts_of(content: &Value, image: Option<&str>) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| {
                let stands_for = image.filter(|_| part["type"].as_str() == Some("image"));
                part["text"].as_str().or(stands_for)
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::super::Dataset;
    use super::*;
    use serde_json::json;

    fn call(id: &str) -> Value {
        json!({ "id": id, "name": "read_file", "arguments": { "path": id } })
    }

    fn result(id: &str) -> Value {
        json!({ "role": "tool", "tool_call_id": id, "content": id })
    }

    fn read(history: &Value) -> Result<Vec<Said>, CaseError> {
        let line = json!({ "input": "and now?", "history": history });
        Dataset::parse(&line.to_string()).map(|mut read| read.cases.remove(0).history)
    }

    #[test]
    fn a_dataset_holds_calls_and_results_and_a_request_is_sent_them() {
        let written = json!([
            { "role": "user", "content": "look" },
            { "role": "assistant", "content": "", "tool_calls": [call("1"), call("2")] },
            result("2"),
            result("1"),
            // A provider may count its calls anew in every reply.
            { "role": "assistant", "content": "again", "tool_calls": [call("1")] },
            result("1"),
        ]);
        let history = read(&written).expect("the case reads");
        assert_eq!(serde_json::to_value(&history).ok(), Some(written));

        let sent: Vec<Message> = history.iter().map(Said::to_message).collect();
        let calls = sent[1].tool_calls.as_deref().unwrap_or_default();
        assert_eq!(calls[1].arguments, json!({ "path": "2" }));
        assert_eq!(sent[2], Message::tool("2", "2"));
        assert!(sent[0].tool_calls.is_none());
    }

    #[test]
    fn a_history_that_would_be_refused_or_cut_is_not_read() {
        let calling =
            |calls: Value| json!({ "role": "assistant", "content": "", "tool_calls": calls });
        let not_answered = CaseErrorKind::CallWithoutResult {
            id: "1".to_string(),
            tool: "read_file".to_string(),
        };
        let no_call = CaseErrorKind::ResultWithoutCall {
            id: "1".to_string(),
        };
        let misplaced = |role| CaseErrorKind::CallOutOfPlace { role };
        for (history, why) in [
            (json!([calling(json!([call("1")]))]), not_answered.clone()),
            // The result has to come after its call.
            (
                json!([result("1"), calling(json!([call("1")]))]),
                no_call.clone(),
            ),
            (
                json!([calling(json!([call("1")])), result("1"), result("1")]),
                no_call,
            ),
            (
                json!([calling(json!([call("1"), call("1")])), result("1")]),
                not_answered,
            ),
            (
                json!([
                    calling(json!([call("1"), call("2")])),
                    result("1"),
                    { "role": "user", "content": "wait" },
                    result("2"),
                ]),
                CaseErrorKind::ResultNotNext {
                    id: "2".to_string(),
                    tool: "read_file".to_string(),
                },
            ),
            (
                json!([{ "role": "tool", "content": "x" }]),
                misplaced(Speaker::Tool),
            ),
            (
                json!([{ "role": "user", "content": "x", "tool_calls": [call("1")] }]),
                misplaced(Speaker::User),
            ),
            (
                json!([{ "role": "assistant", "content": "x", "tool_call_id": "1" }]),
                misplaced(Speaker::Assistant),
            ),
        ] {
            let refused = read(&history).expect_err("it is refused");
            assert_eq!((refused.line, refused.kind), (Some(1), why), "{history}");
        }
    }

    #[test]
    fn a_record_gives_what_a_client_would_have_sent_of_it() {
        let kept = of_messages(&[
            json!({ "role": "system", "content": "Be brief." }),
            json!({ "role": "user", "content": "look" }),
            json!({ "role": "assistant", "content": "", "tool_calls": [call("1"), call("lost")] }),
            result("1"),
            result("nobody's"),
            json!({ "role": "assistant", "content": "", "tool_calls": [call("2")] }),
            json!({ "role": "tool", "tool_call_id": "1", "content": [
                { "type": "text", "text": "a cat" },
                { "type": "image", "media_type": "image/png", "data": "AAAA" },
            ] }),
        ])
        .expect("they are messages");

        let calls = SaidCall::new("1", "read_file", json!({ "path": "1" }));
        assert_eq!(
            kept,
            [
                Said::new(Speaker::User, "look"),
                Said::new(Speaker::Assistant, "").calling([calls]),
                Said::result("1", "1"),
            ]
        );
        let pictured = json!([{ "type": "text", "text": "a cat" }, { "type": "image" }]);
        assert_eq!(result_of(&pictured), "a cat\n[image]");
        assert_eq!(text_of(&pictured), "a cat");
    }
}
