//! Deciding whether one answer satisfies its case.
//!
//! Every check is a plain function of what the run produced, so the same
//! answer always gets the same verdict.

use std::fmt;

use super::Expect;
use crate::record::{RunRecord, ToolCallRecord, ToolDecision};
use serde_json::Value;

/// What one run produced, as far as the checks look.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Observed<'a> {
    /// The answer's text.
    pub answer: &'a str,
    /// The checked value, when the run was asked for a structured answer.
    pub value: Option<&'a Value>,
    /// Every tool call the model made.
    pub tool_calls: &'a [ToolCallRecord],
}

impl<'a> Observed<'a> {
    /// An answer with no tool calls.
    #[must_use]
    pub fn new(answer: &'a str) -> Self {
        Self {
            answer,
            value: None,
            tool_calls: &[],
        }
    }

    /// What `record` holds of its run. The answer is empty when the run
    /// ended without one.
    #[must_use]
    pub fn of(record: &'a RunRecord) -> Self {
        let answer = &record.meta["answer"];
        Self {
            answer: match &record.meta {
                // Kept by an application that says nothing about the run.
                Value::Null => record.final_text(),
                _ => answer["text"].as_str().unwrap_or_default(),
            },
            value: answer.get("value").filter(|value| !value.is_null()),
            tool_calls: &record.tool_calls,
        }
    }

    /// With the value of a structured answer.
    #[must_use]
    pub fn with_value(mut self, value: Option<&'a Value>) -> Self {
        self.value = value;
        self
    }

    /// With the tool calls the model made.
    #[must_use]
    pub fn with_tool_calls(mut self, calls: &'a [ToolCallRecord]) -> Self {
        self.tool_calls = calls;
        self
    }

    /// The answer as JSON: the checked value a structured run produced, or
    /// the answer's text when that is JSON.
    fn as_json(&self) -> Option<Value> {
        match self.value {
            Some(value) => Some(value.clone()),
            None => serde_json::from_str(self.answer.trim()).ok(),
        }
    }
}

/// A check an answer does not satisfy.
///
/// Its `Display` is the sentence `acton-ai eval` writes to its results.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CheckFailure {
    /// The answer does not contain this text.
    Missing(String),
    /// The answer contains this text and must not.
    Present(String),
    /// The answer is not this text.
    NotEqual(String),
    /// The answer does not match this pattern.
    NoMatch(String),
    /// The answer has to be JSON, and is not.
    NotJson,
    /// The answer's JSON differs from what it should agree with.
    JsonDiffers(JsonDifference),
    /// This tool was not called, or was not allowed to run.
    ToolNotCalled(String),
    /// The model asked for this tool and must not.
    ToolCalled(String),
}

/// The first place where an answer's JSON differs.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct JsonDifference {
    /// Where, such as `.items[1].id`. Empty for the answer as a whole.
    pub at: String,
    /// How it differs.
    pub kind: JsonDifferenceKind,
}

/// How an answer's JSON differs in one place.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum JsonDifferenceKind {
    /// The answer has no such field.
    Missing,
    /// The answer's list has another length.
    Length {
        /// How many items it has.
        found: usize,
        /// How many it should have.
        wanted: usize,
    },
    /// The answer has another value.
    Value {
        /// The value it has.
        found: Value,
        /// The value it should have.
        wanted: Value,
    },
}

impl fmt::Display for CheckFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing(wanted) => write!(f, "the answer does not contain {wanted:?}"),
            Self::Present(unwanted) => write!(f, "the answer contains {unwanted:?}"),
            Self::NotEqual(wanted) => write!(f, "the answer is not {wanted:?}"),
            Self::NoMatch(pattern) => write!(f, "the answer does not match /{pattern}/"),
            Self::NotJson => f.write_str("the answer is not JSON"),
            Self::JsonDiffers(difference) => {
                write!(f, "the answer's JSON differs: {difference}")
            }
            Self::ToolNotCalled(tool) => write!(f, "the tool {tool:?} was not called"),
            Self::ToolCalled(tool) => write!(f, "the tool {tool:?} was called"),
        }
    }
}

impl fmt::Display for JsonDifference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let place = if self.at.is_empty() {
            "the answer"
        } else {
            &self.at
        };
        match &self.kind {
            JsonDifferenceKind::Missing => write!(f, "{place} is missing"),
            JsonDifferenceKind::Length { found, wanted } => {
                write!(f, "{place} has {found} items, not {wanted}")
            }
            JsonDifferenceKind::Value { found, wanted } => {
                write!(f, "{place} is {found}, not {wanted}")
            }
        }
    }
}

impl Expect {
    /// Each check that `seen` does not satisfy. Empty when the answer
    /// passes, which it also is when nothing [is checked](Self::is_empty).
    #[must_use]
    pub fn failures(&self, seen: &Observed<'_>) -> Vec<CheckFailure> {
        let mut failures = Vec::new();
        for wanted in &self.contains {
            if !seen.answer.contains(wanted.as_str()) {
                failures.push(CheckFailure::Missing(wanted.clone()));
            }
        }
        for unwanted in &self.not_contains {
            if seen.answer.contains(unwanted.as_str()) {
                failures.push(CheckFailure::Present(unwanted.clone()));
            }
        }
        if let Some(wanted) = &self.equals {
            if seen.answer.trim() != wanted.trim() {
                failures.push(CheckFailure::NotEqual(wanted.clone()));
            }
        }
        if let Some(pattern) = &self.regex {
            if !pattern.is_match(seen.answer) {
                failures.push(CheckFailure::NoMatch(pattern.as_str().to_string()));
            }
        }
        if let Some(wanted) = &self.json {
            match seen.as_json() {
                None => failures.push(CheckFailure::NotJson),
                Some(answer) => {
                    failures.extend(difference(wanted, &answer, "").map(CheckFailure::JsonDiffers));
                }
            }
        }
        for wanted in &self.tools_called {
            let ran = seen
                .tool_calls
                .iter()
                .any(|call| &call.name == wanted && call.decision == ToolDecision::Approved);
            if !ran {
                failures.push(CheckFailure::ToolNotCalled(wanted.clone()));
            }
        }
        for unwanted in &self.tools_not_called {
            if seen.tool_calls.iter().any(|call| &call.name == unwanted) {
                failures.push(CheckFailure::ToolCalled(unwanted.clone()));
            }
        }
        failures
    }
}

/// Where `answer` first disagrees with `wanted`, or `None` when it agrees.
///
/// An object in `wanted` names the fields that matter, so the answer may
/// hold more. Lists are compared whole and in order. Numbers are compared
/// by value, so `1` agrees with `1.0`.
fn difference(wanted: &Value, answer: &Value, at: &str) -> Option<JsonDifference> {
    let differs = |kind| {
        Some(JsonDifference {
            at: at.to_string(),
            kind,
        })
    };
    let another = || {
        differs(JsonDifferenceKind::Value {
            found: answer.clone(),
            wanted: wanted.clone(),
        })
    };
    match (wanted, answer) {
        (Value::Object(wanted), Value::Object(answer)) => {
            wanted.iter().find_map(|(key, wanted)| {
                let at = format!("{at}.{key}");
                match answer.get(key) {
                    None => Some(JsonDifference {
                        at,
                        kind: JsonDifferenceKind::Missing,
                    }),
                    Some(answer) => difference(wanted, answer, &at),
                }
            })
        }
        (Value::Array(wanted), Value::Array(answer)) => {
            if wanted.len() != answer.len() {
                return differs(JsonDifferenceKind::Length {
                    found: answer.len(),
                    wanted: wanted.len(),
                });
            }
            wanted
                .iter()
                .zip(answer)
                .enumerate()
                .find_map(|(index, (wanted, answer))| {
                    difference(wanted, answer, &format!("{at}[{index}]"))
                })
        }
        (Value::Number(wanted_number), Value::Number(answer_number)) => {
            let same = match (wanted_number.as_f64(), answer_number.as_f64()) {
                (Some(wanted), Some(answer)) => (wanted - answer).abs() <= f64::EPSILON,
                _ => wanted_number == answer_number,
            };
            if same {
                None
            } else {
                another()
            }
        }
        _ if wanted == answer => None,
        _ => another(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::ToolResult;
    use serde_json::json;

    fn expect(checks: Value) -> Expect {
        Expect::from_json(&checks).expect("the checks read")
    }

    /// What the results say of each failed check.
    fn failures(checks: &Expect, seen: &Observed<'_>) -> Vec<String> {
        checks
            .failures(seen)
            .iter()
            .map(ToString::to_string)
            .collect()
    }

    fn call(name: &str, decision: ToolDecision) -> ToolCallRecord {
        ToolCallRecord {
            turn_id: "turn".to_string(),
            round: Some(0),
            id: "call".to_string(),
            name: name.to_string(),
            arguments: json!({}),
            arguments_run: None,
            decision,
            decided_by: "policy".to_string(),
            answered: None,
            words: None,
            started_at: "2026-12-25T00:00:00Z".to_string(),
            duration_ms: 1,
            result: ToolResult::Ok(json!(null)),
            in_words: None,
            agent: None,
            delegated_by: None,
        }
    }

    fn text(answer: &str) -> Observed<'_> {
        Observed {
            answer,
            value: None,
            tool_calls: &[],
        }
    }

    #[test]
    fn an_answer_that_meets_every_check_has_no_failures() {
        let checks = expect(json!({
            "contains": ["5 days", "refund"],
            "not_contains": "sorry",
            "regex": "^Your",
        }));

        assert!(failures(&checks, &text("Your refund arrives in 5 days.")).is_empty());
    }

    #[test]
    fn each_check_that_fails_says_what_it_wanted() {
        let checks = expect(json!({
            "contains": "5 days",
            "not_contains": "sorry",
            "equals": "Done.",
            "regex": "^Your",
        }));

        let failed = failures(&checks, &text("I am sorry."));

        assert_eq!(
            failed,
            [
                "the answer does not contain \"5 days\"",
                "the answer contains \"sorry\"",
                "the answer is not \"Done.\"",
                "the answer does not match /^Your/",
            ]
        );
    }

    #[test]
    fn equals_ignores_the_space_around_an_answer() {
        let checks = expect(json!({ "equals": "42" }));

        assert!(failures(&checks, &text("  42\n")).is_empty());
    }

    #[test]
    fn json_names_the_fields_that_matter_and_ignores_the_rest() {
        let checks = expect(json!({ "json": { "status": "open", "tags": ["a", "b"], "n": 1 } }));

        let passing = r#"{"status": "open", "tags": ["a", "b"], "n": 1.0, "extra": true}"#;
        assert!(failures(&checks, &text(passing)).is_empty());

        let failing = r#"{"status": "closed", "tags": ["a", "b"], "n": 1}"#;
        assert_eq!(
            failures(&checks, &text(failing)),
            ["the answer's JSON differs: .status is \"closed\", not \"open\""]
        );
    }

    #[test]
    fn json_says_where_a_nested_answer_differs() {
        let checks = expect(json!({ "json": { "items": [{ "id": 1 }, { "id": 2 }] } }));

        assert_eq!(
            failures(&checks, &text(r#"{"items": [{"id": 1}, {"id": 3}]}"#)),
            ["the answer's JSON differs: .items[1].id is 3, not 2"]
        );
        assert_eq!(
            failures(&checks, &text(r#"{"items": [{"id": 1}]}"#)),
            ["the answer's JSON differs: .items has 1 items, not 2"]
        );
        assert_eq!(
            failures(&checks, &text("{}")),
            ["the answer's JSON differs: .items is missing"]
        );
    }

    #[test]
    fn json_reads_a_structured_answer_before_the_text() {
        let checks = expect(json!({ "json": { "ok": true } }));
        let value = json!({ "ok": true });
        let seen = Observed {
            answer: "not json",
            value: Some(&value),
            tool_calls: &[],
        };

        assert!(failures(&checks, &seen).is_empty());
        assert_eq!(
            failures(&checks, &text("not json")),
            ["the answer is not JSON"]
        );
    }

    #[test]
    fn a_tool_counts_as_called_only_when_it_ran() {
        let checks = expect(json!({ "tools_called": "bash", "tools_not_called": "write_file" }));
        let refused = [call("bash", ToolDecision::Refused)];
        let ran = [call("bash", ToolDecision::Approved)];
        let both = [
            call("bash", ToolDecision::Approved),
            call("write_file", ToolDecision::Refused),
        ];
        let seen = |tool_calls| Observed {
            answer: "",
            value: None,
            tool_calls,
        };

        assert_eq!(
            failures(&checks, &seen(&refused)),
            ["the tool \"bash\" was not called"]
        );
        assert!(failures(&checks, &seen(&ran)).is_empty());
        // Asking for a tool counts against the run even when it was refused.
        assert_eq!(
            failures(&checks, &seen(&both)),
            ["the tool \"write_file\" was called"]
        );
    }
}
