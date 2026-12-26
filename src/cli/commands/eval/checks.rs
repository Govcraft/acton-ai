//! Deciding whether one answer satisfies its case.
//!
//! Every check is a plain function of what the run produced, so the same
//! answer always gets the same verdict.

use super::dataset::Expect;
use crate::record::{ToolCallRecord, ToolDecision};
use serde_json::Value;

/// What one run produced, as far as the checks look.
pub(super) struct Observed<'a> {
    /// The answer as `run-job` would print it.
    pub(super) answer: &'a str,
    /// The checked value, when the job asked for a structured answer.
    pub(super) value: Option<&'a Value>,
    /// Every tool call the model made.
    pub(super) tool_calls: &'a [ToolCallRecord],
}

/// Each check `expect` makes that `seen` does not satisfy, as a sentence.
/// Empty when the answer passes.
pub(super) fn failures(expect: &Expect, seen: &Observed<'_>) -> Vec<String> {
    let mut failures = Vec::new();
    for wanted in &expect.contains {
        if !seen.answer.contains(wanted.as_str()) {
            failures.push(format!("the answer does not contain {wanted:?}"));
        }
    }
    for unwanted in &expect.not_contains {
        if seen.answer.contains(unwanted.as_str()) {
            failures.push(format!("the answer contains {unwanted:?}"));
        }
    }
    if let Some(wanted) = &expect.equals {
        if seen.answer.trim() != wanted.trim() {
            failures.push(format!("the answer is not {wanted:?}"));
        }
    }
    if let Some(pattern) = &expect.regex {
        if !pattern.0.is_match(seen.answer) {
            failures.push(format!(
                "the answer does not match /{}/",
                pattern.0.as_str()
            ));
        }
    }
    if let Some(wanted) = &expect.json {
        match answer_as_json(seen) {
            None => failures.push("the answer is not JSON".to_string()),
            Some(answer) => {
                if let Some(difference) = difference(wanted, &answer, "") {
                    failures.push(format!("the answer's JSON differs: {difference}"));
                }
            }
        }
    }
    for wanted in &expect.tools_called {
        let ran = seen
            .tool_calls
            .iter()
            .any(|call| &call.name == wanted && call.decision == ToolDecision::Approved);
        if !ran {
            failures.push(format!("the tool {wanted:?} was not called"));
        }
    }
    for unwanted in &expect.tools_not_called {
        if seen.tool_calls.iter().any(|call| &call.name == unwanted) {
            failures.push(format!("the tool {unwanted:?} was called"));
        }
    }
    failures
}

/// The answer as JSON: the checked value a structured job produced, or the
/// answer's text when that is JSON.
fn answer_as_json(seen: &Observed<'_>) -> Option<Value> {
    match seen.value {
        Some(value) => Some(value.clone()),
        None => serde_json::from_str(seen.answer.trim()).ok(),
    }
}

/// Where `answer` first disagrees with `wanted`, or `None` when it agrees.
///
/// An object in `wanted` names the fields that matter, so the answer may
/// hold more. Lists are compared whole and in order. Numbers are compared
/// by value, so `1` agrees with `1.0`.
fn difference(wanted: &Value, answer: &Value, at: &str) -> Option<String> {
    let place = if at.is_empty() { "the answer" } else { at };
    match (wanted, answer) {
        (Value::Object(wanted), Value::Object(answer)) => {
            wanted.iter().find_map(|(key, wanted)| {
                let at = format!("{at}.{key}");
                match answer.get(key) {
                    None => Some(format!("{at} is missing")),
                    Some(answer) => difference(wanted, answer, &at),
                }
            })
        }
        (Value::Array(wanted), Value::Array(answer)) => {
            if wanted.len() != answer.len() {
                return Some(format!(
                    "{place} has {} items, not {}",
                    answer.len(),
                    wanted.len()
                ));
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
            (!same).then(|| format!("{place} is {answer}, not {wanted}"))
        }
        _ => (wanted != answer).then(|| format!("{place} is {answer}, not {wanted}")),
    }
}

#[cfg(test)]
mod tests {
    use super::super::dataset;
    use super::*;
    use crate::record::ToolResult;
    use serde_json::json;

    fn expect(checks: Value) -> Expect {
        let line = json!({ "input": "x", "expect": checks }).to_string();
        dataset::parse(&line)
            .expect("the case reads")
            .remove(0)
            .expect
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
