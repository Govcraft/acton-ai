//! The cases an evaluation runs: a JSON Lines file, one case per line.
//!
//! ```json
//! {"id": "refund", "input": "Where is my refund?", "expect": {"contains": "5 days"}}
//! ```
//!
//! A case made from a turn of a chat also holds what was said before it:
//!
//! ```json
//! {"id": "followup", "history": [{"role": "user", "content": "Count the lines."},
//!  {"role": "assistant", "content": "15 lines."}], "input": "And the comments?",
//!  "expect": {"contains": "3"}}
//! ```
//!
//! A case is read strictly. A misspelled check would otherwise be a check
//! that never runs, and a case that passes for that reason is worse than
//! one that fails to load.

use regex::Regex;
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use std::collections::BTreeSet;

/// One input and what its answer has to satisfy.
#[derive(Debug, Clone)]
pub(super) struct Case {
    /// The case's name in results, unique in its dataset.
    pub(super) id: String,
    /// The text the job is given, as `run-job` reads it from stdin.
    pub(super) input: Option<String>,
    /// Template parameters, as `run-job --param` passes them.
    pub(super) params: Vec<(String, String)>,
    /// What was said before the input, oldest first. Empty for a case that
    /// stands alone.
    pub(super) history: Vec<Said>,
    /// What the answer has to satisfy.
    pub(super) expect: Expect,
    /// The whole case as written, for a grader to read.
    pub(super) written: Value,
}

/// One earlier message of the conversation a case goes on from.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Said {
    /// Who said it.
    pub(super) role: Speaker,
    /// What was said.
    pub(super) content: String,
}

/// Who said an earlier message. The system prompt is the setup's, not the
/// case's, so it is no part of a case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Speaker {
    /// The person.
    User,
    /// The model.
    Assistant,
}

/// The checks one case makes on its answer. Every one that is set has to
/// hold.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Expect {
    /// Text the answer contains. Case matters.
    #[serde(default, deserialize_with = "one_or_many")]
    pub(super) contains: Vec<String>,
    /// Text the answer does not contain.
    #[serde(default, deserialize_with = "one_or_many")]
    pub(super) not_contains: Vec<String>,
    /// The whole answer, ignoring space around it.
    #[serde(default)]
    pub(super) equals: Option<String>,
    /// A pattern found somewhere in the answer.
    #[serde(default)]
    pub(super) regex: Option<Pattern>,
    /// JSON the answer agrees with. An object may leave out fields the
    /// answer has.
    #[serde(default)]
    pub(super) json: Option<Value>,
    /// Tools the run called and was allowed to run.
    #[serde(default, deserialize_with = "one_or_many")]
    pub(super) tools_called: Vec<String>,
    /// Tools the model did not ask for.
    #[serde(default, deserialize_with = "one_or_many")]
    pub(super) tools_not_called: Vec<String>,
}

impl Expect {
    /// Whether the case checks nothing, so that any answer meets it.
    pub(super) fn is_empty(&self) -> bool {
        self.contains.is_empty()
            && self.not_contains.is_empty()
            && self.equals.is_none()
            && self.regex.is_none()
            && self.json.is_none()
            && self.tools_called.is_empty()
            && self.tools_not_called.is_empty()
    }
}

/// A regular expression, compiled when the dataset is read so that a bad
/// one stops the evaluation before a model is called.
#[derive(Debug, Clone)]
pub(super) struct Pattern(pub(super) Regex);

impl<'de> Deserialize<'de> for Pattern {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let source = String::deserialize(deserializer)?;
        Regex::new(&source)
            .map(Self)
            .map_err(|error| serde::de::Error::custom(format!("regex is not valid: {error}")))
    }
}

/// Reads `"text"` as one entry and `["a", "b"]` as several.
fn one_or_many<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(String),
        Many(Vec<String>),
    }
    Ok(match OneOrMany::deserialize(deserializer)? {
        OneOrMany::One(one) => vec![one],
        OneOrMany::Many(many) => many,
    })
}

/// A case as its line is written.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Line {
    #[serde(default)]
    id: Option<Value>,
    #[serde(default)]
    input: Option<String>,
    #[serde(default)]
    params: serde_json::Map<String, Value>,
    #[serde(default)]
    history: Vec<Said>,
    #[serde(default)]
    expect: Expect,
    /// Anything a grader wants to find with the case. Nothing here reads it.
    #[serde(default, rename = "meta")]
    _meta: serde::de::IgnoredAny,
}

/// Reads every case in `text`, or says which line is wrong and why.
pub(super) fn parse(text: &str) -> Result<Vec<Case>, String> {
    let mut cases = Vec::new();
    let mut seen = BTreeSet::new();
    for (index, line) in text.lines().enumerate() {
        let number = index + 1;
        if line.trim().is_empty() {
            continue;
        }
        let mut written: Value = serde_json::from_str(line)
            .map_err(|error| format!("line {number} is not JSON: {error}"))?;
        let parsed: Line = serde_json::from_value(written.clone())
            .map_err(|error| format!("line {number}: {error}"))?;
        let id = match parsed.id {
            None | Some(Value::Null) => number.to_string(),
            Some(Value::String(id)) if !id.trim().is_empty() => id,
            Some(Value::Number(id)) => id.to_string(),
            Some(_) => return Err(format!("line {number}: id must be text or a number")),
        };
        if !seen.insert(id.clone()) {
            return Err(format!("line {number}: the id '{id}' is used twice"));
        }
        if !parsed.history.is_empty() && parsed.input.is_none() {
            return Err(format!(
                "line {number}: a case with history needs an input, the message the \
                 conversation goes on with"
            ));
        }
        // A grader is handed the case with the id it has in the results.
        written["id"] = Value::String(id.clone());
        cases.push(Case {
            id,
            input: parsed.input,
            params: parsed
                .params
                .into_iter()
                .map(|(name, value)| (name, as_parameter(value)))
                .collect(),
            history: parsed.history,
            expect: parsed.expect,
            written,
        });
    }
    if cases.is_empty() {
        return Err("it has no cases".to_string());
    }
    Ok(cases)
}

/// A parameter is text. One written as a number or a flag is used as it
/// reads in JSON.
fn as_parameter(value: Value) -> String {
    match value {
        Value::String(text) => text,
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_case_with_no_checks_is_empty_and_one_with_any_check_is_not() {
        let cases = parse(
            "{\"input\": \"a\"}\n\
             {\"input\": \"b\", \"expect\": {}}\n\
             {\"input\": \"c\", \"expect\": {\"tools_not_called\": \"bash\"}}\n\
             {\"input\": \"d\", \"expect\": {\"json\": null}}",
        )
        .expect("the cases read");

        let empty: Vec<bool> = cases.iter().map(|case| case.expect.is_empty()).collect();
        assert_eq!(empty, [true, true, false, true]);
    }

    #[test]
    fn a_case_reads_its_input_parameters_and_checks() {
        let cases = parse(
            r#"{"id": "refund", "input": "Where is it?", "params": {"tier": "gold", "n": 2},
                "expect": {"contains": "5 days", "tools_called": ["lookup"]}}"#
                .replace('\n', " ")
                .as_str(),
        )
        .expect("the case reads");

        assert_eq!(cases.len(), 1);
        assert_eq!(cases[0].id, "refund");
        assert_eq!(cases[0].input.as_deref(), Some("Where is it?"));
        assert_eq!(
            cases[0].params,
            [
                ("n".to_string(), "2".to_string()),
                ("tier".to_string(), "gold".to_string())
            ]
        );
        assert_eq!(cases[0].expect.contains, ["5 days"]);
        assert_eq!(cases[0].expect.tools_called, ["lookup"]);
    }

    #[test]
    fn a_case_without_an_id_is_named_for_its_line() {
        let cases = parse("{\"input\": \"a\"}\n\n{\"input\": \"b\"}\n").expect("the cases read");

        let ids: Vec<&str> = cases.iter().map(|case| case.id.as_str()).collect();
        assert_eq!(ids, ["1", "3"]);
        assert_eq!(cases[1].written["id"], "3");
    }

    #[test]
    fn a_misspelled_check_stops_the_dataset_from_loading() {
        let problem = parse(r#"{"input": "a", "expect": {"contain": "x"}}"#)
            .expect_err("an unknown check is refused");

        assert!(problem.contains("line 1"), "{problem}");
        assert!(problem.contains("contain"), "{problem}");
    }

    #[test]
    fn a_bad_pattern_is_found_before_anything_runs() {
        let problem = parse(r#"{"input": "a", "expect": {"regex": "("}}"#)
            .expect_err("a pattern that does not compile is refused");

        assert!(problem.contains("regex is not valid"), "{problem}");
    }

    #[test]
    fn two_cases_cannot_share_an_id() {
        let problem = parse("{\"id\": \"a\", \"input\": \"x\"}\n{\"id\": \"a\", \"input\": \"y\"}")
            .expect_err("a repeated id is refused");

        assert!(problem.contains("line 2"), "{problem}");
        assert!(problem.contains("used twice"), "{problem}");
    }

    #[test]
    fn an_empty_dataset_is_refused() {
        assert_eq!(
            parse("\n\n").expect_err("nothing to run"),
            "it has no cases"
        );
    }
}
