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
//! Where the model called tools before that turn, the calls and what they
//! returned are part of it: see [`Said`].
//!
//! `known_files` says which files the model had read by then, with a hash of
//! each. A chat's `write_file` replaces no other. A turn that was recorded
//! before that was noted gives a case without it, and then `write_file`
//! replaces any file, as it did in that turn. In a case that you write
//! yourself the model has read nothing yet.
//!
//! A case is read strictly. A misspelled check would otherwise be a check
//! that never runs, and a case that passes for that reason is worse than
//! one that fails to load.

use std::collections::BTreeSet;
use std::fmt;
use std::io::Write as _;
use std::path::Path;

use regex::Regex;
use serde::de::value::MapAccessDeserializer;
use serde::de::{MapAccess, SeqAccess, Visitor};
use serde::ser::SerializeMap as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

use super::history::{check, Said};
use super::{CaseError, CaseErrorKind, MadeCase};
use crate::known_files::KnownFile;

/// One input and what its answer has to satisfy.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Case {
    /// The case's name in results, unique in its dataset.
    pub id: String,
    /// The message a chat goes on with, or the text a job is given.
    pub input: Option<String>,
    /// The parameters of a job's message template.
    pub params: Vec<(String, String)>,
    /// What was said before the input, oldest first. Empty for a case that
    /// stands alone.
    pub history: Vec<Said>,
    /// What the model knew of its files before the input, for a chat's
    /// `write_file`. `None` where nobody noted it, as for a turn that an
    /// earlier version recorded: then it replaces any file. In a case that
    /// was written by hand, nothing is known unless the case says so.
    pub known_files: Option<Vec<KnownFile>>,
    /// What the answer has to satisfy.
    pub expect: Expect,
    /// The whole case as written.
    pub(super) written: Value,
}

impl Case {
    /// The whole case as its line of the dataset has it, for a grader to
    /// read: with whatever `meta` it was given, and with the ID it has in
    /// the results.
    #[must_use]
    pub fn written(&self) -> &Value {
        &self.written
    }
}

/// The checks one case makes on its answer. Every one that is set has to
/// hold.
///
/// Read one with [`from_json`](Self::from_json), or set the fields of
/// `Expect::default()`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Expect {
    /// Text the answer contains. Case matters.
    #[serde(default, deserialize_with = "one_or_many")]
    pub contains: Vec<String>,
    /// Text the answer does not contain.
    #[serde(default, deserialize_with = "one_or_many")]
    pub not_contains: Vec<String>,
    /// The whole answer, ignoring space around it.
    #[serde(default)]
    pub equals: Option<String>,
    /// A pattern found somewhere in the answer.
    #[serde(default)]
    pub regex: Option<Pattern>,
    /// JSON the answer agrees with. An object may leave out fields the
    /// answer has.
    #[serde(default)]
    pub json: Option<Value>,
    /// Tools the run called and was allowed to run.
    #[serde(default, deserialize_with = "one_or_many")]
    pub tools_called: Vec<String>,
    /// Tools the model did not ask for.
    #[serde(default, deserialize_with = "one_or_many")]
    pub tools_not_called: Vec<String>,
}

impl Expect {
    /// Reads the `expect` object of a dataset's line, such as
    /// `{"contains": "5 days"}`.
    ///
    /// # Errors
    ///
    /// When it is no object, names a check that does not exist, or holds a
    /// pattern that does not compile.
    pub fn from_json(checks: &Value) -> Result<Self, CaseError> {
        self::checks(checks).map_err(|error| {
            CaseError::new(CaseErrorKind::NotChecks {
                why: error.to_string(),
            })
        })
    }

    /// Whether this checks nothing, so that any answer meets it.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.contains.is_empty()
            && self.not_contains.is_empty()
            && self.equals.is_none()
            && self.regex.is_none()
            && self.json.is_none()
            && self.tools_called.is_empty()
            && self.tools_not_called.is_empty()
    }
}

/// Written as a dataset's line has it: only the checks that are set, and a
/// single text without a list around it.
impl Serialize for Expect {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        fn texts<M: serde::ser::SerializeMap>(
            map: &mut M,
            name: &str,
            texts: &[String],
        ) -> Result<(), M::Error> {
            match texts {
                [] => Ok(()),
                [one] => map.serialize_entry(name, one),
                many => map.serialize_entry(name, many),
            }
        }
        let mut map = serializer.serialize_map(None)?;
        texts(&mut map, "contains", &self.contains)?;
        if let Some(equals) = &self.equals {
            map.serialize_entry("equals", equals)?;
        }
        if let Some(json) = &self.json {
            map.serialize_entry("json", json)?;
        }
        texts(&mut map, "not_contains", &self.not_contains)?;
        if let Some(regex) = &self.regex {
            map.serialize_entry("regex", regex.as_str())?;
        }
        texts(&mut map, "tools_called", &self.tools_called)?;
        texts(&mut map, "tools_not_called", &self.tools_not_called)?;
        map.end()
    }
}

/// A regular expression, compiled when the dataset is read so that a bad
/// one stops the evaluation before a model is called.
#[derive(Debug, Clone)]
pub struct Pattern(Regex);

impl Pattern {
    /// Compiles `pattern`.
    ///
    /// # Errors
    ///
    /// When it is no regular expression.
    pub fn new(pattern: &str) -> Result<Self, CaseError> {
        Regex::new(pattern).map(Self).map_err(|error| {
            CaseError::new(CaseErrorKind::NotChecks {
                why: format!("regex is not valid: {error}"),
            })
        })
    }

    /// The pattern as it was written.
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }

    /// Whether the pattern is found somewhere in `text`.
    #[must_use]
    pub fn is_match(&self, text: &str) -> bool {
        self.0.is_match(text)
    }
}

impl PartialEq for Pattern {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl Eq for Pattern {}

impl<'de> Deserialize<'de> for Pattern {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let source = String::deserialize(deserializer)?;
        Self::new(&source).map_err(serde::de::Error::custom)
    }
}

/// Reads `"text"` as one entry and `["a", "b"]` as several.
fn one_or_many<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<String>, D::Error> {
    struct Texts;

    impl<'de> Visitor<'de> for Texts {
        type Value = Vec<String>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a text or a list of texts")
        }

        fn visit_str<E: serde::de::Error>(self, one: &str) -> Result<Self::Value, E> {
            Ok(vec![one.to_string()])
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut many: A) -> Result<Self::Value, A::Error> {
            let mut texts = Vec::new();
            while let Some(text) = many.next_element()? {
                texts.push(text);
            }
            Ok(texts)
        }
    }

    deserializer.deserialize_any(Texts)
}

/// Reads the checks of a case. Left to itself, serde would read a list as
/// the values of the checks, in their order. A check that is there twice is
/// refused, as `Expect` alone would.
fn checks<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Expect, D::Error> {
    struct Checks;

    impl<'de> Visitor<'de> for Checks {
        type Value = Expect;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(
                r#"`expect` to be one object with all checks, such as {"contains": "5 days"}"#,
            )
        }

        fn visit_map<A: MapAccess<'de>>(self, checks: A) -> Result<Self::Value, A::Error> {
            Expect::deserialize(MapAccessDeserializer::new(checks))
        }
    }

    deserializer.deserialize_any(Checks)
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
    known_files: Option<Vec<KnownFile>>,
    #[serde(default, deserialize_with = "checks")]
    expect: Expect,
    /// Anything a grader wants to find with the case. Nothing here reads it.
    #[serde(default, rename = "meta")]
    _meta: serde::de::IgnoredAny,
}

/// The cases of an evaluation, in the order of their lines.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Dataset {
    /// The cases. There is at least one.
    pub cases: Vec<Case>,
}

/// What [`Dataset::keep`] does when another case has the ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum TakenId {
    /// Keeps the case under the ID with a number after it, such as
    /// `refund-2`. For a case named after its turn, which can be kept with
    /// a second check.
    #[default]
    Number,
    /// Keeps nothing, for an ID a person chose.
    Refuse,
}

/// A case that was added to a dataset.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct KeptCase {
    /// The ID it is kept under.
    pub id: String,
    /// How many cases the dataset now holds.
    pub cases: usize,
}

impl Dataset {
    /// Reads every case in `text`, one on each line that is not blank.
    ///
    /// # Errors
    ///
    /// When a line is no case, naming the line, or when there is none.
    pub fn parse(text: &str) -> Result<Self, CaseError> {
        let mut cases = Vec::new();
        let mut seen = BTreeSet::new();
        for (index, line) in text.lines().enumerate() {
            let number = index + 1;
            if line.trim().is_empty() {
                continue;
            }
            let case = read(line, number).map_err(|kind| CaseError::on_line(number, kind))?;
            if !seen.insert(case.id.clone()) {
                return Err(CaseError::on_line(
                    number,
                    CaseErrorKind::IdTaken { id: case.id },
                ));
            }
            cases.push(case);
        }
        if cases.is_empty() {
            return Err(CaseError::new(CaseErrorKind::NoCases));
        }
        Ok(Self { cases })
    }

    /// Adds `made` to the dataset at `path`, which is created when there is
    /// none.
    ///
    /// The whole dataset is read first: a case is only added to one that
    /// can be read, and never under an ID that is taken.
    ///
    /// This reads and writes the file on the calling thread. In an actor or
    /// a task, call it through `tokio::task::spawn_blocking`.
    ///
    /// # Errors
    ///
    /// When the file cannot be read or written, when what it holds is no
    /// dataset, or when the ID is taken and `taken` is
    /// [`TakenId::Refuse`]. The file is as it was then, except after
    /// [`CaseErrorKind::NotWritten`].
    pub fn keep(path: &Path, made: &MadeCase, taken: TakenId) -> Result<KeptCase, CaseError> {
        let before = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(error) => {
                return Err(CaseError::new(CaseErrorKind::NotRead {
                    why: error.to_string(),
                }))
            }
        };
        let wanted = made.id();
        let id = match (taken, Self::parse(&before)) {
            (TakenId::Number, Ok(dataset)) => free_id(wanted, &dataset),
            // What is wrong with the file is said when it is read with the
            // case in it.
            _ => wanted.to_string(),
        };
        let line = made.line_as(&id);
        let gap = if before.is_empty() || before.ends_with('\n') {
            ""
        } else {
            "\n"
        };
        let cases = Self::parse(&format!("{before}{gap}{line}\n"))?.cases.len();

        let unwritten = |error: std::io::Error| {
            CaseError::new(CaseErrorKind::NotWritten {
                why: error.to_string(),
            })
        };
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(unwritten)?;
        file.write_all(format!("{gap}{line}\n").as_bytes())
            .map_err(unwritten)?;
        Ok(KeptCase { id, cases })
    }
}

/// `wanted`, or `wanted-2`, `wanted-3` and so on: the first that no case of
/// `dataset` has.
fn free_id(wanted: &str, dataset: &Dataset) -> String {
    let taken = |id: &str| dataset.cases.iter().any(|case| case.id == id);
    if !taken(wanted) {
        return wanted.to_string();
    }
    (2_usize..)
        .map(|n| format!("{wanted}-{n}"))
        .find(|id| !taken(id))
        .unwrap_or_else(|| wanted.to_string())
}

/// What is wrong with a line, without the parser's own count of lines: it
/// was given this one alone.
fn in_the_line(error: &serde_json::Error) -> String {
    let said = error.to_string();
    let place = format!(" at line {} column {}", error.line(), error.column());
    match said.strip_suffix(&place) {
        Some(why) => format!("{why} (column {})", error.column()),
        None => said,
    }
}

/// Reads the case on one line, or says what is wrong with it. A case
/// without an ID is named for the line it is on.
fn read(line: &str, number: usize) -> Result<Case, CaseErrorKind> {
    let mut written: Value =
        serde_json::from_str(line).map_err(|error| CaseErrorKind::NotJson {
            why: in_the_line(&error),
        })?;
    if !written.is_object() {
        let why = "a case has to be one object".to_string();
        return Err(CaseErrorKind::NotACase { why });
    }
    // From the text and not from the value, which has one of two equal keys
    // only: a check would be gone without a word.
    let parsed: Line = serde_json::from_str(line).map_err(|error| CaseErrorKind::NotACase {
        why: in_the_line(&error),
    })?;
    let id = match parsed.id {
        None | Some(Value::Null) => number.to_string(),
        Some(Value::String(id)) if !id.trim().is_empty() => id,
        Some(Value::Number(id)) => id.to_string(),
        Some(_) => return Err(CaseErrorKind::IdNotNamed),
    };
    if !parsed.history.is_empty() && parsed.input.is_none() {
        return Err(CaseErrorKind::HistoryWithoutInput);
    }
    check(&parsed.history)?;
    // What was made from a run says which one.
    let is_by_hand = written["meta"]["from_run"].is_null();
    let nothing = || is_by_hand.then(Vec::new);
    // A grader is handed the case with the id it has in the results.
    written["id"] = Value::String(id.clone());
    Ok(Case {
        id,
        input: parsed.input,
        params: parsed
            .params
            .into_iter()
            .map(|(name, value)| (name, as_parameter(value)))
            .collect(),
        history: parsed.history,
        known_files: parsed.known_files.or_else(nothing),
        expect: parsed.expect,
        written,
    })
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

    fn parse(text: &str) -> Result<Vec<Case>, String> {
        Dataset::parse(text)
            .map(|dataset| dataset.cases)
            .map_err(|error| error.to_string())
    }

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
    fn checks_of_another_shape_are_told_what_shape_they_need() {
        let one = parse(r#"{"input": "a", "expect": [{"contains": "x"}]}"#)
            .expect_err("a list is no set of checks");
        assert!(one.contains("`expect` to be one object"), "{one}");
        assert!(one.contains(r#"{"contains": "5 days"}"#), "{one}");
        let bare = Expect::from_json(&serde_json::json!("x")).expect_err("nor is a text");
        assert!(
            bare.to_string().contains("`expect` to be one object"),
            "{bare}"
        );

        let nested = parse(r#"{"input": "a", "expect": {"contains": {"text": "x"}}}"#)
            .expect_err("a check needs texts");
        assert!(nested.contains("a text or a list of texts"), "{nested}");
    }

    #[test]
    fn a_check_that_is_there_twice_is_refused() {
        let twice = parse(r#"{"input": "a", "expect": {"contains": "a", "contains": "b"}}"#)
            .expect_err("one of the two would not be checked");

        assert!(twice.contains("duplicate field `contains`"), "{twice}");
        assert!(!twice.contains("at line"), "{twice}");
        let list = parse(r#"["a", "b"]"#).expect_err("a list is no case");
        assert!(list.contains("one object"), "{list}");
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

    #[test]
    fn checks_are_written_as_they_are_read() {
        let checks = serde_json::json!({
            "contains": "5 days",
            "equals": "It takes 5 days.",
            "json": { "days": 5 },
            "not_contains": ["sorry", "cannot"],
            "regex": "^It",
            "tools_called": ["lookup", "bash"],
            "tools_not_called": "write_file",
        });
        let expect = Expect::from_json(&checks).expect("the checks read");

        assert_eq!(serde_json::to_value(&expect).expect("they write"), checks);
        assert_eq!(
            serde_json::to_value(Expect::default()).expect("they write"),
            serde_json::json!({})
        );
    }

    #[test]
    fn a_second_case_for_a_turn_is_kept_under_a_number() {
        let used = Dataset::parse("{\"id\": \"refund\"}\n{\"id\": \"refund-2\"}")
            .expect("the dataset reads");
        assert_eq!(free_id("cancel", &used), "cancel");
        assert_eq!(free_id("refund", &used), "refund-3");
    }
}
