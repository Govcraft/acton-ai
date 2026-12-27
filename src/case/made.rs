//! Making a case from the record of a run.
//!
//! Only the input moves from the record to the case: what was asked, the
//! template parameters and, for a turn of a conversation, what was said
//! before it. The answer, the tool results, the system prompt and the
//! configuration stay behind, because a dataset is committed and read by
//! people who never saw the record.

use std::collections::BTreeMap;

use serde::Serialize;
use serde_json::Value;

use super::{Case, CaseError, CaseErrorKind, Expect, Said, Speaker};
use crate::config::redact;
use crate::record::RunRecord;
use crate::secrets::Secrets;

/// How a case is made from a record.
///
/// Values marked as credentials are taken out of the case, always.
#[derive(Debug, Clone, Default)]
pub struct CaseOptions {
    id: Option<String>,
    expect: Option<Expect>,
    secrets: Secrets,
    as_recorded: bool,
}

impl CaseOptions {
    /// A case named after its run, with no checks.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Names the case.
    #[must_use]
    pub fn named(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// Says what a right answer has to satisfy.
    #[must_use]
    pub fn checking(mut self, expect: Expect) -> Self {
        self.expect = Some(expect);
        self
    }

    /// Takes `secrets` out of what the run was given, and refuses a check
    /// or a name that holds one. The ones a runtime knows come from
    /// [`ActonAI::secrets`](crate::facade::ActonAI::secrets).
    ///
    /// A record that [`TurnRecords`](crate::record::TurnRecords) made no
    /// longer holds them. One that comes from elsewhere can.
    #[must_use]
    pub fn without_secrets(mut self, secrets: Secrets) -> Self {
        self.secrets = secrets;
        self
    }

    /// Keeps the input exactly as it was recorded, credentials included.
    /// For a case that is run at once and not written anywhere.
    #[must_use]
    pub(crate) fn with_credentials(mut self) -> Self {
        self.as_recorded = true;
        self
    }
}

/// A case made from a record, and what making it found.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct MadeCase {
    /// The case.
    pub case: Case,
    /// Where it came from.
    pub origin: CaseOrigin,
    /// How many values were taken out as credentials.
    pub removed: usize,
    /// How many values were kept that could be an ID, a hash or a key. A
    /// person should look at them before the dataset is shared.
    pub generated: usize,
    /// How many images the run was sent, which a case cannot hold.
    pub images: usize,
    /// The tools a conversation's turn called that ask before they run,
    /// each once. An evaluation has nobody to ask.
    pub asks_first: Vec<String>,
}

/// Where a case came from, which its line keeps under `meta`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct CaseOrigin {
    /// The ID of the run the input was taken from: a turn's own ID.
    pub from_run: String,
    /// The job that run was of. `chat` for a turn of a conversation.
    pub job: String,
    /// How that run ended: `completed`, `failed` or `running`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_status: Option<String>,
    /// The provider that run's first request went to: what it really ran
    /// on, which a chat can change as it goes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    /// The model that request was answered by.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The ID of the setup the run was made with, when its record has one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub setup: Option<String>,
    /// The tools a conversation's turn called whose answers change from day
    /// to day, such as a web search. `eval` runs a case without them unless
    /// its job names them, and reads this to say so.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub live_tools: Vec<String>,
}

/// One line of a dataset, in the order a person reads it.
#[derive(Serialize)]
struct Line<'a> {
    id: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    input: Option<&'a str>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    params: BTreeMap<&'a str, &'a str>,
    #[serde(skip_serializing_if = "<[Said]>::is_empty")]
    history: &'a [Said],
    #[serde(skip_serializing_if = "Option::is_none")]
    expect: Option<&'a Expect>,
    meta: &'a CaseOrigin,
}

impl MadeCase {
    /// The case's ID.
    pub(super) fn id(&self) -> &str {
        &self.case.id
    }

    /// The case as one line of a dataset, without the line's end.
    #[must_use]
    pub fn line(&self) -> String {
        self.line_as(self.id())
    }

    /// The line under another ID.
    pub(super) fn line_as(&self, id: &str) -> String {
        // Text, numbers and maps with text keys always serialize, so the
        // empty line is never returned. It would be no case.
        serde_json::to_string(&line(&self.case, id, &self.origin)).unwrap_or_default()
    }
}

impl Case {
    /// Makes a case from the record of a run: a turn that
    /// [`TurnRecords`](crate::record::TurnRecords) recorded, or a job's run.
    ///
    /// The case of a conversation's turn takes along what was said before
    /// it, because its message alone would be a different test. The system
    /// prompt belongs to the setup under test and stays out.
    ///
    /// # Errors
    ///
    /// When the record does not say what the run was asked, when the
    /// conversation before it holds a message that a case cannot, or when
    /// the case is given a blank ID. When a check or the ID holds one of
    /// the [secrets](CaseOptions::without_secrets).
    pub fn from_record(record: &RunRecord, options: CaseOptions) -> Result<MadeCase, CaseError> {
        let recorded = serde_json::to_value(record).map_err(|error| {
            CaseError::new(CaseErrorKind::NotRead {
                why: error.to_string(),
            })
        })?;
        Self::from_json(&recorded, options)
    }

    /// Makes a case from a record as its file holds it, whichever version
    /// wrote the file.
    ///
    /// # Errors
    ///
    /// As [`from_record`](Self::from_record).
    pub fn from_json(record: &Value, options: CaseOptions) -> Result<MadeCase, CaseError> {
        make(record, options)
    }
}

/// `case` as its line has it, under `id`.
fn line<'a>(case: &'a Case, id: &'a str, origin: &'a CaseOrigin) -> Line<'a> {
    Line {
        id,
        input: case.input.as_deref(),
        params: case
            .params
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_str()))
            .collect(),
        history: &case.history,
        expect: Some(&case.expect).filter(|expect| !expect.is_empty()),
        meta: origin,
    }
}

/// A value of a record as text, unless it is missing or empty.
fn named(value: &Value) -> Option<String> {
    value
        .as_str()
        .filter(|text| !text.is_empty())
        .map(str::to_string)
}

/// Takes credentials out of the texts of a case, and counts them.
struct Cleaning {
    /// The keys to look for, or `None` to keep every text as recorded.
    keys: Option<Vec<String>>,
    removed: usize,
    generated: usize,
}

impl Cleaning {
    /// `text` without the credentials in it. A parameter that is named like
    /// a credential is one, whatever it holds.
    fn clean(&mut self, name: Option<&str>, text: &str) -> String {
        let Some(keys) = &self.keys else {
            return text.to_string();
        };
        if name.is_some_and(redact::is_secret_name) && !text.is_empty() {
            self.removed += 1;
            return redact::REDACTED.to_string();
        }
        let found = redact::prose(text, keys);
        self.removed += found.removed;
        self.generated += found.generated;
        found.text
    }
}

/// Whether the person said something to the model while the run went on.
fn heard_more_while_it_ran(record: &Value) -> bool {
    let rounds = record["rounds"].as_array();
    rounds.into_iter().flatten().any(|round| {
        round["said_meanwhile"]
            .as_array()
            .is_some_and(|said| !said.is_empty())
    })
}

/// Refuses a check or a name that holds a known secret. In the input a
/// secret can be replaced, and the question is still the same one. A check
/// with a word replaced checks something else.
fn no_secret_in(options: &CaseOptions) -> Result<(), CaseError> {
    let refused = |kind| Err(CaseError::new(kind));
    if options
        .id
        .as_ref()
        .is_some_and(|id| options.secrets.are_in_text(id))
    {
        return refused(CaseErrorKind::SecretInTheName);
    }
    let expect = options
        .expect
        .as_ref()
        .map(|expect| serde_json::to_value(expect).unwrap_or_default());
    if expect.is_some_and(|expect| options.secrets.are_in(&expect)) {
        return refused(CaseErrorKind::SecretInTheCheck);
    }
    Ok(())
}

/// Makes a case from a run record.
fn make(record: &Value, options: CaseOptions) -> Result<MadeCase, CaseError> {
    if !options.as_recorded {
        no_secret_in(&options)?;
    }
    let meta = &record["meta"];
    let (Some(job), Some(input)) = (meta["job"].as_str(), meta["input"].as_object()) else {
        return Err(CaseError::new(CaseErrorKind::NotAJobsRecord));
    };
    if heard_more_while_it_ran(record) {
        return Err(CaseError::new(CaseErrorKind::SaidWhileItRan));
    }
    // A turn of a chat answers a conversation. Run alone, its message
    // would be a different test, so the case takes what was said before it.
    let chat = meta["command"].as_str() == Some("chat");
    let earlier = if chat {
        said_before(record)?
    } else {
        Vec::new()
    };
    let run = meta["id"].as_str().unwrap_or_default();
    let id = match options.id {
        // A dataset with it would not read back.
        Some(id) if id.trim().is_empty() => return Err(CaseError::new(CaseErrorKind::IdNotNamed)),
        Some(id) => id,
        None if run.is_empty() => return Err(CaseError::new(CaseErrorKind::NoId)),
        None => run.to_string(),
    };

    let mut cleaning = Cleaning {
        keys: (!options.as_recorded).then(|| options.secrets.to_vec()),
        removed: 0,
        generated: 0,
    };
    let text = input
        .get("stdin")
        .and_then(Value::as_str)
        .map(|text| cleaning.clean(None, text));
    let params: BTreeMap<String, String> = input
        .get("params")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .map(|(name, value)| {
            let value = match value {
                Value::String(text) => text.clone(),
                other => other.to_string(),
            };
            (name.clone(), cleaning.clean(Some(name), &value))
        })
        .collect();
    if text.is_none() && params.is_empty() {
        return Err(CaseError::new(CaseErrorKind::NothingAsked));
    }
    let history = earlier
        .into_iter()
        .map(|said| Said {
            role: said.role,
            content: cleaning.clean(None, &said.content),
        })
        .collect();

    // A job says itself which of these tools it has, so only a chat's turn
    // has any to point out.
    let called: Vec<&str> = record["tool_calls"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|_| chat)
        .filter_map(|call| call["name"].as_str())
        .collect();
    // In the order the tools are listed, each once, however often called.
    let live_tools = crate::tools::builtins::CHANGES_BY_THE_DAY
        .into_iter()
        .filter(|tool| called.contains(tool))
        .map(str::to_string)
        .collect();
    let mut asks_first: Vec<String> = Vec::new();
    for name in called {
        if crate::approval::needs_approval(name) && !asks_first.iter().any(|had| had == name) {
            asks_first.push(name.to_string());
        }
    }

    let origin = CaseOrigin {
        from_run: run.to_string(),
        job: job.to_string(),
        run_status: meta["status"].as_str().map(str::to_string),
        provider: named(&record["rounds"][0]["provider"]),
        model: named(&record["rounds"][0]["model"]),
        setup: named(&meta["setup"]["id"]),
        live_tools,
    };
    let mut case = Case {
        id,
        input: text,
        params: params.into_iter().collect(),
        history,
        expect: options.expect.unwrap_or_default(),
        written: Value::Null,
    };
    case.written = serde_json::to_value(line(&case, &case.id, &origin)).unwrap_or_default();
    Ok(MadeCase {
        case,
        origin,
        removed: cleaning.removed,
        generated: cleaning.generated,
        images: images_in(&record["rounds"][0]),
        asks_first,
    })
}

/// What a turn of a chat was sent before its own message, oldest first.
///
/// The turn's first request holds it: the system prompt, which is the
/// setup's and stays out of a case, then what the person and the model
/// said, then the turn's message. A turn that reached no model has no
/// request, and its record's messages hold the same up to that message.
pub(crate) fn said_before(record: &Value) -> Result<Vec<Said>, CaseError> {
    let (before, _) = sent_first(record)?;
    let mut earlier = Vec::new();
    for message in before {
        let role = match message["role"].as_str() {
            Some("system") => continue,
            Some("user") => Speaker::User,
            Some("assistant") => Speaker::Assistant,
            other => {
                return Err(CaseError::new(CaseErrorKind::RoleNotKept {
                    role: other.map(str::to_string),
                }))
            }
        };
        let content = text_of(&message["content"]);
        if !content.is_empty() {
            earlier.push(Said::new(role, content));
        }
    }
    Ok(earlier)
}

/// The turn's message as it was sent, and the messages before it.
pub(super) fn sent_first(record: &Value) -> Result<(&[Value], &Value), CaseError> {
    let first = &record["rounds"][0];
    let sent = match first["messages_added"].as_array() {
        Some(sent) if first["messages_carried"].as_u64() == Some(0) => sent,
        _ => record["messages"]
            .as_array()
            .ok_or_else(|| CaseError::new(CaseErrorKind::NoMessages))?,
    };
    let ours = sent
        .iter()
        .rposition(|message| message["role"].as_str() == Some("user"))
        .ok_or_else(|| CaseError::new(CaseErrorKind::NoMessageOfThePerson))?;
    Ok((&sent[..ours], &sent[ours]))
}

/// The text of a recorded message: its content when that is text, or its
/// text parts joined. Images are counted apart and a case cannot hold them.
pub(crate) fn text_of(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| part["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// How many images a recorded request carried, at any depth.
fn images_in(value: &Value) -> usize {
    match value {
        Value::Object(fields) => {
            usize::from(fields.get("type").and_then(Value::as_str) == Some("image"))
                + fields.values().map(images_in).sum::<usize>()
        }
        Value::Array(items) => items.iter().map(images_in).sum(),
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::super::Dataset;
    use super::*;
    use serde_json::json;

    fn record() -> Value {
        json!({
            "schemaVersion": 1,
            "meta": {
                "id": "turn_01abc",
                "command": "run-job",
                "job": "support",
                "status": "completed",
                "answer": { "text": "It was refunded to card 4111 1111 1111 1111." },
                "input": {
                    "stdin": "Where is my refund?",
                    "params": { "tier": "Gold" }
                },
                "config": { "effective": { "providers": { "main": { "api_key": "[redacted]" } } } }
            },
            "rounds": [{ "messages": [{ "role": "system", "content": "Be brief." }] }],
            "tool_calls": [{ "name": "lookup", "result": { "ok": "private row" } }]
        })
    }

    fn made(record: &Value, options: CaseOptions) -> MadeCase {
        make(record, options).expect("the record makes a case")
    }

    fn checks(checks: Value) -> Expect {
        Expect::from_json(&checks).expect("the checks read")
    }

    /// The case's line, as JSON.
    fn written(made: &MadeCase) -> Value {
        serde_json::from_str(&made.line()).expect("a line is JSON")
    }

    #[test]
    fn a_case_takes_the_runs_input_and_nothing_else_from_the_record() {
        let expect = checks(json!({ "contains": "5 days" }));
        let made = made(&record(), CaseOptions::new().checking(expect));

        assert_eq!(
            written(&made),
            json!({
                "id": "turn_01abc",
                "input": "Where is my refund?",
                "params": { "tier": "Gold" },
                "expect": { "contains": "5 days" },
                "meta": { "from_run": "turn_01abc", "job": "support", "run_status": "completed" }
            })
        );
        // The answer, the tool results and the system prompt stay behind.
        let line = made.line();
        for left_behind in ["4111", "private row", "Be brief"] {
            assert!(!line.contains(left_behind), "{line}");
        }
    }

    #[test]
    fn the_case_is_one_eval_reads_back() {
        let expect = checks(json!({ "regex": "(?i)refund", "tools_called": ["lookup"] }));
        let made = made(
            &record(),
            CaseOptions::new().named("refund-status").checking(expect),
        );

        let line = made.line();
        let cases = Dataset::parse(&line).expect("eval reads the case").cases;

        assert_eq!(cases[0].id, "refund-status");
        assert_eq!(cases[0].input.as_deref(), Some("Where is my refund?"));
        assert_eq!(cases[0].params, [("tier".to_string(), "Gold".to_string())]);
        assert!(!cases[0].expect.is_empty());
    }

    #[test]
    fn credentials_in_the_input_do_not_reach_the_case() {
        let mut record = record();
        record["meta"]["input"] = json!({
            "stdin": "It says 401 for Authorization: Bearer abc123def456ghi789. Order \
                      3f2c9a7e-51b4-4c8d-9e2a-7b6d5c4f3a21, key plainlookingsecret.",
            "params": { "api_key": "hunter2", "tier": "Gold" }
        });
        let known = Secrets::new(["plainlookingsecret"]);

        let made = made(&record, CaseOptions::new().without_secrets(known));

        assert_eq!(
            made.case.input.as_deref(),
            Some(
                "It says 401 for Authorization: Bearer [redacted]. Order \
                 3f2c9a7e-51b4-4c8d-9e2a-7b6d5c4f3a21, key [redacted]."
            )
        );
        assert_eq!(written(&made)["params"]["api_key"], "[redacted]");
        assert_eq!(written(&made)["params"]["tier"], "Gold");
        assert_eq!(made.removed, 3);
        // The order number stays, and is pointed out.
        assert_eq!(made.generated, 1);
    }

    #[test]
    fn a_check_or_a_name_that_holds_a_key_makes_no_case_and_is_not_repeated() {
        let key = "sk-live.0123456789";
        let refusal = |options: CaseOptions| {
            let known = Secrets::new([key]);
            let options = options.without_secrets(known);
            let error = Case::from_json(&record(), options).expect_err("it is refused");
            for said in [error.to_string(), format!("{error:?}")] {
                assert!(!said.contains(key), "{said}");
            }
            error.kind
        };
        let checking = |expect: Value| {
            CaseOptions::new().checking(Expect::from_json(&expect).expect("checks"))
        };

        for expect in [
            json!({ "contains": ["5 days", format!("the key {key}")] }),
            json!({ "not_contains": key }),
            // As it is written in a pattern.
            json!({ "regex": "^sk-live\\.0123456789$" }),
            json!({ "tools_called": key }),
            json!({ "json": { "used": [{ key: true }] } }),
        ] {
            let kind = refusal(checking(expect));
            assert_eq!(kind, CaseErrorKind::SecretInTheCheck);
        }
        let named = checking(json!({ "contains": "5 days" })).named(format!("no-{key}"));
        assert_eq!(refusal(named), CaseErrorKind::SecretInTheName);
    }

    #[test]
    fn the_input_can_be_kept_exactly_as_it_was_recorded() {
        let mut record = record();
        record["meta"]["input"]["stdin"] = json!("token=abcd1234efgh please");

        let made = made(&record, CaseOptions::new().with_credentials());

        assert_eq!(
            made.case.input.as_deref(),
            Some("token=abcd1234efgh please")
        );
        assert_eq!(made.removed, 0);
    }

    #[test]
    fn a_turn_of_a_chat_takes_what_was_said_before_it() {
        let mut record = record();
        record["meta"]["command"] = json!("chat");
        record["meta"]["job"] = json!("chat");
        record["meta"]["input"] = json!({ "stdin": "And the comments?", "params": {} });
        record["rounds"] = json!([{
            "messages_carried": 0,
            "messages_added": [
                { "role": "system", "content": "Be brief." },
                { "role": "user", "content": "Count the lines. Authorization: Bearer sk-ant-abcdefghij1234567890" },
                { "role": "assistant", "content": [{ "type": "text", "text": "15 lines." }] },
                { "role": "user", "content": "And the comments?" }
            ]
        }]);

        // The turn ran on a provider the chat had moved to.
        record["rounds"][0]["provider"] = json!("second");
        record["rounds"][0]["model"] = json!("another-model");
        record["meta"]["setup"] = json!({ "id": "setup_01abc" });

        let made = made(&record, CaseOptions::new());
        let line = written(&made);

        assert_eq!(line["input"], "And the comments?");
        assert_eq!(line["meta"]["job"], "chat");
        assert_eq!(line["meta"]["provider"], "second");
        assert_eq!(line["meta"]["model"], "another-model");
        assert_eq!(line["meta"]["setup"], "setup_01abc");
        // The system prompt belongs to the setup under test, not the case.
        let history = line["history"].as_array().expect("history");
        assert_eq!(history.len(), 2, "{line}");
        assert_eq!(history[0]["role"], "user");
        assert!(
            !history[0]["content"]
                .as_str()
                .is_some_and(|said| said.contains("sk-ant-")),
            "{line}"
        );
        assert_eq!(
            history[1],
            json!({ "role": "assistant", "content": "15 lines." })
        );
        assert!(made.removed > 0);

        let read = Dataset::parse(&line.to_string())
            .expect("eval reads the case")
            .cases;
        assert_eq!(read[0].history.len(), 2);
    }

    #[test]
    fn a_chat_turn_that_searched_the_web_names_the_tool() {
        let mut record = record();
        record["meta"]["command"] = json!("chat");
        record["meta"]["job"] = json!("chat");
        record["rounds"] = json!([{
            "messages_carried": 0,
            "messages_added": [{ "role": "user", "content": "Where is my refund?" }]
        }]);
        assert!(made(&record, CaseOptions::new())
            .origin
            .live_tools
            .is_empty());

        record["tool_calls"] = json!([{ "name": "web_search", "result": { "ok": "…" } }]);
        let made = made(&record, CaseOptions::new());
        assert_eq!(made.origin.live_tools, ["web_search"]);
        assert_eq!(written(&made)["meta"]["live_tools"], json!(["web_search"]));
    }

    #[test]
    fn the_first_turn_of_a_chat_is_a_case_with_no_history() {
        let mut record = record();
        record["meta"]["command"] = json!("chat");
        record["meta"]["job"] = json!("chat");
        record["rounds"] = json!([{
            "messages_carried": 0,
            "messages_added": [
                { "role": "system", "content": "Be brief." },
                { "role": "user", "content": "Where is my refund?" }
            ]
        }]);

        let line = written(&made(&record, CaseOptions::new()));

        assert!(line.get("history").is_none(), "{line}");
    }

    #[test]
    fn a_chat_turn_that_reached_no_model_takes_the_conversation_from_its_messages() {
        let mut record = record();
        record["meta"]["command"] = json!("chat");
        record["meta"]["job"] = json!("chat");
        record["rounds"] = json!([]);
        record["messages"] = json!([
            { "role": "system", "content": "Be brief." },
            { "role": "user", "content": "Count the lines." },
            { "role": "assistant", "content": "15 lines." },
            { "role": "user", "content": "Where is my refund?" }
        ]);

        let line = written(&made(&record, CaseOptions::new()));

        assert_eq!(line["history"].as_array().map(Vec::len), Some(2), "{line}");
    }

    #[test]
    fn a_file_that_is_not_a_job_record_is_refused() {
        for (not_a_record, why) in [
            (
                json!({ "summary": {}, "cases": [] }),
                "not the record of a job",
            ),
            (
                json!({ "meta": { "job": "support" } }),
                "not the record of a job",
            ),
            (
                json!({ "meta": { "job": "support", "id": "turn_1", "input": { "params": {} } } }),
                "no input and no parameters",
            ),
            (
                json!({ "meta": { "job": "support", "input": { "stdin": "hi" } } }),
                "no run id to name the case after",
            ),
        ] {
            let refused = make(&not_a_record, CaseOptions::new()).expect_err("it is refused");
            let refused = refused.to_string();
            assert!(refused.contains(why), "{refused}");
        }
    }

    #[test]
    fn images_the_run_was_sent_are_counted() {
        let mut record = record();
        record["rounds"][0]["messages"] = json!([{
            "role": "user",
            "content": [
                { "type": "image", "media_type": "image/png", "data": "AAAA" },
                { "type": "text", "text": "What is this?" }
            ]
        }]);

        assert_eq!(made(&record, CaseOptions::new()).images, 1);
        assert_eq!(made(&super::tests::record(), CaseOptions::new()).images, 0);
    }

    #[test]
    fn a_chat_turn_names_the_tools_that_asked_first_and_each_once() {
        let mut record = record();
        record["tool_calls"] = json!([
            { "name": "bash", "result": { "ok": "…" } },
            { "name": "read_file", "result": { "ok": "…" } },
            { "name": "bash", "result": { "ok": "…" } },
        ]);
        // A job says itself what its tools may do.
        assert!(made(&record, CaseOptions::new()).asks_first.is_empty());

        record["meta"]["command"] = json!("chat");
        record["rounds"] = json!([{
            "messages_carried": 0,
            "messages_added": [{ "role": "user", "content": "Where is my refund?" }]
        }]);
        assert_eq!(made(&record, CaseOptions::new()).asks_first, ["bash"]);
    }

    #[test]
    fn a_made_case_is_the_one_its_line_holds() {
        let made = made(
            &record(),
            CaseOptions::new().checking(checks(json!({ "contains": ["5 days", "card"] }))),
        );

        let read = Dataset::parse(&made.line())
            .expect("eval reads the case")
            .cases;

        assert_eq!(read, [made.case]);
    }

    #[test]
    fn a_run_that_heard_more_while_it_ran_is_no_case() {
        let mut record = record();
        record["rounds"] = json!([{}, {"said_meanwhile": ["use tabs"]}]);
        let refused = Case::from_json(&record, CaseOptions::new()).unwrap_err();
        assert_eq!(refused.kind, CaseErrorKind::SaidWhileItRan);
    }

    #[test]
    fn a_case_cannot_have_a_blank_id() {
        let refused = make(&record(), CaseOptions::new().named("  ")).expect_err("it is refused");
        assert_eq!(refused.kind, CaseErrorKind::IdNotNamed);
    }
}
