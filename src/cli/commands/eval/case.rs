//! The `case` command -- turn the record of a run into a case `eval` runs.
//!
//! A run that went wrong in production left a record. This reads the input
//! that run was given and writes it as one line of a dataset, with the
//! checks the answer should have met. From then on `eval` runs the job on
//! that input again and says whether it is right.
//!
//! Only the input moves from the record to the case: what was piped in and
//! the template parameters. The answer, the tool results, the system prompt
//! and the configuration stay behind, because a dataset is committed and
//! read by people who never saw the record.

use super::dataset;
use crate::cli::error::CliError;
use crate::cli::output::OutputWriter;
use crate::cli::redact;
use crate::cli::runtime::CliRuntime;
use crate::cli::ConfigSource;
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};

/// Options for the case command.
#[derive(Debug, clap::Args)]
pub struct CaseArgs {
    /// The run record to make a case from, as `run-job --record` or
    /// `eval --out` wrote it.
    pub record: PathBuf,

    /// What the answer has to satisfy, as a JSON object in the dataset's
    /// own `expect` format, such as '{"contains": "5 days"}'.
    #[arg(long, value_name = "JSON", value_parser = an_expectation)]
    pub expect: Option<Value>,

    /// Write the case with no checks. `eval` then needs --grader to judge it.
    #[arg(long, conflicts_with = "expect")]
    pub unchecked: bool,

    /// The case's id. Defaults to the id of the run.
    #[arg(long, value_name = "ID")]
    pub id: Option<String>,

    /// The dataset to add the case to. Created when it does not exist.
    /// Without this the case is only printed.
    #[arg(long, value_name = "FILE")]
    pub dataset: Option<PathBuf>,

    /// Keep the input exactly as the run was given it. Without this, values
    /// marked as credentials are replaced with `[redacted]`.
    #[arg(long)]
    pub as_recorded: bool,
}

fn an_expectation(text: &str) -> Result<Value, String> {
    match serde_json::from_str::<Value>(text) {
        Ok(value) if value.is_object() => Ok(value),
        Ok(_) => Err("must be a JSON object, such as '{\"contains\": \"5 days\"}'".to_string()),
        Err(error) => Err(format!("is not JSON: {error}")),
    }
}

/// One line of a dataset, in the order a person reads it.
#[derive(Debug, Serialize)]
struct NewCase {
    id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    input: Option<String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    params: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    expect: Option<Value>,
    meta: Origin,
}

/// Where a case came from. `eval` does not read it.
#[derive(Debug, Serialize)]
struct Origin {
    /// The id of the run the input was taken from.
    from_run: String,
    /// The job that run was of.
    job: String,
    /// How that run ended: `completed`, `failed` or `running`.
    #[serde(skip_serializing_if = "Option::is_none")]
    run_status: Option<String>,
}

/// A case made from a record, and what making it found.
#[derive(Debug)]
struct Made {
    case: NewCase,
    /// How many values were replaced with `[redacted]`.
    removed: usize,
    /// How many values that only look generated were kept.
    generated: usize,
    /// How many images the run was sent, which a case cannot hold.
    images: usize,
}

/// What shapes a case besides the record.
struct Shape<'a> {
    id: Option<&'a str>,
    expect: Option<&'a Value>,
    /// Credentials to remove, or `None` to keep the input as recorded.
    credentials: Option<&'a [String]>,
}

/// Makes a case from a run record. `Err` says why the record cannot be one.
fn from_record(record: &Value, shape: &Shape<'_>) -> Result<Made, String> {
    let meta = &record["meta"];
    let (Some(job), Some(input)) = (meta["job"].as_str(), meta["input"].as_object()) else {
        return Err(
            "it is not the record of a job: it has no meta.job and meta.input. Records come \
             from `run-job --record` and `eval --out`"
                .to_string(),
        );
    };
    // A turn of a chat answers a conversation, and a case holds one
    // message. Run alone, the message would be a different test.
    if meta["command"].as_str() == Some("chat") {
        return Err(
            "it is the record of a turn of an interactive chat. A case holds one input, \
             and this turn also depended on the conversation before it, so a case made \
             from it would not test the same thing"
                .to_string(),
        );
    }
    let run = meta["id"].as_str().unwrap_or_default();
    let id = match shape.id {
        Some(id) => id.to_string(),
        None if run.is_empty() => {
            return Err("it has no run id to name the case after; pass --id".to_string())
        }
        None => run.to_string(),
    };

    let mut removed = 0;
    let mut generated = 0;
    let mut kept = |name: Option<&str>, text: &str| -> String {
        let Some(known) = shape.credentials else {
            return text.to_string();
        };
        // A parameter named like a credential is one, whatever it holds.
        if name.is_some_and(redact::is_secret_name) && !text.is_empty() {
            removed += 1;
            return redact::REDACTED.to_string();
        }
        let found = redact::prose(text, known);
        removed += found.removed;
        generated += found.generated;
        found.text
    };
    let stdin = input.get("stdin").and_then(Value::as_str);
    let text = stdin.map(|text| kept(None, text));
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
            (name.clone(), kept(Some(name), &value))
        })
        .collect();
    if text.is_none() && params.is_empty() {
        return Err("the run was given no input and no parameters".to_string());
    }

    Ok(Made {
        case: NewCase {
            id,
            input: text,
            params,
            expect: shape.expect.cloned(),
            meta: Origin {
                from_run: run.to_string(),
                job: job.to_string(),
                run_status: meta["status"].as_str().map(str::to_string),
            },
        },
        removed,
        generated,
        images: images_in(&record["rounds"][0]),
    })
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

/// Execute the case command.
pub fn execute<'a>(
    args: &CaseArgs,
    output: &OutputWriter,
    config_path: impl Into<ConfigSource<'a>>,
) -> Result<(), CliError> {
    if args.expect.is_none() && !args.unchecked {
        return Err(CliError::request(
            "a case needs to say what a right answer is: pass --expect with the checks, such \
             as --expect '{\"contains\": \"5 days\"}', or --unchecked for a case that \
             `eval --grader` will judge",
        ));
    }
    let unusable = |problem: &dyn std::fmt::Display| {
        CliError::request(format!("record '{}': {problem}", args.record.display()))
    };
    let text = std::fs::read_to_string(&args.record).map_err(|error| unusable(&error))?;
    let record: Value = serde_json::from_str(&text)
        .map_err(|error| unusable(&format!("it is not JSON: {error}")))?;

    // The provider keys this machine is configured with are removed
    // wherever they stand. A record made elsewhere, or with no config in
    // reach, is still cleaned of what is marked as a credential.
    let known = (!args.as_recorded).then(|| provider_keys(config_path.into()));
    let made = from_record(
        &record,
        &Shape {
            id: args.id.as_deref(),
            expect: args.expect.as_ref(),
            credentials: known.as_deref(),
        },
    )
    .map_err(|problem| unusable(&problem))?;

    let line = serde_json::to_string(&made.case)
        .map_err(|error| CliError::request(format!("could not write the case: {error}")))?;
    // Read back the way `eval` will read it, so a check that is misspelled
    // or a pattern that does not compile stops here.
    dataset::parse(&line).map_err(|problem| {
        CliError::request(format!(
            "the case is not one `eval` can run: {}",
            problem.trim_start_matches("line 1: ")
        ))
    })?;
    let cases = match &args.dataset {
        Some(path) => Some(add(path, &line)?),
        None => None,
    };

    output.write_line(&line)?;
    for note in notes(args, &made, cases) {
        let _ = output.status(&note);
    }
    Ok(())
}

/// The API keys of the configured providers, when a config can be read.
fn provider_keys(source: ConfigSource<'_>) -> Vec<String> {
    CliRuntime::load_config(source)
        .map(|(config, _, _)| {
            config
                .providers
                .values()
                .map(crate::config::NamedProviderConfig::resolve_api_key)
                .filter(|key| !key.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

/// Adds `line` to the dataset at `path` and returns how many cases it then
/// holds. The whole dataset is read first: a case is only added to a
/// dataset `eval` can read, under an id it does not already use.
fn add(path: &Path, line: &str) -> Result<usize, CliError> {
    let unusable = |problem: &dyn std::fmt::Display| {
        CliError::request(format!("dataset '{}': {problem}", path.display()))
    };
    let before = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(error) => return Err(unusable(&error)),
    };
    let gap = if before.is_empty() || before.ends_with('\n') {
        ""
    } else {
        "\n"
    };
    let after = format!("{before}{gap}{line}\n");
    let cases = dataset::parse(&after).map_err(|problem| unusable(&problem))?;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|error| unusable(&error))?;
    file.write_all(format!("{gap}{line}\n").as_bytes())
        .map_err(|error| unusable(&error))?;
    Ok(cases.len())
}

/// What the person is told beside the case itself.
fn notes(args: &CaseArgs, made: &Made, cases: Option<usize>) -> Vec<String> {
    let mut notes = Vec::new();
    let job = &made.case.meta.job;
    match (&args.dataset, cases) {
        (Some(path), Some(cases)) => notes.push(format!(
            "added case '{}' to {} ({cases} in all). Run it with: {} eval {job} \
             --dataset {}",
            made.case.id,
            path.display(),
            crate::cli::program_name(),
            path.display()
        )),
        _ => notes.push(format!(
            "a case for the job '{job}'. Add it to a dataset with --dataset FILE"
        )),
    }
    if made.removed > 0 {
        notes.push(format!(
            "{} replaced with [redacted] in the input: marked as a credential. The case no \
             longer holds exactly what the run was given; --as-recorded keeps it",
            values(made.removed)
        ));
    }
    if made.generated > 0 {
        notes.push(format!(
            "{} kept that could be an id, a hash or a key. Check before you commit the dataset",
            values(made.generated)
        ));
    }
    if made.images > 0 {
        notes.push(format!(
            "the run was also sent {} image(s), which a case cannot hold",
            made.images
        ));
    }
    notes.push(
        "the case holds what the run was given, private data included. Read it before you \
         commit the dataset"
            .to_string(),
    );
    notes
}

fn values(count: usize) -> String {
    if count == 1 {
        "1 value".to_string()
    } else {
        format!("{count} values")
    }
}

#[cfg(test)]
mod tests {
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

    fn made(record: &Value, shape: &Shape<'_>) -> Made {
        from_record(record, shape).expect("the record makes a case")
    }

    const CLEANED: Shape<'static> = Shape {
        id: None,
        expect: None,
        credentials: Some(&[]),
    };

    #[test]
    fn a_case_takes_the_runs_input_and_nothing_else_from_the_record() {
        let expect = json!({ "contains": "5 days" });
        let made = made(
            &record(),
            &Shape {
                expect: Some(&expect),
                ..CLEANED
            },
        );

        assert_eq!(
            serde_json::to_value(&made.case).expect("it serializes"),
            json!({
                "id": "turn_01abc",
                "input": "Where is my refund?",
                "params": { "tier": "Gold" },
                "expect": { "contains": "5 days" },
                "meta": { "from_run": "turn_01abc", "job": "support", "run_status": "completed" }
            })
        );
        // The answer, the tool results and the system prompt stay behind.
        let line = serde_json::to_string(&made.case).expect("it serializes");
        for left_behind in ["4111", "private row", "Be brief"] {
            assert!(!line.contains(left_behind), "{line}");
        }
    }

    #[test]
    fn the_case_is_one_eval_reads_back() {
        let expect = json!({ "regex": "(?i)refund", "tools_called": ["lookup"] });
        let made = made(
            &record(),
            &Shape {
                id: Some("refund-status"),
                expect: Some(&expect),
                ..CLEANED
            },
        );

        let line = serde_json::to_string(&made.case).expect("it serializes");
        let cases = dataset::parse(&line).expect("eval reads the case");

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
        let known = ["plainlookingsecret".to_string()];

        let made = made(
            &record,
            &Shape {
                credentials: Some(&known),
                ..CLEANED
            },
        );

        assert_eq!(
            made.case.input.as_deref(),
            Some(
                "It says 401 for Authorization: Bearer [redacted]. Order \
                 3f2c9a7e-51b4-4c8d-9e2a-7b6d5c4f3a21, key [redacted]."
            )
        );
        assert_eq!(made.case.params["api_key"], "[redacted]");
        assert_eq!(made.case.params["tier"], "Gold");
        assert_eq!(made.removed, 3);
        // The order number stays, and is pointed out.
        assert_eq!(made.generated, 1);
    }

    #[test]
    fn the_input_can_be_kept_exactly_as_it_was_recorded() {
        let mut record = record();
        record["meta"]["input"]["stdin"] = json!("token=abcd1234efgh please");

        let made = made(
            &record,
            &Shape {
                credentials: None,
                ..CLEANED
            },
        );

        assert_eq!(
            made.case.input.as_deref(),
            Some("token=abcd1234efgh please")
        );
        assert_eq!(made.removed, 0);
    }

    #[test]
    fn a_turn_of_a_chat_is_not_made_into_a_case() {
        let mut record = record();
        record["meta"]["command"] = json!("chat");
        record["meta"]["job"] = json!("chat");
        let refused = from_record(&record, &CLEANED).map(|_| ());
        assert!(
            matches!(&refused, Err(why) if why.contains("a turn of an interactive chat")),
            "{refused:?}"
        );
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
                "pass --id",
            ),
        ] {
            let refused = from_record(&not_a_record, &CLEANED).expect_err("it is refused");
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

        assert_eq!(made(&record, &CLEANED).images, 1);
        assert_eq!(made(&super::tests::record(), &CLEANED).images, 0);
    }
}
