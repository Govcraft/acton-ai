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
use crate::cli::commands::run_job::AsRecorded;
use crate::cli::error::CliError;
use crate::cli::output::OutputWriter;
use crate::cli::runtime::CliRuntime;
use crate::cli::ConfigSource;
use crate::config::redact;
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
    /// What was said before the input, for a case made from a turn of a
    /// chat.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    history: Vec<Earlier>,
    #[serde(skip_serializing_if = "Option::is_none")]
    expect: Option<Value>,
    meta: Origin,
}

/// One earlier message, as a dataset holds it.
#[derive(Debug, Serialize)]
struct Earlier {
    role: &'static str,
    content: String,
}

/// Where a case came from. `eval` reads only `live_tools` of it.
#[derive(Debug, Serialize)]
struct Origin {
    /// The id of the run the input was taken from.
    from_run: String,
    /// The job that run was of.
    job: String,
    /// How that run ended: `completed`, `failed` or `running`.
    #[serde(skip_serializing_if = "Option::is_none")]
    run_status: Option<String>,
    /// The provider that run's first request went to: what it really ran
    /// on, which a chat can change as it goes.
    #[serde(skip_serializing_if = "Option::is_none")]
    provider: Option<String>,
    /// The model that request was answered by.
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    /// The id of the setup the run was made with, when its record has one.
    #[serde(skip_serializing_if = "Option::is_none")]
    setup: Option<String>,
    /// The tools that run called whose answers change from day to day.
    /// `eval` reads this, to say when it runs the case without them.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    live_tools: Vec<String>,
}

/// A value of a record as text, unless it is missing or empty.
fn named(value: &Value) -> Option<String> {
    value
        .as_str()
        .filter(|text| !text.is_empty())
        .map(str::to_string)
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
    /// The [tools whose answers change from day to
    /// day](crate::tools::builtins::CHANGES_BY_THE_DAY) that a chat turn
    /// called, which `eval chat` does not
    /// offer.
    live: Vec<String>,
    /// The tools a chat turn called that wait for a yes, each once. In
    /// the chat somebody could say it. In `eval` nobody can.
    asked_for: Vec<String>,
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
    // A turn of a chat answers a conversation. Run alone, its message
    // would be a different test, so the case takes what was said before it.
    let earlier = if meta["command"].as_str() == Some("chat") {
        said_before(record)?
    } else {
        Vec::new()
    };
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
    let history = earlier
        .into_iter()
        .map(|(role, content)| Earlier {
            role,
            content: kept(None, &content),
        })
        .collect();

    // In the order the tools are listed, each once, however often called.
    let live: Vec<String> = if meta["command"].as_str() == Some("chat") {
        crate::tools::builtins::CHANGES_BY_THE_DAY
            .into_iter()
            .filter(|tool| {
                record["tool_calls"].as_array().is_some_and(|calls| {
                    calls.iter().any(|call| call["name"].as_str() == Some(tool))
                })
            })
            .map(str::to_string)
            .collect()
    } else {
        Vec::new()
    };

    let mut asked_for: Vec<String> = Vec::new();
    if meta["command"].as_str() == Some("chat") {
        for name in record["tool_calls"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|call| call["name"].as_str())
        {
            if crate::approval::needs_approval(name) && !asked_for.iter().any(|had| had == name) {
                asked_for.push(name.to_string());
            }
        }
    }

    Ok(Made {
        case: NewCase {
            id,
            input: text,
            params,
            history,
            expect: shape.expect.cloned(),
            meta: Origin {
                from_run: run.to_string(),
                job: job.to_string(),
                run_status: meta["status"].as_str().map(str::to_string),
                provider: named(&record["rounds"][0]["provider"]),
                model: named(&record["rounds"][0]["model"]),
                setup: named(&meta["setup"]["id"]),
                live_tools: live.clone(),
            },
        },
        removed,
        generated,
        images: images_in(&record["rounds"][0]),
        live,
        asked_for,
    })
}

/// What a turn of a chat was sent before its own message, oldest first.
///
/// The turn's first request holds it: the system prompt, which is the
/// setup's and stays out of a case, then what the person and the model
/// said, then the turn's message. A turn that reached no model has no
/// request, and its record's messages hold the same up to that message.
fn said_before(record: &Value) -> Result<Vec<(&'static str, String)>, String> {
    let first = &record["rounds"][0];
    let sent = match first["messages_added"].as_array() {
        Some(sent) if first["messages_carried"].as_u64() == Some(0) => sent,
        _ => record["messages"]
            .as_array()
            .ok_or("it has no messages to take the conversation from")?,
    };
    let ours = sent
        .iter()
        .rposition(|message| message["role"].as_str() == Some("user"))
        .ok_or("it holds no message from the person")?;
    let mut earlier = Vec::new();
    for message in &sent[..ours] {
        let role = match message["role"].as_str() {
            Some("system") => continue,
            Some("user") => "user",
            Some("assistant") => "assistant",
            other => {
                return Err(format!(
                    "the conversation before this turn holds a message a case cannot: its \
                     role is {}",
                    other.unwrap_or("missing")
                ))
            }
        };
        let content = text_of(&message["content"]);
        if content.is_empty() {
            continue;
        }
        earlier.push((role, content));
    }
    Ok(earlier)
}

/// The text of a recorded message: its content when that is text, or its
/// text parts joined. Images are counted apart and a case cannot hold them.
fn text_of(content: &Value) -> String {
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
    for note in notes(args.dataset.as_deref(), &made, cases) {
        let _ = output.status(&note);
    }
    Ok(())
}

/// The record of one turn, read for the chat's `/case`: what a suggestion
/// is asked about, whether a check holds for what the turn answered, and
/// the case itself.
pub(crate) struct RecordedTurn {
    record: Value,
}

impl RecordedTurn {
    /// Reads the record in `file`.
    pub(crate) fn read(file: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(file).map_err(|error| error.to_string())?;
        let record = serde_json::from_str(&text)
            .map_err(|error| format!("the record is not JSON: {error}"))?;
        Ok(Self { record })
    }

    /// The turn's own id.
    pub(crate) fn id(&self) -> &str {
        self.record["meta"]["id"].as_str().unwrap_or_default()
    }

    /// The provider the turn's first request went to, when it made one.
    pub(crate) fn provider(&self) -> Option<String> {
        named(&self.record["rounds"][0]["provider"])
    }

    /// What the turn's first request was sent with besides its messages.
    ///
    /// A turn that reached no model has no request, so its record holds
    /// neither a prompt nor settings. Settings with a credential replaced
    /// in them are not what was sent, and count as not on record.
    pub(crate) fn sent(&self) -> AsRecorded {
        let first = &self.record["rounds"][0];
        let messages = first["messages_added"]
            .as_array()
            .filter(|_| first["messages_carried"].as_u64() == Some(0));
        let sampling = match &first["sampling"] {
            _ if !first.is_object() => None,
            Value::Null => Some(crate::llm::SamplingParams::default()),
            sent if sent.to_string().contains(redact::REDACTED) => None,
            sent => serde_json::from_value(sent.clone()).ok(),
        };
        AsRecorded {
            system: messages.map(|messages| {
                messages
                    .iter()
                    .filter(|message| message["role"].as_str() == Some("system"))
                    .map(|message| text_of(&message["content"]))
                    .collect::<Vec<_>>()
                    .join("\n\n")
            }),
            sampling,
            max_rounds: self.record["meta"]["settings"]["max_tool_rounds"]
                .as_u64()
                .and_then(|rounds| usize::try_from(rounds).ok()),
        }
    }

    /// What the turn answered, when it did.
    fn answer(&self) -> Option<&str> {
        self.record["meta"]["answer"]["text"].as_str()
    }

    /// The turn as a suggestion is asked about it.
    pub(crate) fn about(&self) -> Result<crate::cli::suggestions::About, String> {
        let meta = &self.record["meta"];
        Ok(crate::cli::suggestions::About {
            earlier: said_before(&self.record)?
                .into_iter()
                .map(|(role, said)| (role.to_string(), said))
                .collect(),
            input: meta["input"]["stdin"]
                .as_str()
                .unwrap_or_default()
                .to_string(),
            answer: self.answer().map(str::to_string),
            tools: self.record["tool_calls"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|call| call["name"].as_str())
                .map(str::to_string)
                .collect(),
            failure: meta["error"].as_str().map(str::to_string),
        })
    }

    /// What `expect` finds wrong with what the turn answered, as `eval`
    /// would: empty when the recorded answer passes. `Err` when `expect`
    /// is not a set of checks `eval` knows.
    pub(crate) fn held_against(&self, expect: &Value) -> Result<Vec<String>, String> {
        let expect: dataset::Expect =
            serde_json::from_value(expect.clone()).map_err(|error| error.to_string())?;
        if expect.is_empty() {
            return Err("it names no check".to_string());
        }
        let tool_calls: Vec<crate::record::ToolCallRecord> =
            serde_json::from_value(self.record["tool_calls"].clone()).unwrap_or_default();
        Ok(super::checks::failures(
            &expect,
            &super::checks::Observed {
                answer: self.answer().unwrap_or_default(),
                value: None,
                tool_calls: &tool_calls,
            },
        ))
    }

    /// The turn as a case to run again beside the chat, with what it was
    /// sent as recorded: the case is run and not written anywhere. Also
    /// names the tools the turn called whose answers change from day to
    /// day, which a run again does not have.
    pub(super) fn as_a_case(
        &self,
        expect: Option<&Value>,
    ) -> Result<(dataset::Case, Vec<String>), String> {
        let made = from_record(
            &self.record,
            &Shape {
                id: None,
                expect,
                credentials: None,
            },
        )?;
        let line = serde_json::to_string(&made.case).map_err(|error| error.to_string())?;
        let case = dataset::parse(&line)
            .map_err(|problem| problem.trim_start_matches("line 1: ").to_string())?
            .into_iter()
            .next()
            .ok_or_else(|| "the turn made no case".to_string())?;
        Ok((case, made.live))
    }

    /// Adds the turn to the dataset at `path` as a case that makes the
    /// checks in `expect`, with the credentials in `known` removed. Returns
    /// what to tell the person.
    pub(crate) fn keep(
        &self,
        id: Option<&str>,
        expect: &Value,
        path: &Path,
        known: &[String],
    ) -> Result<Vec<String>, String> {
        let mut made = from_record(
            &self.record,
            &Shape {
                id,
                expect: Some(expect),
                credentials: Some(known),
            },
        )?;
        // A second check for the same turn is a second case, not a clash:
        // it is kept under the same name with a number after it.
        made.case.id = free_id(&made.case.id, &ids_in(path));
        let line = serde_json::to_string(&made.case).map_err(|error| error.to_string())?;
        dataset::parse(&line).map_err(|problem| {
            format!(
                "the case is not one `eval` can run: {}",
                problem.trim_start_matches("line 1: ")
            )
        })?;
        let cases = add(path, &line).map_err(|error| error.to_string())?;
        Ok(notes(Some(path), &made, Some(cases)))
    }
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

/// The ids of the cases in the dataset at `path`. None when there is no
/// such file or it cannot be read as a dataset; adding to it then says why.
fn ids_in(path: &Path) -> Vec<String> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|text| dataset::parse(&text).ok())
        .map(|cases| cases.into_iter().map(|case| case.id).collect())
        .unwrap_or_default()
}

/// `wanted`, or `wanted-2`, `wanted-3` and so on: the first that is not
/// among `used`.
fn free_id(wanted: &str, used: &[String]) -> String {
    let taken = |id: &str| used.iter().any(|used| used == id);
    if !taken(wanted) {
        return wanted.to_string();
    }
    (2_usize..)
        .map(|n| format!("{wanted}-{n}"))
        .find(|id| !taken(id))
        .unwrap_or_else(|| wanted.to_string())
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
fn notes(dataset: Option<&Path>, made: &Made, cases: Option<usize>) -> Vec<String> {
    let mut notes = Vec::new();
    let job = &made.case.meta.job;
    match (dataset, cases) {
        (Some(path), Some(cases)) => {
            // The command as it works when copied: a tool that waits for
            // a yes is refused in `eval` unless the run approves it.
            let approval = if made.asked_for.is_empty() {
                ""
            } else {
                " --approval auto"
            };
            notes.push(format!(
                "added case '{}' to {} ({cases} in all). Run it with: {} eval {job} \
                 --dataset {}{approval}",
                made.case.id,
                path.display(),
                crate::cli::program_name(),
                path.display()
            ));
            if !made.asked_for.is_empty() {
                notes.push(format!(
                    "this turn called {}, which {} for a yes, and `eval` has nobody to ask: \
                     --approval auto lets {} run unasked. A [tool_policy] allow list does \
                     the same",
                    made.asked_for.join(" and "),
                    if made.asked_for.len() == 1 {
                        "waits"
                    } else {
                        "wait"
                    },
                    if made.asked_for.len() == 1 {
                        "it"
                    } else {
                        "them"
                    },
                ));
            }
        }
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
    if !made.live.is_empty() {
        let tools = made.live.join(" and ");
        notes.push(format!(
            "this turn called {tools}. `eval chat` does not offer {}, because what {} \
             changes from day to day, so the case runs without. To run it with, define a \
             job named chat whose tools name {tools}",
            if made.live.len() == 1 { "it" } else { "them" },
            if made.live.len() == 1 {
                "it returns"
            } else {
                "they return"
            },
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

    #[test]
    fn what_a_turn_was_sent_with_is_read_from_its_first_request() {
        let sent = |record: Value| RecordedTurn { record }.sent();
        let round = |messages: Value, sampling: Value| {
            serde_json::json!({
                "meta": { "settings": { "max_tool_rounds": 5 } },
                "rounds": [
                    { "messages_carried": 0, "messages_added": messages, "sampling": sampling },
                    { "messages_carried": 2, "sampling": { "temperature": 1.0 } }
                ]
            })
        };
        let asked = serde_json::json!([
            { "role": "system", "content": "Be brief." },
            { "role": "user", "content": "Hi" }
        ]);

        let whole = sent(round(
            asked.clone(),
            serde_json::json!({ "temperature": 0.3 }),
        ));
        assert_eq!(whole.system.as_deref(), Some("Be brief."));
        assert_eq!(
            whole.sampling.and_then(|sampling| sampling.temperature),
            Some(0.3)
        );
        assert_eq!(whole.max_rounds, Some(5));

        // A request with no settings and no prompt was sent without them,
        // which is on record.
        let bare = sent(round(
            serde_json::json!([{ "role": "user", "content": "Hi" }]),
            Value::Null,
        ));
        assert_eq!(bare.system.as_deref(), Some(""));
        assert_eq!(bare.sampling, Some(crate::llm::SamplingParams::default()));

        // A replaced credential is not what was sent, and a turn that
        // reached no model sent nothing.
        let replaced = sent(round(
            asked,
            serde_json::json!({ "extra_body": { "token": "[redacted]" } }),
        ));
        assert_eq!(replaced.sampling, None);
        assert_eq!(
            sent(serde_json::json!({ "meta": {}, "rounds": [] })),
            AsRecorded::default()
        );
    }

    #[test]
    fn a_second_case_for_a_turn_is_kept_under_a_number() {
        let used = vec!["refund".to_string(), "refund-2".to_string()];
        assert_eq!(free_id("cancel", &used), "cancel");
        assert_eq!(free_id("refund", &used), "refund-3");
        assert_eq!(free_id("refund", &[]), "refund");
    }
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

        let made = made(&record, &CLEANED);
        let line = serde_json::to_value(&made.case).expect("a case is JSON");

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

        let read = dataset::parse(&line.to_string()).expect("eval reads the case");
        assert_eq!(read[0].history.len(), 2);
    }

    #[test]
    fn a_kept_case_is_given_with_the_command_that_runs_it() {
        let mut record = record();
        record["meta"]["command"] = json!("chat");
        record["meta"]["job"] = json!("chat");
        record["rounds"] = json!([{
            "messages_carried": 0,
            "messages_added": [{ "role": "user", "content": "Where is my refund?" }]
        }]);
        let said = |record: &Value| {
            notes(
                Some(Path::new("cases.jsonl")),
                &made(record, &CLEANED),
                Some(1),
            )
        };

        // A turn that only read: nothing waits for a yes.
        record["tool_calls"] = json!([{ "name": "read_file", "result": { "ok": "…" } }]);
        let plain = said(&record);
        assert!(
            plain[0].ends_with("eval chat --dataset cases.jsonl"),
            "{plain:?}"
        );
        assert!(
            !plain.iter().any(|note| note.contains("--approval")),
            "{plain:?}"
        );

        // A turn that ran a command: copied as printed, the case passes.
        record["tool_calls"] = json!([
            { "name": "bash", "result": { "ok": "…" } },
            { "name": "read_file", "result": { "ok": "…" } },
            { "name": "bash", "result": { "ok": "…" } },
        ]);
        let ran = said(&record);
        assert!(
            ran[0].ends_with("eval chat --dataset cases.jsonl --approval auto"),
            "{ran:?}"
        );
        assert!(
            ran[1].starts_with("this turn called bash, which waits for a yes"),
            "{ran:?}"
        );
    }

    #[test]
    fn a_chat_turn_that_searched_the_web_says_eval_will_not() {
        let mut record = record();
        record["meta"]["command"] = json!("chat");
        record["meta"]["job"] = json!("chat");
        record["rounds"] = json!([{
            "messages_carried": 0,
            "messages_added": [{ "role": "user", "content": "Where is my refund?" }]
        }]);
        assert!(made(&record, &CLEANED).live.is_empty());

        record["tool_calls"] = json!([{ "name": "web_search", "result": { "ok": "…" } }]);
        let made = made(&record, &CLEANED);
        assert_eq!(made.live, ["web_search"]);
        assert_eq!(
            serde_json::to_value(&made.case).expect("a case")["meta"]["live_tools"],
            json!(["web_search"])
        );
        let notes = notes(None, &made, None);
        assert!(
            notes
                .iter()
                .any(|note| note.contains("called web_search. `eval chat` does not offer it")),
            "{notes:?}"
        );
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

        let line = serde_json::to_value(&made(&record, &CLEANED).case).expect("a case is JSON");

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

        let line = serde_json::to_value(&made(&record, &CLEANED).case).expect("a case is JSON");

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
