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

use crate::case::{
    said_before, text_of, Case, CaseError, CaseErrorKind, CaseOptions, Dataset, Expect, KeptCase,
    MadeCase, Observed, Speaker, TakenId,
};
use crate::cli::commands::run_job::AsRecorded;
use crate::cli::error::CliError;
use crate::cli::output::OutputWriter;
use crate::cli::runtime::CliRuntime;
use crate::cli::ConfigSource;
use crate::config::redact;
use crate::record::RunRecord;
use crate::secrets::Secrets;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::Arc;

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

    let mut options = CaseOptions::new();
    if let Some(id) = &args.id {
        options = options.named(id);
    }
    if let Some(expect) = &args.expect {
        // A check that is misspelled or a pattern that does not compile
        // stops here.
        options = options.checking(Expect::from_json(expect).map_err(|problem| {
            CliError::request(format!("the case is not one `eval` can run: {problem}"))
        })?);
    }
    options = if args.as_recorded {
        options.with_credentials()
    } else {
        // The keys this machine is configured with are removed
        // wherever they stand. A record made elsewhere, or with no config in
        // reach, is still cleaned of what is marked as a credential.
        options.without_secrets(configured_keys(config_path.into()))
    };
    let made = Case::from_json(&record, options).map_err(|problem| match problem.kind {
        CaseErrorKind::IdNotNamed => {
            CliError::request(format!("the case is not one `eval` can run: {problem}"))
        }
        _ => unusable(&format!("{problem}{}", what_helps(&problem))),
    })?;
    let kept = args
        .dataset
        .as_deref()
        .map(|path| {
            Dataset::keep(path, &made, TakenId::Refuse).map_err(|problem| {
                CliError::request(format!("dataset '{}': {problem}", path.display()))
            })
        })
        .transpose()?;

    output.write_line(&made.line())?;
    for note in notes(args.dataset.as_deref().zip(kept.as_ref()), &made) {
        let _ = output.status(&note);
    }
    Ok(())
}

/// What the person can do about a record that makes no case, to follow the
/// problem.
fn what_helps(problem: &CaseError) -> &'static str {
    match problem.kind {
        CaseErrorKind::NotAJobsRecord => ". Records come from `run-job --record` and `eval --out`",
        CaseErrorKind::NoId => "; pass --id",
        _ => "",
    }
}

/// The record of one turn, read for the chat's `/case`: what a suggestion
/// is asked about, whether a check holds for what the turn answered, and
/// the case itself.
pub(crate) struct RecordedTurn {
    turn: Arc<RunRecord>,
    /// The same as JSON, as its file holds it.
    record: Value,
}

impl RecordedTurn {
    /// The turn `record` is of.
    pub(crate) fn of(record: Arc<RunRecord>) -> Result<Self, String> {
        Ok(Self {
            record: serde_json::to_value(&*record).map_err(|error| error.to_string())?,
            turn: record,
        })
    }

    /// The turn's own id.
    pub(crate) fn id(&self) -> &str {
        self.record["meta"]["id"].as_str().unwrap_or_default()
    }

    /// The provider the turn's first request went to, when it made one.
    pub(crate) fn provider(&self) -> Option<String> {
        self.record["rounds"][0]["provider"]
            .as_str()
            .filter(|name| !name.is_empty())
            .map(str::to_string)
    }

    /// What the turn's first request was sent with besides its messages.
    pub(crate) fn sent(&self) -> AsRecorded {
        sent(&self.record)
    }

    /// What the turn answered, when it did.
    fn answer(&self) -> Option<&str> {
        self.record["meta"]["answer"]["text"].as_str()
    }

    /// The turn as a suggestion is asked about it.
    pub(crate) fn about(&self) -> Result<crate::cli::suggestions::About, String> {
        let meta = &self.record["meta"];
        Ok(crate::cli::suggestions::About {
            earlier: said_before(&self.record)
                .map_err(|problem| problem.to_string())?
                .into_iter()
                .map(|said| {
                    let role = match said.role {
                        Speaker::User => "user",
                        Speaker::Assistant => "assistant",
                    };
                    (role.to_string(), said.content)
                })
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
        let expect = Expect::from_json(expect).map_err(|error| error.to_string())?;
        if expect.is_empty() {
            return Err("it names no check".to_string());
        }
        Ok(expect
            .failures(&Observed::of(&self.turn))
            .iter()
            .map(ToString::to_string)
            .collect())
    }

    /// The turn as a case to run again beside the chat, with what it was
    /// sent as recorded: the case is run and not written anywhere.
    pub(super) fn as_a_case(&self, expect: Option<&Value>) -> Result<MadeCase, String> {
        let mut options = CaseOptions::new().with_credentials();
        if let Some(expect) = expect {
            options = options.checking(Expect::from_json(expect).map_err(|e| e.to_string())?);
        }
        Case::from_record(&self.turn, options).map_err(|problem| problem.to_string())
    }

    /// Adds the turn to the dataset at `path` as a case that makes the
    /// checks in `expect`, with `secrets` and whatever is marked as a
    /// credential removed. Returns what to tell the person.
    pub(crate) fn keep(
        &self,
        id: Option<&str>,
        expect: &Value,
        path: &Path,
        secrets: Secrets,
    ) -> Result<Vec<String>, String> {
        let expect = Expect::from_json(expect)
            .map_err(|problem| format!("the case is not one `eval` can run: {problem}"))?;
        let mut options = CaseOptions::new().checking(expect).without_secrets(secrets);
        if let Some(id) = id {
            options = options.named(id);
        }
        let made = Case::from_record(&self.turn, options).map_err(|problem| problem.to_string())?;
        // A second check for the same turn is a second case, not a clash:
        // it is kept under the same name with a number after it.
        let kept = Dataset::keep(path, &made, TakenId::Number)
            .map_err(|problem| format!("dataset '{}': {problem}", path.display()))?;
        Ok(notes(Some((path, &kept)), &made))
    }
}

/// What the turn's first request was sent with besides its messages.
///
/// A turn that reached no model has no request, so its record holds
/// neither a prompt nor settings. Settings with a credential replaced
/// in them are not what was sent, and count as not on record.
fn sent(record: &Value) -> AsRecorded {
    let first = &record["rounds"][0];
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
        max_rounds: record["meta"]["settings"]["max_tool_rounds"]
            .as_u64()
            .and_then(|rounds| usize::try_from(rounds).ok()),
    }
}

/// The keys of the configured services, when a config can be read.
fn configured_keys(source: ConfigSource<'_>) -> Secrets {
    CliRuntime::load_config(source)
        .map(|(config, _, _)| {
            let providers: Vec<_> = config
                .providers
                .values()
                .map(crate::config::NamedProviderConfig::to_provider_config)
                .collect();
            Secrets::at_launch(&providers, config.web_search.as_ref())
        })
        .unwrap_or_default()
}

/// What the person is told beside the case itself.
fn notes(kept: Option<(&Path, &KeptCase)>, made: &MadeCase) -> Vec<String> {
    let mut notes = Vec::new();
    let job = &made.origin.job;
    match kept {
        Some((path, KeptCase { id, cases, .. })) => {
            // The command as it works when copied: a tool that waits for
            // a yes is refused in `eval` unless the run approves it.
            let approval = if made.asks_first.is_empty() {
                ""
            } else {
                " --approval auto"
            };
            notes.push(format!(
                "added case '{id}' to {} ({cases} in all). Run it with: {} eval {job} \
                 --dataset {}{approval}",
                path.display(),
                crate::cli::program_name(),
                path.display()
            ));
            if !made.asks_first.is_empty() {
                notes.push(format!(
                    "this turn called {}, which {} for a yes, and `eval` has nobody to ask: \
                     --approval auto lets {} run unasked. A [tool_policy] allow list does \
                     the same",
                    made.asks_first.join(" and "),
                    if made.asks_first.len() == 1 {
                        "waits"
                    } else {
                        "wait"
                    },
                    if made.asks_first.len() == 1 {
                        "it"
                    } else {
                        "them"
                    },
                ));
            }
        }
        None => notes.push(format!(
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
    if !made.origin.live_tools.is_empty() {
        let tools = made.origin.live_tools.join(" and ");
        notes.push(format!(
            "this turn called {tools}. `eval chat` does not offer {}, because what {} \
             changes from day to day, so the case runs without. To run it with, define a \
             job named chat whose tools name {tools}",
            if made.origin.live_tools.len() == 1 {
                "it"
            } else {
                "them"
            },
            if made.origin.live_tools.len() == 1 {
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
    use serde_json::json;

    #[test]
    fn what_a_turn_was_sent_with_is_read_from_its_first_request() {
        let sent = |record: Value| sent(&record);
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
    fn a_kept_case_is_given_with_the_command_that_runs_it() {
        let said = |calls: Value| {
            let record = json!({
                "meta": {
                    "id": "turn_01abc",
                    "command": "chat",
                    "job": "chat",
                    "input": { "stdin": "Where is my refund?" }
                },
                "rounds": [{
                    "messages_carried": 0,
                    "messages_added": [{ "role": "user", "content": "Where is my refund?" }]
                }],
                "tool_calls": calls,
            });
            let made = Case::from_json(&record, CaseOptions::new()).expect("it makes a case");
            let folder = tempfile::tempdir().expect("a folder");
            let path = folder.path().join("cases.jsonl");
            let kept = Dataset::keep(&path, &made, TakenId::Refuse).expect("it is kept");
            notes(Some((Path::new("cases.jsonl"), &kept)), &made)
        };

        // A turn that only read: nothing waits for a yes.
        let plain = said(json!([{ "name": "read_file" }]));
        assert!(
            plain[0].ends_with("eval chat --dataset cases.jsonl"),
            "{plain:?}"
        );
        assert!(
            !plain.iter().any(|note| note.contains("--approval")),
            "{plain:?}"
        );

        // A turn that ran a command: copied as printed, the case passes.
        let ran = said(json!([{ "name": "bash" }, { "name": "read_file" }]));
        assert!(
            ran[0].ends_with("eval chat --dataset cases.jsonl --approval auto"),
            "{ran:?}"
        );
        assert!(
            ran[1].starts_with("this turn called bash, which waits for a yes"),
            "{ran:?}"
        );

        // A turn that searched the web: eval will not.
        let searched = said(json!([{ "name": "web_search" }]));
        assert!(
            searched
                .iter()
                .any(|note| note.contains("called web_search. `eval chat` does not offer it")),
            "{searched:?}"
        );
    }
}
