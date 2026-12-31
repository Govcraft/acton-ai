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
//! read by people who never saw the record. Tool calls made before a turn of
//! a chat are part of what it was sent, and go along when `--results` says
//! so.

use crate::case::{
    size, Case, CaseError, CaseErrorKind, CaseOptions, Dataset, EarlierCalls, Expect, KeptCase,
    MadeCase, TakenId, MOST_IN_CALLS,
};
use crate::cli::error::CliError;
use crate::cli::output::OutputWriter;
use crate::cli::runtime::CliRuntime;
use crate::cli::ConfigSource;
use crate::memory::note::Noted;
use crate::secrets::Secrets;
use serde_json::Value;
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

    /// What becomes of tool calls made before a turn of a chat. They are part
    /// of what the turn was sent and can hold whole files. `keep` takes them
    /// along with what they returned. `leave-out` puts a line in the place of
    /// each result; what the calls were given stays, such as the text of a
    /// file that was written. Such a turn makes no case without this.
    #[arg(long, value_name = "WHAT")]
    pub results: Option<EarlierResults>,

    /// Keep the input exactly as the run was given it. Without this, values
    /// marked as credentials are replaced with `[redacted]`.
    #[arg(long)]
    pub as_recorded: bool,
}

/// What `--results` takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum EarlierResults {
    /// The case holds them.
    Keep,
    /// A line stands in the place of each.
    LeaveOut,
}

impl From<EarlierResults> for EarlierCalls {
    fn from(results: EarlierResults) -> Self {
        match results {
            EarlierResults::Keep => Self::Keep,
            EarlierResults::LeaveOut => Self::WithoutResults,
        }
    }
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
    if let Some(results) = args.results {
        options = options.earlier_calls(results.into());
    }
    // The keys this machine is configured with are taken out of what the
    // run was given wherever they stand. A record made elsewhere, or with
    // no config in reach, is still cleaned of what is marked as a
    // credential.
    let secrets = (!args.as_recorded).then(|| configured_keys(config_path.into()));
    if let Some(expect) = &args.expect {
        if secrets
            .as_ref()
            .is_some_and(|secrets| secrets.are_in(expect))
        {
            return Err(CliError::request(format!(
                "the case was not made: {}",
                CaseErrorKind::SecretInTheCheck
            )));
        }
        // A check that is misspelled or a pattern that does not compile
        // stops here.
        options = options.checking(Expect::from_json(expect).map_err(|problem| {
            CliError::request(format!("the case is not one `eval` can run: {problem}"))
        })?);
    }
    options = match secrets {
        Some(secrets) => options.without_secrets(secrets),
        None => options.with_credentials(),
    };
    let made = Case::from_json(&record, options).map_err(|problem| match problem.kind {
        CaseErrorKind::IdNotNamed => {
            CliError::request(format!("the case is not one `eval` can run: {problem}"))
        }
        CaseErrorKind::SecretInTheName => {
            CliError::request(format!("the case was not made: {problem}"))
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
        CaseErrorKind::EarlierCalls { .. } => {
            ". Pass --results keep to take all of it along, or --results leave-out to take the \
             calls without what they returned"
        }
        _ => "",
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

/// What the person is told beside the case itself, here and by the chat's
/// `/case`.
pub(crate) fn notes(kept: Option<(&Path, &KeptCase)>, made: &MadeCase) -> Vec<String> {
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
    if made.earlier_calls > 0 {
        let bytes = made.carries().iter().map(|call| call.bytes).sum();
        notes.push(format!(
            "it holds {} made before the turn, {}: files a tool read or wrote can be in it whole",
            if made.earlier_calls == 1 {
                "1 tool call".to_string()
            } else {
                format!("{} tool calls", made.earlier_calls)
            },
            size(bytes)
        ));
    }
    if made.results_replaced > 0 {
        notes.push(replaced(made.results_replaced));
    }
    if let Some(told) = told_besides(&made.told()) {
        notes.push(format!("it also holds {told}, as the model was told it"));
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

/// What of `told` a person may not expect in a file they share.
pub(crate) fn told_besides(told: &[Noted]) -> Option<String> {
    let commands = told.iter().filter(|it| matches!(it, Noted::Command(_)));
    let printed = match commands.count() {
        0 => None,
        1 => Some("what 1 command you ran printed".to_string()),
        count => Some(format!("what {count} commands you ran printed")),
    };
    let mut memory = told
        .iter()
        .filter(|it| matches!(it, Noted::MemoryChanged(_)));
    let news = memory
        .next()
        .map(|_| "news of the project's memory".to_string());
    let both: Vec<String> = printed.into_iter().chain(news).collect();
    (!both.is_empty()).then(|| both.join(" and "))
}

/// That a case would have been too large with every earlier result.
pub(crate) fn replaced(results: usize) -> String {
    format!(
        "{} replaced by a line saying so, oldest first: a case holds at most {} of earlier calls",
        if results == 1 {
            "1 result is".to_string()
        } else {
            format!("{results} results are")
        },
        size(MOST_IN_CALLS)
    )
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
    use crate::memory::MemoryChanges;
    use crate::shell::RanCommand;

    #[test]
    fn a_case_that_holds_more_than_the_persons_words_says_what() {
        let command = || {
            Noted::Command(RanCommand {
                command: "ls".to_string(),
                printed: "a.txt".to_string(),
                ending: None,
            })
        };
        let memory = Noted::MemoryChanged(MemoryChanges::read("Changed: 1."));
        let other = Noted::Other("Somebody else answers.".to_string());
        assert_eq!(told_besides(&[other]), None);
        let says = told_besides(&[command()]);
        assert_eq!(says.as_deref(), Some("what 1 command you ran printed"));
        let says = told_besides(&[command(), memory, command()]);
        assert_eq!(
            says.as_deref(),
            Some("what 2 commands you ran printed and news of the project's memory")
        );
    }
    use serde_json::json;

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
