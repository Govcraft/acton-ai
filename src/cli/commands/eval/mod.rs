//! The `eval` command -- run a job over a dataset and score the answers.
//!
//! Each case in the dataset is given to the job the way `run-job` would
//! give it, as many times as `--trials` says. Every answer is checked
//! against its case, the rates are added up, and the command fails when
//! they miss the bar: a pass rate, or a comparison with an earlier run.
//!
//! The cases and their checks are [`crate::case`]. The parts here:
//!
//! - [`trial`] makes one run and holds its answer against its case.
//! - [`bench`](crate::again::bench) is the actor that runs trials side by side.
//! - [`results`] adds the trials up and compares them with a baseline.
//! - [`report`] prints what was found.

pub mod case;
mod report;
mod results;
mod trial;

pub(crate) use results::doubted;

use super::job::{self, JobFlags};
use super::sampling::SamplingArgs;
use crate::again::bench;
use crate::case::{Case, Dataset};
use crate::cli::error::CliError;
use crate::cli::output::{OutputMode, OutputWriter};
use crate::cli::{stopping, ConfigSource};
use crate::error::ActonAIError;
use crate::job::Job;
use crate::record::writer::write_whole;
use results::{Bar, Baseline, Comparison, DatasetInfo, Results, Summary, Verdict};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use trial::Work;

/// The file under `--out` that holds the results.
const RESULTS_FILE: &str = "results.json";

/// Options for the eval command.
#[derive(Debug, clap::Args)]
pub struct EvalArgs {
    /// Name of the job to evaluate (defined in config).
    pub name: String,

    /// The cases to run: a JSON Lines file with one case per line, each
    /// with `input`, `params` or both, and the `expect` checks its answer
    /// has to meet.
    #[arg(long, value_name = "FILE")]
    pub dataset: PathBuf,

    /// How many times each case runs. More trials tell a case that fails
    /// now and then from one that always does.
    #[arg(long, default_value_t = 1, value_parser = at_least_one)]
    pub trials: usize,

    /// How many trials run at once.
    #[arg(long, default_value_t = 1, value_parser = at_least_one)]
    pub concurrency: usize,

    /// Directory to write results.json and one run record per trial into.
    #[arg(long, value_name = "DIR")]
    pub out: Option<PathBuf>,

    /// A results.json from an earlier run to compare this one with, case by
    /// case.
    #[arg(long, value_name = "FILE")]
    pub baseline: Option<PathBuf>,

    /// How far the pass rate may fall from the baseline before the command
    /// fails, as a fraction: 0.05 allows five points.
    #[arg(
        long,
        value_name = "FRACTION",
        requires = "baseline",
        default_value_t = 0.0,
        value_parser = a_rate
    )]
    pub max_drop: f64,

    /// The lowest pass rate that passes, as a fraction. Without this and
    /// without --baseline, every trial has to pass.
    #[arg(long, value_name = "RATE", value_parser = a_rate)]
    pub fail_under: Option<f64>,

    /// A shell command that judges each answer after the case's own checks.
    /// It reads the answer on stdin and the case as JSON in ACTON_EVAL_CASE,
    /// and passes the answer by exiting 0.
    #[arg(long, value_name = "COMMAND")]
    pub grader: Option<String>,

    /// How many seconds the grader may take over one answer. One that takes
    /// longer is stopped and the answer fails.
    #[arg(
        long,
        value_name = "SECONDS",
        requires = "grader",
        default_value_t = 120,
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    pub grader_timeout: u64,

    /// Sampling settings that override the job and its provider.
    #[command(flatten)]
    pub sampling: SamplingArgs,

    /// JSON object of extra model request fields. Each top-level key
    /// overrides the corresponding job or provider default.
    #[arg(long, value_name = "JSON", value_parser = super::parse_extra_body)]
    pub extra_body: Option<crate::llm::ExtraBody>,

    /// Maximum tool execution rounds for each trial.
    #[arg(long)]
    pub max_rounds: Option<usize>,

    /// Validate each answer against a JSON Schema file, replacing the job's
    /// answer mode.
    #[arg(long, value_name = "FILE")]
    pub schema: Option<PathBuf>,

    /// Return one validated choice from a JSON array of tools, replacing
    /// the job's answer mode. No tools execute.
    #[arg(long, value_name = "FILE", conflicts_with = "schema")]
    pub tools: Option<PathBuf>,

    /// Tell the job the facts saved about this project in earlier chats.
    /// Without this no trial is told any, so scores do not move with what
    /// has been saved. The facts are read once, before the first trial, and
    /// every trial's record names them under `settings.memory`.
    #[arg(long)]
    pub memory: bool,

    /// Tell every trial today's date, in a line after the system prompt.
    /// Without this no trial is told, so scores do not move with the
    /// calendar. `date_in_prompt` under `[defaults]` does not apply to an
    /// eval.
    #[arg(long)]
    pub date: bool,
}

fn at_least_one(text: &str) -> Result<usize, String> {
    match text.parse::<usize>() {
        Ok(number) if number >= 1 => Ok(number),
        _ => Err("must be a whole number, 1 or more".to_string()),
    }
}

fn a_rate(text: &str) -> Result<f64, String> {
    match text.parse::<f64>() {
        Ok(rate) if (0.0..=1.0).contains(&rate) => Ok(rate),
        _ => Err("must be a fraction from 0 to 1, such as 0.9".to_string()),
    }
}

/// Execute the eval command.
pub async fn execute<'a>(
    args: &EvalArgs,
    output: &OutputWriter,
    config_path: impl Into<ConfigSource<'a>>,
    provider_override: Option<&str>,
    trust: &crate::cli::trust::TrustArgs,
) -> Result<(), CliError> {
    // Everything that can be wrong before a model is called is found
    // first: a trial costs money and a typo should not.
    let (cases, dataset) = read_dataset(&args.dataset)?;
    if args.grader.is_none() {
        // A case that checks nothing passes whatever the model says, and a
        // pass rate with such cases in it reads better than it is.
        if let Some(case) = cases.iter().find(|case| case.expect.is_empty()) {
            return Err(CliError::request(format!(
                "dataset '{}': case '{}' has no checks under expect and there is no --grader, \
                 so any answer would pass it",
                args.dataset.display(),
                case.id
            )));
        }
    }
    let baseline = args
        .baseline
        .as_deref()
        .map(|path| read_baseline(path, &cases))
        .transpose()?;
    if let Some(out) = &args.out {
        let records = out.join(trial::RECORDS_DIR);
        std::fs::create_dir_all(&records).map_err(|error| {
            CliError::request(format!("could not create '{}': {error}", records.display()))
        })?;
    }

    let ended = stopping::runs_are_ended();
    let flags = JobFlags {
        name: &args.name,
        command: "eval",
        provider: provider_override,
        sampling: &args.sampling,
        extra_body: args.extra_body.as_ref(),
        max_rounds: args.max_rounds,
        schema: args.schema.as_deref(),
        tools: args.tools.as_deref(),
        memory: args.memory,
        date: args.date,
        // The bench gives out no more than this many trials.
        at_once: args.concurrency,
    };
    let starting = job::start(&flags, config_path.into(), trust);
    // Nothing has been asked of a model yet, so there is nothing to keep.
    let job = stopping::unless(&ended, starting)
        .await
        .ok_or_else(ActonAIError::turn_cancelled)??
        .job;
    let unusable = cases
        .iter()
        .find_map(|case| job.message(&trial::input_of(case)).err().map(|_| &case.id));
    if let Some(id) = unusable {
        let problem = CliError::configuration(format!(
            "case '{id}' has no input, and the job '{}' has no message_template to make \
             one from its params",
            args.name
        ));
        let _ = job::stop(&job).await;
        return Err(problem);
    }

    if !output.is_quiet() {
        let facts = job.facts();
        let names_live = |tool: &str| facts.live_tools.iter().any(|named| named == tool);
        if let Some(said) = runs_without(&cases, &args.name, names_live) {
            let _ = output.status(&said);
        }
        if let Some(said) = goes_on_without(&cases, &args.name, &facts.tools) {
            let _ = output.status(&said);
        }
    }

    let provider = serde_json::to_value(job.provider_meta()).unwrap_or_default();
    let sampling = sampling_asked_for(&job);
    let ids: Vec<String> = cases.iter().map(|case| case.id.clone()).collect();
    let trials = bench::schedule(cases.len(), args.trials);
    let planned = trials.len();
    let engine = job.engine().clone();
    let secrets_at_start = engine.secrets().await.to_vec();
    let work = Arc::new(Work {
        job,
        cases,
        out: args.out.clone(),
        grader: args.grader.clone().map(|command| trial::Grader {
            command,
            limit: std::time::Duration::from_secs(args.grader_timeout),
        }),
        progress: (!output.is_quiet())
            .then(|| OutputWriter::new(output.mode()).with_quiet(output.is_quiet())),
        ended,
    });

    let started_at = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    let clock = Instant::now();
    let scored = bench::run(
        engine.runtime(),
        Arc::clone(&work),
        trials,
        args.concurrency,
    )
    .await;
    let duration_ms = u64::try_from(clock.elapsed().as_millis()).unwrap_or(u64::MAX);
    let scored = match scored {
        Ok(scored) => scored.into_iter().flatten().collect::<Vec<_>>(),
        Err(error) => {
            let _ = job::stop(&work.job).await;
            let why = format!("the evaluation did not finish: {error}");
            return Err(CliError::request(why));
        }
    };
    let done = scored.len();
    // A trial comes home without a score only when the evaluation was ended.
    let interrupted = done < planned;
    if done == 0 && interrupted {
        // Results of an earlier run in the same place are left as they are.
        let _ = job::stop(&work.job).await;
        return Err(CliError::eval_undecided(
            Verdict::interrupted(done, planned).reasons,
        ));
    }

    let mut cases = results::by_case(&ids, scored);
    if interrupted {
        // A case nothing is known of would read as one that failed.
        cases.retain(|case| !case.trials.is_empty());
    }
    let summary = Summary::of(&cases);
    let compared = |cases: &[results::CaseResult]| match (&args.baseline, &baseline) {
        // A part of the cases says nothing about all of them.
        (Some(path), Some(baseline)) if !interrupted => {
            Comparison::between(&path.display().to_string(), baseline, &dataset, cases)
        }
        _ => None,
    };
    let comparison = compared(&cases);
    let bar = Bar {
        // With nothing else to hold the run to, every trial has to pass.
        fail_under: args
            .fail_under
            .or_else(|| baseline.is_none().then_some(1.0)),
        max_drop: args.max_drop,
    };
    let verdict = Verdict::of(&summary, comparison.as_ref(), bar);
    let verdict = if interrupted {
        Verdict::interrupted(done, planned)
    } else {
        verdict
    };
    // A missed bar is the job's doing only if it is still missed with the
    // runs the provider failed counted as passes.
    let verdict = match results::had_the_provider_held(&cases) {
        Some((best, lost))
            if !interrupted
                && !verdict.passed
                && Verdict::of(&Summary::of(&best), compared(&best).as_ref(), bar).passed =>
        {
            verdict.left_undecided(lost)
        }
        _ => verdict,
    };
    let results = Results {
        schema_version: results::RESULTS_SCHEMA_VERSION,
        acton_ai_version: env!("CARGO_PKG_VERSION"),
        job: args.name.clone(),
        started_at,
        duration_ms,
        interrupted,
        dataset,
        trials_per_case: args.trials,
        concurrency: args.concurrency,
        provider,
        sampling,
        grader: args.grader.clone(),
        summary,
        comparison,
        verdict,
        cases,
    };

    // Written before anything is printed: the file is what a later run
    // compares itself with.
    let results_file = args.out.as_ref().map(|out| out.join(RESULTS_FILE));
    // The tokens as they were when the runs began and as they are now: a
    // long evaluation renews its sign-in on the way.
    let mut secrets = secrets_at_start;
    secrets.extend(engine.secrets().await.to_vec());
    let written = results_file
        .as_deref()
        .map(|path| write_whole(path, "results", &results, &secrets))
        .transpose();
    // After the file, which has to be there however the job comes down when
    // a person has ended the evaluation.
    let stopped = job::stop(&work.job).await;

    match output.mode() {
        OutputMode::Json => output.write_json(&results)?,
        OutputMode::Plain => {
            let file = results_file
                .as_ref()
                .filter(|_| written.is_ok())
                .map(|path| path.display().to_string());
            output.write_line(report::render(&results, file.as_deref()).trim_end())?;
        }
    }

    // The results are out. Whatever failed after this point fails the
    // command without taking them back.
    let failure = if results.verdict.passed {
        written.err().map(CliError::from).or(stopped.err())
    } else {
        let reasons = results.verdict.reasons.clone();
        Some(if results.verdict.undecided {
            CliError::eval_undecided(reasons)
        } else {
            CliError::eval_failed(reasons)
        })
    };
    failure.map_or(Ok(()), |failure| Err(CliError::after_answer(failure)))
}

/// What to say before the trials when cases come from turns that called
/// a tool whose answers change from day to day, and the job does not
/// have it: such a case is not run as its turn was. `None` when there is
/// nothing to say.
fn runs_without(cases: &[Case], job: &str, names: impl Fn(&str) -> bool) -> Option<String> {
    let mut tools: Vec<&str> = Vec::new();
    let mut from = 0usize;
    for case in cases {
        let missing: Vec<&str> = case.written()["meta"]["live_tools"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(serde_json::Value::as_str)
            // Only the tools a job must name to have: anything else in a
            // dataset someone wrote by hand is not this rule's business.
            .filter(|tool| crate::tools::builtins::CHANGES_BY_THE_DAY.contains(tool))
            .filter(|tool| !names(tool))
            .collect();
        if !missing.is_empty() {
            from += 1;
        }
        for tool in missing {
            if !tools.contains(&tool) {
                tools.push(tool);
            }
        }
    }
    if tools.is_empty() {
        return None;
    }
    let cases = if from == 1 {
        "1 case comes from a turn".to_string()
    } else {
        format!("{from} cases come from turns")
    };
    let named = tools.join(" and ");
    Some(format!(
        "{cases} that called {named}. The job '{job}' does not name {}, so {} without. \
         What {named} returned that day is not in the case",
        if tools.len() == 1 { "it" } else { "them" },
        if from == 1 { "it runs" } else { "they run" },
    ))
}

/// What to say before the trials when cases go on from earlier calls of
/// tools that the job does not have. `None` when it has them all.
fn goes_on_without(cases: &[Case], job: &str, has: &[String]) -> Option<String> {
    let mut lacks: Vec<&str> = Vec::new();
    let mut from = 0usize;
    for case in cases {
        let mut lacking = false;
        for call in case.history.iter().flat_map(|said| &said.tool_calls) {
            if has.contains(&call.name) {
                continue;
            }
            lacking = true;
            if !lacks.contains(&call.name.as_str()) {
                lacks.push(&call.name);
            }
        }
        from += usize::from(lacking);
    }
    let (cases, them) = match (from, lacks.len()) {
        (0, _) => return None,
        (1, 1) => ("1 case has".to_string(), "it"),
        (1, _) => ("1 case has".to_string(), "them"),
        (_, 1) => (format!("{from} cases have"), "it"),
        _ => (format!("{from} cases have"), "them"),
    };
    Some(format!(
        "{cases} earlier calls of {}, which the job '{job}' does not have. The model reads what \
         those calls returned and cannot call {them} again",
        lacks.join(" and "),
    ))
}

/// Reads the dataset and says which file it was.
fn read_dataset(path: &Path) -> Result<(Vec<Case>, DatasetInfo), CliError> {
    let bytes = std::fs::read(path).map_err(|error| {
        CliError::request(format!(
            "could not read the dataset '{}': {error}",
            path.display()
        ))
    })?;
    let text = std::str::from_utf8(&bytes).map_err(|error| {
        CliError::request(format!(
            "dataset '{}' is not UTF-8 text: {error}",
            path.display()
        ))
    })?;
    let cases = Dataset::parse(text)
        .map_err(|problem| CliError::request(format!("dataset '{}': {problem}", path.display())))?
        .cases;
    let info = DatasetInfo {
        path: path.display().to_string(),
        blake3: blake3::hash(&bytes).to_hex().to_string(),
        cases: cases.len(),
    };
    Ok((cases, info))
}

/// Reads an earlier run's results and checks they can be compared with
/// this dataset.
fn read_baseline(path: &Path, cases: &[Case]) -> Result<Baseline, CliError> {
    let unusable = |problem: &dyn std::fmt::Display| {
        CliError::request(format!("baseline '{}': {problem}", path.display()))
    };
    let text = std::fs::read_to_string(path).map_err(|error| unusable(&error))?;
    let baseline: Baseline = serde_json::from_str(&text)
        .map_err(|error| unusable(&format!("it is not an eval results file: {error}")))?;
    if baseline.schema_version != results::RESULTS_SCHEMA_VERSION {
        return Err(unusable(&format!(
            "its schemaVersion is {}, and this version reads {}",
            baseline.schema_version,
            results::RESULTS_SCHEMA_VERSION
        )));
    }
    if baseline.interrupted {
        return Err(unusable(
            &"that evaluation was stopped before it was done, so it is no measure for this one",
        ));
    }
    let shares_a_case = baseline
        .cases
        .iter()
        .any(|before| cases.iter().any(|case| case.id == before.id));
    if !shares_a_case {
        return Err(unusable(
            &"it has no case with an id that is in this dataset, so there is nothing to compare",
        ));
    }
    Ok(baseline)
}

/// The sampling settings the job and the command line asked for, with any
/// credentials in the provider's own request fields taken out.
fn sampling_asked_for(job: &Job) -> serde_json::Value {
    let mut sampling = job.facts().sampling;
    if sampling.is_empty() {
        return serde_json::Value::Null;
    }
    sampling.extra_body = super::config::scrub_extra_body(&sampling.extra_body);
    serde_json::to_value(sampling).unwrap_or_default()
}

#[cfg(test)]
mod live_tools {
    use super::{goes_on_without, runs_without, Case, Dataset};

    fn cases(lines: &[&str]) -> Vec<Case> {
        Dataset::parse(&lines.join("\n"))
            .expect("the dataset reads")
            .cases
    }

    #[test]
    fn cases_from_turns_that_searched_are_named_before_they_run_without() {
        let cases = cases(&[
            r#"{"id":"a","input":"x","meta":{"live_tools":["web_search"]}}"#,
            r#"{"id":"b","input":"x","meta":{"live_tools":["web_search","latest_release"]}}"#,
            r#"{"id":"c","input":"x","meta":{"job":"chat"}}"#,
            r#"{"id":"d","input":"x"}"#,
        ]);
        assert_eq!(
            runs_without(&cases, "chat", |_| false).as_deref(),
            Some(
                "2 cases come from turns that called web_search and latest_release. The job \
                 'chat' does not name them, so they run without. What web_search and \
                 latest_release returned that day is not in the case"
            )
        );
        // A job that names one of them is short of the other only.
        assert_eq!(
            runs_without(&cases, "chat", |tool| tool == "web_search").as_deref(),
            Some(
                "1 case comes from a turn that called latest_release. The job 'chat' does not \
                 name it, so it runs without. What latest_release returned that day is not in \
                 the case"
            )
        );
        assert_eq!(runs_without(&cases, "chat", |_| true), None);
    }

    #[test]
    fn tools_of_earlier_calls_that_the_job_lacks_are_named_once() {
        let history = |tools: [&str; 2]| {
            let calls: Vec<_> = tools
                .iter()
                .map(|tool| serde_json::json!({ "id": tool, "name": tool, "arguments": {} }))
                .collect();
            let result = |id: &str| serde_json::json!({ "role": "tool", "tool_call_id": id, "content": "ok" });
            serde_json::json!([
                { "role": "assistant", "content": "", "tool_calls": calls },
                result(tools[0]),
                result(tools[1]),
            ])
        };
        let case = |id: &str, tools| {
            serde_json::json!({ "id": id, "input": "x", "history": history(tools) }).to_string()
        };
        let cases = cases(&[
            &case("a", ["bash", "glob"]),
            &case("b", ["glob", "mine"]),
            r#"{"id":"c","input":"x"}"#,
        ]);
        let has = |tools: &[&str]| tools.iter().map(ToString::to_string).collect::<Vec<_>>();

        assert_eq!(
            goes_on_without(&cases, "chat", &has(&["glob", "bash"])).as_deref(),
            Some(
                "1 case has earlier calls of mine, which the job 'chat' does not have. The \
                 model reads what those calls returned and cannot call it again"
            )
        );
        let said = goes_on_without(&cases, "chat", &[]).expect("something to say");
        assert!(said.starts_with("2 cases have earlier calls of bash and glob and mine"));
        assert_eq!(
            goes_on_without(&cases, "chat", &has(&["bash", "glob", "mine"])),
            None
        );
    }

    #[test]
    fn a_case_written_by_hand_says_nothing() {
        let cases = cases(&[
            r#"{"id":"a","input":"x","meta":{"live_tools":["bash", 3]}}"#,
            r#"{"id":"b","input":"x","meta":"a note"}"#,
        ]);
        assert_eq!(runs_without(&cases, "chat", |_| false), None);
    }
}
