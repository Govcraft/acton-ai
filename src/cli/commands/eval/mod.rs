//! The `eval` command -- run a job over a dataset and score the answers.
//!
//! Each case in the dataset is given to the job the way `run-job` would
//! give it, as many times as `--trials` says. Every answer is checked
//! against its case, the rates are added up, and the command fails when
//! they miss the bar: a pass rate, or a comparison with an earlier run.
//!
//! All of that is [`crate::eval`], which any program can do as well. The
//! command's own parts are its flags, its files, what a person sees while the
//! trials run ([`progress`]) and the [`report`] at the end. With several
//! `--model`s ([`models`]) it runs a line-up instead ([`several`]).

pub mod case;
mod models;
mod progress;
mod report;
mod several;

pub(crate) use report::doubted;

use super::job::{self, JobFlags};
use super::sampling::SamplingArgs;
use crate::cli::error::CliError;
use crate::cli::output::{fitted, room_on, OutputMode, OutputWriter};
use crate::cli::turn_shelf::megabytes;
use crate::cli::{stopping, ConfigSource};
use crate::error::ActonAIError;
use crate::eval::{
    Bar, Baseline, DatasetFile, EvalNotice, EvalSetup, Evaluation, EvaluationEnding,
    EvaluationError, EvaluationErrorKind, EvaluationOver, Grader,
};
use std::path::{Path, PathBuf};
use std::time::Duration;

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

    /// A model to compare with others over the same cases. Give it once for
    /// each: a provider of the config or the model it asks, and after it
    /// `effort`, `temperature` or `max_tokens` of its own, such as
    /// `luna,effort=high`. Without a bar the command then exits with 0
    /// whatever the models passed.
    #[arg(long = "model", value_name = "NAME[,SETTING=VALUE]")]
    pub models: Vec<String>,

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
    /// and passes the answer by exiting 0. Exiting 75 says that it could not
    /// judge the answer.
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

    /// Give each trial of a job that can change files a fresh copy of its git
    /// repository, so that all start from the same files and yours stay as
    /// they are. A copy is removed after its trial, with what the job did
    /// there. --model does this in any case.
    #[arg(long)]
    pub copy: bool,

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
    if let (Some(provider), Some(_)) = (provider_override, args.models.first()) {
        return Err(CliError::request(format!(
            "--provider and --model can't be given together: add --model {provider} to compare \
             that one too"
        )));
    }
    if let [only] = args.models.as_slice() {
        return Err(CliError::request(format!(
            "--model compares models, so give it at least twice. To evaluate '{only}' alone, use \
             --provider"
        )));
    }
    let setup = set_up(args)?;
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
        at_once: args.concurrency,
    };
    let described = job::set_up(&flags, config_path.into(), trust)?;
    if !args.models.is_empty() {
        let models = args.models.iter();
        let candidates: Result<Vec<_>, _> = models
            .map(|text| models::candidate(text, &described.providers))
            .collect();
        return several::execute(args, output, described, setup, candidates?, &ended).await;
    }
    let preparing = Evaluation::prepare(described.setup, setup);
    // Nothing has been asked of a model yet, so there is nothing to keep.
    let evaluation = stopping::unless(&ended, preparing)
        .await
        .ok_or_else(ActonAIError::turn_cancelled)?
        .map_err(|error| not_prepared(error, described.no_provider))?;
    job::has_started(&evaluation.facts());

    if !output.is_quiet() {
        for notice in evaluation.notices() {
            if let Some(said) = in_words(&notice, &args.name) {
                let _ = output.status(&said);
            }
        }
    }
    let lines = (!output.is_quiet()).then(|| OutputWriter::new(output.mode()));
    let over = progress::until_over(&evaluation, lines, &ended).await;
    // After the file, which has to be there however the job comes down when
    // a person has ended the evaluation.
    let used = evaluation.shutdown(job::LONGEST_COUNT).await;
    say_copies_left(used.copy_left.as_deref(), output);
    let stopped = used.usage.stopped;
    let over = over?;
    let results = &over.results;
    let verdict = &results.verdict;
    let reasons = verdict.reasons.iter();
    let reasons = reasons
        .map(|missed| report::of_the_bar(missed, results.comparison.as_ref()))
        .collect();
    if results.summary.trials == 0 && over.ending != EvaluationEnding::Finished {
        say_what_is_there(&over, output);
        return Err(CliError::eval_undecided(reasons));
    }

    match output.mode() {
        OutputMode::Json => output.write_json(results)?,
        OutputMode::Plain => {
            let file = over.file.as_ref().map(|path| path.display().to_string());
            let text = report::render(results, file.as_deref(), has_a_bar(args));
            let room = room_on(&std::io::stdout());
            output.write_line(&fitted(text.trim_end(), room, 0))?;
        }
    }
    say_what_is_there(&over, output);

    // The results are out. Whatever failed after this point fails the
    // command without taking them back.
    let judged = match verdict {
        verdict if verdict.passed => None,
        verdict if verdict.undecided => Some(CliError::eval_undecided(reasons)),
        _ => Some(CliError::eval_failed(reasons)),
    };
    let failure = or_not_written(judged, over.not_written, output)
        .or_else(|| stopped.err().map(CliError::from));
    failure.map_or(Ok(()), |failure| Err(CliError::after_answer(failure)))
}

/// Whether the person said how good is good enough. Without that every trial
/// of a single evaluation has to pass, and nothing is asked of several.
const fn has_a_bar(args: &EvalArgs) -> bool {
    args.fail_under.is_some() || args.baseline.is_some()
}

/// What fails the command: `failure`, or else the first of the reasons why
/// results are not where they were to be. The other reasons are said here.
/// The person looks for these files, so it is said to a quiet command too.
fn or_not_written(
    failure: Option<CliError>,
    not_written: impl IntoIterator<Item = String>,
    output: &OutputWriter,
) -> Option<CliError> {
    let mut reasons = not_written.into_iter();
    let failure = failure.or_else(|| reasons.next().map(CliError::request));
    for why in reasons {
        let _ = output.status(&why);
    }
    failure
}

/// Names the folder with copies of the files that could not be removed. They
/// take room, so it is said to a quiet command too.
fn say_copies_left(folder: Option<&Path>, output: &OutputWriter) {
    if let Some(folder) = folder {
        let _ = output.status(&format!(
            "the copies of the files could not be removed: '{}'",
            folder.display()
        ));
    }
}

/// Tells the person what [`what_is_there`], unless the command is quiet.
fn say_what_is_there(over: &EvaluationOver, output: &OutputWriter) {
    if output.is_quiet() {
        return;
    }
    for said in what_is_there(over) {
        let _ = output.status(&said);
    }
}

/// What a person has to know of the files after an evaluation that ended
/// early. Nothing when it did not, or when no files are kept.
fn what_is_there(over: &EvaluationOver) -> Vec<String> {
    let mut says = Vec::new();
    let ended_early = over.ending != EvaluationEnding::Finished;
    let Some(records) = over.records.as_ref().filter(|_| ended_early) else {
        return says;
    };
    let finished = over.results.summary.trials;
    if over.file.is_none() && over.not_written.is_none() {
        says.push(if finished == 0 {
            "no results.json was written, because no trial finished".to_string()
        } else {
            "no results.json was written, because a part of the trials is no measure for a \
             later run"
                .to_string()
        });
    }
    if let Some(earlier) = &over.earlier_file {
        says.push(format!(
            "'{}' is of an earlier run and was left as it was{}",
            earlier.display(),
            match &over.file {
                Some(part) => format!(". What this one had done is in '{}'", part.display()),
                None => String::new(),
            }
        ));
    }
    let cut_short = over.cut_short.len();
    let ended = if matches!(over.ending, EvaluationEnding::Capped(_)) {
        "that the cap ended"
    } else {
        "that was cut short"
    };
    let ended = match cut_short {
        0 => None,
        1 => Some(format!("the one {ended}")),
        many => Some(format!("the {many} {}", ended.replace("was", "were"))),
    };
    let finished = match finished {
        0 => None,
        1 => Some("the trial that finished".to_string()),
        many => Some(format!("the {many} trials that finished")),
    };
    let of = match (finished, ended) {
        (Some(finished), Some(ended)) => format!("{finished}, and of {ended}"),
        (Some(finished), None) => finished,
        (None, Some(ended)) => ended.replace("the one", "the trial"),
        (None, None) => return says,
    };
    says.push(format!("'{}' holds a record of {of}", records.display()));
    says
}

/// Reads the files the flags name and says what is to be run over them.
fn set_up(args: &EvalArgs) -> Result<EvalSetup, CliError> {
    let dataset = DatasetFile::read(&args.dataset)
        .map_err(|problem| CliError::request(problem.to_string()))?;
    let mut setup = EvalSetup::new(dataset)
        .trials(args.trials)
        .at_once(args.concurrency);
    if let Some(line) = &args.grader {
        let limit = Duration::from_secs(args.grader_timeout);
        setup = setup.grader(Grader::command(line).within(limit));
    }
    if let Some(path) = &args.baseline {
        let baseline =
            Baseline::read(path).map_err(|problem| CliError::request(problem.to_string()))?;
        setup = setup
            .baseline(baseline)
            .bar(Bar::default().max_drop(args.max_drop));
    }
    if let Some(rate) = args.fail_under {
        let bar = Bar::default().fail_under(rate).max_drop(args.max_drop);
        setup = setup.bar(bar);
    }
    if let Some(out) = &args.out {
        setup = setup.out(out);
    }
    if args.copy {
        setup = setup.in_a_copy();
    }
    Ok(setup)
}

/// What to tell a person whose evaluation did not start.
fn not_prepared(error: EvaluationError, no_provider: Option<CliError>) -> CliError {
    if let Some(folder) = error.copy_left {
        let folder = folder.display();
        let kind = error.kind;
        return CliError::request(format!(
            "{kind}. The copies of the files could not be removed: '{folder}'"
        ));
    }
    match error.kind {
        EvaluationErrorKind::Job(error) => job::did_not_start(error, no_provider),
        EvaluationErrorKind::NothingChecked { dataset, case } => CliError::request(format!(
            "dataset '{dataset}': case '{case}' has no checks under expect and there is no \
             --grader, so any answer would pass it"
        )),
        kind @ EvaluationErrorKind::NoInput { .. } => CliError::configuration(kind.to_string()),
        kind => CliError::request(kind.to_string()),
    }
}

/// What to say before the trials, such as about cases that the job `job`
/// can't run as they were recorded. `None` for a notice this version has no words for.
fn in_words(notice: &EvalNotice, job: &str) -> Option<String> {
    match notice {
        EvalNotice::LiveToolsMissing { cases, tools } => {
            let one = *cases == 1;
            let named = tools.join(" and ");
            let from = if one {
                "1 case comes from a turn".to_string()
            } else {
                format!("{cases} cases come from turns")
            };
            Some(format!(
                "{from} that called {named}. The job '{job}' does not name {}, so {} without. \
                 What {named} returned that day is not in the case",
                if tools.len() == 1 { "it" } else { "them" },
                if one { "it runs" } else { "they run" },
            ))
        }
        EvalNotice::EarlierToolsMissing { cases, tools } => {
            let have = if *cases == 1 {
                "1 case has".to_string()
            } else {
                format!("{cases} cases have")
            };
            Some(format!(
                "{have} earlier calls of {}, which the job '{job}' does not have. The model \
                 reads what those calls returned and cannot call {} again",
                tools.join(" and "),
                if tools.len() == 1 { "it" } else { "them" },
            ))
        }
        EvalNotice::WorksInPlace => Some(
            "the trials work in your own files and see what earlier ones did there. With --copy \
             each starts from the same files"
                .to_string(),
        ),
        EvalNotice::WorksInCopies { each, shared } => Some(in_copies(*each, *shared)),
        EvalNotice::NotCopied { servers, folders } => Some(format!(
            "{} can't be copied, so one trial can find there what another did",
            not_copied(servers, folders)
        )),
    }
}

/// How large the copies are before a person is told, in bytes. Fewer are made
/// and gone before anyone misses the room.
const LARGE: u64 = 100 * 1024 * 1024;

/// What to say of trials that work in copies, where one takes `each` bytes
/// and all of them share `shared` bytes of git's history.
fn in_copies(each: u64, shared: u64) -> String {
    let mut said = "the job can change files, so each trial works in a fresh copy of the \
                    repository, which is removed after it. Files that git ignores are not in it"
        .to_string();
    if each.max(shared) >= LARGE {
        said.push_str(&format!(
            ". A copy takes {}, and git's history {} once for all of them",
            megabytes(each),
            megabytes(shared)
        ));
    }
    said
}

/// Names what a job reaches outside a copy of its files.
fn not_copied(servers: &[String], folders: &[PathBuf]) -> String {
    let mut what = Vec::new();
    if !servers.is_empty() {
        let kind = match servers {
            [_] => "MCP server",
            _ => "MCP servers",
        };
        what.push(format!("the {kind} {}", several::quoted(servers)));
    }
    what.extend(folders.iter().map(|it| format!("'{}'", it.display())));
    several::listed(&what)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools(names: &[&str]) -> Vec<String> {
        names.iter().map(ToString::to_string).collect()
    }

    #[test]
    fn cases_from_turns_that_searched_are_named_before_they_run_without() {
        let says = |cases, names| {
            let tools = tools(names);
            in_words(&EvalNotice::LiveToolsMissing { cases, tools }, "chat").expect("words")
        };
        assert_eq!(
            says(2, &["web_search", "latest_release"]),
            "2 cases come from turns that called web_search and latest_release. The job \
             'chat' does not name them, so they run without. What web_search and \
             latest_release returned that day is not in the case"
        );
        assert_eq!(
            says(1, &["latest_release"]),
            "1 case comes from a turn that called latest_release. The job 'chat' does not \
             name it, so it runs without. What latest_release returned that day is not in \
             the case"
        );
    }

    #[test]
    fn tools_of_earlier_calls_that_the_job_lacks_are_named() {
        let says = |cases, names| {
            let tools = tools(names);
            in_words(&EvalNotice::EarlierToolsMissing { cases, tools }, "chat").expect("words")
        };
        assert_eq!(
            says(1, &["mine"]),
            "1 case has earlier calls of mine, which the job 'chat' does not have. The model \
             reads what those calls returned and cannot call it again"
        );
        assert!(
            says(2, &["bash", "glob"]).starts_with("2 cases have earlier calls of bash and glob")
        );
    }
}
