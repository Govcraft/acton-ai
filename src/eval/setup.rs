//! What an evaluation is asked to do, and what is looked at before it does.

use std::fmt;
use std::path::{Path, PathBuf};

use super::compare::Baseline;
use super::dataset::DatasetFile;
use super::grader::Grader;
use super::verdict::Bar;
use crate::case::Case;
use crate::error::FailureClass;
use crate::job::JobError;
use crate::tools::builtins::CHANGES_BY_THE_DAY;

/// How often in a row an evaluation waits for a provider, unless it is told
/// otherwise.
const USUAL_WAITS: usize = 3;

/// A dataset, and how a job is to be run over it.
///
/// Give it to [`Evaluation::prepare`](super::Evaluation::prepare).
///
/// ```no_run
/// use acton_ai::eval::{Bar, Baseline, DatasetFile, EvalError, EvalSetup, Grader};
/// use std::path::Path;
///
/// fn candidate() -> Result<EvalSetup, EvalError> {
///     let dataset = DatasetFile::read(Path::new("cases.jsonl"))?;
///     let main = Baseline::read(Path::new("eval/main/results.json"))?;
///     Ok(EvalSetup::new(dataset)
///         .trials(3)
///         .at_once(4)
///         .grader(Grader::command("./judge.sh"))
///         .baseline(main)
///         .bar(Bar::default().max_drop(0.05))
///         .out("eval/candidate"))
/// }
/// ```
#[derive(Debug, Clone)]
#[must_use]
pub struct EvalSetup {
    pub(super) dataset: DatasetFile,
    pub(super) trials: usize,
    pub(super) at_once: usize,
    pub(super) grader: Option<Grader>,
    pub(super) baseline: Option<Baseline>,
    pub(super) bar: Option<Bar>,
    pub(super) out: Option<PathBuf>,
    pub(super) in_a_copy: bool,
    /// Has a model on this machine or this network do one trial at a time,
    /// whatever `at_once` says.
    pub(super) alone_on_a_machine: bool,
    pub(super) limit_mb: u64,
    pub(super) waits: usize,
}

impl EvalSetup {
    /// Runs each case of `dataset` once, one trial at a time, and keeps no
    /// files.
    pub const fn new(dataset: DatasetFile) -> Self {
        Self {
            dataset,
            trials: 1,
            at_once: 1,
            grader: None,
            baseline: None,
            bar: None,
            out: None,
            in_a_copy: false,
            alone_on_a_machine: false,
            limit_mb: 0,
            waits: USUAL_WAITS,
        }
    }

    /// Runs each case this often, and never less than once. More trials
    /// tell a case that fails now and then from one that always does.
    pub fn trials(mut self, times: usize) -> Self {
        self.trials = times.max(1);
        self
    }

    /// Lets this many trials go at once, and never fewer than one. They
    /// work in the same folder, unless each has a
    /// [copy](Self::in_a_copy).
    pub fn at_once(mut self, trials: usize) -> Self {
        self.at_once = trials.max(1);
        self
    }

    /// Has `grader` judge each answer after its case's own checks.
    pub fn grader(mut self, grader: Grader) -> Self {
        self.grader = Some(grader);
        self
    }

    /// Compares the results with this earlier run, case by case.
    pub fn baseline(mut self, baseline: Baseline) -> Self {
        self.baseline = Some(baseline);
        self
    }

    /// Holds the results to `bar`. Without this every trial has to pass, or
    /// with a [`baseline`](Self::baseline), the pass rate may not fall.
    pub const fn bar(mut self, bar: Bar) -> Self {
        self.bar = Some(bar);
        self
    }

    /// Writes `results.json` into this folder, and one run record for each
    /// trial into its folder `records`. Only their owner can read them.
    ///
    /// Complete results that are there already are replaced once every trial
    /// is done. Until then, and for good when the evaluation ends early, this
    /// one's files are in the folder `unfinished` beside them.
    pub fn out(mut self, folder: impl Into<PathBuf>) -> Self {
        self.out = Some(folder.into());
        self
    }

    /// Removes the oldest of the evaluations and line-ups beside this one
    /// once all of them together take more than `limit_mb` MB. 0, as at the
    /// start, removes nothing.
    ///
    /// It is for a program that gives each evaluation a new folder in one
    /// folder for all of them: that one is the folder which holds
    /// [`out`](Self::out). Without `out` there is nothing to keep small.
    /// The removing is done by [`shutdown`](super::Evaluation::shutdown),
    /// which says [what went](super::EvaluationUsage::removed).
    ///
    /// Evaluations with a part of their trials only go first, and those that
    /// a later one is compared with last: the newest complete one of every
    /// job, and the one that it was compared with itself. This evaluation
    /// stays, and so does one that still runs, here or in another program.
    /// Only files that an evaluation or a line-up wrote are removed, and a
    /// line-up goes as a whole. When the folder around `out` is itself that
    /// of a line-up or an evaluation, nothing goes. A line-up that was killed
    /// before its first `lineup.json` can't be told from other folders, and
    /// stays.
    pub const fn with_limit_mb(mut self, limit_mb: u64) -> Self {
        self.limit_mb = limit_mb;
        self
    }

    /// Waits up to `times` times in a row for a provider that is down, and
    /// then gives up. 0 waits for none. Without this it is three times.
    ///
    /// A provider that failed several times in a row is
    /// [left alone](crate::llm::CircuitBreakerConfig) for a while, usually
    /// 30 seconds, and what is asked of it meanwhile is refused. A trial
    /// whose first request is refused so has sent nothing, spent nothing and
    /// run no tool. It goes back in line, and no other begins. So does one
    /// for which no connection could be made.
    /// It goes out again at once, as often in all as it takes failures to
    /// leave the provider alone, and otherwise after the wait. After that
    /// while one trial is let out, and the others follow once the provider
    /// has answered it, which also starts the count again.
    ///
    /// A provider that has not answered a trial yet, nor one of an earlier
    /// model of a [line-up](super::Lineup), is not waited for: its address,
    /// or the name of the model, is as likely to be wrong. The evaluation
    /// then makes no other trial once it is left alone. Nor does it when as
    /// many trials in a row were [refused](crate::error::ActonAIError::was_refused)
    /// and none of its own was answered, with 0 waits too.
    ///
    /// When the last wait has brought nothing, the trials that are left are
    /// not made. They are [not judged](super::TrialOutcome::NotJudged) and
    /// marked as [not sent](super::TrialResult::not_sent). Trials whose
    /// requests did go out and failed stay as they are: they are not made
    /// again. Trials that each work in a [copy](Self::in_a_copy) know of each
    /// other's failures, so it is the same for them.
    pub const fn waits(mut self, times: usize) -> Self {
        self.waits = times;
        self
    }

    /// Gives each trial of a job that can change files a copy of its git
    /// repository to work in. So every trial starts from the same files, and
    /// the original stays as it is. A job that only reads works in the
    /// original all the same.
    ///
    /// The files are copied once, as the evaluation is prepared, with changes
    /// that are not committed and without what git ignores. The copy of a
    /// trial is made from that as it begins, and removed once its answer was
    /// judged. A grader command runs in it, and a grader function finds it in
    /// [`Graded::workspace`](super::Graded::workspace). The instruction files
    /// and everything else the job is given are read once, for all trials.
    ///
    /// The trials share the files git keeps its history in, `.git/objects`,
    /// and nothing with the original. Git never changes such a file once it
    /// is written. A command that makes one writable and writes to it changes
    /// it for the other trials too.
    ///
    /// Each trial has a runtime of its own, with MCP servers of its own, on
    /// one set of books and under one rate limit. What a server keeps
    /// elsewhere, and what a command does in folders outside the workspace,
    /// is not in a copy: see [`EvalNotice::NotCopied`].
    ///
    /// The copies are in the folder for temporary files, which a sandboxed
    /// command may use. So a command that goes looking there can reach the
    /// copies of other trials that run at that moment. Always
    /// [shut the evaluation down](super::Evaluation::shutdown): that removes
    /// them. When the program is killed, the next evaluation that makes
    /// copies removes what is left.
    ///
    /// Outside a git repository such a job is
    /// [refused](EvaluationErrorKind::NotInGit). A
    /// [`Lineup`](super::Lineup) makes copies whether or not this is said.
    pub const fn in_a_copy(mut self) -> Self {
        self.in_a_copy = true;
        self
    }

    /// The bar the results are held to.
    pub(super) fn in_force(&self) -> Bar {
        match (self.bar, &self.baseline) {
            (Some(bar), _) => bar,
            (None, Some(_)) => Bar::default(),
            (None, None) => Bar::every_trial(),
        }
    }

    /// Looks for what is wrong with the setup itself.
    pub(super) fn check(&self) -> Result<(), EvaluationErrorKind> {
        let cases = &self.dataset.dataset.cases;
        // A case that checks nothing passes whatever the model says, and a
        // pass rate with such cases in it reads better than it is.
        let unchecked = cases.iter().find(|case| case.expect.is_empty());
        if let (Some(case), None) = (unchecked, &self.grader) {
            return Err(EvaluationErrorKind::NothingChecked {
                dataset: self.dataset.info.path.clone(),
                case: case.id.clone(),
            });
        }
        let mut ids = cases.iter().map(|case| case.id.as_str());
        match &self.baseline {
            Some(baseline) if !baseline.shares_a_case(&mut ids) => {
                Err(EvaluationErrorKind::NothingToCompare {
                    baseline: baseline.name.clone(),
                })
            }
            _ => Ok(()),
        }
    }
}

/// Something that a person should know before the trials are paid for. It
/// keeps nothing from running.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum EvalNotice {
    /// Cases come from turns that called tools whose answers change from day
    /// to day, and the job doesn't name them. They are not run as their
    /// turns were.
    LiveToolsMissing {
        /// How many cases.
        cases: usize,
        /// The tools, each once.
        tools: Vec<String>,
    },
    /// Cases go on from earlier calls of tools that the job doesn't have.
    /// The model reads what those calls returned and can't call them again.
    EarlierToolsMissing {
        /// How many cases.
        cases: usize,
        /// The tools, each once.
        tools: Vec<String>,
    },
    /// The job can change files, and its trials work in the original: a
    /// later one sees what earlier ones did there. With
    /// [`in_a_copy`](EvalSetup::in_a_copy) each starts from the same files.
    WorksInPlace,
    /// The job can change files, so each trial works in a
    /// [copy](EvalSetup::in_a_copy) of the repository.
    WorksInCopies {
        /// How many bytes the copy of one trial takes. As many copies are
        /// there at once as trials run, and one more that they are made
        /// from.
        each: u64,
        /// How many bytes git's history takes, which is there once for all
        /// of them.
        shared: u64,
    },
    /// What the job can reach that is not in the copies.
    NotCopied {
        /// The MCP servers it has. What they do is up to them.
        servers: Vec<String>,
        /// The folders outside the workspace that its commands may write
        /// in.
        folders: Vec<PathBuf>,
    },
}

/// What a person should know of `cases` before a job runs them that has
/// `tools` and names the `live_tools` among them.
pub(super) fn notices(cases: &[Case], live_tools: &[String], tools: &[String]) -> Vec<EvalNotice> {
    let mut notices = Vec::new();
    // Only the tools a job must name to have: anything else in a dataset
    // someone wrote by hand is not this rule's business.
    let live = lacking(cases, |case| {
        let named = case.written()["meta"]["live_tools"].as_array();
        let named = named.into_iter().flatten();
        named
            .filter_map(serde_json::Value::as_str)
            .filter(|tool| CHANGES_BY_THE_DAY.contains(tool))
            .filter(|tool| !live_tools.iter().any(|has| has == tool))
            .map(str::to_string)
            .collect()
    });
    if let Some((cases, tools)) = live {
        notices.push(EvalNotice::LiveToolsMissing { cases, tools });
    }
    let earlier = lacking(cases, |case| {
        let calls = case.history.iter().flat_map(|said| &said.tool_calls);
        calls
            .filter(|call| !tools.contains(&call.name))
            .map(|call| call.name.clone())
            .collect()
    });
    if let Some((cases, tools)) = earlier {
        notices.push(EvalNotice::EarlierToolsMissing { cases, tools });
    }
    notices
}

/// How many cases lack a tool, and which tools, each once. `None` when none
/// does.
fn lacking(cases: &[Case], lacks: impl Fn(&Case) -> Vec<String>) -> Option<(usize, Vec<String>)> {
    let mut tools = Vec::new();
    let mut from = 0;
    for case in cases {
        let missing = lacks(case);
        from += usize::from(!missing.is_empty());
        for tool in missing {
            if !tools.contains(&tool) {
                tools.push(tool);
            }
        }
    }
    (from > 0).then_some((from, tools))
}

/// Why an evaluation could not be prepared or run.
///
/// A trial that fails is no such error: it is counted in the
/// [results](super::EvalResults).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct EvaluationError {
    /// What is in the way.
    pub kind: EvaluationErrorKind,
    /// The folder with [copies](EvalSetup::in_a_copy) of the files, when it
    /// could not be removed.
    pub copy_left: Option<Box<Path>>,
}

/// What is in the way of an evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum EvaluationErrorKind {
    /// A case has no checks and there is no grader, so any answer would
    /// pass it.
    NothingChecked {
        /// The dataset's file.
        dataset: String,
        /// The case's ID.
        case: String,
    },
    /// The baseline has no case that is in this dataset.
    NothingToCompare {
        /// Its [name](Baseline::name).
        baseline: String,
    },
    /// The folder for the results could not be made.
    NoFolder {
        /// The folder.
        path: PathBuf,
        /// Why.
        why: String,
    },
    /// The job could not be started.
    Job(JobError),
    /// A case has no input, and the job has no template to make a message
    /// from its parameters.
    NoInput {
        /// The case's ID.
        case: String,
        /// The job.
        job: String,
    },
    /// A [copy](EvalSetup::in_a_copy) was asked for, and the job's workspace
    /// is in no git repository.
    NotInGit {
        /// The workspace.
        workspace: PathBuf,
    },
    /// A copy was asked for, and git ignores the workspace or finds no file
    /// in it, so the copy would be without it.
    LeftOutByGit {
        /// The workspace.
        workspace: PathBuf,
    },
    /// The files could not be copied.
    NoCopy {
        /// Why.
        why: String,
    },
    /// It was started before. Another run is another
    /// [`Evaluation`](super::Evaluation).
    StartedAlready,
    /// It has stopped, or its runtime is stopping.
    Stopped,
}

impl EvaluationError {
    /// What kind of failure this is.
    #[must_use]
    pub fn class(&self) -> FailureClass {
        match &self.kind {
            EvaluationErrorKind::Job(error) => error.class(),
            _ => FailureClass::Configuration,
        }
    }
}

impl From<EvaluationErrorKind> for EvaluationError {
    fn from(kind: EvaluationErrorKind) -> Self {
        Self {
            kind,
            copy_left: None,
        }
    }
}

impl From<JobError> for EvaluationError {
    fn from(error: JobError) -> Self {
        EvaluationErrorKind::Job(error).into()
    }
}

impl fmt::Display for EvaluationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.kind.fmt(f)
    }
}

impl fmt::Display for EvaluationErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NothingChecked { dataset, case } => write!(
                f,
                "dataset '{dataset}': case '{case}' has no checks under expect and there is no \
                 grader, so any answer would pass it"
            ),
            Self::NothingToCompare { baseline } => write!(
                f,
                "baseline '{baseline}': it has no case with an id that is in this dataset, so \
                 there is nothing to compare"
            ),
            Self::NoFolder { path, why } => {
                write!(f, "could not create '{}': {why}", path.display())
            }
            Self::Job(error) => error.fmt(f),
            Self::NoInput { case, job } => write!(
                f,
                "case '{case}' has no input, and the job '{job}' has no message_template to make \
                 one from its params"
            ),
            Self::NotInGit { workspace } => write!(
                f,
                "the job can change files and was to work in a copy of them, and '{}' is not in a \
                 git repository, which a copy is made from. A job whose tools only read needs none",
                workspace.display()
            ),
            Self::LeftOutByGit { workspace } => write!(
                f,
                "the job can change files and was to work in a copy of them, and git ignores '{}' \
                 or has no file in it, so a copy would be without it. A job whose tools only read \
                 needs none",
                workspace.display()
            ),
            Self::NoCopy { why } => write!(f, "the files could not be copied: {why}"),
            Self::StartedAlready => f.write_str("the evaluation was started before"),
            Self::Stopped => f.write_str("the evaluation has stopped"),
        }
    }
}

impl std::error::Error for EvaluationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match &self.kind {
            EvaluationErrorKind::Job(error) => Some(error),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::case::Dataset;
    use serde_json::json;

    fn cases(lines: &[&str]) -> Vec<Case> {
        let dataset = Dataset::parse(&lines.join("\n"));
        dataset.expect("the dataset reads").cases
    }

    fn named(tools: &[&str]) -> Vec<String> {
        tools.iter().map(ToString::to_string).collect()
    }

    #[test]
    fn live_tools_the_job_lacks_are_counted_by_case_and_named_once() {
        let cases = cases(&[
            r#"{"id":"a","input":"x","meta":{"live_tools":["web_search"]}}"#,
            r#"{"id":"b","input":"x","meta":{"live_tools":["web_search","latest_release"]}}"#,
            r#"{"id":"c","input":"x","meta":{"job":"chat"}}"#,
            r#"{"id":"d","input":"x"}"#,
        ]);
        let missing = |cases, tools: &[&str]| {
            let tools = named(tools);
            vec![EvalNotice::LiveToolsMissing { cases, tools }]
        };

        let none = notices(&cases, &[], &[]);
        assert_eq!(none, missing(2, &["web_search", "latest_release"]));
        // A job that names one of them is short of the other only.
        let one = notices(&cases, &named(&["web_search"]), &[]);
        assert_eq!(one, missing(1, &["latest_release"]));
        let both = named(&["web_search", "latest_release"]);
        assert_eq!(notices(&cases, &both, &[]), []);
    }

    #[test]
    fn tools_of_earlier_calls_that_the_job_lacks_are_named_once() {
        let case = |id: &str, tools: [&str; 2]| {
            let calls = tools.map(|tool| json!({ "id": tool, "name": tool, "arguments": {} }));
            let result = |id| json!({ "role": "tool", "tool_call_id": id, "content": "ok" });
            json!({ "id": id, "input": "x", "history": [
                { "role": "assistant", "content": "", "tool_calls": calls },
                result(tools[0]),
                result(tools[1]),
            ] })
            .to_string()
        };
        let cases = cases(&[
            &case("a", ["bash", "glob"]),
            &case("b", ["glob", "mine"]),
            r#"{"id":"c","input":"x"}"#,
        ]);
        let missing = |cases, tools: &[&str]| {
            let tools = named(tools);
            vec![EvalNotice::EarlierToolsMissing { cases, tools }]
        };

        let some = notices(&cases, &[], &named(&["glob", "bash"]));
        assert_eq!(some, missing(1, &["mine"]));
        assert_eq!(
            notices(&cases, &[], &[]),
            missing(2, &["bash", "glob", "mine"])
        );
        assert_eq!(notices(&cases, &[], &named(&["bash", "glob", "mine"])), []);
    }

    #[test]
    fn a_case_written_by_hand_says_nothing() {
        let cases = cases(&[
            r#"{"id":"a","input":"x","meta":{"live_tools":["bash", 3]}}"#,
            r#"{"id":"b","input":"x","meta":"a note"}"#,
        ]);
        assert_eq!(notices(&cases, &[], &[]), []);
    }
}
