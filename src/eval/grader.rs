//! Judging answers that a case's own checks cannot.

use std::any::Any;
use std::fmt;
use std::future::Future;
use std::io;
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Stdio};
use std::sync::Arc;
use std::time::Duration;

use acton_sandbox::RunningCommand;
use futures::future::BoxFuture;
use futures::FutureExt as _;
use tokio::io::AsyncWriteExt as _;

use crate::case::Case;
use crate::record::RunRecord;

/// The exit code with which a grader's command says that it could not judge
/// the answer, for a reason that is not the answer's.
pub const COULD_NOT_JUDGE: i32 = 75;

/// How long a grader may take over one answer unless it is told otherwise.
pub const USUAL_LIMIT: Duration = Duration::from_secs(120);

/// The exit codes of a shell that cannot run what it was given, or finds no
/// such command.
const NOT_RUN: [i32; 2] = [126, 127];

/// What a command that judges something says by its exit code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Says {
    Passed,
    Failed,
    /// The shell could not run it.
    NotRun,
    /// It could not judge.
    CanNotTell,
}

/// What such a command says with `code`.
pub(crate) fn says(code: i32) -> Says {
    match code {
        0 => Says::Passed,
        COULD_NOT_JUDGE => Says::CanNotTell,
        code if NOT_RUN.contains(&code) => Says::NotRun,
        _ => Says::Failed,
    }
}

/// The most characters kept of what a grader's command said.
const MOST_SAID: usize = 300;

type Judges = dyn Fn(Graded) -> BoxFuture<'static, Judgement> + Send + Sync;

/// A program or a function that judges each answer, after its case's own
/// checks.
///
/// ```
/// use acton_ai::eval::{Grader, Judgement};
///
/// let short = Grader::function("short enough", |graded| async move {
///     if graded.answer.chars().count() <= 200 {
///         Judgement::Passed
///     } else {
///         Judgement::failed("it is longer than 200 characters")
///     }
/// });
/// assert_eq!(short.name(), "short enough");
/// ```
#[derive(Clone)]
pub struct Grader {
    name: String,
    how: How,
    limit: Duration,
    /// Where a command runs, when that is not the program's own folder.
    folder: Option<PathBuf>,
}

#[derive(Clone)]
enum How {
    Command,
    Function(Arc<Judges>),
}

/// One answer, as a grader is shown it.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Graded {
    /// The case that was run.
    pub case: Case,
    /// Which run of the case this was, counted from 1.
    pub trial: usize,
    /// The answer as the model wrote it.
    pub answer: String,
    /// The run's record: its tool calls, tokens and messages.
    pub record: Option<Arc<RunRecord>>,
    /// The file the record is in, when one is kept.
    pub record_file: Option<PathBuf>,
    /// The folder the run's tools worked in. For a job that changes files it
    /// is the [copy](super::EvalSetup::in_a_copy) of this trial, in a
    /// [`Lineup`](super::Lineup) always. It is removed once this is judged.
    pub workspace: Option<PathBuf>,
}

impl Graded {
    /// The answer of run `trial` of `case`, with no record.
    #[must_use]
    pub fn new(case: Case, trial: usize, answer: impl Into<String>) -> Self {
        Self {
            case,
            trial,
            answer: answer.into(),
            record: None,
            record_file: None,
            workspace: None,
        }
    }

    /// With the run's record.
    #[must_use]
    pub fn with_record(mut self, record: Arc<RunRecord>) -> Self {
        self.record = Some(record);
        self
    }

    /// With the file the run's record is in.
    #[must_use]
    pub fn kept_at(mut self, file: Option<PathBuf>) -> Self {
        self.record_file = file;
        self
    }

    /// With the folder the run's tools worked in.
    #[must_use]
    pub fn worked_in(mut self, workspace: impl Into<PathBuf>) -> Self {
        self.workspace = Some(workspace.into());
        self
    }
}

/// What a grader makes of an answer.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Judgement {
    /// The answer is right.
    Passed,
    /// It is not.
    Failed(GraderFailure),
    /// The grader cannot tell, for a reason that is not the answer's: the
    /// model it asks is down, for instance. The sentence says why.
    ///
    /// The trial is then not counted as a wrong answer when the bar is
    /// missed. A grader that broke *because* of the answer, by running what
    /// the model wrote, has to say [`Failed`](Self::Failed).
    CouldNotJudge(String),
}

impl Judgement {
    /// The answer is wrong, and `reason` says why.
    pub fn failed(reason: impl Into<String>) -> Self {
        Self::Failed(GraderFailure::Said(reason.into()))
    }

    /// The grader cannot tell, and `why` says what kept it from telling.
    pub fn could_not_judge(why: impl fmt::Display) -> Self {
        Self::CouldNotJudge(format!("the grader could not judge it: {why}"))
    }
}

/// Why a grader did not pass an answer.
///
/// Its `Display` is the sentence `acton-ai eval` writes to its results.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum GraderFailure {
    /// A function's reason.
    Said(String),
    /// Its command ended with this code.
    Exited {
        /// The exit code.
        code: i32,
        /// The first line it printed.
        said: Option<String>,
    },
    /// Its command was ended by a signal.
    Signalled {
        /// The first line it printed.
        said: Option<String>,
    },
    /// Its function panicked.
    Panicked {
        /// The first line of the panic's message.
        said: Option<String>,
    },
    /// It was stopped at its time limit.
    TimedOut(Duration),
}

impl GraderFailure {
    /// What kept the grader from judging, when it is the grader that is
    /// broken: it panicked, or a shell could not run its command.
    ///
    /// The answer can be the cause of either, when a function takes it apart
    /// or a command runs what the model wrote. So this alone does not say
    /// which it was.
    pub(super) fn if_it_is_broken(&self) -> Option<String> {
        match self {
            Self::Exited { code, said } if says(*code) == Says::NotRun => Some(match said {
                Some(said) => format!("the grader could not be run: {said}"),
                None => format!("the grader could not be run: exit code {code}"),
            }),
            Self::Panicked { .. } => Some(self.to_string()),
            _ => None,
        }
    }
}

impl fmt::Display for GraderFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Said(said)
            | Self::Exited {
                said: Some(said), ..
            }
            | Self::Signalled { said: Some(said) } => write!(f, "the grader failed it: {said}"),
            Self::Exited { code, said: None } => {
                write!(f, "the grader failed it with exit code {code}")
            }
            Self::Signalled { said: None } => f.write_str("the grader was stopped by a signal"),
            Self::Panicked { said: Some(said) } => write!(f, "the grader panicked: {said}"),
            Self::Panicked { said: None } => f.write_str("the grader panicked"),
            Self::TimedOut(limit) => {
                write!(f, "the grader did not finish in {limit:?} and was stopped")
            }
        }
    }
}

impl Grader {
    /// A shell command that judges each answer. It runs in `sh`, and on Windows
    /// in the bash of Git for Windows, as the `bash` tool does.
    ///
    /// It reads the answer on standard input and finds the case as JSON in
    /// `ACTON_EVAL_CASE`, its ID in `ACTON_EVAL_CASE_ID`, the trial's number
    /// in `ACTON_EVAL_TRIAL`, the folder the run's tools worked in in
    /// `ACTON_EVAL_WORKSPACE` and, when one is kept, the file of the run's
    /// record in `ACTON_EVAL_RECORD`. It runs in the program's own folder,
    /// with the rest of its environment. In a [`Lineup`](super::Lineup) of a
    /// job that changes files it runs at the same place in the candidate's
    /// copy of them, or in the copied workspace when the program runs
    /// outside the repository.
    ///
    /// Exit code 0 passes the answer and [`COULD_NOT_JUDGE`] says that it
    /// cannot tell. Anything else fails it, and the first line it printed
    /// is the reason.
    pub fn command(line: impl Into<String>) -> Self {
        Self::by(line.into(), How::Command)
    }

    /// A function that judges each answer. `name` is what the results call
    /// it.
    ///
    /// A function that panics fails the answer, because what it could not
    /// take apart is often the answer. Only one that panics for every answer
    /// is taken to be broken. Return [`Judgement::CouldNotJudge`] for what
    /// is not the answer's doing.
    pub fn function<F, J>(name: impl Into<String>, judge: F) -> Self
    where
        F: Fn(Graded) -> J + Send + Sync + 'static,
        J: Future<Output = Judgement> + Send + 'static,
    {
        let judge = move |graded| judge(graded).boxed();
        Self::by(name.into(), How::Function(Arc::new(judge)))
    }

    fn by(name: String, how: How) -> Self {
        Self {
            name,
            how,
            limit: USUAL_LIMIT,
            folder: None,
        }
    }

    /// Runs the command in `folder` and not in the program's own.
    pub(super) fn running_in(mut self, folder: PathBuf) -> Self {
        self.folder = Some(folder);
        self
    }

    /// With `limit` for each answer, in place of [`USUAL_LIMIT`]. A grader
    /// that takes longer is stopped, and the answer fails: what hangs is
    /// often what the model wrote.
    #[must_use]
    pub fn within(mut self, limit: Duration) -> Self {
        self.limit = limit;
        self
    }

    /// What the results call it: the command, or the function's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Judges one answer.
    ///
    /// Dropping the future stops the grader's command with everything it
    /// started.
    pub async fn judge(&self, graded: Graded) -> Judgement {
        let judged = async {
            match &self.how {
                How::Command => by_command(&self.name, self.folder.as_deref(), &graded).await,
                How::Function(judge) => AssertUnwindSafe(async { judge(graded).await })
                    .catch_unwind()
                    .await
                    .unwrap_or_else(|panic| {
                        let said = message_of(&*panic);
                        Judgement::Failed(GraderFailure::Panicked { said })
                    }),
            }
        };
        tokio::time::timeout(self.limit, judged)
            .await
            .unwrap_or(Judgement::Failed(GraderFailure::TimedOut(self.limit)))
    }
}

impl fmt::Debug for Grader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Grader")
            .field("name", &self.name)
            .field("limit", &self.limit)
            .finish_non_exhaustive()
    }
}

/// Hands an answer to a command and reads its exit code.
async fn by_command(line: &str, folder: Option<&Path>, graded: &Graded) -> Judgement {
    let started =
        command(line, folder, graded).and_then(|mut command| RunningCommand::spawn(&mut command));
    let running = match started {
        Ok(running) => running,
        Err(error) => {
            return Judgement::CouldNotJudge(format!("the grader could not be started: {error}"))
        }
    };
    match ended(running, graded.answer.as_bytes()).await {
        Ok((status, said)) => judgement(status, said),
        // It ran, and what came of it is not known.
        Err(error) => {
            Judgement::CouldNotJudge(format!("the grader could not be waited for: {error}"))
        }
    }
}

/// The command, ready to start.
fn command(
    line: &str,
    folder: Option<&Path>,
    graded: &Graded,
) -> io::Result<tokio::process::Command> {
    let mut command = shell(line, folder)?;
    command
        .env("ACTON_EVAL_CASE", graded.case.written().to_string())
        .env("ACTON_EVAL_CASE_ID", &graded.case.id)
        .env("ACTON_EVAL_TRIAL", graded.trial.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(record) = &graded.record_file {
        let record = std::path::absolute(record).unwrap_or_else(|_| record.clone());
        command.env("ACTON_EVAL_RECORD", record);
    }
    if let Some(workspace) = &graded.workspace {
        command.env("ACTON_EVAL_WORKSPACE", workspace);
    }
    Ok(command)
}

/// Gives the command its input and waits for its end. The first line it
/// printed comes with it.
async fn ended(
    mut running: RunningCommand,
    answer: &[u8],
) -> io::Result<(ExitStatus, Option<String>)> {
    let stdin = running.take_stdin();
    let feed = async move {
        if let Some(mut stdin) = stdin {
            // A grader that decides without reading its input closes the
            // pipe early, which is its business.
            let _ = stdin.write_all(answer).await;
            let _ = stdin.shutdown().await;
        }
    };
    let ((), printed) = tokio::join!(feed, running.read_output());
    let (stdout, stderr) = printed?;
    let said = [&stdout, &stderr]
        .into_iter()
        .find_map(|stream| first_line(&String::from_utf8_lossy(stream)));
    Ok((running.finish().await?, said))
}

/// The first line of `text` that is not blank, cut to [`MOST_SAID`].
fn first_line(text: &str) -> Option<String> {
    text.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(|line| line.chars().take(MOST_SAID).collect())
}

/// What a panic said. `None` when it carried no text.
fn message_of(panic: &(dyn Any + Send)) -> Option<String> {
    let text = panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))?;
    first_line(text)
}

fn judgement(status: ExitStatus, said: Option<String>) -> Judgement {
    let Some(code) = status.code() else {
        return Judgement::Failed(GraderFailure::Signalled { said });
    };
    match says(code) {
        Says::Passed => Judgement::Passed,
        Says::CanNotTell => Judgement::could_not_judge(
            said.unwrap_or_else(|| format!("it ended with exit code {code}")),
        ),
        // Whether it is broken shows once it did so for every answer.
        Says::Failed | Says::NotRun => Judgement::Failed(GraderFailure::Exited { code, said }),
    }
}

/// A command line for the shell that the `bash` tool uses, which runs in
/// `folder`.
#[cfg(not(windows))]
#[allow(clippy::unnecessary_wraps)]
fn shell(line: &str, folder: Option<&Path>) -> io::Result<tokio::process::Command> {
    let mut command = tokio::process::Command::new("sh");
    command.arg("-c").arg(line);
    if let Some(folder) = folder {
        command.current_dir(folder);
    }
    Ok(command)
}

/// A command line for the shell that the `bash` tool uses, which runs in
/// `folder`.
#[cfg(windows)]
fn shell(line: &str, folder: Option<&Path>) -> io::Result<tokio::process::Command> {
    let bash = crate::git_bash::here(folder)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, crate::git_bash::MISSING))?;
    Ok(crate::git_bash::running(&bash, line, folder))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::case::Dataset;

    fn graded(answer: &str) -> Graded {
        let case = Dataset::parse(r#"{"id": "refund", "input": "x", "meta": {"wants": "days"}}"#)
            .expect("the case reads")
            .cases
            .remove(0);
        Graded::new(case, 2, answer)
    }

    #[tokio::test]
    async fn a_function_judges_with_all_three_outcomes() {
        let grader = Grader::function("length", |graded| async move {
            match graded.answer.as_str() {
                "good" => Judgement::Passed,
                "bad" => Judgement::failed("too vague"),
                _ => Judgement::could_not_judge("the judge is down"),
            }
        });

        assert_eq!(grader.judge(graded("good")).await, Judgement::Passed);
        let Judgement::Failed(failure) = grader.judge(graded("bad")).await else {
            panic!("the answer is bad");
        };
        assert_eq!(failure.to_string(), "the grader failed it: too vague");
        assert_eq!(
            grader.judge(graded("other")).await,
            Judgement::CouldNotJudge("the grader could not judge it: the judge is down".into())
        );
    }

    #[tokio::test]
    async fn a_function_that_panics_fails_the_answer_with_what_it_said() {
        let grader = Grader::function("takes it apart", |graded| async move {
            let _: u32 = graded.answer.parse().expect("the answer is a number");
            Judgement::Passed
        });

        assert_eq!(grader.judge(graded("5")).await, Judgement::Passed);
        let Judgement::Failed(failure) = grader.judge(graded("soon")).await else {
            panic!("the answer is no number");
        };
        assert_eq!(
            failure.to_string(),
            "the grader panicked: the answer is a number: ParseIntError { kind: InvalidDigit }"
        );
    }

    #[cfg(unix)]
    mod commands {
        use super::*;
        use std::time::Instant;

        async fn judged(line: &str, answer: &str) -> Judgement {
            Grader::command(line).judge(graded(answer)).await
        }

        async fn failure(line: &str) -> String {
            match judged(line, "soon").await {
                Judgement::Failed(failure) => failure.to_string(),
                other => panic!("it fails the answer, and came to {other:?}"),
            }
        }

        #[tokio::test]
        async fn a_grader_reads_the_answer_and_passes_it_by_exiting_zero() {
            assert_eq!(judged("grep -q days", "in 5 days").await, Judgement::Passed);
        }

        #[tokio::test]
        async fn a_grader_fails_an_answer_and_its_first_line_is_the_reason() {
            assert_eq!(
                failure("cat >/dev/null; echo; echo 'too vague'; exit 3").await,
                "the grader failed it: too vague"
            );
        }

        #[tokio::test]
        async fn a_silent_grader_fails_with_its_exit_code() {
            assert_eq!(
                failure("exit 3").await,
                "the grader failed it with exit code 3"
            );
        }

        #[tokio::test]
        async fn a_grader_ended_by_a_signal_fails_the_answer() {
            assert_eq!(
                failure("kill -9 $$").await,
                "the grader was stopped by a signal"
            );
        }

        #[tokio::test]
        async fn exit_code_75_says_that_it_could_not_judge() {
            assert_eq!(
                judged("echo 'the judge is down' >&2; exit 75", "soon").await,
                Judgement::CouldNotJudge("the grader could not judge it: the judge is down".into())
            );
            assert_eq!(
                judged("exit 75", "soon").await,
                Judgement::CouldNotJudge(
                    "the grader could not judge it: it ended with exit code 75".into()
                )
            );
        }

        #[tokio::test]
        async fn a_grader_is_told_which_case_and_trial_it_is_judging() {
            let told = judged(
                r#"test "$ACTON_EVAL_CASE_ID" = refund && test "$ACTON_EVAL_TRIAL" = 2 \
                   && printf %s "$ACTON_EVAL_CASE" | grep -q '"wants":"days"'"#,
                "anything",
            )
            .await;

            assert_eq!(told, Judgement::Passed);
        }

        #[tokio::test]
        async fn a_grader_is_told_where_the_run_worked_and_runs_where_it_is_sent() {
            let folders = [(); 2].map(|()| tempfile::tempdir().expect("a temp dir"));
            let [worked, sent] = folders.each_ref().map(|it| {
                let folder = it.path().canonicalize().expect("it is there");
                std::fs::write(folder.join("mark"), "").expect("written");
                folder
            });
            let line = r#"test -e "$ACTON_EVAL_WORKSPACE/mark" && test -e mark \
                          && test "$ACTON_EVAL_WORKSPACE" != "$PWD""#;
            let grader = Grader::command(line);

            let there = grader.clone().running_in(sent);
            let told = there.judge(graded("x").worked_in(&worked)).await;
            assert_eq!(told, Judgement::Passed);
            let here = grader.judge(graded("x").worked_in(&worked)).await;
            assert_ne!(here, Judgement::Passed);
        }

        #[tokio::test]
        async fn a_grader_that_hangs_is_stopped_with_what_it_started() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let late = dir.path().join("late");
            // Not the shell itself but a command it started keeps it busy.
            let line = format!("(sleep 5; echo x > '{}'); true", late.display());
            let started = Instant::now();

            let judged = Grader::command(line)
                .within(Duration::from_millis(200))
                .judge(graded("soon"))
                .await;

            let Judgement::Failed(failure) = judged else {
                panic!("it fails the answer, and came to {judged:?}");
            };
            assert_eq!(
                failure.to_string(),
                "the grader did not finish in 200ms and was stopped"
            );
            assert!(
                started.elapsed() < Duration::from_secs(5),
                "it was waited for"
            );
            tokio::time::sleep_until((started + Duration::from_secs(7)).into()).await;
            assert!(!late.exists(), "what it started went on without it");
        }
    }
}
