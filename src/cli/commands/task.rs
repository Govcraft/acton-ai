//! The `task` command: work that agents do in a project.
//!
//! The library's [`ProjectWork`](crate::projects::work::ProjectWork) has the
//! tasks, as it does for any front end. Here is what a person types for each
//! step, and what a terminal says about it. A command that waits for an
//! answer is the only one that has the task open meanwhile, so whatever ends
//! the command stops the agent.

pub(super) mod checks;
mod open;
mod typed;
pub(super) mod words;

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{json, Value};

use self::checks::{ends_as, of_check, told_check, Of, Printed};
pub(super) use self::typed::does;
use self::words::{
    after, amount, began, changed, diff_line, ignored, ignored_until_then, kept_by, left, listed,
    nobody_allowed, not_done, not_fitting, row, settled, shown, went_back,
};
use super::chat::{answer_in, until_answered, Arriving};
use crate::accounting::{dollars_to_microusd, Allowance};
use crate::approval::make_safe;
use crate::cli::error::{CliError, SENT_NOTHING};
use crate::cli::output::{OutputMode, OutputWriter, ResponseMetadata};
use crate::cli::program_name;
use crate::cli::projects::{
    folder_around, folder_called, folder_in, parse_dollars, used_up_in_a_shell,
};
use crate::cli::runtime::show_failed_requests;
use crate::cli::stopping::{runs_end, unless, RunsEnded};
use crate::cli::tasks::{Answers, TaskDesk};
use crate::cli::trust::TrustArgs;
use crate::cli::ConfigSource;
use crate::error::ActonAIError;
use crate::projects::work::{
    CheckStep, CheckTask, FitTask, FollowUp, HandOut, LookAtTask, OpenTask, QueuedFor,
    ReadTaskDiff, RenameTask, SetTaskBudget, Settle, SettleTask, StartTask, StopTask,
    SwapTaskVersions, Task, TaskError, TaskNow, TaskRuns, TaskStage, TaskView, WatchTasks,
};
use crate::stream::CollectedResponse;
use crate::worktrees::{Change, ChangedFile, HowChanged, MergeAs, WorktreeError};

/// Said when a worktree's files had to be made again.
const LOST_FILES: &str = "Somebody deleted the files of its worktree. They are back as they were \
                          last seen, so the agent may speak of changes that are not there.";

/// Options for the task command.
#[derive(Debug, clap::Args)]
pub struct TaskArgs {
    /// The project, as `project list` names it. Without this it is the one
    /// about the folder you are in.
    #[arg(long, value_name = "PROJECT")]
    pub project: Option<String>,
    #[command(subcommand)]
    pub command: TaskCommand,
}

impl TaskArgs {
    /// Whether the command shows a task's chat, for the person to stay in.
    pub(crate) const fn opens_a_chat(&self) -> bool {
        matches!(self.command, TaskCommand::Open { .. })
    }

    /// Whether an agent works while the command runs, and has to be stopped
    /// when the command is.
    pub(crate) const fn runs(&self) -> bool {
        matches!(
            self.command,
            TaskCommand::New { .. }
                | TaskCommand::Start { .. }
                | TaskCommand::Say { .. }
                | TaskCommand::Check { .. }
                | TaskCommand::Fit { back: false, .. }
        )
    }
}

/// What a task may use. A limit that is not named stays as it is.
#[derive(Debug, clap::Args)]
pub struct Budget {
    /// The most dollars it may cost, in place of what the project gives each
    /// task. A limit in tokens holds beside it.
    #[arg(long, value_name = "DOLLARS", value_parser = parse_dollars)]
    pub budget_usd: Option<f64>,
    /// The most tokens it may use, in place of what the project gives each
    /// task. A limit in dollars holds beside it.
    #[arg(long, value_name = "NUMBER", value_parser = clap::value_parser!(u64).range(1..))]
    pub budget_tokens: Option<u64>,
}

impl Budget {
    /// The limits, with those of `now` where none was named. `None` when
    /// neither was.
    fn over(&self, now: Allowance) -> Option<Allowance> {
        let (dollars, tokens) = (self.budget_usd, self.budget_tokens);
        (dollars.is_some() || tokens.is_some()).then(|| Allowance {
            microusd: dollars.map(dollars_to_microusd).or(now.microusd),
            tokens: tokens.or(now.tokens),
        })
    }
}

/// What to do with the tasks.
#[derive(Debug, clap::Subcommand)]
pub enum TaskCommand {
    /// List the tasks that you have not decided about yet.
    List {
        /// List those that you are done with too.
        #[arg(long)]
        all: bool,
    },
    /// Show one task: what was asked, the answer, and what it changed.
    Show {
        /// Its number, as `list` gives it.
        task: u32,
    },
    /// Hand out work, wait for the answer, and write it.
    ///
    /// A project's check that fails is said and doesn't change how the
    /// command ends. `task check` ends with 8 then, and with 1 when nobody
    /// can tell.
    New {
        /// What is to be done.
        #[arg(required = true, num_args = 1..)]
        words: Vec<String>,
        /// Who does it, as `agent list` names them. Without this it is an
        /// agent without a role, on your default provider.
        #[arg(long, value_name = "NAME")]
        agent: Option<String>,
        /// Have it look only: it gets no tool that changes files.
        #[arg(long)]
        read_only: bool,
        /// Begin with what this task changed, before you merge that: to have
        /// it checked, or gone on with.
        #[arg(long, value_name = "TASK")]
        from: Option<u32>,
        /// The folder of the project that it works in, by its path or its
        /// name. Without this it is the one you are in, or else the
        /// project's first. It reads the others and changes nothing there.
        #[arg(long = "in", value_name = "FOLDER")]
        folder: Option<PathBuf>,
        #[command(flatten)]
        budget: Budget,
    },
    /// Begin a task that could not begin, or have one go on.
    ///
    /// One that was stopped, failed, or broke off when its program ended goes
    /// on where it was: its agent takes up what it was asked last. A
    /// project's check that fails doesn't change how the command ends.
    Start {
        /// Its number, as `list` gives it.
        task: u32,
    },
    /// Tell a task's agent something more, and write what it answers.
    ///
    /// A project's check that fails is said and doesn't change how the
    /// command ends. `task check` ends with 8 then, and with 1 when nobody
    /// can tell.
    Say {
        /// Its number, as `list` gives it.
        task: u32,
        /// What to tell it.
        #[arg(required = true, num_args = 1..)]
        words: Vec<String>,
        /// Send the task's chat to a provider that has not seen it.
        #[arg(long)]
        elsewhere: bool,
    },
    /// Have the project's check look at what a task changed once more, as
    /// after you changed its files or agreed to the command.
    ///
    /// Where it fails, the task's agent goes back to work as it does after an
    /// answer of its own. The command fails then unless that puts it right.
    Check {
        /// Its number, as `list` gives it.
        task: u32,
    },
    /// Open a task's chat here, to watch the agent, answer what it asks and
    /// tell it more. Leaving the chat stops the agent.
    Open {
        /// Its number, as `list` gives it.
        task: u32,
    },
    /// Show line by line what a task changed.
    Diff {
        /// Its number, as `list` gives it.
        task: u32,
        /// Only these files, by their way from the top of the repository.
        files: Vec<PathBuf>,
    },
    /// Bring what a task changed to your folder. The task is done then.
    Merge {
        /// Its number, as `list` gives it.
        task: u32,
        /// The message of the commit. Without this it is the task's title,
        /// and below that what was asked.
        #[arg(long, short, value_name = "TEXT", conflicts_with = "as_edits")]
        message: Option<String>,
        /// Commit nothing: your files get the change, and you commit it.
        #[arg(long)]
        as_edits: bool,
        /// Lose the files in its worktree that git ignores. Without this it is
        /// refused while there are any, and they are named.
        #[arg(long)]
        lose_ignored: bool,
    },
    /// Keep what a task changed as a branch, for later. The task is done
    /// then.
    Keep {
        /// Its number, as `list` gives it.
        task: u32,
        /// The new branch.
        branch: String,
        /// The message of its commit. Without this it is the task's title,
        /// and below that what was asked.
        #[arg(long, short, value_name = "TEXT")]
        message: Option<String>,
        /// Lose the files in its worktree that git ignores. Without this it is
        /// refused while there are any, and they are named.
        #[arg(long)]
        lose_ignored: bool,
    },
    /// Have a task's agent fit its change to your branch, where both changed
    /// the same places. The change becomes another one: look at it before you
    /// merge.
    Fit {
        /// Its number, as `list` gives it.
        task: u32,
        /// Go back to the change from before that, or from that one to the
        /// fitted one again. No agent works for it.
        #[arg(long)]
        back: bool,
        /// Agree that the whole chat goes to another provider than before.
        #[arg(long)]
        elsewhere: bool,
    },
    /// Delete what a task changed. This cannot be undone.
    ThrowAway {
        /// Its number, as `list` gives it.
        task: u32,
        /// Delete it. Without this, nothing is deleted.
        #[arg(long)]
        force: bool,
    },
    /// Be done with a task that changed nothing.
    Close {
        /// Its number, as `list` gives it.
        task: u32,
        /// Lose the files in its worktree that git ignores. Without this it is
        /// refused while there are any, and they are named.
        #[arg(long)]
        lose_ignored: bool,
    },
    /// Let a task use more or less than before. A limit that you don't name
    /// stays as it is.
    Limit {
        /// Its number, as `list` gives it.
        task: u32,
        #[command(flatten)]
        budget: Budget,
        /// Give it what the project gives each task.
        #[arg(long, conflicts_with_all = ["budget_usd", "budget_tokens"])]
        as_project: bool,
    },
    /// Give a task another title.
    Rename {
        /// Its number, as `list` gives it.
        task: u32,
        /// The title.
        title: String,
    },
}

/// Execute the task command.
pub async fn execute<'a>(
    args: &TaskArgs,
    output: &OutputWriter,
    config_path: impl Into<ConfigSource<'a>>,
    provider: Option<&str>,
    trust: &TrustArgs,
) -> Result<(), CliError> {
    // Before anything begins, so that no agent is left without a word when
    // the command is stopped early.
    let ended = args.runs().then(runs_end);
    let answers = match args.opens_a_chat() {
        true if !OutputWriter::stdin_is_tty() => {
            return Err(CliError::request(
                "a task's chat needs a terminal. `task say` tells an agent something from a \
                 script, and `task show` prints what it answered",
            ));
        }
        true => Answers::ThePerson,
        false => Answers::Nobody,
    };
    let named = args.project.as_deref();
    let desk = TaskDesk::open(config_path.into(), provider, trust, named, answers);
    let desk = desk.await?;
    let command = Command {
        desk: &desk,
        output,
    };
    let done = command.run(&args.command, ended.as_ref()).await;
    // Everybody lets go whether or not the command worked, and what the
    // command said is what is reported.
    let closed = desk.close().await;
    done?;
    closed
}

/// One run of the command.
struct Command<'a> {
    desk: &'a TaskDesk,
    output: &'a OutputWriter,
}

impl Command<'_> {
    /// Hands out a task. A limit that isn't named is the one that the
    /// project gives each task by now.
    async fn hand_out(
        &self,
        words: &str,
        agent: Option<&String>,
        writes: bool,
        from_task: Option<u32>,
        folder: Option<&Path>,
        budget: &Budget,
    ) -> Result<Task, CliError> {
        let now = self.desk.project_now().await?;
        let folder = match folder {
            Some(said) => Some(folder_called(&now, said)?),
            // It works where the other one does.
            None if from_task.is_some() => None,
            None => folder_around(&now, &self.desk.here),
        };
        let hand_out = HandOut {
            agent: agent.cloned(),
            words: words.to_string(),
            title: None,
            writes,
            folder,
            from_task,
            budget: budget.over(now.project.task_budget),
        };
        let handed = self.desk.ask(hand_out).await?.result;
        handed.map_err(|why| self.refused(None, &why))
    }

    async fn run(&self, command: &TaskCommand, ended: Option<&RunsEnded>) -> Result<(), CliError> {
        match command {
            TaskCommand::List { all } => self.list(*all).await,
            TaskCommand::Show { task } => self.show(*task).await,
            TaskCommand::New {
                words,
                agent,
                read_only,
                from,
                folder,
                budget,
            } => {
                let (agent, folder) = (agent.as_ref(), folder.as_deref());
                let words = words.join(" ");
                let task = self.hand_out(&words, agent, !read_only, *from, folder, budget);
                let task = task.await?;
                let place = folder_in(&self.desk.look().await?, &task.folder);
                let place = place.map_or_else(String::new, |place| format!(", in {place}"));
                self.aside(&format!("This is task {}{place}.", task.number))?;
                self.wait_for(task.number, ended).await
            }
            TaskCommand::Start { task: number } => {
                let started = self.desk.ask(StartTask { number: *number }).await?;
                let started = started.result;
                let task = started.map_err(|why| self.refused(Some(*number), &why))?;
                self.wait_for(task.number, ended).await
            }
            TaskCommand::Say {
                task: number,
                words,
                elsewhere,
            } => {
                let words = words.join(" ");
                let agreed = *elsewhere;
                let number = *number;
                let follow = self.desk.ask(FollowUp {
                    number,
                    words,
                    agreed,
                });
                let Some(told) = self.unless_stopped(ended, follow).await else {
                    return self.stopped(number, ended).await;
                };
                let told = told?.result;
                told.map_err(|why| self.refused(Some(number), &why))?;
                self.wait_for(number, ended).await
            }
            TaskCommand::Check { task } => self.check(*task, ended).await,
            TaskCommand::Open { task } => self.open(*task).await,
            TaskCommand::Diff { task, files } => self.diff(*task, files).await,
            TaskCommand::Merge {
                task,
                message,
                as_edits,
                lose_ignored,
            } => {
                let message = message.as_deref();
                self.merge(*task, message, *as_edits, *lose_ignored).await
            }
            TaskCommand::Keep {
                task: number,
                branch,
                message,
                lose_ignored,
            } => {
                let task = self.task(*number).await?.task;
                let change = self.change(*number).await?;
                loses_none(*number, &change, *lose_ignored)?;
                self.about_what_is_left(&change)?;
                let how = Settle::KeepAsBranch {
                    change: change.id.clone(),
                    branch: branch.clone(),
                    message: message.clone().unwrap_or_else(|| task.commit_message()),
                };
                self.settle(*number, how).await
            }
            TaskCommand::Fit {
                task: number,
                back,
                elsewhere,
            } => {
                let (number, back) = (*number, *back);
                let fit = self.fit(number, back, *elsewhere);
                let Some(fitted) = self.unless_stopped(ended, fit).await else {
                    return self.stopped(number, ended).await;
                };
                fitted?;
                match back {
                    true => Ok(()),
                    false => self.wait_for(number, ended).await,
                }
            }
            TaskCommand::ThrowAway { task, force } => self.throw_away(*task, *force).await,
            TaskCommand::Close { task, lose_ignored } => self.close(*task, *lose_ignored).await,
            TaskCommand::Limit {
                task: number,
                budget,
                as_project,
            } => {
                let number = *number;
                let now = self.task(number).await?.spending.budget;
                let budget = budget.over(now);
                if budget.is_none() && !as_project {
                    return Err(CliError::request(
                        "say what it may use with --budget-usd or --budget-tokens, or give it \
                         what the project gives each task with --as-project",
                    ));
                }
                let set = SetTaskBudget { number, budget };
                self.say_of(number, self.desk.ask(set).await?.result)?;
                let view = self.task(number).await?;
                let may = amount(&view.spending);
                self.output.status(&format!("Task {number}: {may}."))?;
                Ok(())
            }
            TaskCommand::Rename {
                task: number,
                title,
            } => {
                let (number, title) = (*number, title.clone());
                let renamed = self.desk.ask(RenameTask { number, title }).await?;
                let task = self.say_of(number, renamed.result)?;
                let title = make_safe(&task.title);
                self.output
                    .status(&format!("Task {number} is called {title}."))?;
                Ok(())
            }
        }
    }

    /// Something beside the answer, for a person who watches.
    fn aside(&self, words: &str) -> Result<(), CliError> {
        if !self.output.is_quiet() && self.output.mode() == OutputMode::Plain {
            self.output.status(words)?;
        }
        Ok(())
    }

    fn refused(&self, number: Option<u32>, why: &TaskError) -> CliError {
        CliError::request(not_done(&self.desk.project, number, why))
    }

    fn say_of(&self, number: u32, result: Result<Task, TaskError>) -> Result<Task, CliError> {
        result.map_err(|why| self.refused(Some(number), &why))
    }

    /// The task with this number, as it is now.
    async fn task(&self, number: u32) -> Result<TaskView, CliError> {
        let view = self.desk.look().await?;
        if let Some(task) = view.task(number) {
            return Ok(task.clone());
        }
        let mut unreadable = view.unreadable.iter();
        let why =
            unreadable
                .find(|one| one.number == number)
                .map_or(TaskError::NoSuchTask, |one| TaskError::NotReadable {
                    why: one.why.clone(),
                });
        Err(self.refused(Some(number), &why))
    }

    /// What the task changed.
    async fn change(&self, number: u32) -> Result<Arc<Change>, CliError> {
        let looked = self.desk.ask(LookAtTask { number }).await?.result;
        looked.map_err(|why| self.refused(Some(number), &why))
    }

    async fn list(&self, all: bool) -> Result<(), CliError> {
        let view = self.desk.look().await?;
        let is_listed = |one: &&TaskView| all || !one.task.stage.is_over();
        let tasks: Vec<_> = view.tasks.iter().filter(is_listed).collect();
        let hidden = view.tasks.len() - tasks.len();
        if self.output.mode() == OutputMode::Json {
            let unreadable = view.unreadable.iter();
            let unreadable = unreadable
                .map(|one| json!({ "task": one.number, "path": one.path, "why": one.why }));
            self.output.write_json(&json!({
                "project": self.desk.project.key,
                "tasks": tasks.into_iter().map(told).collect::<Vec<_>>(),
                "unreadable": unreadable.collect::<Vec<_>>(),
            }))?;
            return Ok(());
        }
        for line in listed(&view, &tasks) {
            self.output.write_line(&line)?;
        }
        for one in view.unreadable.iter() {
            let why = make_safe(&one.why);
            let line = format!(
                "Task {} can't be read, and stays as it is: {why}",
                one.number
            );
            self.output.status(&line)?;
        }
        let name = make_safe(&self.desk.project.project.name);
        let program = program_name();
        if tasks.is_empty() {
            self.output.status(&format!(
                "No task of {name} is open. `{program} task new \"...\"` hands one out."
            ))?;
        } else {
            let used = amount(&view.spending);
            self.output
                .status(&format!("All tasks of {name} together {used}."))?;
        }
        if hidden > 0 {
            let some = match hidden {
                1 => "1 task that you are done with is".to_string(),
                many => format!("{many} tasks that you are done with are"),
            };
            self.output
                .status(&format!("{some} not listed. `--all` lists them too."))?;
        }
        Ok(())
    }

    async fn show(&self, number: u32) -> Result<(), CliError> {
        let view = self.task(number).await?;
        let has_change = view.task.worktree.is_some() && !view.task.stage.is_over();
        let change = match has_change {
            true => Some(self.desk.ask(LookAtTask { number }).await?.result),
            false => None,
        };
        if self.output.mode() == OutputMode::Json {
            let mut told = told(&view);
            if let (Some(check), Some(Ok(change))) = (&view.task.check, &change) {
                told["check"] = told_check(check, Some(change));
            }
            if let Some(change) = &change {
                told["change"] = match change {
                    Ok(change) => told_change(change),
                    Err(why) => json!({ "why": why.to_string() }),
                };
            }
            self.output.write_json(&told)?;
            return Ok(());
        }
        for line in shown(&view) {
            self.output.write_line(&line)?;
        }
        if let Some(check) = view.task.check.as_ref().filter(|_| has_change) {
            self.output.write_line("")?;
            let change = change.as_ref().and_then(|change| change.as_deref().ok());
            for line in of_check(check, self.of(number, change), Printed::All) {
                self.output.write_line(&line)?;
            }
        }
        match change {
            Some(Ok(change)) => {
                self.output.write_line("")?;
                for line in changed(&change.files).into_iter().chain(began(&change)) {
                    self.output.write_line(&line)?;
                }
                let untested = self.untested(&view.task, &change);
                for line in untested.into_iter().chain(ignored_until_then(&change)) {
                    self.output.write_line(&line)?;
                }
                if let Some(next) = after(number, &change) {
                    self.output.status(&next)?;
                }
            }
            Some(Err(why)) => {
                let why = not_done(&self.desk.project, Some(number), &why);
                let said = format!("What it changed can't be looked at: {why}");
                self.output.status(&said)?;
            }
            None => {}
        }
        Ok(())
    }

    async fn diff(&self, number: u32, wanted: &[PathBuf]) -> Result<(), CliError> {
        let change = self.change(number).await?;
        let is_wanted = |file: &&ChangedFile| {
            wanted.is_empty() || wanted.iter().any(|one| file.path.starts_with(one))
        };
        let files: Vec<_> = change.files.iter().filter(is_wanted).collect();
        let strange = |one: &&PathBuf| !change.files.iter().any(|file| file.path.starts_with(one));
        if let Some(strange) = wanted.iter().find(strange) {
            return Err(CliError::request(format!(
                "task {number} changed nothing in {}. `{} task show {number}` lists what it \
                 changed",
                make_safe(&strange.to_string_lossy()),
                program_name()
            )));
        }
        if files.is_empty() {
            self.output.status("It changed no files.")?;
        }
        let is_json = self.output.mode() == OutputMode::Json;
        if !is_json {
            // Beside the lines, which another program may read.
            for line in began(&change) {
                self.output.status(&line)?;
            }
        }
        let is_seen = OutputWriter::stdout_is_tty();
        let mut told = Vec::new();
        for file in files {
            let read = ReadTaskDiff {
                number,
                change: change.id.clone(),
                path: file.path.clone(),
            };
            let read = self.desk.ask(read).await?.result;
            let diff = read.map_err(|why| self.refused(Some(number), &why))?;
            if is_json {
                told.push(json!({
                    "path": file.path, "diff": &*diff.text, "is_cut": diff.is_cut,
                }));
                continue;
            }
            if is_seen {
                for line in diff.text.lines() {
                    self.output.write_line(&diff_line(line))?;
                }
            } else {
                // As git wrote it, for whatever reads it.
                self.output.write_response(&diff.text)?;
            }
            if diff.is_cut {
                let name = make_safe(&file.path.to_string_lossy());
                self.output
                    .status(&format!("{name} has more changes than are shown."))?;
            }
        }
        if is_json {
            self.output.write_json(&json!({
                "task": number, "files": told, "not_marked": not_marked(&change),
            }))?;
        }
        Ok(())
    }

    /// Says what of the agent's files no merge and no branch has. It goes
    /// with the worktree.
    fn about_what_is_left(&self, change: &Change) -> Result<(), CliError> {
        for line in left(change).chain(ignored(change)) {
            self.output.status(&line)?;
        }
        Ok(())
    }

    async fn merge(
        &self,
        number: u32,
        message: Option<&str>,
        as_edits: bool,
        lose_ignored: bool,
    ) -> Result<(), CliError> {
        let task = self.task(number).await?.task;
        let change = self.change(number).await?;
        let how = match as_edits {
            true => MergeAs::Edits,
            false => {
                let own = message.map(str::to_string);
                MergeAs::Commit(own.unwrap_or_else(|| task.commit_message()))
            }
        };
        let Some(onto) = change.goes_to(&how).map(str::to_string) else {
            // The project refuses it too, and keeps that they tried. Its
            // coordinator hears of it then.
            if let Some(onto) = change.branch.clone() {
                let change = change.id.clone();
                let how = Settle::Merge { change, onto, how };
                let tried = self.desk.ask(SettleTask { number, how }).await?;
                if let Ok(task) = tried.result {
                    // It fits since the look.
                    return self.is_settled(number, &task).await;
                }
            }
            return Err(CliError::request(not_fitting(number, &change)));
        };
        loses_none(number, &change, lose_ignored)?;
        let untested = self.untested(&task, &change);
        for line in began(&change).chain(untested) {
            self.output.status(&line)?;
        }
        if let Some(check) = &task.check {
            for line in of_check(check, self.of(number, Some(&change)), Printed::No) {
                self.output.status(&line)?;
            }
        }
        self.about_what_is_left(&change)?;
        if !as_edits && change.wants_signing {
            self.output.status(
                "Your git settings ask for signed commits, and this one is not signed. \
                 `--as-edits` leaves the commit to you.",
            )?;
        }
        let change = change.id.clone();
        self.settle(number, Settle::Merge { change, onto, how })
            .await
    }

    /// That nothing but the agent has looked at whether its change and the
    /// person's branch work together, and how that is done.
    fn untested(&self, task: &Task, change: &Change) -> Option<String> {
        let (program, key) = (program_name(), &self.desk.project.key);
        task.is_fitted_untested(change).then(|| {
            format!(
                "No command has tested the fitted files. `{program} project edit {key} --check \
                 \"...\"` names one, and `{program} task check {}` runs it.",
                task.number
            )
        })
    }

    /// Has the change fitted to the branch, or goes back to the other one.
    /// The agent is told then, and nobody waits for it here.
    async fn fit(&self, number: u32, back: bool, agreed: bool) -> Result<(), CliError> {
        let change = self.change(number).await?;
        let id = change.id.clone();
        let done = match back {
            false => {
                let fit = FitTask {
                    number,
                    change: id,
                    agreed,
                };
                self.desk.ask(fit).await?.result
            }
            true => {
                let swap = SwapTaskVersions {
                    number,
                    change: id,
                    agreed,
                };
                self.desk.ask(swap).await?.result
            }
        };
        done.map_err(|why| self.refused(Some(number), &why))?;
        if back {
            let now = self.change(number).await?;
            return self
                .output
                .status(&went_back(number, &now))
                .map_err(Into::into);
        }
        Ok(())
    }

    /// Closes a task that changed nothing. Files that git ignores are no
    /// change, and would go without a word.
    async fn close(&self, number: u32, lose_ignored: bool) -> Result<(), CliError> {
        let looked = self.desk.ask(LookAtTask { number }).await?.result;
        let change = looked.ok().filter(|change| change.files.is_empty());
        if let Some(change) = change {
            loses_none(number, &change, lose_ignored)?;
        }
        self.settle(number, Settle::Close).await
    }

    async fn throw_away(&self, number: u32, force: bool) -> Result<(), CliError> {
        let view = self.task(number).await?;
        let looked = self.desk.ask(LookAtTask { number }).await?.result;
        if !force {
            let goes = match &looked {
                Ok(change) => {
                    let goes = changed(&change.files)
                        .into_iter()
                        .chain(ignored_until_then(change));
                    goes.collect::<Vec<_>>().join("\n")
                }
                Err(TaskError::NoWorktree) => "It has no worktree of its own.".to_string(),
                Err(TaskError::Worktree(why @ WorktreeError::NotPutBack { .. })) => format!(
                    "{}. Git has the only copy of the agent's files, and throwing the task away \
                     loses them.",
                    make_safe(&why.to_string())
                ),
                Err(why) => format!("What it changed can't be looked at: {why}"),
            };
            let goes = match self.left_to_others(number).await? {
                Some(others) => format!("{goes}\n{others}"),
                None => goes,
            };
            return Err(CliError::request(format!(
                "refusing to throw away task {number} ({}) without --force. {goes}",
                make_safe(&view.task.title)
            )));
        }
        let change = looked.ok().map(|change| change.id.clone());
        self.settle(number, Settle::ThrowAway { change }).await
    }

    /// What becomes of the tasks that began with the change of this one when
    /// it is thrown away.
    async fn left_to_others(&self, number: u32) -> Result<Option<String>, CliError> {
        let view = self.desk.ask(WatchTasks).await?.view;
        let view = view.borrow();
        let others = view.come_after(number).map(|one| one.task.number);
        Ok(kept_by(&others.collect::<Vec<_>>()))
    }

    /// Does what the person decided, and says what became of the task.
    async fn settle(&self, number: u32, how: Settle) -> Result<(), CliError> {
        let done = self.desk.ask(SettleTask { number, how }).await?;
        let task = self.say_of(number, done.result)?;
        self.is_settled(number, &task).await
    }

    /// Says what became of a task that the person decided about.
    async fn is_settled(&self, number: u32, task: &Task) -> Result<(), CliError> {
        if self.output.mode() == OutputMode::Json {
            self.output.write_json(&told(&self.task(number).await?))?;
        } else {
            self.output.status(&settled(task))?;
        }
        Ok(())
    }

    /// What `work` comes to, unless the command is stopped first.
    async fn unless_stopped<T>(
        &self,
        ended: Option<&RunsEnded>,
        work: impl std::future::Future<Output = T>,
    ) -> Option<T> {
        match ended {
            Some(ended) => unless(&ended.token, work).await,
            None => Some(work.await),
        }
    }

    /// Stops the agent, as the person asked.
    async fn stopped(&self, number: u32, ended: Option<&RunsEnded>) -> Result<(), CliError> {
        if let Err(why) = self.desk.ask(StopTask { number }).await?.result {
            tracing::warn!(%why, "the task may not be noted as stopped");
        }
        let program = program_name();
        self.aside(&format!(
            "Stopped. What task {number} did so far is kept, and `{program} task start {number}` \
             has it go on."
        ))?;
        Err(ended.map_or_else(|| ActonAIError::turn_cancelled().into(), RunsEnded::error))
    }

    /// Waits until the task's agent has answered, and writes the answer.
    async fn wait_for(&self, number: u32, ended: Option<&RunsEnded>) -> Result<(), CliError> {
        let opened = self.unless_stopped(ended, self.opened(number)).await;
        let Some(opened) = opened else {
            return self.stopped(number, ended).await;
        };
        let runs = opened?;
        if runs.lost_files {
            self.aside(LOST_FILES)?;
        }
        self.follow(number, &runs, ended).await?;
        Ok(())
    }

    /// Has the work of a task checked, and says what came of it.
    async fn check(&self, number: u32, ended: Option<&RunsEnded>) -> Result<(), CliError> {
        let asked = self.desk.ask(CheckTask { number });
        let Some(opened) = self.unless_stopped(ended, asked).await else {
            return self.stopped(number, ended).await;
        };
        let runs = opened?.result;
        let runs = runs.map_err(|why| self.refused(Some(number), &why))?;
        match &self.follow(number, &runs, ended).await?.check {
            Some(check) => ends_as(&check.outcome, &format!("task {number}")),
            None => Ok(()),
        }
    }

    /// Waits until the agent is done: it has answered, and the project's
    /// check doesn't send it back to work. Writes what it answers meanwhile,
    /// and what it changed.
    async fn follow(
        &self,
        number: u32,
        runs: &TaskRuns,
        ended: Option<&RunsEnded>,
    ) -> Result<Arc<Task>, CliError> {
        let is_read = self.output.mode() == OutputMode::Plain && OutputWriter::stdout_is_tty();
        let mut arriving = is_read.then(|| self.arriving());
        let answers = self.answers(number, runs, arriving.as_mut());
        let Some(answers) = self.unless_stopped(ended, answers).await else {
            if let Some(arriving) = &mut arriving {
                arriving.end_line()?;
            }
            self.stopped(number, ended).await?;
            return Ok(Arc::clone(&self.task(number).await?.task));
        };
        let answers = answers?;
        let now = self.desk.ask(WatchTasks).await?.view;
        let task = now.borrow().task(number).map(|one| Arc::clone(&one.task));
        let task = task.ok_or_else(|| self.refused(Some(number), &TaskError::NoSuchTask))?;
        let change = match task.worktree.is_some() {
            true => self.desk.ask(LookAtTask { number }).await?.result.ok(),
            false => None,
        };
        let change = change.as_deref();
        let check = task.check.as_ref();
        if self.output.mode() == OutputMode::Json {
            match &answers.last {
                Some(response) => self.output.write_json(&Answered {
                    metadata: ResponseMetadata::from(response),
                    project: &self.desk.project.key,
                    task: number,
                    text: &response.text,
                    refused: NonZeroUsize::new(answers.refused.len()),
                    change: change.map(told_change),
                    check: check.map(|check| told_check(check, change)),
                })?,
                None => {
                    let mut told = told(&self.task(number).await?);
                    told["change"] = change.map_or(Value::Null, told_change);
                    told["check"] = check.map_or(Value::Null, |check| told_check(check, change));
                    self.output.write_json(&told)?;
                }
            }
            return Ok(task);
        }
        if let (Some(response), None) = (&answers.last, &arriving) {
            self.output.write_answer(response)?;
        }
        let refused: Vec<_> = answers.refused.iter().map(String::as_str).collect();
        if let Some(said) = nobody_allowed(number, &refused) {
            self.aside(&said)?;
        }
        if let Some(check) = check {
            for line in of_check(check, self.of(number, change), Printed::End) {
                self.aside(&line)?;
            }
        }
        if let Some(change) = change {
            self.about_the_change(&task, change)?;
        }
        Ok(task)
    }

    /// What is shown while an answer arrives.
    fn arriving(&self) -> Arriving<std::io::Stdout> {
        let aside = || Box::new(std::io::stderr()) as Box<dyn std::io::Write + Send>;
        Arriving::on(std::io::stdout(), (!self.output.is_quiet()).then(aside))
    }

    /// Everything that the agent answers until it is done. A person who
    /// watches sees each answer as it comes.
    async fn answers(
        &self,
        number: u32,
        runs: &TaskRuns,
        mut arriving: Option<&mut Arriving<std::io::Stdout>>,
    ) -> Result<AgentAnswers, CliError> {
        let mut now = self.desk.ask(WatchTasks).await?.view;
        let mut chat = runs.session.watch();
        let mut answers = AgentAnswers::default();
        let mut seen = None;
        let mut told = None;
        loop {
            let has_more = {
                let chat = chat.borrow_and_update();
                let last = chat.last_turn.as_ref().map(|last| last.row.clone());
                chat.turn.is_some() || last != seen
            };
            if has_more {
                told = None;
                let (last, view) = until_answered(&runs.session, arriving.as_deref_mut()).await?;
                seen = Some(last.row.clone());
                let response = match &last.result {
                    Ok(response) => response,
                    Err(error) => {
                        if let Some(arriving) = arriving {
                            arriving.end_line()?;
                        }
                        show_failed_requests();
                        if error.sent_nothing() {
                            self.aside(SENT_NOTHING)?;
                        }
                        return Err(error.clone().into());
                    }
                };
                let refused = response.tool_calls.iter();
                let refused = refused.filter(|call| call.had_nobody_to_ask());
                answers
                    .refused
                    .extend(refused.map(|call| call.name.clone()));
                if let Some(arriving) = &mut arriving {
                    match answer_in(&view, &last) {
                        Some(answer) => {
                            arriving.end(answer)?;
                            self.output.say_if_cut_off(response)?;
                        }
                        None => self.output.write_answer(response)?,
                    }
                    **arriving = self.arriving();
                }
                answers.last = Some(response.clone());
                continue;
            }
            // The task's file says a moment after the chat that it answered.
            let (is_over, checking) = {
                let now = now.borrow_and_update();
                let task = now.task(number);
                let works =
                    |one: &TaskView| one.task.stage == TaskStage::Working || one.now.is_at_work();
                let checking = task.and_then(|one| match one.now {
                    TaskNow::Checking(step) => Some(step),
                    _ => None,
                });
                (!task.is_some_and(works), checking)
            };
            if is_over {
                return Ok(answers);
            }
            if let Some(step) = checking.filter(|step| told != Some(*step)) {
                told = Some(step);
                self.aside(match step {
                    CheckStep::WithoutTheChange => {
                        "The check failed. Now it runs without the change, to see whether that is \
                         why."
                    }
                    CheckStep::SecondAgent => "A second agent looks at its work.",
                    _ => "Its work is being checked.",
                })?;
            }
            let goes_on = tokio::select! {
                changed = chat.changed() => changed.is_ok(),
                changed = now.changed() => changed.is_ok(),
            };
            if !goes_on {
                return Ok(answers);
            }
        }
    }

    const fn of<'a>(&'a self, task: u32, change: Option<&'a Change>) -> Of<'a> {
        Of {
            project: self.desk.project.key.as_str(),
            task,
            change,
        }
    }

    /// What the task changed so far, and what can be done with it.
    fn about_the_change(&self, task: &Task, change: &Change) -> Result<(), CliError> {
        for line in changed(&change.files).into_iter().chain(began(change)) {
            self.aside(&line)?;
        }
        for line in self
            .untested(task, change)
            .into_iter()
            .chain(ignored_until_then(change))
        {
            self.aside(&line)?;
        }
        if let Some(next) = after(task.number, change) {
            self.aside(&next)?;
        }
        Ok(())
    }

    /// The task's chat, once its agent has begun.
    async fn opened(&self, number: u32) -> Result<TaskRuns, CliError> {
        let opened = self.open_chat(number, false).await?;
        opened.map_err(|why| self.refused(Some(number), &why))
    }

    /// The same, with why it does not open. The person `agreed` to where the
    /// chat goes.
    async fn open_chat(
        &self,
        number: u32,
        agreed: bool,
    ) -> Result<Result<TaskRuns, TaskError>, CliError> {
        let opens = self.desk.ask(OpenTask { number, agreed });
        // Nothing else is at work in this program, so the one thing it could
        // wait for is that the person raises the project's limit.
        let mut now = self.desk.ask(WatchTasks).await?.view;
        let used_up = now.wait_for(|now| {
            let task = now.task(number);
            task.is_some_and(|one| one.now == TaskNow::Queued(QueuedFor::Budget))
        });
        tokio::select! {
            opened = opens => {
                Ok(opened?.result)
            }
            Ok(now) = used_up => {
                let program = program_name();
                let why = used_up_in_a_shell(&now.spending, &self.desk.project.key);
                Err(CliError::request(format!(
                    "task {number} has not begun. {} `{program} task start {number}` begins it \
                     then",
                    why.unwrap_or_default()
                )))
            }
        }
    }
}

/// What an agent answered until it was done.
#[derive(Default)]
struct AgentAnswers {
    /// The last answer. `None` when it was only checked what it did.
    last: Option<CollectedResponse>,
    /// The tools that it was refused because nobody could be asked.
    refused: Vec<String>,
}

/// An answer as `--json` prints it.
#[derive(serde::Serialize)]
struct Answered<'a> {
    #[serde(flatten)]
    metadata: ResponseMetadata,
    project: &'a str,
    task: u32,
    text: &'a str,
    /// How many calls were refused because nobody could be asked.
    #[serde(skip_serializing_if = "Option::is_none")]
    refused: Option<NonZeroUsize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    change: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    check: Option<Value>,
}

/// A task as `--json` prints it.
pub(super) fn told(view: &TaskView) -> Value {
    let (task, spending) = (&view.task, &view.spending);
    let dollars = |microusd: u64| microusd as f64 / 1_000_000.0;
    json!({
        "task": task.number,
        "title": task.title,
        "state": row(view).0,
        "stage": task.stage,
        "words": task.words,
        "agent": task.agent,
        "provider": task.provider,
        "read_only": !task.writes,
        "from_task": task.from_task,
        "folder": task.folder,
        "chat": task.chat,
        "used_usd": dollars(spending.microusd),
        "used_tokens": spending.tokens,
        "is_unpriced": spending.is_unpriced,
        "used_on_checks_usd": dollars(view.spent_on_checks.microusd),
        "used_on_checks_tokens": view.spent_on_checks.tokens,
        "budget_usd": spending.budget.microusd.map(dollars),
        "budget_tokens": spending.budget.tokens,
        "check": task.check.as_ref().map(|check| told_check(check, None)),
    })
}

/// Refuses what deletes the task's worktree while that has files that git
/// ignores, unless the person said that they can go. No page shows them
/// before, as the app's does.
fn loses_none(number: u32, change: &Change, lose_ignored: bool) -> Result<(), CliError> {
    match ignored_until_then(change).filter(|_| !lose_ignored) {
        None => Ok(()),
        Some(ignored) => Err(CliError::request(format!(
            "nothing is done with task {number} yet. {ignored} Then add `--lose-ignored`."
        ))),
    }
}

/// What became of the files that clashed where git could not show it, as
/// `--json` prints it. `null` for a change that was not fitted.
fn not_marked(change: &Change) -> Value {
    let Some(fitted) = &change.fitted else {
        return Value::Null;
    };
    let files = fitted.not_marked.iter().map(|file| {
        // While nobody has answered, the file is as git left it.
        let now = fitted.has_answer.then(|| change.made_of(file).to_string());
        json!({
            "path": file.path,
            "your_branch": file.on_branch.to_string(),
            "the_agent": file.in_change.to_string(),
            "now": now,
            "still_named_by": file.named_by,
        })
    });
    files.collect()
}

/// A change as `--json` prints it.
fn told_change(change: &Change) -> Value {
    let files = change.files.iter().map(|file| {
        let (how, was) = match &file.how {
            HowChanged::Added => ("added", None),
            HowChanged::Edited => ("edited", None),
            HowChanged::Deleted => ("deleted", None),
            HowChanged::Renamed(was) => ("renamed", Some(was)),
        };
        json!({
            "path": file.path,
            "how": how,
            "was": was,
            "added": file.lines.map(|(added, _)| added),
            "removed": file.lines.map(|(_, removed)| removed),
        })
    });
    let fits = change.fits.as_ref();
    json!({
        "files": files.collect::<Vec<_>>(),
        "merges_into": fits.ok().map(|into| &into.branch),
        "why_not": fits.err().map(ToString::to_string),
        "left_out": left(change).collect::<Vec<_>>(),
        "ignored": change.ignored.as_ref().map(|ignored| json!({
            "files": ignored.files,
            "more": ignored.more,
            "in": ignored.top,
        })),
        "comes_after": change.after.as_ref().map(|after| &after.made_for),
        "clashed": change.fitted.as_ref().map(|fitted| &fitted.clashed),
        "clash_answered": change.fitted.as_ref().map(|fitted| fitted.has_answer),
        "not_marked": not_marked(change),
        "branch_tests_changed": change.fitted.as_ref().map(|fitted| &fitted.branch_tests),
        "brings": change.brings.iter().map(|one| &one.made_for).collect::<Vec<_>>(),
    })
}
