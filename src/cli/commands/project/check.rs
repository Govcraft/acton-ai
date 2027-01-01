//! `project check`: the command that checks the tasks' work, as the person
//! sees it once and agrees to it.
//!
//! It runs in the project's folders as they are, so what it says is about
//! the person's own files. That is what an agent's change is held against.

use std::io::Write as _;

use serde_json::{json, Value};

use crate::agreements::Answer;
use crate::approval::make_safe;
use crate::cli::commands::task::checks::{ends_as, told_check};
use crate::cli::error::CliError;
use crate::cli::output::{OutputMode, OutputWriter};
use crate::cli::program_name;
use crate::cli::settings::tilde;
use crate::cli::stopping::{runs_end, unless};
use crate::cli::tasks::{Answers, TaskDesk};
use crate::cli::trust::TrustArgs;
use crate::cli::ConfigSource;
use crate::projects::work::{
    AnswerCheck, CheckCommand, CheckOutcome, LookAtChecks, TaskError, TryCheck,
};

/// Runs each command of the project `named` that checks its tasks' work, once
/// the person agreed to it.
pub(super) async fn execute(
    named: Option<&str>,
    agrees: bool,
    output: &OutputWriter,
    (source, provider, trust): (ConfigSource<'_>, Option<&str>, &TrustArgs),
) -> Result<(), CliError> {
    let ended = runs_end();
    let desk = TaskDesk::open(source, provider, trust, named, Answers::Nobody).await?;
    let command = Command {
        desk: &desk,
        agrees,
        output,
    };
    let done = unless(&ended.token, command.run()).await;
    // Leaving the project stops a command that still runs.
    let closed = desk.close().await;
    done.unwrap_or_else(|| Err(ended.error()))?;
    closed
}

struct Command<'a> {
    desk: &'a TaskDesk,
    agrees: bool,
    output: &'a OutputWriter,
}

impl Command<'_> {
    async fn run(&self) -> Result<(), CliError> {
        let key = &self.desk.project.key;
        let checks = self.desk.ask(LookAtChecks).await?.result;
        let checks = checks.map_err(|why| refused(&why))?;
        if checks.is_empty() {
            return Err(CliError::request(format!(
                "{key} has no command that checks its tasks' work. `{} project edit {key} --check \
                 \"...\"` names one",
                program_name()
            )));
        }
        let mut told = Vec::new();
        let mut worst = CheckOutcome::Passed;
        for check in &checks {
            self.is_agreed(check).await?;
            let (folder, command) = (check.folder.clone(), check.command.clone());
            self.aside(&format!("Running `{}`.", make_safe(&command)))?;
            let tried = self.desk.ask(TryCheck { folder, command }).await?;
            let tried = tried.result.map_err(|why| refused(&why))?;
            if self.output.mode() == OutputMode::Json {
                let mut one = told_check(&tried, None);
                if let Value::Object(one) = &mut one {
                    one.insert("folder".to_string(), json!(check.folder));
                    for about_a_change in ["changed_since", "sent_back", "wrote", "printed_without"]
                    {
                        one.remove(about_a_change);
                    }
                }
                told.push(one);
            } else {
                for line in tried.printed.lines() {
                    let line = make_safe(&line.replace('\t', "    ")).to_string();
                    self.output.write_line(&line)?;
                }
                let place = make_safe(&tilde(&check.folder)).to_string();
                let outcome = make_safe(&tried.outcome.to_string()).to_string();
                self.output
                    .status(&format!("The check of {place} {outcome}."))?;
            }
            if worst == CheckOutcome::Passed
                || matches!(
                    (&worst, &tried.outcome),
                    (CheckOutcome::Undecided(_), CheckOutcome::Failed(_))
                )
            {
                worst = tried.outcome;
            }
        }
        if self.output.mode() == OutputMode::Json {
            self.output
                .write_json(&json!({ "project": key, "checks": told }))?;
        } else if worst != CheckOutcome::Passed {
            self.aside(
                "Nothing of an agent's is in there. While it does not pass here, it can't tell \
                 whether an agent's work is right.",
            )?;
        }
        ends_as(&worst, key)
    }

    fn aside(&self, words: &str) -> Result<(), CliError> {
        if !self.output.is_quiet() && self.output.mode() == OutputMode::Plain {
            self.output.status(words)?;
        }
        Ok(())
    }

    /// Has the person agree to a command, unless they did before.
    async fn is_agreed(&self, check: &CheckCommand) -> Result<(), CliError> {
        if check.answer == Some(Answer::Use) {
            return Ok(());
        }
        let command = make_safe(&check.command).to_string();
        let folder = make_safe(&tilde(&check.folder)).to_string();
        let agrees = match self.agrees {
            true => true,
            false if !OutputWriter::stdin_is_tty() => {
                return Err(CliError::request(format!(
                    "you have not agreed to `{command}`, which the project has for {folder}. Look \
                     at it, and say so with --agree"
                )));
            }
            false => {
                let may = match self.desk.is_sandboxed() {
                    true => "in the sandbox, as your agents' own commands do",
                    false => "without a sandbox, with all of your rights",
                };
                agreed(format!(
                    "The project has this command for {folder}:\n\n  {command}\n\nIt runs now, and \
                     after each answer of an agent that has changed files there. It runs \
                     {may}.\nDo you agree? [y/N] "
                ))
                .await
            }
        };
        let (folder, command) = (check.folder.clone(), check.command.clone());
        let answer = match agrees {
            true => Answer::Use,
            false => Answer::LeaveOut,
        };
        let answer = AnswerCheck {
            folder,
            command,
            answer,
        };
        let kept = self.desk.ask(answer).await?.result;
        kept.map_err(|why| refused(&why))?;
        match agrees {
            true => Ok(()),
            false => Err(CliError::request(
                "it does not run, and your agents' work is not checked with it",
            )),
        }
    }
}

fn refused(why: &TaskError) -> CliError {
    CliError::request(make_safe(&why.to_string()).to_string())
}

/// Asks the person at the terminal.
async fn agreed(question: String) -> bool {
    // On a thread of its own, because reading a terminal blocks.
    let typed = tokio::task::spawn_blocking(move || {
        let mut screen = std::io::stderr();
        let _ = write!(screen, "{question}");
        let _ = screen.flush();
        let mut line = String::new();
        let _ = std::io::stdin().read_line(&mut line);
        line
    });
    let typed = typed.await.unwrap_or_default();
    matches!(typed.trim().to_lowercase().as_str(), "y" | "yes")
}
