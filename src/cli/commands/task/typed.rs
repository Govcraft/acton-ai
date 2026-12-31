//! `/task`, which does in the chat with a project's coordinator what the
//! `task` command does in a shell.
//!
//! The chat has the project open, so another program is refused there. Its
//! agents work on beside this, and nothing here waits for one.

use std::sync::Arc;

use clap::Parser as _;
use futures::future::BoxFuture;
use futures::FutureExt as _;

use super::{Command, TaskCommand};
use crate::cli::chat_ui::TaskSaid;
use crate::cli::error::CliError;
use crate::cli::output::OutputWriter;
use crate::cli::program_name;
use crate::cli::tasks::TaskDesk;
use crate::projects::work::{FollowUp, HandOut, StartTask};

/// What is typed behind `/task`.
#[derive(Debug, clap::Parser)]
#[command(name = "/task", no_binary_name = true, disable_help_subcommand = true)]
struct Typed {
    #[command(subcommand)]
    command: TaskCommand,
}

/// Does what `words` say, and gives what there is to say of it.
pub(in crate::cli::commands) fn does(
    desk: Arc<TaskDesk>,
    words: String,
) -> BoxFuture<'static, TaskSaid> {
    async move {
        let typed = match read(&words) {
            Ok(typed) => typed,
            Err(said) => return said,
        };
        let output = OutputWriter::keeping();
        let command = Command {
            desk: &desk,
            output: &output,
        };
        let done = command.at_once(&typed).await;
        TaskSaid {
            lines: lines(&in_the_chat(&output.into_kept())),
            refused: done.err().map(|why| in_the_chat(&why.to_string())),
        }
    }
    .boxed()
}

/// `said`, where the program's own commands are the chat's.
fn in_the_chat(said: &str) -> String {
    said.replace(&format!("`{} task ", program_name()), "`/task ")
}

fn lines(said: &str) -> Vec<String> {
    said.trim_end().lines().map(str::to_string).collect()
}

fn refused(why: impl Into<String>) -> TaskSaid {
    TaskSaid {
        refused: Some(why.into()),
        ..TaskSaid::default()
    }
}

/// What the words behind `/task` mean. Without any it is the list, and a
/// number alone shows that task.
fn read(words: &str) -> Result<TaskCommand, TaskSaid> {
    let mut words = split(words).map_err(refused)?;
    match words.first() {
        None => words.push("list".to_string()),
        Some(first) if first.parse::<u32>().is_ok() => words.insert(0, "show".to_string()),
        Some(_) => {}
    }
    let typed = Typed::try_parse_from(words);
    typed.map(|typed| typed.command).map_err(|why| {
        let said = why.to_string();
        // They asked for the help.
        if !why.use_stderr() {
            return TaskSaid {
                lines: lines(&said),
                refused: None,
            };
        }
        let said = said.trim_end();
        refused(said.strip_prefix("error: ").unwrap_or(said))
    })
}

/// The words, where one in quotes may hold spaces.
fn split(typed: &str) -> Result<Vec<String>, String> {
    let mut words = Vec::new();
    let mut word: Option<String> = None;
    let mut quote = None;
    for one in typed.chars() {
        match quote {
            Some(end) if one == end => quote = None,
            Some(_) => word.get_or_insert_default().push(one),
            // Within a word it is an apostrophe.
            None if one == '"' || (one == '\'' && word.is_none()) => {
                quote = Some(one);
                word.get_or_insert_default();
            }
            None if one.is_whitespace() => words.extend(word.take()),
            None => word.get_or_insert_default().push(one),
        }
    }
    if let Some(end) = quote {
        return Err(format!("A quote is open: {end} is missing at the end."));
    }
    words.extend(word);
    Ok(words)
}

impl Command<'_> {
    /// Does it without waiting for an agent.
    async fn at_once(&self, command: &TaskCommand) -> Result<(), CliError> {
        let number = match command {
            TaskCommand::New {
                words,
                agent,
                read_only,
                budget,
            } => {
                let hand_out = HandOut {
                    agent: agent.clone(),
                    words: words.clone(),
                    writes: !read_only,
                    budget: budget.over(self.desk.project.project.task_budget),
                };
                let handed = self.desk.ask(hand_out).await?.result;
                handed.map_err(|why| self.refused(None, &why))?.number
            }
            TaskCommand::Start { task: number } => {
                let number = *number;
                let started = self.desk.ask(StartTask { number }).await?;
                self.say_of(number, started.result)?.number
            }
            TaskCommand::Say {
                task: number,
                words,
                elsewhere,
            } => {
                let follow = FollowUp {
                    number: *number,
                    words: words.clone(),
                    agreed: *elsewhere,
                };
                let told = self.desk.ask(follow).await?.result;
                told.map_err(|why| self.refused(Some(*number), &why))?;
                *number
            }
            TaskCommand::Open { task: number } => {
                return Err(CliError::request(format!(
                    "its chat opens in a terminal of its own, once you have left this one: \
                     `{} task open {number}`. What its agent asks you comes here meanwhile",
                    program_name()
                )));
            }
            other => return self.run(other, None).await,
        };
        self.output
            .status(&format!("Task {number} is handed to its agent."))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_in_quotes_stay_together() {
        let split = |typed| split(typed).expect("it is whole");
        assert_eq!(split("  merge  3 "), ["merge", "3"]);
        assert_eq!(
            split(r#"say 3 "Use the user's name.""#),
            ["say", "3", "Use the user's name."]
        );
        assert_eq!(split("say 3 don't"), ["say", "3", "don't"]);
        assert_eq!(split("rename 3 ''"), ["rename", "3", ""]);
        assert!(super::split(r#"say 3 "Use"#).is_err());
    }

    #[test]
    fn it_takes_what_the_task_command_does() {
        assert!(matches!(read(""), Ok(TaskCommand::List { all: false })));
        assert!(matches!(read("3"), Ok(TaskCommand::Show { task: 3 })));
        assert!(matches!(
            read("throw-away 3"),
            Ok(TaskCommand::ThrowAway {
                task: 3,
                force: false
            })
        ));
        let why = read("mrege 3").expect_err("it is no command").refused;
        let why = why.expect("it says why");
        assert!(why.contains("merge") && why.contains("/task"), "{why}");
    }
}
