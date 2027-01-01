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
use crate::projects::work::{CheckTask, FollowUp, StartTask};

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
    let mut words = match as_it_is(words) {
        Some(words) => words,
        None => split(words).map_err(refused)?,
    };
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

/// What `say 3 ...` tells an agent, just as it was typed: without quotes
/// around it, those within are part of it. `None` for anything else.
fn as_it_is(typed: &str) -> Option<Vec<String>> {
    let (say, rest) = typed.trim().split_once(char::is_whitespace)?;
    let (number, rest) = rest.trim_start().split_once(char::is_whitespace)?;
    number.parse::<u32>().ok()?;
    let rest = rest.trim_start();
    if say != "say" || rest.starts_with(['"', '\'']) {
        return None;
    }
    let elsewhere = "--elsewhere";
    let before = rest.strip_prefix(elsewhere);
    let before = before.filter(|rest| rest.starts_with(char::is_whitespace));
    let bare = before.or_else(|| rest.strip_suffix(elsewhere));
    let words = bare.unwrap_or(rest).trim();
    // With nothing to tell, the command says what is missing.
    if words.is_empty() || words.starts_with(['"', '\'']) {
        return None;
    }
    let flag = bare.map(|_| elsewhere);
    let own = [say, number].into_iter().chain(flag).chain(["--", words]);
    Some(own.map(str::to_string).collect())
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
                from,
                folder,
                budget,
            } => {
                let (agent, folder) = (agent.as_ref(), folder.as_deref());
                let words = words.join(" ");
                let task = self.hand_out(&words, agent, !read_only, *from, folder, budget);
                task.await?.number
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
                    words: words.join(" "),
                    agreed: *elsewhere,
                };
                let told = self.desk.ask(follow).await?.result;
                told.map_err(|why| self.refused(Some(*number), &why))?;
                *number
            }
            TaskCommand::Fit {
                task: number,
                back: false,
                elsewhere,
            } => {
                self.fit(*number, false, *elsewhere).await?;
                *number
            }
            TaskCommand::Check { task: number } => {
                let number = *number;
                let checks = self.desk.ask(CheckTask { number }).await?.result;
                checks.map_err(|why| self.refused(Some(number), &why))?;
                self.output
                    .status(&format!("Task {number} is being checked."))?;
                return Ok(());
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
    fn what_an_agent_is_told_needs_no_quotes() {
        let said = |typed: &str| match read(typed) {
            Ok(TaskCommand::Say {
                task: 2,
                words,
                elsewhere,
            }) => (words.join(" "), elsewhere),
            other => panic!("{typed}: {other:?}"),
        };
        let told = |words: &str, elsewhere| (words.to_string(), elsewhere);
        assert_eq!(
            said("say 2 look at this too"),
            told("look at this too", false)
        );
        let odd = "don't call it \"Tea\",\n  and use --force";
        assert_eq!(said(&format!("say 2 {odd}")), told(odd, false));
        assert_eq!(said("say 2 \"look here\""), told("look here", false));
        for elsewhere in [
            "say 2 --elsewhere go on",
            "say 2 go on --elsewhere",
            "say 2 --elsewhere \"go on\"",
        ] {
            assert_eq!(said(elsewhere), told("go on", true), "{elsewhere}");
        }
        for nothing in ["say 2", "say 2 --elsewhere", "say"] {
            assert!(read(nothing).is_err(), "{nothing}");
        }
        let new = read("new add tea --agent builder").expect("it is a task");
        assert!(matches!(new, TaskCommand::New { words, agent: Some(_), .. }
            if words == ["add", "tea"]));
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
