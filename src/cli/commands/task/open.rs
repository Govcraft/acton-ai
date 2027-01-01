//! `task open`: a task's chat on the terminal.
//!
//! It is the screen of the `chat` command over a chat that the project's
//! tasks have open. They close it, so that the task's file says how the agent
//! was left.

use std::sync::Arc;

use super::checks::{of_check, Printed};
use super::words::shown;
use super::{Command, LOST_FILES};
use crate::cli::chat_ui::style::Theme;
use crate::cli::chat_ui::{
    self, AgentsDesk, CaseDesk, Facts, Leave, Left, Place, RunOptions, TheChat,
};
use crate::cli::commands::chat::{may_go, say_where_the_log_is};
use crate::cli::error::CliError;
use crate::cli::program_name;
use crate::config::conversation::Finds;
use crate::config::ApprovalMode;
use crate::projects::work::{LookAtTask, StopTask, Task, TaskError, TaskNow, TaskRuns, WatchTasks};
use crate::safe_defaults::ApprovalInForce;
use crate::session::row::last_exchange;

impl Command<'_> {
    /// Shows the chat of a task until the person leaves it.
    pub(super) async fn open(&self, number: u32) -> Result<(), CliError> {
        let runs = match self.open_chat(number, false).await? {
            Err(TaskError::NewPlace(place)) => {
                if !may_go(&format!("task {number}"), &place).await {
                    return self.aside("Nothing was sent.");
                }
                self.open_chat(number, true).await?
            }
            opened => opened,
        };
        let runs = runs.map_err(|why| self.refused(Some(number), &why))?;
        let view = self.task(number).await?;

        let theme = Theme::resolve();
        chat_ui::start_on_an_empty_window();
        for line in shown(&view).iter().take_while(|line| !line.is_empty()) {
            self.aside(line)?;
        }
        if runs.lost_files {
            self.aside(LOST_FILES)?;
        }
        self.aside(&format!(
            "{}Ctrl+D leaves the chat, and stops the agent.{}",
            theme.dim_open, theme.dim_close
        ))?;

        let left = self.on_screen(&view.task, &runs).await;
        let task = self.at_rest(number).await?;
        if matches!(left?, Left::CutOff) {
            return Ok(());
        }
        if !self.output.is_quiet() {
            say_where_the_log_is(&theme);
        }
        let program = program_name();
        self.aside(&format!(
            "Task {number} is kept as you left it. `{program} task open {number}` opens it again."
        ))?;
        if let Some(task) = task.filter(|task| task.worktree.is_some()) {
            if let Ok(change) = self.desk.ask(LookAtTask { number }).await?.result {
                for check in task.check.iter() {
                    for line in of_check(check, self.of(number, Some(&change)), Printed::End) {
                        self.aside(&line)?;
                    }
                }
                self.about_the_change(number, &change)?;
            }
        }
        Ok(())
    }

    /// The task, once nothing of it runs any more. It is being stopped
    /// already unless the screen could not be shown.
    async fn at_rest(&self, number: u32) -> Result<Option<Arc<Task>>, CliError> {
        let mut now = self.desk.ask(WatchTasks).await?.view;
        if let Err(why) = self.desk.ask(StopTask { number }).await?.result {
            tracing::debug!(%why, "the task is stopped already");
        }
        let rests = now.wait_for(|now| {
            let task = now.task(number);
            task.is_none_or(|one| one.now == TaskNow::AtRest)
        });
        let view = rests.await.ok();
        Ok(view.and_then(|view| view.task(number).map(|one| Arc::clone(&one.task))))
    }

    /// Has the screen draw the chat that `runs`.
    async fn on_screen(&self, task: &Task, runs: &TaskRuns) -> Result<Left, CliError> {
        // The screen's actors are in the task's runtime.
        let _held = runs.hold_runtime();
        let view = runs.session.view();
        let providers = runs.ai.providers();
        let answers = Finds::new(&providers).answering(&view.settings.provider);
        let provider = answers.map_or_else(|| task.provider.clone(), |one| one.name);
        let (safety, safety_short) = safety(task, runs);
        let options = RunOptions {
            chat: TheChat::Runs {
                session: Box::new(runs.session.clone()),
                leave: Leave {
                    work: self.desk.work().clone(),
                    task: Some(task.number),
                },
            },
            typed: self.desk.typed(&task.chat, runs).await,
            render_markdown: false,
            facts: Facts {
                session: format!("task {}", task.number),
                model: chat_ui::who_answers(&runs.ai, &provider)
                    .unwrap_or_else(|| provider.clone()),
                provider,
                safety,
                safety_short,
                workspace: Some(runs.folder.clone()),
                place: Place::Task(task.number),
            },
            settings: None,
            agents: runs
                .instructions
                .clone()
                .map(|its| AgentsDesk::of(its.files)),
            runs_as: None,
            records: None,
            cases: CaseDesk::default(),
            memory: None,
            notify: self.desk.defaults.notify.unwrap_or(true),
            last: last_exchange(&view.rows),
            went_back: None,
            others: None,
            trouble: Vec::new(),
            project: None,
        };
        Ok(chat_ui::run(&runs.conversation, &runs.ai, options).await?)
    }
}

/// How the calls of a task's agent are held back, and the same in a word or
/// two.
fn safety(task: &Task, runs: &TaskRuns) -> (String, String) {
    let is_sandboxed = runs.ai.sandbox_config().is_some();
    let in_force = runs.ai.approval_in_force();
    // In a worktree its own files are the agent's to change.
    if task.writes && task.worktree.is_some() && in_force == ApprovalInForce::Asked {
        let (long, short) = match is_sandboxed {
            true => ("sandbox on", "sandbox"),
            false => ("sandbox off", "no sandbox"),
        };
        return (
            format!("{long} · edits its worktree, asks for the rest"),
            format!("{short} · its worktree"),
        );
    }
    let approval = match in_force {
        ApprovalInForce::ChangesRefused => ApprovalMode::Deny,
        ApprovalInForce::NotAsked => ApprovalMode::Auto,
        _ => ApprovalMode::Ask,
    };
    let allowlist = in_force == ApprovalInForce::Allowlist;
    (
        chat_ui::safety_summary(is_sandboxed, approval, allowlist),
        chat_ui::safety_in_short(is_sandboxed, approval, allowlist),
    )
}
