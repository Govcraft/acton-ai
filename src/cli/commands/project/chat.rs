//! `project chat`: the conversation with a project's coordinator.
//!
//! On a terminal it is the screen of the `chat` command, with the project
//! beside it: how the tasks stand, what the person is asked before one
//! starts, and what the agents ask in the chats of their tasks. With a
//! message it is for a script: nobody is asked, and the command is over once
//! nothing is under way any more.

use std::collections::HashSet;
use std::sync::Arc;

use serde_json::json;

use acton_reactive::prelude::ActorHandleInterface as _;

use crate::approval::make_safe;
use crate::cli::chat_ui::style::Theme;
use crate::cli::chat_ui::task_news::told as news;
use crate::cli::chat_ui::{
    self, AgentsDesk, CaseDesk, Facts, Leave, Left, Place, ProjectSide, RunOptions, TheChat,
};
use crate::cli::commands::chat::{may_go, not_taken, say_where_the_log_is};
use crate::cli::commands::task;
use crate::cli::commands::task::words::{amount, listed, not_done};
use crate::cli::error::CliError;
use crate::cli::output::{OutputMode, OutputWriter};
use crate::cli::program_name;
use crate::cli::projects::{folders, used_up_in_a_shell};
use crate::cli::runtime::show_failed_requests;
use crate::cli::stopping::{runs_end, unless, RunsEnded};
use crate::cli::tasks::{Answers, TaskDesk};
use crate::cli::trust::TrustArgs;
use crate::cli::ConfigSource;
use crate::config::conversation::Finds;
use crate::projects::work::coordinator::OpenCoordinator;
use crate::projects::work::{
    EnterProject, LeaveProject, LookAtChecks, ProjectView, TaskError, TaskRuns, TaskView,
    WatchTasks, WOULD_BE_ASKED,
};
use crate::session::chat::Submit;
use crate::session::note::{Returned, Tool};
use crate::session::row::{last_exchange, Question, RowId, What};
use crate::session::view::View;

/// Talks with the coordinator of the project `named`: on the screen, or to
/// say one thing and whether that may take the chat somewhere else.
pub(super) async fn execute(
    named: Option<&str>,
    said: Option<(&str, bool)>,
    output: &OutputWriter,
    (source, provider, trust): (ConfigSource<'_>, Option<&str>, &TrustArgs),
) -> Result<(), CliError> {
    // Before anything begins, so that no agent is left without a word when
    // the command is stopped early.
    let ended = said.is_some().then(runs_end);
    let answers = match said {
        Some(_) => Answers::Nobody,
        None if !chat_ui::pinned() => {
            return Err(CliError::request(
                "the chat of a project needs a terminal that can keep its input box at the \
                 bottom. `-m \"...\"` says one thing and waits for what comes of it",
            ));
        }
        None => Answers::ThePerson,
    };
    let desk = TaskDesk::open(source, provider, trust, named, answers).await?;
    let desk = Arc::new(desk);
    let command = Command {
        desk: Arc::clone(&desk),
        output,
    };
    let done = match (said, &ended) {
        (Some((words, elsewhere)), Some(ended)) => command.says(words, elsewhere, ended).await,
        _ => command.on_a_screen().await,
    };
    drop(command);
    // Everybody lets go whether or not the command worked, and what the
    // command said is what is reported.
    let closed = match Arc::into_inner(desk) {
        Some(desk) => desk.close().await,
        // Something that the person asked for last is still being done. It
        // ends with the program.
        None => Ok(()),
    };
    done?;
    closed
}

/// One run of the command.
struct Command<'a> {
    desk: Arc<TaskDesk>,
    output: &'a OutputWriter,
}

impl Command<'_> {
    /// Something beside the answers, for a person who watches.
    fn aside(&self, words: &str) -> Result<(), CliError> {
        if !self.output.is_quiet() && self.output.mode() == OutputMode::Plain {
            self.output.status(words)?;
        }
        Ok(())
    }

    fn refused(&self, why: &TaskError) -> CliError {
        CliError::request(match why {
            TaskError::OpenElsewhere => format!(
                "the chat of {} is open in another program. Close it there first",
                self.desk.project.key
            ),
            why => not_done(&self.desk.project, None, why),
        })
    }

    async fn opened(&self, agreed: bool) -> Result<Result<TaskRuns, TaskError>, CliError> {
        Ok(self.desk.ask(OpenCoordinator { agreed }).await?.result)
    }

    /// Shows the chat until the person leaves it.
    async fn on_a_screen(&self) -> Result<(), CliError> {
        let name = make_safe(&self.desk.project.project.name).to_string();
        let runs = match self.opened(false).await? {
            Err(TaskError::NewPlace(place)) => {
                if !may_go(&format!("the project {name}"), &place).await {
                    return self.aside("Nothing was sent.");
                }
                self.opened(true).await?
            }
            opened => opened,
        };
        let runs = runs.map_err(|why| self.refused(&why))?;
        // Tasks go on that broke off when a program ended. The screen says
        // which, and asks about the others.
        self.desk.ask(EnterProject).await?;
        let view = self.desk.look().await?;

        let theme = Theme::resolve();
        chat_ui::start_on_an_empty_window();
        for line in self.about(&view) {
            self.aside(&line)?;
        }
        for line in self.about_the_check().await? {
            self.aside(&line)?;
        }
        self.aside(&format!(
            "{}/task shows the tasks, and /task merge 3 merges one. /stop stops every agent. \
             Ctrl+D leaves, and stops them too.{}",
            theme.dim_open, theme.dim_close
        ))?;

        let left = self.shown(&name, &view, &runs).await;
        // Whoever is still at work stops now, so that what is said of the
        // tasks is how they were left.
        self.desk.ask(LeaveProject).await?;
        if matches!(left?, Left::CutOff) {
            return Ok(());
        }
        if !self.output.is_quiet() {
            say_where_the_log_is(&theme);
        }
        self.how_it_was_left().await
    }

    /// What the person sees of the project before the chat.
    fn about(&self, view: &ProjectView) -> Vec<String> {
        let found = view.project.as_deref().unwrap_or(&self.desk.project);
        let project = &found.project;
        let goal = project.goal.as_deref();
        let goal = goal.map_or_else(String::new, |goal| format!(": {}", make_safe(goal)));
        let mut lines = vec![format!("{}{goal}", make_safe(&project.name))];
        lines.extend(folders(found));
        let used = amount(&view.spending);
        lines.push(if project.coordinator_asks {
            format!("You are asked about each task before it starts. All tasks together {used}.")
        } else if project.budget.is_unlimited() {
            format!(
                "All tasks together {used}. The project has no limit, so you are asked before a \
                 task starts that is not free."
            )
        } else {
            format!("The coordinator starts tasks by itself. All tasks together {used}.")
        });
        lines
    }

    /// The commands that check no work, because the person has not said
    /// whether they may.
    async fn about_the_check(&self) -> Result<Vec<String>, CliError> {
        let checks = self.desk.ask(LookAtChecks).await?.result;
        let checks = checks.unwrap_or_default().into_iter();
        let (program, key) = (program_name(), &self.desk.project.key);
        let unsaid = checks.filter(|check| check.answer.is_none());
        let lines = unsaid.map(|check| {
            let command = make_safe(&check.command).to_string();
            format!(
                "Work is not checked with `{command}` until you agree to that. `{program} project \
                 check {key}` asks you."
            )
        });
        Ok(lines.collect())
    }

    /// Has the screen draw the chat that `runs`.
    async fn shown(
        &self,
        name: &str,
        project: &ProjectView,
        runs: &TaskRuns,
    ) -> Result<Left, CliError> {
        // The screen's actors are in the coordinator's runtime.
        let _held = runs.hold_runtime();
        let view = runs.session.view();
        let providers = runs.ai.providers();
        let answers = Finds::new(&providers).answering(&view.settings.provider);
        let own = project.coordinator.as_ref();
        let own = || own.map_or_else(String::new, |own| own.provider.clone());
        let provider = answers.map_or_else(own, |one| one.name);
        let (safety, safety_short) = chat_ui::project::safety(&self.desk.project.project);
        let chat = runs.session.name().unwrap_or(name);
        let options = RunOptions {
            chat: TheChat::Runs {
                session: Box::new(runs.session.clone()),
                leave: Leave {
                    work: self.desk.work().clone(),
                    task: None,
                },
            },
            typed: self.desk.typed(chat, runs).await,
            render_markdown: false,
            facts: Facts {
                session: name.to_string(),
                model: chat_ui::who_answers(&runs.ai, &provider)
                    .unwrap_or_else(|| provider.clone()),
                provider,
                safety: safety.to_string(),
                safety_short: safety_short.to_string(),
                workspace: Some(runs.folder.clone()),
                place: Place::Project,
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
            project: Some(ProjectSide {
                desk: Arc::clone(&self.desk),
                does: task::does,
            }),
        };
        Ok(chat_ui::run(&runs.conversation, &runs.ai, options).await?)
    }

    /// Lists the tasks that the person has not decided about.
    async fn how_it_was_left(&self) -> Result<(), CliError> {
        let view = self.desk.look().await?;
        let open: Vec<&TaskView> = view
            .tasks
            .iter()
            .filter(|one| !one.task.stage.is_over())
            .collect();
        for line in listed(&view, &open) {
            self.aside(&line)?;
        }
        let (program, key) = (program_name(), &self.desk.project.key);
        if let Some(said) = used_up_in_a_shell(&view.spending, key) {
            self.aside(&said)?;
        }
        self.aside(&format!(
            "All tasks together {}. `{program} project chat {key}` goes on.",
            amount(&view.spending)
        ))
    }

    /// Says one thing, and writes what is answered until nothing is under
    /// way any more.
    async fn says(&self, words: &str, elsewhere: bool, ended: &RunsEnded) -> Result<(), CliError> {
        let done = unless(&ended.token, self.until_it_rests(words, elsewhere)).await;
        let Some(done) = done else {
            self.desk.ask(LeaveProject).await?;
            self.aside("Stopped. What the agents did so far is kept.")?;
            self.how_it_was_left().await?;
            return Err(ended.error());
        };
        let answers = done?;
        let view = self.desk.look().await?;
        if self.output.mode() == OutputMode::Json {
            let open = view.tasks.iter();
            let open = open.filter(|one| !one.task.stage.is_over());
            self.output.write_json(&json!({
                "project": self.desk.project.key,
                "answers": answers,
                "tasks": open.map(task::told).collect::<Vec<_>>(),
            }))?;
            return Ok(());
        }
        self.how_it_was_left().await
    }

    async fn until_it_rests(
        &self,
        words: &str,
        elsewhere: bool,
    ) -> Result<Vec<Arc<str>>, CliError> {
        let runs = match self.opened(elsewhere).await? {
            Err(TaskError::NewPlace(place)) => {
                let [was, goes] = chat_ui::chats_view::place_said("The project's chat", &place);
                return Err(CliError::request(format!(
                    "{was} {goes} Nothing was sent. `--elsewhere` sends it there"
                )));
            }
            opened => opened.map_err(|why| self.refused(&why))?,
        };
        let gone = || CliError::request("the project's chat is over");
        let mut views = runs.session.watch();
        let mut project = self.desk.ask(WatchTasks).await?.view;
        let mut seen: HashSet<RowId> = {
            let view = views.borrow();
            view.rows.iter().map(|row| row.id.clone()).collect()
        };
        let chat = runs.session.running().await.ok_or_else(gone)?;
        let sent = chat.ask(Submit::new(Question::new(words))).await;
        let sent = sent.map_err(|error| CliError::request(error.to_string()))?;
        if let Some(why) = sent.refused {
            return Err(not_taken(&why));
        }
        let mut answers = Vec::new();
        loop {
            let view = views.borrow_and_update().clone();
            self.write_new(&view, &mut seen, &mut answers)?;
            let is_kept = view.unsaved.rows.is_empty() || view.unsaved.why.is_some();
            if let Some(last) = view.last_turn.as_ref().filter(|_| is_kept) {
                if let Err(error) = &last.result {
                    show_failed_requests();
                    return Err(error.clone().into());
                }
            }
            let is_over = {
                let project = project.borrow_and_update();
                !project.is_under_way()
            };
            let is_answered =
                view.turn.is_none() && view.queue.is_empty() && view.last_turn.is_some();
            if is_over && is_kept && is_answered {
                return Ok(answers);
            }
            tokio::select! {
                changed = views.changed() => changed.map_err(|_| gone())?,
                changed = project.changed() => changed.map_err(|_| gone())?,
            }
        }
    }

    /// Says how a task may start that the person would have been asked about.
    fn says_what_nobody_was_asked(&self, calls: &[Tool]) -> Result<(), CliError> {
        let failed = calls.iter().filter_map(|call| call.result.as_ref());
        let mut failed = failed.filter(|result| !result.success);
        let is_unasked = |result: &Returned| result.summary.contains(WOULD_BE_ASKED);
        if !failed.any(is_unasked) {
            return Ok(());
        }
        let (program, key) = (program_name(), &self.desk.project.key);
        let project = &self.desk.project.project;
        // Where the project asks each time, a limit changes nothing.
        let within = match project.budget.is_unlimited() && !project.coordinator_asks {
            true => format!(
                ". Within a limit tasks start by themselves: `{program} project edit {key} \
                 --budget-usd 5` sets one"
            ),
            false => String::new(),
        };
        self.aside(&format!(
            "A task did not start, because you would be asked about it first, and `-m` can't \
             ask. `{program} project chat {key}` does{within}."
        ))
    }

    /// Writes the answers that are whole and new, and what the coordinator
    /// was told between them.
    fn write_new(
        &self,
        view: &View,
        seen: &mut HashSet<RowId>,
        answers: &mut Vec<Arc<str>>,
    ) -> Result<(), CliError> {
        // The answer of the turn that runs is a row once it has ended.
        for row in view.rows.iter() {
            if !seen.insert(row.id.clone()) {
                continue;
            }
            match &row.what {
                What::Reported(told) => self.aside(&news(told))?,
                What::Answer(answer) if !answer.text.trim().is_empty() => {
                    if self.output.mode() == OutputMode::Plain {
                        self.output.write_line(&answer.text)?;
                    }
                    answers.push(Arc::clone(&answer.text));
                    self.says_what_nobody_was_asked(&answer.tools)?;
                }
                _ => {}
            }
        }
        Ok(())
    }
}
