//! The `project` command: the person's projects, and their say over them.
//!
//! It needs no model. The library's
//! [`ProjectKeeper`](crate::projects::ProjectKeeper) reads the files and
//! changes them, as it does for any front end, so what this command saves is
//! what the tasks and an application find.

mod chat;
mod check;

use std::io::Read as _;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use super::agent::providers;
use crate::accounting::{dollars_to_microusd, Allowance};
use crate::agreements;
use crate::approval::make_safe;
use crate::cli::error::CliError;
use crate::cli::output::{OutputMode, OutputWriter};
use crate::cli::projects::{amiss, folders, limit, not_saved, parse_dollars, whole, ProjectDesk};
use crate::cli::settings::tilde;
use crate::cli::trust::TrustArgs;
use crate::cli::{editor, program_name, ConfigSource};
use crate::prelude::ActorHost;
use crate::projects::work::UnfinishedTasks;
use crate::projects::{
    AgreeToChecks, CheckCommands, FoundProject, ProjectChangeError, ProjectFile, RemoveProject,
    SaveProject, SaveProjectTo,
};

/// Options for the project command.
#[derive(Debug, clap::Args)]
pub struct ProjectArgs {
    #[command(subcommand)]
    pub command: ProjectCommand,
}

impl ProjectArgs {
    /// Whether the command shows a chat, for the person to stay in.
    pub(crate) const fn opens_a_chat(&self) -> bool {
        matches!(self.command, ProjectCommand::Chat { message: None, .. })
    }

    /// Whether agents work while the command runs, and have to be stopped
    /// when the command is.
    pub(crate) const fn runs(&self) -> bool {
        matches!(
            self.command,
            ProjectCommand::Chat {
                message: Some(_),
                ..
            } | ProjectCommand::Check { .. }
        )
    }
}

/// What to do with the projects.
#[derive(Debug, clap::Subcommand)]
pub enum ProjectCommand {
    /// List your projects.
    List,
    /// Show one project and its file.
    Show {
        /// The project, as `list` names it.
        project: String,
    },
    /// Make a project about the folder you are in, or about `--folder`.
    New {
        /// What you call it, as in "stats-lib 1.0".
        name: String,
        #[command(flatten)]
        parts: ProjectParts,
    },
    /// Change a project. Without any option, its file opens in your editor.
    Edit {
        /// The project, as `list` names it.
        project: String,
        /// What you call it from now on. Its file keeps its name.
        #[arg(long, value_name = "NAME")]
        rename: Option<String>,
        /// Have no goal.
        #[arg(long, conflicts_with = "goal")]
        no_goal: bool,
        /// Let every agent of yours work on it.
        #[arg(long, conflicts_with = "team")]
        every_agent: bool,
        /// Let every provider you have set up see it.
        #[arg(long, conflicts_with = "providers")]
        every_provider: bool,
        /// Limit neither the dollars nor the tokens of all tasks together.
        #[arg(long, conflicts_with_all = ["budget_usd", "budget_tokens"])]
        no_budget: bool,
        /// Limit neither the dollars nor the tokens of each task.
        #[arg(long, conflicts_with_all = ["task_budget_usd", "task_budget_tokens"])]
        no_task_budget: bool,
        /// Have no command check the tasks' work.
        #[arg(long, conflicts_with = "check")]
        no_check: bool,
        /// Have no agent check the tasks' work.
        #[arg(long, conflicts_with = "checker")]
        no_checker: bool,
        /// Have no agent hand out its tasks: the coordinator is one without
        /// a role, on your default provider.
        #[arg(long, conflicts_with = "coordinator")]
        no_coordinator: bool,
        #[command(flatten)]
        parts: ProjectParts,
    },
    /// Talk with the coordinator of a project: it hands out the work to your
    /// agents, tells you how it stands, and starts nothing past the project's
    /// limit. Leaving the chat stops them.
    Chat {
        /// The project, as `list` names it. Without this it is the one about
        /// the folder you are in.
        project: Option<String>,
        /// Say this, and write what the coordinator answers until all of its
        /// agents are done. Nobody is asked anything: a task that you would
        /// have to say yes to is not started.
        #[arg(long, short, value_name = "TEXT")]
        message: Option<String>,
        /// Send the chat to a provider that has not seen it.
        #[arg(long, requires = "message")]
        elsewhere: bool,
    },
    /// Run the command that checks the tasks' work, in the project's folders
    /// as they are. It shows you one that you have not agreed to, and asks.
    /// Until you agree, no task is checked with it.
    Check {
        /// The project, as `list` names it. Without this it is the one about
        /// the folder you are in.
        project: Option<String>,
        /// Agree to its commands. Look at them first: `show` prints them.
        #[arg(long)]
        agree: bool,
    },
    /// Delete a project's file. This cannot be undone. Its folder stays as
    /// it is.
    Remove {
        /// The project, as `list` names it.
        project: String,
        /// Delete it. Without this, nothing is deleted.
        #[arg(long)]
        force: bool,
    },
}

/// What a project is made of, besides its name.
#[derive(Debug, clap::Args)]
pub struct ProjectParts {
    /// What it is for, in one line. Every agent that works on it is told.
    #[arg(long, value_name = "TEXT")]
    pub goal: Option<String>,
    /// A folder it is about. Give it once for each folder of the project,
    /// such as the repositories of a server and of its client. The first is
    /// the one that work begins in when nobody says another. `edit` puts
    /// these in place of all that there were.
    #[arg(long = "folder", value_name = "PATH")]
    pub folders: Vec<PathBuf>,
    /// The only agents that work on it, with commas between them. An empty
    /// value is none.
    #[arg(long, value_name = "NAMES")]
    pub team: Option<String>,
    /// The only providers that may see it, with commas between them. An
    /// agent whose model runs anywhere else gets no task in it.
    #[arg(long, value_name = "NAMES")]
    pub providers: Option<String>,
    /// How many tasks may be at work at the same time.
    #[arg(long, value_name = "NUMBER")]
    pub at_once: Option<u8>,
    /// Whether each task that changes files gets a git worktree of its own.
    #[arg(long, value_name = "true|false")]
    pub worktrees: Option<bool>,
    /// The most dollars all of its tasks may cost together.
    #[arg(long, value_name = "DOLLARS", value_parser = parse_dollars)]
    pub budget_usd: Option<f64>,
    /// The most tokens all of its tasks may use together.
    #[arg(long, value_name = "NUMBER")]
    pub budget_tokens: Option<u64>,
    /// The most dollars each task may cost.
    #[arg(long, value_name = "DOLLARS", value_parser = parse_dollars)]
    pub task_budget_usd: Option<f64>,
    /// The most tokens each task may use.
    #[arg(long, value_name = "NUMBER")]
    pub task_budget_tokens: Option<u64>,
    /// A command that ends with 0 when the work in a folder is right, such as
    /// "cargo test". It runs each time an agent has answered and has changed
    /// files, and an agent whose work fails goes back to it. With several
    /// folders, FOLDER=COMMAND is for one of them, such as
    /// "server=cargo test": give it once for each. You agree to a command by
    /// giving it here.
    #[arg(long, value_name = "COMMAND", allow_hyphen_values = true)]
    pub check: Vec<String>,
    /// An agent of yours that looks at what another one changed and says
    /// whether it is right, once the command has passed or where there is
    /// none. It can change nothing. What it uses counts for the task.
    #[arg(long, value_name = "NAME")]
    pub checker: Option<String>,
    /// How often an agent goes back to work after a check that failed, from 0
    /// to 5. Without this it is twice.
    #[arg(long, value_name = "NUMBER")]
    pub check_tries: Option<u8>,
    /// How many minutes the command may run, from 1 to 60. Without this it is
    /// ten.
    #[arg(long, value_name = "NUMBER")]
    pub check_minutes: Option<u8>,
    /// The agent that hands out its tasks. Its model and its instructions
    /// are what you talk with in `project chat`.
    #[arg(long, value_name = "NAME")]
    pub coordinator: Option<String>,
    /// Whether you are asked about each task that the coordinator starts.
    /// Otherwise it starts them by itself, within the project's limit.
    #[arg(long, value_name = "true|false")]
    pub coordinator_asks: Option<bool>,
    /// What everybody who works on it is told. `-` reads it from standard
    /// input.
    #[arg(long, value_name = "TEXT", allow_hyphen_values = true)]
    pub instructions: Option<String>,
}

fn names(typed: &str) -> Vec<String> {
    let names = typed.split(',').map(str::trim);
    let names = names.filter(|name| !name.is_empty());
    names.map(str::to_string).collect()
}

impl ProjectParts {
    const fn is_empty(&self) -> bool {
        self.goal.is_none()
            && self.folders.is_empty()
            && self.team.is_none()
            && self.providers.is_none()
            && self.at_once.is_none()
            && self.worktrees.is_none()
            && self.budget_usd.is_none()
            && self.budget_tokens.is_none()
            && self.task_budget_usd.is_none()
            && self.task_budget_tokens.is_none()
            && self.check.is_empty()
            && self.checker.is_none()
            && self.check_tries.is_none()
            && self.check_minutes.is_none()
            && self.coordinator.is_none()
            && self.coordinator_asks.is_none()
            && self.instructions.is_none()
    }

    /// Puts what was given into `project`.
    fn put_into(&self, project: &mut ProjectFile) -> Result<(), CliError> {
        if self.goal.is_some() {
            project.goal.clone_from(&self.goal);
        }
        if !self.folders.is_empty() {
            let folders = self.folders.iter().map(|folder| whole(folder));
            project.folders = folders.collect::<Result<_, _>>()?;
        }
        if let Some(team) = &self.team {
            project.team = Some(names(team));
        }
        if let Some(providers) = &self.providers {
            project.providers = Some(names(providers));
        }
        if self.at_once.is_some() {
            project.tasks_at_once = self.at_once;
        }
        if let Some(worktrees) = self.worktrees {
            project.worktrees = worktrees;
        }
        if !self.check.is_empty() {
            project.check = Some(checks(&self.check, &project.folders)?);
        }
        if self.checker.is_some() {
            project.checker.clone_from(&self.checker);
        }
        if self.check_tries.is_some() {
            project.check_tries = self.check_tries;
        }
        if self.check_minutes.is_some() {
            project.check_minutes = self.check_minutes;
        }
        if self.coordinator.is_some() {
            project.coordinator.clone_from(&self.coordinator);
        }
        if let Some(asks) = self.coordinator_asks {
            project.coordinator_asks = asks;
        }
        let limits = [
            (&mut project.budget, self.budget_usd, self.budget_tokens),
            (
                &mut project.task_budget,
                self.task_budget_usd,
                self.task_budget_tokens,
            ),
        ];
        for (limit, dollars, tokens) in limits {
            if let Some(dollars) = dollars {
                limit.microusd = Some(dollars_to_microusd(dollars));
            }
            if tokens.is_some() {
                limit.tokens = tokens;
            }
        }
        match self.instructions.as_deref() {
            Some("-") => {
                project.instructions.clear();
                std::io::stdin().read_to_string(&mut project.instructions)?;
            }
            Some(text) => project.instructions = text.to_string(),
            None => {}
        }
        Ok(())
    }
}

/// What `--check` says. One that begins with the name of a folder of the
/// project and `=` is for that folder.
fn checks(given: &[String], folders: &[PathBuf]) -> Result<CheckCommands, CliError> {
    let for_a_folder = |given: &String| {
        let (name, command) = given.split_once('=')?;
        let is_it = |folder: &PathBuf| {
            folder.file_name().is_some_and(|own| own == name) || folder == Path::new(name)
        };
        let is_one = folders.iter().any(is_it);
        is_one.then(|| (name.to_string(), command.trim().to_string()))
    };
    if let [one] = given {
        if for_a_folder(one).is_none() {
            return Ok(CheckCommands::One(one.trim().to_string()));
        }
    }
    let each = given.iter().map(|one| {
        for_a_folder(one).ok_or_else(|| {
            CliError::request(format!(
                "`--check {}` does not say which folder it is for. With more than one, each is \
                 FOLDER=COMMAND, with a folder of the project",
                make_safe(one)
            ))
        })
    });
    each.collect::<Result<_, _>>().map(CheckCommands::ByFolder)
}

/// Execute the project command.
pub async fn execute<'a>(
    args: &ProjectArgs,
    output: &OutputWriter,
    config_path: impl Into<ConfigSource<'a>>,
    provider: Option<&str>,
    trust: &TrustArgs,
) -> Result<(), CliError> {
    if let ProjectCommand::Chat {
        project,
        message,
        elsewhere,
    } = &args.command
    {
        let desk = (config_path.into(), provider, trust);
        let said = message.as_deref().map(|words| (words, *elsewhere));
        return chat::execute(project.as_deref(), said, output, desk).await;
    }
    if let ProjectCommand::Check { project, agree } = &args.command {
        let desk = (config_path.into(), provider, trust);
        return check::execute(project.as_deref(), *agree, output, desk).await;
    }
    if provider.is_some() {
        return Err(CliError::request(
            "a project has no provider of its own. `--providers` says which may see it, and each \
             agent names the one it answers on",
        ));
    }
    // Kept until the actors have shut down: dropping it stops them.
    let (_host, mut runtime) = ActorHost::launch().await?;
    let command = Command {
        desk: ProjectDesk::open(&mut runtime).await?,
        providers: providers(config_path.into())
            .map(|all| all.into_iter().map(|provider| provider.name).collect()),
        output,
    };
    let done = command.run(&args.command).await;
    // The keeper is stopped whether or not the command worked, and what the
    // command said is what is reported.
    let stopped = runtime.shutdown_all().await;
    done?;
    stopped
        .map_err(|error| CliError::request(format!("the projects' keeper did not stop: {error}")))
}

/// One run of the command.
struct Command<'a> {
    desk: ProjectDesk,
    /// The providers there are, by name. `None` when the configuration can't
    /// be read: a project can be put right without it.
    providers: Option<Vec<String>>,
    output: &'a OutputWriter,
}

impl Command<'_> {
    async fn run(&self, command: &ProjectCommand) -> Result<(), CliError> {
        match command {
            ProjectCommand::List => self.list().await,
            ProjectCommand::Show { project } => self.show(project).await,
            ProjectCommand::New { name, parts } => {
                let mut project = ProjectFile::new(name);
                parts.put_into(&mut project)?;
                if project.folders.is_empty() {
                    project.folders = vec![whole(Path::new("."))?];
                }
                let text = project.to_text();
                let text = text.map_err(|error| CliError::request(error.to_string()))?;
                // They gave all of it here.
                self.save(SaveProjectTo::New, text, None).await
            }
            ProjectCommand::Edit {
                project,
                rename,
                no_goal,
                every_agent,
                every_provider,
                no_budget,
                no_task_budget,
                no_check,
                no_checker,
                no_coordinator,
                parts,
            } => {
                let takes_away = *no_goal
                    || *every_agent
                    || *every_provider
                    || *no_budget
                    || *no_task_budget
                    || *no_check
                    || *no_checker
                    || *no_coordinator;
                if rename.is_none() && !takes_away && parts.is_empty() {
                    return self.in_editor(project).await;
                }
                let found = self.desk.find(project).await?;
                let mut changed = found.project.clone();
                if let Some(name) = rename {
                    changed.name.clone_from(name);
                }
                if *no_goal {
                    changed.goal = None;
                }
                if *every_agent {
                    changed.team = None;
                }
                if *every_provider {
                    changed.providers = None;
                }
                if *no_budget {
                    changed.budget = Allowance::default();
                }
                if *no_task_budget {
                    changed.task_budget = Allowance::default();
                }
                if *no_check {
                    changed.check = None;
                }
                if *no_checker {
                    changed.checker = None;
                }
                if *no_coordinator {
                    changed.coordinator = None;
                }
                parts.put_into(&mut changed)?;
                let before = found.project.clone();
                // What they gave here they agree to, also where the file had
                // it already.
                let before = parts.check.is_empty().then_some(&before);
                let saved = self.desk.change(found, &changed).await?;
                self.agree(&saved, before).await?;
                self.say_saved(&saved)
            }
            ProjectCommand::Remove { project, force } => self.remove(project, *force).await,
            // It needs a model, and is done before this.
            ProjectCommand::Chat { .. } | ProjectCommand::Check { .. } => Ok(()),
        }
    }

    async fn list(&self) -> Result<(), CliError> {
        let now = self.desk.look().await?;
        if self.output.mode() == OutputMode::Json {
            let problems = now
                .problems()
                .iter()
                .map(|problem| json!({ "path": problem.path, "why": problem.why.to_string() }));
            self.output.write_json(&json!({
                "projects": now.iter().map(told).collect::<Vec<_>>(),
                "problems": problems.collect::<Vec<_>>(),
            }))?;
            return Ok(());
        }
        let wide = now.iter().map(|found| found.key.len()).max();
        let wide = wide.unwrap_or_default();
        for found in now.iter() {
            let project = &found.project;
            let line = format!("{:<wide$}  {}", found.key, make_safe(&project.name));
            self.output.write_line(&line)?;
            if let Some(goal) = &project.goal {
                let line = format!("{:<wide$}  {}", "", make_safe(goal));
                self.output.write_line(&line)?;
            }
            let team = project.team.as_deref();
            let team = team.map_or_else(|| "every agent".to_string(), listed);
            let mut about = vec![
                folders(found).unwrap_or_else(|| "no folder".to_string()),
                team,
            ];
            let budget = limit(project.budget);
            about.extend(budget.map(|most| format!("at most {most}")));
            let line = format!("{:<wide$}  {}", "", about.join(" · "));
            self.output.write_line(&line)?;
        }
        if now.iter().next().is_none() {
            let program = program_name();
            self.output.status(&format!(
                "You have no projects. `{program} project new NAME` makes one about this folder."
            ))?;
        }
        for problem in now.problems() {
            let path = make_safe(&tilde(&problem.path));
            let why = make_safe(&problem.why.to_string());
            self.output.status(&format!("Not used: {path}: {why}"))?;
        }
        Ok(())
    }

    async fn show(&self, name: &str) -> Result<(), CliError> {
        let found = self.desk.find(name).await?;
        if self.output.mode() == OutputMode::Json {
            self.output.write_json(&told(&found))?;
            return Ok(());
        }
        // The file goes to standard output as it is, to be piped, and what
        // there is to say of it does not.
        self.output.status(&make_safe(&tilde(&found.shown.path)))?;
        self.say_what_is_amiss(&found)?;
        self.output.write_line(make_safe(&found.text).trim_end())?;
        Ok(())
    }

    /// What somebody who made or reads this project would not expect of it.
    fn say_what_is_amiss(&self, found: &FoundProject) -> Result<(), CliError> {
        let project = &found.project;
        if !project.unknown.is_empty() {
            let unknown = make_safe(&project.unknown.join(", "));
            self.output
                .status(&format!("These settings have no effect: {unknown}"))?;
        }
        for line in amiss(found) {
            self.output.status(&line)?;
        }
        let named = project.providers.iter().flatten();
        let unknown = named.filter(|name| {
            let entry = name.split_once('/').map_or(name.as_str(), |(of, _)| of);
            let known = self.providers.as_ref();
            known.is_some_and(|known| !known.iter().any(|it| it == entry || it == *name))
        });
        let unknown: Vec<_> = unknown.cloned().collect();
        if !unknown.is_empty() {
            let unknown = listed(&unknown);
            self.output
                .status(&format!("Not one of your providers: {unknown}"))?;
        }
        Ok(())
    }

    /// Saves what the person typed over what was there `before`.
    async fn save(
        &self,
        to: SaveProjectTo,
        text: String,
        before: Option<&ProjectFile>,
    ) -> Result<(), CliError> {
        let found = self.desk.ask(SaveProject { to, text }).await?.result;
        let found = found.map_err(|why| not_saved(&why))?;
        self.agree(&found, before).await?;
        self.say_saved(&found)
    }

    /// Notes that the person agreed to the commands which they typed. Those
    /// that were there `before` may be somebody else's.
    async fn agree(
        &self,
        saved: &FoundProject,
        before: Option<&ProjectFile>,
    ) -> Result<(), CliError> {
        let (true, Some(kept_in)) = (saved.project.check.is_some(), agreements::shared_file())
        else {
            return Ok(());
        };
        let agree = AgreeToChecks {
            file: saved.shown.path.clone(),
            saved: Box::new(saved.project.clone()),
            before: before.into_iter().cloned().collect(),
            home: dirs::home_dir().unwrap_or_default(),
            kept_in,
        };
        let kept = self.desk.ask(agree).await?.result;
        kept.map_err(|why| {
            let why = make_safe(&why.to_string());
            CliError::request(format!(
                "the project is saved, and that you agreed to its check is not: {why}. `{} \
                 project check {}` asks you",
                program_name(),
                saved.key
            ))
        })
    }

    fn say_saved(&self, found: &FoundProject) -> Result<(), CliError> {
        if self.output.mode() == OutputMode::Json {
            self.output.write_json(&told(found))?;
            return Ok(());
        }
        let path = make_safe(&tilde(&found.shown.path));
        self.output
            .status(&format!("Saved {} in {path}.", found.key))?;
        if let Some(folders) = folders(found) {
            self.output.status(&format!("It is about {folders}."))?;
        }
        if found.project.check.is_some() {
            let (program, key) = (program_name(), &found.key);
            self.output.status(&format!(
                "Work in it is checked. `{program} project check {key}` runs the check now."
            ))?;
        }
        self.say_what_is_amiss(found)
    }

    /// Has the person change a project's file in their editor. One that is
    /// broken can be put right this way too.
    async fn in_editor(&self, name: &str) -> Result<(), CliError> {
        let now = self.desk.look().await?;
        let file = format!("{name}.md");
        let mut broken = now.problems().iter();
        let broken = broken.find(|problem| problem.path.ends_with(&file));
        let (shown, text) = match broken.and_then(|problem| problem.read.clone()) {
            Some(read) => read,
            None => {
                let found = self.desk.find(name).await?;
                (found.shown, found.text)
            }
        };
        let needs = "say what to change, such as --goal or --team";
        let Some(edited) = editor::edited(&text, "project", name, needs).await? else {
            self.output.status("Nothing was changed.")?;
            return Ok(());
        };
        let before = text;
        let to = SaveProjectTo::Over(shown);
        let text = edited.text.clone();
        let why = match self.desk.ask(SaveProject { to, text }).await {
            Ok(saved) => match saved.result {
                Ok(found) => {
                    // Nobody knows which command was in one that can't be
                    // read. The person is asked about that.
                    if let Ok(before) = ProjectFile::parse(&before, &found.key) {
                        self.agree(&found, Some(&before)).await?;
                    }
                    return self.say_saved(&found);
                }
                Err(why) => not_saved(&why).to_string(),
            },
            Err(why) => why.to_string(),
        };
        Err(edited.kept(&why))
    }

    async fn remove(&self, name: &str, force: bool) -> Result<(), CliError> {
        let found = self.desk.find(name).await?;
        let path = make_safe(&tilde(&found.shown.path));
        if !force {
            return Err(CliError::request(format!(
                "refusing to delete the project '{}' without --force; pass --force to delete \
                 {path}",
                found.key
            )));
        }
        let shown = found.shown.clone();
        let removed = self.desk.ask(RemoveProject { shown }).await?.result;
        removed.map_err(|why| match why {
            ProjectChangeError::HasTasks(tasks) => has_tasks(&found.key, &tasks),
            why => {
                let why = make_safe(&why.to_string());
                CliError::request(format!("nothing was deleted: {why}"))
            }
        })?;
        if self.output.mode() == OutputMode::Json {
            self.output.write_json(&json!({ "removed": found.key }))?;
        } else {
            self.output.status(&format!("Deleted {path}."))?;
        }
        Ok(())
    }
}

/// Names from a file, for a terminal.
fn listed(names: &[String]) -> String {
    if names.is_empty() {
        return "nobody".to_string();
    }
    make_safe(&names.join(", "))
}

/// Why a project can't be deleted that has work in it.
fn has_tasks(key: &str, tasks: &UnfinishedTasks) -> CliError {
    let some = |count: usize, one: &str, many: &str| match count {
        0 => None,
        1 => Some(format!("1 task {one}")),
        count => Some(format!("{count} tasks {many}")),
    };
    let has = [
        some(tasks.at_work, "waits or is at work", "wait or are at work"),
        some(
            tasks.undecided,
            "has a worktree that you did not merge, keep or throw away",
            "have worktrees that you did not merge, keep or throw away",
        ),
        some(
            tasks.unreadable,
            "is from a newer version of this program",
            "are from a newer version of this program",
        ),
    ];
    let has: Vec<_> = has.into_iter().flatten().collect();
    CliError::request(format!(
        "nothing was deleted: {}. `{} task --project {key} list` lists them",
        has.join(", "),
        program_name()
    ))
}

/// A project as `--json` prints it, with the settings called as in its file.
fn told(found: &FoundProject) -> Value {
    let project = &found.project;
    let dollars = |limit: Allowance| limit.microusd.map(|most| most as f64 / 1_000_000.0);
    json!({
        "key": found.key,
        "path": found.shown.path,
        "name": project.name,
        "goal": project.goal,
        "folders": project.folders,
        "team": project.team,
        "providers": project.providers,
        "tasks_at_once": project.tasks_at_once,
        "worktrees": project.worktrees,
        "budget_usd": dollars(project.budget),
        "budget_tokens": project.budget.tokens,
        "task_budget_usd": dollars(project.task_budget),
        "task_budget_tokens": project.task_budget.tokens,
        "check": match &project.check {
            None => Value::Null,
            Some(CheckCommands::One(command)) => json!(command),
            Some(CheckCommands::ByFolder(each)) => each
                .iter()
                .map(|(folder, command)| (folder.clone(), json!(command)))
                .collect(),
        },
        "checker": project.checker,
        "check_tries": project.check_tries,
        "check_minutes": project.check_minutes,
        "coordinator": project.coordinator,
        "coordinator_asks": project.coordinator_asks,
        "instructions": project.instructions,
    })
}
