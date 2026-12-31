//! The `agent` command: the agents a chat can run as, and the person's say
//! over them.
//!
//! It needs no model. The library's [`AgentKeeper`](crate::agents::AgentKeeper)
//! reads the files and changes them, as it does for any front end, so what
//! this command saves is what a chat and an application find.

use std::io::{IsTerminal as _, Read as _};
use std::path::{Path, PathBuf};

use serde::Serialize;

use super::sampling::parse_effort;
use crate::agents::{
    AgentChangeError, AgentFile, AgentSource, FoundAgent, RemoveAgent, SaveAgent, SaveAgentTo,
    WhyNoAgent,
};
use crate::approval::make_safe;
use crate::cli::agents::{answers_on, can_run, not_built_in, not_usable, tools_of, AgentDesk};
use crate::cli::error::CliError;
use crate::cli::output::{OutputMode, OutputWriter};
use crate::cli::settings::tilde;
use crate::cli::trust::{Trust, TrustArgs};
use crate::cli::{program_name, ConfigSource};
use crate::config::NamedProviderConfig;
use crate::instructions::Standing;
use crate::llm::ReasoningEffort;
use crate::prelude::ActorHost;
use crate::providers::ProviderInfo;

/// Options for the agent command.
#[derive(Debug, clap::Args)]
pub struct AgentArgs {
    #[command(subcommand)]
    pub command: AgentCommand,
}

/// What to do with the agents.
#[derive(Debug, clap::Subcommand)]
pub enum AgentCommand {
    /// List your agents and the project's.
    List,
    /// Show one agent and its file.
    Show {
        /// The agent's name.
        name: String,
    },
    /// Make an agent. `--provider` gives it a provider, or a further model
    /// as PROVIDER/MODEL.
    New {
        /// Its name: lowercase letters, digits and `-`.
        name: String,
        /// What it is good at, in one line. Without it, your editor opens.
        #[arg(long, value_name = "TEXT")]
        description: Option<String>,
        /// Keep it in the project, for everybody who works on it.
        #[arg(long)]
        project: bool,
        #[command(flatten)]
        parts: AgentParts,
    },
    /// Change an agent. `--provider` gives it another provider. Without any
    /// option, its file opens in your editor.
    Edit {
        /// The agent's name.
        name: String,
        /// Its new name.
        #[arg(long, value_name = "NAME")]
        rename: Option<String>,
        /// What it is good at, in one line.
        #[arg(long, value_name = "TEXT")]
        description: Option<String>,
        /// Name no provider: the agent answers on the one a chat is on.
        #[arg(long)]
        no_provider: bool,
        /// Name no reasoning effort.
        #[arg(long, conflicts_with = "effort")]
        no_effort: bool,
        /// Let it use every tool a chat has.
        #[arg(long, conflicts_with = "tools")]
        all_tools: bool,
        #[command(flatten)]
        parts: AgentParts,
    },
    /// Delete an agent's file. This cannot be undone.
    Remove {
        /// The agent's name.
        name: String,
        /// Delete it. Without this, nothing is deleted.
        #[arg(long)]
        force: bool,
    },
}

/// What an agent is made of, besides its name.
#[derive(Debug, clap::Args)]
pub struct AgentParts {
    /// How much its model reasons: none, minimal, low, medium, high, xhigh
    /// or max. Each model takes some of these.
    #[arg(long, value_name = "LEVEL", value_parser = parse_effort)]
    pub effort: Option<ReasoningEffort>,
    /// The only tools it may use, with commas between them. An empty value
    /// is none.
    #[arg(long, value_name = "NAMES")]
    pub tools: Option<String>,
    /// What it is told to be and do. `-` reads it from standard input.
    #[arg(long, value_name = "TEXT", allow_hyphen_values = true)]
    pub instructions: Option<String>,
}

impl AgentParts {
    const fn is_empty(&self) -> bool {
        self.effort.is_none() && self.tools.is_none() && self.instructions.is_none()
    }

    /// Puts what was given into `agent`.
    fn put_into(&self, agent: &mut AgentFile, provider: Option<&str>) -> Result<(), CliError> {
        if let Some(provider) = provider {
            agent.provider = Some(provider.to_string());
        }
        if self.effort.is_some() {
            agent.effort = self.effort;
        }
        if let Some(tools) = &self.tools {
            let tools = tools.split(',').map(str::trim);
            let tools = tools.filter(|tool| !tool.is_empty());
            agent.tools = Some(tools.map(str::to_string).collect());
        }
        match self.instructions.as_deref() {
            Some("-") => {
                let mut text = String::new();
                std::io::stdin().read_to_string(&mut text)?;
                agent.instructions = text;
            }
            Some(text) => agent.instructions = text.to_string(),
            None => {}
        }
        Ok(())
    }
}

/// An agent as `--json` prints it.
#[derive(Debug, Serialize)]
struct Told<'a> {
    #[serde(flatten)]
    agent: &'a AgentFile,
    source: &'static str,
    path: &'a Path,
    /// Whether a chat may run as it.
    usable: bool,
    /// Whether it waits for the person's word.
    waiting: bool,
    /// Why it could not answer with the configuration as it is.
    #[serde(skip_serializing_if = "Option::is_none")]
    trouble: Option<String>,
}

/// A file that no agent came of, as `--json` prints it.
#[derive(Debug, Serialize)]
struct NotOne<'a> {
    source: &'static str,
    path: &'a Path,
    why: String,
}

/// Execute the agent command.
pub async fn execute<'a>(
    args: &AgentArgs,
    output: &OutputWriter,
    config_path: impl Into<ConfigSource<'a>>,
    provider: Option<&str>,
    trust: &TrustArgs,
) -> Result<(), CliError> {
    // The project is found from the workspace, as `chat` finds it, so the
    // agents listed here are the ones a chat started here has.
    let workspace = Trust::resolve(trust, None, false)?.workspace;
    // Kept until the actors have shut down: dropping it stops them.
    let (_host, mut runtime) = ActorHost::launch().await?;
    let command = Command {
        desk: AgentDesk::open(&mut runtime, &workspace).await,
        providers: providers(config_path.into()),
        provider,
        output,
    };
    let done = command.run(&args.command).await;
    // The keeper is stopped whether or not the command worked, and what the
    // command said is what is reported.
    let stopped = runtime.shutdown_all().await;
    done?;
    stopped.map_err(|error| CliError::request(format!("the agents' keeper did not stop: {error}")))
}

/// The providers a chat started here would have. Nobody is asked, and `None`
/// when the configuration can't be read: an agent can be put right without
/// it.
fn providers(config: ConfigSource<'_>) -> Option<Vec<ProviderInfo>> {
    let (mut config, ..) = config
        .listed()
        .inspect_err(|error| tracing::warn!(%error, "the providers are not known"))
        .ok()?;
    if config.providers.is_empty() {
        crate::cli::first_run::provider_a_run_would_use(&mut config);
    }
    let default = config.default_provider.as_deref();
    let of = |(name, provider): (&String, &NamedProviderConfig)| {
        let mut info = ProviderInfo::of(name, &provider.to_provider_config());
        info.is_default = default == Some(info.name.as_str());
        info
    };
    let mut providers: Vec<_> = config.providers.iter().map(of).collect();
    providers.sort_by(|a, b| a.name.cmp(&b.name));
    Some(providers)
}

const fn whose(source: AgentSource) -> &'static str {
    match source {
        AgentSource::Own => "yours",
        AgentSource::Project => "project",
    }
}

/// What a person should know about where an agent stands. `None` when it may
/// simply be used.
const fn stands(standing: Standing) -> Option<&'static str> {
    if standing.in_force() {
        None
    } else if standing.asks() {
        Some("asks first")
    } else {
        Some("left out, as you said")
    }
}

/// One run of the command.
struct Command<'a> {
    desk: AgentDesk,
    providers: Option<Vec<ProviderInfo>>,
    /// `--provider`, which is the agent's here.
    provider: Option<&'a str>,
    output: &'a OutputWriter,
}

impl Command<'_> {
    async fn run(&self, command: &AgentCommand) -> Result<(), CliError> {
        match command {
            AgentCommand::List => self.list().await,
            AgentCommand::Show { name } => self.show(name).await,
            AgentCommand::New {
                name,
                description,
                project,
                parts,
            } => {
                let source = if *project {
                    AgentSource::Project
                } else {
                    AgentSource::Own
                };
                let to = SaveAgentTo::New(source);
                let Some(description) = description else {
                    let mut agent = AgentFile::new(name, "What it is good at, in one line.");
                    parts.put_into(&mut agent, self.provider)?;
                    if agent.instructions.is_empty() {
                        agent.instructions = "What it is told to be and do.".to_string();
                    }
                    let needs = "say what the agent is good at with --description";
                    return self.in_editor(to, name, &written(&agent)?, needs).await;
                };
                let mut agent = AgentFile::new(name, description);
                parts.put_into(&mut agent, self.provider)?;
                self.save(to, written(&agent)?).await
            }
            AgentCommand::Edit {
                name,
                rename,
                description,
                no_provider,
                no_effort,
                all_tools,
                parts,
            } => {
                let to_take_away = *no_provider || *no_effort || *all_tools;
                let is_plain = rename.is_none()
                    && description.is_none()
                    && !to_take_away
                    && self.provider.is_none()
                    && parts.is_empty();
                if is_plain {
                    let (to, text) = self.file_of(name).await?;
                    let needs = "say what to change, such as --provider or --instructions";
                    return self.in_editor(to, name, &text, needs).await;
                }
                if *no_provider && self.provider.is_some() {
                    return Err(CliError::request(
                        "--provider and --no-provider say opposite things",
                    ));
                }
                let found = self.find(name).await?;
                let mut agent = found.agent.clone();
                if let Some(name) = rename {
                    agent.name.clone_from(name);
                }
                if let Some(description) = description {
                    agent.description.clone_from(description);
                }
                if *no_provider {
                    agent.provider = None;
                }
                if *no_effort {
                    agent.effort = None;
                }
                if *all_tools {
                    agent.tools = None;
                }
                parts.put_into(&mut agent, self.provider)?;
                let text = agent
                    .written_into(&found.text)
                    .map_err(|error| CliError::request(error.to_string()))?;
                self.save(SaveAgentTo::Over(found.shown), text).await
            }
            AgentCommand::Remove { name, force } => self.remove(name, *force).await,
        }
    }

    /// The agent `name`, whether or not it may be used.
    async fn find(&self, name: &str) -> Result<FoundAgent, CliError> {
        let now = self.desk.look().await?;
        let found = now.iter().find(|found| found.agent.name == name);
        found.cloned().ok_or_else(|| not_usable(&now, name, None))
    }

    /// The file of the agent `name` to change as text. One that is broken
    /// can be put right this way too.
    async fn file_of(&self, name: &str) -> Result<(SaveAgentTo, String), CliError> {
        let now = self.desk.look().await?;
        if let Some(found) = now.iter().find(|found| found.agent.name == name) {
            let to = SaveAgentTo::Over(found.shown.clone());
            return Ok((to, found.text.to_string()));
        }
        let file = format!("{name}.md");
        let mut broken = now.problems().iter();
        let broken = broken.find(|problem| problem.path.ends_with(&file));
        let read = broken.and_then(|problem| problem.read.as_ref());
        let (shown, text) = read.ok_or_else(|| not_usable(&now, name, None))?;
        Ok((SaveAgentTo::Over(shown.clone()), text.to_string()))
    }

    fn told<'a>(&self, found: &'a FoundAgent) -> Told<'a> {
        Told {
            agent: &found.agent,
            source: whose(found.source),
            path: &found.shown.path,
            usable: found.standing.in_force(),
            waiting: found.standing.asks(),
            trouble: self.trouble(&found.agent),
        }
    }

    /// Why a chat can't run as `agent` with the configuration as it is.
    fn trouble(&self, agent: &AgentFile) -> Option<String> {
        let providers = self.providers.as_deref()?;
        can_run(agent, providers).err().map(|why| why.to_string())
    }

    fn answers_on(&self, agent: &AgentFile) -> String {
        match (&self.providers, &agent.provider) {
            (_, None) => "the provider a chat is on".to_string(),
            (None, Some(name)) => format!("'{}'", make_safe(name)),
            (Some(providers), _) => answers_on(agent, providers),
        }
    }

    async fn list(&self) -> Result<(), CliError> {
        let now = self.desk.look().await?;
        if self.output.mode() == OutputMode::Json {
            let problems = now.problems().iter().map(|problem| NotOne {
                source: whose(problem.source),
                path: &problem.path,
                why: problem.why.to_string(),
            });
            self.output.write_json(&serde_json::json!({
                "agents": now.iter().map(|found| self.told(found)).collect::<Vec<_>>(),
                "problems": problems.collect::<Vec<_>>(),
            }))?;
            return Ok(());
        }
        let names = now.iter().map(|found| found.agent.name.len());
        let wide = names.max().unwrap_or_default();
        for found in now.iter() {
            let agent = &found.agent;
            let mut about = vec![whose(found.source).to_string()];
            about.extend(stands(found.standing).map(str::to_string));
            about.push(self.answers_on(agent));
            let line = format!("{:<wide$}  {}", agent.name, make_safe(&agent.description));
            self.output.write_line(&line)?;
            let line = format!("{:<wide$}  {}", "", about.join(" · "));
            self.output.write_line(&line)?;
        }
        if now.iter().next().is_none() {
            let program = program_name();
            self.output.status(&format!(
                "There are no agents here. `{program} agent new NAME` makes one."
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
        let found = self.find(name).await?;
        if self.output.mode() == OutputMode::Json {
            self.output.write_json(&self.told(&found))?;
            return Ok(());
        }
        // The file goes to standard output as it is, to be piped, and what
        // there is to say of it does not.
        let path = make_safe(&tilde(&found.shown.path));
        let mut about = vec![path, whose(found.source).to_string()];
        about.extend(stands(found.standing).map(str::to_string));
        self.output.status(&about.join(" · "))?;
        let answers = self.answers_on(&found.agent);
        self.output.status(&format!("Answers on: {answers}"))?;
        let tools = tools_of(&found.agent);
        self.output.status(&format!("May use: {tools}"))?;
        self.say_what_is_amiss(&found.agent)?;
        self.output.write_line(make_safe(&found.text).trim_end())?;
        Ok(())
    }

    /// What somebody who made or reads this agent would not expect of it.
    fn say_what_is_amiss(&self, agent: &AgentFile) -> Result<(), CliError> {
        if !agent.unknown.is_empty() {
            let unknown = make_safe(&agent.unknown.join(", "));
            self.output
                .status(&format!("These settings have no effect: {unknown}"))?;
        }
        if let Some(others) = not_built_in(agent) {
            self.output.status(&others)?;
        }
        if let Some(trouble) = self.trouble(agent) {
            self.output
                .status(&format!("No chat can use it: {trouble}."))?;
        }
        Ok(())
    }

    async fn save(&self, to: SaveAgentTo, text: String) -> Result<(), CliError> {
        let found = self.saved(to, text).await?.map_err(|why| refused(&why))?;
        self.say_saved(&found).await
    }

    async fn saved(
        &self,
        to: SaveAgentTo,
        text: String,
    ) -> Result<Result<FoundAgent, AgentChangeError>, CliError> {
        Ok(self.desk.ask(SaveAgent { to, text }).await?.result)
    }

    async fn say_saved(&self, found: &FoundAgent) -> Result<(), CliError> {
        if self.output.mode() == OutputMode::Json {
            self.output.write_json(&self.told(found))?;
            return Ok(());
        }
        let name = &found.agent.name;
        let path = make_safe(&tilde(&found.shown.path));
        self.output.status(&format!("Saved {name} in {path}."))?;
        self.say_what_is_amiss(&found.agent)?;
        let now = self.desk.look().await?;
        for problem in now.problems() {
            let WhyNoAgent::NameTaken { by } = &problem.why else {
                continue;
            };
            let (hidden, by) = (&problem.path, by);
            if *hidden == found.shown.path || *by == found.shown.path {
                self.output.status(&format!(
                    "Two have this name. {} is used here, and {} is not.",
                    make_safe(&tilde(by)),
                    make_safe(&tilde(hidden))
                ))?;
            }
        }
        if found.standing.asks() {
            self.output.status(&format!(
                "It still waits for your yes: `{} chat --agent {name}` shows it and asks.",
                program_name()
            ))?;
        }
        Ok(())
    }

    /// Has the person change `text` in their editor, and saves it. What they
    /// wrote is kept when it can't be saved.
    async fn in_editor(
        &self,
        to: SaveAgentTo,
        name: &str,
        text: &str,
        needs: &str,
    ) -> Result<(), CliError> {
        let editor = editor().filter(|_| std::io::stdin().is_terminal());
        let editor = editor.ok_or_else(|| {
            CliError::request(format!(
                "{needs}. With VISUAL or EDITOR set, this opens your editor at a terminal"
            ))
        })?;
        // Goes with the folder, unless there is something to keep in it.
        let folder = drafts()?;
        // A broken file is found by the end of its path, so what was typed
        // for a name can be a path, and even that of the file itself.
        let file = draft_of(name);
        let path = folder.path().join(&file);
        std::fs::write(&path, text)?;
        let is_done = edit(editor, path.clone()).await?;
        let now = std::fs::read_to_string(&path)?;
        let is_same = now == text;
        if !is_done && is_same {
            return Err(CliError::request("the editor failed. Nothing was saved"));
        }
        if is_same {
            self.output.status("Nothing was changed.")?;
            return Ok(());
        }
        let why = if is_done {
            match self.saved(to, now).await {
                Ok(Ok(found)) => return self.say_saved(&found).await,
                Ok(Err(why)) => refused(&why).to_string(),
                Err(why) => why.to_string(),
            }
        } else {
            // An editor's way to say no, as `:cq` is in Vim.
            "nothing was saved, because the editor ended with an error".to_string()
        };
        let kept = folder.keep().join(&file);
        Err(CliError::request(format!(
            "{why}. What you wrote is in {}",
            kept.display()
        )))
    }

    async fn remove(&self, name: &str, force: bool) -> Result<(), CliError> {
        let found = self.find(name).await?;
        let path = make_safe(&tilde(&found.shown.path));
        if !force {
            return Err(CliError::request(format!(
                "refusing to delete the agent '{name}' without --force; pass --force to delete \
                 {path}"
            )));
        }
        let shown = found.shown.clone();
        let removed = self.desk.ask(RemoveAgent { shown }).await?.result;
        removed.map_err(|why| {
            let why = make_safe(&why.to_string());
            CliError::request(format!("nothing was deleted: {why}"))
        })?;
        if self.output.mode() == OutputMode::Json {
            self.output
                .write_json(&serde_json::json!({ "removed": name }))?;
        } else {
            self.output.status(&format!("Deleted {path}."))?;
        }
        Ok(())
    }
}

fn written(agent: &AgentFile) -> Result<String, CliError> {
    let text = agent.to_text();
    text.map_err(|error| CliError::request(error.to_string()))
}

fn refused(why: &AgentChangeError) -> CliError {
    CliError::request(format!(
        "nothing was saved: {}",
        make_safe(&why.to_string())
    ))
}

/// A folder for what the person writes in their editor. What is kept of it
/// has to be there after a restart, which clears the folder for temporary
/// files on many systems.
fn drafts() -> std::io::Result<tempfile::TempDir> {
    let mut named = tempfile::Builder::new();
    named.prefix("agent-");
    let Some(data) = dirs::data_dir() else {
        return named.tempdir();
    };
    let drafts = data.join("acton-ai").join("drafts");
    crate::owner_only::create_dir_all(&drafts)?;
    named.tempdir_in(drafts)
}

/// The name of the file in the drafts for what was typed as an agent's name,
/// which can be a path.
fn draft_of(name: &str) -> String {
    let last = std::path::Path::new(name).file_name();
    let last = last.map_or("agent".into(), std::ffi::OsStr::to_string_lossy);
    format!("{last}.md")
}

/// The person's editor, as they name it for every program.
fn editor() -> Option<String> {
    let named = |variable| std::env::var(variable).ok();
    let mut named = ["VISUAL", "EDITOR"].into_iter().filter_map(named);
    named.find(|editor| !editor.trim().is_empty())
}

/// Opens `file` in `editor` and waits for it to be closed. Returns whether
/// it went well.
async fn edit(editor: String, file: PathBuf) -> Result<bool, CliError> {
    // It can come with options, as in `code --wait`.
    let mut words = editor.split_whitespace();
    let program = words.next().unwrap_or_default().to_string();
    let mut command = tokio::process::Command::new(&program);
    command.args(words).arg(file);
    let status = command.status().await;
    let status = status.map_err(|error| {
        CliError::request(format!("the editor '{program}' did not start: {error}"))
    })?;
    Ok(status.success())
}
