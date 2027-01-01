//! The tasks of a project, as the commands use them.
//!
//! What a task is and what may be done with it is the library's to know, in
//! the [`ProjectWork`]. Here is how a command gives it what it needs: the
//! configuration, the places that every application of the person shares, and
//! what the tools of an agent are kept out of.

use std::path::PathBuf;
use std::time::Duration;

use acton_reactive::prelude::*;

use super::agents::AgentDesk;
use super::chat_ui::AgentsDesk;
use super::error::CliError;
use super::projects::ProjectDesk;
use super::runtime::CliRuntime;
use super::trust::{Trust, TrustArgs};
use super::typed::ChatTyped;
use super::{first_run, own_files, ConfigSource};
use crate::accounting::Allowance;
use crate::config::{ActonAIConfig, CliFileConfig};
use crate::facade::ActonAIBuilder;
use crate::memory::FactStoreConfig;
use crate::projects::work::{
    chats_of, default_place, LeaveProject, LookAtTasks, ProjectView, ProjectWork, TaskRuns,
    WorkConfig,
};
use crate::projects::FoundProject;
use crate::safe_defaults::SafeStart;
use crate::worktrees::WorktreesConfig;

/// How long a task's step gets. Git can take minutes in a large repository,
/// and a merge waits for the ones before it.
const STEP_REPLY: Duration = Duration::from_secs(30 * 60);
/// How long the agents get to let go as the command ends.
const LEAVES_WITHIN: Duration = Duration::from_secs(60);

/// Who can answer what a task asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Answers {
    /// Nobody, so a call that would have to be asked about is refused.
    Nobody,
    /// A person, in the task's chat.
    ThePerson,
}

/// A project's tasks, for one run of a command.
pub(crate) struct TaskDesk {
    runtime: CliRuntime,
    /// What the configuration says of the command line.
    pub(crate) defaults: CliFileConfig,
    work: ActorHandle,
    projects: ProjectDesk,
    pub(crate) project: FoundProject,
    /// The folder that the person is in.
    pub(crate) here: PathBuf,
}

impl TaskDesk {
    /// Opens the project `named`, or the one about the folder that the
    /// command runs in. No task begins.
    ///
    /// # Errors
    ///
    /// When there is no such project, and when nothing can be launched with
    /// the configuration.
    pub(crate) async fn open(
        source: ConfigSource<'_>,
        provider: Option<&str>,
        trust: &TrustArgs,
        named: Option<&str>,
        answers: Answers,
    ) -> Result<Self, CliError> {
        let explicit = source.explicit;
        let approval = trust.approval;
        let (mut config, _, _) = CliRuntime::load_config(source)?;
        let mut trust = Trust::resolve(trust, config.cli.as_ref(), answers == Answers::ThePerson)?;
        if config.providers.is_empty() {
            first_run::provider_from_environment(&mut config)?;
        }
        if let Some(provider) = provider {
            config.default_provider = Some(provider.to_string());
        }
        if approval.is_some() {
            let cli = config.cli.get_or_insert_with(CliFileConfig::default);
            cli.approval = approval;
        }
        config
            .defaults
            .get_or_insert_with(Default::default)
            .date_in_prompt
            .get_or_insert(true);
        let uses_agents_md = std::mem::replace(&mut trust.agents_md, false);
        let instructions = uses_agents_md.then_some(answers);
        let defaults = config.cli.clone().unwrap_or_default();
        // The agents have runtimes of their own, with the tools. This one
        // has the project's actor and answers nothing, so it needs no
        // server, asks no provider how large its models' windows are, and
        // nobody has to be signed in to merge.
        let mut own = config.clone();
        own.mcp_servers.clear();
        let trust = trust.adjustable();
        let runtime = CliRuntime::from_config_with(own, explicit, None, &[], &trust, |builder| {
            builder.without_context_window()
        })
        .await?;
        let how = (answers, instructions);
        let opened = Self::over(&runtime, config, explicit, &trust, how, named).await;
        match opened {
            Ok((work, projects, project)) => Ok(Self {
                runtime,
                defaults,
                work,
                projects,
                project,
                here: trust.workspace.clone(),
            }),
            Err(why) => {
                runtime.shutdown().await?;
                Err(why)
            }
        }
    }

    async fn over(
        runtime: &CliRuntime,
        config: ActonAIConfig,
        explicit: Option<&PathBuf>,
        trust: &Trust,
        (answers, instructions): (Answers, Option<Answers>),
        named: Option<&str>,
    ) -> Result<(ActorHandle, ProjectDesk, FoundProject), CliError> {
        let mut actors = runtime.ai.runtime().clone();
        let projects = ProjectDesk::open(&mut actors).await?;
        let project = projects.chosen(named, &trust.workspace).await?;
        let nowhere = || CliError::configuration("there is no data folder to keep tasks in");
        let tasks = default_place().ok_or_else(nowhere)?;
        let worktrees = WorktreesConfig::default_place().ok_or_else(nowhere)?;
        crate::owner_only::create_dir_all(&tasks)?;
        let chats = chats_of(&tasks).to_string_lossy().into_owned();
        let time = runtime.ai.time_source().clone();
        let store = super::chat_session::start_store(&mut actors, time, &chats).await?;

        let home = dirs::home_dir().unwrap_or_default();
        let folders = project.project.folders_at(&home);
        let folder = folders.first().unwrap_or(&trust.workspace);
        let agents = AgentDesk::open(&mut actors, folder).await;

        let facts = FactStoreConfig::shared(&config, explicit.map(PathBuf::as_path));
        let closed = own_files::of(runtime.session_database(), facts.file());
        let settings = explicit.cloned();
        let adds = adding(&config)?;
        let how = WorkConfig::new(
            &runtime.ai,
            config,
            &store,
            agents.keeper(),
            tasks,
            worktrees,
        )
        .home(home)
        .starting(move |start| {
            // The command does what `approval = "auto"` says.
            let start = start.follow_auto();
            let start = closed.iter().fold(start, SafeStart::own_files);
            settings.iter().fold(start, SafeStart::settings_file)
        })
        .adding(adds);
        // Without a place for the answers, no command checks any work.
        let how = match crate::agreements::shared_file() {
            Some(kept) => how.agreed_in(kept),
            None => how,
        };
        let how = match answers {
            Answers::Nobody => how.unattended(),
            Answers::ThePerson => how,
        };
        // A person is asked about the files of the project. Without a place
        // for the answers there is nobody to ask, and they are left out.
        let how = match (instructions, crate::agreements::shared_file()) {
            (Some(Answers::Nobody), _) => how.instructions_unasked(),
            (Some(Answers::ThePerson), Some(kept)) => {
                how.instructions(AgentsDesk::config(&mut actors, kept).await)
            }
            _ => how,
        };
        let work = ProjectWork::start(&how, &project).await;
        Ok((work, projects, project))
    }

    /// Asks the project's actor one thing.
    pub(crate) async fn ask<M>(&self, request: M) -> Result<M::Response, CliError>
    where
        M: Request + ActonMessage + 'static,
    {
        let answer = self.work.ask_with_timeout(request, STEP_REPLY).await;
        answer.map_err(|error| CliError::request(format!("the tasks did not answer: {error}")))
    }

    /// Whether the commands of agents run in a sandbox.
    pub(crate) fn is_sandboxed(&self) -> bool {
        self.runtime.ai.sandbox_config().is_some()
    }

    /// Who has the tasks.
    pub(crate) const fn work(&self) -> &ActorHandle {
        &self.work
    }

    /// Who keeps what the person types in the chat that `runs`, and what they
    /// typed there before.
    pub(crate) async fn typed(
        &self,
        chat: &str,
        runs: &TaskRuns,
    ) -> Option<(ChatTyped, Vec<String>)> {
        let rows = runs.session.view().rows;
        ChatTyped::open(&self.runtime, runs.conversation.id(), chat, None, &rows).await
    }

    /// The project as its file is now, which may have changed since a chat
    /// was opened. Whoever works on its tasks hears of that too. One whose
    /// file is gone stays as it was.
    pub(crate) async fn project_now(&self) -> Result<FoundProject, CliError> {
        let now = self.projects.look().await?;
        let same = now.get(&self.project.key).cloned();
        Ok(same.unwrap_or_else(|| self.project.clone()))
    }

    /// The project and its tasks as their files are now.
    pub(crate) async fn look(&self) -> Result<ProjectView, CliError> {
        let looked = self.ask(LookAtTasks).await?.result;
        looked.map_err(|why| CliError::request(why.to_string()))
    }

    /// Has all of the project's tasks together use `most` from now on, and
    /// says what the project says then. A limit that isn't named stays as it
    /// is.
    ///
    /// # Errors
    ///
    /// When there is no such project any more, and when its file can't be
    /// written.
    pub(crate) async fn limit(&self, most: Allowance) -> Result<FoundProject, CliError> {
        let found = self.projects.find(&self.project.key).await?;
        let mut changed = found.project.clone();
        changed.budget.microusd = most.microusd.or(changed.budget.microusd);
        changed.budget.tokens = most.tokens.or(changed.budget.tokens);
        self.projects.change(found, &changed).await
    }

    /// Lets go of every task and ends the actors.
    pub(crate) async fn close(self) -> Result<(), CliError> {
        let left = self.work.ask_with_timeout(LeaveProject, LEAVES_WITHIN);
        if let Err(error) = left.await {
            tracing::warn!(%error, "a task may still be open");
        }
        self.runtime.shutdown().await
    }
}

/// What the runtime of each task gets besides the configuration.
#[cfg(any(feature = "tls-ring", feature = "fips"))]
fn adding(
    config: &ActonAIConfig,
) -> Result<impl Fn(ActonAIBuilder) -> ActonAIBuilder + Send + Sync + 'static, CliError> {
    let mut providers = config.providers.values();
    let has_a_plan = providers.any(|one| one.provider_type.eq_ignore_ascii_case("chatgpt"));
    let app = has_a_plan.then(super::chatgpt_app).transpose()?;
    Ok(move |builder: ActonAIBuilder| match &app {
        Some(app) => builder.chatgpt(app.clone()),
        None => builder,
    })
}

#[cfg(not(any(feature = "tls-ring", feature = "fips")))]
fn adding(
    _config: &ActonAIConfig,
) -> Result<impl Fn(ActonAIBuilder) -> ActonAIBuilder + Send + Sync + 'static, CliError> {
    Ok(|builder: ActonAIBuilder| builder)
}
