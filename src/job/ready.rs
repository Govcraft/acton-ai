//! A job that is set up: its rules settled and its runtime started.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use acton_reactive::prelude::*;
use mti::prelude::*;

use super::error::{JobError, JobErrorKind};
use super::input::JobInput;
use super::once::{self, Moment, Once, Standing};
use super::rules::Rules;
use super::setup::{Adds, JobSetup};
use super::{JobFacts, JobFinished};
use crate::approval::desk::Approvals;
use crate::audit::ContextSource;
use crate::config::{ActonAIConfig, ApprovalMode};
use crate::error::ActonAIError;
use crate::facade::{ActonAI, ActonAIBuilder};
use crate::instructions::{AgentInstructions, InForce, LeftOutInstructions};
use crate::introspection::AdmissionState;
use crate::known_files::ReadsFirst;
use crate::llm::outages::ShareOutages;
use crate::memory::{
    FactStore, FactStoreConfig, MemoryTold, ProjectMemory, ProjectMemoryConfig, WhatWasTold,
};
use crate::messages::{Content, Message};
use crate::project::Project;
use crate::prompt::PromptBuilder;
use crate::record::meta::{ConfigMeta, Platform, ProviderMeta, RunMeta, Settings};
use crate::record::writer::{Files, LiveSecrets, Recording};
use crate::record::MemoryUse;
use crate::safe_defaults::SafeStart;
use crate::types::TurnId;
use runtime::sync::CancellationToken;

/// What was decided for a job before its runtime is launched. A job that is
/// started once more goes by the same, whatever has become of the files it
/// was read from.
struct Settled {
    rules: Rules,
    /// What the runtime is launched from.
    config: ActonAIConfig,
    /// The same with the credentials removed.
    effective: ActonAIConfig,
    read_from: Option<PathBuf>,
    /// That file, when it was named and is therefore closed to the tools.
    named_file: Option<PathBuf>,
    follows_auto: bool,
    /// The approval mode somebody wrote down, where one counts.
    named_mode: Option<ApprovalMode>,
    /// What happens to a call nobody approved in writing.
    approval: ApprovalMode,
    /// What the model is given of instruction files.
    instructions: InForce,
    /// The files that are there and could not be used.
    left_out: Vec<LeftOutInstructions>,
    stand_ins: bool,
    /// Whose failures of a provider the job counts with its own.
    outages: Option<ShareOutages>,
    own_files: Vec<PathBuf>,
    sign_ins: Vec<PathBuf>,
    adds: Option<Arc<Adds>>,
    command: &'static str,
}

/// A job, ready to be given input.
///
/// Everything that is the same for every input is decided once, when this
/// is made: the provider, the tools and what approves them, the system
/// prompt, the sampling settings and the shape of the answer. Nothing in it
/// changes afterwards, so the runs of a job share it.
pub(crate) struct Ready {
    /// The runtime the job runs on.
    pub(crate) ai: ActonAI,
    settled: Arc<Settled>,
    workspace: PathBuf,
    memory: Option<MemoryTold>,
    /// The runtimes the job was started beside: the one it counts on, and
    /// the one that stands beside itself.
    beside: Vec<ActonAI>,
}

impl fmt::Debug for Ready {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ready")
            .field("job", &self.settled.rules.name)
            .field("workspace", &self.workspace)
            .finish_non_exhaustive()
    }
}

impl Settled {
    /// Reads what `setup` names and decides what the job goes by in
    /// `workspace`.
    async fn of(
        setup: JobSetup,
        workspace: &Path,
        beside: Option<&ActonAI>,
    ) -> Result<Self, JobError> {
        let JobSetup {
            mut config,
            name,
            folder,
            read_from,
            named_file,
            over,
            follows_auto,
            approval,
            date,
            instructions,
            stand_ins,
            outages,
            own_files,
            sign_ins,
            adds,
            command,
            ..
        } = setup;
        let rules = Rules::settle(&mut config, &folder, &name, over, date).await?;
        if let Some(other) = beside {
            stand_beside(&mut config, other);
        }
        let effective = crate::config::scrub::scrub_secrets(config.clone().expanded());
        let cli = config.cli.clone().unwrap_or_default();
        let (instructions, left_out) = match instructions {
            Some(agreed) => (agreed, Vec::new()),
            None if cli.agents_md.unwrap_or(true) => instructions_in(workspace),
            None => Default::default(),
        };
        // Nobody is there to say yes. A mode of `auto` stands for a yes to
        // everything, and counts only where the program follows it.
        let named_mode = approval
            .or(cli.approval)
            .filter(|mode| follows_auto || *mode != ApprovalMode::Auto);
        Ok(Self {
            rules,
            config,
            effective,
            read_from,
            named_file,
            follows_auto,
            named_mode,
            approval: named_mode.unwrap_or(ApprovalMode::Deny),
            instructions,
            left_out,
            stand_ins,
            outages,
            own_files,
            sign_ins,
            adds,
            command,
        })
    }

    /// The runtime of the job, to be launched with its tools in `workspace`,
    /// on the books of `beside` when there is one.
    fn builder_in(
        &self,
        workspace: &Path,
        beside: Option<&ActonAI>,
    ) -> Result<ActonAIBuilder, JobError> {
        let (rules, mode) = (&self.rules, self.approval);
        let mut config = self.config.clone();
        if let Some(other) = beside {
            stand_beside(&mut config, other);
        }
        let policy = config.tool_policy.as_ref();
        let listed = policy.is_some_and(|policy| policy.allow.is_some());
        // A job that lists its tools is offered those and no others, so
        // each of them was approved in writing.
        let settled = mode == ApprovalMode::Auto || listed || rules.tools.is_some();
        let approvals = Approvals::unless_settled(self.named_mode, mode, settled);
        let mut start = SafeStart::new(workspace).unattended();
        if self.follows_auto {
            start = start.follow_auto();
        }
        start = match &approvals {
            Some(approvals) => start.ask_through(approvals),
            None => start.approve_everything(),
        };
        if let Some(names) = &rules.tools {
            start = start.builtin_tools(names);
        }
        for path in &self.own_files {
            start = start.own_files(path);
        }
        for path in &self.sign_ins {
            start = start.sign_in(path);
        }
        if let Some(file) = &self.named_file {
            start = start.settings_file(file);
        }

        let mut builder = ActonAI::builder().app_name("acton-ai");
        if let Some(adds) = &self.adds {
            builder = adds(builder);
        }
        builder = builder
            .safe_start(config, start)?
            .sampling_stays()
            // A job is what it was started as: its runs go by one set of
            // rules, whatever happens to the file.
            .follow_config_file(false);
        if let Some(most) = rules.rounds_unless_set {
            builder = builder.tool_rounds_unless_set(most);
        }
        if !self.stand_ins {
            builder = builder.no_stand_ins();
        }
        if let Some(file) = &self.named_file {
            builder = builder.config_file(file.clone());
        }
        if let Some(share) = &self.outages {
            builder = builder.sharing_outages(share.clone());
        }
        if let Some(provider) = &rules.provider {
            builder = builder.default_provider(provider);
        }
        if let Some(other) = beside {
            builder = on_the_books_of(builder, other, &rules.name);
        }
        Ok(builder)
    }
}

impl Ready {
    /// Settles the job's rules and launches the runtime it needs, on the
    /// books of `beside` when there is one. A start that fails leaves no
    /// runtime behind.
    pub(crate) async fn start(setup: JobSetup, beside: Option<ActonAI>) -> Result<Self, JobError> {
        let workspace = folder_at(&setup.workspace).await?;
        let facts_of = match &setup.facts_of {
            Some(folder) => folder_at(folder).await?,
            None => workspace.clone(),
        };
        let facts = setup.facts;
        let settled = Settled::of(setup, &workspace, beside.as_ref()).await?;
        let file = settled.named_file.as_deref();
        let fact_store = facts.then(|| FactStoreConfig::shared(&settled.config, file));
        let builder = settled.builder_in(&workspace, beside.as_ref())?;
        let mut ready = Self {
            ai: builder.launch().await?,
            settled: Arc::new(settled),
            workspace,
            memory: None,
            beside: beside.into_iter().collect(),
        };
        match ready.check(fact_store.as_ref(), &facts_of).await {
            Ok(memory) => {
                ready.memory = memory;
                Ok(ready)
            }
            Err(error) => Err(ready.not_started(error).await),
        }
    }

    /// The same job once more, beside this one, with its tools in
    /// `workspace`. Its rules, its instructions and the facts it is told are
    /// those of this one: nothing is read again.
    pub(super) async fn once_more_in(&self, workspace: &Path) -> Result<Self, JobError> {
        let workspace = folder_at(workspace).await?;
        let mut builder = self.settled.builder_in(&workspace, Some(&self.ai))?;
        if let Some(outages) = self.ai.inner.outages.clone() {
            builder = builder.sharing_outages(ShareOutages::With(outages));
        }
        // What there is to say was said when this one was launched.
        let builder = builder.launch_reporter(|event| tracing::debug!(?event, "launched again"));
        let ready = Self {
            ai: builder.launch().await?,
            settled: Arc::clone(&self.settled),
            workspace,
            memory: self.memory.clone(),
            beside: self.beside.iter().chain([&self.ai]).cloned().collect(),
        };
        match ready.check(None, &ready.workspace).await {
            Ok(_no_facts) => Ok(ready),
            Err(error) => Err(ready.not_started(error).await),
        }
    }

    /// What the job is called.
    pub(super) fn name(&self) -> &str {
        &self.settled.rules.name
    }

    /// Stops the runtime after `error` kept the job from starting. That is
    /// the failure to report, whatever becomes of the runtime.
    async fn not_started(self, error: JobError) -> JobError {
        if let Err(error) = self.ai.shutdown().await {
            tracing::debug!(%error, "the runtime of a job that did not start");
        }
        error
    }

    /// Looks, before any input is taken, for what would fail every run, and
    /// reads the facts the job is told.
    async fn check(
        &self,
        facts: Option<&FactStoreConfig>,
        facts_of: &Path,
    ) -> Result<Option<MemoryTold>, JobError> {
        let provider = self.provider();
        // Nothing here opens a browser, and nobody is there to finish a
        // sign-in.
        #[cfg(any(feature = "tls-ring", feature = "fips"))]
        if self.ai.uses_chatgpt_plan(provider) {
            if let Some(why) = self.ai.plan_unavailable().await {
                return Err(JobErrorKind::SignInRequired {
                    provider: provider.to_string(),
                    why: why.to_string(),
                }
                .into());
            }
        }
        // Skill and MCP tool names are only known after discovery. A name
        // nobody provides must never silently change the job's tool set.
        if let Some(names) = &self.settled.rules.tools {
            let available = self.ai.injected_tool_names();
            if let Some(name) = names.iter().find(|&name| !available.contains(name)) {
                return Err(JobErrorKind::UnknownTool { name: name.clone() }.into());
            }
        }
        self.ai
            .check_sampling(provider, &self.settled.rules.sampling)?;
        match facts {
            Some(facts) => self.told(facts, facts_of).await.map(Some),
            None => Ok(None),
        }
    }

    /// Reads what earlier chats saved about the project `folder` is in. The
    /// store is needed for that one question and stopped after it.
    async fn told(&self, facts: &FactStoreConfig, folder: &Path) -> Result<MemoryTold, JobError> {
        let failed = |why: &dyn fmt::Display| {
            JobError::from(JobErrorKind::FactsNotRead {
                why: why.to_string(),
            })
        };
        let mut runtime = self.ai.runtime().clone();
        let secrets = self.ai.secret_source();
        let time = self.ai.time_source().clone();
        let store = FactStore::start_with_time_source(&mut runtime, facts, secrets, time)
            .await
            .map_err(|error| failed(&error))?;
        let project = Project::containing(folder);
        let config = ProjectMemoryConfig::new(store.clone(), project.key())
            .within(self.ai.context_window_for(self.provider()))
            .read_only();
        let told = match ProjectMemory::start(&mut runtime, config).await {
            Ok(memory) => {
                let told = memory.ask(WhatWasTold).await;
                // It has said all the job asks of it. Should it not stop
                // now, it stops with the runtime.
                let _stopped = memory.stop().await;
                told.map_err(|error| failed(&error))
            }
            Err(error) => Err(failed(&error)),
        };
        let stopped = store.stop().await;
        let told = told?;
        stopped.map_err(|error| failed(&format!("the fact store did not stop: {error}")))?;
        Ok(told)
    }

    /// The provider the job asks.
    pub(crate) fn provider(&self) -> &str {
        self.settled
            .rules
            .provider
            .as_deref()
            .unwrap_or_else(|| self.ai.default_provider_name())
    }

    /// What the provider is, for a record.
    pub(crate) fn provider_meta(&self) -> ProviderMeta {
        ProviderMeta::from_config(&self.ai, &self.settled.effective, self.provider())
    }

    /// The most tokens an answer of its provider may have, where the
    /// configuration or the job says.
    pub(crate) fn answer_limit(&self) -> Option<u32> {
        self.settled
            .effective
            .providers
            .get(self.provider())?
            .max_tokens
    }

    /// Every tool a run of this job is offered.
    pub(crate) fn tool_names(&self) -> Vec<String> {
        let mut names = self.ai.injected_tool_names();
        if let Some(only) = &self.settled.rules.tools {
            names.retain(|name| only.contains(name));
        }
        names
    }

    /// What was settled at the start, for whoever shows it.
    pub(super) fn facts(&self) -> JobFacts {
        let provider = self.provider();
        JobFacts {
            job: self.settled.rules.name.clone(),
            provider: provider.to_string(),
            model: self.ai.provider_model(provider),
            sampling: self.settled.rules.sampling.clone(),
            tools: self.tool_names(),
            live_tools: self
                .settled
                .rules
                .names_live
                .iter()
                .map(ToString::to_string)
                .collect(),
            workspace: self.workspace.clone(),
            approval: self.settled.approval,
            instruction_files: self.context_sources(),
            instructions_left_out: self.settled.left_out.clone(),
            memory: self.memory.as_ref().map(MemoryUse::of),
            audit: self
                .ai
                .audit_config()
                .map(|audit| audit.path().to_path_buf()),
            safeguards: self.ai.safeguards(),
        }
    }

    fn context_sources(&self) -> Vec<ContextSource> {
        self.settled.instructions.sources.clone()
    }

    /// The system prompt the model is sent, but for the date: the job's,
    /// then the instruction files, then the project's facts.
    pub(crate) fn system_prompt(&self) -> String {
        let instructed = self
            .settled
            .instructions
            .after(&self.settled.rules.system_prompt);
        match &self.memory {
            Some(memory) => memory.after(&instructed),
            None => instructed,
        }
    }

    /// The message `input` becomes.
    pub(crate) fn message(&self, input: &JobInput) -> Result<Content, JobError> {
        let text = self
            .settled
            .rules
            .message(input.text.as_deref(), &input.params);
        match text {
            Some(text) => Ok(input.content(&text)),
            None => Err(JobErrorKind::NoInput.into()),
        }
    }

    /// The one request `message` makes, set up as the job asks.
    fn prompt(&self, input: &JobInput, message: Content) -> PromptBuilder {
        let mut prompt = self
            .ai
            .prompt(message.clone())
            .context_sources(self.context_sources())
            .system(self.system_prompt());
        if !self.settled.rules.sampling.is_empty() {
            prompt = prompt.sampling(self.settled.rules.sampling.clone());
        }
        if let Some(names) = &self.settled.rules.tools {
            let names: Vec<&str> = names.iter().map(String::as_str).collect();
            prompt = prompt.only_tools(&names);
        }
        if let Some(most) = self.settled.rules.max_rounds {
            prompt = prompt.max_tool_rounds(most);
        }
        if input.trial_of().is_some() {
            prompt = prompt.wait_for_room();
        }
        if self.settled.rules.reads_first {
            prompt = match input.known.clone() {
                Some(known) => prompt.reads_first(ReadsFirst::as_before(known)),
                None => prompt.read_before_replacing(),
            };
        }
        if !input.said_before.is_empty() {
            let said = input.said_before.iter().cloned();
            prompt = prompt.messages(said.chain([Message::user(message)]));
        }
        prompt
    }

    /// Whether a run may begin now. One that has a runtime of its own would
    /// otherwise start while the runtime it stands beside is told to take
    /// no more.
    pub(super) fn admits(&self) -> Result<(), JobError> {
        for other in &self.beside {
            if other.is_shutdown() {
                return Err(JobErrorKind::Stopping.into());
            }
            match other.admission_state() {
                AdmissionState::Running => {}
                state => return Err(ActonAIError::turns_not_admitted(state).into()),
            }
        }
        Ok(())
    }

    /// Makes one run, from its message to its finished record. What the
    /// model does goes to `report_to` as it happens.
    pub(super) async fn run(
        &self,
        run: TurnId,
        input: &JobInput,
        message: Content,
        report_to: Option<&ActorHandle>,
        stop: CancellationToken,
    ) -> JobFinished {
        let started = tokio::time::Instant::now();
        let files = Files {
            record: input.record.clone(),
            trajectory: input.trajectory.clone(),
            secrets: self.ai.secrets().await.to_vec(),
            live: LiveSecrets::of(&self.ai),
        };
        let mut prompt = self.prompt(input, message);
        if let Some(front_end) = report_to {
            prompt = prompt.report_to(front_end);
        }
        let once = Once {
            ai: &self.ai,
            prompt,
            answer: self.settled.rules.answer.clone(),
            recording: Some(Recording::start(&self.ai, run.clone(), files).await),
            stop,
        };
        let ended = once::run(once, |moment| self.described(input, moment)).await;
        let had_history = !input.said_before.is_empty();
        JobFinished::of(run, ended, had_history, started.elapsed())
    }

    /// What the record says about one run of this job: how it stands, and
    /// the provider, settings and configuration it ran under.
    fn described<'a>(&'a self, input: &'a JobInput, moment: Moment<'_>) -> RunMeta<'a> {
        let Standing {
            status,
            error,
            stop_reason,
            answer,
        } = moment.standing;
        RunMeta {
            id: moment.id.to_string(),
            acton_ai_version: env!("CARGO_PKG_VERSION"),
            command: self.settled.command,
            job: &self.settled.rules.name,
            session: None,
            agent: None,
            status,
            error,
            stop_reason,
            answer,
            provider: self.provider_meta(),
            settings: Settings {
                max_tool_rounds: moment.max_tool_rounds,
                workspace: self.workspace.clone(),
                approval: self.settled.approval,
                sandbox: self.ai.sandbox_config().is_some(),
                instruction_files: self.context_sources(),
                memory: self.memory.as_ref().map(MemoryUse::of),
                tool_history: None,
            },
            input: input.for_the_record(),
            eval: input.trial_of(),
            config: ConfigMeta {
                // Absolute, so the record still says which file after it
                // has been moved.
                file: self
                    .settled
                    .read_from
                    .as_ref()
                    .map(|path| std::path::absolute(path).unwrap_or_else(|_| path.clone())),
                effective: self.settled.effective.clone(),
            },
            platform: Platform::current(),
        }
    }
}

/// The folder at `path`, by where it really is.
pub(crate) async fn folder_at(path: &Path) -> Result<PathBuf, JobError> {
    let unusable = |why: String| {
        JobError::from(JobErrorKind::NoWorkspace {
            path: path.to_path_buf(),
            why,
        })
    };
    let folder = tokio::fs::canonicalize(path)
        .await
        .map_err(|error| unusable(error.to_string()))?;
    let about = tokio::fs::metadata(&folder).await;
    match about {
        Ok(about) if about.is_dir() => Ok(folder),
        Ok(_) => Err(unusable("it is not a folder".to_string())),
        Err(error) => Err(unusable(error.to_string())),
    }
}

/// The `AGENTS.md` files that apply to `workspace`. One that cannot be used
/// is kept with its reason and stops nothing: it is advice to the model.
fn instructions_in(workspace: &Path) -> (InForce, Vec<LeftOutInstructions>) {
    match AgentInstructions::discover(workspace) {
        Ok(found) => (InForce::of(&found), found.left_out().to_vec()),
        Err(error) => {
            tracing::warn!("skipping AGENTS.md instructions: {error}");
            Default::default()
        }
    }
}

/// Takes out of `config` what a runtime cannot have beside `other`: what
/// one process has only once, and what `other` does for both.
fn stand_beside(config: &mut ActonAIConfig, other: &ActonAI) {
    config.introspection = None;
    config.telemetry = None;
    // `other` would find the job's turns among its own and take them up
    // again without the job's rules.
    config.checkpoint = None;
    if other.audit_config().is_some() {
        config.audit = None;
    }
    config.priced_as_in(other);
}

/// Has the runtime of the job `name` count on `other`'s books.
fn on_the_books_of(mut builder: ActonAIBuilder, other: &ActonAI, name: &str) -> ActonAIBuilder {
    builder = builder
        .spend_on(other)
        .with_prices_of(other)
        .paced_with(other);
    #[cfg(any(feature = "tls-ring", feature = "fips"))]
    if let Some(chatgpt) = other.chatgpt() {
        builder = builder.chatgpt_service(chatgpt.clone());
    }
    #[cfg(feature = "otel")]
    if other.inner.telemetry.is_some() {
        builder = builder.telemetry_from_globals();
    }
    if let Some(trail) = other.audit_config() {
        builder = builder.audit(trail.moved_to(own_trail(trail.path(), name)));
    }
    builder
}

/// Where the calls of the job `name` are audited, beside a runtime whose
/// `trail` has that runtime for its one writer.
fn own_trail(trail: &Path, name: &str) -> PathBuf {
    let stem = trail.file_stem().unwrap_or_default().to_string_lossy();
    let name: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let id = "job".create_type_id::<V7>();
    trail.with_file_name(format!("{stem}-{name}-{id}.jsonl"))
}
