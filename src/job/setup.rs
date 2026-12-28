//! What a program says about a job it starts.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::error::JobError;
use super::rules::{JobOverrides, Rules};
use crate::approval::needs_approval;
use crate::config::{ActonAIConfig, ApprovalMode};
use crate::facade::{ActonAI, ActonAIBuilder};
use crate::instructions::InForce;
use crate::llm::outages::ShareOutages;

/// A built-in tool that needs a yes because of what it can send, and does
/// nothing to a file.
const CHANGES_NO_FILE: &str = "web_fetch";

/// What a program adds to the builder of the job's runtime.
pub(super) type Adds = dyn Fn(ActonAIBuilder) -> ActonAIBuilder + Send + Sync;

/// A job of a configuration, and how it is to run.
///
/// Give it to [`Job::start`](super::Job::start).
///
/// ```rust
/// use acton_ai::job::{JobOverrides, JobSetup};
///
/// # fn main() -> Result<(), acton_ai::error::ActonAIError> {
/// # let toml = "[jobs.triage]\nsystem_prompt = \"Triage the ticket.\"";
/// let config = acton_ai::config::from_str(toml)?;
/// let setup = JobSetup::new(config, "triage", "/work/project")
///     .overriding(JobOverrides::default().max_rounds(5))
///     .at_once(4);
/// # let _ = setup;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
#[must_use]
pub struct JobSetup {
    pub(super) config: ActonAIConfig,
    pub(super) name: String,
    pub(super) workspace: PathBuf,
    /// Where relative paths in the job's definition start.
    pub(super) folder: PathBuf,
    /// The file the configuration was read from, for the record.
    pub(super) read_from: Option<PathBuf>,
    /// That file, when it was named and is therefore closed to the tools.
    pub(super) named_file: Option<PathBuf>,
    pub(super) over: JobOverrides,
    pub(super) at_once: usize,
    pub(super) follows_auto: bool,
    /// The approval mode that wins over the configuration's.
    pub(super) approval: Option<ApprovalMode>,
    pub(super) date: bool,
    pub(super) facts: bool,
    /// The folder whose project's facts the job is told, where that is not
    /// the workspace.
    pub(super) facts_of: Option<PathBuf>,
    /// What the job is given of instruction files, when the program says.
    pub(super) instructions: Option<InForce>,
    pub(super) stand_ins: bool,
    /// Whose failures of a provider it counts with its own.
    pub(super) outages: Option<ShareOutages>,
    pub(super) own_files: Vec<PathBuf>,
    pub(super) sign_ins: Vec<PathBuf>,
    pub(super) adds: Option<Arc<Adds>>,
    /// What a run's record says made the run.
    pub(super) command: &'static str,
}

impl JobSetup {
    /// The job `name` of `config`, with its tools working in `workspace`.
    ///
    /// The configuration is taken as it is. The `acton-ai` command holds
    /// back what a folder's own `acton-ai.toml` may not decide until its
    /// person has agreed. A program that hands over a configuration has
    /// decided that already, so do not read one from a folder you do not
    /// trust.
    pub fn new(
        config: ActonAIConfig,
        name: impl Into<String>,
        workspace: impl Into<PathBuf>,
    ) -> Self {
        Self {
            config,
            name: name.into(),
            workspace: workspace.into(),
            folder: PathBuf::new(),
            read_from: None,
            named_file: None,
            over: JobOverrides::default(),
            at_once: 1,
            follows_auto: false,
            approval: None,
            date: false,
            facts: false,
            facts_of: None,
            instructions: None,
            stand_ins: true,
            outages: None,
            own_files: Vec::new(),
            sign_ins: Vec::new(),
            adds: None,
            command: "job",
        }
    }

    /// Names the file the configuration was read from.
    ///
    /// The prompt and answer files that the job names are looked for beside
    /// it, the job's tools cannot change it, and a run's record says it.
    /// Without this, relative paths start in the current folder.
    pub fn settings_file(mut self, file: impl Into<PathBuf>) -> Self {
        let file = file.into();
        self.named_file = Some(file.clone());
        self.found_in(file)
    }

    /// The same for a file nobody named, which stays open to the tools: the
    /// command found it.
    pub(crate) fn found_in(mut self, file: PathBuf) -> Self {
        self.folder = file.parent().map(Path::to_path_buf).unwrap_or_default();
        self.read_from = Some(file);
        self
    }

    /// Lays these over the job's definition.
    pub fn overriding(mut self, over: JobOverrides) -> Self {
        self.over = over;
        self
    }

    /// Lets this many runs of the job go at once, and never fewer than one,
    /// which is what there is without this.
    ///
    /// They work in the same folder, so more than one is for a job whose
    /// tools change nothing, or nothing in the same place. A run over the
    /// limit is refused, not queued.
    pub const fn at_once(mut self, runs: usize) -> Self {
        self.at_once = if runs == 0 { 1 } else { runs };
        self
    }

    /// Follows `approval = "auto"` in the configuration: every tool the job
    /// has then runs unasked.
    ///
    /// Without this, a call that could change something is refused unless
    /// the job lists the tool or `[tool_policy] allow` does, whatever the
    /// configuration says under `approval`.
    pub const fn follow_auto(mut self) -> Self {
        self.follows_auto = true;
        self
    }

    /// Has this mode win over the configuration's: a flag of the command.
    pub(crate) const fn approval(mut self, mode: Option<ApprovalMode>) -> Self {
        self.approval = mode;
        self
    }

    /// Tells the job, and any agent it hands work to, today's date.
    ///
    /// Without this it is sent the same prompt whatever day it runs.
    pub const fn telling_the_date(mut self, tells: bool) -> Self {
        self.date = tells;
        self
    }

    /// Tells the job the facts saved about its project in earlier chats.
    ///
    /// They are read once, as the job starts, and the job cannot change
    /// them.
    pub const fn telling_project_facts(mut self, tells: bool) -> Self {
        self.facts = tells;
        self
    }

    /// Gives the job these instruction files, and reads none itself.
    ///
    /// Without this the job reads the `AGENTS.md` files of its workspace and
    /// the person's own as it starts, unless the configuration says
    /// `agents_md = false`, and sends them to its provider with nobody
    /// asked. A front end that asks its person about a project's file hands
    /// over what they agreed to: the
    /// [`InForceSaid`](crate::instructions::InForceSaid) that
    /// [`InstructionFiles`](crate::instructions::InstructionFiles) answers
    /// holds it. With `InForce::default()` the job has none.
    ///
    /// This is the text as it was agreed. It is not read again, so an edit
    /// made since does not get in. It counts whatever the configuration says.
    pub fn instructed_by(mut self, agreed: InForce) -> Self {
        self.instructions = Some(agreed);
        self
    }

    /// Has the file tools refuse `path`, which the program keeps for
    /// itself. See [`SafeStart::own_files`](crate::safe_defaults::SafeStart::own_files).
    pub fn own_files(mut self, path: impl Into<PathBuf>) -> Self {
        self.own_files.push(path.into());
        self
    }

    /// Closes the folder the program keeps a ChatGPT sign-in in to every
    /// tool. See [`SafeStart::sign_in`](crate::safe_defaults::SafeStart::sign_in).
    pub fn sign_in(mut self, folder: impl Into<PathBuf>) -> Self {
        self.sign_ins.push(folder.into());
        self
    }

    /// Adds to the builder of the job's runtime what a configuration cannot
    /// hold, such as a tool or a model client of the program's own.
    ///
    /// It is called first, so what keeps the job safe is set after it. A
    /// tool added here is one more tool: where the job lists its tools it
    /// has it only if it is listed, and elsewhere a call to it is refused
    /// like any other that could change something. An approval hook set here
    /// is asked in place of all that.
    pub fn building<F>(mut self, adds: F) -> Self
    where
        F: Fn(ActonAIBuilder) -> ActonAIBuilder + Send + Sync + 'static,
    {
        self.adds = Some(Arc::new(adds));
        self
    }

    /// Has the tools work in `copy`, a copy of the workspace. The job is
    /// still one of the project it was copied from.
    pub(crate) fn working_in(mut self, copy: impl Into<PathBuf>) -> Self {
        let original = std::mem::replace(&mut self.workspace, copy.into());
        self.facts_of = Some(original);
        self
    }

    /// Has no other provider and no other model answer in place of the one
    /// that is asked, whatever the configuration says.
    pub(crate) const fn no_stand_ins(mut self) -> Self {
        self.stand_ins = false;
        self
    }

    /// Counts its providers' failures together with the jobs of the same run:
    /// with those of `first`, or of the ones that join this one. A job that
    /// is started [once more](super::Job::once_more_in) joins by itself.
    pub(crate) fn sharing_outages(mut self, first: Option<&ActonAI>) -> Self {
        let known = first.and_then(|first| first.inner.outages.clone());
        self.outages = Some(known.map_or(ShareOutages::Begin, ShareOutages::With));
        self
    }

    /// The folder the tools work in.
    pub(crate) fn workspace(&self) -> &Path {
        &self.workspace
    }

    /// Lays what `over` says over what the setup says already, setting by
    /// setting.
    pub(crate) fn further_overriding(mut self, over: JobOverrides) -> Self {
        self.over = self.over.with(over);
        self
    }

    /// Whether a run of the job may do something to the files of its
    /// workspace, as far as can be said before it starts. A tool that is not
    /// known counts as one that does.
    pub(crate) async fn may_change_files(&self) -> Result<bool, JobError> {
        let mut config = self.config.clone();
        let rules = Rules::settle(
            &mut config,
            &self.folder,
            &self.name,
            self.over.clone(),
            self.date,
        )
        .await?;
        let policy = config.tool_policy.unwrap_or_default();
        let changes = |names: &[String]| {
            names.iter().any(|name| {
                needs_approval(name) && name != CHANGES_NO_FILE && !policy.deny.contains(name)
            })
        };
        if let Some(listed) = &rules.tools {
            return Ok(changes(listed));
        }
        if policy.allow.as_deref().is_some_and(changes) {
            return Ok(true);
        }
        let mode = self
            .approval
            .or_else(|| config.cli.as_ref().and_then(|cli| cli.approval));
        let unasked = self.follows_auto && mode == Some(ApprovalMode::Auto);
        // A hook of the program's rules in place of all that.
        let asks = |adds: &Arc<Adds>| adds(ActonAI::builder()).rules_on_calls();
        Ok(unasked || self.adds.as_ref().is_some_and(asks))
    }

    /// The MCP servers the job has, and the folders beside its workspace
    /// that its commands may write in, each by name.
    pub(crate) fn reaches_besides(&self) -> (Vec<String>, Vec<PathBuf>) {
        let mut servers: Vec<String> = self.config.mcp_servers.keys().cloned().collect();
        servers.sort();
        let sandbox = self.config.sandbox.as_ref();
        let folders = sandbox.map(|sandbox| sandbox.to_process_config().read_write_paths);
        (servers, folders.unwrap_or_default())
    }

    /// Has the records say that `command` made the runs.
    pub(crate) const fn made_by(mut self, command: &'static str) -> Self {
        self.command = command;
        self
    }
}

// Not derived: the configuration holds the providers' keys.
impl fmt::Debug for JobSetup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JobSetup")
            .field("name", &self.name)
            .field("workspace", &self.workspace)
            .field("file", &self.read_from)
            .field("at_once", &self.at_once)
            .finish_non_exhaustive()
    }
}
