//! What a program says about a job it starts.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::rules::JobOverrides;
use crate::config::{ActonAIConfig, ApprovalMode};
use crate::facade::ActonAIBuilder;

/// What a program adds to the builder of the job's runtime.
type Adds = dyn Fn(ActonAIBuilder) -> ActonAIBuilder + Send + Sync;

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
