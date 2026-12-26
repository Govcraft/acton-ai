//! The `run-job` command -- execute named jobs with agentic loops.
//!
//! Jobs are defined in the config file and support autonomous tool use
//! until the agent decides the work is complete.

use super::sampling::{apply_completion_limit, SamplingArgs};
use crate::cli::error::CliError;
use crate::cli::output::{OutputMode, OutputWriter, ResponseMetadata};
use crate::cli::project_memory::MemoryUse;
use crate::cli::run_record::{
    ConfigMeta, EvalRef, Input, Platform, ProviderMeta, Recording, RunMeta, RunStatus, Settings,
    Written,
};
use crate::cli::runtime::CliRuntime;
use crate::cli::ConfigSource;
use crate::extract::{AnswerSpec, StructuredSpec};
use crate::memory::{MemoryTold, ProjectMemoryConfig};
use crate::prompt::PromptBuilder;
use crate::stream::CollectedResponse;
use crate::tools::builtins::BuiltinTools;
use serde::Serialize;
use std::io::{self, Read as _};
use std::path::{Path, PathBuf};

/// Options for the run-job command.
#[derive(Debug, clap::Args)]
pub struct RunJobArgs {
    /// Name of the job to execute (defined in config).
    pub name: String,

    /// Session to persist the interaction to.
    #[arg(long, env = "ACTON_SESSION")]
    pub session: Option<String>,

    /// Template parameters as KEY=VALUE pairs.
    #[arg(long = "param", value_parser = parse_param)]
    pub params: Vec<(String, String)>,

    /// Sampling settings that override this job and its provider.
    #[command(flatten)]
    pub sampling: SamplingArgs,

    /// JSON object of extra model request fields. Each top-level key
    /// overrides the corresponding job or provider default for this run.
    #[arg(long, value_name = "JSON", value_parser = super::parse_extra_body)]
    pub extra_body: Option<crate::llm::ExtraBody>,

    /// Maximum tool execution rounds.
    #[arg(long)]
    pub max_rounds: Option<usize>,

    /// Image file to send with the job's message (repeatable). JPEG, PNG,
    /// GIF or WebP. The model has to accept images. A run record keeps the
    /// images, so the run can be read back exactly.
    #[arg(long = "image", value_name = "PATH")]
    pub images: Vec<PathBuf>,

    /// Validate the result against a JSON Schema file, replacing the job's
    /// answer mode. Relative flag paths use the current directory. Print
    /// the checked JSON directly or in the value field with --json.
    #[arg(long, value_name = "FILE")]
    pub schema: Option<PathBuf>,

    /// Return one validated choice from a JSON array of tools with name,
    /// description and input_schema. No tools execute. Replaces the job's
    /// answer mode. Resolve FILE from the current directory. With --json
    /// the choice appears in tool_call.
    #[arg(long, value_name = "FILE", conflicts_with = "schema")]
    pub tools: Option<PathBuf>,

    /// Write a complete record of the run as JSON: every request and
    /// answer, every tool call and whether it was allowed, timing, cost and
    /// the configuration in force. A run that starts and then fails leaves
    /// a record too. A directory (or a path ending in `/`) receives one
    /// file per run.
    /// Overrides `[cli] record`.
    #[arg(long, value_name = "PATH", env = "ACTON_RECORD")]
    pub record: Option<PathBuf>,

    /// Write the run as an ATIF trajectory, the format eval harnesses such
    /// as Harbor read. Written when the run fails too, unless it never
    /// reached a model.
    #[arg(long, value_name = "FILE", env = "ACTON_TRAJECTORY")]
    pub trajectory: Option<PathBuf>,

    /// Tell the job the facts saved about this project in earlier chats.
    /// Without this a job is told none, so it runs the same whatever has
    /// been saved. The job can read the facts and cannot change them. A
    /// run record names the facts under `settings.memory`.
    #[arg(long)]
    pub memory: bool,

    /// Tell the job today's date, in a line after its system prompt.
    /// Without this a job is not told, so it is sent the same prompt
    /// whatever day it runs. `date_in_prompt` under `[defaults]` does not
    /// apply to a job.
    #[arg(long)]
    pub date: bool,
}

/// Parse a KEY=VALUE parameter.
fn parse_param(s: &str) -> Result<(String, String), String> {
    let pos = s
        .find('=')
        .ok_or_else(|| format!("invalid param '{s}': expected KEY=VALUE format"))?;
    Ok((s[..pos].to_string(), s[pos + 1..].to_string()))
}

/// JSON response envelope for `--json` mode.
#[derive(Serialize)]
struct JobResponse<'a> {
    #[serde(flatten)]
    metadata: ResponseMetadata,
    job: &'a str,
    #[serde(flatten)]
    answer: Answer<'a>,
    token_count: usize,
    /// Where the run's record was written, when one was asked for.
    #[serde(skip_serializing_if = "Option::is_none")]
    record: Option<&'a Path>,
    /// Where the run's ATIF trajectory was written, when one was asked for.
    #[serde(skip_serializing_if = "Option::is_none")]
    trajectory: Option<&'a Path>,
    /// Why the record that was asked for could not be written.
    #[serde(skip_serializing_if = "Option::is_none")]
    record_error: Option<&'a str>,
    /// Why the exchange could not be kept in the session that was named.
    #[serde(skip_serializing_if = "Option::is_none")]
    session_error: Option<&'a str>,
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum Answer<'a> {
    Text(&'a str),
    Value(serde_json::Value),
    ToolCall(serde_json::Value),
}

/// A flag replaces the entire answer mode. Never open a shadowed file.
async fn answer_spec(
    setup: &JobSetup<'_>,
    job: &crate::config::JobConfig,
    config_dir: &Path,
) -> Result<Option<AnswerSpec>, CliError> {
    if let Some(path) = setup.tools {
        return read_proposals(path).await.map(Some);
    }
    if let Some(path) = setup.schema {
        return read_schema(path).await.map(Some);
    }
    if let Some(path) = &job.proposal_tools {
        return read_proposals(&config_dir.join(path)).await.map(Some);
    }
    if let Some(path) = &job.output_schema {
        return read_schema(&config_dir.join(path)).await.map(Some);
    }
    Ok(None)
}

async fn read_proposals(path: &Path) -> Result<AnswerSpec, CliError> {
    let bytes = tokio::fs::read(path).await.map_err(|err| {
        CliError::configuration(format!(
            "cannot read proposal tools {}: {err}",
            path.display()
        ))
    })?;
    let tools = serde_json::from_slice(&bytes).map_err(|err| {
        CliError::configuration(format!("invalid proposal tools {}: {err}", path.display()))
    })?;
    AnswerSpec::proposals(tools).map_err(|err| {
        CliError::configuration(format!("invalid proposal tools {}: {err}", path.display()))
    })
}

/// Load only the selected job's schema, before the runtime can start tools
/// or issue a model request. Tool parameters must be a JSON object.
async fn read_schema(path: &Path) -> Result<AnswerSpec, CliError> {
    let bytes = tokio::fs::read(path).await.map_err(|err| {
        CliError::configuration(format!(
            "cannot read output schema {}: {err}",
            path.display()
        ))
    })?;
    let schema: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&bytes)
        .map_err(|err| {
            CliError::configuration(format!("invalid output schema {}: {err}", path.display()))
        })?;
    StructuredSpec::for_schema(schema.into())
        .map(AnswerSpec::Value)
        .map_err(|err| {
            CliError::configuration(format!(
                "invalid output schema {} at #{}: {err}",
                path.display(),
                err.instance_path()
            ))
        })
}

/// Apply template substitution to a message template.
///
/// Replaces `{{input}}` with the stdin content and `{{key}}` for each
/// `--param key=value` pair.
fn apply_template(template: &str, input: Option<&str>, params: &[(String, String)]) -> String {
    let mut result = template.to_string();

    if let Some(input_text) = input {
        result = result.replace("{{input}}", input_text);
    }

    for (key, value) in params {
        let placeholder = format!("{{{{{key}}}}}");
        result = result.replace(&placeholder, value);
    }

    result
}

/// The job name that stands for the interactive chat, where the config
/// defines no job of that name. It is what a chat turn's record has as
/// `meta.job`, so `eval chat` runs the cases made from chat turns.
pub(crate) const CHAT_JOB: &str = "chat";

/// The interactive chat as a job: its system prompt, every tool, and no
/// template. What the chat adds for a screen is left out, since nothing is
/// drawn.
fn chat_job(config: &crate::config::ActonAIConfig) -> crate::config::JobConfig {
    let system = config
        .cli
        .as_ref()
        .and_then(|cli| cli.default_system_prompt.as_deref())
        .unwrap_or(crate::conversation::DEFAULT_SYSTEM_PROMPT);
    crate::config::JobConfig::with_system_prompt(system)
}

/// Collect available job names from the config for error messages.
fn available_job_names(
    jobs: &Option<std::collections::HashMap<String, crate::config::JobConfig>>,
) -> Vec<String> {
    jobs.as_ref()
        .map(|j| j.keys().cloned().collect())
        .unwrap_or_default()
}

/// Expand the job wildcard to built-ins only. MCP and skill tools use
/// their exact provider-facing names.
fn expand_tools(names: &[String]) -> Vec<&str> {
    let mut tools = Vec::new();
    for name in names {
        if name == "*" {
            tools.extend(BuiltinTools::available());
        } else {
            tools.push(name.as_str());
        }
    }
    tools
}

/// What a command asks of a job, beyond its name: the flags that shape the
/// request. `run-job` and `eval` both fill one in.
pub(crate) struct JobSetup<'a> {
    /// The job's name in the config.
    pub(crate) name: &'a str,
    /// Sampling flags, laid over the job's and the provider's settings.
    pub(crate) sampling: &'a SamplingArgs,
    /// Extra request fields from the command line.
    pub(crate) extra_body: Option<&'a crate::llm::ExtraBody>,
    /// A tool round limit from the command line.
    pub(crate) max_rounds: Option<usize>,
    /// A schema file that replaces the job's answer mode.
    pub(crate) schema: Option<&'a Path>,
    /// A proposal tools file that replaces the job's answer mode.
    pub(crate) tools: Option<&'a Path>,
    /// Whether the job is told the facts saved about its project.
    pub(crate) memory: bool,
    /// Whether the job, and any agent it hands work to, is told the date.
    pub(crate) date: bool,
}

/// A job that is set up and ready to be given input.
///
/// Everything that is the same for every input is decided once here: the
/// config, the provider, the tools and what approves them, the system
/// prompt, the sampling settings and the shape of the answer. `run-job`
/// makes one and runs it once. `eval` makes one and runs it for every case,
/// so each trial is the run `run-job` would have made.
pub(crate) struct JobPlan {
    /// The runtime the job runs on.
    pub(crate) rt: CliRuntime,
    /// The job's name.
    pub(crate) name: String,
    /// What the run may do.
    pub(crate) trust: crate::cli::trust::Trust,
    /// The provider the job runs against, when it is not the default.
    pub(crate) provider: Option<String>,
    /// The directory relative paths in the config are read from.
    pub(crate) config_dir: PathBuf,
    /// The config file that was loaded, when one was.
    pub(crate) config_file: Option<PathBuf>,
    /// The system prompt as the job wrote it.
    pub(crate) system_prompt: String,
    /// Whether that prompt is a recorded one, which is sent as it is.
    recorded_prompt: bool,
    template: Option<String>,
    sampling: crate::llm::SamplingParams,
    tools: Option<Vec<String>>,
    answer: Option<AnswerSpec>,
    max_rounds: Option<usize>,
    /// The project's facts as this job is told them, when it asked to be.
    memory: Option<MemoryTold>,
    /// Which of the [tools whose answers change from day to
    /// day](crate::tools::builtins::CHANGES_BY_THE_DAY) the job named, and
    /// so has.
    names_live: Vec<&'static str>,
}

/// What a run made beside a chat takes from it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Beside<'a> {
    /// The chat's runtime, whose books the run's spend goes on.
    pub(crate) chat: &'a crate::facade::ActonAI,
    /// The tools the run may call with nobody asked. Every other call
    /// that could change something is refused, unless the config's own
    /// allowlist names it.
    pub(crate) unasked: &'a [&'a str],
    /// What the turn it repeats was sent with.
    pub(crate) sent: &'a AsRecorded,
}

/// What a turn was sent with besides its conversation, read from its record,
/// so that the turn can be sent again the same way. `None` is what the
/// record does not hold.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct AsRecorded {
    /// The whole system prompt: the operator's text with everything the
    /// chat added to it, the date included. Empty when none was sent.
    pub(crate) system: Option<String>,
    /// Every sampling setting of the turn's first request. A setting that
    /// is unset here was not sent.
    pub(crate) sampling: Option<crate::llm::SamplingParams>,
    /// The most tool rounds the turn could take.
    pub(crate) max_rounds: Option<usize>,
}

impl JobPlan {
    /// Whether the job named `tool`, one of the [tools whose answers
    /// change from day to day](crate::tools::builtins::CHANGES_BY_THE_DAY),
    /// and so has it.
    pub(crate) fn names_live(&self, tool: &str) -> bool {
        self.names_live.contains(&tool)
    }

    /// Reads the config, finds the job and launches the runtime it needs.
    pub(crate) async fn prepare(
        setup: &JobSetup<'_>,
        source: ConfigSource<'_>,
        provider_override: Option<&str>,
        trust: &crate::cli::trust::TrustArgs,
    ) -> Result<Self, CliError> {
        let loaded = CliRuntime::load_config(source)?;
        Self::prepare_loaded(
            setup,
            loaded,
            source.explicit,
            provider_override,
            trust,
            None,
        )
        .await
    }

    /// As [`prepare`](Self::prepare), from a config that is already read.
    ///
    /// `beside` is set for a run made beside a chat, on a copy of its
    /// files: the run's spend goes on that runtime's books, no MCP server
    /// and no skill is started, and the sandbox is given no folder to
    /// write in beyond the run's own workspace. What the record of the turn
    /// it repeats holds goes before what the config says.
    pub(crate) async fn prepare_loaded(
        setup: &JobSetup<'_>,
        loaded: (crate::config::ActonAIConfig, PathBuf, Option<PathBuf>),
        explicit: Option<&PathBuf>,
        provider_override: Option<&str>,
        trust: &crate::cli::trust::TrustArgs,
        beside: Option<Beside<'_>>,
    ) -> Result<Self, CliError> {
        let (mut loaded_config, config_dir, config_file) = loaded;
        if beside.is_some() {
            loaded_config.mcp_servers.clear();
            loaded_config.skills = None;
            // A run beside a chat is never taken up again.
            loaded_config.checkpoint = None;
            // A folder the person lets the chat's commands write in is one
            // of their own. Several unattended runs are not let into it.
            if let Some(paths) = loaded_config
                .sandbox
                .as_mut()
                .and_then(|sandbox| sandbox.paths.as_mut())
            {
                paths.read_write.clear();
            }
        }

        let available = available_job_names(&loaded_config.jobs);
        let job = match loaded_config
            .jobs
            .as_ref()
            .and_then(|jobs| jobs.get(setup.name))
        {
            Some(job) => job.clone(),
            // The interactive chat is no job in the config, and a case made
            // from one of its turns still has to run.
            None if setup.name == CHAT_JOB => chat_job(&loaded_config),
            None => return Err(CliError::job_not_found(setup.name, available)),
        };
        let recorded = beside.map(|beside| beside.sent);
        let recorded_sampling = recorded.and_then(|sent| sent.sampling.clone());
        let sampling = match &recorded_sampling {
            Some(sampling) => sampling.clone(),
            None => job
                .sampling()
                .merge_with(&setup.sampling.params(setup.extra_body)),
        };

        let answer = answer_spec(setup, &job, &config_dir).await?;
        // Config parsing guarantees exactly one prompt source. Read a file only
        // once so the model and a new session receive identical text.
        let recorded_prompt = recorded.and_then(|sent| sent.system.clone());
        let is_recorded = recorded_prompt.is_some();
        let system_prompt = if let Some(recorded) = recorded_prompt {
            recorded
        } else if let Some(file) = &job.system_prompt_file {
            let path = config_dir.join(file);
            tokio::fs::read_to_string(&path).await.map_err(|error| {
                CliError::configuration(format!(
                    "job '{}' failed to read system_prompt_file '{}': {error}",
                    setup.name,
                    path.display()
                ))
            })?
        } else {
            job.system_prompt.clone().unwrap_or_default()
        };

        // Select the provider once for the completion limit, context and prompt.
        let provider = provider_override
            .or(job.provider.as_deref())
            .map(str::to_string);
        apply_completion_limit(
            &mut loaded_config,
            provider.as_deref(),
            setup.sampling.max_tokens.or(job.max_tokens),
        );
        if recorded_sampling.is_some() {
            // The record's settings are all the turn was sent with. A
            // default the provider has got since, or that the chat had
            // taken out, would be laid under them.
            for provider in loaded_config.providers.values_mut() {
                provider.clear_sampling();
            }
        }

        let tools = if answer.as_ref().is_some_and(AnswerSpec::is_proposal) {
            // A proposal is data. Avoid launching external programs or loading
            // skills even if the normal tool set includes an executable namesake.
            loaded_config.mcp_servers.clear();
            loaded_config.skills = None;
            Some(Vec::new())
        } else {
            job.tools.as_deref().map(expand_tools)
        };
        // A job runs with nobody to ask. The tools its definition names are the
        // operator's approval in writing; anything else that can change
        // something is refused unless the run or the config says otherwise.
        let mut trust =
            crate::cli::trust::Trust::resolve(trust, loaded_config.cli.as_ref(), false)?;
        // A recorded prompt holds the instruction files as they were read.
        trust.agents_md &= !is_recorded;
        let trust = match &tools {
            Some(names) => trust.with_only(names.iter().copied()),
            None => trust,
        };
        let trust = match &beside {
            Some(beside) => trust.with_preapproved(beside.unasked.iter().copied()),
            None => trust,
        };
        // A job does not search the web unless its `tools` name the search
        // tool: what a search returns changes from day to day, and a job is
        // meant to run the same on any of them. `"*"` and a job with no
        // `tools` are not asking. Denied in the policy, so the tool is not
        // offered and the record's configuration shows why.
        let asks_to_search = job.tools.as_ref().is_some_and(|names| {
            names
                .iter()
                .any(|name| name == crate::tools::builtins::WEB_SEARCH_TOOL)
        });
        if !asks_to_search {
            loaded_config
                .tool_policy
                .get_or_insert_with(Default::default)
                .deny
                .push(crate::tools::builtins::WEB_SEARCH_TOOL.to_string());
        }
        // The same for the tool that asks GitHub for a project's latest
        // release: what it returns changes the day a project publishes.
        let asks_for_releases = job.tools.as_ref().is_some_and(|names| {
            names
                .iter()
                .any(|name| name == crate::tools::builtins::LATEST_RELEASE_TOOL)
        });
        if !asks_for_releases {
            loaded_config
                .tool_policy
                .get_or_insert_with(Default::default)
                .deny
                .push(crate::tools::builtins::LATEST_RELEASE_TOOL.to_string());
        }
        let names_live = [
            (asks_to_search, crate::tools::builtins::WEB_SEARCH_TOOL),
            (
                asks_for_releases,
                crate::tools::builtins::LATEST_RELEASE_TOOL,
            ),
        ]
        .into_iter()
        .filter_map(|(asks, tool)| asks.then_some(tool))
        .collect();

        // A job is sent the same prompt on any day unless the run asks for
        // the date. Settled on the config so that it holds for the agents
        // the job hands work to, and shows in the record's configuration.
        loaded_config
            .defaults
            .get_or_insert_with(Default::default)
            .date_in_prompt = Some(setup.date);
        let rt = CliRuntime::from_config_with(
            loaded_config,
            explicit,
            provider.as_deref(),
            &[],
            tools.as_deref(),
            &trust,
            |builder| match &beside {
                Some(beside) => builder.spend_on(beside.chat),
                None => builder,
            },
        )
        .await?;
        // A chat has said so already, and has the screen.
        if beside.is_none() {
            rt.warn_of_instructions_left_out();
        }

        // A job is told what earlier chats saved only when the run asks for
        // it, and is told once: every trial of an eval gets the same facts.
        // The store is needed for that one question and stopped after it.
        let memory = if setup.memory {
            use acton_reactive::prelude::ActorHandleInterface as _;

            let store = rt.open_facts().await?;
            let window = rt
                .ai
                .context_window_for(provider.as_deref().unwrap_or(rt.ai.default_provider_name()));
            let project = crate::cli::project::Project::containing(&trust.workspace);
            let config = ProjectMemoryConfig::new(store.clone(), project.key())
                .within(window)
                .read_only();
            let opened = rt.open_memory(config).await;
            if let Ok((memory, _)) = &opened {
                // It has said all this run asks of it. Should it not stop
                // now, it stops with the runtime.
                let _stopped = memory.stop().await;
            }
            let stopped = store.stop().await;
            let (_, loaded) = opened?;
            stopped.map_err(|error| {
                CliError::request(format!("the fact store did not stop: {error}"))
            })?;
            Some(loaded)
        } else {
            None
        };

        Ok(Self {
            rt,
            name: setup.name.to_string(),
            trust,
            provider,
            config_dir,
            config_file,
            system_prompt,
            recorded_prompt: is_recorded,
            template: job.message_template.clone(),
            sampling,
            tools: tools.map(|names| names.into_iter().map(str::to_string).collect()),
            answer,
            max_rounds: setup
                .max_rounds
                .or(recorded.and_then(|sent| sent.max_rounds))
                .or(job.max_tool_rounds),
            memory,
            names_live,
        })
    }

    /// The message one input becomes: the job's template filled in, or the
    /// input itself when the job has no template.
    pub(crate) fn message(
        &self,
        input: Option<&str>,
        params: &[(String, String)],
    ) -> Result<String, CliError> {
        match (&self.template, input) {
            (Some(template), _) => Ok(apply_template(template, input, params)),
            (None, Some(input)) => Ok(input.to_string()),
            (None, None) => Err(CliError::no_input()),
        }
    }

    /// The sampling settings every request of this job is sent with, before
    /// the provider's own defaults.
    pub(crate) fn sampling(&self) -> &crate::llm::SamplingParams {
        &self.sampling
    }

    /// The system prompt the model is sent: the job's, with what the CLI
    /// adds to every prompt, and the project's facts when the run asked for
    /// them.
    pub(crate) fn system_prompt_sent(&self) -> String {
        let instructed = self.rt.system_prompt(&self.system_prompt);
        match &self.memory {
            Some(memory) => memory.after(&instructed),
            None => instructed,
        }
    }

    /// One request for one message, set up as the job asks.
    pub(crate) fn prompt(&self, message: impl Into<crate::messages::Content>) -> PromptBuilder {
        let mut prompt = self
            .rt
            .ai
            .prompt(message)
            .context_sources(self.rt.context_sources());
        if self.recorded_prompt {
            // It has the date it was sent with. The agents the run hands
            // work to are still told today's.
            prompt = prompt.date_in_prompt(false);
        }
        let system = self.system_prompt_sent();
        if !(self.recorded_prompt && system.is_empty()) {
            prompt = prompt.system(system);
        }
        if !self.sampling.is_empty() {
            prompt = prompt.sampling(self.sampling.clone());
        }
        if let Some(names) = &self.tools {
            let names: Vec<&str> = names.iter().map(String::as_str).collect();
            prompt = prompt.only_tools(&names);
        }
        if let Some(max) = self.max_rounds {
            prompt = prompt.max_tool_rounds(max);
        }
        prompt
    }

    /// What the record says about one run of this job: how it ended, and
    /// the provider, settings and configuration it ran under.
    pub(in crate::cli) fn meta<'a>(&'a self, ran: Ran<'a>) -> RunMeta<'a> {
        let (status, error, stop_reason, answer) = match ran.outcome {
            None => (RunStatus::Running, None, None, None),
            Some(Ok((response, structured))) => (
                RunStatus::Completed,
                None,
                Some(response.stop_reason),
                serde_json::to_value(Answer::of(response, structured.as_ref())).ok(),
            ),
            Some(Err(error)) => (RunStatus::Failed, Some(error.to_string()), None, None),
        };
        RunMeta {
            id: ran.id,
            acton_ai_version: env!("CARGO_PKG_VERSION"),
            command: ran.command,
            job: &self.name,
            session: None,
            status,
            error,
            stop_reason,
            answer,
            provider: ProviderMeta::of(&self.rt, self.provider.as_deref()),
            settings: Settings::of(
                &self.rt,
                &self.trust,
                ran.max_tool_rounds,
                // A job is only told the facts. It has no tool to change
                // them.
                self.memory.as_ref().map(MemoryUse::of),
            ),
            input: ran.input,
            eval: ran.eval,
            config: ConfigMeta::of(&self.rt, self.config_file.as_deref()),
            platform: Platform::current(),
        }
    }

    /// Runs one prompt to its answer, checked if the job asks for that.
    pub(crate) async fn run(
        &self,
        prompt: PromptBuilder,
    ) -> Result<(CollectedResponse, Option<Structured>), CliError> {
        run(prompt, self.answer.clone()).await
    }
}

/// Execute the run-job command.
pub async fn execute<'a>(
    args: &RunJobArgs,
    output: &OutputWriter,
    config_path: impl Into<ConfigSource<'a>>,
    provider_override: Option<&str>,
    trust: &crate::cli::trust::TrustArgs,
) -> Result<(), CliError> {
    // Read before anything is launched: a mistyped path should cost nothing.
    let mut user_content = super::attached(&args.images)?;

    let plan = JobPlan::prepare(
        &JobSetup {
            name: &args.name,
            sampling: &args.sampling,
            extra_body: args.extra_body.as_ref(),
            max_rounds: args.max_rounds,
            schema: args.schema.as_deref(),
            tools: args.tools.as_deref(),
            memory: args.memory,
            date: args.date,
        },
        config_path.into(),
        provider_override,
        trust,
    )
    .await?;

    // Only consume stdin when piped or redirected.
    let stdin_input = if !OutputWriter::stdin_is_tty() {
        let mut input = String::new();
        io::stdin().read_to_string(&mut input)?;
        let trimmed = input.trim().to_string();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        }
    } else {
        None
    };
    let message = match plan.message(stdin_input.as_deref(), &args.params) {
        Ok(message) => message,
        Err(error) => {
            // The runtime is up by now, so it is taken down before leaving.
            let _ = plan.rt.shutdown().await;
            return Err(error);
        }
    };
    user_content.push_text(&message);
    let rt = &plan.rt;

    // A session's database is opened before the model is called, so one
    // that will not open fails the run before anything is paid for, and
    // before there is an answer on stdout for the failure to follow.
    let session = match &args.session {
        None => None,
        Some(name) => match Session::open(name, rt).await {
            Ok(session) => Some(session),
            Err(error) => {
                // The failure to report is the database's.
                let _ = plan.rt.shutdown().await;
                return Err(error);
            }
        },
    };

    let mut prompt = plan.prompt(user_content.clone());
    let system_prompt = plan.system_prompt_sent();

    let recording = Recording::plan(
        args.record.as_deref(),
        args.trajectory.as_deref(),
        rt.effective_config().cli.as_ref(),
        &plan.config_dir,
        &args.name,
        rt,
    )
    .await;
    let max_tool_rounds = prompt.current_max_tool_rounds();
    // What the record says of the run, at whatever point it is written.
    let describe = |id: &crate::types::TurnId, outcome| {
        plan.meta(Ran {
            id: id.to_string(),
            command: "run-job",
            outcome,
            input: Input {
                params: args
                    .params
                    .iter()
                    .map(|(key, value)| (key.as_str(), value.as_str()))
                    .collect(),
                stdin: stdin_input.as_deref(),
            },
            max_tool_rounds,
            eval: None,
        })
    };
    if let Some(recording) = &recording {
        // The run takes its turn's id, so the record, the audit trail and
        // the lifecycle events all name the run the same way.
        prompt = prompt
            .record(&recording.recorder)
            .turn_id(recording.id.clone());
        // Written as the run goes: a run that is killed, by a task timeout
        // for instance, is the one whose record is wanted most.
        recording
            .keep_as_it_goes(&describe(&recording.id, None))
            .await;
    }

    let ran = plan.run(prompt).await;

    // Written before anything is reported, and whether or not the run
    // worked: a failed run is the one whose record gets read.
    let recorded = match recording {
        None => None,
        Some(recording) => {
            let meta = describe(&recording.id, Some(&ran));
            Some(recording.finish(&meta).await)
        }
    };

    let result = match (ran, recorded) {
        (Err(error), written) => {
            // The run's own failure is the one to exit with. Say where its
            // record went, or that there is none.
            match written {
                Some(Ok(written)) => {
                    for line in written.lines() {
                        let _ = output.status(&line);
                    }
                }
                Some(Err(unwritten)) => {
                    let _ = output.error(&unwritten.to_string());
                }
                None => {}
            }
            Err(error)
        }
        (Ok((response, structured)), written) => {
            // The answer was paid for, so it is printed whatever became of
            // the record. A record that could not be written still fails
            // the command, after the answer is out.
            let (written, unwritten) = match written {
                Some(Ok(written)) => (written, None),
                Some(Err(unwritten)) => (Written::default(), Some(unwritten)),
                None => (Written::default(), None),
            };
            let record_error = unwritten.as_ref().map(ToString::to_string);
            let reported = report(Finished {
                session: session.as_ref(),
                response: &response,
                structured: structured.as_ref(),
                job: &args.name,
                output,
                message: &user_content,
                system_prompt: &system_prompt,
                written: &written,
                record_error: record_error.as_deref(),
            })
            .await;
            match (reported, unwritten) {
                (Ok(()), Some(unwritten)) => Err(CliError::after_answer(unwritten)),
                (reported, _) => reported,
            }
        }
    };
    // A failed extraction still needs to drain the runtime. Keep the
    // original diagnostic if shutdown also fails.
    result.and(plan.rt.shutdown().await)
}

/// One run of a job, as its record describes it.
pub(in crate::cli) struct Ran<'a> {
    /// The run's id, which is also its turn's.
    pub(in crate::cli) id: String,
    /// The command that made the run.
    pub(in crate::cli) command: &'static str,
    /// How the run ended, or `None` while it is still going.
    pub(in crate::cli) outcome:
        Option<&'a Result<(CollectedResponse, Option<Structured>), CliError>>,
    /// What the run was given.
    pub(in crate::cli) input: Input<'a>,
    /// The tool round limit the run was held to.
    pub(in crate::cli) max_tool_rounds: usize,
    /// The evaluation trial this run was, when it was one.
    pub(in crate::cli) eval: Option<EvalRef<'a>>,
}

/// A validated answer, when the job asked for one.
pub(crate) enum Structured {
    Value(serde_json::Value),
    ToolCall(serde_json::Value),
}

impl Structured {
    /// The checked JSON, whichever kind of answer it is.
    pub(crate) fn value(&self) -> &serde_json::Value {
        match self {
            Self::Value(value) | Self::ToolCall(value) => value,
        }
    }
}

impl<'a> Answer<'a> {
    fn of(response: &'a CollectedResponse, structured: Option<&Structured>) -> Self {
        match structured {
            Some(Structured::Value(value)) => Self::Value(value.clone()),
            Some(Structured::ToolCall(value)) => Self::ToolCall(value.clone()),
            None => Self::Text(&response.text),
        }
    }
}

/// Runs the job's one turn.
async fn run(
    prompt: PromptBuilder,
    spec: Option<AnswerSpec>,
) -> Result<(CollectedResponse, Option<Structured>), CliError> {
    let Some(spec) = spec else {
        return Ok((prompt.collect().await?, None));
    };
    let proposal = spec.is_proposal();
    let (mut response, value) = prompt.extract_with_spec(spec).await?;
    // Plain output and session history both use the validated answer.
    response.text = value.to_string();
    let structured = if proposal {
        Structured::ToolCall(value)
    } else {
        Structured::Value(value)
    };
    Ok((response, Some(structured)))
}

/// The session a run's exchange is kept in, open since before the run.
struct Session<'a> {
    name: &'a str,
    connection: libsql::Connection,
    /// Where the time a session was last used is read from.
    clock: &'a CliRuntime,
    /// Keeps a chat, or another run, out of the session until this run
    /// has saved to it. `None` where the machine cannot lock a file.
    _lock: Option<crate::cli::session_lock::SessionLock>,
}

impl<'a> Session<'a> {
    /// Takes the session for this run and opens its database.
    ///
    /// A session that a chat or another run has open is refused: two
    /// writers would mix their turns in one history.
    async fn open(name: &'a str, rt: &'a CliRuntime) -> Result<Self, CliError> {
        use crate::cli::session_lock::Claim;

        let lock = match rt.session_locks().claim(name) {
            Claim::Held(lock) => Some(lock),
            Claim::OpenElsewhere => {
                return Err(crate::cli::chat_session::open_elsewhere(
                    name,
                    &crate::cli::program_name(),
                ))
            }
            Claim::Unprotected(why) => {
                tracing::warn!(
                    session = name,
                    "the session is not kept to one process: {why}"
                );
                None
            }
        };
        Ok(Self {
            name,
            connection: rt.connection().await?,
            clock: rt,
            _lock: lock,
        })
    }
}

impl Session<'_> {
    /// Stores the prompt, any compaction summaries and the answer.
    async fn keep(
        &self,
        system_prompt: &str,
        message: &crate::messages::Content,
        response: &CollectedResponse,
    ) -> Result<(), CliError> {
        use crate::memory::persistence;

        let conn = &self.connection;
        let conversation_id =
            if let Some(info) = persistence::resolve_session(conn, self.name).await? {
                info.conversation_id
            } else {
                let agent_id = crate::types::AgentId::new();
                persistence::create_session(conn, self.name, &agent_id, Some(system_prompt), None)
                    .await?
            };

        let user_msg = crate::messages::Message::user(message.clone());
        let assistant_msg = crate::messages::Message::assistant(&response.text);
        persistence::save_message(conn, &conversation_id, &user_msg).await?;
        // Compaction summaries are stored where they happened, so the
        // session records that — and what — the model was told it forgot.
        for record in &response.compactions {
            persistence::save_message(conn, &conversation_id, &record.as_message()).await?;
        }
        persistence::save_message(conn, &conversation_id, &assistant_msg).await?;
        persistence::touch_session(conn, self.name, self.clock.ai.now()).await?;
        Ok(())
    }
}

/// A job that ran to an answer, and where that answer goes.
struct Finished<'a> {
    /// The session the exchange is kept in, when the run named one.
    session: Option<&'a Session<'a>>,
    response: &'a CollectedResponse,
    structured: Option<&'a Structured>,
    job: &'a str,
    output: &'a OutputWriter,
    /// The rendered prompt and any images sent with it, kept for the session.
    message: &'a crate::messages::Content,
    system_prompt: &'a str,
    /// The files the run left behind, when it kept a record.
    written: &'a Written,
    /// Why the record that was asked for could not be written.
    record_error: Option<&'a str>,
}

/// Stores the exchange in the session, if any, and prints the answer.
///
/// The session comes first so the one object on stdout can say when the
/// exchange was not kept. The answer is printed either way: it was paid
/// for. A failure to keep it then fails the command after the answer.
async fn report(finished: Finished<'_>) -> Result<(), CliError> {
    let Finished {
        session,
        response,
        structured,
        job,
        output,
        message,
        system_prompt,
        written,
        record_error,
    } = finished;
    let unkept = match session {
        Some(session) => session.keep(system_prompt, message, response).await.err(),
        None => None,
    };
    let session_error = unkept.as_ref().map(ToString::to_string);

    match output.mode() {
        OutputMode::Json => {
            output.write_json(&JobResponse {
                metadata: ResponseMetadata::from(response),
                job,
                answer: Answer::of(response, structured),
                token_count: response.token_count,
                record: written.record.as_deref(),
                trajectory: written.trajectory.as_deref(),
                record_error,
                session_error: session_error.as_deref(),
            })?;
        }
        OutputMode::Plain => {
            output.write_line(&response.text)?;
            if !output.is_quiet() {
                for line in written.lines() {
                    output.status(&line)?;
                }
            }
        }
    }

    unkept.map_or(Ok(()), |error| Err(CliError::after_answer(error)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_param_valid() {
        let result = parse_param("key=value").unwrap();
        assert_eq!(result, ("key".to_string(), "value".to_string()));
    }

    #[test]
    fn parse_param_value_with_equals() {
        let result = parse_param("key=val=ue").unwrap();
        assert_eq!(result, ("key".to_string(), "val=ue".to_string()));
    }

    #[test]
    fn parse_param_missing_equals() {
        let result = parse_param("noequals");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("KEY=VALUE"));
    }

    #[test]
    fn apply_template_replaces_input() {
        let result = apply_template("Summarize: {{input}}", Some("hello world"), &[]);
        assert_eq!(result, "Summarize: hello world");
    }

    #[test]
    fn apply_template_replaces_params() {
        let params = vec![
            ("lang".to_string(), "rust".to_string()),
            ("style".to_string(), "concise".to_string()),
        ];
        let result = apply_template("Write {{lang}} code, be {{style}}", None, &params);
        assert_eq!(result, "Write rust code, be concise");
    }

    #[test]
    fn apply_template_replaces_both() {
        let params = vec![("format".to_string(), "JSON".to_string())];
        let result = apply_template(
            "Convert {{input}} to {{format}}",
            Some("some data"),
            &params,
        );
        assert_eq!(result, "Convert some data to JSON");
    }

    #[test]
    fn apply_template_no_replacements() {
        let result = apply_template("plain text", None, &[]);
        assert_eq!(result, "plain text");
    }

    #[test]
    fn apply_template_input_not_replaced_when_none() {
        let result = apply_template("prefix {{input}} suffix", None, &[]);
        assert_eq!(result, "prefix {{input}} suffix");
    }

    #[test]
    fn available_job_names_none() {
        let names = available_job_names(&None);
        assert!(names.is_empty());
    }

    #[test]
    fn available_job_names_some() {
        use std::collections::HashMap;
        let mut jobs = HashMap::new();
        jobs.insert(
            "summarize".to_string(),
            crate::config::JobConfig {
                system_prompt: Some(String::new()),
                system_prompt_file: None,
                message_template: None,
                output_schema: None,
                proposal_tools: None,
                provider: None,
                max_tokens: None,
                temperature: None,
                top_k: None,
                top_p: None,
                frequency_penalty: None,
                presence_penalty: None,
                seed: None,
                stop_sequences: None,
                reasoning_effort: None,
                extra_body: crate::llm::ExtraBody::default(),
                tools: None,
                max_tool_rounds: None,
            },
        );
        let names = available_job_names(&Some(jobs));
        assert_eq!(names, vec!["summarize".to_string()]);
    }
}
