//! The `run-job` command -- execute named jobs with agentic loops.
//!
//! Jobs are defined in the config file and support autonomous tool use
//! until the agent decides the work is complete.

use super::sampling::{apply_completion_limit, SamplingArgs};
use crate::cli::error::CliError;
use crate::cli::output::{OutputMode, OutputWriter, ResponseMetadata};
use crate::cli::run_record::{
    ConfigMeta, Input, Platform, ProviderMeta, Recording, RunMeta, RunStatus, Settings, Written,
};
use crate::cli::runtime::CliRuntime;
use crate::cli::ConfigSource;
use crate::extract::{AnswerSpec, StructuredSpec};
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
    args: &RunJobArgs,
    job: &crate::config::JobConfig,
    config_dir: &Path,
) -> Result<Option<AnswerSpec>, CliError> {
    if let Some(path) = &args.tools {
        return read_proposals(path).await.map(Some);
    }
    if let Some(path) = &args.schema {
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

/// Execute the run-job command.
pub async fn execute<'a>(
    args: &RunJobArgs,
    output: &OutputWriter,
    config_path: impl Into<ConfigSource<'a>>,
    provider_override: Option<&str>,
    trust: &crate::cli::trust::TrustArgs,
) -> Result<(), CliError> {
    let source = config_path.into();
    let (mut loaded_config, config_dir, config_file) = CliRuntime::load_config(source)?;

    let available = available_job_names(&loaded_config.jobs);
    let job = loaded_config
        .jobs
        .as_ref()
        .and_then(|jobs| jobs.get(&args.name))
        .ok_or_else(|| CliError::job_not_found(&args.name, available))?
        .clone();
    let sampling = job
        .sampling()
        .merge_with(&args.sampling.params(args.extra_body.as_ref()));

    let answer = answer_spec(args, &job, &config_dir).await?;
    // Config parsing guarantees exactly one prompt source. Read a file only
    // once so the model and a new session receive identical text.
    let system_prompt = if let Some(file) = &job.system_prompt_file {
        let path = config_dir.join(file);
        tokio::fs::read_to_string(&path).await.map_err(|error| {
            CliError::configuration(format!(
                "job '{}' failed to read system_prompt_file '{}': {error}",
                args.name,
                path.display()
            ))
        })?
    } else {
        job.system_prompt.unwrap_or_default()
    };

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

    let message = if let Some(ref template) = job.message_template {
        apply_template(template, stdin_input.as_deref(), &args.params)
    } else if let Some(ref input) = stdin_input {
        input.clone()
    } else {
        return Err(CliError::no_input());
    };
    // Read before anything is launched: a mistyped path should cost nothing.
    let user_content = super::message_with_images(&message, &args.images)?;

    // Select the provider once for the completion limit, context and prompt.
    let effective_provider = provider_override.or(job.provider.as_deref());
    apply_completion_limit(
        &mut loaded_config,
        effective_provider,
        args.sampling.max_tokens.or(job.max_tokens),
    );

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
    let trust = crate::cli::trust::Trust::resolve(trust, loaded_config.cli.as_ref(), false)?;
    let trust = match &tools {
        Some(names) => trust.with_only(names.iter().copied()),
        None => trust,
    };
    let rt = CliRuntime::from_config(
        loaded_config,
        source.explicit,
        effective_provider,
        &[],
        tools.as_deref(),
        &trust,
    )
    .await?;

    // A session's database is opened before the model is called, so one
    // that will not open fails the run before anything is paid for, and
    // before there is an answer on stdout for the failure to follow.
    let session = match &args.session {
        None => None,
        Some(name) => match rt.connection().await {
            Ok(connection) => Some(Session {
                name,
                connection,
                clock: &rt,
            }),
            Err(error) => {
                // The failure to report is the database's.
                let _ = rt.shutdown().await;
                return Err(error);
            }
        },
    };

    let system_prompt = rt.system_prompt(&system_prompt);
    let mut prompt = rt
        .ai
        .prompt(user_content.clone())
        .system(&system_prompt)
        .context_sources(rt.context_sources());
    if !sampling.is_empty() {
        prompt = prompt.sampling(sampling);
    }
    if let Some(names) = tools {
        prompt = prompt.only_tools(&names);
    }

    if let Some(max) = args.max_rounds.or(job.max_tool_rounds) {
        prompt = prompt.max_tool_rounds(max);
    }

    let recording = Recording::plan(
        args.record.as_deref(),
        args.trajectory.as_deref(),
        rt.effective_config().cli.as_ref(),
        &config_dir,
        &args.name,
        &rt,
    )
    .await;
    let max_tool_rounds = prompt.current_max_tool_rounds();
    // What the record says of the run, at whatever point it is written.
    let describe = |id: &crate::types::TurnId, ended: Ended| RunMeta {
        id: id.to_string(),
        acton_ai_version: env!("CARGO_PKG_VERSION"),
        command: "run-job",
        job: &args.name,
        status: ended.status,
        error: ended.error,
        stop_reason: ended.stop_reason,
        answer: ended.answer,
        provider: ProviderMeta::of(&rt, effective_provider),
        settings: Settings::of(&rt, &trust, max_tool_rounds),
        input: Input {
            params: args
                .params
                .iter()
                .map(|(key, value)| (key.as_str(), value.as_str()))
                .collect(),
            stdin: stdin_input.as_deref(),
        },
        config: ConfigMeta::of(&rt, config_file.as_deref()),
        platform: Platform::current(),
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
            .keep_as_it_goes(&describe(&recording.id, Ended::not_yet()))
            .await;
    }

    let ran = run(prompt, answer).await;

    // Written before anything is reported, and whether or not the run
    // worked: a failed run is the one whose record gets read.
    let recorded = match recording {
        None => None,
        Some(recording) => {
            let ended = match &ran {
                Ok((response, structured)) => Ended {
                    status: RunStatus::Completed,
                    error: None,
                    stop_reason: Some(response.stop_reason),
                    answer: serde_json::to_value(Answer::of(response, structured.as_ref())).ok(),
                },
                Err(error) => Ended {
                    status: RunStatus::Failed,
                    error: Some(error.to_string()),
                    stop_reason: None,
                    answer: None,
                },
            };
            let meta = describe(&recording.id, ended);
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
    result.and(rt.shutdown().await)
}

/// How far a run has got, for its record.
struct Ended {
    status: RunStatus,
    error: Option<String>,
    stop_reason: Option<crate::messages::StopReason>,
    answer: Option<serde_json::Value>,
}

impl Ended {
    /// The run is still going.
    const fn not_yet() -> Self {
        Self {
            status: RunStatus::Running,
            error: None,
            stop_reason: None,
            answer: None,
        }
    }
}

/// A validated answer, when the job asked for one.
enum Structured {
    Value(serde_json::Value),
    ToolCall(serde_json::Value),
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
