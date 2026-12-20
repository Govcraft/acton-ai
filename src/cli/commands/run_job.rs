//! The `run-job` command -- execute named jobs with agentic loops.
//!
//! Jobs are defined in the config file and support autonomous tool use
//! until the agent decides the work is complete.

use super::sampling::{apply_completion_limit, SamplingArgs};
use crate::cli::error::CliError;
use crate::cli::output::{OutputMode, OutputWriter, ResponseMetadata};
use crate::cli::runtime::CliRuntime;
use crate::extract::{AnswerSpec, StructuredSpec};
use crate::prompt::PromptBuilder;
use crate::tools::builtins::BuiltinTools;
use acton_reactive::prelude::tokio;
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
pub async fn execute(
    args: &RunJobArgs,
    output: &OutputWriter,
    config_path: Option<&PathBuf>,
    provider_override: Option<&str>,
) -> Result<(), CliError> {
    // Step 1: Load config to find the job definition
    let (mut loaded_config, config_dir) = CliRuntime::load_config(config_path)?;

    // Step 2: Look up the job by name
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

    // Config parsing guarantees exactly one source. Read a file only once,
    // keeping the prompt sent to the model and saved in a new session identical.
    let answer = answer_spec(args, &job, &config_dir).await?;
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

    // Step 3: Read stdin as {{input}} if not a TTY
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

    // Step 4: Build the message from template substitution
    let message = if let Some(ref template) = job.message_template {
        apply_template(template, stdin_input.as_deref(), &args.params)
    } else if let Some(ref input) = stdin_input {
        input.clone()
    } else {
        return Err(CliError::no_input());
    };

    // Step 5: Determine the effective provider override
    // Job-level provider takes precedence, then CLI-level override
    let effective_provider = job.provider.as_deref().or(provider_override);
    apply_completion_limit(
        &mut loaded_config,
        effective_provider,
        args.sampling.max_tokens.or(job.max_tokens),
    );

    // Step 6: Bootstrap runtime
    let tools = if answer.as_ref().is_some_and(AnswerSpec::is_proposal) {
        // A proposal is data. Avoid launching external programs or loading
        // skills even if the normal tool set includes an executable namesake.
        loaded_config.mcp_servers.clear();
        loaded_config.skills = None;
        Some(Vec::new())
    } else {
        job.tools.as_deref().map(expand_tools)
    };
    let rt = CliRuntime::from_config(
        loaded_config,
        config_path,
        effective_provider,
        &[],
        tools.as_deref(),
    )
    .await?;

    // Step 7: Build and execute the prompt
    let mut prompt = rt.ai.prompt(&message).system(&system_prompt);
    if !sampling.is_empty() {
        prompt = prompt.sampling(sampling);
    }
    if let Some(names) = tools {
        prompt = prompt.only_tools(&names);
    }

    // Apply provider override if the job specifies one and it differs from default
    if let Some(provider_name) = &job.provider {
        prompt = prompt.provider(provider_name);
    }

    // Apply max_tool_rounds from args, then job config
    if let Some(max) = args.max_rounds.or(job.max_tool_rounds) {
        prompt = prompt.max_tool_rounds(max);
    }

    let result = finish_job(&rt, prompt, answer, args, output, &message, &system_prompt).await;
    // A failed extraction still needs to drain the runtime. Keep the
    // original diagnostic if shutdown also fails.
    result.and(rt.shutdown().await)
}

async fn finish_job(
    rt: &CliRuntime,
    prompt: PromptBuilder,
    spec: Option<AnswerSpec>,
    args: &RunJobArgs,
    output: &OutputWriter,
    message: &str,
    system_prompt: &str,
) -> Result<(), CliError> {
    let (response, answer) = match spec {
        Some(spec) => {
            let proposal = spec.is_proposal();
            let (mut response, value) = prompt.extract_with_spec(spec).await?;
            // Plain output and session history both use the validated answer.
            response.text = value.to_string();
            let answer = if proposal {
                Answer::ToolCall(value)
            } else {
                Answer::Value(value)
            };
            (response, Some(answer))
        }
        None => (prompt.collect().await?, None),
    };

    match output.mode() {
        OutputMode::Json => {
            output.write_json(&JobResponse {
                metadata: ResponseMetadata::from(&response),
                job: &args.name,
                answer: answer.unwrap_or(Answer::Text(&response.text)),
                token_count: response.token_count,
            })?;
        }
        OutputMode::Plain => {
            output.write_line(&response.text)?;
        }
    }

    if let Some(ref session_name) = args.session {
        let conn = rt.connection().await?;
        let session = crate::memory::persistence::resolve_session(&conn, session_name).await?;

        let conversation_id = if let Some(info) = session {
            info.conversation_id
        } else {
            let agent_id = crate::types::AgentId::new();
            crate::memory::persistence::create_session(
                &conn,
                session_name,
                &agent_id,
                Some(system_prompt),
                None,
            )
            .await?
        };

        let user_msg = crate::messages::Message::user(message);
        let assistant_msg = crate::messages::Message::assistant(&response.text);
        crate::memory::persistence::save_message(&conn, &conversation_id, &user_msg).await?;
        // Compaction summaries are stored where they happened, so the
        // session records that — and what — the model was told it forgot.
        for record in &response.compactions {
            crate::memory::persistence::save_message(&conn, &conversation_id, &record.as_message())
                .await?;
        }
        crate::memory::persistence::save_message(&conn, &conversation_id, &assistant_msg).await?;
        crate::memory::persistence::touch_session(&conn, session_name).await?;
    }

    Ok(())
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
