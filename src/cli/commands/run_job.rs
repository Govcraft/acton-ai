//! The `run-job` command -- execute named jobs with agentic loops.
//!
//! Jobs are defined in the config file and support autonomous tool use
//! until the agent decides the work is complete.

use super::job::{self, JobFlags};
use super::sampling::SamplingArgs;
use crate::cli::chat_session;
use crate::cli::error::CliError;
use crate::cli::output::{OutputMode, OutputWriter, ResponseMetadata};
use crate::cli::run_record::RecordTo;
use crate::cli::{stopping, ConfigSource};
use crate::error::ActonAIError;
use crate::facade::ActonAI;
use crate::job::once::Answer;
use crate::job::{Job, JobAnswer, JobEnding, JobFiles, JobFinished, JobInput};
use crate::memory::persistence::{self, PersistenceConfig};
use crate::messages::Content;
use crate::stream::CollectedResponse;
use crate::types::TurnId;
use acton_reactive::prelude::runtime::sync::CancellationToken;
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

/// Execute the run-job command.
pub async fn execute<'a>(
    args: &RunJobArgs,
    output: &OutputWriter,
    config_path: impl Into<ConfigSource<'a>>,
    provider_override: Option<&str>,
    trust: &crate::cli::trust::TrustArgs,
) -> Result<(), CliError> {
    // Read before anything is launched: a mistyped path should cost nothing.
    let images = super::attached(&args.images)?;
    let ended = stopping::runs_are_ended();

    let flags = JobFlags {
        name: &args.name,
        command: "run-job",
        provider: provider_override,
        sampling: &args.sampling,
        extra_body: args.extra_body.as_ref(),
        max_rounds: args.max_rounds,
        schema: args.schema.as_deref(),
        tools: args.tools.as_deref(),
        memory: args.memory,
        date: args.date,
        at_once: 1,
    };
    let starting = job::start(&flags, config_path.into(), trust);
    // Nothing has been asked of a model yet, so there is nothing to keep.
    let started = stopping::unless(&ended, starting)
        .await
        .ok_or_else(ActonAIError::turn_cancelled)??;
    let result = run(args, images, output, &started, &ended).await;
    // A failed run still needs to drain the runtime. Its own failure is the
    // one to report if the shutdown fails as well.
    result.and(started.stop().await)
}

/// Gives the started job its input, and reports what came of it.
async fn run(
    args: &RunJobArgs,
    images: Vec<crate::messages::Image>,
    output: &OutputWriter,
    started: &job::Started,
    ended: &CancellationToken,
) -> Result<(), CliError> {
    let job = &started.job;
    let id = TurnId::new();
    // On a thread of its own: whoever writes to the pipe may take their
    // time, and Ctrl+C has to be heard meanwhile.
    let reading = tokio::task::spawn_blocking(piped);
    let piped = stopping::unless(ended, reading)
        .await
        .ok_or_else(ActonAIError::turn_cancelled)?
        .map_err(io::Error::from)??;
    let mut input = piped
        .map_or_else(JobInput::new, JobInput::text)
        .named(id.clone());
    for (key, value) in &args.params {
        input = input.param(key, value);
    }
    for image in images {
        input = input.image(image);
    }
    // Said before the session is opened: a run with no input makes none.
    let message = job.message(&input)?;

    // A session's database is opened before the model is called, so one
    // that will not open fails the run before anything is paid for, and
    // before there is an answer on stdout for the failure to follow.
    let session = match &args.session {
        None => None,
        Some(name) => Some(Session::open(name, &started.db_path, job.engine()).await?),
    };

    let to = RecordTo::decide(
        args.record.as_deref().or(started.record.as_deref()),
        args.trajectory.as_deref(),
        &args.name,
        &id,
    );
    let ran = job.run_until(to.laid_on(input), ended).await?;

    let JobFinished {
        ending,
        response,
        files,
        record_error,
        ..
    } = ran;
    // A run keeps a record of itself either way. That it could not matters
    // here only when somebody asked for one.
    let record_error = record_error.filter(|_| to.asked());
    let answered = match (ending, response) {
        (JobEnding::Answered(answer), Some(response)) => Ok((answer, response)),
        (JobEnding::Failed(error), _) => Err(error.into()),
        (JobEnding::Stopped | JobEnding::Answered(_), _) => {
            Err(CliError::from(ActonAIError::turn_cancelled()))
        }
    };
    let (answer, response) = match answered {
        Ok(answered) => answered,
        Err(error) => {
            // The run's own failure is the one to exit with. Say where its
            // record went, or that there is none.
            for line in lines(&files) {
                let _ = output.status(&line);
            }
            if let Some(unwritten) = record_error {
                let _ = output.error(&unwritten);
            }
            return Err(error);
        }
    };
    // The answer was paid for, so it is printed whatever became of the
    // record. A record that could not be written still fails the command,
    // after the answer is out.
    report(Finished {
        session: session.as_ref(),
        response: &response,
        answer: &answer,
        job,
        output,
        message: &message,
        files: &files,
        record_error: record_error.as_deref(),
    })
    .await?;
    match record_error {
        Some(unwritten) => Err(CliError::after_answer(CliError::request(unwritten))),
        None => Ok(()),
    }
}

/// What was piped or redirected to the command, if anything was.
fn piped() -> Result<Option<String>, CliError> {
    if OutputWriter::stdin_is_tty() {
        return Ok(None);
    }
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let trimmed = input.trim();
    Ok((!trimmed.is_empty()).then(|| trimmed.to_string()))
}

/// One line per file the run left, for the terminal.
fn lines(files: &JobFiles) -> Vec<String> {
    [("record", &files.record), ("trajectory", &files.trajectory)]
        .into_iter()
        .filter_map(|(what, path)| {
            path.as_ref()
                .map(|path| format!("{what}: {}", path.display()))
        })
        .collect()
}

/// The session a run's exchange is kept in, open since before the run.
struct Session<'a> {
    name: &'a str,
    connection: libsql::Connection,
    /// Where the time a session was last used is read from.
    clock: &'a ActonAI,
}

impl<'a> Session<'a> {
    /// Takes the session for this run and opens its database.
    ///
    /// A session that a chat or another run has open is refused: two
    /// writers would mix their turns in one history. The store that has
    /// the claim stops with the runtime, after this run has saved.
    async fn open(name: &'a str, db_path: &str, ai: &'a ActonAI) -> Result<Self, CliError> {
        let mut runtime = ai.runtime().clone();
        let time = ai.time_source().clone();
        let store = chat_session::start_store(&mut runtime, time, db_path).await?;
        let Some(claimed) = chat_session::claim(&store, name).await? else {
            return Err(chat_session::open_elsewhere(
                name,
                &crate::cli::program_name(),
            ));
        };
        if let Some(why) = claimed.unprotected {
            tracing::warn!(
                session = name,
                "the session is not kept to one process: {why}"
            );
        }
        let (_db, connection) = persistence::connect(&PersistenceConfig::new(db_path)).await?;
        Ok(Self {
            name,
            connection,
            clock: ai,
        })
    }
}

impl Session<'_> {
    /// Stores the prompt, any compaction summaries and the answer.
    async fn keep(
        &self,
        system_prompt: &str,
        message: &Content,
        response: &CollectedResponse,
    ) -> Result<(), CliError> {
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
        persistence::touch_session(conn, self.name, self.clock.now()).await?;
        Ok(())
    }
}

/// A job that ran to an answer, and where that answer goes.
struct Finished<'a> {
    /// The session the exchange is kept in, when the run named one.
    session: Option<&'a Session<'a>>,
    response: &'a CollectedResponse,
    answer: &'a JobAnswer,
    job: &'a Job,
    output: &'a OutputWriter,
    /// The rendered prompt and any images sent with it, kept for the session.
    message: &'a Content,
    /// The files the run left behind, when it kept a record.
    files: &'a JobFiles,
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
        answer,
        job,
        output,
        message,
        files,
        record_error,
    } = finished;
    let unkept = match session {
        Some(session) => {
            let system_prompt = job.system_prompt();
            session.keep(&system_prompt, message, response).await.err()
        }
        None => None,
    };
    let session_error = unkept.as_ref().map(ToString::to_string);

    match output.mode() {
        OutputMode::Json => {
            output.write_json(&JobResponse {
                metadata: ResponseMetadata::from(response),
                job: &job.facts().job,
                answer: answer.into(),
                token_count: response.token_count,
                record: files.record.as_deref(),
                trajectory: files.trajectory.as_deref(),
                record_error,
                session_error: session_error.as_deref(),
            })?;
        }
        OutputMode::Plain => {
            output.write_line(&response.text)?;
            if !output.is_quiet() {
                for line in lines(files) {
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
}
