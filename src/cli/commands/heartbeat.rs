//! The `heartbeat` command — autonomous wake-up cycle.
//!
//! The heartbeat reviews stored heartbeat entries, references session
//! context, executes due tasks autonomously, and outputs a JSON activity
//! report. One pass is `run_pass`: `acton-ai heartbeat` runs one against the
//! runtime's current time and exits, and `acton-ai serve` runs one per tick,
//! against the tick's time.

use acton_reactive::prelude::runtime::sync::CancellationToken;
use serde::Serialize;

use crate::cli::chat_ui::chats_view::{place_said, who_answers};
use crate::cli::error::CliError;
use crate::cli::output::OutputWriter;
use crate::cli::runtime::CliRuntime;
use crate::cli::ConfigSource;
use crate::clock::EventTime;
use crate::config::conversation::ConversationSettings;
use crate::error::ActonAIError;
use crate::job::once::{self, Ending, Once};
use crate::llm::SamplingParams;
use crate::memory::persistence;
use crate::messages::Message;
use crate::session::note::{self, AnsweredBy};

/// Options for the heartbeat command.
#[derive(Debug, clap::Args)]
pub struct HeartbeatArgs {
    /// Only process entries for this session.
    #[arg(long)]
    pub session: Option<String>,
}

/// Result of executing a single heartbeat entry.
#[derive(Debug, Serialize)]
struct EntryResult {
    /// The heartbeat entry ID that was processed.
    entry_id: String,
    /// The session this entry belongs to.
    session_name: String,
    /// The task summary from the entry.
    summary: String,
    /// Whether execution succeeded: `"ok"` or `"error"`.
    status: String,
    /// The LLM response text (if successful).
    #[serde(skip_serializing_if = "Option::is_none")]
    response_text: Option<String>,
    /// Number of tokens consumed.
    token_count: usize,
    /// Error message (if execution failed).
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

/// Top-level JSON report emitted by the heartbeat command.
#[derive(Debug, Serialize)]
pub(crate) struct HeartbeatReport {
    /// ISO 8601 timestamp of when the heartbeat ran.
    ///
    /// The time the pass acted on: the tick's time under `serve`, the
    /// runtime's current time for a one-shot `heartbeat`. It is also what
    /// "due" was decided against and what each entry's `last_run` records.
    timestamp: String,
    /// The tick this pass handled, when it was started by one.
    ///
    /// Joins a report to its line in the tick journal.
    #[serde(skip_serializing_if = "Option::is_none")]
    tick: Option<u64>,
    /// How many entries were processed.
    entries_processed: usize,
    /// How many due entries were left unattempted because the runtime stopped
    /// admitting turns partway through — a SIGTERM or a remote `drain`.
    ///
    /// Distinct from a failure: these entries are still due, and the next
    /// heartbeat will pick them up untouched.
    #[serde(default)]
    entries_deferred: usize,
    /// Per-entry results.
    results: Vec<EntryResult>,
}

/// Execute the heartbeat command.
pub async fn execute<'a>(
    args: &HeartbeatArgs,
    output: &OutputWriter,
    config_path: impl Into<ConfigSource<'a>>,
    provider_override: Option<&str>,
    trust: &crate::cli::trust::TrustArgs,
) -> Result<(), CliError> {
    let rt = CliRuntime::new(config_path, provider_override, &[], trust).await?;
    let report = run_pass(&rt, args.session.as_deref(), rt.ai.now(), None, output).await?;
    output.write_json(&report)?;

    rt.shutdown().await?;
    Ok(())
}

/// Runs every entry due at `at`, and reports what happened.
///
/// `at` is the only time the pass reads: it decides which entries are due and
/// is recorded as their `last_run`. Passing a tick's time rather than reading
/// the clock is what makes a pass for a late or replayed tick do what it
/// would have done on time.
pub(crate) async fn run_pass(
    rt: &CliRuntime,
    session: Option<&str>,
    at: EventTime,
    tick: Option<u64>,
    output: &OutputWriter,
) -> Result<HeartbeatReport, CliError> {
    let conn = rt.connection().await?;

    // Query due entries — either all or filtered by session.
    let entries = if let Some(session_name) = session {
        persistence::list_entries_for_session(&conn, session_name, at).await?
    } else {
        persistence::list_due_entries(&conn, at).await?
    };

    let _ = output.status(&format!("heartbeat: {} due entries found", entries.len()));

    let mut results = Vec::with_capacity(entries.len());
    let mut deferred = 0_usize;

    for entry in &entries {
        // Checked between entries, never inside one: SIGTERM (or a remote
        // `acton-ai drain`) closes admission, and the entry already running
        // finishes. Stopping here rather than letting the next prompt be
        // refused is the difference between a report that says "deferred" and
        // one that says "error" about work nobody attempted.
        if !rt.ai.admission_state().admits() {
            deferred = entries.len().saturating_sub(results.len());
            let _ = output.status(&format!(
                "heartbeat: no longer admitting turns; {deferred} entry(s) left for the next run"
            ));
            break;
        }
        let result = process_entry(rt, &conn, entry, at, output).await;
        results.push(result);
    }

    Ok(HeartbeatReport {
        timestamp: at.to_rfc3339(),
        tick,
        entries_processed: results.len(),
        entries_deferred: deferred,
        results,
    })
}

/// Build the system prompt for a heartbeat task execution.
fn build_system_prompt(entry_summary: &str, history_context: &str) -> String {
    format!(
        "You are an autonomous agent executing a scheduled heartbeat task.\n\
         \n\
         ## Task\n\
         {entry_summary}\n\
         \n\
         ## Conversation Context\n\
         {history_context}\n\
         \n\
         ## Instructions\n\
         - Execute the task described above using the tools available to you.\n\
         - Be concise and report what you did.\n\
         - If the task cannot be completed, explain why."
    )
}

/// Format conversation history into a context string for the system prompt.
fn format_history_context(messages: &[crate::messages::Message]) -> String {
    if messages.is_empty() {
        return "(no prior conversation history)".to_string();
    }

    // Include the most recent messages to stay within reasonable context limits.
    const MAX_HISTORY_MESSAGES: usize = 20;
    let start = messages.len().saturating_sub(MAX_HISTORY_MESSAGES);
    let recent = &messages[start..];

    let mut context = String::new();
    for msg in recent {
        let role = match msg.role {
            crate::messages::MessageRole::System => "system",
            crate::messages::MessageRole::User => "user",
            crate::messages::MessageRole::Assistant => "assistant",
            crate::messages::MessageRole::Tool => "tool",
        };
        context.push_str(&format!("[{role}]: {}\n", msg.content.to_transcript()));
    }
    context
}

/// Process a single heartbeat entry: resolve session, load context, execute via LLM,
/// and update the database.
async fn process_entry(
    rt: &CliRuntime,
    conn: &libsql::Connection,
    entry: &persistence::HeartbeatEntry,
    at: EventTime,
    output: &OutputWriter,
) -> EntryResult {
    let _ = output.status(&format!(
        "  processing entry {} (session: {})",
        entry.id, entry.session_name
    ));

    // Attempt the full execution pipeline; capture errors as entry-level failures.
    match execute_entry(rt, conn, entry).await {
        Ok((response_text, token_count)) => {
            // Update the database based on the schedule.
            let db_result = update_entry_status(conn, entry, at).await;
            if let Err(e) = db_result {
                let _ = output.error(&format!(
                    "failed to update entry {} after run: {e}",
                    entry.id
                ));
            }

            EntryResult {
                entry_id: entry.id.clone(),
                session_name: entry.session_name.clone(),
                summary: entry.summary.clone(),
                status: "ok".to_string(),
                response_text: Some(response_text),
                token_count,
                error: None,
            }
        }
        Err(e) => EntryResult {
            entry_id: entry.id.clone(),
            session_name: entry.session_name.clone(),
            summary: entry.summary.clone(),
            status: "error".to_string(),
            response_text: None,
            token_count: 0,
            error: Some(e.to_string()),
        },
    }
}

/// Execute the LLM prompt for a single heartbeat entry.
///
/// The run is made the way a job's is, so a tool that panics fails its own
/// entry and the pass goes on with the next. It keeps no record of its own.
///
/// Returns the response text and token count on success.
async fn execute_entry(
    rt: &CliRuntime,
    conn: &libsql::Connection,
    entry: &persistence::HeartbeatEntry,
) -> Result<(String, usize), CliError> {
    // Resolve session to get the conversation ID.
    let session_info = match persistence::resolve_session(conn, &entry.session_name).await? {
        Some(info) => info,
        None => {
            let available = persistence::list_sessions(conn)
                .await
                .map(|rows| rows.into_iter().map(|s| s.name).collect())
                .unwrap_or_default();
            return Err(CliError::session_not_found(&entry.session_name, available));
        }
    };

    // Load conversation history for context.
    let messages =
        persistence::load_conversation_messages(conn, &session_info.conversation_id).await?;

    stays_where_it_is(rt, conn, &entry.session_name, &session_info, &messages).await?;

    let history_context = format_history_context(&messages);
    let system_prompt = build_system_prompt(&entry.summary, &history_context);

    // The user-facing message is the entry summary itself.
    let run = Once {
        ai: &rt.ai,
        prompt: rt.ai.prompt(&entry.summary).system(system_prompt),
        answer: None,
        recording: None,
        // A signal ends the whole command, and a drain lets the entry in
        // hand finish, so nothing stops one run by itself.
        stop: CancellationToken::new(),
    };
    match once::run(run, |_| ()).await.ending {
        Ending::Answered(response, _) => Ok((response.text, response.token_count)),
        Ending::Failed(error) => Err(error.into()),
        Ending::Stopped => Err(ActonAIError::turn_cancelled().into()),
    }
}

/// Makes sure that this run's provider is no news to the chat an entry reads.
///
/// The entry's prompt holds what was said in the chat, and nobody is there to
/// ask whether it may go somewhere else than until now.
///
/// # Errors
///
/// When the chat is known to have been somewhere else, and nobody has named
/// the provider for this run or moved the chat to it.
async fn stays_where_it_is(
    rt: &CliRuntime,
    conn: &libsql::Connection,
    name: &str,
    session: &persistence::SessionInfo,
    said: &[Message],
) -> Result<(), CliError> {
    let providers = rt.ai.providers();
    let Some(provider) = providers.iter().find(|provider| provider.is_default) else {
        return Ok(());
    };
    let named = rt.named_provider().map(ToString::to_string);
    let kept = persistence::session_settings(conn, name).await?;
    let settings =
        ConversationSettings::read(kept.as_deref()).asked_for(named, SamplingParams::default());
    if said.is_empty() || settings.agreed_to(provider) {
        return Ok(());
    }
    let notes = persistence::load_turn_notes(conn, &session.conversation_id).await?;
    let notes: Vec<_> = notes.iter().filter_map(note::read).collect();
    let answering = AnsweredBy::of(provider);
    let place = note::new_place(&answering, note::latest(said, &notes).as_ref())
        .map(|place| place.knowing(&notes));
    let Some(place) = place.filter(|place| place.leaves().is_some()) else {
        return Ok(());
    };
    let [was, _] = place_said(name, &place);
    let program = crate::cli::program_name();
    Err(CliError::configuration(format!(
        "{was} This entry would take what was said in it to {}. Nothing was sent. To agree, \
         name the provider: `{program} --provider NAME heartbeat`, and the same with `serve`. \
         Or open the chat with `{program} chat --session {name}`, say yes, and send a message.",
        who_answers(&place)
    )))
}

/// Update the heartbeat entry in the database after a successful run.
async fn update_entry_status(
    conn: &libsql::Connection,
    entry: &persistence::HeartbeatEntry,
    ran_at: EventTime,
) -> Result<(), CliError> {
    let is_once = entry
        .schedule
        .as_deref()
        .is_some_and(|s| s.eq_ignore_ascii_case("once"));

    if is_once {
        persistence::complete_entry(conn, &entry.id).await?;
    } else {
        // Recurring: mark as run, clear next_due so it becomes due again next cycle.
        persistence::update_entry_after_run(conn, &entry.id, None, ran_at).await?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::output::OutputMode;
    use crate::cli::trust::TrustArgs;
    use crate::config::ApprovalMode;
    use crate::llm::{ClientRequest, LLMClient, LLMClientResponse, LLMError, ProviderConfig};
    use crate::messages::{Message, StopReason, ToolCall, ToolDefinition};
    use crate::types::AgentId;
    use std::sync::Arc;

    /// Calls `breaks` when asked to break, and answers anything else.
    #[derive(Debug)]
    struct BreaksWhenAsked;

    #[async_trait::async_trait]
    impl LLMClient for BreaksWhenAsked {
        async fn send_request(
            &self,
            request: ClientRequest<'_>,
        ) -> Result<LLMClientResponse, LLMError> {
            let asked = request
                .messages
                .last()
                .map(|last| last.content.to_transcript());
            if asked.as_deref() != Some("Break") {
                return Ok(LLMClientResponse::new("Fine.", StopReason::EndTurn));
            }
            let mut asks = LLMClientResponse::new("", StopReason::ToolUse);
            asks.tool_calls = vec![ToolCall {
                id: "call".to_string(),
                name: "breaks".to_string(),
                arguments: serde_json::json!({}),
            }];
            Ok(asks)
        }

        fn provider_name(&self) -> &'static str {
            "scripted"
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_tool_that_panics_fails_its_own_entry_and_no_other() {
        let folder = tempfile::tempdir().expect("a folder");
        let file = folder.path().join("acton-ai.toml");
        let database = folder.path().join("chats.db");
        let config = format!(
            "[persistence]\ndb_path = {database:?}\n[sandbox]\nenabled = false\n\
             [providers.unused]\ntype = \"ollama\"\nmodel = \"none\"\n\
             base_url = \"http://127.0.0.1:9\"\n"
        );
        std::fs::write(&file, config).expect("the file is written");
        let trust = TrustArgs {
            workspace: Some(folder.path().to_path_buf()),
            approval: Some(ApprovalMode::Auto),
            trust_project_config: false,
        };
        let breaks = ToolDefinition::new(
            "breaks",
            "For this test",
            serde_json::json!({"type": "object", "properties": {}}),
        );
        let rt = CliRuntime::with_builder(Some(&file), Some("mine"), &[], &trust, |builder| {
            builder
                .provider_client(
                    "mine",
                    ProviderConfig::custom("scripted-model"),
                    Arc::new(BreaksWhenAsked),
                )
                .with_tool(breaks, |_| async { panic!("this tool broke") })
        })
        .await
        .expect("it launches");
        let conn = rt.connection().await.expect("it opens");
        let agent = AgentId::new();
        let made = persistence::create_session(&conn, "main", &agent, None, None);
        made.await.expect("a session");
        let at = |hour: u8| {
            EventTime::parse_rfc3339(&format!("2026-12-28T0{hour}:00:00Z")).expect("a time")
        };
        // The oldest runs first.
        for (summary, created) in [("Break", 1), ("Look", 2)] {
            let entry = persistence::create_heartbeat_entry(
                &conn,
                "main",
                summary,
                Some("once"),
                None,
                at(created),
            );
            entry.await.expect("an entry");
        }

        let quiet = OutputWriter::new(OutputMode::Json);
        let report = run_pass(&rt, None, at(3), None, &quiet).await;

        let report = report.expect("a report");
        let [broke, looked] = &report.results[..] else {
            panic!("{report:?}");
        };
        assert_eq!((&*broke.summary, &*broke.status), ("Break", "error"));
        let why = broke.error.as_deref().expect("a reason");
        assert!(why.contains("this tool broke"), "{why}");
        assert_eq!((&*looked.summary, &*looked.status), ("Look", "ok"));
        assert_eq!(looked.response_text.as_deref(), Some("Fine."));
        // Only what was done is off the list.
        let left = persistence::list_due_entries(&conn, at(4)).await;
        let left: Vec<_> = left
            .expect("a list")
            .into_iter()
            .map(|e| e.summary)
            .collect();
        assert_eq!(left, ["Break"]);
        rt.shutdown().await.expect("it stops");
    }

    #[test]
    fn build_system_prompt_contains_task_and_context() {
        let prompt = build_system_prompt("Check disk usage", "user: hi\nassistant: hello");
        assert!(prompt.contains("Check disk usage"));
        assert!(prompt.contains("user: hi"));
        assert!(prompt.contains("autonomous agent"));
    }

    #[test]
    fn format_history_context_empty() {
        let context = format_history_context(&[]);
        assert_eq!(context, "(no prior conversation history)");
    }

    #[test]
    fn format_history_context_formats_roles() {
        let messages = vec![Message::user("hello"), Message::assistant("hi there")];

        let context = format_history_context(&messages);
        assert!(context.contains("[user]: hello"));
        assert!(context.contains("[assistant]: hi there"));
    }

    #[test]
    fn format_history_context_truncates_long_history() {
        let messages: Vec<Message> = (0..30)
            .map(|i| Message::user(format!("message {i}")))
            .collect();

        let context = format_history_context(&messages);
        // Should not contain early messages (0-9), should contain recent ones (10-29).
        assert!(!context.contains("message 0\n"));
        assert!(context.contains("message 29"));
    }

    #[test]
    fn heartbeat_report_serializes_to_json() {
        let report = HeartbeatReport {
            timestamp: "2026-03-18T12:00:00+00:00".to_string(),
            tick: None,
            entries_processed: 1,
            entries_deferred: 0,
            results: vec![EntryResult {
                entry_id: "hb_123".to_string(),
                session_name: "main".to_string(),
                summary: "Check disk".to_string(),
                status: "ok".to_string(),
                response_text: Some("Disk is fine.".to_string()),
                token_count: 42,
                error: None,
            }],
        };

        let json = serde_json::to_string(&report).expect("serialization should succeed");
        assert!(json.contains("\"entries_processed\":1"));
        // A consumer distinguishing "failed" from "not attempted" reads this
        // field, so it is on the wire even when nothing was deferred.
        assert!(json.contains("\"entries_deferred\":0"), "{json}");
        assert!(json.contains("\"status\":\"ok\""));
        // error field should be absent due to skip_serializing_if
        assert!(!json.contains("\"error\""));
    }

    #[test]
    fn entry_result_error_variant_includes_error_field() {
        let result = EntryResult {
            entry_id: "hb_456".to_string(),
            session_name: "test".to_string(),
            summary: "Run backup".to_string(),
            status: "error".to_string(),
            response_text: None,
            token_count: 0,
            error: Some("session not found".to_string()),
        };

        let json = serde_json::to_string(&result).expect("serialization should succeed");
        assert!(json.contains("\"error\":\"session not found\""));
        assert!(!json.contains("\"response_text\""));
    }
}
