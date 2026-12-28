//! The `session` command — manage persistent sessions.
//!
//! Subcommands for listing, inspecting, and deleting sessions.

use crate::actor_host::ActorHost;
use crate::cli::chat_records::{self, Gone};
use crate::cli::chat_session;
use crate::cli::error::CliError;
use crate::cli::output::{OutputMode, OutputWriter};
use crate::cli::typed;
use crate::cli::ConfigSource;
use crate::clock::TimeSource;
use crate::memory::persistence::{
    self, list_sessions, load_conversation_messages, resolve_session, SessionInfo,
};
use crate::memory::{list_session_summaries, session_entries, PersistenceConfig, SessionSummary};
use crate::messages::Message;
use crate::types::ConversationId;
use acton_reactive::prelude::ActorHandle;
use libsql::Connection;
use serde::Serialize;
use std::collections::HashMap;

/// Maximum number of recent messages to display in `session show`.
const SHOW_MESSAGE_LIMIT: usize = 10;

/// Session management subcommands.
#[derive(Debug, clap::Args)]
pub struct SessionArgs {
    #[command(subcommand)]
    pub command: SessionCommand,
}

/// Available session subcommands.
#[derive(Debug, clap::Subcommand)]
pub enum SessionCommand {
    /// List all sessions.
    List,
    /// Show details for a session.
    Show {
        /// Session name.
        name: String,
    },
    /// Delete a session and its conversation history.
    Delete {
        /// Session name.
        name: String,
        /// Skip confirmation prompt.
        #[arg(long)]
        force: bool,
    },
}

/// JSON envelope for `session show`.
#[derive(Serialize)]
struct SessionShowResponse {
    #[serde(flatten)]
    session: SessionInfo,
    recent_messages: Vec<MessageSummary>,
}

/// What `session delete` says as JSON.
#[derive(Serialize)]
struct SessionDeletedResponse<'a> {
    deleted: &'a str,
    conversation_id: &'a ConversationId,
    records_deleted: usize,
    /// The records of the runs that `/again` made of its turns.
    runs_deleted: usize,
    /// The turns whose changed files were kept.
    kept_changes_deleted: usize,
    /// The file an earlier version kept for every session of this name. It
    /// is left, and can hold messages typed in this one.
    typed_messages_left: Option<&'a std::path::Path>,
}

/// Compact message representation for JSON output.
#[derive(Serialize)]
struct MessageSummary {
    role: String,
    content: String,
}

impl From<&Message> for MessageSummary {
    fn from(msg: &Message) -> Self {
        Self {
            role: msg.role.to_string(),
            content: msg.content.to_transcript().into_owned(),
        }
    }
}

/// Execute the session command.
pub async fn execute<'a>(
    args: &SessionArgs,
    output: &OutputWriter,
    config_path: impl Into<ConfigSource<'a>>,
    _provider_override: Option<&str>,
) -> Result<(), CliError> {
    let db_path = config_path.into().session_db()?;

    match &args.command {
        SessionCommand::List => execute_list(&open_session_db(&db_path).await?, output).await,
        SessionCommand::Show { name } => {
            execute_show(&open_session_db(&db_path).await?, output, name).await
        }
        SessionCommand::Delete { name, force } => delete(&db_path, output, name, *force).await,
    }
}

/// Open a database connection without bootstrapping the full LLM runtime.
async fn open_session_db(db_path: &str) -> Result<Connection, CliError> {
    let config = PersistenceConfig::new(db_path);
    let (_db, conn) = persistence::connect(&config).await?;
    Ok(conn)
}

/// List all sessions.
async fn execute_list(conn: &Connection, output: &OutputWriter) -> Result<(), CliError> {
    let sessions = list_session_summaries(conn).await?;

    if sessions.is_empty() {
        output.status("No sessions found.")?;
        return Ok(());
    }

    match output.mode() {
        OutputMode::Json => {
            output.write_json(&list_sessions(conn).await?)?;
        }
        OutputMode::Plain => {
            for line in session_table(&sessions) {
                output.write_line(&line)?;
            }
        }
    }

    Ok(())
}

/// The session list as lines of a table.
///
/// The project column is last because a path is the one value with no
/// useful width to pad to. A session somebody named has no project and
/// shows a dash there.
///
/// What a person went back from is listed under the chat that goes on from
/// it, a little to the right.
fn session_table(sessions: &[SessionSummary]) -> Vec<String> {
    let entries = session_entries(sessions);
    let mut earlier: HashMap<&str, Vec<&SessionSummary>> = HashMap::new();
    for entry in &entries {
        if let Some(now) = entry.under {
            earlier.entry(&now.name).or_default().push(entry.session);
        }
    }
    let row = |name: &str, s: &SessionSummary| {
        format!(
            "{name:<20} {:>8}  {:<20} {:<20} {}",
            s.message_count,
            s.created_at,
            s.last_active,
            s.project.as_deref().unwrap_or("-")
        )
    };
    let mut lines = vec![
        format!(
            "{:<20} {:>8}  {:<20} {:<20} {}",
            "NAME", "MESSAGES", "CREATED", "LAST ACTIVE", "PROJECT"
        ),
        "-".repeat(80),
    ];
    for entry in entries.iter().filter(|entry| entry.under.is_none()) {
        let now = entry.session;
        lines.push(row(&now.name, now));
        let before = earlier.get(now.name.as_str()).into_iter().flatten();
        lines.extend(before.map(|before| row(&format!("  {}", before.name), before)));
    }
    lines
}

/// Show details for a single session.
async fn execute_show(
    conn: &Connection,
    output: &OutputWriter,
    name: &str,
) -> Result<(), CliError> {
    let session = resolve_session(conn, name).await?.ok_or_else(|| {
        // `ok_or_else` is sync, so we can't run the async list_sessions
        // here. Pass an empty available list — the hint still tells the
        // user how to list sessions.
        CliError::session_not_found(name, Vec::new())
    })?;

    // Load recent messages
    let all_messages = load_conversation_messages(conn, &session.conversation_id).await?;
    let recent: Vec<&Message> = all_messages
        .iter()
        .rev()
        .take(SHOW_MESSAGE_LIMIT)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();

    match output.mode() {
        OutputMode::Json => {
            let response = SessionShowResponse {
                session,
                recent_messages: recent.iter().map(|m| MessageSummary::from(*m)).collect(),
            };
            output.write_json(&response)?;
        }
        OutputMode::Plain => {
            output.write_line(&format!("Session:      {}", session.name))?;
            if let Some(ref project) = session.project {
                output.write_line(&format!("Project:      {project}"))?;
            }
            output.write_line(&format!("Agent ID:     {}", session.agent_id))?;
            output.write_line(&format!("Conversation: {}", session.conversation_id))?;
            if let Some(ref prompt) = session.system_prompt {
                output.write_line(&format!("System:       {prompt}"))?;
            }
            output.write_line(&format!("Created:      {}", session.created_at))?;
            output.write_line(&format!("Last active:  {}", session.last_active))?;
            output.write_line(&format!("Messages:     {}", session.message_count))?;

            if !recent.is_empty() {
                output.write_line("")?;
                output.write_line(&format!("--- Last {} messages ---", recent.len()))?;
                for msg in &recent {
                    let role = msg.role.to_string();
                    // Truncate long content for display
                    let content = truncate_for_display(&msg.content.to_transcript(), 120);
                    output.write_line(&format!("[{role}] {content}"))?;
                }
            }
        }
    }

    Ok(())
}

/// Delete a session after verifying it exists.
///
/// The store deletes it, so the rule on sessions that are open elsewhere
/// is the store's and the same for every program on the database.
async fn delete(
    db_path: &str,
    output: &OutputWriter,
    name: &str,
    force: bool,
) -> Result<(), CliError> {
    let (_host, mut runtime) = ActorHost::launch().await?;
    let deleted = async {
        let store = chat_session::start_store(&mut runtime, TimeSource::system(), db_path).await?;
        delete_from(&store, name, force).await
    }
    .await;
    let stopped = runtime.shutdown_all().await;
    let conversation = deleted?;
    let left = typed::left_by_an_earlier_version(name).await;
    let of_earlier = left.as_deref().map(|left| said_of_earlier(name, left));
    let gone = match (
        chat_records::remove(db_path, &conversation).await,
        &of_earlier,
    ) {
        (Ok(gone), _) => gone,
        // Nothing mentions that file again either.
        (Err(error), Some(said)) => return Err(CliError::request(format!("{error}\n{said}"))),
        (Err(error), None) => return Err(error),
    };
    match output.mode() {
        OutputMode::Json => output.write_json(&SessionDeletedResponse {
            deleted: name,
            conversation_id: &conversation,
            records_deleted: gone.turns,
            runs_deleted: gone.runs,
            kept_changes_deleted: gone.kept_files,
            typed_messages_left: left.as_deref(),
        })?,
        OutputMode::Plain => {
            let and_records = also_gone(gone);
            output.status(&format!("Deleted session '{name}'.{and_records}"))?;
            if let Some(said) = &of_earlier {
                output.status(said)?;
            }
        }
    }
    stopped.map_err(|error| {
        CliError::request(format!(
            "the session is deleted, but the session store did not stop cleanly: {error}"
        ))
    })
}

/// What to say of the file `left` that an earlier version kept for the
/// sessions named `name`.
fn said_of_earlier(name: &str, left: &std::path::Path) -> String {
    format!(
        "An earlier version kept what you typed in one file for every session named '{name}'. \
         It is left, because it may hold messages of this session and of others of that name: \
         {}\nTo remove it: {}",
        left.display(),
        typed::removal_of(left)
    )
}

/// What to say of the records that went with a session.
fn also_gone(
    Gone {
        turns,
        runs,
        kept_files,
    }: Gone,
) -> String {
    let of_turns = match turns {
        0 => String::new(),
        1 => " The record of its turn is deleted too.".to_string(),
        n => format!(" The records of its {n} turns are deleted too."),
    };
    let of_runs = match runs {
        0 => String::new(),
        1 => " So is the record of 1 run made with /again.".to_string(),
        n => format!(" So are the records of {n} runs made with /again."),
    };
    let of_files = match kept_files {
        0 => "",
        _ => " So are the copies of the files its tools changed.",
    };
    format!("{of_turns}{of_runs}{of_files}")
}

/// Has the store delete `name`, once it is known to exist and `force` says
/// to go ahead. Returns the conversation that is gone with it.
async fn delete_from(
    store: &ActorHandle,
    name: &str,
    force: bool,
) -> Result<ConversationId, CliError> {
    let Some(session) = chat_session::find(store, name).await? else {
        // An empty list of what there is: the hint still tells the person
        // how to list sessions.
        return Err(CliError::session_not_found(name, Vec::new()));
    };
    if !force {
        return Err(CliError::request(format!(
            "refusing to delete session '{name}' without --force; pass --force to delete it"
        )));
    }
    chat_session::delete(store, name).await?;
    Ok(session.conversation_id)
}

/// Truncate a string for terminal display, appending "..." if truncated.
fn truncate_for_display(s: &str, max_chars: usize) -> String {
    // Replace newlines with spaces for single-line display
    let single_line: String = s.chars().map(|c| if c == '\n' { ' ' } else { c }).collect();
    if single_line.chars().count() <= max_chars {
        single_line
    } else {
        let mut truncated: String = single_line.chars().take(max_chars).collect();
        truncated.push_str("...");
        truncated
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::SetAside;

    fn session(name: &str, project: Option<&str>) -> SessionSummary {
        SessionSummary {
            name: name.to_string(),
            conversation_id: ConversationId::new(),
            project: project.map(str::to_string),
            created_at: "2026-12-25 20:00:00".to_string(),
            last_active: "2026-12-25 21:00:00".to_string(),
            message_count: 4,
            opening: None,
            latest: None,
            title: None,
            set_aside: None,
        }
    }

    #[test]
    fn the_session_list_says_which_project_a_chat_belongs_to() {
        let lines = session_table(&[
            session("api", Some("/home/me/code/api")),
            session("main", None),
        ]);

        assert!(lines[0].ends_with("PROJECT"), "{}", lines[0]);
        assert!(lines[2].starts_with("api "), "{}", lines[2]);
        assert!(lines[2].ends_with(" /home/me/code/api"), "{}", lines[2]);
        assert!(lines[3].starts_with("main "), "{}", lines[3]);
        assert!(lines[3].ends_with(" -"), "{}", lines[3]);
    }

    #[test]
    fn what_a_person_went_back_from_is_under_the_chat_that_goes_on() {
        let before = |name: &str, by: &SessionSummary, folded: bool| SessionSummary {
            set_aside: Some(SetAside {
                by: by.conversation_id.clone(),
                at: "2026-12-25 21:00:00".to_string(),
                before: "two".to_string(),
                folded,
            }),
            ..session(name, None)
        };
        let api = session("api", None);
        let second = before("api-before-1432", &api, true);
        let first = before("api-before-1400", &second, true);
        let used = before("api-before-1500", &api, false);
        let alone = before("web-before-0900", &session("web", None), true);

        let main = session("main", None);
        let lines = session_table(&[second, main, used, api, first, alone]);

        let names: Vec<&str> = lines[2..]
            .iter()
            .map(|line| line[..18].trim_end())
            .collect();
        assert_eq!(
            names,
            [
                "main",
                "api-before-1500",
                "api",
                "  api-before-1432",
                "  api-before-1400",
                "web-before-0900",
            ]
        );
    }
}
