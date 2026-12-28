//! The `memory` command: what the model has saved about a project, and the
//! person's say over it.
//!
//! A chat saves facts about the project it is started in and tells them to
//! every later chat there. This command is how the person sees and controls
//! that: list what is saved and where each fact came from, add one, correct
//! one, forget one, read the history of every change, and export the lot.
//!
//! The command needs no model. It starts the store actor on the file of facts,
//! as `chat` does, and everything it reads or changes is asked of
//! that actor: a fact has one writer whoever is writing.

use crate::approval::make_safe;
use crate::cli::chat_session::STORE_REPLY;
use crate::cli::error::CliError;
use crate::cli::output::{OutputMode, OutputWriter};
use crate::cli::project::Project;
use crate::cli::trust::{Trust, TrustArgs};
use crate::cli::ConfigSource;
use crate::config::redact::REDACTED;
use crate::memory::{
    EraseFactHistory, Fact, FactAction, FactAuthor, FactChange, FactError, FactEvent, FactOrigin,
    FactStore, FactStoreConfig, ForgetFact, ListFactEvents, ListFactProjects, ListFacts, NewFact,
    SaveFact, UpdateFact,
};
use crate::prelude::ActorHost;
use crate::secrets::SecretSource;
use acton_reactive::prelude::*;
use serde::Serialize;
use std::path::PathBuf;

/// Options for the memory command.
#[derive(Debug, clap::Args)]
pub struct MemoryArgs {
    #[command(subcommand)]
    pub command: MemoryCommand,
}

/// What to do with the project's memory.
#[derive(Debug, clap::Subcommand)]
pub enum MemoryCommand {
    /// List the facts saved about this project, oldest first.
    List {
        /// Only facts that carry this tag (repeatable: every one of them).
        #[arg(long = "tag", value_name = "TAG")]
        tags: Vec<String>,
        /// List every project that has facts, with how many, instead.
        #[arg(long, conflicts_with = "tags")]
        all: bool,
    },
    /// Save a fact about this project yourself.
    Add {
        /// The fact, as one sentence.
        text: String,
        /// A word to find it by (repeatable).
        #[arg(long = "tag", value_name = "TAG")]
        tags: Vec<String>,
    },
    /// Correct a fact: its text, its tags, or both.
    Edit {
        /// The fact's id, as `memory list` shows it.
        id: String,
        /// The fact's new text. Leave out to keep the text.
        text: Option<String>,
        /// The fact's new tags, replacing the ones it has (repeatable).
        #[arg(long = "tag", value_name = "TAG")]
        tags: Vec<String>,
        /// Remove the fact's tags.
        #[arg(long, conflicts_with = "tags")]
        no_tags: bool,
    },
    /// Remove a fact, so later chats are not told it. Its history stays.
    Forget {
        /// The fact's id, as `memory list` shows it.
        id: String,
        /// Also remove what the fact said from its history, for something
        /// that should never have been saved. This cannot be undone. Works
        /// on a fact that was already forgotten too.
        #[arg(long)]
        erase: bool,
    },
    /// Show every time a fact was saved, changed or forgotten.
    Log {
        /// Only the history of this fact. Its id, as `memory list` shows it,
        /// or as this command shows it for a fact that is gone.
        id: Option<String>,
    },
    /// Write the project's facts and their history as JSON.
    Export {
        /// The file to write. Standard output when left out.
        #[arg(short, long, value_name = "FILE")]
        output: Option<PathBuf>,
    },
}

/// What `memory export` writes.
#[derive(Debug, Serialize)]
struct Export {
    /// The project's root directory.
    project: String,
    /// The facts saved now, oldest first.
    facts: Vec<Fact>,
    /// Every save, change and forget, oldest first, including those of
    /// facts that are gone.
    history: Vec<FactEvent>,
}

/// One project in `memory list --all`.
#[derive(Debug, Serialize)]
struct ProjectCount {
    project: String,
    facts: usize,
}

/// Execute the memory command.
pub async fn execute<'a>(
    args: &MemoryArgs,
    output: &OutputWriter,
    config_path: impl Into<ConfigSource<'a>>,
    trust: &TrustArgs,
) -> Result<(), CliError> {
    let config = config_path.into();
    let place = config.fact_store()?;
    // The project is found from the workspace, as `chat` finds it, so the
    // facts listed here are the ones a chat started here is told.
    let workspace = Trust::resolve(trust, None, false)?.workspace;
    let project = Project::containing(&workspace).key();

    // Kept until the actors have shut down: dropping it stops them.
    let (_host, mut runtime) = ActorHost::launch().await?;
    let done = open_and_run(&mut runtime, config, &place, project, &args.command, output).await;
    // The store is stopped whether or not the command worked, and what the
    // command said is what is reported.
    let stopped = runtime.shutdown_all().await;
    done?;
    stopped.map_err(|error| CliError::request(format!("the fact store did not stop: {error}")))
}

/// Starts the store, and does what was asked with it.
async fn open_and_run(
    runtime: &mut ActorRuntime,
    config: ConfigSource<'_>,
    place: &FactStoreConfig,
    project: String,
    command: &MemoryCommand,
    output: &OutputWriter,
) -> Result<(), CliError> {
    let secrets = match command {
        MemoryCommand::Add { .. } | MemoryCommand::Edit { .. } => secrets(config, runtime).await?,
        _ => SecretSource::default(),
    };
    let store = FactStore::start(runtime, place, secrets)
        .await
        .map_err(|error| refused(&error))?;
    run(&Desk { store, project }, command, output).await
}

/// The keys and tokens to take out of a fact before it is saved.
///
/// Without them a key would be saved as it was typed and told to every
/// later chat, so settings that cannot be read stop the command.
async fn secrets(
    config: ConfigSource<'_>,
    runtime: &mut ActorRuntime,
) -> Result<SecretSource, CliError> {
    let unread = |error: &dyn std::fmt::Display| {
        CliError::configuration(format!(
            "nothing was saved: your keys are taken out of a fact first, and what names them \
             cannot be read: {error}"
        ))
    };
    let (secrets, signs_in) = config.secrets().map_err(|error| unread(&error))?;
    #[cfg(any(feature = "tls-ring", feature = "fips"))]
    if signs_in {
        let app = crate::cli::chatgpt_app()?;
        let sign_in = crate::chatgpt::ChatGpt::start(runtime, app)
            .await
            .map_err(|error| unread(&error))?;
        return Ok(secrets.with_sign_in(sign_in));
    }
    #[cfg(not(any(feature = "tls-ring", feature = "fips")))]
    let _ = (signs_in, runtime);
    Ok(secrets)
}

/// Tells the person that what they typed held a key, if it did.
fn say_what_was_taken_out(
    typed: &str,
    saved: &Fact,
    output: &OutputWriter,
) -> Result<(), CliError> {
    if saved.lost_a_secret_of(typed) {
        output.status(&format!(
            "It held a key or token of yours, which is saved as {REDACTED}."
        ))?;
    }
    Ok(())
}

/// The person, at this command.
fn person() -> FactAuthor {
    FactAuthor::person().in_app(crate::cli::APP_NAME)
}

/// Asks the store one thing and waits for the answer.
async fn ask<M>(store: &ActorHandle, request: M, what: &str) -> Result<M::Response, CliError>
where
    M: Request + ActonMessage + 'static,
{
    store
        .ask_with_timeout(request, STORE_REPLY)
        .await
        .map_err(|error| {
            CliError::request(format!(
                "the fact store did not answer when asked to {what}: {error}"
            ))
        })
}

/// A refusal, in the words the store gave for it.
fn refused(error: &FactError) -> CliError {
    CliError::request(error.to_string())
}

/// The store, and the project this invocation is about.
struct Desk {
    store: ActorHandle,
    project: String,
}

impl Desk {
    async fn facts(&self) -> Result<Vec<Fact>, CliError> {
        let request = ListFacts {
            project: self.project.clone(),
        };
        ask(&self.store, request, "list the facts")
            .await?
            .result
            .map_err(|e| refused(&e))
    }

    async fn events(&self) -> Result<Vec<FactEvent>, CliError> {
        let request = ListFactEvents {
            project: self.project.clone(),
        };
        ask(&self.store, request, "read the history")
            .await?
            .result
            .map_err(|e| refused(&e))
    }
}

async fn run(desk: &Desk, command: &MemoryCommand, output: &OutputWriter) -> Result<(), CliError> {
    match command {
        MemoryCommand::List { all: true, .. } => list_projects(desk, output).await,
        MemoryCommand::List { tags, all: false } => list(desk, tags, output).await,
        MemoryCommand::Add { text, tags } => add(desk, text, tags, output).await,
        MemoryCommand::Edit {
            id,
            text,
            tags,
            no_tags,
        } => {
            let change = FactChange {
                content: text.clone(),
                tags: (*no_tags || !tags.is_empty()).then(|| tags.clone()),
            };
            edit(desk, id, change, output).await
        }
        MemoryCommand::Forget { id, erase } => forget(desk, id, *erase, output).await,
        MemoryCommand::Log { id } => log(desk, id.as_deref(), output).await,
        MemoryCommand::Export { output: file } => export(desk, file.as_deref(), output).await,
    }
}

async fn list_projects(desk: &Desk, output: &OutputWriter) -> Result<(), CliError> {
    let projects = ask(&desk.store, ListFactProjects, "list the projects")
        .await?
        .result
        .map_err(|e| refused(&e))?;
    match output.mode() {
        OutputMode::Json => {
            let counted: Vec<ProjectCount> = projects
                .into_iter()
                .map(|(project, facts)| ProjectCount { project, facts })
                .collect();
            output.write_json(&counted)?;
        }
        OutputMode::Plain if projects.is_empty() => {
            output.status("No project has anything saved.")?;
        }
        OutputMode::Plain => {
            output.write_line(&format!("{:>5}  {}", "FACTS", "PROJECT"))?;
            for (project, facts) in &projects {
                output.write_line(&shown(&format!("{facts:>5}  {project}")))?;
            }
        }
    }
    Ok(())
}

async fn list(desk: &Desk, tags: &[String], output: &OutputWriter) -> Result<(), CliError> {
    let wanted: Vec<String> = tags.iter().map(|tag| tag.trim().to_lowercase()).collect();
    let facts: Vec<Fact> = desk
        .facts()
        .await?
        .into_iter()
        .filter(|fact| wanted.iter().all(|tag| fact.tags.contains(tag)))
        .collect();
    match output.mode() {
        OutputMode::Json => output.write_json(&facts)?,
        OutputMode::Plain if facts.is_empty() => {
            output.status(&shown(&if wanted.is_empty() {
                format!("Nothing is saved about {}.", desk.project)
            } else {
                format!(
                    "Nothing saved about {} has the tag {}.",
                    desk.project,
                    wanted.join(" and ")
                )
            }))?;
        }
        OutputMode::Plain => {
            for line in fact_table(&facts) {
                output.write_line(&line)?;
            }
            output.status(&shown(&format!(
                "{} about {}",
                counted(facts.len(), "fact"),
                desk.project
            )))?;
        }
    }
    Ok(())
}

async fn add(
    desk: &Desk,
    text: &str,
    tags: &[String],
    output: &OutputWriter,
) -> Result<(), CliError> {
    let request = SaveFact {
        fact: NewFact {
            project: desk.project.clone(),
            content: text.to_string(),
            tags: tags.to_vec(),
            author: person(),
        },
        refuse_nearly_the_same: false,
    };
    let saved = ask(&desk.store, request, "save the fact")
        .await?
        .result
        .map_err(|e| refused(&e))?;
    match output.mode() {
        OutputMode::Json => output.write_json(&saved.fact)?,
        OutputMode::Plain if saved.created => {
            output.status(&format!("Saved [{}].", saved.fact.handle()))?;
            say_what_was_taken_out(text, &saved.fact, output)?;
        }
        OutputMode::Plain => {
            output.status(&format!(
                "Already saved as [{}]. Nothing changed.",
                saved.fact.handle()
            ))?;
            say_what_was_taken_out(text, &saved.fact, output)?;
        }
    }
    Ok(())
}

async fn edit(
    desk: &Desk,
    id: &str,
    change: FactChange,
    output: &OutputWriter,
) -> Result<(), CliError> {
    let request = UpdateFact {
        project: desk.project.clone(),
        reference: id.to_string(),
        change: change.clone(),
        // The person typed what it should say, whatever it says now. What
        // it said is in its history.
        expected_revision: None,
        author: person(),
    };
    let fact = ask(&desk.store, request, "change the fact")
        .await?
        .result
        .map_err(|e| refused(&e))?;
    match output.mode() {
        OutputMode::Json => output.write_json(&fact)?,
        OutputMode::Plain => {
            output.status(&format!("[{}] now reads:", fact.handle()))?;
            output.write_line(&shown(&told(&fact)))?;
            if let Some(typed) = &change.content {
                say_what_was_taken_out(typed, &fact, output)?;
            }
        }
    }
    Ok(())
}

async fn forget(desk: &Desk, id: &str, erase: bool, output: &OutputWriter) -> Result<(), CliError> {
    let request = ForgetFact {
        project: desk.project.clone(),
        reference: id.to_string(),
        expected_revision: None,
        author: person(),
    };
    let forgotten = ask(&desk.store, request, "forget the fact").await?.result;
    let forgotten = match forgotten {
        Ok(fact) => Some(fact),
        // Not saved now. With --erase it may be one that was forgotten
        // before, and its history is what is asked about.
        Err(FactError::NotFound { .. }) if erase => None,
        Err(error) => return Err(refused(&error)),
    };

    let mut erased = None;
    if erase {
        let request = EraseFactHistory {
            project: desk.project.clone(),
            // The fact that was just forgotten, by its whole ID: what was
            // typed may be short enough to match another one's history.
            reference: forgotten
                .as_ref()
                .map_or_else(|| id.to_string(), |fact| fact.id.to_string()),
            author: person(),
        };
        erased = Some(
            ask(&desk.store, request, "erase the fact's history")
                .await?
                .result
                .map_err(|e| refused(&e))?,
        );
    }

    match output.mode() {
        OutputMode::Json => output.write_json(&serde_json::json!({
            "forgotten": forgotten,
            "history_lines_erased": erased.as_ref().map(|erased| erased.lines),
            "copies_left": erased.as_ref().map(|erased| &erased.copies_left),
        }))?,
        OutputMode::Plain => {
            if let Some(fact) = &forgotten {
                output.status(&shown(&format!(
                    "Forgot [{}]: {}",
                    fact.handle(),
                    fact.content
                )))?;
            }
            match erased.as_ref().map(|erased| erased.lines) {
                Some(0) => output.status("Its history held no text to erase.")?,
                Some(lines) => output.status(&format!(
                    "Erased what it said from {} of its history.",
                    counted(lines, "line")
                ))?,
                None => output.status(&format!(
                    "What it said is still in its history: {} memory log {}",
                    crate::cli::program_name(),
                    forgotten.as_ref().map_or(id.to_string(), Fact::handle)
                ))?,
            }
            for copy in erased.iter().flat_map(|erased| &erased.copies_left) {
                output.status(&shown(&format!(
                    "What it said is still in {}, which could not be reached. It will be \
                     erased there the next time memory is used.",
                    copy.display()
                )))?;
            }
        }
    }
    Ok(())
}

async fn log(desk: &Desk, id: Option<&str>, output: &OutputWriter) -> Result<(), CliError> {
    let mut events = desk.events().await?;
    if let Some(id) = id {
        let wanted = id
            .trim()
            .trim_matches(|c| matches!(c, '[' | ']'))
            .to_lowercase();
        events.retain(|event| event.fact.to_string().ends_with(&wanted));
        if events.is_empty() || wanted.is_empty() {
            return Err(refused(&FactError::NotFound {
                reference: id.to_string(),
            }));
        }
    }
    match output.mode() {
        OutputMode::Json => output.write_json(&events)?,
        OutputMode::Plain if events.is_empty() => {
            output.status(&shown(&format!(
                "Nothing was ever saved about {}.",
                desk.project
            )))?;
        }
        OutputMode::Plain => {
            for line in event_lines(&events) {
                output.write_line(&line)?;
            }
        }
    }
    Ok(())
}

async fn export(
    desk: &Desk,
    file: Option<&std::path::Path>,
    output: &OutputWriter,
) -> Result<(), CliError> {
    let export = Export {
        project: desk.project.clone(),
        facts: desk.facts().await?,
        history: desk.events().await?,
    };
    match file {
        None => output.write_json(&export)?,
        Some(path) => {
            let mut text = serde_json::to_string_pretty(&export)
                .map_err(|e| CliError::request(format!("cannot write the export: {e}")))?;
            text.push('\n');
            std::fs::write(path, text).map_err(|e| {
                CliError::request(format!("cannot write '{}': {e}", path.display()))
            })?;
            output.status(&format!(
                "Wrote {} and {} of history to {}",
                counted(export.facts.len(), "fact"),
                counted(export.history.len(), "line"),
                path.display()
            ))?;
        }
    }
    Ok(())
}

// =============================================================================
// How facts and their history are printed
// =============================================================================

/// A line as it is safe to print: every control character, every mark that
/// changes the direction text is drawn in, and every character that draws
/// nothing becomes U+FFFD.
///
/// [`fact_text`](crate::memory::facts::fact_text) refuses such a fact, but
/// what is printed here is whatever the database holds: a fact written by
/// an earlier version or another program, the name of a session, the path
/// of a project. This command is where a person checks what was saved, so
/// nothing stored may redraw what it shows.
fn shown(line: &str) -> String {
    make_safe(&line.replace(['\n', '\t'], "\u{FFFD}"))
}

fn counted(n: usize, what: &str) -> String {
    if n == 1 {
        format!("1 {what}")
    } else {
        format!("{n} {what}s")
    }
}

/// Who, and from which session and turn: `model api:3`, `person`. An
/// application other than this one is named, `model api:3 in notes`, since
/// its sessions are not the ones `acton-ai session list` shows.
fn source(by: FactOrigin, app: Option<&str>, session: Option<&str>, turn: Option<u32>) -> String {
    let who = match (session, turn) {
        (Some(session), Some(turn)) => format!("{by} {session}:{turn}"),
        (Some(session), None) => format!("{by} {session}"),
        (None, _) => by.to_string(),
    };
    match app {
        Some(app) if app != crate::cli::APP_NAME => format!("{who} in {app}"),
        _ => who,
    }
}

/// A fact's text with its tags after it.
fn told(fact: &Fact) -> String {
    if fact.tags.is_empty() {
        fact.content.clone()
    } else {
        let tags: Vec<String> = fact.tags.iter().map(|tag| format!("#{tag}")).collect();
        format!("{}  {}", fact.content, tags.join(" "))
    }
}

/// The date and the minute of a stored time.
fn minute(time: &str) -> &str {
    time.get(..16).unwrap_or(time)
}

/// The facts as lines of a table. The fact is last because it is the one
/// value with no useful width to pad to. A fact that was changed says so on
/// a line of its own.
fn fact_table(facts: &[Fact]) -> Vec<String> {
    let sources: Vec<String> = facts
        .iter()
        .map(|fact| {
            source(
                fact.source.origin,
                fact.source.app.as_deref(),
                fact.source.session.as_deref(),
                fact.source.turn,
            )
        })
        .collect();
    let wide = sources
        .iter()
        .map(|source| source.chars().count())
        .max()
        .unwrap_or(0)
        .max("SAVED BY".len());

    let mut lines = vec![format!(
        "{:<6}  {:<16}  {:<wide$}  FACT",
        "ID", "SAVED", "SAVED BY"
    )];
    for (fact, source) in facts.iter().zip(&sources) {
        lines.push(format!(
            "{:<6}  {:<16}  {:<wide$}  {}",
            fact.handle(),
            minute(&fact.created_at),
            source,
            told(fact)
        ));
        if let (Some(at), Some(by)) = (&fact.updated_at, fact.updated_by) {
            lines.push(format!(
                "{:<6}  {:<16}  {:<wide$}  (changed {} by {by}, revision {})",
                "",
                "",
                "",
                minute(at),
                fact.revision
            ));
        }
    }
    lines.iter().map(|line| shown(line)).collect()
}

/// The history as lines, one for each thing that happened.
fn event_lines(events: &[FactEvent]) -> Vec<String> {
    let sources: Vec<String> = events
        .iter()
        .map(|event| {
            source(
                event.by,
                event.app.as_deref(),
                event.session.as_deref(),
                event.turn,
            )
        })
        .collect();
    let wide = sources
        .iter()
        .map(|source| source.chars().count())
        .max()
        .unwrap_or(0);
    events
        .iter()
        .zip(&sources)
        .map(|(event, source)| {
            let id = event.fact.to_string();
            let handle = id.get(id.len().saturating_sub(6)..).unwrap_or(&id);
            let said = match (&event.content, event.action) {
                (_, FactAction::Erased) => "(its text was erased from the lines above)".to_string(),
                (None, _) => "(text erased)".to_string(),
                (Some(content), _) if event.tags.is_empty() => content.clone(),
                (Some(content), _) => {
                    let tags: Vec<String> =
                        event.tags.iter().map(|tag| format!("#{tag}")).collect();
                    format!("{content}  {}", tags.join(" "))
                }
            };
            shown(&format!(
                "{}  {:<9}  [{handle}]  {source:<wide$}  {said}",
                event.at,
                event.action.as_str()
            ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::FactSource;
    use crate::types::{MemoryChangeId, MemoryId};

    fn fact(content: &str, tags: &[&str], session: Option<(&str, u32)>) -> Fact {
        Fact {
            id: MemoryId::new(),
            project: "/work/api".to_string(),
            content: content.to_string(),
            tags: tags.iter().map(ToString::to_string).collect(),
            source: FactSource {
                origin: if session.is_some() {
                    FactOrigin::Model
                } else {
                    FactOrigin::Person
                },
                app: None,
                session: session.map(|(name, _)| name.to_string()),
                turn: session.map(|(_, turn)| turn),
            },
            created_at: "2026-12-25 21:45:26".to_string(),
            updated_at: None,
            updated_by: None,
            revision: 1,
        }
    }

    #[test]
    fn the_list_says_where_each_fact_came_from_and_when_it_was_changed() {
        let mut corrected = fact("Tests need cargo nextest", &["testing"], Some(("api", 3)));
        corrected.updated_at = Some("2026-12-26 08:30:00".to_string());
        corrected.updated_by = Some(FactOrigin::Person);
        corrected.revision = 2;
        let mine = fact("The release is cut from main", &[], None);

        let lines = fact_table(&[corrected.clone(), mine.clone()]);

        assert_eq!(
            lines,
            [
                "ID      SAVED             SAVED BY     FACT".to_string(),
                format!(
                    "{}  2026-12-25 21:45  model api:3  Tests need cargo nextest  #testing",
                    corrected.handle()
                ),
                "                                       (changed 2026-12-26 08:30 by person, \
                 revision 2)"
                    .to_string(),
                format!(
                    "{}  2026-12-25 21:45  person       The release is cut from main",
                    mine.handle()
                ),
            ]
        );
    }

    /// What a terminal would act on if it were printed, or not show.
    fn acted_on(line: &str) -> Vec<char> {
        line.chars()
            .filter(|c| c.is_control() || crate::approval::cannot_be_seen(*c))
            .collect()
    }

    #[test]
    fn nothing_stored_can_redraw_what_the_list_and_the_history_show() {
        // What `fact_text` refuses today can still be in a database: from
        // an earlier version, another program, or a session named after a
        // directory.
        let colored = "Tests pass \u{1b}[31malways\u{1b}[0m";
        let moved = "rm -rf ~\u{1b}[2K\u{1b}[1A\recho safe";
        let turned = "Run \u{202e}hs.llatsni\u{202c} first\nID\u{3164}  SAVED";
        let session = "api\u{1b}[8m\u{2067}";

        let facts = [
            fact(colored, &[], Some((session, 3))),
            fact(moved, &[], None),
            fact(turned, &[], Some((session, 4))),
        ];
        let table = fact_table(&facts);
        assert_eq!(table.len(), 4, "one line for each fact: {table:?}");
        for line in &table {
            assert_eq!(acted_on(line), Vec::<char>::new(), "{line:?}");
        }
        // The words are still there to read, with a mark where each
        // character was.
        assert!(
            table[1].contains("Tests pass \u{fffd}[31malways"),
            "{table:?}"
        );
        assert!(
            table[1].contains("model api\u{fffd}[8m\u{fffd}:3"),
            "{table:?}"
        );
        assert!(table[2].contains("rm -rf ~\u{fffd}[2K"), "{table:?}");
        assert!(
            table[3].contains("first\u{fffd}ID\u{fffd}  SAVED"),
            "{table:?}"
        );

        let events: Vec<FactEvent> = facts
            .iter()
            .map(|fact| FactEvent {
                id: MemoryChangeId::new(),
                fact: fact.id.clone(),
                project: fact.project.clone(),
                action: FactAction::Saved,
                content: Some(fact.content.clone()),
                tags: Vec::new(),
                by: fact.source.origin,
                app: fact.source.app.clone(),
                session: fact.source.session.clone(),
                turn: fact.source.turn,
                revision: 1,
                at: fact.created_at.clone(),
            })
            .collect();
        let history = event_lines(&events);
        assert_eq!(history.len(), 3, "{history:?}");
        for line in &history {
            assert_eq!(acted_on(line), Vec::<char>::new(), "{line:?}");
        }

        assert_eq!(
            shown("/work/a\u{1b}[2Jpi \u{202e}x\ty"),
            "/work/a\u{fffd}[2Jpi \u{fffd}x\u{fffd}y"
        );
        assert_eq!(shown("plain café 日本語"), "plain café 日本語");
    }

    #[test]
    fn a_fact_another_application_saved_says_which() {
        let by = |app| source(FactOrigin::Model, app, Some("api"), Some(3));
        assert_eq!(by(None), "model api:3");
        assert_eq!(by(Some("acton-ai")), "model api:3");
        assert_eq!(by(Some("notes")), "model api:3 in notes");
        assert_eq!(
            source(FactOrigin::Person, Some("notes"), None, None),
            "person in notes"
        );
    }

    #[test]
    fn the_history_names_each_change_and_keeps_an_erased_one_as_a_line() {
        let id = MemoryId::new();
        let text = id.to_string();
        let handle = &text[text.len() - 6..];
        let event =
            |action, content: Option<&str>, by, session: Option<&str>, at: &str| FactEvent {
                id: MemoryChangeId::new(),
                fact: id.clone(),
                project: "/work/api".to_string(),
                action,
                content: content.map(str::to_string),
                tags: Vec::new(),
                by,
                app: None,
                session: session.map(str::to_string),
                turn: session.map(|_| 2),
                revision: 1,
                at: at.to_string(),
            };
        let events = [
            event(
                FactAction::Saved,
                Some("The token is in the README"),
                FactOrigin::Model,
                Some("api"),
                "2026-12-25 21:45:26",
            ),
            event(
                FactAction::Forgotten,
                None,
                FactOrigin::Person,
                None,
                "2026-12-25 21:50:00",
            ),
            event(
                FactAction::Erased,
                None,
                FactOrigin::Person,
                None,
                "2026-12-25 21:50:01",
            ),
        ];

        let lines = event_lines(&events);

        assert_eq!(
            lines,
            [
                format!(
                    "2026-12-25 21:45:26  saved      [{handle}]  model api:2  The token is in \
                     the README"
                ),
                format!("2026-12-25 21:50:00  forgotten  [{handle}]  person       (text erased)"),
                format!(
                    "2026-12-25 21:50:01  erased     [{handle}]  person       (its text was \
                     erased from the lines above)"
                ),
            ]
        );
    }

    #[test]
    fn counts_read_as_a_person_would_say_them() {
        assert_eq!(counted(0, "fact"), "0 facts");
        assert_eq!(counted(1, "fact"), "1 fact");
        assert_eq!(counted(12, "line"), "12 lines");
    }
}
