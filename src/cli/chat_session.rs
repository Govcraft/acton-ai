//! Which session a `chat` invocation opens, and what it reads from and saves
//! to it.
//!
//! A session named on the command line, in `ACTON_SESSION` or by `[cli]
//! default_session` is opened by that name wherever the command runs. With
//! none of those, the command opens the chat of the project it was started
//! in, and creates it the first time.
//!
//! Every lookup, creation, load and save here is asked of the store actor,
//! which owns the session database for the run. The command only decides
//! what to ask for.

use crate::cli::error::CliError;
use crate::cli::project::Project;
use crate::clock::TimeSource;
use crate::memory::persistence::BUSY_WAIT;
use crate::memory::{
    ClaimSession, CreateSession, DeleteSession, InitMemoryStore, ListSessions,
    LoadConversationHistory, MemoryStore, NewProjectSession, OpenProjectSession, PersistenceConfig,
    ReleaseSession, ResolveSession, SaveSessionTurn, SessionClaim, SessionInfo, TouchSession,
};
use crate::messages::Message;
use crate::secrets::Secrets;
use crate::session::turn::Added;
use crate::types::{AgentId, ConversationId};
use acton_reactive::prelude::*;
use std::time::Duration;

/// The session `chat` opened before each project had its own, and the one
/// name that is created without `--create`.
pub(crate) const LEGACY_DEFAULT_SESSION: &str = "main";

/// How long the store gets to answer. A write waits up to [`BUSY_WAIT`] for
/// another process to finish with the database, and the answer that says so
/// has to arrive before the question is given up on.
pub(crate) const STORE_REPLY: Duration = Duration::from_secs(BUSY_WAIT.as_secs().saturating_add(5));

/// What a `chat` invocation asked to talk in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SessionChoice {
    /// A session with this name, wherever the command runs.
    Named {
        /// The session's name.
        name: String,
        /// Whether a name nobody has used yet starts a new session. When it
        /// does not, an unknown name is a mistake to report.
        create_if_missing: bool,
    },
    /// The chat that belongs to the project the command was started in.
    Project,
}

impl SessionChoice {
    /// Decides from `--session` (or `ACTON_SESSION`), `--create`, and `[cli]
    /// default_session`, in that order.
    ///
    /// A name given for this invocation has to exist unless `--create` is
    /// there too, so a typing mistake does not quietly start an empty chat.
    /// A configured default is created on first use, as is `main`.
    #[must_use]
    pub(crate) fn decide(
        requested: Option<&str>,
        create: bool,
        configured_default: Option<&str>,
    ) -> Self {
        match (requested, configured_default) {
            (Some(name), _) => Self::Named {
                name: name.to_string(),
                create_if_missing: create || name == LEGACY_DEFAULT_SESSION,
            },
            (None, Some(name)) => Self::Named {
                name: name.to_string(),
                create_if_missing: true,
            },
            (None, None) => Self::Project,
        }
    }
}

/// The session a `chat` invocation talks in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OpenedSession {
    /// The session's name.
    pub(crate) name: String,
    /// The conversation behind it.
    pub(crate) conversation_id: ConversationId,
    /// The system prompt stored with the session.
    pub(crate) system_prompt: Option<String>,
    /// Whether this invocation created the session.
    pub(crate) created: bool,
    /// Whether the session is the chat of the project the command runs in.
    pub(crate) of_project: bool,
    /// The project's chats that were passed over because they are open in
    /// another terminal, in the order they were tried.
    pub(crate) open_elsewhere: Vec<String>,
    /// The project's other chats, the one used last first. Those open
    /// elsewhere are among them.
    pub(crate) others: Vec<String>,
}

/// A session this chat has open. The store has it claimed until the store
/// stops, so no other process writes to it.
#[derive(Debug)]
pub(crate) struct Held {
    /// The session.
    pub(crate) session: OpenedSession,
    /// Why the session is not protected from a second process, when it is
    /// not.
    pub(crate) unprotected: Option<String>,
}

/// A session this process may write to.
#[derive(Debug)]
pub(crate) struct Writable {
    /// Why nothing keeps a second process out of it, when nothing does.
    pub(crate) unprotected: Option<String>,
}

/// Claims `name` for this process. `None` when another one has it.
///
/// # Errors
///
/// When the store does not answer, or has no database.
pub(crate) async fn claim(store: &ActorHandle, name: &str) -> Result<Option<Writable>, CliError> {
    let claim = store
        .ask_with_timeout(
            ClaimSession {
                name: name.to_string(),
            },
            STORE_REPLY,
        )
        .await
        .map_err(|error| unanswered("claim the session", &error))?
        .result?;
    Ok(match claim {
        // A command has a store of its own and opens one session in it, so
        // an earlier claim is this command's too.
        SessionClaim::Held | SessionClaim::HeldHere => Some(Writable { unprotected: None }),
        SessionClaim::Unprotected { why } => Some(Writable {
            unprotected: Some(why),
        }),
        SessionClaim::OpenElsewhere => None,
    })
}

/// Looks a session up by its name.
///
/// # Errors
///
/// When the store does not answer or cannot read the session.
pub(crate) async fn find(store: &ActorHandle, name: &str) -> Result<Option<SessionInfo>, CliError> {
    Ok(store
        .ask_with_timeout(
            ResolveSession {
                name: name.to_string(),
            },
            STORE_REPLY,
        )
        .await
        .map_err(|error| unanswered("look the session up", &error))?
        .result?)
}

/// Deletes a session and its conversation.
///
/// # Errors
///
/// A refusal when another process has the session open. Otherwise whatever
/// kept the store from deleting it.
pub(crate) async fn delete(store: &ActorHandle, name: &str) -> Result<(), CliError> {
    let deleted = store
        .ask_with_timeout(
            DeleteSession {
                name: name.to_string(),
            },
            STORE_REPLY,
        )
        .await
        .map_err(|error| unanswered("delete the session", &error))?;
    deleted.result.map_err(|error| {
        if error.is_session_open_elsewhere() {
            CliError::request(format!(
                "session '{name}' is open in another terminal. Close it there before deleting it"
            ))
        } else {
            error.into()
        }
    })
}

/// Lets go of a session that turned out not to be the one to open.
async fn release(store: &ActorHandle, name: &str) -> Result<(), CliError> {
    store
        .ask_with_timeout(
            ReleaseSession {
                name: name.to_string(),
            },
            STORE_REPLY,
        )
        .await
        .map_err(|error| unanswered("let the session go", &error))?;
    Ok(())
}

/// How many of a project's chats a start passes over before it gives up.
/// Each one is a chat open in another terminal.
const MOST_PASSED_OVER: usize = 64;

/// What a session remembers of the settings changed in it, for a chat
/// that is opening it. A job or an evaluation never asks: what it runs
/// with is what its command and the configuration say.
pub(crate) async fn remembered(
    store: &ActorHandle,
    session: &str,
) -> Result<crate::config::conversation::ConversationSettings, CliError> {
    let text = store
        .ask_with_timeout(
            crate::memory::LoadSessionSettings {
                name: session.to_string(),
            },
            STORE_REPLY,
        )
        .await
        .map_err(|error| unanswered("read the session's settings", &error))?
        .result?;
    Ok(crate::config::conversation::ConversationSettings::read(
        text.as_deref(),
    ))
}

/// How often a start finds that the chat it was given has been deleted
/// before it gives up.
const MOST_GONE: usize = 3;

/// Whether the session this process now holds is still the one the store
/// answered with: there, and with the same conversation.
async fn still_there(store: &ActorHandle, held: &OpenedSession) -> Result<bool, CliError> {
    let now = find(store, &held.name).await?;
    Ok(now.is_some_and(|session| session.conversation_id == held.conversation_id))
}

/// The refusal for a session that was asked for by name and is open in
/// another process.
pub(crate) fn open_elsewhere(name: &str, program: &str) -> CliError {
    CliError::request(format!(
        "session '{name}' is open in another terminal, and a session takes one writer at a \
         time. Close it there, or start another one here: {program} chat --session NAME --create"
    ))
}

impl OpenedSession {
    /// `created` or `resumed`, for the banner and the log.
    #[must_use]
    pub(crate) const fn origin(&self) -> &'static str {
        if self.created {
            "created"
        } else {
            "resumed"
        }
    }

    fn found(session: SessionInfo, created: bool, of_project: bool) -> Self {
        Self {
            name: session.name,
            conversation_id: session.conversation_id,
            system_prompt: session.system_prompt,
            created,
            of_project,
            open_elsewhere: Vec::new(),
            others: Vec::new(),
        }
    }
}

/// Starts the actor that owns the session database at `db_path`, and
/// answers once it is ready.
///
/// # Errors
///
/// When the database cannot be opened, or another process kept it busy for
/// longer than the store waits.
pub(crate) async fn start_store(
    runtime: &mut ActorRuntime,
    time: TimeSource,
    db_path: &str,
) -> Result<ActorHandle, CliError> {
    let store = MemoryStore::spawn_with_time_source(runtime, time).await;
    store
        .ask_with_timeout(
            InitMemoryStore {
                config: PersistenceConfig::new(db_path),
            },
            STORE_REPLY,
        )
        .await
        .map_err(|error| {
            CliError::request(format!(
                "the session store did not come up for '{db_path}': {error}"
            ))
        })?
        .result?;
    Ok(store)
}

/// The store did not answer: it has stopped, or the deadline passed.
fn unanswered(what: &str, error: &AskError) -> CliError {
    CliError::request(format!(
        "the session store did not answer when asked to {what}: {error}"
    ))
}

/// Every session in the store, most recently active first.
pub(crate) async fn list(store: &ActorHandle) -> Result<Vec<SessionInfo>, CliError> {
    let listed = store
        .ask_with_timeout(ListSessions, STORE_REPLY)
        .await
        .map_err(|error| unanswered("list the sessions", &error))?;
    Ok(listed.result?)
}

/// The session's conversation as it was left, to continue it: each summary
/// stands in for the messages it covers.
///
/// # Errors
///
/// When the store does not answer or cannot read the conversation.
pub(crate) async fn history(
    store: &ActorHandle,
    conversation_id: &ConversationId,
) -> Result<Vec<Message>, CliError> {
    let loaded = store
        .ask_with_timeout(
            LoadConversationHistory {
                conversation_id: conversation_id.clone(),
            },
            STORE_REPLY,
        )
        .await
        .map_err(|error| unanswered("load the session", &error))?;
    Ok(loaded.result?)
}

/// Saves one turn of a session: what was sent, the summaries the turn made
/// and what came back, all together, and marks the session active.
///
/// Every text of the turn is saved without the provider keys and sign-in
/// tokens in `secrets`. What the person's own
/// command printed is in what was sent, and a model can repeat a key it was
/// shown, so it does not matter whether the turn used a tool.
///
/// # Errors
///
/// When the store does not answer or cannot save the turn. Nothing of the
/// turn is kept then.
pub(crate) async fn save_turn(
    store: &ActorHandle,
    session: &str,
    conversation: &ConversationId,
    added: Added,
    secrets: &Secrets,
) -> Result<(), CliError> {
    let turn = added
        .cleaned(secrets)
        .into_session_turn(session, conversation.clone());
    store
        .ask_with_timeout(SaveSessionTurn { turn }, STORE_REPLY)
        .await
        .map_err(|error| unanswered("save the turn", &error))?
        .result?;
    Ok(())
}

/// Marks a session active now, on the runtime's own timeline.
///
/// # Errors
///
/// When the store does not answer or cannot write.
pub(crate) async fn touch(store: &ActorHandle, name: &str) -> Result<(), CliError> {
    store
        .ask_with_timeout(
            TouchSession {
                name: name.to_string(),
            },
            STORE_REPLY,
        )
        .await
        .map_err(|error| unanswered("mark the session active", &error))?
        .result?;
    Ok(())
}

/// Opens the session `choice` names for this process alone, creating it
/// where `choice` allows.
///
/// `system_prompt` is what a session created here runs under. A session that
/// already exists keeps the prompt it was created with.
///
/// A session is open in one process at a time. A named session that
/// another process has open is refused. A project's chat that is open
/// elsewhere is passed over for the project's next one, which is created
/// when there is none: the answer says which were passed over.
///
/// # Errors
///
/// A session-not-found error, naming the sessions there are, when a name
/// that may not be created is unknown. A refusal when the named session is
/// open elsewhere. Otherwise whatever kept the store from answering.
pub(crate) async fn open(
    store: &ActorHandle,
    choice: &SessionChoice,
    project: &Project,
    system_prompt: &str,
) -> Result<Held, CliError> {
    match choice {
        SessionChoice::Project => {
            // Which chat is free is not in the database. The store is
            // asked for one that is not among those found open elsewhere,
            // and claiming it then settles whether this process has it:
            // another may have taken it in between, and then the store is
            // asked again.
            let mut open_elsewhere = Vec::new();
            let mut gone = 0;
            while open_elsewhere.len() < MOST_PASSED_OVER {
                let opened = store
                    .ask_with_timeout(
                        OpenProjectSession {
                            request: NewProjectSession {
                                project: project.key(),
                                preferred_name: project.session_name(),
                                agent_id: AgentId::new(),
                                system_prompt: Some(system_prompt.to_string()),
                                open_elsewhere: open_elsewhere.clone(),
                            },
                        },
                        STORE_REPLY,
                    )
                    .await
                    .map_err(|error| unanswered("open this project's chat", &error))?
                    .result?;
                let claimed = claim(store, &opened.session.name).await?;
                let session = OpenedSession {
                    open_elsewhere: open_elsewhere.clone(),
                    others: opened.others,
                    ..OpenedSession::found(opened.session, opened.created, true)
                };
                match claimed {
                    Some(Writable { unprotected }) => {
                        // Between the store's answer and the claim, the
                        // session may have been deleted, and a session of
                        // the same name made anew. What is held is then
                        // not what was answered with, and its saves would
                        // go to a conversation that is gone. The store is
                        // asked again, with the claim let go.
                        if still_there(store, &session).await? {
                            return Ok(Held {
                                session,
                                unprotected,
                            });
                        }
                        release(store, &session.name).await?;
                        gone += 1;
                        if gone > MOST_GONE {
                            return Err(CliError::request(
                                "this project's chat keeps being deleted while it is opened. \
                                 Try again, or name a session with --session",
                            ));
                        }
                    }
                    None => open_elsewhere.push(session.name),
                }
            }
            Err(CliError::request(format!(
                "this project has {MOST_PASSED_OVER} chats open in other terminals. Close one, \
                 or name a session with --session"
            )))
        }
        SessionChoice::Named {
            name,
            create_if_missing,
        } => {
            // The claim is on the name, so it is made before the session
            // is looked up or made: nothing is created that cannot be had.
            let Some(Writable { unprotected }) = claim(store, name).await? else {
                return Err(open_elsewhere(name, &crate::cli::program_name()));
            };
            if let Some(session) = find(store, name).await? {
                let of_project = session.project.as_deref() == Some(project.key().as_str());
                return Ok(Held {
                    session: OpenedSession::found(session, false, of_project),
                    unprotected,
                });
            }
            if !create_if_missing {
                release(store, name).await?;
                let available = list(store)
                    .await
                    .map(|sessions| sessions.into_iter().map(|s| s.name).collect())
                    .unwrap_or_default();
                return Err(CliError::session_not_found(name, available));
            }
            let conversation_id = store
                .ask_with_timeout(
                    CreateSession {
                        name: name.clone(),
                        agent_id: AgentId::new(),
                        system_prompt: Some(system_prompt.to_string()),
                        metadata: None,
                        project: None,
                    },
                    STORE_REPLY,
                )
                .await
                .map_err(|error| unanswered("create the session", &error))?
                .result?;
            Ok(Held {
                session: OpenedSession {
                    name: name.clone(),
                    conversation_id,
                    system_prompt: Some(system_prompt.to_string()),
                    created: true,
                    of_project: false,
                    open_elsewhere: Vec::new(),
                    others: Vec::new(),
                },
                unprotected,
            })
        }
    }
}

/// What to say, in one line, when a plain `chat` did not open the chat a
/// person would expect: another terminal has it, or the project has more
/// than one.
#[must_use]
pub(crate) fn which_chat_note(opened: &OpenedSession, program: &str) -> Option<String> {
    if !opened.of_project {
        return None;
    }
    let listed = format!("{program} session list shows them all");
    match opened.open_elsewhere.as_slice() {
        [] if opened.others.is_empty() => None,
        [] => Some(format!(
            "This project has {} chats. This is '{}', the one used last; {listed}.",
            opened.others.len() + 1,
            opened.name
        )),
        [one] => Some(format!(
            "'{one}' is open in another terminal, so this is '{}', {}; {listed}.",
            opened.name,
            if opened.created {
                "a new chat"
            } else {
                "the project's next chat"
            },
        )),
        several => {
            Some(format!(
            "{} chats of this project are open in other terminals, so this is '{}', {}; {listed}.",
            several.len(),
            opened.name,
            if opened.created { "a new chat" } else { "the project's next chat" },
        ))
        }
    }
}

/// What to tell someone whose plain `chat` used to open one shared session
/// and has just opened a project's own for the first time.
///
/// Said once: when the session just created is the first project chat in
/// the database, and a session of no project has something in it to go
/// back to. `None` in every other case.
///
/// The shared session was `main` unless `default_session` named another,
/// and a setting that has since been removed leaves no trace of which. So
/// the note points at the session of no project that was used last, and
/// says so when there are others.
#[must_use]
pub(crate) fn earlier_chat_note(
    opened: &OpenedSession,
    sessions: &[SessionInfo],
    program: &str,
) -> Option<String> {
    if !(opened.created && opened.of_project) {
        return None;
    }
    if sessions.iter().filter(|s| s.project.is_some()).count() != 1 {
        return None;
    }
    // Only a name that can be typed back as one word is worth a command
    // line, and only such a name is safe to print in one.
    let typed_back = |name: &str| {
        !name.is_empty()
            && name
                .chars()
                .all(|c| c.is_alphanumeric() || matches!(c, '-' | '_' | '.'))
    };
    let earlier: Vec<&SessionInfo> = sessions
        .iter()
        .filter(|s| s.project.is_none() && s.message_count > 0 && typed_back(&s.name))
        .collect();
    // Stored times sort as text. Of two used at the same moment, the one
    // listed last was made last.
    let latest = earlier
        .iter()
        .enumerate()
        .max_by(|(at, a), (other_at, b)| {
            a.last_active
                .cmp(&b.last_active)
                .then_with(|| at.cmp(other_at))
        })
        .map(|(_, session)| *session)?;
    let others = match earlier.len() - 1 {
        0 => String::new(),
        n => format!(" ({n} more: {program} session list)",),
    };
    Some(format!(
        "This project now has its own chat, '{}'. Your earlier chat is still saved: {program} \
         chat --session {}{others}",
        opened.name, latest.name
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named(name: &str, create_if_missing: bool) -> SessionChoice {
        SessionChoice::Named {
            name: name.to_string(),
            create_if_missing,
        }
    }

    /// A store in memory, ready to be asked.
    async fn a_store(runtime: &mut ActorRuntime) -> ActorHandle {
        let store = MemoryStore::spawn(runtime).await;
        store
            .send(InitMemoryStore {
                config: PersistenceConfig::in_memory(),
            })
            .await;
        // An answered request proves the store has its connection: the
        // message that brings it is behind the one that asks for it.
        store
            .ask(crate::memory::ListConversations {
                agent_id: AgentId::new(),
            })
            .await
            .expect("the store answers once it is ready");
        store
    }

    /// A session deleted between the store's answer and the lock, and one
    /// of the same name made in its place, are not the session answered
    /// with: its conversation is gone.
    #[tokio::test]
    async fn a_session_deleted_and_made_again_is_not_the_one_that_was_opened() {
        use crate::actor_host::ActorHost;

        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let store = a_store(&mut runtime).await;
        let create = || CreateSession {
            name: "api".to_string(),
            agent_id: AgentId::new(),
            system_prompt: None,
            metadata: None,
            project: None,
        };
        let made = |reply: crate::memory::SessionCreated| OpenedSession {
            name: "api".to_string(),
            conversation_id: reply.result.expect("created"),
            system_prompt: None,
            created: true,
            of_project: true,
            open_elsewhere: Vec::new(),
            others: Vec::new(),
        };

        let first = made(store.ask(create()).await.expect("the store answers"));
        assert!(still_there(&store, &first).await.expect("looked up"));

        store
            .ask(DeleteSession {
                name: "api".to_string(),
            })
            .await
            .expect("the store answers")
            .result
            .expect("deleted");
        assert!(!still_there(&store, &first).await.expect("looked up"));

        let second = made(store.ask(create()).await.expect("the store answers"));
        assert!(!still_there(&store, &first).await.expect("looked up"));
        assert!(still_there(&store, &second).await.expect("looked up"));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A summary repeats what was said word for word, so it can hold a key
    /// that an earlier message brought in.
    #[tokio::test]
    async fn a_key_is_taken_out_of_the_summary_that_is_saved_with_a_turn() {
        use crate::actor_host::ActorHost;
        use crate::memory::{CompactionOutcome, CompactionRecord};
        use crate::session::turn::{Attempt, Saved};

        const KEY: &str = "sk-made-up-0123456789abcdef";

        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let store = a_store(&mut runtime).await;
        let conversation = store
            .ask(CreateSession {
                name: "api".to_string(),
                agent_id: AgentId::new(),
                system_prompt: None,
                metadata: None,
                project: None,
            })
            .await
            .expect("the store answers")
            .result
            .expect("created");
        let turn = |asked: &str, answered: &str, summaries: &[CompactionRecord]| {
            Saved::default().added(
                &[Message::user(asked), Message::assistant(answered)],
                &[],
                Attempt::First,
                summaries,
            )
        };
        let secrets = Secrets::new([KEY]);
        let first = turn("one", "First.", &[]);
        save_turn(&store, "api", &conversation, first, &secrets)
            .await
            .expect("saved");
        let summary = CompactionRecord {
            summary: format!("They set the key {KEY}."),
            outcome: CompactionOutcome {
                messages_before: 3,
                messages_after: 2,
                tokens_before: 30,
                tokens_after: 20,
                messages_elided: 2,
            },
            elided_prefix_len: 2,
        };
        let second = turn("two", "Second.", &[summary]);
        save_turn(&store, "api", &conversation, second, &secrets)
            .await
            .expect("saved");

        let read_back = history(&store, &conversation).await.expect("loads");
        let text: String = read_back.iter().map(Message::text).collect();
        assert!(text.contains("They set the key [redacted]."), "{text}");
        assert!(!text.contains(KEY), "{text}");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[test]
    fn with_nothing_named_the_projects_chat_is_opened() {
        assert_eq!(
            SessionChoice::decide(None, false, None),
            SessionChoice::Project
        );
        // `--create` says to make a named session. With no name it changes
        // nothing: the project's chat is made on first use either way.
        assert_eq!(
            SessionChoice::decide(None, true, None),
            SessionChoice::Project
        );
    }

    #[test]
    fn a_name_for_this_invocation_wins_and_has_to_exist() {
        assert_eq!(
            SessionChoice::decide(Some("work"), false, Some("team")),
            named("work", false)
        );
        assert_eq!(
            SessionChoice::decide(Some("work"), true, None),
            named("work", true)
        );
    }

    #[test]
    fn the_old_shared_session_is_still_opened_by_its_name_alone() {
        assert_eq!(
            SessionChoice::decide(Some("main"), false, None),
            named("main", true)
        );
    }

    #[test]
    fn a_configured_default_is_opened_everywhere_and_made_on_first_use() {
        assert_eq!(
            SessionChoice::decide(None, false, Some("team")),
            named("team", true)
        );
    }

    fn session(name: &str, project: Option<&str>, message_count: usize) -> SessionInfo {
        SessionInfo {
            name: name.to_string(),
            conversation_id: ConversationId::new(),
            agent_id: AgentId::new(),
            system_prompt: None,
            created_at: String::new(),
            last_active: String::new(),
            message_count,
            metadata: None,
            project: project.map(str::to_string),
            title: None,
            set_aside: None,
        }
    }

    fn opened(name: &str, created: bool, of_project: bool) -> OpenedSession {
        OpenedSession {
            name: name.to_string(),
            conversation_id: ConversationId::new(),
            system_prompt: None,
            created,
            of_project,
            open_elsewhere: Vec::new(),
            others: Vec::new(),
        }
    }

    #[test]
    fn the_first_project_chat_says_where_the_shared_one_went() {
        let sessions = [session("main", None, 78), session("api", Some("/w/api"), 0)];

        let note = earlier_chat_note(&opened("api", true, true), &sessions, "acton-ai-dev")
            .expect("there is an earlier chat to point at");

        assert!(note.contains("its own chat, 'api'"), "{note}");
        assert!(note.ends_with("acton-ai-dev chat --session main"), "{note}");
    }

    #[test]
    fn the_earlier_chat_is_the_one_used_last_whatever_it_was_called() {
        // `default_session = "dev"` was set and later removed: nothing
        // says that `dev` was the shared chat except that it was used.
        let used = |name: &str, last_active: &str, messages: usize| SessionInfo {
            last_active: last_active.to_string(),
            ..session(name, None, messages)
        };
        let sessions = [
            used("main", "2026-12-01 09:00:00", 4),
            used("dev", "2026-12-25 21:00:00", 78),
            used("scratch", "2026-12-26 08:00:00", 0),
            session("htmx", Some("/w/htmx"), 0),
        ];

        let note = earlier_chat_note(&opened("htmx", true, true), &sessions, "acton-ai-dev")
            .expect("there is an earlier chat to point at");

        assert!(
            note.ends_with("acton-ai-dev chat --session dev (1 more: acton-ai-dev session list)"),
            "{note}"
        );
    }

    #[test]
    fn a_session_whose_name_cannot_be_typed_back_is_not_pointed_at() {
        let sessions = [
            session("main", None, 3),
            session("x\u{1b}[2K; rm -rf ~", None, 9),
            session("api", Some("/w/api"), 0),
        ];

        let note = earlier_chat_note(&opened("api", true, true), &sessions, "acton-ai")
            .expect("main is there to point at");

        assert!(note.ends_with("acton-ai chat --session main"), "{note}");
    }

    #[test]
    fn the_note_is_not_repeated_for_the_next_project() {
        let sessions = [
            session("main", None, 78),
            session("api", Some("/w/api"), 4),
            session("web", Some("/w/web"), 0),
        ];

        assert_eq!(
            earlier_chat_note(&opened("web", true, true), &sessions, "acton-ai"),
            None
        );
    }

    #[test]
    fn nothing_is_said_when_there_is_nothing_to_go_back_to() {
        let chat = [session("api", Some("/w/api"), 0)];
        let empty_main = [session("main", None, 0), session("api", Some("/w/api"), 0)];
        let used_main = [session("main", None, 9), session("api", Some("/w/api"), 3)];

        // No shared session, and one nobody ever wrote in.
        assert_eq!(
            earlier_chat_note(&opened("api", true, true), &chat, "acton-ai"),
            None
        );
        assert_eq!(
            earlier_chat_note(&opened("api", true, true), &empty_main, "acton-ai"),
            None
        );
        // A chat that was already there, and a session opened by name.
        assert_eq!(
            earlier_chat_note(&opened("api", false, true), &used_main, "acton-ai"),
            None
        );
        assert_eq!(
            earlier_chat_note(&opened("work", true, false), &used_main, "acton-ai"),
            None
        );
    }
}
