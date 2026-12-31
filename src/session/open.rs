//! Opening a saved chat, or a new one, so that it can be gone on with.
//!
//! A chat has one writer at a time, and the sessions of one database can be
//! used by several programs at once. So opening one is more than reading it:
//! the session is claimed, looked at again under the claim, and read.
//! [`OpenChat`] says which chat is wanted, and [`OpenChat::ask`] asks the
//! [`MemoryStore`](crate::memory::MemoryStore) for it.
//!
//! ```rust,ignore
//! // The chat of the folder the person works in.
//! let chat = OpenChat::of_project(project.key(), "api")
//!     .with_system_prompt("Be brief.")
//!     .ask(&store)
//!     .await?;
//! let mut saved = chat.saved();
//! let conversation = chat.conversation(&runtime).build().await;
//! ```
//!
//! The chat stays claimed until the store stops or is sent a
//! [`ReleaseSession`]. When opening fails, nothing stays claimed.
//!
//! [`OpenChat::ask`] waits for several answers of the store, one after the
//! other. Call it before there is an actor for the chat, not from a handler.

use super::note::{self, new_place, AnsweredBy, Kept, NewPlace};
use super::row::{self, Row};
use super::turn::Saved;
use crate::agents::ChosenAgent;
use crate::config::conversation::{
    ConversationChoice, ConversationSettings, Finds, NotChosen, OpensOn,
};
use crate::conversation::ConversationBuilder;
use crate::facade::ActonAI;
use crate::memory::persistence::BUSY_WAIT;
use crate::memory::{
    free_session_name, ClaimSession, CreateSession, ListChats, ListSessions, ListedChat,
    LoadConversation, LoadConversationHistory, LoadSessionSettings, LoadTurnNotes,
    NewProjectSession, OpenIn, OpenProjectSession, PersistenceError, ReleaseSession,
    ResolveSession, SessionClaim, SessionInfo,
};
use crate::messages::Message;
use crate::providers::ProviderInfo;
use crate::types::{AgentId, ConversationId};
use acton_reactive::prelude::*;
use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

/// How long the store gets to answer. A write waits up to [`BUSY_WAIT`] for
/// another process to finish with the database, and the answer that says so
/// has to arrive before the question is given up on.
pub(crate) const STORE_REPLY: Duration = Duration::from_secs(BUSY_WAIT.as_secs().saturating_add(5));

/// How many of a project's chats are passed over before giving up. Each one
/// is open somewhere else.
const MOST_PASSED_OVER: usize = 64;

/// How often the project's chat may turn out to be deleted while it is
/// opened before giving up.
const MOST_GONE: usize = 3;

/// Which chat to open.
#[derive(Debug, Clone, PartialEq, Eq)]
#[must_use = "nothing is opened until the store is asked"]
pub struct OpenChat {
    which: Which,
    system_prompt: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Which {
    Named { name: String, create: bool },
    OfProject { project: String, name: String },
    NewOfProject { project: String, name: String },
}

impl OpenChat {
    /// The session with this name. It has to be there, unless
    /// [`or_create`](Self::or_create) says otherwise, and it is refused when
    /// it is open somewhere else.
    pub fn named(name: impl Into<String>) -> Self {
        Self {
            which: Which::Named {
                name: name.into(),
                create: false,
            },
            system_prompt: None,
        }
    }

    /// The chat of the project with this root directory: the one used last
    /// that is not open somewhere else. When there is none, a new one is
    /// made, called `name` or, when that is taken, `name` with a number.
    pub fn of_project(project: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            which: Which::OfProject {
                project: project.into(),
                name: name.into(),
            },
            system_prompt: None,
        }
    }

    /// A chat of the project with this root directory in which nothing was
    /// said. It is called `name` or, when that is taken, `name` with a
    /// number.
    ///
    /// One that was made before and left empty is taken when there is one,
    /// so that they do not pile up. It is then as a new one would be: nobody
    /// has it open, named it, or chose a setting in it, and it runs under
    /// the same system prompt.
    pub fn new_of_project(project: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            which: Which::NewOfProject {
                project: project.into(),
                name: name.into(),
            },
            system_prompt: None,
        }
    }

    /// Makes a session of that name when there is none. A project's chat is
    /// made when it is missing in any case.
    pub fn or_create(mut self) -> Self {
        if let Which::Named { create, .. } = &mut self.which {
            *create = true;
        }
        self
    }

    /// What a session made here runs under. One that is there already keeps
    /// the prompt it was made with.
    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    /// Opens the chat: finds or makes it, claims it for this store, and
    /// reads what it held when it was left.
    ///
    /// # Errors
    ///
    /// [`OpenErrorKind`] says why the chat was not opened. It is not
    /// claimed then.
    pub async fn ask(self, store: &ActorHandle) -> Result<OpenedChat, OpenError> {
        let found = match self.which {
            Which::Named { name, create } => named(store, name, create, self.system_prompt).await?,
            Which::OfProject { project, name } => {
                of_project(store, project, name, self.system_prompt).await?
            }
            Which::NewOfProject { project, name } => {
                new_of_project(store, project, name, self.system_prompt).await?
            }
        };
        let name = found.session.name.clone();
        let read = read(store, found).await;
        if read.is_err() {
            let_go(store, &name).await;
        }
        read
    }
}

/// A chat that this store has open.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct OpenedChat {
    /// The session, as it was once nobody else could write to it.
    pub session: SessionInfo,
    /// Whether it was made just now.
    pub created: bool,
    /// Why the session is not protected from a second writer, when it is
    /// not. Tell the person: they should not open it twice.
    pub unprotected: Option<String>,
    /// The project's chats that were passed over because they are open
    /// somewhere else, in the order they were tried.
    pub passed_over: Vec<String>,
    /// The project's other chats, the one used last first. Those that were
    /// passed over are among them. Empty for a session opened by its name.
    pub others: Vec<String>,
    /// The conversation as it was left, to go on with: each summary stands
    /// for the messages it covers.
    pub history: Vec<Message>,
    /// What the person added to the chat's last question while the model
    /// worked on it, when that question got no answer. Each is in
    /// [`history`](Self::history) too. [`conversation`](Self::conversation)
    /// gives them to the conversation, so that it knows the question when it
    /// is sent [`again`](crate::conversation::TurnOptions::again).
    ///
    /// Known from the notes saved with the chat's turns. Empty without them.
    pub added: Vec<Message>,
    /// How many messages at the end of [`history`](Self::history) are not
    /// among those the store holds: the tool work of a turn that was cut off
    /// when its program ended, which the turn's note tells of. They are saved
    /// with what is asked next.
    pub unsaved: usize,
    /// The settings that were chosen for this chat.
    pub settings: ConversationSettings,
    /// Those settings as the store has them, once they are others here.
    pub(crate) stored: Option<ConversationSettings>,
}

impl OpenedChat {
    /// Has the chat run as `agent` when it goes on, with `providers` those of
    /// the runtime. The store keeps that once a
    /// [session](super::sessions::OpenSession) is open on it.
    ///
    /// The agent's provider can be somebody new to the chat, so look at
    /// [`new_place`](Self::new_place) afterwards.
    ///
    /// # Errors
    ///
    /// As [`ConversationSettings::running_as`]. The chat is as it was.
    pub fn run_as(
        &mut self,
        agent: impl Into<ChosenAgent>,
        providers: &[ProviderInfo],
    ) -> Result<(), NotChosen> {
        let settings = self.settings.clone().running_as(agent, providers)?;
        let stored = std::mem::replace(&mut self.settings, settings);
        self.stored.get_or_insert(stored);
        Ok(())
    }

    /// Has the chat run as no agent any more, on what it was on before.
    pub(crate) fn run_as_nobody(&mut self) {
        let mut settings = self.settings.clone();
        settings.keep(ConversationChoice::Agent(None));
        let stored = std::mem::replace(&mut self.settings, settings);
        self.stored.get_or_insert(stored);
    }

    /// The settings as the store has them.
    pub(crate) fn stored_settings(&self) -> &ConversationSettings {
        self.stored.as_ref().unwrap_or(&self.settings)
    }

    /// How far the chat is saved, which is all of it but what is
    /// [`unsaved`](Self::unsaved). The store then takes each later turn for
    /// its own place only, so a turn that is sent twice is saved once.
    #[must_use]
    pub fn saved(&self) -> Saved {
        let saved = self.history.len().saturating_sub(self.unsaved);
        let saved = self.history.get(..saved).unwrap_or_default();
        Saved::all_of(saved).at(self.session.message_count)
    }

    /// A conversation of `ai` that goes on where the chat was left, to give
    /// a system prompt and tools and to build. It has the chat's ID, its
    /// history and what was [`added`](Self::added) to its last question.
    #[must_use]
    pub fn conversation(&self, ai: &ActonAI) -> ConversationBuilder {
        ai.conversation()
            .with_id(self.session.conversation_id.clone())
            .restore(self.history.iter().cloned())
            .restore_added(self.added.iter().cloned())
    }

    /// The chat as a list to draw: everything `store` holds of it, with
    /// what the notes of its turns say. Unlike
    /// [`history`](Self::history), it has the messages that a summary
    /// stands for.
    ///
    /// # Errors
    ///
    /// When the store does not answer or cannot read the chat. The chat
    /// stays open.
    pub async fn rows(&self, store: &ActorHandle) -> Result<Arc<[Row]>, OpenError> {
        let (said, notes) = everything(store, &self.session.conversation_id).await?;
        Ok(row::rows(&said, &notes))
    }

    /// Where the chat would be sent with its next message, when that is
    /// somebody new. Ask the person before anything is sent, and keep the
    /// chat open meanwhile. `None` when there is nothing to ask.
    ///
    /// `settings` are the chat's own, with what this front end was
    /// [asked for](ConversationSettings::asked_for) over them, and `finds`
    /// is what there is to go on with it. The
    /// person said yes already to a provider they named for this run, and
    /// to one they moved the chat to that is still at the same place. For
    /// any other, [`new_place`] says whether it is new. They are also asked
    /// before a provider [stands in](OpensOn::AskFirst) for the chat's own.
    ///
    /// # Errors
    ///
    /// When the store does not answer or cannot read the chat. The chat
    /// stays open.
    pub async fn new_place(
        &self,
        store: &ActorHandle,
        settings: &ConversationSettings,
        finds: &Finds<'_>,
    ) -> Result<Option<NewPlace>, OpenError> {
        if self.history.is_empty() {
            return Ok(None);
        }
        let opens_on = settings.opens_on(finds);
        // The runtime has nothing that would answer, so nothing is sent.
        let Some(provider) = finds.answering(&opens_on) else {
            return Ok(None);
        };
        let answering = AnsweredBy::of(&provider);
        if settings.agreed_to(&provider) || new_place(&answering, None).is_none() {
            return Ok(None);
        }
        let (said, notes) = everything(store, &self.session.conversation_id).await?;
        let last = note::latest(&said, &notes);
        let new = new_place(&answering, last.as_ref());
        // That another provider is where the last question went, on a word
        // given for one run, does not move the chat to it.
        let OpensOn::AskFirst { gone, .. } = opens_on else {
            return Ok(new.map(|new| new.knowing(&notes)));
        };
        let new = new.unwrap_or_else(|| NewPlace {
            answering,
            known: last.clone(),
            last,
            instead_of: None,
        });
        Ok(Some(NewPlace {
            instead_of: Some(gone),
            ..new.knowing(&notes)
        }))
    }
}

/// All that `store` holds of a chat: its messages and its notes.
pub(super) async fn everything(
    store: &ActorHandle,
    conversation_id: &ConversationId,
) -> Result<(Vec<Message>, Vec<Kept>), OpenError> {
    let said = LoadConversation {
        conversation_id: conversation_id.clone(),
    };
    let said = ask(store, "read the chat", said).await?.result?;
    let notes = LoadTurnNotes {
        conversation_id: conversation_id.clone(),
    };
    let notes = ask(store, "read the chat's notes", notes).await?.result?;
    Ok((said, notes.iter().filter_map(note::read).collect()))
}

/// Why a chat was not opened.
#[derive(Debug, Clone)]
pub struct OpenError {
    /// What was in the way.
    pub kind: Box<OpenErrorKind>,
}

/// What kept a chat from being opened.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum OpenErrorKind {
    /// No session has that name.
    NotFound {
        /// The name that was asked for.
        name: String,
        /// The sessions there are, the one used last first.
        sessions: Vec<String>,
    },
    /// The session is open already.
    Open {
        /// The session's name.
        name: String,
        /// Whether this store has it open. Otherwise it is another program,
        /// or another store of this one.
        here: bool,
    },
    /// Every chat of the project that was tried is open somewhere else.
    AllOpen {
        /// How many were tried.
        tried: usize,
    },
    /// The project's chat was deleted each time it was about to be opened.
    KeptBeingDeleted,
    /// The store could not do its part.
    Store(PersistenceError),
    /// The store did not answer.
    NoAnswer {
        /// What it was asked to do.
        asked_to: &'static str,
        /// Why there was no answer.
        why: String,
    },
}

impl fmt::Display for OpenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind.as_ref() {
            OpenErrorKind::NotFound { name, .. } => write!(f, "there is no session '{name}'"),
            OpenErrorKind::Open { name, here: true } => {
                write!(f, "session '{name}' is open here already")
            }
            OpenErrorKind::Open { name, here: false } => {
                write!(f, "session '{name}' is open somewhere else")
            }
            OpenErrorKind::AllOpen { tried } => {
                write!(f, "{tried} chats of this project are open somewhere else")
            }
            OpenErrorKind::KeptBeingDeleted => {
                f.write_str("this project's chat keeps being deleted while it is opened")
            }
            OpenErrorKind::Store(error) => write!(f, "{error}"),
            OpenErrorKind::NoAnswer { asked_to, why } => write!(
                f,
                "the session store did not answer when asked to {asked_to}: {why}"
            ),
        }
    }
}

impl std::error::Error for OpenError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self.kind.as_ref() {
            OpenErrorKind::Store(error) => Some(error),
            _ => None,
        }
    }
}

impl From<OpenErrorKind> for OpenError {
    fn from(kind: OpenErrorKind) -> Self {
        Self {
            kind: Box::new(kind),
        }
    }
}

impl From<PersistenceError> for OpenError {
    fn from(error: PersistenceError) -> Self {
        OpenErrorKind::Store(error).into()
    }
}

/// A session that is claimed and there, not read yet.
struct Found {
    session: SessionInfo,
    created: bool,
    unprotected: Option<String>,
    passed_over: Vec<String>,
    others: Vec<String>,
}

/// What came of a claim.
enum Claimed {
    /// Nobody else writes to the session from here on, or nothing can keep
    /// them from it, and then this says why.
    Yes { unprotected: Option<String> },
    /// It is open: in this store, or somewhere else.
    No { here: bool },
}

/// Asks the store one thing. `asked_to` completes "asked to".
async fn ask<M>(
    store: &ActorHandle,
    asked_to: &'static str,
    request: M,
) -> Result<M::Response, OpenError>
where
    M: Request + ActonMessage + 'static,
{
    store
        .ask_with_timeout(request, STORE_REPLY)
        .await
        .map_err(|error| {
            OpenErrorKind::NoAnswer {
                asked_to,
                why: error.to_string(),
            }
            .into()
        })
}

async fn claim(store: &ActorHandle, name: &str) -> Result<Claimed, OpenError> {
    let request = ClaimSession {
        name: name.to_string(),
    };
    Ok(
        match ask(store, "claim the session", request).await?.result? {
            SessionClaim::Held => Claimed::Yes { unprotected: None },
            SessionClaim::Unprotected { why } => Claimed::Yes {
                unprotected: Some(why),
            },
            SessionClaim::HeldHere => Claimed::No { here: true },
            SessionClaim::OpenElsewhere => Claimed::No { here: false },
        },
    )
}

/// Lets go of a session that is not going to be used. The store says
/// nothing but that it is free, and with no answer there is nothing more
/// to do about it.
async fn let_go(store: &ActorHandle, name: &str) {
    let request = ReleaseSession {
        name: name.to_string(),
    };
    if let Err(error) = ask(store, "let the session go", request).await {
        tracing::warn!(%error, session = name, "a session that was not opened may stay claimed");
    }
}

async fn find(store: &ActorHandle, name: &str) -> Result<Option<SessionInfo>, OpenError> {
    let request = ResolveSession {
        name: name.to_string(),
    };
    Ok(ask(store, "look the session up", request).await?.result?)
}

async fn named(
    store: &ActorHandle,
    name: String,
    create: bool,
    system_prompt: Option<String>,
) -> Result<Found, OpenError> {
    // The claim is on the name, so it is made before the session is looked
    // up or made: nothing is created that cannot be had.
    let unprotected = match claim(store, &name).await? {
        Claimed::Yes { unprotected } => unprotected,
        Claimed::No { here } => return Err(OpenErrorKind::Open { name, here }.into()),
    };
    match find_or_create(store, &name, create, system_prompt).await {
        Ok((session, created)) => Ok(Found {
            session,
            created,
            unprotected,
            passed_over: Vec::new(),
            others: Vec::new(),
        }),
        Err(error) => {
            let_go(store, &name).await;
            Err(error)
        }
    }
}

async fn find_or_create(
    store: &ActorHandle,
    name: &str,
    create: bool,
    system_prompt: Option<String>,
) -> Result<(SessionInfo, bool), OpenError> {
    if let Some(session) = find(store, name).await? {
        return Ok((session, false));
    }
    if create {
        let mut session = CreateSession::named(name, AgentId::new());
        session.system_prompt = system_prompt;
        ask(store, "create the session", session).await?.result?;
        if let Some(session) = find(store, name).await? {
            return Ok((session, true));
        }
    }
    // The names only help the person to find the right one.
    let sessions = match ask(store, "list the sessions", ListSessions).await {
        Ok(listed) => listed.result.unwrap_or_default(),
        Err(_) => Vec::new(),
    };
    Err(OpenErrorKind::NotFound {
        name: name.to_string(),
        sessions: sessions.into_iter().map(|session| session.name).collect(),
    }
    .into())
}

async fn of_project(
    store: &ActorHandle,
    project: String,
    name: String,
    system_prompt: Option<String>,
) -> Result<Found, OpenError> {
    // Which chat is free is not in the database. The store is asked for one
    // that is not among those found open, and claiming it then settles
    // whether this store has it: another may have taken it in between, and
    // then the store is asked again.
    let mut passed_over = Vec::new();
    let mut gone = 0;
    while passed_over.len() < MOST_PASSED_OVER {
        let request = OpenProjectSession {
            request: NewProjectSession {
                project: project.clone(),
                preferred_name: name.clone(),
                agent_id: AgentId::new(),
                system_prompt: system_prompt.clone(),
                open_elsewhere: passed_over.clone(),
            },
        };
        let opened = ask(store, "open this project's chat", request)
            .await?
            .result?;
        let answered = opened.session;
        let unprotected = match claim(store, &answered.name).await? {
            Claimed::Yes { unprotected } => unprotected,
            Claimed::No { .. } => {
                passed_over.push(answered.name);
                continue;
            }
        };
        // Between the store's answer and the claim, the session may have
        // been deleted, and one of the same name made anew. What is held is
        // then not what was answered with, and its saves would go to a
        // conversation that is gone. Another writer can also have saved a
        // turn, so what is found now is what counts.
        let now = match find(store, &answered.name).await {
            Ok(now) => now,
            Err(error) => {
                let_go(store, &answered.name).await;
                return Err(error);
            }
        };
        match now.filter(|now| now.conversation_id == answered.conversation_id) {
            Some(session) => {
                return Ok(Found {
                    session,
                    created: opened.created,
                    unprotected,
                    passed_over,
                    others: opened.others,
                })
            }
            None => {
                let_go(store, &answered.name).await;
                gone += 1;
                if gone > MOST_GONE {
                    return Err(OpenErrorKind::KeptBeingDeleted.into());
                }
            }
        }
    }
    Err(OpenErrorKind::AllOpen {
        tried: passed_over.len(),
    }
    .into())
}

async fn new_of_project(
    store: &ActorHandle,
    project: String,
    preferred: String,
    system_prompt: Option<String>,
) -> Result<Found, OpenError> {
    let request = ListChats {
        project: Some(project.clone()),
    };
    let chats = ask(store, "list the project's chats", request)
        .await?
        .result?;
    let ours = |chat: &&ListedChat| chat.session.project.as_ref() == Some(&project);
    let others = |but: &str| {
        let others = chats.iter().filter(ours).filter(|chat| {
            chat.session.set_aside.as_ref().is_none_or(|by| !by.folded) && chat.session.name != but
        });
        others.map(|chat| chat.session.name.clone()).collect()
    };
    for chat in chats.iter().filter(ours) {
        let session = &chat.session;
        let empty = session.message_count == 0 && session.title.is_none();
        let free = matches!(chat.open, OpenIn::Nowhere | OpenIn::Unknown);
        if !empty || !free || session.set_aside.is_some() {
            continue;
        }
        let Claimed::Yes { unprotected } = claim(store, &session.name).await? else {
            continue;
        };
        // Somebody may have had it since it was listed.
        match still_new(store, &session.name, system_prompt.as_deref()).await {
            Ok(Some(session)) => {
                return Ok(Found {
                    others: others(&session.name),
                    session,
                    created: true,
                    unprotected,
                    passed_over: Vec::new(),
                })
            }
            Ok(None) => let_go(store, &session.name).await,
            Err(error) => {
                let_go(store, &session.name).await;
                return Err(error);
            }
        }
    }

    let sessions = ask(store, "list the sessions", ListSessions)
        .await?
        .result?;
    let mut taken: HashSet<String> = sessions.into_iter().map(|session| session.name).collect();
    for _ in 0..MOST_PASSED_OVER {
        let name = free_session_name(&preferred, |name| taken.contains(name));
        // The claim is on the name, as in `named`.
        let Claimed::Yes { unprotected } = claim(store, &name).await? else {
            taken.insert(name);
            continue;
        };
        let made = make(store, &name, &project, system_prompt.clone()).await;
        match made {
            Ok(Some(session)) => {
                return Ok(Found {
                    session,
                    created: true,
                    unprotected,
                    passed_over: Vec::new(),
                    others: others(&name),
                })
            }
            Ok(None) => {
                let_go(store, &name).await;
                taken.insert(name);
            }
            Err(error) => {
                let_go(store, &name).await;
                return Err(error);
            }
        }
    }
    Err(OpenErrorKind::AllOpen {
        tried: MOST_PASSED_OVER,
    }
    .into())
}

/// Makes a chat of `project` under a name that is claimed. `None` when
/// somebody else made one of that name before it was.
async fn make(
    store: &ActorHandle,
    name: &str,
    project: &str,
    system_prompt: Option<String>,
) -> Result<Option<SessionInfo>, OpenError> {
    if find(store, name).await?.is_some() {
        return Ok(None);
    }
    let mut session = CreateSession::named(name, AgentId::new());
    session.system_prompt = system_prompt;
    session.project = Some(project.to_string());
    ask(store, "create the session", session).await?.result?;
    find(store, name).await
}

/// The claimed session, if it is what one made now would be.
async fn still_new(
    store: &ActorHandle,
    name: &str,
    system_prompt: Option<&str>,
) -> Result<Option<SessionInfo>, OpenError> {
    let Some(session) = find(store, name).await? else {
        return Ok(None);
    };
    let request = LoadSessionSettings {
        name: name.to_string(),
    };
    let settings = ask(store, "read the session's settings", request)
        .await?
        .result?;
    let is_new = session.message_count == 0
        && session.title.is_none()
        && session.metadata.is_none()
        && session.system_prompt.as_deref() == system_prompt
        && settings.is_none();
    Ok(is_new.then_some(session))
}

/// Reads a session that nobody else writes to any more.
async fn read(store: &ActorHandle, found: Found) -> Result<OpenedChat, OpenError> {
    let request = LoadSessionSettings {
        name: found.session.name.clone(),
    };
    let settings = ask(store, "read the session's settings", request)
        .await?
        .result?;
    let request = LoadConversationHistory {
        conversation_id: found.session.conversation_id.clone(),
    };
    let mut history = ask(store, "load the session", request).await?.result?;
    let (mut added, mut work) = (Vec::new(), Vec::new());
    if !note::asked_since_an_answer(&history).is_empty() {
        let (said, notes) = everything(store, &found.session.conversation_id).await?;
        added = note::added_last(&history, &note::began_a_turn(&said, &notes));
        let (asked, rows) = (note::questions(&said), found.session.message_count);
        work = note::work_of_a_cut_turn(&notes, asked, rows);
    }
    let unsaved = work.len();
    history.append(&mut work);
    Ok(OpenedChat {
        session: found.session,
        created: found.created,
        unprotected: found.unprotected,
        passed_over: found.passed_over,
        others: found.others,
        history,
        added,
        unsaved,
        settings: ConversationSettings::read(settings.as_deref()),
        stored: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actor_host::ActorHost;
    use crate::llm::SamplingParams;
    use crate::memory::{
        InitMemoryStore, MemoryStore, PersistenceConfig, ProjectSession, ProjectSessionOpened,
        SaveSessionSettings, SaveSessionTurn, SessionClaimed, SessionReleased, SessionResolved,
    };
    use crate::messages::ToolCall;
    use crate::providers::ProviderInfo;
    use crate::providers::ProviderLocation;
    use crate::session::note::{Ending, Note};
    use crate::session::turn::Attempt;
    use crate::types::TurnId;
    use std::path::Path;
    use std::slice;

    const PROJECT: &str = "/work/api";

    /// A store on the database in `folder`, as each program has its own.
    async fn a_store(runtime: &mut ActorRuntime, folder: &Path) -> ActorHandle {
        let store = MemoryStore::spawn(runtime).await;
        let file = folder.join("sessions.db");
        store
            .ask(InitMemoryStore {
                config: PersistenceConfig::new(file.to_string_lossy()),
            })
            .await
            .expect("the store answers")
            .result
            .expect("the database opens");
        store
    }

    fn of_project() -> OpenChat {
        OpenChat::of_project(PROJECT, "api").with_system_prompt("Be brief.")
    }

    async fn say(store: &ActorHandle, chat: &OpenedChat, asked: &str, answered: &str) {
        let mut history = chat.history.clone();
        history.push(Message::user(asked));
        history.push(Message::assistant(answered));
        let turn = chat
            .saved()
            .added(&history, &[], Attempt::First, &[])
            .into_session_turn(&chat.session.name, chat.session.conversation_id.clone());
        let saved = store.ask(SaveSessionTurn { turn }).await;
        saved
            .expect("the store answers")
            .result
            .expect("it is saved");
    }

    #[tokio::test]
    async fn a_chat_is_opened_again_where_it_was_left() {
        let folder = tempfile::tempdir().expect("a folder");
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let store = a_store(&mut runtime, folder.path()).await;

        let first = of_project().ask(&store).await.expect("a new chat");
        assert!(first.created);
        assert_eq!(first.session.name, "api");
        assert_eq!(first.session.project.as_deref(), Some(PROJECT));
        assert_eq!(first.session.system_prompt.as_deref(), Some("Be brief."));
        assert_eq!(first.saved(), Saved::default().at(0));
        say(&store, &first, "one", "First.").await;
        let_go(&store, "api").await;

        let again = OpenChat::named("api")
            .with_system_prompt("Another prompt.")
            .ask(&store)
            .await
            .expect("it is there");
        assert!(!again.created);
        // The prompt it was made with stays.
        assert_eq!(again.session.system_prompt.as_deref(), Some("Be brief."));
        assert_eq!(
            again.history,
            [Message::user("one"), Message::assistant("First.")]
        );
        assert_eq!(again.saved(), Saved::all_of(&again.history).at(2));
        say(&store, &again, "two", "Second.").await;
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn what_was_added_to_a_question_with_no_answer_is_known_again() {
        let folder = tempfile::tempdir().expect("a folder");
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let store = a_store(&mut runtime, folder.path()).await;
        let chat = of_project().ask(&store).await.expect("a new chat");
        assert_eq!(chat.added, []);
        say(&store, &chat, "one", "First.").await;

        let call = ToolCall {
            id: "call_1".to_string(),
            name: "look".to_string(),
            arguments: serde_json::json!({}),
        };
        let added = Message::user("in feet");
        let history = [
            Message::user("one"),
            Message::assistant("First."),
            Message::user("how tall is it?"),
            Message::assistant_with_tools("", vec![call]),
            Message::tool("call_1", "3 m"),
            added.clone(),
        ];
        let saved = Saved::all_of(&history[..2]).at(2);
        let stopped = saved.added(&history, slice::from_ref(&added), Attempt::First, &[]);
        let mut note = Note::ended(Ending::Stopped);
        note.added_at = vec![0];
        let note = note.for_turn(TurnId::new(), 1).expect("it is written");
        let turn = stopped
            .into_session_turn(&chat.session.name, chat.session.conversation_id.clone())
            .with_note(note);
        let result = store.ask(SaveSessionTurn { turn }).await;
        result.expect("it answers").result.expect("it is saved");
        let_go(&store, &chat.session.name).await;

        let again = of_project().ask(&store).await.expect("it is there");
        assert_eq!(again.history, history);
        assert_eq!(again.added, slice::from_ref(&added));
        assert!(again
            .saved()
            .awaits_answer(&again.history, &again.added, &history[2]));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_name_nobody_used_is_an_error_unless_it_may_be_made() {
        let folder = tempfile::tempdir().expect("a folder");
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let store = a_store(&mut runtime, folder.path()).await;
        let work = || OpenChat::named("work");
        of_project().ask(&store).await.expect("a new chat");

        let error = work().ask(&store).await.expect_err("nothing is there");
        let OpenErrorKind::NotFound { name, sessions } = *error.kind else {
            panic!("{error}");
        };
        assert_eq!((name.as_str(), sessions), ("work", vec!["api".to_string()]));

        // The name was let go of, so it can be had now.
        let made = work().or_create().ask(&store).await.expect("made");
        assert!(made.created);
        assert_eq!(made.session.project, None);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_chat_that_is_open_is_refused_by_name_and_passed_over_for_a_project() {
        let folder = tempfile::tempdir().expect("a folder");
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let store = a_store(&mut runtime, folder.path()).await;
        let elsewhere = a_store(&mut runtime, folder.path()).await;
        of_project().ask(&store).await.expect("a new chat");

        for (asked, is_here) in [(&store, true), (&elsewhere, false)] {
            let error = OpenChat::named("api")
                .ask(asked)
                .await
                .expect_err("it is open");
            let OpenErrorKind::Open { name, here } = *error.kind else {
                panic!("{error}");
            };
            assert_eq!((name.as_str(), here), ("api", is_here));
        }

        // The other program gets the project's next chat, and so does a
        // second window of this one.
        let next = of_project().ask(&elsewhere).await.expect("the next chat");
        assert_eq!(next.session.name, "api-2");
        assert_eq!(next.passed_over, ["api"]);
        assert_eq!(next.others, ["api"]);
        let third = of_project().ask(&store).await.expect("one more");
        assert_eq!(third.session.name, "api-3");
        assert_eq!(third.passed_over.len(), 2, "{:?}", third.passed_over);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A store in which the chat that was found is always gone, with
    /// another of its name in its place, by the time it is claimed.
    #[acton_actor]
    struct Forgetful {
        claimed: usize,
        released: usize,
    }

    #[acton_message]
    struct Count;

    #[acton_message]
    struct Counted {
        claimed: usize,
        released: usize,
    }

    impl Request for Count {
        type Response = Counted;
    }

    #[tokio::test]
    async fn a_chat_that_was_deleted_and_made_again_is_not_the_one_that_was_found() {
        fn made_now() -> SessionInfo {
            SessionInfo {
                name: "api".to_string(),
                conversation_id: ConversationId::new(),
                agent_id: AgentId::new(),
                system_prompt: None,
                created_at: String::new(),
                last_active: String::new(),
                message_count: 0,
                set_aside: None,
                metadata: None,
                project: Some(PROJECT.to_string()),
                title: None,
            }
        }

        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let mut store = runtime.new_actor::<Forgetful>();
        store.act_on::<OpenProjectSession>(|_, envelope| {
            let reply = envelope.reply_envelope();
            let result = Ok(ProjectSession {
                session: made_now(),
                created: false,
                others: Vec::new(),
            });
            Reply::pending(async move { reply.send(ProjectSessionOpened { result }).await })
        });
        store.act_on::<ResolveSession>(|_, envelope| {
            let reply = envelope.reply_envelope();
            let result = Ok(Some(made_now()));
            Reply::pending(async move { reply.send(SessionResolved { result }).await })
        });
        store.mutate_on::<ClaimSession>(|actor, envelope| {
            actor.model.claimed += 1;
            let reply = envelope.reply_envelope();
            let result = Ok(SessionClaim::Held);
            Reply::pending(async move { reply.send(SessionClaimed { result }).await })
        });
        store.mutate_on::<ReleaseSession>(|actor, envelope| {
            actor.model.released += 1;
            let reply = envelope.reply_envelope();
            Reply::pending(async move { reply.send(SessionReleased).await })
        });
        store.mutate_on::<Count>(|actor, envelope| {
            let reply = envelope.reply_envelope();
            let counted = Counted {
                claimed: actor.model.claimed,
                released: actor.model.released,
            };
            Reply::pending(async move { reply.send(counted).await })
        });
        let store = store.start().await;

        let error = of_project().ask(&store).await.expect_err("it keeps going");

        assert!(matches!(*error.kind, OpenErrorKind::KeptBeingDeleted));
        let counted = store.ask(Count).await.expect("the store answers");
        assert_eq!(counted.claimed, MOST_GONE + 1);
        assert_eq!(counted.released, counted.claimed);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    async fn listed(store: &ActorHandle, project: Option<&str>) -> Vec<(String, OpenIn)> {
        let project = project.map(str::to_string);
        let listed = store.ask(ListChats { project }).await;
        let chats = listed.expect("the store answers").result.expect("a list");
        let mut chats: Vec<_> = chats
            .into_iter()
            .map(|chat| (chat.session.name, chat.open))
            .collect();
        chats.sort_by(|a, b| a.0.cmp(&b.0));
        chats
    }

    #[tokio::test]
    async fn a_projects_list_says_who_has_each_chat_open() {
        let folder = tempfile::tempdir().expect("a folder");
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let store = a_store(&mut runtime, folder.path()).await;
        let elsewhere = a_store(&mut runtime, folder.path()).await;
        of_project().ask(&store).await.expect("a new chat");
        of_project().ask(&elsewhere).await.expect("the next chat");
        let free = OpenChat::named("free").or_create().ask(&store).await;
        let_go(&store, &free.expect("made").session.name).await;
        let other = OpenChat::of_project("/work/web", "web").ask(&store).await;
        other.expect("another project's");

        let chat = |name: &str, open| (name.to_string(), open);
        let ours = [
            chat("api", OpenIn::Here),
            chat("api-2", OpenIn::Elsewhere),
            chat("free", OpenIn::Nowhere),
        ];
        assert_eq!(listed(&store, Some(PROJECT)).await, ours);
        let all = [&ours[..], &[chat("web", OpenIn::Here)]].concat();
        assert_eq!(listed(&store, None).await, all);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// Two terminals open the list over and over while a third opens the
    /// chat by its name, as `--session NAME` does.
    #[tokio::test(flavor = "multi_thread", worker_threads = 3)]
    async fn lists_opened_all_the_time_do_not_keep_a_chat_from_being_opened() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let folder = tempfile::tempdir().expect("a folder");
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let store = a_store(&mut runtime, folder.path()).await;
        of_project().ask(&store).await.expect("a new chat");
        let_go(&store, "api").await;

        let over = Arc::new(AtomicBool::new(false));
        let mut lists = Vec::new();
        for _ in 0..2 {
            let lister = a_store(&mut runtime, folder.path()).await;
            let over = Arc::clone(&over);
            lists.push(tokio::spawn(async move {
                while !over.load(Ordering::Relaxed) {
                    assert_eq!(listed(&lister, Some(PROJECT)).await.len(), 1);
                }
            }));
        }
        for time in 0..50 {
            let opened = OpenChat::named("api").ask(&store).await;
            opened.unwrap_or_else(|error| panic!("at time {time}: {error}"));
            let_go(&store, "api").await;
        }
        over.store(true, Ordering::Relaxed);
        for list in lists {
            list.await.expect("it listed until the end");
        }
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_new_chat_is_one_that_was_left_empty_or_one_that_is_made() {
        let folder = tempfile::tempdir().expect("a folder");
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let store = a_store(&mut runtime, folder.path()).await;
        let new = || OpenChat::new_of_project(PROJECT, "api").with_system_prompt("Be brief.");

        let first = new().ask(&store).await.expect("a new chat");
        assert!(first.created);
        assert_eq!(first.session.project.as_deref(), Some(PROJECT));
        // The first is empty, and open.
        let second = new().ask(&store).await.expect("another");
        assert_eq!(second.session.name, "api-2");
        assert_eq!(second.others, ["api"]);
        say(&store, &first, "one", "First.").await;
        for name in ["api", "api-2"] {
            let_go(&store, name).await;
        }

        // Nothing was said in the second, so it is as good as new.
        let again = new().ask(&store).await.expect("the empty one");
        assert!(again.created);
        assert_eq!(again.session.name, "api-2");
        let_go(&store, "api-2").await;

        // It would be sent another prompt than a new one.
        let other = OpenChat::new_of_project(PROJECT, "api").with_system_prompt("Be kind.");
        let other = other.ask(&store).await.expect("one of its own");
        assert_eq!(other.session.name, "api-3");
        // A chosen setting would come along.
        let settings = Some(r#"{"temperature":0.2}"#.to_string());
        let name = "api-2".to_string();
        let saved = store.ask(SaveSessionSettings { name, settings }).await;
        saved.expect("it answers").result.expect("it is saved");
        let last = new().ask(&store).await.expect("one more");
        assert_eq!(last.session.name, "api-4");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    fn a_provider(name: &str, is_default: bool, location: ProviderLocation) -> ProviderInfo {
        ProviderInfo {
            name: name.to_string(),
            model: "a-model".to_string(),
            service: name.to_string(),
            is_default,
            location,
            context_window: None,
            reasoning_efforts: Vec::new(),
            thinking: None,
            uses_chatgpt_plan: false,
        }
    }

    #[tokio::test]
    async fn a_chat_that_would_go_to_somebody_new_says_so_before_it_does() {
        let folder = tempfile::tempdir().expect("a folder");
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let store = a_store(&mut runtime, folder.path()).await;
        let hosted = || ProviderLocation::Hosted {
            host: "api.example.com".to_string(),
        };
        let near = a_provider("near", false, ProviderLocation::ThisMachine);
        let providers = [a_provider("far", true, hosted()), near.clone()];
        let own = ConversationSettings::read;

        // Nothing was said yet, so nothing would leave.
        let chat = of_project().ask(&store).await.expect("a new chat");
        let new = chat
            .new_place(&store, &own(None), &Finds::new(&providers))
            .await;
        assert_eq!(new.expect("it is read"), None);
        say(&store, &chat, "zero", "None.").await;
        let_go(&store, "api").await;

        // The chat does not say where that went.
        let chat = of_project().ask(&store).await.expect("it is there");
        let new = chat
            .new_place(&store, &own(None), &Finds::new(&providers))
            .await;
        let new = new.expect("it is read").expect("it may be new");
        assert_eq!((new.answering.provider.as_str(), &new.last), ("far", &None));

        let mut note = Note::ended(Ending::Complete);
        note.answered_by = Some(AnsweredBy::of(&near));
        let mut history = chat.history.clone();
        history.extend([Message::user("one"), Message::assistant("First.")]);
        let turn = chat
            .saved()
            .added(&history, &[], Attempt::First, &[])
            .into_session_turn("api", chat.session.conversation_id.clone())
            .with_note(note.for_turn(TurnId::new(), 1).expect("it is written"));
        let saved = store.ask(SaveSessionTurn { turn }).await;
        saved.expect("it answers").result.expect("it is saved");
        let_go(&store, "api").await;

        let chat = of_project().ask(&store).await.expect("it is there");
        let moved = r#"{"provider":"far","provider_hosted_at":"api.example.com"}"#;
        let before = r#"{"provider":"far","provider_hosted_at":"api.example.org"}"#;
        let asked = own(None).asked_for(Some("far".to_string()), SamplingParams::default());
        for (settings, asks) in [
            (own(None), true),
            (own(Some(r#"{"provider":"near"}"#)), false),
            // The person moved it there, or named the provider just now.
            (own(Some(moved)), false),
            (asked, false),
            // The provider has another address since.
            (own(Some(before)), true),
            // What it stayed near is gone.
            (own(Some(r#"{"provider":"gone"}"#)), true),
        ] {
            let new = chat
                .new_place(&store, &settings, &Finds::new(&providers))
                .await;
            let new = new.expect("it is read");
            assert_eq!(new.is_some(), asks, "{settings:?}");
            let gone = settings.provider().filter(|name| *name == "gone");
            let instead_of = new.as_ref().and_then(|new| new.instead_of.as_deref());
            assert_eq!(instead_of, gone);
            assert!(new.is_none_or(|new| new.last == Some(note::Sent::Here)));
        }
        runtime.shutdown_all().await.expect("a clean shutdown");
    }
}
