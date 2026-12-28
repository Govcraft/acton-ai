//! Memory Store actor for persistence operations.
//!
//! The `MemoryStore` actor awaits database operations in its handlers.
//! Writes run in mailbox order while independent reads may overlap.
//!
//! # Replies are `ask`-oriented
//!
//! Every request in this module has a matching response type carrying a
//! `Result`, and every failure path replies. Use [`ActorHandle::ask`] to issue
//! them:
//!
//! ```rust,ignore
//! let loaded = store.ask(LoadMemories { agent_id, limit: None }).await?;
//! let memories = loaded.result?;
//! ```
//!
//! A plain `store.send(...)` sets the store itself as the return address.
//! Use `ask` for a direct result, or send through an envelope created by
//! the calling actor to receive the reply in its mailbox.

use crate::checkpoint::{CheckpointRecord, CheckpointStatus};
use crate::clock::{EventTime, TimeSource};
use crate::memory::branch::{self, Branched, SessionBranch};
use crate::memory::chats::{listed, ListedChat};
use crate::memory::context::{ContextStats, ContextWindow, ContextWindowConfig};
use crate::memory::embeddings::{Embedding, Memory, ScoredMemory};
use crate::memory::error::PersistenceError;
use crate::memory::persistence::free_session_name;
use crate::memory::persistence::{
    self, AgentStateSnapshot, NewProjectSession, PersistenceConfig, ProjectSession, SessionInfo,
    SessionTurn,
};
use crate::memory::session_claims::{Locked, NamedSlot, SessionClaim, SessionClaims, SessionLocks};
use crate::messages::Message;
use crate::tell;
use crate::types::{AgentId, CheckpointId, ConversationId, MemoryId, MessageId};
use acton_reactive::prelude::*;
use libsql::{Connection, Database};
use std::collections::HashSet;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

// =============================================================================
// Messages
// =============================================================================

/// Message to initialize the Memory Store with configuration.
///
/// Answered once the database is open and the store has been handed its
/// connection, so `ask` it to learn whether the store came up and why not if
/// it did not. Everything sent after the answer arrives finds the store
/// ready.
#[acton_message]
pub struct InitMemoryStore {
    /// The persistence configuration
    pub config: PersistenceConfig,
}

impl Request for InitMemoryStore {
    type Response = OperationCompleted;
}

/// Request to create a new conversation.
#[acton_message]
pub struct CreateConversation {
    /// The agent creating the conversation
    pub agent_id: AgentId,
}

/// Response with the newly created conversation ID.
#[acton_message]
pub struct ConversationCreated {
    /// The new conversation ID, or why one could not be created
    pub result: Result<ConversationId, PersistenceError>,
}

impl Request for CreateConversation {
    type Response = ConversationCreated;
}

/// Request to save a message.
#[acton_message]
pub struct SaveMessage {
    /// The conversation to add the message to
    pub conversation_id: ConversationId,
    /// The message to save
    pub message: Message,
}

/// Response with the saved message ID.
#[acton_message]
pub struct MessageSaved {
    /// The ID of the saved message, or why it could not be saved
    pub result: Result<MessageId, PersistenceError>,
}

impl Request for SaveMessage {
    type Response = MessageSaved;
}

/// Request to load conversation messages.
#[acton_message]
pub struct LoadConversation {
    /// The conversation to load
    pub conversation_id: ConversationId,
}

/// Response with the loaded messages.
#[acton_message]
pub struct ConversationLoaded {
    /// The conversation that was requested
    pub conversation_id: ConversationId,
    /// The messages in the conversation, or why they could not be loaded
    pub result: Result<Vec<Message>, PersistenceError>,
}

impl Request for LoadConversation {
    type Response = ConversationLoaded;
}

/// Request to save one turn of a session: what was sent, the summaries the
/// turn made and what came back, in that order and all together.
///
/// The session's last-active time moves to when the store handles the
/// request. A turn that cannot be saved whole is not saved at all.
#[acton_message]
pub struct SaveSessionTurn {
    /// The turn.
    pub turn: SessionTurn,
}

/// Reply to [`SaveSessionTurn`].
#[acton_message]
pub struct SessionTurnSaved {
    /// How many rows the turn added, or why none of it was saved.
    pub result: Result<usize, PersistenceError>,
}

impl Request for SaveSessionTurn {
    type Response = SessionTurnSaved;
}

/// Request for the notes an application saved with a conversation's turns
/// (see [`TurnNote`](crate::memory::TurnNote)), in the order the turns were
/// saved.
///
/// Sent after the turns it should cover, the answer holds their notes: the
/// store handles its messages in order.
#[acton_message]
pub struct LoadTurnNotes {
    /// The conversation whose notes to load.
    pub conversation_id: ConversationId,
}

/// Reply to [`LoadTurnNotes`].
#[acton_message]
pub struct TurnNotesLoaded {
    /// The conversation that was requested.
    pub conversation_id: ConversationId,
    /// One note per turn that carried one, oldest first, or why they could
    /// not be loaded.
    pub result: Result<Vec<crate::memory::TurnNote>, PersistenceError>,
}

impl Request for LoadTurnNotes {
    type Response = TurnNotesLoaded;
}

/// Request for every session as a list shows it, most recently active
/// first: name, project, times, message count and the start of its first
/// message. Unlike [`ListSessions`] the answer carries no metadata,
/// settings or system prompt, so its size does not grow with what an
/// application stores in a session.
#[acton_message]
pub struct ListSessionSummaries;

/// Reply to [`ListSessionSummaries`].
#[acton_message]
pub struct SessionSummaryList {
    /// The sessions, or why they could not be listed.
    pub result: Result<Vec<crate::memory::SessionSummary>, PersistenceError>,
}

impl Request for ListSessionSummaries {
    type Response = SessionSummaryList;
}

/// Request for the chats a person can choose from, most recently active
/// first, each with who has it open. See [`ListedChat`].
///
/// Nothing is claimed. A chat that nobody has open can be open by the time
/// it is chosen, and opening it says so then.
#[acton_message]
pub struct ListChats {
    /// The root directory of a project, as [`OpenProjectSession`] is given
    /// it: its chats are listed, and those of no project. `None` lists every
    /// chat.
    pub project: Option<String>,
}

/// Reply to [`ListChats`].
#[acton_message]
pub struct ChatList {
    /// The chats, or why they could not be listed.
    pub result: Result<Vec<ListedChat>, PersistenceError>,
}

impl Request for ListChats {
    type Response = ChatList;
}

/// Request for a conversation as it stood when it was last saved, to
/// continue it: each summary stands in for the messages it covers.
///
/// [`LoadConversation`] answers with every message ever saved instead.
#[acton_message]
pub struct LoadConversationHistory {
    /// The conversation to load.
    pub conversation_id: ConversationId,
}

/// Reply to [`LoadConversationHistory`].
#[acton_message]
pub struct ConversationHistoryLoaded {
    /// The conversation that was requested.
    pub conversation_id: ConversationId,
    /// The history to continue from, or why it could not be loaded.
    pub result: Result<Vec<Message>, PersistenceError>,
}

impl Request for LoadConversationHistory {
    type Response = ConversationHistoryLoaded;
}

/// Request to get an agent's latest conversation.
#[acton_message]
pub struct GetLatestConversation {
    /// The agent to query
    pub agent_id: AgentId,
}

/// Response with the agent's most recent conversation.
#[acton_message]
pub struct LatestConversationResponse {
    /// The latest conversation ID, `Ok(None)` if the agent has none, or why
    /// the lookup failed
    pub result: Result<Option<ConversationId>, PersistenceError>,
}

impl Request for GetLatestConversation {
    type Response = LatestConversationResponse;
}

/// Request to save an agent state snapshot.
#[acton_message]
pub struct SaveAgentState {
    /// The state snapshot to save
    pub snapshot: AgentStateSnapshot,
}

impl Request for SaveAgentState {
    type Response = OperationCompleted;
}

/// Request to load an agent state snapshot.
#[acton_message]
pub struct LoadAgentState {
    /// The agent to load state for
    pub agent_id: AgentId,
}

/// Response with the agent's stored state.
#[acton_message]
pub struct AgentStateLoaded {
    /// The stored snapshot, `Ok(None)` if the agent has none, or why the load
    /// failed
    pub result: Result<Option<AgentStateSnapshot>, PersistenceError>,
}

impl Request for LoadAgentState {
    type Response = AgentStateLoaded;
}

/// Request to delete a conversation.
#[acton_message]
pub struct DeleteConversation {
    /// The conversation to delete
    pub conversation_id: ConversationId,
}

impl Request for DeleteConversation {
    type Response = OperationCompleted;
}

/// Request to list all conversations for an agent.
#[acton_message]
pub struct ListConversations {
    /// The agent to query
    pub agent_id: AgentId,
}

/// Response with the agent's conversations.
#[acton_message]
pub struct ConversationList {
    /// The conversation IDs, most recent first, or why they could not be listed
    pub result: Result<Vec<ConversationId>, PersistenceError>,
}

impl Request for ListConversations {
    type Response = ConversationList;
}

/// Response for a request whose only outcome is success or failure.
///
/// Used by the delete and state-save requests, which have nothing to return
/// but still need to report failure rather than fail silently.
#[acton_message]
pub struct OperationCompleted {
    /// The operation that was attempted, for logging and correlation
    pub operation: &'static str,
    /// Whether it succeeded, and why not if it did not
    pub result: Result<(), PersistenceError>,
}

// -----------------------------------------------------------------------------
// Session Messages
//
// A session is a named handle on a conversation: the name is the caller's
// (an embedder's own session id, a CLI user's label), the conversation is
// minted here. `metadata` is the embedder's per-session state, stored
// verbatim and never interpreted by the store.
// -----------------------------------------------------------------------------

/// Request to create a named session and the conversation behind it.
///
/// Fails when a session with that name already exists: names are the
/// caller's identity for a session, so a collision is a caller bug, not a
/// reason to hand back somebody else's conversation.
#[acton_message]
#[non_exhaustive]
pub struct CreateSession {
    /// The caller's name for the session; unique across the store.
    pub name: String,
    /// The agent owning the session's conversation.
    pub agent_id: AgentId,
    /// The system prompt the session runs under, if it has one.
    pub system_prompt: Option<String>,
    /// The caller's own state for the session, stored verbatim.
    pub metadata: Option<String>,
    /// The project the session is a chat of, stored as given: pass what
    /// [`OpenProjectSession`] is passed for the same folder. For a new chat
    /// in a project that already has chats. `None` for a session of no
    /// project.
    pub project: Option<String>,
    /// The ID its conversation already runs under. `None` has the store
    /// give it a new one.
    pub conversation: Option<ConversationId>,
}

impl CreateSession {
    /// A session by this name for this agent, with no system prompt, no
    /// metadata and no project, and a new conversation.
    #[must_use]
    pub fn named(name: impl Into<String>, agent_id: AgentId) -> Self {
        Self {
            name: name.into(),
            agent_id,
            system_prompt: None,
            metadata: None,
            project: None,
            conversation: None,
        }
    }

    /// Sets the system prompt the session's conversation starts with.
    #[must_use]
    pub fn with_system_prompt(mut self, system_prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(system_prompt.into());
        self
    }

    /// Sets the session's metadata, a JSON text of the application's own.
    #[must_use]
    pub fn with_metadata(mut self, metadata: impl Into<String>) -> Self {
        self.metadata = Some(metadata.into());
        self
    }

    /// Creates the session as another chat of this project.
    #[must_use]
    pub fn in_project(mut self, project: impl Into<String>) -> Self {
        self.project = Some(project.into());
        self
    }

    /// Creates the session behind a conversation that already runs, under
    /// [the ID it has](crate::conversation::Conversation::id).
    ///
    /// An application can start a chat, and create its session once there is
    /// something to save. What was recorded under the ID until then belongs
    /// to the session. The request is refused with
    /// [`ConversationExists`](crate::memory::PersistenceErrorKind::ConversationExists)
    /// when the store has a conversation with that ID.
    #[must_use]
    pub fn for_conversation(mut self, conversation: ConversationId) -> Self {
        self.conversation = Some(conversation);
        self
    }
}

/// Reply to [`CreateSession`].
#[acton_message]
pub struct SessionCreated {
    /// The session's conversation, or why there is none.
    pub result: Result<ConversationId, PersistenceError>,
}

impl Request for CreateSession {
    type Response = SessionCreated;
}

/// Request for a project's own chat, creating it the first time.
///
/// A project has at most one such session. Asking again, from this process
/// or another one, answers with the session the first request created.
#[acton_message]
pub struct OpenProjectSession {
    /// The project and what its chat is created with when it has none yet.
    pub request: NewProjectSession,
}

/// Reply to [`OpenProjectSession`].
#[acton_message]
pub struct ProjectSessionOpened {
    /// The project's chat and whether this request created it, or why it
    /// could not be opened.
    pub result: Result<ProjectSession, PersistenceError>,
}

impl Request for OpenProjectSession {
    type Response = ProjectSessionOpened;
}

/// Request to look a session up by name.
#[acton_message]
pub struct ResolveSession {
    /// The session's name.
    pub name: String,
}

/// Reply to [`ResolveSession`].
#[acton_message]
pub struct SessionResolved {
    /// The session, `None` when no session has that name, or why the lookup
    /// failed.
    pub result: Result<Option<SessionInfo>, PersistenceError>,
}

impl Request for ResolveSession {
    type Response = SessionResolved;
}

/// Request for every session in the store, most recently active first.
#[acton_message]
pub struct ListSessions;

/// Reply to [`ListSessions`].
#[acton_message]
pub struct SessionList {
    /// The sessions, or why they could not be listed.
    pub result: Result<Vec<SessionInfo>, PersistenceError>,
}

impl Request for ListSessions {
    type Response = SessionList;
}

/// Request to mark a session as active now.
///
/// Touching a name nobody holds succeeds and changes nothing.
#[acton_message]
pub struct TouchSession {
    /// The session's name.
    pub name: String,
}

impl Request for TouchSession {
    type Response = OperationCompleted;
}

/// Request for what a session remembers of its settings.
#[acton_message]
pub struct LoadSessionSettings {
    /// The session's name.
    pub name: String,
}

/// Reply to [`LoadSessionSettings`].
#[acton_message]
pub struct SessionSettingsLoaded {
    /// The settings as the chat wrote them, `None` when the session
    /// remembers none, or why they could not be read.
    pub result: Result<Option<String>, PersistenceError>,
}

impl Request for LoadSessionSettings {
    type Response = SessionSettingsLoaded;
}

/// Request for the turn a session is in, for a fact saved from it to name.
#[acton_message]
pub struct SessionTurnNow {
    /// The session's name.
    pub name: String,
}

/// Reply to [`SessionTurnNow`].
#[acton_message]
pub struct SessionTurnCounted {
    /// The turn, counted from 1. `None` when no session has that name, or
    /// why it could not be read.
    pub result: Result<Option<u32>, PersistenceError>,
}

impl Request for SessionTurnNow {
    type Response = SessionTurnCounted;
}

/// Request to replace what a session remembers of its settings.
///
/// `None` forgets them. Answers a not-found failure when no session has
/// that name.
#[acton_message]
pub struct SaveSessionSettings {
    /// The session's name.
    pub name: String,
    /// The settings, stored as given. The store does not read them.
    pub settings: Option<String>,
}

impl Request for SaveSessionSettings {
    type Response = OperationCompleted;
}

/// Request to replace a session's metadata.
///
/// `None` clears it. Answers a not-found failure when no session has that
/// name, so a caller keeping state for a session it believes exists learns
/// that it does not.
#[acton_message]
pub struct UpdateSessionMetadata {
    /// The session's name.
    pub name: String,
    /// The new metadata, stored verbatim.
    pub metadata: Option<String>,
}

impl Request for UpdateSessionMetadata {
    type Response = OperationCompleted;
}

/// Request to set what the person calls a session, or to clear it with
/// `None`.
///
/// The session's name is its identity and stays. A rename is not a use:
/// the session's last-active time is left alone, so it keeps its place in
/// a list sorted by it. Fails with a not-found error when no session has
/// that name, and when the title is over
/// [`MAX_SESSION_TITLE_BYTES`](super::persistence::MAX_SESSION_TITLE_BYTES).
#[acton_message]
pub struct SetSessionTitle {
    /// The session's name.
    pub name: String,
    /// The title, trimmed before it is stored. `None` or an empty one
    /// clears it.
    pub title: Option<String>,
}

impl Request for SetSessionTitle {
    type Response = OperationCompleted;
}

/// Request to claim a session before writing to it, so that no other store
/// writes to it too. See [`SessionClaim`] for what can come of it.
///
/// The claim is on the name, and nothing is said about whether there is
/// such a session: claim first, then look it up or create it, and nothing
/// is created that cannot be written to. The store has the session until
/// [`ReleaseSession`], until the session is deleted, or until it stops.
///
/// Saving does not ask for a claim. It is for front ends that would
/// otherwise mix two chats in one history.
#[acton_message]
pub struct ClaimSession {
    /// The session's name.
    pub name: String,
}

/// Reply to [`ClaimSession`].
#[acton_message]
pub struct SessionClaimed {
    /// Who has the session now, or why the store could not try.
    pub result: Result<SessionClaim, PersistenceError>,
}

impl Request for ClaimSession {
    type Response = SessionClaimed;
}

/// Request to let go of a session taken with [`ClaimSession`].
///
/// Everything this store was asked to save before is saved by the time it
/// is let go. Releasing a session the store does not have succeeds: the
/// caller wanted it free of this store, and it is.
#[acton_message]
pub struct ReleaseSession {
    /// The session's name.
    pub name: String,
}

/// Reply to [`ReleaseSession`]. Once it lands, another store can claim the
/// session.
#[acton_message]
pub struct SessionReleased;

impl Request for ReleaseSession {
    type Response = SessionReleased;
}

/// Request to delete a session, its conversation, and every message in it.
///
/// A session another store has claimed is not deleted, and the answer says
/// so ([`is_session_open_elsewhere`]): that store would go on writing to a
/// conversation that is gone. A session this store has is deleted, and its
/// claim ends with it.
///
/// Deleting a name nobody holds succeeds: the caller wanted it gone, and it
/// is gone.
///
/// [`is_session_open_elsewhere`]: PersistenceError::is_session_open_elsewhere
#[acton_message]
pub struct DeleteSession {
    /// The session's name.
    pub name: String,
}

impl Request for DeleteSession {
    type Response = OperationCompleted;
}

/// A session and its conversation were deleted. Broadcast by the store, so
/// that whoever keeps something of the conversation elsewhere can remove
/// that too.
#[acton_message]
#[non_exhaustive]
pub struct SessionDeleted {
    /// The name the session had.
    pub name: String,
    /// Its conversation.
    pub conversation: ConversationId,
}

/// Request to have a session go on from an earlier message, with what it
/// had kept as a chat of its own.
///
/// The messages before the point are copied into a new conversation, which
/// the session goes on with. Nothing is deleted. The copy, the session's
/// move and the old chat's new name happen together or not at all.
///
/// Save every turn first: the store copies what it holds. The answer says
/// how many messages the session then has, which is where its next turn is
/// saved.
///
/// The old chat is claimed for this store before it can be opened anywhere,
/// so that the caller can copy what else goes with it. Let it go with
/// [`ReleaseSession`].
///
/// Sending the same request twice is safe. When the session already goes on
/// with [`SessionBranch::conversation`], the store copies nothing and
/// answers with the two chats as they are.
///
/// A session that another store has claimed is refused
/// ([`is_session_open_elsewhere`](PersistenceError::is_session_open_elsewhere)).
#[acton_message]
pub struct BranchSession {
    /// The session and where it goes on from.
    pub branch: SessionBranch,
}

/// Reply to [`BranchSession`].
#[acton_message]
pub struct SessionBranched {
    /// The two chats, or why nothing was changed.
    pub result: Result<Branched, PersistenceError>,
}

impl Request for BranchSession {
    type Response = SessionBranched;
}

/// Request for the other sessions that hold some of the same messages: the
/// ones set aside for it, or the one it was set aside for.
///
/// Ask before a person confirms a [`DeleteSession`]. The words they want
/// gone may be in those too, and are not deleted there.
#[acton_message]
pub struct AlsoIn {
    /// The session's name.
    pub session: String,
}

/// Reply to [`AlsoIn`].
#[acton_message]
pub struct AlsoInFound {
    /// The names of the other sessions, the one used last first.
    pub result: Result<Vec<String>, PersistenceError>,
}

impl Request for AlsoIn {
    type Response = AlsoInFound;
}

// -----------------------------------------------------------------------------
// Memory Messages
// -----------------------------------------------------------------------------

/// Request to store a memory with an optional embedding.
#[acton_message]
pub struct StoreMemory {
    /// The agent this memory belongs to
    pub agent_id: AgentId,
    /// The content to store
    pub content: String,
    /// Optional pre-computed embedding for semantic search
    pub embedding: Option<Embedding>,
}

/// Response with the stored memory ID.
#[acton_message]
pub struct MemoryStored {
    /// The ID of the stored memory, or why it could not be stored
    pub result: Result<MemoryId, PersistenceError>,
}

impl Request for StoreMemory {
    type Response = MemoryStored;
}

/// Request to search memories by semantic similarity.
#[acton_message]
pub struct SearchMemories {
    /// The agent to search within
    pub agent_id: AgentId,
    /// The query embedding to match against
    pub query_embedding: Embedding,
    /// Maximum number of results
    pub limit: usize,
    /// Minimum similarity threshold (0.0 to 1.0)
    pub min_similarity: Option<f32>,
}

/// Response with ranked memory results.
#[acton_message]
pub struct MemorySearchResults {
    /// Memories ranked by similarity (highest first), or why the search failed
    pub result: Result<Vec<ScoredMemory>, PersistenceError>,
}

impl Request for SearchMemories {
    type Response = MemorySearchResults;
}

/// Request to load memories for an agent.
#[acton_message]
pub struct LoadMemories {
    /// The agent to load memories for
    pub agent_id: AgentId,
    /// Optional limit on results
    pub limit: Option<usize>,
}

/// Response with the loaded memories.
#[acton_message]
pub struct MemoriesLoaded {
    /// The loaded memories, or why they could not be loaded
    pub result: Result<Vec<Memory>, PersistenceError>,
}

impl Request for LoadMemories {
    type Response = MemoriesLoaded;
}

/// Request to delete a memory.
#[acton_message]
pub struct DeleteMemory {
    /// The memory to delete
    pub memory_id: MemoryId,
}

impl Request for DeleteMemory {
    type Response = OperationCompleted;
}

/// Request to delete all memories for an agent.
#[acton_message]
pub struct DeleteAgentMemories {
    /// The agent whose memories to delete
    pub agent_id: AgentId,
}

impl Request for DeleteAgentMemories {
    type Response = OperationCompleted;
}

/// Internal message to set the database connection after async initialization.
#[acton_message]
struct SetConnection {
    /// The initialized database connection
    conn: Connection,
}

/// Request an optimized context window.
#[acton_message]
pub struct GetContextWindow {
    /// The agent requesting context
    pub agent_id: AgentId,
    /// The agent's system prompt
    pub system_prompt: String,
    /// The current conversation messages
    pub conversation: Vec<Message>,
    /// Query embedding for memory retrieval (optional)
    pub query_embedding: Option<Embedding>,
    /// Maximum tokens for context
    pub max_tokens: usize,
    /// Number of memories to retrieve
    pub memory_limit: usize,
}

/// A built context window.
#[derive(Debug, Clone)]
pub struct ContextWindowData {
    /// Optimized messages for LLM context
    pub messages: Vec<Message>,
    /// Statistics about the context window
    pub stats: ContextStats,
    /// Number of memories included in the context
    pub included_memories: usize,
}

/// Response with the optimized context.
#[acton_message]
pub struct ContextWindowResponse {
    /// The built context window, or why it could not be built
    pub result: Result<ContextWindowData, PersistenceError>,
}

impl Request for GetContextWindow {
    type Response = ContextWindowResponse;
}

// -----------------------------------------------------------------------------
// Checkpoint Messages
// -----------------------------------------------------------------------------

/// Request to save a turn checkpoint, replacing any earlier one under the same
/// ID.
///
/// Handled on a mutable handler so writes for one turn land in the order they
/// were issued: the later checkpoint is the one that must survive, and
/// overlapping writes could otherwise leave the earlier progress in place.
#[acton_message]
pub struct SaveCheckpoint {
    /// The record to persist.
    pub record: CheckpointRecord,
}

/// Reply to [`SaveCheckpoint`].
#[acton_message]
pub struct CheckpointSaved {
    /// Whether the write landed, and why not if it did not.
    pub result: Result<(), PersistenceError>,
}

impl Request for SaveCheckpoint {
    type Response = CheckpointSaved;
}

/// Request to load a turn checkpoint by ID.
#[acton_message]
pub struct LoadCheckpoint {
    /// The checkpoint to look up.
    pub id: CheckpointId,
}

/// Reply to [`LoadCheckpoint`].
#[acton_message]
pub struct CheckpointLoaded {
    /// The record, `None` when no checkpoint is stored under that ID, or why
    /// the lookup failed.
    pub result: Result<Option<CheckpointRecord>, PersistenceError>,
}

impl Request for LoadCheckpoint {
    type Response = CheckpointLoaded;
}

/// Request to list stored checkpoints, newest first.
#[acton_message]
pub struct ListCheckpoints {
    /// Narrow the listing to one status, or `None` for every checkpoint.
    pub status: Option<CheckpointStatus>,
}

/// Reply to [`ListCheckpoints`].
#[acton_message]
pub struct CheckpointList {
    /// The matching records, or why they could not be listed.
    pub result: Result<Vec<CheckpointRecord>, PersistenceError>,
}

impl Request for ListCheckpoints {
    type Response = CheckpointList;
}

/// Request to delete a turn checkpoint.
///
/// Deleting one that is not there succeeds: the caller wanted it gone, and it
/// is gone.
#[acton_message]
pub struct DeleteCheckpoint {
    /// The checkpoint to remove.
    pub id: CheckpointId,
}

impl Request for DeleteCheckpoint {
    type Response = OperationCompleted;
}

/// Request to claim a checkpoint ID for the turn about to run under it.
///
/// The claim registry is in-process, in-memory state owned by this actor: a
/// checkpoint ID has exactly one live owner, and the prompt loop claims its ID
/// before planning a resume so two loops in the same process — a live turn and
/// an operator's `resume_turn`, or a caller's retry racing the `resume_auto`
/// background task — can never both settle the same pending tool calls. The
/// registry dies with the process, deliberately: a crashed process's claims
/// must not outlive it, or nothing could ever be resumed after a crash.
#[acton_message]
pub struct ClaimCheckpoint {
    /// The checkpoint to claim.
    pub id: CheckpointId,
}

/// Reply to [`ClaimCheckpoint`].
#[acton_message]
pub struct CheckpointClaimed {
    /// Whether the claim was granted. `false` means another turn in this
    /// process holds the ID right now.
    pub granted: bool,
}

impl Request for ClaimCheckpoint {
    type Response = CheckpointClaimed;
}

/// Request to release a claim taken with [`ClaimCheckpoint`].
///
/// Releasing an ID nobody holds succeeds: the caller wanted it free, and it
/// is free.
#[acton_message]
pub struct ReleaseCheckpoint {
    /// The checkpoint to release.
    pub id: CheckpointId,
}

/// Reply to [`ReleaseCheckpoint`]. Answered so a releasing turn can use the
/// reply as a barrier: once it lands, the next claim on the ID will succeed.
#[acton_message]
pub struct CheckpointReleased;

impl Request for ReleaseCheckpoint {
    type Response = CheckpointReleased;
}

/// Request for the checkpoint IDs currently claimed by running turns.
#[acton_message]
pub struct ListCheckpointClaims;

/// Reply to [`ListCheckpointClaims`].
#[acton_message]
pub struct CheckpointClaims {
    /// Every ID a turn in this process holds right now.
    pub ids: Vec<CheckpointId>,
}

impl Request for ListCheckpointClaims {
    type Response = CheckpointClaims;
}

// =============================================================================
// Metrics
// =============================================================================

/// Counters behind [`MemoryStoreMetrics`].
///
/// Held behind an `Arc` so read-only (`act_on`) handlers, which receive the
/// actor by shared reference, can still record what they did.
#[derive(Debug, Default)]
struct MemoryStoreCounters {
    conversations_created: AtomicU64,
    sessions_created: AtomicU64,
    messages_saved: AtomicU64,
    conversations_loaded: AtomicU64,
    state_saves: AtomicU64,
    state_loads: AtomicU64,
    memories_stored: AtomicU64,
    memory_searches: AtomicU64,
    context_windows_built: AtomicU64,
}

/// A handle to the Memory Store's counters.
///
/// Cloning shares the same counters rather than copying their values; use
/// [`snapshot`](Self::snapshot) for a point-in-time copy.
#[derive(Debug, Clone, Default)]
pub struct MemoryStoreMetrics {
    counters: Arc<MemoryStoreCounters>,
}

/// A point-in-time copy of [`MemoryStoreMetrics`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryStoreMetricsSnapshot {
    /// Number of conversations created
    pub conversations_created: u64,
    /// Number of named sessions created
    pub sessions_created: u64,
    /// Number of messages saved
    pub messages_saved: u64,
    /// Number of conversations loaded
    pub conversations_loaded: u64,
    /// Number of state saves
    pub state_saves: u64,
    /// Number of state loads
    pub state_loads: u64,
    /// Number of memories stored
    pub memories_stored: u64,
    /// Number of memory searches performed
    pub memory_searches: u64,
    /// Number of context windows built
    pub context_windows_built: u64,
}

impl MemoryStoreMetrics {
    /// Number of conversations created.
    #[must_use]
    pub fn conversations_created(&self) -> u64 {
        self.counters.conversations_created.load(Ordering::Relaxed)
    }

    /// Number of named sessions created.
    #[must_use]
    pub fn sessions_created(&self) -> u64 {
        self.counters.sessions_created.load(Ordering::Relaxed)
    }

    /// Number of messages saved.
    #[must_use]
    pub fn messages_saved(&self) -> u64 {
        self.counters.messages_saved.load(Ordering::Relaxed)
    }

    /// Number of conversations loaded.
    #[must_use]
    pub fn conversations_loaded(&self) -> u64 {
        self.counters.conversations_loaded.load(Ordering::Relaxed)
    }

    /// Number of agent state saves.
    #[must_use]
    pub fn state_saves(&self) -> u64 {
        self.counters.state_saves.load(Ordering::Relaxed)
    }

    /// Number of agent state loads.
    #[must_use]
    pub fn state_loads(&self) -> u64 {
        self.counters.state_loads.load(Ordering::Relaxed)
    }

    /// Number of memories stored.
    #[must_use]
    pub fn memories_stored(&self) -> u64 {
        self.counters.memories_stored.load(Ordering::Relaxed)
    }

    /// Number of memory searches performed.
    #[must_use]
    pub fn memory_searches(&self) -> u64 {
        self.counters.memory_searches.load(Ordering::Relaxed)
    }

    /// Number of context windows built.
    #[must_use]
    pub fn context_windows_built(&self) -> u64 {
        self.counters.context_windows_built.load(Ordering::Relaxed)
    }

    /// Takes a point-in-time copy of every counter.
    #[must_use]
    pub fn snapshot(&self) -> MemoryStoreMetricsSnapshot {
        MemoryStoreMetricsSnapshot {
            conversations_created: self.conversations_created(),
            sessions_created: self.sessions_created(),
            messages_saved: self.messages_saved(),
            conversations_loaded: self.conversations_loaded(),
            state_saves: self.state_saves(),
            state_loads: self.state_loads(),
            memories_stored: self.memories_stored(),
            memory_searches: self.memory_searches(),
            context_windows_built: self.context_windows_built(),
        }
    }
}

// =============================================================================
// Actor
// =============================================================================

/// The Memory Store actor state.
#[acton_actor]
pub struct MemoryStore {
    /// Configuration for persistence
    pub config: Option<PersistenceConfig>,
    /// Database handle (initialized after start)
    pub database: Option<Database>,
    /// Database connection (initialized after start)
    pub connection: Option<Connection>,
    /// Whether the store is shutting down
    pub shutting_down: bool,
    /// Checkpoint IDs claimed by turns running in this process right now.
    ///
    /// Owned here — by the one actor every checkpoint read and write already
    /// goes through — rather than shared behind a lock, so claim and release
    /// are ordinary messages and the registry has exactly one owner.
    pub active_checkpoints: std::collections::HashSet<CheckpointId>,
    /// The sessions claimed through this store, and what keeps every other
    /// store out of them.
    session_claims: SessionClaims,
    /// Where the timestamps this store writes come from.
    pub time: TimeSource,
    /// Metrics
    pub metrics: MemoryStoreMetrics,
}

impl MemoryStore {
    /// Spawns the Memory Store actor.
    ///
    /// # Arguments
    ///
    /// * `runtime` - The actor runtime
    ///
    /// # Returns
    ///
    /// A handle to the spawned Memory Store actor.
    pub async fn spawn(runtime: &mut ActorRuntime) -> ActorHandle {
        Self::spawn_with_time_source(runtime, TimeSource::system()).await
    }

    /// Spawns the Memory Store actor, stamping what it writes from `time`.
    ///
    /// Use this with the runtime's own
    /// [`time_source`](crate::facade::ActonAI::time_source) so the rows this
    /// store writes carry the same times as everything else the runtime
    /// records — including during a replay, when that is not today.
    pub async fn spawn_with_time_source(
        runtime: &mut ActorRuntime,
        time: TimeSource,
    ) -> ActorHandle {
        let mut builder = runtime.new_actor_with_name::<MemoryStore>("memory_store".to_string());
        builder.model.time = time;

        // Set up lifecycle hooks
        builder
            .before_start(|_actor| {
                tracing::debug!("Memory Store initializing");
                Reply::ready()
            })
            .after_start(|actor| {
                tracing::info!(config = ?actor.model.config, "Memory Store ready");
                Reply::ready()
            })
            .before_stop(|actor| {
                let metrics = actor.model.metrics.snapshot();
                tracing::info!(
                    conversations_created = metrics.conversations_created,
                    messages_saved = metrics.messages_saved,
                    "Memory Store shutting down"
                );
                Reply::ready()
            });

        // Configure message handlers
        configure_handlers(&mut builder);

        builder.start().await
    }

    /// Returns a usable connection, or the reason there is not one.
    ///
    /// Callers turn the error into a reply so that a request issued before
    /// initialization completes, or during shutdown, gets a definite answer
    /// instead of silence.
    pub(super) fn ready_connection(&self) -> Result<Connection, PersistenceError> {
        if self.shutting_down {
            return Err(PersistenceError::shutting_down());
        }

        self.connection
            .clone()
            .ok_or_else(PersistenceError::not_initialized)
    }

    /// Where this store locks sessions.
    fn session_locks(&self) -> Result<SessionLocks, PersistenceError> {
        self.config
            .as_ref()
            .map(SessionLocks::of)
            .ok_or_else(PersistenceError::not_initialized)
    }
}

// =============================================================================
// Handler plumbing
// =============================================================================

/// Both immediate replies and database operations run in the actor.
pub(super) type ReplyFuture = Pin<Box<dyn Future<Output = ()> + Send + 'static>>;

/// Sends a reply that is already known without touching the database.
pub(super) fn reply_now<M>(reply: OutboundEnvelope, message: M) -> ReplyFuture
where
    M: ActonMessage + 'static,
{
    Reply::pending(async move {
        reply.send(message).await;
    })
}

/// Logs a failed operation, leaving successes silent.
fn log_failure<T>(operation: &'static str, result: &Result<T, PersistenceError>) {
    if let Err(e) = result {
        tracing::error!(operation, error = %e, "Memory store operation failed");
    }
}

/// Configures message handlers for the Memory Store actor.
fn configure_handlers(builder: &mut ManagedActor<Idle, MemoryStore>) {
    configure_init_handler(builder);
    configure_conversation_write_handlers(builder);
    configure_conversation_read_handlers(builder);
    configure_session_write_handlers(builder);
    configure_session_claim_handlers(builder);
    configure_branch_handler(builder);
    configure_session_read_handlers(builder);
    configure_state_handlers(builder);
    configure_memory_write_handlers(builder);
    configure_memory_read_handlers(builder);
    super::fact_store::refuse_fact_messages(builder);
    configure_checkpoint_write_handlers(builder);
    configure_checkpoint_read_handlers(builder);
}

// -----------------------------------------------------------------------------
// Checkpoint handlers
//
// Writes are `mutate_on` for the same reason conversation writes are: a turn
// checkpoints after every round, and the newest record has to be the one left
// standing. Reads are `act_on` and overlap freely.
// -----------------------------------------------------------------------------

/// Configures the checkpoint handlers that write.
fn configure_checkpoint_write_handlers(builder: &mut ManagedActor<Idle, MemoryStore>) {
    builder.mutate_on::<SaveCheckpoint>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let record = envelope.message().record.clone();
        let now = actor.model.time.now();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => return reply_now(reply, CheckpointSaved { result: Err(e) }),
        };

        Reply::pending(async move {
            let result = persistence::save_checkpoint(&conn, &record, now).await;
            log_failure("save_checkpoint", &result);
            reply.send(CheckpointSaved { result }).await;
        })
    });

    builder.mutate_on::<ClaimCheckpoint>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let granted = actor
            .model
            .active_checkpoints
            .insert(envelope.message().id.clone());
        reply_now(reply, CheckpointClaimed { granted })
    });

    builder.mutate_on::<ReleaseCheckpoint>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        actor
            .model
            .active_checkpoints
            .remove(&envelope.message().id);
        reply_now(reply, CheckpointReleased)
    });

    builder.mutate_on::<DeleteCheckpoint>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let id = envelope.message().id.clone();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => {
                return reply_now(
                    reply,
                    OperationCompleted {
                        operation: "delete_checkpoint",
                        result: Err(e),
                    },
                );
            }
        };

        Reply::pending(async move {
            let result = persistence::delete_checkpoint(&conn, &id).await;
            log_failure("delete_checkpoint", &result);
            reply
                .send(OperationCompleted {
                    operation: "delete_checkpoint",
                    result,
                })
                .await;
        })
    });
}

/// Configures the checkpoint handlers that only read.
fn configure_checkpoint_read_handlers(builder: &mut ManagedActor<Idle, MemoryStore>) {
    builder.act_on::<LoadCheckpoint>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let id = envelope.message().id.clone();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => return reply_now(reply, CheckpointLoaded { result: Err(e) }),
        };

        Reply::pending(async move {
            let result = persistence::load_checkpoint(&conn, &id).await;
            log_failure("load_checkpoint", &result);
            reply.send(CheckpointLoaded { result }).await;
        })
    });

    builder.act_on::<ListCheckpointClaims>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let ids: Vec<CheckpointId> = actor.model.active_checkpoints.iter().cloned().collect();
        reply_now(reply, CheckpointClaims { ids })
    });

    builder.act_on::<ListCheckpoints>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let status = envelope.message().status;

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => return reply_now(reply, CheckpointList { result: Err(e) }),
        };

        Reply::pending(async move {
            let result = persistence::list_checkpoints(&conn, status).await;
            log_failure("list_checkpoints", &result);
            reply.send(CheckpointList { result }).await;
        })
    });
}

/// Configures the initialization handler.
fn configure_init_handler(builder: &mut ManagedActor<Idle, MemoryStore>) {
    // Handle SetConnection (internal message for async init completion)
    builder.mutate_on::<SetConnection>(|actor, envelope| {
        actor.model.connection = Some(envelope.message().conn.clone());
        tracing::info!("Memory Store connection established");
        Reply::ready()
    });

    builder.mutate_on::<InitMemoryStore>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let config = envelope.message().config.clone();
        let actor_handle = actor.handle().clone();
        actor.model.config = Some(config.clone());

        Reply::pending(async move {
            let result = match initialize_database(&config).await {
                Ok((_db, conn)) => {
                    // The connection goes back to the actor as a message,
                    // and it is in the mailbox before the answer below is
                    // sent: whatever the asker sends next is behind it.
                    actor_handle.send(SetConnection { conn: conn.clone() }).await;
                    clear_unused_locks(&config, &conn).await;
                    tracing::info!(db_path = %config.db_path, "Memory Store initialized with database");
                    Ok(())
                }
                Err(e) => {
                    tracing::error!(error = %e, "Memory Store initialization failed");
                    Err(e)
                }
            };
            reply
                .send(OperationCompleted {
                    operation: "init_memory_store",
                    result,
                })
                .await;
        })
    });
}

/// Removes the lock files that sessions which were never created left.
///
/// Done before the store takes its first claim, so it is never in the way
/// of one of its own. A store that cannot tell which sessions there are
/// leaves every file.
async fn clear_unused_locks(config: &PersistenceConfig, conn: &Connection) {
    match persistence::list_sessions(conn).await {
        Ok(sessions) => {
            let kept = sessions.into_iter().map(|session| session.name).collect();
            let cleared = SessionLocks::of(config).clear(kept).await;
            tracing::debug!(cleared, "unused session locks cleared");
        }
        Err(e) => tracing::debug!(error = %e, "unused session locks stay"),
    }
}

/// Helper function to initialize database outside of actor context.
async fn initialize_database(
    config: &PersistenceConfig,
) -> Result<(Database, Connection), PersistenceError> {
    persistence::connect(config).await
}

// -----------------------------------------------------------------------------
// Conversation writes
//
// These stay on `mutate_on` deliberately. acton-reactive does not guarantee
// ordering between read-only handlers, and a conversation log is order
// sensitive: two racing `SaveMessage`s would persist a user turn and the
// assistant turn that answered it in an arbitrary order.
// -----------------------------------------------------------------------------

/// Configures the conversation handlers that write.
fn configure_conversation_write_handlers(builder: &mut ManagedActor<Idle, MemoryStore>) {
    builder.mutate_on::<CreateConversation>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let agent_id = envelope.message().agent_id.clone();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => return reply_now(reply, ConversationCreated { result: Err(e) }),
        };

        actor
            .model
            .metrics
            .counters
            .conversations_created
            .fetch_add(1, Ordering::Relaxed);

        Reply::pending(async move {
            let result = persistence::create_conversation(&conn, &agent_id).await;
            log_failure("create_conversation", &result);
            reply.send(ConversationCreated { result }).await;
        })
    });

    builder.mutate_on::<SaveMessage>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let msg = envelope.message();
        let conversation_id = msg.conversation_id.clone();
        let message = msg.message.clone();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => return reply_now(reply, MessageSaved { result: Err(e) }),
        };

        actor
            .model
            .metrics
            .counters
            .messages_saved
            .fetch_add(1, Ordering::Relaxed);

        Reply::pending(async move {
            let result = persistence::save_message(&conn, &conversation_id, &message).await;
            log_failure("save_message", &result);
            reply.send(MessageSaved { result }).await;
        })
    });

    // One turn, one transaction, in its place in the mailbox: the turn after
    // it is saved after it, and a load sent after it finds all of it.
    builder.mutate_on::<SaveSessionTurn>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let turn = envelope.message().turn.clone();
        let now = actor.model.time.now();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => return reply_now(reply, SessionTurnSaved { result: Err(e) }),
        };
        let counters = actor.model.metrics.counters.clone();

        Reply::pending(async move {
            let result = persistence::save_session_turn(&conn, &turn, now).await;
            log_failure("save_session_turn", &result);
            if let Ok(rows) = &result {
                counters
                    .messages_saved
                    .fetch_add(u64::try_from(*rows).unwrap_or(u64::MAX), Ordering::Relaxed);
            }
            reply.send(SessionTurnSaved { result }).await;
        })
    });

    builder.mutate_on::<DeleteConversation>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let conversation_id = envelope.message().conversation_id.clone();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => {
                return reply_now(
                    reply,
                    OperationCompleted {
                        operation: "delete_conversation",
                        result: Err(e),
                    },
                );
            }
        };

        Reply::pending(async move {
            let result = persistence::delete_conversation(&conn, &conversation_id).await;
            log_failure("delete_conversation", &result);
            reply
                .send(OperationCompleted {
                    operation: "delete_conversation",
                    result,
                })
                .await;
        })
    });
}

// -----------------------------------------------------------------------------
// Conversation reads
//
// Read-only against the actor's own state, so they run on `act_on` and overlap
// with each other instead of serialising the whole store behind one query.
// -----------------------------------------------------------------------------

/// Configures the conversation handlers that only read.
fn configure_conversation_read_handlers(builder: &mut ManagedActor<Idle, MemoryStore>) {
    builder.act_on::<LoadConversationHistory>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let conversation_id = envelope.message().conversation_id.clone();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => {
                return reply_now(
                    reply,
                    ConversationHistoryLoaded {
                        conversation_id,
                        result: Err(e),
                    },
                );
            }
        };

        actor
            .model
            .metrics
            .counters
            .conversations_loaded
            .fetch_add(1, Ordering::Relaxed);

        Reply::pending(async move {
            let result = persistence::load_conversation_history(&conn, &conversation_id).await;
            log_failure("load_conversation_history", &result);
            reply
                .send(ConversationHistoryLoaded {
                    conversation_id,
                    result,
                })
                .await;
        })
    });

    builder.act_on::<LoadConversation>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let conversation_id = envelope.message().conversation_id.clone();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => {
                return reply_now(
                    reply,
                    ConversationLoaded {
                        conversation_id,
                        result: Err(e),
                    },
                );
            }
        };

        actor
            .model
            .metrics
            .counters
            .conversations_loaded
            .fetch_add(1, Ordering::Relaxed);

        Reply::pending(async move {
            let result = persistence::load_conversation_messages(&conn, &conversation_id).await;
            log_failure("load_conversation", &result);
            reply
                .send(ConversationLoaded {
                    conversation_id,
                    result,
                })
                .await;
        })
    });

    builder.act_on::<GetLatestConversation>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let agent_id = envelope.message().agent_id.clone();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => return reply_now(reply, LatestConversationResponse { result: Err(e) }),
        };

        Reply::pending(async move {
            let result = persistence::get_latest_conversation(&conn, &agent_id).await;
            log_failure("get_latest_conversation", &result);
            reply.send(LatestConversationResponse { result }).await;
        })
    });

    builder.act_on::<ListConversations>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let agent_id = envelope.message().agent_id.clone();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => return reply_now(reply, ConversationList { result: Err(e) }),
        };

        Reply::pending(async move {
            let result = persistence::list_conversations(&conn, &agent_id).await;
            log_failure("list_conversations", &result);
            reply.send(ConversationList { result }).await;
        })
    });
}

// -----------------------------------------------------------------------------
// Session writes
//
// `mutate_on`, like conversation writes: a session row is created, touched,
// re-labelled and deleted by the same embedder in a definite order, and that
// order has to be the one the database ends up with.
// -----------------------------------------------------------------------------

/// The database work behind a session write that only reports success or
/// failure.
type SessionWork = Pin<Box<dyn Future<Output = Result<(), PersistenceError>> + Send>>;

/// Replies to a session write whose only outcome is success or failure.
fn session_operation<F>(
    actor: &MemoryStore,
    reply: OutboundEnvelope,
    operation: &'static str,
    work: F,
) -> ReplyFuture
where
    F: FnOnce(Connection) -> SessionWork + Send + 'static,
{
    let conn = match actor.ready_connection() {
        Ok(conn) => conn,
        Err(e) => {
            return reply_now(
                reply,
                OperationCompleted {
                    operation,
                    result: Err(e),
                },
            );
        }
    };

    Reply::pending(async move {
        let result = work(conn).await;
        log_failure(operation, &result);
        reply.send(OperationCompleted { operation, result }).await;
    })
}

/// Configures the session handlers that write.
fn configure_session_write_handlers(builder: &mut ManagedActor<Idle, MemoryStore>) {
    builder.mutate_on::<CreateSession>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let msg = envelope.message();
        let name = msg.name.clone();
        let agent_id = msg.agent_id.clone();
        let system_prompt = msg.system_prompt.clone();
        let metadata = msg.metadata.clone();
        let project = msg.project.clone();
        let conversation = msg.conversation.clone().unwrap_or_default();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => return reply_now(reply, SessionCreated { result: Err(e) }),
        };

        actor
            .model
            .metrics
            .counters
            .sessions_created
            .fetch_add(1, Ordering::Relaxed);

        Reply::pending(async move {
            let result = persistence::create_session_for(
                &conn,
                &conversation,
                &name,
                &agent_id,
                system_prompt.as_deref(),
                metadata.as_deref(),
                project.as_deref(),
            )
            .await
            .map(|()| conversation);
            log_failure("create_session", &result);
            reply.send(SessionCreated { result }).await;
        })
    });

    // A check and a creation in one step, so it is a write and takes its
    // turn: two requests for one project are answered with one session.
    builder.mutate_on::<OpenProjectSession>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let request = envelope.message().request.clone();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => return reply_now(reply, ProjectSessionOpened { result: Err(e) }),
        };
        let counters = actor.model.metrics.counters.clone();

        Reply::pending(async move {
            let result = persistence::open_project_session(&conn, &request).await;
            log_failure("open_project_session", &result);
            if matches!(&result, Ok(opened) if opened.created) {
                counters.sessions_created.fetch_add(1, Ordering::Relaxed);
            }
            reply.send(ProjectSessionOpened { result }).await;
        })
    });

    builder.mutate_on::<TouchSession>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let name = envelope.message().name.clone();
        let now = actor.model.time.now();

        session_operation(&actor.model, reply, "touch_session", move |conn| {
            Box::pin(async move { persistence::touch_session(&conn, &name, now).await })
        })
    });

    builder.mutate_on::<UpdateSessionMetadata>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let msg = envelope.message();
        let name = msg.name.clone();
        let metadata = msg.metadata.clone();

        session_operation(
            &actor.model,
            reply,
            "update_session_metadata",
            move |conn| {
                Box::pin(async move {
                    persistence::update_session_metadata(&conn, &name, metadata.as_deref()).await
                })
            },
        )
    });

    builder.mutate_on::<SetSessionTitle>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let msg = envelope.message();
        let name = msg.name.clone();
        let title = msg.title.clone();

        session_operation(&actor.model, reply, "set_session_title", move |conn| {
            Box::pin(
                async move { persistence::set_session_title(&conn, &name, title.as_deref()).await },
            )
        })
    });

    builder.mutate_on::<SaveSessionSettings>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let msg = envelope.message();
        let name = msg.name.clone();
        let settings = msg.settings.clone();

        session_operation(
            &actor.model,
            reply,
            "update_session_settings",
            move |conn| {
                Box::pin(async move {
                    persistence::update_session_settings(&conn, &name, settings.as_deref()).await
                })
            },
        )
    });
}

// -----------------------------------------------------------------------------
// Session claims
//
// `mutate_on`, so the store answers one claim, release or deletion before it
// takes the next, and each finds what the one before it left.
// -----------------------------------------------------------------------------

/// Configures the handlers that decide who may write to a session.
fn configure_session_claim_handlers(builder: &mut ManagedActor<Idle, MemoryStore>) {
    builder.mutate_on::<ClaimSession>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let name = envelope.message().name.clone();
        let locks = match actor
            .model
            .ready_connection()
            .and_then(|_| actor.model.session_locks())
        {
            Ok(locks) => locks,
            Err(e) => return reply_now(reply, SessionClaimed { result: Err(e) }),
        };
        if actor.model.session_claims.has(&name) {
            let result = Ok(SessionClaim::HeldHere);
            return reply_now(reply, SessionClaimed { result });
        }
        let place = actor.model.session_claims.place_for(&name);

        Reply::pending(async move {
            let claim = match locks.lock(name).await {
                Locked::Held(hold) => {
                    // The place was made empty for this claim alone.
                    let _ = place.set(hold);
                    SessionClaim::Held
                }
                Locked::OpenElsewhere => SessionClaim::OpenElsewhere,
                Locked::Unprotected(why) => SessionClaim::Unprotected { why },
            };
            drop(place);
            reply.send(SessionClaimed { result: Ok(claim) }).await;
        })
    });

    builder.mutate_on::<ReleaseSession>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        drop(actor.model.session_claims.take(&envelope.message().name));
        Reply::pending(async move { tell::the_asker(&reply, SessionReleased).await })
    });

    builder.mutate_on::<DeleteSession>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let name = envelope.message().name.clone();
        let operation = "delete_session";
        let ready = actor
            .model
            .ready_connection()
            .and_then(|conn| Ok((conn, actor.model.session_locks()?)));
        let (conn, locks) = match ready {
            Ok(ready) => ready,
            Err(e) => {
                let result = Err(e);
                return reply_now(reply, OperationCompleted { operation, result });
            }
        };
        let ours = actor.model.session_claims.take(&name);
        let was_ours = ours.is_some();
        // A deletion that fails leaves the session claimed as it was.
        let place = actor.model.session_claims.place_for(&name);
        let broker = actor.broker().clone();

        Reply::pending(async move {
            // Held until the session is gone, so nobody opens it meanwhile.
            let locked = match ours {
                Some(hold) => Locked::Held(hold),
                None => locks.lock(name.clone()).await,
            };
            let hold = match locked {
                Locked::Held(hold) => Ok(Some(hold)),
                Locked::Unprotected(_) => Ok(None),
                Locked::OpenElsewhere => Err(PersistenceError::session_open_elsewhere(&name)),
            };
            let result = match hold {
                Ok(hold) => {
                    // Read first: afterwards nothing names the conversation.
                    let found = persistence::resolve_session(&conn, &name).await;
                    let deleted = match &found {
                        Ok(_) => persistence::delete_session(&conn, &name).await,
                        Err(error) => Err(error.clone()),
                    };
                    if let (Ok(Some(session)), Ok(())) = (found, &deleted) {
                        let conversation = session.conversation_id;
                        let name = name.clone();
                        broker
                            .broadcast(SessionDeleted { name, conversation })
                            .await;
                    }
                    log_failure(operation, &deleted);
                    match hold {
                        Some(hold) if deleted.is_ok() => hold.retire().await,
                        Some(hold) if was_ours => {
                            let _ = place.set(hold);
                        }
                        Some(_) | None => {}
                    }
                    deleted
                }
                Err(refused) => Err(refused),
            };
            drop(place);
            reply.send(OperationCompleted { operation, result }).await;
        })
    });
}

// -----------------------------------------------------------------------------
// Going back
// -----------------------------------------------------------------------------

/// Configures the handler that has a session go on from an earlier message.
fn configure_branch_handler(builder: &mut ManagedActor<Idle, MemoryStore>) {
    builder.mutate_on::<BranchSession>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let branch = envelope.message().branch.clone();
        let now = actor.model.time.now();
        let ready = actor
            .model
            .ready_connection()
            .and_then(|conn| Ok((conn, actor.model.session_locks()?)));
        let (conn, locks) = match ready {
            Ok(ready) => ready,
            Err(e) => return reply_now(reply, SessionBranched { result: Err(e) }),
        };
        let claims = &mut actor.model.session_claims;
        let ours = claims.names();
        let claimed_here = ours.contains(&branch.session);
        // Its name is known only once it is made.
        let place = claims.place_to_be_named();

        Reply::pending(async move {
            let result = if claimed_here {
                branch_and_claim(&conn, locks, &branch, ours, &place, now).await
            } else {
                // Held until it is done, so nobody opens it meanwhile.
                match locks.clone().lock(branch.session.clone()).await {
                    Locked::OpenElsewhere => {
                        Err(PersistenceError::session_open_elsewhere(&branch.session))
                    }
                    _hold @ (Locked::Held(_) | Locked::Unprotected(_)) => {
                        branch_and_claim(&conn, locks, &branch, ours, &place, now).await
                    }
                }
            };
            log_failure("branch_session", &result);
            drop(place);
            reply.send(SessionBranched { result }).await;
        })
    });
}

/// Branches the session under the first name for the old chat that no
/// session has and nobody has claimed for one, and leaves the claim to that
/// name in `place`.
async fn branch_and_claim(
    conn: &Connection,
    locks: SessionLocks,
    branch: &SessionBranch,
    ours: HashSet<String>,
    place: &NamedSlot,
    now: EventTime,
) -> Result<Branched, PersistenceError> {
    if let Some(done) = branch::done_before(conn, branch).await? {
        return Ok(done);
    }
    let mut taken: HashSet<String> = persistence::list_sessions(conn)
        .await?
        .into_iter()
        .map(|session| session.name)
        .chain(ours)
        .collect();
    loop {
        let name = free_session_name(&branch.set_aside_as, |name| taken.contains(name));
        let hold = match locks.clone().lock(name.clone()).await {
            // Claimed for a session that is not there yet.
            Locked::OpenElsewhere => {
                taken.insert(name);
                continue;
            }
            Locked::Held(hold) => Some(hold),
            Locked::Unprotected(_) => None,
        };
        let branched = branch::branch_session(conn, branch, &name, now).await;
        if let Ok(Some(branched)) = branched {
            if let Some(hold) = hold {
                let _ = place.set((name, hold));
            }
            return Ok(branched);
        }
        if let Some(hold) = hold {
            hold.retire().await;
        }
        branched?;
        // Somebody made a session of that name in between.
        taken.insert(name);
    }
}

// -----------------------------------------------------------------------------
// Session reads
// -----------------------------------------------------------------------------

/// Configures the session handlers that only read.
fn configure_session_read_handlers(builder: &mut ManagedActor<Idle, MemoryStore>) {
    builder.act_on::<AlsoIn>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let session = envelope.message().session.clone();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => return reply_now(reply, AlsoInFound { result: Err(e) }),
        };

        Reply::pending(async move {
            let result = branch::also_in(&conn, &session).await;
            log_failure("also_in", &result);
            reply.send(AlsoInFound { result }).await;
        })
    });

    builder.act_on::<LoadSessionSettings>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let name = envelope.message().name.clone();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => return reply_now(reply, SessionSettingsLoaded { result: Err(e) }),
        };

        Reply::pending(async move {
            let result = persistence::session_settings(&conn, &name).await;
            log_failure("session_settings", &result);
            reply.send(SessionSettingsLoaded { result }).await;
        })
    });

    builder.act_on::<SessionTurnNow>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let name = envelope.message().name.clone();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => return reply_now(reply, SessionTurnCounted { result: Err(e) }),
        };

        Reply::pending(async move {
            let result = persistence::session_turn(&conn, &name).await;
            log_failure("session_turn", &result);
            reply.send(SessionTurnCounted { result }).await;
        })
    });

    builder.act_on::<ResolveSession>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let name = envelope.message().name.clone();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => return reply_now(reply, SessionResolved { result: Err(e) }),
        };

        Reply::pending(async move {
            let result = persistence::resolve_session(&conn, &name).await;
            log_failure("resolve_session", &result);
            reply.send(SessionResolved { result }).await;
        })
    });

    // Reads through `mutate_on`, so each answers with everything a turn
    // sent before it has saved.
    builder.mutate_on::<LoadTurnNotes>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let conversation_id = envelope.message().conversation_id.clone();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => {
                return reply_now(
                    reply,
                    TurnNotesLoaded {
                        conversation_id,
                        result: Err(e),
                    },
                )
            }
        };

        Reply::pending(async move {
            let result = persistence::load_turn_notes(&conn, &conversation_id).await;
            log_failure("load_turn_notes", &result);
            reply
                .send(TurnNotesLoaded {
                    conversation_id,
                    result,
                })
                .await;
        })
    });

    // The store takes its next claim only once this is done, so what it has
    // itself does not change while it looks.
    builder.mutate_on::<ListChats>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let project = envelope.message().project.clone();
        let ready = actor
            .model
            .ready_connection()
            .and_then(|conn| Ok((conn, actor.model.session_locks()?)));
        let (conn, locks) = match ready {
            Ok(ready) => ready,
            Err(e) => return reply_now(reply, ChatList { result: Err(e) }),
        };
        let ours = actor.model.session_claims.names();

        Reply::pending(async move {
            let result = match persistence::list_session_summaries(&conn).await {
                Ok(sessions) => Ok(listed(sessions, project.as_deref(), locks, ours).await),
                Err(error) => Err(error),
            };
            log_failure("list_chats", &result);
            reply.send(ChatList { result }).await;
        })
    });

    builder.mutate_on::<ListSessionSummaries>(|actor, envelope| {
        let reply = envelope.reply_envelope();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => return reply_now(reply, SessionSummaryList { result: Err(e) }),
        };

        Reply::pending(async move {
            let result = persistence::list_session_summaries(&conn).await;
            log_failure("list_session_summaries", &result);
            reply.send(SessionSummaryList { result }).await;
        })
    });

    builder.act_on::<ListSessions>(|actor, envelope| {
        let reply = envelope.reply_envelope();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => return reply_now(reply, SessionList { result: Err(e) }),
        };

        Reply::pending(async move {
            let result = persistence::list_sessions(&conn).await;
            log_failure("list_sessions", &result);
            reply.send(SessionList { result }).await;
        })
    });
}

// -----------------------------------------------------------------------------
// Agent state
// -----------------------------------------------------------------------------

/// Configures agent state handlers.
fn configure_state_handlers(builder: &mut ManagedActor<Idle, MemoryStore>) {
    // A write, and an upsert at that: concurrent saves for one agent would make
    // last-writer-wins nondeterministic, so this stays on the serial path.
    builder.mutate_on::<SaveAgentState>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let snapshot = envelope.message().snapshot.clone();
        let now = actor.model.time.now();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => {
                return reply_now(
                    reply,
                    OperationCompleted {
                        operation: "save_agent_state",
                        result: Err(e),
                    },
                );
            }
        };

        actor
            .model
            .metrics
            .counters
            .state_saves
            .fetch_add(1, Ordering::Relaxed);

        Reply::pending(async move {
            let result = persistence::save_agent_state(&conn, &snapshot, now).await;
            log_failure("save_agent_state", &result);
            reply
                .send(OperationCompleted {
                    operation: "save_agent_state",
                    result,
                })
                .await;
        })
    });

    builder.act_on::<LoadAgentState>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let agent_id = envelope.message().agent_id.clone();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => return reply_now(reply, AgentStateLoaded { result: Err(e) }),
        };

        actor
            .model
            .metrics
            .counters
            .state_loads
            .fetch_add(1, Ordering::Relaxed);

        Reply::pending(async move {
            let result = persistence::load_agent_state(&conn, &agent_id).await;
            log_failure("load_agent_state", &result);
            reply.send(AgentStateLoaded { result }).await;
        })
    });
}

// -----------------------------------------------------------------------------
// Memory writes
// -----------------------------------------------------------------------------

/// Configures the memory handlers that write.
fn configure_memory_write_handlers(builder: &mut ManagedActor<Idle, MemoryStore>) {
    builder.mutate_on::<StoreMemory>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let msg = envelope.message();
        let agent_id = msg.agent_id.clone();
        let content = msg.content.clone();
        let embedding = msg.embedding.clone();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => return reply_now(reply, MemoryStored { result: Err(e) }),
        };

        actor
            .model
            .metrics
            .counters
            .memories_stored
            .fetch_add(1, Ordering::Relaxed);

        Reply::pending(async move {
            let memory = match embedding {
                Some(emb) => Memory::with_embedding(agent_id, content, emb),
                None => Memory::new(agent_id, content),
            };

            let result = persistence::save_memory(&conn, &memory).await;
            log_failure("store_memory", &result);
            reply.send(MemoryStored { result }).await;
        })
    });

    builder.mutate_on::<DeleteMemory>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let memory_id = envelope.message().memory_id.clone();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => {
                return reply_now(
                    reply,
                    OperationCompleted {
                        operation: "delete_memory",
                        result: Err(e),
                    },
                );
            }
        };

        Reply::pending(async move {
            let result = persistence::delete_memory(&conn, &memory_id).await;
            log_failure("delete_memory", &result);
            reply
                .send(OperationCompleted {
                    operation: "delete_memory",
                    result,
                })
                .await;
        })
    });

    builder.mutate_on::<DeleteAgentMemories>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let agent_id = envelope.message().agent_id.clone();

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => {
                return reply_now(
                    reply,
                    OperationCompleted {
                        operation: "delete_agent_memories",
                        result: Err(e),
                    },
                );
            }
        };

        Reply::pending(async move {
            let result = persistence::delete_memories_for_agent(&conn, &agent_id).await;
            log_failure("delete_agent_memories", &result);
            reply
                .send(OperationCompleted {
                    operation: "delete_agent_memories",
                    result,
                })
                .await;
        })
    });
}

// -----------------------------------------------------------------------------
// Memory reads
// -----------------------------------------------------------------------------

/// Configures the memory handlers that only read.
fn configure_memory_read_handlers(builder: &mut ManagedActor<Idle, MemoryStore>) {
    builder.act_on::<SearchMemories>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let msg = envelope.message();
        let agent_id = msg.agent_id.clone();
        let query_embedding = msg.query_embedding.clone();
        let limit = msg.limit;
        let min_similarity = msg.min_similarity;

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => return reply_now(reply, MemorySearchResults { result: Err(e) }),
        };

        actor
            .model
            .metrics
            .counters
            .memory_searches
            .fetch_add(1, Ordering::Relaxed);

        Reply::pending(async move {
            let result = persistence::search_memories_by_embedding(
                &conn,
                &agent_id,
                &query_embedding,
                limit,
                min_similarity,
            )
            .await;
            log_failure("search_memories", &result);
            reply.send(MemorySearchResults { result }).await;
        })
    });

    builder.act_on::<LoadMemories>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let msg = envelope.message();
        let agent_id = msg.agent_id.clone();
        let limit = msg.limit;

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => return reply_now(reply, MemoriesLoaded { result: Err(e) }),
        };

        Reply::pending(async move {
            let result = persistence::load_memories_for_agent(&conn, &agent_id, limit).await;
            log_failure("load_memories", &result);
            reply.send(MemoriesLoaded { result }).await;
        })
    });

    builder.act_on::<GetContextWindow>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let request = ContextWindowRequest::from(envelope.message());

        let conn = match actor.model.ready_connection() {
            Ok(conn) => conn,
            Err(e) => return reply_now(reply, ContextWindowResponse { result: Err(e) }),
        };

        actor
            .model
            .metrics
            .counters
            .context_windows_built
            .fetch_add(1, Ordering::Relaxed);

        Reply::pending(async move {
            let result = build_context_window(&conn, request).await;
            log_failure("get_context_window", &result);
            reply.send(ContextWindowResponse { result }).await;
        })
    });
}

/// Owned copy of the inputs needed to build a context window.
struct ContextWindowRequest {
    agent_id: AgentId,
    system_prompt: String,
    conversation: Vec<Message>,
    query_embedding: Option<Embedding>,
    max_tokens: usize,
    memory_limit: usize,
}

impl From<&GetContextWindow> for ContextWindowRequest {
    fn from(msg: &GetContextWindow) -> Self {
        Self {
            agent_id: msg.agent_id.clone(),
            system_prompt: msg.system_prompt.clone(),
            conversation: msg.conversation.clone(),
            query_embedding: msg.query_embedding.clone(),
            max_tokens: msg.max_tokens,
            memory_limit: msg.memory_limit,
        }
    }
}

/// Retrieves relevant memories and assembles them into a context window.
///
/// A memory-retrieval failure is fatal here rather than silently degrading to
/// an empty memory set: a caller asking for context that includes memories
/// should learn that the memories are missing.
async fn build_context_window(
    conn: &Connection,
    request: ContextWindowRequest,
) -> Result<ContextWindowData, PersistenceError> {
    let memories = match request.query_embedding {
        Some(ref embedding) => persistence::search_memories_by_embedding(
            conn,
            &request.agent_id,
            embedding,
            request.memory_limit,
            Some(0.0), // Include all matches
        )
        .await?
        .into_iter()
        .map(|scored| scored.memory)
        .collect(),
        None => Vec::new(),
    };

    let included_memories = memories.len();

    let config = ContextWindowConfig::with_max_tokens(request.max_tokens);
    let window = ContextWindow::new(config);

    let messages = window.build_context(&request.system_prompt, &memories, &request.conversation);
    let stats = window.get_context_stats(&messages);

    Ok(ContextWindowData {
        messages,
        stats,
        included_memories,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_store_metrics_start_at_zero() {
        let metrics = MemoryStoreMetrics::default();

        assert_eq!(metrics.snapshot(), MemoryStoreMetricsSnapshot::default());
    }

    #[test]
    fn cloned_metrics_share_counters() {
        let metrics = MemoryStoreMetrics::default();
        let clone = metrics.clone();

        clone
            .counters
            .messages_saved
            .fetch_add(3, Ordering::Relaxed);

        assert_eq!(
            metrics.messages_saved(),
            3,
            "a clone must observe the same counters, not a copy"
        );
    }

    #[test]
    fn snapshot_captures_every_counter() {
        let metrics = MemoryStoreMetrics::default();
        let counters = &metrics.counters;

        counters
            .conversations_created
            .fetch_add(1, Ordering::Relaxed);
        counters.sessions_created.fetch_add(9, Ordering::Relaxed);
        counters.messages_saved.fetch_add(2, Ordering::Relaxed);
        counters
            .conversations_loaded
            .fetch_add(3, Ordering::Relaxed);
        counters.state_saves.fetch_add(4, Ordering::Relaxed);
        counters.state_loads.fetch_add(5, Ordering::Relaxed);
        counters.memories_stored.fetch_add(6, Ordering::Relaxed);
        counters.memory_searches.fetch_add(7, Ordering::Relaxed);
        counters
            .context_windows_built
            .fetch_add(8, Ordering::Relaxed);

        assert_eq!(
            metrics.snapshot(),
            MemoryStoreMetricsSnapshot {
                conversations_created: 1,
                sessions_created: 9,
                messages_saved: 2,
                conversations_loaded: 3,
                state_saves: 4,
                state_loads: 5,
                memories_stored: 6,
                memory_searches: 7,
                context_windows_built: 8,
            }
        );
    }

    #[test]
    fn uninitialized_store_reports_not_initialized() {
        let store = MemoryStore::default();

        let error = store
            .ready_connection()
            .expect_err("a store with no connection cannot serve requests");

        assert!(error.is_not_initialized());
    }

    #[test]
    fn shutting_down_takes_precedence_over_missing_connection() {
        let store = MemoryStore {
            shutting_down: true,
            ..MemoryStore::default()
        };

        let error = store
            .ready_connection()
            .expect_err("a shutting-down store cannot serve requests");

        assert!(error.is_shutting_down());
    }
}
