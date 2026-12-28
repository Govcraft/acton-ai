//! Memory and persistence module for Acton-AI.
//!
//! This module provides persistent storage capabilities using libSQL (Turso's SQLite fork).
//! It enables agents to save and restore conversation history, state, and memories with
//! optional vector embeddings for semantic search.
//!
//! ## Architecture
//!
//! - [`MemoryStore`]: Actor that manages all database operations asynchronously
//! - [`FactStore`]: Actor that keeps what is known about projects, in a file
//!   several applications share
//! - [`ProjectMemory`]: Actor that owns what one chat's model was told of them
//! - [`PersistenceConfig`]: Configuration for database connections
//! - [`AgentStateSnapshot`]: Serializable agent state for persistence
//! - [`Embedding`]: Vector embeddings for semantic memory search
//! - [`EmbeddingProvider`]: Trait for embedding generation services
//! - [`Memory`]: A memory entry with optional embedding
//! - [`ContextWindow`]: Context window management for LLM interactions
//! - [`compaction`]: Pure auto-compaction policy applied inside the prompt loop
//!
//! ## Example
//!
//! ```rust,ignore
//! use acton_ai::prelude::*;
//! use acton_ai::memory::{
//!     MemoryStore, InitMemoryStore, PersistenceConfig,
//!     StoreMemory, SearchMemories, StubEmbeddingProvider, EmbeddingProvider,
//! };
//!
//! #[tokio::main]
//! async fn main() {
//!     let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
//!
//!     // Spawn memory store
//!     let store = MemoryStore::spawn(&mut runtime).await;
//!
//!     // Initialize with in-memory database for testing
//!     store.send(InitMemoryStore {
//!         config: PersistenceConfig::in_memory(),
//!     }).await;
//!
//!     // Store a memory with embedding
//!     let provider = StubEmbeddingProvider::default();
//!     let embedding = provider.embed("User prefers dark mode").await.unwrap();
//!
//!     let agent_id = AgentId::new();
//!     store.send(StoreMemory {
//!         agent_id: agent_id.clone(),
//!         content: "User prefers dark mode".to_string(),
//!         embedding: Some(embedding),
//!     }).await;
//!
//!     runtime.shutdown_all().await.unwrap();
//! }
//! ```

mod branch;
mod chats;
mod claims;
pub mod compaction;
mod context;
mod embeddings;
mod entries;
mod error;
mod fact_file;
mod fact_store;
mod fact_tools;
mod fact_watch;
pub mod facts;
pub mod note;
pub mod persistence;
mod project_memory;
mod session_claims;
mod store;

// Re-export compaction types
pub(crate) use compaction::plan_turn_compaction;
pub use compaction::{
    adopt_summary, apply_compaction, carries, finish_compaction, plan_compaction,
    summarization_messages, summary_message, transcript, CompactionConfig, CompactionConfigError,
    CompactionConfigErrorKind, CompactionOutcome, CompactionPlan, CompactionRecord,
    CompactionThreshold, EarlierBriefingFate, KeepRecentTurns, AUTO_COMPACT_MIN_WINDOW,
    BRIEFING_CONTINUES, COMPACTION_CONTINUES_PROMPT, COMPACTION_NOTICE, COMPACTION_PROMPT,
    COMPACTION_REPLACES_PROMPT, KEPT_REQUESTS_NOTICE,
};

// Re-export context window types
pub use context::{
    reply_reserve, small_window_notice, CharRatioEstimator, ContextStats, ContextWindow,
    ContextWindowConfig, ContextWindowSource, TiktokenEstimator, TokenEstimator, ToolWorkGivenUp,
    TruncationStrategy, EARLIER_REQUESTS_NOTICE, MIN_REPLY_TOKENS, REPLY_SHARE,
    WORKABLE_PROMPT_TOKENS,
};
// How a request shows a tool result that was replaced or shortened, for
// what reads a request back.
pub(crate) use context::is_request;
#[cfg(test)]
pub(crate) use context::shortened_result_notice;
pub(crate) use context::OVERSIZED_TOOL_RESULT_PLACEHOLDER;

// Re-export embedding types
pub use embeddings::{
    Embedding, EmbeddingError, EmbeddingProvider, Memory, ScoredMemory, StubEmbeddingProvider,
};

// Re-export error types
pub use error::{PersistenceError, PersistenceErrorKind};

// Re-export persistence types
pub use persistence::{
    count_memories_for_agent, delete_agent_state, delete_memories_for_agent, delete_memory,
    load_memories_for_agent, save_memory, search_memories_by_embedding, AgentStateSnapshot,
    PersistenceConfig, SCHEMA_VERSION,
};

// Re-export what an application's saved chats use
pub use persistence::{
    backup_database, list_session_summaries, load_turn_notes, schema_state, SchemaState,
    SessionSummary, TurnNote, MAX_SESSION_TITLE_BYTES, MAX_TURN_NOTE_BYTES, SESSION_OPENING_CHARS,
};
pub use store::{
    ChatList, ListChats, ListSessionSummaries, LoadTurnNotes, SessionSummaryList, TurnNotesLoaded,
};

// Re-export session and heartbeat types
pub use persistence::{
    complete_entry, create_heartbeat_entry, create_session, delete_session, free_session_name,
    list_due_entries, list_entries_for_session, list_sessions, open_project_session,
    project_sessions, resolve_project_session, resolve_session, save_session_turn,
    session_settings, touch_session, update_entry_after_run, update_session_metadata,
    update_session_settings, HeartbeatEntry, NewProjectSession, ProjectSession, SessionInfo,
    SessionTurn,
};

pub use branch::{Branched, SessionBranch, SetAside};
pub use chats::{FindByName, ListedChat};
pub use entries::{session_entries, SessionEntry};
pub use session_claims::{OpenIn, SessionClaim};
// Re-export session store messages
pub use store::{
    AlsoIn, AlsoInFound, BranchSession, ClaimSession, ConversationHistoryLoaded, CreateSession,
    DeleteSession, ListSessions, LoadConversationHistory, LoadSessionSettings, OpenProjectSession,
    ProjectSessionOpened, ReleaseSession, ResolveSession, SaveSessionSettings, SaveSessionTurn,
    SessionBranched, SessionClaimed, SessionCreated, SessionDeleted, SessionList, SessionReleased,
    SessionResolved, SessionSettingsLoaded, SessionTurnCounted, SessionTurnNow, SessionTurnSaved,
    SetSessionTitle, TouchSession, UpdateSessionMetadata,
};

// Re-export project fact types and store messages
pub use claims::{claims_a_change_it_did_not_make, says_memory_changed, MEMORY_UNCHANGED_NOTE};
pub use fact_file::FactStoreConfig;
pub use fact_store::{
    ChangesFound, ChangesSince, EraseFactHistory, ErasedHistory, ExportFacts, FactChanges,
    FactEventList, FactForgotten, FactHistoryErased, FactList, FactPosition, FactProjectList,
    FactSaved, FactStore, FactUpdated, FactsExported, ForgetFact, ListFactEvents, ListFactProjects,
    ListFacts, SaveFact, UpdateFact,
};
pub use fact_tools::{
    changed_nothing, MemoryTools, MEMORY_FORGET_TOOL, MEMORY_SAVE_TOOL, MEMORY_SEARCH_TOOL,
    MEMORY_UPDATE_TOOL, MEMORY_WRITE_TOOLS,
};
pub use fact_watch::{FactWatch, ProjectMemoryChanged};
pub use facts::{
    Fact, FactAction, FactAuthor, FactChange, FactError, FactEvent, FactExport, FactOrigin,
    FactSource, NewFact, PromptFacts, SavedFact,
};
pub(crate) use project_memory::MEMORY_REPLY;
pub use project_memory::{
    CallLookedUp, ConversationCleared, FactInQuestion, LookUpCall, MemoryChanges, MemoryNews,
    MemoryTold, NewsForTurn, NewsFound, NewsTold, ProjectMemory, ProjectMemoryConfig, WhatWasTold,
};

// Re-export memory graph types
pub use persistence::{
    create_memory_relation, find_memories_by_tag, get_related_memories, tag_memory, MemoryRelation,
};

// Re-export checkpoint persistence
pub use persistence::{delete_checkpoint, list_checkpoints, load_checkpoint, save_checkpoint};

// Re-export checkpoint store messages
pub use store::{
    CheckpointClaimed, CheckpointClaims, CheckpointList, CheckpointLoaded, CheckpointReleased,
    CheckpointSaved, ClaimCheckpoint, DeleteCheckpoint, ListCheckpointClaims, ListCheckpoints,
    LoadCheckpoint, ReleaseCheckpoint, SaveCheckpoint,
};

// Re-export store types and messages
pub use store::{
    // Agent state messages
    AgentStateLoaded,
    // Context window messages
    ContextWindowData,
    ContextWindowResponse,
    // Conversation messages
    ConversationCreated,
    ConversationList,
    ConversationLoaded,
    CreateConversation,
    // Memory messages
    DeleteAgentMemories,
    DeleteConversation,
    DeleteMemory,
    GetContextWindow,
    GetLatestConversation,
    InitMemoryStore,
    LatestConversationResponse,
    ListConversations,
    LoadAgentState,
    LoadConversation,
    LoadMemories,
    MemoriesLoaded,
    MemorySearchResults,
    // Core store types
    MemoryStore,
    MemoryStoreMetrics,
    MemoryStoreMetricsSnapshot,
    MemoryStored,
    // Message store messages
    MessageSaved,
    // Generic completion reply for delete / state-save requests
    OperationCompleted,
    SaveAgentState,
    SaveMessage,
    SearchMemories,
    StoreMemory,
};
