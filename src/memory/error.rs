//! Persistence error types.
//!
//! Custom error types for all persistence operations, providing actionable
//! error messages and support for error classification.

use crate::types::AgentId;
use std::fmt;

/// Errors that can occur in persistence operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistenceError {
    /// Optional agent ID if error is agent-specific
    pub agent_id: Option<AgentId>,
    /// The specific error that occurred (boxed for size efficiency)
    kind: Box<PersistenceErrorKind>,
}

/// Specific persistence error types.
///
/// Marked `#[non_exhaustive]`: this enum gains variants as the store learns to
/// report more failure modes, and a downstream `match` should not break each
/// time it does. Match on the variants you handle and add a `_` arm.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum PersistenceErrorKind {
    /// Failed to open or create database
    DatabaseOpen {
        /// Path to the database file
        path: String,
        /// Error message from database
        message: String,
    },
    /// Failed to initialize schema
    SchemaInit {
        /// Error message from database
        message: String,
    },
    /// Another process kept the database busy for longer than this one
    /// was prepared to wait. Nothing is wrong with the file.
    Busy {
        /// What this process was doing when it gave up.
        operation: String,
        /// How long it waited, in seconds.
        waited_secs: u64,
    },
    /// Query execution failed
    QueryFailed {
        /// The operation that failed
        operation: String,
        /// Error message from database
        message: String,
    },
    /// Record not found
    NotFound {
        /// The type of entity not found
        entity: String,
        /// The ID of the entity
        id: String,
    },
    /// Serialization failed
    SerializationFailed {
        /// Error message
        message: String,
    },
    /// Deserialization failed
    DeserializationFailed {
        /// Error message
        message: String,
    },
    /// Store is shutting down
    ShuttingDown,
    /// Store has not finished opening its database yet
    NotInitialized,
    /// Transaction failed
    TransactionFailed {
        /// Error message
        message: String,
    },
    /// Connection error
    ConnectionError {
        /// Error message
        message: String,
    },
    /// Embedding generation failed
    EmbeddingFailed {
        /// The embedding provider name
        provider: String,
        /// Error message
        message: String,
    },
    /// Embedding dimension mismatch
    EmbeddingDimensionMismatch {
        /// Expected dimension
        expected: usize,
        /// Actual dimension
        actual: usize,
    },
    /// Vector search failed
    VectorSearchFailed {
        /// Error message
        message: String,
    },
    /// Something given to be stored is larger than the store takes
    TooLarge {
        /// What it was, in a few words
        what: String,
        /// Its size in bytes
        bytes: usize,
        /// The most the store takes, in bytes
        limit: usize,
    },
    /// A turn was to be saved at one position, and the conversation is at
    /// another. Nothing of the turn was saved
    TurnOutOfPlace {
        /// How many messages the turn was to follow
        expected: usize,
        /// How many the conversation holds
        found: usize,
    },
    /// A session was to be created for a conversation that is in the store
    /// already. Nothing was created
    ConversationExists {
        /// The conversation's ID
        id: String,
    },
    /// A session was to go back to a message, and what is at that position
    /// is no message of the person's
    NoMessageToGoBackTo {
        /// How many messages were to be kept before it
        position: usize,
    },
    /// Another store has the session open and may write to it
    SessionOpenElsewhere {
        /// The session's name
        name: String,
    },
    /// The database was written by a newer build than this one
    NewerSchema {
        /// The database file, when the caller that opened it is known
        path: Option<String>,
        /// The schema version found in the database
        found: u32,
        /// The newest schema version this build knows
        known: u32,
    },
}

impl PersistenceError {
    /// Creates a new persistence error with the given kind.
    #[must_use]
    pub fn new(kind: PersistenceErrorKind) -> Self {
        Self {
            agent_id: None,
            kind: Box::new(kind),
        }
    }

    /// Creates a new persistence error associated with a specific agent.
    #[must_use]
    pub fn with_agent(agent_id: AgentId, kind: PersistenceErrorKind) -> Self {
        Self {
            agent_id: Some(agent_id),
            kind: Box::new(kind),
        }
    }

    /// Returns a reference to the error kind.
    #[must_use]
    pub fn kind(&self) -> &PersistenceErrorKind {
        &self.kind
    }

    /// Creates a database open error.
    #[must_use]
    pub fn database_open(path: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(PersistenceErrorKind::DatabaseOpen {
            path: path.into(),
            message: message.into(),
        })
    }

    /// Creates a schema initialization error.
    #[must_use]
    pub fn schema_init(message: impl Into<String>) -> Self {
        Self::new(PersistenceErrorKind::SchemaInit {
            message: message.into(),
        })
    }

    /// Creates the error for a database another process kept busy.
    #[must_use]
    pub fn busy(operation: impl Into<String>, waited_secs: u64) -> Self {
        Self::new(PersistenceErrorKind::Busy {
            operation: operation.into(),
            waited_secs,
        })
    }

    /// Returns true if another process kept the database busy.
    #[must_use]
    pub fn is_busy(&self) -> bool {
        matches!(*self.kind, PersistenceErrorKind::Busy { .. })
    }

    /// Creates a query failed error.
    #[must_use]
    pub fn query_failed(operation: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(PersistenceErrorKind::QueryFailed {
            operation: operation.into(),
            message: message.into(),
        })
    }

    /// Creates a not found error.
    #[must_use]
    pub fn not_found(entity: impl Into<String>, id: impl Into<String>) -> Self {
        Self::new(PersistenceErrorKind::NotFound {
            entity: entity.into(),
            id: id.into(),
        })
    }

    /// Creates a serialization failed error.
    #[must_use]
    pub fn serialization_failed(message: impl Into<String>) -> Self {
        Self::new(PersistenceErrorKind::SerializationFailed {
            message: message.into(),
        })
    }

    /// Creates a deserialization failed error.
    #[must_use]
    pub fn deserialization_failed(message: impl Into<String>) -> Self {
        Self::new(PersistenceErrorKind::DeserializationFailed {
            message: message.into(),
        })
    }

    /// Creates a shutting down error.
    #[must_use]
    pub fn shutting_down() -> Self {
        Self::new(PersistenceErrorKind::ShuttingDown)
    }

    /// Creates a not-initialized error.
    ///
    /// Returned when a request reaches the store before `InitMemoryStore` has
    /// finished opening the database.
    #[must_use]
    pub fn not_initialized() -> Self {
        Self::new(PersistenceErrorKind::NotInitialized)
    }

    /// Creates a transaction failed error.
    #[must_use]
    pub fn transaction_failed(message: impl Into<String>) -> Self {
        Self::new(PersistenceErrorKind::TransactionFailed {
            message: message.into(),
        })
    }

    /// Creates a connection error.
    #[must_use]
    pub fn connection_error(message: impl Into<String>) -> Self {
        Self::new(PersistenceErrorKind::ConnectionError {
            message: message.into(),
        })
    }

    /// Creates an embedding failed error.
    #[must_use]
    pub fn embedding_failed(provider: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(PersistenceErrorKind::EmbeddingFailed {
            provider: provider.into(),
            message: message.into(),
        })
    }

    /// Creates an embedding dimension mismatch error.
    #[must_use]
    pub fn embedding_dimension_mismatch(expected: usize, actual: usize) -> Self {
        Self::new(PersistenceErrorKind::EmbeddingDimensionMismatch { expected, actual })
    }

    /// Creates a vector search failed error.
    #[must_use]
    pub fn vector_search_failed(message: impl Into<String>) -> Self {
        Self::new(PersistenceErrorKind::VectorSearchFailed {
            message: message.into(),
        })
    }

    /// Creates an error for something larger than the store takes.
    #[must_use]
    pub fn too_large(what: impl Into<String>, bytes: usize, limit: usize) -> Self {
        Self::new(PersistenceErrorKind::TooLarge {
            what: what.into(),
            bytes,
            limit,
        })
    }

    /// Creates an error for a turn that does not follow what is saved.
    #[must_use]
    pub fn turn_out_of_place(expected: usize, found: usize) -> Self {
        Self::new(PersistenceErrorKind::TurnOutOfPlace { expected, found })
    }

    /// Creates an error for a conversation that is in the store already.
    #[must_use]
    pub fn conversation_exists(id: impl fmt::Display) -> Self {
        Self::new(PersistenceErrorKind::ConversationExists { id: id.to_string() })
    }

    /// Creates an error for a session another store has open.
    #[must_use]
    pub fn session_open_elsewhere(name: impl Into<String>) -> Self {
        Self::new(PersistenceErrorKind::SessionOpenElsewhere { name: name.into() })
    }

    /// Returns true if another store has the session open.
    #[must_use]
    pub fn is_session_open_elsewhere(&self) -> bool {
        matches!(
            self.kind(),
            PersistenceErrorKind::SessionOpenElsewhere { .. }
        )
    }

    /// Creates an error for a database a newer build has written.
    #[must_use]
    pub fn newer_schema(found: u32, known: u32) -> Self {
        Self::new(PersistenceErrorKind::NewerSchema {
            path: None,
            found,
            known,
        })
    }

    /// Names the database file in an error that is about the whole
    /// database. Any other error is returned as it is.
    #[must_use]
    pub fn in_database(mut self, database: &str) -> Self {
        if let PersistenceErrorKind::NewerSchema { path, .. } = &mut *self.kind {
            *path = Some(database.to_string());
        }
        self
    }

    /// Returns true if this error is retriable.
    ///
    /// Connection errors and transaction failures are typically transient
    /// and may succeed on retry.
    #[must_use]
    pub fn is_retriable(&self) -> bool {
        matches!(
            *self.kind,
            PersistenceErrorKind::ConnectionError { .. }
                | PersistenceErrorKind::TransactionFailed { .. }
                | PersistenceErrorKind::Busy { .. }
        )
    }

    /// Returns true if this error indicates a record was not found.
    #[must_use]
    pub fn is_not_found(&self) -> bool {
        matches!(*self.kind, PersistenceErrorKind::NotFound { .. })
    }

    /// Returns true if the store is shutting down.
    #[must_use]
    pub fn is_shutting_down(&self) -> bool {
        matches!(*self.kind, PersistenceErrorKind::ShuttingDown)
    }

    /// Returns true if the store has not finished initializing.
    #[must_use]
    pub fn is_not_initialized(&self) -> bool {
        matches!(*self.kind, PersistenceErrorKind::NotInitialized)
    }
}

impl fmt::Display for PersistenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(ref id) = self.agent_id {
            write!(f, "agent '{}': ", id)?;
        }

        match self.kind.as_ref() {
            PersistenceErrorKind::DatabaseOpen { path, message } => {
                write!(
                    f,
                    "failed to open database at '{}': {}; check file permissions and path",
                    path, message
                )
            }
            PersistenceErrorKind::SchemaInit { message } => {
                write!(
                    f,
                    "failed to initialize database schema: {}; database may be corrupted",
                    message
                )
            }
            PersistenceErrorKind::Busy {
                operation,
                waited_secs,
            } => {
                write!(
                    f,
                    "could not {operation}: another process kept the database busy for \
                     {waited_secs}s; the database is intact, run the command again"
                )
            }
            PersistenceErrorKind::QueryFailed { operation, message } => {
                write!(f, "{} query failed: {}", operation, message)
            }
            PersistenceErrorKind::NotFound { entity, id } => {
                write!(f, "{} with id '{}' not found", entity, id)
            }
            PersistenceErrorKind::SerializationFailed { message } => {
                write!(f, "failed to serialize data: {}", message)
            }
            PersistenceErrorKind::DeserializationFailed { message } => {
                write!(f, "failed to deserialize data: {}", message)
            }
            PersistenceErrorKind::ShuttingDown => {
                write!(
                    f,
                    "memory store is shutting down; cannot accept new requests"
                )
            }
            PersistenceErrorKind::NotInitialized => {
                write!(
                    f,
                    "memory store has no database connection; send InitMemoryStore and wait for it to complete before issuing requests"
                )
            }
            PersistenceErrorKind::TransactionFailed { message } => {
                write!(f, "transaction failed: {}; retry may succeed", message)
            }
            PersistenceErrorKind::ConnectionError { message } => {
                write!(f, "database connection error: {}", message)
            }
            PersistenceErrorKind::EmbeddingFailed { provider, message } => {
                write!(
                    f,
                    "embedding provider '{}' failed: {}; check provider configuration",
                    provider, message
                )
            }
            PersistenceErrorKind::EmbeddingDimensionMismatch { expected, actual } => {
                write!(
                    f,
                    "embedding dimension mismatch: expected {}, got {}; ensure consistent provider",
                    expected, actual
                )
            }
            PersistenceErrorKind::VectorSearchFailed { message } => {
                write!(f, "vector search failed: {}", message)
            }
            PersistenceErrorKind::TooLarge { what, bytes, limit } => {
                write!(
                    f,
                    "{what} is {bytes} bytes and the most that is stored is {limit}; nothing was saved"
                )
            }
            PersistenceErrorKind::TurnOutOfPlace { expected, found } => {
                write!(
                    f,
                    "the turn was to be saved after {expected} messages and the conversation \
                     holds {found}, so it was not saved: it may have been saved already"
                )
            }
            PersistenceErrorKind::ConversationExists { id } => {
                write!(
                    f,
                    "the store already holds the conversation {id}, so no session was created \
                     for it"
                )
            }
            PersistenceErrorKind::NoMessageToGoBackTo { position } => {
                write!(
                    f,
                    "there is no message of yours after the first {position} to go back to; \
                     nothing was changed"
                )
            }
            PersistenceErrorKind::SessionOpenElsewhere { name } => {
                write!(
                    f,
                    "session '{name}' is open elsewhere; close it there first. Nothing was changed"
                )
            }
            PersistenceErrorKind::NewerSchema { path, found, known } => {
                let database = match path {
                    Some(path) => format!("the database {path}"),
                    None => "the database".to_string(),
                };
                write!(
                    f,
                    "{database} was written by a newer version of acton-ai (schema {found}; \
                     this version knows up to {known}), so it was not opened and nothing in it \
                     was changed. Open it with the newer version, or point this one at another \
                     database"
                )
            }
        }
    }
}

impl std::error::Error for PersistenceError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persistence_error_database_open_display() {
        let error = PersistenceError::database_open("/path/to/db", "permission denied");
        let msg = error.to_string();
        assert!(msg.contains("/path/to/db"));
        assert!(msg.contains("permission denied"));
    }

    #[test]
    fn persistence_error_connection_is_retriable() {
        let error = PersistenceError::connection_error("timeout");
        assert!(error.is_retriable());
    }

    #[test]
    fn persistence_error_transaction_is_retriable() {
        let error = PersistenceError::transaction_failed("deadlock");
        assert!(error.is_retriable());
    }

    #[test]
    fn persistence_error_not_found_is_not_retriable() {
        let error = PersistenceError::not_found("conversation", "conv_123");
        assert!(!error.is_retriable());
        assert!(error.is_not_found());
    }

    #[test]
    fn persistence_error_schema_init_display() {
        let error = PersistenceError::schema_init("table already exists");
        let msg = error.to_string();
        assert!(msg.contains("schema"));
        assert!(msg.contains("table already exists"));
    }

    #[test]
    fn persistence_error_query_failed_display() {
        let error = PersistenceError::query_failed("INSERT", "constraint violation");
        let msg = error.to_string();
        assert!(msg.contains("INSERT"));
        assert!(msg.contains("constraint violation"));
    }

    #[test]
    fn persistence_error_not_found_display() {
        let error = PersistenceError::not_found("conversation", "conv_abc");
        let msg = error.to_string();
        assert!(msg.contains("conversation"));
        assert!(msg.contains("conv_abc"));
        assert!(msg.contains("not found"));
    }

    #[test]
    fn persistence_error_serialization_display() {
        let error = PersistenceError::serialization_failed("invalid utf-8");
        let msg = error.to_string();
        assert!(msg.contains("serialize"));
        assert!(msg.contains("invalid utf-8"));
    }

    #[test]
    fn persistence_error_deserialization_display() {
        let error = PersistenceError::deserialization_failed("missing field");
        let msg = error.to_string();
        assert!(msg.contains("deserialize"));
        assert!(msg.contains("missing field"));
    }

    #[test]
    fn persistence_error_shutting_down() {
        let error = PersistenceError::shutting_down();
        assert!(error.is_shutting_down());
        let msg = error.to_string();
        assert!(msg.contains("shutting down"));
    }

    #[test]
    fn persistence_error_not_initialized() {
        let error = PersistenceError::not_initialized();

        assert!(error.is_not_initialized());
        assert!(!error.is_shutting_down());
    }

    #[test]
    fn not_initialized_message_says_what_to_do_about_it() {
        let msg = PersistenceError::not_initialized().to_string();

        assert!(
            msg.contains("InitMemoryStore"),
            "the message must name the fix, got: {msg}"
        );
    }

    #[test]
    fn not_initialized_is_not_retriable_without_action() {
        // Retrying the same request against a store that was never initialized
        // will fail identically; the caller has to initialize it first.
        assert!(!PersistenceError::not_initialized().is_retriable());
    }

    #[test]
    fn persistence_error_with_agent_display() {
        let agent_id = AgentId::new();
        let error = PersistenceError::with_agent(
            agent_id.clone(),
            PersistenceErrorKind::NotFound {
                entity: "state".to_string(),
                id: "state_123".to_string(),
            },
        );
        let msg = error.to_string();
        assert!(msg.contains(&agent_id.to_string()));
        assert!(msg.contains("state"));
    }

    #[test]
    fn persistence_error_kind_accessor() {
        let error = PersistenceError::connection_error("timeout");
        assert!(matches!(
            error.kind(),
            PersistenceErrorKind::ConnectionError { .. }
        ));
    }

    #[test]
    fn persistence_error_embedding_failed_display() {
        let error = PersistenceError::embedding_failed("openai", "rate limited");
        let msg = error.to_string();
        assert!(msg.contains("openai"));
        assert!(msg.contains("rate limited"));
    }

    #[test]
    fn persistence_error_embedding_dimension_mismatch_display() {
        let error = PersistenceError::embedding_dimension_mismatch(384, 768);
        let msg = error.to_string();
        assert!(msg.contains("384"));
        assert!(msg.contains("768"));
    }

    #[test]
    fn persistence_error_vector_search_failed_display() {
        let error = PersistenceError::vector_search_failed("index corrupted");
        let msg = error.to_string();
        assert!(msg.contains("vector search"));
        assert!(msg.contains("index corrupted"));
    }
}
