//! Core type definitions for the Acton-AI framework.
//!
//! This module contains all domain-specific types including:
//! - Identity types (AgentFileId, AgentId, BatchId, ChangeId, CheckId, CheckRequestId, CheckpointId, CommandId, ConversationId, CorrelationId, MemoryId, MessageId, NewChatId, ProjectTaskId, ProjectVisitId, SetupId, TaskId, TrailId, TurnId, ToolName, WorktreeId)
//! - Configuration types
//! - State enumerations

mod agent_file_id;
mod agent_id;
mod allowance_id;
mod batch_id;
mod change_id;
mod check_id;
mod check_request_id;
mod checkpoint_id;
mod command_id;
mod conversation_id;
mod correlation_id;
mod eval_id;
mod lineup_id;
mod memory_change_id;
mod memory_id;
mod message_id;
mod new_chat_id;
mod project_task_id;
mod project_visit_id;
mod proposal_id;
mod settings_ticket;
mod setup_id;
mod start_question_id;
mod task_id;
mod tool_call_id;
mod tool_name;
mod trail_id;
mod turn_id;
mod worktree_id;

pub use agent_file_id::{AgentFileId, InvalidAgentFileId};
pub use agent_id::{AgentId, InvalidAgentId};
pub(crate) use allowance_id::AllowanceId;
pub use batch_id::{BatchId, InvalidBatchId};
pub use change_id::{ChangeId, InvalidChangeId};
pub use check_id::{CheckId, InvalidCheckId};
pub use check_request_id::{CheckRequestId, InvalidCheckRequestId};
pub use checkpoint_id::{CheckpointId, InvalidCheckpointId};
pub use command_id::{CommandId, InvalidCommandId};
pub use conversation_id::{ConversationId, InvalidConversationId};
pub use correlation_id::{CorrelationId, InvalidCorrelationId};
pub use eval_id::{EvalId, InvalidEvalId};
pub use lineup_id::{InvalidLineupId, LineupId};
pub use memory_change_id::{InvalidMemoryChangeId, MemoryChangeId};
pub use memory_id::{InvalidMemoryId, MemoryId};
pub use message_id::{InvalidMessageId, MessageId};
pub use new_chat_id::{InvalidNewChatId, NewChatId};
pub use project_task_id::{InvalidProjectTaskId, ProjectTaskId};
pub use project_visit_id::{InvalidProjectVisitId, ProjectVisitId};
pub use proposal_id::{InvalidProposalId, ProposalId};
pub use settings_ticket::{InvalidSettingsTicket, SettingsTicket};
pub use setup_id::{InvalidSetupId, SetupId};
pub use start_question_id::{InvalidStartQuestionId, StartQuestionId};
pub use task_id::{InvalidTaskId, TaskId};
pub use tool_call_id::{InvalidToolCallId, ToolCallId};
pub use tool_name::{InvalidToolName, ToolName};
pub use trail_id::{InvalidTrailId, TrailId};
pub use turn_id::{InvalidTurnId, TurnId};
pub use worktree_id::{InvalidWorktreeId, WorktreeId};
