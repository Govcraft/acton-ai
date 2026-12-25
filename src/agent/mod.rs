//! Agent actor module.
//!
//! This module contains the Agent actor implementation, which represents
//! an individual AI agent with its own conversation, tools and state.

mod actor;
mod config;
mod delegate;
mod delegation;
mod state;

pub use actor::Agent;
pub use config::AgentConfig;
pub(crate) use delegate::{task_result, CancelTask, DelegateExecutor, RunTask, TaskAnswer};
pub use delegate::{
    AddDelegate, Delegate, DelegateAdded, DEFAULT_DELEGATE_TIMEOUT, DEFAULT_DELEGATION_DEPTH,
};
pub use delegation::{DelegatedTask, DelegatedTaskState, DelegationTracker, IncomingTaskInfo};
pub use state::AgentState;
