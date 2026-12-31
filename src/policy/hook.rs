//! The callback half of the policy gate.
//!
//! Rules cannot express "ask a human", so a policy may also carry an async
//! hook. It sees the tool name and the arguments the model proposed, and it
//! may approve, approve a rewritten set of arguments, or refuse with a reason.

use crate::tools::MayChange;
use crate::types::{ConversationId, CorrelationId, TurnId};
use std::future::Future;
use std::pin::Pin;

/// What the approval hook is shown before a tool runs.
///
/// The IDs are here so a human-in-the-loop prompt can be correlated with the
/// turn that raised it, and with the audit entry that records the answer.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ToolInvocation {
    /// The tool the model asked for, in the name the model sees — which for
    /// an MCP tool is the prefixed `mcp__{server}__{tool}` form.
    pub tool_name: String,
    /// The arguments the model proposed, before any rewriting.
    pub arguments: serde_json::Value,
    /// The provider's ID for this particular call.
    ///
    /// The same ID appears on the `TurnLifecycle::ToolStarted` that was
    /// published just before the hook ran, on the matching `ToolFinished`,
    /// and on the audit entry. A hook that surfaces the call to a human can
    /// therefore key its prompt by this ID and have the answer line up with
    /// what the rest of the system observed.
    ///
    /// Unique within a turn, not globally: pair it with `turn_id`.
    pub tool_call_id: String,
    /// The correlation ID of the round that requested the call.
    pub correlation_id: CorrelationId,
    /// The turn the call belongs to.
    pub turn_id: TurnId,
    /// The conversation the call came from, for an application that has
    /// several open: ask in that one. A turn that a tool call delegated
    /// has the conversation of the turn that delegated it. `None` for a
    /// prompt that belongs to no conversation.
    pub conversation: Option<ConversationId>,
    /// The [`Agent`](crate::agent::Agent) whose turn is asking, by the name
    /// in its config. `None` when no agent runs the turn.
    pub agent: Option<String>,
    /// The turn that delegated this one through a
    /// [`Delegate`](crate::agent::Delegate). `None` for a turn a caller
    /// started itself.
    ///
    /// A hook that asks a person can use it to say whose request led here.
    pub delegated_by: Option<TurnId>,
    /// The turn a caller started, which this one works for. The same as
    /// [`delegated_by`](Self::delegated_by), unless an agent delegated
    /// again. `None` for a turn a caller started itself.
    pub begun_by: Option<TurnId>,
    /// What the call may change on the person's disk, as the tool itself
    /// says it. For `write_file` and `edit_file` that is the one file, found
    /// from the folder that this tool works in.
    pub may_change: MayChange,
}

impl ToolInvocation {
    /// A call as a hook is shown it, for a turn no agent runs and nobody
    /// delegated. Set [`conversation`](Self::conversation),
    /// [`agent`](Self::agent) and [`delegated_by`](Self::delegated_by) on
    /// the value for the others. It may change anything, until
    /// [`may_change`](Self::may_change) says less.
    ///
    /// For a test of your own hook: the library builds the value it hands
    /// to a hook itself.
    #[must_use]
    pub fn new(
        tool_name: impl Into<String>,
        arguments: serde_json::Value,
        tool_call_id: impl Into<String>,
        correlation_id: CorrelationId,
        turn_id: TurnId,
    ) -> Self {
        Self {
            tool_name: tool_name.into(),
            arguments,
            tool_call_id: tool_call_id.into(),
            correlation_id,
            turn_id,
            conversation: None,
            agent: None,
            delegated_by: None,
            begun_by: None,
            may_change: MayChange::Anything,
        }
    }
}

/// What an approval hook decided.
///
/// Marked `#[non_exhaustive]` so further decisions (a deferral, say) can be
/// added without breaking downstream `match`es.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ApprovalDecision {
    /// Run the tool with the arguments the model proposed.
    Approve,
    /// Run the tool, but with these arguments instead.
    ///
    /// The rewritten arguments are what gets executed *and* what gets
    /// recorded, so the audit trail describes what actually ran.
    ApproveWith {
        /// The arguments to run instead.
        arguments: serde_json::Value,
    },
    /// Run the tool as the rules admitted it: nobody was asked, because the
    /// operator named the tool in the policy's `allow` list.
    ///
    /// The call is recorded as the rules' decision and not the hook's.
    AsListed,
    /// A person was asked and said no.
    ///
    /// With no `words`, the turn remembers the call, and refuses the same
    /// tool with the same arguments without asking the hook again until the
    /// person's next message. What a person says with their no is such a
    /// message: the model reads it at once and acts on it, and may then come
    /// back to the call, so the person is asked about it again.
    Declined {
        /// What they said with it, in their own words: why not, or what to
        /// do instead. The model reads it, and the turn's record and the
        /// audit trail keep it as it is given here.
        words: Option<String>,
    },
    /// Do not run the tool. The reason is fed back to the model.
    ///
    /// For a person's no, answer [`Declined`](Self::Declined). A `Deny` with
    /// [`refusal::declined`](crate::approval::refusal::declined) as its
    /// reason is taken for one without words. With any other reason the hook
    /// is asked every time the call is sent.
    Deny {
        /// Why the call was refused, in words the model can act on.
        reason: String,
    },
}

impl ApprovalDecision {
    /// Refuses a call with the given reason.
    #[must_use]
    pub fn deny(reason: impl Into<String>) -> Self {
        Self::Deny {
            reason: reason.into(),
        }
    }

    /// Approves a call, substituting these arguments.
    #[must_use]
    pub fn approve_with(arguments: serde_json::Value) -> Self {
        Self::ApproveWith { arguments }
    }
}

/// The future an approval hook returns.
pub type ApprovalFuture = Pin<Box<dyn Future<Output = ApprovalDecision> + Send>>;

/// An async approval hook.
///
/// Implemented automatically for any `Fn(ToolInvocation) -> Future<Output =
/// ApprovalDecision>`, so callers write an async closure and never name this
/// trait.
///
/// The hook is awaited on the tool call's own task, between the model asking
/// for a tool and the tool running, so a hook that blocks holds up the turn.
/// That is exactly what a human-in-the-loop prompt wants; anything else should
/// return promptly.
pub trait ApprovalHookFn: Send + Sync {
    /// Decides whether this invocation may proceed.
    fn call(&self, invocation: ToolInvocation) -> ApprovalFuture;
}

impl<F, Fut> ApprovalHookFn for F
where
    F: Fn(ToolInvocation) -> Fut + Send + Sync,
    Fut: Future<Output = ApprovalDecision> + Send + 'static,
{
    fn call(&self, invocation: ToolInvocation) -> ApprovalFuture {
        Box::pin(self(invocation))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn invocation() -> ToolInvocation {
        ToolInvocation {
            tool_name: "bash".to_string(),
            arguments: json!({"command": "ls"}),
            tool_call_id: "toolu_01".to_string(),
            correlation_id: CorrelationId::new(),
            turn_id: TurnId::new(),
            conversation: None,
            agent: None,
            delegated_by: None,
            begun_by: None,
            may_change: crate::tools::MayChange::Anything,
        }
    }

    #[tokio::test]
    async fn an_async_closure_is_a_hook() {
        let hook = |invocation: ToolInvocation| async move {
            if invocation.tool_name == "bash" {
                ApprovalDecision::deny("no shells today")
            } else {
                ApprovalDecision::Approve
            }
        };

        let decision = ApprovalHookFn::call(&hook, invocation()).await;

        assert_eq!(
            decision,
            ApprovalDecision::Deny {
                reason: "no shells today".to_string()
            }
        );
    }

    #[tokio::test]
    async fn a_hook_can_rewrite_the_arguments() {
        let hook = |_: ToolInvocation| async move {
            ApprovalDecision::approve_with(json!({"command": "ls -la"}))
        };

        let decision = ApprovalHookFn::call(&hook, invocation()).await;

        assert_eq!(
            decision,
            ApprovalDecision::ApproveWith {
                arguments: json!({"command": "ls -la"})
            }
        );
    }

    #[tokio::test]
    async fn a_hook_can_read_the_tool_call_id() {
        // A human-in-the-loop hook keys its prompt by the call ID so the
        // answer lines up with the lifecycle events and the audit entry.
        let hook = |invocation: ToolInvocation| async move {
            ApprovalDecision::deny(format!("declined {}", invocation.tool_call_id))
        };

        let decision = ApprovalHookFn::call(&hook, invocation()).await;

        assert_eq!(
            decision,
            ApprovalDecision::Deny {
                reason: "declined toolu_01".to_string()
            }
        );
    }
}
