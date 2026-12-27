//! The saved chats a person can choose from.

use super::session_claims::{OpenIn, SessionLocks};
use super::{session_entries, SessionSummary};
use std::collections::HashSet;

/// A saved chat in a list, as it stood when the store was asked with
/// [`ListChats`](super::ListChats).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ListedChat {
    /// What there is to show of it.
    pub session: SessionSummary,
    /// The name of the chat it is an earlier version of, and can be shown
    /// under. See [`session_entries`]. `None` for a chat that stands by
    /// itself.
    pub under: Option<String>,
    /// Who has it open.
    pub open: OpenIn,
}

/// The chats of `project` and those of no project among `sessions`, or all
/// of them, each with who has it open.
pub(super) async fn listed(
    sessions: Vec<SessionSummary>,
    project: Option<&str>,
    locks: SessionLocks,
    ours: HashSet<String>,
) -> Vec<ListedChat> {
    let sessions: Vec<SessionSummary> = sessions
        .into_iter()
        .filter(|session| match (project, &session.project) {
            (Some(wanted), Some(of)) => of == wanted,
            _ => true,
        })
        .collect();
    let under: Vec<Option<String>> = session_entries(&sessions)
        .into_iter()
        .map(|entry| entry.under.map(|now| now.name.clone()))
        .collect();
    let names = sessions
        .iter()
        .map(|session| session.name.clone())
        .collect();
    let open = locks.look(names, ours).await;
    sessions
        .into_iter()
        .zip(under)
        .zip(open)
        .map(|((session, under), open)| ListedChat {
            session,
            under,
            open,
        })
        .collect()
}
