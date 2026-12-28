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

/// Whether a chat can be found by its name. See [`SessionSummary::is_found`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FindByName {
    /// It can: the list shows the name.
    Yes,
    /// It cannot. For an application that names its chats itself and shows
    /// something else: nobody could see why a part of an ID found one.
    No,
}

impl ListedChat {
    /// Whether a person who types `words` to find a chat means this one. See
    /// [`SessionSummary::is_found`].
    #[must_use]
    pub fn is_found(&self, words: &str, by_name: FindByName) -> bool {
        self.session.is_found(words, by_name)
    }
}

impl SessionSummary {
    /// Whether a person who types `words` to find a chat means this one:
    /// each of the words is in its title, in the start of its first or its
    /// last question, or in its name, in any order. Upper and lower case
    /// count the same, and no words find every chat.
    #[must_use]
    pub fn is_found(&self, words: &str, by_name: FindByName) -> bool {
        let name = (by_name == FindByName::Yes).then_some(&self.name);
        let texts = [
            self.title.as_ref(),
            self.latest.as_ref(),
            self.opening.as_ref(),
            name,
        ];
        let texts: Vec<_> = texts
            .into_iter()
            .flatten()
            .map(|text| text.to_lowercase())
            .collect();
        words
            .to_lowercase()
            .split_whitespace()
            .all(|word| texts.iter().any(|text| text.contains(word)))
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ConversationId;

    #[test]
    fn a_chat_is_found_by_any_words_of_it_and_by_its_name_only_where_that_is_shown() {
        let session = serde_json::json!({
            "name": "01h455vb4pex",
            "conversation_id": ConversationId::new().to_string(),
            "created_at": "2026-12-20 10:00:00",
            "last_active": "2026-12-26 20:32:00",
            "message_count": 4,
            "title": "Release Notes",
            "opening": "What changed since v0.43?",
            "latest": "Now in Spanish",
        });
        let chat = ListedChat {
            session: serde_json::from_value(session).expect("a session"),
            under: None,
            open: OpenIn::Nowhere,
        };
        for words in ["", "notes RELEASE", "v0.43 spanish", "  changed "] {
            assert!(chat.is_found(words, FindByName::No), "{words}");
        }
        assert!(!chat.is_found("release french", FindByName::Yes));
        // The end of one text and the start of the next are not one word.
        assert!(!chat.is_found("notesnow", FindByName::Yes));
        assert!(chat.is_found("455 notes", FindByName::Yes));
        assert!(!chat.is_found("455", FindByName::No));
    }
}
