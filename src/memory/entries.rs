//! Which saved chats are earlier versions of which.
//!
//! When a person goes back to an earlier message, what they had said stays
//! as a session of its own, marked with the one that took its place. After
//! going back a few times that is a row of sessions, each of which was set
//! aside for the next. A list can show them all under the last one.

use std::collections::HashMap;

use super::SessionSummary;
use crate::types::ConversationId;

/// A saved chat in a list, with the one it is an earlier version of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SessionEntry<'a> {
    /// The chat.
    pub session: &'a SessionSummary,
    /// The chat it can be shown under: the one that goes on from an earlier
    /// message of it, however many times the person went back since. `None`
    /// for a chat that stands by itself.
    pub under: Option<&'a SessionSummary>,
}

/// `sessions` in the order they are in, and for each that was set aside the
/// one it can be shown under.
///
/// A chat is under another only while that one is in `sessions` too, and
/// for as long as nobody has used the earlier one again. The chat it is
/// under always stands by itself, so a list needs two levels and no more.
///
/// # Example
///
/// ```rust,ignore
/// let listed = store.ask(ListSessionSummaries::new()).await?.result?;
/// for entry in session_entries(&listed) {
///     match entry.under {
///         None => println!("{}", entry.session.name),
///         Some(now) => println!("{}, before {}", entry.session.name, now.name),
///     }
/// }
/// ```
#[must_use]
pub fn session_entries(sessions: &[SessionSummary]) -> Vec<SessionEntry<'_>> {
    let goes_on: HashMap<&ConversationId, &SessionSummary> = sessions
        .iter()
        .map(|session| (&session.conversation_id, session))
        .collect();
    let next = |session: &SessionSummary| {
        let mark = session.set_aside.as_ref().filter(|mark| mark.folded)?;
        goes_on.get(&mark.by).copied()
    };
    sessions
        .iter()
        .map(|session| {
            // As many steps as there are chats, so that this ends for chats
            // that name each other as well. Each of those stands by itself.
            let last = std::iter::successors(next(session), |later| next(later))
                .take(sessions.len())
                .last();
            SessionEntry {
                session,
                under: last.filter(|last| next(last).is_none()),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::SetAside;

    fn listed(name: &str) -> SessionSummary {
        SessionSummary {
            name: name.to_string(),
            conversation_id: ConversationId::new(),
            project: None,
            created_at: "2026-12-25 10:00:00".to_string(),
            last_active: "2026-12-25 10:05:00".to_string(),
            message_count: 2,
            opening: None,
            latest: None,
            title: None,
            set_aside: None,
        }
    }

    /// A chat that was set aside when `by` went on from an earlier message.
    fn set_aside(name: &str, by: &SessionSummary, folded: bool) -> SessionSummary {
        SessionSummary {
            set_aside: Some(SetAside {
                by: by.conversation_id.clone(),
                at: "2026-12-25 10:05:00".to_string(),
                before: "two".to_string(),
                folded,
            }),
            ..listed(name)
        }
    }

    fn under(sessions: &[SessionSummary]) -> Vec<Option<&str>> {
        let entries = session_entries(sessions).into_iter();
        entries
            .map(|entry| entry.under.map(|now| now.name.as_str()))
            .collect()
    }

    #[test]
    fn every_earlier_version_is_under_the_chat_that_is_used() {
        let now = listed("now");
        let before = set_aside("before", &now, true);
        let first = set_aside("first", &before, true);

        let sessions = [now, first, before];
        assert_eq!(under(&sessions), [None, Some("now"), Some("now")]);
        let order = session_entries(&sessions);
        let order: Vec<_> = order.iter().map(|entry| &entry.session.name).collect();
        assert_eq!(order, ["now", "first", "before"]);
    }

    #[test]
    fn an_earlier_version_somebody_used_or_that_is_alone_stands_by_itself() {
        let now = listed("now");
        let used = set_aside("used", &now, false);
        let older = set_aside("older", &used, true);
        let gone = set_aside("gone", &listed("deleted"), true);

        assert_eq!(
            under(&[now, used, older, gone]),
            [None, None, Some("used"), None]
        );
    }

    #[test]
    fn chats_that_name_each_other_all_stand_by_themselves() {
        let mut one = listed("one");
        let other = set_aside("other", &one, true);
        let third = set_aside("third", &one, true);
        one.set_aside = set_aside("", &other, true).set_aside;

        assert_eq!(under(&[one, other, third]), [None, None, None]);
    }
}
