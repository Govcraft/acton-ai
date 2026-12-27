//! What one turn added to a conversation, as it is saved.
//!
//! A conversation holds the whole history and says nothing of what is saved.
//! [`Saved`] is that: how far a conversation is in the store. When a turn is
//! over, [`Saved::added`] gives the messages that are new, split into what
//! was sent and what came back, and [`Added::into_session_turn`] makes the
//! one request that saves them.
//!
//! ```rust,ignore
//! // The chat was opened, and everything in it came from the store.
//! let mut saved = Saved::all_of(&conversation.history());
//!
//! // A turn is over and has joined the history.
//! let added = saved
//!     .added(
//!         &conversation.history(),
//!         &conversation.added_while_it_worked(),
//!         Attempt::First,
//!         &response.compactions,
//!     )
//!     .cleaned(&runtime.secrets().await);
//! if !added.is_empty() {
//!     let after = added.once_saved();
//!     store.ask(SaveSessionTurn { turn: added.into_session_turn(name, id) }).await?;
//!     saved = after;
//! }
//! ```
//!
//! These are values that whoever saves the conversation owns. They ask
//! nobody anything, so they are not actors.

use super::note;
use crate::conversation::was_sent_last;
use crate::memory::{CompactionRecord, SessionTurn};
use crate::messages::{Content, Message, MessageRole};
use crate::secrets::Secrets;
use crate::types::ConversationId;

/// Whether a message is sent for the first time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attempt {
    /// It is new to the conversation. What a turn adds begins with it.
    First,
    /// It stood unanswered at the end of the conversation and was saved
    /// with an earlier turn: see [`Saved::awaits_answer`]. A turn adds only
    /// what came back this time.
    Again,
}

/// How far a conversation is saved.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Saved {
    /// How many messages the history held when it was last saved.
    messages: usize,
    /// The call the last of them answers, when it is what a tool returned.
    last_call: Option<String>,
    /// The last of them, when it is something the person said.
    last_said: Option<Content>,
    /// How many message rows the store holds, when that is known.
    position: Option<usize>,
}

impl Saved {
    /// Everything in `history` is saved. This is how a chat starts that was
    /// read from the store, or that is still empty.
    #[must_use]
    pub fn all_of(history: &[Message]) -> Self {
        Self {
            messages: history.len(),
            last_call: history.last().and_then(|last| last.tool_call_id.clone()),
            last_said: history
                .last()
                .filter(|last| last.role == MessageRole::User)
                .map(|last| last.content.clone()),
            position: None,
        }
    }

    /// The same, with `rows` message rows in the store.
    ///
    /// The turns saved from here on are then for this place only: see
    /// [`SessionTurn::starting_at`]. The first count is the
    /// [`message_count`](crate::memory::SessionInfo::message_count) of the
    /// session as it was opened.
    #[must_use]
    pub const fn at(mut self, rows: usize) -> Self {
        self.position = Some(rows);
        self
    }

    /// The conversation was emptied. What the store holds stays there.
    #[must_use]
    pub const fn cleared(&self) -> Self {
        Self {
            messages: 0,
            last_call: None,
            last_said: None,
            position: self.position,
        }
    }

    /// How many messages the history holds once it is saved this far.
    pub(super) const fn messages(&self) -> usize {
        self.messages
    }

    /// Whether `message` stands saved and unanswered at the end of
    /// `history`, so that sending it again is [`Attempt::Again`].
    ///
    /// Tool work that a turn left after the message is no answer to it. The
    /// conversation takes the message up where that work stopped. Nor is
    /// what the person said `meanwhile`: see
    /// [`Conversation::added_while_it_worked`].
    ///
    /// [`Conversation::added_while_it_worked`]: crate::conversation::Conversation::added_while_it_worked
    #[must_use]
    pub fn awaits_answer(
        &self,
        history: &[Message],
        meanwhile: &[Message],
        message: &Message,
    ) -> bool {
        self.messages == history.len() && was_sent_last(history, message, meanwhile)
    }

    /// What `history` holds that is not saved, when a turn has just begun:
    /// the message last, unless it stood there before.
    pub(super) fn begun(&self, history: &[Message]) -> Added {
        let asked = history.get(self.messages..).unwrap_or_default().to_vec();
        self.adding(history, asked, &[], Vec::new())
    }

    /// What a turn added since it had [`begun`](Self::begun), which is what
    /// this counts as saved.
    fn since_it_began(
        &self,
        history: &[Message],
        meanwhile: &[Message],
        attempt: Attempt,
        compactions: &[CompactionRecord],
    ) -> Added {
        let from = match attempt {
            _ if compactions.is_empty() => self.messages,
            // Behind the question.
            Attempt::First => self.after_a_summary(history, meanwhile, attempt) + 1,
            Attempt::Again => self.after_a_summary(history, meanwhile, attempt),
        };
        let answered = history.get(from..).unwrap_or_default().to_vec();
        self.adding(history, Vec::new(), compactions, answered)
    }

    /// These messages, which are the last of `history`, behind what is saved.
    fn adding(
        &self,
        history: &[Message],
        asked: Vec<Message>,
        compactions: &[CompactionRecord],
        answered: Vec<Message>,
    ) -> Added {
        let mut added = Added {
            asked,
            compactions: compactions.to_vec(),
            answered,
            starting_at: self.position,
            after: self.clone(),
        };
        if !added.is_empty() {
            added.after = Self {
                position: self.position.map(|position| position + added.rows()),
                ..Self::all_of(history)
            };
        }
        added
    }

    /// What `history` holds that is not saved, after a turn that made
    /// `compactions`.
    ///
    /// A turn without a summary added messages at the end. One with a
    /// summary left the history shorter than it found it, so its length
    /// from before says nothing any more. What the person asked last is
    /// still there, with everything the turn left after it: a summary
    /// stands before it.
    ///
    /// `meanwhile` is what the person said while the model worked on it,
    /// from [`Conversation::added_while_it_worked`]. It stands in the
    /// history like a question and is none of its own.
    ///
    /// [`Conversation::added_while_it_worked`]: crate::conversation::Conversation::added_while_it_worked
    #[must_use]
    pub fn added(
        &self,
        history: &[Message],
        meanwhile: &[Message],
        attempt: Attempt,
        compactions: &[CompactionRecord],
    ) -> Added {
        let from = if compactions.is_empty() {
            self.messages
        } else {
            self.after_a_summary(history, meanwhile, attempt)
        };
        let new = history.get(from..).unwrap_or_default();
        let (asked, answered) = match attempt {
            Attempt::First => new.split_at(sent(new)),
            Attempt::Again => (&[][..], new),
        };
        self.adding(history, asked.to_vec(), compactions, answered.to_vec())
    }

    /// Where the new messages begin in a history that a summary shortened.
    fn after_a_summary(
        &self,
        history: &[Message],
        meanwhile: &[Message],
        attempt: Attempt,
    ) -> usize {
        let asked_last = |is_asked: fn(&Message) -> bool| {
            let mut meanwhile = meanwhile.iter().rev().peekable();
            history
                .iter()
                .rposition(|held| is_asked(held) && meanwhile.next_if_eq(&held).is_none())
        };
        let asked = asked_last(note::is_question)
            .or_else(|| asked_last(|held| held.role == MessageRole::User))
            .unwrap_or(history.len());
        if attempt == Attempt::First {
            return asked;
        }
        // Tool work of an earlier try can still stand after the message, and
        // what the person said during it. It was saved with that try. A
        // result is known by its call, because its text can have been
        // shortened since.
        let earlier = history.iter().rposition(|message| {
            let call = &message.tool_call_id;
            (call.is_some() && *call == self.last_call)
                || (message.role == MessageRole::User
                    && self.last_said.as_ref() == Some(&message.content))
        });
        (earlier.unwrap_or(asked).max(asked) + 1).min(history.len())
    }
}

/// How many of the messages a turn added were sent to the model: the
/// question, with the notes that went ahead of it, and what an answer that
/// broke off had written.
fn sent(new: &[Message]) -> usize {
    let question = new.iter().position(note::is_question);
    question.map_or(new.len().min(1), |question| question + 1)
}

/// What a turn added to a conversation, for the store.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Added {
    /// What was sent: the message, and before it what the model was told
    /// with it. Empty for a message that was sent again.
    pub asked: Vec<Message>,
    /// The summaries the turn made of older messages.
    pub compactions: Vec<CompactionRecord>,
    /// What came back: the turn's tool work and its answer.
    pub answered: Vec<Message>,
    /// How many rows the store holds before it, when that is known.
    starting_at: Option<usize>,
    /// How far the conversation is saved once this is.
    after: Saved,
}

impl Added {
    /// Whether the turn left nothing to save, as one that was stopped
    /// before the conversation had taken the message.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.asked.is_empty() && self.answered.is_empty()
    }

    /// The whole turn, where this is what it had [`begun`](Saved::begun)
    /// with. What went ahead of the question is in it also when a summary
    /// has taken it up since: the summary's place in the store is counted
    /// from it.
    pub(super) fn and_since(
        self,
        history: &[Message],
        meanwhile: &[Message],
        attempt: Attempt,
        compactions: &[CompactionRecord],
    ) -> Self {
        let begun = &self.after;
        let since = begun.since_it_began(history, meanwhile, attempt, compactions);
        Self {
            asked: self.asked,
            starting_at: self.starting_at,
            ..since
        }
    }

    /// How many message rows saving it adds.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.asked.len() + self.compactions.len() + self.answered.len()
    }

    /// How many of the messages in [`answered`](Self::answered) are the
    /// person's: what they said while the model worked. Each reads like a
    /// question there, and has its answer in the turn it is part of.
    #[must_use]
    pub fn said_meanwhile(&self) -> usize {
        self.answered
            .iter()
            .filter(|message| note::is_question(message))
            .count()
    }

    /// The same with every secret in `secrets` taken out of all of it: what
    /// the person sent, the summaries, and what came back.
    ///
    /// It makes no difference whether the turn used a tool. The note of a
    /// command the person ran can hold a key, and a model can repeat one.
    #[must_use]
    pub fn cleaned(mut self, secrets: &Secrets) -> Self {
        for message in self.asked.iter_mut().chain(&mut self.answered) {
            *message = secrets.clean(message);
        }
        for record in &mut self.compactions {
            if let Some(summary) = secrets.taken_out_of(&record.summary) {
                record.summary = summary;
            }
        }
        self
    }

    /// How far the conversation is saved once this is. Take it only when
    /// the store says so: what was not saved is then part of the next turn.
    #[must_use]
    pub fn once_saved(&self) -> Saved {
        self.after.clone()
    }

    /// The turn as the store takes it, whole or not at all.
    #[must_use]
    pub fn into_session_turn(
        self,
        session: impl Into<String>,
        conversation: ConversationId,
    ) -> SessionTurn {
        let turn = SessionTurn::new(session, conversation, self.asked, self.answered)
            .with_compactions(self.compactions);
        match self.starting_at {
            Some(rows) => turn.starting_at(rows),
            None => turn,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{summary_message, CompactionOutcome};
    use crate::messages::ToolCall;
    use serde_json::json;

    const KEY: &str = "sk-made-up-0123456789abcdef";

    fn round(id: &str, printed: &str) -> [Message; 2] {
        let call = ToolCall {
            id: id.to_string(),
            name: "bash".to_string(),
            arguments: json!({ "command": printed }),
        };
        [
            Message::assistant_with_tools("", vec![call]),
            Message::tool(id, printed),
        ]
    }

    fn summary(text: &str) -> CompactionRecord {
        CompactionRecord {
            summary: text.to_string(),
            outcome: CompactionOutcome {
                messages_before: 4,
                messages_after: 3,
                tokens_before: 40,
                tokens_after: 20,
                messages_elided: 2,
            },
            elided_prefix_len: 2,
        }
    }

    #[test]
    fn a_turn_adds_its_message_its_tool_work_and_its_answer() {
        let mut history = vec![Message::user("one"), Message::assistant("First.")];
        let saved = Saved::all_of(&history).at(5);
        history.push(Message::user("two"));
        history.extend(round("call_1", "ls"));
        history.push(Message::assistant("Second."));

        let added = saved.added(&history, &[], Attempt::First, &[]);

        assert_eq!(added.asked, history[2..3]);
        assert_eq!(added.answered, history[3..]);
        assert_eq!(added.once_saved(), Saved::all_of(&history).at(9));
        let turn = added.into_session_turn("main", ConversationId::new());
        assert_eq!(turn.position, Some(5));
        assert_eq!(turn.rows(), 4);
    }

    #[test]
    fn a_turn_that_left_nothing_moves_nothing() {
        let history = [Message::user("one"), Message::assistant("First.")];
        let saved = Saved::all_of(&history).at(2);

        let added = saved.added(&history, &[], Attempt::First, &[]);

        assert!(added.is_empty());
        assert_eq!(added.once_saved(), saved);
    }

    #[test]
    fn a_message_sent_again_is_not_saved_a_second_time() {
        let mut history = vec![Message::user("one")];
        history.extend(round("call_1", "ls"));
        let saved = Saved::all_of(&history).at(3);
        assert!(saved.awaits_answer(&history, &[], &Message::user("one")));
        assert!(!saved.awaits_answer(&history, &[], &Message::user("two")));
        assert!(!Saved::default().awaits_answer(&history, &[], &Message::user("one")));

        history.push(Message::assistant("First."));
        assert!(!Saved::all_of(&history).awaits_answer(&history, &[], &Message::user("one")));
        let added = saved.added(&history, &[], Attempt::Again, &[]);

        assert!(added.asked.is_empty());
        assert_eq!(added.answered, history[3..]);
        assert_eq!(added.once_saved(), Saved::all_of(&history).at(4));
    }

    #[test]
    fn after_a_summary_the_turn_begins_at_what_was_asked_last() {
        let mut before = vec![Message::user("one"), Message::assistant("ok")];
        before.extend([Message::user("two"), Message::assistant("ok")]);
        let saved = Saved::all_of(&before).at(4);
        let mut history = vec![summary_message("They said one and two.")];
        history.push(Message::user("three"));
        history.extend(round("call_9", "ls"));
        history.push(Message::assistant("ok"));

        let added = saved.added(&history, &[], Attempt::First, &[summary("s")]);

        assert_eq!(added.asked, [Message::user("three")]);
        assert_eq!(added.answered, history[2..]);
        // The summary is a row of its own.
        assert_eq!(added.once_saved(), Saved::all_of(&history).at(9));
    }

    #[test]
    fn what_went_ahead_of_a_question_is_saved_also_when_a_summary_takes_it_up() {
        let before = [Message::user("one"), Message::assistant("Once upon")];
        let saved = Saved::all_of(&before[..1]).at(1);
        let mut history = before.to_vec();
        history.push(Message::user(crate::memory::note::wrap("It was stopped.")));
        history.push(Message::user("two"));
        let begun = saved.begun(&history);
        assert_eq!(begun.asked, history[1..]);

        // The person says the question once more while the model works.
        let meanwhile = [Message::user("two")];
        let mut after = vec![summary_message("They said one."), Message::user("two")];
        after.extend(round("call_1", "ls"));
        after.push(Message::user("two"));
        after.push(Message::assistant("ok"));
        let added = begun.and_since(&after, &meanwhile, Attempt::First, &[summary("s")]);

        assert_eq!(added.asked, history[1..]);
        assert_eq!(added.answered, after[2..]);
        // Three messages, the summary and four more behind the first one.
        assert_eq!(added.once_saved(), Saved::all_of(&after).at(9));
        let turn = added.into_session_turn("main", ConversationId::new());
        assert_eq!(turn.position, Some(1));
    }

    #[test]
    fn a_summary_during_another_try_does_not_save_the_earlier_tool_work_twice() {
        let mut before = vec![Message::user("one"), Message::assistant("First.")];
        before.push(Message::user("two"));
        before.extend(round("call_1", "ls"));
        let saved = Saved::all_of(&before);

        let mut history = vec![summary_message("They said one."), Message::user("two")];
        let [call, _] = round("call_1", "ls");
        history.push(call);
        // Its text was shortened by the turn that made the summary.
        history.push(Message::tool("call_1", "[left out]"));
        history.extend(round("call_2", "pwd"));
        history.push(Message::assistant("Second."));
        let added = saved.added(&history, &[], Attempt::Again, &[summary("s")]);
        assert!(added.asked.is_empty());
        assert_eq!(added.answered, history[4..]);

        // The summary can have taken that work into itself as well.
        history.drain(2..4);
        let added = saved.added(&history, &[], Attempt::Again, &[summary("s")]);
        assert_eq!(added.answered, history[2..]);
    }

    #[test]
    fn what_the_person_added_meanwhile_is_not_taken_for_the_question() {
        let mut history = vec![Message::user("one")];
        history.extend(round("call_1", "ls"));
        history.push(Message::user("use tabs"));
        let meanwhile = [Message::user("use tabs")];
        let saved = Saved::all_of(&history);
        assert!(saved.awaits_answer(&history, &meanwhile, &Message::user("one")));

        // The next try makes a summary. What was added stays beside it.
        let mut history = vec![summary_message("They ran ls."), Message::user("one")];
        history.push(Message::user("use tabs"));
        history.push(Message::user("and say why"));
        history.push(Message::assistant("Done."));
        let meanwhile = [Message::user("use tabs"), Message::user("and say why")];

        let again = saved.added(&history, &meanwhile, Attempt::Again, &[summary("s")]);
        assert_eq!(again.answered, history[3..]);
        let first = saved.added(&history, &meanwhile, Attempt::First, &[summary("s")]);
        assert_eq!(first.asked, [Message::user("one")]);
        assert_eq!(first.answered, history[2..]);
        assert_eq!((again.said_meanwhile(), first.said_meanwhile()), (1, 2));
    }

    #[test]
    fn a_cleared_conversation_starts_over_where_the_store_stands() {
        let history = [Message::user("one"), Message::assistant("First.")];
        let saved = Saved::all_of(&history).at(2).cleared();
        let history = [Message::user("two"), Message::assistant("Second.")];

        let added = saved.added(&history, &[], Attempt::First, &[]);

        assert_eq!(added.asked, [Message::user("two")]);
        assert_eq!(added.once_saved(), Saved::all_of(&history).at(4));
    }

    #[test]
    fn a_secret_is_taken_out_of_everything_a_turn_added() {
        let mut history = vec![Message::user(format!("is {KEY} mine?"))];
        history.extend(round("call_1", &format!("echo {KEY}")));
        history.push(Message::assistant(format!("It is {KEY}.")));
        let added = Saved::default().added(
            &history,
            &[],
            Attempt::First,
            &[summary(&format!("They set {KEY}."))],
        );

        let cleaned = added.clone().cleaned(&Secrets::new([KEY]));

        let written = serde_json::to_string(&(
            &cleaned.asked,
            &cleaned.compactions[0].summary,
            &cleaned.answered,
        ))
        .expect("serializes");
        assert!(!written.contains(KEY), "{written}");
        assert_eq!(written.matches("[redacted]").count(), 5);
        assert_eq!(cleaned.answered[1].tool_call_id.as_deref(), Some("call_1"));
        // Nothing else changes, and where it ends does not either.
        assert_eq!(cleaned.once_saved(), added.once_saved());
        assert_eq!(added.clone().cleaned(&Secrets::default()), added);
    }
}
