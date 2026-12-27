//! What an open chat still has to save.
//!
//! A turn that is over is worked out against the conversation once, when it
//! ends, and stays here until the store has it. Each entry knows the place
//! it takes behind the ones before it, so any number of them can wait, and
//! none is stored twice.

use super::note::{self, Note};
use super::row::{Row, RowId, What};
use super::turn::{Added, Attempt, Saved};
use crate::memory::{
    CompactionRecord, PersistenceErrorKind, SaveSessionTurn, SessionTurnSaved, TurnNote,
};
use crate::messages::Message;
use crate::secrets::{SecretSource, Secrets};
use crate::types::{ConversationId, TurnId};
use acton_reactive::prelude::{ActorHandle, ActorHandleInterface, AskError};
use std::collections::VecDeque;
use std::sync::Arc;

/// What a chat has saved, and what it has not. See the
/// [module documentation](self).
#[derive(Clone, Debug, Default)]
pub(super) struct Ledger {
    /// How far the conversation is saved once every entry is.
    saved: Saved,
    /// How many questions the store holds once every entry is saved. What
    /// the person added to a running turn counts as one.
    questions: usize,
    /// The number of the question that was put to the model last.
    last: Option<usize>,
    /// How the turn that runs was asked.
    attempt: Option<Attempt>,
    /// What the turn that runs added to the conversation when it began.
    begun: Option<Added>,
    entries: VecDeque<Entry>,
}

/// What one turn or command left.
#[derive(Clone, Debug)]
pub(super) struct Entry {
    row: RowId,
    added: Added,
    /// The turn's note, with the number of its question.
    note: Option<(TurnId, usize, Note)>,
    /// Whether the store was asked to keep it and has not said no. It may
    /// have it then, also when nobody heard the answer.
    sent: bool,
}

/// What a turn that is over added, before its row is known.
pub(super) struct Left {
    added: Added,
    /// The number of the question it is about. `None` when the
    /// conversation never took the question.
    question: Option<usize>,
}

impl Left {
    /// The messages that came back.
    pub(super) fn answered(&self) -> &[Message] {
        &self.added.answered
    }
}

/// What the store has of a row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Held {
    Turn(TurnId),
    /// Only something the conversation was told, as of a command.
    Note,
}

impl Ledger {
    /// A chat of which everything is saved, and which reads like these rows.
    pub(super) fn new(saved: Saved, rows: &[Row]) -> Self {
        let mut ledger = Self {
            saved,
            ..Self::default()
        };
        for row in rows {
            match &row.what {
                What::Question(_) => {
                    ledger.last = Some(ledger.questions);
                    ledger.questions += 1;
                }
                What::Answer(answer) => ledger.questions += answer.added.len(),
                _ => {}
            }
        }
        ledger
    }

    /// A question is about to be put to the model. Returns whether it takes
    /// the place of the one that stands unanswered at the end of `history`.
    /// `meanwhile` is what was added to that one's earlier tries.
    pub(super) fn asks(
        &mut self,
        history: &[Message],
        meanwhile: &[Message],
        question: &Message,
        again: bool,
    ) -> bool {
        let again = again && self.saved.awaits_answer(history, meanwhile, question);
        self.begun = None;
        self.attempt = Some(if again {
            Attempt::Again
        } else {
            Attempt::First
        });
        again
    }

    /// Where in the history the turn that runs adds its question, after what
    /// it was told with it. `None` for a question that stood there before.
    pub(super) fn begins_at(&self) -> Option<usize> {
        (self.attempt == Some(Attempt::First)).then(|| self.saved.messages())
    }

    /// The conversation has the question of the turn that runs: last in
    /// `history` or, for another try, where it stood.
    pub(super) fn has_begun(&mut self, history: &[Message]) {
        self.begun = Some(self.saved.begun(history));
    }

    /// The turn is over and has joined `history`, with what the person said
    /// `meanwhile`.
    pub(super) fn turn_over(
        &mut self,
        history: &[Message],
        meanwhile: &[Message],
        compactions: &[CompactionRecord],
    ) -> Left {
        let attempt = self.attempt.take().unwrap_or(Attempt::First);
        let added = match self.begun.take() {
            Some(begun) => begun.and_since(history, meanwhile, attempt, compactions),
            None => self.saved.added(history, meanwhile, attempt, compactions),
        };
        self.saved = added.once_saved();
        let question = match attempt {
            Attempt::Again => self.last,
            Attempt::First => added
                .asked
                .iter()
                .any(note::is_question)
                .then_some(self.questions),
        };
        if attempt == Attempt::First && question.is_some() {
            self.last = question;
            self.questions += 1;
        }
        self.questions += added.said_meanwhile();
        Left { added, question }
    }

    /// Has what the turn left saved as `row`, with this note.
    pub(super) fn keep_turn(&mut self, row: RowId, turn: TurnId, left: Left, note: Note) {
        self.entries.push_back(Entry {
            row,
            added: left.added,
            note: left.question.map(|question| (turn, question, note)),
            sent: false,
        });
    }

    /// Has a note saved as `row`, as the one about a command: whatever
    /// `history` holds that is new.
    pub(super) fn keep_note(&mut self, row: RowId, history: &[Message]) {
        let added = self.saved.added(history, &[], Attempt::First, &[]);
        self.saved = added.once_saved();
        self.entries.push_back(Entry {
            row,
            added,
            note: None,
            sent: false,
        });
    }

    /// The conversation begins again. What the store holds stays there, and
    /// so does the count of its questions.
    pub(super) fn cleared(&mut self) {
        self.saved = self.saved.cleared();
    }

    /// The store is about to be asked to keep this. What is returned knows
    /// whether it was asked before.
    pub(super) fn sends(&mut self, row: &RowId) -> Option<Entry> {
        let entry = self.entries.iter_mut().find(|entry| entry.row == *row)?;
        let as_it_was = entry.clone();
        entry.sent = true;
        Some(as_it_was)
    }

    /// The store has it. Returns what that is, unless there was nothing to
    /// keep.
    pub(super) fn is_saved(&mut self, row: &RowId) -> Option<Held> {
        let place = self.entries.iter().position(|entry| entry.row == *row)?;
        let entry = self.entries.remove(place)?;
        match entry.note {
            Some((turn, ..)) => Some(Held::Turn(turn)),
            None => (!entry.added.is_empty()).then_some(Held::Note),
        }
    }

    /// The store said no.
    pub(super) fn is_refused(&mut self, row: &RowId) {
        let entry = self.entries.iter_mut().find(|entry| entry.row == *row);
        if let Some(entry) = entry {
            entry.sent = false;
        }
    }
}

/// Whether the question of a turn is not in `history`, where what the turn
/// adds begins at `begins_at`. What the model is told with it goes ahead of
/// it, and can be there alone.
pub(super) fn is_missing(begins_at: Option<usize>, history: &[Message]) -> bool {
    let added = begins_at.and_then(|begins_at| history.get(begins_at..));
    added.is_some_and(|added| !added.iter().any(note::is_question))
}

/// Where a chat is saved.
#[derive(Clone, Debug)]
pub(super) struct Place {
    pub(super) store: ActorHandle,
    pub(super) session: String,
    pub(super) conversation: ConversationId,
    pub(super) secrets: SecretSource,
}

/// Why something was not saved.
#[derive(Clone, Debug)]
pub(super) enum NotKept {
    /// The store said no.
    Refused(Arc<str>),
    /// The store did not answer in time. It may still save it.
    Unanswered(Arc<str>),
}

impl Entry {
    /// Asks the store to keep it, whole or not at all, with every secret
    /// taken out of it.
    pub(super) async fn save(self, place: Place) -> Result<(), NotKept> {
        if self.added.is_empty() && self.note.is_none() {
            return Ok(());
        }
        let secrets = place.secrets.now().await;
        let note = self.note.as_ref().and_then(|kept| written(kept, &secrets));
        let mut turn = self
            .added
            .cleaned(&secrets)
            .into_session_turn(place.session, place.conversation);
        turn.note = note;
        let rows = turn.rows();
        let answer = place
            .store
            .ask_with_timeout(SaveSessionTurn { turn }, super::open::STORE_REPLY)
            .await;
        settled(answer, rows, self.sent)
    }
}

/// A turn's note as the store takes it, with no secret in it and no longer
/// than a note may be.
fn written((turn, question, note): &(TurnId, usize, Note), secrets: &Secrets) -> Option<TurnNote> {
    note.clone()
        .cleaned(&|text| secrets.taken_out_of(text))
        .clipped()
        .for_turn(turn.clone(), *question)
}

/// What became of a save of `rows` messages.
///
/// One that got no answer may have been written all the same. The store then
/// refuses the second copy: it holds as many messages more as the turn has,
/// or, for a turn that only has a note, that note.
fn settled(
    answer: Result<SessionTurnSaved, AskError>,
    rows: usize,
    sent_before: bool,
) -> Result<(), NotKept> {
    let error = match answer {
        Ok(SessionTurnSaved { result: Ok(_) }) => return Ok(()),
        Ok(SessionTurnSaved { result: Err(error) }) => error,
        Err(error) => return Err(NotKept::Unanswered(error.to_string().into())),
    };
    let stands = match error.kind() {
        PersistenceErrorKind::TurnOutOfPlace { expected, found } => *found == expected + rows,
        // The store keeps one note for a turn, and says so with the name of
        // the table that holds it.
        PersistenceErrorKind::QueryFailed { message, .. } => {
            rows == 0 && message.contains("turn_notes")
        }
        _ => false,
    };
    if sent_before && stands {
        return Ok(());
    }
    Err(NotKept::Refused(error.to_string().into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::PersistenceError;
    use crate::session::row::Question;

    fn asked_and_answered(history: &mut Vec<Message>, asked: &str, answer: &str) {
        history.push(Message::user(asked));
        history.push(Message::assistant(answer));
    }

    fn turn_over(ledger: &mut Ledger, history: &[Message]) -> (RowId, Option<usize>) {
        let left = ledger.turn_over(history, &[], &[]);
        let (row, question) = (RowId::new(), left.question);
        let note = Note::ended(note::Ending::Complete);
        ledger.keep_turn(row.clone(), TurnId::new(), left, note);
        (row, question)
    }

    fn questions(count: usize) -> Vec<Row> {
        let row = || Row::new(What::Question(Question::new("asked before")));
        std::iter::repeat_with(row).take(count).collect()
    }

    #[test]
    fn a_question_is_missing_until_it_is_there_itself() {
        let mut history = Vec::new();
        asked_and_answered(&mut history, "one", "1");
        let mut ledger = Ledger::new(Saved::all_of(&history), &questions(1));
        let asked = Message::user("two");
        assert!(!ledger.asks(&history, &[], &asked, false));
        let begins_at = ledger.begins_at();
        assert!(is_missing(begins_at, &history));

        // The model was told something, and the question did not follow.
        let news = crate::memory::note::wrap("a fact is new");
        history.push(Message::user(news));
        assert!(is_missing(begins_at, &history));
        history.push(asked.clone());
        assert!(!is_missing(begins_at, &history));

        // Both are the question's, and it is found again where it stands.
        let (_, question) = turn_over(&mut ledger, &history);
        assert_eq!(question, Some(1));
        assert_eq!(ledger.entries[0].added.asked.len(), 2);
        assert!(ledger.asks(&history, &[], &asked, true));
        assert!(!is_missing(ledger.begins_at(), &history));
    }

    #[test]
    fn turns_that_wait_each_know_their_place() {
        let mut history = Vec::new();
        let mut ledger = Ledger::new(Saved::all_of(&history).at(4), &questions(2));

        assert!(!ledger.asks(&history, &[], &Message::user("one"), false));
        asked_and_answered(&mut history, "one", "First.");
        let (first, question) = turn_over(&mut ledger, &history);
        assert_eq!(question, Some(2));
        ledger.asks(&history, &[], &Message::user("two"), false);
        asked_and_answered(&mut history, "two", "Second.");
        let (second, question) = turn_over(&mut ledger, &history);
        assert_eq!(question, Some(3));

        let position = |ledger: &Ledger, row: &RowId| {
            let entry = ledger.entries.iter().find(|entry| entry.row == *row);
            let added = entry.expect("it waits").added.clone();
            added
                .into_session_turn("main", ConversationId::new())
                .position
        };
        assert_eq!(position(&ledger, &first), Some(4));
        assert_eq!(position(&ledger, &second), Some(6));
        assert!(ledger.is_saved(&first).is_some());
        assert!(ledger.sends(&first).is_none());

        // Each time it is sent, it knows whether it was before.
        let sent = |ledger: &mut Ledger| ledger.sends(&second).expect("it waits").sent;
        assert!(!sent(&mut ledger));
        assert!(sent(&mut ledger));
        ledger.is_refused(&second);
        assert!(!sent(&mut ledger));
    }

    #[test]
    fn another_try_is_about_the_same_question() {
        let mut history = vec![Message::user("one")];
        let mut ledger = Ledger::new(Saved::default().at(0), &[]);
        ledger.asks(&[], &[], &history[0], false);
        assert_eq!(turn_over(&mut ledger, &history).1, Some(0));

        assert!(ledger.asks(&history, &[], &Message::user("one"), true));
        history.push(Message::assistant("First."));
        let left = ledger.turn_over(&history, &[], &[]);

        assert_eq!(left.question, Some(0));
        assert!(left.added.asked.is_empty());
        assert_eq!(left.answered(), &history[1..]);
    }

    #[test]
    fn a_question_the_conversation_never_took_has_no_note() {
        let mut ledger = Ledger::new(Saved::default().at(0), &questions(3));
        ledger.asks(&[], &[], &Message::user("one"), false);
        assert_eq!(turn_over(&mut ledger, &[]).1, None);
    }

    #[test]
    fn a_command_is_no_question() {
        let mut history = vec![Message::user(crate::memory::note::wrap("$ ls"))];
        let mut ledger = Ledger::new(Saved::default().at(0), &[]);
        let row = RowId::new();
        ledger.keep_note(row.clone(), &history);
        assert_eq!(ledger.is_saved(&row), Some(Held::Note));
        // One the conversation was told nothing of leaves nothing to keep.
        ledger.keep_note(row.clone(), &history);
        assert_eq!(ledger.is_saved(&row), None);
        ledger.asks(&history, &[], &Message::user("one"), false);
        asked_and_answered(&mut history, "one", "First.");
        assert_eq!(turn_over(&mut ledger, &history).1, Some(0));
    }

    #[test]
    fn a_second_copy_that_the_store_has_is_saved() {
        let refused = |kind| {
            let result = Err(PersistenceError::new(kind));
            Ok(SessionTurnSaved { result })
        };
        let out_of_place = |found| PersistenceErrorKind::TurnOutOfPlace { expected: 4, found };

        assert!(settled(refused(out_of_place(6)), 2, true).is_ok());
        assert!(settled(refused(out_of_place(6)), 2, false).is_err());
        assert!(settled(refused(out_of_place(7)), 2, true).is_err());
        assert!(settled(refused(out_of_place(9)), 0, true).is_err());
    }

    #[test]
    fn what_was_added_meanwhile_counts_and_another_try_keeps_the_first_number() {
        let mut history = vec![Message::user("one"), Message::user("use tabs")];
        let meanwhile = [history[1].clone()];
        let mut ledger = Ledger::new(Saved::default().at(0), &[]);
        ledger.asks(&[], &[], &history[0], false);
        let left = ledger.turn_over(&history, &meanwhile, &[]);
        assert_eq!((left.question, left.added.said_meanwhile()), (Some(0), 1));

        assert!(ledger.asks(&history, &meanwhile, &Message::user("one"), true));
        history.push(Message::assistant("Done."));
        assert_eq!(
            ledger.turn_over(&history, &meanwhile, &[]).question,
            Some(0)
        );

        ledger.asks(&history, &[], &Message::user("two"), false);
        asked_and_answered(&mut history, "two", "Second.");
        assert_eq!(turn_over(&mut ledger, &history).1, Some(2));
    }
}
