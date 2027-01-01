//! Going back through the messages the person sent earlier.

use crate::session::row::{AskedBy, Row, What};
use crate::shell::MARK;

/// Where the person is among their earlier messages.
///
/// It is the way through the list a shell has behind its Up key: the
/// message before, the one before that, and with Down the way back to what
/// was being written. Whoever has the text box asks for the next text, and
/// says when the person changed what stands in it. The list is theirs, the
/// oldest first: see [`sent_list`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Recall {
    /// The message that stands in the box, by its place from the oldest,
    /// and what was being written before the first of them came back.
    shown: Option<(usize, String)>,
}

impl Recall {
    /// The message before the one that stands in the box, and from a box
    /// with something new in it the last one. `None` at the oldest.
    ///
    /// `written` is what is in the box now. It comes back at the end of
    /// the way down.
    pub fn older<'a, T: AsRef<str>>(&mut self, sent: &'a [T], written: &str) -> Option<&'a str> {
        let at = self.shown.as_ref().map_or(sent.len(), |(at, _)| *at);
        let before = at.checked_sub(1)?;
        let text = sent.get(before)?;
        let draft = self
            .shown
            .take()
            .map_or_else(|| written.to_owned(), |(_, draft)| draft);
        self.shown = Some((before, draft));
        Some(text.as_ref())
    }

    /// The message after the one that stands in the box, and after the
    /// last one what was being written. `None` when none of the earlier
    /// ones stands there.
    pub fn newer<T: AsRef<str>>(&mut self, sent: &[T]) -> Option<String> {
        let (at, draft) = self.shown.take()?;
        let after = at + 1;
        let Some(text) = sent.get(after) else {
            return Some(draft);
        };
        self.shown = Some((after, draft));
        Some(text.as_ref().to_owned())
    }

    /// The person changed what stands in the box, or sent it: it is
    /// something new now.
    pub fn forget(&mut self) {
        self.shown = None;
    }
}

/// Messages in the order they were sent, as the list to go back through:
/// one that was sent several times in a row is there once.
#[must_use]
pub fn sent_list<T: AsRef<str>>(sent: impl IntoIterator<Item = T>) -> Vec<T> {
    let mut list = Vec::new();
    for text in sent {
        add_sent(&mut list, text);
    }
    list
}

/// What the person sent in the rows of a chat, the oldest first, the way
/// they would type it: their questions, the commands they ran, with the
/// [mark](crate::shell::MARK) in front, and what they added while the model
/// worked. One that is only an image has nothing to type.
#[must_use]
pub fn sent_in(rows: &[Row]) -> Vec<String> {
    let sent = rows.iter().flat_map(|row| match &row.what {
        What::Question(question) if question.by == AskedBy::ThePerson => {
            vec![question.text.to_string()]
        }
        What::Command(command) => vec![format!("{MARK}{}", command.command)],
        What::Answer(answer) => {
            let added = answer.added.iter();
            added.map(|added| added.said.text.to_string()).collect()
        }
        // The rest was not typed by anybody, such as what a check said.
        What::Question(_)
        | What::MemoryChanged(_)
        | What::SkillsChanged(_)
        | What::Reported(_)
        | What::Noted(_) => Vec::new(),
    });
    sent.filter(|text| !text.trim().is_empty()).collect()
}

/// Adds the message that was sent last to such a list, unless it is the
/// one before it once more.
pub fn add_sent<T: AsRef<str>>(list: &mut Vec<T>, text: T) {
    if list.last().map(T::as_ref) != Some(text.as_ref()) {
        list.push(text);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projects::work::SENT_BACK;
    use crate::session::row::{Added, Answer, Command, Question};
    use crate::shell::{Ending, RanCommand};
    use std::sync::Arc;

    fn sent(texts: &[&str]) -> Vec<String> {
        sent_list(texts.iter().map(ToString::to_string))
    }

    #[test]
    fn the_way_up_and_back_down_ends_at_the_draft() {
        let sent = sent(&["one", "two"]);
        let mut recall = Recall::default();

        assert_eq!(recall.older(&sent, "a draft"), Some("two"));
        assert_eq!(recall.older(&sent, "two"), Some("one"));
        assert_eq!(recall.older(&sent, "one"), None);
        assert_eq!(recall.newer(&sent).as_deref(), Some("two"));
        assert_eq!(recall.newer(&sent).as_deref(), Some("a draft"));
        assert_eq!(recall.newer(&sent), None);
    }

    #[test]
    fn a_message_that_was_changed_is_a_new_draft() {
        let sent = sent(&["one", "two"]);
        let mut recall = Recall::default();
        recall.older(&sent, "");
        recall.older(&sent, "two");
        recall.forget();

        assert_eq!(recall.newer(&sent), None);
        assert_eq!(recall.older(&sent, "one more"), Some("two"));
        assert_eq!(recall.newer(&sent).as_deref(), Some("one more"));
    }

    #[test]
    fn a_message_sent_meanwhile_comes_after_the_one_shown() {
        let before = sent(&["one", "two"]);
        let mut recall = Recall::default();
        recall.older(&before, "");
        let after = sent(&["one", "two", "three"]);

        assert_eq!(recall.newer(&after).as_deref(), Some("three"));
    }

    #[test]
    fn nothing_was_sent_yet() {
        let mut recall = Recall::default();

        assert_eq!(recall.older::<String>(&[], "a draft"), None);
        assert_eq!(recall.newer::<String>(&[]), None);
    }

    #[test]
    fn the_same_message_in_a_row_is_there_once() {
        let all = sent(&["ls", "ls", "pwd", "ls"]);
        let all: Vec<&str> = all.iter().map(String::as_str).collect();

        assert_eq!(all, ["ls", "pwd", "ls"]);
    }

    #[test]
    fn what_was_sent_in_a_chat_reads_as_it_was_typed() {
        let question = |text: &str| Row::new(What::Question(Question::new(text)));
        let ran = RanCommand {
            command: "cargo test".to_string(),
            printed: String::new(),
            ending: Some(Ending::Exited(Some(0))),
        };
        let mut answer = Answer::complete("done");
        answer.added = Arc::from([Added::new(Question::new("no tabs"), 0)]);
        let rows = [
            question("build it"),
            Row::new(What::Answer(Arc::new(answer))),
            Row::new(What::Command(Command::from(&ran))),
            // Only a picture.
            question(" "),
            Row::new(What::Noted(Arc::from("a note"))),
            Row::new(What::Question(Question::of_their_check(
                SENT_BACK.to_string(),
            ))),
        ];
        assert_eq!(sent_in(&rows), ["build it", "no tabs", "!cargo test"]);
    }
}
