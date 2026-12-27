//! What a chat's next message brings along about an answer that broke off.
//!
//! A turn that did not finish leaves its question in the conversation, with
//! the tool work it did and nothing of what it wrote. Another try starts from
//! there. A new message does not: the model would find two questions and
//! answer both. So the text it had written goes ahead of the new message, as
//! the answer it was, and a note that says why it ends there.

use super::note::{self, Ending};
use super::row::{Row, What};
use crate::memory::note::{read, BrokeOff, Noted};
use crate::messages::{Message, MessageRole};

/// An answer that broke off, which the model does not know of yet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Unfinished {
    /// Why.
    pub(crate) cause: BrokeOff,
    /// What it had written that is not in the conversation. `None` when that
    /// is nothing.
    pub(crate) wrote: Option<String>,
    /// Whether it had called tools, which the conversation knows of.
    works: bool,
}

impl Unfinished {
    /// The answer at the end of a chat that shows `rows` and whose
    /// conversation holds `history`. `None` when it finished, and when the
    /// model was told before.
    pub(crate) fn of(rows: &[Row], history: &[Message]) -> Option<Self> {
        let answer = rows.iter().rev().find_map(|row| match &row.what {
            What::Answer(answer) => Some(answer),
            _ => None,
        })?;
        let wrote_any = !answer.text.trim().is_empty();
        let cause = match answer.ending {
            Ending::Stopped => BrokeOff::Stopped,
            Ending::Left => BrokeOff::Left,
            Ending::Failed if wrote_any => BrokeOff::Failed,
            _ => return None,
        };
        let asked = history.iter().rposition(note::is_question)?;
        let since = history.get(asked..).unwrap_or_default();
        if since.iter().any(is_told) {
            return None;
        }
        // A round that called tools is there with the words it began with.
        let works = since
            .iter()
            .any(|message| message.role == MessageRole::Tool);
        let from = answer.tools.last().map_or(0, |tool| tool.at);
        let from = if works { from } else { 0 };
        let wrote = answer.text.get(from..).unwrap_or_default().trim();
        Some(Self {
            cause,
            wrote: (!wrote.is_empty()).then(|| wrote.to_string()),
            works,
        })
    }

    /// The note that goes with it.
    pub(crate) fn note(&self) -> String {
        self.cause.told(self.works || self.wrote.is_some())
    }
}

fn is_told(message: &Message) -> bool {
    let is_told = |noted: &Noted| matches!(noted, Noted::BrokeOff(_));
    read(message).is_some_and(|said| said.notes.iter().any(is_told))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::note::wrap;
    use crate::messages::ToolCall;
    use crate::session::note::{Consent, Tool};
    use crate::session::row::{Answer, Question};
    use serde_json::json;

    fn chat(text: &str, ending: Ending, tools: Vec<Tool>) -> [Row; 2] {
        let mut answer = Answer::complete(text);
        answer.ending = ending;
        answer.tools = tools.into();
        [
            Row::new(What::Question(Question::new("a story"))),
            Row::new(What::Answer(answer.into())),
        ]
    }

    fn unfinished(cause: BrokeOff, wrote: Option<&str>) -> Option<Unfinished> {
        let wrote = wrote.map(str::to_string);
        Some(Unfinished {
            cause,
            wrote,
            works: false,
        })
    }

    #[test]
    fn a_stopped_answer_is_told_whole_and_once() {
        let mut history = vec![Message::user("a story")];
        let rows = chat("Once upon ", Ending::Stopped, Vec::new());
        let expected = unfinished(BrokeOff::Stopped, Some("Once upon"));
        assert_eq!(Unfinished::of(&rows, &history), expected);

        // A command since changes nothing.
        history.push(Message::user(wrap("$ ls")));
        assert_eq!(Unfinished::of(&rows, &history), expected);
        history.push(Message::assistant("Once upon"));
        history.push(Message::user(wrap(&BrokeOff::Stopped.told(true))));
        assert_eq!(Unfinished::of(&rows, &history), None);
    }

    #[test]
    fn a_stop_before_the_first_word_is_told_and_such_a_failure_is_not() {
        let history = [Message::user("a story")];
        let of = |ending| Unfinished::of(&chat(" ", ending, Vec::new()), &history);
        assert_eq!(of(Ending::Stopped), unfinished(BrokeOff::Stopped, None));
        assert_eq!(of(Ending::Left), unfinished(BrokeOff::Left, None));
        for ending in [Ending::Failed, Ending::Unanswered, Ending::Complete] {
            assert_eq!(of(ending), None);
        }
        let failed = chat("Once", Ending::Failed, Vec::new());
        let failed = Unfinished::of(&failed, &history);
        assert_eq!(failed, unfinished(BrokeOff::Failed, Some("Once")));
    }

    #[test]
    fn what_stands_beside_the_calls_is_not_said_twice() {
        let mut tool = Tool::new("1", "ls", json!({}), Consent::NotAsked);
        tool.at = "Let me look.".len();
        let call = ToolCall {
            id: "1".to_string(),
            name: "ls".to_string(),
            arguments: json!({}),
        };
        let history = [
            Message::user("a story"),
            Message::assistant_with_tools("Let me look.", vec![call]),
            Message::tool("1", "stopped"),
        ];
        let rows = |text| chat(text, Ending::Stopped, vec![tool.clone()]);
        let inside = Unfinished::of(&rows("Let me look."), &history);
        let inside = inside.expect("it broke off");
        assert_eq!(inside.wrote, None);
        assert!(inside.note().contains("stands above"));
        let after = Unfinished::of(&rows("Let me look. There"), &history);
        let after = after.expect("it broke off");
        assert_eq!(after.wrote.as_deref(), Some("There"));

        // A conversation that keeps no tool work has none of the words.
        let kept = Unfinished::of(&rows("Let me look. There"), &history[..1]);
        let whole = Some("Let me look. There");
        assert_eq!(kept, unfinished(BrokeOff::Stopped, whole));
    }

    #[test]
    fn a_chat_in_which_nothing_was_asked_has_nothing_unfinished() {
        let rows = chat("Once", Ending::Stopped, Vec::new());
        assert_eq!(Unfinished::of(&rows, &[]), None);
        assert_eq!(Unfinished::of(&[], &[Message::user("hi")]), None);
    }
}
