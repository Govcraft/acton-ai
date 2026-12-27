//! What is new in a turn since the screen last drew it.
//!
//! A chat session publishes the whole turn each time, and a reader that is
//! slower than the chat misses steps between. The terminal prints each piece
//! once and never takes one back. Here is the difference, in the order in
//! which it happened.

use crate::session::note::Tool;
use crate::session::row::{Added, Answer};
use crate::session::view::RunningTurn;
use std::borrow::Borrow;

/// One new piece of a turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum News<'turn> {
    /// The model wrote this.
    Wrote(&'turn str),
    /// The model called this tool.
    Called(&'turn Tool),
    /// This call is over.
    Returned(&'turn Tool),
    /// The model has read this message of the person's.
    WentIn(&'turn Added),
}

/// How much of a turn the screen has drawn.
#[derive(Clone, Debug, Default)]
pub(super) struct Drawn {
    /// How much of its text, in bytes.
    text: usize,
    /// For each call that was drawn, whether its result was too.
    returned: Vec<bool>,
    /// How many of the messages that went in.
    added: usize,
}

impl Drawn {
    /// What is new in a turn that runs.
    pub(super) fn running<'turn>(&mut self, turn: &'turn RunningTurn) -> Vec<News<'turn>> {
        let tools: Vec<&Tool> = turn.tools.iter().map(Borrow::borrow).collect();
        self.catch_up(&turn.text, &tools, &turn.added)
    }

    /// What is new in the answer the turn became.
    pub(super) fn over<'turn>(&mut self, answer: &'turn Answer) -> Vec<News<'turn>> {
        let tools: Vec<&Tool> = answer.tools.iter().collect();
        self.catch_up(&answer.text, &tools, &answer.added)
    }

    fn catch_up<'turn>(
        &mut self,
        text: &'turn str,
        tools: &[&'turn Tool],
        added: &'turn [Added],
    ) -> Vec<News<'turn>> {
        // Each happened when the text was this long. The model writes
        // nothing while its tools run, so a result comes before all text
        // after its call. At one place, the calls come first.
        let mut marks: Vec<(usize, u8, News<'turn>)> = Vec::new();
        for (nth, tool) in tools.iter().enumerate() {
            if nth == self.returned.len() {
                self.returned.push(false);
                marks.push((tool.at, 0, News::Called(tool)));
            }
            if tool.result.is_some() && !std::mem::replace(&mut self.returned[nth], true) {
                marks.push((tool.at, 1, News::Returned(tool)));
            }
        }
        for one in added.iter().skip(self.added) {
            marks.push((one.at, 2, News::WentIn(one)));
        }
        self.added = self.added.max(added.len());
        marks.sort_by_key(|(at, kind, _)| (*at, *kind));

        let mut news = Vec::new();
        for (at, _, mark) in marks {
            self.write_up_to(at, text, &mut news);
            news.push(mark);
        }
        self.write_up_to(text.len(), text, &mut news);
        news
    }

    fn write_up_to<'turn>(&mut self, at: usize, text: &'turn str, news: &mut Vec<News<'turn>>) {
        let Some(new) = text.get(self.text..at).filter(|new| !new.is_empty()) else {
            return;
        };
        news.push(News::Wrote(new));
        self.text = at;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::note::{Consent, Returned};
    use crate::session::row::Question;
    use serde_json::json;
    use std::sync::Arc;

    fn called(call: &str, at: usize) -> Tool {
        let mut tool = Tool::new(call, "read_file", json!({}), Consent::NotAsked);
        tool.at = at;
        tool
    }

    fn done(call: &str, at: usize) -> Tool {
        let mut tool = called(call, at);
        tool.result = Some(Returned::new(true, "read"));
        tool
    }

    fn answer(text: &str, tools: Vec<Tool>, added: Vec<Added>) -> Answer {
        let mut answer = Answer::complete(text);
        answer.tools = Arc::from(tools);
        answer.added = Arc::from(added);
        answer
    }

    fn told(drawn: &mut Drawn, answer: &Answer) -> Vec<String> {
        let news = drawn.over(answer).into_iter();
        news.map(|one| match one {
            News::Wrote(text) => text.to_string(),
            News::Called(tool) => format!("+{}", tool.call),
            News::Returned(tool) => format!("-{}", tool.call),
            News::WentIn(added) => format!("›{}", added.said.text),
        })
        .collect()
    }

    #[test]
    fn each_piece_is_told_once() {
        let mut drawn = Drawn::default();
        let first = answer("Let me", vec![], vec![]);
        assert_eq!(told(&mut drawn, &first), ["Let me"]);
        assert!(told(&mut drawn, &first).is_empty());
        let asked = answer("Let me look.", vec![called("a", 12)], vec![]);
        assert_eq!(told(&mut drawn, &asked), [" look.", "+a"]);
        let over = answer("Let me look.", vec![done("a", 12)], vec![]);
        assert_eq!(told(&mut drawn, &over), ["-a"]);
        let end = answer("Let me look.\n\nIt is there.", vec![done("a", 12)], vec![]);
        assert_eq!(told(&mut drawn, &end), ["\n\nIt is there."]);
    }

    #[test]
    fn a_whole_turn_seen_at_once_is_told_in_the_order_it_happened() {
        let went_in = Added::new(Question::new("and b"), 3);
        let whole = answer(
            "One\n\ntwo\n\nend",
            vec![done("a", 3), done("b", 3), done("c", 8)],
            vec![went_in],
        );
        assert_eq!(
            told(&mut Drawn::default(), &whole),
            ["One", "+a", "+b", "-a", "-b", "›and b", "\n\ntwo", "+c", "-c", "\n\nend"]
        );
    }

    #[test]
    fn a_result_that_is_late_comes_before_the_text_after_it() {
        let mut drawn = Drawn::default();
        told(
            &mut drawn,
            &answer("One", vec![called("a", 3), called("b", 3)], vec![]),
        );
        let late = answer("One\n\ntwo", vec![done("a", 3), done("b", 3)], vec![]);
        assert_eq!(told(&mut drawn, &late), ["-a", "-b", "\n\ntwo"]);
    }

    #[test]
    fn a_text_that_is_not_what_was_drawn_is_left_alone() {
        let mut drawn = Drawn::default();
        told(&mut drawn, &answer("A longer text", vec![], vec![]));
        assert!(told(&mut drawn, &answer("Short", vec![], vec![])).is_empty());
        assert!(told(&mut drawn, &answer("Thirteen chäracters", vec![], vec![])).len() <= 1);
    }
}
