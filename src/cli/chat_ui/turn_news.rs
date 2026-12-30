//! What is new in a turn since the screen last drew it.
//!
//! A chat session publishes the whole turn each time, and a reader that is
//! slower than the chat misses steps between. The terminal prints each piece
//! once and never takes one back. Here is the difference, in the order in
//! which it happened.

use crate::session::note::Tool;
use crate::session::row::{Added, Answer};
use crate::session::view::{RunningTurn, Step};
use std::borrow::Borrow;

/// One new piece of a turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum News<'turn> {
    /// What it wrote last is not part of the answer: the request broke off,
    /// and another one is answered in its place.
    StartsOver,
    /// The model wrote this.
    Wrote(&'turn str),
    /// The model called this tool.
    Called(&'turn Tool),
    /// This call is over.
    Returned(&'turn Tool),
    /// The model has read this message of the person's.
    WentIn(&'turn Added),
}

/// What to say while a request of the turn, or of an agent at work for it,
/// waits for others near a spending cap.
pub(super) fn waits_for_room(turn: &RunningTurn) -> Option<String> {
    let who = match (turn.step, turn.agents_waiting_for_room) {
        (Step::Stopping, _) => return None,
        (Step::WaitingForRoom, _) => "waits".to_string(),
        (_, 0) => return None,
        (_, 1) => "1 agent waits".to_string(),
        (_, count) => format!("{count} agents wait"),
    };
    Some(format!(
        "({who} for other requests to finish: together they could cross the cap)"
    ))
}

/// How much of a turn the screen has drawn.
#[derive(Clone, Debug, Default)]
pub(super) struct Drawn {
    /// How much of its text, in bytes.
    text: usize,
    /// Where in it the words of the last request begin that was seen, and
    /// what was drawn of them.
    round_at: usize,
    of_round: String,
    /// For each call that was drawn, whether its result was too.
    returned: Vec<bool>,
    /// How many of the messages that went in.
    added: usize,
}

impl Drawn {
    /// What is new in a turn that runs.
    pub(super) fn running<'turn>(&mut self, turn: &'turn RunningTurn) -> Vec<News<'turn>> {
        let tools: Vec<&Tool> = turn.tools.iter().map(Borrow::borrow).collect();
        let goes_on = |now: &str, drawn: &str| now.starts_with(drawn);
        let news = self.told(&turn.text, &tools, &turn.added, goes_on);
        if turn.round_at > self.round_at {
            self.round_at = turn.round_at;
            let of_round = turn.text.get(turn.round_at..).unwrap_or_default();
            self.of_round = of_round.to_string();
        }
        news
    }

    /// What is new in the answer the turn became.
    pub(super) fn over<'turn>(&mut self, answer: &'turn Answer) -> Vec<News<'turn>> {
        let tools: Vec<&Tool> = answer.tools.iter().collect();
        // An answer can end before the last words that arrived of it.
        let goes_on = |now: &str, drawn: &str| now.starts_with(drawn) || drawn.starts_with(now);
        self.told(&answer.text, &tools, &answer.added, goes_on)
    }

    /// What is new, once what was drawn is given up that `text` no longer
    /// has: `goes_on` says whether the words of the last request do.
    fn told<'turn>(
        &mut self,
        text: &'turn str,
        tools: &[&'turn Tool],
        added: &'turn [Added],
        goes_on: impl Fn(&str, &str) -> bool,
    ) -> Vec<News<'turn>> {
        let now = text.get(self.round_at..);
        let starts_over = now.is_some_and(|now| !goes_on(now, &self.of_round));
        if starts_over {
            self.text = self.round_at;
            self.of_round.clear();
        }
        let news = self.catch_up(text, tools, added);
        let starts_over = starts_over.then_some(News::StartsOver);
        starts_over.into_iter().chain(news).collect()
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
        self.of_round.push_str(new);
        news.push(News::Wrote(new));
        self.text = at;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::note::{Consent, Returned};
    use crate::session::row::{Question, RowId};
    use crate::types::TurnId;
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
        drawn.over(answer).into_iter().map(words).collect()
    }

    fn words(one: News<'_>) -> String {
        match one {
            News::StartsOver => "↺".to_string(),
            News::Wrote(text) => text.to_string(),
            News::Called(tool) => format!("+{}", tool.call),
            News::Returned(tool) => format!("-{}", tool.call),
            News::WentIn(added) => format!("›{}", added.said.text),
        }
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
    fn an_answer_that_ends_before_what_was_drawn_is_left_alone() {
        let mut drawn = Drawn::default();
        told(&mut drawn, &answer("A longer text", vec![], vec![]));
        assert!(told(&mut drawn, &answer("A longer", vec![], vec![])).is_empty());
        assert!(told(&mut drawn, &answer("A longer text", vec![], vec![])).is_empty());
    }

    fn a_turn() -> RunningTurn {
        RunningTurn {
            row: RowId::new(),
            turn: TurnId::new(),
            text: Arc::default(),
            round_at: 0,
            tools: Arc::default(),
            for_agents: Arc::default(),
            added: Arc::default(),
            agents_waiting_for_room: 0,
            step: Step::Answering,
            since: crate::clock::EventTime::wall_clock(),
        }
    }

    /// Nothing of a chat tells the reader more than the text it finds.
    #[test]
    fn a_request_that_broke_off_is_told_apart_from_the_one_in_its_place() {
        let turn = |text: &str, round_at: usize| RunningTurn {
            text: text.into(),
            round_at,
            ..a_turn()
        };
        let read = |drawn: &mut Drawn, turn: &RunningTurn| {
            let news = drawn.running(turn).into_iter();
            news.map(words).collect::<Vec<_>>()
        };
        let mut drawn = Drawn::default();
        assert_eq!(read(&mut drawn, &turn("I look.", 0)), ["I look."]);
        assert_eq!(read(&mut drawn, &turn("I look.The salt", 7)), ["The salt"]);
        // Seen when its first words are there, and when nothing is yet.
        let anew = turn("I look.Elias was", 7);
        assert_eq!(read(&mut drawn, &anew), ["↺", "Elias was"]);
        assert_eq!(read(&mut drawn, &turn("I look.", 7)), ["↺"]);
        assert_eq!(read(&mut drawn, &turn("I look.Elias", 7)), ["Elias"]);
        // Not before the turn was over.
        let end = answer("I look.The salt was gone.", vec![], vec![]);
        assert_eq!(told(&mut drawn, &end), ["↺", "The salt was gone."]);
        assert!(told(&mut drawn, &end).is_empty());
    }

    #[test]
    fn a_wait_near_a_cap_is_said_for_the_turn_or_its_agents() {
        let said = |step: Step, agents_waiting_for_room: usize| {
            waits_for_room(&RunningTurn {
                agents_waiting_for_room,
                step,
                ..a_turn()
            })
        };
        let why = "for other requests to finish: together they could cross the cap";
        assert_eq!(said(Step::Working, 0), None);
        let own = said(Step::WaitingForRoom, 0);
        assert_eq!(own, Some(format!("(waits {why})")));
        let one = said(Step::Working, 1);
        assert_eq!(one, Some(format!("(1 agent waits {why})")));
        let two = said(Step::Working, 2);
        assert_eq!(two, Some(format!("(2 agents wait {why})")));
        assert_eq!(said(Step::Stopping, 2), None);
    }
}
