//! What a person types about [a plan first](crate::approval::desk#a-plan-first).

use crate::approval::desk::Guard;

/// What the person typed about a plan, which is for the front end and not
/// for the model.
///
/// The words are the same in every front end: `/plan` with or without a
/// message behind it, `/go`, and `/go ask`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PlanWords<'a> {
    /// `/plan`: a plan first from now on, or no longer. See
    /// [`Guard::turned_over`].
    TurnOver,
    /// `/plan` with a message for the model behind it: a plan first, for
    /// this message.
    First(&'a str),
    /// `/go`, and `/go ask` with `asks`: the model may begin with the plan in
    /// its answer. Where
    /// [`plan_in_answer`](crate::session::view::View::plan_in_answer) says
    /// that there may be one, change the guard to [`Guard::after_a_yes`] and
    /// send [`GO_AHEAD`](crate::tools::present_plan::GO_AHEAD).
    GoAhead {
        /// Whether the person is asked before each change.
        asks: bool,
    },
    /// `/go` with something else behind it, which means nothing.
    Unclear,
}

impl<'a> PlanWords<'a> {
    /// What `text` says about a plan. `None` for a message like any other,
    /// and for every other command.
    #[must_use]
    pub fn read(text: &'a str) -> Option<Self> {
        let called = text.trim().strip_prefix('/')?;
        let (name, rest) = called
            .split_once(char::is_whitespace)
            .map_or((called, ""), |(name, rest)| (name, rest.trim()));
        match (name, rest) {
            ("plan", "") => Some(Self::TurnOver),
            ("plan", message) => Some(Self::First(message)),
            ("go", "") => Some(Self::GoAhead { asks: false }),
            ("go", "ask") => Some(Self::GoAhead { asks: true }),
            ("go", _) => Some(Self::Unclear),
            _ => None,
        }
    }
}

impl Guard {
    /// What a chat is held to once the person asks for a plan first, or no
    /// longer wants one: [`PlanFirst`](Self::PlanFirst), and
    /// [`Nothing`](Self::Nothing) where it is that already.
    #[must_use]
    pub const fn turned_over(self) -> Self {
        match self {
            Self::PlanFirst => Self::Nothing,
            _ => Self::PlanFirst,
        }
    }

    /// What a chat is held to once the person agreed to a plan. With `asks`
    /// they are asked before each change.
    #[must_use]
    pub const fn after_a_yes(asks: bool) -> Self {
        if asks {
            Self::EachChange
        } else {
            Self::Nothing
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plan_is_asked_for_and_agreed_to_by_name() {
        for (text, says) in [
            (" /plan ", PlanWords::TurnOver),
            (
                "/plan tidy the notes\nand the list",
                PlanWords::First("tidy the notes\nand the list"),
            ),
            // A message may start on the next line.
            ("/plan\n\ntidy up", PlanWords::First("tidy up")),
            ("/plan /tidy notes", PlanWords::First("/tidy notes")),
            ("/go", PlanWords::GoAhead { asks: false }),
            ("/go  ask", PlanWords::GoAhead { asks: true }),
            ("/go away", PlanWords::Unclear),
        ] {
            assert_eq!(PlanWords::read(text), Some(says), "{text}");
        }
    }

    #[test]
    fn everything_else_is_a_message() {
        for text in [
            "",
            "plan",
            "/",
            "/planner",
            "/plans now",
            "/going",
            "go",
            "! /plan",
        ] {
            assert_eq!(PlanWords::read(text), None, "{text}");
        }
    }

    #[test]
    fn asking_for_a_plan_twice_turns_it_off() {
        assert_eq!(Guard::Nothing.turned_over(), Guard::PlanFirst);
        assert_eq!(Guard::EachChange.turned_over(), Guard::PlanFirst);
        assert_eq!(Guard::PlanFirst.turned_over(), Guard::Nothing);
    }
}
