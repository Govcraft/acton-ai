//! Which reasoning effort a model may propose for itself.
//!
//! An effort that is not set leaves the model to its server, and what that
//! means differs: one server lets a model think unasked, another does not. A
//! model that is asked to be quick knows only that a lower level is quicker,
//! and `minimal` in place of no thinking at all is slower. So a proposal is
//! held against what the server said, and where it said nothing, only what
//! cannot be slower counts as quicker.
//!
//! This holds for a model's proposals. The person sets any level.

use crate::llm::ReasoningEffort::{self, Low, Minimal, None as Off};
use crate::llm::{ThinkingDefault, Unset};

/// What the model reads in the list about an effort that is not set.
pub(crate) fn told(unset: Unset) -> String {
    match unset {
        Unset::Off => "the model does not think".to_string(),
        Unset::At(level) => format!("the model thinks at `{level}`"),
        _ => "the model thinks".to_string(),
    }
}

/// What is known of the model that would think more or less.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Thinking<'a> {
    /// The levels it is offered, least first.
    pub(crate) levels: &'a [ReasoningEffort],
    /// What its server says it does when no effort is named.
    pub(crate) default: Option<ThinkingDefault>,
    /// Whether an effort is set now.
    pub(crate) is_set: bool,
}

/// Why a proposal is not put to the person.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Unhelpful {
    /// What the model is told, as whole sentences.
    pub(crate) why: String,
    /// Whether the model thinks as little as it can already, so that only
    /// something else than its effort could make it quicker.
    pub(crate) least_already: bool,
}

/// Whether `asked` would do what a model means by proposing it, as far as
/// that is known.
pub(crate) fn check(asked: ReasoningEffort, thinking: Thinking<'_>) -> Result<(), Unhelpful> {
    let because = |why: String| Unhelpful {
        why,
        least_already: false,
    };
    let default = thinking.default;
    if asked == Off && default.is_some_and(|default| !default.can_turn_off) {
        return Err(because(
            "This model always thinks, so `none` does nothing for it.".to_string(),
        ));
    }
    if thinking.is_set {
        return Ok(());
    }
    let few = matches!(asked, Minimal | Low);
    match default.and_then(|default| default.unset) {
        Some(Unset::Off) if asked == Off => Err(Unhelpful {
            why: "No effort is set, and this model then does not think, so `none` changes \
                  nothing."
                .to_string(),
            least_already: true,
        }),
        Some(Unset::Off) if few => Err(Unhelpful {
            why: format!(
                "No effort is set, and this model then does not think. `{asked}` would make it \
                 think, which is slower. For deeper answers propose `medium` or higher."
            ),
            least_already: true,
        }),
        Some(Unset::On) if asked != Off => Err(because(format!(
            "No effort is set, and this model then thinks. Its server knows only on and off, so \
             `{asked}` changes nothing.{}",
            if default.is_some_and(|default| default.can_turn_off) {
                " For quicker answers propose `none`."
            } else {
                ""
            }
        ))),
        Some(Unset::At(level)) if asked == level => Err(because(format!(
            "No effort is set, and this model then thinks at `{level}` already."
        ))),
        Some(_) => Ok(()),
        // A model whose least level is this one thinks whatever is asked,
        // and no level is quicker.
        None if few && thinking.levels.first() != Some(&asked) => Err(because(format!(
            "No effort is set, and it is not known whether this model then thinks, so `{asked}` \
             could make it slower. For quicker answers propose `{}`, for deeper ones `medium` or \
             higher.",
            thinking.levels.first().copied().unwrap_or(Off)
        ))),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::ReasoningEffort::{High, Max, Medium, XHigh};

    /// Which of the levels may be proposed while no effort is set.
    fn open(unset: Option<Unset>, can_turn_off: bool) -> Vec<ReasoningEffort> {
        let mut default = ollama(json(&[]));
        default.unset = unset;
        default.can_turn_off = can_turn_off;
        ReasoningEffort::ALL
            .into_iter()
            .filter(|asked| check(*asked, unset_with(Some(default))).is_ok())
            .collect()
    }

    fn json(values: &[bool]) -> serde_json::Value {
        serde_json::json!({"thinking": {"values": values, "default": true}})
    }

    fn ollama(shown: serde_json::Value) -> ThinkingDefault {
        acton_llm::thinking_from_ollama_show(&shown).expect("said")
    }

    fn unset_with(default: Option<ThinkingDefault>) -> Thinking<'static> {
        Thinking {
            levels: &ReasoningEffort::ALL,
            default,
            is_set: false,
        }
    }

    #[test]
    fn a_model_that_does_not_think_unasked_is_never_made_to_for_speed() {
        assert_eq!(open(Some(Unset::Off), true), [Medium, High, XHigh, Max]);
        let said = check(
            Minimal,
            unset_with(Some(ollama(serde_json::json!(
                {"thinking": {"values": [false, true], "default": false}}
            )))),
        )
        .expect_err("slower");
        assert!(said.least_already, "{said:?}");
        assert!(said.why.contains("slower"), "{said:?}");
    }

    #[test]
    fn what_a_model_does_already_is_not_proposed() {
        assert_eq!(open(Some(Unset::On), true), [Off]);
        assert!(open(Some(Unset::On), false).is_empty());
        let but_high = [Off, Minimal, Low, Medium, XHigh, Max];
        assert_eq!(open(Some(Unset::At(High)), true), but_high);
        assert_eq!(open(Some(Unset::At(High)), false), but_high[1..]);
    }

    #[test]
    fn where_nothing_is_known_only_none_is_quicker() {
        let taken = |levels: &'static [ReasoningEffort]| -> Vec<ReasoningEffort> {
            let known = Thinking {
                levels,
                default: None,
                is_set: false,
            };
            let fits = |asked: &ReasoningEffort| check(*asked, known).is_ok();
            levels.iter().copied().filter(fits).collect()
        };
        assert_eq!(
            taken(&ReasoningEffort::ALL),
            [Off, Medium, High, XHigh, Max]
        );
        // It cannot stop thinking, so its least level is the quickest.
        assert_eq!(taken(&[Low, Medium, High]), [Low, Medium, High]);
        assert_eq!(taken(&[Minimal, Low, Medium]), [Minimal, Medium]);
    }

    #[test]
    fn a_level_that_is_set_may_go_either_way() {
        for default in [None, Some(ollama(json(&[false, true])))] {
            let known = Thinking {
                is_set: true,
                ..unset_with(default)
            };
            for asked in ReasoningEffort::ALL {
                assert_eq!(check(asked, known), Ok(()));
            }
        }
    }
}
