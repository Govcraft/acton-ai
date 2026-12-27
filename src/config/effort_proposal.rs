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
    pub(crate) default: Option<&'a ThinkingDefault>,
    /// The effort that is set now.
    pub(crate) now: Option<ReasoningEffort>,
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
    let because = |why: String| {
        Err(Unhelpful {
            why,
            least_already: false,
        })
    };
    let nothing_quicker = |why: String| {
        Err(Unhelpful {
            why,
            least_already: true,
        })
    };
    let few = matches!(asked, Minimal | Low);
    let Some(default) = thinking.default else {
        let least = thinking.levels.first().copied().unwrap_or(Off);
        // A model whose least level is this one thinks whatever is asked,
        // and no level is quicker.
        if thinking.now.is_some() || !few || asked == least {
            return Ok(());
        }
        return because(format!(
            "No effort is set, and it is not known whether this model then thinks, so `{asked}` \
             could make it slower. For quicker answers propose `{least}`, for deeper ones \
             `medium` or higher."
        ));
    };
    let groups = default.alike.as_ref().map(Vec::len);
    if groups == Some(0) {
        return nothing_quicker(format!(
            "An effort does nothing for this model, so `{asked}` changes nothing."
        ));
    }
    if asked == Off && !default.can_turn_off {
        return because("This model always thinks, so `none` does nothing for it.".to_string());
    }
    let only_on_or_off = groups == Some(1);
    if let Some(now) = thinking.now {
        if !default.same(now, asked) {
            return Ok(());
        }
        return because(if only_on_or_off {
            format!(
                "This model only thinks or does not, and at `{now}` it thinks, so `{asked}` \
                 changes nothing.{}",
                quicker(default)
            )
        } else {
            format!("For this model `{asked}` is the same as `{now}`, which is set.")
        });
    }
    match default.unset {
        Some(Unset::Off) if asked == Off => nothing_quicker(
            "No effort is set, and this model then does not think, so `none` changes nothing."
                .to_string(),
        ),
        Some(Unset::Off) if few => nothing_quicker(format!(
            "No effort is set, and this model then does not think. `{asked}` would make it \
             think, which is slower. {}",
            if only_on_or_off {
                "It only thinks or does not, so for deeper answers propose `high`."
            } else {
                "For deeper answers propose `medium` or higher."
            }
        )),
        Some(Unset::On) if asked != Off => because(format!(
            "No effort is set, and this model then thinks. It only thinks or does not, so \
             `{asked}` changes nothing.{}",
            quicker(default)
        )),
        Some(Unset::At(level)) if default.same(level, asked) => because(format!(
            "No effort is set, and this model then does what `{asked}` does."
        )),
        Some(_) => Ok(()),
        // The server says something, but not this.
        None => check(
            asked,
            Thinking {
                default: None,
                ..thinking
            },
        ),
    }
}

/// What to propose to a model that thinks, for quicker answers.
fn quicker(default: &ThinkingDefault) -> &'static str {
    if default.can_turn_off {
        " For quicker answers propose `none`."
    } else {
        ""
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::ReasoningEffort::{High, Max, Medium, XHigh};
    use serde_json::json;

    /// What a server says that names these values and this default.
    fn server(values: serde_json::Value, default: serde_json::Value) -> ThinkingDefault {
        let shown = json!({"thinking": {"values": values, "default": default}});
        acton_llm::thinking_from_ollama_show(&shown).expect("said")
    }

    /// Which of the levels may be proposed, with `now` set.
    fn open(
        levels: &[ReasoningEffort],
        default: Option<&ThinkingDefault>,
        now: Option<ReasoningEffort>,
    ) -> Vec<ReasoningEffort> {
        let known = Thinking {
            levels,
            default,
            now,
        };
        let fits = |asked: &ReasoningEffort| check(*asked, known).is_ok();
        levels.iter().copied().filter(fits).collect()
    }

    const ALL: [ReasoningEffort; 7] = ReasoningEffort::ALL;

    #[test]
    fn a_model_that_does_not_think_unasked_is_never_made_to_for_speed() {
        let off = server(json!([false, true]), json!(false));
        assert_eq!(open(&ALL, Some(&off), None), [Medium, High, XHigh, Max]);
        let known = Thinking {
            levels: &ALL,
            default: Some(&off),
            now: None,
        };
        let said = check(Minimal, known).expect_err("slower");
        assert!(said.least_already, "{said:?}");
        assert!(said.why.contains("slower"), "{said:?}");
    }

    #[test]
    fn what_a_model_does_already_is_not_proposed() {
        let on = server(json!([false, true]), json!(true));
        assert_eq!(open(&ALL, Some(&on), None), [Off]);
        let always = server(json!([true]), json!(true));
        assert!(open(&ALL, Some(&always), None).is_empty());

        let high = server(json!([false, "low", "medium", "high"]), json!("high"));
        let but_high = [Off, Minimal, Low, Medium, XHigh, Max];
        assert_eq!(open(&ALL, Some(&high), None), but_high);
        let no_off = server(json!(["low", "medium", "high"]), json!("high"));
        assert_eq!(open(&ALL, Some(&no_off), None), but_high[1..]);
        // An effort that does nothing is worth nobody's time.
        let deaf = acton_llm::thinking_from_prompts(|_| Some(String::new()));
        assert!(open(&ALL, deaf.as_ref(), None).is_empty());
        assert!(open(&ALL, deaf.as_ref(), Some(High)).is_empty());
    }

    #[test]
    fn where_nothing_is_known_only_none_is_quicker() {
        let taken = |levels: &[ReasoningEffort]| open(levels, None, None);
        assert_eq!(taken(&ALL), [Off, Medium, High, XHigh, Max]);
        // It cannot stop thinking, so its least level is the quickest.
        assert_eq!(taken(&[Low, Medium, High]), [Low, Medium, High]);
        assert_eq!(taken(&[Minimal, Low, Medium]), [Minimal, Medium]);
        // On, at a level the server does not name, is as good as unknown.
        let some = server(json!([false, "low", "high"]), json!(true));
        assert_eq!(open(&ALL, Some(&some), None), taken(&ALL));
    }

    #[test]
    fn from_a_level_that_is_set_it_may_go_either_way() {
        assert_eq!(open(&ALL, None, Some(High)), ALL);
        // Unless there is only on and off.
        let off = server(json!([false, true]), json!(false));
        assert_eq!(open(&ALL, Some(&off), Some(High)), [Off]);
        assert_eq!(open(&ALL, Some(&off), Some(Off)), ALL[1..]);
    }
}
