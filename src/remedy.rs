//! What a person can do about an error, as data.
//!
//! An error says what went wrong. A [`Remedy`] says which step puts it
//! right, without words and without naming a command or a screen, so that
//! every front end offers the step in its own way: a command line names a
//! command, a window shows a button.
//!
//! ```rust
//! use acton_ai::prelude::{ActonAIError, BudgetScope, Remedy};
//!
//! let error = ActonAIError::budget_exceeded(BudgetScope::Total, 5_000_000, 5_200_000);
//! for remedy in error.remedies() {
//!     match remedy {
//!         Remedy::RaiseCap { setting } => println!("open the setting {}", setting.join(".")),
//!         Remedy::SignIn { provider } => println!("sign in for {provider}"),
//!         other => println!("{other:?}"),
//!     }
//! }
//! ```

use crate::error::{ActonAIError, ActonAIErrorKind};
use std::time::Duration;

/// One step that a person can take about an error.
///
/// It holds names out of the configuration and nothing a provider said, so
/// it can be shown and stored as it is. A provider is named as its entry in
/// the configuration is.
///
/// Marked `#[non_exhaustive]`: a front end shows the error alone for a step
/// that it does not know.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Remedy {
    /// Sign in with ChatGPT, for the first time or again.
    SignIn {
        /// The provider that needs it, by its configured name.
        provider: String,
    },
    /// Set up a provider: there is none, or the account behind this one may
    /// not be used here.
    SetUpProvider,
    /// Give the provider an API key. It has none, or its key was refused.
    AddKey {
        /// The provider, by its configured name.
        provider: String,
    },
    /// Add credit to the account that the provider's key belongs to, or
    /// raise the limit on what it may spend. That is done with the
    /// provider, not here.
    AddCredit {
        /// The provider, by its configured name.
        provider: String,
    },
    /// Wait until the ChatGPT plan has usage left again. The person sees
    /// when at [`CHATGPT_USAGE_URL`](acton_llm::CHATGPT_USAGE_URL).
    WaitForPlan {
        /// The provider that uses the plan, by its configured name.
        provider: String,
        /// How long, counted from the error, if the service said. OpenAI
        /// does not say so far.
        after: Option<Duration>,
    },
    /// Raise the spending cap that refused the request.
    RaiseCap {
        /// The setting that holds the cap, as
        /// [`ActonAIError::cap_setting`] gives it.
        setting: Vec<String>,
    },
    /// Say something else to the model. It was going round in circles, and
    /// the same message is likely to end the same way.
    SayItDifferently,
    /// Go on with a more capable model. This one can be used, and it did not
    /// find its way.
    UseStrongerModel,
    /// Let a model repeat itself for longer before its turn is stopped, or
    /// turn that check off, for work that has to do the same thing many
    /// times.
    AllowMoreRepeats {
        /// The setting that holds the limit, as the steps of its key in the
        /// configuration.
        setting: Vec<String>,
    },
    /// Let a turn take more rounds of tool calls before it is stopped. What
    /// it did in a chat is kept, so that sending the message again goes on
    /// with it.
    AllowMoreRounds {
        /// The setting that holds the limit, as the steps of its key in the
        /// configuration.
        setting: Vec<String>,
    },
    /// Go on with another model.
    PickModel {
        /// The provider of the model that cannot be used, by its configured
        /// name.
        provider: String,
        /// The model that cannot be used.
        model: String,
        /// What is in its way.
        because: ModelUnfit,
    },
    /// Make the conversation shorter, or start a new one: it no longer fits
    /// the model.
    Shorten,
    /// Look at the provider's settings, and at its server if it is your
    /// own. It could not be reached, or it does not work as it is set up.
    CheckProvider {
        /// The provider, by its configured name.
        provider: String,
    },
    /// Send the same message again. The trouble may have passed.
    TryAgain {
        /// How long to wait first, counted from the error, where that is
        /// known: after a rate limit, or while a provider that kept failing
        /// is left alone.
        after: Option<Duration>,
    },
}

/// Why a model cannot be used for a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ModelUnfit {
    /// It takes no images, and the conversation holds one.
    TakesNoImages,
    /// The provider has no model of that name.
    NotFound,
    /// The provider does not let this key or account use it.
    NotAllowed,
}

impl ActonAIError {
    /// What a person can do about this error.
    ///
    /// More than one comes back for a model that kept repeating itself, with
    /// the likeliest first, and when every provider of a failover chain
    /// failed: any of the steps may get the chain going again. Those
    /// are in the order of the chain, each of them once. The
    /// list is empty when there is no step to name. The error's own words
    /// are then all there is to show, and sending the message again is
    /// neither advised nor ruled out.
    #[must_use]
    pub fn remedies(&self) -> Vec<Remedy> {
        if let ActonAIErrorKind::AllProvidersFailed { attempts } = &self.kind {
            let mut remedies: Vec<Remedy> = Vec::new();
            for remedy in attempts
                .iter()
                .filter_map(|attempt| attempt.remedy.as_ref())
            {
                if remedies.contains(remedy) {
                    continue;
                }
                let again = remedies.iter_mut().find_map(|known| match known {
                    Remedy::TryAgain { after } => Some(after),
                    _ => None,
                });
                match (remedy, again) {
                    // Once is enough, as soon as one of them may answer.
                    (Remedy::TryAgain { after }, Some(known)) => *known = (*known).min(*after),
                    _ => remedies.push(remedy.clone()),
                }
            }
            return remedies;
        }
        let mut remedies: Vec<Remedy> = self.remedy().into_iter().collect();
        if self.is_no_progress() {
            remedies.push(Remedy::UseStrongerModel);
            remedies.push(Remedy::AllowMoreRepeats {
                setting: ["defaults", "max_repeated_rounds"]
                    .map(String::from)
                    .to_vec(),
            });
        }
        remedies
    }

    /// The step for an error with one cause.
    pub(crate) fn remedy(&self) -> Option<Remedy> {
        if let Some(setting) = self.cap_setting() {
            return Some(Remedy::RaiseCap { setting });
        }
        match &self.kind {
            ActonAIErrorKind::Configuration { field, .. } if field == NO_PROVIDER => {
                Some(Remedy::SetUpProvider)
            }
            ActonAIErrorKind::SignInRequired { provider, .. } => Some(Remedy::SignIn {
                provider: provider.clone(),
            }),
            ActonAIErrorKind::ProviderError { remedy, .. } => remedy.clone(),
            ActonAIErrorKind::NoProgress { .. } => Some(Remedy::SayItDifferently),
            ActonAIErrorKind::ToolRoundsExceeded { .. } => Some(Remedy::AllowMoreRounds {
                setting: ["defaults", "max_tool_rounds"].map(String::from).to_vec(),
            }),
            _ => None,
        }
    }
}

/// The field a configuration error names when the provider asked for, or
/// any provider at all, is not there.
pub(crate) const NO_PROVIDER: &str = "provider";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accounting::BudgetScope;
    use crate::error::ProviderAttempt;

    fn add_key(provider: &str) -> Remedy {
        Remedy::AddKey {
            provider: provider.to_owned(),
        }
    }

    #[test]
    fn an_error_with_one_cause_has_one_remedy() {
        let cases = [
            (
                ActonAIError::sign_in_required("plan", "nobody is signed in"),
                Remedy::SignIn {
                    provider: "plan".to_owned(),
                },
            ),
            (
                ActonAIError::configuration(NO_PROVIDER, "none is configured"),
                Remedy::SetUpProvider,
            ),
            (
                ActonAIError::budget_exceeded(BudgetScope::Provider("main".to_owned()), 1, 2),
                Remedy::RaiseCap {
                    setting: ["budget", "providers", "main"].map(String::from).to_vec(),
                },
            ),
            (
                ActonAIError::tool_rounds_exceeded(3),
                Remedy::AllowMoreRounds {
                    setting: ["defaults", "max_tool_rounds"].map(String::from).to_vec(),
                },
            ),
            (
                ActonAIError::provider_error("the key was refused").with_remedy(add_key("main")),
                add_key("main"),
            ),
        ];

        for (error, remedy) in cases {
            assert_eq!(error.remedies(), [remedy], "{error}");
        }
    }

    /// The setting is one of the list, so a front end can open it.
    #[test]
    fn a_turn_that_repeats_itself_has_three_ways_on() {
        let remedies = ActonAIError::no_progress(4).remedies();
        let [Remedy::SayItDifferently, Remedy::UseStrongerModel, Remedy::AllowMoreRepeats { setting }] =
            remedies.as_slice()
        else {
            panic!("{remedies:?}");
        };
        assert_eq!(setting.join("."), "defaults.max_repeated_rounds");
        let config = crate::config::from_str(&format!("[{}]\n{} = 0\n", setting[0], setting[1]))
            .expect("the configuration has the setting");
        assert_eq!(
            config
                .defaults
                .and_then(|defaults| defaults.max_repeated_rounds),
            Some(0)
        );
    }

    #[test]
    fn an_error_nobody_can_name_a_step_for_has_none() {
        for error in [
            ActonAIError::provider_error("no idea"),
            ActonAIError::configuration("providers.main.model", "is empty"),
            ActonAIError::turn_cancelled(),
        ] {
            assert_eq!(error.remedies(), [], "{error}");
        }
    }

    #[test]
    fn a_chain_offers_each_step_once_in_its_own_order() {
        let failed = |provider: &str, remedy: Option<Remedy>| {
            let mut attempt = ProviderAttempt::new(provider, "failed");
            attempt.remedy = remedy;
            attempt
        };
        let again = |seconds| Remedy::TryAgain {
            after: Some(Duration::from_secs(seconds)),
        };
        let error = ActonAIError::all_providers_failed(vec![
            failed("a", Some(again(30))),
            failed("b", Some(add_key("b"))),
            failed("c", None),
            failed("d", Some(again(5))),
            failed("e", Some(add_key("b"))),
            failed("f", Some(add_key("f"))),
        ]);

        assert_eq!(error.remedies(), [again(5), add_key("b"), add_key("f")]);
    }
}
