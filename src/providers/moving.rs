//! What it means for a conversation to go on with another provider.

use super::{ProviderInfo, ProviderLocation};
use crate::llm::{ProviderConfig, ReasoningEffort, SamplingParams};
use crate::record::HistoryRoom;

/// One thing that changes for a conversation when it goes on with another
/// provider, beyond who answers. See [`ProviderInfo::moving_to`].
///
/// Marked `#[non_exhaustive]`: a front end says nothing of a change that it
/// does not know.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum MoveMeans {
    /// The next message sends the whole conversation somewhere other than
    /// where it goes now, and not to this machine.
    ///
    /// Compare the two with [`ProviderLocation::hosted_host`] to speak only
    /// of a conversation that leaves the person's own machines. A saved
    /// chat may have been there before:
    /// [`new_place`](crate::session::note::new_place) goes by its notes.
    SentElsewhere {
        /// Where it goes now.
        from: ProviderLocation,
        /// Where it would go.
        to: ProviderLocation,
    },
    /// The model takes in less at once. A longer conversation is summarised
    /// or cut to fit with the next message: ask
    /// [`HistoryRoom::in_a_window_of`] whether this one is.
    LessRoom {
        /// The size of the context window now, in tokens.
        from: usize,
        /// The size it would have.
        to: usize,
    },
    /// The model does not take the conversation's own reasoning effort, so
    /// messages are refused until that is changed.
    /// [`ProviderInfo::check_effort`] says what the model takes.
    EffortRefused(ReasoningEffort),
    /// The provider does not take the conversation's own temperature, so
    /// messages are refused until that is dropped.
    TemperatureRefused(f64),
}

impl ProviderInfo {
    /// What a person should know before a conversation that this provider
    /// answers goes on with `next`. Empty when nothing but the model
    /// changes.
    ///
    /// `own` is what the conversation sends of itself, whichever provider
    /// answers, as
    /// [`ConversationSettings::sampling`](crate::config::conversation::ConversationSettings::sampling)
    /// gives it. What a provider is configured with stays behind and is no
    /// part of it. A context window that is not known is not compared.
    ///
    /// ```rust,ignore
    /// for change in now.moving_to(&next, &settings.sampling()) {
    ///     match change {
    ///         MoveMeans::SentElsewhere { to, .. } => { /* name the place and ask */ }
    ///         MoveMeans::LessRoom { from, to } => { /* say that older messages may go */ }
    ///         _ => {}
    ///     }
    /// }
    /// ```
    #[must_use]
    pub fn moving_to(&self, next: &Self, own: &SamplingParams) -> Vec<MoveMeans> {
        let mut means = Vec::new();
        // Two places that nobody can name are the same one only when the
        // provider is.
        let same_place = self.location == next.location
            && (self.location != ProviderLocation::Unknown || self.name == next.name);
        if !same_place && next.location != ProviderLocation::ThisMachine {
            means.push(MoveMeans::SentElsewhere {
                from: self.location.clone(),
                to: next.location.clone(),
            });
        }
        if let (Some((from, _)), Some((to, _))) = (self.context_window, next.context_window) {
            if to < from {
                means.push(MoveMeans::LessRoom { from, to });
            }
        }
        if let Some(effort) = own.reasoning_effort {
            if next.check_effort(effort).is_err() {
                means.push(MoveMeans::EffortRefused(effort));
            }
        }
        if let Some(temperature) = own.temperature {
            if !next.takes_temperature(temperature) {
                means.push(MoveMeans::TemperatureRefused(temperature));
            }
        }
        means
    }

    /// Whether a request to this provider can carry `temperature`. A
    /// ChatGPT plan takes none. What another service says to it, only the
    /// service knows.
    #[must_use]
    pub fn takes_temperature(&self, temperature: f64) -> bool {
        !self.uses_chatgpt_plan
            || ProviderConfig::chatgpt_plan(&self.model)
                .setting_rules()
                .check(&SamplingParams::new().with_temperature(temperature))
                .is_ok()
    }
}

impl HistoryRoom {
    /// The same history with a model whose context window has `next` tokens
    /// instead of `now`, which are the two of a [`MoveMeans::LessRoom`].
    ///
    /// What a request carries beside the history is taken to stay the same:
    /// the instructions, the tools and the room kept for the answer. The
    /// next model may count otherwise, so this is an estimate.
    ///
    /// ```rust,ignore
    /// // `room` is the history as the model that answers now was last sent it.
    /// if room.in_a_window_of(to, from).is_too_long() {
    ///     // say that the next message summarises or cuts it
    /// }
    /// ```
    #[must_use]
    pub fn in_a_window_of(self, next: usize, now: usize) -> Self {
        let size = |tokens: usize| u64::try_from(tokens).unwrap_or(u64::MAX);
        let beside = size(now).saturating_sub(self.available);
        Self {
            available: size(next).saturating_sub(beside),
            ..self
        }
    }

    /// Whether the history is longer than the room there is for it.
    #[must_use]
    pub const fn is_too_long(self) -> bool {
        self.used > self.available
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_history_is_measured_against_a_smaller_window() {
        // Ten of the hundred are taken by what goes beside it, which leaves
        // thirty of the forty.
        let room = |used| HistoryRoom {
            used,
            available: 90,
        };
        assert_eq!(room(30).in_a_window_of(40, 100).available, 30);
        assert!(!room(30).in_a_window_of(40, 100).is_too_long());
        assert!(room(31).in_a_window_of(40, 100).is_too_long());
        // What goes beside it is more than the smaller one has at all.
        assert!(room(1).in_a_window_of(5, 100).is_too_long());
        // Nothing changes with a model of the same size.
        assert_eq!(room(30).in_a_window_of(100, 100), room(30));
    }

    #[test]
    fn a_model_no_runtime_has_yet_is_compared_like_any_other() {
        let now = provider("now", ProviderLocation::ThisMachine, None);
        let next = ProviderInfo::of("plan", &ProviderConfig::chatgpt_plan("gpt-5.2"));
        let own = SamplingParams::new().with_temperature(0.2);
        let means = now.moving_to(&next, &own);
        assert!(means.contains(&MoveMeans::TemperatureRefused(0.2)));
        assert!(matches!(means[0], MoveMeans::SentElsewhere { .. }));
    }
    use crate::memory::ContextWindowSource;

    fn provider(name: &str, location: ProviderLocation, window: Option<usize>) -> ProviderInfo {
        ProviderInfo {
            name: name.to_string(),
            model: format!("{name}-model"),
            service: name.to_string(),
            is_default: false,
            location,
            context_window: window.map(|tokens| (tokens, ContextWindowSource::Default)),
            reasoning_efforts: vec![ReasoningEffort::Low, ReasoningEffort::High],
            thinking: None,
            uses_chatgpt_plan: false,
        }
    }

    fn hosted(host: &str) -> ProviderLocation {
        ProviderLocation::Hosted {
            host: host.to_string(),
        }
    }

    fn network(host: &str) -> ProviderLocation {
        ProviderLocation::PrivateNetwork {
            host: host.to_string(),
        }
    }

    #[test]
    fn a_move_says_where_the_conversation_goes_unless_it_stays_or_comes_home() {
        let places = [
            ProviderLocation::ThisMachine,
            network("archie"),
            hosted("api.example.com"),
            hosted("api.example.org"),
        ];
        let own = SamplingParams::new();
        for from in &places {
            for to in &places {
                let now = provider("now", from.clone(), None);
                let next = provider("next", to.clone(), None);
                let expected = if from == to || *to == ProviderLocation::ThisMachine {
                    Vec::new()
                } else {
                    vec![MoveMeans::SentElsewhere {
                        from: from.clone(),
                        to: to.clone(),
                    }]
                };
                assert_eq!(now.moving_to(&next, &own), expected, "{from:?} to {to:?}");
            }
        }
    }

    /// Two clients that an application supplied can go anywhere.
    #[test]
    fn places_nobody_can_name_are_one_only_for_the_same_provider() {
        let one = provider("one", ProviderLocation::Unknown, None);
        let other = provider("other", ProviderLocation::Unknown, None);
        let own = SamplingParams::new();
        assert!(one.moving_to(&one, &own).is_empty());
        assert_eq!(one.moving_to(&other, &own).len(), 1);
    }

    #[test]
    fn only_a_smaller_window_that_is_known_is_said() {
        let here = |window| provider("p", ProviderLocation::ThisMachine, window);
        let own = SamplingParams::new();
        assert_eq!(
            here(Some(100)).moving_to(&here(Some(40)), &own),
            [MoveMeans::LessRoom { from: 100, to: 40 }]
        );
        for (from, to) in [(Some(40), Some(100)), (Some(40), None), (None, Some(40))] {
            assert!(here(from).moving_to(&here(to), &own).is_empty());
        }
    }

    #[test]
    fn what_the_conversation_sends_itself_has_to_fit() {
        let now = provider("now", ProviderLocation::ThisMachine, None);
        let mut plan = provider("plan", ProviderLocation::ThisMachine, None);
        plan.uses_chatgpt_plan = true;
        let own = SamplingParams::new()
            .with_temperature(0.2)
            .with_reasoning_effort(ReasoningEffort::Medium);
        assert_eq!(
            now.moving_to(&plan, &own),
            [
                MoveMeans::EffortRefused(ReasoningEffort::Medium),
                MoveMeans::TemperatureRefused(0.2)
            ]
        );
        let own = own.with_reasoning_effort(ReasoningEffort::High);
        assert!(plan.moving_to(&now, &own).is_empty());
    }
}
