//! Whom the runs ask, and how that differs from whom the turn asked.

use serde_json::Value;

use super::NeedsYes;
use crate::config::ActonAIConfig;
use crate::facade::ActonAI;
use crate::providers::{ProviderInfo, ProviderLocation};
use crate::record::{RoundRecord, RunRecord};

/// What a turn asked, as far as its record says.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct TurnAsked {
    /// The provider, by the name it had then. `None` for a turn that asked
    /// no model.
    pub provider: Option<String>,
    /// The model.
    pub model: Option<String>,
    /// Where the turn was sent. `None` when the record doesn't say.
    pub location: Option<ProviderLocation>,
}

/// Whom the runs of a plan ask.
#[derive(Debug, Clone)]
pub(super) struct Whom {
    /// The provider the runs ask.
    pub(super) asks: ProviderInfo,
    /// What answered the turn first.
    pub(super) turn: TurnAsked,
    /// Where the turn was sent: the provider's name and its place, as far
    /// as the record says, of each request.
    went: Vec<(String, Option<ProviderLocation>)>,
}

impl Whom {
    /// Chooses the provider for runs of the turn that `record` is of: the
    /// one that serves the same model in the same place, or else the one of
    /// the same name, or else the default. `None` for a runtime without
    /// any.
    pub(super) fn of(ai: &ActonAI, record: &RunRecord) -> Option<Self> {
        let rounds = || {
            let rounds = record.rounds.iter();
            rounds.filter(|round| round.delegated_by.is_none())
        };
        let written = Written::read(record);
        let turn = rounds().next().map(|round| TurnAsked {
            provider: Some(round.provider.clone()),
            model: Some(round.model.clone()).filter(|model| !model.is_empty()),
            location: written.location_of(round),
        });
        let turn = turn.unwrap_or_default();

        let providers = ai.providers();
        let named = |info: &&ProviderInfo| turn.provider.as_ref() == Some(&info.name);
        let same = |info: &&ProviderInfo| {
            turn.model.as_ref() == Some(&info.model) && is_at(turn.location.as_ref(), info)
        };
        let asks = providers
            .iter()
            .find(|info| named(info) && same(info))
            .or_else(|| providers.iter().find(same))
            .or_else(|| providers.iter().find(named))
            .or_else(|| providers.iter().find(|info| info.is_default))?
            .clone();
        // A turn that went on with a stand-in was sent there too.
        let went = rounds()
            .map(|round| (round.provider.clone(), written.location_of(round)))
            .collect();
        Some(Self { asks, turn, went })
    }

    /// Whether `asks` is a service that the turn was not sent to.
    fn is_elsewhere(&self, asks: &ProviderInfo) -> bool {
        let was_there = self.went.iter().any(|(provider, there)| match there {
            // Two that nobody knows the place of are one when it is the same
            // provider.
            Some(ProviderLocation::Unknown) => {
                asks.location == ProviderLocation::Unknown && *provider == asks.name
            }
            Some(there) => *there == asks.location,
            None => false,
        });
        asks.location != ProviderLocation::ThisMachine && !was_there
    }

    /// Whether the runs ask another model than the turn did.
    pub(super) fn is_another_model(&self) -> bool {
        let model = self.turn.model.as_ref();
        model.is_some_and(|model| *model != self.asks.model)
    }

    /// Why the person has to agree to it, when a second set of runs asks
    /// `now`.
    pub(super) fn needs_yes(&self, now: Option<&ProviderInfo>) -> impl Iterator<Item = NeedsYes> {
        let elsewhere = self.is_elsewhere(&self.asks);
        let elsewhere = elsewhere || now.is_some_and(|now| self.is_elsewhere(now));
        [
            (elsewhere, NeedsYes::GoesElsewhere),
            (self.is_another_model(), NeedsYes::AnotherModel),
        ]
        .into_iter()
        .filter_map(|(holds, reason)| holds.then_some(reason))
    }
}

/// Whether a turn that was sent to `location` was sent where `info` is.
fn is_at(location: Option<&ProviderLocation>, info: &ProviderInfo) -> bool {
    location == Some(&info.location)
}

/// The providers as the configuration in a record has them. It says where a
/// request went in records that don't say it of each request.
struct Written(Option<ActonAIConfig>);

impl Written {
    fn read(record: &RunRecord) -> Self {
        let config: &Value = &record.meta["config"]["effective"];
        let config = serde_json::from_value::<ActonAIConfig>(config.clone());
        Self(config.ok().map(|config| config.expanded()))
    }

    fn location_of(&self, round: &RoundRecord) -> Option<ProviderLocation> {
        round.location.clone().or_else(|| {
            let provider = self.0.as_ref()?.providers.get(&round.provider)?;
            Some(ProviderLocation::of(&provider.to_provider_config()))
        })
    }
}
