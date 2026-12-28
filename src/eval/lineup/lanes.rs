//! Which candidates may run side by side.
//!
//! Candidates that share something wait for each other in a lane. A lane
//! runs one of them to its end and then the next, and the lanes run side by
//! side.

use crate::accounting::BudgetStatus;
use crate::providers::{ProviderInfo, ProviderLocation};

/// What candidates share, so that they run one after another.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum WhyInTurn {
    /// Their models are on this machine, and would take its time and memory
    /// from each other.
    ThisMachine,
    /// Their models are on one other machine.
    OneHost {
        /// The machine.
        host: String,
    },
    /// They are asked through one provider entry, whose limit on requests
    /// holds for all of them together.
    OneProvider {
        /// The entry's name.
        name: String,
    },
    /// They spend under one cap. Side by side all of them would stop where
    /// it is reached, with no result. One after another, what there is pays
    /// for whole results.
    OneCap {
        /// The setting that holds it, as the steps of its key in the
        /// configuration: see
        /// [`cap_setting`](crate::error::ActonAIError::cap_setting).
        setting: Vec<String>,
    },
}

/// Candidates that run one after another, by their place among all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Lane {
    pub(super) candidates: Vec<usize>,
    /// What any two of them share.
    pub(super) why: Vec<WhyInTurn>,
}

/// What `provider` could have in common with another candidate's.
/// `has_price` says whether what it uses counts in dollars.
pub(super) fn shares(
    provider: &ProviderInfo,
    has_price: bool,
    caps: Option<&BudgetStatus>,
) -> Vec<WhyInTurn> {
    let mut shares = vec![match &provider.location {
        ProviderLocation::ThisMachine => WhyInTurn::ThisMachine,
        ProviderLocation::PrivateNetwork { host } => WhyInTurn::OneHost { host: host.clone() },
        ProviderLocation::Hosted { .. } | ProviderLocation::Unknown => WhyInTurn::OneProvider {
            name: provider.service.clone(),
        },
    }];
    let Some(caps) = caps else {
        return shares;
    };
    let mut cap = |setting: &[&str]| {
        let steps = ["budget"].iter().chain(setting);
        let setting = steps.map(ToString::to_string).collect();
        let cap = WhyInTurn::OneCap { setting };
        if !shares.contains(&cap) {
            shares.push(cap);
        }
    };
    if has_price && caps.total.is_some() {
        cap(&["total_usd"]);
    }
    for name in [&provider.name, &provider.service] {
        if has_price && caps.providers.contains_key(name) {
            cap(&["providers", name]);
        }
        if caps.provider_tokens.contains_key(name) {
            cap(&["provider_tokens", name]);
        }
    }
    if provider.uses_chatgpt_plan && !caps.shared_tokens.is_empty() {
        cap(&["chatgpt_tokens"]);
    }
    shares
}

/// Parts candidates into lanes, given what each could share. Two that share
/// anything are in one lane, also through a third.
pub(super) fn lanes(candidates: &[Vec<WhyInTurn>]) -> Vec<Lane> {
    let mut lanes: Vec<Vec<usize>> = Vec::new();
    for (at, shares) in candidates.iter().enumerate() {
        let meets = |lane: &Vec<usize>| {
            let mut others = lane.iter().flat_map(|other| &candidates[*other]);
            others.any(|theirs| shares.contains(theirs))
        };
        let (met, mut apart): (Vec<_>, Vec<_>) = lanes.into_iter().partition(meets);
        let mut lane: Vec<usize> = met.into_iter().flatten().chain([at]).collect();
        lane.sort_unstable();
        apart.push(lane);
        lanes = apart;
    }
    lanes.sort_unstable();
    lanes
        .into_iter()
        .map(|lane| {
            let mut why: Vec<WhyInTurn> = Vec::new();
            for (place, at) in lane.iter().enumerate() {
                for shared in &candidates[*at] {
                    let again = lane[..place]
                        .iter()
                        .any(|it| candidates[*it].contains(shared));
                    if again && !why.contains(shared) {
                        why.push(shared.clone());
                    }
                }
            }
            Lane {
                candidates: lane,
                why,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::from_str;

    /// The providers of this configuration, each with whether it has a price.
    fn providers(names: &[&str], caps: Option<&BudgetStatus>) -> Vec<Vec<WhyInTurn>> {
        let config = from_str(
            r#"
            [providers.ollama]
            type = "ollama"
            model = "gemma"
            [providers.llama]
            type = "openai-compatible"
            model = "qwen"
            base_url = "http://127.0.0.1:18892/v1"
            [providers.box]
            type = "openai-compatible"
            model = "big"
            base_url = "http://box.local:8080/v1"
            [providers.luna]
            type = "openai"
            model = "luna"
            api_key = "made-up"
            [providers.luna.models."luna-small"]
            [providers.claude]
            type = "anthropic"
            model = "sonnet"
            api_key = "made-up"
            "#,
        )
        .expect("the configuration reads");
        let infos = config.provider_infos();
        let find = |name: &&str| {
            let info = infos.iter().find(|info| info.name == **name);
            let info = info.unwrap_or_else(|| panic!("{name}: {infos:?}"));
            shares(
                info,
                info.service == "luna" || info.service == "claude",
                caps,
            )
        };
        names.iter().map(find).collect()
    }

    fn parted(names: &[&str], caps: Option<&BudgetStatus>) -> Vec<Vec<usize>> {
        let lanes = lanes(&providers(names, caps));
        lanes.into_iter().map(|lane| lane.candidates).collect()
    }

    fn setting(steps: &[&str]) -> WhyInTurn {
        let setting = steps.iter().map(ToString::to_string).collect();
        WhyInTurn::OneCap { setting }
    }

    #[test]
    fn models_on_one_machine_wait_for_each_other_and_hosted_ones_do_not() {
        let names = ["ollama", "claude", "llama", "box", "luna"];
        assert_eq!(
            parted(&names, None),
            [vec![0, 2], vec![1], vec![3], vec![4]]
        );
        let lanes = lanes(&providers(&names, None));
        assert_eq!(lanes[0].why, [WhyInTurn::ThisMachine]);
        assert_eq!(lanes[1].why, []);
        // One provider entry has one limit on requests, whichever model.
        assert_eq!(
            parted(&["luna", "claude", "luna/luna-small"], None),
            [vec![0, 2], vec![1]]
        );
    }

    #[test]
    fn what_spends_under_one_cap_runs_in_turn() {
        let names = ["claude", "ollama", "luna"];
        let mut caps = BudgetStatus::default();
        assert_eq!(parted(&names, Some(&caps)).len(), 3);

        // The local model has no price, so it takes nothing from the cap.
        caps.total = Some(Default::default());
        assert_eq!(parted(&names, Some(&caps)), [vec![0, 2], vec![1]]);
        let lanes = lanes(&providers(&names, Some(&caps)));
        assert_eq!(lanes[0].why, [setting(&["budget", "total_usd"])]);

        // A cap on one provider is shared by nobody else.
        let mut caps = BudgetStatus::default();
        caps.providers.insert("luna".into(), Default::default());
        assert_eq!(parted(&names, Some(&caps)).len(), 3);
        let both = ["luna", "luna/luna-small"];
        let lanes = super::lanes(&providers(&both, Some(&caps)));
        let one = WhyInTurn::OneProvider {
            name: "luna".into(),
        };
        assert_eq!(
            lanes[0].why,
            [one, setting(&["budget", "providers", "luna"])]
        );
    }

    #[test]
    fn two_that_share_something_with_a_third_are_in_its_lane() {
        let host = |host: &str| WhyInTurn::OneHost { host: host.into() };
        let candidates = [
            vec![host("a")],
            vec![host("b")],
            vec![host("c")],
            vec![host("a"), host("b")],
        ];
        let lanes = lanes(&candidates);
        let parts: Vec<_> = lanes.iter().map(|lane| lane.candidates.clone()).collect();
        assert_eq!(parts, [vec![0, 1, 3], vec![2]]);
        assert_eq!(lanes[0].why, [host("a"), host("b")]);
    }
}
