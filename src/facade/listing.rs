//! What a provider's service says it has, for a person to pick from.
//!
//! The [registry](super::registry) owns the answers, one for each entry of
//! the configuration. A service is asked only when somebody wants its list,
//! never at a launch, and each list says when it was made and where it came
//! from. When a service can't be asked, the answer says why, and carries the
//! last list there was.

use crate::clock::EventTime;
use crate::llm::ListedModel;
use crate::providers::{ProviderInfo, ProviderLocation};
use crate::remedy::Remedy;
use acton_reactive::prelude::*;
use std::collections::HashMap;

/// Asks which models a provider's service has.
///
/// Send it to [`ActonAI::provider_registry`](super::ActonAI::provider_registry)
/// when a person opens a list of models. The service is asked each time, with
/// the provider's key or sign-in, and answers with a [`ProviderModels`].
/// [`ActonAI::list_models`](super::ActonAI::list_models) sends this.
#[acton_message]
#[non_exhaustive]
pub struct ListProviderModels {
    /// The provider's name in the runtime. A further model of a provider
    /// asks for the models of that provider.
    pub provider: String,
}

impl ListProviderModels {
    /// Asks for the models of `provider`'s service.
    #[must_use]
    pub fn new(provider: impl Into<String>) -> Self {
        Self {
            provider: provider.into(),
        }
    }
}

impl Request for ListProviderModels {
    type Response = ProviderModels;
}

/// What became of a [`ListProviderModels`].
#[acton_message]
#[derive(PartialEq, Eq)]
#[non_exhaustive]
pub struct ProviderModels {
    /// The entry of the configuration the list is for, which
    /// [`AddModel`](super::AddModel) takes.
    pub provider: String,
    /// The list, or why there is none.
    pub listed: Result<ModelList, NotListed>,
}

/// The models a service said it has.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModelList {
    /// The models that can chat, in the order the service gave them. What
    /// is known to be for other work, such as embeddings, is left out.
    pub models: Vec<ListedModel>,
    /// When the service said so.
    pub at: EventTime,
    /// Where the service is.
    pub from: ProviderLocation,
}

impl ModelList {
    /// The models that `providers`, the runtime's, don't include yet.
    ///
    /// `provider` is the entry the list is for. Each of these can be
    /// [added](super::ActonAI::add_model) to it; the others are chosen by
    /// the name they already have.
    pub fn not_added<'a>(
        &'a self,
        provider: &'a str,
        providers: &'a [ProviderInfo],
    ) -> impl Iterator<Item = &'a ListedModel> {
        self.models.iter().filter(move |listed| {
            !providers
                .iter()
                .any(|one| one.service == provider && one.model == listed.name)
        })
    }
}

/// Why there is no list of a service's models.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct NotListed {
    /// Why, in a sentence to show a person as it is.
    pub why: String,
    /// What a person can do about it, when there is something.
    pub remedy: Option<Remedy>,
    /// The last list the service gave in this run, which may be out of
    /// date.
    pub last: Option<ModelList>,
}

/// Asks a provider actor for the models of its service.
#[acton_message]
pub(crate) struct AskService {
    /// The entry the answer is for.
    pub(crate) entry: String,
}

/// Answers an [`AskService`].
#[acton_message]
pub(crate) struct ServiceAnswered {
    pub(crate) entry: String,
    /// `None` when the client can't say.
    pub(crate) outcome: Result<Option<Vec<ListedModel>>, Unanswered>,
}

/// Why a service gave no list.
#[derive(Debug, Clone)]
pub(crate) struct Unanswered {
    pub(crate) why: String,
    pub(crate) remedy: Option<Remedy>,
}

/// The lists a runtime has, and who waits for one.
#[derive(Debug, Default)]
pub(super) struct Lists {
    last: HashMap<String, ModelList>,
    waiting: HashMap<String, Vec<OutboundEnvelope>>,
}

impl Lists {
    /// Notes that `asker` waits for the list of `entry`. Returns whether its
    /// service has to be asked, which it isn't twice at once.
    pub(super) fn wait(&mut self, entry: &str, asker: OutboundEnvelope) -> bool {
        let waiting = self.waiting.entry(entry.to_string()).or_default();
        waiting.push(asker);
        waiting.len() == 1
    }

    /// Takes a service's answer: what to say, and to whom.
    pub(super) fn answered(
        &mut self,
        said: ServiceAnswered,
        at: EventTime,
        from: ProviderLocation,
    ) -> (ProviderModels, Vec<OutboundEnvelope>) {
        let ServiceAnswered { entry, outcome } = said;
        let last = self.last.get(&entry).cloned();
        let listed = match outcome {
            Ok(Some(models)) => {
                let models = crate::first_model::nameable(models);
                let list = ModelList { models, at, from };
                self.last.insert(entry.clone(), list.clone());
                Ok(list)
            }
            Ok(None) => Err(NotListed {
                why: format!("'{entry}' is reached with a client that can't list its models."),
                remedy: None,
                last,
            }),
            Err(Unanswered { why, remedy }) => Err(NotListed { why, remedy, last }),
        };
        let askers = self.waiting.remove(&entry).unwrap_or_default();
        let provider = entry;
        (ProviderModels { provider, listed }, askers)
    }
}
