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
use std::time::Duration;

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
    /// Tells this question from a later one.
    pub(crate) asked: u64,
}

/// Answers an [`AskService`].
#[acton_message]
pub(crate) struct ServiceAnswered {
    pub(crate) entry: String,
    /// The question's own number.
    pub(crate) asked: u64,
    /// `None` when the client can't say.
    pub(crate) outcome: Result<Option<Vec<ListedModel>>, Unanswered>,
}

/// Why a service gave no list.
#[derive(Debug, Clone)]
pub(crate) struct Unanswered {
    pub(crate) why: String,
    pub(crate) remedy: Option<Remedy>,
}

/// The service asked last has had its time. Its provider's actor may have
/// been restarted meanwhile, and then no answer comes.
#[acton_message]
pub(super) struct Unheard {
    pub(super) entry: String,
    pub(super) asked: u64,
}

/// How long a service has: longer than any client lets it take, and less
/// than [`ActonAI::list_models`](super::ActonAI::list_models) waits.
pub(super) const ANSWER_LIMIT: Duration = Duration::from_secs(20);

/// The lists a runtime has, and who waits for one.
#[derive(Debug, Default)]
pub(super) struct Lists {
    last: HashMap<String, ModelList>,
    waiting: HashMap<String, Waiting>,
    /// How many questions were sent.
    asked: u64,
}

/// A question that is out.
#[derive(Debug)]
struct Waiting {
    asked: u64,
    askers: Vec<OutboundEnvelope>,
}

impl Lists {
    /// Notes that `asker` waits for the list of `entry`. Returns the number
    /// of the question when its service has to be asked, which it isn't
    /// twice at once.
    pub(super) fn wait(&mut self, entry: &str, asker: OutboundEnvelope) -> Option<u64> {
        if let Some(waiting) = self.waiting.get_mut(entry) {
            waiting.askers.push(asker);
            return None;
        }
        self.asked += 1;
        let waiting = Waiting {
            asked: self.asked,
            askers: vec![asker],
        };
        self.waiting.insert(entry.to_string(), waiting);
        Some(self.asked)
    }

    /// Those who wait for the answer to the question `asked`. Nobody does
    /// when it was given up on, or answered.
    fn askers(&mut self, entry: &str, asked: u64) -> Vec<OutboundEnvelope> {
        match self.waiting.get(entry) {
            Some(waiting) if waiting.asked == asked => self
                .waiting
                .remove(entry)
                .map(|waiting| waiting.askers)
                .unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    /// Gives up on a service: what to say, and to whom.
    pub(super) fn unheard(
        &mut self,
        Unheard { entry, asked }: Unheard,
    ) -> (ProviderModels, Vec<OutboundEnvelope>) {
        let askers = self.askers(&entry, asked);
        let listed = Err(NotListed {
            why: format!("'{entry}' did not answer when it was asked for its models."),
            remedy: None,
            last: self.last.get(&entry).cloned(),
        });
        let provider = entry;
        (ProviderModels { provider, listed }, askers)
    }

    /// Whether the last list of `entry` has `model`. `None` when it gave
    /// none in this run.
    pub(super) fn has(&self, entry: &str, model: &str) -> Option<bool> {
        let list = self.last.get(entry)?;
        Some(list.models.iter().any(|listed| listed.name == model))
    }

    /// Takes a service's answer: what to say, and to whom.
    pub(super) fn answered(
        &mut self,
        said: ServiceAnswered,
        at: EventTime,
        from: ProviderLocation,
    ) -> (ProviderModels, Vec<OutboundEnvelope>) {
        let ServiceAnswered {
            entry,
            asked,
            outcome,
        } = said;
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
        // A list that comes too late is still the newest there is.
        let askers = self.askers(&entry, asked);
        let provider = entry;
        (ProviderModels { provider, listed }, askers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::ListedModel;

    fn answer(asked: u64, name: &str) -> ServiceAnswered {
        ServiceAnswered {
            entry: "claude".to_string(),
            asked,
            outcome: Ok(Some(vec![ListedModel::named(name)])),
        }
    }

    fn list(said: ServiceAnswered, lists: &mut Lists) -> (ProviderModels, usize) {
        let (answer, askers) = lists.answered(
            said,
            EventTime::parse_rfc3339("2026-01-01T00:00:00Z").expect("a time"),
            ProviderLocation::Unknown,
        );
        (answer, askers.len())
    }

    /// A provider that was restarted while it was asked never answers.
    /// Whoever waits is told, and the next question goes out.
    #[tokio::test]
    async fn a_service_that_never_answers_is_given_up_on_and_asked_again() {
        let mut app = ActonApp::launch_async().await;
        let asker = app.new_actor::<Nobody>().start().await;
        let ask = || OutboundEnvelope::new(asker.reply_address(), Default::default());
        let mut lists = Lists::default();
        let unheard = |asked| Unheard {
            entry: "claude".to_string(),
            asked,
        };

        assert_eq!(lists.wait("claude", ask()), Some(1));
        assert_eq!(lists.wait("claude", ask()), None, "it is being asked");
        assert_eq!(lists.has("claude", "opus"), None);
        let (told, askers) = lists.unheard(unheard(1));
        assert_eq!(askers.len(), 2);
        let none = told.listed.expect_err("no list");
        assert!(none.why.contains("did not answer"), "{}", none.why);
        assert_eq!(none.last, None);

        // The next question is a new one, which neither the first one's
        // limit nor its late answer ends.
        assert_eq!(lists.wait("claude", ask()), Some(2));
        assert_eq!(lists.unheard(unheard(1)).1.len(), 0);
        assert_eq!(list(answer(1, "opus"), &mut lists).1, 0);
        assert_eq!(lists.has("claude", "opus"), Some(true), "it is a list");
        assert_eq!(lists.has("claude", "opuss"), Some(false));

        let (told, askers) = lists.unheard(unheard(2));
        assert_eq!(askers.len(), 1);
        let last = told
            .listed
            .expect_err("no list")
            .last
            .expect("the late one");
        assert_eq!(last.models[0].name, "opus");

        assert_eq!(lists.wait("claude", ask()), Some(3));
        assert_eq!(list(answer(3, "haiku"), &mut lists).1, 1);
        assert_eq!(lists.unheard(unheard(3)).1.len(), 0, "it was answered");
        app.shutdown_all().await.expect("a clean shutdown");
    }

    #[acton_actor]
    struct Nobody;
}
