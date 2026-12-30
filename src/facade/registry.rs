//! The registry of a runtime's providers.
//!
//! One actor owns which providers there are. A launch hands it the ones it
//! started; it publishes them as a [`Roster`] and takes further models of
//! them while the runtime runs, when a person or the program sends
//! [`AddModel`].
//!
//! A model that is added has to be known before a conversation can be moved
//! to it: to the accountant, so that its first request counts under the cap
//! of its provider, to the limits keeper, so that a turn has a window, and
//! to the configuration keeper, so that its settings can be changed. The
//! registry tells them one after another, by message, and publishes the
//! model when each has answered. Until then nothing outside can name it, and
//! when one refuses, it was never there.
//!
//! Nothing is written to a file here. Whether to save the model is a second
//! step, and the front end's to take: a change of settings like any other.

use super::listing::{
    AskService, ListProviderModels, Lists, NotListed, ProviderModels, ServiceAnswered, Unheard,
    ANSWER_LIMIT,
};
use super::roster::{Roster, Running};
use super::{limits, setting_refused, CheckedEffort, WindowSeed};
use crate::accounting::actor::{CountModel, ModelCounted, PriceOf};
use crate::clock::{TimeSource, WaitClock};
use crate::config::keeper::{ModelSettings, ModelSettingsAre, ModelTaken};
use crate::config::redact::Unprinted;
use crate::config::{model_name, Caller, ModelFileConfig};
use crate::llm::outages::Outages;
use crate::llm::{
    InitLLMProvider, JoinOutages, LLMProvider, ProviderConfig, ProviderType, ReasoningEffort,
    ShareLimit,
};
use crate::providers::{check_effort, ProviderFacts, ProviderLocation};
use acton_reactive::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::watch;

/// Adds a further model of a provider to a runtime while it runs.
///
/// It is reached at the provider's address with the provider's key or
/// sign-in, and is called `PROVIDER/MODEL` from then on, as if it had been in
/// the configuration at the start. What the configuration says of it is taken
/// from there, and the rest from the provider, but for its price and its
/// window.
///
/// Nothing is saved: the next start doesn't know the model. A front end that
/// keeps it sends the configuration keeper a change that sets its table,
/// `providers.PROVIDER.models.MODEL`, as well.
///
/// Answered with a [`ModelAdded`]. A model that runs already is answered at
/// once. [`ActonAI::add_model`](super::ActonAI::add_model) sends this.
#[acton_message]
#[non_exhaustive]
pub struct AddModel {
    /// The provider's name in the configuration.
    pub provider: String,
    /// The model, as the provider's service calls it.
    pub model: String,
    /// Who asks. The model behind a conversation may not.
    pub by: Caller,
}

impl AddModel {
    /// Asks for `model` of `provider`, on behalf of `by`.
    #[must_use]
    pub fn new(provider: impl Into<String>, model: impl Into<String>, by: Caller) -> Self {
        Self {
            provider: provider.into(),
            model: model.into(),
            by,
        }
    }
}

impl Request for AddModel {
    type Response = ModelAdded;
}

/// What became of an [`AddModel`].
#[acton_message]
#[derive(PartialEq, Eq)]
#[non_exhaustive]
pub enum ModelAdded {
    /// The model runs, and a conversation can be moved to it.
    Added {
        /// What it is called wherever a provider's name is taken.
        name: String,
        /// What there is to say about it, each a sentence: that its context
        /// window is small to work in, or that it doesn't take the
        /// provider's reasoning effort.
        notices: Vec<String>,
        /// Whether the model is on the last list its provider's service
        /// [gave](super::ListProviderModels). `Some(false)` may be a name
        /// that was typed wrong, though some services list less than they
        /// serve. `None` when there is no list.
        listed: Option<bool>,
    },
    /// It was not added, and nothing changed.
    Refused {
        /// Why, in sentences to show a person as they are.
        why: String,
    },
}

/// A runtime has more providers than before.
///
/// Broadcast when a model was [added](AddModel), so that a list of models on
/// a screen can be drawn again.
#[acton_message]
#[derive(PartialEq, Eq)]
#[non_exhaustive]
pub struct ProvidersChanged {
    /// The names of the new ones.
    pub added: Vec<String>,
}

/// What a launch hands to the registry.
pub(crate) struct Founding {
    pub(crate) publish: watch::Sender<Arc<Roster>>,
    /// What each provider was started with, but for those whose client the
    /// application supplied: such a client serves the one model it was made
    /// for.
    pub(crate) entries: HashMap<String, ProviderConfig>,
    /// Who counts the requests of each entry that has a rate limit.
    pub(crate) pacers: HashMap<String, Lent>,
    /// The entries whose models ask theirs already.
    pub(crate) shared: BTreeSet<String>,
    #[cfg(any(feature = "tls-ring", feature = "fips"))]
    pub(crate) chatgpt: Option<crate::chatgpt::ChatGpt>,
    pub(crate) limits_keeper: ActorHandle,
    pub(crate) limits: watch::Receiver<Arc<limits::Limits>>,
    pub(crate) config_keeper: ActorHandle,
    pub(crate) accountant: Option<ActorHandle>,
    /// Dates the lists of models.
    pub(crate) time: TimeSource,
    /// What a provider measures its limits and its breaker by.
    pub(crate) wait_clock: WaitClock,
    /// Who counts the failures of the providers together with other
    /// runtimes'.
    pub(crate) outages: Option<Outages>,
}

/// A model on its way in.
#[derive(Debug)]
struct Coming {
    entry: String,
    model: String,
    askers: Vec<OutboundEnvelope>,
    /// Settled once the configuration keeper has said what it holds.
    made: Option<Made>,
    /// Its actor, once it was started.
    handle: Option<ActorHandle>,
}

/// What a model on its way in will run as.
#[derive(Debug)]
struct Made {
    config: Unprinted<ProviderConfig>,
    facts: ProviderFacts,
    own: ModelFileConfig,
    notices: Vec<String>,
}

/// The actors that have to know a model before it runs.
#[derive(Debug, Clone)]
struct Peers {
    limits_keeper: ActorHandle,
    config_keeper: ActorHandle,
    accountant: Option<ActorHandle>,
}

/// Owns which providers a runtime has.
#[acton_actor(no_default)]
#[derive(Default)]
pub(crate) struct ProviderRegistry {
    publish: Option<watch::Sender<Arc<Roster>>>,
    entries: Unprinted<HashMap<String, ProviderConfig>>,
    pacers: HashMap<String, Lent>,
    /// The entries with a rate limit that several models share.
    shared: BTreeSet<String>,
    #[cfg(any(feature = "tls-ring", feature = "fips"))]
    chatgpt: Option<crate::chatgpt::ChatGpt>,
    peers: Option<Peers>,
    limits: Option<watch::Receiver<Arc<limits::Limits>>>,
    /// Starts the actor of a new provider.
    runtime: Option<ActorRuntime>,
    /// By the name each will have.
    coming: BTreeMap<String, Coming>,
    /// What the services said they have.
    lists: Lists,
    time: TimeSource,
    wait_clock: WaitClock,
    /// Who counts the failures of every provider, once this runtime does so
    /// together with another.
    outages: Option<Outages>,
}

/// Asks for the rate limits of a runtime, for one that works beside it. The
/// answer comes once every provider here counts with the same pacer.
#[acton_message]
pub(crate) struct LendLimits;

/// Reply to [`LendLimits`].
#[acton_message]
pub(crate) struct LimitsLent {
    /// By the entry each is of.
    pub(crate) limits: HashMap<String, Lent>,
}

/// Who counts the requests of one entry, and what they are held to.
#[derive(Debug, Clone)]
pub(crate) struct Lent {
    pub(crate) service: ProviderType,
    pub(crate) per_minute: u32,
    pub(crate) pacer: ActorHandle,
}

impl Lent {
    /// Whether the requests of a provider with `config`, which has the same
    /// name, count here too: it asks the same service under the same limit.
    pub(crate) fn is_for(&self, config: &ProviderConfig) -> bool {
        self.service == config.provider_type
            && self.per_minute == config.rate_limit.requests_per_minute
    }
}

impl Request for LendLimits {
    type Response = LimitsLent;
}

/// Asks who counts the failures of this runtime's providers, for a runtime
/// that works beside it. One that counted them alone has an actor do it from
/// then on. The answer comes once every provider here goes by that.
#[acton_message]
pub(crate) struct LendOutages;

/// Reply to [`LendOutages`].
#[acton_message]
pub(crate) struct OutagesLent(pub(crate) Outages);

impl Request for LendOutages {
    type Response = OutagesLent;
}

/// The actor of a model on its way in runs.
#[acton_message]
struct ActorStarted {
    name: String,
    handle: ActorHandle,
}

/// What a handler leaves to be awaited.
type Doing = Pin<Box<dyn Future<Output = ()> + Send + 'static>>;

/// The first step for a model that was asked for.
enum Step {
    /// There is something to answer at once.
    Answer(ModelAdded),
    /// It is on its way in, and this asker hears of it.
    Wait,
    /// The configuration keeper is asked what it holds of it.
    LookUp(ModelSettings),
}

impl ProviderRegistry {
    pub(crate) async fn spawn(runtime: &mut ActorRuntime, founding: Founding) -> ActorHandle {
        let mut builder = runtime.new_actor_with_name::<Self>("provider_registry".to_string());
        builder.model = Self {
            publish: Some(founding.publish),
            entries: founding.entries.into(),
            pacers: founding.pacers,
            shared: founding.shared,
            #[cfg(any(feature = "tls-ring", feature = "fips"))]
            chatgpt: founding.chatgpt,
            peers: Some(Peers {
                limits_keeper: founding.limits_keeper,
                config_keeper: founding.config_keeper,
                accountant: founding.accountant,
            }),
            limits: Some(founding.limits),
            runtime: Some(runtime.clone()),
            coming: BTreeMap::new(),
            lists: Lists::default(),
            time: founding.time,
            wait_clock: founding.wait_clock,
            outages: founding.outages,
        };

        builder.mutate_on::<AddModel>(|actor, ctx| {
            let asker = ctx.reply_envelope();
            match actor.model.asked(ctx.message(), &asker) {
                Step::Answer(answer) => Reply::pending(async move { asker.send(answer).await }),
                Step::Wait => Reply::ready(),
                Step::LookUp(ask) => {
                    let peers = actor.model.peers();
                    let to = ctx.new_envelope(&peers.config_keeper.reply_address());
                    Reply::pending(async move { to.send(ask).await })
                }
            }
        });

        builder.mutate_on::<LendLimits>(|actor, ctx| {
            let asker = ctx.reply_envelope();
            let limits = actor.model.pacers.clone();
            let mut to_share = Vec::new();
            for (entry, lent) in &limits {
                to_share.extend(actor.model.share(entry, &lent.pacer));
            }
            Reply::pending(async move {
                for (main, share) in to_share {
                    tell_to_share(&main, share).await;
                }
                asker.send(LimitsLent { limits }).await;
            })
        });

        builder.mutate_on::<LendOutages>(|actor, ctx| {
            let asker = ctx.reply_envelope();
            if let Some(outages) = actor.model.outages.clone() {
                return Reply::pending(async move { asker.send(OutagesLent(outages)).await });
            }
            let Some(mut runtime) = actor.model.runtime.clone() else {
                return Reply::ready();
            };
            let clock = actor.model.wait_clock.clone();
            let (outages, begin) = Outages::prepare(&mut runtime, clock);
            actor.model.outages = Some(outages.clone());
            let providers = actor.model.started_providers();
            Reply::pending(async move {
                begin.await;
                for provider in providers {
                    tell_to_join(&provider, outages.clone()).await;
                }
                asker.send(OutagesLent(outages)).await;
            })
        });

        builder.mutate_on::<ModelSettingsAre>(|actor, ctx| {
            let said = ctx.message().clone();
            let name = said.name.clone();
            let peers = actor.model.peers();
            match actor.model.make(said) {
                Ok(count) => match &peers.accountant {
                    Some(accountant) => {
                        let to = ctx.new_envelope(&accountant.reply_address());
                        Reply::pending(async move { to.send(count).await })
                    }
                    // Nothing is counted, so there is no cap to be under.
                    None => start(actor, name),
                },
                Err(why) => refuse(actor, &name, why),
            }
        });

        builder.mutate_on::<ModelCounted>(|actor, ctx| {
            let ModelCounted { name, refused } = ctx.message().clone();
            match refused {
                Some(why) => refuse(actor, &name, why),
                None => start(actor, name),
            }
        });

        builder.mutate_on::<ActorStarted>(|actor, ctx| {
            let ActorStarted { name, handle } = ctx.message().clone();
            let peers = actor.model.peers();
            let Some(take) = actor.model.started(&name, handle) else {
                return Reply::ready();
            };
            let to = ctx.new_envelope(&peers.limits_keeper.reply_address());
            let (provider, outages) = (take.handle.clone(), actor.model.outages.clone());
            Reply::pending(async move {
                if let Some(outages) = outages {
                    tell_to_join(&provider, outages).await;
                }
                to.send(take).await;
            })
        });

        builder.mutate_on::<limits::ProviderSized>(|actor, ctx| {
            let sized = ctx.message().clone();
            let peers = actor.model.peers();
            let outcome = match sized.outcome {
                Ok(settled) => actor.model.settle(&sized.name, settled),
                Err(why) => return refuse(actor, &sized.name, why),
            };
            let Some((taken, answer, askers)) = outcome else {
                return Reply::ready();
            };
            let broker = actor.broker().clone();
            Reply::pending(async move {
                // Before the askers: a change they send next finds it there.
                peers.config_keeper.send(taken).await;
                broker
                    .broadcast(ProvidersChanged {
                        added: vec![sized.name],
                    })
                    .await;
                for asker in askers {
                    asker.send(answer.clone()).await;
                }
            })
        });

        builder.mutate_on::<ListProviderModels>(|actor, ctx| {
            let asker = ctx.reply_envelope();
            let name = ctx.message().provider.clone();
            let roster = actor.model.roster();
            let Some(running) = roster.get(&name) else {
                let listed = Err(NotListed {
                    why: format!("There is no provider '{name}'."),
                    remedy: None,
                    last: None,
                });
                let provider = name;
                return Reply::pending(async move {
                    asker.send(ProviderModels { provider, listed }).await;
                });
            };
            let entry = running.service.clone();
            let Some(asked) = actor.model.lists.wait(&entry, asker) else {
                return Reply::ready();
            };
            // Fires whether or not the service answers. One that did in
            // time finds nobody waiting, or a later question.
            let unheard = Unheard {
                entry: entry.clone(),
                asked,
            };
            let _limit = actor.handle().send_after(unheard, ANSWER_LIMIT);
            let to = ctx.new_envelope(&running.handle.reply_address());
            Reply::pending(async move { to.send(AskService { entry, asked }).await })
        });

        builder.mutate_on::<Unheard>(|actor, ctx| {
            let (answer, askers) = actor.model.lists.unheard(ctx.message().clone());
            Reply::pending(async move {
                for asker in askers {
                    asker.send(answer.clone()).await;
                }
            })
        });

        builder.mutate_on::<ServiceAnswered>(|actor, ctx| {
            let said = ctx.message().clone();
            let at = actor.model.time.now();
            let from = (actor.model.roster().get(&said.entry))
                .map_or(ProviderLocation::Unknown, |one| one.facts.location.clone());
            let (answer, askers) = actor.model.lists.answered(said, at, from);
            Reply::pending(async move {
                for asker in askers {
                    asker.send(answer.clone()).await;
                }
            })
        });

        builder.start().await
    }

    fn peers(&self) -> Peers {
        self.peers.clone().expect("the launch names them")
    }

    fn roster(&self) -> Arc<Roster> {
        self.publish
            .as_ref()
            .map(|publish| publish.borrow().clone())
            .unwrap_or_default()
    }

    /// What to tell the entry's own model, which counted alone until now.
    /// `None` when it shares its limit already.
    fn share(&mut self, entry: &str, pacer: &ActorHandle) -> Option<(ActorHandle, ShareLimit)> {
        if !self.shared.insert(entry.to_string()) {
            return None;
        }
        let main = self.roster().get(entry)?.handle.clone();
        Some((main, ShareLimit(pacer.clone())))
    }

    /// Every provider whose actor runs, with those on their way in.
    fn started_providers(&self) -> Vec<ActorHandle> {
        let coming = self.coming.values().filter_map(|one| one.handle.clone());
        let roster = self.roster();
        let running = roster.iter().map(|(_, one)| one.handle.clone());
        running.chain(coming).collect()
    }

    /// Takes a request for a model.
    fn asked(&mut self, ask: &AddModel, asker: &OutboundEnvelope) -> Step {
        let refused = |why: String| Step::Answer(ModelAdded::Refused { why });
        if !matches!(ask.by, Caller::Person | Caller::Program) {
            return refused("Only a person or the program adds a model.".to_string());
        }
        let (entry, model) = (ask.provider.as_str(), ask.model.trim());
        let roster = self.roster();
        let Some(provider) = roster.get(entry) else {
            return refused(format!(
                "There is no provider '{entry}'. There are: {}.",
                roster
                    .iter()
                    .filter(|(name, one)| **name == one.service)
                    .map(|(name, _)| name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        };
        if provider.service != entry {
            return refused(format!(
                "'{entry}' is a model of '{}'. Name the provider.",
                provider.service
            ));
        }
        if model.is_empty() || model.chars().any(char::is_control) {
            return refused("That is no name of a model.".to_string());
        }
        let added = |name: &str| {
            Step::Answer(ModelAdded::Added {
                name: name.to_string(),
                notices: Vec::new(),
                listed: self.lists.has(entry, model),
            })
        };
        if provider.model == model {
            return added(entry);
        }
        let name = model_name(entry, model);
        if let Some(running) = roster.get(&name) {
            return if running.service == entry {
                added(&name)
            } else {
                refused(format!("Another provider is called '{name}'."))
            };
        }
        if !self.entries.contains_key(entry) {
            return refused(format!(
                "'{entry}' is reached with a client of the application's own, which serves one \
                 model."
            ));
        }
        if let Some(coming) = self.coming.get_mut(&name) {
            coming.askers.push(asker.clone());
            return Step::Wait;
        }
        self.coming.insert(
            name,
            Coming {
                entry: entry.to_string(),
                model: model.to_string(),
                askers: vec![asker.clone()],
                made: None,
                handle: None,
            },
        );
        Step::LookUp(ModelSettings {
            entry: entry.to_string(),
            model: model.to_string(),
        })
    }

    /// Settles what a model on its way in runs as, and says what the
    /// accountant has to know of it.
    fn make(&mut self, said: ModelSettingsAre) -> Result<CountModel, String> {
        let gone = || "It is no longer asked for.".to_string();
        let (entry, model) = self
            .coming
            .get(&said.name)
            .map(|coming| (coming.entry.clone(), coming.model.clone()))
            .ok_or_else(gone)?;
        let mut base = self.entries.get(&entry).cloned().ok_or_else(gone)?;
        // The provider's effort and temperature as they are now, which a
        // person may have changed since the launch.
        let now = self
            .limits
            .as_ref()
            .and_then(|limits| limits.borrow().sampling.get(&entry).cloned())
            .unwrap_or_default();
        base.sampling.temperature = now.temperature;
        base.sampling.reasoning_effort = now.reasoning_effort;
        let (config, lacks) = further(base, &said.name, &model, &said.own);
        config.check_settings().map_err(|error| {
            let (field, reason) = setting_refused(error);
            format!("Its {field} can't be sent: {reason}.")
        })?;
        let checked = CheckedEffort::of(&said.name, &config).map_err(|error| error.to_string())?;
        let mut facts = ProviderFacts::of(&config);
        facts.leaves_effort_out = checked.left_out;
        let price =
            (said.own.pricing.as_ref()).map(crate::config::PricingFileConfig::to_model_pricing);
        let count = CountModel {
            name: said.name.clone(),
            entry,
            price: PriceOf::Configuration(price),
            on_sign_in: facts.chatgpt_plan,
            output_limit: u64::from(config.max_tokens),
        };
        let mut notices: Vec<String> = lacks.map(effort_left_out).into_iter().collect();
        notices.extend(checked.notices);
        let coming = self.coming.get_mut(&said.name).ok_or_else(gone)?;
        coming.made = Some(Made {
            config: config.into(),
            facts,
            own: said.own,
            notices,
        });
        Ok(count)
    }

    /// Notes the actor of a model on its way in, and says what the limits
    /// keeper has to know of it.
    fn started(&mut self, name: &str, handle: ActorHandle) -> Option<limits::SizeProvider> {
        let coming = self.coming.get_mut(name)?;
        let made = coming.made.as_ref()?;
        coming.handle = Some(handle.clone());
        Some(limits::SizeProvider {
            name: name.to_string(),
            entry: coming.entry.clone(),
            handle,
            seed: WindowSeed::of(&made.config),
            sampling: made.config.sampling.clone(),
            price: (made.own.pricing.as_ref())
                .map(crate::config::PricingFileConfig::to_model_pricing),
            tokens: made.own.context_window_tokens,
            effort_is_own: made.own.reasoning_effort.is_some(),
        })
    }

    /// Publishes a model that everyone knows.
    fn settle(
        &mut self,
        name: &str,
        settled: limits::Sized,
    ) -> Option<(ModelTaken, ModelAdded, Vec<OutboundEnvelope>)> {
        let coming = self.coming.remove(name)?;
        let (made, handle) = (coming.made?, coming.handle?);
        let mut facts = made.facts;
        facts.learn(settled.efforts, settled.thinking);
        let on_sign_in = facts.chatgpt_plan;
        let roster = self.roster().with(
            name.to_string(),
            Running {
                handle,
                model: coming.model.clone(),
                service: coming.entry.clone(),
                facts,
                failover: made.config.failover.clone(),
            },
        );
        if let Some(publish) = &self.publish {
            publish.send_replace(Arc::new(roster));
        }
        tracing::info!(provider = %name, "a model was added while running");
        let mut notices = made.notices;
        notices.extend(settled.notices);
        let listed = self.lists.has(&coming.entry, &coming.model);
        Some((
            ModelTaken {
                entry: coming.entry,
                model: coming.model,
                on_sign_in,
            },
            ModelAdded::Added {
                name: name.to_string(),
                notices,
                listed,
            },
            coming.askers,
        ))
    }
}

/// Says that a provider's effort is not sent to a model that lacks it.
pub(super) fn effort_left_out(effort: ReasoningEffort) -> String {
    format!(
        "This model does not take the reasoning effort `{effort}` of its provider, so requests \
         to it carry none."
    )
}

/// Starts the actor of a model that may run.
fn start(actor: &mut ManagedActor<Started, ProviderRegistry>, name: String) -> Doing {
    let me = actor.handle().clone();
    let Some(mut runtime) = actor.model.runtime.clone() else {
        return Reply::ready();
    };
    let Some((entry, config)) = actor.model.coming.get(&name).and_then(|coming| {
        let made = coming.made.as_ref()?;
        Some((coming.entry.clone(), made.config.0.clone()))
    }) else {
        return Reply::ready();
    };
    // What a person can do about a failure is said of the entry: the key
    // and the sign-in are kept there.
    let init = InitLLMProvider::new(name.clone(), config.clone())
        .with_service(&entry)
        .with_clock(actor.model.wait_clock.clone());
    #[cfg(any(feature = "tls-ring", feature = "fips"))]
    let init = match (&actor.model.chatgpt, config.provider_type.is_chatgpt_plan()) {
        (Some(service), true) => match service.client(&config) {
            Ok(client) => init.with_client(Arc::new(client)),
            Err(error) => return refuse(actor, &name, format!("It can't be reached: {error}.")),
        },
        _ => init,
    };
    let (init, share) = match actor.model.pacers.get(&entry).cloned() {
        Some(Lent { pacer, .. }) => {
            let share = actor.model.share(&entry, &pacer);
            (init.with_pacer(pacer), share)
        }
        None => (init, None),
    };
    Reply::pending(async move {
        if let Some((main, share)) = share {
            tell_to_share(&main, share).await;
        }
        let handle = LLMProvider::spawn_as(&mut runtime, init).await;
        me.send(ActorStarted { name, handle }).await;
    })
}

/// Has `main` count with a pacer. Asked, so that what it sent counts before
/// the first request of whoever counts there next. It never waits for the
/// registry. One that is stopping sends nothing more, so nothing is missed
/// without its answer.
async fn tell_to_share(main: &ActorHandle, share: ShareLimit) {
    if let Err(error) = main.ask(share).await {
        tracing::debug!(%error, "a provider did not share its count");
    }
}

/// Has `provider` count its failures with those of other runtimes. Asked, so
/// that its next request goes by them. It never waits for the registry.
async fn tell_to_join(provider: &ActorHandle, outages: Outages) {
    if let Err(error) = provider.ask(JoinOutages(outages)).await {
        tracing::debug!(%error, "a provider counts its failures alone");
    }
}

/// Tells everyone who asked for a model why it doesn't run, and stops what
/// was started for it.
fn refuse(actor: &mut ManagedActor<Started, ProviderRegistry>, name: &str, why: String) -> Doing {
    let Some(coming) = actor.model.coming.remove(name) else {
        return Reply::ready();
    };
    Reply::pending(async move {
        if let Some(handle) = coming.handle {
            if let Err(error) = handle.stop().await {
                tracing::warn!(%error, "a provider that isn't used did not stop");
            }
        }
        for asker in coming.askers {
            asker.send(ModelAdded::Refused { why: why.clone() }).await;
        }
    })
}

/// The provider of `model`, reached as `entry` is, with `own` laid over what
/// the entry was started with. The effort the entry has and the model
/// doesn't is left out, and returned.
///
/// What a launch makes of a model's table in the file
/// ([`ActonAIConfig::expanded`](crate::config::ActonAIConfig)), for an entry
/// that may be the program's and in no file.
fn further(
    entry: ProviderConfig,
    name: &str,
    model: &str,
    own: &ModelFileConfig,
) -> (ProviderConfig, Option<ReasoningEffort>) {
    let inherited = entry.sampling.reasoning_effort;
    let mut one = entry.with_model(model);
    one.failover.retain(|other| other != name);
    one.fallback_model.take_if(|fallback| fallback == model);
    if let Some(tokens) = own.max_tokens {
        one.max_tokens = tokens;
    }
    if let Some(secs) = own.timeout_secs {
        one.timeout = Duration::from_secs(secs);
    }
    one.extra_body = one.extra_body.merge_with(&own.extra_body);
    one.sampling.reasoning_effort = None;
    one.sampling = one.sampling.merge_with(&own.sampling());
    let mut lacks = None;
    if let (None, Some(effort)) = (own.reasoning_effort, inherited) {
        if check_effort(model, &one.reasoning_efforts(), effort).is_ok() {
            one.sampling.reasoning_effort = Some(effort);
        } else {
            lacks = Some(effort);
        }
    }
    (one, lacks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::from_str;

    /// A model that is added runs as one that was in the file at the start.
    #[test]
    fn an_added_model_is_what_the_file_would_have_made_of_it() {
        let config = from_str(
            r#"
            [providers.claude]
            type = "anthropic"
            model = "claude-sonnet-5-6"
            max_tokens = 9000
            timeout_secs = 77
            temperature = 0.3
            top_k = 5
            reasoning_effort = "high"
            extra_body = { a = 1, b = 2 }
            failover = ["claude/claude-haiku-4-5", "claude/claude-opus-5-6"]
            fallback_model = "claude-haiku-4-5"

            [providers.claude.models."claude-opus-5-6"]
            max_tokens = 100
            top_p = 0.5
            reasoning_effort = "low"
            extra_body = { b = 3 }

            [providers.claude.models."claude-haiku-4-5"]
            "#,
        )
        .expect("a configuration");
        let entry = config.providers["claude"].clone();
        let expanded = config.expanded().providers;
        for (model, own) in &entry.models {
            let name = model_name("claude", model);
            let (added, lacks) = further(entry.to_provider_config(), &name, model, own);
            assert_eq!(added, expanded[&name].to_provider_config(), "{model}");
            assert_eq!(lacks.is_some(), model == "claude-haiku-4-5");
        }
    }

    /// A service that is asked and says nothing until the test is over.
    #[derive(Debug)]
    struct Silent {
        asked: tokio::sync::Notify,
        over: tokio::sync::Semaphore,
    }

    #[async_trait::async_trait]
    impl crate::llm::LLMClient for Silent {
        async fn send_request(
            &self,
            _: crate::llm::ClientRequest<'_>,
        ) -> Result<crate::llm::LLMClientResponse, crate::llm::LLMError> {
            std::future::pending().await
        }

        async fn available_models(
            &self,
        ) -> Result<Option<Vec<crate::llm::ListedModel>>, crate::llm::LLMError> {
            self.asked.notify_one();
            // Closed at the end, which is the only way out.
            let _closed = self.over.acquire().await;
            Ok(None)
        }

        fn provider_name(&self) -> &'static str {
            "silent"
        }
    }

    /// Whoever waits for a list is told when the service's time is up, and
    /// the next question goes to the service again.
    #[tokio::test]
    async fn who_waits_for_a_list_is_told_when_its_time_is_up() {
        let service = std::sync::Arc::new(Silent {
            asked: tokio::sync::Notify::new(),
            over: tokio::sync::Semaphore::new(0),
        });
        let ai = crate::facade::ActonAI::builder()
            .app_name("silent-service")
            .provider_client("main", ProviderConfig::custom("first"), service.clone())
            .launch()
            .await
            .expect("it launches");
        for asked in [1, 2] {
            let time_is_up = async {
                service.asked.notified().await;
                let entry = "main".to_string();
                ai.provider_registry().send(Unheard { entry, asked }).await;
            };
            let (answer, ()) = tokio::join!(ai.list_models("main"), time_is_up);
            let none = answer.expect("an answer").listed.expect_err("no list");
            assert!(none.why.contains("'main' did not answer"), "{}", none.why);
        }
        service.over.close();
        ai.shutdown().await.expect("a clean shutdown");
    }
}
