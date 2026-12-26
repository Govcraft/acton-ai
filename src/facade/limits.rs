//! The keeper of a runtime's limits.
//!
//! One actor owns what bounds a turn: each provider's context window, the
//! summaries policy, and the two round limits. A launch settles them once
//! and hands them over with everything it learned on the way, so that a
//! later change is worked out from what is already known and no server is
//! asked twice.
//!
//! The keeper follows the configuration. When the configuration keeper
//! holds another `[context]` section, another `context_window_tokens` for
//! a provider, or another round limit under `[defaults]`, this actor
//! works the limits out again by the launch's own precedence, publishes
//! them, and broadcasts [`LimitsChanged`]. What the application's code
//! fixed on the builder never follows: a window handed to
//! [`ActonAIBuilder::context_window`](super::ActonAIBuilder::context_window),
//! a runtime launched without windows, a round limit set in code.
//!
//! Readers take a snapshot. A turn reads it once, when it starts, and
//! keeps it until it ends, so a change never reaches a turn in flight.
//!
//! A provider whose server has to be asked about the new size, because a
//! setting that fixed it was taken away or because the server loads the
//! model with the window, is asked from a tracked task. Its old window
//! stays until the answer is there.

use super::{
    describe_model, resolve_compaction, resolve_context_window, CompactionPolicy, WindowSeed,
    WindowSettings,
};
use crate::config::keeper::ConfigHeld;
use crate::config::{ActonAIConfig, ContextFileConfig};
use crate::launch::Announcer;
use crate::llm::{HoldWindow, ModelDescription};
use crate::memory::{CompactionConfig, ContextWindow, ContextWindowSource};
use acton_reactive::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::watch;

/// What bounds a turn, as of one moment.
#[derive(Debug, Clone)]
pub(crate) struct Limits {
    /// Counts the changes since launch. Zero is what the launch settled.
    pub(crate) revision: u64,
    /// Each provider's window and where its size came from. Empty when the
    /// runtime was launched without windows.
    pub(crate) windows: HashMap<String, (ContextWindow, ContextWindowSource)>,
    /// Whether a history that nears its window is summarized.
    pub(crate) compaction: CompactionPolicy,
    /// How many rounds a turn may take unless its prompt says otherwise.
    pub(crate) max_tool_rounds: usize,
    /// How many rounds in a row a turn may repeat itself. Zero is no limit.
    pub(crate) max_repeated_rounds: usize,
}

impl Limits {
    /// The window that bounds requests to `provider`.
    pub(crate) fn window_for(&self, provider: &str) -> Option<ContextWindow> {
        self.windows.get(provider).map(|(window, _)| window.clone())
    }

    /// The summaries policy for turns that use `provider`.
    pub(crate) fn compaction_for(&self, provider: &str) -> Option<CompactionConfig> {
        match &self.compaction {
            CompactionPolicy::Off => None,
            CompactionPolicy::On(config) => Some(*config),
            CompactionPolicy::WhereWindowAllows(config) => {
                let (window, source) = self.windows.get(provider)?;
                let allows = *source != ContextWindowSource::Default
                    && window.config().max_tokens >= crate::memory::AUTO_COMPACT_MIN_WINDOW;
                allows.then_some(*config)
            }
        }
    }
}

/// A runtime's limits changed while it was running.
///
/// Broadcast after a change to the configuration moved a context window,
/// the summaries policy or a round limit. A turn that had already started
/// keeps the limits it started with; the next one takes these. Read the
/// new values from the runtime:
/// [`context_window_for`](super::ActonAI::context_window_for),
/// [`compaction_for`](super::ActonAI::compaction_for),
/// [`default_max_tool_rounds`](super::ActonAI::default_max_tool_rounds).
#[acton_message]
#[derive(PartialEq, Eq)]
#[non_exhaustive]
pub struct LimitsChanged {
    /// Counts the changes since launch.
    pub revision: u64,
    /// The providers whose context window is another one now.
    pub windows: Vec<String>,
    /// Whether the summaries policy changed.
    pub summaries: bool,
    /// Whether the limit on a turn's rounds, or on its repeated rounds,
    /// changed.
    pub rounds: bool,
    /// What there is to say about the new windows, by provider: that one
    /// is small to work in, or that a smaller one was loaded than was
    /// asked for.
    pub notices: Vec<(String, String)>,
}

/// A provider keeps the context window it had, although the configuration
/// now names another.
///
/// Broadcast when the provider's server said the model cannot have the
/// size that was set. The setting stays as it was saved, and a later
/// start refuses it the way a launch does.
#[acton_message]
#[derive(PartialEq, Eq)]
#[non_exhaustive]
pub struct WindowKept {
    /// The provider.
    pub provider: String,
    /// Why its window did not change, in the server's words.
    pub reason: String,
}

pub(crate) use crate::config::list::LimitsLive as Follows;

/// What a provider's server was asked about its model, and what it said.
#[derive(Debug, Clone)]
pub(crate) struct Asked {
    /// The size the user had set when it was asked.
    pub(crate) wanted: Option<usize>,
    /// `None` when it did not answer in time.
    pub(crate) answer: Option<ModelDescription>,
}

/// Everything a launch hands to the keeper.
pub(crate) struct Founding {
    pub(crate) limits: Limits,
    pub(crate) follows: Follows,
    pub(crate) seeds: HashMap<String, WindowSeed>,
    pub(crate) asked: HashMap<String, Asked>,
    pub(crate) providers: HashMap<String, ActorHandle>,
    pub(crate) context: Option<ContextFileConfig>,
    pub(crate) per_provider: HashMap<String, usize>,
    pub(crate) wait: Duration,
}

/// A provider's server answered a question the keeper asked after launch.
#[acton_message]
struct Described {
    provider: String,
    wanted: Option<usize>,
    answer: Option<ModelDescription>,
}

/// Owns the limits of one runtime.
#[acton_actor(no_default)]
pub(crate) struct LimitsKeeper {
    publish: watch::Sender<Arc<Limits>>,
    current: Limits,
    follows: Follows,
    seeds: HashMap<String, WindowSeed>,
    asked: HashMap<String, Asked>,
    providers: HashMap<String, ActorHandle>,
    context: Option<ContextFileConfig>,
    per_provider: HashMap<String, usize>,
    wait: Duration,
}

impl Default for LimitsKeeper {
    fn default() -> Self {
        let current = Limits {
            revision: 0,
            windows: HashMap::new(),
            compaction: CompactionPolicy::Off,
            max_tool_rounds: crate::prompt::DEFAULT_MAX_TOOL_ROUNDS,
            max_repeated_rounds: crate::prompt::DEFAULT_MAX_REPEATED_ROUNDS,
        };
        Self {
            publish: watch::Sender::new(Arc::new(current.clone())),
            current,
            follows: Follows::default(),
            seeds: HashMap::new(),
            asked: HashMap::new(),
            providers: HashMap::new(),
            context: None,
            per_provider: HashMap::new(),
            wait: acton_llm::limits::MODEL_LIMITS_TIMEOUT,
        }
    }
}

/// What one pass over a change to the configuration moved.
#[derive(Default)]
struct Moved {
    windows: Vec<String>,
    summaries: bool,
    rounds: bool,
    notices: Vec<(String, String)>,
}

impl Moved {
    fn anything(&self) -> bool {
        !self.windows.is_empty() || self.summaries || self.rounds
    }
}

/// A question for a provider's server, to be asked off the mailbox.
struct Question {
    provider: String,
    handle: ActorHandle,
    seed: WindowSeed,
    wanted: Option<usize>,
}

/// Whether two windows trim a history the same way.
fn same_window(
    one: &(ContextWindow, ContextWindowSource),
    other: &(ContextWindow, ContextWindowSource),
) -> bool {
    let (a, b) = (one.0.config(), other.0.config());
    one.1 == other.1
        && a.max_tokens == b.max_tokens
        && a.reserved_for_response == b.reserved_for_response
        && a.truncation_strategy == b.truncation_strategy
        && one.0.prompt_cap() == other.0.prompt_cap()
}

fn window_tokens(config: &ActonAIConfig, provider: &str) -> Option<usize> {
    config.providers.get(provider)?.context_window_tokens
}

impl LimitsKeeper {
    /// Starts the keeper with what the launch settled, and returns where
    /// the limits are read.
    pub(crate) async fn spawn(
        runtime: &mut ActorRuntime,
        founding: Founding,
    ) -> (ActorHandle, watch::Receiver<Arc<Limits>>) {
        let mut builder = runtime.new_actor_with_name::<Self>("limits_keeper".to_string());
        let publish = watch::Sender::new(Arc::new(founding.limits.clone()));
        let limits = publish.subscribe();
        builder.model = Self {
            publish,
            current: founding.limits,
            follows: founding.follows,
            seeds: founding.seeds,
            asked: founding.asked,
            providers: founding.providers,
            context: founding.context,
            per_provider: founding.per_provider,
            wait: founding.wait,
        };

        builder.mutate_on::<ConfigHeld>(|actor, envelope| {
            let held = envelope.message();
            let (moved, questions) = actor.model.follow(&held.before, &held.after);
            let me = actor.handle().clone();
            for question in questions {
                let me = me.clone();
                let wait = actor.model.wait;
                // Asking can take as long as the server takes to load a
                // model, and the mailbox must not wait for that. The task
                // ends with the actor; its answer comes back as a message.
                actor.handle().tracker().spawn(async move {
                    let answer = describe_model(
                        &question.handle,
                        &question.provider,
                        &question.seed,
                        question.wanted,
                        wait,
                        &Announcer::default(),
                    )
                    .await;
                    me.send(Described {
                        provider: question.provider,
                        wanted: question.wanted,
                        answer,
                    })
                    .await;
                });
            }
            let announce = actor.model.publish(moved);
            let broker = actor.broker().clone();
            Reply::pending(async move {
                if let Some(changed) = announce {
                    broker.broadcast(changed).await;
                }
            })
        });

        builder.mutate_on::<Described>(|actor, envelope| {
            let described = envelope.message().clone();
            let broker = actor.broker().clone();
            let outcome = actor.model.answered(described);
            let announce = match outcome {
                Answered::Stale => None,
                Answered::Refused(kept) => {
                    return Reply::pending(async move { broker.broadcast(kept).await });
                }
                Answered::Settled { moved, hold } => {
                    let announce = actor.model.publish(moved);
                    if let Some((provider, tokens)) = hold {
                        return Reply::pending(async move {
                            provider.send(HoldWindow { tokens }).await;
                            if let Some(changed) = announce {
                                broker.broadcast(changed).await;
                            }
                        });
                    }
                    announce
                }
            };
            Reply::pending(async move {
                if let Some(changed) = announce {
                    broker.broadcast(changed).await;
                }
            })
        });

        builder.handle().subscribe::<ConfigHeld>().await;
        (builder.start().await, limits)
    }

    fn settings(&self) -> WindowSettings<'_> {
        WindowSettings {
            override_window: None,
            disabled: false,
            context_config: self.context.as_ref(),
            per_provider_tokens: &self.per_provider,
            wait: self.wait,
        }
    }

    /// Takes the part of a changed configuration that is this actor's.
    ///
    /// Returns what moved at once, and the providers whose server has to
    /// be asked before their window can move.
    fn follow(&mut self, before: &ActonAIConfig, after: &ActonAIConfig) -> (Moved, Vec<Question>) {
        let mut moved = Moved::default();

        let rounds = |config: &ActonAIConfig| {
            let defaults = config.defaults.as_ref();
            (
                defaults.and_then(|defaults| defaults.max_tool_rounds),
                defaults.and_then(|defaults| defaults.max_repeated_rounds),
            )
        };
        let (was, is) = (rounds(before), rounds(after));
        if self.follows.tool_rounds && was.0 != is.0 {
            self.current.max_tool_rounds = is.0.unwrap_or(crate::prompt::DEFAULT_MAX_TOOL_ROUNDS);
            moved.rounds = true;
        }
        if self.follows.repeated_rounds && was.1 != is.1 {
            self.current.max_repeated_rounds =
                is.1.unwrap_or(crate::prompt::DEFAULT_MAX_REPEATED_ROUNDS);
            moved.rounds = true;
        }

        let context_changed =
            (self.follows.windows || self.follows.summaries) && before.context != after.context;
        if context_changed {
            self.context.clone_from(&after.context);
        }
        if self.follows.summaries && context_changed {
            match resolve_compaction(None, false, self.context.as_ref()) {
                Ok(policy) if policy != self.current.compaction => {
                    self.current.compaction = policy;
                    moved.summaries = true;
                }
                Ok(_) => {}
                Err(error) => tracing::warn!(
                    %error,
                    "the summaries policy stays as it was: the new `[context]` section does not hold"
                ),
            }
        }

        let mut questions = Vec::new();
        if self.follows.windows {
            let mut names: Vec<String> = self.seeds.keys().cloned().collect();
            names.sort();
            for name in names {
                let (was, is) = (window_tokens(before, &name), window_tokens(after, &name));
                if was != is {
                    match is {
                        Some(tokens) => self.per_provider.insert(name.clone(), tokens),
                        None => self.per_provider.remove(&name),
                    };
                }
                if was == is && !context_changed {
                    continue;
                }
                if let Some(question) = self.question_for(&name) {
                    questions.push(question);
                } else {
                    self.resize(&name, &mut moved);
                }
            }
        }
        (moved, questions)
    }

    /// The question `provider`'s server has to answer before its window
    /// can be sized by the settings as they stand, if there is one.
    fn question_for(&self, provider: &str) -> Option<Question> {
        let seed = self.seeds.get(provider)?;
        let settings = self.settings();
        if !settings.asks(provider, seed) {
            return None;
        }
        let wanted = settings.wanted(provider);
        let known = self.asked.get(provider).is_some_and(|asked| {
            // A server that loads the model with the window is asked for
            // each size. Any other says the same whatever is set.
            !seed.sized_per_request || asked.wanted == wanted
        });
        if known {
            return None;
        }
        Some(Question {
            provider: provider.to_string(),
            handle: self.providers.get(provider)?.clone(),
            seed: seed.clone(),
            wanted,
        })
    }

    /// Sizes `provider`'s window by the settings as they stand and what is
    /// known about its model, and notes it in `moved` when it is another.
    fn resize(&mut self, provider: &str, moved: &mut Moved) {
        let Some(seed) = self.seeds.get(provider) else {
            return;
        };
        let described = self
            .asked
            .get(provider)
            .and_then(|asked| asked.answer.as_ref());
        let Some(sized) = resolve_context_window(
            None,
            false,
            self.context.as_ref(),
            self.per_provider.get(provider).copied(),
            seed,
            seed.limits(described),
        ) else {
            return;
        };
        if self
            .current
            .windows
            .get(provider)
            .is_some_and(|current| same_window(current, &sized))
        {
            return;
        }
        if let Some(notice) =
            crate::memory::small_window_notice(provider, &seed.model, &sized.0, sized.1)
        {
            moved.notices.push((provider.to_string(), notice));
        }
        tracing::info!(
            provider = %provider,
            max_tokens = sized.0.config().max_tokens,
            available_tokens = sized.0.available_tokens(),
            source = %sized.1,
            "context window changed while running",
        );
        self.current.windows.insert(provider.to_string(), sized);
        moved.windows.push(provider.to_string());
    }

    /// Takes a server's answer to a question asked after launch.
    fn answered(&mut self, described: Described) -> Answered {
        let Described {
            provider,
            wanted,
            answer,
        } = described;
        let Some(seed) = self.seeds.get(&provider) else {
            return Answered::Stale;
        };
        // The setting moved again while the server was asked. Whatever
        // moved it sized the window, or asked again.
        if self.settings().wanted(&provider) != wanted {
            return Answered::Stale;
        }
        if let Some(reason) = answer.as_ref().and_then(|answer| answer.refusal.clone()) {
            tracing::warn!(
                provider = %provider,
                %reason,
                "the context window stays as it was",
            );
            return Answered::Refused(WindowKept { provider, reason });
        }
        let mut moved = Moved::default();
        for notice in answer.iter().flat_map(|answer| &answer.notices) {
            moved.notices.push((provider.clone(), notice.clone()));
        }
        // A provider that names the window on each request and whose
        // server did not answer in time is told the size the runtime trims
        // to, as at launch, so the two cannot differ. One that was told so
        // before takes no size from its server any more, and is told again.
        let was_told = self
            .asked
            .get(&provider)
            .is_some_and(|asked| asked.answer.is_none());
        let tell = seed.sized_per_request && (answer.is_none() || was_told);
        self.asked
            .insert(provider.clone(), Asked { wanted, answer });
        self.resize(&provider, &mut moved);
        let hold = tell
            .then(|| {
                let handle = self.providers.get(&provider)?.clone();
                let (window, _) = self.current.windows.get(&provider)?;
                Some((handle, window.config().max_tokens))
            })
            .flatten();
        Answered::Settled { moved, hold }
    }

    /// Publishes the limits as they stand, when `moved` says they moved.
    fn publish(&mut self, moved: Moved) -> Option<LimitsChanged> {
        if !moved.anything() {
            return None;
        }
        self.current.revision += 1;
        self.publish.send_replace(Arc::new(self.current.clone()));
        Some(LimitsChanged {
            revision: self.current.revision,
            windows: moved.windows,
            summaries: moved.summaries,
            rounds: moved.rounds,
            notices: moved.notices,
        })
    }
}

/// What became of a server's answer.
enum Answered {
    /// It answers a question nobody is asking any more.
    Stale,
    /// The model cannot have the window: nothing changes.
    Refused(WindowKept),
    /// The window was sized by it.
    Settled {
        moved: Moved,
        /// The provider to tell which size the runtime trims to.
        hold: Option<(ActorHandle, usize)>,
    },
}
