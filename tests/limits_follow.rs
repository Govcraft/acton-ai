//! A running runtime's limits follow its configuration.
//!
//! The context windows, the summaries policy and the round limits are owned
//! by one actor, which takes a changed setting from the configuration
//! keeper and publishes the limits again. Under test here, end to end
//! through the real runtime: what follows, what a builder fixed and so
//! does not, and that a provider's server is asked from a task and only
//! when nothing known answers the question.
//!
//! # Determinism
//!
//! Nothing waits on real time and nothing touches the network. The model
//! is a client the test supplies. A test waits for a change by listening
//! for [`LimitsChanged`], which is broadcast after the limits were
//! published.

use acton_ai::config::{Caller, ChangeSettings, SettingChange, SettingWhen, SettingsOutcome};
use acton_ai::memory::{ContextWindow, ContextWindowConfig, ContextWindowSource};
use acton_ai::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::sync::{mpsc, watch};

/// A model that answers at once and says what its window is when asked.
#[derive(Debug)]
struct Sized {
    limits: ModelLimits,
    asked_for_limits: AtomicUsize,
    /// How many messages the last request carried.
    last_request: AtomicUsize,
}

impl Sized {
    fn new(tokens: usize) -> Arc<Self> {
        Arc::new(Self {
            limits: ModelLimits::new(tokens),
            asked_for_limits: AtomicUsize::new(0),
            last_request: AtomicUsize::new(0),
        })
    }

    fn asked(&self) -> usize {
        self.asked_for_limits.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl LLMClient for Sized {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        self.last_request
            .store(request.messages.len(), Ordering::SeqCst);
        Ok(LLMClientResponse::new("done", StopReason::EndTurn))
    }

    async fn model_limits(&self) -> Option<ModelLimits> {
        self.asked_for_limits.fetch_add(1, Ordering::SeqCst);
        Some(self.limits)
    }

    fn provider_name(&self) -> &'static str {
        "sized"
    }
}

/// Hears every change to the limits and hands it to the test.
#[acton_actor]
struct Listener {
    heard: Option<mpsc::UnboundedSender<LimitsChanged>>,
}

async fn listen(ai: &ActonAI) -> (ActorHandle, mpsc::UnboundedReceiver<LimitsChanged>) {
    let (heard, hears) = mpsc::unbounded_channel();
    let mut runtime = ai.runtime().clone();
    let mut listener = runtime.new_actor::<Listener>();
    listener.model.heard = Some(heard);
    listener.mutate_on_sync::<LimitsChanged>(|actor, envelope| {
        if let Some(heard) = &actor.model.heard {
            // The test may have stopped listening.
            let _ = heard.send(envelope.message().clone());
        }
    });
    listener.handle().subscribe::<LimitsChanged>().await;
    (listener.start().await, hears)
}

fn config(text: &str) -> acton_ai::config::ActonAIConfig {
    acton_ai::config::from_str(text).expect("a configuration")
}

async fn launched(client: Arc<Sized>, settings: &str) -> ActonAI {
    ActonAI::builder()
        .app_name("limits-follow")
        .apply_config(config(settings))
        .expect("the settings apply")
        .provider_client("mine", ProviderConfig::custom("sized-model"), client)
        .launch()
        .await
        .expect("a runtime with a supplied client launches")
}

async fn change(ai: &ActonAI, changes: impl IntoIterator<Item = SettingChange>) {
    let outcome = ai
        .change_settings(ChangeSettings::for_this_run(changes, Caller::Person))
        .await
        .expect("answered");
    assert!(
        matches!(outcome, SettingsOutcome::Changed { .. }),
        "{outcome:?}"
    );
}

fn window_of(ai: &ActonAI) -> (usize, ContextWindowSource) {
    (
        ai.context_window_for("mine")
            .expect("a window")
            .config()
            .max_tokens,
        ai.context_window_source("mine").expect("a source"),
    )
}

/// Keeps the broker from handing anything on until the gate opens.
#[acton_actor]
struct Slow {
    gate: Option<watch::Receiver<bool>>,
}

#[acton_message]
struct Stone;

/// Holds back every broadcast from here on, and returns what lets them go.
async fn hold_the_broker(ai: &ActonAI) -> watch::Sender<bool> {
    let (open, gate) = watch::channel(false);
    let mut runtime = ai.runtime().clone();
    let config = ActorConfig::new_with_name("slow")
        .expect("a name")
        .with_inbox_capacity(1);
    let mut slow = runtime.new_actor_with_config::<Slow>(config);
    slow.model.gate = Some(gate);
    slow.mutate_on::<Stone>(|actor, _| {
        let gate = actor.model.gate.clone();
        Reply::pending(async move {
            if let Some(mut gate) = gate {
                let _ = gate.wait_for(|open| *open).await;
            }
        })
    });
    slow.handle().subscribe::<Stone>().await;
    slow.start().await;
    // One is in hand, one is in the mailbox, and the broker waits with the
    // third.
    for _ in 0..3 {
        ai.runtime().broker().broadcast(Stone).await;
    }
    open
}

/// Whoever hears that a change is made may ask the next question at once,
/// and it goes by the change: the answer waits until the limits have it.
#[tokio::test]
async fn a_change_is_answered_once_the_next_question_goes_by_it() {
    let client = Sized::new(50_000);
    let ai = launched(client, "").await;
    let gate = hold_the_broker(&ai).await;

    let window = SettingChange::set(["context", "max_tokens"], 20_000);
    let rounds = SettingChange::set(["defaults", "max_tool_rounds"], 3);
    let mut changing = Box::pin(change(&ai, [window, rounds]));
    // The keeper of the settings has the change, and has handled all that
    // comes with it but what the broker holds back.
    assert!(futures::poll!(&mut changing).is_pending(), "it is sent");
    while ai.settings().await.expect("answered").revision == 0 {}
    assert!(
        futures::poll!(&mut changing).is_pending(),
        "nobody has the limits yet, so the change is not made"
    );
    assert_eq!(window_of(&ai).0, 50_000);

    gate.send_replace(true);
    changing.await;
    assert_eq!(window_of(&ai).0, 20_000);
    assert_eq!(ai.default_max_tool_rounds(), 3);
    ai.shutdown().await.expect("a clean shutdown");
}

#[tokio::test]
async fn a_window_set_while_the_runtime_runs_is_the_window_from_then_on() {
    let client = Sized::new(50_000);
    let ai = launched(client.clone(), "").await;
    assert!(ai.windows_follow_configuration());
    assert_eq!(window_of(&ai), (50_000, ContextWindowSource::Server));
    assert_eq!(client.asked(), 1);
    let (listener, mut hears) = listen(&ai).await;

    change(&ai, [SettingChange::set(["context", "max_tokens"], 20_000)]).await;
    let changed = hears.recv().await.expect("the limits changed");
    assert_eq!(changed.revision, 1);
    assert_eq!(changed.windows, ["mine"]);
    assert!(!changed.rounds);
    assert_eq!(
        window_of(&ai),
        (20_000, ContextWindowSource::ContextSetting)
    );
    // The default provider's window is the one conversations take.
    assert_eq!(
        ai.context_window().map(|window| window.config().max_tokens),
        Some(20_000)
    );

    // Taken out again, the window is the server's, which is not asked
    // twice: what it said at launch was kept.
    change(&ai, [SettingChange::unset(["context", "max_tokens"])]).await;
    let changed = hears.recv().await.expect("the limits changed");
    assert_eq!(changed.revision, 2);
    assert_eq!(window_of(&ai), (50_000, ContextWindowSource::Server));
    assert_eq!(client.asked(), 1);

    listener.stop().await.expect("the listener stops");
    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_server_that_was_never_asked_is_asked_once_the_setting_is_gone() {
    let client = Sized::new(50_000);
    let ai = launched(client.clone(), "[context]\nmax_tokens = 20000\n").await;
    assert_eq!(
        window_of(&ai),
        (20_000, ContextWindowSource::ContextSetting)
    );
    assert_eq!(client.asked(), 0, "a setting fixed the size");
    let (listener, mut hears) = listen(&ai).await;

    change(&ai, [SettingChange::unset(["context", "max_tokens"])]).await;
    // The answer comes from a task, and the window moves when it is there.
    let changed = hears.recv().await.expect("the limits changed");
    assert_eq!(changed.windows, ["mine"]);
    assert_eq!(window_of(&ai), (50_000, ContextWindowSource::Server));
    assert_eq!(client.asked(), 1);

    listener.stop().await.expect("the listener stops");
    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn the_round_limits_and_the_summaries_follow() {
    let ai = launched(Sized::new(50_000), "").await;
    assert_eq!(ai.round_limits_follow_configuration(), (true, true));
    assert!(ai.summaries_follow_configuration());
    assert!(
        ai.compaction_for("mine").is_some(),
        "a window this size is summarized when nothing is said"
    );
    let list = ai.list_settings().await.expect("listed");
    for key in ["defaults.max_tool_rounds", "context.auto_compact"] {
        assert_eq!(
            list.get(key).expect("listed").when,
            SettingWhen::AtOnce,
            "{key}"
        );
    }
    let (listener, mut hears) = listen(&ai).await;

    change(
        &ai,
        [
            SettingChange::set(["defaults", "max_tool_rounds"], 7),
            SettingChange::set(["defaults", "max_repeated_rounds"], 2),
            SettingChange::set(["context", "auto_compact"], false),
        ],
    )
    .await;
    let changed = hears.recv().await.expect("the limits changed");
    assert!(changed.rounds && changed.summaries);
    assert!(changed.windows.is_empty(), "{changed:?}");
    assert_eq!(ai.default_max_tool_rounds(), 7);
    assert_eq!(ai.default_max_repeated_rounds(), 2);
    assert_eq!(ai.compaction_for("mine"), None);

    // Taken out, each is its default again.
    change(
        &ai,
        [
            SettingChange::unset(["defaults", "max_tool_rounds"]),
            SettingChange::unset(["context", "auto_compact"]),
        ],
    )
    .await;
    hears.recv().await.expect("the limits changed");
    assert_eq!(
        ai.default_max_tool_rounds(),
        acton_ai::prompt::DEFAULT_MAX_TOOL_ROUNDS
    );
    assert_eq!(ai.default_max_repeated_rounds(), 2);
    assert!(ai.compaction_for("mine").is_some());

    listener.stop().await.expect("the listener stops");
    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn what_the_builder_fixed_does_not_follow() {
    let own = ContextWindow::new(ContextWindowConfig {
        max_tokens: 12_345,
        ..ContextWindowConfig::default()
    });
    let ai = ActonAI::builder()
        .app_name("limits-fixed")
        .apply_config(config("[defaults]\nmax_repeated_rounds = 4\n"))
        .expect("the settings apply")
        .provider_client(
            "mine",
            ProviderConfig::custom("sized-model"),
            Sized::new(50_000),
        )
        .context_window(own)
        .without_compaction()
        .max_tool_rounds(5)
        .launch()
        .await
        .expect("launch");
    assert!(!ai.windows_follow_configuration());
    assert!(!ai.summaries_follow_configuration());
    assert_eq!(ai.round_limits_follow_configuration(), (false, true));
    let list = ai.list_settings().await.expect("listed");
    for key in ["defaults.max_tool_rounds", "context.auto_compact"] {
        assert_eq!(
            list.get(key).expect("listed").when,
            SettingWhen::NextStart,
            "{key}"
        );
    }
    let (listener, mut hears) = listen(&ai).await;

    // One change that follows rides with three that do not, so there is
    // something to wait for.
    change(
        &ai,
        [
            SettingChange::set(["context", "max_tokens"], 20_000),
            SettingChange::set(["context", "auto_compact"], true),
            SettingChange::set(["defaults", "max_tool_rounds"], 9),
            SettingChange::set(["defaults", "max_repeated_rounds"], 6),
        ],
    )
    .await;
    let changed = hears.recv().await.expect("the limits changed");
    assert!(changed.rounds);
    assert!(
        changed.windows.is_empty() && !changed.summaries,
        "{changed:?}"
    );
    assert_eq!(ai.default_max_repeated_rounds(), 6);
    assert_eq!(ai.default_max_tool_rounds(), 5);
    assert_eq!(window_of(&ai), (12_345, ContextWindowSource::Builder));
    assert_eq!(ai.compaction_for("mine"), None);

    listener.stop().await.expect("the listener stops");
    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_conversation_is_cut_to_the_window_in_force_when_its_turn_starts() {
    let client = Sized::new(50_000);
    let ai = launched(client.clone(), "").await;
    let (listener, mut hears) = listen(&ai).await;
    // About 4,000 tokens of earlier talk, which 50,000 hold with ease.
    let earlier = (0..15).flat_map(|turn| {
        [
            Message::user(format!("question {turn}: {}", "filler words ".repeat(60))),
            Message::assistant(format!("answer {turn}: {}", "filler words ".repeat(60))),
        ]
    });
    let conversation = ai.conversation().restore(earlier).build().await;
    conversation.send("all of it?").await.expect("a turn");
    let whole = client.last_request.load(Ordering::SeqCst);
    assert!(whole > 30, "the whole history went: {whole} messages");

    change(&ai, [SettingChange::set(["context", "max_tokens"], 2_048)]).await;
    hears.recv().await.expect("the limits changed");
    let answer = conversation.send("and now?").await.expect("a turn");
    assert_eq!(answer.text, "done");
    let cut = client.last_request.load(Ordering::SeqCst);
    assert!(
        cut < whole / 2,
        "the next turn is cut to the new window: {cut} of {whole} messages"
    );

    listener.stop().await.expect("the listener stops");
    ai.shutdown().await.expect("clean shutdown");
}
