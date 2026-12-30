//! End-to-end tests for budget enforcement.
//!
//! These drive the real stack — facade, prompt loop, provider actor, OpenAI
//! client, accountant, broker — against the scripted server in [`mock_llm`],
//! so what they assert is what a refusal actually does, not a mocked-out
//! approximation of one.
//!
//! # Determinism
//!
//! Nothing sleeps. Every wait is a barrier: a prompt blocks on the collector,
//! `broker.ask(FlushBroadcasts)` proves every broadcast so far is sitting in
//! each subscriber's inbox, and an `ask` to a subscriber afterwards proves it
//! processed that broadcast first, because mailboxes are FIFO.

mod mock_llm;

use acton_ai::prelude::*;
use mock_llm::{contains_ref, provider_toml, runtime_pointed_at, tool_named, MockServer, Round};
use std::sync::Arc;
use tokio::sync::mpsc;

/// Rates that make the arithmetic legible: 1 MTok of input is exactly $3.00.
const PRICING: &str = "[providers.claude.pricing]\ninput_per_mtok = 3.0\noutput_per_mtok = 15.0\n";

/// Waits until every broadcast issued so far has reached every subscriber's
/// inbox. See `tests/usage_accounting.rs` for why this is the barrier.
async fn flush_broadcasts(ai: &ActonAI) {
    ai.runtime()
        .broker()
        .ask(FlushBroadcasts)
        .await
        .expect("the broker must answer a flush");
}

/// Launches a runtime from real TOML, so the `[budget]` path is under test
/// alongside the enforcement it configures.
async fn runtime_from_toml(toml: &str, app_name: &str) -> ActonAI {
    let config = acton_ai::config::from_str(toml).expect("the config must parse");
    ActonAI::builder()
        .app_name(app_name)
        .apply_config(config)
        .expect("the config must apply")
        .launch()
        .await
        .expect("launching the runtime must succeed")
}

/// A priced single-provider config pointing at `server`, plus a `[budget]`.
fn toml_with_budget(server: &MockServer, budget: &str) -> String {
    format!(
        "{}{PRICING}{budget}",
        provider_toml("claude", server, "sonnet-mock")
    )
}

// =============================================================================
// 1. Refusal
// =============================================================================

#[tokio::test]
async fn a_prompt_past_the_cap_is_refused_and_names_the_cap() {
    // The first round spends $3.00 against a $2.00 cap: it completes, because
    // enforcement is pre-flight and the cap was clear when it was checked.
    // The second prompt is the one that must be refused.
    let server = MockServer::start(vec![
        Round::text("first").with_usage(1_000_000, 0),
        Round::text("second").with_usage(1_000_000, 0),
    ])
    .await;
    let ai = runtime_from_toml(
        &toml_with_budget(&server, "[budget]\ntotal_usd = 2.00\n"),
        "budget-refusal",
    )
    .await;

    ai.prompt("first")
        .collect()
        .await
        .expect("the first prompt is under the cap when it is checked");
    flush_broadcasts(&ai).await;

    let err = ai
        .prompt("second")
        .collect()
        .await
        .expect_err("the second prompt must be refused");

    assert!(err.is_budget_exceeded(), "err = {err}");
    assert!(
        matches!(
            err.kind,
            ActonAIErrorKind::BudgetExceeded {
                scope: BudgetScope::Total,
                limit_microusd: 2_000_000,
                spent_microusd: 3_000_000,
            }
        ),
        "err = {err:?}"
    );

    let message = err.to_string();
    assert!(
        message.contains("$2.0000"),
        "the cap must appear: {message}"
    );
    assert!(
        message.contains("`budget.total_usd`"),
        "the message must name the setting to change: {message}"
    );
    assert!(!message.contains("::"), "not code to call: {message}");
    assert_eq!(err.cap_setting().expect("a cap"), ["budget", "total_usd"]);

    assert_eq!(
        server.request_count(),
        1,
        "a refusal must not reach the wire"
    );

    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_provider_cap_refuses_only_that_provider() {
    let server = MockServer::start(vec![
        Round::text("first").with_usage(1_000_000, 0),
        Round::text("second").with_usage(1_000_000, 0),
    ])
    .await;

    // Two provider entries pointing at the same scripted server, so the only
    // thing separating them is the cap.
    // The root-level key leads: anything after a table header belongs to
    // that table.
    let toml = format!(
        "default_provider = \"claude\"\n{}{PRICING}{}\
         [providers.local.pricing]\ninput_per_mtok = 3.0\noutput_per_mtok = 15.0\n\
         [budget.providers]\nclaude = 2.00\n",
        provider_toml("claude", &server, "sonnet-mock"),
        provider_toml("local", &server, "qwen-mock"),
    );
    let ai = runtime_from_toml(&toml, "budget-per-provider").await;

    ai.prompt("first").collect().await.expect("under the cap");
    flush_broadcasts(&ai).await;

    let err = ai
        .prompt("second")
        .provider("claude")
        .collect()
        .await
        .expect_err("claude is over its cap");
    assert!(
        matches!(
            err.kind,
            ActonAIErrorKind::BudgetExceeded {
                scope: BudgetScope::Provider(ref name),
                ..
            } if name == "claude"
        ),
        "err = {err:?}"
    );

    // The uncapped provider is untouched by claude's ceiling.
    ai.prompt("second")
        .provider("local")
        .collect()
        .await
        .expect("local has no cap of its own and there is no total cap");

    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_cap_refuses_the_tool_round_as_well_as_the_first_request() {
    // Round one calls a tool and spends past the cap; the loop must refuse
    // the follow-up request instead of completing the turn.
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "echo", serde_json::json!({"value": "hi"}))
            .with_usage(1_000_000, 0),
        Round::text("never reached").with_usage(1_000_000, 0),
    ])
    .await;
    let ai = runtime_from_toml(
        &toml_with_budget(&server, "[budget]\ntotal_usd = 2.00\n"),
        "budget-tool-round",
    )
    .await;

    let err = ai
        .prompt("use the tool")
        .with_tool(
            ToolDefinition {
                idempotent: false,
                parallel: false,
                name: "echo".to_string(),
                description: "Echoes its argument back.".to_string(),
                input_schema: serde_json::json!({
                    "type": "object",
                    "properties": {"value": {"type": "string"}},
                }),
            },
            |args| async move { Ok(args) },
        )
        .collect()
        .await
        .expect_err("the second round must be refused");

    assert!(err.is_budget_exceeded(), "err = {err}");
    assert_eq!(
        server.request_count(),
        1,
        "only the first round may reach the wire"
    );

    // The refused round is the *second* one, so the first must have gone out
    // carrying the tool — otherwise the refusal proves nothing about tool
    // rounds being checked.
    let first = server.requests().remove(0);
    let echo = tool_named(&first, "echo").expect("the echo tool must be offered to the model");
    assert!(
        !contains_ref(&echo["function"]["parameters"]),
        "tool schemas must be self-contained on the wire: {echo}"
    );

    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn without_a_budget_nothing_is_refused() {
    let server = MockServer::start(vec![
        Round::text("first").with_usage(1_000_000_000, 0),
        Round::text("second").with_usage(1_000_000_000, 0),
    ])
    .await;
    let ai = runtime_pointed_at(&server, "budget-absent").await;

    ai.prompt("first").collect().await.expect("no cap");
    flush_broadcasts(&ai).await;
    ai.prompt("second")
        .collect()
        .await
        .expect("still no cap, however much was spent");

    assert!(!ai.is_budget_enforced());
    assert!(ai.usage().await.expect("usage").budget.is_none());

    ai.shutdown().await.expect("clean shutdown");
}

/// The person sets a cap in dollars for this run.
fn a_cap_of(dollars: f64) -> acton_ai::config::ChangeSettings {
    use acton_ai::config::{Caller, ChangeSettings, SettingChange};
    ChangeSettings::for_this_run(
        [SettingChange::set(["budget", "total_usd"], dollars)],
        Caller::Person,
    )
}

/// A runtime that started with no cap takes a first one while it runs, and
/// what it spent before counts. So does another that spends on its books.
#[tokio::test]
async fn a_first_cap_set_while_running_counts_what_was_spent_before() {
    use acton_ai::config::{SettingWhen, SettingsOutcome};
    let server = MockServer::start(vec![
        Round::text("first").with_usage(1_000_000, 0),
        Round::text("never sent").with_usage(1_000_000, 0),
    ])
    .await;
    let ai = runtime_from_toml(&toml_with_budget(&server, ""), "budget-first").await;
    let beside = ActonAI::builder()
        .app_name("budget-first-beside")
        .apply_config(
            acton_ai::config::from_str(&toml_with_budget(&server, "")).expect("it parses"),
        )
        .expect("it applies")
        .spend_on(&ai)
        .launch()
        .await
        .expect("launch");
    assert!(ai.caps_follow_configuration());
    let list = ai.list_settings().await.expect("listed");
    let listed = list.get("budget.total_usd").expect("in the list");
    assert_eq!(listed.when, SettingWhen::AtOnce);
    assert!(listed.about.contains("before the cap was set counts too"));

    // Three dollars, with nothing to hold them against.
    ai.prompt("first").collect().await.expect("no cap");
    flush_broadcasts(&ai).await;

    let set = ai.change_settings(a_cap_of(2.0)).await.expect("answered");
    assert!(matches!(set, SettingsOutcome::Changed { .. }), "{set:?}");
    flush_broadcasts(&ai).await;
    let budget = ai.usage().await.expect("usage").budget.expect("a cap");
    let total = budget.total.expect("a total cap");
    assert_eq!(
        (total.limit_microusd, total.spent_microusd),
        (2_000_000, 3_000_000)
    );
    for runtime in [&ai, &beside] {
        let refused = runtime
            .prompt("second")
            .collect()
            .await
            .expect_err("more than the cap was spent before it was set");
        assert!(refused.to_string().contains("$2.00"), "{refused}");
    }

    beside.shutdown().await.expect("clean shutdown");
    ai.shutdown().await.expect("clean shutdown");
}

/// Passes on every [`LimitsChanged`], which follows the change it is about.
#[acton_actor]
struct Listener {
    heard: Option<mpsc::UnboundedSender<LimitsChanged>>,
}

async fn hear_limits(ai: &ActonAI) -> (ActorHandle, mpsc::UnboundedReceiver<LimitsChanged>) {
    let (heard, hears) = mpsc::unbounded_channel();
    let mut runtime = ai.runtime().clone();
    let mut listener = runtime.new_actor::<Listener>();
    listener.model.heard = Some(heard);
    listener.mutate_on_sync::<LimitsChanged>(|actor, envelope| {
        if let Some(heard) = &actor.model.heard {
            let _ = heard.send(envelope.message().clone());
        }
    });
    listener.handle().subscribe::<LimitsChanged>().await;
    (listener.start().await, hears)
}

/// Sets a provider's price, a dollar for a million tokens of input times
/// `input`, for this run, and a round limit that follows as well.
fn a_price_of(input: f64) -> acton_ai::config::ChangeSettings {
    use acton_ai::config::{Caller, ChangeSettings, SettingChange};
    let price = |field: &str, rate: f64| {
        SettingChange::set(["providers", "claude", "pricing", field], rate)
    };
    ChangeSettings::for_this_run(
        [
            price("input_per_mtok", input),
            price("output_per_mtok", 0.0),
            SettingChange::set(["defaults", "max_tool_rounds"], 10 + input as i64),
        ],
        Caller::Person,
    )
}

/// A price that is set while the runtime runs counts at once, for the
/// tokens used before it too, and a cap in dollars can then be set.
#[tokio::test]
async fn a_price_set_while_running_counts_what_was_used_before() {
    use acton_ai::config::SettingsOutcome;
    let server = MockServer::start(vec![
        Round::text("first").with_usage(1_000_000, 0),
        Round::text("second").with_usage(1_000_000, 0),
    ])
    .await;
    let unpriced = provider_toml("claude", &server, "sonnet-mock");
    let ai = runtime_from_toml(&unpriced, "budget-price").await;
    let (listener, mut hears) = hear_limits(&ai).await;
    ai.prompt("first").collect().await.expect("no cap");
    flush_broadcasts(&ai).await;
    assert!(ai.usage().await.expect("usage").cost.is_none());

    // Nothing to count a cap in dollars with.
    let blind = ai.change_settings(a_cap_of(9.0)).await.expect("answered");
    let SettingsOutcome::Refused { why } = blind else {
        panic!("the cap would not hold: {blind:?}");
    };
    assert!(why.contains("claude would have none"), "{why}");

    let priced = ai.change_settings(a_price_of(3.0)).await.expect("answered");
    assert!(
        matches!(priced, SettingsOutcome::Changed { .. }),
        "{priced:?}"
    );
    let heard = hears.recv().await.expect("the price changed");
    assert_eq!(heard.prices, ["claude"]);
    flush_broadcasts(&ai).await;
    let cost = |usage: UsageSnapshot| usage.cost.expect("priced").total_microusd;
    assert_eq!(cost(ai.usage().await.expect("usage")), 3_000_000);

    let capped = ai.change_settings(a_cap_of(9.0)).await.expect("answered");
    assert!(
        matches!(capped, SettingsOutcome::Changed { .. }),
        "{capped:?}"
    );
    flush_broadcasts(&ai).await;

    // A run recorded from here on is priced with it as well, and keeps
    // that when the price changes again.
    let recorder = ai.record_run().await;
    ai.prompt("second")
        .record(&recorder)
        .collect()
        .await
        .expect("below the cap");
    flush_broadcasts(&ai).await;
    let dearer = ai.change_settings(a_price_of(5.0)).await.expect("answered");
    assert!(
        matches!(dearer, SettingsOutcome::Changed { .. }),
        "{dearer:?}"
    );
    flush_broadcasts(&ai).await;
    let record = recorder.snapshot().await.expect("a record");
    assert_eq!(record.cost.expect("priced").total_microusd, 3_000_000);
    assert_eq!(cost(ai.usage().await.expect("usage")), 10_000_000);
    assert!(ai.is_priced("claude"));

    // Ten dollars at the new price, and the cap is nine.
    let refused = ai
        .prompt("third")
        .collect()
        .await
        .expect_err("past the cap");
    assert!(refused.to_string().contains("$9.00"), "{refused}");

    // The price cannot be taken away from under the cap.
    let gone = acton_ai::config::ChangeSettings::for_this_run(
        [acton_ai::config::SettingChange::unset([
            "providers",
            "claude",
            "pricing",
        ])],
        acton_ai::config::Caller::Person,
    );
    let kept = ai.change_settings(gone).await.expect("answered");
    assert!(matches!(kept, SettingsOutcome::Refused { .. }), "{kept:?}");
    listener.stop().await.expect("the listener stops");
    ai.shutdown().await.expect("clean shutdown");
}

/// A person lowers the cap in the file while the runtime runs, and the
/// next request is held to it. Nobody sent a message.
#[tokio::test]
async fn a_cap_lowered_in_the_file_stops_a_runtime_that_is_running() {
    let server = MockServer::start(vec![Round::text("first").with_usage(1_000_000, 0)]).await;
    let folder = tempfile::tempdir().expect("a folder");
    let file = folder.path().join("acton-ai.toml");
    let text = toml_with_budget(&server, "[budget]\ntotal_usd = 9.0\n");
    std::fs::write(&file, &text).expect("written");
    let ai = ActonAI::builder()
        .app_name("budget-file")
        .from_config_file(&file)
        .expect("it applies")
        .launch()
        .await
        .expect("launch");
    let (heard, mut hears) = mpsc::unbounded_channel();
    let mut runtime = ai.runtime().clone();
    let mut listener = runtime.new_actor::<AtTheFile>();
    listener.model.heard = Some(heard);
    listener.mutate_on_sync::<acton_ai::config::ConfigReloaded>(|actor, envelope| {
        if let Some(heard) = &actor.model.heard {
            let _ = heard.send(envelope.message().clone());
        }
    });
    listener
        .handle()
        .subscribe::<acton_ai::config::ConfigReloaded>()
        .await;
    let listener = listener.start().await;
    ai.prompt("first").collect().await.expect("under the cap");

    std::fs::write(&file, text.replace("9.0", "2.0")).expect("written");
    let told = hears.recv().await.expect("the file is followed");
    assert_eq!(told.taken, [["budget", "total_usd"]]);
    flush_broadcasts(&ai).await;
    let refused = ai
        .prompt("second")
        .collect()
        .await
        .expect_err("three dollars are spent");
    assert!(refused.to_string().contains("$2.00"), "{refused}");
    listener.stop().await.expect("the listener stops");
    ai.shutdown().await.expect("clean shutdown");
}

/// Passes on what the configuration keeper says about its file.
#[acton_actor]
struct AtTheFile {
    heard: Option<mpsc::UnboundedSender<acton_ai::config::ConfigReloaded>>,
}

/// A price or a cap that the program set is the program's: the
/// configuration does not move it.
#[tokio::test]
async fn a_price_the_program_set_stays() {
    use acton_ai::config::SettingsOutcome;
    let server = MockServer::start(vec![]).await;
    let toml = toml_with_budget(&server, "");
    let launch = |builder: ActonAIBuilder| async {
        builder
            .app_name("budget-own-price")
            .apply_config(acton_ai::config::from_str(&toml).expect("it parses"))
            .expect("it applies")
    };
    let nine = ModelPricing::from_dollars_per_mtok(9.0, 9.0);
    let own_price = launch(ActonAI::builder())
        .await
        .pricing("claude", nine)
        .launch()
        .await
        .expect("launch");
    let own_cap = launch(ActonAI::builder())
        .await
        .budget(Budget::usd(5.0))
        .launch()
        .await
        .expect("launch");
    let started = own_cap.pricing();
    let list = own_price.list_settings().await.expect("listed");
    let price = list.get("providers.claude.pricing").expect("in the list");
    assert!(
        matches!(&price.kind, acton_ai::config::SettingKind::Fixed { .. }),
        "{price:?}"
    );
    assert_eq!(price.shown, "set by the program");
    for ai in [&own_price, &own_cap] {
        let (listener, mut hears) = hear_limits(ai).await;
        // Both prices go up: a lower one waits for its word under a cap.
        let mut dearer = a_price_of(4.0);
        dearer.changes.push(acton_ai::config::SettingChange::set(
            ["providers", "claude", "pricing", "output_per_mtok"],
            20.0,
        ));
        dearer.changes.remove(1);
        let changed = ai.change_settings(dearer).await.expect("answered");
        assert!(
            matches!(changed, SettingsOutcome::Changed { .. }),
            "{changed:?}"
        );
        let heard = hears.recv().await.expect("the round limit changed");
        assert!(heard.rounds && heard.prices.is_empty(), "{heard:?}");
        listener.stop().await.expect("the listener stops");
    }
    assert_eq!(own_price.pricing().get("claude"), Some(&nine));
    assert_eq!(own_cap.pricing().get("claude"), started.get("claude"));
    own_price.shutdown().await.expect("clean shutdown");
    own_cap.shutdown().await.expect("clean shutdown");
}

/// The cap is the program's and in no file. A lower price in the
/// configuration still makes the same use count for less against it from
/// the next start, so it waits for the person's word like any other.
#[tokio::test]
async fn a_lower_price_under_the_programs_own_cap_waits_for_its_word() {
    use acton_ai::config::{Caller, ChangeSettings, SettingsOutcome};
    let server = MockServer::start(vec![]).await;
    let toml = toml_with_budget(&server, "");
    for (cap, waits) in [
        (Budget::usd(5.0), true),
        (Budget::for_provider("claude", 5.0), true),
        (Budget::for_provider_tokens("claude", 1_000), false),
    ] {
        let ai = ActonAI::builder()
            .app_name("budget-own-cap")
            .apply_config(acton_ai::config::from_str(&toml).expect("it parses"))
            .expect("it applies")
            .budget(cap)
            .launch()
            .await
            .expect("launch");
        let list = ai.list_settings().await.expect("listed");
        let price = list.get("providers.claude.pricing").expect("in the list");
        assert_eq!(price.loosens, waits);
        let cheaper = a_price_of(0.5);
        let asked = ai.change_settings(cheaper.clone()).await.expect("answered");
        let SettingsOutcome::Held { word, means, .. } = asked else {
            assert!(!waits, "{asked:?}");
            ai.shutdown().await.expect("clean shutdown");
            continue;
        };
        assert!(waits, "a cap in tokens is not counted in dollars");
        assert_eq!(word, "0.5/0");
        assert!(means[0].contains("counts for less"), "{means:?}");
        // A program has nobody to type a word, and is refused.
        let refused = ai
            .change_settings(ChangeSettings::saved(cheaper.changes, Caller::Program))
            .await
            .expect("answered");
        assert!(matches!(refused, SettingsOutcome::Refused { .. }));
        ai.shutdown().await.expect("clean shutdown");
    }
}

/// A provider that the program priced can be counted, although the
/// configuration names it without a price.
#[tokio::test]
async fn a_first_cap_counts_with_a_price_the_program_set() {
    use acton_ai::config::SettingsOutcome;
    let server = MockServer::start(vec![]).await;
    let unpriced = provider_toml("claude", &server, "sonnet-mock");
    let ai = ActonAI::builder()
        .app_name("budget-program-price")
        .apply_config(acton_ai::config::from_str(&unpriced).expect("it parses"))
        .expect("it applies")
        .pricing("claude", ModelPricing::from_dollars_per_mtok(3.0, 15.0))
        .launch()
        .await
        .expect("launch");
    let capped = ai.change_settings(a_cap_of(2.0)).await.expect("answered");
    assert!(
        matches!(capped, SettingsOutcome::Changed { .. }),
        "{capped:?}"
    );
    ai.shutdown().await.expect("clean shutdown");
}

// =============================================================================
// 2. Status
// =============================================================================

#[tokio::test]
async fn the_usage_snapshot_reports_where_spending_stands() {
    let server = MockServer::start(vec![Round::text("done").with_usage(1_000_000, 0)]).await;
    let ai = runtime_from_toml(
        &toml_with_budget(
            &server,
            "[budget]\ntotal_usd = 4.00\n\n[budget.providers]\nclaude = 3.50\n",
        ),
        "budget-status",
    )
    .await;

    ai.prompt("hello").collect().await.expect("under the cap");
    flush_broadcasts(&ai).await;

    let usage = ai.usage().await.expect("usage");
    let budget = usage
        .budget
        .expect("a configured budget appears in the snapshot");

    let total = budget.total.expect("a total cap was configured");
    assert_eq!(total.spent_microusd, 3_000_000);
    assert_eq!(total.remaining_microusd(), 1_000_000);
    assert_eq!(total.percent_used(), 75);
    assert!((budget.remaining_usd().unwrap() - 1.0).abs() < f64::EPSILON);
    assert!(!budget.is_exceeded());

    let claude = budget.provider("claude").expect("a provider cap");
    assert_eq!(claude.remaining_microusd(), 500_000);

    // The figure the cap is compared against is the figure `usage()` reports.
    assert_eq!(
        usage.cost.expect("everything is priced").total_microusd,
        total.spent_microusd
    );

    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn spending_kept_in_a_ledger_file_is_counted_by_the_next_runtime() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let ledger = dir.path().join("spend.db");
    let budget = format!(
        "[budget]\ntotal_usd = 5.00\nledger = {:?}\n",
        ledger.to_str().expect("a UTF-8 path")
    );

    // The first runtime spends $3.00 of the $5.00 and stops.
    let server = MockServer::start(vec![Round::text("one").with_usage(1_000_000, 0)]).await;
    let ai = runtime_from_toml(&toml_with_budget(&server, &budget), "budget-ledger-1").await;
    ai.prompt("one").collect().await.expect("under the cap");
    flush_broadcasts(&ai).await;
    ai.shutdown().await.expect("clean shutdown");

    // The second starts with that $3.00 already counted, before it has sent
    // anything of its own.
    let server = MockServer::start(vec![
        Round::text("two").with_usage(1_000_000, 0),
        Round::text("never sent").with_usage(1_000_000, 0),
    ])
    .await;
    let ai = runtime_from_toml(&toml_with_budget(&server, &budget), "budget-ledger-2").await;
    let before = ai.usage().await.expect("usage");
    assert_eq!(before.requests, 0, "this runtime has sent nothing yet");
    assert_eq!(
        before.budget.unwrap().total.unwrap().spent_microusd,
        3_000_000
    );

    // $3.00 is under $5.00, so one more request goes out and takes the total
    // to $6.00. The one after that is refused.
    ai.prompt("two").collect().await.expect("under the cap");
    flush_broadcasts(&ai).await;
    let error = ai
        .prompt("three")
        .collect()
        .await
        .expect_err("the cap counts both runtimes");
    let message = error.to_string();
    assert!(message.contains("$6.0000"), "{message}");
    assert_eq!(server.request_count(), 1, "the refused prompt sent nothing");

    ai.shutdown().await.expect("clean shutdown");
}

/// Two models under one entry, each with its price, and a cap on the entry
/// that a ledger keeps.
fn two_models_toml(server: &MockServer, dir: &tempfile::TempDir, second: bool) -> String {
    let further = "[providers.claude.models.\"opus/mock\"]\n\
                   pricing = { input_per_mtok = 4.0, output_per_mtok = 20.0 }\n";
    format!(
        "{}max_tokens = 100000\n{PRICING}{}[budget]\nledger = {:?}\n[budget.providers]\nclaude = 5.0\n",
        provider_toml("claude", server, "sonnet-mock"),
        if second { further } else { "" },
        dir.path().join("spend.db").to_str().expect("a UTF-8 path")
    )
}

/// A cap on a provider counts its further models, each at its own price. It
/// goes on counting what one spent when it is out of the configuration.
#[tokio::test]
async fn a_cap_on_a_provider_counts_its_further_models_even_once_they_are_gone() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let server = MockServer::start(vec![Round::text("one").with_usage(1_000_000, 0)]).await;
    let toml = two_models_toml(&server, &dir, true);
    let ai = runtime_from_toml(&toml, "budget-models-1").await;

    // The entry is the only one, so its main model answers by default.
    assert_eq!(ai.default_provider_name(), "claude");
    let listed: Vec<(String, String, String)> = ai
        .providers()
        .into_iter()
        .map(|one| (one.name, one.model, one.service))
        .collect();
    let row = |name: &str, model: &str| (name.into(), model.into(), "claude".into());
    assert_eq!(
        listed,
        [
            row("claude", "sonnet-mock"),
            row("claude/opus/mock", "opus/mock")
        ]
    );

    ai.prompt("one")
        .provider("claude/opus/mock")
        .collect()
        .await
        .expect("under the cap");
    flush_broadcasts(&ai).await;
    assert_eq!(server.requests()[0]["model"], "opus/mock");
    let standing = ai.usage().await.expect("usage").budget.expect("a budget");
    assert_eq!(standing.providers["claude"].spent_microusd, 4_000_000);
    ai.shutdown().await.expect("clean shutdown");

    // The model's table is taken out. Its $4.00 still count, so the main
    // model has $1.00 left.
    let server = MockServer::start(vec![Round::text("never sent").with_usage(1_000_000, 0)]).await;
    let toml = two_models_toml(&server, &dir, false);
    let ai = runtime_from_toml(&toml, "budget-models-2").await;
    let standing = ai.usage().await.expect("usage").budget.expect("a budget");
    assert_eq!(standing.providers["claude"].spent_microusd, 4_000_000);
    let error = ai
        .prompt("two")
        .collect()
        .await
        .expect_err("a whole answer of $1.50 is more than is left");
    assert!(
        error.to_string().contains("claude"),
        "the entry is named: {error}"
    );
    assert_eq!(server.request_count(), 0);
    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_further_model_without_a_price_fails_a_launch_under_a_dollar_cap() {
    let server = MockServer::start(vec![]).await;
    let toml = format!(
        "{}{PRICING}[providers.claude.models.opus]\n[budget]\ntotal_usd = 5.0\n",
        provider_toml("claude", &server, "sonnet-mock"),
    );
    let config = acton_ai::config::from_str(&toml).expect("the config must parse");
    let error = ActonAI::builder()
        .app_name("budget-models-unpriced")
        .apply_config(config)
        .expect("the config must apply")
        .launch()
        .await
        .expect_err("the model's spending would not be seen")
        .to_string();
    assert!(
        error.contains("[providers.claude.models.opus.pricing]"),
        "{error}"
    );
}

#[tokio::test]
async fn with_a_ledger_a_request_that_could_cross_the_cap_is_not_sent() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let ledger = dir.path().join("spend.db");
    // The first request spends $3.00 of $3.01. Without a ledger the second
    // would be sent, because nothing is over the cap when it is checked,
    // and would take spending to $6.00.
    let server = MockServer::start(vec![
        Round::text("one").with_usage(1_000_000, 0),
        Round::text("never sent").with_usage(1_000_000, 0),
    ])
    .await;
    let budget = format!(
        "[budget]\ntotal_usd = 3.01\nledger = {:?}\n",
        ledger.to_str().expect("a UTF-8 path")
    );
    let ai = runtime_from_toml(&toml_with_budget(&server, &budget), "budget-ledger-hold").await;

    ai.prompt("one")
        .collect()
        .await
        .expect("fits under the cap");
    flush_broadcasts(&ai).await;
    let error = ai
        .prompt("two")
        .collect()
        .await
        .expect_err("the second request's worst case does not fit");

    assert!(error.is_budget_exceeded());
    let message = error.to_string();
    assert!(message.contains("would be exceeded"), "{message}");
    assert!(message.contains("$3.0100"), "{message}");
    assert_eq!(
        server.request_count(),
        1,
        "the refused request sent nothing"
    );
    let spent = ai
        .usage()
        .await
        .expect("usage")
        .budget
        .unwrap()
        .total
        .unwrap();
    assert_eq!(
        spent.spent_microusd, 3_000_000,
        "spending stayed under the cap"
    );

    ai.shutdown().await.expect("clean shutdown");
}

/// $1.00 for everything, with no ledger, and answers that may cost
/// `max_tokens` times $0.000015.
async fn without_a_ledger(server: &MockServer, max_tokens: u64, name: &str) -> ActonAI {
    let provider = provider_toml("claude", server, "sonnet");
    let toml = format!("{provider}max_tokens = {max_tokens}\n{PRICING}[budget]\ntotal_usd = 1.0\n");
    runtime_from_toml(&toml, name).await
}

#[tokio::test]
async fn without_a_ledger_two_at_once_do_not_cross_the_cap() {
    // It says one word and is then silent for longer than the test runs.
    let slow = Round::text_by_word("one two").paced(std::time::Duration::from_secs(600));
    let server = MockServer::start(vec![slow, Round::text("here")]).await;
    let ai = without_a_ledger(&server, 50_000, "budget-at-once").await;
    let works = ai.clone();
    let first = tokio::spawn(async move { works.prompt("go").collect().await });
    while server.request_count() == 0 {
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }

    let refused = ai.prompt("go").collect().await.expect_err("no room");
    assert!(
        matches!(refused.kind, ActonAIErrorKind::OthersOnTheirWay(_)),
        "{refused}"
    );
    assert!(refused.is_budget_exceeded());
    assert_eq!(server.request_count(), 1);

    // One that is cancelled gives its share back.
    first.abort();
    let answer = ai.prompt("go").wait_for_room().collect().await;
    assert_eq!(answer.expect("there is room again").text, "here");
    ai.shutdown().await.expect("clean shutdown");
}

/// A small cap and a large `max_tokens` would refuse every request if the
/// size of one that is alone counted.
#[tokio::test]
async fn without_a_ledger_a_lone_request_may_be_larger_than_the_cap() {
    let small = || Round::text("small").with_usage(1_000, 0);
    let server = MockServer::start(vec![small(), small()]).await;
    let ai = without_a_ledger(&server, 100_000, "budget-alone").await;

    for _ in 0..2 {
        ai.prompt("go").collect().await.expect("nobody else asks");
    }

    assert_eq!(spent(&ai).await, 6_000);
    ai.shutdown().await.expect("clean shutdown");
}

/// Requests that may wait all get their turn, however little room there is.
#[tokio::test]
async fn requests_that_wait_for_room_are_all_served() {
    let small = Round::text("small").with_usage(1_000, 0);
    let server = MockServer::start_looping(vec![small]).await;
    let ai = without_a_ledger(&server, 100_000, "budget-in-turn").await;

    let all = (0..8).map(|_| ai.prompt("go").wait_for_room().collect());
    let answers = futures::future::join_all(all).await;

    for answer in answers {
        answer.expect("it gets its turn");
    }
    assert_eq!(server.request_count(), 8);
    assert_eq!(spent(&ai).await, 24_000);
    ai.shutdown().await.expect("clean shutdown");
}

/// The same with a ledger, which holds their most against the cap and, in the
/// end, only what they cost.
#[tokio::test]
async fn requests_that_wait_for_room_on_a_ledger_are_all_served() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let small = Round::text("small").with_usage(1_000, 0);
    let server = MockServer::start_looping(vec![small]).await;
    let toml = toml_with_budget(&server, &ledger_budget(&dir, 0.10));
    let ai = runtime_from_toml(&toml, "budget-ledger-turns").await;

    let all = (0..8).map(|_| ai.prompt("go").wait_for_room().collect());
    let answers = futures::future::join_all(all).await;

    for answer in answers {
        answer.expect("it gets its turn");
    }
    assert_eq!(server.request_count(), 8);
    ai.shutdown().await.expect("clean shutdown");
    let ai = runtime_from_toml(&toml, "budget-ledger-turns-again").await;
    assert_eq!(spent(&ai).await, 24_000);
    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_request_that_fails_gives_back_what_was_set_aside_for_it() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let ledger = dir.path().join("spend.db");
    // The cap has room for one request's worst case and not for two. Every
    // attempt is a request of its own, so the later ones only go out if the
    // failed ones gave their holds back.
    let server = MockServer::start(vec![
        Round::server_error(),
        Round::server_error(),
        Round::server_error(),
        Round::server_error(),
        Round::text("served").with_usage(10, 10),
    ])
    .await;
    let budget = format!(
        "[budget]\ntotal_usd = 0.10\nledger = {:?}\n",
        ledger.to_str().expect("a UTF-8 path")
    );
    let ai = runtime_from_toml(&toml_with_budget(&server, &budget), "budget-ledger-release").await;

    let mut served = None;
    for _ in 0..5 {
        match ai.prompt("try").collect().await {
            Ok(response) => {
                served = Some(response.text);
                break;
            }
            Err(error) => assert!(
                !error.is_budget_exceeded(),
                "a failed request must not keep its hold: {error}"
            ),
        }
    }

    assert_eq!(served.as_deref(), Some("served"));
    ai.shutdown().await.expect("clean shutdown");
}

/// What the budget sets aside for a small request to the scripted provider:
/// its 4,096 token output limit at $15 per MTok, plus a little input.
const SMALL_REQUEST_HOLD: std::ops::RangeInclusive<u64> = 61_440..=62_500;

/// What a runtime's budget says has been spent, in micro-USD.
async fn spent(ai: &ActonAI) -> u64 {
    flush_broadcasts(ai).await;
    ai.usage()
        .await
        .expect("usage")
        .budget
        .expect("a budget")
        .total
        .expect("a total cap")
        .spent_microusd
}

fn ledger_budget(dir: &tempfile::TempDir, total_usd: f64) -> String {
    format!(
        "[budget]\ntotal_usd = {total_usd}\nledger = {:?}\n",
        dir.path().join("spend.db").to_str().expect("a UTF-8 path")
    )
}

#[tokio::test]
async fn a_stream_that_breaks_partway_is_charged_its_whole_hold() {
    // It says that something went wrong, or it only stops, each of the three
    // times it is asked.
    for broken in [
        Round::mid_stream_error("half an ans", "boom"),
        Round::breaks_off("half an ans"),
    ] {
        let dir = tempfile::tempdir().expect("a temporary directory");
        let server = MockServer::start_looping(vec![broken]).await;
        let ai = runtime_from_toml(
            &toml_with_budget(&server, &ledger_budget(&dir, 1.0)),
            "budget-ledger-broken-stream",
        )
        .await;

        let _ = ai.prompt("go").collect().await;

        // The provider produced output before it broke and reported no usage.
        // What it billed is unknown, so the whole hold is charged, not
        // nothing.
        assert_eq!(server.request_count(), 3);
        let spent = spent(&ai).await / 3;
        assert!(SMALL_REQUEST_HOLD.contains(&spent), "{spent}");
        ai.shutdown().await.expect("clean shutdown");
    }
}

#[tokio::test]
async fn an_answer_that_reports_no_usage_is_charged_its_whole_hold() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let server = MockServer::start(vec![Round::text("no usage here")]).await;
    let ai = runtime_from_toml(
        &toml_with_budget(&server, &ledger_budget(&dir, 1.0)),
        "budget-ledger-no-usage",
    )
    .await;

    ai.prompt("go").collect().await.expect("an answer");

    let spent = spent(&ai).await;
    assert!(SMALL_REQUEST_HOLD.contains(&spent), "{spent}");
    ai.shutdown().await.expect("clean shutdown");
}

/// A runtime that has spent $0.00018 on one answered request and whose
/// second request waits for its turn, behind a limit of one a minute.
///
/// The cap has room for the hold of one more request and not of two, so a
/// third request that is refused shows that the second one has its hold.
async fn with_a_request_that_waits(
    server: &MockServer,
    dir: &tempfile::TempDir,
    name: &str,
) -> (ActonAI, tokio::task::JoinHandle<()>) {
    let limit = "[providers.claude.rate_limit]\n\
         requests_per_minute = 1\ntokens_per_minute = 0\n";
    let budget = format!("{limit}{}", ledger_budget(dir, 0.10));
    let ai = runtime_from_toml(&toml_with_budget(server, &budget), name).await;
    ai.prompt("first").collect().await.expect("an answer");
    assert_eq!(spent(&ai).await, 180);

    let asking = ai.clone();
    let waiting = tokio::spawn(async move {
        let _ = asking.prompt("second").collect().await;
    });
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    let refused = ai.prompt("third").collect().await.expect_err("no room");
    assert!(refused.is_budget_exceeded(), "{refused}");
    assert!(!waiting.is_finished(), "the second request still waits");
    assert_eq!(server.request_count(), 1, "and was not sent");
    (ai, waiting)
}

#[tokio::test]
async fn a_request_cancelled_while_it_waits_its_turn_costs_nothing() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let server = MockServer::start(vec![Round::text("one").with_usage(10, 10)]).await;
    let (ai, waiting) = with_a_request_that_waits(&server, &dir, "budget-waiting-left").await;

    waiting.abort();
    let _ = waiting.await;

    let last = ai
        .shutdown_with_usage(std::time::Duration::from_secs(20))
        .await;
    assert!(last.settled, "it left the queue");
    let usage = last.usage.expect("usage");
    assert_eq!((usage.requests, usage.estimated_requests), (1, 0));
    assert_only_the_first_was_charged(&server, &dir).await;
}

#[tokio::test]
async fn a_request_that_waits_its_turn_when_the_runtime_stops_costs_nothing() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let server = MockServer::start(vec![Round::text("one").with_usage(10, 10)]).await;
    let (ai, waiting) = with_a_request_that_waits(&server, &dir, "budget-waiting-stop").await;

    ai.shutdown().await.expect("clean shutdown");
    waiting.abort();
    let _ = waiting.await;

    assert_only_the_first_was_charged(&server, &dir).await;
}

/// Opens the ledger file again: a hold left in it would be charged now.
async fn assert_only_the_first_was_charged(server: &MockServer, dir: &tempfile::TempDir) {
    let ai = runtime_from_toml(
        &toml_with_budget(server, &ledger_budget(dir, 0.10)),
        "budget-waiting-reopened",
    )
    .await;
    assert_eq!(spent(&ai).await, 180);
    ai.shutdown().await.expect("clean shutdown");
}

/// A server that accepts connections and never answers. It says so on the
/// channel each time a request has started to arrive.
async fn silent_server() -> (
    String,
    tokio::sync::mpsc::UnboundedReceiver<()>,
    tokio::task::JoinHandle<()>,
) {
    use tokio::io::AsyncReadExt;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let url = format!("http://{}/v1", listener.local_addr().expect("an address"));
    let (arrived, arrivals) = tokio::sync::mpsc::unbounded_channel();
    let task = tokio::spawn(async move {
        let mut open = Vec::new();
        while let Ok((mut socket, _)) = listener.accept().await {
            let mut first = [0_u8; 1];
            if matches!(socket.read(&mut first).await, Ok(1)) {
                let _ = arrived.send(());
            }
            open.push(socket);
        }
    });
    (url, arrivals, task)
}

#[tokio::test]
async fn a_request_cancelled_before_any_answer_is_settled_and_not_left_held() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let (url, mut arrivals, server) = silent_server().await;
    let toml = format!(
        // The window is stated so that launch asks this server nothing: it
        // would never answer, and the first request to arrive has to be the
        // prompt.
        "[providers.claude]\ntype = \"openai\"\nmodel = \"m\"\nbase_url = \"{url}\"\n\
         context_window_tokens = 8192\n{PRICING}{}",
        ledger_budget(&dir, 1.0)
    );
    let ai = runtime_from_toml(&toml, "budget-ledger-cancelled").await;

    // The caller gives up while the request is on the wire: not after a
    // guessed delay, but once the server has seen the request arrive.
    let gave_up = tokio::time::timeout(std::time::Duration::from_secs(30), async {
        tokio::select! {
            answer = ai.prompt("go").collect() => Some(answer),
            _ = arrivals.recv() => None,
        }
    })
    .await
    .expect("the request never reached the server");
    assert!(gave_up.is_none(), "the server never answers");

    // The provider was told to stop and said how the request ended. It was
    // sent, so its whole hold is charged; nothing stays held. Whoever opens
    // the file next finds one charge and no abandoned hold on top of it.
    let charged = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        loop {
            let spent = spent(&ai).await;
            if spent > 0 {
                return spent;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the cancelled request was never settled");
    assert!(SMALL_REQUEST_HOLD.contains(&charged), "{charged}");
    ai.shutdown().await.expect("clean shutdown");
    server.abort();

    let ai = runtime_from_toml(&toml, "budget-ledger-cancelled-2").await;
    assert_eq!(spent(&ai).await, charged, "settled once, not twice");
    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_refused_connection_costs_nothing_and_holds_nothing() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    // A port no other test's server can be given, so nothing answers in
    // place of the refusal.
    let down = mock_llm::RefusedAddress::hold();
    let closed = down.address();
    // Room for one request and not for two, so a hold that was kept or
    // charged would refuse the next attempt.
    let toml = format!(
        "[providers.claude]\ntype = \"openai\"\nmodel = \"m\"\nbase_url = \"http://{closed}/v1\"\n\
         {PRICING}{}",
        ledger_budget(&dir, 0.10)
    );
    let ai = runtime_from_toml(&toml, "budget-ledger-refused").await;

    for attempt in 0..3 {
        let error = ai
            .prompt("go")
            .collect()
            .await
            .expect_err("nothing is listening");
        assert!(
            !error.is_budget_exceeded(),
            "attempt {attempt}: an outage must not use up the budget: {error}"
        );
    }

    assert_eq!(spent(&ai).await, 0);
    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn the_refusing_address_refuses_at_once_and_is_never_given_away() {
    let down = mock_llm::RefusedAddress::hold();

    // At once: a system that left the connection unanswered would have the
    // client wait out its connect timeout, which is over a minute.
    let attempt = tokio::net::TcpStream::connect(down.address());
    let error = tokio::time::timeout(std::time::Duration::from_secs(5), attempt)
        .await
        .expect("the connection must be refused, not left to time out")
        .expect_err("nothing listens on the refusing address");
    assert_eq!(error.kind(), std::io::ErrorKind::ConnectionRefused);

    // A server that asks for a free port is given one from the system's
    // range for those, which starts far above the ports with fixed uses.
    let server = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a free port");
    let given = server.local_addr().expect("its address").port();
    assert!(given >= 1024, "a free port is never a low one: {given}");
    assert_ne!(given, down.address().port());
}

#[tokio::test]
async fn a_second_runtime_on_a_ledger_in_use_fails_to_launch() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let server = MockServer::start(vec![]).await;
    let toml = toml_with_budget(&server, &ledger_budget(&dir, 1.0));
    let first = runtime_from_toml(&toml, "budget-ledger-owner").await;

    let config = acton_ai::config::from_str(&toml).expect("the config must parse");
    let second = ActonAI::builder()
        .app_name("budget-ledger-intruder")
        .apply_config(config)
        .expect("the config must apply")
        .launch()
        .await;
    let Err(error) = second else {
        panic!("two runtimes must not share one ledger file");
    };
    assert!(
        error.to_string().contains("another process is using it"),
        "{error}"
    );

    first.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_ledger_that_cannot_be_opened_fails_the_launch() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let ledger = dir.path().join("spend.db");
    std::fs::write(&ledger, "this is a sentence and not a database at all").expect("written");
    let server = MockServer::start(vec![]).await;
    let toml = toml_with_budget(
        &server,
        &format!(
            "[budget]\ntotal_usd = 5.00\nledger = {:?}\n",
            ledger.to_str().expect("a UTF-8 path")
        ),
    );

    let config = acton_ai::config::from_str(&toml).expect("the config must parse");
    let launched = ActonAI::builder()
        .app_name("budget-ledger-unreadable")
        .apply_config(config)
        .expect("the config must apply")
        .launch()
        .await;
    let Err(error) = launched else {
        panic!("a ledger that is not a database must fail the launch");
    };
    let error = error.to_string();

    assert!(error.contains("spend ledger"), "{error}");
}

// =============================================================================
// 3. Events
// =============================================================================

/// Collects every [`BudgetEvent`] on the broker and answers for them.
///
/// A test-owned subscriber, which is both the point (it proves the events are
/// broadcast for anyone, not just the facade's callback) and the barrier: the
/// `ask` below cannot be answered before the events ahead of it in the same
/// FIFO inbox have been handled.
#[acton_actor]
struct EventSpy {
    seen: Vec<String>,
}

#[acton_message]
struct GetSeenEvents;

impl Request for GetSeenEvents {
    type Response = SeenEvents;
}

#[acton_message]
struct SeenEvents {
    events: Vec<String>,
}

async fn spawn_event_spy(runtime: &mut ActorRuntime) -> ActorHandle {
    let mut builder = runtime.new_actor_with_name::<EventSpy>("event_spy".to_string());

    builder.mutate_on::<BudgetEvent>(|actor, envelope| {
        actor.model.seen.push(format!("{:?}", envelope.message()));
        Reply::ready()
    });

    builder.act_on::<GetSeenEvents>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let events = actor.model.seen.clone();
        Reply::pending(async move {
            reply.send(SeenEvents { events }).await;
        })
    });

    // On the builder, before start: a subscription registered afterwards is
    // silently ignored.
    builder.handle().subscribe::<BudgetEvent>().await;

    builder.start().await
}

#[tokio::test]
async fn a_warning_fires_once_however_many_reports_follow_it() {
    // $3.00 a round against a $10.00 cap warning at 80% ($8.00):
    // 30%, then 60%, then 90% — one crossing — then 120%, which is the cap
    // itself and must not repeat the warning.
    let server = MockServer::start(vec![
        Round::text("one").with_usage(1_000_000, 0),
        Round::text("two").with_usage(1_000_000, 0),
        Round::text("three").with_usage(1_000_000, 0),
        Round::text("four").with_usage(1_000_000, 0),
    ])
    .await;
    let mut ai = runtime_from_toml(
        &toml_with_budget(&server, "[budget]\ntotal_usd = 10.00\n"),
        "budget-warning",
    )
    .await;

    let spy = spawn_event_spy(ai.runtime_mut()).await;

    for prompt in ["one", "two", "three"] {
        ai.prompt(prompt).collect().await.expect("under the cap");
        flush_broadcasts(&ai).await;
        // Asking the accountant proves it has folded the report ahead of this
        // ask, and therefore broadcast any crossing the report caused.
        ai.usage().await.expect("usage");
    }
    // And that broadcast has reached the spy's inbox.
    flush_broadcasts(&ai).await;

    let seen = spy.ask(GetSeenEvents).await.expect("the spy must answer");
    let warnings = seen
        .events
        .iter()
        .filter(|event| event.contains("ThresholdCrossed"))
        .count();

    assert_eq!(
        warnings, 1,
        "the 80% warning must fire once, not once per report: {:?}",
        seen.events
    );

    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn crossing_the_cap_broadcasts_exceeded_once() {
    let server = MockServer::start(vec![
        Round::text("one").with_usage(1_000_000, 0),
        Round::text("two").with_usage(1_000_000, 0),
    ])
    .await;
    // Warnings off, so the only events are the cap itself.
    let mut ai = runtime_from_toml(
        &toml_with_budget(&server, "[budget]\ntotal_usd = 4.00\nwarn_at_percent = 0\n"),
        "budget-exceeded-event",
    )
    .await;

    let spy = spawn_event_spy(ai.runtime_mut()).await;

    ai.prompt("one").collect().await.expect("under the cap");
    flush_broadcasts(&ai).await;
    ai.usage().await.expect("usage");

    // $6.00 of a $4.00 cap: over, and the request that took it there is the
    // one already in flight, which is allowed to complete.
    ai.prompt("two")
        .collect()
        .await
        .expect("checked before the cap was hit");
    flush_broadcasts(&ai).await;
    ai.usage().await.expect("usage");
    flush_broadcasts(&ai).await;

    let seen = spy.ask(GetSeenEvents).await.expect("the spy must answer");
    assert_eq!(
        seen.events.len(),
        1,
        "exactly one event, and it must be the cap: {:?}",
        seen.events
    );
    assert!(seen.events[0].contains("Exceeded"), "{:?}", seen.events);

    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn the_on_budget_event_callback_fires() {
    let server = MockServer::start(vec![Round::text("one").with_usage(1_000_000, 0)]).await;

    // A channel, not a lock plus a poll: `recv().await` is a barrier that
    // completes exactly when the callback has run.
    let (tx, mut rx) = mpsc::unbounded_channel();
    let tx = Arc::new(tx);

    let toml = format!(
        "{}{PRICING}[budget]\ntotal_usd = 2.00\n",
        provider_toml("claude", &server, "sonnet-mock")
    );
    let config = acton_ai::config::from_str(&toml).expect("the config must parse");
    let ai = ActonAI::builder()
        .app_name("budget-callback")
        .apply_config(config)
        .expect("apply_config")
        .on_budget_event(move |event| {
            let _ = tx.send(event.to_string());
        })
        .launch()
        .await
        .expect("launch");

    ai.prompt("one")
        .collect()
        .await
        .expect("the first round completes");

    // $3.00 of a $2.00 cap crosses both the 80% warning and the cap itself.
    let first = rx.recv().await.expect("the callback must fire");
    let second = rx.recv().await.expect("the cap event must follow");

    assert!(first.contains("total budget at"), "first = {first}");
    assert!(second.contains("exceeded"), "second = {second}");

    ai.shutdown().await.expect("clean shutdown");
}

// =============================================================================
// 4. Fail-closed configuration
// =============================================================================

// A token cap: the cap for a provider with no price, such as a ChatGPT plan.

#[tokio::test]
async fn a_provider_that_reports_no_usage_still_fills_its_token_cap() {
    // The rounds send no usage at all, as some compatible servers do when
    // streaming. Each answer is counted by estimate, so the cap fills.
    let answer = "x".repeat(300);
    let server = MockServer::start(vec![Round::text(&answer), Round::text("never sent")]).await;
    let toml = format!(
        "{}[budget.provider_tokens]\nclaude = 100\n",
        provider_toml("claude", &server, "sonnet-mock")
    );
    let ai = runtime_from_toml(&toml, "token-cap-no-usage").await;

    ai.prompt("first")
        .collect()
        .await
        .expect("under the cap when it is checked");
    flush_broadcasts(&ai).await;
    let error = ai
        .prompt("second")
        .collect()
        .await
        .expect_err("the estimate filled the cap");

    assert!(
        matches!(&error.kind, ActonAIErrorKind::TokenCapReached { .. }),
        "{error:?}"
    );
    assert_eq!(server.request_count(), 1);
    let usage = ai.usage().await.expect("usage");
    assert_eq!(usage.estimated_requests, 1, "and it is marked as one");
    assert_eq!(usage.providers["claude"].estimated_requests, 1);
    assert!(
        usage.providers["claude"].usage.output_tokens >= 100,
        "300 bytes of answer are at least 100 tokens: {:?}",
        usage.providers["claude"].usage
    );

    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_cap_goes_on_in_the_next_runtime_from_what_the_first_one_used() {
    let server = MockServer::start(vec![
        Round::text("first").with_usage(700, 100),
        Round::text("second").with_usage(300, 100),
        Round::text("never sent").with_usage(1, 1),
    ])
    .await;
    let toml = format!(
        "{}[budget.provider_tokens]\nclaude = 1000\n",
        provider_toml("claude", &server, "sonnet-mock")
    );

    let first = runtime_from_toml(&toml, "carry-first").await;
    first
        .prompt("first")
        .collect()
        .await
        .expect("under the cap");
    flush_broadcasts(&first).await;
    let carried = first.usage().await.expect("usage").to_carry();
    first.shutdown().await.expect("clean shutdown");

    let second = ActonAI::builder()
        .app_name("carry-second")
        .apply_config(acton_ai::config::from_str(&toml).expect("the config must parse"))
        .expect("the config must apply")
        .spend_carried(carried)
        .launch()
        .await
        .expect("the runtime launches");

    // 800 of 1,000 carried: one more request fits, and takes it to 1,200.
    let standing = second
        .usage()
        .await
        .expect("usage")
        .budget
        .expect("a budget");
    assert_eq!(standing.provider_tokens["claude"].spent_tokens, 800);
    second
        .prompt("second")
        .collect()
        .await
        .expect("still under");
    flush_broadcasts(&second).await;
    let error = second
        .prompt("third")
        .collect()
        .await
        .expect_err("the cap counts both runtimes");
    assert!(
        matches!(
            &error.kind,
            ActonAIErrorKind::TokenCapReached {
                spent_tokens: 1_200,
                ..
            }
        ),
        "{error:?}"
    );
    let usage = second.usage().await.expect("usage");
    assert_eq!(usage.requests, 1, "its own work only");
    assert_eq!(usage.to_carry().providers["claude"].input_tokens, 1_000);

    second.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_provider_with_no_price_is_stopped_by_its_token_cap() {
    // No pricing anywhere. The first answer uses 1,200 tokens of 1,000: it
    // completes, because the cap was clear when it was checked.
    let server = MockServer::start(vec![
        Round::text("first").with_usage(900, 300),
        Round::text("never sent").with_usage(1, 1),
    ])
    .await;
    let toml = format!(
        "{}[budget.provider_tokens]\nclaude = 1000\n",
        provider_toml("claude", &server, "sonnet-mock")
    );
    let ai = runtime_from_toml(&toml, "token-cap").await;

    ai.prompt("first")
        .collect()
        .await
        .expect("under the cap when it is checked");
    flush_broadcasts(&ai).await;
    let error = ai
        .prompt("second")
        .collect()
        .await
        .expect_err("the token cap is spent");

    assert!(error.is_budget_exceeded(), "{error}");
    assert!(
        matches!(
            &error.kind,
            ActonAIErrorKind::TokenCapReached {
                provider,
                limit_tokens: 1_000,
                spent_tokens: 1_200,
            } if provider == "claude"
        ),
        "{error:?}"
    );
    let message = error.to_string();
    assert!(
        message.contains("`budget.provider_tokens.claude`"),
        "{message}"
    );
    assert_eq!(
        error.cap_setting().expect("a cap"),
        ["budget", "provider_tokens", "claude"]
    );
    assert_eq!(
        server.request_count(),
        1,
        "a refusal must not reach the wire"
    );
    let standing = ai.usage().await.expect("usage").budget.expect("a budget");
    assert_eq!(standing.provider_tokens["claude"].spent_tokens, 1_200);
    assert!(standing.is_exceeded());
    assert_eq!(standing.total, None, "no dollar cap was set");

    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn with_a_ledger_a_token_cap_is_not_crossed_and_the_count_outlives_the_process() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let ledger = dir.path().join("spend.db");
    // The provider may answer with up to 4,096 tokens. The first request
    // fits under 10,000 and uses 7,000. The second could reach past the
    // cap, so it is not sent.
    let server = MockServer::start(vec![
        Round::text("one").with_usage(6_000, 1_000),
        Round::text("never sent").with_usage(1, 1),
    ])
    .await;
    let toml = format!(
        "{}[budget]\nledger = {:?}\n[budget.provider_tokens]\nclaude = 10000\n",
        provider_toml("claude", &server, "sonnet-mock"),
        ledger.to_str().expect("a UTF-8 path")
    );
    let ai = runtime_from_toml(&toml, "token-cap-ledger").await;

    ai.prompt("one")
        .collect()
        .await
        .expect("fits under the cap");
    flush_broadcasts(&ai).await;
    let error = ai
        .prompt("two")
        .collect()
        .await
        .expect_err("the second request's worst case does not fit");

    assert!(error.is_budget_exceeded(), "{error}");
    assert!(
        matches!(
            &error.kind,
            ActonAIErrorKind::TokenCapWouldBeExceeded {
                limit_tokens: 10_000,
                committed_tokens: 7_000,
                ..
            }
        ),
        "{error:?}"
    );
    assert_eq!(
        server.request_count(),
        1,
        "the refused request sent nothing"
    );
    ai.shutdown().await.expect("clean shutdown");

    // A new process on the same file starts from what was counted.
    let next = runtime_from_toml(&toml, "token-cap-ledger-next").await;
    let standing = next.usage().await.expect("usage").budget.expect("a budget");
    assert_eq!(standing.provider_tokens["claude"].spent_tokens, 7_000);
    next.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_token_cap_covers_a_provider_with_no_price_beside_a_dollar_cap() {
    let server = MockServer::start(vec![Round::text("fine").with_usage(10, 10)]).await;
    let toml = format!(
        "{}[budget]\ntotal_usd = 5.00\n[budget.provider_tokens]\nclaude = 1000\n",
        provider_toml("claude", &server, "sonnet-mock")
    );
    let ai = runtime_from_toml(&toml, "token-cap-beside-dollars").await;

    ai.prompt("hello")
        .collect()
        .await
        .expect("usage with no price is covered by the token cap");
    flush_broadcasts(&ai).await;

    let standing = ai.usage().await.expect("usage").budget.expect("a budget");
    assert_eq!(standing.provider_tokens["claude"].spent_tokens, 20);
    assert_eq!(
        standing.total.expect("a dollar cap").spent_microusd,
        0,
        "the dollar cap covers priced providers only"
    );
    assert!(!standing.is_exceeded());

    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_dollar_budget_beside_a_chatgpt_plan_says_to_cap_it_in_tokens() {
    let error = ActonAI::builder()
        .app_name("budget-plan")
        .provider_named("plan", ProviderConfig::chatgpt_plan("gpt-plan"))
        .budget(Budget::usd(5.00))
        .launch()
        .await
        .expect_err("a plan has no price, so a dollar cap alone cannot hold");

    let message = error.to_string();
    assert!(message.contains("ChatGPT plan"), "{message}");
    assert!(message.contains("chatgpt_tokens = 2000000"), "{message}");
}

/// Answers every request with 300 tokens in and 100 out.
#[derive(Debug)]
struct Metered;

#[async_trait::async_trait]
impl acton_ai::llm::LLMClient for Metered {
    async fn send_request(
        &self,
        _: acton_ai::llm::ClientRequest<'_>,
    ) -> Result<acton_ai::llm::LLMClientResponse, acton_ai::llm::LLMError> {
        let usage = Usage {
            input_tokens: 300,
            output_tokens: 100,
            ..Usage::default()
        };
        Ok(acton_ai::llm::LLMClientResponse::new("fine", StopReason::EndTurn).with_usage(usage))
    }

    fn provider_name(&self) -> &'static str {
        "metered"
    }
}

/// Launches a runtime with the two plan providers `fast` and `careful`, a
/// third that is no plan, and `budget` in its configuration. The clients
/// are the test's own, so nobody has to sign in.
async fn launch_on_a_plan(budget: &str) -> Result<ActonAI, ActonAIError> {
    let plan = |name: &str| format!("[providers.{name}]\ntype = \"chatgpt\"\nmodel = \"{name}\"\n");
    let toml = format!(
        "default_provider = \"fast\"\n{}{}[providers.other]\ntype = \"ollama\"\n\
         model = \"m\"\n[providers.other.pricing]\ninput_per_mtok = 1.0\n\
         output_per_mtok = 1.0\n{budget}",
        plan("fast"),
        plan("careful"),
    );
    ActonAI::builder()
        .app_name("budget-sign-in")
        .apply_config(acton_ai::config::from_str(&toml).expect("the config must parse"))
        .expect("the config must apply")
        .provider_client(
            "fast",
            ProviderConfig::chatgpt_plan("fast"),
            Arc::new(Metered),
        )
        .provider_client(
            "careful",
            ProviderConfig::chatgpt_plan("careful"),
            Arc::new(Metered),
        )
        .provider_client("other", ProviderConfig::custom("m"), Arc::new(Metered))
        .launch()
        .await
}

async fn asked(ai: &ActonAI, provider: &str) -> Result<(), ActonAIError> {
    ai.prompt("hello").provider(provider).collect().await?;
    flush_broadcasts(ai).await;
    Ok(())
}

/// Two providers on one sign-in use one plan. The cap on it counts both,
/// refuses both, and leaves a provider that is no plan alone.
#[tokio::test]
async fn a_cap_on_the_sign_in_counts_every_provider_on_it() {
    let ai = launch_on_a_plan("[budget]\nchatgpt_tokens = 700\n")
        .await
        .expect("launch");

    asked(&ai, "fast").await.expect("400 of 700 after it");
    asked(&ai, "careful")
        .await
        .expect("under when it is checked");
    for provider in ["fast", "careful"] {
        let error = asked(&ai, provider).await.expect_err("800 of 700");
        assert!(error.is_budget_exceeded(), "{error}");
        assert!(
            matches!(
                error.kind,
                ActonAIErrorKind::SignInTokenCapReached {
                    limit_tokens: 700,
                    spent_tokens: 800,
                }
            ),
            "{error:?}"
        );
        assert_eq!(
            error.cap_setting().expect("a cap"),
            ["budget", "chatgpt_tokens"]
        );
        assert!(error.to_string().contains("`budget.chatgpt_tokens`"));
    }
    asked(&ai, "other").await.expect("it is on no sign-in");

    let usage = ai.usage().await.expect("usage");
    let together = usage.sign_in_use(["fast", "careful"]);
    assert_eq!(
        (together.used_tokens, together.cap_tokens),
        (800, Some(700))
    );
    assert_eq!(usage.plan_use(["fast"])["fast"], together);
    ai.shutdown().await.expect("clean shutdown");
}

/// With a ledger the count of both outlives the process, and a request
/// whose worst case does not fit is not sent.
#[tokio::test]
async fn a_cap_on_the_sign_in_survives_a_restart_with_a_ledger() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let budget = format!(
        "[budget]\nchatgpt_tokens = 100000\nledger = {:?}\n",
        dir.path().join("spend.db").to_str().expect("a UTF-8 path")
    );
    let first = launch_on_a_plan(&budget).await.expect("launch");
    asked(&first, "fast").await.expect("fits");
    asked(&first, "careful").await.expect("fits");
    first.shutdown().await.expect("clean shutdown");

    let next = launch_on_a_plan(&budget.replace("100000", "1000"))
        .await
        .expect("launch");
    let error = asked(&next, "careful")
        .await
        .expect_err("its worst case does not fit in what is left");
    assert!(
        matches!(
            error.kind,
            ActonAIErrorKind::SignInTokenCapWouldBeExceeded {
                limit_tokens: 1_000,
                committed_tokens: 800,
                ..
            }
        ),
        "{error:?}"
    );
    next.shutdown().await.expect("clean shutdown");
}

/// Beside a cap in dollars, every plan needs a cap in tokens that counts
/// it: its own or the one on the sign-in.
#[tokio::test]
async fn a_launch_takes_either_token_cap_for_a_plan_and_refuses_neither() {
    let own = "[budget.provider_tokens]\nfast = 10\ncareful = 10\n";
    let one = "[budget.provider_tokens]\nfast = 10\n";
    for (caps, launches) in [
        ("chatgpt_tokens = 1000\n".to_string(), true),
        (format!("chatgpt_tokens = 1000\n{one}"), true),
        (own.to_string(), true),
        (one.to_string(), false),
        (String::new(), false),
    ] {
        let launched = launch_on_a_plan(&format!("[budget]\ntotal_usd = 5.0\n{caps}")).await;
        assert_eq!(launched.is_ok(), launches, "{caps}");
        if let Ok(ai) = launched {
            ai.shutdown().await.expect("clean shutdown");
        }
    }
}

/// A person who signed out keeps the cap in the file. The program starts and
/// says that the cap has nothing to count, the row is there to change it,
/// and it holds from the first start with a provider on the sign-in, also
/// one that only the program knows of.
#[tokio::test]
async fn a_cap_on_the_sign_in_waits_for_a_provider_that_uses_it() {
    use acton_ai::launch::LaunchEvent;
    let launch = |toml: &str, signed_in: bool| {
        let (said, hears) = std::sync::mpsc::channel();
        let config = acton_ai::config::from_str(toml).expect("the config must parse");
        let mut builder = ActonAI::builder()
            .app_name("budget-no-sign-in")
            .apply_config(config)
            .expect("the config must apply")
            .provider_client("mine", ProviderConfig::custom("m"), Arc::new(Metered))
            .default_provider("mine")
            .launch_reporter(move |event| {
                if let LaunchEvent::BudgetNotice { text } = event {
                    said.send(text).expect("the test listens");
                }
            });
        if signed_in {
            let plan = ProviderConfig::chatgpt_plan("fast");
            builder = builder.provider_client("plan", plan, Arc::new(Metered));
        }
        async move { (builder.launch().await.expect("it starts"), hears) }
    };
    let row = async |ai: &ActonAI| {
        let list = ai.list_settings().await.expect("listed");
        list.get("budget.chatgpt_tokens")
            .map(|row| row.shown.clone())
    };
    let capped = "[budget]\nchatgpt_tokens = 100\n";

    let (ai, hears) = launch(capped, false).await;
    let notices = ai.budget_launch_notices();
    assert_eq!(notices, hears.try_iter().collect::<Vec<_>>());
    let [notice] = notices.as_slice() else {
        panic!("one notice: {notices:?}");
    };
    assert!(notice.contains("100 tokens"), "{notice}");
    assert_eq!(row(&ai).await.as_deref(), Some("100 tokens"));
    for _ in 0..2 {
        asked(&ai, "mine")
            .await
            .expect("the cap is not on this one");
    }
    ai.shutdown().await.expect("clean shutdown");

    let (ai, hears) = launch(capped, true).await;
    assert_eq!(hears.try_iter().count(), 0);
    let mut refused = false;
    for _ in 0..10 {
        refused = refused || asked(&ai, "plan").await.is_err();
    }
    assert!(refused, "the cap holds the provider that the program added");
    ai.shutdown().await.expect("clean shutdown");

    // Without a cap, there is a row to set one where something is on the
    // sign-in.
    for signed_in in [true, false] {
        let (ai, _hears) = launch("", signed_in).await;
        assert_eq!(row(&ai).await.is_some(), signed_in);
        ai.shutdown().await.expect("clean shutdown");
    }
}

/// While a runtime runs, the cap is set and counts at once. A provider's
/// own token cap may go once this one covers it. This one may not, while a
/// cap in dollars has nothing else to count the plan with.
#[tokio::test]
async fn a_cap_on_the_sign_in_is_changed_while_running() {
    use acton_ai::config::{Caller, ChangeSettings, SettingChange, SettingsOutcome};
    let ai = launch_on_a_plan(
        "[budget]\ntotal_usd = 5.0\n[budget.provider_tokens]\nfast = 5000\ncareful = 5000\n",
    )
    .await
    .expect("launch");
    let change = |changes: Vec<SettingChange>| {
        ai.change_settings(ChangeSettings::for_this_run(changes, Caller::Person))
    };
    let without_own = || {
        ["fast", "careful"]
            .map(|name| SettingChange::unset(["budget", "provider_tokens", name]))
            .to_vec()
    };
    let shared = ["budget", "chatgpt_tokens"];

    asked(&ai, "fast").await.expect("under every cap");
    let early = change(without_own()).await.expect("answered");
    assert!(
        matches!(early, SettingsOutcome::Refused { .. }),
        "{early:?}"
    );

    let set = change(vec![SettingChange::set(shared, 400)]).await;
    let set = set.expect("answered");
    assert!(matches!(set, SettingsOutcome::Changed { .. }), "{set:?}");
    // Whoever counts hears of the change through the broker.
    flush_broadcasts(&ai).await;
    let refused = asked(&ai, "careful").await.expect_err("fast used it up");
    assert!(
        matches!(refused.kind, ActonAIErrorKind::SignInTokenCapReached { .. }),
        "{refused:?}"
    );

    // A cap that goes away waits for the person's word, and is let go.
    let covered = change(without_own()).await.expect("answered");
    let SettingsOutcome::Held { ticket, word, .. } = covered else {
        panic!("it loosens and is allowed: {covered:?}");
    };
    let gone = ai.confirm_change(ticket, word).await.expect("answered");
    assert!(matches!(gone, SettingsOutcome::Changed { .. }), "{gone:?}");
    let last = change(vec![SettingChange::unset(shared)]).await;
    let last = last.expect("answered");
    let SettingsOutcome::Refused { why, .. } = &last else {
        panic!("nothing would count the plan: {last:?}");
    };
    assert!(why.contains("careful and fast"), "{why}");
    let list = ai.list_settings().await.expect("listed");
    let row = list.get("budget.chatgpt_tokens").expect("in the list");
    assert_eq!(
        (row.name, row.shown.as_str()),
        ("sign-in cap", "400 tokens")
    );
    let row = list.get("budget.allow_unpriced").expect("in the list");
    assert_eq!((row.shown.as_str(), row.loosens), ("off", true));
    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_token_cap_on_a_provider_that_is_not_configured_fails_the_launch() {
    let server = MockServer::start(vec![Round::text("unused")]).await;
    let toml = format!(
        "{}[budget.provider_tokens]\nmissing = 1000\n",
        provider_toml("claude", &server, "sonnet-mock")
    );
    let config = acton_ai::config::from_str(&toml).expect("the config must parse");

    let error = ActonAI::builder()
        .app_name("token-cap-unknown")
        .apply_config(config)
        .expect("apply_config")
        .launch()
        .await
        .expect_err("a cap on nothing would never apply");

    assert!(error.to_string().contains("`missing`"), "{error}");
}

#[tokio::test]
async fn a_budget_over_an_unpriced_provider_fails_the_launch() {
    let server = MockServer::start(vec![Round::text("unused")]).await;
    let toml = format!(
        "{}[budget]\ntotal_usd = 5.00\n",
        provider_toml("claude", &server, "sonnet-mock")
    );
    let config = acton_ai::config::from_str(&toml).expect("the config must parse");

    let err = ActonAI::builder()
        .app_name("budget-unpriced")
        .apply_config(config)
        .expect("apply_config")
        .launch()
        .await
        .expect_err("an unpriced provider under a budget must fail closed");

    let message = err.to_string();
    assert!(message.contains("claude"), "err = {message}");
    assert!(message.contains("input_per_mtok"), "err = {message}");
}

#[tokio::test]
async fn allow_unpriced_launches_and_counts_that_usage_as_zero() {
    let server = MockServer::start(vec![
        Round::text("one").with_usage(1_000_000_000, 0),
        Round::text("two").with_usage(1_000_000_000, 0),
    ])
    .await;
    let toml = format!(
        "{}[budget]\ntotal_usd = 5.00\nallow_unpriced = true\n",
        provider_toml("claude", &server, "sonnet-mock")
    );
    let ai = runtime_from_toml(&toml, "budget-allow-unpriced").await;

    ai.prompt("one").collect().await.expect("launch succeeded");
    flush_broadcasts(&ai).await;
    ai.prompt("two")
        .collect()
        .await
        .expect("unpriced usage counts as $0, so the cap is never approached");

    let budget = ai.usage().await.expect("usage").budget.expect("a budget");
    assert_eq!(budget.total.expect("a total cap").spent_microusd, 0);
    assert!(budget.allow_unpriced);

    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn unpriced_usage_reaching_the_accountant_refuses_the_next_request() {
    // `claude` is priced and capped; `rogue` is not configured at all, so its
    // report is spending the cap cannot see. Reported straight to the broker,
    // which is exactly the low-level path the launch check cannot cover.
    let server = MockServer::start(vec![Round::text("one").with_usage(1_000, 0)]).await;
    let ai = runtime_from_toml(
        &toml_with_budget(&server, "[budget]\ntotal_usd = 5.00\n"),
        "budget-runtime-unpriced",
    )
    .await;

    ai.runtime()
        .broker()
        .broadcast(UsageReport::new(
            "rogue",
            "mystery",
            CorrelationId::new(),
            AgentId::new(),
            Usage {
                input_tokens: 500,
                ..Usage::default()
            },
        ))
        .await;
    flush_broadcasts(&ai).await;

    let err = ai
        .prompt("one")
        .collect()
        .await
        .expect_err("a cap that cannot see part of the spend must refuse");

    let message = err.to_string();
    assert!(err.is_configuration(), "err = {message}");
    assert!(message.contains("rogue"), "err = {message}");
    assert!(message.contains("allow_unpriced"), "err = {message}");

    ai.shutdown().await.expect("clean shutdown");
}

// =============================================================================
// One budget for two runtimes
// =============================================================================

#[tokio::test]
async fn a_runtime_that_spends_on_anothers_books_is_held_to_the_same_cap() {
    let server = MockServer::start(vec![
        Round::text("from the second runtime").with_usage(1_000_000, 0),
        Round::text("never sent"),
    ])
    .await;
    let first = runtime_from_toml(
        &toml_with_budget(&server, "[budget]\ntotal_usd = 2.00\n"),
        "budget-shared-first",
    )
    .await;
    // The second runtime has no budget of its own in its config.
    let config =
        acton_ai::config::from_str(&toml_with_budget(&server, "")).expect("the config must parse");
    let second = ActonAI::builder()
        .app_name("budget-shared-second")
        .apply_config(config)
        .expect("the config must apply")
        .spend_on(&first)
        .launch()
        .await
        .expect("launching the runtime must succeed");
    assert!(second.is_budget_enforced());

    // $3.00 spent through the second runtime, against the first's $2.00.
    second
        .prompt("go")
        .collect()
        .await
        .expect("under the cap when it is checked");
    flush_broadcasts(&second).await;
    // The relay passes the request on after it hears of it, so the first
    // runtime's books show it a moment later.
    let mut seen = 0;
    for _ in 0..200 {
        seen = spent(&first).await;
        if seen > 0 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(seen, 3_000_000);

    // Both are over the cap now, and neither sends another request.
    for ai in [&first, &second] {
        let error = ai
            .prompt("again")
            .collect()
            .await
            .expect_err("the cap is passed");
        assert!(error.is_budget_exceeded(), "error = {error}");
    }
    assert_eq!(server.request_count(), 1);

    // The books are the first runtime's, and stay open when the second
    // one stops.
    second.shutdown().await.expect("the second runtime stops");
    assert_eq!(spent(&first).await, 3_000_000);
}
