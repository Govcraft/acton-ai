//! Runtimes that work beside each other as one application.
//!
//! What a person set for all of their work is there once for all of the
//! runtimes: the settings, the spend cap, the rate limits, the circuit
//! breakers, the audit trail and the checkpoints.
//!
//! A provider answers a health check after everything it was told earlier.
//! The books are asked for until they show a request.

mod mock_llm;

use acton_ai::approval::desk::{ApprovalRules, Approvals};
use acton_ai::audit::{parse_entries, verify_chain};
use acton_ai::checkpoint::CheckpointStatus;
use acton_ai::config::{
    ApprovalMode, Caller, ChangeSettings, ConfigChanged, SettingChange, SettingsOutcome,
};
use acton_ai::memory::{CheckpointList, ListCheckpoints};
use acton_ai::prelude::*;
use acton_ai::safe_defaults::{ApprovalInForce, SafeDefaults};
use mock_llm::{contains_ref, provider_toml, tool_named, MockServer, Round};
use serde_json::json;
use std::path::Path;

/// Rates that make the arithmetic legible: 1 MTok of input is exactly $3.00.
fn priced(name: &str) -> String {
    format!("[providers.{name}.pricing]\ninput_per_mtok = 3.0\noutput_per_mtok = 15.0\n")
}

/// Two failures open the circuit, and nothing closes it during a test.
const BREAKER: &str =
    "[providers.claude.circuit_breaker]\nfailure_threshold = 2\ncooldown_secs = 300\n";

/// A builder with the configuration `toml`.
fn built_from(toml: &str, app_name: &str) -> ActonAIBuilder {
    let config = acton_ai::config::from_str(toml).expect("the config must parse");
    ActonAI::builder()
        .app_name(app_name)
        .apply_config(config)
        .expect("the config must apply")
}

/// A runtime with the configuration `toml`.
async fn home_from(toml: &str, app_name: &str) -> ActonAI {
    let launched = built_from(toml, app_name).launch().await;
    launched.expect("launching the runtime must succeed")
}

/// A runtime with the configuration `toml`, beside `home`.
async fn beside(home: &ActonAI, toml: &str, app_name: &str) -> ActonAI {
    let launched = built_from(toml, app_name).beside(home).launch().await;
    launched.expect("launching beside the other must succeed")
}

/// How the provider `name` of `ai` stands, once it has heard everything
/// there was to hear.
async fn health(ai: &ActonAI, name: &str) -> ProviderHealth {
    let provider = ai.provider_handle_named(name).expect("it is there");
    provider.ask(CheckHealth).await.expect("provider health")
}

/// Has a request to `name` fail.
async fn fails(ai: &ActonAI, name: &str) {
    let sent = ai.prompt("go").provider(name).collect().await;
    sent.expect_err("the server fails");
    health(ai, name).await;
}

async fn stop(runtimes: impl IntoIterator<Item = ActonAI>) {
    for ai in runtimes {
        ai.shutdown().await.expect("clean shutdown");
    }
}

// =============================================================================
// The books
// =============================================================================

/// Waits until `home`'s books show the `tokens` of one request. A runtime
/// beside it passes a request on after it hears of it.
async fn books_show(home: &ActonAI, tokens: u64) {
    for _ in 0..2000 {
        let usage = home.usage().await.expect("the accountant answers");
        if usage.totals.input_tokens == tokens {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    panic!("the books never showed the request");
}

#[tokio::test]
async fn one_cap_holds_for_all_of_them() {
    let server = MockServer::start(vec![Round::text("spent").with_usage(1_000_000, 0)]).await;
    let toml = format!(
        "{}{}[budget]\ntotal_usd = 2.00\n",
        provider_toml("claude", &server, "sonnet"),
        priced("claude")
    );
    let home = home_from(&toml, "beside-cap-home").await;
    let one = beside(&home, &toml, "beside-cap-one").await;
    let two = beside(&home, &toml, "beside-cap-two").await;

    one.prompt("go").collect().await.expect("under the cap");
    books_show(&home, 1_000_000).await;

    for ai in [&home, &one, &two] {
        let error = ai.prompt("again").collect().await;
        let error = error.expect_err("the cap is passed");
        assert!(error.is_budget_exceeded(), "error = {error}");
    }
    assert_eq!(server.request_count(), 1);
    stop([one, two, home]).await;
}

/// A provider that only the second configuration has is counted under the
/// cap as well.
#[tokio::test]
async fn a_provider_the_other_lacks_is_counted_there_too() {
    let server = MockServer::start(vec![Round::text("spent").with_usage(1_000_000, 0)]).await;
    let first = format!(
        "{}{}",
        provider_toml("claude", &server, "sonnet"),
        priced("claude")
    );
    let home = home_from(
        &format!("{first}[budget]\ntotal_usd = 2.00\n"),
        "beside-lacks-home",
    )
    .await;
    let both = format!(
        "default_provider = \"claude\"\n{first}{}{}",
        provider_toml("local", &server, "small"),
        priced("local")
    );
    let ai = beside(&home, &both, "beside-lacks-one").await;

    let sent = ai.prompt("go").provider("local").collect().await;
    sent.expect("under the cap");
    books_show(&home, 1_000_000).await;

    let error = home.prompt("again").collect().await;
    assert!(error.expect_err("passed").is_budget_exceeded());
    stop([ai, home]).await;
}

#[tokio::test]
async fn a_provider_the_cap_could_not_see_fails_the_launch() {
    let server = MockServer::start(vec![]).await;
    let first = format!(
        "{}{}",
        provider_toml("claude", &server, "sonnet"),
        priced("claude")
    );
    let home = home_from(
        &format!("{first}[budget]\ntotal_usd = 2.00\n"),
        "beside-unpriced-home",
    )
    .await;
    let both = format!(
        "default_provider = \"claude\"\n{first}{}",
        provider_toml("rogue", &server, "small")
    );

    let launched = built_from(&both, "beside-unpriced-one")
        .beside(&home)
        .launch()
        .await;

    let error = launched.expect_err("its spend would not count").to_string();
    assert!(error.contains("rogue"), "{error}");
    stop([home]).await;
}

/// It would look like a cap and hold nothing.
#[tokio::test]
async fn a_budget_of_its_own_fails_the_launch() {
    let server = MockServer::start(vec![]).await;
    let toml = format!(
        "{}{}",
        provider_toml("claude", &server, "sonnet"),
        priced("claude")
    );
    let home = home_from(&toml, "beside-own-budget-home").await;

    let launched = built_from(&toml, "beside-own-budget-one")
        .budget(Budget::usd(1.0))
        .beside(&home)
        .launch()
        .await;

    let error = launched.expect_err("the cap is the other's").to_string();
    assert!(error.contains("budget"), "{error}");
    stop([home]).await;
}

#[tokio::test]
async fn a_runtime_that_was_shut_down_has_nothing_to_share() {
    let server = MockServer::start(vec![]).await;
    let toml = provider_toml("claude", &server, "sonnet");
    let home = home_from(&toml, "beside-stopped-home").await;
    let kept = home.clone();
    stop([home]).await;

    let launched = built_from(&toml, "beside-stopped-one").beside(&kept);

    let error = launched.launch().await.expect_err("it has stopped");
    assert!(error.to_string().contains("shut down"), "{error}");
}

/// With a ledger the most a request can cost is set aside before it is sent.
/// Two of those don't fit under this cap, so of two runtimes that ask at the
/// same moment one is refused.
#[tokio::test]
async fn two_at_once_do_not_cross_a_cap_with_a_ledger() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let spends = || Round::text("spent").with_usage(200_000, 0);
    let server = MockServer::start(vec![spends(), spends()]).await;
    let toml = with_a_ledger(&server, dir.path());
    let home = home_from(&toml, "beside-at-once-home").await;
    let one = beside(&home, &toml, "beside-at-once-one").await;
    let two = beside(&home, &toml, "beside-at-once-two").await;

    let asked = tokio::join!(one.prompt("go").collect(), two.prompt("go").collect());

    let refused: Vec<_> = [asked.0, asked.1]
        .into_iter()
        .filter_map(Result::err)
        .collect();
    assert_eq!(refused.len(), 1, "{refused:?}");
    assert!(refused[0].is_budget_exceeded(), "{}", refused[0]);
    assert_eq!(server.request_count(), 1);
    books_show(&home, 200_000).await;
    assert!(spent(&home).await <= 1_000_000);
    stop([one, two, home]).await;
}

/// $1.00 for everything, and a provider whose answer may cost $0.75.
fn room_for_one(server: &MockServer) -> String {
    format!(
        "{}max_tokens = 50000\n{}[budget]\ntotal_usd = 1.00\n",
        provider_toml("claude", server, "sonnet"),
        priced("claude"),
    )
}

/// The same with a ledger.
fn with_a_ledger(server: &MockServer, dir: &Path) -> String {
    let ledger = quoted(&dir.join("spend.db"));
    format!("{}ledger = {ledger}\n", room_for_one(server))
}

type Turn = tokio::task::JoinHandle<Result<CollectedResponse, ActonAIError>>;

/// The refusal is about the others that are on their way, not about what is
/// spent.
async fn no_room_for(ai: &ActonAI) {
    let refused = ai.prompt("go").collect().await.expect_err("no room");
    assert!(
        matches!(refused.kind, ActonAIErrorKind::OthersOnTheirWay(_)),
        "{refused}"
    );
    assert!(refused.is_budget_exceeded());
    let said = refused.to_string();
    assert!(said.contains("other requests on their way"), "{said}");
    assert!(said.contains("$0.0000 is spent"), "{said}");
}

/// Two runtimes on one set of books, and a request of the first that is on
/// its way and doesn't end by itself, so there is no room for another. What the
/// server says after that is `next`.
async fn one_on_its_way(
    next: impl IntoIterator<Item = Round>,
    name: &str,
) -> (MockServer, [ActonAI; 3], Turn) {
    let (server, runtimes, turn) = first_of_three(next, name, room_for_one).await;
    for ai in &runtimes {
        no_room_for(ai).await;
    }
    assert_eq!(server.request_count(), 1);
    (server, runtimes, turn)
}

/// The same with the configuration `toml`, and before anybody else asks.
async fn first_of_three(
    next: impl IntoIterator<Item = Round>,
    name: &str,
    toml: impl FnOnce(&MockServer) -> String,
) -> (MockServer, [ActonAI; 3], Turn) {
    // It says one word and stays silent for longer than the test runs.
    let slow = Round::text_by_word("one two").paced(std::time::Duration::from_secs(600));
    let rounds = std::iter::once(slow).chain(next).collect();
    let server = MockServer::start(rounds).await;
    let toml = toml(&server);
    let home = home_from(&toml, &format!("{name}-home")).await;
    let one = beside(&home, &toml, &format!("{name}-one")).await;
    let two = beside(&home, &toml, &format!("{name}-two")).await;
    let works = one.clone();
    let turn = tokio::spawn(async move { works.prompt("go").collect().await });
    while server.request_count() == 0 {
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    (server, [one, two, home], turn)
}

/// Without a ledger what is on its way counts as well, and a request that is
/// cancelled gives its share back.
#[tokio::test]
async fn a_request_is_refused_beside_one_that_could_use_up_the_cap() {
    let (_server, [one, two, home], turn) =
        one_on_its_way([Round::text("here")], "beside-taken").await;

    turn.abort();
    let answer = two.prompt("go").wait_for_room().collect().await;
    assert_eq!(answer.expect("there is room again").text, "here");
    stop([one, two, home]).await;
}

/// A runtime that stops takes its requests with it.
#[tokio::test]
async fn a_runtime_that_is_shut_down_gives_its_share_back() {
    let (_server, [one, two, home], turn) =
        one_on_its_way([Round::text("here")], "beside-share").await;
    let asks = two.clone();
    let waiting = tokio::spawn(async move { asks.prompt("go").wait_for_room().collect().await });

    stop([one]).await;

    turn.await.expect("no panic").expect_err("it was cut short");
    let answer = waiting.await.expect("no panic");
    assert_eq!(answer.expect("there is room again").text, "here");
    stop([two, home]).await;
}

/// Asks `ai` for something that has to wait for room, and returns once it
/// does.
async fn waits(ai: &ActonAI) -> Turn {
    let asks = ai.clone();
    let mut turns = ai.runtime().clone();
    let (heard, mut hears) = tokio::sync::mpsc::unbounded_channel();
    let mut listener = turns.new_actor::<HearsWaiting>();
    listener.act_on::<TurnLifecycle>(move |_, envelope| {
        if matches!(envelope.message(), TurnLifecycle::WaitingForRoom { .. }) {
            let _ = heard.send(());
        }
        Reply::ready()
    });
    listener.handle().subscribe::<TurnLifecycle>().await;
    let listener = listener.start().await;
    let turn = tokio::spawn(async move { asks.prompt("go").wait_for_room().collect().await });
    hears.recv().await.expect("it says that it waits");
    listener.stop().await.expect("it stops");
    turn
}

#[acton_actor]
struct HearsWaiting;

/// With a ledger a request that was cut short is charged in full, also when
/// that is because its runtime stopped. Whoever waits hears of it, instead of
/// waiting for a request that nobody will say anything about.
#[tokio::test]
async fn a_runtime_that_is_shut_down_settles_its_requests_on_a_ledger() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let toml = |server: &MockServer| with_a_ledger(server, dir.path());
    let (server, [one, two, home], turn) = first_of_three([], "beside-settles", toml).await;
    let waiting = waits(&two).await;

    stop([one]).await;

    turn.await.expect("no panic").expect_err("it was cut short");
    let within = std::time::Duration::from_secs(10);
    let answer = tokio::time::timeout(within, waiting).await;
    let refused = answer.expect("it hears").expect("no panic");
    let refused = refused.expect_err("what is left is too little");
    assert!(
        matches!(refused.kind, ActonAIErrorKind::BudgetWouldBeExceeded { .. }),
        "{refused}"
    );
    assert!(spent(&home).await > 750_000);
    assert_eq!(server.request_count(), 1);
    stop([two, home]).await;
}

/// On a ledger too, a cap that a person raises has room at once.
#[tokio::test]
async fn a_request_that_waits_on_a_ledger_goes_when_the_cap_is_raised() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let toml = |server: &MockServer| with_a_ledger(server, dir.path());
    let next = [Round::text("here")];
    let (_server, [one, two, home], turn) = first_of_three(next, "beside-ledger-up", toml).await;
    let waiting = waits(&two).await;

    let raised = set(&home, &CAP, 2.00).await;
    if let SettingsOutcome::Held { ticket, word, .. } = raised {
        home.confirm_change(ticket, word).await.expect("it is made");
    }

    let answer = waiting.await.expect("no panic");
    assert_eq!(answer.expect("there is room").text, "here");
    turn.abort();
    stop([one, two, home]).await;
}

/// The books of a request that waits can close, and its own runtime can.
#[tokio::test]
async fn a_request_that_waits_ends_with_the_runtime() {
    let (server, [one, two, home], turn) = one_on_its_way([], "beside-ends").await;
    let asks = two.clone();
    let waiting = tokio::spawn(async move { asks.prompt("go").wait_for_room().collect().await });

    stop([home]).await;

    let error = waiting.await.expect("no panic");
    error.expect_err("nobody counts");
    assert_eq!(server.request_count(), 1);
    turn.abort();
    stop([one, two]).await;
}

/// A cap that a person raises has room at once for what waits.
#[tokio::test]
async fn a_request_that_waits_goes_when_the_cap_is_raised() {
    let (_server, [one, two, home], turn) =
        one_on_its_way([Round::text("here")], "beside-raised").await;
    let asks = two.clone();
    let waiting = tokio::spawn(async move { asks.prompt("go").wait_for_room().collect().await });

    let raised = set(&home, &CAP, 2.00).await;
    if let SettingsOutcome::Held { ticket, word, .. } = raised {
        home.confirm_change(ticket, word).await.expect("it is made");
    }

    let answer = waiting.await.expect("no panic");
    assert_eq!(answer.expect("there is room").text, "here");
    turn.abort();
    stop([one, two, home]).await;
}

/// What a request cost is on the books before the next one of the same turn
/// is asked about, so a turn is not in its own way.
#[tokio::test]
async fn a_turn_of_many_rounds_is_not_in_its_own_way() {
    let calls = (0..5).map(|n| {
        let round = Round::tool_call(&format!("call_{n}"), "echo", json!({"value": n}));
        round.with_usage(10_000, 0)
    });
    let rounds = calls.chain([Round::text("done").with_usage(10_000, 0)]);
    let server = MockServer::start(rounds.collect()).await;
    let toml = room_for_one(&server);
    let home = home_from(&toml, "beside-rounds-home").await;
    let one = beside(&home, &toml, "beside-rounds-one").await;

    let prompt = one.prompt("go");
    let prompt = prompt.with_tool(echo(), |arguments| async move { Ok(arguments) });
    let answer = prompt.collect().await.expect("there is room");

    assert_eq!(answer.text, "done");
    assert_eq!(spent(&home).await, 180_000);
    stop([one, home]).await;
}

/// What `ai`'s budget counts under its cap over everything.
async fn spent(ai: &ActonAI) -> u64 {
    let usage = ai.usage().await.expect("the accountant answers");
    let total = usage.budget.expect("a budget").total;
    total.expect("a cap over everything").spent_microusd
}

/// The books are gone with the runtime that kept them. A turn that is still
/// going ends with an error at its next request, and nothing is sent that
/// nobody would count.
#[tokio::test]
async fn nothing_is_sent_uncounted_once_the_books_are_closed() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "echo", json!({"value": "hi"})),
        Round::text("never sent"),
    ])
    .await;
    let toml = format!(
        "{}{}[budget]\ntotal_usd = 2.00\n",
        provider_toml("claude", &server, "sonnet"),
        priced("claude")
    );
    let home = home_from(&toml, "beside-closed-home").await;
    let one = beside(&home, &toml, "beside-closed-one").await;
    let (turn, go_on) = stands_still(&one).await;

    stop([home]).await;
    go_on.send(()).expect("it waits");

    let error = turn.await.expect("no panic").expect_err("nobody counts");
    assert!(error.to_string().contains("cost accountant"), "{error}");
    let again = one.prompt("again").collect().await;
    again.expect_err("nobody counts");
    assert_eq!(server.request_count(), 1);
    stop([one]).await;
}

/// A request that is on its way when the books close is charged in full to
/// the ledger, so the next start knows of it.
#[tokio::test]
async fn a_request_on_its_way_when_the_books_close_is_in_the_ledger() {
    let dir = tempfile::tempdir().expect("a temp dir");
    // It says one word and stays silent for longer than the test runs.
    let slow = Round::text_by_word("one two").paced(std::time::Duration::from_secs(600));
    let server = MockServer::start(vec![slow]).await;
    let toml = with_a_ledger(&server, dir.path());
    let home = home_from(&toml, "beside-on-its-way-home").await;
    let one = beside(&home, &toml, "beside-on-its-way-one").await;
    let works = one.clone();
    let turn = tokio::spawn(async move { works.prompt("go").collect().await });
    while server.request_count() == 0 {
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }

    stop([home]).await;
    turn.abort();
    stop([one]).await;

    let next = home_from(&toml, "beside-on-its-way-next").await;
    assert!(spent(&next).await >= 750_000);
    stop([next]).await;
}

// =============================================================================
// The settings
// =============================================================================

/// Has a person set `key` through `ai`, for this run.
async fn set(ai: &ActonAI, key: &[&str], value: impl Into<toml::Value>) -> SettingsOutcome {
    let change = SettingChange::set(key.iter().copied(), value);
    let change = ChangeSettings::for_this_run([change], Caller::Person);
    ai.change_settings(change)
        .await
        .expect("the keeper answers")
}

/// The same for a change that is made.
async fn changes(ai: &ActonAI, key: &[&str], value: impl Into<toml::Value>) {
    let outcome = set(ai, key, value).await;
    assert!(
        matches!(outcome, SettingsOutcome::Changed { .. }),
        "{key:?}: {outcome:?}"
    );
}

/// The value of the setting `key` as `ai` lists it.
async fn listed(ai: &ActonAI, key: &str) -> Option<toml::Value> {
    let list = ai.list_settings().await.expect("the keeper answers");
    list.get(key).and_then(|entry| entry.value.clone())
}

const ROUNDS: [&str; 2] = ["defaults", "max_tool_rounds"];
const CAP: [&str; 2] = ["budget", "total_usd"];

/// `home` has only `claude`. The other has `local` as well, with a price
/// where `local` is priced.
async fn one_with_a_provider_more(
    server: &MockServer,
    budget: &str,
    local: &str,
) -> (ActonAI, ActonAI) {
    let first = format!(
        "{}{}",
        provider_toml("claude", server, "sonnet"),
        priced("claude")
    );
    let home = home_from(&format!("{first}{budget}"), "beside-more-home").await;
    let both = format!(
        "default_provider = \"claude\"\n{first}{}{local}",
        provider_toml("local", server, "small")
    );
    let one = beside(&home, &both, "beside-more-one").await;
    (home, one)
}

/// The price of a provider that only the second runtime has is not in the
/// first one's configuration, and stays when another price there changes.
#[tokio::test]
async fn a_changed_price_leaves_the_price_of_the_others_provider() {
    let server = MockServer::start(vec![Round::text("spent").with_usage(1_000_000, 0)]).await;
    let budget = "[budget]\ntotal_usd = 2.00\n";
    let (home, one) = one_with_a_provider_more(&server, budget, &priced("local")).await;

    let price = ["providers", "claude", "pricing", "input_per_mtok"];
    changes(&home, &price, 4.0).await;

    let sent = one.prompt("go").provider("local").collect().await;
    sent.expect("under the cap");
    books_show(&home, 1_000_000).await;
    assert_eq!(spent(&home).await, 3_000_000);
    let error = one.prompt("again").provider("local").collect().await;
    assert!(error.expect_err("passed").is_budget_exceeded());
    stop([one, home]).await;
}

/// A first cap in dollars that is set later would not see a provider that
/// only the second runtime has, and that has no price.
#[tokio::test]
async fn a_later_cap_is_refused_over_the_others_provider_without_a_price() {
    let server = MockServer::start(vec![]).await;
    let (home, one) = one_with_a_provider_more(&server, "", "").await;

    for ai in [&home, &one] {
        let outcome = set(ai, &CAP, 2.0).await;
        let SettingsOutcome::Refused { why } = outcome else {
            panic!("the cap would not hold: {outcome:?}");
        };
        assert!(why.contains("local would have none"), "{why}");
    }

    // With a price it holds, and the price is a setting like any other.
    let price = |field| ["providers", "local", "pricing", field];
    let prices =
        ["input_per_mtok", "output_per_mtok"].map(|field| SettingChange::set(price(field), 1.0));
    let priced = ChangeSettings::for_this_run(prices, Caller::Person);
    let outcome = home.change_settings(priced).await.expect("answered");
    assert!(
        matches!(outcome, SettingsOutcome::Changed { .. }),
        "{outcome:?}"
    );
    assert!(one.is_priced("local"));
    changes(&one, &CAP, 2.0).await;
    stop([one, home]).await;
}

/// Whoever is asked for the change, it is in use in both when it is
/// answered.
#[tokio::test]
async fn a_change_counts_in_all_of_them() {
    let server = MockServer::start(vec![Round::text("spent").with_usage(1_000_000, 0)]).await;
    let toml = format!(
        "{}{}",
        provider_toml("claude", &server, "sonnet"),
        priced("claude")
    );
    let home = home_from(&toml, "beside-change-home").await;
    let one = beside(&home, &toml, "beside-change-one").await;
    let two = beside(&one, &toml, "beside-change-two").await;
    assert!(one.caps_follow_configuration());

    for (rounds, through) in [(3_u8, &home), (4, &one), (5, &two)] {
        changes(through, &ROUNDS, i64::from(rounds)).await;
        for ai in [&home, &one, &two] {
            assert_eq!(ai.default_max_tool_rounds(), usize::from(rounds));
            let listed = listed(ai, "defaults.max_tool_rounds").await;
            assert_eq!(listed, Some(i64::from(rounds).into()));
        }
    }

    let price = ["providers", "claude", "pricing", "input_per_mtok"];
    changes(&one, &price, 4.0).await;
    for ai in [&home, &one, &two] {
        let prices = ai.pricing();
        let price = prices.get("claude").expect("priced");
        let expected = ModelPricing::from_dollars_per_mtok(4.0, 15.0);
        assert_eq!(price, &expected);
    }

    changes(&two, &CAP, 2.0).await;
    one.prompt("go").collect().await.expect("under the cap");
    books_show(&home, 1_000_000).await;
    for ai in [&home, &one, &two] {
        let error = ai.prompt("again").collect().await;
        assert!(error.expect_err("passed").is_budget_exceeded());
    }
    stop([two, one, home]).await;
}

/// Waits until everybody in `ai` has heard what was broadcast there.
async fn flush_broadcasts(ai: &ActonAI) {
    let broker = ai.runtime().broker();
    broker
        .ask(FlushBroadcasts)
        .await
        .expect("the broker answers");
}

/// Keeps the revisions of the changes it was told of.
#[acton_actor]
struct Listener {
    heard: Vec<u64>,
}

#[acton_message]
struct WhatWasHeard;

#[acton_message]
struct Heard(Vec<u64>);

impl Request for WhatWasHeard {
    type Response = Heard;
}

async fn listener_in(ai: &ActonAI) -> ActorHandle {
    let mut runtime = ai.runtime().clone();
    let mut listener = runtime.new_actor::<Listener>();
    listener.mutate_on_sync::<ConfigChanged>(|actor, ctx| {
        actor.model.heard.push(ctx.message().revision);
    });
    listener.mutate_on::<WhatWasHeard>(|actor, ctx| {
        let heard = Heard(actor.model.heard.clone());
        let reply = ctx.reply_envelope();
        Reply::pending(async move { reply.send(heard).await })
    });
    listener.handle().subscribe::<ConfigChanged>().await;
    listener.start().await
}

/// The changes that `listener` in `ai` has heard of by now.
async fn heard(ai: &ActonAI, listener: &ActorHandle) -> Vec<u64> {
    flush_broadcasts(ai).await;
    let Heard(revisions) = listener.ask(WhatWasHeard).await.expect("it answers");
    revisions
}

#[tokio::test]
async fn every_one_of_them_is_told_of_a_change() {
    let server = MockServer::start(vec![]).await;
    let toml = provider_toml("claude", &server, "sonnet");
    let home = home_from(&toml, "beside-told-home").await;
    let one = beside(&home, &toml, "beside-told-one").await;
    let two = beside(&home, &toml, "beside-told-two").await;
    let in_home = listener_in(&home).await;
    let in_one = listener_in(&one).await;
    let in_two = listener_in(&two).await;

    changes(&one, &ROUNDS, 3).await;
    for (ai, listener) in [(&home, &in_home), (&one, &in_one), (&two, &in_two)] {
        assert_eq!(heard(ai, listener).await, [1]);
    }

    // One that has stopped keeps no change waiting.
    stop([one]).await;
    changes(&home, &ROUNDS, 4).await;
    for (ai, listener) in [(&home, &in_home), (&two, &in_two)] {
        assert_eq!(heard(ai, listener).await, [1, 2]);
    }

    // Nor does one that nobody shut down.
    drop((two, in_two));
    changes(&home, &ROUNDS, 5).await;
    assert_eq!(heard(&home, &in_home).await, [1, 2, 3]);
    stop([home]).await;
}

/// The second runtime is launched from the configuration as it was read. A
/// change made since then is in use when the launch is over.
#[tokio::test]
async fn a_change_from_before_the_launch_counts_too() {
    let server = MockServer::start(vec![]).await;
    let toml = format!(
        "{}{}",
        provider_toml("claude", &server, "sonnet"),
        priced("claude")
    );
    let home = home_from(&toml, "beside-before-home").await;
    changes(&home, &ROUNDS, 3).await;
    let price = ["providers", "claude", "pricing", "input_per_mtok"];
    changes(&home, &price, 4.0).await;

    let one = beside(&home, &toml, "beside-before-one").await;

    assert_eq!(one.default_max_tool_rounds(), 3);
    let expected = ModelPricing::from_dollars_per_mtok(4.0, 15.0);
    assert_eq!(one.pricing().get("claude"), Some(&expected));
    // And the ones after it.
    changes(&home, &price, 5.0).await;
    let expected = ModelPricing::from_dollars_per_mtok(5.0, 15.0);
    assert_eq!(one.pricing().get("claude"), Some(&expected));
    stop([one, home]).await;
}

/// What code set on a runtime is no setting, and only that runtime has it.
#[tokio::test]
async fn what_code_set_stays() {
    let server = MockServer::start(vec![]).await;
    let toml = provider_toml("claude", &server, "sonnet");
    let home = home_from(&toml, "beside-code-home").await;
    let one = built_from(&toml, "beside-code-one")
        .max_tool_rounds(7)
        .beside(&home);
    let one = one.launch().await.expect("it starts");

    changes(&home, &ROUNDS, 3).await;

    assert_eq!(home.default_max_tool_rounds(), 3);
    assert_eq!(one.default_max_tool_rounds(), 7);
    stop([one, home]).await;
}

/// The configuration with this approval mode, or with none.
fn in_mode(server: &MockServer, mode: Option<&str>) -> String {
    let mode = mode.map(|mode| format!("[cli]\napproval = \"{mode}\"\n"));
    let provider = provider_toml("claude", server, "sonnet");
    format!("{provider}{}", mode.unwrap_or_default())
}

/// A runtime with the configuration `toml` and an approval desk, beside
/// `home`.
async fn with_a_desk(
    home: &ActonAI,
    toml: &str,
    approvals: Approvals,
    app_name: &str,
) -> (ActonAI, Approvals) {
    acton_ai::tools::sandbox::process::runner::run_if_sandbox_child();
    let folder = tempfile::tempdir().expect("a folder");
    let config = acton_ai::config::from_str(toml).expect("it parses");
    let defaults = SafeDefaults::new(folder.path()).ask_through(&approvals);
    let launched = ActonAI::builder()
        .app_name(app_name)
        .with_safe_defaults(config, defaults)
        .expect("the defaults apply")
        .beside(home)
        .launch()
        .await;
    (launched.expect("it starts"), approvals)
}

const MODE: [&str; 2] = ["cli", "approval"];

/// Has a person set the mode through `ai`, with their word where it loosens
/// something. Answers whether that was asked for.
async fn sets_the_mode(ai: &ActonAI, mode: ApprovalMode) -> bool {
    match set(ai, &MODE, mode.as_str()).await {
        SettingsOutcome::Changed { .. } => false,
        SettingsOutcome::Held { ticket, .. } => {
            let made = ai.confirm_change(ticket, mode.as_str()).await;
            let made = made.expect("the keeper answers");
            assert!(matches!(made, SettingsOutcome::Changed { .. }), "{made:?}");
            true
        }
        other => panic!("{mode}: {other:?}"),
    }
}

/// The mode a person sets while the runtimes run is the one of each of them,
/// also where code gave one at the start.
#[tokio::test]
async fn a_mode_that_a_person_sets_counts_for_all_of_them() {
    let server = MockServer::start(vec![]).await;
    let toml = in_mode(&server, Some("ask"));
    // It has no tools, so nobody approves anything there.
    let home = home_from(&toml, "beside-mode-home").await;
    let named = Approvals::as_configured();
    let (one, named) = with_a_desk(&home, &toml, named, "beside-mode-one").await;
    let coded = Approvals::new(ApprovalRules::new(ApprovalMode::Ask));
    let (two, coded) = with_a_desk(&home, &toml, coded, "beside-mode-two").await;

    for (ai, mode) in [(&home, ApprovalMode::Deny), (&one, ApprovalMode::Auto)] {
        sets_the_mode(ai, mode).await;
        assert_eq!(named.mode().await, Some(mode));
        assert_eq!(coded.mode().await, Some(mode));
    }
    stop([one, two, home]).await;
}

/// The first one runs everything unasked. A folder where that was not wanted
/// keeps its own mode.
#[tokio::test]
async fn a_stricter_mode_is_kept_at_the_launch() {
    let server = MockServer::start(vec![]).await;
    let home = home_from(&in_mode(&server, Some("auto")), "beside-strict-home").await;

    for (mode, expected) in [
        (Some("ask"), ApprovalMode::Ask),
        (Some("deny"), ApprovalMode::Deny),
        // Nobody named one, and then a person is asked.
        (None, ApprovalMode::Ask),
    ] {
        let toml = in_mode(&server, mode);
        let approvals = Approvals::as_configured();
        let (ai, approvals) = with_a_desk(&home, &toml, approvals, "beside-strict-one").await;
        assert_eq!(approvals.mode().await, Some(expected));
        // Nor does a change to something else touch it.
        changes(&home, &ROUNDS, 3).await;
        assert_eq!(approvals.mode().await, Some(expected));
        stop([ai]).await;
    }
    stop([home]).await;
}

/// A person can loosen the mode of a stricter runtime, also to the one the
/// others have. When what they set for this run ends, it has its own again.
#[tokio::test]
async fn a_stricter_mode_gives_way_to_a_person_and_comes_back() {
    let server = MockServer::start(vec![]).await;
    let home = home_from(&in_mode(&server, Some("auto")), "beside-back-home").await;
    let ask = in_mode(&server, Some("ask"));
    let approvals = Approvals::as_configured();
    let (one, approvals) = with_a_desk(&home, &ask, approvals, "beside-back-one").await;
    // For a screen, which the shared settings would tell another mode.
    let mut shown = approvals.watch_mode().expect("the desk is open");
    assert_eq!(*shown.borrow_and_update(), ApprovalMode::Ask);

    assert!(sets_the_mode(&one, ApprovalMode::Auto).await, "it loosens");
    assert_eq!(approvals.mode().await, Some(ApprovalMode::Auto));
    assert!(shown.has_changed().expect("the desk is open"));
    assert_eq!(*shown.borrow_and_update(), ApprovalMode::Auto);
    let ended = home.end_for_this_run(MODE, Caller::Person).await;
    let ended = ended.expect("the keeper answers");
    assert!(
        matches!(ended, SettingsOutcome::Changed { .. }),
        "{ended:?}"
    );
    assert_eq!(approvals.mode().await, Some(ApprovalMode::Ask));
    assert_eq!(*shown.borrow_and_update(), ApprovalMode::Ask);
    stop([one, home]).await;
    shown.changed().await.expect_err("the desk has stopped");
}

/// Nobody named a mode for the first one. The one that a runtime brings is
/// that runtime's alone.
#[tokio::test]
async fn a_mode_that_one_brings_reaches_no_other() {
    let server = MockServer::start(vec![]).await;
    let home = home_from(&in_mode(&server, None), "beside-brings-home").await;
    let start = |mode, app_name| {
        let toml = in_mode(&server, mode);
        let home = &home;
        async move { with_a_desk(home, &toml, Approvals::as_configured(), app_name).await }
    };

    let (one, auto) = start(Some("auto"), "beside-brings-one").await;
    let (two, ask) = start(Some("ask"), "beside-brings-two").await;
    let (three, unnamed) = start(None, "beside-brings-three").await;

    assert_eq!(auto.mode().await, Some(ApprovalMode::Auto));
    assert_eq!(ask.mode().await, Some(ApprovalMode::Ask));
    assert_eq!(unnamed.mode().await, Some(ApprovalMode::Ask));
    let settings = home.settings().await.expect("the keeper answers");
    assert_eq!(settings.get("cli.approval"), None);
    stop([one, two, three, home]).await;
}

/// A folder's own configuration, and code, cannot have more run than the
/// person allows everywhere.
#[tokio::test]
async fn a_looser_mode_gives_way_at_the_launch() {
    let server = MockServer::start(vec![]).await;
    let auto = in_mode(&server, Some("auto"));
    let home = home_from(&in_mode(&server, Some("ask")), "beside-loose-home").await;
    let named = Approvals::as_configured();
    let (one, named) = with_a_desk(&home, &auto, named, "beside-loose-one").await;
    let coded = Approvals::new(ApprovalRules::new(ApprovalMode::Auto));
    let (two, coded) = with_a_desk(&home, &auto, coded, "beside-loose-two").await;
    assert_eq!(named.mode().await, Some(ApprovalMode::Ask));
    assert_eq!(coded.mode().await, Some(ApprovalMode::Ask));

    // One that was set since then counts as well. It refuses the tools on
    // the folder's list too, and the runtime says so.
    changes(&home, &MODE, "deny").await;
    let listed = format!("{auto}[tool_policy]\nallow = [\"bash\"]\n");
    let named = Approvals::as_configured();
    let (late, named) = with_a_desk(&home, &listed, named, "beside-loose-late").await;
    assert_eq!(named.mode().await, Some(ApprovalMode::Deny));
    assert_eq!(late.approval_in_force(), ApprovalInForce::ChangesRefused);
    stop([one, two, late, home]).await;
}

// =============================================================================
// Limits and breakers
// =============================================================================

#[tokio::test]
async fn the_requests_of_a_minute_are_counted_together() {
    let server = MockServer::start(vec![Round::text("the only one")]).await;
    // Over the limit a request is refused and not kept waiting, so that the
    // test need not wait for a minute to pass.
    let limited = || {
        let config = ProviderConfig::openai_compatible(server.base_url(), "sonnet")
            .with_rate_limit(RateLimitConfig::new(1, 0).without_queueing());
        ActonAI::builder().provider_named("claude", config)
    };
    let home = limited().app_name("beside-pace-home").launch().await;
    let home = home.expect("it starts");
    let one = limited().app_name("beside-pace-one").beside(&home);
    let one = one.launch().await.expect("it starts");

    one.prompt("one").collect().await.expect("the first goes");
    let refused = home.prompt("two").collect().await;

    let why = refused.expect_err("the minute is used up").to_string();
    assert!(why.contains("rate limit"), "{why}");
    assert_eq!(server.request_count(), 1);
    stop([one, home]).await;
}

/// The first runtime has seen one failure when the second is launched, and
/// the second sees the other. Both leave the provider alone from then on,
/// and so does one that comes later.
#[tokio::test]
async fn failures_count_together_with_the_ones_before() {
    let server = MockServer::start(vec![Round::server_error(), Round::server_error()]).await;
    let toml = format!("{}{BREAKER}", provider_toml("claude", &server, "sonnet"));
    let home = home_from(&toml, "beside-breaker-home").await;
    fails(&home, "claude").await;

    let one = beside(&home, &toml, "beside-breaker-one").await;
    assert!(!health(&one, "claude").await.is_open());
    fails(&one, "claude").await;

    let late = beside(&home, &toml, "beside-breaker-late").await;
    for ai in [&home, &one, &late] {
        assert!(health(ai, "claude").await.is_open());
        let refused = ai.prompt("again").collect().await;
        refused.expect_err("the circuit is open");
    }
    assert_eq!(server.request_count(), 2);
    stop([one, late, home]).await;
}

/// A model that is added while the runtimes run is one provider for all of
/// them too, whether it came before the second runtime or after.
#[tokio::test]
async fn the_failures_of_an_added_model_count_together() {
    for before in [true, false] {
        let server = MockServer::start(vec![Round::server_error(), Round::server_error()]).await;
        let toml = format!("{}{BREAKER}", provider_toml("claude", &server, "sonnet"));
        let home = home_from(&toml, "beside-added-home").await;
        if before {
            home.add_model("claude", "opus").await.expect("added");
        }
        let one = beside(&home, &toml, "beside-added-one").await;
        if !before {
            home.add_model("claude", "opus").await.expect("added");
        }
        one.add_model("claude", "opus").await.expect("added");

        fails(&home, "claude/opus").await;
        fails(&one, "claude/opus").await;

        for ai in [&home, &one] {
            let stands = health(ai, "claude/opus").await;
            assert!(stands.is_open(), "before {before}: {stands:?}");
        }
        stop([one, home]).await;
    }
}

// =============================================================================
// The trail and the checkpoints
// =============================================================================

fn echo() -> ToolDefinition {
    ToolDefinition {
        idempotent: false,
        parallel: false,
        name: "echo".to_string(),
        description: "Echoes its argument back.".to_string(),
        input_schema: json!({
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        }),
    }
}

/// Has the model call a tool in `ai`.
async fn calls_a_tool(ai: &ActonAI) {
    ai.prompt("go")
        .with_tool(echo(), |arguments| async move { Ok(arguments) })
        .collect()
        .await
        .expect("the turn ends");
}

/// Starts a turn in `ai` whose tool waits until it is told to go on.
async fn stands_still(ai: &ActonAI) -> (Turn, tokio::sync::oneshot::Sender<()>) {
    let (reached, runs) = tokio::sync::oneshot::channel::<()>();
    let (go_on, waits) = tokio::sync::oneshot::channel::<()>();
    let held = std::sync::Mutex::new(Some((reached, waits)));
    let works = ai.clone();
    let turn = tokio::spawn(async move {
        works
            .prompt("go")
            .with_tool(echo(), move |arguments| {
                let held = held.lock().expect("no panic").take();
                async move {
                    if let Some((reached, waits)) = held {
                        let _ = reached.send(());
                        let _ = waits.await;
                    }
                    Ok(arguments)
                }
            })
            .collect()
            .await
    });
    runs.await.expect("the tool runs");
    (turn, go_on)
}

fn quoted(path: &Path) -> String {
    toml::Value::String(path.display().to_string()).to_string()
}

/// Two writers of one file would each go on from a head the other had
/// moved, and the chain would not verify.
#[tokio::test]
async fn one_trail_records_what_all_of_them_do() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let trail = dir.path().join("audit.jsonl");
    let call = |id: &str| Round::tool_call(id, "echo", json!({"value": "hi"}));
    let done = || Round::text("done");
    let server = MockServer::start(vec![
        call("home_1"),
        done(),
        call("one_1"),
        done(),
        call("home_2"),
        done(),
    ])
    .await;
    let toml = format!(
        "{}[audit]\npath = {}\n",
        provider_toml("claude", &server, "sonnet"),
        quoted(&trail)
    );
    let home = home_from(&toml, "beside-trail-home").await;
    let one = beside(&home, &toml, "beside-trail-one").await;

    calls_a_tool(&home).await;
    calls_a_tool(&one).await;
    calls_a_tool(&home).await;
    let first = server.requests().remove(0);
    let offered = tool_named(&first, "echo").expect("offered");
    assert!(!contains_ref(&offered["function"]["parameters"]));
    stop([one, home]).await;

    let entries = std::fs::read_to_string(&trail).expect("the trail is there");
    let entries = parse_entries(&entries).expect("the trail must parse");
    verify_chain(&entries).expect("the chain must verify");
    let calls: Vec<_> = entries
        .iter()
        .filter_map(|entry| entry.tool_call_id.as_deref())
        .collect();
    for id in ["home_1", "one_1", "home_2"] {
        assert!(calls.contains(&id), "{id} in {calls:?}");
    }
}

/// A second launch on the same store would take the turn that the first
/// runtime works on for one a dead process left behind, and abandon it.
#[tokio::test]
async fn a_turn_that_runs_is_left_alone_when_another_starts() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "echo", json!({"value": "hi"})),
        Round::text("done"),
    ])
    .await;
    let toml = format!(
        "{}[checkpoint]\ndb_path = {}\n",
        provider_toml("claude", &server, "sonnet"),
        quoted(&dir.path().join("checkpoints.db"))
    );
    let home = home_from(&toml, "beside-turns-home").await;

    let (turn, go_on) = stands_still(&home).await;

    let one = beside(&home, &toml, "beside-turns-one").await;

    let store = home.checkpoint_store().expect("checkpointing is on");
    let listed: CheckpointList = store
        .ask(ListCheckpoints { status: None })
        .await
        .expect("the store answers");
    let stands: Vec<_> = (listed.result.expect("a listing").iter())
        .map(|record| record.status)
        .collect();
    assert_eq!(stands, [CheckpointStatus::InProgress]);
    go_on.send(()).expect("it waits");
    let answer = turn.await.expect("no panic").expect("the turn ends");
    assert_eq!(answer.text, "done");
    stop([one, home]).await;
}
