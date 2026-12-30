//! Runtimes that work beside each other as one application.
//!
//! What a person set for all of their work is there once for all of the
//! runtimes: the spend cap, the rate limits, the circuit breakers, the audit
//! trail and the checkpoints.
//!
//! A provider answers a health check after everything it was told earlier.
//! The books are asked for until they show a request.

mod mock_llm;

use acton_ai::audit::{parse_entries, verify_chain};
use acton_ai::checkpoint::CheckpointStatus;
use acton_ai::memory::{CheckpointList, ListCheckpoints};
use acton_ai::prelude::*;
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
fn with_a_ledger(server: &MockServer, dir: &Path) -> String {
    format!(
        "{}max_tokens = 50000\n{}[budget]\ntotal_usd = 1.00\nledger = {}\n",
        provider_toml("claude", server, "sonnet"),
        priced("claude"),
        quoted(&dir.join("spend.db"))
    )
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
async fn stands_still(
    ai: &ActonAI,
) -> (
    tokio::task::JoinHandle<Result<CollectedResponse, ActonAIError>>,
    tokio::sync::oneshot::Sender<()>,
) {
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
