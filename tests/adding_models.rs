//! A model that is in no file joins a runtime that is running.
//!
//! Under test through the real runtime: what it runs as, that it counts
//! under its provider's caps from its first request, when it is refused,
//! and that its settings follow like those of a model that was there at the
//! start.
//!
//! Nothing sleeps. [`ActonAI::add_model`] answers when the model runs, and
//! a flush of the broker proves that what a prompt used was counted.

mod mock_llm;

use acton_ai::config::{Caller, ChangeSettings, SettingChange, SettingsOutcome};
use acton_ai::llm::{ProviderConfig, RateLimitConfig};
use acton_ai::prelude::*;
use mock_llm::{provider_toml, MockServer, Round};
use std::sync::Arc;
use tokio::sync::mpsc;

const PRICING: &str = "[providers.claude.pricing]\ninput_per_mtok = 3.0\noutput_per_mtok = 15.0\n";

const PRICED_OPUS: &str = "[providers.claude.models.opus]\n\
    pricing = { input_per_mtok = 4.0, output_per_mtok = 20.0 }\n";

async fn runtime_from_toml(toml: &str, app_name: &str) -> ActonAI {
    ActonAI::builder()
        .app_name(app_name)
        .apply_config(acton_ai::config::from_str(toml).expect("the config must parse"))
        .expect("the config must apply")
        .launch()
        .await
        .expect("launching the runtime must succeed")
}

/// Waits until everything broadcast so far is in each subscriber's inbox.
async fn flush_broadcasts(ai: &ActonAI) {
    ai.runtime()
        .broker()
        .ask(FlushBroadcasts)
        .await
        .expect("the broker must answer a flush");
}

async fn add_as(ai: &ActonAI, provider: &str, model: &str, by: Caller) -> ModelAdded {
    ai.provider_registry()
        .ask(AddModel::new(provider, model, by))
        .await
        .expect("the registry answers")
}

/// The reason a model was refused, after checking that nothing changed.
async fn refused(ai: &ActonAI, provider: &str, model: &str, by: Caller) -> String {
    let before: Vec<String> = ai.provider_names().collect();
    let answer = add_as(ai, provider, model, by).await;
    let ModelAdded::Refused { why } = answer else {
        panic!("it was added: {answer:?}");
    };
    assert_eq!(ai.provider_names().collect::<Vec<_>>(), before, "{why}");
    why
}

#[acton_actor]
struct Listener {
    heard: Option<mpsc::UnboundedSender<ProvidersChanged>>,
}

async fn listen(ai: &ActonAI) -> (ActorHandle, mpsc::UnboundedReceiver<ProvidersChanged>) {
    let (heard, hears) = mpsc::unbounded_channel();
    let mut runtime = ai.runtime().clone();
    let mut listener = runtime.new_actor::<Listener>();
    listener.model.heard = Some(heard);
    listener.mutate_on_sync::<ProvidersChanged>(|actor, envelope| {
        if let Some(heard) = &actor.model.heard {
            let _ = heard.send(envelope.message().clone());
        }
    });
    listener.handle().subscribe::<ProvidersChanged>().await;
    (listener.start().await, hears)
}

/// The program named the provider and there is no file. The model is
/// reached at the provider's address and a conversation moves to it.
#[tokio::test]
async fn a_model_joins_a_provider_the_program_named() {
    let server = MockServer::start(vec![Round::text("from opus")]).await;
    let ai = mock_llm::runtime_pointed_at(&server, "adding-programs").await;
    let provider = ai.default_provider_name().to_string();
    let (listener, mut hears) = listen(&ai).await;

    let added = ai.add_model(&provider, "opus").await.expect("it is added");
    let name = format!("{provider}/opus");
    assert_eq!(
        (added.name.as_str(), added.model.as_str()),
        (name.as_str(), "opus")
    );
    assert_eq!(added.service, provider);
    assert_eq!(
        hears.recv().await.expect("heard").added,
        std::slice::from_ref(&name)
    );

    let conversation = ai.conversation().build().await;
    conversation
        .set_provider(&name)
        .await
        .expect("a conversation moves to it");
    let answer = conversation.send("hello").await.expect("it answers");
    assert_eq!(answer.text, "from opus");
    assert_eq!(server.requests()[0]["model"], "opus");

    // What runs already is there already, by either way of asking.
    for model in ["opus", ai.provider_model(&provider).expect("one").as_str()] {
        let answer = add_as(&ai, &provider, model, Caller::Program).await;
        assert!(matches!(answer, ModelAdded::Added { .. }), "{answer:?}");
    }
    assert_eq!(ai.provider_names().count(), 2);
    listener.stop().await.expect("the listener stops");
    ai.shutdown().await.expect("clean shutdown");
}

/// Two front ends pick the same model at once. It is started once and both
/// hear of it.
#[tokio::test]
async fn a_model_asked_for_twice_at_once_is_added_once() {
    let server = MockServer::start(vec![]).await;
    let ai = mock_llm::runtime_pointed_at(&server, "adding-twice").await;
    let provider = ai.default_provider_name();
    let (listener, mut hears) = listen(&ai).await;

    let (one, other) = tokio::join!(
        ai.add_model(provider, "opus"),
        ai.add_model(provider, "opus")
    );
    assert_eq!(one.expect("added").name, other.expect("added").name);
    flush_broadcasts(&ai).await;
    hears.recv().await.expect("heard once");
    listener.stop().await.expect("the listener stops");
    assert!(hears.recv().await.is_none(), "it was announced twice");
    ai.shutdown().await.expect("clean shutdown");
}

/// The first request of an added model already counts under the cap on its
/// provider, at the model's own price.
#[tokio::test]
async fn an_added_model_counts_under_its_providers_cap_from_its_first_request() {
    let server = MockServer::start(vec![
        Round::text("one").with_usage(1_000_000, 0),
        Round::text("no"),
    ])
    .await;
    // The table is read when the model is asked for. It is not in the
    // runtime's configuration at the launch, so it comes as a change.
    let toml = format!(
        "{}{PRICING}[budget]\n[budget.providers]\nclaude = 3.50\n",
        provider_toml("claude", &server, "sonnet"),
    );
    let ai = runtime_from_toml(&toml, "adding-capped").await;
    let price = |key: &str, dollars: f64| {
        SettingChange::set(
            ["providers", "claude", "models", "opus", "pricing", key],
            dollars,
        )
    };
    let change = ChangeSettings::for_this_run(
        [price("input_per_mtok", 4.0), price("output_per_mtok", 20.0)],
        Caller::Person,
    );
    let outcome = ai
        .change_settings(change)
        .await
        .expect("the keeper answers");
    assert!(
        matches!(outcome, SettingsOutcome::Changed { .. }),
        "{outcome:?}"
    );

    ai.add_model("claude", "opus")
        .await
        .expect("it has a price");
    ai.prompt("one")
        .provider("claude/opus")
        .collect()
        .await
        .expect("nothing was spent yet");
    flush_broadcasts(&ai).await;

    let standing = ai.usage().await.expect("usage").budget.expect("a budget");
    assert_eq!(standing.providers["claude"].spent_microusd, 4_000_000);
    for provider in ["claude", "claude/opus"] {
        let error = ai
            .prompt("two")
            .provider(provider)
            .collect()
            .await
            .expect_err("$4.00 of $3.50 are spent");
        assert!(error.is_budget_exceeded(), "{error}");
    }
    assert_eq!(server.request_count(), 1);
    ai.shutdown().await.expect("clean shutdown");
}

/// Under a cap in dollars a model without a price would spend unseen.
#[tokio::test]
async fn a_model_without_a_price_is_refused_under_a_dollar_cap() {
    let server = MockServer::start(vec![]).await;
    let base = format!("{}{PRICING}", provider_toml("claude", &server, "sonnet"));

    let capped = format!("{base}[budget]\ntotal_usd = 5.0\n");
    let ai = runtime_from_toml(&capped, "adding-unpriced").await;
    let why = refused(&ai, "claude", "opus", Caller::Person).await;
    assert!(
        why.contains("[providers.claude.models.\"opus\".pricing]"),
        "it says where the price goes: {why}"
    );
    let error = ai.add_model("claude", "opus").await.expect_err("as well");
    assert!(error.to_string().contains("no price for"), "{error}");
    ai.shutdown().await.expect("clean shutdown");

    // A cap in tokens sees it, and so does whoever allowed it.
    for (app, budget) in [
        (
            "adding-allowed",
            "[budget]\ntotal_usd = 5.0\nallow_unpriced = true\n",
        ),
        (
            "adding-tokens",
            "[budget]\ntotal_usd = 5.0\n[budget.provider_tokens]\nclaude = 1000\n",
        ),
    ] {
        let ai = runtime_from_toml(&format!("{base}{budget}"), app).await;
        ai.add_model("claude", "opus").await.expect("it is added");
        ai.shutdown().await.expect("clean shutdown");
    }
}

/// A ledger remembers whose model it was, so its spending counts under the
/// provider's cap in the next runtime, which doesn't have the model.
#[tokio::test]
async fn what_an_added_model_spent_still_counts_in_the_next_runtime() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let server = MockServer::start(vec![Round::text("one").with_usage(400, 200)]).await;
    let toml = format!(
        "{}max_tokens = 1000\n[budget]\nledger = {:?}\n[budget.provider_tokens]\nclaude = 100000\n",
        provider_toml("claude", &server, "sonnet"),
        dir.path().join("spend.db").to_str().expect("a UTF-8 path"),
    );
    let ai = runtime_from_toml(&toml, "adding-ledger-1").await;
    ai.add_model("claude", "opus").await.expect("it is added");
    ai.prompt("one")
        .provider("claude/opus")
        .collect()
        .await
        .expect("it answers");
    flush_broadcasts(&ai).await;
    ai.shutdown().await.expect("clean shutdown");

    let ai = runtime_from_toml(&toml, "adding-ledger-2").await;
    assert!(!ai.has_provider("claude/opus"), "it was not saved");
    let usage = ai.usage().await.expect("usage");
    let used = &usage.budget.expect("a budget").provider_tokens["claude"];
    assert_eq!(used.spent_tokens, 600);
    ai.shutdown().await.expect("clean shutdown");
}

/// Answers without a server.
#[derive(Debug)]
struct Own;

#[async_trait]
impl LLMClient for Own {
    async fn send_request(&self, _: ClientRequest<'_>) -> Result<LLMClientResponse, LLMError> {
        Ok(LLMClientResponse::new("fine", StopReason::EndTurn))
    }

    fn provider_name(&self) -> &'static str {
        "own"
    }
}

#[tokio::test]
async fn what_cannot_be_added_is_refused_with_the_reason() {
    let server = MockServer::start(vec![]).await;
    let toml = format!(
        "default_provider = \"claude\"\n{}{PRICED_OPUS}",
        provider_toml("claude", &server, "sonnet"),
    );
    let ai = ActonAI::builder()
        .app_name("adding-refused")
        .apply_config(acton_ai::config::from_str(&toml).expect("the config must parse"))
        .expect("the config must apply")
        .provider_client("mine", ProviderConfig::custom("m"), Arc::new(Own))
        .launch()
        .await
        .expect("launch");

    for (provider, model, by, says) in [
        (
            "claude",
            "haiku",
            Caller::Model,
            "Only a person or the program",
        ),
        (
            "claude",
            "haiku",
            Caller::File,
            "Only a person or the program",
        ),
        ("gpt", "luna", Caller::Person, "There are: claude, mine."),
        (
            "claude/opus",
            "haiku",
            Caller::Person,
            "a model of 'claude'",
        ),
        ("claude", "  ", Caller::Person, "no name of a model"),
        ("claude", "a\nb", Caller::Person, "no name of a model"),
        (
            "mine",
            "other",
            Caller::Person,
            "a client of the application's own",
        ),
    ] {
        let why = refused(&ai, provider, model, by).await;
        assert!(why.contains(says), "{provider} {model}: {why}");
    }

    // Nor does the model get there by way of the configuration.
    let table = SettingChange::set(
        ["providers", "claude", "models", "haiku", "temperature"],
        0.1,
    );
    let outcome = ai
        .change_settings(ChangeSettings::for_this_run([table], Caller::Model))
        .await
        .expect("the keeper answers");
    assert!(!ai.has_provider("claude/haiku"), "{outcome:?}");
    ai.shutdown().await.expect("clean shutdown");
}

/// A setting changed for an added model is in its next request, and saving
/// the model writes its table to the file.
#[tokio::test]
async fn an_added_models_settings_change_and_it_can_be_saved() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let file = dir.path().join("acton-ai.toml");
    let server = MockServer::start(vec![Round::text("one"), Round::text("two")]).await;
    let toml = format!(
        "# mine\n{}temperature = 0.7\n",
        provider_toml("claude", &server, "sonnet")
    );
    std::fs::write(&file, &toml).expect("the file is written");
    let ai = ActonAI::builder()
        .app_name("adding-settings")
        .from_config_file(&file)
        .expect("the config must apply")
        .config_records_in(dir.path().join("records"))
        .launch()
        .await
        .expect("launch");
    ai.add_model("claude", "opus").await.expect("it is added");
    assert_eq!(std::fs::read_to_string(&file).expect("the file"), toml);

    let ask = || ai.prompt("hello").provider("claude/opus").collect();
    ask().await.expect("it answers");
    let key = ["providers", "claude", "models", "opus", "temperature"];
    let listed = ai.list_settings().await.expect("the list");
    assert!(
        listed.entries.iter().any(|entry| entry.key == key),
        "its settings are listed"
    );
    let outcome = ai
        .change_settings(ChangeSettings::saved(
            [SettingChange::set(key, 0.2)],
            Caller::Person,
        ))
        .await
        .expect("the keeper answers");
    assert!(
        matches!(outcome, SettingsOutcome::Changed { .. }),
        "{outcome:?}"
    );
    flush_broadcasts(&ai).await;
    ask().await.expect("it answers");

    let sent: Vec<_> = server
        .requests()
        .iter()
        .map(|request| request["temperature"].as_f64().expect("a temperature"))
        .collect();
    assert!((sent[0] - 0.7).abs() < 1e-6, "the provider's: {sent:?}");
    assert!((sent[1] - 0.2).abs() < 1e-6, "its own: {sent:?}");

    let saved = std::fs::read_to_string(&file).expect("the file");
    assert!(saved.starts_with("# mine\n"), "{saved}");
    let held = acton_ai::config::from_str(&saved).expect("it parses");
    assert!(held.providers["claude"].models.contains_key("opus"));
    ai.shutdown().await.expect("clean shutdown");
}

/// Saving a model that has nothing of its own writes an empty table, which
/// is all the next start needs.
#[tokio::test]
async fn a_model_with_nothing_of_its_own_can_be_saved() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let file = dir.path().join("acton-ai.toml");
    let server = MockServer::start(vec![]).await;
    std::fs::write(&file, provider_toml("claude", &server, "sonnet")).expect("written");
    let launch = |app: &'static str| {
        ActonAI::builder()
            .app_name(app)
            .from_config_file(&file)
            .expect("the config must apply")
            .config_records_in(dir.path().join("records"))
            .launch()
    };
    let ai = launch("adding-saved-1").await.expect("launch");
    ai.add_model("claude", "opus").await.expect("it is added");
    let change = SettingChange::set(
        ["providers", "claude", "models", "opus"],
        toml::Table::new(),
    );
    let outcome = ai
        .change_settings(ChangeSettings::saved([change], Caller::Person))
        .await
        .expect("the keeper answers");
    assert!(
        matches!(outcome, SettingsOutcome::Changed { .. }),
        "{outcome:?}"
    );
    ai.shutdown().await.expect("clean shutdown");

    let ai = launch("adding-saved-2").await.expect("launch");
    assert_eq!(ai.provider_model("claude/opus").as_deref(), Some("opus"));
    ai.shutdown().await.expect("clean shutdown");
}

/// Passes on what the configuration keeper says about its file.
#[acton_actor]
struct AtTheFile {
    heard: Option<mpsc::UnboundedSender<acton_ai::config::ConfigReloaded>>,
}

/// The file changes from outside and still says nothing of the model. It
/// stays, is still held to its provider's cap, and takes what changed for
/// its provider.
#[tokio::test]
async fn an_added_model_stays_when_the_file_is_edited_from_outside() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let file = dir.path().join("acton-ai.toml");
    let server = MockServer::start(vec![
        Round::text("one").with_usage(300, 100),
        Round::text("two").with_usage(300, 100),
    ])
    .await;
    let text = format!(
        "{}temperature = 0.7\n[budget]\n[budget.provider_tokens]\nclaude = 5000\n",
        provider_toml("claude", &server, "sonnet"),
    );
    std::fs::write(&file, &text).expect("written");
    let ai = ActonAI::builder()
        .app_name("adding-reload")
        .from_config_file(&file)
        .expect("the config must apply")
        .config_records_in(dir.path().join("records"))
        .launch()
        .await
        .expect("launch");
    ai.add_model("claude", "opus").await.expect("it is added");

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

    let ask = || ai.prompt("hello").provider("claude/opus").collect();
    ask().await.expect("it answers");
    let edited = text.replace("0.7", "0.2").replace("5000", "700");
    std::fs::write(&file, edited).expect("written");
    let told = hears.recv().await.expect("the file is followed");
    assert_eq!(told.taken.len(), 2, "{told:?}");
    flush_broadcasts(&ai).await;

    assert!(ai.has_provider("claude/opus"));
    let listed = ai.list_settings().await.expect("the list");
    let row = ["providers", "claude", "models", "opus", "temperature"];
    assert!(listed.entries.iter().any(|entry| entry.key == row));
    ask().await.expect("400 of 700 are used");
    let sent = &server.requests()[1]["temperature"];
    assert!((sent.as_f64().expect("one") - 0.2).abs() < 1e-6, "{sent}");
    flush_broadcasts(&ai).await;
    let error = ask().await.expect_err("800 of 700");
    assert!(error.is_budget_exceeded(), "{error}");

    listener.stop().await.expect("the listener stops");
    ai.shutdown().await.expect("clean shutdown");
}

/// The limit a person wrote is the provider's. A model that was there from
/// the start shares it, and so does one that is added, for which what the
/// main model sent before counts.
#[tokio::test]
async fn the_models_of_a_provider_share_its_rate_limit() {
    for written in [true, false] {
        let server = MockServer::start(vec![Round::text("one"), Round::text("no")]).await;
        let table = if written {
            "[providers.claude.models.opus]\n"
        } else {
            ""
        };
        let toml = format!("{}{table}", provider_toml("claude", &server, "sonnet"));
        let limited = |model: &str| {
            let mut config = ProviderConfig::openai_compatible(server.base_url(), model);
            config.rate_limit = RateLimitConfig::new(1, 0).without_queueing();
            config
        };
        // A file can't say that nothing is to wait, which a test needs.
        let mut builder = ActonAI::builder()
            .app_name("one-limit")
            .apply_config(acton_ai::config::from_str(&toml).expect("the config must parse"))
            .expect("the config must apply")
            .provider_named("claude", limited("sonnet"));
        if written {
            builder = builder.provider_named("claude/opus", limited("opus"));
        }
        let ai = builder.launch().await.expect("the runtime starts");

        ai.prompt("one").collect().await.expect("the first goes");
        ai.add_model("claude", "opus").await.expect("it is there");
        let refused = ai.prompt("two").provider("claude/opus").collect().await;
        let why = refused.expect_err("the minute is used up").to_string();
        assert!(why.contains("rate limit"), "written {written}: {why}");
        assert_eq!(server.requests().len(), 1);
        ai.shutdown().await.expect("clean shutdown");
    }
}
