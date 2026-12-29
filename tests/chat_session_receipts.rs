//! What the answers of an open chat took, as an application outside the CLI
//! sees it.

mod mock_llm;

use std::time::Duration;

use acton_ai::memory::{InitMemoryStore, MemoryStore, PersistenceConfig};
use acton_ai::prelude::*;
use acton_ai::record::{KeepConversation, RecordsConfig, TurnRecords};
use acton_ai::session::chat::{Stop, Submit, CLOSE_LIMIT};
use acton_ai::session::note::{Agents, Cost, Dollars, Ending, Receipt, TokenCap};
use acton_ai::session::open::OpenChat;
use acton_ai::session::row::{Answer, Question, What};
use acton_ai::session::sessions::{OpenSession, Session, Sessions};
use mock_llm::{provider_toml, MockServer, Round};
use serde_json::json;
use tokio::time::timeout;

/// Long enough for anything that is going to happen.
const PATIENCE: Duration = Duration::from_secs(30);

const PROVIDER: &str = "service";

async fn launch(
    server: &MockServer,
    with: impl FnOnce(ActonAIBuilder) -> ActonAIBuilder,
) -> ActonAI {
    let provider = ProviderConfig::openai_compatible(server.base_url(), "mock-model");
    let builder = ActonAI::builder()
        .app_name("chat-session-receipts")
        .provider_named(PROVIDER, provider)
        .default_provider(PROVIDER);
    with(builder).launch().await.expect("it launches")
}

async fn store(ai: &ActonAI, folder: &tempfile::TempDir) -> ActorHandle {
    let store = MemoryStore::spawn(&mut ai.runtime().clone()).await;
    let path = folder.path().join("sessions.db");
    let config = PersistenceConfig::new(path.to_string_lossy());
    let ready = store.ask(InitMemoryStore { config }).await;
    ready.expect("it answers").result.expect("it opens");
    store
}

async fn open(ai: &ActonAI, store: &ActorHandle, sessions: &ActorHandle) -> Session {
    let opened = OpenChat::named("main").or_create().ask(store).await;
    let opened = opened.expect("it opens");
    let conversation = opened.conversation(ai).build().await;
    OpenSession::new(ai, &conversation)
        .saved_as(&opened, store)
        .with_rows(opened.rows(store).await.expect("it is read"))
        .ask(sessions)
        .await
        .expect("the session starts")
}

/// Asks, and gives the answer once it is saved.
async fn answer(session: &Session, text: &str) -> Answer {
    let before = session.view().rows.len();
    let chat = session.running().await.expect("it runs");
    let submitted = chat.ask(Submit::new(Question::new(text))).await;
    assert_eq!(submitted.expect("it answers").refused, None);
    let mut watch = session.watch();
    let there =
        watch.wait_for(|view| view.rows.len() == before + 2 && view.unsaved.rows.is_empty());
    let seen = timeout(PATIENCE, there).await.expect("in time");
    last_answer(&seen.expect("the session is there").rows)
}

fn last_answer(rows: &[acton_ai::session::row::Row]) -> Answer {
    match rows.last().map(|row| &row.what) {
        Some(What::Answer(answer)) => Answer::clone(answer),
        other => panic!("not an answer: {other:?}"),
    }
}

fn receipt(answer: &Answer) -> Receipt {
    answer.receipt.expect("a receipt")
}

#[tokio::test]
async fn a_receipt_has_the_cost_and_where_the_caps_stand_and_is_kept() {
    let server = MockServer::start(vec![
        Round::text("One.").with_usage(1_000, 100),
        Round::text("Two.").with_usage(2_000, 0),
        Round::text("Three."),
    ])
    .await;
    let ai = launch(&server, |builder| {
        builder
            .pricing(PROVIDER, ModelPricing::from_dollars_per_mtok(3.0, 10.0))
            .budget(Budget::usd(5.0).provider_tokens(PROVIDER, 1_000_000))
    })
    .await;
    let folder = tempfile::tempdir().expect("a folder");
    let store = store(&ai, &folder).await;
    let sessions = Sessions::start(&ai).await;
    let session = open(&ai, &store, &sessions).await;

    let first = receipt(&answer(&session, "one").await);
    assert_eq!((first.input_tokens, first.output_tokens), (1_000, 100));
    assert_eq!(first.bill.cost, Cost::Micros(4_000));
    assert_eq!(
        first.bill.spend,
        Some(Dollars::exact(4_000, Some(5_000_000)))
    );
    assert_eq!(first.cap, Some(TokenCap::exact(1_100, 1_000_000)));

    // The caps count both answers, the cost is that of one.
    let second = receipt(&answer(&session, "two").await);
    assert_eq!(second.bill.cost, Cost::Micros(6_000));
    assert_eq!(
        second.bill.spend,
        Some(Dollars::exact(10_000, Some(5_000_000)))
    );
    assert_eq!(second.cap, Some(TokenCap::exact(3_100, 1_000_000)));

    session.close(CLOSE_LIMIT).await;
    let again = open(&ai, &store, &sessions).await;
    assert_eq!(receipt(&last_answer(&again.view().rows)), second);

    // One that the provider reports nothing of is not free.
    let third = receipt(&answer(&again, "three").await);
    assert_eq!(third.bill.cost, Cost::NotReported);
    assert!(third.cap.expect("a cap").estimated);
    assert!(third.bill.spend.expect("a cap").estimated);
}

#[tokio::test]
async fn a_cap_on_the_provider_is_told_from_one_on_everything() {
    let server = MockServer::start(vec![Round::text("One.").with_usage(1_000, 0)]).await;
    let ai = launch(&server, |builder| {
        builder
            .pricing(PROVIDER, ModelPricing::from_dollars_per_mtok(3.0, 10.0))
            .budget(Budget::usd(5.0).provider(PROVIDER, 1.0))
    })
    .await;
    let folder = tempfile::tempdir().expect("a folder");
    let store = store(&ai, &folder).await;
    let session = open(&ai, &store, &Sessions::start(&ai).await).await;
    let bill = receipt(&answer(&session, "one").await).bill;
    let spend = bill.spend.expect("a cap");
    assert_eq!((spend.spent, spend.cap), (3_000, Some(1_000_000)));
    assert!(spend.one_provider);
}

#[tokio::test]
async fn a_runtime_that_counts_nothing_still_says_what_an_answer_used() {
    let server = MockServer::start(vec![Round::text("One.").with_usage(70, 7)]).await;
    let ai = launch(&server, |builder| builder.usage_tracking(false)).await;
    let folder = tempfile::tempdir().expect("a folder");
    let store = store(&ai, &folder).await;
    let session = open(&ai, &store, &Sessions::start(&ai).await).await;
    let took = receipt(&answer(&session, "one").await);
    assert_eq!((took.input_tokens, took.output_tokens), (70, 7));
    // The stand-in server is on this machine, and has no price.
    assert_eq!(took.bill.cost, Cost::NotShown);
    assert_eq!((took.cap, took.bill.spend), (None, None));
}

/// The provider may charge for the request that broke off, and a chat that
/// keeps no record has to know it too.
#[tokio::test]
async fn an_answer_after_one_that_broke_off_costs_at_least_what_is_known() {
    for priced in [true, false] {
        let answers = Round::text("One.").with_usage(1_000, 100);
        let server = MockServer::start(vec![Round::breaks_off("On"), answers]).await;
        let ai = launch(&server, |builder| match priced {
            true => builder.pricing(PROVIDER, ModelPricing::from_dollars_per_mtok(3.0, 10.0)),
            false => builder,
        })
        .await;
        let folder = tempfile::tempdir().expect("a folder");
        let store = store(&ai, &folder).await;
        let sessions = Sessions::start(&ai).await;
        let session = open(&ai, &store, &sessions).await;
        let took = receipt(&answer(&session, "one").await);
        assert_eq!((took.input_tokens, took.output_tokens), (1_000, 100));
        assert!(took.incomplete);
        let bill = if priced {
            (Cost::NotReported, Some(4_000))
        } else {
            (Cost::NotShown, None)
        };
        assert_eq!((took.bill.cost, took.bill.at_least), bill);

        session.close(CLOSE_LIMIT).await;
        let again = open(&ai, &store, &sessions).await;
        assert_eq!(receipt(&last_answer(&again.view().rows)), took);
    }
}

/// The turn began with one provider and the backup answered. Only the turn's
/// record knows whose prices count.
#[tokio::test]
async fn an_answer_of_the_backup_costs_what_the_backup_takes() {
    for is_recorded in [true, false] {
        let down = MockServer::start(vec![Round::server_error()]).await;
        let backup = MockServer::start(vec![Round::text("One.").with_usage(1_000, 100)]).await;
        let config = format!(
            "default_provider = \"{PROVIDER}\"\n{}failover = [\"backup\"]\n{}",
            provider_toml(PROVIDER, &down, "large"),
            provider_toml("backup", &backup, "small"),
        );
        let ai = ActonAI::builder()
            .app_name("chat-session-receipts-backup")
            .apply_config(acton_ai::config::from_str(&config).expect("it parses"))
            .expect("it applies")
            .pricing(PROVIDER, ModelPricing::from_dollars_per_mtok(30.0, 100.0))
            .pricing("backup", ModelPricing::from_dollars_per_mtok(3.0, 10.0))
            .launch()
            .await
            .expect("it launches");
        let folder = tempfile::tempdir().expect("a folder");
        let store = store(&ai, &folder).await;
        let sessions = Sessions::start(&ai).await;

        let records = TurnRecords::start(&ai, RecordsConfig::new(folder.path())).await;
        let opened = OpenChat::named("main").or_create().ask(&store).await;
        let opened = opened.expect("it opens");
        let conversation = opened.conversation(&ai).build().await;
        let keep = KeepConversation::new(conversation.id().clone(), folder.path()).in_memory();
        records.ask(keep).await.expect("it is kept");
        let mut session = OpenSession::new(&ai, &conversation).saved_as(&opened, &store);
        if is_recorded {
            session = session.with_records(&records);
        }
        let session = session.ask(&sessions).await.expect("the session starts");

        let took = receipt(&answer(&session, "one").await);
        let cost = if is_recorded {
            Cost::Micros(4_000)
        } else {
            Cost::NotShown
        };
        assert_eq!(took.bill.cost, cost);
        assert_eq!((took.input_tokens, took.output_tokens), (1_000, 100));

        session.close(CLOSE_LIMIT).await;
        let again = open(&ai, &store, &sessions).await;
        assert_eq!(receipt(&last_answer(&again.view().rows)), took);
    }
}

/// The chat's own provider refuses each question, then fails for another
/// reason, answers, and fails as before. The person hears of each once, and
/// again of what comes back after an answer.
#[tokio::test]
async fn who_answers_instead_is_news_once_for_each_reason() {
    let first = MockServer::start(vec![
        Round::refused(401, "no such key sk-secret"),
        Round::refused(401, "no such key sk-secret"),
        Round::refused(404, "no such model"),
        Round::text("I am back."),
        Round::refused(404, "no such model"),
        Round::refused(404, "no such model"),
    ])
    .await;
    let texts = ["One.", "Two.", "Three.", "Five.", "Six."].map(Round::text);
    let backup = MockServer::start(texts.to_vec()).await;
    let config = format!(
        "default_provider = \"{PROVIDER}\"\n{}failover = [\"backup\"]\n{}",
        provider_toml(PROVIDER, &first, "large"),
        provider_toml("backup", &backup, "small"),
    );
    let ai = ActonAI::builder()
        .app_name("chat-session-stand-in")
        .apply_config(acton_ai::config::from_str(&config).expect("it parses"))
        .expect("it applies")
        .launch()
        .await
        .expect("it launches");
    let folder = tempfile::tempdir().expect("a folder");
    let store = store(&ai, &folder).await;
    let sessions = Sessions::start(&ai).await;
    let session = open(&ai, &store, &sessions).await;

    let mut reasons = Vec::new();
    for (question, stands_in) in [
        ("one", true),
        ("two", true),
        ("three", true),
        ("four", false),
        ("five", true),
        ("six", true),
    ] {
        let answer = answer(&session, question).await;
        let view = session.view();
        let asked = answer.answered_by.expect("it is known");
        assert_eq!(asked.provider, PROVIDER);
        assert_eq!(answer.stand_in, view.stand_in);
        let who = view.stand_in.as_ref().map(|by| by.provider.as_str());
        assert_eq!(who, stands_in.then_some("backup"), "{question}");
        let ended = view.last_turn.expect("it ended");
        let news = ended.news_of_stand_ins.iter();
        reasons.push(news.map(|it| it.reason.clone()).collect::<Vec<_>>());
    }
    assert!(reasons[0][0].contains("the API key was refused"));
    assert!(reasons[2][0].contains("was not found"), "{reasons:?}");
    let counts: Vec<usize> = reasons.iter().map(Vec::len).collect();
    assert_eq!(counts, [1, 0, 1, 0, 1, 0]);
    assert!(!format!("{reasons:?}").contains("sk-secret"));

    // A saved answer still says who gave it.
    session.close(CLOSE_LIMIT).await;
    let again = open(&ai, &store, &sessions).await;
    let rows = again.view().rows;
    let stood_in = rows.iter().filter_map(|row| match &row.what {
        What::Answer(answer) => Some(answer.stand_in.as_ref().map(|by| by.model.clone())),
        _ => None,
    });
    let small = Some("small".to_string());
    assert_eq!(
        stood_in.collect::<Vec<_>>(),
        [
            small.clone(),
            small.clone(),
            small.clone(),
            None,
            small.clone(),
            small
        ]
    );
}

/// Also in a turn that called a tool, whose text is the one that arrived.
#[tokio::test]
async fn what_was_written_before_an_answer_broke_off_is_not_in_the_chat() {
    let call = Round::tool_call("call_1", "nothing_of_that_name", json!({}));
    let first = MockServer::start(vec![
        call,
        Round::breaks_off("The salt"),
        Round::breaks_off("The salt"),
        Round::breaks_off("The salt"),
    ])
    .await;
    let backup = MockServer::start(vec![Round::text("Elias was a man.")]).await;
    let config = format!(
        "default_provider = \"{PROVIDER}\"\n{}failover = [\"backup\"]\n{}",
        provider_toml(PROVIDER, &first, "large"),
        provider_toml("backup", &backup, "small"),
    );
    let ai = ActonAI::builder()
        .app_name("chat-session-starts-over")
        .apply_config(acton_ai::config::from_str(&config).expect("it parses"))
        .expect("it applies")
        .launch()
        .await
        .expect("it launches");
    let folder = tempfile::tempdir().expect("a folder");
    let store = store(&ai, &folder).await;
    let sessions = Sessions::start(&ai).await;
    let session = open(&ai, &store, &sessions).await;
    let mut views = session.watch();
    let shown = tokio::spawn(async move {
        let mut shown = Vec::new();
        while views.changed().await.is_ok() {
            let view = views.borrow_and_update().clone();
            shown.extend(view.turn.map(|turn| turn.text.to_string()));
        }
        shown
    });

    let answer = answer(&session, "who is it about?").await;
    assert_eq!(&*answer.text, "Elias was a man.");
    session.close(CLOSE_LIMIT).await;
    drop((session, sessions));
    ai.shutdown().await.expect("it shuts down");
    let shown = shown.await.expect("the views were read");
    assert!(shown.iter().any(|text| text == "The salt"), "{shown:?}");
    assert!(shown.iter().all(|text| text.len() <= 16), "{shown:?}");
}

/// An agent asks another one, and the receipt has what all of them used. It
/// is what the turn's own record says, which the CLI shows.
#[tokio::test]
async fn what_agents_used_is_in_the_receipt_or_said_to_be_missing() {
    for (is_recorded, is_called) in [(true, true), (true, false), (false, true), (false, false)] {
        let call = |id, tool| Round::tool_call(id, tool, json!({"task": "look"}));
        let script = if is_called {
            vec![
                call("call_1", "ask_lead").with_usage(1_000, 0),
                call("call_2", "ask_scout").with_usage(200, 0),
                Round::text("A clock.").with_usage(30, 1),
                Round::text("The scout saw a clock.").with_usage(4, 2),
                Round::text("There is a clock.").with_usage(2_000, 3),
            ]
        } else {
            vec![Round::text("No need to look.").with_usage(3_000, 3)]
        };
        let server = MockServer::start(script).await;
        let ai = launch(&server, |builder| {
            builder.pricing(PROVIDER, ModelPricing::from_dollars_per_mtok(1.0, 1.0))
        })
        .await;
        let folder = tempfile::tempdir().expect("a folder");
        let store = store(&ai, &folder).await;
        let sessions = Sessions::start(&ai).await;

        let scout = AgentConfig::new("You are the scout.").with_name("scout");
        let scout = Agent::create(&ai, scout).expect("it is in order");
        let to_scout = Delegate::new("ask_scout", "Ask the scout.", &scout.start().await);
        let lead = AgentConfig::new("You are the lead.").with_name("lead");
        let lead = Agent::create(&ai, lead.with_delegate(to_scout)).expect("it is in order");
        let to_lead = Delegate::new("ask_lead", "Ask the lead.", &lead.start().await);

        let opened = OpenChat::named("main").or_create().ask(&store).await;
        let opened = opened.expect("it opens");
        let conversation = opened.conversation(&ai).with_delegate(to_lead);
        let conversation = conversation.expect("the name is free").build().await;
        let mut session = OpenSession::new(&ai, &conversation).saved_as(&opened, &store);
        if is_recorded {
            let records = TurnRecords::start(&ai, RecordsConfig::new(folder.path())).await;
            let id = conversation.id().clone();
            let keep = KeepConversation::new(id, folder.path()).in_memory();
            records.ask(keep).await.expect("it is kept");
            session = session.with_records(&records);
        }
        let session = session.ask(&sessions).await.expect("the session starts");

        let took = receipt(&answer(&session, "what is there?").await);
        let figures = (took.input_tokens, took.output_tokens, took.bill.cost);
        match took.agents {
            Agents::Counted(share) if is_recorded && is_called => {
                assert_eq!(figures, (3_234, 6, Cost::Micros(3_240)));
                assert_eq!((share.input_tokens, share.output_tokens), (234, 3));
                assert_eq!(share.cost, Cost::Micros(237));
            }
            Agents::LeftOut if !is_recorded && is_called => {
                assert_eq!(figures, (3_000, 3, Cost::Micros(3_003)));
            }
            Agents::NoneWorked if !is_called => {
                assert_eq!(figures, (3_000, 3, Cost::Micros(3_003)));
            }
            other => panic!("recorded: {is_recorded}, called: {is_called}: {other:?}"),
        }
        if is_recorded {
            let last = session.view().last_turn.expect("a turn ended");
            let recorded = last.record.as_ref().expect("it is recorded");
            let shown = &recorded.as_ref().expect("it has an end").receipt;
            assert_eq!(shown.usage.input_tokens, took.input_tokens);
            assert_eq!(shown.usage.output_tokens, took.output_tokens);
            let cost = shown.cost_microusd.map(Cost::Micros);
            assert_eq!(cost, Some(took.bill.cost));
        }

        session.close(CLOSE_LIMIT).await;
        let again = open(&ai, &store, &sessions).await;
        assert_eq!(receipt(&last_answer(&again.view().rows)), took);
    }
}

/// A turn that did not run to its end had no figures, and nobody could say
/// how long it took once the chat was opened again.
#[tokio::test]
async fn a_turn_that_broke_off_keeps_its_time_and_what_is_known_of_the_rest() {
    let slow = Round::text_by_word("This is never read to its end").paced(PATIENCE);
    let refused = Round::refused(400, "it does not want to");
    for (is_recorded, second, ending) in [
        (true, refused.clone(), Ending::Failed),
        (true, slow.clone(), Ending::Stopped),
        (false, refused, Ending::Failed),
        (false, slow, Ending::Stopped),
    ] {
        let sum = json!({ "expression": "1 + 1" });
        let first = Round::tool_call("call_1", "calculate", sum).with_usage(1_000, 100);
        let server = MockServer::start(vec![first, second]).await;
        let ai = launch(&server, |builder| {
            builder
                .with_builtin_tools(&["calculate"])
                .pricing(PROVIDER, ModelPricing::from_dollars_per_mtok(3.0, 10.0))
        })
        .await;
        let folder = tempfile::tempdir().expect("a folder");
        let store = store(&ai, &folder).await;
        let sessions = Sessions::start(&ai).await;
        let opened = OpenChat::named("main").or_create().ask(&store).await;
        let opened = opened.expect("it opens");
        let conversation = opened.conversation(&ai).build().await;
        let mut session = OpenSession::new(&ai, &conversation).saved_as(&opened, &store);
        if is_recorded {
            let records = TurnRecords::start(&ai, RecordsConfig::new(folder.path())).await;
            let id = conversation.id().clone();
            let keep = KeepConversation::new(id, folder.path()).in_memory();
            records.ask(keep).await.expect("it is kept");
            session = session.with_records(&records);
        }
        let session = session.ask(&sessions).await.expect("the session starts");

        let chat = session.running().await.expect("it runs");
        let submitted = chat.ask(Submit::new(Question::new("go on"))).await;
        assert_eq!(submitted.expect("it answers").refused, None);
        let mut watch = session.watch();
        if ending == Ending::Stopped {
            let writes = watch.wait_for(|view| {
                let turn = view.turn.as_ref();
                turn.is_some_and(|turn| !turn.tools.is_empty() && !turn.text.is_empty())
            });
            let view = timeout(PATIENCE, writes).await.expect("in time");
            let row = view
                .expect("it is there")
                .turn
                .as_ref()
                .expect("one")
                .row
                .clone();
            chat.send(Stop { row }).await;
        }
        let over = watch.wait_for(|view| view.rows.len() == 2 && view.unsaved.rows.is_empty());
        let view = timeout(PATIENCE, over).await.expect("in time");
        let kept = last_answer(&view.expect("it is there").rows);
        assert_eq!(kept.ending, ending);
        let elapsed = kept.elapsed.expect("how long it took");
        assert_eq!(kept.receipt.is_some(), is_recorded);
        if let Some(took) = kept.receipt {
            assert_eq!((took.input_tokens, took.output_tokens), (1_000, 100));
            assert_eq!(u128::from(took.elapsed_ms), elapsed.as_millis());
            // Nobody knows what the request used that was stopped.
            let cost = match ending {
                Ending::Stopped => Cost::NotReported,
                _ => Cost::Micros(4_000),
            };
            assert_eq!(took.bill.cost, cost);
        }

        session.close(CLOSE_LIMIT).await;
        let again = last_answer(&open(&ai, &store, &sessions).await.view().rows);
        assert_eq!(again.receipt, kept.receipt);
        let again = again.elapsed.expect("it is kept");
        assert_eq!(again.as_millis(), elapsed.as_millis());
    }
}
