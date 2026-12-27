//! A person opens the list of a provider's models: the service is asked
//! then, and the answer is a list with a time, or the reason there is none.
//!
//! The model is a client the test supplies, and each test decides when it
//! answers, so nothing waits on real time or on the network.

use acton_ai::clock::{EventTime, TimeSource};
use acton_ai::prelude::*;
use acton_ai::providers::ProviderLocation;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::Semaphore;

type Answer = Result<Option<Vec<ListedModel>>, LLMError>;

/// A service that gives one answer after another when asked for its models.
#[derive(Debug)]
struct Service {
    answers: Mutex<VecDeque<Answer>>,
    asked: AtomicUsize,
    /// An answer waits here for a permit.
    gate: Semaphore,
}

impl Service {
    fn answering(answers: impl IntoIterator<Item = Answer>) -> Arc<Self> {
        Arc::new(Self {
            answers: Mutex::new(answers.into_iter().collect()),
            asked: AtomicUsize::new(0),
            gate: Semaphore::new(100),
        })
    }
}

#[async_trait]
impl LLMClient for Service {
    async fn send_request(&self, _: ClientRequest<'_>) -> Result<LLMClientResponse, LLMError> {
        Ok(LLMClientResponse::new("fine", StopReason::EndTurn))
    }

    async fn available_models(&self) -> Answer {
        self.asked.fetch_add(1, Ordering::SeqCst);
        self.gate.acquire().await.expect("open").forget();
        let mut answers = self.answers.lock().expect("one test at a time");
        answers.pop_front().expect("an answer is left")
    }

    fn provider_name(&self) -> &'static str {
        "service"
    }
}

async fn launched(service: &Arc<Service>, time: &TimeSource) -> ActonAI {
    ActonAI::builder()
        .app_name("listing-models")
        .provider_client("main", ProviderConfig::custom("first"), service.clone())
        .time_source(time.clone())
        .launch()
        .await
        .expect("launch")
}

fn starting() -> TimeSource {
    TimeSource::driven(EventTime::parse_rfc3339("2026-01-01T00:00:00Z").expect("a time"))
}

#[tokio::test]
async fn a_list_says_when_it_was_made_and_outlives_a_failure() {
    let models = vec![
        ListedModel::named("first"),
        ListedModel::named("second").with_label("The second"),
        ListedModel::named("\u{1b}[2J"),
    ];
    let service = Service::answering([
        Ok(Some(models)),
        Err(LLMError::connection_failed("refused")),
        Err(LLMError::authentication_failed("sk-never-shown is wrong")),
    ]);
    let time = starting();
    let made = time.now();
    let ai = launched(&service, &time).await;
    assert_eq!(
        service.asked.load(Ordering::SeqCst),
        0,
        "nobody is asked at a launch"
    );

    let answer = ai.list_models("main").await.expect("an answer");
    let list = answer.listed.expect("a list");
    assert_eq!(answer.provider, "main");
    assert_eq!((list.at, &list.from), (made, &ProviderLocation::Unknown));
    let names: Vec<&str> = list.models.iter().map(|one| one.name.as_str()).collect();
    assert_eq!(
        names,
        ["first", "second"],
        "a name that can't be shown is out"
    );
    let running = ai.providers();
    let new: Vec<&ListedModel> = list.not_added("main", &running).collect();
    assert_eq!(
        new,
        [&ListedModel::named("second").with_label("The second")]
    );

    time.advance_to(EventTime::parse_rfc3339("2026-01-01T01:00:00Z").expect("a time"))
        .expect("later");
    let failed = ai.list_models("main").await.expect("an answer").listed;
    let failed = failed.expect_err("nothing is there");
    assert_eq!(failed.last, Some(list), "with the time it was made");
    let provider = || "main".to_string();
    assert_eq!(
        failed.remedy,
        Some(Remedy::CheckProvider {
            provider: provider()
        })
    );

    let failed = ai.list_models("main").await.expect("an answer").listed;
    let failed = failed.expect_err("the key is refused");
    assert_eq!(
        failed.remedy,
        Some(Remedy::AddKey {
            provider: provider()
        })
    );
    assert!(failed.why.contains("API key was refused"), "{}", failed.why);
    assert!(!failed.why.contains("sk-never-shown"), "{}", failed.why);
    ai.shutdown().await.expect("clean shutdown");
}

/// Two front ends open the list at once. The service is asked once and both
/// get the answer. A turn goes on while it thinks.
#[tokio::test]
async fn a_service_is_asked_once_for_everyone_who_waits() {
    let service = Service::answering([Ok(Some(vec![ListedModel::named("second")]))]);
    service.gate.forget_permits(100);
    let ai = launched(&service, &starting()).await;

    let both = async { tokio::join!(ai.list_models("main"), ai.list_models("main")) };
    let turn = async {
        let answer = ai.prompt("hello").collect().await.expect("it answers");
        assert_eq!(answer.text, "fine");
        // Both questions are in by the time a third request to the registry
        // is answered.
        ai.provider_registry()
            .ask(AddModel::new(
                "main",
                "first",
                acton_ai::config::Caller::Person,
            ))
            .await
            .expect("the registry answers");
        service.gate.add_permits(1);
    };
    let ((one, other), ()) = tokio::join!(both, turn);
    assert_eq!(one.expect("an answer"), other.expect("an answer"));
    assert_eq!(service.asked.load(Ordering::SeqCst), 1);
    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_client_that_cannot_say_is_a_reason_and_not_an_empty_list() {
    let service = Service::answering([Ok(None)]);
    let ai = launched(&service, &starting()).await;
    let answer = ai.list_models("main").await.expect("an answer");
    let why = answer.listed.expect_err("no list").why;
    assert!(why.contains("can't list its models"), "{why}");
    let error = ai.list_models("nobody").await.expect_err("no provider");
    assert!(error.to_string().contains("'nobody'"), "{error}");
    ai.shutdown().await.expect("clean shutdown");
}
