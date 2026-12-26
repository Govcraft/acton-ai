//! What a launch says to the application that asked to hear it.
//!
//! A chat at a terminal draws its own screen, so the launch hands it the
//! words a batch run would find in the log: that a server is still loading
//! the model, and what became of the context window.
//!
//! The clock is the test's where a wait is involved: the time passes as
//! soon as nothing else can run, so no test waits for real seconds.

use acton_ai::launch::LaunchEvent;
use acton_ai::llm::{
    async_trait, ClientRequest, LLMClient, LLMClientResponse, LLMError, ProviderConfig,
    WindowSettlement,
};
use acton_ai::prelude::*;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// A client whose server settles a window after a while.
#[derive(Debug)]
struct Server {
    /// How long the server takes.
    takes: Duration,
    settles: usize,
    notice: Option<&'static str>,
    named: Mutex<Vec<Option<usize>>>,
}

impl Server {
    fn new(takes: Duration, settles: usize, notice: Option<&'static str>) -> Arc<Self> {
        Arc::new(Self {
            takes,
            settles,
            notice,
            named: Mutex::new(Vec::new()),
        })
    }
}

#[async_trait]
impl LLMClient for Server {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        self.named.lock().unwrap().push(request.context_window);
        Ok(LLMClientResponse::new("ok", StopReason::EndTurn))
    }

    async fn settle_window(
        &self,
        _wanted: Option<usize>,
    ) -> Result<Option<WindowSettlement>, LLMError> {
        tokio::time::sleep(self.takes).await;
        let settled = WindowSettlement::per_request(self.settles);
        Ok(Some(match self.notice {
            Some(notice) => settled.with_notice(notice),
            None => settled,
        }))
    }

    fn provider_name(&self) -> &'static str {
        "server"
    }
}

/// A launch that hands its events to the test.
async fn launch(
    app: &str,
    config: ProviderConfig,
    client: Arc<Server>,
) -> (ActonAI, Vec<LaunchEvent>) {
    let heard = Arc::new(Mutex::new(Vec::new()));
    let hearing = heard.clone();
    let ai = ActonAI::builder()
        .app_name(app)
        .provider_client("mine", config, client)
        .launch_reporter(move |event| hearing.lock().unwrap().push(event))
        .launch()
        .await
        .expect("launch");
    let heard = heard.lock().unwrap().clone();
    (ai, heard)
}

fn waits(heard: &[LaunchEvent]) -> usize {
    heard
        .iter()
        .filter(|event| matches!(event, LaunchEvent::Waiting { .. }))
        .count()
}

fn notices(heard: &[LaunchEvent]) -> Vec<String> {
    heard
        .iter()
        .filter_map(|event| match event {
            LaunchEvent::Notice { provider, text } => {
                assert_eq!(provider, "mine");
                Some(text.clone())
            }
            _ => None,
        })
        .collect()
}

#[tokio::test(start_paused = true)]
async fn a_slow_server_is_announced_once_and_in_plain_words() {
    let (ai, heard) = launch(
        "launch-reporter-slow",
        ProviderConfig::custom("big-model"),
        Server::new(Duration::from_secs(30), 32_768, None),
    )
    .await;

    assert_eq!(heard.len(), 1, "{heard:?}");
    let LaunchEvent::Waiting {
        provider,
        model,
        text,
    } = &heard[0]
    else {
        panic!("a wait is what there is to say: {heard:?}");
    };
    assert_eq!((provider.as_str(), model.as_str()), ("mine", "big-model"));
    assert!(
        text.starts_with("Waiting for the provider's server"),
        "{text}"
    );
    assert!(text.contains("big-model"), "{text}");
    assert_eq!(text.trim_end(), text);
    assert!(!text.contains('\n'), "one line to print: {text:?}");
    // The answer was still waited for.
    assert_eq!(
        ai.context_window_for("mine").unwrap().config().max_tokens,
        32_768
    );
    assert!(ai.launch_notices("mine").is_empty());
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_quick_server_is_not_announced_and_its_notices_are_handed_over() {
    let (ai, heard) = launch(
        "launch-reporter-notice",
        ProviderConfig::custom("model"),
        Server::new(
            Duration::ZERO,
            8_192,
            Some("The model could not be loaded with 16384 tokens, so 8192 are in use."),
        ),
    )
    .await;

    assert_eq!(waits(&heard), 0, "{heard:?}");
    let small = ai
        .small_window_notice("mine")
        .expect("8192 tokens is a small window");
    // What the server's settlement said, then what the size means.
    assert_eq!(
        notices(&heard),
        [
            "The model could not be loaded with 16384 tokens, so 8192 are in use.".to_string(),
            small,
        ]
    );
    assert_eq!(ai.launch_notices("mine"), notices(&heard));
    assert!(ai.launch_notices("another").is_empty());
    ai.shutdown().await.unwrap();
}

/// A server whose answer the test lets through when it chooses.
#[derive(Debug)]
struct Gated {
    open: tokio::sync::Semaphore,
    settled: tokio::sync::Notify,
    named: Mutex<Vec<Option<usize>>>,
}

#[async_trait]
impl LLMClient for Gated {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        self.named.lock().unwrap().push(request.context_window);
        Ok(LLMClientResponse::new("ok", StopReason::EndTurn))
    }

    async fn settle_window(
        &self,
        _wanted: Option<usize>,
    ) -> Result<Option<WindowSettlement>, LLMError> {
        let _open = self.open.acquire().await.unwrap();
        self.settled.notify_one();
        Ok(Some(WindowSettlement::per_request(16_384)))
    }

    fn provider_name(&self) -> &'static str {
        "gated"
    }
}

#[tokio::test]
async fn a_server_that_settles_a_window_too_late_is_told_the_one_the_session_starts_with() {
    use acton_ai::llm::DescribeModel;

    // An Ollama provider names the window on each request, so its server
    // loads the model with whatever the request says.
    let client = Arc::new(Gated {
        open: tokio::sync::Semaphore::new(0),
        settled: tokio::sync::Notify::new(),
        named: Mutex::new(Vec::new()),
    });
    let heard = Arc::new(Mutex::new(Vec::new()));
    let hearing = heard.clone();
    let ai = ActonAI::builder()
        .app_name("launch-reporter-unsettled")
        .provider_client("mine", ProviderConfig::ollama("model"), client.clone())
        .launch_reporter(move |event| hearing.lock().unwrap().push(event))
        // The server holds its answer until the test opens the gate, so
        // the launch stops waiting however short the wait is.
        .model_wait(Duration::from_millis(50))
        .launch()
        .await
        .expect("a launch goes on without the server's answer");

    let window = ai.context_window_for("mine").unwrap().config().max_tokens;
    let said = notices(&heard.lock().unwrap());
    assert!(
        said.iter()
            .any(|text| text.contains("did not settle")
                && text.contains(&format!("{window} tokens"))),
        "the size in use is named: {said:?}"
    );
    assert_eq!(ai.launch_notices("mine"), said);

    // The server's 16,384 arrives now. A second question is answered by
    // the handler that takes a settlement, after the late one in the
    // provider's mailbox, so both have been taken when the answer is here.
    client.open.add_permits(2);
    client.settled.notified().await;
    ai.provider_handle()
        .ask(DescribeModel::default())
        .await
        .expect("the provider answers");

    ai.prompt("hi").collect().await.unwrap();
    ai.shutdown().await.unwrap();
    assert_ne!(window, 16_384);
    assert_eq!(
        *client.named.lock().unwrap(),
        [Some(window)],
        "the model is asked for the window the history is trimmed to"
    );
}
