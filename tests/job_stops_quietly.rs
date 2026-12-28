//! A job that ends as it should logs no error.
//!
//! A file of its own, because the job's actors run on other threads than the
//! test, so what they log is only seen by a logger for the whole process.

mod logged_errors;
mod mock_llm;

use std::sync::Arc;
use std::time::Duration;

use acton_ai::job::{Job, JobEnding, JobFinished, JobInput, JobSetup, RunJob};
use acton_ai::prelude::*;
use logged_errors::Errors;
use mock_llm::{provider_toml, MockServer, Round};
use serde_json::json;
use tokio::sync::{mpsc, Notify};
use tracing_subscriber::layer::SubscriberExt;

const LIMIT: Duration = Duration::from_secs(20);

/// Hears how a run ended.
#[acton_actor]
struct Hears;

async fn front_end(
    app: &mut ActorRuntime,
    tells: mpsc::UnboundedSender<JobFinished>,
) -> ActorHandle {
    let mut hears = app.new_actor::<Hears>();
    hears.mutate_on_sync::<JobFinished>(move |_, ctx| {
        let _ = tells.send(ctx.message().clone());
    });
    hears.start().await
}

/// The actor that holds a job's runs told its supervisor that it had stopped,
/// and the supervisor's mailbox was closed by then. The job had ended as it
/// should, and still logged "Message delivery failed" as an error.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_job_that_ends_leaves_no_failed_delivery() {
    let errors = Errors::default();
    tracing::subscriber::set_global_default(tracing_subscriber::registry().with(errors.clone()))
        .expect("the only logger of this process");
    let folder = tempfile::tempdir().expect("a folder");
    let none = Vec::<String>::new();
    let start = |server: &MockServer, tools: &str| {
        let provider = provider_toml("local", server, "mock-model");
        let toml = format!(
            "{provider}\n[sandbox]\nenabled = false\n[jobs.do]\nsystem_prompt = \"Do it.\"\n{tools}"
        );
        let config = acton_ai::config::from_str(&toml).expect("a configuration");
        JobSetup::new(config, "do", folder.path())
    };

    for _ in 0..20 {
        let server = MockServer::start(vec![Round::text("Done.")]).await;
        let job = Job::start(start(&server, "")).await.expect("it starts");
        let done = job.run(JobInput::text("Go.")).await.expect("it runs");
        assert!(matches!(done.ending, JobEnding::Answered(_)));
        job.shutdown(LIMIT).await.stopped.expect("it stops");
    }
    assert_eq!(errors.seen(), none, "after an answer");

    let mut app = ActonApp::launch_async().await;
    for _ in 0..20 {
        let server = MockServer::start(vec![Round::tool_call("call", "hang", json!({}))]).await;
        let under_way = Arc::new(Notify::new());
        let says = under_way.clone();
        let setup = start(&server, "tools = [\"hang\"]\n").building(move |builder| {
            let says = says.clone();
            let hang = ToolDefinition::new("hang", "For this test", json!({"type": "object"}));
            builder.with_tool(hang, move |_| {
                says.notify_one();
                std::future::pending()
            })
        });
        let job = Job::start(setup).await.expect("it starts");
        let (tells, mut told) = mpsc::unbounded_channel();
        let front_end = front_end(&mut app, tells).await;
        let runs = job.handle().expect("it is there");
        let run = RunJob::new(JobInput::text("Go."), &front_end);
        runs.ask(run)
            .await
            .expect("an answer")
            .result
            .expect("it is let out");
        under_way.notified().await;
        job.shutdown(LIMIT).await.stopped.expect("it stops");
        let done = told.recv().await.expect("its end");
        assert!(matches!(done.ending, JobEnding::Stopped), "{done:?}");
        front_end.stop().await.expect("it stops");
    }
    assert_eq!(errors.seen(), none, "stopped in the middle of a run");
    app.shutdown_all().await.expect("it stops");
}
