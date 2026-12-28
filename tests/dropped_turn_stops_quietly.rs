//! A turn whose caller leaves while the runtime shuts down logs no error.
//!
//! A file of its own, because the turn's actors run on other threads than the
//! test, so what they log is only seen by a logger for the whole process.

mod logged_errors;
mod mock_llm;

use logged_errors::Errors;
use mock_llm::{runtime_pointed_at, MockServer, Round};
use std::time::Duration;
use tracing_subscriber::layer::SubscriberExt;

/// The failed deliveries to a turn or a provider, by what they are logged
/// under: the reports this test is about.
///
/// On a busy machine acton-reactive itself can find a mailbox closed in a
/// shutdown, and logs that in the same words: a broadcast to a subscriber that
/// has stopped, a child that tells its parent it has stopped, a parent that
/// tells a child to stop. The last is logged under the turn too, so it is told
/// by the type of its message and let pass.
///
/// acton-reactive is quiet about all of these from its pull request 35 on.
/// Once acton-ai uses a release with that change, this exception goes. Try
/// then whether this can look for any failed delivery at all.
fn unexpected(errors: &Errors) -> Vec<String> {
    let mut seen = errors.seen();
    seen.retain(|error| {
        let is_about = ["/turn-", "component:llm_provider_"];
        is_about.iter().any(|part| error.contains(part)) && !is_told_to_stop_with_its_parent(error)
    });
    seen
}

/// Whether `error` is acton-reactive's own word to a child that its parent
/// stops.
fn is_told_to_stop_with_its_parent(error: &str) -> bool {
    error.contains(r#"message_type="acton_reactive::message::signal::CascadeTerminate""#)
}

/// An evaluation that reaches its spending cap lets go of the trial that is
/// running and ends the runtime. The turn's watcher then told the turn that
/// its caller had left, and could find the turn's mailbox closed. The run had
/// ended as it should, and still logged "Message delivery failed" as an error.
///
/// Whether it showed depended on which thread was first. Hence the number of
/// turns.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_turn_let_go_of_as_the_runtime_stops_leaves_no_failed_delivery() {
    let errors = Errors::default();
    tracing::subscriber::set_global_default(tracing_subscriber::registry().with(errors.clone()))
        .expect("the only logger of this process");

    for _ in 0..200 {
        let server = MockServer::start(vec![Round::text("Hello.")]).await;
        let ai = runtime_pointed_at(&server, "let-go-of").await;
        let asking = tokio::spawn({
            let ai = ai.clone();
            async move { ai.prompt("Hi.").collect().await.map(drop) }
        });
        while server.request_count() == 0 && !asking.is_finished() {
            tokio::time::sleep(Duration::from_micros(200)).await;
        }
        asking.abort();
        ai.shutdown().await.expect("the runtime shuts down");
    }
    assert_eq!(unexpected(&errors), Vec::<String>::new());
}
