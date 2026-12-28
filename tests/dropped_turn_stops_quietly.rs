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

/// What was logged, without what is the framework's.
///
/// On a machine under heavy load, acton-reactive itself can find a mailbox
/// closed in a shutdown: a child that has stopped tells its parent, or a
/// parent tells a child to stop. The first is seen by its sender, the actor
/// that holds the turns. The second names the turn, as the fault this test is
/// about does, but came once in some 2,400 turns under load. Without load,
/// neither came at all.
fn unexpected(errors: &Errors) -> Vec<String> {
    let (turns, mut others): (Vec<_>, Vec<_>) = errors
        .seen()
        .into_iter()
        .filter(|error| !error.contains("component:turns_") || error.contains("/turn-"))
        .partition(|error| error.contains("/turn-"));
    if turns.len() > 1 {
        others.extend(turns);
    }
    others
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
