//! A chat that is closed before its runtime stops logs no error.
//!
//! A file of its own, because the chat's actors run on other threads than the
//! test, so what they log is only seen by a logger for the whole process.

mod logged_errors;
mod mock_llm;

use acton_ai::prelude::*;
use acton_ai::session::chat::{Submit, CLOSE_LIMIT};
use acton_ai::session::row::Question;
use acton_ai::session::sessions::{OpenSession, Sessions};
use acton_ai::shell::ShellOptions;
use logged_errors::Errors;
use mock_llm::{runtime_pointed_at, MockServer, Round};
use tracing_subscriber::layer::SubscriberExt;

/// The chat had closed, but the actors it was made of were still being
/// stopped. The word that they had could find a mailbox closed, and a chat
/// that had ended as it should logged "Message delivery failed" as an error.
///
/// Whether it showed depended on which thread was first. Hence the number of
/// chats.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_chat_closed_before_its_runtime_stops_leaves_no_failed_delivery() {
    let errors = Errors::default();
    tracing::subscriber::set_global_default(tracing_subscriber::registry().with(errors.clone()))
        .expect("the only logger of this process");

    for _ in 0..100 {
        let server = MockServer::start(vec![Round::text("Hello.")]).await;
        let ai = runtime_pointed_at(&server, "chat-stops-quietly").await;
        let sessions = Sessions::start(&ai).await;
        let conversation = ai.conversation().build().await;
        let session = OpenSession::new(&ai, &conversation)
            .with_commands(ShellOptions::new())
            .ask(&sessions)
            .await
            .expect("the session starts");
        let mut watch = session.watch();
        let chat = session.running().await.expect("it runs");
        let said = chat.ask(Submit::new(Question::new("Hi."))).await;
        assert_eq!(said.expect("it answers").refused, None);
        let answered = watch.wait_for(|view| view.turn.is_none() && view.rows.len() == 2);
        drop(answered.await.expect("the session is there"));

        session.close(CLOSE_LIMIT).await;
        ai.shutdown().await.expect("the runtime shuts down");
    }
    assert_eq!(errors.seen(), Vec::<String>::new());
}
