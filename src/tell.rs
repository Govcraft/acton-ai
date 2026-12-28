//! Telling an actor something that only matters while it runs.

use acton_reactive::prelude::*;

/// Sends `message` to `actor`, unless `actor` has stopped.
///
/// An actor's tasks report to its mailbox, and a runtime that shuts down can
/// close that mailbox first. Nothing is lost then: whoever would have acted on
/// the report is gone. A plain `send` logs "Message delivery failed" as an
/// error all the same, on a run that ended as it should.
///
/// Not for a message whose loss somebody has to know about: use `try_send`
/// for that, and read its answer.
pub(crate) async fn while_running(actor: &ActorHandle, message: impl ActonMessage + 'static) {
    let to = actor.create_envelope(Some(actor.reply_address()));
    if to.try_send(message).await.is_err() {
        tracing::debug!(actor = %actor.id(), "it had stopped before it could be told");
    }
}

/// Sends `message` to `actor` in a moment, unless `actor` has stopped by then.
///
/// For a `Drop`, which cannot wait and can run on a thread outside the
/// runtime.
pub(crate) fn soon_while_running(actor: &ActorHandle, message: impl ActonMessage + 'static) {
    let actor = actor.clone();
    // Not awaited: the task runs whether or not its handle is kept.
    drop(runtime::spawn(async move {
        while_running(&actor, message).await;
    }));
}
