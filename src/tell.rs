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

/// Answers whoever asked, unless they have stopped listening.
///
/// For an answer that its asker may not wait for. Somebody can give up on a
/// question, and what a closing chat sends without waiting is answered to the
/// very actor it was sent to, which by then may have stopped with the runtime.
///
/// Whoever does listen gets the answer: with a full mailbox `try_send` waits
/// for room, as `send` does. It fails only when the mailbox is closed, or when
/// the runtime called the send off. The second is logged as `send` logs it.
pub(crate) async fn the_asker(asker: &OutboundEnvelope, answer: impl ActonMessage + 'static) {
    match asker.try_send(answer).await.map_err(AskError::from) {
        Ok(()) => {}
        Err(AskError::Undeliverable) => {
            tracing::debug!("whoever asked had stopped listening before the answer");
        }
        Err(error) => tracing::error!(%error, "an answer was not delivered"),
    }
}

/// [`the_asker`], for a handler of `actor`, which goes on without waiting.
///
/// What was sent to `actor` with a plain `send` is answered to `actor` itself.
/// A handler that waited for room in its own full mailbox would wait for good,
/// since nothing is taken out of it meanwhile.
pub(crate) fn the_asker_meanwhile(
    actor: &ActorHandle,
    asker: OutboundEnvelope,
    answer: impl ActonMessage + 'static,
) {
    // Ends with the actor at the latest: that closes the mailbox waited for.
    actor
        .tracker()
        .spawn(async move { the_asker(&asker, answer).await });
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::ActorHost;
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::sync::{mpsc, Semaphore};

    #[acton_message]
    struct Answer(usize);

    #[acton_actor]
    struct Asker;

    /// An asker that takes in an answer whenever `takes` lets it, and has
    /// room for one more meanwhile.
    async fn slow(
        app: &mut ActorRuntime,
        takes: &Arc<Semaphore>,
    ) -> (ActorHandle, mpsc::UnboundedReceiver<usize>) {
        let (heard, hears) = mpsc::unbounded_channel();
        let config = ActorConfig::new_with_name("asker").expect("a name");
        let config = config.with_inbox_capacity(1);
        let mut asker = app.new_actor_with_config::<Asker>(config);
        let takes = Arc::clone(takes);
        asker.mutate_on::<Answer>(move |_, ctx| {
            let (number, heard, takes) = (ctx.message().0, heard.clone(), Arc::clone(&takes));
            Reply::pending(async move {
                takes.acquire().await.expect("it stays open").forget();
                let _ = heard.send(number);
            })
        });
        (asker.start().await, hears)
    }

    #[tokio::test]
    async fn an_asker_with_a_full_mailbox_still_gets_its_answer() {
        const ALL: usize = 6;
        let (_host, mut app) = ActorHost::launch().await.expect("up");
        let takes = Arc::new(Semaphore::new(0));
        let (asker, mut hears) = slow(&mut app, &takes).await;
        let to = asker.create_envelope(Some(asker.reply_address()));
        let answering = tokio::spawn(async move {
            for number in 0..ALL {
                the_asker(&to, Answer(number)).await;
            }
        });
        // It has no room for so many, so whoever answers has to wait.
        let early = tokio::time::timeout(Duration::from_millis(200), async {
            while !answering.is_finished() {
                tokio::task::yield_now().await;
            }
        });
        assert!(early.await.is_err(), "nothing was waited for");

        takes.add_permits(ALL);
        answering.await.expect("all is answered");
        for number in 0..ALL {
            assert_eq!(hears.recv().await, Some(number));
        }
        app.shutdown_all().await.expect("a clean shutdown");
    }

    #[acton_message]
    struct Question(usize);

    /// What a plain `send` asks is answered to the actor that was asked.
    #[tokio::test]
    async fn an_actor_with_a_full_mailbox_can_answer_itself() {
        const ALL: usize = 6;
        let (_host, mut app) = ActorHost::launch().await.expect("up");
        let (heard, mut hears) = mpsc::unbounded_channel();
        let config = ActorConfig::new_with_name("asked").expect("a name");
        let config = config.with_inbox_capacity(1);
        let mut asked = app.new_actor_with_config::<Asker>(config);
        asked.mutate_on::<Question>(|actor, ctx| {
            let (me, reply) = (actor.handle().clone(), ctx.reply_envelope());
            let answer = Answer(ctx.message().0);
            Reply::pending(async move { the_asker_meanwhile(&me, reply, answer) })
        });
        asked.mutate_on_sync::<Answer>(move |_, ctx| {
            let _ = heard.send(ctx.message().0);
        });
        let asked = asked.start().await;
        let all = async {
            // At once, so that some wait for room while one is handled.
            futures::future::join_all((0..ALL).map(|n| asked.send(Question(n)))).await;
            let mut answered = Vec::new();
            while answered.len() < ALL {
                answered.extend(hears.recv().await);
            }
            answered.sort_unstable();
            answered
        };
        let all = tokio::time::timeout(Duration::from_secs(20), all).await;
        assert_eq!(all.expect("it waits for itself"), [0, 1, 2, 3, 4, 5]);
        app.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn an_asker_that_has_stopped_is_not_waited_for() {
        let (_host, mut app) = ActorHost::launch().await.expect("up");
        let (asker, mut hears) = slow(&mut app, &Arc::new(Semaphore::new(0))).await;
        let to = asker.create_envelope(Some(asker.reply_address()));
        asker.stop().await.expect("it stops");
        the_asker(&to, Answer(1)).await;
        assert_eq!(hears.recv().await, None);
        app.shutdown_all().await.expect("a clean shutdown");
    }
}
