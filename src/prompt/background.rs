//! Turns run on behalf of an actor.
//!
//! An actor that awaited a turn inside a handler would hear nothing else until
//! the turn was over: no cancel, no status request, no shutdown. It starts a
//! [`BackgroundTurn`] instead, and the turn's result arrives as one more
//! message.

use super::tool_call::panic_message;
use super::PromptBuilder;
use crate::error::ActonAIError;
use crate::stream::CollectedResponse;
use acton_reactive::prelude::*;
use futures::FutureExt;
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::time::Duration;
use tracing::Instrument;

/// Work an actor started and will hear back from.
///
/// Dropping it stops the work, along with whatever request or tool call the
/// turn was in the middle of. An actor that keeps it in its state therefore
/// never leaves a turn running behind it.
pub(crate) struct BackgroundTurn(runtime::task::JoinHandle<()>);

impl BackgroundTurn {
    /// Runs `work` off `owner`'s mailbox and sends `owner` the message it
    /// ends with.
    pub(crate) fn start<M: ActonMessage>(
        owner: &ActorHandle,
        work: impl Future<Output = M> + Send + 'static,
    ) -> Self {
        let recipient = owner.clone();
        let report = async move { recipient.send(work.await).await };
        Self(owner.tracker().spawn(report.in_current_span()))
    }

    /// Stops the work and waits until all of it has stopped, but no longer
    /// than `limit`. Returns whether it has.
    ///
    /// Dropping it only asks for that. What is being sent at that moment, on
    /// another thread, still goes to the owner. So one that is about to stop
    /// waits here, or the message finds nobody. Work that blocks its thread,
    /// as a program's own tool can, does not hear of it until it is done.
    /// That is what the limit is for.
    pub(crate) async fn all_over(work: Vec<Self>, limit: Duration) -> bool {
        for one in &work {
            one.0.abort();
        }
        let stopped = async {
            for mut one in work {
                let _ = (&mut one.0).await;
            }
        };
        runtime::time::timeout(limit, stopped).await.is_ok()
    }
}

impl Drop for BackgroundTurn {
    fn drop(&mut self) {
        self.0.abort();
    }
}

impl std::fmt::Debug for BackgroundTurn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BackgroundTurn")
    }
}

impl PromptBuilder {
    /// Runs the turn like [`collect`](Self::collect), with a panic in a tool
    /// or an approval hook reported as an error.
    ///
    /// For an actor, whose task has no caller for a panic to surface in.
    pub(crate) async fn collect_caught(self) -> Result<CollectedResponse, ActonAIError> {
        AssertUnwindSafe(self.collect())
            .catch_unwind()
            .await
            .unwrap_or_else(|payload| {
                let message = panic_message(&payload);
                Err(ActonAIError::prompt_failed(format!(
                    "the turn panicked: {message}"
                )))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::pin::pin;

    #[acton_message]
    struct Done;

    #[acton_actor]
    struct Owner;

    /// The work can be in the middle of sending when it is told to stop.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn it_is_over_only_when_nothing_of_it_runs() {
        let mut runtime = ActonApp::launch_async().await;
        let owner = runtime.new_actor::<Owner>().start().await;
        let (begins, begun) = tokio::sync::oneshot::channel();
        let (goes_on, waits) = std::sync::mpsc::channel::<()>();
        let turn = BackgroundTurn::start(&owner, async move {
            let _ = begins.send(());
            // As a thread that is not given a CPU for a while.
            let _ = waits.recv();
            Done
        });
        begun.await.expect("the work runs");

        let mut over = pin!(BackgroundTurn::all_over(
            vec![turn],
            Duration::from_secs(60)
        ));
        for _ in 0..100 {
            runtime::task::yield_now().await;
            assert!(over.as_mut().now_or_never().is_none(), "it runs still");
        }
        drop(goes_on);
        assert!(over.await);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }
}
