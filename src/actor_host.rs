//! Runs the actors beside the application's Tokio runtime.
//!
//! Acton schedules actors on workers of its own, while the HTTP clients, the
//! database, MCP servers and child processes all need Tokio. An [`ActorHost`]
//! starts workers that can use the caller's Tokio runtime, so an application
//! keeps its `#[tokio::main]` and never has to know that there are two.

use crate::error::ActonAIError;
use acton_reactive::prelude::*;
use acton_tokio::TokioContext;

/// Owns the threads the actors run on.
///
/// Dropping it stops them, and cancels whatever they were still doing. Shut
/// the actors down first.
pub struct ActorHost {
    runtime: runtime::Runtime,
}

impl std::fmt::Debug for ActorHost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ActorHost").finish_non_exhaustive()
    }
}

impl ActorHost {
    /// Starts the workers and an actor system on them.
    ///
    /// [`ActonAI`](crate::facade::ActonAI) does this for itself. Call it when
    /// spawning this crate's actors by hand: a provider, a memory store or a
    /// tool started with a bare `ActonApp::launch_async()` has no Tokio
    /// runtime to reach the network with. Keep the host for as long as the
    /// actors are in use.
    ///
    /// # Errors
    ///
    /// Fails when called outside a Tokio runtime, or when the workers cannot
    /// be started.
    ///
    /// # Example
    ///
    /// ```rust
    /// use acton_ai::prelude::*;
    ///
    /// #[tokio::main]
    /// async fn main() -> Result<(), Box<dyn std::error::Error>> {
    ///     let (_host, mut app) = ActorHost::launch().await?;
    ///     let config = ProviderConfig::ollama("qwen2.5:7b");
    ///     let provider = LLMProvider::spawn(&mut app, "default", config).await;
    ///     assert!(matches!(
    ///         provider.ask(CheckHealth).await?,
    ///         ProviderHealth::Closed { .. }
    ///     ));
    ///     app.shutdown_all().await?;
    ///     Ok(())
    /// }
    /// ```
    pub async fn launch() -> Result<(Self, ActorRuntime), ActonAIError> {
        let io = tokio::runtime::Handle::try_current().map_err(|_| {
            ActonAIError::launch_failed("the actors need a Tokio runtime to reach the network")
        })?;
        let runtime = runtime::Builder::new_multi_thread()
            .thread_context(TokioContext::new(io))
            .build()
            .map_err(|error| {
                ActonAIError::launch_failed(format!("could not start the actor threads: {error}"))
            })?;
        // On a worker, because the actor system belongs to whichever runtime
        // it is launched from.
        let actors = runtime
            .spawn(ActonApp::launch_async())
            .await
            .map_err(|error| {
                ActonAIError::launch_failed(format!("could not start the actor system: {error}"))
            })?;
        Ok((Self { runtime }, actors))
    }

    /// The workers, for running other work next to the actors.
    #[must_use]
    pub const fn runtime(&self) -> &runtime::Runtime {
        &self.runtime
    }
}
