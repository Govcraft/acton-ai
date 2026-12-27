//! Asking a provider actor what its model can take.

use acton_llm::{ModelLimits, ReasoningEffort, ThinkingDefault};
use acton_reactive::prelude::*;

/// Asks a provider actor to settle how much its model takes.
///
/// The provider owns the client, so it is the one that can ask the server.
/// The question goes out on the provider's task tracker rather than in the
/// handler, so a slow server delays this answer and nothing else in the
/// provider's mailbox.
///
/// For most servers this only reads what the server says. A server that
/// takes the window on each request, as Ollama's own API does, is asked for
/// one here: the model is loaded with it, and the provider names the window
/// that was settled on every request it sends from then on.
///
/// A runtime asks once, when it starts.
///
/// ```rust,ignore
/// let described = provider.ask(DescribeModel::default()).await?;
/// ```
#[acton_message]
#[derive(Default, PartialEq, Eq)]
pub struct DescribeModel {
    /// The context window the user set for this provider, when they set one.
    ///
    /// A server that takes the window on each request is asked for exactly
    /// this, and the answer carries a [`refusal`](ModelDescription::refusal)
    /// when the model cannot have it.
    pub wanted: Option<usize>,
}

impl DescribeModel {
    /// Asks with the window the user set.
    #[must_use]
    pub const fn wanting(tokens: Option<usize>) -> Self {
        Self { wanted: tokens }
    }
}

impl Request for DescribeModel {
    type Response = ModelDescription;
}

/// Asks a provider what its model does when a request names no reasoning
/// effort, where its server says so only when it is asked for that alone.
///
/// The question runs beside the provider's requests, and what is found is
/// kept, so a server is asked once. The answer goes to the return address.
#[acton_message]
pub(crate) struct AskThinking {
    /// The provider's name, which comes back with the answer.
    pub(crate) name: String,
}

/// A provider's answer to [`AskThinking`]. `None` when its server did not
/// say, and may when it is asked later: one that is still loading its model
/// answers nothing.
#[acton_message]
pub(crate) struct ThinkingLearned {
    pub(crate) name: String,
    pub(crate) thinking: Option<ThinkingDefault>,
}

/// A provider's answer to [`DescribeModel`].
#[acton_message]
#[derive(Default, PartialEq, Eq)]
pub struct ModelDescription {
    /// What the server says about the provider's model, when it says.
    pub limits: Option<ModelLimits>,
    /// The same for the provider's fallback model, when it has one.
    pub fallback_limits: Option<ModelLimits>,
    /// The reasoning levels the server says the model takes. `None` when it
    /// does not say.
    pub reasoning_efforts: Option<Vec<ReasoningEffort>>,
    /// What the server says the model does when a request names no reasoning
    /// effort. `None` when it does not say.
    pub thinking: Option<ThinkingDefault>,
    /// The reasoning levels of the fallback model, when the server says.
    pub fallback_reasoning_efforts: Option<Vec<ReasoningEffort>>,
    /// What the person running the model should know about the window that
    /// was settled: that a smaller one was loaded because the larger did not
    /// fit, for one.
    pub notices: Vec<String>,
    /// Why the model cannot have the window that was
    /// [`wanted`](DescribeModel::wanted), or why its server cannot be used
    /// as configured. A runtime does not start with one.
    pub refusal: Option<String>,
}

/// Gives a provider the reasoning effort and temperature its
/// configuration now names, for every request it sends from here on that
/// names none of its own.
#[acton_message]
pub(crate) struct TakeSampling {
    pub(crate) temperature: Option<f64>,
    pub(crate) reasoning_effort: Option<ReasoningEffort>,
}

/// Tells a provider which context window the runtime sizes the history by,
/// when the provider's answer to [`DescribeModel`] did not come in time.
///
/// The runtime has to start with some size, and the provider's server may
/// still be loading the model with another. Two sizes would leave the
/// history trimmed to one while the model holds the other, and a server cuts
/// what does not fit without saying so. So the provider names this size on
/// every request from here on, and what its late answer settles is not
/// used. A server that takes the window on each request then loads the
/// model with this one.
#[acton_message]
#[derive(PartialEq, Eq)]
pub struct HoldWindow {
    /// The size the runtime trims the history to.
    pub tokens: usize,
}
