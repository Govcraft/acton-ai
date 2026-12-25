//! Asking a provider actor what its model can take.

use acton_llm::ModelLimits;
use acton_reactive::prelude::*;

/// Asks a provider actor what the server says its model can take.
///
/// The provider owns the client, so it is the one that can ask the server.
/// The question goes out on the provider's task tracker rather than in the
/// handler, so a slow server delays this answer and nothing else in the
/// provider's mailbox.
///
/// A runtime asks once, when it starts, and only for a provider whose
/// window it was not told and could not look up.
///
/// ```rust,ignore
/// let described = provider.ask(DescribeModel).await?;
/// ```
#[acton_message]
pub struct DescribeModel;

impl Request for DescribeModel {
    type Response = ModelDescription;
}

/// A provider's answer to [`DescribeModel`].
#[acton_message]
#[derive(PartialEq, Eq)]
pub struct ModelDescription {
    /// What the server says about the provider's model, when it says.
    pub limits: Option<ModelLimits>,
    /// The same for the provider's fallback model, when it has one.
    pub fallback_limits: Option<ModelLimits>,
}
