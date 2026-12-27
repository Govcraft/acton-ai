//! Per-invocation model settings common to chat and jobs.
use crate::config::ActonAIConfig;
use crate::llm::{ExtraBody, ReasoningEffort, SamplingParams};
use serde::de::value::{Error, StrDeserializer};
use serde::Deserialize;

/// Command-line settings that override the job and provider for this invocation.
#[derive(Debug, Default, clap::Args)]
#[group(skip)]
pub struct SamplingArgs {
    /// Maximum tokens to generate per model call.
    #[arg(long)]
    pub max_tokens: Option<u32>,

    /// Sampling temperature.
    #[arg(long, value_parser = finite_number, allow_negative_numbers = true)]
    pub temperature: Option<f64>,

    /// Limit sampling to the K most likely tokens on supporting endpoints.
    #[arg(long)]
    pub top_k: Option<u32>,

    /// Nucleus sampling threshold.
    #[arg(long, value_parser = finite_number, allow_negative_numbers = true)]
    pub top_p: Option<f64>,

    /// Frequency penalty on compatible endpoints.
    #[arg(long, value_parser = finite_number, allow_negative_numbers = true)]
    pub frequency_penalty: Option<f64>,

    /// Presence penalty on compatible endpoints.
    #[arg(long, value_parser = finite_number, allow_negative_numbers = true)]
    pub presence_penalty: Option<f64>,

    /// Sampling seed for reproducible attempts on supporting endpoints.
    #[arg(long)]
    pub seed: Option<u64>,

    /// Stop sequence, repeatable. Replaces the configured list.
    #[arg(long = "stop-sequence", value_name = "TEXT")]
    pub stop_sequences: Option<Vec<String>>,

    /// How much the model reasons: none, minimal, low, medium, high, xhigh or max. Each model
    /// takes some of these.
    #[arg(long, value_parser = parse_effort)]
    pub reasoning_effort: Option<ReasoningEffort>,
}

fn finite_number(raw: &str) -> Result<f64, &'static str> {
    raw.parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
        .ok_or("expected a finite number")
}

fn parse_effort(raw: &str) -> Result<ReasoningEffort, Error> {
    ReasoningEffort::deserialize(StrDeserializer::new(raw))
}

impl SamplingArgs {
    pub(super) fn params(&self, fields: Option<&ExtraBody>) -> SamplingParams {
        SamplingParams {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            frequency_penalty: self.frequency_penalty,
            presence_penalty: self.presence_penalty,
            seed: self.seed,
            stop_sequences: self.stop_sequences.clone(),
            reasoning_effort: self.reasoning_effort,
            extra_body: fields.cloned().unwrap_or_default(),
            ..SamplingParams::default()
        }
    }
}

/// A completion limit is captured when the HTTP client and context reserve
/// are built. Override only this invocation's selected endpoint and its
/// direct failovers, leaving context window sizes and other endpoints alone.
pub(super) fn apply_completion_limit(
    config: &mut ActonAIConfig,
    provider: Option<&str>,
    limit: Option<u32>,
) {
    let Some(limit) = limit else { return };
    let Some(name) = provider
        .or_else(|| config.effective_default())
        .map(str::to_owned)
    else {
        // Launch reports ambiguous defaults and unknown provider names.
        return;
    };
    let Some(selected) = config.providers.get_mut(&name) else {
        return;
    };
    selected.max_tokens = Some(limit);
    for name in selected.failover.clone() {
        if let Some(backup) = config.providers.get_mut(&name) {
            backup.max_tokens = Some(limit);
        }
    }
}
