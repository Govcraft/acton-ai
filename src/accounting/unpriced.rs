//! Why a runtime with a cap in dollars does not start: some of its models
//! have no price, so the cap would not see what they cost.

use crate::config::written_key;
use crate::error::Advice;

/// A model that a cap in dollars cannot count, because it has no price.
///
/// See [`ActonAIErrorKind::PricesMissing`](crate::error::ActonAIErrorKind::PricesMissing).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct WithoutPrice {
    /// The provider, by the name it has in the runtime: `NAME/MODEL` for a
    /// further model of an entry.
    pub provider: String,
    /// The entry it belongs to, which is `provider` for any but a further
    /// model.
    pub service: String,
    /// The model it sends requests to.
    pub model: String,
}

impl WithoutPrice {
    /// The setting that holds this model's price, as the steps of its key
    /// in the configuration. [`written_key`] gives it as the file writes
    /// it.
    ///
    /// For a model on a ChatGPT plan it means nothing: a plan has no price.
    #[must_use]
    pub fn price_setting(&self) -> Vec<String> {
        crate::config::models::price_key(&self.service, &self.provider)
    }
}

fn named(models: &[WithoutPrice]) -> String {
    let names: Vec<String> = models
        .iter()
        .map(|model| format!("`{}`", model.provider))
        .collect();
    names.join(", ")
}

/// What is wrong, without what to do about it.
pub(crate) fn problem(unpriced: &[WithoutPrice], on_plan: &[WithoutPrice]) -> String {
    let mut said = String::from("a dollar budget is set");
    if !unpriced.is_empty() {
        said += &format!(
            ", but provider(s) {} have no pricing, so their spending would be invisible to the cap",
            named(unpriced)
        );
    }
    if !on_plan.is_empty() {
        said += &format!(
            ", {} provider(s) {} use a ChatGPT plan, which has no price, so their usage would be \
             invisible to the cap",
            if unpriced.is_empty() { "but" } else { "and" },
            named(on_plan)
        );
    }
    said
}

/// What to do about it, in the file and in code.
pub(crate) fn advice(unpriced: &[WithoutPrice], on_plan: &[WithoutPrice]) -> Advice {
    let mut in_file = Vec::new();
    let mut in_code = Vec::new();
    if !unpriced.is_empty() {
        let tables: Vec<String> = unpriced
            .iter()
            .map(|model| {
                format!(
                    "[{}]\ninput_per_mtok = ...\noutput_per_mtok = ...",
                    written_key(&model.price_setting())
                )
            })
            .collect();
        in_file.push(format!(
            "Add their prices to the configuration file:\n\n{}\n\nor cap them in tokens under \
             [budget.provider_tokens]",
            tables.join("\n\n")
        ));
        in_code.push(
            "Give each a price with ActonAIBuilder::pricing(name, \
             ModelPricing::from_dollars_per_mtok(..)), or cap it in tokens with \
             Budget::provider_tokens(name, tokens)",
        );
    }
    if !on_plan.is_empty() {
        in_file.push(
            "Cap what the providers on the ChatGPT plan use together in tokens, with a line under \
             [budget]:\n\nchatgpt_tokens = 2000000"
                .to_string(),
        );
        in_code.push(
            "Cap what the providers on the ChatGPT plan use together with \
             Budget::chatgpt_tokens(tokens)",
        );
    }
    Advice {
        in_file: Some(format!(
            "{}\n\nTo start without counting them, set `allow_unpriced = true` under [budget]",
            in_file.join("\n\n")
        )),
        in_code: Some(format!(
            "{}. To start without counting them, call Budget::allow_unpriced()",
            in_code.join(". ")
        )),
    }
}
