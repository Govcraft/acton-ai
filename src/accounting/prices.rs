//! Which prices a runtime counts with, and which of them follow the
//! configuration while it runs.
//!
//! A price that the program gave its provider stays. Every other one is
//! the configuration's, from `[providers.NAME.pricing]`, and is replaced
//! when the configuration is.

use crate::accounting::PricingTable;
use crate::config::ActonAIConfig;

/// Of the prices a runtime starts with, those of `providers` that are not
/// what the configuration says: the program's own.
pub(crate) fn of_program<'a>(
    started_with: &PricingTable,
    config: &ActonAIConfig,
    providers: impl IntoIterator<Item = &'a String>,
) -> PricingTable {
    let configured = with_config(&PricingTable::new(), config);
    let mut own = PricingTable::new();
    for name in providers {
        if let Some(price) = started_with
            .get(name)
            .filter(|price| configured.get(name) != Some(price))
        {
            own.insert(name.clone(), *price);
        }
    }
    own
}

/// The prices in force under `config`: the program's own, and the
/// configuration's for every other provider.
pub(crate) fn with_config(own: &PricingTable, config: &ActonAIConfig) -> PricingTable {
    let mut prices = own.clone();
    for (name, provider) in &config.providers {
        if let Some(pricing) = provider
            .pricing
            .as_ref()
            .filter(|_| own.get(name).is_none())
        {
            prices.insert(name.clone(), pricing.to_model_pricing());
        }
    }
    prices
}

/// The prices in force once the configuration says `after`, where they are
/// `now` until then.
///
/// A provider that `after` does not name keeps the price it has: it goes on
/// running, and what it spends goes on being counted.
pub(crate) fn following(
    own: &PricingTable,
    now: &PricingTable,
    after: &ActonAIConfig,
) -> PricingTable {
    let mut prices = now.clone();
    let configured = with_config(own, after);
    for name in after.providers.keys() {
        match configured.get(name) {
            Some(price) => prices.insert(name.clone(), *price),
            None => {
                prices.remove(name);
            }
        }
    }
    prices
}

/// The providers whose price is another one under `after`, by name.
pub(crate) fn moved(
    own: &PricingTable,
    before: &ActonAIConfig,
    after: &ActonAIConfig,
) -> Vec<String> {
    let (was, is) = (with_config(own, before), with_config(own, after));
    let mut names: Vec<String> = after
        .providers
        .keys()
        .filter(|name| was.get(name) != is.get(name))
        .cloned()
        .collect();
    names.sort_unstable();
    names
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accounting::ModelPricing;

    fn config(price: &str) -> ActonAIConfig {
        crate::config::from_str(&format!(
            "[providers.one]\ntype = \"ollama\"\nmodel = \"m\"\n{price}\n\
             [providers.two]\ntype = \"ollama\"\nmodel = \"m\"\n"
        ))
        .expect("it parses")
    }

    fn priced(input: f64) -> ActonAIConfig {
        config(&format!(
            "pricing = {{ input_per_mtok = {input:?}, output_per_mtok = 0.0 }}"
        ))
    }

    #[test]
    fn a_price_the_program_gave_stays_and_the_rest_follow() {
        let names = ["one".to_string(), "two".to_string()];
        let mut start = with_config(&PricingTable::new(), &priced(3.0));
        let given = ModelPricing::from_dollars_per_mtok(9.0, 9.0);
        start.insert("two", given);

        let own = of_program(&start, &priced(3.0), &names);
        assert_eq!((own.get("one"), own.get("two")), (None, Some(&given)));

        assert_eq!(moved(&own, &priced(3.0), &priced(4.0)), ["one"]);
        assert_eq!(moved(&own, &config(""), &priced(4.0)), ["one"]);
        assert!(moved(&own, &priced(3.0), &priced(3.0)).is_empty());
        let now = with_config(&own, &priced(4.0));
        assert_eq!(
            now.get("one"),
            Some(&ModelPricing::from_dollars_per_mtok(4.0, 0.0))
        );
        assert_eq!(now.get("two"), Some(&given));
        assert!(with_config(&own, &config("")).get("one").is_none());

        // One that the configuration does not name keeps the price it has.
        let mut counted = start.clone();
        counted.insert("elsewhere", given);
        let now = following(&own, &counted, &priced(4.0));
        assert_eq!(now.get("elsewhere"), Some(&given));
        assert_eq!(now.get("two"), Some(&given));
        assert_eq!(
            now.get("one"),
            Some(&ModelPricing::from_dollars_per_mtok(4.0, 0.0))
        );
        let now = following(&own, &counted, &config(""));
        assert!(now.get("one").is_none());
        let named_nowhere = ActonAIConfig::default();
        assert!(moved(&own, &priced(3.0), &named_nowhere).is_empty());
        assert_eq!(
            following(&own, &counted, &named_nowhere).get("one"),
            counted.get("one")
        );

        // Over the configuration's own price, the program's still stands.
        start.insert("one", given);
        let own = of_program(&start, &priced(3.0), &names);
        assert!(moved(&own, &priced(3.0), &priced(4.0)).is_empty());
        assert_eq!(with_config(&own, &priced(4.0)).get("one"), Some(&given));
    }
}
