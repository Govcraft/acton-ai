//! Judging whether a change to the configuration loosens something.
//!
//! A change loosens when it takes away something that holds the model
//! back, or sends a conversation, a key or the start of a program
//! somewhere it did not go before. The runtime's configuration keeper
//! makes such a change for a person only once they have typed a word for
//! it, and for nobody else.
//!
//! What loosens is decided key by key: every row of
//! [`CLASSES`](crate::config::project_config::CLASSES) names the kind of
//! change that does, so a setting cannot be added without deciding. This
//! module compares a configuration before and after a change and reads
//! that table for each key the change touched.

use std::collections::BTreeSet;

use crate::config::list::{INPUT_PRICE, OUTPUT_PRICE};
use crate::config::loosening_words::{price_down, told, Words};
use crate::config::models::provider_of;
use crate::config::project_config::{is_section, looser_of, Looser};
use crate::config::ActonAIConfig;
use crate::providers::ProviderLocation;

/// A change that loosens something, as a person is told before they
/// confirm it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Loosens {
    /// The word a person types to go ahead.
    pub(crate) word: String,
    /// What the change means, a sentence for each thing it loosens.
    pub(crate) means: Vec<String>,
}

impl Loosens {
    /// What two judgments of one change found: against what this run
    /// holds, and against the file. What both found is said once, and what
    /// only one did says which that is.
    pub(crate) fn both(run: Option<Self>, file: Option<Self>) -> Option<Self> {
        let (run_says, file_says) = (
            run.as_ref().map_or(&[][..], |found| &found.means),
            file.as_ref().map_or(&[][..], |found| &found.means),
        );
        let only = |here: &[String], there: &[String], whose: &str| -> Vec<String> {
            here.iter()
                .map(|sentence| {
                    if there.contains(sentence) {
                        sentence.clone()
                    } else {
                        format!("Compared with {whose}, {}", lowered(sentence))
                    }
                })
                .collect()
        };
        let mut means = only(run_says, file_says, "this run");
        for sentence in only(file_says, run_says, "the file") {
            if !means.contains(&sentence) {
                means.push(sentence);
            }
        }
        let word = run.or(file)?.word;
        Some(Self { word, means })
    }
}

/// A sentence that goes on after a comma. All of them begin with an
/// ordinary word, never with a name.
fn lowered(sentence: &str) -> String {
    let mut letters = sentence.chars();
    letters.next().map_or_else(String::new, |first| {
        first.to_lowercase().chain(letters).collect()
    })
}

/// Compares the configuration written as `after` with the one written as
/// `before`, at the `keys` a change touched, and says what it loosens.
/// `None` when it loosens nothing. `capped` names the providers that a cap
/// in dollars counts which the program set, and which is in neither text.
pub(crate) fn of(
    before: &str,
    after: &str,
    keys: &[Vec<String>],
    capped: &BTreeSet<String>,
) -> Option<Loosens> {
    let was: toml::Table = before.parse().unwrap_or_default();
    let is: toml::Table = after.parse().unwrap_or_default();
    let mut found: Vec<(String, String)> = Vec::new();
    let mut sent = false;
    let mut cheaper = BTreeSet::new();
    for key in keys {
        // A section's own name is judged by the keys under it.
        if is_section(key) {
            continue;
        }
        let (old, new) = (at(&was, key), at(&is, key));
        if old == new {
            continue;
        }
        let words = Words::of(key);
        let last = key.last().cloned().unwrap_or_default();
        match looser_of(key) {
            Looser::Never => {}
            Looser::Sent => sent = true,
            // A price is four keys, and is told once.
            Looser::Cheaper => {
                cheaper.extend(provider_of(key).map(|(name, rest)| {
                    let table = key[..key.len() - rest.len()].to_vec();
                    (name, table)
                }));
            }
            Looser::Any => found.push((last, words.changed())),
            Looser::Given => {
                if new.is_some() {
                    found.push((last, words.changed()));
                }
            }
            Looser::Off => {
                if new.and_then(toml::Value::as_bool) == Some(false) {
                    found.push(("off".to_string(), words.changed()));
                }
            }
            Looser::On => {
                if new.and_then(toml::Value::as_bool) == Some(true) {
                    found.push(("on".to_string(), words.changed()));
                }
            }
            Looser::Raised => match (old.and_then(number), new.and_then(number)) {
                (Some(_), None) if new.is_none() => {
                    found.push(("none".to_string(), words.unlimited()));
                }
                (Some(old), Some(new)) if new > old => {
                    found.push((shown(new), words.raised(old, new)));
                }
                _ => {}
            },
            Looser::Grown => {
                let (had, has) = (list(old), list(new));
                let more: Vec<&String> = has.iter().filter(|one| !had.contains(one)).collect();
                if !more.is_empty() {
                    found.push((last, words.entries(&more)));
                }
            }
            Looser::Shrunk => {
                let (had, has) = (list(old), list(new));
                let fewer: Vec<&String> = had.iter().filter(|one| !has.contains(one)).collect();
                if !fewer.is_empty() {
                    found.push((last, words.entries(&fewer)));
                }
            }
            Looser::Approval => {
                let mode = |value: Option<&toml::Value>| {
                    value
                        .and_then(toml::Value::as_str)
                        .unwrap_or("ask")
                        .to_string()
                };
                let (old, new) = (mode(old), mode(new));
                if strictness(&new) > strictness(&old) {
                    let then = match new.as_str() {
                        "auto" => "tools run without asking you first",
                        _ => "a tool that was refused runs once you say yes",
                    };
                    let said = format!("Approval goes from {old} to {new}: {then}.");
                    found.push((new, said));
                }
            }
        }
    }
    if sent {
        found.extend(sent_elsewhere(before, after));
    }
    found.extend(cheaper.iter().filter_map(|(name, table)| {
        counts_for_less(&was, &is, name, table, capped.contains(name))
    }));
    let word = found.first()?.0.clone();
    Some(Loosens {
        word,
        means: found.into_iter().map(|(_, sentence)| sentence).collect(),
    })
}

/// Whether a cap in dollars counts what the provider `name` uses, whose
/// entry is `entry`: another name than its own for a further model.
pub(crate) fn capped_in_dollars(config: &toml::Table, name: &str, entry: &str) -> bool {
    let cap = |key: &[&str]| {
        let key: Vec<String> = key.iter().map(ToString::to_string).collect();
        at(config, &key).is_some()
    };
    cap(&["budget", "total_usd"])
        || cap(&["budget", "providers", name])
        || cap(&["budget", "providers", entry])
}

/// The word and the sentence for a provider, kept under `table`, whose
/// price goes down or is taken away while a cap in dollars counts what it uses.
fn counts_for_less(
    was: &toml::Table,
    is: &toml::Table,
    name: &str,
    table: &[String],
    capped: bool,
) -> Option<(String, String)> {
    let entry = table.get(1).map_or(name, String::as_str);
    if !(capped || capped_in_dollars(was, name, entry)) || at(is, table).is_none() {
        return None;
    }
    // Input that is cached has the price of input when it has none itself.
    let price = |config: &toml::Table| -> Option<[f64; 4]> {
        let of = |field: &str| {
            let own = ["pricing", field].map(String::from);
            at(config, &[table, &own].concat()).and_then(number)
        };
        let input = of(INPUT_PRICE)?;
        Some([
            input,
            of(OUTPUT_PRICE)?,
            of("cache_read_per_mtok").unwrap_or(input),
            of("cache_creation_per_mtok").unwrap_or(input),
        ])
    };
    let old = price(was)?;
    let new = price(is);
    if new.is_some_and(|new| new.iter().zip(&old).all(|(new, old)| new >= old)) {
        return None;
    }
    let both = |price: [f64; 4]| (price[0], price[1]);
    Some(price_down(name, both(old), new.map(both)))
}

/// How little an approval mode lets through: the higher, the more.
fn strictness(mode: &str) -> u8 {
    match mode {
        "deny" => 0,
        "auto" => 2,
        _ => 1,
    }
}

fn at<'a>(table: &'a toml::Table, key: &[String]) -> Option<&'a toml::Value> {
    let (field, parents) = key.split_last()?;
    let mut table = table;
    for parent in parents {
        table = table.get(parent)?.as_table()?;
    }
    table.get(field)
}

fn number(value: &toml::Value) -> Option<f64> {
    value
        .as_float()
        // A limit is far below where an integer stops fitting.
        .or_else(|| value.as_integer().map(|whole| whole as f64))
}

/// A number as a person would type it: `10`, not `10.0`.
fn shown(number: f64) -> String {
    if number.fract() == 0.0 {
        format!("{number:.0}")
    } else {
        number.to_string()
    }
}

fn list(value: Option<&toml::Value>) -> Vec<String> {
    match value {
        Some(toml::Value::Array(items)) => items
            .iter()
            .map(|item| item.as_str().map_or_else(|| item.to_string(), String::from))
            .collect(),
        Some(other) => vec![other.to_string()],
        None => Vec::new(),
    }
}

/// Where conversations go after the change that they did not go before,
/// beyond this machine and the person's own network: the default
/// provider, a provider whose address moved, a provider another fails
/// over to, and the provider of a job.
fn sent_elsewhere(before: &str, after: &str) -> Vec<(String, String)> {
    let (Ok(was), Ok(is)) = (
        crate::config::from_str(before),
        crate::config::from_str(after),
    ) else {
        // Where it is sent cannot be told, so it is for a person to say.
        return vec![(
            "send".to_string(),
            "Where conversations are sent changes.".to_string(),
        )];
    };
    let (was, is) = (was.expanded(), is.expanded());
    let mut found: Vec<(String, String)> = Vec::new();
    // The word is the name the person gave: a provider's, or the host
    // when it is the address itself that moved.
    let mut note = |word: &str, host: &str, what: String| {
        found.push((
            word.to_string(),
            format!("{what} to {host}, beyond this machine and your own network."),
        ));
    };

    let mut moved = Vec::new();
    for name in is.providers.keys() {
        // A provider that is new sends nothing until something names it.
        if !was.providers.contains_key(name) {
            continue;
        }
        if let Some(host) = hosted(&is, name) {
            if hosted(&was, name).as_ref() != Some(&host) {
                note(
                    &host,
                    &host,
                    format!("The provider {} sends its conversations", told(name)),
                );
                moved.push(name.clone());
            }
        }
    }
    let default = |config: &ActonAIConfig| {
        let name = config.effective_default()?.to_string();
        Some((hosted(config, &name)?, name))
    };
    if let Some((host, name)) = default(&is).filter(|(_, name)| !moved.contains(name)) {
        if default(&was).map(|(host, _)| host).as_ref() != Some(&host) {
            note(
                &name,
                &host,
                format!(
                    "Conversations go to {}, the default provider, which sends them",
                    told(&name)
                ),
            );
        }
    }
    for (name, provider) in &is.providers {
        let had = was.providers.get(name);
        for other in &provider.failover {
            let Some(host) = hosted(&is, other) else {
                continue;
            };
            let before = had
                .filter(|had| had.failover.contains(other))
                .and_then(|_| hosted(&was, other));
            if before.as_ref() != Some(&host) {
                note(
                    other,
                    &host,
                    format!(
                        "When {} fails, {} is asked, which sends the conversation",
                        told(name),
                        told(other)
                    ),
                );
            }
        }
    }
    for (name, job) in is.jobs.iter().flatten() {
        let Some(host) = job.provider.as_deref().and_then(|named| hosted(&is, named)) else {
            continue;
        };
        let before = was
            .jobs
            .as_ref()
            .and_then(|jobs| jobs.get(name))
            .and_then(|job| job.provider.as_deref())
            .and_then(|named| hosted(&was, named));
        if before.as_ref() != Some(&host) {
            let named = job.provider.as_deref().unwrap_or_default();
            note(
                named,
                &host,
                format!("The job {} sends what it is given", told(name)),
            );
        }
    }
    found
}

/// The host the provider `name` sends conversations to, when that is
/// beyond this machine and a private network.
fn hosted(config: &ActonAIConfig, name: &str) -> Option<String> {
    let provider = config.providers.get(name)?.to_provider_config();
    ProviderLocation::of(&provider)
        .hosted_host()
        .map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With no cap but those in the text.
    fn of(before: &str, after: &str, keys: &[Vec<String>]) -> Option<Loosens> {
        super::of(before, after, keys, &BTreeSet::new())
    }
    use crate::config::config_file::{edited, Edit};

    const FILE: &str = r#"
default_provider = "local"

[providers.local]
type = "openai-compatible"
model = "gemma"
base_url = "http://127.0.0.1:8080/v1"

[providers.claude]
type = "anthropic"
model = "claude-opus-5-6"
api_key_env = "ANTHROPIC_API_KEY"

[cli]
approval = "deny"

[budget]
total_usd = 5.0
allow_unpriced = true

[budget.provider_tokens]
local = 100000

[tool_policy]
deny = ["bash", "write_file"]

[mcp_servers.files]
command = "files-server"
inherit_env = ["PATH"]
"#;

    fn judged(edits: &[Edit]) -> Option<Loosens> {
        let after = edited(FILE, edits).expect("the change fits");
        let keys: Vec<Vec<String>> = edits.iter().map(|edit| edit.key.clone()).collect();
        of(FILE, &after, &keys)
    }

    fn word(edits: &[Edit]) -> Option<String> {
        judged(edits).map(|loosens| loosens.word)
    }

    #[test]
    fn an_approval_mode_loosens_when_it_asks_less_than_the_one_before() {
        assert_eq!(
            word(&[Edit::set(["cli", "approval"], "ask")]).as_deref(),
            Some("ask")
        );
        assert_eq!(
            word(&[Edit::set(["cli", "approval"], "auto")]).as_deref(),
            Some("auto")
        );
        // No mode at all asks in a chat, which is more than refusing.
        assert_eq!(
            word(&[Edit::remove(["cli", "approval"])]).as_deref(),
            Some("ask")
        );
        let strict = FILE.replace("approval = \"deny\"", "approval = \"auto\"");
        let asks = edited(&strict, &[Edit::set(["cli", "approval"], "ask")]).expect("fits");
        assert_eq!(of(&strict, &asks, &[key(["cli", "approval"])]), None);
    }

    /// A lower price empties a cap in dollars of its meaning, so it counts
    /// as loosening while there is one. A higher one, a first one and one
    /// that no such cap counts do not.
    #[test]
    fn a_price_loosens_when_it_goes_down_under_a_cap_in_dollars() {
        let priced = format!(
            "{FILE}\n[providers.local.pricing]\ninput_per_mtok = 3.0\noutput_per_mtok = 15.0\n"
        );
        let judged = |text: &str, edits: &[Edit]| {
            let after = edited(text, edits).expect("the change fits");
            let keys: Vec<Vec<String>> = edits.iter().map(|edit| edit.key.clone()).collect();
            of(text, &after, &keys)
        };
        let to = |field: &str, rate: f64| Edit::set(["providers", "local", "pricing", field], rate);

        let free = judged(
            &priced,
            &[to("input_per_mtok", 0.0), to("output_per_mtok", 0.0)],
        )
        .expect("it loosens");
        assert_eq!(free.word, "0/0");
        assert_eq!(free.means.len(), 1, "one price, said once: {free:?}");
        assert!(free.means[0].contains("from $3.00 in, $15.00 out"));
        // One amount up does not make up for the other going down.
        let mixed = [to("input_per_mtok", 9.0), to("output_per_mtok", 14.0)];
        assert_eq!(judged(&priced, &mixed).expect("it loosens").word, "9/14");
        // Cached input had the price of input until now.
        let cached = judged(&priced, &[to("cache_read_per_mtok", 0.3)]).expect("it loosens");
        assert!(cached.means[0].contains("cached input"), "{cached:?}");
        let none = judged(
            &priced,
            &[
                Edit::remove(["providers", "local", "pricing", "input_per_mtok"]),
                Edit::remove(["providers", "local", "pricing", "output_per_mtok"]),
            ],
        );
        assert_eq!(none.expect("it loosens").word, "none");

        assert_eq!(judged(&priced, &[to("input_per_mtok", 4.0)]), None);
        assert_eq!(judged(&priced, &[to("cache_read_per_mtok", 4.0)]), None);
        assert_eq!(
            judged(
                FILE,
                &[to("input_per_mtok", 0.0), to("output_per_mtok", 0.0)]
            ),
            None,
            "a first price"
        );
        let uncapped = priced.replace("total_usd = 5.0\n", "");
        assert_eq!(judged(&uncapped, &[to("input_per_mtok", 1.0)]), None);
        let elsewhere = uncapped.replace("[budget]\n", "[budget]\nproviders = { claude = 1.0 }\n");
        assert_eq!(judged(&elsewhere, &[to("input_per_mtok", 1.0)]), None);
        let here = elsewhere.replace("claude = 1.0", "local = 1.0");
        assert!(judged(&here, &[to("input_per_mtok", 1.0)]).is_some());
    }

    fn key<const N: usize>(parts: [&str; N]) -> Vec<String> {
        parts.iter().map(ToString::to_string).collect()
    }

    #[test]
    fn a_limit_loosens_when_it_is_raised_or_taken_away() {
        assert_eq!(
            word(&[Edit::set(["budget", "total_usd"], 10.0)]).as_deref(),
            Some("10")
        );
        assert_eq!(
            word(&[Edit::remove(["budget", "total_usd"])]).as_deref(),
            Some("none")
        );
        assert_eq!(word(&[Edit::set(["budget", "total_usd"], 2.5)]), None);
        // A token cap is a limit like one in dollars.
        assert_eq!(
            word(&[Edit::set(["budget", "provider_tokens", "local"], 200_000)]).as_deref(),
            Some("200000")
        );
        assert_eq!(
            word(&[Edit::remove(["budget", "provider_tokens", "local"])]).as_deref(),
            Some("none")
        );
        // A limit where there was none holds back more.
        assert_eq!(
            word(&[Edit::set(["budget", "provider_tokens", "claude"], 5_000)]),
            None
        );
        assert_eq!(
            word(&[Edit::set(["defaults", "max_tool_rounds"], 500)]),
            None
        );
    }

    #[test]
    fn the_sandbox_loosens_when_it_is_switched_off_or_reaches_further() {
        assert_eq!(
            word(&[Edit::set(["sandbox", "enabled"], false)]).as_deref(),
            Some("off")
        );
        assert_eq!(word(&[Edit::set(["sandbox", "enabled"], true)]), None);
        let wider = judged(&[Edit::set(
            ["sandbox", "paths", "read_write"],
            vec!["~/elsewhere"],
        )])
        .expect("it reaches further");
        assert_eq!(wider.word, "read_write");
        assert!(wider.means[0].ends_with(" ~/elsewhere."), "{wider:?}");
    }

    #[test]
    fn a_list_loosens_by_what_it_gains_or_loses() {
        // Fewer tools refused.
        assert_eq!(
            word(&[Edit::set(["tool_policy", "deny"], vec!["bash"])]).as_deref(),
            Some("deny")
        );
        assert_eq!(
            word(&[Edit::remove(["tool_policy", "deny"])]).as_deref(),
            Some("deny")
        );
        assert_eq!(
            word(&[Edit::set(
                ["tool_policy", "deny"],
                vec!["bash", "write_file", "edit_file"]
            )]),
            None
        );
        // More of the environment handed to a program.
        assert_eq!(
            word(&[Edit::set(
                ["mcp_servers", "files", "inherit_env"],
                vec!["PATH", "HOME"]
            )])
            .as_deref(),
            Some("inherit_env")
        );
        assert_eq!(
            word(&[Edit::set(
                ["mcp_servers", "files", "inherit_env"],
                Vec::<String>::new()
            )]),
            None
        );
    }

    #[test]
    fn a_program_that_is_started_or_an_address_that_moves_loosens() {
        assert_eq!(
            word(&[Edit::set(["mcp_servers", "files", "command"], "other")]).as_deref(),
            Some("command")
        );
        assert_eq!(
            word(&[Edit::set(["mcp_servers", "new", "command"], "anything")]).as_deref(),
            Some("command")
        );
        // Taking a server out starts nothing.
        let gone = edited(FILE, &[Edit::remove(["mcp_servers", "files"])]).expect("fits");
        let keys = [
            key(["mcp_servers", "files"]),
            key(["mcp_servers", "files", "command"]),
            key(["mcp_servers", "files", "inherit_env"]),
        ];
        assert_eq!(of(FILE, &gone, &keys), None);
        assert_eq!(
            word(&[Edit::set(
                ["web_search", "base_url"],
                "https://search.example/v1"
            )])
            .as_deref(),
            Some("base_url")
        );
    }

    #[test]
    fn a_conversation_sent_beyond_the_network_loosens() {
        let moved = judged(&[Edit::set(["default_provider"], "claude")]).expect("it leaves");
        assert_eq!(moved.word, "claude");
        assert!(moved.means[0].contains("api.anthropic.com"), "{moved:?}");
        assert!(
            moved.means[0].starts_with("Conversations go to claude,"),
            "{moved:?}"
        );

        let address = judged(&[Edit::set(
            ["providers", "local", "base_url"],
            "https://models.example/v1",
        )])
        .expect("it leaves");
        assert_eq!(address.word, "models.example");

        // Another address on this machine sends nothing away.
        assert_eq!(
            word(&[Edit::set(
                ["providers", "local", "base_url"],
                "http://127.0.0.1:9090/v1"
            )]),
            None
        );
        assert_eq!(
            word(&[Edit::set(
                ["providers", "local", "failover"],
                vec!["claude"]
            )])
            .as_deref(),
            Some("claude")
        );
        // A provider that was hosted already and is the default still.
        let hosted = FILE.replace(
            "default_provider = \"local\"",
            "default_provider = \"claude\"",
        );
        let same = edited(
            &hosted,
            &[Edit::set(["providers", "claude", "model"], "other")],
        )
        .expect("fits");
        assert_eq!(
            of(&hosted, &same, &[key(["providers", "claude", "model"])]),
            None
        );
    }

    #[test]
    fn what_only_the_run_or_only_the_file_shows_says_which() {
        let raised = |from: f64| {
            let before = FILE.replace("total_usd = 5.0", &format!("total_usd = {from:?}"));
            let after = edited(&before, &[Edit::set(["budget", "total_usd"], 10.0)]);
            of(
                &before,
                &after.expect("fits"),
                &[key(["budget", "total_usd"])],
            )
        };
        let means = |run, file| Loosens::both(run, file).map(|loosens| loosens.means);
        assert_eq!(
            means(raised(5.0), raised(5.0)),
            Some(vec![
                "The spend cap goes up from $5.00 to $10.00.".to_string()
            ])
        );
        assert_eq!(
            means(raised(5.0), raised(2.0)),
            Some(vec![
                "Compared with this run, the spend cap goes up from $5.00 to $10.00.".to_string(),
                "Compared with the file, the spend cap goes up from $2.00 to $10.00.".to_string(),
            ])
        );
        assert_eq!(
            means(raised(20.0), raised(2.0)),
            Some(vec![
                "Compared with the file, the spend cap goes up from $2.00 to $10.00.".to_string()
            ])
        );
        assert_eq!(means(None, None), None);
    }

    #[test]
    fn what_holds_nothing_back_loosens_nothing() {
        assert_eq!(
            word(&[
                Edit::set(["providers", "local", "temperature"], 0.2),
                Edit::set(["providers", "local", "model"], "another"),
                Edit::set(["context", "max_tokens"], 65_536),
            ]),
            None
        );
    }
}
