//! The setup a run was made with, as one id.
//!
//! An engineer who gets a different answer wants to know first whether the
//! same thing was asked the same way. A run's *setup* is everything that
//! decides that besides the input: the version of this program, where the
//! model is served and which one it is, the system prompt, the tools the
//! model is offered, the sampling settings, the limits and the safety
//! switches. This module reads those from a run record and names them with
//! one [`SetupId`], so two runs can be compared at a glance and a change
//! can be pointed out.
//!
//! The setup is read from the record and from nothing else: what was sent
//! is what counts, not what a config file meant. Credentials are no part
//! of it. Only fields named here are read, and a provider's key is not one
//! of them. A provider's address is read without the credentials an address
//! can carry.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::record::RunRecord;
use crate::types::SetupId;

/// The parts of a setup, in the order they are named to a person. Each is
/// compared on its own, so that a change can say what changed.
const PARTS: [&str; 8] = [
    "acton-ai",
    "provider",
    "model",
    "system prompt",
    "tools",
    "sampling",
    "limits",
    "safety",
];

/// How many characters of a part's digest are kept. They are only ever
/// compared with the same part of another setup.
const DIGEST: usize = 16;

/// The setup one provider answered with in a run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Setup {
    /// The setup's id: the same for the same parts.
    pub(crate) id: SetupId,
    /// The provider these parts are for, by its configured name. A run has
    /// more than one setup when another provider took over.
    pub(crate) provider: String,
    /// Each part's value, or a digest of it when the value is long. A
    /// reader compares them; the full values are elsewhere in the record.
    pub(crate) parts: BTreeMap<String, String>,
}

impl Setup {
    /// The setups a record's run was made with: the provider the run first
    /// asked, then every other provider that was asked, in that order.
    /// Empty for a run that sent no request.
    pub(crate) fn of_record(record: &RunRecord) -> Vec<Self> {
        let mut setups: Vec<Self> = Vec::new();
        for round in &record.rounds {
            if setups.iter().any(|setup| setup.provider == round.provider) {
                continue;
            }
            let asked = Asked {
                provider: &round.provider,
                model: &round.model,
                sampling: serde_json::to_value(&round.sampling).unwrap_or(Value::Null),
            };
            setups.push(Self::of(record, &asked));
        }
        setups
    }

    fn of(record: &RunRecord, asked: &Asked<'_>) -> Self {
        let meta = &record.meta;
        let configured = &meta["config"]["effective"];
        let provider = &configured["providers"][asked.provider];
        let system: Vec<String> = record
            .messages
            .iter()
            .filter(|message| message.role == crate::messages::MessageRole::System)
            // Without the date line: it changes at midnight, and a setup that
            // is otherwise the same must keep its code. Whether the date is
            // told at all is in the `defaults` part.
            .map(|message| {
                crate::prompt::today::without_date(&message.content.to_transcript()).to_string()
            })
            .collect();
        let mut tools: Vec<Value> = record
            .tools
            .iter()
            .map(|tool| serde_json::to_value(tool).unwrap_or(Value::Null))
            .collect();
        tools.sort_by_key(|tool| tool["name"].as_str().unwrap_or_default().to_string());

        let mut parts = BTreeMap::new();
        let mut part = |name: &str, value: String| {
            parts.insert(name.to_string(), value);
        };
        part("acton-ai", text(&meta["acton_ai_version"]));
        part(
            "provider",
            [
                text(&provider["type"]),
                crate::config::redact::url(&text(&provider["base_url"])),
            ]
            .into_iter()
            .filter(|said| !said.is_empty())
            .collect::<Vec<_>>()
            .join(" at "),
        );
        part("model", asked.model.to_string());
        part("system prompt", digest(&json!(system)));
        part("tools", digest(&Value::Array(tools)));
        part("sampling", digest(&asked.sampling));
        let mut limits = json!({
            "max_tool_rounds": meta["settings"]["max_tool_rounds"],
            "defaults": configured["defaults"],
            "context": configured["context"],
            "context_window_tokens": provider["context_window_tokens"],
            "max_tokens": provider["max_tokens"],
            "timeout_secs": provider["timeout_secs"],
        });
        // Whether later turns are sent what earlier ones read decides what
        // the model is asked, and a flag can set it where the config does
        // not. Only a chat says, so a job's code is what it was.
        let tool_history = &meta["settings"]["tool_history"];
        if !tool_history.is_null() {
            limits["tool_history"] = tool_history.clone();
        }
        part("limits", digest(&limits));
        part(
            "safety",
            digest(&json!({
                "approval": meta["settings"]["approval"],
                "sandbox": meta["settings"]["sandbox"],
                "sandbox_config": configured["sandbox"],
                "tool_policy": configured["tool_policy"],
            })),
        );

        Self {
            id: SetupId::of(describe(&parts).as_bytes()),
            provider: asked.provider.to_string(),
            parts,
        }
    }

    /// The end of the id, which is what a person is shown of it.
    pub(crate) fn short(&self) -> String {
        self.id.short()
    }

    /// The parts that differ between this setup and `earlier`, by name, in
    /// the order a person is told them.
    pub(crate) fn changed_since(&self, earlier: &Self) -> Vec<&'static str> {
        PARTS
            .into_iter()
            .filter(|name| self.parts.get(*name) != earlier.parts.get(*name))
            .collect()
    }
}

/// What there is to say under a turn about what it was made with.
///
/// `earlier` is the setup of the turn before it, and `setups` are the
/// turn's own: the provider it first asked, then any that took over.
/// Nothing is said of a turn made the way the last one was.
pub(crate) fn said_of_turn(earlier: Option<&Setup>, setups: &[Setup]) -> Vec<String> {
    let mut said = Vec::new();
    let Some((first, others)) = setups.split_first() else {
        return said;
    };
    if let Some(earlier) = earlier.filter(|earlier| earlier.id != first.id) {
        said.push(format!(
            "setup changed since the last turn: {} · was …{}, now …{}",
            first.changed_since(earlier).join(", "),
            earlier.short(),
            first.short(),
        ));
    }
    for other in others {
        said.push(format!(
            "provider {} answered part of this turn · its setup is …{}",
            other.provider,
            other.short(),
        ));
    }
    said
}

/// The provider one setup is for, with what only its requests say.
struct Asked<'a> {
    provider: &'a str,
    model: &'a str,
    sampling: Value,
}

/// A setup's parts as the text its id is made from: one `name=value` line
/// per part, in the order of their names.
fn describe(parts: &BTreeMap<String, String>) -> String {
    parts
        .iter()
        .map(|(name, value)| format!("{name}={value}\n"))
        .collect()
}

/// A value as a setup part says it: a string as it is, nothing for none.
fn text(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// A short digest of a value, for a part too long to keep whole.
fn digest(value: &Value) -> String {
    let hex = blake3::hash(value.to_string().as_bytes()).to_hex();
    hex.as_str().chars().take(DIGEST).collect()
}

/// Puts the setups of a record's run into its `meta`, and returns them.
///
/// `meta.setup` is the setup of the provider the run first asked. When
/// another provider was asked as well, `meta.failover_setups` lists theirs.
pub(crate) fn attach(record: &mut RunRecord) -> Vec<Setup> {
    let setups = Setup::of_record(record);
    let Some(meta) = record.meta.as_object_mut() else {
        return setups;
    };
    if let Some((first, rest)) = setups.split_first() {
        meta.insert("setup".to_string(), json!(first));
        if !rest.is_empty() {
            meta.insert("failover_setups".to_string(), json!(rest));
        }
    }
    setups
}

/// The setup a stored record says its run was made with.
pub(crate) fn read(record_json: &[u8]) -> Option<Setup> {
    #[derive(Deserialize)]
    struct Stored {
        meta: StoredMeta,
    }
    #[derive(Deserialize)]
    struct StoredMeta {
        setup: Option<Setup>,
    }
    serde_json::from_slice::<Stored>(record_json)
        .ok()
        .and_then(|stored| stored.meta.setup)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A record of one request to `local`, as the CLI writes it.
    fn record() -> RunRecord {
        let record = json!({
            "schemaVersion": 1,
            "started_at": "2026-12-25T22:00:00.000Z",
            "finished_at": "2026-12-25T22:00:03.000Z",
            "duration_ms": 3000,
            "meta": {
                "acton_ai_version": "0.43.0",
                "settings": { "max_tool_rounds": 10, "approval": "ask", "sandbox": true },
                "config": { "effective": {
                    "defaults": null,
                    "context": null,
                    "sandbox": null,
                    "tool_policy": null,
                    "providers": {
                        "local": {
                            "type": "openai",
                            "base_url": "http://127.0.0.1:8080/v1",
                            "api_key": "[redacted]",
                            "context_window_tokens": 200_000
                        },
                        "backup": { "type": "anthropic", "api_key": "[redacted]" }
                    }
                } }
            },
            "usage": usage(),
            "cost": null,
            "tools": [
                { "name": "read_file", "description": "Read a file.", "input_schema": { "type": "object" } },
                { "name": "bash", "description": "Run a command.", "input_schema": { "type": "object" } }
            ],
            "messages": [
                { "role": "system", "content": "You are brief." },
                { "role": "user", "content": "hello" },
                { "role": "assistant", "content": "hi" }
            ],
            "rounds": [round("local", "stand-in")],
            "tool_calls": []
        });
        serde_json::from_value(record).expect("a record reads")
    }

    fn round(provider: &str, model: &str) -> Value {
        json!({
            "index": 0,
            "turn_id": "turn_01maqgm5z0e9nv59tdwh9edd1r",
            "correlation_id": "corr_01maqgm5z0e9nv59tdwh9edd1r",
            "provider": provider,
            "model": model,
            "dispatch": 1,
            "started_at": "2026-12-25T22:00:00.000Z",
            "duration_ms": 3,
            "messages_carried": 0,
            "messages_added": [],
            "tools": ["bash", "read_file"],
            "text": "hi",
            "tool_calls": [],
            "stop_reason": "end_turn",
            "usage": usage()
        })
    }

    fn usage() -> Value {
        json!({
            "input_tokens": 10,
            "output_tokens": 2,
            "reasoning_tokens": 0,
            "cache_read_tokens": 0,
            "cache_creation_tokens": 0
        })
    }

    fn setup(record: &RunRecord) -> Setup {
        Setup::of_record(record)
            .into_iter()
            .next()
            .expect("a run that sent a request has a setup")
    }

    #[test]
    fn a_chat_that_keeps_no_tool_work_has_another_code() {
        let said = |kept: bool| {
            setup(&with(move |record| {
                record["meta"]["settings"]["tool_history"] = json!(kept);
            }))
        };
        let (kept, not_kept) = (said(true), said(false));
        assert_ne!(kept.id, not_kept.id);
        assert_eq!(not_kept.changed_since(&kept), ["limits"]);
        // A record that does not say is not a chat's, and its code is the
        // one it had before chats said.
        let silent = setup(&with(|record| {
            record["meta"]["settings"]["tool_history"] = Value::Null;
        }));
        assert_eq!(silent.id, setup(&record()).id);
        assert_ne!(silent.id, kept.id);
    }

    /// One thing to change about a record.
    type Change = Box<dyn FnOnce(&mut Value)>;

    /// The record with one thing about it changed.
    fn with(change: impl FnOnce(&mut Value)) -> RunRecord {
        let mut value = serde_json::to_value(record()).expect("a record writes");
        change(&mut value);
        serde_json::from_value(value).expect("the changed record reads")
    }

    /// The date line changes at midnight. A chat that is otherwise set up
    /// the same must not get a new code each day.
    #[test]
    fn the_same_setup_on_another_day_has_the_same_code() {
        let told = |day: &'static str| {
            with(move |record| {
                record["messages"][0]["content"] = json!(format!(
                    "You are brief.\n\nToday's date is {day}. Your training data ends before \
                     this date, so what you remember of recent events may be out of date."
                ));
            })
        };

        let friday = setup(&told("Friday, 2026-12-25"));
        let saturday = setup(&told("Saturday, 2026-12-26"));

        assert_eq!(friday, saturday);
        assert_eq!(
            friday.parts["system prompt"],
            setup(&record()).parts["system prompt"]
        );
    }

    #[test]
    fn the_same_run_has_the_same_setup_whatever_was_asked() {
        let first = setup(&record());
        let other_input = with(|record| {
            record["messages"][1]["content"] = json!("something else entirely");
            record["messages"][2]["content"] = json!("another answer");
            record["rounds"][0]["text"] = json!("another answer");
        });
        assert_eq!(first, setup(&other_input));
        assert_eq!(first.provider, "local");
        assert_eq!(
            first.parts["provider"],
            "openai at http://127.0.0.1:8080/v1"
        );
        assert_eq!(first.parts["model"], "stand-in");
        assert_eq!(first.parts["acton-ai"], "0.43.0");
    }

    #[test]
    fn each_part_that_changes_gives_another_id_and_is_named() {
        let base = setup(&record());
        let changes: [(&str, Change); 8] = [
            (
                "acton-ai",
                Box::new(|r| r["meta"]["acton_ai_version"] = json!("0.44.0")),
            ),
            (
                "provider",
                Box::new(|r| {
                    r["meta"]["config"]["effective"]["providers"]["local"]["base_url"] =
                        json!("http://127.0.0.1:9090/v1");
                }),
            ),
            (
                "model",
                Box::new(|r| r["rounds"][0]["model"] = json!("another-model")),
            ),
            (
                "system prompt",
                Box::new(|r| r["messages"][0]["content"] = json!("You are thorough.")),
            ),
            (
                "tools",
                Box::new(|r| r["tools"][1]["description"] = json!("Run a shell command.")),
            ),
            (
                "sampling",
                Box::new(|r| r["rounds"][0]["sampling"] = json!({ "temperature": 0.2 })),
            ),
            (
                "limits",
                Box::new(|r| r["meta"]["settings"]["max_tool_rounds"] = json!(40)),
            ),
            (
                "safety",
                Box::new(|r| r["meta"]["settings"]["approval"] = json!("auto")),
            ),
        ];
        for (part, change) in changes {
            let changed = setup(&with(change));
            assert_ne!(changed.id, base.id, "{part}");
            assert_eq!(changed.changed_since(&base), [part]);
        }
    }

    #[test]
    fn the_order_tools_are_offered_in_is_not_a_change() {
        let reordered = with(|record| {
            let tools = record["tools"].as_array_mut().expect("tools");
            tools.reverse();
        });
        assert_eq!(setup(&record()).id, setup(&reordered).id);
    }

    #[test]
    fn a_key_is_no_part_of_a_setup() {
        let other_key = with(|record| {
            record["meta"]["config"]["effective"]["providers"]["local"]["api_key"] =
                json!("sk-live-another-key");
        });
        assert_eq!(setup(&record()).id, setup(&other_key).id);
        let said = serde_json::to_string(&setup(&other_key)).expect("a setup writes");
        assert!(!said.contains("sk-live"), "{said}");
    }

    #[test]
    fn a_provider_that_took_over_has_a_setup_of_its_own() {
        let mut failed_over = with(|record| {
            let rounds = record["rounds"].as_array_mut().expect("rounds");
            rounds.push(round("backup", "claude-sonnet-5-6"));
            rounds.push(round("backup", "claude-sonnet-5-6"));
        });
        let setups = Setup::of_record(&failed_over);
        assert_eq!(setups.len(), 2);
        assert_eq!(setups[0], setup(&record()));
        assert_eq!(setups[1].provider, "backup");
        assert_eq!(setups[1].parts["provider"], "anthropic");
        assert_eq!(
            setups[1].changed_since(&setups[0]),
            ["provider", "model", "limits"]
        );

        // Both are kept with the record, and the first is read back as the
        // run's own.
        let attached = attach(&mut failed_over);
        assert_eq!(attached, setups);
        assert_eq!(
            failed_over.meta["failover_setups"][0]["provider"],
            json!("backup")
        );
        let stored = serde_json::to_vec(&failed_over).expect("a record writes");
        assert_eq!(read(&stored), Some(setups[0].clone()));
    }

    #[test]
    fn a_key_in_a_provider_address_is_no_part_of_a_setup() {
        let at = |address: &'static str| {
            setup(&with(move |record| {
                record["meta"]["config"]["effective"]["providers"]["local"]["base_url"] =
                    json!(address);
            }))
        };
        let one = at("https://me:first-password@llm.example.com/v1");
        let other = at("https://me:second-password@llm.example.com/v1");
        assert_eq!(one.id, other.id);
        assert!(!one.parts["provider"].contains("password"), "{one:?}");
    }

    #[test]
    fn a_turn_made_as_the_last_one_was_says_nothing() {
        let last = setup(&record());
        assert!(said_of_turn(Some(&last), std::slice::from_ref(&last)).is_empty());
        assert!(said_of_turn(None, std::slice::from_ref(&last)).is_empty());
        assert!(said_of_turn(Some(&last), &[]).is_empty());
    }

    #[test]
    fn a_turn_made_another_way_says_what_changed() {
        let last = setup(&record());
        let now = setup(&with(|record| {
            record["rounds"][0]["model"] = json!("another-model");
            record["tools"][1]["description"] = json!("Run a shell command.");
        }));
        assert_eq!(
            said_of_turn(Some(&last), std::slice::from_ref(&now)),
            [format!(
                "setup changed since the last turn: model, tools · was …{}, now …{}",
                last.short(),
                now.short()
            )]
        );
        assert_eq!(last.short().chars().count(), 6);
    }

    #[test]
    fn a_turn_another_provider_took_over_names_it() {
        let failed_over = with(|record| {
            let rounds = record["rounds"].as_array_mut().expect("rounds");
            rounds.push(round("backup", "claude-sonnet-5-6"));
        });
        let setups = Setup::of_record(&failed_over);
        assert_eq!(
            said_of_turn(Some(&setups[0]), &setups),
            [format!(
                "provider backup answered part of this turn · its setup is …{}",
                setups[1].short()
            )]
        );
    }

    #[test]
    fn a_run_that_asked_nobody_has_no_setup() {
        let mut silent = with(|record| record["rounds"] = json!([]));
        assert!(attach(&mut silent).is_empty());
        assert!(silent.meta.get("setup").is_none());
        let stored = serde_json::to_vec(&silent).expect("a record writes");
        assert_eq!(read(&stored), None);
        assert_eq!(read(b"not a record"), None);
    }
}
