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

use crate::llm::{OpenAiApi, StoodIn};
use crate::record::{AnsweredBy, RoundLimits, RunRecord};
use crate::types::SetupId;

/// One part of a [`Setup`]. Each is compared on its own, so that a change
/// can say what changed.
///
/// [`Display`](std::fmt::Display) gives the name a part has in a record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum SetupPart {
    /// The version of this library.
    Version,
    /// The agent a chat ran as, by name. What it says is in the other parts.
    /// A setup of nobody in particular doesn't have it.
    Agent,
    /// The kind of provider and its address, and whether it is asked over
    /// OpenAI's Responses API.
    Provider,
    /// The model.
    Model,
    /// The system prompt, without the line that says today's date.
    SystemPrompt,
    /// The tools the model is offered, whatever their order.
    Tools,
    /// The sampling settings.
    Sampling,
    /// The limits: tool rounds, context window, answer length, time.
    Limits,
    /// The safety switches: approval, sandbox and tool policy.
    Safety,
}

impl SetupPart {
    /// Every part, in the order they are best named to a person.
    pub const ALL: &'static [Self] = &[
        Self::Version,
        Self::Agent,
        Self::Provider,
        Self::Model,
        Self::SystemPrompt,
        Self::Tools,
        Self::Sampling,
        Self::Limits,
        Self::Safety,
    ];

    /// Whether a setup holds the part's own value, short enough to show.
    /// Of the others it holds a digest, good only for comparing.
    #[must_use]
    pub const fn is_shown(self) -> bool {
        matches!(
            self,
            Self::Version | Self::Agent | Self::Provider | Self::Model
        )
    }

    /// The part's name in a record. The id is made from these names, so
    /// they never change.
    const fn name(self) -> &'static str {
        match self {
            Self::Version => "acton-ai",
            Self::Agent => "agent",
            Self::Provider => "provider",
            Self::Model => "model",
            Self::SystemPrompt => "system prompt",
            Self::Tools => "tools",
            Self::Sampling => "sampling",
            Self::Limits => "limits",
            Self::Safety => "safety",
        }
    }
}

impl std::fmt::Display for SetupPart {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// How many characters of a part's digest are kept. They are only ever
/// compared with the same part of another setup.
const DIGEST: usize = 16;

/// The setup one provider answered with in a run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Setup {
    id: SetupId,
    provider: String,
    parts: BTreeMap<String, String>,
}

impl Setup {
    /// The setup's id: the same for the same parts.
    #[must_use]
    pub const fn id(&self) -> &SetupId {
        &self.id
    }

    /// The provider these parts are for, by its configured name. A run has
    /// more than one setup when another provider took over.
    #[must_use]
    pub fn provider(&self) -> &str {
        &self.provider
    }

    /// A part's value, or a digest of it when the value is long. Good for
    /// comparing; the full values are elsewhere in the record. `None` in a
    /// setup stored before the part was kept.
    #[must_use]
    pub fn part(&self, part: SetupPart) -> Option<&str> {
        self.parts.get(part.name()).map(String::as_str)
    }

    /// The setups a record's run was made with: the provider the run first
    /// asked, then every other provider that was asked, in that order.
    /// Empty for a run that sent no request.
    #[must_use]
    pub fn of_record(record: &RunRecord) -> Vec<Self> {
        let mut setups: Vec<Self> = Vec::new();
        for round in &record.rounds {
            if setups.iter().any(|setup| setup.provider == round.provider) {
                continue;
            }
            let asked = Asked {
                provider: &round.provider,
                model: &round.model,
                api: round.api,
                sampling: serde_json::to_value(&round.sampling).unwrap_or(Value::Null),
                limits: round.limits,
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
        let mut part = |part: SetupPart, value: String| {
            parts.insert(part.name().to_string(), value);
        };
        part(SetupPart::Version, text(&meta["acton_ai_version"]));
        // Only where there is one, so that no other code moves.
        if let Some(agent) = meta["agent"]["name"].as_str() {
            part(SetupPart::Agent, agent.to_string());
        }
        // Chat Completions goes unsaid. It is what a setup without a word
        // about it always meant.
        let over = asked
            .api
            .filter(|api| *api == OpenAiApi::Responses)
            .map_or_else(String::new, |api| format!(" over {api}"));
        part(
            SetupPart::Provider,
            [
                format!("{}{over}", text(&provider["type"])),
                crate::config::redact::url(&text(&provider["base_url"])),
            ]
            .into_iter()
            .filter(|said| !said.is_empty())
            .collect::<Vec<_>>()
            .join(" at "),
        );
        part(SetupPart::Model, asked.model.to_string());
        part(SetupPart::SystemPrompt, digest(&json!(system)));
        part(SetupPart::Tools, digest(&Value::Array(tools)));
        part(SetupPart::Sampling, digest(&asked.sampling));
        let mut limits = json!({
            "max_tool_rounds": meta["settings"]["max_tool_rounds"],
            "defaults": configured["defaults"],
            "context": configured["context"],
            "context_window_tokens": provider["context_window_tokens"],
            "max_tokens": provider["max_tokens"],
            "timeout_secs": provider["timeout_secs"],
        });
        // What the turn was held to comes before what the configuration
        // says: a window can be the server's to name, and a prompt can set
        // its own limit. A record without it keeps the code it had.
        if let Some(held_to) = asked.limits {
            limits["max_tool_rounds"] = json!(held_to.max_tool_rounds);
            if let Some(window) = held_to.context_window_tokens {
                limits["context_window_tokens"] = json!(window);
            }
            // Only where a conversation has one, so that no other code moves.
            if let Some(history) = held_to.history {
                limits["history"] = json!(history);
            }
        }
        // Whether later turns are sent what earlier ones read decides what
        // the model is asked, and a flag can set it where the config does
        // not. Only a chat says, so a job's code is what it was.
        let tool_history = &meta["settings"]["tool_history"];
        if !tool_history.is_null() {
            limits["tool_history"] = tool_history.clone();
        }
        part(SetupPart::Limits, digest(&limits));
        part(
            SetupPart::Safety,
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

    /// The parts that differ between this setup and `earlier`, in the order
    /// of [`SetupPart::ALL`].
    #[must_use]
    pub fn changed_since(&self, earlier: &Self) -> Vec<SetupPart> {
        SetupPart::ALL
            .iter()
            .copied()
            .filter(|part| self.part(*part) != earlier.part(*part))
            .collect()
    }

    /// What changed since `earlier`, and from what to what. `None` when it
    /// is the same setup.
    #[must_use]
    pub fn change_from(&self, earlier: &Self) -> Option<SetupChange> {
        if self.id == earlier.id {
            return None;
        }
        let parts = self.changed_since(earlier).into_iter().map(|part| {
            let shown = |setup: &Self| {
                let value = setup.part(part).filter(|_| part.is_shown());
                value.map(ToString::to_string)
            };
            ChangedPart {
                part,
                from: shown(earlier),
                to: shown(self),
            }
        });
        Some(SetupChange {
            from: earlier.clone(),
            to: self.clone(),
            parts: parts.collect(),
        })
    }
}

/// What of a turn's setups is news under its answer: [`of_turn`](Self::of_turn).
///
/// It is data. What a front end says of it is its own.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct SetupNews {
    /// How the setup differs from that of the turn before.
    pub change: Option<SetupChange>,
    /// The setups of the providers that took over and answered a part of the
    /// turn, when another one answered the rest. Without those that the
    /// chat's news of the turn names already.
    pub took_over: Vec<Setup>,
}

impl SetupNews {
    /// What is news of a turn that was made with `setups`: that of the
    /// provider it first asked, then those of any that took over, as
    /// [`Setup::of_record`] and [`TurnReceipt::setups`](crate::record::TurnReceipt)
    /// have them.
    ///
    /// `earlier` is the setup of the turn before, and `answered_by` says who
    /// answered the turn's requests. `stood_in` says whether somebody
    /// answered in the place of the chat's own provider, in this turn or in
    /// the one before, as [`Answer::stand_in`](crate::session::row::Answer)
    /// tells. That the setups are of two providers is no change then: the
    /// person set nothing else up, and hears who answers from
    /// [`EndedTurn::news_of_stand_ins`](crate::session::view::EndedTurn).
    /// `told` is that news of this turn. Whoever it says answers instead is
    /// not named a second time for having answered a part.
    #[must_use]
    pub fn of_turn(
        earlier: Option<&Setup>,
        setups: &[Setup],
        answered_by: &[AnsweredBy],
        stood_in: bool,
        told: &[StoodIn],
    ) -> Self {
        let Some((first, others)) = setups.split_first() else {
            return Self::default();
        };
        let earlier = earlier.filter(|it| !stood_in || it.provider() == first.provider());
        let answered = |name: &str| answered_by.iter().any(|by| by.provider == name);
        let in_parts = answered_by
            .iter()
            .any(|by| by.provider != answered_by[0].provider);
        let took_over = others
            .iter()
            .filter(|it| in_parts && answered(it.provider()))
            .filter(|it| told.iter().all(|news| news.by.provider != it.provider()));
        Self {
            change: earlier.and_then(|earlier| first.change_from(earlier)),
            took_over: took_over.cloned().collect(),
        }
    }
}

/// How a turn's setup differs from the one before it:
/// [`Setup::change_from`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct SetupChange {
    /// The setup before.
    pub from: Setup,
    /// The setup now.
    pub to: Setup,
    /// What differs, in the order of [`SetupPart::ALL`].
    pub parts: Vec<ChangedPart>,
}

/// One part of a setup that changed.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ChangedPart {
    /// The part.
    pub part: SetupPart,
    /// What it was, for a part whose value can be
    /// [shown](SetupPart::is_shown). `None` for another, and for a setup
    /// stored before the part was kept.
    pub from: Option<String>,
    /// What it is now, likewise.
    pub to: Option<String>,
}

/// The provider one setup is for, with what only its requests say.
struct Asked<'a> {
    provider: &'a str,
    model: &'a str,
    api: Option<OpenAiApi>,
    sampling: Value,
    /// Absent in a record from before a request had them.
    limits: Option<RoundLimits>,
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
    name_the_provider(record);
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

/// Has `meta.provider` name the provider the run's own turn was on. A
/// conversation can be on another one than its runtime's default. One that
/// stood in for it is named by the requests it served.
fn name_the_provider(record: &mut RunRecord) {
    let Some(first) = record
        .rounds
        .iter()
        .find(|round| round.delegated_by.is_none())
    else {
        return;
    };
    let own = first.instead_of.as_ref().unwrap_or(&first.provider);
    let named = &record.meta["provider"]["name"];
    if named.is_null() || *named == own.as_str() {
        return;
    }
    let configured = &record.meta["config"]["effective"]["providers"][own];
    let model = match &configured["model"] {
        // A program's own client is in no configuration.
        Value::Null if first.instead_of.is_none() => json!(first.model),
        model => model.clone(),
    };
    let provider = json!({
        "name": own,
        "type": configured["type"],
        "model": model,
        "base_url": configured["base_url"],
    });
    record.meta["provider"] = provider;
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
        assert_eq!(not_kept.changed_since(&kept), [SetupPart::Limits]);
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
        let changes: [(SetupPart, Change); 8] = [
            (
                SetupPart::Version,
                Box::new(|r| r["meta"]["acton_ai_version"] = json!("0.44.0")),
            ),
            (
                SetupPart::Provider,
                Box::new(|r| {
                    r["meta"]["config"]["effective"]["providers"]["local"]["base_url"] =
                        json!("http://127.0.0.1:9090/v1");
                }),
            ),
            (
                SetupPart::Model,
                Box::new(|r| r["rounds"][0]["model"] = json!("another-model")),
            ),
            (
                SetupPart::SystemPrompt,
                Box::new(|r| r["messages"][0]["content"] = json!("You are thorough.")),
            ),
            (
                SetupPart::Tools,
                Box::new(|r| r["tools"][1]["description"] = json!("Run a shell command.")),
            ),
            (
                SetupPart::Sampling,
                Box::new(|r| r["rounds"][0]["sampling"] = json!({ "temperature": 0.2 })),
            ),
            (
                SetupPart::Limits,
                Box::new(|r| r["meta"]["settings"]["max_tool_rounds"] = json!(40)),
            ),
            (
                SetupPart::Safety,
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
    fn a_change_says_from_what_to_what_where_that_can_be_shown() {
        let before = setup(&record());
        let after = setup(&with(|record| {
            record["rounds"][0]["model"] = json!("another-model");
            record["tools"][1]["description"] = json!("Run a shell command.");
        }));
        assert_eq!(before.change_from(&before), None);
        let change = after.change_from(&before).expect("it changed");
        assert_eq!((&change.from, &change.to), (&before, &after));
        let changed = |part, from: Option<&str>, to: Option<&str>| ChangedPart {
            part,
            from: from.map(ToString::to_string),
            to: to.map(ToString::to_string),
        };
        assert_eq!(
            change.parts,
            [
                changed(SetupPart::Model, Some("stand-in"), Some("another-model")),
                changed(SetupPart::Tools, None, None),
            ]
        );
    }

    /// A code that a person wrote down has to name the same setup in every
    /// later version. If this fails, codes in existing records stop
    /// matching new ones: change what broke it, not the expected value.
    #[test]
    fn the_code_of_a_setup_never_changes() {
        let setup = setup(&record());
        assert_eq!(setup.id.to_string(), "setup_26x8xa1r5sas4vcx0dwx2p9w12");
        assert_eq!(
            serde_json::to_value(&setup).expect("a setup writes")["parts"],
            json!({
                "acton-ai": "0.43.0",
                "limits": "659db2aac76bb227",
                "model": "stand-in",
                "provider": "openai at http://127.0.0.1:8080/v1",
                "safety": "2f6836b4c03f5a48",
                "sampling": "03f88b99c3d8073b",
                "system prompt": "58bfecc52ae10670",
                "tools": "30a3e765d8c82615"
            })
        );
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

    /// A window the server named and a limit the prompt set are in no
    /// configuration, and decide what the model was asked all the same.
    #[test]
    fn what_a_turn_was_held_to_is_part_of_its_setup() {
        let held_to = |window: Option<u64>, rounds: usize| {
            setup(&with(move |record| {
                record["rounds"][0]["limits"] = json!({
                    "context_window_tokens": window,
                    "max_tool_rounds": rounds,
                    "max_repeated_rounds": 3
                });
            }))
        };
        let base = held_to(Some(8_192), 10);
        for other in [held_to(Some(16_384), 10), held_to(Some(8_192), 11)] {
            assert_ne!(other.id, base.id);
            assert_eq!(other.changed_since(&base), [SetupPart::Limits]);
        }
        assert_eq!(held_to(Some(8_192), 10).id, base.id);

        // The same for a window that one conversation has of its own.
        let own = setup(&with(|record| {
            record["rounds"][0]["limits"] = json!({
                "context_window_tokens": 8_192,
                "max_tool_rounds": 10,
                "max_repeated_rounds": 3,
                "history": "whole"
            });
        }));
        assert_eq!(own.changed_since(&base), [SetupPart::Limits]);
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
            [SetupPart::Provider, SetupPart::Model, SetupPart::Limits]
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
    fn a_run_that_asked_nobody_has_no_setup() {
        let mut silent = with(|record| record["rounds"] = json!([]));
        assert!(attach(&mut silent).is_empty());
        assert!(silent.meta.get("setup").is_none());
        let stored = serde_json::to_vec(&silent).expect("a record writes");
        assert_eq!(read(&stored), None);
        assert_eq!(read(b"not a record"), None);
    }
}
