//! What the chat says about the setup a turn was made with.
//!
//! The setup itself is the library's: see [`Setup`].

use crate::record::Setup;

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
    if let Some(earlier) = earlier.filter(|earlier| earlier.id() != first.id()) {
        said.push(format!(
            "setup changed since the last turn: {} · was …{}, now …{}",
            first
                .changed_since(earlier)
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", "),
            earlier.id().short(),
            first.id().short(),
        ));
    }
    for other in others {
        said.push(format!(
            "provider {} answered part of this turn · its setup is …{}",
            other.provider(),
            other.id().short(),
        ));
    }
    said
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::RunRecord;
    use serde_json::{json, Value};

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

    /// The record with one thing about it changed.
    fn with(change: impl FnOnce(&mut Value)) -> RunRecord {
        let mut value = serde_json::to_value(record()).expect("a record writes");
        change(&mut value);
        serde_json::from_value(value).expect("the changed record reads")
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
                last.id().short(),
                now.id().short()
            )]
        );
        assert_eq!(last.id().short().chars().count(), 6);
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
                setups[1].id().short()
            )]
        );
    }
}
