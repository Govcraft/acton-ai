//! What the chat says about the setup a turn was made with.
//!
//! The setup itself is the library's: see [`Setup`].

use crate::error::ProviderFault;
use crate::llm::StoodIn;
use crate::record::{AnsweredBy, Setup};
use crate::remedy::Remedy;

/// That one provider did not serve, why, and who answers instead.
pub(crate) fn said_of_stand_in(news: &StoodIn) -> String {
    let StoodIn {
        instead_of: first,
        by,
        ..
    } = news;
    let why = match (&news.remedy, news.fault) {
        (Some(Remedy::AddKey { .. }), _) => "refused the API key".to_string(),
        (_, Some(ProviderFault::LeftAlone(_))) => {
            "is left alone for a while, after it failed several times".to_string()
        }
        _ => {
            // What to do about it comes after the cause.
            let cause = news.reason.split("; ").next().unwrap_or_default();
            format!("did not answer: {cause}")
        }
    };
    format!("'{first}' {why}; '{}' answers instead", by.provider)
}

/// What there is to say under a turn about what it was made with.
///
/// `earlier` is the setup of the turn before it, and `setups` are the
/// turn's own: the provider it first asked, then any that took over.
/// Nothing is said of a turn made the way the last one was, nor that it was
/// another provider's when one `stood_in` for the chat's own in either.
///
/// `answered_by` is who answered its rounds. That one of the others answered
/// a part is said only when there was more than one.
pub(crate) fn said_of_turn(
    earlier: Option<&Setup>,
    setups: &[Setup],
    answered_by: &[AnsweredBy],
    stood_in: bool,
) -> Vec<String> {
    let mut said = Vec::new();
    let Some((first, others)) = setups.split_first() else {
        return said;
    };
    let earlier = earlier.filter(|it| !stood_in || it.provider() == first.provider());
    if let Some(change) = earlier.and_then(|earlier| first.change_from(earlier)) {
        let parts = change.parts.iter().map(|changed| changed.part.to_string());
        said.push(format!(
            "setup changed since the last turn: {} · was …{}, now …{}",
            parts.collect::<Vec<_>>().join(", "),
            change.from.id().short(),
            change.to.id().short(),
        ));
    }
    let answered = |name: &str| answered_by.iter().any(|by| by.provider == name);
    let in_parts = answered_by
        .iter()
        .any(|by| by.provider != answered_by[0].provider);
    for other in others
        .iter()
        .filter(|it| in_parts && answered(it.provider()))
    {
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
        assert!(said_of_turn(Some(&last), std::slice::from_ref(&last), &[], false).is_empty());
        assert!(said_of_turn(None, std::slice::from_ref(&last), &[], false).is_empty());
        assert!(said_of_turn(Some(&last), &[], &[], false).is_empty());
    }

    #[test]
    fn a_turn_made_another_way_says_what_changed() {
        let last = setup(&record());
        let now = setup(&with(|record| {
            record["rounds"][0]["model"] = json!("another-model");
            record["tools"][1]["description"] = json!("Run a shell command.");
        }));
        assert_eq!(
            said_of_turn(Some(&last), std::slice::from_ref(&now), &[], false),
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
        let by = |provider: &str| AnsweredBy {
            provider: provider.to_string(),
            model: "claude-sonnet-5-6".to_string(),
        };
        let both = [by(setups[0].provider()), by("backup")];
        assert_eq!(
            said_of_turn(Some(&setups[0]), &setups, &both, true),
            [format!(
                "provider backup answered part of this turn · its setup is …{}",
                setups[1].id().short()
            )]
        );
        // It answered all of it.
        assert!(said_of_turn(Some(&setups[0]), &setups, &both[1..], true).is_empty());
        // Only it was asked: the chat's own is left alone.
        let alone = &setups[1..];
        assert!(said_of_turn(Some(&setups[0]), alone, &both[1..], true).is_empty());
        // The person chose it.
        let chosen = said_of_turn(Some(&setups[0]), alone, &both[1..], false);
        assert!(chosen[0].starts_with("setup changed"), "{chosen:?}");
    }

    #[test]
    fn who_answers_instead_is_said_in_plain_words() {
        let said = |reason: &str, fault, remedy| {
            said_of_stand_in(&StoodIn {
                instead_of: "first".to_string(),
                reason: reason.to_string(),
                fault,
                remedy,
                by: AnsweredBy {
                    provider: "gemma".to_string(),
                    model: "gemma-4".to_string(),
                },
            })
        };
        let provider = "first".to_string();
        assert_eq!(
            said(
                "the API key was refused; check the key",
                Some(ProviderFault::Refused),
                Some(Remedy::AddKey { provider })
            ),
            "'first' refused the API key; 'gemma' answers instead"
        );
        assert_eq!(
            said(
                "the provider could not be reached; check that it is running",
                Some(ProviderFault::NoConnection),
                None
            ),
            "'first' did not answer: the provider could not be reached; 'gemma' answers instead"
        );
        let time = std::time::Duration::from_secs(9);
        assert_eq!(
            said(
                "circuit open for another 9s",
                Some(ProviderFault::LeftAlone(time)),
                None
            ),
            "'first' is left alone for a while, after it failed several times; \
             'gemma' answers instead"
        );
    }
}
