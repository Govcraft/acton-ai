//! What the chat says about the setup a turn was made with.
//!
//! The setup itself is the library's: see [`Setup`].

use crate::error::ProviderFault;
use crate::llm::StoodIn;
use crate::record::{ChangedPart, SetupNews, SetupPart};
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
        _ => format!("did not answer: {}", news.reason),
    };
    format!("'{first}' {why}; '{}' answers instead", by.provider)
}

/// A part that changed. An agent is named, since it is what changed the
/// others.
fn said_of_part(changed: &ChangedPart) -> String {
    match (changed.part, &changed.from, &changed.to) {
        (SetupPart::Agent, None, Some(now)) => format!("agent {now}"),
        (SetupPart::Agent, Some(was), Some(now)) => format!("agent {now} (was {was})"),
        (SetupPart::Agent, Some(was), None) => format!("no agent (was {was})"),
        (part, ..) => part.to_string(),
    }
}

/// What there is to say under a turn about what it was made with.
pub(crate) fn said_of_turn(news: &SetupNews) -> Vec<String> {
    let changed = news.change.as_ref().map(|change| {
        let parts = change.parts.iter().map(said_of_part);
        format!(
            "setup changed since the last turn: {} · was …{}, now …{}",
            parts.collect::<Vec<_>>().join(", "),
            change.from.id().short(),
            change.to.id().short(),
        )
    });
    let took_over = news.took_over.iter().map(|other| {
        format!(
            "provider {} answered part of this turn · its setup is …{}",
            other.provider(),
            other.id().short(),
        )
    });
    changed.into_iter().chain(took_over).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::{AnsweredBy, RunRecord, Setup};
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

    fn said_of_turn(
        earlier: Option<&Setup>,
        setups: &[Setup],
        answered_by: &[AnsweredBy],
        stood_in: bool,
    ) -> Vec<String> {
        let news = SetupNews::of_turn(earlier, setups, answered_by, stood_in, &[]);
        super::said_of_turn(&news)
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
    fn a_turn_of_another_agent_names_it() {
        let as_agent = |name: &str| {
            setup(&with(|record| {
                record["meta"]["agent"] = json!({ "name": name, "id": "agent_file_x" });
            }))
        };
        let (none, pirate) = (setup(&record()), as_agent("pirate"));
        let german = as_agent("german");
        for (was, now, says) in [
            (&none, &pirate, "turn: agent pirate · was"),
            (&pirate, &german, "turn: agent german (was pirate) · was"),
            (&german, &none, "turn: no agent (was german) · was"),
        ] {
            let said = said_of_turn(Some(was), std::slice::from_ref(now), &[], false);
            assert!(said[0].contains(says), "{said:?}");
        }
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
        // The chat has just said that it answers instead.
        let told = [StoodIn {
            instead_of: setups[0].provider().to_string(),
            reason: "the connection was lost".to_string(),
            fault: None,
            remedy: None,
            by: by("backup"),
        }];
        let news = SetupNews::of_turn(Some(&setups[0]), &setups, &both, true, &told);
        assert_eq!(news, SetupNews::default());
        // It answered all of it.
        assert!(said_of_turn(Some(&setups[0]), &setups, &both[1..], true).is_empty());
        // Only it was asked: the chat's own is left alone.
        let alone = &setups[1..];
        assert!(said_of_turn(Some(&setups[0]), alone, &both[1..], true).is_empty());
        // The person chose it.
        let chosen = said_of_turn(Some(&setups[0]), alone, &both[1..], false);
        assert!(chosen[0].starts_with("setup changed"), "{chosen:?}");
    }

    /// That another provider answers hides no change the person made to the
    /// chat's own.
    #[test]
    fn a_change_to_the_same_provider_is_told_while_another_stands_in() {
        let last = setup(&record());
        let failed_over = with(|record| {
            record["rounds"][0]["model"] = json!("another-model");
            let rounds = record["rounds"].as_array_mut().expect("rounds");
            rounds.push(round("backup", "claude-sonnet-5-6"));
        });
        let setups = Setup::of_record(&failed_over);
        assert_eq!(setups[0].provider(), last.provider());
        let by = [AnsweredBy {
            provider: "backup".to_string(),
            model: "claude-sonnet-5-6".to_string(),
        }];
        let news = SetupNews::of_turn(Some(&last), &setups, &by, true, &[]);
        let change = news.change.expect("the model is another one");
        let parts: Vec<_> = change.parts.iter().map(|it| it.part.to_string()).collect();
        assert_eq!(parts, ["model"]);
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
                "the API key was refused",
                Some(ProviderFault::Refused),
                Some(Remedy::AddKey { provider })
            ),
            "'first' refused the API key; 'gemma' answers instead"
        );
        assert_eq!(
            said(
                "the provider could not be reached",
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
