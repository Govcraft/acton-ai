//! What a run knows about its project from earlier chats.
//!
//! The library's [`ProjectMemory`](crate::memory::ProjectMemory) answers with
//! what the model was told, as data. This module is the command's side: it
//! says so to the person, and in the run record.

use crate::memory::{MemoryNews, MemoryTold};
use serde::{Deserialize, Serialize};

/// What a run record says about the memory a run used.
///
/// Enough to tell whether two runs were told the same things: the project,
/// which facts, and a fingerprint of the text. The text itself is in the
/// record's first request, as part of the system prompt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryUse {
    /// The project whose facts were loaded.
    pub project: String,
    /// The IDs of the facts the run was told, in the order they appeared.
    pub facts: Vec<String>,
    /// How many of the project's facts did not fit and were left out.
    pub omitted: usize,
    /// BLAKE3 of the text added to the system prompt, in hex: the same
    /// fingerprint an instruction file gets.
    pub content_hash: String,
    /// Whether the run could change what is saved. `false` for a run that
    /// was only told the facts.
    pub writable: bool,
}

impl MemoryUse {
    /// What the run record says about what a run was told.
    #[must_use]
    pub(crate) fn of(told: &MemoryTold) -> Self {
        Self {
            project: told.project.clone(),
            facts: told.facts.iter().map(|fact| fact.id.to_string()).collect(),
            omitted: told.left_out,
            content_hash: told.content_hash.clone(),
            writable: told.writable,
        }
    }
}

const fn facts(n: usize) -> &'static str {
    if n == 1 {
        "fact"
    } else {
        "facts"
    }
}

/// One line for the person about what the model was told, or `None` when
/// nothing is saved for the project.
#[must_use]
pub(crate) fn note(told: &MemoryTold, program: &str) -> Option<String> {
    let (shown, saved) = (told.facts.len(), told.saved);
    if saved == 0 {
        return None;
    }
    Some(if told.left_out == 0 {
        format!(
            "Memory: {shown} {} about this project. See them with: {program} memory list",
            facts(shown)
        )
    } else {
        format!(
            "Memory: {shown} of {saved} {} about this project fit. See them with: {program} \
             memory list",
            facts(saved)
        )
    })
}

/// One line for the person about changes the model is told of with the
/// message they just sent.
#[must_use]
pub(crate) fn news(news: &MemoryNews) -> String {
    let mut what = Vec::new();
    for (n, done) in [
        (news.saved.len(), "saved"),
        (news.changed.len(), "corrected"),
        (news.forgotten.len(), "forgotten"),
    ] {
        if n > 0 {
            what.push(format!("{n} {} {done}", facts(n)));
        }
    }
    format!(
        "Memory has changed: {}. The model is told with your message.",
        what.join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{Fact, FactOrigin, FactSource};
    use crate::types::MemoryId;

    fn fact(content: &str) -> Fact {
        Fact {
            id: MemoryId::new(),
            project: "/work/api".to_string(),
            content: content.to_string(),
            tags: Vec::new(),
            source: FactSource {
                origin: FactOrigin::Model,
                app: None,
                session: Some("api".to_string()),
                turn: Some(1),
            },
            created_at: "2026-12-25 21:00:00".to_string(),
            updated_at: None,
            updated_by: None,
            revision: 1,
        }
    }

    fn told(facts: &[Fact]) -> MemoryTold {
        MemoryTold::of("/work/api".to_string(), facts, None, false)
    }

    #[test]
    fn the_person_is_told_how_many_facts_the_model_was_given() {
        let none = told(&[]);
        assert_eq!(note(&none, "acton-ai"), None);

        let one = told(&[fact("One")]);
        assert_eq!(
            note(&one, "acton-ai-dev").as_deref(),
            Some("Memory: 1 fact about this project. See them with: acton-ai-dev memory list")
        );
    }

    #[test]
    fn the_run_record_names_the_facts_and_fingerprints_the_text() {
        let facts = [fact("One"), fact("Two")];
        let memory = told(&facts);

        let used = MemoryUse::of(&memory);

        assert_eq!(used.project, "/work/api");
        assert_eq!(
            used.facts,
            [facts[0].id.to_string(), facts[1].id.to_string()]
        );
        assert_eq!(used.omitted, 0);
        assert_eq!(used.content_hash.len(), 64);
        assert!(!used.writable);
        // The same facts give the same fingerprint, and a change to one
        // gives another.
        assert_eq!(MemoryUse::of(&memory).content_hash, used.content_hash);
        let mut changed = facts.clone();
        changed[1].content = "Two, corrected".to_string();
        let other = told(&changed);
        assert_ne!(MemoryUse::of(&other).content_hash, used.content_hash);
    }

    #[test]
    fn news_is_said_in_one_line_that_counts_what_there_is() {
        let changes = MemoryNews {
            saved: vec![fact("One"), fact("Two")],
            forgotten: vec![MemoryId::new()],
            ..MemoryNews::default()
        };
        assert_eq!(
            news(&changes),
            "Memory has changed: 2 facts saved, 1 fact forgotten. The model is told with your \
             message."
        );
    }
}
