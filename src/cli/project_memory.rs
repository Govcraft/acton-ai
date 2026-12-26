//! What a run knows about its project from earlier chats.
//!
//! The facts are in a file every application shares, kept by the store actor. This
//! module is the command's side: it asks the store for the project's facts
//! when a run starts, lays them out within the part of the window set
//! aside for them, and says what was loaded, for the screen and for the run
//! record.

use crate::cli::chat_session::STORE_REPLY;
use crate::cli::error::CliError;
use crate::cli::project::Project;
use crate::memory::facts::{facts_for_prompt, prompt_fact_budget, PromptFacts, PROMPT_FACTS_RULE};
use crate::memory::{ContextWindow, Fact, ListFacts};
use acton_reactive::prelude::*;
use serde::{Deserialize, Serialize};

/// A project's facts as one run was told them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProjectMemory {
    /// The project's root directory, as the database knows it.
    pub(crate) project: String,
    /// The text added to the system prompt, and which facts are in it.
    pub(crate) prompt: PromptFacts,
    /// How many facts the project has, in the prompt or not.
    pub(crate) saved: usize,
    /// How many tokens the facts were allowed.
    pub(crate) budget: usize,
}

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

impl ProjectMemory {
    /// Asks the store for the project's facts and lays them out for a
    /// system prompt bounded by `window`.
    ///
    /// # Errors
    ///
    /// When the store does not answer or cannot read the facts.
    pub(crate) async fn load(
        store: &ActorHandle,
        project: &Project,
        window: Option<&ContextWindow>,
    ) -> Result<Self, CliError> {
        let project = project.key();
        let facts = store
            .ask_with_timeout(
                ListFacts {
                    project: project.clone(),
                },
                STORE_REPLY,
            )
            .await
            .map_err(|error| {
                CliError::request(format!(
                    "the fact store did not answer when asked for the project's memory: \
                     {error}"
                ))
            })?
            .result
            .map_err(|error| CliError::request(format!("project memory: {error}")))?;
        Ok(Self::of(project, &facts, window))
    }

    /// Lays `facts` out for a system prompt bounded by `window`.
    pub(crate) fn of(project: String, facts: &[Fact], window: Option<&ContextWindow>) -> Self {
        let budget = prompt_fact_budget(window.map(|window| window.config().max_tokens));
        let prompt = facts_for_prompt(facts, budget, |text| match window {
            Some(window) => window.estimate_string_tokens(text),
            // No window to measure with: four characters to a token.
            None => text.chars().count().div_ceil(4),
        });
        Self {
            project,
            prompt,
            saved: facts.len(),
            budget,
        }
    }

    /// What the system prompt gains: the facts, and for a run that can
    /// change them the rule about doing so.
    #[must_use]
    pub(crate) fn told(&self, writable: bool) -> String {
        if writable {
            format!("{}\n{PROMPT_FACTS_RULE}", self.prompt.text)
        } else {
            self.prompt.text.clone()
        }
    }

    /// `base` with the facts after it. `writable` says whether the run has
    /// the tools that change them.
    #[must_use]
    pub(crate) fn after(&self, base: &str, writable: bool) -> String {
        let told = self.told(writable);
        if base.trim().is_empty() {
            told
        } else {
            format!("{base}\n\n{told}")
        }
    }

    /// One line for the person about what the model was told, or `None`
    /// when nothing is saved for the project.
    #[must_use]
    pub(crate) fn note(&self, program: &str) -> Option<String> {
        if self.saved == 0 {
            return None;
        }
        let told = self.prompt.included.len();
        let facts = |n: usize| if n == 1 { "fact" } else { "facts" };
        Some(if told == self.saved {
            format!(
                "Memory: {told} {} about this project. See them with: {program} memory list",
                facts(told)
            )
        } else {
            format!(
                "Memory: {told} of {} {} about this project fit. See them with: {program} \
                 memory list",
                self.saved,
                facts(self.saved)
            )
        })
    }

    /// What the run record says about it.
    #[must_use]
    pub(crate) fn used(&self, writable: bool) -> MemoryUse {
        MemoryUse {
            project: self.project.clone(),
            facts: self
                .prompt
                .included
                .iter()
                .map(ToString::to_string)
                .collect(),
            omitted: self.prompt.omitted,
            content_hash: blake3::hash(self.told(writable).as_bytes())
                .to_hex()
                .to_string(),
            writable,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::facts::{FactOrigin, FactSource, PROMPT_FACTS_HEADER};
    use crate::memory::ContextWindowConfig;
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

    fn window(max_tokens: usize) -> ContextWindow {
        ContextWindow::new(ContextWindowConfig::with_max_tokens(max_tokens))
    }

    #[test]
    fn the_facts_follow_the_prompt_the_operator_wrote() {
        let facts = [fact("Tests need cargo nextest")];
        let memory = ProjectMemory::of("/work/api".to_string(), &facts, Some(&window(32_000)));

        let prompt = memory.after("Be brief.", false);

        assert!(prompt.starts_with("Be brief.\n\n## Project memory\n"));
        assert!(prompt.ends_with("Tests need cargo nextest"));
        assert_eq!(memory.after("  ", false), memory.prompt.text);
        assert_eq!(memory.budget, 1_600);
    }

    #[test]
    fn a_small_window_gives_memory_a_small_share_and_says_what_was_left_out() {
        let facts: Vec<Fact> = (0..60)
            .map(|n| fact(&format!("Fact number {n:02} takes some room in a prompt")))
            .collect();
        let small = window(4_096);

        let memory = ProjectMemory::of("/work/api".to_string(), &facts, Some(&small));

        assert_eq!(memory.budget, 204);
        assert_eq!(memory.saved, 60);
        assert!(memory.prompt.omitted > 0);
        assert!(!memory.prompt.included.is_empty());
        // What the facts take is within the share, the closing line aside.
        let listed = memory
            .prompt
            .text
            .rsplit_once("\n(")
            .map_or("", |(listed, _)| listed);
        assert!(small.estimate_string_tokens(listed) <= memory.budget);
        let note = memory.note("acton-ai").expect("there are facts to mention");
        assert!(
            note.starts_with(&format!(
                "Memory: {} of 60 facts about this project fit.",
                memory.prompt.included.len()
            )),
            "{note}"
        );
    }

    #[test]
    fn the_person_is_told_how_many_facts_the_model_was_given() {
        let none = ProjectMemory::of("/work/api".to_string(), &[], None);
        assert_eq!(none.note("acton-ai"), None);
        assert!(none.prompt.text.starts_with(PROMPT_FACTS_HEADER));

        let one = ProjectMemory::of("/work/api".to_string(), &[fact("One")], None);
        assert_eq!(
            one.note("acton-ai-dev").as_deref(),
            Some("Memory: 1 fact about this project. See them with: acton-ai-dev memory list")
        );
    }

    #[test]
    fn only_a_run_that_can_change_the_facts_is_told_how_they_change() {
        let facts = [fact("Tests need cargo nextest")];
        let memory = ProjectMemory::of("/work/api".to_string(), &facts, Some(&window(32_000)));

        // The rule follows the list it speaks of.
        let chat = memory.after("Be brief.", true);
        assert!(chat.ends_with(&format!("Tests need cargo nextest\n{PROMPT_FACTS_RULE}")));
        assert_eq!(
            memory.after("", true),
            format!("{}\n{PROMPT_FACTS_RULE}", memory.prompt.text)
        );
        // A job is told the facts and has no memory tool to be sent to.
        let job = memory.after("Be brief.", false);
        assert!(!job.contains("memory_update"), "{job}");
        // The fingerprint is of the text that was sent.
        assert_ne!(
            memory.used(true).content_hash,
            memory.used(false).content_hash
        );
    }

    #[test]
    fn the_run_record_names_the_facts_and_fingerprints_the_text() {
        let facts = [fact("One"), fact("Two")];
        let memory = ProjectMemory::of("/work/api".to_string(), &facts, None);

        let used = memory.used(false);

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
        assert_eq!(memory.used(false).content_hash, used.content_hash);
        let mut changed = facts.clone();
        changed[1].content = "Two, corrected".to_string();
        let other = ProjectMemory::of("/work/api".to_string(), &changed, None);
        assert_ne!(other.used(false).content_hash, used.content_hash);
    }
}
