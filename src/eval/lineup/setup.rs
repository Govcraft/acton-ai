//! Which candidates a line-up has, and what is said before they run.

use std::path::PathBuf;

use super::lanes::WhyInTurn;
use crate::eval::setup::{EvalNotice, EvalSetup};
use crate::job::JobOverrides;
use crate::llm::SamplingParams;

/// One of several to compare: a model, and the settings it is asked with.
///
/// What it does not say is as the job has it.
///
/// ```rust
/// use acton_ai::eval::Candidate;
/// use acton_ai::llm::{ReasoningEffort, SamplingParams};
///
/// let mut thorough = SamplingParams::default();
/// thorough.reasoning_effort = Some(ReasoningEffort::High);
/// let candidates = [
///     Candidate::new("gemma").provider("local"),
///     Candidate::new("luna").provider("luna"),
///     Candidate::new("luna, high effort").provider("luna").sampling(thorough),
/// ];
/// # let _ = candidates;
/// ```
#[derive(Debug, Clone)]
#[must_use]
pub struct Candidate {
    pub(super) name: String,
    pub(super) over: JobOverrides,
}

impl Candidate {
    /// A candidate that the results call `name`.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            over: JobOverrides::default(),
        }
    }

    /// Asks the provider of this name in the configuration.
    pub fn provider(mut self, name: impl Into<String>) -> Self {
        self.over = self.over.provider(name);
        self
    }

    /// Lays these settings over those every candidate has, one by one.
    pub fn sampling(mut self, sampling: SamplingParams) -> Self {
        self.over = self.over.sampling(sampling);
        self
    }

    /// Generates at most this many tokens in each model call.
    pub fn max_tokens(mut self, most: u32) -> Self {
        self.over = self.over.max_tokens(most);
        self
    }
}

/// A dataset, and the candidates to run over it.
///
/// Give it to [`Lineup::prepare`](super::Lineup::prepare).
#[derive(Debug, Clone)]
#[must_use]
pub struct LineupSetup {
    pub(super) eval: EvalSetup,
    pub(super) candidates: Vec<Candidate>,
}

impl LineupSetup {
    /// Runs what `eval` says for each candidate.
    ///
    /// Its [trials at once](EvalSetup::at_once) are those of one candidate.
    /// A model on this machine or on the private network gets one trial at a
    /// time all the same, so that a trial's time is not spent waiting for
    /// another. [`EvalSetup::out`] names the folder of the line-up: each
    /// candidate has a folder of its own in it, beside `lineup.json`.
    pub const fn new(eval: EvalSetup) -> Self {
        Self {
            eval,
            candidates: Vec::new(),
        }
    }

    /// Adds a candidate. The results keep the order.
    pub fn candidate(mut self, candidate: Candidate) -> Self {
        self.candidates.push(candidate);
        self
    }
}

/// Something a person should know before the trials of a line-up are paid
/// for. It keeps nothing from running.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum LineupNotice {
    /// Something about the cases, the same for every candidate.
    Cases(EvalNotice),
    /// The dataset has too few cases for any difference between this many
    /// candidates to be shown, whatever they answer.
    TooFewCases {
        /// How many it has.
        cases: usize,
        /// How many it needs at the least.
        needed: usize,
    },
    /// These run one after another, and for these reasons.
    InTurn {
        /// Their names, in the order they run in.
        candidates: Vec<String>,
        /// What they share.
        why: Vec<WhyInTurn>,
    },
    /// These get one trial at a time although more were asked for, because
    /// their models are on a machine that would have the trials wait for
    /// each other.
    OneTrialAtATime {
        /// Their names.
        candidates: Vec<String>,
    },
    /// The job can change files, so each trial works in a copy of the
    /// repository, and all of them start from the same files. Files that git
    /// ignores are not in it, such as `.env` and what a build made.
    WorkInCopies {
        /// How many bytes the copy of one trial takes. As many copies are
        /// there at once as trials run, and one more that they are made
        /// from.
        each: u64,
        /// How many bytes git's history takes, which is there once for all
        /// of them.
        shared: u64,
    },
    /// The job can change files, and what it reaches here is not copied:
    /// one trial can find what another did.
    NotCopied {
        /// The job's MCP servers.
        servers: Vec<String>,
        /// The folders outside the workspace its commands may write in.
        folders: Vec<PathBuf>,
    },
    /// Results of an earlier line-up are in this folder, and this one does
    /// not use them. Its program was killed while they took the place of
    /// others. They go when a later line-up takes the place of this one.
    LeftOver {
        /// The folder `unfinished`.
        folder: PathBuf,
    },
}

/// A folder's name for each of `candidates`, in their order. Each is one
/// that no other has, also where a disk does not tell `A` from `a`.
pub(super) fn folder_names(candidates: &[Candidate], taken: &[&str]) -> Vec<String> {
    let mut taken: Vec<String> = taken.iter().map(|it| it.to_ascii_lowercase()).collect();
    let mut names = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let mut plain = String::new();
        for c in candidate.name.chars().take(64) {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_') {
                plain.push(c);
            } else if !plain.ends_with('-') {
                plain.push('-');
            }
        }
        let plain = plain.trim_matches(['-', '.']);
        let plain = if plain.is_empty() { "model" } else { plain };
        let mut name = plain.to_string();
        let mut number = 1;
        while taken.contains(&name.to_ascii_lowercase()) {
            number += 1;
            name = format!("{plain}-{number}");
        }
        taken.push(name.to_ascii_lowercase());
        names.push(name);
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_candidate_has_a_folder_of_its_own() {
        let names = [
            "luna",
            "luna, effort=high",
            "anthropic/sonnet",
            "Luna",
            "qwen3:4b",
            "../..",
            "lineup.json",
            "Unfinished",
            "模型",
        ];
        let candidates = names.map(Candidate::new);
        assert_eq!(
            folder_names(&candidates, &["lineup.json", "unfinished"]),
            [
                "luna",
                "luna-effort-high",
                "anthropic-sonnet",
                "Luna-2",
                "qwen3-4b",
                "model",
                "lineup.json-2",
                "Unfinished-2",
                "model-2",
            ]
        );
    }
}
