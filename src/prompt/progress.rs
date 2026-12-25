//! Whether a turn is still getting anywhere.
//!
//! A model that is stuck makes a call it has already made, gets the result it
//! has already had, and makes the call again. [`Progress`] watches the rounds
//! of one turn for that. It decides and never acts: the machine that owns it
//! shows it each finished round and does what the [`Verdict`] says.
//!
//! A round repeats when its calls, their arguments and their results are all
//! what an earlier, recent round had. The results are what make this safe for
//! work that looks alike from the outside:
//!
//! - Reading a file again after it changed gives a different result.
//! - Running the tests again after an edit follows a round that was new, so
//!   the count of repeats starts over.
//! - Checking on a build gives a different result once the build moves.
//!
//! Repeats are counted in a row. Any round with something new in it, a
//! different call or a different result, sets the count back to zero. Rounds
//! are compared with the last few and not only the one before, so going
//! round in a circle of two or three calls counts as well.
//!
//! What this does not catch, on purpose: a call whose result differs every
//! time for a reason that is not progress, such as output with a timestamp
//! in it. Telling that from a build that is moving would take knowing what
//! the output means. The round limit still bounds such a turn.
//!
//! The count is not stored with a checkpoint. A turn that is resumed starts
//! counting again, so running a stopped turn once more gives it a fresh
//! allowance and not an immediate stop.

use crate::messages::ToolCall;
use std::collections::VecDeque;
use std::hash::{DefaultHasher, Hash, Hasher};

/// How many earlier rounds a round is compared with.
///
/// Wide enough to see a circle of several calls, narrow enough that coming
/// back to a call much later in a long task is not held against it.
const ROUNDS_REMEMBERED: usize = 6;

/// How many repeats in a row pass before the model is told.
///
/// One repeat is ordinary: a model looks at something twice. The second
/// repeat is the third time the same thing happened.
pub(super) const REPEATS_BEFORE_NOTE: usize = 2;

/// What a finished round says about the turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Verdict {
    /// The round had something new in it, or too little has repeated to say.
    Moving,
    /// The turn is repeating itself and the model should be told.
    Repeating {
        /// Rounds in a row that repeated an earlier one.
        repeats: usize,
        /// How many more may repeat before the turn is stopped.
        left: usize,
    },
    /// The turn repeated itself as often as it is allowed to.
    Stuck {
        /// Rounds in a row that repeated an earlier one.
        repeats: usize,
    },
}

/// The recent rounds of one turn, and how long it has been repeating them.
#[derive(Debug)]
pub(super) struct Progress {
    /// How many repeats in a row stop the turn. Zero never stops it.
    limit: usize,
    /// What the last few rounds asked for and got, oldest first.
    recent: VecDeque<u64>,
    /// Rounds in a row that repeated one of `recent`.
    repeats: usize,
}

impl Progress {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            limit,
            recent: VecDeque::with_capacity(ROUNDS_REMEMBERED),
            repeats: 0,
        }
    }

    /// Takes in one finished round: each call with the result it got.
    pub(super) fn observe<'a>(
        &mut self,
        round: impl IntoIterator<Item = (&'a ToolCall, &'a str)>,
    ) -> Verdict {
        if self.limit == 0 {
            return Verdict::Moving;
        }
        let seen = fingerprint(round);
        if self.recent.contains(&seen) {
            self.repeats += 1;
        } else {
            self.repeats = 0;
        }
        if self.recent.len() == ROUNDS_REMEMBERED {
            self.recent.pop_front();
        }
        self.recent.push_back(seen);

        if self.repeats >= self.limit {
            Verdict::Stuck {
                repeats: self.repeats,
            }
        } else if self.repeats >= REPEATS_BEFORE_NOTE {
            Verdict::Repeating {
                repeats: self.repeats,
                left: self.limit - self.repeats,
            }
        } else {
            Verdict::Moving
        }
    }
}

/// One number for what a round asked for and got.
///
/// The ids of the calls are left out: a provider makes up a new one every
/// time. So is whatever the model said alongside the calls, which a stuck
/// model rewords freely. Arguments are compared as JSON values, so the order
/// of an object's keys does not matter.
fn fingerprint<'a>(round: impl IntoIterator<Item = (&'a ToolCall, &'a str)>) -> u64 {
    let mut hasher = DefaultHasher::new();
    for (call, result) in round {
        call.name.hash(&mut hasher);
        call.arguments.hash(&mut hasher);
        result.hash(&mut hasher);
    }
    hasher.finish()
}

/// What the model is told when its turn is repeating itself.
///
/// Written to be read by a model in the middle of a task: what happened, why
/// doing it again cannot help, what to do instead, and what happens if it
/// carries on.
pub(super) fn repeat_note(repeats: usize, left: usize) -> String {
    let rounds = if left == 1 { "round" } else { "rounds" };
    format!(
        "\n\n[Note from the harness, not from the tool] You have made this same call before \
         and got this same result. The last {repeats} rounds only repeated earlier calls, and \
         every result was identical, so nothing is changing. Do not make the same call again. \
         Look at the result you already have and try something different. If you are waiting \
         for something to finish, wait for it in one longer call. If the task is done, or you \
         cannot get further, say so in your answer. This run will be stopped after {left} more \
         repeated {rounds}."
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn call(name: &str, arguments: serde_json::Value) -> ToolCall {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        ToolCall {
            // A provider never reuses an id.
            id: format!("call_{}", CALLS.fetch_add(1, Ordering::Relaxed)),
            name: name.to_string(),
            arguments,
        }
    }

    fn edit() -> ToolCall {
        call(
            "edit_file",
            json!({"path": "main.tex", "old": "a", "new": "a"}),
        )
    }

    /// The verdicts of a run of rounds, each of one call and its result.
    fn verdicts(limit: usize, rounds: &[(ToolCall, &str)]) -> Vec<Verdict> {
        let mut progress = Progress::new(limit);
        rounds
            .iter()
            .map(|(call, result)| progress.observe([(call, *result)]))
            .collect()
    }

    #[test]
    fn the_same_call_with_the_same_result_is_noted_and_then_stops_the_turn() {
        let refused = "Error: old and new text are identical";
        let rounds: Vec<_> = (0..5).map(|_| (edit(), refused)).collect();
        assert_eq!(
            verdicts(4, &rounds),
            [
                Verdict::Moving,
                Verdict::Moving,
                Verdict::Repeating {
                    repeats: 2,
                    left: 2
                },
                Verdict::Repeating {
                    repeats: 3,
                    left: 1
                },
                Verdict::Stuck { repeats: 4 },
            ]
        );
    }

    #[test]
    fn a_different_result_is_progress() {
        // Checking on a build: the same call every time, and the log moves.
        let poll = || call("bash", json!({"command": "tail -1 build.log"}));
        let rounds = [
            (poll(), "compiling 1/9"),
            (poll(), "compiling 2/9"),
            (poll(), "compiling 3/9"),
            (poll(), "compiling 4/9"),
            (poll(), "done"),
        ];
        assert_eq!(verdicts(2, &rounds), [Verdict::Moving; 5]);
    }

    #[test]
    fn rerunning_the_tests_after_each_edit_is_progress() {
        // The test call and its failure are the same every time. The edits
        // between them are not, so the repeats never come in a row.
        let test = || call("bash", json!({"command": "cargo test"}));
        let fix = |text: &str| call("edit_file", json!({"path": "lib.rs", "new": text}));
        let rounds = [
            (fix("one"), "edited"),
            (test(), "1 failed"),
            (fix("two"), "edited"),
            (test(), "1 failed"),
            (fix("three"), "edited"),
            (test(), "1 failed"),
            (fix("four"), "edited"),
            (test(), "1 failed"),
        ];
        assert_eq!(verdicts(2, &rounds), [Verdict::Moving; 8]);
    }

    #[test]
    fn reading_a_file_again_after_it_changed_is_progress() {
        let read = || call("read_file", json!({"path": "notes.md"}));
        let rounds = [
            (read(), "draft"),
            (read(), "draft"),
            (read(), "draft, revised"),
            (read(), "draft, revised"),
            (read(), "final"),
        ];
        assert_eq!(verdicts(2, &rounds), [Verdict::Moving; 5]);
    }

    #[test]
    fn going_round_in_a_circle_counts() {
        // Write the same file, run the same failing build, write it again.
        let write = || call("write_file", json!({"path": "plus_comm.v", "content": "x"}));
        let build = || call("bash", json!({"command": "coqc plus_comm.v"}));
        let rounds = [
            (write(), "wrote 1 byte"),
            (build(), "Error: no such goal"),
            (write(), "wrote 1 byte"),
            (build(), "Error: no such goal"),
            (write(), "wrote 1 byte"),
        ];
        assert_eq!(
            verdicts(3, &rounds),
            [
                Verdict::Moving,
                Verdict::Moving,
                Verdict::Moving,
                Verdict::Repeating {
                    repeats: 2,
                    left: 1
                },
                Verdict::Stuck { repeats: 3 },
            ]
        );
    }

    #[test]
    fn something_new_starts_the_count_again() {
        let rounds = [
            (edit(), "refused"),
            (edit(), "refused"),
            (edit(), "refused"),
            (call("read_file", json!({"path": "main.tex"})), "text"),
            (edit(), "refused"),
            (edit(), "refused"),
        ];
        let seen = verdicts(3, &rounds);
        assert!(matches!(seen[2], Verdict::Repeating { repeats: 2, .. }));
        assert_eq!(seen[3], Verdict::Moving);
        // The edit is still remembered, so these two repeat it. They are
        // the first two in a row since the read.
        assert_eq!(seen[4], Verdict::Moving);
        assert!(matches!(seen[5], Verdict::Repeating { repeats: 2, .. }));
    }

    #[test]
    fn a_call_from_long_ago_is_not_a_repeat() {
        let mut rounds = vec![(edit(), "refused")];
        for step in 0..ROUNDS_REMEMBERED {
            rounds.push((
                call("bash", json!({"command": format!("step {step}")})),
                "ok",
            ));
        }
        rounds.push((edit(), "refused"));
        let seen = verdicts(1, &rounds);
        assert_eq!(seen.last(), Some(&Verdict::Moving));
    }

    #[test]
    fn the_order_of_argument_keys_does_not_matter() {
        let one: serde_json::Value = serde_json::from_str(r#"{"path": "a", "mode": "w"}"#).unwrap();
        let other: serde_json::Value =
            serde_json::from_str(r#"{"mode": "w", "path": "a"}"#).unwrap();
        let rounds = [
            (call("write_file", one), "ok"),
            (call("write_file", other), "ok"),
        ];
        assert_eq!(
            verdicts(1, &rounds),
            [Verdict::Moving, Verdict::Stuck { repeats: 1 }]
        );
    }

    #[test]
    fn a_round_is_all_of_its_calls() {
        let mut progress = Progress::new(1);
        let (read, list) = (
            call("read_file", json!({"path": "a"})),
            call("glob", json!({"pattern": "*"})),
        );
        assert_eq!(
            progress.observe([(&read, "text"), (&list, "a")]),
            Verdict::Moving
        );
        // One of the two calls again, alone, is a different round.
        assert_eq!(progress.observe([(&read, "text")]), Verdict::Moving);
        assert_eq!(
            progress.observe([(&read, "text"), (&list, "a")]),
            Verdict::Stuck { repeats: 1 }
        );
    }

    #[test]
    fn a_limit_of_zero_turns_the_check_off() {
        let rounds: Vec<_> = (0..50).map(|_| (edit(), "refused")).collect();
        assert_eq!(verdicts(0, &rounds), [Verdict::Moving; 50]);
    }

    #[test]
    fn the_note_says_what_happened_and_what_comes_next() {
        let note = repeat_note(2, 4);
        assert!(note.contains("last 2 rounds"), "{note}");
        assert!(note.contains("4 more repeated rounds"), "{note}");
        assert!(repeat_note(5, 1).contains("1 more repeated round."));
    }
}
