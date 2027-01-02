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
//! One call is known to be futile whatever comes back: an edit whose new text
//! is its old one. It changes nothing, and its refusal says something else
//! each time, to get through to the model. So its result is not compared, and
//! such edits are counted on their own, until the turn sends one that would
//! change a file. Looking around or running the tests in between, whose output
//! can have a time in it, does not make the same edit progress.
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
use crate::tools::builtins::{EDIT_FILE_TOOL, WRITE_FILE_TOOL};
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

/// What a turn does over and over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Repeated {
    /// Calls it made before, with the results they had before.
    Calls,
    /// Edits whose new text is the old one, with no other edit in between.
    EditsOfNothing,
}

/// What a finished round says about the turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Verdict {
    /// The round had something new in it, or too little has repeated to say.
    Moving,
    /// The turn is repeating itself and the model should be told.
    Repeating {
        /// What is repeated.
        what: Repeated,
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
    /// Rounds with an edit that changes nothing, since the turn last sent
    /// one that would.
    edits_of_nothing: usize,
}

impl Progress {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            limit,
            recent: VecDeque::with_capacity(ROUNDS_REMEMBERED),
            repeats: 0,
            edits_of_nothing: 0,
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
        let round: Vec<_> = round.into_iter().collect();
        let seen = fingerprint(&round);
        if round.iter().any(|(call, _)| writes(call)) {
            self.edits_of_nothing = 0;
        } else if round.iter().any(|(call, _)| is_edit_of_nothing(call)) {
            self.edits_of_nothing += 1;
        }
        if self.recent.contains(&seen) {
            self.repeats += 1;
        } else {
            self.repeats = 0;
        }
        if self.recent.len() == ROUNDS_REMEMBERED {
            self.recent.pop_front();
        }
        self.recent.push_back(seen);

        // The first of them can be a slip. The ones after it repeat it. What
        // only looked around in between has nothing to be told.
        let edits = match round.iter().any(|(call, _)| is_edit_of_nothing(call)) {
            true => self.edits_of_nothing.saturating_sub(1),
            false => 0,
        };
        let (what, repeats) = match edits > 0 && edits >= self.repeats {
            true => (Repeated::EditsOfNothing, edits),
            false => (Repeated::Calls, self.repeats),
        };
        if repeats >= self.limit {
            Verdict::Stuck { repeats }
        } else if repeats >= REPEATS_BEFORE_NOTE {
            Verdict::Repeating {
                what,
                repeats,
                left: self.limit - repeats,
            }
        } else {
            Verdict::Moving
        }
    }
}

/// Whether a call is an edit whose new text is its old one.
fn is_edit_of_nothing(call: &ToolCall) -> bool {
    let text = |name| call.arguments.get(name).and_then(|it| it.as_str());
    let old = text("old_string");
    call.name == EDIT_FILE_TOOL && old.is_some() && old == text("new_string")
}

/// Whether a call is one that would change a file.
fn writes(call: &ToolCall) -> bool {
    matches!(call.name.as_str(), EDIT_FILE_TOOL | WRITE_FILE_TOOL) && !is_edit_of_nothing(call)
}

/// One number for what a round asked for and got.
///
/// The ids of the calls are left out: a provider makes up a new one every
/// time. So is whatever the model said alongside the calls, which a stuck
/// model rewords freely. Arguments are compared as JSON values, so the order
/// of an object's keys does not matter. What an edit of nothing got is left out
/// too, and so is the note to a file that was written again as it was: it is
/// the one difference between the first such write and the second.
fn fingerprint(round: &[(&ToolCall, &str)]) -> u64 {
    let mut hasher = DefaultHasher::new();
    for (call, result) in round {
        call.name.hash(&mut hasher);
        call.arguments.hash(&mut hasher);
        if is_edit_of_nothing(call) {
            continue;
        }
        match without_note(call, result) {
            Some(result) => result.hash(&mut hasher),
            None => result.hash(&mut hasher),
        }
    }
    hasher.finish()
}

/// What `write_file` answered, without its note. `None` for any other tool,
/// and for a write that failed.
fn without_note(call: &ToolCall, result: &str) -> Option<String> {
    if call.name != WRITE_FILE_TOOL {
        return None;
    }
    let mut answer: serde_json::Value = serde_json::from_str(result).ok()?;
    answer.as_object_mut()?.remove("note");
    Some(answer.to_string())
}

/// What the model is told when its turn is repeating itself.
///
/// Written to be read by a model in the middle of a task: what happened, why
/// doing it again cannot help, what to do instead, and what happens if it
/// carries on.
pub(super) fn repeat_note(what: Repeated, repeats: usize, left: usize) -> String {
    let rounds = if left == 1 { "round" } else { "rounds" };
    if what == Repeated::EditsOfNothing {
        let sent = repeats + 1;
        let edits = if left == 1 { "edit" } else { "edits" };
        return format!(
            "\n\n[Note from the harness, not from the tool] You have sent {sent} edits whose \
             new_string is the same as their old_string, and no other edit in between. None of \
             them changed anything. Do not send such an edit again. The text you sent is not what \
             is left to do. If a test or a command still fails, read which file and which line it \
             names, and change that one: it can be in another file than the one you have been \
             editing. If nothing fails, or you cannot get further, say so in your answer. This \
             run will be stopped after {left} more such {edits}."
        );
    }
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
        call("edit_file", json!({"path": "main.tex", "old": "a"}))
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
                repeating(Repeated::Calls, 2, 2),
                repeating(Repeated::Calls, 3, 1),
                Verdict::Stuck { repeats: 4 },
            ]
        );
    }

    fn repeating(what: Repeated, repeats: usize, left: usize) -> Verdict {
        Verdict::Repeating {
            what,
            repeats,
            left,
        }
    }

    /// An edit that changes nothing.
    fn of_nothing(text: &str) -> ToolCall {
        let arguments = json!({"path": "a.py", "old_string": text, "new_string": text});
        call("edit_file", arguments)
    }

    /// Its refusal counts, so each one says something else.
    #[test]
    fn an_edit_of_nothing_repeats_whatever_it_is_told() {
        let rounds = [
            (of_nothing("x"), "the same text"),
            (of_nothing("x"), "again, refused 2 times now"),
            (of_nothing("x"), "again, refused 3 times now"),
            (of_nothing("x"), "again, refused 4 times now"),
        ];
        assert_eq!(
            verdicts(3, &rounds),
            [
                Verdict::Moving,
                Verdict::Moving,
                repeating(Repeated::EditsOfNothing, 2, 1),
                Verdict::Stuck { repeats: 3 },
            ]
        );
    }

    #[test]
    fn looking_around_between_edits_of_nothing_is_no_progress() {
        let test = || call("bash", json!({"command": "pytest"}));
        let rounds = [
            (of_nothing("x"), "the same text"),
            (test(), "1 failed in 0.01s"),
            (of_nothing("x"), "again, refused 2 times now"),
            (test(), "1 failed in 0.02s"),
            (of_nothing("x\n"), "the same text"),
            (test(), "1 failed in 0.03s"),
            (of_nothing("x"), "again, refused 3 times now"),
        ];
        let seen = verdicts(3, &rounds);
        assert_eq!(seen[..4], [Verdict::Moving; 4]);
        assert_eq!(seen[4], repeating(Repeated::EditsOfNothing, 2, 1));
        assert_eq!(seen[5], Verdict::Moving);
        assert_eq!(seen[6], Verdict::Stuck { repeats: 3 });
    }

    #[test]
    fn an_edit_that_changes_something_starts_their_count_again() {
        let fix = |text: &str| {
            let arguments = json!({"path": "a.py", "old_string": "x", "new_string": text});
            call("edit_file", arguments)
        };
        let rounds = [
            (of_nothing("x"), "the same text"),
            (fix("y"), "edited"),
            (of_nothing("y"), "the same text"),
            (fix("z"), "edited"),
            (of_nothing("z"), "the same text"),
        ];
        assert_eq!(verdicts(1, &rounds), [Verdict::Moving; 5]);
    }

    #[test]
    fn a_file_written_again_as_it_was_counts_from_the_first_time() {
        let write = || call("write_file", json!({"path": "a.py", "content": "x = 1\n"}));
        let rounds = [
            (write(), r#"{"bytes_written":6,"path":"a.py"}"#),
            (
                write(),
                r#"{"bytes_written":6,"note":"As it was.","path":"a.py"}"#,
            ),
            (
                write(),
                r#"{"bytes_written":6,"note":"As it was.","path":"a.py"}"#,
            ),
        ];
        assert_eq!(
            verdicts(4, &rounds),
            [
                Verdict::Moving,
                Verdict::Moving,
                repeating(Repeated::Calls, 2, 2),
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
                repeating(Repeated::Calls, 2, 1),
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
        let note = repeat_note(Repeated::Calls, 2, 4);
        assert!(note.contains("last 2 rounds"), "{note}");
        assert!(note.contains("4 more repeated rounds"), "{note}");
        assert!(repeat_note(Repeated::Calls, 5, 1).contains("1 more repeated round."));
        let note = repeat_note(Repeated::EditsOfNothing, 2, 1);
        for part in ["sent 3 edits", "another file", "1 more such edit."] {
            assert!(note.contains(part), "{part}: {note}");
        }
    }
}
