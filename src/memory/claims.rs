//! An answer that speaks of a change to project memory no tool made.
//!
//! A model sometimes writes "I've noted that" and calls nothing. The prompt
//! tells it not to, and a prompt is a request. What the turn did is known
//! without asking the model: its calls and their results are in the
//! response. So a front end can say, under such an answer, that project
//! memory was not changed. That line states a fact about the turn and
//! nothing about what the model meant.
//!
//! The match is narrow on purpose. A line that shows under an answer about a
//! file the model did update would teach the person to ignore it, so a
//! sentence counts only when it speaks of memory by name, or uses the few
//! phrases that mean nothing else ("I've noted", "I'll remember") in a turn
//! that changed nothing by any other tool.

use crate::approval::needs_approval;
use crate::memory::MEMORY_WRITE_TOOLS;
use crate::stream::CollectedResponse;

/// What a front end says under an answer that claimed a change to project
/// memory in a turn that made none.
pub const MEMORY_UNCHANGED_NOTE: &str = "project memory was not changed";

/// Whether `response` says project memory changed and the turn changed none
/// of it.
///
/// Only for a chat that has the memory tools: in one without them the
/// answer is as wrong, and there is no project memory to speak of.
#[must_use]
pub fn claims_a_change_it_did_not_make(response: &CollectedResponse) -> bool {
    let ran = |names: &dyn Fn(&str) -> bool| {
        response
            .tool_calls
            .iter()
            .any(|call| call.result.is_ok() && names(&call.name))
    };
    // A save that found the fact already there ran, and changed nothing.
    let changed_memory = response.tool_calls.iter().any(|call| {
        MEMORY_WRITE_TOOLS.contains(&call.name.as_str())
            && call
                .result
                .as_ref()
                .is_ok_and(|answer| !crate::memory::changed_nothing(answer))
    });
    if changed_memory {
        return false;
    }
    // A turn that wrote a file or ran a command may well have "noted" or
    // "saved" something there. Then only a sentence that names memory
    // counts.
    let changed_elsewhere = ran(&|name| needs_approval(name));
    says_memory_changed(&response.text, changed_elsewhere)
}

/// Whether `answer` says, in so many words, that something was put into
/// project memory or changed there.
///
/// `changed_elsewhere` is whether the turn changed anything by a tool that
/// is not a memory tool. When it did, "I've noted that" may be about a
/// file, and only a sentence that names memory counts.
#[must_use]
pub fn says_memory_changed(answer: &str, changed_elsewhere: bool) -> bool {
    let mut in_code = false;
    for line in answer.lines() {
        // What is quoted as code is not the model speaking.
        if line.trim_start().starts_with("```") {
            in_code = !in_code;
            continue;
        }
        if in_code {
            continue;
        }
        let line = line.to_lowercase().replace('’', "'");
        for sentence in line.split_inclusive(['.', '!', '?', ';']) {
            if claims(sentence, changed_elsewhere) {
                return true;
            }
        }
    }
    false
}

/// Words that say the thing did not happen, was only offered, or is a
/// question.
const NOT_A_CLAIM: [&str; 22] = [
    " not ",
    "n't",
    "cannot",
    "unable",
    "declined",
    "nothing",
    "no change",
    "never",
    "without",
    "unless",
    "until",
    "once you",
    " if ",
    "would you",
    "should i",
    "shall i",
    "do you want",
    "i can ",
    "i could",
    "i need",
    "let me",
    "?",
];

/// Phrases that speak of memory whatever else the turn did. "Noted" by
/// itself is left out: it is also how one says "understood".
const FIRST_PERSON: [&str; 9] = [
    "i've noted",
    "i have noted",
    "i've made a note",
    "i have made a note",
    "i'll remember",
    "i will remember",
    "i've remembered",
    "i have remembered",
    "i'll keep that in mind",
];

/// What a sentence has to name before a plain "saved" or "updated" in it
/// is about memory.
const MEMORY_WORDS: [&str; 3] = ["memory", "memories", "saved fact"];

/// What was done to it. "will" forms are not here: a promise to save is
/// not yet a claim, and the next turn can keep it.
const DONE: [&str; 12] = [
    "saved",
    "updated",
    "stored",
    "recorded",
    "added",
    "noted",
    "corrected",
    "changed",
    "removed",
    "deleted",
    "forgotten",
    "committed",
];

fn claims(sentence: &str, changed_elsewhere: bool) -> bool {
    let sentence = format!(" {} ", sentence.trim());
    if NOT_A_CLAIM.iter().any(|word| sentence.contains(word)) {
        return false;
    }
    let names_memory = MEMORY_WORDS.iter().any(|word| has_word(&sentence, word));
    if names_memory && DONE.iter().any(|word| has_word(&sentence, word)) {
        return true;
    }
    !changed_elsewhere && FIRST_PERSON.iter().any(|phrase| sentence.contains(phrase))
}

/// `word` in `sentence` with no letter on either side of it.
fn has_word(sentence: &str, word: &str) -> bool {
    sentence.match_indices(word).any(|(at, found)| {
        let before = sentence[..at].chars().next_back();
        let after = sentence[at + found.len()..].chars().next();
        !before.is_some_and(char::is_alphanumeric) && !after.is_some_and(char::is_alphanumeric)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{MEMORY_SAVE_TOOL, MEMORY_SEARCH_TOOL, MEMORY_UPDATE_TOOL};
    use crate::messages::StopReason;
    use crate::stream::ExecutedToolCall;
    use serde_json::json;

    fn answer(text: &str, calls: Vec<ExecutedToolCall>) -> CollectedResponse {
        let mut response = CollectedResponse::new(text.to_string(), StopReason::EndTurn, 0);
        response.tool_calls = calls;
        response
    }

    fn ran(name: &str) -> ExecutedToolCall {
        ExecutedToolCall::success("call_1", name, json!({}), json!({}))
    }

    fn refused(name: &str) -> ExecutedToolCall {
        ExecutedToolCall {
            id: "call_1".to_string(),
            name: name.to_string(),
            arguments: json!({}),
            result: Err("The user declined this call".to_string()),
        }
    }

    #[test]
    fn an_answer_that_says_it_noted_something_and_called_nothing_is_caught() {
        for said in [
            "I've noted that the next release is Grey Wagtail.",
            "Got it. I have noted your preference for tabs.",
            "I’ll remember that you deploy on Fridays.",
            "I've updated the project memory: the release is Grey Wagtail.",
            "The fact has been saved to memory.",
            "Done! Memory updated.",
            "Understood.\n\nI've made a note of it.",
        ] {
            assert!(
                claims_a_change_it_did_not_make(&answer(said, Vec::new())),
                "{said}"
            );
        }
    }

    #[test]
    fn a_turn_that_changed_memory_is_left_alone() {
        let said = "I've noted that the next release is Grey Wagtail.";
        for tool in [MEMORY_SAVE_TOOL, MEMORY_UPDATE_TOOL] {
            assert!(!claims_a_change_it_did_not_make(&answer(
                said,
                vec![ran(tool)]
            )));
        }
        // A search changes nothing, and neither does a call that was
        // declined or failed.
        assert!(claims_a_change_it_did_not_make(&answer(
            said,
            vec![ran(MEMORY_SEARCH_TOOL)]
        )));
        assert!(claims_a_change_it_did_not_make(&answer(
            said,
            vec![refused(MEMORY_SAVE_TOOL)]
        )));
    }

    #[test]
    fn a_save_that_found_the_fact_already_there_changed_nothing() {
        // From the live trial: the save answered "already saved, nothing
        // changed" and the model said it had updated the project memory.
        let already = ExecutedToolCall::success(
            "call_1",
            MEMORY_SAVE_TOOL,
            json!({}),
            json!({ "result": "already saved, nothing changed" }),
        );
        let said = "I've updated the project memory.";
        assert!(claims_a_change_it_did_not_make(&answer(
            said,
            vec![already]
        )));
    }

    #[test]
    fn an_answer_about_a_file_it_changed_is_not_about_memory() {
        // The turn wrote a file: "noted" and "saved" may be about it.
        for said in [
            "I've noted that in NOTES.md.",
            "I've updated the README and saved the file.",
            "I'll remember to run the tests; the config is updated.",
        ] {
            assert!(
                !claims_a_change_it_did_not_make(&answer(said, vec![ran("edit_file")])),
                "{said}"
            );
        }
        // It still counts when the sentence names memory.
        assert!(claims_a_change_it_did_not_make(&answer(
            "I've updated the README and saved that to memory.",
            vec![ran("write_file")]
        )));
        // Reading is not changing.
        assert!(claims_a_change_it_did_not_make(&answer(
            "I've noted that.",
            vec![ran("read_file")]
        )));
    }

    #[test]
    fn what_is_not_a_claim_is_not_caught() {
        for said in [
            // Nothing about memory at all.
            "The function is updated in place and the result is saved to disk.",
            "Noted. I'll use tabs from here on.",
            "Updated the plan: two steps left.",
            // It says the change did not happen.
            "I have not saved that to memory.",
            "You declined, so the memory was not updated.",
            "I couldn't update the project memory.",
            "Nothing was changed in memory.",
            // An offer or a question.
            "Would you like that saved to memory?",
            "I can save that to memory if you like.",
            "Should I update the saved fact?",
            "Let me know and the memory can be updated.",
            // About memory, with nothing done to it.
            "Project memory says the next release is Blue Heron.",
            "The process ran out of memory and was stopped.",
            "The memory leak is in the parser.",
            // Words that only contain the ones looked for.
            "The memoryless channel was added to the model.",
            // Shown as code, not said.
            "```\nI've noted that\nmemory updated\n```",
            "",
        ] {
            assert!(
                !claims_a_change_it_did_not_make(&answer(said, Vec::new())),
                "{said}"
            );
        }
    }
}
