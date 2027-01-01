//! What a call does and what came of it, as data for one line.
//!
//! A front end lists the calls of a turn with a few words each. Which words
//! is its own choice; which argument says what a call does, and which
//! number in a result says how it went, is the same everywhere.
//!
//! Results are told apart by their shape, not by the tool's name, so a tool
//! from an MCP server that answers like `bash` or returns a `diff` reads
//! the same as the built-in one.

use std::path::Path;

use serde_json::Value;

use super::{make_safe, on_one_line};
use crate::approval::refusal::is_a_no;
use crate::policy::HOOK_REFUSED;
use crate::tools::plan::{plan_from_tool_call, UPDATE_PLAN_TOOL};

/// The arguments one of which says what a call does, the most telling
/// first. `words` is what an agent is told that is handed a task. `content`
/// comes last: a file write names its path, and a fact being saved has
/// nothing else to show.
const TELLING: [&str; 10] = [
    "command",
    "path",
    "file_path",
    "query",
    "expression",
    "url",
    "repository",
    "title",
    "words",
    "content",
];

/// What a call does, in one line. See [`headline`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Headline {
    /// The name of the argument that says it, such as `command`, `path` or
    /// `pattern`. `None` when none stands out: [`text`](Self::text) then
    /// holds all the arguments as JSON.
    pub argument: Option<String>,
    /// The argument's value, safe to show and on one line. It is not cut:
    /// a front end knows how much room it has.
    pub text: String,
    /// For a search, where it looks.
    pub within: Option<String>,
}

/// The argument that says what a call does.
///
/// ```
/// use acton_ai::approval::headline;
/// use serde_json::json;
///
/// let search = headline(&json!({ "pattern": "TODO", "path": "src" }));
/// assert_eq!(search.argument.as_deref(), Some("pattern"));
/// assert_eq!(search.text, "TODO");
/// assert_eq!(search.within.as_deref(), Some("src"));
/// ```
#[must_use]
pub fn headline(arguments: &Value) -> Headline {
    let everything = || Headline {
        argument: None,
        text: on_one_line(&arguments.to_string()),
        within: None,
    };
    let Value::Object(fields) = arguments else {
        return everything();
    };
    let text = |name: &str| {
        fields
            .get(name)
            .and_then(Value::as_str)
            .filter(|text| !text.trim().is_empty())
    };
    // A search names what it looks for and, often, where. The pattern is
    // the part the reader needs, so it leads and is never dropped for the
    // path: `grep` and `glob` both take the two together.
    if let (None, Some(pattern)) = (text("command"), text("pattern")) {
        return Headline {
            argument: Some("pattern".to_string()),
            text: on_one_line(pattern),
            within: text("path").map(on_one_line),
        };
    }
    // A task that is read has a number and no name yet.
    if let (1, Some(task)) = (fields.len(), fields.get("task").and_then(Value::as_u64)) {
        return Headline {
            argument: Some("task".to_string()),
            text: task.to_string(),
            within: None,
        };
    }
    // The steps of a plan are shown by themselves. What it is at says enough
    // here.
    if let Some(plan) = plan_from_tool_call(UPDATE_PLAN_TOOL, arguments) {
        let step = plan.next_open().or_else(|| plan.steps().last());
        return Headline {
            argument: Some("steps".to_string()),
            text: step.map_or_else(String::new, |step| on_one_line(step.title().as_str())),
            within: None,
        };
    }
    // One that is refused, as with a single step, is not for the reader to
    // decode either.
    if let Some(title) = first_step(fields) {
        return Headline {
            argument: Some("steps".to_string()),
            text: on_one_line(title),
            within: None,
        };
    }
    TELLING
        .iter()
        // A repository says what a call does only when it stands alone.
        .filter(|name| **name != "repository" || fields.len() == 1)
        .find_map(|name| Some((name, text(name)?)))
        .map_or_else(everything, |(name, text)| Headline {
            argument: Some((*name).to_string()),
            text: on_one_line(text),
            within: None,
        })
}

/// The first step of what looks like a plan and can't be read as one.
fn first_step(fields: &serde_json::Map<String, Value>) -> Option<&str> {
    let known = |name: &String| matches!(name.as_str(), "steps" | "note");
    let steps = fields.get("steps").filter(|_| fields.keys().all(known))?;
    steps.as_array()?.first()?.get("title")?.as_str()
}

/// What came of a call that has ended. See [`outcome`].
///
/// All text in it is safe to show.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Outcome {
    /// The tool did not do it.
    #[non_exhaustive]
    Failed {
        /// Why, without the words every failure starts with.
        reason: String,
    },
    /// The tool asked the person itself, as one does that starts a task, and
    /// they said no.
    Declined,
    /// A file was edited.
    #[non_exhaustive]
    Edited {
        /// How many lines came.
        added: usize,
        /// How many lines went.
        removed: usize,
    },
    /// A command ran to its end.
    #[non_exhaustive]
    Ran {
        /// How it ended. Anything but zero counts as failed.
        exit_code: i64,
    },
    /// Lines of a file were read.
    #[non_exhaustive]
    Read {
        /// The number of the first line read.
        first: u64,
        /// The number of the last.
        last: u64,
        /// How many the file has.
        total: u64,
    },
    /// A whole file was written.
    #[non_exhaustive]
    Wrote {
        /// How much.
        bytes: u64,
        /// How many lines, when the call says what it wrote.
        lines: Option<u64>,
    },
    /// Files or places in files were searched for.
    #[non_exhaustive]
    Matched {
        /// How many were found.
        matches: u64,
        /// In how many files, when the matches are places in files. `None`
        /// when they are the files themselves.
        files: Option<u64>,
        /// Whether there were more than the tool returned.
        more: bool,
    },
    /// A directory was listed.
    #[non_exhaustive]
    Listed {
        /// How many entries it has.
        entries: u64,
    },
    /// An address was fetched.
    #[non_exhaustive]
    Fetched {
        /// The HTTP status. 400 and above count as failed.
        status: u64,
        /// The size of what came back.
        bytes: Option<u64>,
    },
    /// Something was worked out.
    #[non_exhaustive]
    Calculated {
        /// The answer, as written.
        answer: String,
    },
    /// Saved facts were looked up.
    #[non_exhaustive]
    Recalled {
        /// How many were returned.
        facts: u64,
    },
    /// A fact was saved, corrected or forgotten.
    #[non_exhaustive]
    Fact {
        /// Which of the three, in the tool's own word, such as `saved`.
        done: String,
        /// The fact's id.
        id: String,
        /// What it says now, which is what later chats are told.
        content: String,
    },
    /// A search service answered.
    #[non_exhaustive]
    Searched {
        /// How many results it gave.
        results: u64,
    },
    /// An agent was handed one of a project's tasks, or the task was read.
    #[non_exhaustive]
    Task {
        /// The task's number.
        number: u64,
        /// Whose it is. `None` for an agent without a role.
        agent: Option<String>,
        /// How it stood when it was read. `None` when it was handed out.
        state: Option<String>,
        /// The name of the folder that it works in, when it was handed out in
        /// a project with several.
        folder: Option<String>,
    },
    /// The model wrote down its steps, or how far it is with them.
    #[non_exhaustive]
    Planned {
        /// How many steps are done.
        done: usize,
        /// How many there are.
        steps: usize,
    },
    /// A project's tasks were listed.
    #[non_exhaustive]
    Tasks {
        /// How many there are.
        tasks: u64,
    },
    /// The agents were listed that a project's tasks can be handed to.
    #[non_exhaustive]
    Team {
        /// How many there are.
        agents: u64,
    },
    /// The tool answered with text.
    #[non_exhaustive]
    Said {
        /// The first line with something on it. Empty when there is none.
        first: String,
        /// How many lines have something on them.
        lines: u64,
    },
    /// The tool worked, and nothing in its result says more in a word.
    #[non_exhaustive]
    Done {
        /// The runtime's own short summary of the result.
        summary: String,
    },
}

impl Outcome {
    /// Whether the call counts as failed. A command that exited with an
    /// error and a page that was refused do, although the tool worked.
    #[must_use]
    pub fn failed(&self) -> bool {
        match self {
            Self::Failed { .. } | Self::Declined => true,
            Self::Ran { exit_code } => *exit_code != 0,
            Self::Fetched { status, .. } => *status >= 400,
            _ => false,
        }
    }
}

/// What came of a call that was made with `arguments` and ended with
/// `summary` and, when the runtime kept it, `output`.
///
/// These are the fields of [`LLMStreamToolResult`], live or saved.
///
/// [`LLMStreamToolResult`]: crate::messages::LLMStreamToolResult
///
/// ```
/// use acton_ai::approval::{outcome, Outcome};
/// use serde_json::json;
///
/// let output = json!({ "exit_code": 1, "stdout": "", "stderr": "no such file" });
/// let ended = outcome(&json!({ "command": "ls x" }), true, "", Some(&output));
/// assert!(matches!(ended, Outcome::Ran { exit_code: 1, .. }));
/// assert!(ended.failed());
/// ```
#[must_use]
pub fn outcome(arguments: &Value, success: bool, summary: &str, output: Option<&Value>) -> Outcome {
    if !success {
        // The reason in full when there is one: the summary is cut short.
        let said = output.and_then(Value::as_str).unwrap_or(summary);
        let reason = said
            .split_once("execution failed: ")
            .map_or(said, |(_, why)| why);
        let reason = reason.strip_prefix(HOOK_REFUSED).unwrap_or(reason);
        return Outcome::Failed {
            reason: make_safe(reason),
        };
    }
    let known = match output {
        Some(Value::Object(fields)) => of_fields(arguments, fields),
        Some(Value::String(text)) if is_a_no(text) => Some(Outcome::Declined),
        Some(Value::String(text)) => Some(of_text(text)),
        _ => None,
    };
    known.unwrap_or_else(|| Outcome::Done {
        summary: make_safe(summary),
    })
}

fn of_fields(arguments: &Value, fields: &serde_json::Map<String, Value>) -> Option<Outcome> {
    let number = |key: &str| fields.get(key).and_then(Value::as_u64);
    let text = |key: &str| fields.get(key).and_then(Value::as_str);
    let list = |key: &str| fields.get(key).and_then(Value::as_array);

    if let Some(diff) = text("diff").and_then(Diff::read) {
        return Some(Outcome::Edited {
            added: diff.added,
            removed: diff.removed,
        });
    }
    if let Some(exit_code) = fields.get("exit_code").and_then(Value::as_i64) {
        return Some(Outcome::Ran { exit_code });
    }
    if let (Some(total), Some(first), Some(last)) = (
        number("total_lines"),
        number("start_line"),
        number("end_line"),
    ) {
        return Some(Outcome::Read { first, last, total });
    }
    if let Some(bytes) = number("bytes_written") {
        let written = arguments.get("content").and_then(Value::as_str);
        return Some(Outcome::Wrote {
            bytes,
            lines: written.map(|content| content.lines().count() as u64),
        });
    }
    if let Some(matches) = list("matches") {
        let mut files: Vec<&str> = matches
            .iter()
            .filter_map(|found| found.get("file").and_then(Value::as_str))
            .collect();
        files.sort_unstable();
        files.dedup();
        return Some(Outcome::Matched {
            matches: matches.len() as u64,
            files: (!files.is_empty()).then_some(files.len() as u64),
            more: fields.get("truncated").and_then(Value::as_bool) == Some(true),
        });
    }
    if let Some(entries) = list("entries") {
        return Some(Outcome::Listed {
            entries: entries.len() as u64,
        });
    }
    if let Some(status) = number("status_code") {
        return Some(Outcome::Fetched {
            status,
            bytes: number("body_length"),
        });
    }
    if let Some(answer) = text("formatted") {
        return Some(Outcome::Calculated {
            answer: make_safe(answer),
        });
    }
    if let (Some(facts), Some(_)) = (list("facts"), number("found")) {
        return Some(Outcome::Recalled {
            facts: facts.len() as u64,
        });
    }
    if let (Some(done), Some(id), Some(content)) = (text("result"), text("id"), text("content")) {
        return Some(Outcome::Fact {
            done: on_one_line(done),
            id: on_one_line(id),
            content: make_safe(content),
        });
    }
    let plan = fields.get("plan");
    if let Some(plan) = plan.and_then(|plan| plan_from_tool_call(UPDATE_PLAN_TOOL, plan)) {
        return Some(Outcome::Planned {
            done: plan.completed_count(),
            steps: plan.step_count(),
        });
    }
    let by = text("provider").or_else(|| text("handed_out_by"));
    if let (Some(number), Some(agent), Some(_)) = (number("task"), fields.get("agent"), by) {
        let is_read = fields.contains_key("asked");
        return Some(Outcome::Task {
            number,
            agent: agent.as_str().map(on_one_line),
            state: text("state").filter(|_| is_read).map(on_one_line),
            folder: text("folder").filter(|_| !is_read).map(|folder| {
                let name = Path::new(folder).file_name();
                name.map_or_else(
                    || on_one_line(folder),
                    |name| on_one_line(&name.to_string_lossy()),
                )
            }),
        });
    }
    if let (Some(tasks), Some(_)) = (list("tasks"), text("spent")) {
        return Some(Outcome::Tasks {
            tasks: tasks.len() as u64,
        });
    }
    if let Some(agents) = list("team") {
        return Some(Outcome::Team {
            agents: agents.len() as u64,
        });
    }
    list("results").map(|results| Outcome::Searched {
        results: results.len() as u64,
    })
}

fn of_text(text: &str) -> Outcome {
    let mut rows = text.lines().filter(|row| !row.trim().is_empty());
    let first = rows.next().map(make_safe).unwrap_or_default();
    let lines = if first.is_empty() {
        0
    } else {
        rows.count() as u64 + 1
    };
    Outcome::Said { first, lines }
}

/// A unified diff, read back into rows.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Diff {
    pub(crate) added: usize,
    pub(crate) removed: usize,
    pub(crate) rows: Vec<DiffRow>,
}

/// One row of a [`Diff`], with its line's number in the file.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum DiffRow {
    /// Lines were left out between this place and the last.
    Gap,
    Same(usize, String),
    Removed(usize, String),
    Added(usize, String),
}

impl Diff {
    /// `None` when `text` is not a unified diff with something in it.
    pub(crate) fn read(text: &str) -> Option<Self> {
        let mut diff = Self {
            added: 0,
            removed: 0,
            rows: Vec::new(),
        };
        // The number of the next line on each side, once a hunk has begun.
        let mut at: Option<(usize, usize)> = None;
        for row in text.lines() {
            if let Some(header) = row.strip_prefix("@@ ") {
                let mut starts = header.split(' ').map(|range| {
                    range
                        .trim_start_matches(['-', '+'])
                        .split(',')
                        .next()
                        .and_then(|start| start.parse::<usize>().ok())
                });
                let (old, new) = (starts.next()??, starts.next()??);
                if at.is_some() {
                    diff.rows.push(DiffRow::Gap);
                }
                at = Some((old, new));
                continue;
            }
            let Some((old, new)) = at.as_mut() else {
                continue;
            };
            if let Some(line) = row.strip_prefix('-') {
                diff.rows.push(DiffRow::Removed(*old, line.to_string()));
                diff.removed += 1;
                *old += 1;
            } else if let Some(line) = row.strip_prefix('+') {
                diff.rows.push(DiffRow::Added(*new, line.to_string()));
                diff.added += 1;
                *new += 1;
            } else if let Some(line) = row.strip_prefix(' ') {
                diff.rows.push(DiffRow::Same(*new, line.to_string()));
                *old += 1;
                *new += 1;
            }
        }
        (diff.added + diff.removed > 0).then_some(diff)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ended(output: Value) -> Outcome {
        outcome(&json!({}), true, "summary", Some(&output))
    }

    #[test]
    fn what_came_of_a_call_about_a_projects_tasks() {
        let started = json!({
            "task": 3, "agent": "tester", "provider": "local", "state": "x",
            "folder": "/work/client",
        });
        let read = json!({
            "task": 3, "agent": null, "handed_out_by": "you", "state": "at work", "asked": "x"
        });
        assert_eq!(
            ended(started),
            Outcome::Task {
                number: 3,
                agent: Some("tester".to_string()),
                state: None,
                folder: Some("client".to_string()),
            }
        );
        assert_eq!(
            ended(read),
            Outcome::Task {
                number: 3,
                agent: None,
                state: Some("at work".to_string()),
                folder: None,
            }
        );
        let steps = json!([
            { "title": "Look", "status": "completed" },
            { "title": "Write", "status": "in_progress" },
        ]);
        assert_eq!(
            ended(json!({ "plan": { "steps": steps }, "unchanged": false })),
            Outcome::Planned { done: 1, steps: 2 }
        );
        let tasks = json!({ "tasks": [{ "task": 3 }], "spent": "$1" });
        assert_eq!(ended(tasks), Outcome::Tasks { tasks: 1 });
        assert_eq!(
            ended(json!({ "team": [{}, {}] })),
            Outcome::Team { agents: 2 }
        );
        for no in [
            crate::approval::refusal::NOT_STARTED.to_string(),
            crate::approval::refusal::declined_saying("start_task", "Too much."),
        ] {
            assert_eq!(ended(Value::from(no)), Outcome::Declined);
        }

        let words = headline(&json!({ "changes_files": true, "words": "Add\ntea." }));
        assert_eq!(words.text, "Add tea.");
        assert_eq!(headline(&json!({ "task": 3 })).text, "3");
    }

    #[test]
    fn a_headline_names_the_argument_that_says_what_a_call_does() {
        let of = |arguments: Value| {
            let headline = headline(&arguments);
            (headline.argument, headline.text, headline.within)
        };
        let named = |name: &str, text: &str| (Some(name.to_string()), text.to_string(), None);

        assert_eq!(
            of(json!({ "timeout": 5, "command": "cargo test\n  --all" })),
            named("command", "cargo test   --all")
        );
        assert_eq!(
            of(json!({ "path": "a.txt", "content": "text" })),
            named("path", "a.txt")
        );
        assert_eq!(
            of(json!({ "content": "a fact" })),
            named("content", "a fact")
        );
        assert_eq!(
            of(json!({ "repository": "a/b" })),
            named("repository", "a/b")
        );
        // Of a plan it is the step that it is at.
        let plan = |first: &str| {
            json!({ "steps": [
                { "title": "Look", "status": first },
                { "title": "Write", "status": "pending" },
            ] })
        };
        assert_eq!(of(plan("in_progress")), named("steps", "Look"));
        assert_eq!(of(plan("completed")), named("steps", "Write"));
        // Also when there is only one, which the tool refuses.
        let one = json!({ "steps": [{ "title": "Look" }] });
        assert_eq!(of(one), named("steps", "Look"));
        // Nothing stands out, or what would is empty: all of them.
        for arguments in [
            json!({ "foo": 1 }),
            json!({ "repository": "a/b", "tag": "v1" }),
            json!({ "command": " " }),
            json!("bare"),
        ] {
            assert_eq!(of(arguments.clone()), (None, arguments.to_string(), None));
        }
        // It cannot hide or redraw anything.
        assert_eq!(
            of(json!({ "command": "ls\u{3164}\u{1b}[2K" })),
            named("command", "ls\u{FFFD}\u{FFFD}[2K")
        );
    }

    #[test]
    fn a_result_is_told_by_its_shape() {
        assert_eq!(
            ended(json!({ "diff": "@@ -1 +1,2 @@\n-old\n+new\n+newer\n", "replacements": 1 })),
            Outcome::Edited {
                added: 2,
                removed: 1
            }
        );
        assert_eq!(
            ended(json!({ "total_lines": 40, "start_line": 3, "end_line": 9 })),
            Outcome::Read {
                first: 3,
                last: 9,
                total: 40
            }
        );
        assert_eq!(
            outcome(
                &json!({ "content": "a\nb\n" }),
                true,
                "",
                Some(&json!({ "bytes_written": 4 }))
            ),
            Outcome::Wrote {
                bytes: 4,
                lines: Some(2)
            }
        );
        assert_eq!(
            ended(json!({
                "matches": [{ "file": "a" }, { "file": "a" }, { "file": "b" }],
                "truncated": true
            })),
            Outcome::Matched {
                matches: 3,
                files: Some(2),
                more: true
            }
        );
        assert_eq!(
            ended(json!({ "matches": ["a", "b"] })),
            Outcome::Matched {
                matches: 2,
                files: None,
                more: false
            }
        );
        assert_eq!(
            ended(json!({ "entries": [] })),
            Outcome::Listed { entries: 0 }
        );
        assert_eq!(
            ended(json!({ "results": [{}, {}] })),
            Outcome::Searched { results: 2 }
        );
        assert_eq!(
            ended(json!("\nfirst\n\nsecond\n")),
            Outcome::Said {
                first: "first".to_string(),
                lines: 2
            }
        );
        for nothing in [json!({ "other": 1 }), json!(null)] {
            assert_eq!(
                ended(nothing),
                Outcome::Done {
                    summary: "summary".to_string()
                }
            );
        }
    }

    #[test]
    fn a_failure_is_told_apart_from_a_tool_that_worked() {
        let failed = outcome(
            &json!({}),
            false,
            "cut short",
            Some(&json!("tool 'x' execution failed: no\u{1b} file")),
        );
        assert_eq!(
            failed,
            Outcome::Failed {
                reason: "no\u{FFFD} file".to_string()
            }
        );
        assert!(failed.failed());
        let refusal = crate::policy::DenialReason::Callback {
            reason: "not on Fridays".to_string(),
        };
        assert_eq!(
            outcome(&json!({}), false, &refusal.to_string(), None),
            Outcome::Failed {
                reason: "not on Fridays".to_string()
            }
        );
        assert!(ended(json!({ "exit_code": 2 })).failed());
        assert!(!ended(json!({ "exit_code": 0 })).failed());
        assert!(ended(json!({ "status_code": 404 })).failed());
        assert!(!ended(json!({ "status_code": 200 })).failed());
    }
}
