//! What a system prompt says of tools, fitted to those a request offers.
//!
//! A chat can run as an agent that may use a few tools only. A model that is
//! told all the same that it can change files and run commands calls the
//! tools it has, again and again, and never says that it can't do what it
//! was asked. So what a prompt says of its tools is made where the request
//! is, from the tools in it.
//!
//! The text for a request that has every tool is the one it always was.

use std::path::{Path, PathBuf};

use crate::tools::builtins::{is_own_tool, EDIT_FILE_TOOL, WRITE_FILE_TOOL};

const READ_FILE: &str = "read_file";
const BASH: &str = "bash";

/// The tools that work in the folder of the chat.
const IN_THE_FOLDER: [&str; 7] = [
    READ_FILE,
    WRITE_FILE_TOOL,
    EDIT_FILE_TOOL,
    "list_directory",
    "glob",
    "grep",
    BASH,
];

/// The most tools that are named one by one. More of them make a list that
/// says less than the tools' own descriptions.
const MOST_NAMED: usize = 20;

/// What an application tells the model, with what it says of tools in parts
/// of their own.
///
/// Give it to the runtime with
/// [`ActonAIBuilder::tool_prompt`](crate::facade::ActonAIBuilder::tool_prompt),
/// and [`whole`](Self::whole) to a conversation, as its system prompt or in
/// it. Each request is then sent the parts that fit the tools it offers.
///
/// ```
/// use acton_ai::conversation::ToolPrompt;
///
/// let prompt = ToolPrompt::new("You are a helpful assistant.")
///     .tools_in("/work/shop")
///     .when(["list_skills"], "Look at the list of skills once.");
///
/// let every = ["read_file", "write_file", "edit_file", "bash", "list_skills"];
/// assert_eq!(prompt.offered(&every), prompt.whole());
///
/// let few = prompt.offered(&["calculate"]);
/// assert!(few.contains("`calculate`") && few.contains("or run commands"));
/// assert!(!few.contains("skills"));
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolPrompt {
    parts: Vec<Part>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Part {
    Always(String),
    /// What the tools can do, and in which folder.
    Tools(PathBuf),
    /// Said when the request offers each of these.
    When(Vec<String>, String),
    /// Said when the request offers any tool.
    WhenAny(String),
}

impl ToolPrompt {
    /// Begins with `opening`, which holds whatever tools there are.
    #[must_use]
    pub fn new(opening: impl Into<String>) -> Self {
        Self {
            parts: vec![Part::Always(opening.into())],
        }
    }

    /// Goes on with what the tools can do in `folder`, and what they can't.
    #[must_use]
    pub fn tools_in(self, folder: impl Into<PathBuf>) -> Self {
        self.with(Part::Tools(folder.into()))
    }

    /// Goes on with `text` where a request offers all of `tools`.
    #[must_use]
    pub fn when<S: Into<String>>(
        self,
        tools: impl IntoIterator<Item = S>,
        text: impl Into<String>,
    ) -> Self {
        let tools = tools.into_iter().map(Into::into).collect();
        self.with(Part::When(tools, text.into()))
    }

    /// Goes on with `text` where a request offers any tool at all.
    #[must_use]
    pub fn when_any(self, text: impl Into<String>) -> Self {
        self.with(Part::WhenAny(text.into()))
    }

    fn with(mut self, part: Part) -> Self {
        self.parts.push(part);
        self
    }

    /// The text for a request with every tool. This is what a system prompt
    /// holds, and what is replaced in it.
    #[must_use]
    pub fn whole(&self) -> String {
        self.said(|part| match part {
            Part::Always(text) | Part::When(_, text) | Part::WhenAny(text) => Some(text.clone()),
            Part::Tools(folder) => Some(every_tool(folder)),
        })
    }

    /// The text for a request that offers the tools of these names.
    #[must_use]
    pub fn offered(&self, names: &[&str]) -> String {
        let has = |tool: &String| names.contains(&tool.as_str());
        self.said(|part| match part {
            Part::Always(text) => Some(text.clone()),
            Part::Tools(folder) if Reach::of(names).is_full() => Some(every_tool(folder)),
            Part::Tools(folder) => Some(some_tools(names, Some(folder))),
            Part::When(tools, text) => tools.iter().all(has).then(|| text.clone()),
            Part::WhenAny(text) => (!names.is_empty()).then(|| text.clone()),
        })
    }

    fn said(&self, of: impl Fn(&Part) -> Option<String>) -> String {
        let said: Vec<String> = self.parts.iter().filter_map(of).collect();
        said.join(" ")
    }
}

/// What the tools of a request can do to the person's files and machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Reach {
    pub(super) reads: bool,
    pub(super) changes: bool,
    pub(super) runs: bool,
}

impl Reach {
    pub(super) fn of(names: &[&str]) -> Self {
        let has = |tool| names.contains(&tool);
        Self {
            reads: has(READ_FILE),
            changes: has(WRITE_FILE_TOOL) && has(EDIT_FILE_TOOL),
            runs: has(BASH),
        }
    }

    /// Whether they do all that a prompt says of tools in general.
    pub(super) const fn is_full(self) -> bool {
        self.reads && self.changes && self.runs
    }
}

fn every_tool(folder: &Path) -> String {
    format!(
        "You have tools that read and change files and run commands in the folder {}. Use paths \
         inside that folder.",
        folder.display()
    )
}

/// What to say of the tools `names` when they can't do everything: which
/// they are, what can't be done with them, and to say so in the answer.
///
/// The work comes first in the last sentence. A model that was asked to say
/// at once what it can't do went on without its tools, and got wrong what
/// they would have got right.
pub(super) fn some_tools(names: &[&str], folder: Option<&Path>) -> String {
    let which = match names {
        [] => "You have no tools in this chat.".to_string(),
        [only] => format!("You have one tool, `{only}`, and no other."),
        many if many.len() > MOST_NAMED => {
            "You have only the tools that this chat offers you.".to_string()
        }
        many => format!("You have these tools and no others: {}.", listed(many)),
    };
    let any_of = |tools: &[&str]| tools.iter().any(|tool| names.contains(tool));
    let mut said = vec![which];
    if let Some(folder) = folder.filter(|_| any_of(&IN_THE_FOLDER)) {
        let folder = folder.display();
        said.push(format!(
            "You work in the folder {folder}. Use paths inside that folder."
        ));
    }
    // What a tool of somebody else's can do is for its description to say.
    if names.iter().all(|name| is_own_tool(name)) {
        let cannot: Vec<&str> = [
            (&[READ_FILE, "grep", BASH][..], "read files"),
            // One of the two is enough to change one.
            (&[WRITE_FILE_TOOL, EDIT_FILE_TOOL, BASH], "change files"),
            (&[BASH], "run commands"),
        ]
        .into_iter()
        .filter_map(|(tools, what)| (!any_of(tools)).then_some(what))
        .collect();
        if !cannot.is_empty() {
            said.push(format!("You can't {}.", either(&cannot)));
        }
    }
    let more = match names {
        [] => "When a request needs that, say in your answer what you could not do.",
        _ => {
            "When a request needs more than that, first do the part your tools can do, and then \
             say in your answer what you could not do."
        }
    };
    said.push(more.to_string());
    said.join(" ")
}

/// `a`, `b` and `c`.
fn listed(names: &[&str]) -> String {
    let named: Vec<String> = names.iter().map(|name| format!("`{name}`")).collect();
    joined(&named, "and")
}

/// a, b or c.
pub(super) fn either(what: &[&str]) -> String {
    joined(what, "or")
}

fn joined<S: AsRef<str>>(items: &[S], last: &str) -> String {
    let items: Vec<&str> = items.iter().map(AsRef::as_ref).collect();
    match items.split_last() {
        None => String::new(),
        Some((only, [])) => (*only).to_string(),
        Some((end, before)) => format!("{} {last} {end}", before.join(", ")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EVERY: [&str; 6] = [
        "read_file",
        "write_file",
        "edit_file",
        "bash",
        "list_skills",
        "activate_skill",
    ];

    fn prompt() -> ToolPrompt {
        ToolPrompt::new("You are an assistant.")
            .tools_in("/work/shop")
            .when_any("The person sees every call.")
            .when(["read_file"], "Show pictures.")
            .when(["list_skills", "activate_skill"], "Look at the skills.")
    }

    #[test]
    fn with_every_tool_it_says_what_it_always_did() {
        let whole = "You are an assistant. You have tools that read and change files and run \
                     commands in the folder /work/shop. Use paths inside that folder. The person \
                     sees every call. Show pictures. Look at the skills.";
        assert_eq!(prompt().whole(), whole);
        assert_eq!(prompt().offered(&EVERY), whole);
        let more = [&EVERY[..], &["mcp__tickets__list"]].concat();
        assert_eq!(prompt().offered(&more), whole);
    }

    #[test]
    fn with_a_few_it_names_them_and_says_what_cannot_be_done() {
        let few = prompt().offered(&["calculate", "read_file"]);
        // Word for word what was tried with a small model: with other words
        // it did a sum in its head that `calculate` is there for.
        let told = "You have these tools and no others: `calculate` and `read_file`. You work in \
                    the folder /work/shop. Use paths inside that folder. You can't change files \
                    or run commands. When a request needs more than that, first do the part your \
                    tools can do, and then say in your answer what you could not do.";
        assert!(few.contains(told), "{few}");
        assert!(few.contains("The person sees every call. Show pictures."));
        assert!(!few.contains("skills"), "{few}");

        let one = prompt().offered(&["calculate"]);
        assert!(one.contains("one tool, `calculate`, and no other."));
        assert!(one.contains("You can't read files, change files or run commands."));
        assert!(
            !one.contains("/work/shop") && !one.contains("pictures"),
            "{one}"
        );

        // A command can do all the rest.
        let shell = prompt().offered(&["bash"]);
        assert!(!shell.contains("You can't"), "{shell}");
        // A new file can be written, and one that is there replaced.
        let writes = prompt().offered(&["write_file"]);
        assert!(writes.contains("You can't read files or run commands."));
    }

    #[test]
    fn with_none_it_says_so() {
        let none = prompt().offered(&[]);
        assert!(none.contains("You have no tools in this chat."));
        assert!(!none.contains("sees every call") && !none.contains("your tools can do"));
    }

    #[test]
    fn very_many_are_not_named_one_by_one() {
        let names: Vec<String> = (0..40).map(|at| format!("mcp__tickets__{at}")).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let many = prompt().offered(&names);
        assert!(!many.contains("mcp__tickets"), "{many}");
        // They may read files, for all we know.
        assert!(!many.contains("You can't"), "{many}");
        assert!(!many.contains("/work/shop"), "{many}");
    }
}
