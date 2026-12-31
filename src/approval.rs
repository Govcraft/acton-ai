//! What an application needs to put a tool call in front of a person.
//!
//! The library decides *that* a call needs a yes: the tool-approval hook
//! ([`ActonAIBuilder::on_tool_approval`]) is asked before the call runs.
//! How the question looks belongs to the application, a terminal or a
//! window. What is the same for all of them lives here:
//!
//! - [`needs_approval`]: which tools can change something.
//! - [`question_parts`]: the call as labelled parts, with the model's text
//!   made safe to show and long values cut the same way everywhere.
//!   [`call_parts`] does the same for a call that is not waiting, such as a
//!   saved one, with your own [`Limits`] or in full.
//! - [`headline`] and [`outcome`]: what a call does and what came of it, as
//!   data for a line of your own.
//! - [`refusal`]: what the model is told when a call does not run.
//! - [`desk`]: the actor that decides each call by the run's approval mode,
//!   and puts one question at a time in front of the person.
//!
//! These say what is there to show. The screen, the layout and the words
//! around it are the front end's: the `acton-ai` command line draws its
//! questions and its tool lines from the same parts.
//!
//! [`ActonAIBuilder::on_tool_approval`]: crate::facade::ActonAIBuilder::on_tool_approval

pub mod desk;

use crate::conversation::EXIT_CONVERSATION_TOOL;
use crate::extract::STRUCTURED_OUTPUT_TOOL;
use crate::memory::{MEMORY_FORGET_TOOL, MEMORY_SAVE_TOOL, MEMORY_SEARCH_TOOL, MEMORY_UPDATE_TOOL};
use crate::policy::ToolInvocation;
use crate::tools::builtins::{EDIT_FILE_TOOL, GET_CONTEXT_REMAINING_TOOL, WRITE_FILE_TOOL};
use std::collections::HashMap;
use std::time::Duration;

mod outcome;

pub use outcome::{headline, outcome, Headline, Outcome};
pub(crate) use outcome::{Diff, DiffRow};

/// Tools that only read, compute, or talk to the harness itself.
///
/// Everything else waits for approval: shell commands, file writes, network
/// fetches, and every MCP or custom tool, whose effects nobody here can know.
const READ_ONLY_TOOLS: &[&str] = &[
    "read_file",
    "list_directory",
    "glob",
    "grep",
    "calculate",
    "update_plan",
    "list_skills",
    "activate_skill",
    GET_CONTEXT_REMAINING_TOOL,
    EXIT_CONVERSATION_TOOL,
    STRUCTURED_OUTPUT_TOOL,
    // A search reads, and can ask only the one service the operator's
    // config names. `web_fetch` waits because it can POST to any address.
    crate::tools::builtins::WEB_SEARCH_TOOL,
    // Reads one public route on GitHub's API for a repository the model
    // names. That tells GitHub less than a search query tells a search
    // service, and no key goes with it.
    crate::tools::builtins::LATEST_RELEASE_TOOL,
    // Looking a saved fact up changes nothing. Saving, correcting and
    // forgetting one change what every later chat is told, so they wait.
    MEMORY_SEARCH_TOOL,
    // What the chat runs with and where each value came from. It reads
    // and shows no key. A proposal it carries changes nothing either:
    // the settings keeper puts it to the person on the screen, in every
    // approval mode, and acts only on their answer.
    SETTINGS_TOOL,
];

/// The tool a chat gives its model to look up the chat's own settings and
/// the configuration file they come from.
pub const SETTINGS_TOOL: &str = "acton_settings";

/// Whether a call to this tool has to be approved before it runs.
#[must_use]
pub fn needs_approval(tool_name: &str) -> bool {
    !READ_ONLY_TOOLS.contains(&tool_name)
}

/// Whether a tool changes the one file that its argument `path` names, and
/// nothing else.
pub(crate) fn is_file_tool(tool_name: &str) -> bool {
    matches!(tool_name, WRITE_FILE_TOOL | EDIT_FILE_TOOL)
}

/// Whether a tool is known to change files or what later chats are told. In
/// a conversation where the [plan comes first](desk::Guard::PlanFirst)
/// such a call is refused, and nobody is asked.
pub(crate) fn is_known_to_change(tool_name: &str, arguments: &serde_json::Value) -> bool {
    match tool_name {
        file_tool if is_file_tool(file_tool) => true,
        MEMORY_SAVE_TOOL | MEMORY_UPDATE_TOOL | MEMORY_FORGET_TOOL => true,
        // The tool also reads.
        SETTINGS_TOOL => arguments.get("propose").is_some_and(|it| !it.is_null()),
        _ => false,
    }
}

/// What the model is told when a call does not run.
///
/// Each sentence says that the call did not run and what to do instead, so
/// the model neither retries it nor reports work it did not do.
pub mod refusal {
    /// The person was asked and said no.
    ///
    /// A model often announces a change before the question about it comes
    /// up ("I've saved that"). After a no that sentence is on the screen and
    /// false, so the refusal says nothing changed and asks for a correction.
    ///
    /// The no is for one call. A tool result stays in a chat's history, so
    /// words that read as "this tool is off" keep a model from making a
    /// different call many turns later, and it then says the person declined
    /// something they were never asked about. Unlike [`not_approved`], which
    /// does hold for the run, this says that other calls go ahead.
    ///
    /// The order of the sentences is the one that did best when the text was
    /// replayed against a live model: with "do not retry" near the start the
    /// model asked again for the call it had just been refused. The turn
    /// does not rely on that. It refuses the same call again without asking,
    /// and then the model reads [`declined_already`].
    ///
    /// That check is triggered by this text: a front end whose approval hook
    /// answers a person's no with `ApprovalDecision::deny(declined(tool))`
    /// gets it, as one that answers `ApprovalDecision::Declined` does, and
    /// the person is asked once per call in a turn. A hook that refuses with
    /// any other reason is asked every time.
    #[must_use]
    pub fn declined(tool: &str) -> String {
        format!("The user declined this one `{tool}`{DECLINED}")
    }

    /// The person said no and wrote why, or what to do instead.
    ///
    /// Not [`declined`] with the words behind it. That text tells the model
    /// to wait for the person's next message, and replayed against a small
    /// live model it did wait, and never did what they had written. With
    /// this one it acted on their words in the same turn. Keep the wording
    /// unless another does better in such a replay.
    pub(crate) fn declined_saying(tool: &str, words: &str) -> String {
        format!(
            "This `{tool}`{SAID_NO}, and told you what to do instead. Their message is below. Follow it now and go \
             on with the task, making a new, changed call where one is needed. They are asked \
             about each call.\n\nThe user's message: {words}"
        )
    }

    /// The person said no to something that a project's coordinator wanted to
    /// start, without a word why.
    pub(crate) const NOT_STARTED: &str =
        "The user said no to this, so nothing was started. Don't ask for the same again.";

    const SAID_NO: &str = " call did not run and changed nothing: the user said no to it as it was";

    /// Whether what a tool returned says that the person was asked by the
    /// tool itself and said no.
    pub(crate) fn is_a_no(returned: &str) -> bool {
        returned == NOT_STARTED
            || (returned.starts_with("This `") && returned.contains(&format!("`{SAID_NO}")))
    }

    /// The model sent again, in the same turn, the call the person had just
    /// declined. They were not asked a second time.
    #[must_use]
    pub fn declined_already(tool: &str) -> String {
        format!("The user declined this same `{tool}`{DECLINED_ALREADY}")
    }

    /// Whether `reason` is [`declined`]: the person was asked and said no.
    #[must_use]
    pub fn is_declined(reason: &str) -> bool {
        reason.ends_with(DECLINED)
    }

    /// The call needs a yes and this run has nobody to ask.
    #[must_use]
    pub fn not_approved(tool: &str) -> String {
        format!("`{tool}`{NOT_APPROVED}")
    }

    /// The approval mode refuses every call that could change something.
    /// The person set it so, and can change it while the runtime runs.
    #[must_use]
    pub fn by_mode(tool: &str) -> String {
        format!("`{tool}`{BY_MODE}")
    }

    /// The person wants to read a plan before anything is changed.
    #[must_use]
    pub fn plan_first(tool: &str) -> String {
        format!("`{tool}`{PLAN_FIRST}")
    }

    /// Whether this is what a model is told when its call was refused
    /// because the person wants to read a plan first. The start of it is
    /// enough.
    #[must_use]
    pub fn is_plan_first(reason: &str) -> bool {
        let start = PLAN_FIRST.split_once(" before ").map(|(start, _)| start);
        start.is_some_and(|start| reason.contains(start))
    }

    /// The call needs a yes, and whoever gives it is not there now. That
    /// is not a no: the person was not asked, or went away first.
    #[must_use]
    pub fn unanswered(tool: &str) -> String {
        format!("`{tool}`{UNANSWERED}")
    }

    /// Whether `reason`, or a message that ends with it, says that the call
    /// needed a yes and there was nobody to give one: [`not_approved`] or
    /// [`unanswered`].
    pub(crate) fn is_for_want_of_a_yes(reason: &str) -> bool {
        reason.ends_with(NOT_APPROVED) || reason.ends_with(UNANSWERED)
    }

    /// Whatever decides approvals could not be reached. Nothing runs
    /// unapproved because the approval machinery broke.
    #[must_use]
    pub fn unavailable(tool: &str) -> String {
        format!("`{tool}`{UNAVAILABLE}")
    }

    /// The call is too long for a person to be shown in full, so nobody was
    /// asked. `bytes` is the size of its arguments and `most` what a call
    /// may take. See [`too_long_to_ask`](super::too_long_to_ask).
    #[must_use]
    pub fn too_long(tool: &str, bytes: usize, most: usize) -> String {
        format!(
            "`{tool}` was called with {bytes} bytes of arguments, and a person can be shown \
             {most} at most{TOO_LONG}"
        )
    }

    /// Whether `reason` is one of this module's refusals: a whole message
    /// to the model, which says what did not happen and what to do next.
    ///
    /// The gate sends such a reason to the model alone. A bare reason from
    /// another hook ("not on Fridays") gets the gate's own advice around it.
    #[must_use]
    pub fn is_whole_message(reason: &str) -> bool {
        [
            DECLINED,
            DECLINED_ALREADY,
            NOT_APPROVED,
            BY_MODE,
            PLAN_FIRST,
            UNANSWERED,
            UNAVAILABLE,
            TOO_LONG,
        ]
        .iter()
        .any(|rest| reason.ends_with(rest))
    }

    const DECLINED: &str = " call, so it did not run and changed nothing. Say that they \
        declined it, not that you could not do it, and if you said it was done, say it was \
        not. Their no was for this call only: any other call may be made as usual, and they \
        are asked each time. Do not retry this one now. Answer them and wait for their next \
        message.";

    const DECLINED_ALREADY: &str = " call a moment ago, so they were not asked again and \
        it did not run. Their no stands until their next message. Answer them and wait for \
        it.";

    const NOT_APPROVED: &str = " is not approved for this run and there is nobody to ask, so \
        it did not run and will not later in this run. Do not retry it. Continue without it, \
        or say what you could not do.";

    const BY_MODE: &str = " did not run: the approval mode refuses every tool that can change \
        something. Do not retry it while that is so. Continue without it, or say what you could \
        not do.";

    const PLAN_FIRST: &str = " did not run and changed nothing: the person wants to read a plan \
        before anything is changed. Do not retry it now, and do not make the change another \
        way. Look around with the tools that only read. Then show them your plan with \
        `present_plan`, or write it as your answer if you have no such tool, and wait for \
        their yes.";

    const UNANSWERED: &str = " needs a yes and nobody is there to give one, so it did not run. \
        The person did not decline it. Do not retry it now. Continue without it, or say what \
        you could not do.";

    const UNAVAILABLE: &str = " could not be approved, so it did not run. Do not retry it. \
        Continue without it, or say what you could not do.";

    const TOO_LONG: &str = ". So nobody was asked, and it did not run. Do the same in several \
        smaller calls: write the first part of a long file, then add the rest in further calls.";
}

/// Longest stretch of one argument shown before a question.
pub const VALUE_MAX_CHARS: usize = 2000;

/// How much of a cut argument is taken from its end. A command's last words
/// can matter as much as its first, so both ends stay in view.
const TAIL_CHARS: usize = 500;

/// The most of one call's arguments, in bytes, shown in full when asked.
const WHOLE_MAX_BYTES: usize = 200_000;

/// The arguments that say what a call does, shown before the others.
const LEADING: [&str; 6] = ["command", "path", "file_path", "url", "pattern", "query"];

/// The most rows of a change shown before a question.
pub const CHANGE_ROWS: usize = 80;

/// How many of those rows are taken from the end of a longer change.
const CHANGE_TAIL_ROWS: usize = 20;

/// The longest `similar` may spend comparing the two texts of an edit. Past
/// it the comparison is coarser, never wrong: every removed and every added
/// line is still shown.
const COMPARE_FOR: Duration = Duration::from_millis(200);

/// The longest row of a change shown before a question. A minified file is
/// one line, and must not fill the view.
const ROW_MAX_CHARS: usize = 400;

/// How much of a cut row is taken from its end.
const ROW_TAIL_CHARS: usize = 100;

// The longest fact there can be fits a row, so a person who says yes to a
// fact has read all of it. A limit raised past the row fails the build.
const _: () = assert!(crate::memory::facts::MAX_FACT_CHARS <= ROW_MAX_CHARS);

/// How much of a call [`call_parts`] gives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Extent {
    /// What is longer than the [`Limits`] keeps its start and its end.
    Short,
    /// All of it, because the person asked. A call past
    /// [`Limits::whole_bytes`] is shortened all the same, and
    /// [`Showing::TooLong`] says so.
    Whole,
}

/// Where a front end cuts what is long. The defaults are the ones of
/// [`question_parts`]; change the fields that do not suit your screen.
///
/// ```
/// use acton_ai::approval::Limits;
///
/// let mut limits = Limits::default();
/// limits.rows = 30;
/// limits.tail_rows = 10;
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Limits {
    /// The longest argument shown whole, in characters.
    pub value_chars: usize,
    /// How many of those are taken from the end of a longer one.
    pub value_tail_chars: usize,
    /// The most rows of a change shown.
    pub rows: usize,
    /// How many of those are taken from the end of a longer change.
    pub tail_rows: usize,
    /// The longest row of a change shown whole, in characters.
    pub row_chars: usize,
    /// How many of those are taken from the end of a longer row.
    pub row_tail_chars: usize,
    /// The most a call's arguments may take, in bytes, to be shown in full
    /// at all.
    pub whole_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            value_chars: VALUE_MAX_CHARS,
            value_tail_chars: TAIL_CHARS,
            rows: CHANGE_ROWS,
            tail_rows: CHANGE_TAIL_ROWS,
            row_chars: ROW_MAX_CHARS,
            row_tail_chars: ROW_TAIL_CHARS,
            whole_bytes: WHOLE_MAX_BYTES,
        }
    }
}

/// How much of a call a [`QuestionParts`] holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Showing {
    /// All of it.
    All,
    /// Its long parts keep their start and their end. [`Extent::Whole`]
    /// gives the rest.
    Shortened,
    /// Not all of it, and [`Extent::Whole`] would not give it either: the
    /// arguments take this many bytes, more than [`Limits::whole_bytes`].
    /// A call that waits for a yes is refused then: see
    /// [`too_long_to_ask`].
    TooLong {
        /// The size of the arguments.
        bytes: usize,
    },
}

/// A call as a person is shown it, in parts with their names.
///
/// Every argument of the call is here. Nothing is left out because another
/// argument looked more important: a file write shows what it writes as well
/// as where, and a command shows the directory it runs in. All text has
/// been through [`make_safe`], and what is too long to show whole keeps its
/// start and its end and says how much is missing.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct QuestionParts {
    /// The arguments by name, the ones that say what the call does first
    /// (`command`, `path`, `url`). The two texts of an edit and the content
    /// of a file write are not here when [`change`](Self::change) shows
    /// them. Arguments that are not a JSON object come as one field with
    /// an empty label.
    pub fields: Vec<Field>,
    /// What a file edit or a file write would change, line by line.
    pub change: Option<Change>,
    /// The tool's name, on one line.
    pub tool: String,
    /// How much of the call this is.
    pub showing: Showing,
    /// Whether the call has parts that [`Extent::Short`] shortens. With
    /// [`Showing::All`] it says that there is a shorter form to go back to.
    pub long: bool,
}

impl QuestionParts {
    /// The fields as text. See [`fields_text`].
    #[must_use]
    pub fn fields_text(&self) -> String {
        fields_text(&self.fields)
    }
}

/// Fields as text, one `name: value` to a line, with a value of several
/// lines under its name. No fields at all reads `(no arguments)`.
#[must_use]
pub fn fields_text(fields: &[Field]) -> String {
    if fields.is_empty() {
        return "(no arguments)".to_string();
    }
    fields
        .iter()
        .map(
            |field| match (field.label.is_empty(), field.text.contains('\n')) {
                (true, _) => field.text.clone(),
                (false, true) => format!("{}:\n{}", field.label, field.text),
                (false, false) => format!("{}: {}", field.label, field.text),
            },
        )
        .collect::<Vec<_>>()
        .join("\n")
}

/// Every argument of the call as a field, the texts of an edit and the
/// content of a file write among them, as the model sent them.
///
/// For a place with no room to draw a change, such as a question on one
/// terminal line. [`question_parts`] draws the change instead.
#[must_use]
pub fn question_fields(invocation: &ToolInvocation) -> Vec<Field> {
    call_fields(&invocation.arguments)
}

/// [`question_fields`] for a call that is known by its arguments, such as an
/// [`AskedCall`](crate::session::asked::AskedCall).
///
/// ```
/// use acton_ai::approval::{call_fields, fields_text};
///
/// let fields = call_fields(&serde_json::json!({ "id": 7, "tier": "gold" }));
/// assert_eq!(fields_text(&fields), "id: 7\ntier: gold");
/// ```
#[must_use]
pub fn call_fields(arguments: &serde_json::Value) -> Vec<Field> {
    let mut cutter = Cutter::new(Extent::Short, Limits::default());
    match arguments {
        serde_json::Value::Object(fields) => fields_of(fields, &[], &mut cutter),
        bare => vec![cutter.field(String::new(), bare)],
    }
}

/// The arguments by name, apart from `drawn`, the leading ones first.
fn fields_of(
    fields: &serde_json::Map<String, serde_json::Value>,
    drawn: &[&str],
    cutter: &mut Cutter,
) -> Vec<Field> {
    let mut names: Vec<&String> = fields
        .keys()
        .filter(|name| !drawn.contains(&name.as_str()))
        .collect();
    // Stable, so the rest stay in the order the map holds them.
    names.sort_by_key(|name| !LEADING.contains(&name.as_str()));
    names
        .into_iter()
        .map(|name| cutter.field(on_one_line(name), &fields[name]))
        .collect()
}

/// One argument of a call: its name and its value as text.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Field {
    /// The argument's name, on one line.
    pub label: String,
    /// Its value: a string as written, anything else as JSON. A value
    /// that was cut has its two ends here with a line between them that
    /// says how much is missing, so this text alone never passes for the
    /// whole value.
    pub text: String,
    /// The same two ends as data, for a front end with its own words for
    /// what is missing. `None` for a value that is here whole.
    pub cut: Option<Cut>,
}

/// The two ends of a text too long to show whole.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Cut {
    /// How it starts.
    pub start: String,
    /// How it ends.
    pub end: String,
    /// How many characters between the two are missing.
    pub hidden: usize,
    /// How many characters the whole text has.
    pub total: usize,
}

/// What a call would change in a file.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Change {
    /// The lines that go, come and stay, in the file's order. A long change
    /// keeps its start and its end around one [`ChangeKind::NotShown`] row.
    pub rows: Vec<ChangeRow>,
    /// Whether the call is an edit of part of a file, with a text to find
    /// and a text to put in its place.
    pub is_edit: bool,
    /// Whether the call writes a whole file. The rows are then the file's
    /// new content, all of them added ones, and whatever the file holds
    /// now is replaced: say so beside the rows, because nothing here shows
    /// what goes. No rows at all means the file is left empty.
    pub replaces_file: bool,
    /// Whether every line of the change is in `rows`, each in full. The
    /// person has then read the whole change.
    pub whole: bool,
    /// How many lines come, those left out of `rows` among them.
    pub added: usize,
    /// How many lines go, those left out of `rows` among them.
    pub removed: usize,
    /// How many lines are left out of `rows`. Their place is the
    /// [`ChangeKind::NotShown`] row.
    pub left_out: usize,
    /// Whether a line that goes and a line that comes look the same as
    /// shown and are not: they differ in a tab for a space, a space at the
    /// end, a missing last line break, or which unseen character was
    /// replaced. The rows alone cannot tell the person, so say it.
    pub looks_the_same: bool,
}

impl Change {
    /// What it takes to make `old` into `new`, line by line, as the question
    /// before an edit shows it. For any two texts a front end has, such as a
    /// file's content before and after a call.
    ///
    /// The rows are safe to show, like those of a question. Two long texts
    /// with little in common are compared only for a moment, and more lines
    /// can then come and go than have to.
    ///
    /// ```
    /// use acton_ai::approval::{Change, ChangeKind, Extent, Limits};
    ///
    /// let old = "one\ntwo\n";
    /// let new = "one\nthree\n";
    /// let change = Change::between(old, new, Extent::Whole, &Limits::default());
    /// let rows: Vec<_> = change
    ///     .rows
    ///     .iter()
    ///     .map(|row| (row.kind, row.text.as_str()))
    ///     .collect();
    /// assert_eq!(
    ///     rows,
    ///     [
    ///         (ChangeKind::Kept, "one"),
    ///         (ChangeKind::Removed, "two"),
    ///         (ChangeKind::Added, "three"),
    ///     ]
    /// );
    /// assert_eq!((change.added, change.removed), (1, 1));
    /// ```
    #[must_use]
    pub fn between(old: &str, new: &str, extent: Extent, limits: &Limits) -> Self {
        compared(old, new, true, &mut Cutter::new(extent, *limits))
    }

    /// The rows to show of a long text: what changed, with `around` of the
    /// lines that stay on each side of it to say where it is. The other lines
    /// that stay are only counted.
    ///
    /// A single line is never counted: it takes no more room than the words
    /// that would stand for it.
    ///
    /// ```
    /// use acton_ai::approval::{Change, ChangePart, Extent, Limits};
    ///
    /// let (old, new) = ("one\ntwo\nthree\nfour\n", "one\ntwo\nthree\n4\n");
    /// let change = Change::between(old, new, Extent::Whole, &Limits::default());
    /// let parts = change.folded(1);
    /// assert_eq!(parts[0], ChangePart::Same(2));
    /// assert!(matches!(parts[1], ChangePart::Row(row) if row.text == "three"));
    /// ```
    #[must_use]
    pub fn folded(&self, around: usize) -> Vec<ChangePart<'_>> {
        let mut parts = Vec::new();
        let mut at = 0;
        for run in self.rows.chunk_by(|one, next| one.kind == next.kind) {
            // Before the first change and after the last, only the side that
            // faces it needs lines around it.
            let before = if at == 0 { 0 } else { around };
            at += run.len();
            let after = if at == self.rows.len() { 0 } else { around };
            let same = run.len().saturating_sub(before.saturating_add(after));
            if same < 2 || run.iter().any(|row| row.kind != ChangeKind::Kept) {
                parts.extend(run.iter().map(ChangePart::Row));
                continue;
            }
            parts.extend(run[..before].iter().map(ChangePart::Row));
            parts.push(ChangePart::Same(same));
            parts.extend(run[run.len() - after..].iter().map(ChangePart::Row));
        }
        parts
    }
}

/// A part of a [folded](Change::folded) change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ChangePart<'a> {
    /// A line to show.
    Row(&'a ChangeRow),
    /// So many lines that are the same in both texts and near no change.
    Same(usize),
}

/// One line of a [`Change`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ChangeRow {
    /// What happens to the line.
    pub kind: ChangeKind,
    /// The line, or its start when [`cut`](Self::cut) is set. For a
    /// [`ChangeKind::NotShown`] row, the sentence that says how many lines
    /// are missing.
    pub text: String,
    /// Set for a line too long to show whole.
    pub cut: Option<CutRow>,
}

/// The part of a long line that follows its start.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct CutRow {
    /// Says how many characters are missing, to show between the two ends.
    pub note: String,
    /// The line's end.
    pub tail: String,
    /// How many characters are missing.
    pub hidden: usize,
    /// How many characters the whole line has.
    pub total: usize,
}

/// What happens to a line of a [`Change`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ChangeKind {
    /// The line goes.
    Removed,
    /// The line comes.
    Added,
    /// The line stays, shown for its place between the others.
    Kept,
    /// Stands for the middle rows of a change too long to show.
    NotShown,
}

/// The call as labelled parts, ready to draw, shortened to the default
/// [`Limits`]. [`call_parts`] takes other limits, or gives all of it.
///
/// The parts are worked out from the call's arguments alone. A call with
/// `old_string` and `new_string` is an edit and a call with `content` is a
/// file write, and either gets a [`Change`].
#[must_use]
pub fn question_parts(invocation: &ToolInvocation) -> QuestionParts {
    call_parts(
        &invocation.tool_name,
        &invocation.arguments,
        Extent::Short,
        &Limits::default(),
    )
}

/// Any call as labelled parts: one that waits for a yes, one that has run,
/// or one read back from a saved conversation.
///
/// [`QuestionParts::showing`] says whether this is all of the call.
///
/// ```
/// use acton_ai::approval::{call_parts, Extent, Limits, Showing};
/// use serde_json::json;
///
/// let arguments = json!({ "command": "x".repeat(5_000) });
/// let limits = Limits::default();
///
/// let short = call_parts("bash", &arguments, Extent::Short, &limits);
/// assert_eq!(short.showing, Showing::Shortened);
///
/// let whole = call_parts("bash", &arguments, Extent::Whole, &limits);
/// assert_eq!(whole.showing, Showing::All);
/// ```
#[must_use]
pub fn call_parts(
    tool_name: &str,
    arguments: &serde_json::Value,
    extent: Extent,
    limits: &Limits,
) -> QuestionParts {
    let bytes = size(arguments);
    let too_long = bytes > limits.whole_bytes;
    let extent = if too_long { Extent::Short } else { extent };
    let mut cutter = Cutter::new(extent, *limits);

    let (fields, change) = match arguments {
        serde_json::Value::Object(fields) => {
            let text = |name: &str| fields.get(name).and_then(serde_json::Value::as_str);
            let (change, drawn): (Option<Change>, &[&str]) =
                match (text("old_string"), text("new_string"), text("content")) {
                    (Some(old), Some(new), _) => (
                        Some(compared(old, new, true, &mut cutter)),
                        &["old_string", "new_string"],
                    ),
                    (_, _, Some(content)) => (
                        Some(compared("", content, false, &mut cutter)),
                        &["content"],
                    ),
                    _ => (None, &[]),
                };
            (fields_of(fields, drawn, &mut cutter), change)
        }
        bare => (vec![cutter.field(String::new(), bare)], None),
    };

    QuestionParts {
        fields,
        change,
        tool: on_one_line(tool_name),
        showing: match (too_long, cutter.long, extent) {
            (true, _, _) => Showing::TooLong { bytes },
            (false, true, Extent::Short) => Showing::Shortened,
            (false, _, _) => Showing::All,
        },
        long: cutter.long,
    }
}

/// The refusal for a call nobody can be asked about, because no front end
/// would show all of it: its arguments take more than
/// [`Limits::whole_bytes`]. `None` for every other call.
///
/// Ask this before putting a call to a person, and deny the call with the
/// answer. A person who cannot read what they allow has not allowed it. The
/// text tells the model to make smaller calls, and does not count as the
/// person's no.
///
/// ```
/// use acton_ai::approval::{refusal, too_long_to_ask, Limits};
/// use serde_json::json;
///
/// let limits = Limits::default();
/// let write = |bytes: usize| json!({ "path": "a.txt", "content": "x".repeat(bytes) });
/// assert_eq!(too_long_to_ask("write_file", &write(100_000), &limits), None);
///
/// let refused = too_long_to_ask("write_file", &write(250_000), &limits).unwrap();
/// assert!(!refusal::is_declined(&refused));
/// ```
#[must_use]
pub fn too_long_to_ask(
    tool_name: &str,
    arguments: &serde_json::Value,
    limits: &Limits,
) -> Option<String> {
    let bytes = size(arguments);
    (bytes > limits.whole_bytes)
        .then(|| refusal::too_long(&on_one_line(tool_name), bytes, limits.whole_bytes))
}

/// How many bytes a call's arguments take as text.
fn size(arguments: &serde_json::Value) -> usize {
    let of = |value: &serde_json::Value| match value {
        serde_json::Value::String(text) => text.len(),
        other => other.to_string().len(),
    };
    match arguments {
        serde_json::Value::Object(fields) => fields
            .iter()
            .map(|(name, value)| name.len() + of(value))
            .sum(),
        other => of(other),
    }
}

/// The two ends of `text`, `most` characters in all and `tail` of them from
/// its end. `None` when it is no longer than that.
pub(crate) fn two_ends(text: &str, most: usize, tail: usize) -> Option<Cut> {
    let total = text.chars().count();
    if total <= most {
        return None;
    }
    let tail = tail.min(most);
    Some(Cut {
        start: text.chars().take(most - tail).collect(),
        end: text.chars().skip(total - tail).collect(),
        hidden: total - most,
        total,
    })
}

/// Shortens what is long, and remembers whether anything was.
struct Cutter {
    extent: Extent,
    limits: Limits,
    /// Whether something was longer than the limits, cut or not.
    long: bool,
}

impl Cutter {
    fn new(extent: Extent, limits: Limits) -> Self {
        Self {
            extent,
            limits,
            long: false,
        }
    }

    /// The two ends of `text` when it has more than `most` characters and
    /// is to be shortened.
    fn cut(&mut self, text: &str, most: usize, tail: usize) -> Option<Cut> {
        let cut = two_ends(text, most, tail)?;
        self.long = true;
        (self.extent == Extent::Short).then_some(cut)
    }

    /// One argument: a string as written, anything else as JSON.
    fn field(&mut self, label: String, value: &serde_json::Value) -> Field {
        let text = match value {
            serde_json::Value::String(text) => make_safe(text),
            other => make_safe(
                &serde_json::to_string_pretty(other).unwrap_or_else(|_| other.to_string()),
            ),
        };
        let cut = self.cut(&text, self.limits.value_chars, self.limits.value_tail_chars);
        let text = match &cut {
            None => text,
            Some(cut) => format!(
                "{}\n[... {} of {} characters not shown ...]\n{}",
                cut.start, cut.hidden, cut.total, cut.end
            ),
        };
        Field { label, text, cut }
    }

    /// One line of a change, as it was written.
    fn row(&mut self, kind: ChangeKind, text: &str) -> ChangeRow {
        let text = make_safe(text.strip_suffix('\n').unwrap_or(text));
        match self.cut(&text, self.limits.row_chars, self.limits.row_tail_chars) {
            None => ChangeRow {
                kind,
                text,
                cut: None,
            },
            Some(cut) => ChangeRow {
                kind,
                text: cut.start,
                cut: Some(CutRow {
                    note: format!(
                        " [... {} of {} characters not shown ...] ",
                        cut.hidden, cut.total
                    ),
                    tail: cut.end,
                    hidden: cut.hidden,
                    total: cut.total,
                }),
            },
        }
    }

    /// The rows of a change, or its start and its end around a row that
    /// says how many are not shown. With them, how many that is.
    fn rows(&mut self, mut rows: Vec<ChangeRow>) -> (Vec<ChangeRow>, usize) {
        let (total, most) = (rows.len(), self.limits.rows);
        if total <= most {
            return (rows, 0);
        }
        self.long = true;
        if self.extent == Extent::Whole {
            return (rows, 0);
        }
        let tail = self.limits.tail_rows.min(most);
        let end = rows.split_off(total - tail);
        rows.truncate(most - tail);
        let hidden = total - most;
        rows.push(ChangeRow {
            kind: ChangeKind::NotShown,
            text: format!("[... {hidden} of {total} lines not shown ...]"),
            cut: None,
        });
        rows.extend(end);
        (rows, hidden)
    }
}

/// Two texts line by line: what goes, what comes, and what stays between.
fn compared(old: &str, new: &str, is_edit: bool, cutter: &mut Cutter) -> Change {
    // The texts are compared as the model sent them, and each row is made
    // safe only to be shown. Cleaning first would hide a change that is
    // made of the cleaned characters, such as a tab that becomes a space.
    let diff = similar::TextDiff::configure()
        .timeout(COMPARE_FOR)
        .diff_lines(old, new);
    let lines: Vec<(ChangeKind, &str)> = diff
        .iter_all_changes()
        .map(|change| {
            let kind = match change.tag() {
                similar::ChangeTag::Delete => ChangeKind::Removed,
                similar::ChangeTag::Insert => ChangeKind::Added,
                similar::ChangeTag::Equal => ChangeKind::Kept,
            };
            (kind, change.value())
        })
        .collect();
    // Counted before anything is left out.
    let count = |kind: ChangeKind| lines.iter().filter(|(of, _)| *of == kind).count();
    let (added, removed) = (count(ChangeKind::Added), count(ChangeKind::Removed));
    let rows: Vec<ChangeRow> = lines
        .iter()
        .map(|(kind, text)| cutter.row(*kind, text))
        .collect();
    let every_row_whole = rows.iter().all(|row| row.cut.is_none());
    let (rows, left_out) = cutter.rows(rows);
    Change {
        rows,
        is_edit,
        replaces_file: !is_edit,
        whole: every_row_whole && left_out == 0,
        added,
        removed,
        left_out,
        looks_the_same: looks_the_same(&lines),
    }
}

/// Whether some line that goes and some line that comes differ, and look
/// the same once they are safe to show.
fn looks_the_same(lines: &[(ChangeKind, &str)]) -> bool {
    let look = |text: &str| -> String {
        let shown: String = make_safe(text)
            .chars()
            // Every space of a letter's width or less looks like a space.
            .map(|c| {
                if c.is_whitespace() && c != '\u{3000}' {
                    ' '
                } else {
                    c
                }
            })
            .collect();
        shown.trim_end().to_string()
    };
    let mut gone: HashMap<String, Vec<&str>> = HashMap::new();
    for (kind, text) in lines {
        if *kind == ChangeKind::Removed {
            gone.entry(look(text)).or_default().push(text);
        }
    }
    !gone.is_empty()
        && lines.iter().any(|(kind, text)| {
            *kind == ChangeKind::Added
                && gone
                    .get(&look(text))
                    .is_some_and(|gone| gone.iter().any(|gone| gone != text))
        })
}

/// Safe text on one line.
fn on_one_line(text: &str) -> String {
    make_safe(text).replace('\n', " ")
}

/// Removes anything that could make a screen show a different call from
/// the one being approved: control characters, Unicode direction marks and
/// overrides, characters that are drawn as nothing, the Unicode line and
/// paragraph separators, and tag characters. Each becomes U+FFFD, so the
/// person sees that something was there. Line breaks stay, because a
/// multi-line command has to be read in full, and a tab becomes a space.
///
/// One mark that draws nothing itself stays: U+FE0F straight after a symbol
/// that it turns into an emoji, as in "⚠\u{FE0F}". There it can be seen,
/// because the symbol is drawn differently with it.
///
/// Everything in a [`QuestionParts`] has been through this already. Use it
/// for any other text of the model's that is shown beside a question.
#[must_use]
pub fn make_safe(text: &str) -> String {
    let mut before = None;
    text.chars()
        .map(|c| {
            let after = before.replace(c);
            match c {
                '\n' => '\n',
                '\t' => ' ',
                EMOJI_STYLE if after.is_some_and(changes_with_emoji_style) => c,
                c if c.is_control() || cannot_be_seen(c) => char::REPLACEMENT_CHARACTER,
                c => c,
            }
        })
        .collect()
}

/// Asks for the character before it to be drawn as an emoji.
const EMOJI_STYLE: char = '\u{FE0F}';

/// Whether [`EMOJI_STYLE`] after `c` makes a difference a person can see: a
/// narrow symbol that becomes a wide emoji. The digits, `#` and `*` are
/// left out, though Unicode lists them. They are drawn as before, so the
/// mark would hide after them.
fn changes_with_emoji_style(c: char) -> bool {
    use unicode_width::{UnicodeWidthChar as _, UnicodeWidthStr as _};

    let styled: String = [c, EMOJI_STYLE].iter().collect();
    !c.is_ascii() && c.width() == Some(1) && styled.width() == 2
}

/// Whether a character draws nothing itself, or changes where the text
/// around it is drawn. Text that holds one is not the text a person reads.
///
/// These are the characters Unicode lists as `Default_Ignorable_Code_Point`,
/// with the interlinear annotation marks and the two separators that break
/// a line without being a line break. Control characters are not here: ask
/// [`char::is_control`] about those.
pub(crate) fn cannot_be_seen(c: char) -> bool {
    matches!(c,
        // Direction marks and overrides, the Arabic letter mark among them.
        '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}'
        | '\u{2066}'..='\u{2069}'
        // No width: text can hide between two letters.
        | '\u{00AD}' | '\u{034F}' | '\u{180E}' | '\u{200B}'..='\u{200D}'
        | '\u{2060}'..='\u{2065}' | '\u{206A}'..='\u{206F}' | '\u{FEFF}'
        // Letters that are drawn as nothing or as an empty space.
        | '\u{115F}' | '\u{1160}' | '\u{17B4}' | '\u{17B5}' | '\u{3164}' | '\u{FFA0}'
        // Variation selectors: any of them can follow any character, so a
        // run of them can carry a text of its own.
        | '\u{180B}'..='\u{180D}' | '\u{180F}' | '\u{FE00}'..='\u{FE0F}'
        // Marks around notes, shorthand and music.
        | '\u{FFF0}'..='\u{FFFB}' | '\u{1BCA0}'..='\u{1BCA3}' | '\u{1D173}'..='\u{1D17A}'
        // Break a line without being a line break.
        | '\u{2028}' | '\u{2029}'
        // Tags and more variation selectors: invisible, and can spell out
        // text a model reads.
        | '\u{E0000}'..='\u{E0FFF}'
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A change folded to three lines around: the lines with a sign before
    /// them, and how many are only counted.
    fn folded(old: &str, new: &str) -> Vec<String> {
        let change = Change::between(old, new, Extent::Whole, &Limits::default());
        let told = |part: &ChangePart<'_>| match part {
            ChangePart::Same(many) => format!("({many})"),
            ChangePart::Row(row) => match row.kind {
                ChangeKind::Added => format!("+{}", row.text),
                ChangeKind::Removed => format!("-{}", row.text),
                _ => row.text.clone(),
            },
        };
        change.folded(3).iter().map(told).collect()
    }

    #[test]
    fn a_folded_change_keeps_the_few_lines_around_it() {
        let old: String = (1..=30).map(|n| format!("{n}.\n")).collect();
        let new = old.replace("10.\n", "ten\n").replace("20.\n", "twenty\n");
        let all = [
            "(6)", "7.", "8.", "9.", "-10.", "+ten", "11.", "12.", "13.", "(3)", "17.", "18.",
            "19.", "-20.", "+twenty", "21.", "22.", "23.", "(7)",
        ];
        assert_eq!(folded(&old, &new), all);
    }

    #[test]
    fn a_folded_change_leaves_out_no_single_line() {
        let all = ["a", "b", "c", "d", "-e", "+!"];
        assert_eq!(folded("a\nb\nc\nd\ne\n", "a\nb\nc\nd\n!\n"), all);
    }

    #[test]
    fn a_folded_change_shows_all_that_came_or_went() {
        assert_eq!(folded("", "one\ntwo\n"), ["+one", "+two"]);
        assert_eq!(folded("one\n", ""), ["-one"]);
        assert_eq!(folded("a\nb\nc\n", "a\nb\nc\n"), ["(3)"]);
    }
}
