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
//! - [`refusal`]: what the model is told when a call does not run.
//! - [`desk`]: the actor that decides each call by the run's approval mode,
//!   and puts one question at a time in front of the person.
//!
//! The `acton-ai` command line draws its own questions from these, so an
//! application that uses them shows and says the same.
//!
//! [`ActonAIBuilder::on_tool_approval`]: crate::facade::ActonAIBuilder::on_tool_approval

pub mod desk;

use crate::conversation::EXIT_CONVERSATION_TOOL;
use crate::extract::STRUCTURED_OUTPUT_TOOL;
use crate::memory::MEMORY_SEARCH_TOOL;
use crate::policy::ToolInvocation;
use crate::tools::builtins::GET_CONTEXT_REMAINING_TOOL;
use std::time::Duration;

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
    /// gets it, and the person is asked once per call in a turn. A hook that
    /// refuses with any other reason is asked every time.
    #[must_use]
    pub fn declined(tool: &str) -> String {
        format!("The user declined this one `{tool}`{DECLINED}")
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

    /// The call needs a yes, and whoever gives it is not there now. That
    /// is not a no: the person was not asked, or went away first.
    #[must_use]
    pub fn unanswered(tool: &str) -> String {
        format!("`{tool}`{UNANSWERED}")
    }

    /// Whatever decides approvals could not be reached. Nothing runs
    /// unapproved because the approval machinery broke.
    #[must_use]
    pub fn unavailable(tool: &str) -> String {
        format!("`{tool}`{UNAVAILABLE}")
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
            UNANSWERED,
            UNAVAILABLE,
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

    const UNANSWERED: &str = " needs a yes and nobody is there to give one, so it did not run. \
        The person did not decline it. Do not retry it now. Continue without it, or say what \
        you could not do.";

    const UNAVAILABLE: &str = " could not be approved, so it did not run. Do not retry it. \
        Continue without it, or say what you could not do.";
}

/// Longest stretch of one argument shown before a question.
pub const VALUE_MAX_CHARS: usize = 2000;

/// How much of a cut argument is taken from its end. A command's last words
/// can matter as much as its first, so both ends stay in view.
const TAIL_CHARS: usize = 500;

/// The arguments that say what a call does, shown before the others.
const LEADING: [&str; 3] = ["command", "path", "url"];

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
    match &invocation.arguments {
        serde_json::Value::Object(fields) => fields_of(fields, &[]),
        bare => vec![Field {
            label: String::new(),
            text: shown(bare),
        }],
    }
}

/// The arguments by name, apart from `drawn`, the leading ones first.
fn fields_of(fields: &serde_json::Map<String, serde_json::Value>, drawn: &[&str]) -> Vec<Field> {
    let mut names: Vec<&String> = fields
        .keys()
        .filter(|name| !drawn.contains(&name.as_str()))
        .collect();
    // Stable, so the rest stay in the order the map holds them.
    names.sort_by_key(|name| !LEADING.contains(&name.as_str()));
    names
        .into_iter()
        .map(|name| Field {
            label: make_safe(name).replace('\n', " "),
            text: shown(&fields[name]),
        })
        .collect()
}

/// One argument of a call: its name and its value as text.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Field {
    /// The argument's name, on one line.
    pub label: String,
    /// Its value: a string as written, anything else as JSON.
    pub text: String,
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

/// The call as labelled parts, ready to draw.
///
/// The parts are worked out from the call's arguments alone. A call with
/// `old_string` and `new_string` is an edit and a call with `content` is a
/// file write, and either gets a [`Change`].
#[must_use]
pub fn question_parts(invocation: &ToolInvocation) -> QuestionParts {
    let serde_json::Value::Object(fields) = &invocation.arguments else {
        return QuestionParts {
            fields: vec![Field {
                label: String::new(),
                text: shown(&invocation.arguments),
            }],
            change: None,
        };
    };
    let text = |name: &str| fields.get(name).and_then(serde_json::Value::as_str);
    let (change, drawn): (Option<Change>, &[&str]) = match (text("old_string"), text("new_string"))
    {
        (Some(old), Some(new)) => (
            Some(compared(old, new, true)),
            &["old_string", "new_string"],
        ),
        _ => match text("content") {
            Some(content) => (Some(compared("", content, false)), &["content"]),
            None => (None, &[]),
        },
    };

    QuestionParts {
        fields: fields_of(fields, drawn),
        change,
    }
}

/// Two texts line by line: what goes, what comes, and what stays between.
fn compared(old: &str, new: &str, is_edit: bool) -> Change {
    // The texts are compared as the model sent them, and each row is made
    // safe only to be shown. Cleaning first would hide a change that is
    // made of the cleaned characters, such as a tab that becomes a space.
    let diff = similar::TextDiff::configure()
        .timeout(COMPARE_FOR)
        .diff_lines(old, new);
    let mut whole = true;
    let rows: Vec<ChangeRow> = diff
        .iter_all_changes()
        .map(|change| {
            let kind = match change.tag() {
                similar::ChangeTag::Delete => ChangeKind::Removed,
                similar::ChangeTag::Insert => ChangeKind::Added,
                similar::ChangeTag::Equal => ChangeKind::Kept,
            };
            let text = change.value();
            let text = make_safe(text.strip_suffix('\n').unwrap_or(text));
            let total = text.chars().count();
            if total <= ROW_MAX_CHARS {
                return ChangeRow {
                    kind,
                    text,
                    cut: None,
                };
            }
            whole = false;
            let hidden = total - ROW_MAX_CHARS;
            ChangeRow {
                kind,
                text: text.chars().take(ROW_MAX_CHARS - ROW_TAIL_CHARS).collect(),
                cut: Some(CutRow {
                    note: format!(" [... {hidden} of {total} characters not shown ...] "),
                    tail: text.chars().skip(total - ROW_TAIL_CHARS).collect(),
                }),
            }
        })
        .collect();
    let whole = whole && rows.len() <= CHANGE_ROWS;
    Change {
        rows: shortened(rows),
        is_edit,
        replaces_file: !is_edit,
        whole,
    }
}

/// The rows of a change, or its start and its end around a row that says
/// how many are not shown.
fn shortened(mut rows: Vec<ChangeRow>) -> Vec<ChangeRow> {
    if rows.len() <= CHANGE_ROWS {
        return rows;
    }
    let total = rows.len();
    let tail = rows.split_off(total - CHANGE_TAIL_ROWS);
    rows.truncate(CHANGE_ROWS - CHANGE_TAIL_ROWS);
    let hidden = total - CHANGE_ROWS;
    rows.push(ChangeRow {
        kind: ChangeKind::NotShown,
        text: format!("[... {hidden} of {total} lines not shown ...]"),
        cut: None,
    });
    rows.extend(tail);
    rows
}

/// One argument's value as text: a string as written, anything else as JSON.
fn shown(value: &serde_json::Value) -> String {
    let text = match value {
        serde_json::Value::String(text) => text.clone(),
        other => serde_json::to_string_pretty(other).unwrap_or_else(|_| other.to_string()),
    };
    cut(&make_safe(&text))
}

/// Shortens a value that is too long to read before a question, and says so.
fn cut(text: &str) -> String {
    let total = text.chars().count();
    if total <= VALUE_MAX_CHARS {
        return text.to_string();
    }
    let head: String = text.chars().take(VALUE_MAX_CHARS - TAIL_CHARS).collect();
    let tail: String = text.chars().skip(total - TAIL_CHARS).collect();
    let hidden = total - VALUE_MAX_CHARS;
    format!("{head}\n[... {hidden} of {total} characters not shown ...]\n{tail}")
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
