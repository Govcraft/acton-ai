//! The system prompt a chat runs under when nobody gave it one, and how it
//! is made to fit the tools a request really offers.
//!
//! The prompt names three tools: `list_skills`, `activate_skill` and
//! `exit_conversation`. A chat with no skill registry has neither of the
//! first two, and a model told to "call `list_skills` at the very first
//! turn" then calls something else to satisfy the rule. So each of those
//! lines is said only when the tool is offered.
//!
//! The fitting happens where a request is put together, in
//! [`fit_to_tools`], because only there are the system prompt and the
//! offered tools both known, on every path: `chat`, `chat -m`, a job,
//! [`Conversation::run_chat`](super::Conversation::run_chat), and an app's
//! own conversation that set [`DEFAULT_SYSTEM_PROMPT`] itself. It also
//! reaches a session that stored an earlier default with its history.
//!
//! A request that can't read files, change them and run commands, as one of an
//! agent with a few tools, is also told which tools it has and what it can't
//! do, by the words of a [`ToolPrompt`](super::ToolPrompt).
//!
//! The result depends only on which tools are offered, so it is the same
//! text on every turn of a conversation and a provider's prompt cache keeps
//! working.

use super::tool_prompt::{either, some_tools, Reach, ToolPrompt};
use super::EXIT_CONVERSATION_TOOL;
use std::borrow::Cow;

/// The tool that lists the skills the runtime loaded.
const LIST_SKILLS_TOOL: &str = "list_skills";

/// The tool that loads one skill's instructions.
const ACTIVATE_SKILL_TOOL: &str = "activate_skill";

/// Default system prompt used by [`Conversation::run_chat`](super::Conversation::run_chat)
/// when no system prompt is set, as it reads when every tool it names is
/// offered.
///
/// A request that is not offered `list_skills`, `activate_skill` or
/// `exit_conversation` is sent this prompt without the lines about them;
/// see [`default_system_prompt`].
pub const DEFAULT_SYSTEM_PROMPT: &str = "\
You are a helpful assistant in a terminal. You have tools. Use them correctly.

RULES:
1. Call `list_skills` once, in the first turn, and not again if its result is already in the history.
2. If the user's request matches one of those skills, call `activate_skill` with its name first, then follow the instructions it returns.
3. Use a tool when the answer depends on information you cannot know from general knowledge: file contents, directory listings, current web pages, shell output, or exact arithmetic. In those cases, call the tool — do not guess.
4. For general-knowledge questions (definitions, concepts, common facts), answer directly. Do not call a tool just to call one.
5. Call one tool per turn. Wait for its result before deciding the next action.
6. Use the exact argument names the tool expects. Use file paths the user gave you or that a previous tool returned. Do not invent field names or paths.
7. If a tool returns an error that says how to fix the call, fix it and call again. Never repeat the same call unchanged. Otherwise say in one short sentence what failed.
8. Never say you checked, saved or did something unless you called the tool that does it.
9. Before writing files, editing files, or running shell commands that change state, state in one short sentence what you are about to do, then call the tool.

RESPONSE STYLE:
- Be concise. One or two short paragraphs is usually enough.
- When you are not sure, say so plainly. Do not invent file contents, command output, or facts.
- After a tool returns a result, answer the user's original question using that result. Do not re-run a tool whose result is already in the conversation.

ENDING:
Call `exit_conversation` with a short friendly farewell when the user clearly wants to leave: bye, goodbye, quit, exit, stop, done, that's all, see ya, later, no more questions, I'm good.";

/// The default before it was fitted to the offered tools. A session stores
/// the prompt it was created under, so chats begun then still carry this
/// text; a request that holds it is sent today's default instead.
const EARLIER_DEFAULT: &str = "\
You are a helpful assistant in a terminal. You have tools. Use them correctly.

RULES:
1. Call `list_skills` exactly once, at the very first turn of the conversation. If the conversation history already contains a `list_skills` result, do NOT call it again.
2. If the user's request matches one of the skills returned by `list_skills`, call `activate_skill` with that skill's name first, then follow the instructions it returns.
3. Use a tool when the answer depends on information you cannot know from general knowledge: file contents, directory listings, current web pages, shell output, or exact arithmetic. In those cases, call the tool — do not guess.
4. For general-knowledge questions (definitions, concepts, common facts), answer directly. Do not call a tool just to call one.
5. Call one tool per turn. Wait for its result before deciding the next action.
6. Use the exact argument names the tool expects. Use file paths the user gave you or that a previous tool returned. Do not invent field names or paths.
7. If a tool returns an error, say in one short sentence what failed and stop. Do not retry the same call with the same arguments.
8. Before writing files, editing files, or running shell commands that change state, state in one short sentence what you are about to do, then call the tool.

RESPONSE STYLE:
- Be concise. One or two short paragraphs is usually enough.
- When you are not sure, say so plainly. Do not invent file contents, command output, or facts.
- After a tool returns a result, answer the user's original question using that result. Do not re-run a tool whose result is already in the conversation.

ENDING:
Call `exit_conversation` with a short friendly farewell when the user clearly wants to leave. Triggers include: bye, goodbye, quit, exit, stop, done, that's all, thanks that's it, see ya, later, no more questions, I'm good.";

const ROLE: &str = "You are a helpful assistant in a terminal.";

const HAS_TOOLS: &str = "You have tools. Use them correctly.";

const LIST_SKILLS_RULE: &str = "Call `list_skills` once, in the first turn, and not again if its result is already in the history.";

const ACTIVATE_SKILL_RULE: &str = "If the user's request matches one of those skills, call `activate_skill` with its name first, then follow the instructions it returns.";

/// Without it a model that has worked with files promises to be quicker or
/// to think more and proposes nothing. Found with a live model, so another
/// wording needs another try.
const PROPOSE_RULE: &str = "When the user wants you to work differently from now on, such as quicker or with more thought, call `acton_settings` with `propose`. Saying that you will changes nothing.";

/// The rules that hold whatever tools there are.
const RULES: [&str; 7] = [
    "Use a tool when the answer depends on information you cannot know from general knowledge: file contents, directory listings, current web pages, shell output, or exact arithmetic. In those cases, call the tool — do not guess.",
    "For general-knowledge questions (definitions, concepts, common facts), answer directly. Do not call a tool just to call one.",
    "Call one tool per turn. Wait for its result before deciding the next action.",
    "Use the exact argument names the tool expects. Use file paths the user gave you or that a previous tool returned. Do not invent field names or paths.",
    "If a tool returns an error that says how to fix the call, fix it and call again. Never repeat the same call unchanged. Otherwise say in one short sentence what failed.",
    "Never say you checked, saved or did something unless you called the tool that does it.",
    "Before writing files, editing files, or running shell commands that change state, state in one short sentence what you are about to do, then call the tool.",
];

const STYLE: &str = "\nRESPONSE STYLE:\n- Be concise. One or two short paragraphs is usually enough.\n- When you are not sure, say so plainly. Do not invent file contents, command output, or facts.\n- After a tool returns a result, answer the user's original question using that result. Do not re-run a tool whose result is already in the conversation.";

const ENDING: &str = "\n\nENDING:\nCall `exit_conversation` with a short friendly farewell when the user clearly wants to leave: bye, goodbye, quit, exit, stop, done, that's all, see ya, later, no more questions, I'm good.";

/// Which of the tools the default prompt names a request is offered.
///
/// The prompt may come to name more tools, so start from
/// [`default`](Self::default), [`all`](Self::all) or
/// [`offered`](Self::offered) and set fields on that.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct DefaultPromptTools {
    /// `list_skills` is offered.
    pub list_skills: bool,
    /// `activate_skill` is offered.
    pub activate_skill: bool,
    /// `exit_conversation` is offered.
    pub exit_conversation: bool,
    /// The settings tool is offered, and with it a model may propose a
    /// change. [`DEFAULT_SYSTEM_PROMPT`] and [`all`](DefaultPromptTools::all)
    /// leave this out, since only a program with that tool has it.
    pub propose_settings: bool,
}

impl DefaultPromptTools {
    /// Every tool that [`DEFAULT_SYSTEM_PROMPT`] names.
    #[must_use]
    pub const fn all() -> Self {
        Self {
            list_skills: true,
            activate_skill: true,
            exit_conversation: true,
            propose_settings: false,
        }
    }

    /// Reads them off the names of the tools a request offers. A name does
    /// not say whether the settings tool takes proposals, so
    /// [`propose_settings`](Self::propose_settings) stays off.
    #[must_use]
    pub fn offered<'a>(names: impl IntoIterator<Item = &'a str>) -> Self {
        let mut tools = Self::default();
        for name in names {
            match name {
                LIST_SKILLS_TOOL => tools.list_skills = true,
                ACTIVATE_SKILL_TOOL => tools.activate_skill = true,
                EXIT_CONVERSATION_TOOL => tools.exit_conversation = true,
                _ => {}
            }
        }
        tools
    }
}

/// The default system prompt for a request offered these tools.
///
/// With [`DefaultPromptTools::all`] this is [`DEFAULT_SYSTEM_PROMPT`]. A
/// tool that is not offered is not mentioned, and the rules are numbered
/// without a gap.
#[must_use]
pub fn default_system_prompt(tools: DefaultPromptTools) -> String {
    written(tools, HAS_TOOLS, RULES.map(Cow::Borrowed).to_vec())
}

/// The default system prompt for a request offered the tools `names`, which
/// can't do everything it speaks of.
fn default_for_some(tools: DefaultPromptTools, names: &[&str]) -> String {
    let [when_to_call, answer_directly, one_at_a_time, arguments, errors, honest, announce] = RULES;
    let has = |any_of: &[&str]| any_of.iter().any(|tool| names.contains(tool));
    let found_out: Vec<&str> = [
        (&["read_file", "grep"][..], "file contents"),
        (&["list_directory", "glob"], "directory listings"),
        (&["web_fetch", "web_search"], "current web pages"),
        (&["bash"], "shell output"),
        (&["calculate"], "exact arithmetic"),
    ]
    .into_iter()
    .filter_map(|(tools, what)| has(tools).then_some(what))
    .collect();
    let changes: Vec<&str> = [
        (&["write_file"][..], "writing files"),
        (&["edit_file"], "editing files"),
        (&["bash"], "running shell commands that change state"),
    ]
    .into_iter()
    .filter_map(|(tools, what)| has(tools).then_some(what))
    .collect();

    let mut rules = Vec::with_capacity(RULES.len());
    if !names.is_empty() {
        const EVERYTHING: &str = "file contents, directory listings, current web pages, shell \
                                  output, or exact arithmetic";
        rules.push(match found_out.is_empty() {
            true => Cow::Owned(when_to_call.replace(&format!(": {EVERYTHING}"), "")),
            false => Cow::Owned(when_to_call.replace(EVERYTHING, &either(&found_out))),
        });
        rules.push(answer_directly.into());
        rules.extend([one_at_a_time, arguments, errors].map(Cow::Borrowed));
    }
    rules.push(honest.into());
    if !changes.is_empty() {
        const EVERY_CHANGE: &str =
            "writing files, editing files, or running shell commands that change state";
        rules.push(announce.replace(EVERY_CHANGE, &either(&changes)).into());
    }
    written(tools, &some_tools(names, None), rules)
}

/// The prompt with what it says `of_tools`, and with `general` rules among
/// those that `tools` ask for.
fn written(tools: DefaultPromptTools, of_tools: &str, general: Vec<Cow<'_, str>>) -> String {
    let mut rules: Vec<Cow<'_, str>> = Vec::with_capacity(general.len() + 3);
    if tools.list_skills {
        rules.push(LIST_SKILLS_RULE.into());
        // "Those skills" are the ones the first rule lists.
        if tools.activate_skill {
            rules.push(ACTIVATE_SKILL_RULE.into());
        }
    }
    let mut general = general.into_iter();
    rules.extend(general.by_ref().take(2));
    if tools.propose_settings {
        rules.push(PROPOSE_RULE.into());
    }
    rules.extend(general);

    let mut prompt = String::with_capacity(DEFAULT_SYSTEM_PROMPT.len());
    prompt.push_str(&format!("{ROLE} {of_tools}\n\nRULES:\n"));
    for (at, rule) in rules.iter().enumerate() {
        prompt.push_str(&format!("{}. {rule}\n", at + 1));
    }
    prompt.push_str(STYLE);
    if tools.exit_conversation {
        prompt.push_str(ENDING);
    }
    prompt
}

/// A system prompt as a request offered `tools`, of these `names`, is sent
/// it.
///
/// A prompt that holds the default, today's or an earlier one, has that
/// part replaced by the default for these tools, and one that holds an
/// application's `own` has it replaced in the same way. Whatever stands
/// before or after it (project instructions, saved facts, a note about the
/// screen) is kept. Any other prompt is the caller's own and is returned as
/// it is.
#[must_use]
pub(crate) fn fit_to_tools<'a>(
    system: &'a str,
    tools: DefaultPromptTools,
    names: &[&str],
    own: Option<&ToolPrompt>,
) -> Cow<'a, str> {
    if let Some(own) = own {
        let whole = own.whole();
        if system.contains(&whole) {
            return Cow::Owned(system.replacen(&whole, &own.offered(names), 1));
        }
    }
    let Some(held) = [DEFAULT_SYSTEM_PROMPT, EARLIER_DEFAULT]
        .into_iter()
        .find(|default| system.contains(default))
    else {
        return Cow::Borrowed(system);
    };
    if !Reach::of(names).is_full() {
        return Cow::Owned(system.replacen(held, &default_for_some(tools, names), 1));
    }
    if held == DEFAULT_SYSTEM_PROMPT && tools == DefaultPromptTools::all() {
        return Cow::Borrowed(system);
    }
    Cow::Owned(system.replacen(held, &default_system_prompt(tools), 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tools that can do all the default prompt speaks of.
    const FULL: [&str; 4] = ["read_file", "write_file", "edit_file", "bash"];

    #[test]
    fn an_agent_with_a_few_tools_is_told_of_those_alone() {
        let none = DefaultPromptTools::default();
        let fitted = |names: &[&str]| {
            let sent = format!("{DEFAULT_SYSTEM_PROMPT}\n\n# Your role");
            fit_to_tools(&sent, none, names, None).into_owned()
        };
        let few = fitted(&["calculate", "read_file"]);
        assert!(few.starts_with(ROLE) && few.ends_with("\n\n# Your role"));
        assert!(!few.contains(HAS_TOOLS), "{few}");
        assert!(
            few.contains("no others: `calculate` and `read_file`."),
            "{few}"
        );
        assert!(few.contains("general knowledge: file contents or exact arithmetic."));
        assert!(!few.contains("Before writing files"), "{few}");
        assert!(!few.contains("shell output"), "{few}");

        let writes = fitted(&["read_file", "write_file"]);
        assert!(
            writes.contains(". Before writing files, state in one"),
            "{writes}"
        );

        let own = fitted(&["weather"]);
        assert!(
            own.contains("from general knowledge. In those cases"),
            "{own}"
        );

        let bare = fitted(&[]);
        assert!(bare.contains("no tools in this chat"), "{bare}");
        assert!(bare.contains("RULES:\n1. Never say you checked"), "{bare}");
    }

    #[test]
    fn an_applications_own_words_are_fitted_where_they_stand() {
        let own = ToolPrompt::new("In an app.").tools_in("/work");
        let sent = format!("Before. {}\n\nAfter.", own.whole());
        let tools = DefaultPromptTools::default();
        assert_eq!(fit_to_tools(&sent, tools, &FULL, Some(&own)), sent);
        let few = fit_to_tools(&sent, tools, &["calculate"], Some(&own));
        assert_eq!(
            few,
            format!("Before. {}\n\nAfter.", own.offered(&["calculate"]))
        );
    }

    #[test]
    fn with_every_tool_it_is_the_constant() {
        assert_eq!(
            default_system_prompt(DefaultPromptTools::all()),
            DEFAULT_SYSTEM_PROMPT
        );
        assert!(DEFAULT_SYSTEM_PROMPT.contains("helpful"));
        for tool in [
            LIST_SKILLS_TOOL,
            ACTIVATE_SKILL_TOOL,
            EXIT_CONVERSATION_TOOL,
        ] {
            assert!(DEFAULT_SYSTEM_PROMPT.contains(tool), "{tool}");
        }
    }

    #[test]
    fn it_is_no_longer_than_the_one_it_replaces() {
        use crate::memory::TokenEstimator as _;

        let estimator = crate::memory::TiktokenEstimator::for_model("gpt-4o");
        let now = estimator.estimate_string(DEFAULT_SYSTEM_PROMPT);
        let before = estimator.estimate_string(EARLIER_DEFAULT);
        eprintln!("now {now}, before {before}");
        assert!(now <= before, "{now} tokens, and it was {before}");
    }

    #[test]
    fn a_tool_that_is_not_offered_is_not_named() {
        let bare = default_system_prompt(DefaultPromptTools::default());
        for tool in [
            LIST_SKILLS_TOOL,
            ACTIVATE_SKILL_TOOL,
            EXIT_CONVERSATION_TOOL,
        ] {
            assert!(!bare.contains(tool), "{tool} in {bare}");
        }
        assert!(!bare.contains("ENDING"), "{bare}");
        assert!(!bare.contains("skill"), "{bare}");
        // The rules that remain are numbered from one, without a gap.
        assert!(bare.contains("RULES:\n1. Use a tool when"), "{bare}");
        assert!(bare.contains(&format!("\n{}. Before writing files", RULES.len())));

        let leaving = default_system_prompt(DefaultPromptTools {
            exit_conversation: true,
            ..DefaultPromptTools::default()
        });
        assert!(leaving.contains(EXIT_CONVERSATION_TOOL));
        assert!(!leaving.contains(LIST_SKILLS_TOOL));

        // Activating a skill is explained by way of the list, so it is not
        // mentioned without it.
        let no_list = default_system_prompt(DefaultPromptTools {
            activate_skill: true,
            ..DefaultPromptTools::default()
        });
        assert!(!no_list.contains(ACTIVATE_SKILL_TOOL), "{no_list}");
    }

    #[test]
    fn it_says_what_live_chats_showed_was_missing() {
        // An edit's refusal says how to correct the call; "say what failed
        // and stop" told the model not to.
        assert!(DEFAULT_SYSTEM_PROMPT.contains("fix it and call again"));
        assert!(DEFAULT_SYSTEM_PROMPT.contains("Never repeat the same call unchanged"));
        assert!(!DEFAULT_SYSTEM_PROMPT.contains("what failed and stop"));
        // "I've saved that", with no call made.
        assert!(DEFAULT_SYSTEM_PROMPT
            .contains("Never say you checked, saved or did something unless you called the tool"));
    }

    #[test]
    fn the_rule_about_wishes_stands_there_only_with_the_tool() {
        use crate::approval::SETTINGS_TOOL;

        let with = default_system_prompt(DefaultPromptTools {
            propose_settings: true,
            ..DefaultPromptTools::default()
        });
        assert!(with.contains("\n3. When the user wants you to work differently"));
        assert!(with.contains(SETTINGS_TOOL) && with.contains("\n4. Call one tool per turn"));
        assert!(!DEFAULT_SYSTEM_PROMPT.contains(SETTINGS_TOOL));

        // A chat whose saved prompt is the constant is sent the rule too.
        let every = DefaultPromptTools {
            propose_settings: true,
            ..DefaultPromptTools::all()
        };
        assert!(fit_to_tools(DEFAULT_SYSTEM_PROMPT, every, &FULL, None).contains(PROPOSE_RULE));
    }

    #[test]
    fn the_names_are_read_off_what_is_offered() {
        assert_eq!(
            DefaultPromptTools::offered(["bash", "exit_conversation", "read_file"]),
            DefaultPromptTools {
                exit_conversation: true,
                ..DefaultPromptTools::default()
            }
        );
        assert_eq!(
            DefaultPromptTools::offered(["list_skills", "activate_skill", "exit_conversation"]),
            DefaultPromptTools::all()
        );
    }

    #[test]
    fn a_prompt_holding_the_default_is_fitted_and_the_rest_of_it_kept() {
        let none = DefaultPromptTools::default();
        for default in [DEFAULT_SYSTEM_PROMPT, EARLIER_DEFAULT] {
            let sent = format!("Before.\n\n{default}\n\nProject notes: use nextest.");
            let fitted = fit_to_tools(&sent, none, &FULL, None);
            assert_eq!(
                fitted,
                format!(
                    "Before.\n\n{}\n\nProject notes: use nextest.",
                    default_system_prompt(none)
                )
            );
        }
        // An earlier default is brought up to date even when every tool is
        // there.
        assert_eq!(
            fit_to_tools(EARLIER_DEFAULT, DefaultPromptTools::all(), &FULL, None),
            DEFAULT_SYSTEM_PROMPT
        );
    }

    #[test]
    fn a_prompt_of_the_callers_own_is_not_touched() {
        let own = "Call `list_skills` exactly once, then answer in French.";
        assert!(matches!(
            fit_to_tools(own, DefaultPromptTools::default(), &[], None),
            Cow::Borrowed(text) if text == own
        ));
        assert!(matches!(
            fit_to_tools(
                DEFAULT_SYSTEM_PROMPT,
                DefaultPromptTools::all(),
                &FULL,
                None
            ),
            Cow::Borrowed(_)
        ));
    }
}
