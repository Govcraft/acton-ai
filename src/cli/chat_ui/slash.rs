//! Slash-command parsing for the interactive chat REPL.
//!
//! `parse` is a pure function — easy to unit test — that classifies a user
//! input line as either a regular prompt (`SlashAction::NotSlash`) or one of
//! the built-in commands. The REPL loop is responsible for applying the
//! side effect; this module only decides.

use crate::input::PlanWords;

/// Whose chat a command is typed in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Place {
    /// The person's own.
    #[default]
    Own,
    /// The one of the task with this number.
    Task(u32),
    /// The one with a project's coordinator.
    Project,
}

/// The action a slash command maps to.
#[derive(Debug, PartialEq, Eq)]
pub enum SlashAction<'a> {
    /// Line is not a slash command — treat as a normal prompt.
    NotSlash,
    /// `/help` or `/?`.
    Help,
    /// `/clear` — clear conversation history.
    Clear,
    /// `/history` — list recent messages.
    History,
    /// `/back` — go back to before an earlier message.
    Back,
    /// `/sessions` — change to another chat. Carries what follows the
    /// command: nothing, or the chat's name.
    Sessions(&'a str),
    /// `/new` — change to a new chat.
    New,
    /// `/plan` — a plan before any change, or no longer, and `/go` — yes to
    /// a plan that the model wrote as its answer.
    Plan(PlanWords<'a>),
    /// `/paste` — send the picture on the clipboard with the next message.
    /// Carries what follows the command: nothing, or `none`.
    Paste(&'a str),
    /// `/retry` — resend the previous user message.
    Retry,
    /// `/settings`, `/config` or `/options` — show or change settings.
    /// Carries what follows the command.
    Settings(&'a str),
    /// `/model` — list the configured providers with their models, or
    /// move the chat to one. Carries what follows the command.
    Model(&'a str),
    /// `/receipt` — what the last turn took.
    Receipt,
    /// `/case` — keep the last turn as a test case. Carries what follows
    /// the command: nothing, `keep`, or the checks as JSON.
    Case(&'a str),
    /// `/context` — what the model was sent last, and what it no longer
    /// has. Carries what follows the command: nothing, or `summary`.
    Context(&'a str),
    /// `/again` — run the last turn several more times. Carries what
    /// follows the command: nothing, a number, `now` with or without a
    /// number before it, or `go`.
    Again(&'a str),
    /// `/login` — sign in with ChatGPT, for a provider on a ChatGPT plan.
    Login,
    /// `/logout` — sign out of ChatGPT on this machine.
    Logout,
    /// A command that takes nothing was given something, so it is not
    /// done. Carries the line that says what the command does.
    TakesNothing(&'static str),
    /// `/agent` — list the agents, or have the chat run as one. Carries what
    /// follows the command: nothing, a name, or `none`.
    Agent(&'a str),
    /// `/agents` — ask about the project's `AGENTS.md` files again.
    Agents,
    /// `/task`: what the `task` command does, in the chat with a project's
    /// coordinator. Carries what follows the command.
    Tasks(&'a str),
    /// `/stop`: stop every task of the project. Carries what follows the
    /// command: nothing, or the number of the only one to stop.
    Stop(&'a str),
    /// `/limit`: what all tasks of the project together may use. Carries the
    /// new limit, or nothing to see the one there is.
    Limit(&'a str),
    /// `/exit`, `/quit`, or `/q`.
    Exit,
    /// Unrecognized `/something` — name is the raw first token.
    Unknown(&'a str),
}

/// Classify a user-entered line as a slash command or a regular message.
///
/// Leading whitespace is tolerated. Anything not starting with `/` returns
/// `NotSlash`. The first whitespace-delimited token decides the action.
pub fn parse(input: &str) -> SlashAction<'_> {
    let trimmed = input.trim_start();
    if !trimmed.starts_with('/') {
        return SlashAction::NotSlash;
    }
    if let Some(words) = PlanWords::read(trimmed) {
        return SlashAction::Plan(words);
    }
    let cmd = trimmed.split_whitespace().next().unwrap_or("/");
    let rest = trimmed[cmd.len()..].trim();
    match cmd {
        // `/help NAME` is a question about a command, and the help answers
        // it.
        "/help" | "/?" => SlashAction::Help,
        // None of these takes anything, so none of them acts on anything
        // but the bare command. `/clear --help` is a question, not a wish
        // to lose the conversation, `/history 10` would list everything,
        // and a `/retry` or `/exit` with words after it was meant as
        // something this chat does not do.
        "/clear" if rest.is_empty() => SlashAction::Clear,
        "/history" if rest.is_empty() => SlashAction::History,
        "/retry" if rest.is_empty() => SlashAction::Retry,
        "/receipt" if rest.is_empty() => SlashAction::Receipt,
        "/sessions" => SlashAction::Sessions(rest),
        "/paste" => SlashAction::Paste(rest),
        "/new" if rest.is_empty() => SlashAction::New,
        "/new" => SlashAction::TakesNothing(NEW_USAGE),
        "/back" if rest.is_empty() => SlashAction::Back,
        "/back" => SlashAction::TakesNothing(BACK_USAGE),
        "/clear" => SlashAction::TakesNothing(CLEAR_USAGE),
        "/history" => SlashAction::TakesNothing(HISTORY_USAGE),
        "/retry" => SlashAction::TakesNothing(RETRY_USAGE),
        "/receipt" => SlashAction::TakesNothing(RECEIPT_USAGE),
        "/settings" | "/config" | "/options" => SlashAction::Settings(rest),
        "/model" | "/provider" => SlashAction::Model(rest),
        "/case" => SlashAction::Case(rest),
        "/context" => SlashAction::Context(rest),
        "/again" => SlashAction::Again(rest),
        // A sign-in opens a browser and a sign-out ends a grant at
        // OpenAI, so neither starts on anything but the bare command:
        // `/login --help` is a question, not a sign-in.
        "/login" if rest.is_empty() => SlashAction::Login,
        "/logout" if rest.is_empty() => SlashAction::Logout,
        "/login" => SlashAction::TakesNothing(LOGIN_USAGE),
        "/logout" => SlashAction::TakesNothing(LOGOUT_USAGE),
        "/agent" => SlashAction::Agent(rest),
        "/agents" if rest.is_empty() => SlashAction::Agents,
        "/agents" => SlashAction::TakesNothing(AGENTS_USAGE),
        "/task" | "/tasks" => SlashAction::Tasks(rest),
        "/stop" => SlashAction::Stop(rest),
        "/limit" => SlashAction::Limit(rest),
        "/exit" | "/quit" | "/q" if rest.is_empty() => SlashAction::Exit,
        "/exit" | "/quit" | "/q" => SlashAction::TakesNothing(EXIT_USAGE),
        other => SlashAction::Unknown(other),
    }
}

/// What `/clear` is told when it is given anything.
pub const CLEAR_USAGE: &str = "/clear clears the conversation history. It takes nothing after \
     it, and nothing was cleared.";

/// What `/history` is told when it is given anything.
pub const HISTORY_USAGE: &str =
    "/history lists every message in this session. It takes nothing after it.";

/// What `/back` is told when it is given anything.
pub const BACK_USAGE: &str = "/back lists your messages, to go back to before one of them. It \
     takes nothing after it.";

/// What `/new` is told when it is given anything.
pub const NEW_USAGE: &str = "/new starts another chat. It takes nothing after it, and none was \
     started.";

/// What `/go` is told when it is given anything else.
pub const GO_USAGE: &str = "/go says yes to the plan, and /go ask has each change asked about.";

/// What `/paste` is told when it is given anything else.
pub const PASTE_USAGE: &str = "/paste takes the picture on the clipboard, and /paste none takes \
     them all out again.";

/// What `/retry` is told when it is given anything.
pub const RETRY_USAGE: &str = "/retry sends your previous message again. It takes nothing after \
     it, and nothing was sent.";

/// What `/receipt` is told when it is given anything.
pub const RECEIPT_USAGE: &str =
    "/receipt shows what the last turn took and where its record is. It takes nothing after it.";

/// What `/exit` is told when it is given anything.
pub const EXIT_USAGE: &str =
    "/exit ends the session. It takes nothing after it, so the chat is still open.";

/// What `/agents` is told when it is given anything.
pub const AGENTS_USAGE: &str =
    "/agents asks about this project's AGENTS.md files again. It takes nothing after it.";

/// What `/login` is told when it is given anything.
pub const LOGIN_USAGE: &str =
    "/login signs you in with ChatGPT, to use your plan. It takes nothing after it.";

/// What `/logout` is told when it is given anything.
pub const LOGOUT_USAGE: &str = "/logout signs you out of ChatGPT, on this machine and at OpenAI. \
     It takes nothing after it.";

/// What `/settings` is asked for by a command that shows or changes
/// settings. `/model NAME` is `/settings provider NAME`: the provider is
/// the setting that says which model answers.
pub fn settings_arguments(action: &SlashAction<'_>) -> String {
    match action {
        SlashAction::Settings(rest) => (*rest).to_string(),
        SlashAction::Model(rest) => format!("provider {rest}").trim_end().to_string(),
        _ => String::new(),
    }
}

/// User-facing help text for the slash command set.
pub const HELP_TEXT: &str = "Commands:\n  \
     /help, /?         show this help\n  \
     /clear            clear the conversation history\n  \
     /history          list messages in the current session\n  \
     /retry            resend the previous user message\n  \
     /back             go back to before one of your messages: the conversation,\n  \
     \x20                 the files that were changed since, or both\n  \
     /plan             have the model show a plan before it changes anything,\n  \
     \x20                 or no longer. /plan MESSAGE sends the message with it\n  \
     /go               yes to a plan it wrote as its answer. /go ask has each\n  \
     \x20                 change asked about\n  \
     /paste            send the picture on the clipboard with your next\n  \
     \x20                 message. /paste none leaves it out again\n  \
     /sessions         change to another chat, or see which there are\n  \
     /sessions NAME    change to that one\n  \
     /new              start another chat\n  \
     /settings         show the settings and change one\n  \
     /settings NAME VALUE [--session]\n  \
     \x20                 change one and save it, or keep it to this session.\n  \
     \x20                 What loosens safety is saved only with --save\n  \
     /model            choose another model of your providers\n  \
     /model NAME       move this session to it, from your next message.\n  \
     \x20                 PROVIDER/MODEL adds one you haven't configured\n  \
     /agent            list the agents this chat can run as\n  \
     /agent NAME       run this chat as that one, from your next message:\n  \
     \x20                 its model, its instructions and only its tools.\n  \
     \x20                 /agent none goes back\n  \
     /receipt          show what the last turn took and where its record is.\n  \
     \x20                 The oldest records are removed past a size limit.\n  \
     /agents           read this project's AGENTS.md files again, and use them\n  \
     \x20                 or leave them out\n  \
     /login            sign in with ChatGPT to use your plan, without leaving\n  \
     \x20                 the chat. Esc gives the sign-in up\n  \
     /logout           sign out of ChatGPT on this machine and at OpenAI\n  \
     /case             keep the last turn as a test case: the model proposes\n  \
     \x20                 the check, and /case keep adds it to cases.jsonl.\n  \
     \x20                 /case keep calls leaves out what earlier tools returned\n  \
     /case {\"contains\": \"…\"}\n  \
     \x20                 keep it with a check you write\n  \
     /context          show what the model no longer has, and what the last\n  \
     \x20                 request carried. /context earlier and later go\n  \
     \x20                 from turn to turn, /context summary shows the summary\n  \
     \x20                 that stands in for older messages\n  \
     /again [N]        run the last turn N more times, 3 unless you say, each\n  \
     \x20                 on its own copy of the files, and say how often it\n  \
     \x20                 passed its check. A run's commands can reach the\n  \
     \x20                 network, so /again says what will run before it starts\n  \
     /again [N] now    the same, and N times more as this chat is set now, to\n  \
     \x20                 see whether another model, prompt or effort does better\n  \
     /exit, /quit, /q  end the session\n\n\
     Keys:\n  \
     Tab               complete a command. At a question about a call: say\n  \
     \x20                 no, and what to do instead\n  \
     Alt+Enter, Ctrl+J start a new line in the message\n  \
     Ctrl+V            send the picture on the clipboard with your message\n  \
     Ctrl+Z            take that picture out, or put back the path of one\n  \
     \x20                 that was dropped on the window\n  \
     Ctrl+C            stop the answer in progress\n  \
     Ctrl+O            open the whole output of a command, or all of\n  \
     \x20                 what a question is about, and close it\n  \
     Ctrl+D            exit";

/// The commands Tab offers, with what each does. One name per command: the
/// aliases still work when typed, and offering them too would only make the
/// list longer.
pub const COMMANDS: &[(&str, &str)] = &[
    ("/help", "show the commands and keys"),
    ("/clear", "clear the conversation history"),
    ("/history", "list messages in the current session"),
    ("/retry", "resend the previous message"),
    ("/back", "go back to before an earlier message"),
    ("/plan", "see a plan before anything is changed"),
    ("/go", "go ahead with the plan"),
    ("/paste", "send the picture on the clipboard"),
    ("/sessions", "change to another chat"),
    ("/new", "start another chat"),
    ("/settings", "show the settings and change one"),
    ("/model", "move this session to another model"),
    ("/agent", "run this chat as one of your agents"),
    ("/receipt", "show what the last turn took"),
    ("/case", "keep the last turn as a test case"),
    ("/context", "show what the model no longer has"),
    ("/again", "run the last turn several more times"),
    ("/agents", "use or leave out this project's AGENTS.md"),
    ("/login", "sign in with ChatGPT to use your plan"),
    ("/logout", "sign out of ChatGPT on this machine"),
    ("/task", "see the tasks; /task merge 3 merges one"),
    ("/stop", "stop every agent; /stop 3 stops one task"),
    ("/limit", "what all tasks may use; /limit 10 sets $10"),
    ("/exit", "end the session"),
];

/// The commands that complete what has been typed so far.
///
/// Only a line that is a single word starting with `/` is a command being
/// typed. A message that mentions a path, such as `open /tmp/x`, and a
/// command already followed by a space get no suggestions. Letters fit in
/// either case, as in the names of skills.
///
/// `place` is the chat that it is typed in.
pub fn completions(typed: &str, place: Place) -> Vec<(&'static str, &'static str)> {
    if !typed.starts_with('/') || typed.contains(char::is_whitespace) {
        return Vec::new();
    }
    commands(place)
        .filter(|(name, _)| name.starts_with(&typed.to_lowercase()))
        .collect()
}

/// The commands that do something in this chat.
pub fn commands(place: Place) -> impl Iterator<Item = (&'static str, &'static str)> {
    let all = COMMANDS.iter().copied();
    all.filter(move |(name, _)| not_here(&parse(name), place).is_none())
}

/// Why `action` does nothing in the chat of this `place`, as a sentence.
/// `None` when it does something.
pub fn not_here(action: &SlashAction<'_>, place: Place) -> Option<String> {
    match (action, place) {
        (
            SlashAction::Tasks(_) | SlashAction::Stop(_) | SlashAction::Limit(_),
            Place::Own | Place::Task(_),
        ) => Some(format!(
            "This belongs to the chat of a project. `{} project chat` opens it.",
            crate::cli::program_name()
        )),
        (_, Place::Own) => None,
        (_, Place::Task(task)) => not_in_a_task(action, task),
        (_, Place::Project) => not_with_a_coordinator(action),
    }
}

/// Why `action` does nothing in the chat of `task`.
///
/// What a task's agent, folder and model are was said when the task was
/// handed out, and its change is decided about as a whole.
fn not_in_a_task(action: &SlashAction<'_>, task: u32) -> Option<String> {
    let program = crate::cli::program_name();
    Some(match action {
        SlashAction::Sessions(_) | SlashAction::New => format!(
            "This is the chat of task {task}. /exit leaves it, and `{program} chat` opens your \
             other chats."
        ),
        SlashAction::Back => format!(
            "The chat of a task does not go back. Tell the agent what to undo, or throw away all \
             it changed with `{program} task throw-away {task}`."
        ),
        SlashAction::Settings(_) | SlashAction::Model(_) => format!(
            "A task runs with your configuration and as its agent says. `{program} task limit \
             {task}` changes what it may use."
        ),
        SlashAction::Agent(_) => "A task stays with the agent that it was handed to.".to_string(),
        SlashAction::Receipt => {
            format!("`{program} task show {task}` says what the task has used so far.")
        }
        SlashAction::Case(_) | SlashAction::Context(_) | SlashAction::Again(_) => {
            "This needs the record of a turn, and the turns of a task are not recorded here."
                .to_string()
        }
        _ => return None,
    })
}

/// The same with a project's coordinator, which is who the project says.
fn not_with_a_coordinator(action: &SlashAction<'_>) -> Option<String> {
    let program = crate::cli::program_name();
    Some(match action {
        SlashAction::Sessions(_) | SlashAction::New => format!(
            "This is the chat of a project. /exit leaves it, and `{program} chat` opens your \
             other chats."
        ),
        SlashAction::Back => "This chat does not go back, because its tasks have begun. Say \
                              what should be different, or stop one with /stop NUMBER."
            .to_string(),
        SlashAction::Settings(_) | SlashAction::Model(_) | SlashAction::Agent(_) => format!(
            "The coordinator is the agent that the project names, with its model. `{program} \
             project edit PROJECT --coordinator NAME` names another, from the next time you open \
             this chat."
        ),
        SlashAction::Receipt => "/task says what each task has used, and the row above the box \
                                 what all of them have."
            .to_string(),
        SlashAction::Case(_) | SlashAction::Context(_) | SlashAction::Again(_) => {
            "This needs the record of a turn, and the turns of a project are not recorded here."
                .to_string()
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_slash_line_is_treated_as_message() {
        assert_eq!(parse("hello"), SlashAction::NotSlash);
        assert_eq!(parse(""), SlashAction::NotSlash);
        assert_eq!(parse("what is /tmp?"), SlashAction::NotSlash);
    }

    #[test]
    fn parses_basic_commands() {
        assert_eq!(parse("/help"), SlashAction::Help);
        assert_eq!(parse("/?"), SlashAction::Help);
        assert_eq!(parse("/clear"), SlashAction::Clear);
        assert_eq!(parse("/history"), SlashAction::History);
        assert_eq!(parse("/back"), SlashAction::Back);
        assert_eq!(parse("/retry"), SlashAction::Retry);
        assert_eq!(parse("/login"), SlashAction::Login);
        assert_eq!(parse("/logout"), SlashAction::Logout);
        assert_eq!(parse("/exit"), SlashAction::Exit);
        assert_eq!(parse("/quit"), SlashAction::Exit);
        assert_eq!(parse("/q"), SlashAction::Exit);
    }

    #[test]
    fn a_sign_in_or_sign_out_starts_only_on_the_bare_command() {
        assert_eq!(parse("  /login  "), SlashAction::Login);
        assert_eq!(parse("/logout "), SlashAction::Logout);
        for asked in ["--help", "help", "-h", "chatgpt", "now please"] {
            assert_eq!(
                parse(&format!("/login {asked}")),
                SlashAction::TakesNothing(LOGIN_USAGE),
                "/login {asked}"
            );
            assert_eq!(
                parse(&format!("/logout {asked}")),
                SlashAction::TakesNothing(LOGOUT_USAGE),
                "/logout {asked}"
            );
        }
    }

    #[test]
    fn tolerates_leading_whitespace() {
        assert_eq!(parse("   /help"), SlashAction::Help);
    }

    #[test]
    fn a_command_that_takes_nothing_acts_only_when_bare() {
        let commands = [
            ("/clear", SlashAction::Clear, CLEAR_USAGE),
            ("/history", SlashAction::History, HISTORY_USAGE),
            ("/retry", SlashAction::Retry, RETRY_USAGE),
            ("/receipt", SlashAction::Receipt, RECEIPT_USAGE),
            ("/new", SlashAction::New, NEW_USAGE),
            ("/exit", SlashAction::Exit, EXIT_USAGE),
            ("/quit", SlashAction::Exit, EXIT_USAGE),
            ("/q", SlashAction::Exit, EXIT_USAGE),
        ];
        for (command, bare, usage) in commands {
            assert_eq!(parse(&format!("  {command}  ")), bare, "{command}");
            for asked in ["--help", "help", "-h", "--force", "10", "all of it"] {
                assert_eq!(
                    parse(&format!("{command} {asked}")),
                    SlashAction::TakesNothing(usage),
                    "{command} {asked}"
                );
            }
            // The line names the command's main spelling and says that
            // nothing follows it.
            assert!(usage.contains("It takes nothing after it"), "{usage}");
        }
    }

    #[test]
    fn help_about_a_command_is_the_help() {
        assert_eq!(parse("/help clear"), SlashAction::Help);
        assert_eq!(parse("/? /retry"), SlashAction::Help);
    }

    #[test]
    fn settings_carries_what_follows_it() {
        assert_eq!(parse("/model"), SlashAction::Model(""));
        assert_eq!(
            parse("/model large --save"),
            SlashAction::Model("large --save")
        );
        assert_eq!(parse("/settings"), SlashAction::Settings(""));
        assert_eq!(parse("/options"), SlashAction::Settings(""));
        assert_eq!(parse("/config  effort"), SlashAction::Settings("effort"));
        assert_eq!(
            parse("  /settings approval auto --save  "),
            SlashAction::Settings("approval auto --save")
        );
    }

    #[test]
    fn a_partly_typed_command_completes_to_the_commands_it_starts() {
        let names = |typed| -> Vec<&str> {
            completions(typed, Place::Own)
                .into_iter()
                .map(|(name, _)| name)
                .collect()
        };
        assert_eq!(names("/h"), ["/help", "/history"]);
        assert_eq!(names("/hist"), ["/history"]);
        // Three are of a project's chat.
        assert_eq!(names("/").len(), COMMANDS.len() - 3);
        assert!(names("/nope").is_empty());
    }

    #[test]
    fn only_a_command_being_typed_gets_suggestions() {
        assert!(completions("hello", Place::Own).is_empty());
        assert!(completions("open /tmp/x", Place::Own).is_empty());
        assert!(completions("/clear now", Place::Own).is_empty());
        assert!(completions("", Place::Own).is_empty());
    }

    #[test]
    fn every_offered_command_is_one_the_parser_knows() {
        for (name, _) in COMMANDS {
            assert!(
                !matches!(parse(name), SlashAction::Unknown(_) | SlashAction::NotSlash),
                "{name} is offered but not handled"
            );
        }
    }

    #[test]
    fn unknown_slash_returns_unknown_with_command_name() {
        match parse("/foo bar") {
            SlashAction::Unknown(name) => assert_eq!(name, "/foo"),
            other => panic!("expected Unknown, got {other:?}"),
        }
    }

    #[test]
    fn a_task_is_offered_only_what_works_in_its_chat() {
        let in_projects = ["/task", "/stop", "/limit"];
        assert_eq!(
            commands(Place::Own).count(),
            COMMANDS.len() - in_projects.len()
        );
        let names: Vec<_> = commands(Place::Task(3)).map(|(name, _)| name).collect();
        for own in ["/sessions", "/new", "/back", "/settings", "/agent", "/case"] {
            assert!(!names.contains(&own), "{own}");
            assert!(not_here(&parse(own), Place::Own).is_none(), "{own}");
        }
        for works in ["/clear", "/history", "/plan", "/agents", "/exit"] {
            assert!(names.contains(&works), "{works}");
        }
        assert!(completions("/se", Place::Task(3)).is_empty());
        let why = not_here(&parse("/back"), Place::Task(3)).expect("it goes nowhere");
        assert!(why.contains("task throw-away 3"), "{why}");

        let names: Vec<_> = commands(Place::Project).map(|(name, _)| name).collect();
        for its in in_projects.into_iter().chain(["/clear", "/exit"]) {
            assert!(names.contains(&its), "{its}");
        }
        for own in ["/sessions", "/back", "/model", "/agent", "/again"] {
            assert!(!names.contains(&own), "{own}");
        }
        for other in [Place::Own, Place::Task(3)] {
            let why = not_here(&parse("/task merge 3"), other).expect("there is no project");
            assert!(why.contains("project chat"), "{why}");
        }
    }
}
