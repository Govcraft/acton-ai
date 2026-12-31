//! Command-line interface for acton-ai.
//!
//! Provides a scriptable CLI with session management, autonomous heartbeat,
//! chat, and job execution capabilities.
//!
//! This module is the `acton-ai` command's own code. It is public only
//! because the binary is built on the library, and it carries no promise
//! between releases: anything in it can change or go in any version. Build
//! an application on the rest of the crate.

mod agents;
mod chat_session;
pub mod chat_ui;
pub mod commands;
mod editor;
pub mod error;
mod first_run;
pub mod output;
mod overrides;
mod own_files;
mod projects;
use crate::heap::on_heap;
use crate::project;
mod chat_changes;
mod chat_records;
mod project_memory;
mod run_record;
pub mod runtime;
pub(crate) mod settings;
mod setup;
pub mod stopping;
mod tasks;
pub mod trust;
mod turn_shelf;
mod typed;

use clap::{Parser, Subcommand};
use error::exit_code;
use output::{OutputMode, OutputWriter};
pub use overrides::{ConfigOverrides, ConfigSource};
use runtime::FailedRequests;
use std::path::PathBuf;

/// The name the binary is built and documented under.
const DEFAULT_PROGRAM_NAME: &str = "acton-ai";

/// The name this application gives itself in what it shares with others, such
/// as who saved a fact. Not [`program_name`], which a launcher may change.
pub(crate) const APP_NAME: &str = "acton-ai";

/// The name this program was started under, for a line that tells the
/// reader a command to run next.
///
/// A copy installed beside the released one, as `acton-ai-dev` say, has its
/// own config and sessions. Telling its user to run `acton-ai chat` would
/// send them to the other install.
///
/// A launcher that starts the binary under another name than its own, a
/// script named `acton-ai-dev` that runs `~/.local/share/acton-ai-dev/acton-ai`
/// say, sets [`PROGRAM_NAME_ENV`] to the name its user types.
#[must_use]
pub(crate) fn program_name() -> String {
    named(
        std::env::var_os(PROGRAM_NAME_ENV).as_deref(),
        std::env::args_os().next().as_deref(),
    )
}

/// The app this CLI signs in to ChatGPT as, and where it keeps that
/// sign-in: the user configuration folder, never a project's folder, so
/// that it cannot end up in a repository.
///
/// Every copy of the CLI on a machine is the same app to OpenAI and
/// shares the one sign-in.
#[cfg(any(feature = "tls-ring", feature = "fips"))]
pub(crate) fn chatgpt_app() -> Result<crate::chatgpt::ChatGptApp, error::CliError> {
    let folder = chatgpt_dir().ok_or_else(|| {
        error::CliError::configuration(
            "there is no user configuration folder to keep the ChatGPT sign-in in",
        )
    })?;
    let app = crate::chatgpt::ChatGptApp::new("acton-ai", folder);
    // For this project's own tests, which sign in to a stand-in on this
    // machine. An address that is neither OpenAI's nor local is refused
    // when the sign-in starts.
    Ok(match std::env::var(CHATGPT_STAND_IN_ENV) {
        Ok(base) if !base.is_empty() => {
            app.with_endpoints(crate::chatgpt::Endpoints::stand_in(&base))
        }
        _ => app,
    })
}

/// The folder the CLI keeps its ChatGPT sign-in in, whether or not anyone
/// has signed in: `chatgpt` under the user configuration folder, or the
/// folder `ACTON_AI_CHATGPT_DIR` names. No tool of any run may read it.
#[cfg(any(feature = "tls-ring", feature = "fips"))]
pub(crate) fn chatgpt_dir() -> Option<std::path::PathBuf> {
    match std::env::var_os(crate::safe_defaults::SIGN_IN_FOLDER_ENV) {
        Some(folder) if !folder.is_empty() => Some(folder.into()),
        _ => crate::config::xdg_config_dir().map(|folder| folder.join("chatgpt")),
    }
}

/// Points the ChatGPT sign-in at a stand-in on this machine, for tests.
#[cfg(any(feature = "tls-ring", feature = "fips"))]
pub(crate) const CHATGPT_STAND_IN_ENV: &str = "ACTON_AI_CHATGPT_STAND_IN";

/// The environment variable a launcher sets to the name its user types.
pub(crate) const PROGRAM_NAME_ENV: &str = "ACTON_AI_PROGRAM_NAME";

/// The name to print: the one a launcher gave when it can be typed back,
/// otherwise the one the program was started as.
fn named(given: Option<&std::ffi::OsStr>, arg0: Option<&std::ffi::OsStr>) -> String {
    match given.map(|given| invoked_as(Some(given))) {
        Some(name) if given.is_some_and(|given| given == name.as_str()) => name,
        _ => invoked_as(arg0),
    }
}

/// The name to print for a program started as `arg0`.
///
/// The directory and a Windows `.exe` are dropped, since the name is only
/// worth repeating when typing it again finds the same program. A name the
/// reader could not type back as one word, or that could rewrite the line
/// it is printed on, gives way to the default.
fn invoked_as(arg0: Option<&std::ffi::OsStr>) -> String {
    let name = arg0
        .map(std::path::Path::new)
        .and_then(std::path::Path::file_name)
        .and_then(std::ffi::OsStr::to_str)
        .map(|name| {
            let stem = name.len().saturating_sub(4);
            match name.get(stem..) {
                Some(extension) if extension.eq_ignore_ascii_case(".exe") => &name[..stem],
                _ => name,
            }
        })
        .filter(|name| {
            !name.is_empty()
                && name
                    .chars()
                    .all(|c| c.is_alphanumeric() || matches!(c, '-' | '_' | '.' | '+'))
        });
    name.unwrap_or(DEFAULT_PROGRAM_NAME).to_string()
}

/// Acton-AI: An agentic AI framework built on the actor model.
#[derive(Parser, Debug)]
#[command(
    name = "acton-ai",
    mut_subcommands(overrides::command_args),
    version,
    about = "An agentic AI framework built on the actor model",
    long_about = "Acton-AI provides scriptable AI agents with persistent sessions,\n\
                  autonomous task execution, and tool-using capabilities."
)]
pub struct Cli {
    /// Output in JSON format (machine-readable).
    #[arg(long, global = true)]
    pub json: bool,

    /// Path to configuration file (overrides default search paths).
    #[arg(long, global = true)]
    pub config: Option<PathBuf>,

    /// Configuration edits that apply only to this invocation.
    #[command(flatten)]
    pub overrides: ConfigOverrides,

    /// Use this provider and not the default or the job's. For `agent new` and
    /// `agent edit` it is the one the agent answers on.
    #[arg(long, global = true)]
    pub provider: Option<String>,

    /// What this invocation may touch, and who approves it.
    #[command(flatten)]
    pub trust: trust::TrustArgs,

    /// Increase verbosity (-v info, -vv debug, -vvv trace).
    #[arg(short, long, action = clap::ArgAction::Count, global = true)]
    pub verbose: u8,

    /// Suppress all stderr output.
    #[arg(short, long, global = true)]
    pub quiet: bool,

    /// The command to execute.
    #[command(subcommand)]
    pub command: Commands,
}

const RESPONSE_HELP: &str = "With --json, schemaVersion 2 reports the final stop_reason. \
    A value of max_tokens signals a truncated response.\n\
    Usage sums all rounds. input_tokens excludes cached input. output_tokens includes \
    reasoning_tokens. Unreported counts are zero.";

/// Available CLI commands.
#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Write a starter configuration file for this project.
    ///
    /// Picks the provider whose API key is in the environment, or the one
    /// named by --provider (anthropic, openai or ollama). The file names the environment variable to read
    /// the key from and never contains the key itself.
    Init(commands::init::InitArgs),

    /// Autonomous wake-up cycle — review and execute due heartbeat entries.
    Heartbeat(commands::heartbeat::HeartbeatArgs),

    /// Inspect and verify the tamper-evident tool-invocation trail.
    Audit(commands::audit::AuditArgs),

    /// Send a message or start an interactive chat session.
    #[command(
        long_about = "Send a single message, pipe input, or open an interactive \
                            REPL with persistent per-session history.\n\n\
                            EXAMPLES:\n  \
                              Single-shot:    acton-ai chat -m \"what is rust?\"\n  \
                              From file:      acton-ai chat < question.txt\n  \
                              From pipe:      git log -5 --oneline | acton-ai chat --system \"Summarize these commits.\"\n  \
                              Interactive:    acton-ai chat\n  \
                              Resume session: acton-ai chat --session work\n\n\
                            Without --session, the chat is the one that belongs to the \
                            project this is started in: the Git checkout the workspace is \
                            part of, or the workspace itself outside one.\n\n\
                            JSON OUTPUT:\n  \
                              With --json, single-shot responses are one line:\n    \
                              {\"schemaVersion\":2,\"session\":\"my-project\",\"role\":\"assistant\",\n     \
                               \"text\":\"...\",\"tokenCount\":42,\"stop_reason\":\"end_turn\",\n     \
                               \"input_tokens\":90,\"output_tokens\":60,\"reasoning_tokens\":12}",
        after_long_help = RESPONSE_HELP
    )]
    Chat(commands::chat::ChatArgs),

    /// Execute a named job from the configuration file.
    #[command(name = "run-job", after_long_help = RESPONSE_HELP)]
    RunJob(commands::run_job::RunJobArgs),

    /// Run a job over a dataset of cases and score the answers.
    #[command(
        long_about = "Run a job once or more for every case in a dataset, check each \
                            answer against its case, and report the pass rate. Compare \
                            with an earlier run using --baseline. Exits with code 8 when \
                            the answers miss the bar set by --fail-under and --max-drop. \
                            With neither flag and no baseline, every trial has to pass."
    )]
    Eval(commands::eval::EvalArgs),

    /// Turn the record of a run into a case for `eval`.
    #[command(
        long_about = "Read a run record and write the input that run was given as one \
                            case of an eval dataset, with the checks its answer should have \
                            met. Only the input is taken from the record. Values marked as \
                            credentials are replaced with [redacted]; private data is not \
                            recognised, so read the case before committing it."
    )]
    Case(commands::eval::case::CaseArgs),

    /// Sign in to use your ChatGPT plan instead of an API key.
    #[command(
        long_about = "Sign in with ChatGPT, so that a provider with `type = \"chatgpt\"` \
                            sends its requests on your ChatGPT plan instead of an API key. \
                            Opens your browser at OpenAI's sign-in page and waits for you to \
                            finish there. The sign-in is kept in the user configuration \
                            folder, readable by you only, and never in a config file. At a \
                            terminal it then asks which model to use and adds the provider \
                            to your config file; --model does that without asking.\n\n\
                            This uses OpenAI's Sign in with ChatGPT for open-source apps that \
                            run on your own machine. Requests count against your plan's \
                            limits: see https://chatgpt.com/settings/usage."
    )]
    Login(commands::login::LoginArgs),

    /// Sign out of ChatGPT on this machine.
    Logout(commands::login::LogoutArgs),

    /// Manage persistent sessions (list, show, delete).
    Session(commands::session::SessionArgs),

    /// See and control what the model has saved about this project.
    #[command(
        long_about = "A chat saves facts about the project it is started in and tells \
                            them to every later chat there. List them and where each came \
                            from, add one, correct one, forget one, read the history of \
                            every change, or export them. The project is the Git checkout \
                            the workspace is part of. `chat --no-memory` or `[cli] memory = \
                            false` turns memory off."
    )]
    Memory(commands::memory::MemoryArgs),

    /// List, make, change and remove agents for chats to run as.
    #[command(
        long_about = "An agent is a name, a provider and model, a reasoning effort, tools and \
                            instructions, kept in one Markdown file. Yours are in \
                            ~/.agents/agents and a project's in its .agents/agents. Start a \
                            chat as one with `chat --agent NAME`.\n\n\
                            EXAMPLES:\n  \
                              acton-ai agent new reviewer --description \"Looks for faults.\" \\\n    \
                                --provider claude --effort high --tools read_file,grep,glob \\\n    \
                                --instructions \"Name the line that is wrong.\"\n  \
                              acton-ai agent edit reviewer --provider local\n  \
                              acton-ai agent edit reviewer\n\n\
                            Without options, `agent edit` opens the file in your $VISUAL or \
                            $EDITOR. A change that somebody else made to the file meanwhile is \
                            never overwritten."
    )]
    Agent(commands::agent::AgentArgs),

    /// List, make, change and remove projects: a goal, a folder, and who
    /// works on it. Or talk with a project's coordinator.
    #[command(
        long_about = "A project is what you work on: a goal, the folder it is about, the \
                            agents that work on it, the providers that may see it, what its tasks \
                            may use, and what everybody is told. Each is a file in \
                            ~/.agents/projects, which other applications built on acton-ai read \
                            too.\n\n\
                            Examples:\n  \
                              acton-ai project new \"stats-lib 1.0\" --goal \"Ship 1.0.\" \\\n    \
                                --team builder,reviewer --budget-usd 20\n  \
                              acton-ai project list\n  \
                              acton-ai project edit stats-lib-1-0 --task-budget-usd 2.50\n  \
                              acton-ai project edit stats-lib-1-0\n  \
                              acton-ai project chat\n  \
                              acton-ai project chat -m \"Add streaming percentiles.\"\n\n\
                            `project chat` talks with the project's coordinator, a model that \
                            hands out tasks within the project's limit and tells you how they \
                            stand. \
                            Without options, `project edit` opens the file in your $VISUAL or \
                            $EDITOR. A change that somebody else made to the file meanwhile is \
                            never overwritten."
    )]
    Project(commands::project::ProjectArgs),

    /// Hand out work in a project, see what became of it, and merge it.
    #[command(
        long_about = "A task is work that an agent does in a project. One that changes files \
                            has a git worktree of its own, so that nothing in your folder changes \
                            until you merge it. The project is the one about the folder you are \
                            in, unless --project names another. Other applications built on \
                            acton-ai have the same tasks.\n\n\
                            Examples:\n  \
                              acton-ai task new \"Add streaming percentiles.\" --agent builder\n  \
                              acton-ai task list\n  \
                              acton-ai task diff 3\n  \
                              acton-ai task say 3 \"Test the empty list too.\"\n  \
                              acton-ai task merge 3\n\n\
                            `new`, `start` and `say` wait for the answer and write it to standard \
                            output. Run several at once in terminals of their own. Nobody is \
                            asked meanwhile: an agent edits files in its own worktree, and \
                            commands are refused unless --approval auto or [tool_policy] allow \
                            lets them run."
    )]
    Task(commands::task::TaskArgs),

    /// Show the resolved configuration file and effective values.
    #[command(long_about = "Display which configuration file the CLI loaded (or \
                            was overridden to load via --config), the full search \
                            order with a marker on the matching path, the database \
                            path, and every effective value after merging config \
                            and CLI overrides. API keys set directly in the TOML \
                            are redacted; keys sourced from environment variables \
                            show only the variable name and whether it's set.")]
    Config(commands::config::ConfigArgs),

    /// List the settings, or save a change to one.
    #[command(
        long_about = "List the settings a chat runs with: what each is and where the \
                            value came from (a flag, the environment, the configuration \
                            file or the default). An API key is never shown, only whether \
                            one is set and where from.\n\n\
                            `settings set NAME VALUE` checks a value and saves it to the \
                            configuration file, keeping the file's comments. Inside a \
                            chat, `/settings` lists the same settings and can also change \
                            some of them for that chat alone."
    )]
    Settings(commands::settings::SettingsArgs),

    /// Ask a running acton-ai process what it is doing.
    #[command(
        long_about = "Connect to a running process over its introspection socket \
                            and print what it is doing right now: admission state, \
                            turns and tool calls in flight, provider circuit-breaker \
                            health, MCP server generations, and usage totals.\n\n\
                            The socket is found from --socket, then the `[introspection] \
                            socket_path` config key, then the default runtime directory. \
                            A process only listens when it has been configured to."
    )]
    Status(commands::introspect::StatusArgs),

    /// Tell a running process to stop admitting new turns.
    #[command(
        long_about = "Stop a running process admitting new turns. Turns already \
                            running are never interrupted, and callers that try to start \
                            one get a refusal naming `acton-ai resume` as the way back."
    )]
    Pause(commands::introspect::PauseArgs),

    /// Tell a paused or draining process to admit turns again.
    Resume(commands::introspect::ResumeArgs),

    /// Stay resident and run the heartbeat once per tick.
    #[command(
        long_about = "Launch once and run a heartbeat pass each time a tick arrives \
                            on the introspection socket, instead of starting a whole \
                            process per wake-up. A systemd timer fires `acton-ai tick`; \
                            each pass runs what was due at the tick's time.\n\n\
                            Needs an [introspection] section with a socket_path, so the \
                            timer's `acton-ai tick` can find the process. With \
                            --tick-journal, every tick is recorded before any work starts."
    )]
    Serve(commands::serve::ServeArgs),

    /// Tell a running process that time has passed.
    #[command(
        long_about = "Ask a running `acton-ai serve` process to record a tick. The \
                            process stamps the tick with its own clock — this command \
                            cannot choose the time — journals it, and runs whatever is \
                            due. Exits non-zero unless the process confirms it recorded \
                            the tick, so the timer unit that fired it shows as failed. \
                            After a timeout the tick may still have been recorded."
    )]
    Tick(commands::introspect::TickArgs),

    /// Stop admitting new turns and report when the last one finishes.
    #[command(
        long_about = "Stop a running process admitting new turns and report how \
                            many are still running. With --wait, keep reporting until \
                            the last one finishes, which is what makes this safe to put \
                            in a systemd ExecStop or a deploy script."
    )]
    Drain(commands::introspect::DrainArgs),
}

/// Run the CLI with the parsed arguments.
///
/// Returns the process exit code.
pub async fn run(mut cli: Cli) -> i32 {
    cli.overrides.trust_project = cli.trust.trust_project_config;
    let failed_requests = match cli.command {
        Commands::Eval(_) => FailedRequests::Nowhere,
        Commands::Chat(_) => FailedRequests::NotOnScreen,
        Commands::Task(ref args) if args.opens_a_chat() => FailedRequests::NotOnScreen,
        _ => FailedRequests::WithTheRest,
    };
    runtime::init_tracing(cli.verbose, cli.quiet, failed_requests);

    let mode = if cli.json {
        OutputMode::Json
    } else {
        OutputMode::Plain
    };
    let output = OutputWriter::new(mode).with_quiet(cli.quiet);

    let config_path = cli.config.as_ref();
    let source = ConfigSource::new(config_path, &cli.overrides);
    let provider = cli.provider.as_deref();

    let result = match &cli.command {
        Commands::Audit(_) | Commands::Status(_) | Commands::Pause(_) | Commands::Resume(_) | Commands::Drain(_) | Commands::Tick(_) | Commands::Init(_) | Commands::Login(_) | Commands::Logout(_)
            if !cli.overrides.is_empty() => Err(error::CliError::request(
                "--set and --unset require a runtime, config or session command. Use --file for audit or --socket for runtime controls.",
            )),
        Commands::Init(args) => commands::init::execute(args, &output, provider),
        Commands::Heartbeat(args) => {
            on_heap(|| commands::heartbeat::execute(args, &output, source, provider, &cli.trust)).await
        }
        Commands::Audit(args) => commands::audit::execute(args, &output, config_path),
        Commands::Chat(args) => {
            on_heap(|| commands::chat::execute(args, &output, source, provider, &cli.trust)).await
        }
        Commands::RunJob(args) => {
            on_heap(|| commands::run_job::execute(args, &output, source, provider, &cli.trust)).await
        }
        Commands::Eval(args) => {
            on_heap(|| commands::eval::execute(args, &output, source, provider, &cli.trust)).await
        }
        Commands::Case(args) => commands::eval::case::execute(args, &output, source),
        Commands::Login(args) => on_heap(|| commands::login::login(args, &output, source)).await,
        Commands::Logout(args) => on_heap(|| commands::login::logout(args, &output)).await,
        Commands::Session(args) => {
            on_heap(|| commands::session::execute(args, &output, source, provider)).await
        }
        Commands::Memory(args) => {
            on_heap(|| commands::memory::execute(args, &output, source, &cli.trust)).await
        }
        Commands::Agent(args) => {
            on_heap(|| commands::agent::execute(args, &output, source, provider, &cli.trust)).await
        }
        Commands::Project(args) => {
            on_heap(|| commands::project::execute(args, &output, source, provider, &cli.trust)).await
        }
        Commands::Task(args) => {
            on_heap(|| commands::task::execute(args, &output, source, provider, &cli.trust)).await
        }
        Commands::Config(args) => commands::config::execute(args, &output, source, provider),
        Commands::Settings(args) => {
            on_heap(|| commands::settings::execute(args, &output, source, provider, &cli.trust))
                .await
        }
        Commands::Status(args) => {
            on_heap(|| commands::introspect::execute_status(args, &output, config_path)).await
        }
        Commands::Pause(args) => {
            on_heap(|| commands::introspect::execute_pause(args, &output, config_path)).await
        }
        Commands::Resume(args) => {
            on_heap(|| commands::introspect::execute_resume(args, &output, config_path)).await
        }
        Commands::Drain(args) => {
            on_heap(|| commands::introspect::execute_drain(args, &output, config_path)).await
        }
        Commands::Serve(args) => {
            on_heap(|| commands::serve::execute(args, &output, source, provider, &cli.trust)).await
        }
        Commands::Tick(args) => {
            on_heap(|| commands::introspect::execute_tick(args, &output, config_path)).await
        }
    };

    match result {
        Ok(()) => exit_code::SUCCESS,
        Err(err) => {
            let hint = err.hint();
            let _ = output.error_with_hint(&err.to_string(), hint.as_deref());
            // A script reading stdout gets the failure in the format it
            // asked for. The line on stderr stays for whoever reads the log.
            if output.mode() == OutputMode::Json && !err.answer_was_printed() {
                let _ = output.write_json(&err.to_json());
            }
            err.exit_code()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every command, with the names that lead to it.
    fn every_command(
        command: &clap::Command,
        path: &str,
        found: &mut Vec<(String, clap::Command)>,
    ) {
        let path = if path.is_empty() {
            command.get_name().to_string()
        } else {
            format!("{path} {}", command.get_name())
        };
        found.push((path.clone(), command.clone()));
        for child in command.get_subcommands() {
            every_command(child, &path, found);
        }
    }

    /// Where a sentence holds more than one space in a row: a letter or a
    /// comma, spaces, then a small letter. Columns of examples are lined up
    /// with spaces after a colon, and are left alone.
    fn gap_in_a_sentence(text: &str) -> Option<String> {
        let chars: Vec<char> = text.chars().collect();
        let mut at = 0;
        while at < chars.len() {
            if chars[at] != ' ' {
                at += 1;
                continue;
            }
            let start = at;
            while at < chars.len() && chars[at] == ' ' {
                at += 1;
            }
            let before = start.checked_sub(1).map(|i| chars[i]);
            let after = chars.get(at).copied();
            let in_a_sentence = before.is_some_and(|c| c.is_alphabetic() || matches!(c, ',' | ';'))
                && after.is_some_and(char::is_lowercase);
            if at - start > 1 && in_a_sentence {
                let from = start.saturating_sub(20);
                let to = (at + 20).min(chars.len());
                return Some(chars[from..to].iter().collect());
            }
        }
        None
    }

    #[test]
    fn no_help_text_has_a_gap_where_a_line_was_joined() {
        // A long help text is written over several source lines. One that
        // loses the backslash at the end of a line keeps the next line's
        // indentation as a run of spaces in the middle of a sentence.
        assert!(gap_in_a_sentence("tells                    them").is_some());
        assert!(gap_in_a_sentence("one, two,   three").is_some());
        assert!(gap_in_a_sentence("From file:      acton-ai chat < q.txt").is_none());
        assert!(gap_in_a_sentence("a sentence. Another one").is_none());

        let mut commands = Vec::new();
        every_command(&Cli::command(), "", &mut commands);
        assert!(
            commands
                .iter()
                .any(|(path, _)| path.ends_with("memory forget")),
            "the walk reaches subcommands"
        );
        for (path, command) in &commands {
            let mut texts: Vec<(String, String)> = Vec::new();
            for (what, text) in [
                ("about", command.get_about()),
                ("long about", command.get_long_about()),
                ("after help", command.get_after_help()),
                ("after long help", command.get_after_long_help()),
            ] {
                if let Some(text) = text {
                    texts.push((what.to_string(), text.to_string()));
                }
            }
            for arg in command.get_arguments() {
                for text in [arg.get_help(), arg.get_long_help()].into_iter().flatten() {
                    texts.push((format!("--{}", arg.get_id()), text.to_string()));
                }
            }
            for (what, text) in texts {
                assert_eq!(
                    gap_in_a_sentence(&text),
                    None,
                    "the {what} text of `{path}` has a run of spaces in a sentence"
                );
            }
        }
    }

    #[test]
    fn the_program_is_named_as_it_was_started() {
        use std::ffi::OsStr;
        let cases = [
            ("acton-ai", "acton-ai"),
            ("acton-ai-dev", "acton-ai-dev"),
            ("/home/me/.local/bin/acton-ai-dev", "acton-ai-dev"),
            ("./target/release/acton-ai", "acton-ai"),
            // A version in the name is not an extension to drop.
            ("acton-ai-0.43", "acton-ai-0.43"),
            ("acton-ai.exe", "acton-ai"),
            ("acton-ai-dev.EXE", "acton-ai-dev"),
        ];

        for (arg0, name) in cases {
            assert_eq!(invoked_as(Some(OsStr::new(arg0))), name, "{arg0}");
        }
    }

    #[test]
    fn a_launcher_says_the_name_its_user_types() {
        use std::ffi::OsStr;
        let started = Some(OsStr::new("/home/me/.local/share/acton-ai-dev/acton-ai"));

        assert_eq!(named(None, started), "acton-ai");
        assert_eq!(
            named(Some(OsStr::new("acton-ai-dev")), started),
            "acton-ai-dev"
        );
        // The name is repeated only as it was given: one word to type.
        // Anything else, a path included, gives way to how it was started.
        for given in [
            "",
            "my agent",
            "/usr/bin/acton-ai-dev",
            "x\u{1b}[2Krm",
            "a;b",
            "dev.exe",
        ] {
            assert_eq!(
                named(Some(OsStr::new(given)), started),
                "acton-ai",
                "{given:?}"
            );
        }
    }

    #[test]
    fn a_name_that_cannot_be_typed_back_gives_way_to_the_default() {
        use std::ffi::OsStr;

        assert_eq!(invoked_as(None), "acton-ai");
        for arg0 in ["", "/", "my agent", "x\u{1b}[2Krm", "a;b", ".exe"] {
            assert_eq!(invoked_as(Some(OsStr::new(arg0))), "acton-ai", "{arg0:?}");
        }
    }
    use clap::CommandFactory;

    #[test]
    fn the_command_tree_is_internally_consistent() {
        // clap's own audit: duplicate long flags, conflicting short flags, and
        // ill-formed `global = true` propagation are all compile-clean and only
        // panic at parse time, so this runs the check up front.
        Cli::command().debug_assert();
    }

    #[test]
    fn the_introspection_commands_are_reachable_by_their_documented_names() {
        // These four strings appear in the module docs, the README, and every
        // systemd unit anyone writes. Renaming a subcommand is a breaking
        // change to an interface with no compiler to catch it.
        for name in ["status", "pause", "resume", "drain", "tick"] {
            let cli = Cli::try_parse_from(["acton-ai", name]).expect("{name} should parse");
            let parsed = matches!(
                (&cli.command, name),
                (Commands::Status(_), "status")
                    | (Commands::Pause(_), "pause")
                    | (Commands::Resume(_), "resume")
                    | (Commands::Drain(_), "drain")
                    | (Commands::Tick(_), "tick")
            );
            assert!(parsed, "`acton-ai {name}` dispatched to the wrong command");
        }
    }

    #[test]
    fn the_socket_flag_is_accepted_by_every_introspection_command() {
        for name in ["status", "pause", "resume", "drain", "tick"] {
            Cli::try_parse_from(["acton-ai", name, "--socket", "/run/a.sock"])
                .unwrap_or_else(|e| panic!("`{name} --socket` must parse: {e}"));
        }
    }

    #[test]
    fn serve_takes_a_tick_journal_and_a_session() {
        let cli = Cli::try_parse_from([
            "acton-ai",
            "serve",
            "--tick-journal",
            "/var/lib/agent/ticks.jsonl",
            "--session",
            "main",
        ])
        .expect("parses");
        let Commands::Serve(args) = cli.command else {
            panic!("expected serve");
        };
        assert_eq!(
            args.tick_journal.as_deref(),
            Some(std::path::Path::new("/var/lib/agent/ticks.jsonl"))
        );
        assert_eq!(args.session.as_deref(), Some("main"));
    }

    #[test]
    fn drain_defaults_to_not_waiting() {
        let cli = Cli::try_parse_from(["acton-ai", "drain"]).expect("parses");
        let Commands::Drain(args) = cli.command else {
            panic!("expected drain");
        };
        // The default has to be the non-blocking one: a bare `drain` in an
        // ExecStop that silently blocked for five minutes would be a very
        // surprising deploy.
        assert!(!args.wait);
        assert_eq!(
            args.timeout,
            commands::introspect::DEFAULT_DRAIN_TIMEOUT_SECS
        );
    }

    #[test]
    fn drain_accepts_an_explicit_wait_and_timeout() {
        let cli =
            Cli::try_parse_from(["acton-ai", "drain", "--wait", "--timeout", "0"]).expect("parses");
        let Commands::Drain(args) = cli.command else {
            panic!("expected drain");
        };
        assert!(args.wait);
        // Zero is the documented "wait indefinitely" value, so it must survive
        // parsing rather than being rejected as out of range.
        assert_eq!(args.timeout, 0);
    }

    #[test]
    fn the_global_json_flag_reaches_the_introspection_commands() {
        // `--json` is declared once, globally. A subcommand added without
        // thought could shadow it, and scripted `status --json` is the main
        // consumer of this whole surface.
        let cli = Cli::try_parse_from(["acton-ai", "status", "--json"]).expect("parses");
        assert!(cli.json);
    }
}
