//! The `chat` command — send messages and manage conversations.
//!
//! Supports single-shot messages (`--message`), stdin piping, and
//! interactive terminal chat with session persistence. Accepts a repeatable
//! `--skill-dir` flag that loads agent skills into the runtime; the model
//! can then discover them via `list_skills` / `activate_skill`.

mod making;
mod one_message;

use self::making::Making;
use super::sampling::SamplingArgs;
use crate::cli::chat_changes::ChatChanges;
use crate::cli::chat_session::{self, SessionChoice};
use crate::cli::chat_ui::{outcome_lines, Left};
use crate::cli::error::CliError;
use crate::cli::output::{OutputWriter, ResponseMetadata};
use crate::cli::project::Project;
use crate::cli::runtime::CliRuntime;
use crate::cli::settings::keeper::{self, Reach};
use crate::cli::settings::{self, Flags, Launch, Ready, Relist, Running, Source};
use crate::cli::trust::{Trust, TrustArgs};
use crate::cli::typed::ChatTyped;
use crate::cli::ConfigSource;
use crate::config::conversation::OpensOn;
use crate::conversation::DEFAULT_SYSTEM_PROMPT;
use crate::memory::facts::window_holds_memory;
use crate::session::row::Question;
use crate::session::sessions::OpenSession;
use crate::shell::ShellOptions;
use acton_reactive::prelude::ActorHandleInterface as _;
use serde::Serialize;
use std::io::{self, Read as _};
use std::path::PathBuf;

/// Options for the chat command.
#[derive(Debug, clap::Args)]
pub struct ChatArgs {
    /// Session name to use. Without one, and without cli.default_session,
    /// the chat of the project this is started in: the Git checkout the
    /// workspace is part of, or the workspace itself outside one.
    #[arg(long, env = "ACTON_SESSION")]
    pub session: Option<String>,

    /// Message to send (reads from stdin if omitted and not a TTY).
    #[arg(short, long)]
    pub message: Option<String>,

    /// Image file to send with the message (repeatable). JPEG, PNG, GIF or
    /// WebP. Needs --message or piped input, and a model that accepts
    /// images. The images stay in the session.
    #[arg(long = "image", value_name = "PATH")]
    pub images: Vec<PathBuf>,

    /// System prompt override.
    #[arg(long)]
    pub system: Option<String>,

    /// Sampling settings for every turn of this chat invocation.
    #[command(flatten)]
    pub sampling: SamplingArgs,

    /// JSON object of extra model request fields for this chat invocation.
    /// Each top-level key overrides its provider default.
    #[arg(long, value_name = "JSON", value_parser = super::parse_extra_body)]
    pub extra_body: Option<crate::llm::ExtraBody>,

    /// Create the session named by --session if it doesn't exist. A
    /// project's own chat is created the first time without this.
    #[arg(long)]
    pub create: bool,

    /// Disable streaming output (collect full response before printing).
    #[arg(long)]
    pub no_stream: bool,

    /// Skill file or directory to load (repeatable).
    ///
    /// Each occurrence appends one path. Paths may point at a single `.md`
    /// skill or a directory that's scanned recursively. Appends to any
    /// `[skills] paths = [...]` entries in the config file.
    #[arg(long = "skill-dir", short = 's', value_name = "PATH")]
    pub skill_dirs: Vec<PathBuf>,

    /// Render assistant responses as formatted markdown at the line prompt
    /// (`TERM=dumb` or `ACTON_AI_CHAT_UI=classic`). Disables token streaming
    /// there: the full response is buffered, then rendered at once. Falls
    /// back to plain text when stdout is piped or NO_COLOR is set. The
    /// interactive chat with the input box formats answers as they stream
    /// and does not need this flag.
    #[arg(long)]
    pub render: bool,

    /// Do not use the project's memory in this chat: the model is not told
    /// the facts saved for the project and gets no tools to save, correct
    /// or forget them. `[cli] memory = false` does the same for every chat.
    #[arg(long)]
    pub no_memory: bool,

    /// Keep only each turn's message and answer in the chat, not what its
    /// tools returned. Later turns then cannot use what an earlier one
    /// read or ran, and requests stay smaller. The same as
    /// `keep_tool_rounds = false` under `[context]`.
    #[arg(long)]
    pub no_tool_history: bool,
}

/// Keep the original chat fields in camelCase alongside the shared metadata.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ChatResponse {
    #[serde(flatten)]
    metadata: ResponseMetadata,
    session: String,
    role: String,
    text: String,
    token_count: usize,
}

/// Execute the chat command.
pub async fn execute<'a>(
    args: &ChatArgs,
    output: &OutputWriter,
    config_path: impl Into<ConfigSource<'a>>,
    provider_override: Option<&str>,
    trust: &TrustArgs,
) -> Result<(), CliError> {
    // Pre-validate skill paths so a typo surfaces as a friendly CliError
    // instead of the framework's generic Configuration error at launch.
    for path in &args.skill_dirs {
        if !path.exists() {
            return Err(CliError::request(format!(
                "--skill-dir path not found: {}",
                path.display()
            )));
        }
    }

    // Somebody is at the terminal for the whole run only in the REPL, so
    // only there can a tool call wait for an answer. The chat screen staffs
    // the approval desk once it is up.
    let interactive = args.message.is_none() && OutputWriter::stdin_is_tty();

    let source: ConfigSource<'_> = config_path.into();
    // What the folder's own file may decide is settled with the person
    // before anything is launched from it.
    let source = if interactive { source.asked()? } else { source };
    let (mut config, _, mut config_file) = CliRuntime::load_config(source)?;
    // A first run has no provider to chat with. Somebody at a terminal is
    // asked which to use, and the chat goes on with the file that answer
    // is written to. Everyone else is told what to run, further down.
    let asked = interactive
        && args.images.is_empty()
        && crate::cli::first_run::can_settle(&config).is_err()
        && crate::cli::first_run::can_ask(source.explicit.is_some(), provider_override.is_some());
    if asked {
        if !crate::cli::first_run::ask(output, source).await? {
            // They left without choosing, and were told how to come back.
            // Nothing failed.
            return Ok(());
        }
        (config, _, config_file) = CliRuntime::load_config(source)?;
    }
    config.limit_answers_of(provider_override, args.sampling.max_tokens);

    // What `/settings` lists: the configuration as this chat runs with it,
    // and which of its values the file holds. Only a chat with a person in
    // it has the command. It is read after a first run has written its
    // file, so the list names that file.
    let flags = AskedFor {
        approval: trust.approval,
        workspace: trust.workspace.is_some(),
    };
    let listed = if interactive {
        let mut config = config.clone();
        let provider_from = config
            .providers
            .is_empty()
            .then(|| crate::cli::first_run::provider_a_run_would_use(&mut config))
            .flatten();
        Some((config, source.origins()?, provider_from))
    } else {
        None
    };
    let defaults = config.cli.take().unwrap_or_default();
    let trust = Trust::resolve(trust, Some(&defaults), interactive)?;
    // Approvals can be changed from `/settings`, so a chat that starts
    // without them still has a desk to turn them on at.
    let mut trust = if interactive {
        trust.adjustable()
    } else {
        trust
    };
    // With a person here, a project's AGENTS.md is shown before it is used,
    // and the chat's loop sees to that. The runtime then reads none.
    let ask_about_files = interactive && std::mem::take(&mut trust.agents_md);
    if interactive {
        // An image belongs to one message, and in the interactive loop
        // there is not one yet. Refusing is better than attaching it to
        // whatever happens to be typed first.
        if !args.images.is_empty() {
            return Err(CliError::request(
                "--image needs a message to go with: add --message \"...\" or pipe the \
                 message on stdin",
            ));
        }
        // With no provider to launch with, the launch below refuses. That
        // is known now, and said on the window as it is.
        crate::cli::first_run::can_settle(&config)?;
        // The chat draws on an empty window. It is emptied here, before
        // the launch says anything: a warning about the configuration or
        // the model then stays on the screen, above the banner. A mistake
        // found above this line is reported on the window as it was.
        // After a first run's question the window is empty already, but
        // for the line that says what was chosen.
        if !asked {
            crate::cli::chat_ui::start_on_an_empty_window();
        }
    }
    // Settled here and not by the launch, so that a run beside the chat
    // asks the same provider.
    if config.providers.is_empty() {
        crate::cli::first_run::provider_from_environment(&mut config)?;
    }
    // The chat tells the model the date unless its config says not to, and
    // so does a run beside it.
    config
        .defaults
        .get_or_insert_with(Default::default)
        .date_in_prompt
        .get_or_insert(true);
    // What a run beside the chat is launched from: the same configuration,
    // with the chat's own section that was taken out of it above.
    let again = std::sync::Arc::new(crate::cli::chat_ui::AgainDesk {
        config: crate::config::ActonAIConfig {
            cli: Some(defaults.clone()),
            ..config.clone()
        },
        config_file: config_file.clone(),
    });
    // The file this chat read, whether it was named or found, is the one
    // its runtime's configuration keeper answers for and the one a saved
    // setting is written to. With no file, the first save creates the
    // person's own.
    let read_from = source.resolve();
    let saved_to = crate::config::config_file::target(read_from.as_deref()).ok();
    let rt = CliRuntime::from_config_with(
        config,
        source.explicit,
        provider_override,
        &args.skill_dirs,
        None,
        &trust,
        |mut builder| {
            if let Some(file) = read_from {
                builder = builder.config_file(file);
            }
            if let Some(file) = saved_to {
                builder = builder.save_settings_to(file);
            }
            if interactive {
                // What the launch has to say while a local model loads, or
                // about the window it was loaded with, goes above the
                // banner in the banner's style and not as a log line.
                // The same goes for a server or a skill path that is left
                // out: the person can chat without it, and reads why.
                // The pinned screen can say what an edit to the file did,
                // so its chat follows the file.
                builder
                    .follow_config_file(crate::cli::chat_ui::pinned())
                    .start_without_what_failed()
                    .launch_reporter(|event| {
                        crate::cli::chat_ui::banner::print_launch(&event);
                    })
            } else {
                builder
            }
        },
    )
    .await?;

    // The session named for this invocation or in the config, or else the
    // chat of the project this was started in. The store actor owns the
    // session database for the run: which session there is, and whether one
    // has to be made, is asked of it.
    let store = rt.open_store().await?;
    let project = Project::containing(&trust.workspace);
    let choice = SessionChoice::decide(
        args.session.as_deref(),
        args.create,
        defaults.default_session.as_deref(),
    );
    // Claimed until the store stops: the session is this process's alone
    // for as long as it writes to it.
    let mut opened = chat_session::open(
        &store,
        &choice,
        &project,
        args.system
            .as_deref()
            .or(defaults.default_system_prompt.as_deref())
            .unwrap_or(DEFAULT_SYSTEM_PROMPT),
    )
    .await?;
    let earlier_chat_note = if opened.created && opened.session.project.is_some() {
        chat_session::earlier_chat_note(
            &opened,
            &chat_session::list(&store).await?,
            &crate::cli::program_name(),
        )
    } else {
        None
    };
    // What the session remembers of the settings changed in it comes under
    // this command's flags and over the configuration.
    let remembered = opened.settings.clone();
    let own = remembered.clone().asked_for(
        provider_override.map(str::to_string),
        args.sampling.params(args.extra_body.as_ref()),
    );
    let sampling = own.sampling();
    // A session that was moved to another provider reopens on it, unless
    // this command names one. A provider the configuration no longer has
    // cannot answer, and the chat says so.
    let opens_on = own.opens_on(&rt.ai.providers());
    let default = rt.ai.default_provider_name();
    let moved_note = match &opens_on {
        // The conversation stayed on this machine or the person's own
        // network, and the provider that would answer now is elsewhere.
        // Nothing is sent there on the strength of a default.
        OpensOn::AskFirst { gone, host } => {
            let program = crate::cli::program_name();
            let gone = gone_provider(gone, &rt.ai.providers());
            return Err(CliError::configuration(format!(
                "session '{}' was on {gone}. The default provider, '{default}', would send this conversation to \
                 {host}, and until now it stayed on this machine or your own network. Nothing \
                 was sent. Name the provider to use: `{program} chat --session {} --provider \
                 NAME`. `/model NAME` in the chat then keeps the session there.",
                opened.session.name, opened.session.name
            )));
        }
        OpensOn::DefaultInstead { gone } => Some(format!(
            "This session was on {}. It is on '{default}' now.",
            gone_provider(gone, &rt.ai.providers())
        )),
        _ => None,
    };
    let own_provider = match opens_on {
        OpensOn::Chosen(name) if provider_override.is_none() => Some(name),
        _ => None,
    };
    // A chat that reopens on a provider other than the configuration's
    // says which, so that nobody takes one model's answers for another's.
    let moved_note = moved_note.or_else(|| {
        let own = own_provider.as_deref()?;
        (own != rt.ai.default_provider_name()).then(|| {
            format!(
                "This session is on '{own}' ({}), where /model put it. Your configuration's \
                 default is '{}'.",
                rt.ai.provider_model(own).unwrap_or_else(|| own.to_string()),
                rt.ai.default_provider_name()
            )
        })
    });
    let provider = own_provider
        .clone()
        .unwrap_or_else(|| rt.ai.default_provider_name().to_string());
    rt.ai.check_sampling(&provider, &sampling)?;
    let passed_over = !opened.passed_over.is_empty();
    let which_chat_note = chat_session::which_chat_note(&opened, &crate::cli::program_name());
    let unprotected_note = opened.unprotected.as_ref().map(|why| {
        format!(
            "This session is not kept to one terminal here: {why}. Don't open it in a second \
             one while this chat runs."
        )
    });
    let session_origin = if opened.created { "created" } else { "resumed" };
    // Where the session's name came from, for `/settings`. The flag and
    // `ACTON_SESSION` arrive as one value, so the variable is named only
    // when it holds that value.
    let session_source = if let Some(named) = args.session.as_deref() {
        if std::env::var("ACTON_SESSION").is_ok_and(|held| held == named) {
            Source::Environment("ACTON_SESSION".to_string())
        } else {
            Source::Flag("--session")
        }
    } else if defaults.default_session.is_some() {
        Source::File
    } else {
        Source::Because("this project".to_string())
    };
    // Whether the chat runs on the pinned screen.
    let pinned = interactive && crate::cli::chat_ui::pinned();
    let mut rows = if interactive {
        chat_session::rows(&opened, &store).await?
    } else {
        Default::default()
    };
    let mut last = if !interactive || output.is_quiet() || opened.created {
        None
    } else {
        crate::session::row::last_exchange(&rows)
    };
    let session_name = opened.session.name.clone();

    // The CLI flag wins, followed by any prompt persisted
    // on the session, then the configured or library default.
    let (system, system_source) = if let Some(s) = args.system.clone() {
        (s, "cli-flag")
    } else if let Some(s) = opened.session.system_prompt.clone() {
        (s, "session-persisted")
    } else if let Some(s) = defaults.default_system_prompt.clone() {
        (s, "config-default")
    } else {
        (DEFAULT_SYSTEM_PROMPT.to_string(), "default")
    };

    tracing::info!(
        session = %session_name,
        origin = %session_origin,
        conversation_id = %opened.session.conversation_id,
        history_len = opened.history.len(),
        project = %project.root().display(),
        "chat session resolved",
    );
    tracing::info!(
        source = %system_source,
        len = system.len(),
        prompt = %system,
        "system prompt",
    );

    // Determine message source
    let message = resolve_message(args)?;

    // A chat on the pinned screen tells the model how its answers are
    // shown. Like the instruction files, this is said on every run and
    // never stored with the session: a session resumed in a pipe is not
    // told it, and one with colours off is told what is true there.
    let system = match crate::cli::chat_ui::screen_note().filter(|_| message.is_none()) {
        Some(note) => with_screen_note(&system, note),
        None => system,
    };

    // What earlier chats saved about this project. Like the AGENTS.md
    // files, the facts are read fresh on every run and never stored with
    // the session, so one that is corrected or forgotten is gone from the
    // next start.
    let making = Making {
        rt: &rt,
        args,
        trust: &trust,
        project: &project,
        store: &store,
        session: &session_name,
    };
    let window_of = |provider: &str| {
        let window = rt.ai.context_window_for(provider);
        window.map(|window| window.config().max_tokens)
    };
    let window_tokens = window_of(&provider);
    let memory_wanted = !(args.no_memory || defaults.memory == Some(false));
    let mut memory = if memory_wanted && window_holds_memory(window_tokens) {
        Some(making.memory(&provider).await?)
    } else {
        None
    };
    let memory_note = match (&memory, window_tokens) {
        (Some((_, told)), _) => crate::cli::project_memory::note(told, &crate::cli::program_name()),
        // Left out for want of room, not because anyone turned it off:
        // say so, or facts saved earlier seem to have been lost.
        (None, Some(tokens)) if memory_wanted => Some(format!(
            "Memory is off in this chat: the model's window of {tokens} tokens is too small \
             for it."
        )),
        (None, _) => None,
    };
    let instructed = rt.system_prompt(&system);

    // The settings keeper owns what `/settings` shows and changes. It is
    // told how to reach the two actors a change can take effect in at
    // once: the approval desk and this conversation.
    let keeper = match &listed {
        Some((config, origins, provider_from)) => {
            let ready: Vec<Ready> = rt
                .ai
                .provider_names()
                .map(|name| Ready {
                    window: rt
                        .ai
                        .context_window_for(&name)
                        .map(|window| window.config().max_tokens)
                        .zip(rt.ai.context_window_source(&name)),
                    summaries: rt.ai.compaction_for(&name).is_some(),
                    name,
                })
                .collect();
            // A chat with a provider on a ChatGPT plan lists the sign-in.
            let on_a_plan = rt
                .ai
                .provider_names()
                .any(|name| rt.ai.uses_chatgpt_plan(&name));
            #[cfg(any(feature = "tls-ring", feature = "fips"))]
            let signed_in = if on_a_plan {
                Some(
                    crate::cli::runtime::chatgpt_not_ready(&rt.ai)
                        .await
                        .is_none(),
                )
            } else {
                None
            };
            #[cfg(not(any(feature = "tls-ring", feature = "fips")))]
            let signed_in = on_a_plan.then_some(false);
            let relist = Relist {
                config: config.clone(),
                origins: origins.clone(),
                approval_flag: flags.approval,
                flags: Flags {
                    effort: args.sampling.reasoning_effort,
                    temperature: args.sampling.temperature,
                    max_tokens: args.sampling.max_tokens,
                },
                provider_from: *provider_from,
                running: Running {
                    approval: trust.approval,
                    sandboxed: rt.ai.sandbox_config().is_some(),
                    workspace: trust.workspace.clone(),
                    workspace_flag: flags.workspace,
                    window: None,
                    summaries: false,
                    tool_rounds: rt.ai.default_max_tool_rounds(),
                    session: session_name.clone(),
                    session_source,
                    remembered: remembered.clone(),
                    windows: Vec::new(),
                    signed_in,
                    caps_live: rt.ai.caps_follow_configuration(),
                    limits_live: rt.ai.limits_live(),
                },
                ready,
            };
            let running = relist.on(&provider);
            let sheet = settings::sheet(
                Launch {
                    config,
                    origins,
                    provider_flag: provider_override,
                    approval_flag: flags.approval,
                    flags: relist.flags,
                    provider_from: *provider_from,
                },
                Some(&running),
            )?;
            let reach = Reach {
                approvals: rt.approvals().cloned(),
                // The conversation is built below, with a tool that asks
                // this keeper, and is handed over once it exists.
                chat: None,
                own: own.clone(),
                config: Some(rt.ai.config_keeper().clone()),
                session: Some(keeper::Session {
                    store: store.clone(),
                    name: session_name.clone(),
                }),
                relist: Some(relist),
                runtime: Some(rt.ai.clone()),
            };
            let mut runtime = rt.ai.runtime().clone();
            Some(keeper::start(&mut runtime, sheet, reach).await)
        }
        None => None,
    };

    // The project's AGENTS.md files are read fresh on every run and never
    // stored with the session, so editing one takes effect on the next start.
    let agents = match crate::agreements::shared_file().filter(|_| ask_about_files) {
        Some(answers) => {
            let mut runtime = rt.ai.runtime().clone();
            Some(
                crate::cli::chat_ui::AgentsDesk::open(&mut runtime, &trust.workspace, answers)
                    .await,
            )
        }
        None => None,
    };
    let agents_note = (ask_about_files && agents.is_none()).then(|| {
        "AGENTS.md files are left out: there is no configuration folder to keep your answers in."
            .to_string()
    });
    // The session puts what the model is told of the project after the
    // chat's own prompt.
    let system = if agents.is_some() { system } else { instructed };
    let mut conv = making
        .conversation(
            &opened,
            &system,
            sampling,
            own_provider.as_deref(),
            memory.as_ref(),
            keeper.as_ref(),
        )
        .await?;
    // One ID for the chat, in the session database and everywhere else.
    let conversation_id = conv.id().clone();

    // The files its tools change, for going back.
    let mut changes = ChatChanges::start(&rt, &defaults, &store, &conversation_id).await;

    match message {
        Some(msg) => {
            tracing::info!(
                mode = "single-shot",
                len = msg.len(),
                preview = %preview(&msg, 120),
                "sending message",
            );
            // Said before the answer, on the status stream: a script that
            // reads the answer still gets only the answer.
            if let Some(note) = which_chat_note.as_deref().filter(|_| passed_over) {
                output.status(note)?;
            }
            if let Some(note) = &unprotected_note {
                tracing::warn!("{note}");
            }
            rt.warn_of_instructions_left_out();
            // Which provider answers is not what the configuration says.
            if let Some(note) = moved_note.as_deref().filter(|_| !output.is_quiet()) {
                output.status(note)?;
            }
            // Single-shot mode: send one message and output response
            let content = super::message_with_images(&msg, &args.images)?;

            // The turn is recorded as a turn of the interactive chat is,
            // in the same place and under the same limit, so what a
            // one-line question did can be read afterwards: `/receipt` in
            // the chat shows it, and `case` takes it.
            let records = if defaults.record_chat.unwrap_or(true) {
                making
                    .records(&conv, memory.as_ref(), defaults.record_chat_max_mb, None)
                    .await
            } else {
                None
            };
            let chat = one_message::Chat {
                ai: &rt.ai,
                store: &store,
                opened: &opened,
                conversation: &conv,
                sources: rt.context_sources(),
                settings: own,
                memory,
                changes,
                records,
            };
            chat.answer(Question::from(&content), output).await?;
        }
        None => {
            // Interactive mode — only valid when stdin is a TTY
            if !OutputWriter::stdin_is_tty() {
                return Err(CliError::no_input());
            }
            tracing::info!(mode = "interactive", "entering chat loop");
            // Drive the richer CLI REPL: reedline line editor, persistent
            // per-session history, slash commands, styled labels + spinner.
            let mut typed = ChatTyped::open(&rt, &conversation_id, &session_name, None).await;
            let theme = crate::cli::chat_ui::style::Theme::resolve();
            let mut provider_name = provider.clone();
            // `/settings` can change the mode while the chat is open.
            let approval_now = async || match rt.approvals() {
                Some(desk) => desk.mode().await.unwrap_or(trust.approval),
                None => trust.approval,
            };
            let start_banner = async |origin: &str, provider: &str, history_len: usize| {
                let banner_info = crate::cli::chat_ui::banner::BannerInfo {
                    session: &session_name,
                    origin,
                    provider,
                    history_len,
                    provider_count: rt.ai.provider_names().count(),
                    workspace: &trust.workspace,
                    approval: approval_now().await,
                    sandboxed: rt.ai.sandbox_config().is_some(),
                    instruction_files: match &agents {
                        Some(agents) => agents.in_force().await,
                        None => 0,
                    },
                };
                crate::cli::chat_ui::banner::print_startup(&banner_info, output, &theme);
            };
            start_banner(session_origin, &provider_name, conv.len()).await;
            if let Some(note) = earlier_chat_note.as_deref().filter(|_| !output.is_quiet()) {
                output.status(&format!("{}{note}{}", theme.dim_open, theme.dim_close))?;
            }
            // A plan is used up by the request and not by the dollar, which
            // a person watching a spend figure would otherwise not learn.
            let on_plan = rt.ai.uses_chatgpt_plan(&provider_name);
            #[cfg(any(feature = "tls-ring", feature = "fips"))]
            let not_ready = if on_plan {
                crate::cli::runtime::chatgpt_not_ready(&rt.ai).await
            } else {
                None
            };
            #[cfg(not(any(feature = "tls-ring", feature = "fips")))]
            let not_ready: Option<String> = None;
            let plan_note = on_plan.then(|| match not_ready {
                // The chat starts all the same: the person is here, and
                // signing in is one command away.
                Some(reason) => format!(
                    "This chat uses your ChatGPT plan, and {reason}. {}",
                    how_to_sign_in(crate::cli::chat_ui::pinned())
                ),
                None => "Using your ChatGPT plan: requests count against its limits, which \
                         https://chatgpt.com/settings/usage shows. They cost no dollars here."
                    .to_string(),
            });
            for note in [
                &which_chat_note,
                &unprotected_note,
                &moved_note,
                &plan_note,
                &agents_note,
            ]
            .into_iter()
            .flatten()
            {
                if !output.is_quiet() {
                    output.status(&format!("{}{note}{}", theme.dim_open, theme.dim_close))?;
                }
            }
            if let Some(note) = memory_note.as_deref().filter(|_| !output.is_quiet()) {
                output.status(&format!("{}{note}{}", theme.dim_open, theme.dim_close))?;
            }

            // Each turn is recorded as a run is, unless that is turned
            // off: the record is what a receipt is read from. The oldest
            // records go once together they take more than the limit. The
            // line prompt has nowhere to show a receipt, and records
            // nothing it could not show.
            let mut records = if pinned && defaults.record_chat.unwrap_or(true) {
                making
                    .records(&conv, memory.as_ref(), defaults.record_chat_max_mb, None)
                    .await
            } else {
                None
            };

            let started_at = std::time::Instant::now();
            // Read from what launch settled, not from the mode: with an
            // allowlist in force nobody is asked, whatever the mode says.
            let allowlist =
                rt.ai.approval_in_force() == crate::safe_defaults::ApprovalInForce::Allowlist;
            let mut chosen = own;
            let mut went_back = None;
            let run_result = loop {
                let approval = approval_now().await;
                let open = {
                    let commands = ShellOptions::new().dir(&trust.workspace);
                    let mut open = OpenSession::new(&rt.ai, &conv)
                        .saved_as(&opened, &store)
                        .with_rows(rows)
                        .with_settings(chosen)
                        .with_commands(commands);
                    open = match &agents {
                        Some(agents) => open.with_instructions(agents.files()),
                        None => open.with_sources(rt.context_sources()),
                    };
                    if let Some((memory, told)) = &memory {
                        open = open.with_memory(memory, told.clone());
                    }
                    if let Some(changes) = &changes {
                        open = open.keeping_files(changes.handle());
                    }
                    if let Some(records) = &records {
                        open = open.with_records(records.handle());
                    }
                    open
                };
                let run_options = crate::cli::chat_ui::RunOptions {
                    open,
                    typed,
                    render_markdown: args.render,
                    settings: keeper.clone().map(|keeper| {
                        crate::cli::chat_ui::SettingsDesk::new(
                            keeper,
                            rt.ai.sandbox_config().is_some(),
                            allowlist,
                        )
                        .with_providers_of(rt.ai.clone())
                    }),
                    facts: crate::cli::chat_ui::Facts {
                        session: session_name.clone(),
                        provider: provider_name.clone(),
                        model: rt
                            .ai
                            .provider_model(&provider_name)
                            .unwrap_or_else(|| provider_name.clone()),
                        safety: crate::cli::chat_ui::safety_summary(
                            rt.ai.sandbox_config().is_some(),
                            approval,
                            allowlist,
                        ),
                        safety_short: crate::cli::chat_ui::safety_in_short(
                            rt.ai.sandbox_config().is_some(),
                            approval,
                            allowlist,
                        ),
                        workspace: Some(trust.workspace.clone()),
                    },
                    cases: crate::cli::chat_ui::CaseDesk {
                        // Named as the person would type it, when the chat was
                        // started in the workspace.
                        dataset: match std::env::current_dir() {
                            Ok(here) if here == trust.workspace => PathBuf::from("cases.jsonl"),
                            _ => trust.workspace.join("cases.jsonl"),
                        },
                        suggest: defaults.suggestions.unwrap_or(true),
                        again: Some(again.clone()),
                    },
                    memory: memory.as_ref().map(|(memory, _)| memory.clone()),
                    notify: defaults.notify.unwrap_or(true),
                    last,
                    agents: agents.clone(),
                    records,
                    went_back,
                };
                let recorded_by = run_options
                    .records
                    .as_ref()
                    .map(|kept| kept.handle().clone());
                let left = crate::cli::chat_ui::run(&conv, &rt.ai, run_options).await;
                let (went, settings) = match left {
                    Ok(Left::WentBack { went, settings }) => (went, settings),
                    Ok(Left::Over) => break Ok(()),
                    Err(error) => break Err(error),
                };

                // The session is another conversation now. What belongs to
                // one conversation is made anew for it, and everything else
                // goes on: the runtime, the settings with what was changed
                // in them, and the answers about the project's files.
                opened = match making.open_again().await {
                    Ok(opened) => opened,
                    Err(error) => {
                        // What went back is known only here.
                        for line in outcome_lines(&went, &trust.workspace) {
                            output.status(&line.text())?;
                        }
                        return Err(error);
                    }
                };
                chosen = std::sync::Arc::unwrap_or_clone(settings);
                let own_provider = making.own_provider(&chosen);
                provider_name = own_provider
                    .clone()
                    .unwrap_or_else(|| rt.ai.default_provider_name().to_string());
                if let Some((before, _)) = memory.take() {
                    let _ = before.stop().await;
                }
                if memory_wanted && window_holds_memory(window_of(&provider_name)) {
                    memory = Some(making.memory(&provider_name).await?);
                }
                let went_on_from = conv.id().clone();
                conv = making
                    .conversation(
                        &opened,
                        &system,
                        chosen.sampling(),
                        own_provider.as_deref(),
                        memory.as_ref(),
                        keeper.as_ref(),
                    )
                    .await?;
                changes = match changes {
                    Some(changes) => changes.on_to(conv.id()).await,
                    None => None,
                };
                records = match recorded_by {
                    Some(by) => {
                        let limit = defaults.record_chat_max_mb;
                        making
                            .records(&conv, memory.as_ref(), limit, Some(by))
                            .await
                    }
                    None => None,
                };
                typed = ChatTyped::open(&rt, conv.id(), &session_name, Some(&went_on_from)).await;
                rows = chat_session::rows(&opened, &store).await?;
                last = crate::session::row::last_exchange(&rows);
                went_back = Some(*went);
                crate::cli::chat_ui::start_on_an_empty_window();
                start_banner("resumed", &provider_name, conv.len()).await;
            };
            // The keeper was started for this chat and ends with it.
            if let Some(keeper) = keeper {
                // Nothing is left to do for a keeper that will not stop:
                // the runtime's own shutdown below ends it.
                let _stopped = keeper.stop().await;
            }

            let history_len = conv.history().len();

            // What a chat ends with goes before anything that may fail after
            // it: it can be that something is not saved.
            if run_result.is_ok() {
                // Every turn is saved as it completes. The session's
                // last-used time is that of the clean exit.
                chat_session::touch(&store, &session_name).await?;
                crate::cli::chat_ui::banner::print_exit_summary(
                    &session_name,
                    history_len,
                    started_at.elapsed(),
                    output,
                );
            }
            // Warnings logged while the chat owned the terminal were kept
            // out of it. Say where they went.
            let logged = crate::cli::runtime::diverted_log_lines();
            if logged > 0 && !output.is_quiet() {
                if let Some(path) = crate::cli::runtime::diverted_log_path() {
                    eprintln!(
                        "{}{logged} log {} written to {}{}",
                        theme.dim_open,
                        if logged == 1 {
                            "line was"
                        } else {
                            "lines were"
                        },
                        path.display(),
                        theme.dim_close,
                    );
                }
            }
            run_result?;
        }
    }

    rt.shutdown().await?;
    Ok(())
}

/// What the command line itself asked for, noted before the configured
/// defaults are laid under it.
struct AskedFor {
    /// `--approval`.
    approval: Option<crate::config::ApprovalMode>,
    /// `--workspace` was given.
    workspace: bool,
}

/// What a chat that starts with nobody signed in says to do about it.
/// `/login` is the chat screen's, so a terminal without that screen is
/// given the shell command.
fn how_to_sign_in(has_the_chat_screen: bool) -> String {
    if has_the_chat_screen {
        "Type /login to sign in.".to_string()
    } else {
        format!(
            "Leave the chat and run `{} login chatgpt` to sign in.",
            crate::cli::program_name()
        )
    }
}

/// Truncate `s` to `max` chars for log previews, appending `…` when cut.
fn preview(s: &str, max: usize) -> String {
    let compact = s.replace('\n', " ");
    if compact.chars().count() <= max {
        compact
    } else {
        let cut: String = compact.chars().take(max).collect();
        format!("{cut}…")
    }
}

/// A system prompt followed by what the model should know about the screen.
fn with_screen_note(system: &str, note: &str) -> String {
    if system.trim().is_empty() {
        note.to_string()
    } else {
        format!("{system}\n\n{note}")
    }
}

/// Resolve the user's message from --message flag or stdin.
///
/// Returns:
/// - `Some(msg)` if a message was provided via flag or stdin pipe
/// - `None` if no message and stdin is a TTY (interactive mode)
fn resolve_message(args: &ChatArgs) -> Result<Option<String>, CliError> {
    // Explicit --message flag takes priority
    if let Some(ref msg) = args.message {
        return Ok(Some(msg.clone()));
    }

    // If stdin is not a TTY, read from it (piped input)
    if !OutputWriter::stdin_is_tty() {
        let mut input = String::new();
        io::stdin().read_to_string(&mut input)?;
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Err(CliError::no_input());
        }
        return Ok(Some(trimmed.to_string()));
    }

    // stdin is a TTY and no --message → interactive mode
    Ok(None)
}

/// What a session was on that is not there now, as the end of a sentence. A
/// model that was picked and never saved was not taken out by anyone.
fn gone_provider(gone: &str, providers: &[crate::providers::ProviderInfo]) -> String {
    let model = providers
        .iter()
        .filter_map(|one| gone.strip_prefix(one.service.as_str())?.strip_prefix('/'))
        .min_by_key(|model| model.len());
    match model {
        Some(model) => format!(
            "the model '{model}', which is not in your configuration. `/model {gone}` in the \
             chat moves it there again and adds the model"
        ),
        None => format!("the provider '{gone}', which the configuration no longer has"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_terminal_without_the_chat_screen_is_given_the_shell_command_to_sign_in() {
        assert_eq!(how_to_sign_in(true), "Type /login to sign in.");
        let said = how_to_sign_in(false);
        assert!(said.contains("login chatgpt") && !said.contains("/login"));
    }

    #[test]
    fn the_screen_note_follows_the_prompt_the_operator_wrote() {
        let note = crate::cli::chat_ui::SCREEN_NOTE;
        let told = with_screen_note("Be brief.", note);
        assert!(told.starts_with("Be brief.\n\nDISPLAY: "), "{told}");
        assert!(told.contains("formats Markdown"));
        assert_eq!(with_screen_note("  ", note), note);
        assert!(
            crate::cli::chat_ui::PLAIN_SCREEN_NOTE.len() < crate::cli::chat_ui::SCREEN_NOTE.len()
        );
        // Small windows are tight: the note stays a few lines.
        assert!(crate::cli::chat_ui::SCREEN_NOTE.len() < 480);
    }
}
