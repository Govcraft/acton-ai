//! The `chat` command — send messages and manage conversations.
//!
//! Supports single-shot messages (`--message`), stdin piping, and
//! interactive terminal chat with session persistence. Accepts a repeatable
//! `--skill-dir` flag that loads agent skills into the runtime; the model
//! can then discover them via `list_skills` / `activate_skill`.

mod arriving;
mod making;
mod one_message;
mod place;

pub(super) use self::arriving::Arriving;
pub(crate) use self::making::Going;
use self::making::{Before, Making, Open, Word};
pub(super) use self::one_message::{answer_in, not_taken, until_answered};
pub(super) use self::place::may_go;
use super::sampling::SamplingArgs;
use crate::approval::make_safe;
use crate::cli::agents::{can_run, cannot_run, AgentDesk};
use crate::cli::chat_session::{self, SessionChoice};
use crate::cli::chat_ui::skills::Skills;
use crate::cli::chat_ui::{outcome_lines, Left};
use crate::cli::error::CliError;
use crate::cli::output::{OutputWriter, ResponseMetadata};
use crate::cli::overrides::Origins;
use crate::cli::project::Project;
use crate::cli::runtime::CliRuntime;
use crate::cli::settings::Source;
use crate::cli::trust::{Trust, TrustArgs};
use crate::cli::ConfigSource;
use crate::config::ActonAIConfig;
use crate::conversation::DEFAULT_SYSTEM_PROMPT;
use crate::session::open::OpenedChat;
use crate::session::row::Question;
use crate::session::sessions::OpenSession;
use crate::shell::ShellOptions;
use crate::skills::SkillFolders;
use acton_reactive::prelude::ActorHandleInterface as _;
use serde::Serialize;
use std::io::{self, Read as _};
use std::path::PathBuf;
use std::sync::Arc;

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

    /// The agent to run the chat as, by its name: its provider and model,
    /// its effort, its instructions and only the tools it names. The chat
    /// stays with it. `acton-ai agent list` shows which there are.
    #[arg(long, value_name = "NAME")]
    pub agent: Option<String>,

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
        &trust,
        |mut builder| {
            let mut folders = SkillFolders::new().with_own();
            if let Some(answers) = crate::agreements::shared_file() {
                folders = folders.with_project(&trust.workspace, answers);
            }
            builder = builder
                .skill_folders(folders)
                .tool_rounds_unless_set(crate::prompt::CHAT_MAX_TOOL_ROUNDS);
            if let Some(file) = read_from {
                builder = builder.config_file(file);
            }
            if let Some(file) = saved_to {
                builder = builder.save_settings_to(file);
            }
            if let Some(folder) = source.config_records() {
                builder = builder.config_records_in(folder);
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

    // Who the chat is to run as. Settled before a session is touched.
    let desk = AgentDesk::open(&mut rt.ai.runtime().clone(), &trust.workspace).await;
    let agent = match &args.agent {
        Some(name) => {
            let providers = rt.ai.providers();
            let found = if interactive {
                desk.agreed_or_asked(name, &providers).await?
            } else {
                Some(desk.agreed(name).await?)
            };
            let Some(found) = found else {
                eprintln!("Not used now. No chat was started.");
                rt.shutdown().await?;
                return Ok(());
            };
            can_run(&found.agent, &providers)?;
            Some(found)
        }
        None => None,
    };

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
    // What a chat that is made in this command runs under.
    let new_chat_prompt = args
        .system
        .as_deref()
        .or(defaults.default_system_prompt.as_deref())
        .unwrap_or(DEFAULT_SYSTEM_PROMPT);
    // Claimed until the store stops: the session is this process's alone
    // for as long as it writes to it.
    let mut opened = chat_session::open(&store, &choice, &project, new_chat_prompt).await?;
    if let Some(found) = &agent {
        let providers = rt.ai.providers();
        let runs = opened.run_as(found, &providers);
        runs.map_err(|why| cannot_run(&found.agent, &why, &providers))?;
    }
    let earlier_chat_note = if opened.created && opened.session.project.is_some() {
        chat_session::earlier_chat_note(
            &opened,
            &chat_session::list(&store).await?,
            &crate::cli::program_name(),
        )
    } else {
        None
    };
    let passed_over = !opened.passed_over.is_empty();
    let which_chat_note = chat_session::which_chat_note(&opened, &crate::cli::program_name());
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
    // Determine message source
    let message = resolve_message(args)?;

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

    let making = Making {
        rt: &rt,
        args,
        trust: &trust,
        project: &project,
        store: &store,
        desk: &desk,
        defaults: &defaults,
        provider_override,
        going: Going {
            ai: rt.ai.clone(),
            provider_override: provider_override.map(ToString::to_string),
            agent: args.agent.clone(),
            sampling: args.sampling.params(args.extra_body.as_ref()),
        },
        flags,
        goes_on: interactive,
        listed: listed.as_ref(),
        tells_of_files: agents.is_none(),
        // Each turn is recorded as a run is, unless that is turned off: the
        // record is what a receipt is read from. The oldest records go once
        // together they take more than the limit. The line prompt has
        // nowhere to show a receipt, and records nothing it could not show.
        records: defaults.record_chat.unwrap_or(true) && (pinned || !interactive),
    };
    // The conversation goes to nobody new without the person's word.
    let word = if interactive {
        let standing = making.going.standing(&opened).await;
        let place = making.going.new_place(&opened, &store, &standing).await;
        let place = place.map_err(chat_session::not_opened)?;
        if let Some(place) = &place {
            let agent = making.going.takes_on(&opened);
            if !place::ask(&opened.session.name, agent, place).await {
                rt.shutdown().await?;
                return Ok(());
            }
        }
        Word::Person(place)
    } else {
        Word::Nobody
    };
    let mut open = making.open(opened, session_source, word, None).await?;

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
            if let Some(note) = unprotected_note(&open.opened) {
                tracing::warn!("{note}");
            }
            rt.warn_of_instructions_left_out();
            // Which provider answers is not what the configuration says.
            for note in [&open.moved_note, &open.agent_note].into_iter().flatten() {
                if !output.is_quiet() {
                    output.status(note)?;
                }
            }
            // Single-shot mode: send one message and output response
            let content = super::message_with_images(&msg, &args.images)?;

            // The turn is recorded as a turn of the interactive chat is, in
            // the same place and under the same limit, so what a one-line
            // question did can be read afterwards: `/receipt` in the chat
            // shows it, and `case` takes it.
            let chat = one_message::Chat {
                ai: &rt.ai,
                store: &store,
                opened: &open.opened,
                conversation: &open.conv,
                sources: rt.context_sources(),
                settings: open.settings,
                memory: open.memory,
                changes: open.changes,
                records: open.records,
            };
            let mut asked = Question::from(&content);
            // `-m "/name"` starts a skill, as it does at the input box. Any
            // other text is sent as it is.
            let skills = Skills::of(&rt.ai);
            if let Some((shown, _)) = skills.waits(&asked.text) {
                return Err(CliError::request(format!(
                    "this skill comes from the project, and you have not agreed to use it: {}. \
                     Start it once in the interactive chat, which shows it to you and asks",
                    make_safe(&shown.path.display().to_string())
                )));
            }
            asked.skill = skills.started(&asked.text).map(Arc::new);
            chat.answer(asked, output).await?;
        }
        None => {
            // Interactive mode — only valid when stdin is a TTY
            if !OutputWriter::stdin_is_tty() {
                return Err(CliError::no_input());
            }
            tracing::info!(mode = "interactive", "entering chat loop");
            // Drive the richer CLI REPL: reedline line editor, persistent
            // per-session history, slash commands, styled labels + spinner.
            let theme = crate::cli::chat_ui::style::Theme::resolve();
            // `/settings` can change the mode while the chat is open.
            let approval_now = async || match rt.approvals() {
                Some(desk) => desk.mode().await.unwrap_or(trust.approval),
                None => trust.approval,
            };
            let start_banner =
                async |session: &str, origin: &str, provider: &str, history_len: usize| {
                    let banner_info = crate::cli::chat_ui::banner::BannerInfo {
                        session,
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
            start_banner(
                &open.opened.session.name,
                session_origin,
                &open.provider,
                open.conv.len(),
            )
            .await;
            if let Some(note) = earlier_chat_note.as_deref().filter(|_| !output.is_quiet()) {
                output.status(&format!("{}{note}{}", theme.dim_open, theme.dim_close))?;
            }
            for note in [&which_chat_note, &agents_note].into_iter().flatten() {
                if !output.is_quiet() {
                    output.status(&format!("{}{note}{}", theme.dim_open, theme.dim_close))?;
                }
            }
            say_of(&open, &rt, output, &theme).await?;

            let started_at = std::time::Instant::now();
            // Read from what launch settled, not from the mode: with an
            // allowlist in force nobody is asked, whatever the mode says.
            let allowlist =
                rt.ai.approval_in_force() == crate::safe_defaults::ApprovalInForce::Allowlist;
            let mut went_back = None;
            let mut trouble = Vec::new();
            let mut last = if output.is_quiet() || open.opened.created {
                None
            } else {
                crate::session::row::last_exchange(&open.rows)
            };
            // A signal ended the chat, and there may be no terminal any more.
            let mut is_cut_off = false;
            let run_result = loop {
                let approval = approval_now().await;
                let chat = {
                    let commands = ShellOptions::new().dir(&trust.workspace);
                    let mut chat = OpenSession::new(&rt.ai, &open.conv)
                        .saved_as(&open.opened, &store)
                        .with_rows(open.rows.clone())
                        .with_settings(open.settings.clone())
                        .with_commands(commands);
                    chat = match &agents {
                        Some(agents) => chat.with_instructions(agents.files()),
                        None => chat.with_sources(rt.context_sources()),
                    };
                    if let Some((memory, told)) = &open.memory {
                        chat = chat.with_memory(memory, told.clone());
                    }
                    if let Some(tool) = &open.settings_tool {
                        chat = chat.with_settings_tool(tool);
                    }
                    if let Some(changes) = &open.changes {
                        chat = chat.keeping_files(changes.handle());
                    }
                    if let Some(records) = &open.records {
                        chat = chat.with_records(records.handle());
                    }
                    chat
                };
                let run_options = crate::cli::chat_ui::RunOptions {
                    chat: crate::cli::chat_ui::TheChat::Opens(Box::new(chat)),
                    typed: open.typed.take(),
                    render_markdown: args.render,
                    settings: open.keeper.clone().map(|keeper| {
                        crate::cli::chat_ui::SettingsDesk::new(
                            keeper,
                            rt.ai.sandbox_config().is_some(),
                            allowlist,
                        )
                        .with_providers_of(rt.ai.clone())
                    }),
                    facts: crate::cli::chat_ui::Facts {
                        session: open.opened.session.name.clone(),
                        provider: open.provider.clone(),
                        model: crate::cli::chat_ui::who_answers(&rt.ai, &open.provider)
                            .unwrap_or_else(|| open.provider.clone()),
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
                        place: crate::cli::chat_ui::Place::Own,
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
                    memory: open.memory.as_ref().map(|(memory, _)| memory.clone()),
                    notify: defaults.notify.unwrap_or(true),
                    last,
                    agents: agents.clone(),
                    runs_as: Some(desk.clone()),
                    records: open.records.take(),
                    went_back: went_back.take(),
                    others: Some(crate::cli::chat_ui::chats::Finding {
                        store: store.clone(),
                        project: project.key().to_string(),
                        name: project.session_name().to_string(),
                        system_prompt: new_chat_prompt.to_string(),
                        going: making.going.clone(),
                    }),
                    trouble: std::mem::take(&mut trouble),
                    project: None,
                };
                let recorded_by = run_options
                    .records
                    .as_ref()
                    .map(|kept| kept.handle().clone());
                let left = crate::cli::chat_ui::run(&open.conv, &rt.ai, run_options).await;
                let (went, settings) = match left {
                    Ok(Left::WentBack { went, settings }) => (went, settings),
                    Ok(Left::Over) => break Ok(()),
                    Ok(Left::CutOff) => {
                        is_cut_off = true;
                        break Ok(());
                    }
                    Ok(Left::ForAnother { chat, place, lost }) => {
                        let left = &open.opened.session.name;
                        if let Err(error) = chat_session::touch(&store, left).await {
                            tracing::warn!(%error, "when the chat was used last is not saved");
                        }
                        trouble.extend(lost);
                        let before = Before {
                            keeper: open.keeper.clone(),
                            recorded_by,
                        };
                        let changed = making.change_to(*chat, place, &open, before).await;
                        let (next, origin, why) = match changed {
                            Ok(changed) => changed,
                            Err(error) => break Err(error),
                        };
                        trouble.extend(why);
                        std::mem::replace(&mut open, next).let_go().await;
                        last = crate::session::row::last_exchange(&open.rows);
                        crate::cli::chat_ui::start_on_an_empty_window();
                        let name = &open.opened.session.name;
                        start_banner(name, origin, &open.provider, open.conv.len()).await;
                        if let Err(error) = say_of(&open, &rt, output, &theme).await {
                            break Err(error);
                        }
                        continue;
                    }
                    Err(error) => break Err(CliError::from(error)),
                };

                // The session is another conversation now.
                let chosen = std::sync::Arc::unwrap_or_clone(settings);
                if let Err(error) = making.go_on(&mut open, chosen, recorded_by).await {
                    // What went back is known only here, and files may
                    // have.
                    for line in outcome_lines(&went, &trust.workspace) {
                        let _ = output.status(&line.text());
                    }
                    break Err(error);
                }
                last = crate::session::row::last_exchange(&open.rows);
                went_back = Some(*went);
                crate::cli::chat_ui::start_on_an_empty_window();
                let name = &open.opened.session.name;
                start_banner(name, "resumed", &open.provider, open.conv.len()).await;
            };
            // The keeper was started for this chat and ends with it.
            if let Some(keeper) = open.keeper {
                // Nothing is left to do for a keeper that will not stop:
                // the runtime's own shutdown below ends it.
                let _stopped = keeper.stop().await;
            }

            let history_len = open.conv.history().len();

            // What a chat ends with goes before anything that may fail after
            // it: it can be that something is not saved.
            if run_result.is_ok() {
                // Every turn is saved as it completes. The session's
                // last-used time is that of the clean exit.
                chat_session::touch(&store, &open.opened.session.name).await?;
            }
            if run_result.is_ok() && !is_cut_off {
                crate::cli::chat_ui::banner::print_exit_summary(
                    &open.opened.session.name,
                    history_len,
                    started_at.elapsed(),
                    output,
                );
            }
            if !output.is_quiet() && !is_cut_off {
                say_where_the_log_is(&theme);
            }
            run_result?;
        }
    }

    rt.shutdown().await?;
    Ok(())
}

/// Warnings logged while a chat owned the terminal were kept out of it. Says
/// where they went.
pub(super) fn say_where_the_log_is(theme: &crate::cli::chat_ui::style::Theme) {
    let logged = crate::cli::runtime::diverted_log_lines();
    let path = crate::cli::runtime::diverted_log_path();
    if let Some(path) = path.filter(|_| logged > 0) {
        let lines = match logged {
            1 => "1 log line was".to_string(),
            many => format!("{many} log lines were"),
        };
        let path = path.display();
        eprintln!(
            "{}{lines} written to {path}{}",
            theme.dim_open, theme.dim_close
        );
    }
}

/// What `/settings` lists: the configuration as the chat runs with it, which
/// of its values the file holds, and where the provider came from when the
/// configuration has none.
type Listed = (ActonAIConfig, Origins, Option<&'static str>);

/// What the command line itself asked for, noted before the configured
/// defaults are laid under it.
#[derive(Clone, Copy)]
struct AskedFor {
    /// `--approval`.
    approval: Option<crate::config::ApprovalMode>,
    /// `--workspace` was given.
    workspace: bool,
}

/// Says that nothing keeps a session to one terminal, where that is so.
fn unprotected_note(opened: &OpenedChat) -> Option<String> {
    opened.unprotected.as_ref().map(|why| {
        format!(
            "This session is not kept to one terminal here: {why}. Don't open it in a second \
             one while this chat runs."
        )
    })
}

/// Says under the banner what there is to know of the chat `open`.
async fn say_of(
    open: &Open,
    rt: &CliRuntime,
    output: &OutputWriter,
    theme: &crate::cli::chat_ui::style::Theme,
) -> Result<(), CliError> {
    if output.is_quiet() {
        return Ok(());
    }
    // A plan is used up by the request and not by the dollar, which a
    // person watching a spend figure would otherwise not learn.
    let on_plan = rt.ai.uses_chatgpt_plan(&open.provider);
    #[cfg(any(feature = "tls-ring", feature = "fips"))]
    let not_ready = if on_plan {
        crate::cli::runtime::chatgpt_not_ready(&rt.ai).await
    } else {
        None
    };
    #[cfg(not(any(feature = "tls-ring", feature = "fips")))]
    let not_ready: Option<String> = None;
    let plan_note = on_plan.then(|| match not_ready {
        // The chat starts all the same: the person is here, and signing in
        // is one command away.
        Some(reason) => format!(
            "This chat uses your ChatGPT plan, and {reason}. {}",
            how_to_sign_in(crate::cli::chat_ui::pinned())
        ),
        None => "Using your ChatGPT plan: requests count against its limits, which \
                 https://chatgpt.com/settings/usage shows. They cost no dollars here."
            .to_string(),
    });
    let notes = [
        &unprotected_note(&open.opened),
        &open.moved_note,
        &open.agent_note,
        &plan_note,
        &open.memory_note,
    ];
    for note in notes.into_iter().flatten() {
        output.status(&format!("{}{note}{}", theme.dim_open, theme.dim_close))?;
    }
    Ok(())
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
