//! The `login` and `logout` commands: Sign in with ChatGPT.
//!
//! These are the only commands that open a browser. Everything else that
//! needs the sign-in and finds none stops and names `login`, because a job
//! or an eval has nobody at the screen to finish one.

use crate::cli::error::CliError;
use crate::cli::output::OutputWriter;
use crate::cli::overrides::ConfigSource;

/// An account a person can sign in to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Account {
    /// Your ChatGPT plan, through OpenAI's Sign in with ChatGPT.
    Chatgpt,
}

/// Options for `login`.
#[derive(Debug, clap::Args)]
pub struct LoginArgs {
    /// What to sign in to.
    #[arg(value_enum)]
    pub account: Account,

    /// Print the sign-in address instead of opening a browser.
    #[arg(long)]
    pub no_browser: bool,

    /// Sign in with another ChatGPT account than the one last used here.
    #[arg(long)]
    pub another_account: bool,

    /// Add a provider that uses your plan with this model to the config
    /// file, without asking. Without it, a terminal is asked which model.
    #[arg(long, value_name = "MODEL")]
    pub model: Option<String>,

    /// Make that provider the one used when none is named.
    #[arg(long)]
    pub make_default: bool,

    /// Cap what all the providers on your ChatGPT plan use together at this
    /// many tokens, as chatgpt_tokens under [budget]. A config with a dollar
    /// budget needs it, because a plan has no price.
    #[arg(long, value_name = "TOKENS", value_parser = clap::value_parser!(u64).range(1..))]
    pub token_cap: Option<u64>,

    /// Sign in only: do not ask about, or change, the config file.
    #[arg(long, conflicts_with_all = ["model", "make_default", "token_cap"])]
    pub no_setup: bool,
}

/// What a first run that chose the ChatGPT plan settled on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PlanChosen {
    /// The model the provider was given.
    pub(crate) model: String,
    /// The file it was written to.
    pub(crate) file: std::path::PathBuf,
}

/// Signs someone in with ChatGPT on a first run and writes the provider
/// that uses their plan. `None` when they are signed in and the file was
/// left as it was.
///
/// # Errors
///
/// Fails when the sign-in does not finish, or the file cannot be written.
pub(crate) async fn first_run(
    output: &OutputWriter,
    source: ConfigSource<'_>,
) -> Result<Option<PlanChosen>, CliError> {
    imp::first_run(output, source).await
}

/// Options for `logout`.
#[derive(Debug, clap::Args)]
pub struct LogoutArgs {
    /// What to sign out of.
    #[arg(value_enum)]
    pub account: Account,
}

/// What the config file needs after a sign-in, decided without touching
/// it. Only a build that can sign in has a use for it.
#[cfg(any(feature = "tls-ring", feature = "fips"))]
mod setup {
    use std::collections::BTreeMap;

    use crate::config::list::grouped;

    /// What `login` did to the config file.
    #[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
    pub(crate) struct ProviderWritten {
        /// The provider's name in the file.
        pub(crate) name: String,
        /// The model it was given.
        pub(crate) model: String,
        /// The file that was changed.
        pub(crate) file: std::path::PathBuf,
        /// Whether it is now the provider used when none is named.
        pub(crate) default: bool,
        /// The token cap on the whole sign-in written with it, when one was.
        #[serde(skip_serializing_if = "Option::is_none")]
        pub(crate) token_cap: Option<u64>,
        /// The cap that one replaced.
        #[serde(skip_serializing_if = "Option::is_none")]
        pub(crate) previous_token_cap: Option<u64>,
        /// Providers on the sign-in that a lower cap of their own still
        /// holds, with that cap.
        #[serde(skip_serializing_if = "BTreeMap::is_empty")]
        pub(crate) own_token_caps: BTreeMap<String, u64>,
    }

    impl ProviderWritten {
        /// What the person is told of the cap: what it counts, the one it
        /// replaced, and every cap that refuses sooner. The new number may
        /// not be all there is.
        pub(crate) fn cap_said(&self) -> Vec<String> {
            let Some(tokens) = self.token_cap else {
                return Vec::new();
            };
            let new = grouped(tokens);
            let mut said = vec![match self.previous_token_cap {
                Some(old) if old == tokens => format!(
                    "The providers on your ChatGPT plan may use {new} tokens together, as before."
                ),
                Some(old) => format!(
                    "The providers on your ChatGPT plan may use {new} tokens together. It was {}.",
                    grouped(old)
                ),
                None => format!(
                    "The providers on your ChatGPT plan may use {new} tokens together, under \
                     [budget] chatgpt_tokens."
                ),
            }];
            said.extend(self.own_token_caps.iter().map(|(name, cap)| {
                format!(
                    "`{name}` still has a lower cap of its own, {} tokens, and stops there.",
                    grouped(*cap)
                )
            }));
            said
        }
    }

    /// The providers on the sign-in, `name` among them, whose own token cap
    /// is lower than `tokens`.
    pub(crate) fn lower_caps(
        config: &crate::config::ActonAIConfig,
        name: &str,
        tokens: u64,
    ) -> BTreeMap<String, u64> {
        let on_sign_in = |other: &String| {
            other == name
                || config
                    .providers
                    .get(other)
                    .is_some_and(crate::config::NamedProviderConfig::uses_chatgpt_plan)
        };
        config
            .budget
            .iter()
            .flat_map(|budget| &budget.provider_tokens)
            .filter(|(other, cap)| **cap < tokens && on_sign_in(other))
            .map(|(other, cap)| (other.clone(), *cap))
            .collect()
    }

    /// Whether adding a plan's provider called `name` would stop `config`
    /// from launching: it has a dollar budget, a plan has no price, and
    /// nothing says that is accepted, or caps the provider or the whole
    /// sign-in in tokens.
    pub(crate) fn needs_token_cap(config: &crate::config::ActonAIConfig, name: &str) -> bool {
        config.budget.as_ref().is_some_and(|budget| {
            (budget.total_usd.is_some() || !budget.providers.is_empty())
                && budget.allow_unpriced != Some(true)
                && budget.chatgpt_tokens.is_none()
                && !budget.provider_tokens.contains_key(name)
        })
    }

    /// The number of tokens a typed answer names. Digits, with `_` or `,`
    /// between them if the person likes. Anything else, and zero, is no
    /// answer.
    pub(crate) fn tokens_typed(answer: &str) -> Option<u64> {
        let digits: String = answer
            .trim()
            .chars()
            .filter(|c| !matches!(c, '_' | ','))
            .collect();
        digits.parse().ok().filter(|tokens| *tokens > 0)
    }

    /// What the config file needs for the plan to be usable, decided from the
    /// file as it is. Pure, so that every case can be tested without a file.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) enum Setup {
        /// A provider already uses the plan, with this model.
        Present {
            /// Its name.
            name: String,
            /// Its model.
            model: String,
        },
        /// No provider uses the plan. One would be added under this name.
        Missing {
            /// A name no other provider has.
            name: String,
            /// Whether it would be the only provider, and so the default
            /// without anything more being written.
            only: bool,
        },
    }

    impl Setup {
        /// Reads `config` for a provider that uses the plan.
        pub(crate) fn of(config: &crate::config::ActonAIConfig) -> Self {
            let mut plans: Vec<(&String, &crate::config::NamedProviderConfig)> = config
                .providers
                .iter()
                .filter(|(_, provider)| provider.uses_chatgpt_plan())
                .collect();
            plans.sort_by_key(|(name, _)| name.as_str());
            if let Some((name, provider)) = plans.first() {
                return Self::Present {
                    name: (*name).clone(),
                    model: provider.model.clone(),
                };
            }
            let name = ["chatgpt", "chatgpt-plan"]
                .into_iter()
                .find(|name| !config.providers.contains_key(*name))
                .map_or_else(|| "chatgpt-plan-2".to_owned(), str::to_owned);
            Self::Missing {
                name,
                only: config.providers.is_empty(),
            }
        }
    }

    /// The model a typed answer picks from `models`: its number in the list,
    /// or its name. An empty answer picks nothing.
    pub(crate) fn picked<'a>(models: &'a [String], answer: &str) -> Option<&'a str> {
        let answer = answer.trim();
        if let Ok(number) = answer.parse::<usize>() {
            return number
                .checked_sub(1)
                .and_then(|index| models.get(index))
                .map(String::as_str);
        }
        models
            .iter()
            .find(|model| model.as_str() == answer)
            .map(String::as_str)
    }

    /// The changes that add or repoint the plan's provider.
    pub(crate) fn provider_edits(
        name: &str,
        model: &str,
        make_default: bool,
        token_cap: Option<u64>,
    ) -> Vec<crate::config::config_file::Edit> {
        use crate::config::config_file::Edit;
        let mut edits = vec![
            Edit::set(["providers", name, "type"], "chatgpt"),
            Edit::set(["providers", name, "model"], model),
        ];
        if make_default {
            edits.push(Edit::set(["default_provider"], name));
        }
        if let Some(tokens) = token_cap {
            // TOML's integers are signed. A cap past that is past any use.
            let tokens = i64::try_from(tokens).unwrap_or(i64::MAX);
            edits.push(Edit::set(["budget", "chatgpt_tokens"], tokens));
        }
        edits
    }
}

#[cfg(not(any(feature = "tls-ring", feature = "fips")))]
mod imp {
    use super::{CliError, LoginArgs, LogoutArgs, OutputWriter};

    const NO_TLS: &str = "this build has no TLS, so it cannot sign in with ChatGPT";

    pub(super) async fn login(
        _: &LoginArgs,
        _: &OutputWriter,
        _: super::ConfigSource<'_>,
    ) -> Result<(), CliError> {
        Err(CliError::request(NO_TLS))
    }

    pub(super) async fn logout(_: &LogoutArgs, _: &OutputWriter) -> Result<(), CliError> {
        Err(CliError::request(NO_TLS))
    }

    pub(super) async fn first_run(
        _: &OutputWriter,
        _: super::ConfigSource<'_>,
    ) -> Result<Option<super::PlanChosen>, CliError> {
        Err(CliError::request(NO_TLS))
    }
}

#[cfg(any(feature = "tls-ring", feature = "fips"))]
mod imp {
    use super::setup::{
        lower_caps, needs_token_cap, picked, provider_edits, tokens_typed, ProviderWritten, Setup,
    };
    use super::{CliError, ConfigSource, LoginArgs, LogoutArgs, OutputWriter};
    use crate::actor_host::ActorHost;
    use crate::chatgpt::{ChatGpt, ChatGptError, ChatGptErrorKind, CHATGPT_USAGE_URL};
    use crate::cli::output::OutputMode;
    use acton_reactive::prelude::ActorRuntime;
    use serde::Serialize;

    /// What `login --json` prints.
    #[derive(Debug, Serialize)]
    struct LoginReport {
        signed_in: bool,
        email: Option<String>,
        plan_enabled: bool,
        models: Vec<String>,
        /// The provider written to the config file, when one was.
        #[serde(skip_serializing_if = "Option::is_none")]
        provider: Option<ProviderWritten>,
    }

    /// What `logout --json` prints.
    #[derive(Debug, Serialize)]
    struct LogoutReport {
        was_signed_in: bool,
        revoked: bool,
    }

    /// Starts the sign-in service on a small runtime of its own.
    async fn service() -> Result<(ActorHost, ActorRuntime, ChatGpt), CliError> {
        let app = crate::cli::chatgpt_app()?;
        let (host, mut runtime) = ActorHost::launch().await.map_err(CliError::from)?;
        match ChatGpt::start(&mut runtime, app).await {
            Ok(chatgpt) => Ok((host, runtime, chatgpt)),
            Err(error) => {
                let _ = runtime.shutdown_all().await;
                Err(CliError::configuration(error.to_string()))
            }
        }
    }

    /// Why a sign-in ended with nobody signed in, as the person should
    /// read it.
    fn not_signed_in(error: &ChatGptError) -> CliError {
        let reason = match &error.kind {
            ChatGptErrorKind::Declined => {
                "you declined in the browser, so nobody is signed in".into()
            }
            ChatGptErrorKind::TimedOut => {
                "nobody finished the sign-in in the browser within five minutes, so nobody is \
                 signed in; run the command again"
                    .into()
            }
            _ => format!("the sign-in did not finish: {error}"),
        };
        CliError::sign_in_required(reason)
    }

    /// Opens `url` in the person's browser. Whether it worked is not known
    /// for sure, so the address is always printed too.
    pub(crate) fn open_browser(url: &str) -> bool {
        use std::process::{Command, Stdio};
        let mut command = if cfg!(target_os = "macos") {
            Command::new("open")
        } else if cfg!(windows) {
            let mut command = Command::new("rundll32");
            command.arg("url.dll,FileProtocolHandler");
            command
        } else {
            Command::new("xdg-open")
        };
        command
            .arg(url)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .is_ok()
    }

    pub(super) async fn login(
        args: &LoginArgs,
        output: &OutputWriter,
        source: ConfigSource<'_>,
    ) -> Result<(), CliError> {
        let (_host, mut runtime, chatgpt) = service().await?;
        let result = sign_in(args, output, &chatgpt, source).await;
        let _ = runtime.shutdown_all().await;
        result
    }

    /// Reads one line the person types. Asked on a thread of its own,
    /// because reading a terminal blocks.
    async fn typed(question: String) -> String {
        tokio::task::spawn_blocking(move || {
            use std::io::Write as _;
            let mut stderr = std::io::stderr();
            let _ = write!(stderr, "{question}");
            let _ = stderr.flush();
            let mut line = String::new();
            let _ = std::io::stdin().read_line(&mut line);
            line
        })
        .await
        .unwrap_or_default()
    }

    /// Tells the person something about the config file. With `--json`
    /// stdout holds the report and nothing else, so it goes to stderr.
    fn say(output: &OutputWriter, line: &str) -> Result<(), CliError> {
        if output.mode() == OutputMode::Json {
            output.status(line)?;
        } else {
            output.write_line(line)?;
        }
        Ok(())
    }

    /// Makes the plan usable from the config file: adds a provider for it,
    /// or says which one already is. Returns what was written.
    ///
    /// The sign-in has already happened, so a file that cannot be read or
    /// changed is said and not made a failure of the sign-in, unless the
    /// person asked for the change by name.
    async fn set_up(
        args: &LoginArgs,
        output: &OutputWriter,
        source: ConfigSource<'_>,
        models: &[String],
    ) -> Result<Option<ProviderWritten>, CliError> {
        use crate::config::config_file::{self, Turns};

        let program = crate::cli::program_name();
        let asked_by_name = args.model.is_some() || args.make_default || args.token_cap.is_some();
        let (config, loaded) = match source.load() {
            Ok(read) => read,
            Err(error) if asked_by_name => return Err(error),
            Err(error) => {
                output.status(&format!(
                    "The config file could not be read, so it was left alone: {error}"
                ))?;
                return Ok(None);
            }
        };
        let interactive = output.mode() != OutputMode::Json
            && !output.is_quiet()
            && OutputWriter::stdin_is_tty()
            && std::io::IsTerminal::is_terminal(&std::io::stderr());

        let (name, current, only) = match Setup::of(&config) {
            Setup::Present { name, model } => (name, Some(model), false),
            Setup::Missing { name, only } => (name, None, only),
        };
        let model = match (&args.model, &current) {
            (Some(model), _) => {
                if !models.is_empty() && !models.contains(model) {
                    return Err(CliError::configuration(format!(
                        "you are signed in, but `{model}` is not a model on your plan, so the \
                         config file was left alone. Models on your plan: {}",
                        models.join(", ")
                    )));
                }
                model.clone()
            }
            (None, Some(model)) => {
                say(
                    output,
                    &format!(
                    "Provider `{name}` in your config already uses your plan, with model {model}."
                ),
                )?;
                if !args.make_default {
                    return Ok(None);
                }
                model.clone()
            }
            (None, None) if interactive && !models.is_empty() => {
                let mut question = String::from("\nWhich model should acton-ai use?\n");
                for (index, model) in models.iter().enumerate() {
                    question.push_str(&format!("  {}. {model}\n", index + 1));
                }
                question.push_str("Type a number, or press Enter to leave the config as it is: ");
                let answer = typed(question).await;
                match picked(models, &answer) {
                    Some(model) => model.to_owned(),
                    None => {
                        say(
                            output,
                            &format!(
                                "The config was left as it is. To use your plan, give a provider \
                             `type = \"chatgpt\"` and one of those models, or run `{program} \
                             login chatgpt --model <MODEL>`."
                            ),
                        )?;
                        return Ok(None);
                    }
                }
            }
            (None, None) => {
                say(
                    output,
                    &format!(
                    "To use it, run `{program} login chatgpt --model <MODEL>` with one of those \
                     models, or give a provider in acton-ai.toml `type = \"chatgpt\"` and a \
                     model. No API key is needed."
                ),
                )?;
                return Ok(None);
            }
        };

        // A dollar budget cannot see a plan, and a launch refuses a config
        // where it would have to. So the provider is never written into
        // such a file without its token cap.
        let token_cap = match args.token_cap {
            Some(tokens) => Some(tokens),
            None if current.is_some() || !needs_token_cap(&config, &name) => None,
            None if interactive => {
                let answer = typed(
                    "\nYour config has a dollar budget, and a ChatGPT plan has no price, so \
                     that budget cannot cover it. acton-ai will not start with such a provider \
                     until it has a cap in tokens.\nHow many tokens may the providers on \
                     your plan use in all? \
                     Type a number such as 2000000, or press Enter to leave the config as it \
                     is: "
                        .to_string(),
                )
                .await;
                match tokens_typed(&answer) {
                    Some(tokens) => Some(tokens),
                    None => {
                        say(
                            output,
                            &format!(
                                "The config was left as it is. To add the provider later, run \
                                 `{program} login chatgpt --model {model} --token-cap <TOKENS>`."
                            ),
                        )?;
                        return Ok(None);
                    }
                }
            }
            None => {
                return Err(CliError::configuration(format!(
                    "you are signed in, but the config file was left alone: it has a dollar \
                     budget, and a ChatGPT plan has no price, so {program} would not start \
                     with this provider in it. Run `{program} login chatgpt --model {model} \
                     --token-cap <TOKENS>` to add it with a cap in tokens, or add these \
                     lines yourself, the last one under the [budget] you have:\n\n\
                     [providers.{name}]\ntype = \"chatgpt\"\nmodel = \"{model}\"\n\n\
                     [budget]\nchatgpt_tokens = 2000000"
                )));
            }
        };

        // The only provider is the default without a line saying so.
        let effective = config.effective_default();
        let already_default = effective == Some(name.as_str());
        let make_default = if only || already_default {
            false
        } else if args.make_default {
            true
        } else if interactive && current.is_none() {
            let other = effective.unwrap_or("another provider");
            let answer = typed(format!(
                "Use it when no provider is named? Now that is `{other}`. [y/N] "
            ))
            .await;
            matches!(answer.trim(), "y" | "Y" | "yes")
        } else {
            false
        };

        let file = config_file::target(loaded.as_deref())?;
        let edits = provider_edits(&name, &model, make_default, token_cap);
        let note = config_file::apply(&Turns::own(), &file, &edits).await?;
        if let Some(note) = note {
            output.status(&note)?;
        }
        let own_token_caps = token_cap
            .map(|tokens| lower_caps(&config, &name, tokens))
            .unwrap_or_default();
        let previous_token_cap = token_cap
            .and(config.budget.as_ref())
            .and_then(|budget| budget.chatgpt_tokens);
        Ok(Some(ProviderWritten {
            name,
            model,
            file,
            default: only || already_default || make_default,
            token_cap,
            previous_token_cap,
            own_token_caps,
        }))
    }

    /// The sign-in of a first run: someone at a terminal with no provider
    /// chose their ChatGPT plan. Signs them in, asks which model, and
    /// writes the provider down as `login` does.
    pub(super) async fn first_run(
        output: &OutputWriter,
        source: ConfigSource<'_>,
    ) -> Result<Option<super::PlanChosen>, CliError> {
        let args = LoginArgs {
            account: super::Account::Chatgpt,
            no_browser: std::env::var_os("ACTON_AI_NO_BROWSER").is_some(),
            another_account: false,
            model: None,
            make_default: false,
            token_cap: None,
            no_setup: false,
        };
        let (_host, mut runtime, chatgpt) = service().await?;
        let result = async {
            let (_, models) = signed_in(&args, output, &chatgpt).await?;
            set_up(&args, output, source, &models).await
        }
        .await;
        let _ = runtime.shutdown_all().await;
        Ok(result?.map(|written| super::PlanChosen {
            model: written.model,
            file: written.file,
        }))
    }

    async fn sign_in(
        args: &LoginArgs,
        output: &OutputWriter,
        chatgpt: &ChatGpt,
        source: ConfigSource<'_>,
    ) -> Result<(), CliError> {
        let program = crate::cli::program_name();
        let (account, models) = signed_in(args, output, chatgpt).await?;
        if output.mode() == OutputMode::Json {
            let provider = if args.no_setup {
                None
            } else {
                set_up(args, output, source, &models).await?
            };
            output.write_json(&LoginReport {
                signed_in: account.signed_in,
                email: account.email,
                plan_enabled: account.plan_enabled,
                models,
                provider,
            })?;
            return Ok(());
        }
        let who = account.email.as_deref().unwrap_or("your ChatGPT account");
        output.write_line(&format!("Signed in as {who}."))?;
        output.write_line(&format!(
            "You're using your ChatGPT plan. Requests from {program} count against your plan's \
             limits: {CHATGPT_USAGE_URL}"
        ))?;
        if !models.is_empty() {
            output.write_line(&format!("Models on your plan: {}", models.join(", ")))?;
        }
        after_sign_in(args, output, source, &models).await
    }

    /// Opens the browser, waits for the person, and lists the models on
    /// their plan. Returns once the sign-in is saved.
    async fn signed_in(
        args: &LoginArgs,
        output: &OutputWriter,
        chatgpt: &ChatGpt,
    ) -> Result<(crate::chatgpt::AccountStatus, Vec<String>), CliError> {
        let begun = if args.another_account {
            chatgpt.begin_sign_in_as_another_account().await
        } else {
            chatgpt.begin_sign_in().await
        };
        let sign_in = begun.map_err(|error| CliError::request(error.to_string()))?;

        // The address goes to the terminal and nowhere else: it is not
        // logged, because it names the account by its email.
        output.status("Continue with ChatGPT")?;
        let opened = !args.no_browser && open_browser(sign_in.url());
        output.status(if opened {
            "Your browser is opening OpenAI's sign-in page. If it does not, open this address:"
        } else {
            "Open this address in a browser on this machine to sign in:"
        })?;
        output.status(&format!("\n  {}\n", sign_in.url()))?;
        output.status("Waiting for you to finish in the browser. Ctrl+C cancels.")?;

        let account = sign_in.finished().await.map_err(|e| not_signed_in(&e))?;
        if !account.plan_enabled {
            return Err(CliError::sign_in_required(
                "you are signed in, but the sign-in does not include permission to use your \
                 ChatGPT plan, so no requests can be made with it; sign in again and allow it",
            ));
        }
        // Proves the token works, and tells the person what to put in the
        // config. A failure here does not undo the sign-in.
        let models = match chatgpt.models().await {
            Ok(models) => models.into_iter().map(|model| model.slug).collect(),
            Err(error) => {
                output.status(&format!(
                    "The models on your plan could not be listed: {error}"
                ))?;
                Vec::new()
            }
        };
        chatgpt.mark_welcomed().await;
        Ok((account, models))
    }

    /// What `login` does to the config file and says about it.
    async fn after_sign_in(
        args: &LoginArgs,
        output: &OutputWriter,
        source: ConfigSource<'_>,
        models: &[String],
    ) -> Result<(), CliError> {
        let program = crate::cli::program_name();
        if !args.no_setup {
            if let Some(written) = set_up(args, output, source, models).await? {
                output.write_line(&format!(
                    "Provider `{}` now uses your plan with model {}, in {}.",
                    written.name,
                    written.model,
                    written.file.display()
                ))?;
                for line in written.cap_said() {
                    output.write_line(&line)?;
                }
                output.write_line(&if written.default {
                    format!("Start with `{program} chat`.")
                } else {
                    format!("Start with `{program} --provider {} chat`.", written.name)
                })?;
            }
        }
        output.write_line(&format!("Sign out with `{program} logout chatgpt`."))?;
        Ok(())
    }

    pub(super) async fn logout(_: &LogoutArgs, output: &OutputWriter) -> Result<(), CliError> {
        let (_host, mut runtime, chatgpt) = service().await?;
        let out = chatgpt.sign_out().await;
        let _ = runtime.shutdown_all().await;
        let out = out.map_err(|error| CliError::request(error.to_string()))?;

        if output.mode() == OutputMode::Json {
            output.write_json(&LogoutReport {
                was_signed_in: out.was_signed_in,
                revoked: out.revoked,
            })?;
            return Ok(());
        }
        if !out.was_signed_in {
            output.write_line("Nobody was signed in with ChatGPT.")?;
        } else if out.revoked {
            output
                .write_line("Signed out of ChatGPT. The sign-in is removed from this machine.")?;
        } else {
            output.write_line(
                "Signed out on this machine. OpenAI did not confirm that the session is over \
                 on its side: you can disconnect acton-ai in your ChatGPT settings.",
            )?;
        }
        Ok(())
    }
}

#[cfg(any(feature = "tls-ring", feature = "fips"))]
pub(crate) use imp::open_browser;

/// Runs `login`.
pub async fn login(
    args: &LoginArgs,
    output: &OutputWriter,
    source: ConfigSource<'_>,
) -> Result<(), CliError> {
    match args.account {
        Account::Chatgpt => imp::login(args, output, source).await,
    }
}

/// Runs `logout`.
pub async fn logout(args: &LogoutArgs, output: &OutputWriter) -> Result<(), CliError> {
    match args.account {
        Account::Chatgpt => imp::logout(args, output).await,
    }
}

#[cfg(all(test, any(feature = "tls-ring", feature = "fips")))]
mod tests {
    use super::setup::*;

    fn config(toml: &str) -> crate::config::ActonAIConfig {
        crate::config::from_str(toml).expect("the config parses")
    }

    #[test]
    fn a_file_with_no_provider_gets_one_that_is_the_default_by_being_alone() {
        assert_eq!(
            Setup::of(&config("")),
            Setup::Missing {
                name: "chatgpt".into(),
                only: true,
            }
        );
    }

    #[test]
    fn a_provider_that_already_uses_the_plan_is_found_under_any_name() {
        let found = Setup::of(&config(
            "[providers.work]\ntype = \"chatgpt\"\nmodel = \"gpt-a\"\n\
             [providers.local]\ntype = \"ollama\"\nmodel = \"m\"\n",
        ));

        assert_eq!(
            found,
            Setup::Present {
                name: "work".into(),
                model: "gpt-a".into(),
            }
        );
    }

    #[test]
    fn the_new_provider_never_takes_a_name_that_is_in_use() {
        let taken = Setup::of(&config(
            "[providers.chatgpt]\ntype = \"openai\"\nmodel = \"gpt-a\"\napi_key = \"k\"\n",
        ));

        assert_eq!(
            taken,
            Setup::Missing {
                name: "chatgpt-plan".into(),
                only: false,
            }
        );
    }

    #[test]
    fn an_answer_picks_a_model_by_number_or_by_name_and_nothing_else() {
        let models = ["gpt-a".to_owned(), "gpt-b".to_owned()];

        assert_eq!(picked(&models, "2\n"), Some("gpt-b"));
        assert_eq!(picked(&models, " gpt-a "), Some("gpt-a"));
        for nothing in ["", "\n", "0", "3", "gpt", "-1"] {
            assert_eq!(picked(&models, nothing), None, "{nothing:?}");
        }
    }

    #[test]
    fn the_edits_hold_a_type_and_a_model_and_never_a_secret() {
        let edits = provider_edits("chatgpt", "gpt-a", true, None);
        let text = crate::config::config_file::edited("", &edits).expect("the edits apply");

        let written: toml::Value = toml::from_str(&text).unwrap();
        assert_eq!(written["default_provider"].as_str(), Some("chatgpt"));
        assert_eq!(
            written["providers"]["chatgpt"].as_table().unwrap().len(),
            2,
            "{text}"
        );
        assert_eq!(provider_edits("chatgpt", "gpt-a", false, None).len(), 2);
    }

    #[test]
    fn a_dollar_budget_needs_a_token_cap_for_the_plan_unless_something_covers_it() {
        let plan = "chatgpt";
        for (toml, needed) in [
            ("", false),
            ("[budget]\ntotal_usd = 5.0\n", true),
            ("[budget.providers]\nother = 1.0\n", true),
            ("[budget]\ntotal_usd = 5.0\nallow_unpriced = true\n", false),
            (
                "[budget]\ntotal_usd = 5.0\n[budget.provider_tokens]\nchatgpt = 10\n",
                false,
            ),
            // A token cap on another provider covers only that one.
            (
                "[budget]\ntotal_usd = 5.0\n[budget.provider_tokens]\nother = 10\n",
                true,
            ),
            ("[budget.provider_tokens]\nother = 10\n", false),
            // One on the whole sign-in covers whatever is on it.
            ("[budget]\ntotal_usd = 5.0\nchatgpt_tokens = 10\n", false),
        ] {
            assert_eq!(needs_token_cap(&config(toml), plan), needed, "{toml}");
        }
    }

    #[test]
    fn a_typed_cap_is_a_whole_number_above_zero() {
        assert_eq!(tokens_typed("2000000\n"), Some(2_000_000));
        assert_eq!(tokens_typed(" 2_000_000 "), Some(2_000_000));
        assert_eq!(tokens_typed("2,000,000"), Some(2_000_000));
        for nothing in ["", "\n", "0", "-5", "2m", "two", "1.5"] {
            assert_eq!(tokens_typed(nothing), None, "{nothing:?}");
        }
    }

    #[test]
    fn the_cap_is_written_for_the_whole_sign_in() {
        let edits = provider_edits("chatgpt", "gpt-a", false, Some(2_000_000));
        let text = crate::config::config_file::edited("[budget]\ntotal_usd = 5.0\n", &edits)
            .expect("the edits apply");

        let written = config(&text);
        assert!(!needs_token_cap(&written, "chatgpt"), "{text}");
        assert_eq!(written.budget.unwrap().chatgpt_tokens, Some(2_000_000));
    }

    /// The new number may not be all there is: the cap it replaced is said,
    /// and so is each lower one that still holds a provider on the sign-in.
    #[test]
    fn what_is_said_of_a_cap_names_the_old_one_and_every_tighter_one() {
        let held = config(
            "[providers.fast]\ntype = \"chatgpt\"\nmodel = \"a\"\n\
             [providers.careful]\ntype = \"chatgpt\"\nmodel = \"b\"\n\
             [providers.local]\ntype = \"ollama\"\nmodel = \"m\"\n\
             [budget.provider_tokens]\nfast = 500000\ncareful = 9000000\nlocal = 10\n",
        );
        let written = |previous| ProviderWritten {
            name: "fast".into(),
            model: "a".into(),
            file: "acton-ai.toml".into(),
            default: true,
            token_cap: Some(2_000_000),
            previous_token_cap: previous,
            own_token_caps: lower_caps(&held, "fast", 2_000_000),
        };
        assert_eq!(
            written(Some(1_000_000)).cap_said(),
            [
                "The providers on your ChatGPT plan may use 2,000,000 tokens together. It was \
                 1,000,000.",
                "`fast` still has a lower cap of its own, 500,000 tokens, and stops there.",
            ]
        );
        assert!(written(None).cap_said()[0].contains("[budget] chatgpt_tokens"));
        let none = ProviderWritten {
            token_cap: None,
            ..written(None)
        };
        assert!(none.cap_said().is_empty());
    }
}
