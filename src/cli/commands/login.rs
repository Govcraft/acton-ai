//! The `login` and `logout` commands: Sign in with ChatGPT.
//!
//! These are the only commands that open a browser. Everything else that
//! needs the sign-in and finds none stops and names `login`, because a job
//! or an eval has nobody at the screen to finish one.

use crate::cli::error::CliError;
use crate::cli::output::OutputWriter;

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
}

/// Options for `logout`.
#[derive(Debug, clap::Args)]
pub struct LogoutArgs {
    /// What to sign out of.
    #[arg(value_enum)]
    pub account: Account,
}

#[cfg(not(any(feature = "tls-ring", feature = "fips")))]
mod imp {
    use super::{CliError, LoginArgs, LogoutArgs, OutputWriter};

    const NO_TLS: &str = "this build has no TLS, so it cannot sign in with ChatGPT";

    pub(super) async fn login(_: &LoginArgs, _: &OutputWriter) -> Result<(), CliError> {
        Err(CliError::request(NO_TLS))
    }

    pub(super) async fn logout(_: &LogoutArgs, _: &OutputWriter) -> Result<(), CliError> {
        Err(CliError::request(NO_TLS))
    }
}

#[cfg(any(feature = "tls-ring", feature = "fips"))]
mod imp {
    use super::{CliError, LoginArgs, LogoutArgs, OutputWriter};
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
    fn open_browser(url: &str) -> bool {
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

    pub(super) async fn login(args: &LoginArgs, output: &OutputWriter) -> Result<(), CliError> {
        let (_host, mut runtime, chatgpt) = service().await?;
        let result = sign_in(args, output, &chatgpt).await;
        let _ = runtime.shutdown_all().await;
        result
    }

    async fn sign_in(
        args: &LoginArgs,
        output: &OutputWriter,
        chatgpt: &ChatGpt,
    ) -> Result<(), CliError> {
        let program = crate::cli::program_name();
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

        if output.mode() == OutputMode::Json {
            output.write_json(&LoginReport {
                signed_in: account.signed_in,
                email: account.email,
                plan_enabled: account.plan_enabled,
                models,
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
        output.write_line(
            "To use it, give a provider in acton-ai.toml `type = \"chatgpt\"` and one of those \
             models. No API key is needed.",
        )?;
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

/// Runs `login`.
pub async fn login(args: &LoginArgs, output: &OutputWriter) -> Result<(), CliError> {
    match args.account {
        Account::Chatgpt => imp::login(args, output).await,
    }
}

/// Runs `logout`.
pub async fn logout(args: &LogoutArgs, output: &OutputWriter) -> Result<(), CliError> {
    match args.account {
        Account::Chatgpt => imp::logout(args, output).await,
    }
}
