//! What happens as a chat starts that would go to somebody new.
//!
//! The configuration can have changed since the last question: a chat that
//! was answered on this machine would then go to a service, all of it, with
//! the next message. A person at the terminal is asked. A single message has
//! nobody to ask and is refused, but only when it is known that the chat
//! was somewhere else until now.

use std::io::Write as _;

use crate::cli::chat_ui::chats_view::place_said;
pub(super) use crate::cli::chat_ui::chats_view::who_answers;
use crate::cli::error::CliError;
use crate::session::note::NewPlace;

/// Asks whether the chat `name` may go to `place`. Only a yes counts.
pub(super) async fn ask(name: &str, agent: Option<&str>, place: &NewPlace) -> bool {
    let yes = may_go(name, place).await;
    if !yes {
        eprintln!("Nothing was sent. {}", another(name, agent));
    }
    yes
}

/// The question itself.
pub(in crate::cli::commands) async fn may_go(name: &str, place: &NewPlace) -> bool {
    let [was, goes] = place_said(name, place);
    let question = format!("{was}\n{goes}\nOpen it? [y/N] ");
    // On a thread of its own, because reading a terminal blocks.
    let typed = tokio::task::spawn_blocking(move || {
        let mut screen = std::io::stderr();
        let _ = write!(screen, "{question}");
        let _ = screen.flush();
        let mut line = String::new();
        let _ = std::io::stdin().read_line(&mut line);
        line
    });
    let typed = typed.await.unwrap_or_default();
    matches!(typed.trim().to_lowercase().as_str(), "y" | "yes")
}

/// Refuses a single message that would take the chat `name` to `place`.
///
/// # Errors
///
/// When the chat is known to have been somewhere else.
pub(super) fn refuse(name: &str, agent: Option<&str>, place: &NewPlace) -> Result<(), CliError> {
    if place.leaves().is_none() {
        return Ok(());
    }
    let [was, _] = place_said(name, place);
    Err(CliError::request(format!(
        "{was} This message would take the whole chat to {}. Nothing was sent. {}",
        who_answers(place),
        another(name, agent)
    )))
}

/// How the person says which provider they want, and keeps it: the flag
/// holds for one run only. `agent` is the one the chat was to run as from
/// now on, which nothing keeps until it opens.
pub(super) fn another(name: &str, agent: Option<&str>) -> String {
    let agent = agent.map_or_else(String::new, |agent| format!(" --agent {agent}"));
    format!(
        "Name the provider to use: `{} chat --session {name}{agent} --provider NAME`. `/model \
         NAME` in the chat then keeps the session there.",
        crate::cli::program_name()
    )
}
