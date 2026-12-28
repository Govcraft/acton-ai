//! What a launch has to say to the person waiting for it.
//!
//! Starting a runtime can take a while and can end with a choice the person
//! did not make: a local server loads the model first, and the context
//! window it could be loaded with may be smaller than the one asked for.
//! The runtime logs both as warnings. An application that draws its own
//! screen, as a chat at a terminal does, keeps the log out of sight or
//! would rather not show a log line there, so it can take the same words
//! through [`ActonAIBuilder::launch_reporter`](crate::facade::ActonAIBuilder::launch_reporter)
//! and draw them itself.

use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Something a launch tells the person while it runs.
///
/// Each `text` is a whole sentence with no styling and no line break at its
/// end, ready to print.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum LaunchEvent {
    /// A provider's server is taking its time, usually because it is
    /// loading the model. Sent at most once for a provider, after two
    /// seconds of waiting. Nothing follows when the wait ends.
    Waiting {
        /// The provider's name in the configuration.
        provider: String,
        /// The model being waited for.
        model: String,
        /// What is being waited for.
        text: String,
    },
    /// Something about the context window a provider's model ended up
    /// with: that a smaller one was loaded than the runtime would have
    /// liked, or that it is too small to work in comfortably.
    Notice {
        /// The provider's name in the configuration.
        provider: String,
        /// The notice.
        text: String,
    },
    /// Something about what keeps the agent's tools out of a folder they
    /// must not read, such as a saved sign-in: what it costs here, or that
    /// it does not hold on this system.
    Safeguard {
        /// The notice.
        text: String,
    },
    /// Something about how an MCP server is started: for one, that it is
    /// started without an environment variable that holds a key of ours,
    /// and the line of configuration that gives it back. Sent at most once
    /// for a server. Most servers need no such variable, so this is not a
    /// warning: the same words come with the error when the server does
    /// not start or its first call fails.
    McpNotice {
        /// The server's name in the configuration.
        server: String,
        /// The notice.
        text: String,
    },
    /// Something about the budget: that its cap on the ChatGPT sign-in has
    /// nothing to count, because no provider uses the sign-in.
    BudgetNotice {
        /// The notice.
        text: String,
    },
    /// An MCP server is left out, because the runtime
    /// [starts without what failed](crate::facade::ActonAIBuilder::start_without_what_failed).
    /// Its tools are missing until the next launch.
    McpServerFailed {
        /// The server's name in the configuration.
        server: String,
        /// What went wrong, as it was reported. Unlike `text` it is not made
        /// safe for a terminal.
        reason: String,
        /// Both, to print.
        text: String,
    },
    /// A skill path is left out, because the runtime
    /// [starts without what failed](crate::facade::ActonAIBuilder::start_without_what_failed).
    SkillPathFailed {
        /// The path that was given.
        path: PathBuf,
        /// What went wrong, as it was reported. Unlike `text` it is not made
        /// safe for a terminal.
        reason: String,
        /// Both, to print.
        text: String,
    },
}

/// Takes a launch's [`LaunchEvent`]s as they happen.
///
/// It is called from the task that runs the launch, so it should only
/// print or hand the event on, for example into a channel.
pub type LaunchReporter = Arc<dyn Fn(LaunchEvent) + Send + Sync>;

/// One line that names what is left out and why. A server words part of its
/// own failure, so nothing in it may act on a terminal.
fn left_out(reason: &str) -> String {
    let line = reason.split_whitespace().collect::<Vec<_>>().join(" ");
    format!("Left out: {}", crate::approval::make_safe(&line))
}

/// Says what a launch has to say: to the application's reporter when it
/// gave one, and to the log as a warning when it did not.
///
/// With a reporter the log keeps the words at debug level, so a terminal
/// the application draws on gets them once and in its own style.
#[derive(Clone, Default)]
pub(crate) struct Announcer {
    reporter: Option<LaunchReporter>,
}

impl Announcer {
    pub(crate) fn new(reporter: Option<LaunchReporter>) -> Self {
        Self { reporter }
    }

    /// Announces that `provider`'s server is being waited for.
    pub(crate) fn waiting(&self, provider: &str, model: &str, text: &str) {
        match &self.reporter {
            Some(report) => {
                tracing::debug!(provider, model, "{text}");
                report(LaunchEvent::Waiting {
                    provider: provider.to_string(),
                    model: model.to_string(),
                    text: text.to_string(),
                });
            }
            None => tracing::warn!(provider, model, "{text}"),
        }
    }

    /// Announces a notice about what keeps the tools out of a folder.
    pub(crate) fn safeguard(&self, text: &str) {
        match &self.reporter {
            Some(report) => {
                tracing::debug!("{text}");
                report(LaunchEvent::Safeguard {
                    text: text.to_string(),
                });
            }
            None => tracing::warn!("{text}"),
        }
    }

    /// Announces a notice about `provider`'s context window.
    pub(crate) fn notice(&self, provider: &str, text: &str) {
        match &self.reporter {
            Some(report) => {
                tracing::debug!(provider, "{text}");
                report(LaunchEvent::Notice {
                    provider: provider.to_string(),
                    text: text.to_string(),
                });
            }
            None => tracing::warn!(provider, "{text}"),
        }
    }

    /// Announces a notice about the budget.
    pub(crate) fn budget_notice(&self, text: &str) {
        match &self.reporter {
            Some(report) => {
                tracing::debug!("{text}");
                report(LaunchEvent::BudgetNotice {
                    text: text.to_string(),
                });
            }
            None => tracing::warn!("{text}"),
        }
    }

    /// Announces a notice about how the MCP server `server` is started.
    pub(crate) fn mcp_notice(&self, server: &str, text: &str) {
        match &self.reporter {
            Some(report) => {
                tracing::debug!(server, "{text}");
                report(LaunchEvent::McpNotice {
                    server: server.to_string(),
                    text: text.to_string(),
                });
            }
            // Not a warning: it is how every local server is started
            // while a key is in the environment, and most need none.
            None => tracing::info!(server, "{text}"),
        }
    }

    /// Announces that the MCP server `server` is left out.
    pub(crate) fn mcp_server_failed(&self, server: &str, reason: String) {
        let text = left_out(&reason);
        match &self.reporter {
            Some(report) => {
                tracing::debug!(server, "{text}");
                report(LaunchEvent::McpServerFailed {
                    server: server.to_string(),
                    reason,
                    text,
                });
            }
            None => tracing::warn!(server, "{text}"),
        }
    }

    /// Announces that the skill path `path` is left out.
    pub(crate) fn skill_path_failed(&self, path: &Path, reason: String) {
        let text = left_out(&reason);
        match &self.reporter {
            Some(report) => {
                tracing::debug!(path = %path.display(), "{text}");
                report(LaunchEvent::SkillPathFailed {
                    path: path.to_path_buf(),
                    reason,
                    text,
                });
            }
            None => tracing::warn!(path = %path.display(), "{text}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_left_out_is_named_on_one_line_that_cannot_act_on_a_terminal() {
        let line = left_out("MCP server 'docs' failed:\n  \u{1b}[2Jno such file\n");
        assert!(
            line.starts_with("Left out: MCP server 'docs' failed: "),
            "{line}"
        );
        assert!(line.ends_with("no such file"), "{line}");
        assert!(!line.contains(['\n', '\u{1b}']), "{line:?}");
    }
}
