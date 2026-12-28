//! How the pinned chat calls the person back, and what the tab is titled.
//!
//! When there is something to tell is decided by
//! [`acton_ai::attention`](crate::attention). This turns it into the codes
//! a terminal takes: a notification of the system where the terminal can
//! send one, the bell where it cannot, and a title that says how the chat
//! stands. The words are fixed ones and the name of the folder. A
//! notification can show on a locked screen, so nothing that a tool or the
//! model wrote is ever in one.

use std::path::Path;

use crate::attention::{About, Presence, Standing};
use crate::input::only_visible;

use super::text::truncate;

/// The most of a folder's name that is shown.
const NAME_WIDTH: usize = 40;

/// Keeps the title the terminal had, to put back when the chat ends.
pub(super) const KEEP_TITLE: &str = "\x1b[22;2t";

/// Puts the kept title back.
pub(super) const RESTORE_TITLE: &str = "\x1b[23;2t";

/// What is known about the terminal, from what it puts in the environment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Abilities {
    /// It shows a notification of the system when asked to.
    notifies: bool,
    /// It says when its window gains or loses the focus.
    tells_focus: bool,
    /// It has a title to set.
    titled: bool,
}

impl Abilities {
    fn of(variable: impl Fn(&str) -> Option<String>) -> Self {
        let term = variable("TERM").unwrap_or_default();
        let program = variable("TERM_PROGRAM").unwrap_or_default();
        // A multiplexer keeps the variables of the terminal it was started
        // in, and passes on neither a notification nor, unless it is set
        // up to, the focus. It does pass on the bell.
        let multiplexed = ["screen", "tmux"].iter().any(|of| term.starts_with(of))
            || variable("TMUX").is_some()
            || variable("STY").is_some();
        let notifies = !multiplexed
            && (["iTerm.app", "WezTerm", "ghostty"].contains(&program.as_str())
                || ["xterm-kitty", "xterm-ghostty"].contains(&term.as_str())
                || term.starts_with("foot"));
        let tells_focus = notifies
            || (!multiplexed
                && (program == "vscode"
                    || term.starts_with("alacritty")
                    || variable("WT_SESSION").is_some()
                    || variable("VTE_VERSION").is_some()));
        Self {
            notifies,
            tells_focus,
            // The console of Linux has no title, and no other codes of
            // this kind either.
            titled: term != "linux",
        }
    }
}

/// How this terminal is written to about one chat.
#[derive(Debug, Clone)]
pub(super) struct Calling {
    abilities: Abilities,
    /// The chat's folder, by its last name.
    folder: Option<String>,
}

impl Calling {
    /// For the terminal the program runs in, and a chat in `workspace`.
    pub(super) fn here(workspace: Option<&Path>) -> Self {
        Self::of(|name| std::env::var(name).ok(), workspace)
    }

    fn of(variable: impl Fn(&str) -> Option<String>, workspace: Option<&Path>) -> Self {
        let folder = workspace
            .and_then(Path::file_name)
            .map(|name| {
                let name = only_visible(&name.to_string_lossy());
                truncate(name.trim(), NAME_WIDTH).to_string()
            })
            .filter(|name| !name.is_empty());
        Self {
            abilities: Abilities::of(variable),
            folder,
        }
    }

    /// Whether the person is at the window when the chat opens. A terminal
    /// that says when the focus changes is one whose silence means that
    /// they still are.
    pub(super) const fn presence(&self) -> Presence {
        if self.abilities.tells_focus {
            Presence::Here
        } else {
            Presence::Unknown
        }
    }

    /// Whether the terminal has a title to keep and to set.
    pub(super) const fn is_titled(&self) -> bool {
        self.abilities.titled
    }

    /// What tells the person about `about`.
    pub(super) fn call(&self, about: About) -> String {
        if !self.abilities.notifies {
            return "\x07".to_string();
        }
        let what = match about {
            About::Question => "your answer is needed",
            About::Finished => "finished",
            About::Failed => "it failed",
        };
        // The first words must not be a number: some terminals read those
        // as another command of the same code.
        match &self.folder {
            Some(folder) => format!("\x1b]9;acton-ai in {folder}: {what}\x1b\\"),
            None => format!("\x1b]9;acton-ai: {what}\x1b\\"),
        }
    }

    /// The title for a chat that stands so. Empty for a terminal that has
    /// none.
    pub(super) fn title(&self, standing: Standing) -> String {
        if !self.abilities.titled {
            return String::new();
        }
        let mark = match standing {
            Standing::Quiet => "",
            Standing::Working => "… ",
            Standing::NeedsAnswer => "? ",
            Standing::Finished => "✓ ",
            Standing::Failed => "✗ ",
        };
        match &self.folder {
            Some(folder) => format!("\x1b]2;{mark}{folder} · acton-ai\x1b\\"),
            None => format!("\x1b]2;{mark}acton-ai\x1b\\"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn calling(variables: &[(&str, &str)], workspace: &str) -> Calling {
        Calling::of(
            |name| {
                let set = variables.iter().find(|(known, _)| *known == name);
                set.map(|(_, value)| (*value).to_string())
            },
            Some(Path::new(workspace)),
        )
    }

    #[test]
    fn a_terminal_that_can_notify_is_asked_to_and_another_rings() {
        for variables in [
            &[("TERM", "xterm-256color"), ("TERM_PROGRAM", "iTerm.app")][..],
            &[("TERM", "xterm-kitty")],
            &[("TERM", "xterm-ghostty")],
            &[("TERM", "foot-extra")],
        ] {
            let calling = calling(variables, "/work/stats");
            assert_eq!(
                calling.call(About::Question),
                "\x1b]9;acton-ai in stats: your answer is needed\x1b\\",
                "{variables:?}"
            );
            assert_eq!(calling.presence(), Presence::Here);
        }
        for variables in [
            &[("TERM", "xterm-256color")][..],
            &[],
            &[("TERM", "tmux-256color"), ("TERM_PROGRAM", "iTerm.app")],
            &[
                ("TERM", "xterm-kitty"),
                ("TMUX", "/tmp/tmux-1000/default,1,0"),
            ],
        ] {
            let calling = calling(variables, "/work/stats");
            assert_eq!(calling.call(About::Finished), "\x07", "{variables:?}");
            assert_eq!(calling.presence(), Presence::Unknown, "{variables:?}");
        }
    }

    #[test]
    fn a_terminal_that_only_tells_the_focus_rings_too() {
        for variable in [
            ("WT_SESSION", "1"),
            ("VTE_VERSION", "7600"),
            ("TERM_PROGRAM", "vscode"),
            ("TERM", "alacritty"),
        ] {
            let calling = calling(&[variable], "/work/stats");
            assert_eq!(calling.presence(), Presence::Here, "{variable:?}");
            assert_eq!(calling.call(About::Failed), "\x07", "{variable:?}");
        }
    }

    #[test]
    fn the_title_says_how_the_chat_stands() {
        let calling = calling(&[("TERM", "xterm-256color")], "/work/stats");
        for (standing, title) in [
            (Standing::Quiet, "stats · acton-ai"),
            (Standing::Working, "… stats · acton-ai"),
            (Standing::NeedsAnswer, "? stats · acton-ai"),
            (Standing::Finished, "✓ stats · acton-ai"),
            (Standing::Failed, "✗ stats · acton-ai"),
        ] {
            assert_eq!(
                calling.title(standing),
                format!("\x1b]2;{title}\x1b\\"),
                "{standing:?}"
            );
        }
    }

    #[test]
    fn a_folder_cannot_put_codes_of_its_own_in() {
        // On Windows a backslash ends the name of a folder.
        let ends = if cfg!(windows) { ']' } else { '\\' };
        let folder = format!("/work/a\x1b{ends}\x07b\u{202E}c");
        let calling = calling(&[("TERM", "xterm-kitty")], &folder);
        assert_eq!(
            calling.title(Standing::Quiet),
            format!("\x1b]2;a{ends}bc · acton-ai\x1b\\")
        );
        assert_eq!(
            calling.call(About::Finished),
            format!("\x1b]9;acton-ai in a{ends}bc: finished\x1b\\")
        );
    }

    #[test]
    fn the_console_of_linux_has_no_title() {
        let calling = calling(&[("TERM", "linux")], "/work/stats");
        assert_eq!(calling.title(Standing::Working), "");
        assert_eq!(calling.call(About::Question), "\x07");
    }
}
