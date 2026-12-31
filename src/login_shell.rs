//! The `PATH` a person has in their terminal, for an app that was not
//! started from one.
//!
//! A program started from the Finder, the Dock or a Linux menu gets the
//! `PATH` of the desktop. On macOS that holds the system's own folders and
//! nothing else, so a command the person uses every day, such as `cargo`,
//! `npx` or anything from Homebrew, is not found: not by the tools, not for an
//! MCP server and not for a command of their own. The folders are named in the
//! start files of their shell, and only the shell can say what comes out of
//! those.
//!
//! [`path`] starts that shell as a terminal would and asks it. Nothing here
//! does so by itself, and nothing here changes this process. An application
//! that wants the answer sets it for itself, once, where its `main` begins and
//! before it has a second thread:
//!
//! ```no_run
//! use acton_ai::login_shell;
//!
//! fn main() -> std::io::Result<()> {
//!     if login_shell::is_wanted() {
//!         let asking = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
//!         if let Ok(path) = asking.block_on(login_shell::path(login_shell::WITHIN)) {
//!             std::env::set_var("PATH", path); // unsafe from edition 2024 on
//!         }
//!     }
//!     // Then the runtime, the engine and the window.
//!     Ok(())
//! }
//! ```
//!
//! # What can go wrong
//!
//! Start files are programs. They can print, wait for something that never
//! comes, or leave something running. What they print is passed over, the wait
//! has a limit, and the shell is stopped with what it started. An error means
//! that the `PATH` stays as it was.
//!
//! Only the `PATH` is read. The start files can hold keys as well, and those
//! are not for a program that was not given them.

use std::ffi::{OsStr, OsString};
use std::io::IsTerminal as _;
use std::time::Duration;

/// How long [`path`] is worth waiting for. Most shells need a tenth of it.
pub const WITHIN: Duration = Duration::from_secs(3);

/// Why there is no `PATH` from the login shell.
#[derive(Debug)]
#[non_exhaustive]
pub enum NoPath {
    /// This system has no login shell. A program on Windows has the person's
    /// `PATH` however it is started.
    NoShell,
    /// The shell could not be started.
    NotStarted(std::io::Error),
    /// The shell had not answered in this time, and was stopped.
    TookTooLong(Duration),
    /// The shell ended without an answer.
    NoAnswer,
}

impl std::fmt::Display for NoPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoShell => write!(f, "this system has no login shell"),
            Self::NotStarted(error) => write!(f, "the login shell did not start: {error}"),
            Self::TookTooLong(within) => write!(
                f,
                "the login shell did not say its PATH within {} seconds",
                within.as_secs_f32()
            ),
            Self::NoAnswer => write!(f, "the login shell ended without saying its PATH"),
        }
    }
}

impl std::error::Error for NoPath {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::NotStarted(error) => Some(error),
            Self::NoShell | Self::TookTooLong(_) | Self::NoAnswer => None,
        }
    }
}

/// Whether this process may lack the `PATH` of the person's terminal: it was
/// not started from one, on a system where that makes a difference.
///
/// A program that a terminal started has the terminal as its input, its output
/// or its errors, unless all three were sent elsewhere.
#[must_use]
pub fn is_wanted() -> bool {
    cfg!(unix)
        && !std::io::stdin().is_terminal()
        && !std::io::stdout().is_terminal()
        && !std::io::stderr().is_terminal()
}

/// Asks the person's login shell for its `PATH`, for at most `within`.
///
/// The answer has the folders of the shell in the shell's order, and after them
/// those that only this process has.
///
/// # Errors
///
/// Says why there is no answer. The `PATH` this process has is then the best
/// there is.
pub async fn path(within: Duration) -> Result<OsString, NoPath> {
    #[cfg(unix)]
    {
        let theirs = asking::ask(&mut asking::login_shell(), within).await?;
        let ours = std::env::var_os("PATH").unwrap_or_default();
        Ok(joined(&theirs, &ours))
    }
    #[cfg(not(unix))]
    {
        let _ = within;
        Err(NoPath::NoShell)
    }
}

/// The folders of `first`, then those of `second` it does not have.
#[cfg_attr(not(unix), allow(dead_code))]
fn joined(first: &OsStr, second: &OsStr) -> OsString {
    let mut folders = Vec::new();
    for folder in std::env::split_paths(first).chain(std::env::split_paths(second)) {
        // An empty entry means the folder a program happens to be in.
        if !folder.as_os_str().is_empty() && !folders.contains(&folder) {
            folders.push(folder);
        }
    }
    // It fails for a folder with a `:` in its name, and none came apart into
    // one that has it.
    std::env::join_paths(folders).unwrap_or_else(|_| first.to_owned())
}

#[cfg(unix)]
mod asking {
    use super::NoPath;

    use std::ffi::{OsStr, OsString};
    use std::os::unix::ffi::OsStringExt as _;
    use std::path::Path;
    use std::process::Stdio;
    use std::time::Duration;

    use acton_sandbox::RunningCommand;
    use tokio::io::AsyncReadExt as _;
    use tokio::process::Command;

    /// What the shell runs. Shells differ in how they write a list of folders,
    /// and what they hand to a program is the same in all of them, so `sh`
    /// prints it. Every shell reads these quotes alike.
    const SAY: &str = r#"/bin/sh -c 'printf "acton-ai:PATH:\001%s\001" "$PATH"'"#;

    /// What stands before the answer, which start files may print things
    /// ahead of.
    const BEFORE: &[u8] = b"acton-ai:PATH:\x01";

    /// What stands after it.
    const AFTER: u8 = 1;

    /// The most that is read. Start files that print more than this do not
    /// end.
    const MOST: usize = 1024 * 1024;

    /// The person's shell, told to read what it reads for a terminal and then
    /// to say its `PATH`.
    pub(super) fn login_shell() -> Command {
        let shell = std::env::var_os("SHELL")
            .filter(|shell| !shell.is_empty())
            .or_else(named_for_the_person)
            .unwrap_or_else(|| "/bin/sh".into());
        let mut command = Command::new(&shell);
        command.args(options(&shell)).arg(SAY);
        command
    }

    /// The shell in the system's list of people. A desktop need not say it.
    fn named_for_the_person() -> Option<OsString> {
        let person = nix::unistd::User::from_uid(nix::unistd::getuid()).ok()??;
        Some(person.shell.into_os_string()).filter(|shell| !shell.is_empty())
    }

    /// Login and interactive, because people name folders in the files of
    /// either.
    fn options(shell: &OsStr) -> &'static [&'static str] {
        match Path::new(shell).file_name().and_then(OsStr::to_str) {
            // These take `-l` only when nothing else is asked of them.
            Some("csh" | "tcsh") => &["-i", "-c"],
            _ => &["-l", "-i", "-c"],
        }
    }

    /// Runs `shell` and reads its answer. The shell and what it started are
    /// stopped when this returns.
    pub(super) async fn ask(shell: &mut Command, within: Duration) -> Result<OsString, NoPath> {
        shell
            // Nothing is there to draw on, and nobody to answer a question.
            .env("TERM", "dumb")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut running = RunningCommand::spawn(shell).map_err(NoPath::NotStarted)?;
        let mut printed = running.take_stdout().ok_or(NoPath::NoAnswer)?;
        let reading = async {
            let mut read = Vec::new();
            // Up to the answer and not to the end: what the start files left
            // running can keep the output open.
            loop {
                if let Some(path) = answer(&read) {
                    return Ok(path);
                }
                let more = printed.read_buf(&mut read).await;
                if !matches!(more, Ok(more) if more > 0) || read.len() > MOST {
                    return answer(&read).ok_or(NoPath::NoAnswer);
                }
            }
        };
        tokio::time::timeout(within, reading)
            .await
            .unwrap_or(Err(NoPath::TookTooLong(within)))
    }

    /// The `PATH` in what the shell printed, once all of it is there.
    fn answer(printed: &[u8]) -> Option<OsString> {
        let start = printed
            .windows(BEFORE.len())
            .rposition(|part| part == BEFORE)?
            + BEFORE.len();
        let length = printed[start..].iter().position(|byte| *byte == AFTER)?;
        let path = &printed[start..start + length];
        (!path.is_empty()).then(|| OsString::from_vec(path.to_vec()))
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::time::Instant;

        /// Long enough for any machine.
        const PATIENCE: Duration = Duration::from_secs(60);

        /// A shell whose start files do `start`. It then does what it is
        /// asked, as every shell does.
        fn shell_that(start: &str) -> Command {
            let mut shell = Command::new("/bin/sh");
            shell
                .arg("-c")
                .arg(format!("{start}\neval \"$1\""))
                .arg("sh")
                .arg(SAY);
            shell
        }

        #[tokio::test]
        async fn the_folders_the_start_files_name_are_in_the_answer() {
            let mut shell = shell_that("PATH=/opt/homebrew/bin:$PATH; export PATH");
            let path = ask(&mut shell, PATIENCE).await.expect("an answer");
            let first = std::env::split_paths(&path).next();
            assert_eq!(first.as_deref(), Some(Path::new("/opt/homebrew/bin")));
        }

        #[tokio::test]
        async fn what_the_start_files_print_is_passed_over() {
            let mut shell = shell_that("echo Welcome; echo PATH=/wrong; PATH=/right; export PATH");
            let path = ask(&mut shell, PATIENCE).await.expect("an answer");
            assert_eq!(path, "/right");
        }

        #[tokio::test]
        async fn something_left_running_does_not_hold_up_the_answer() {
            let mut shell = shell_that("sleep 600 &");
            let began = Instant::now();
            assert!(ask(&mut shell, PATIENCE).await.is_ok());
            assert!(began.elapsed() < PATIENCE);
        }

        #[tokio::test]
        async fn start_files_that_never_end_are_stopped() {
            let folder = tempfile::tempdir().expect("a folder");
            let late = folder.path().join("late");
            let start = format!("sleep 2; echo x > '{}'", late.display());
            let limit = Duration::from_millis(200);

            let refused = ask(&mut shell_that(&start), limit).await;

            assert!(
                matches!(refused, Err(NoPath::TookTooLong(_))),
                "{refused:?}"
            );
            tokio::time::sleep(Duration::from_secs(3)).await;
            assert!(!late.exists(), "the shell went on");
        }

        #[tokio::test]
        async fn a_shell_that_ends_early_or_is_not_there_gives_no_path() {
            let refused = ask(&mut shell_that("exit 0"), PATIENCE).await;
            assert!(matches!(refused, Err(NoPath::NoAnswer)), "{refused:?}");

            let refused = ask(&mut Command::new("/no/such/shell"), PATIENCE).await;
            assert!(matches!(refused, Err(NoPath::NotStarted(_))), "{refused:?}");
        }

        /// The shells people have, with a start file each of them reads.
        #[tokio::test]
        async fn real_shells_read_their_start_files() {
            let home = tempfile::tempdir().expect("a home");
            let config = home.path().join(".config/fish");
            std::fs::create_dir_all(&config).expect("a folder");
            let line = "echo hello; export PATH=/from/start/file:$PATH\n";
            for file in [".bash_profile", ".zshrc", ".config/fish/config.fish"] {
                std::fs::write(home.path().join(file), line).expect("a start file");
            }
            for name in ["bash", "zsh", "fish"] {
                let found = ["/bin", "/usr/bin", "/opt/homebrew/bin", "/usr/local/bin"]
                    .map(|folder| Path::new(folder).join(name))
                    .into_iter()
                    .find(|shell| shell.exists());
                let Some(shell) = found else { continue };
                let mut command = Command::new(&shell);
                command
                    .args(options(shell.as_os_str()))
                    .arg(SAY)
                    .env("HOME", home.path())
                    .env_remove("ZDOTDIR")
                    .env_remove("XDG_CONFIG_HOME");
                let path = ask(&mut command, PATIENCE)
                    .await
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                assert!(
                    std::env::split_paths(&path).any(|at| at == Path::new("/from/start/file")),
                    "{name}: {path:?}"
                );
            }
        }

        #[test]
        fn an_answer_that_is_not_whole_yet_is_none() {
            assert_eq!(answer(b"hello acton-ai:PATH:\x01/usr/b"), None);
            assert_eq!(answer(b"acton-ai:PATH:\x01\x01"), None);
            assert_eq!(
                answer(b"hello acton-ai:PATH:\x01/usr/bin\x01 bye"),
                Some("/usr/bin".into())
            );
        }

        #[test]
        fn a_shell_that_takes_no_login_option_is_not_given_it() {
            assert_eq!(options(OsStr::new("/bin/tcsh")), ["-i", "-c"]);
            assert_eq!(options(OsStr::new("/bin/zsh")), ["-l", "-i", "-c"]);
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn the_shells_folders_come_first_and_none_is_lost_or_named_twice() {
        let path = joined(
            OsStr::new("/opt/homebrew/bin:/usr/bin"),
            OsStr::new("/usr/bin::/app/bin"),
        );
        assert_eq!(path, "/opt/homebrew/bin:/usr/bin:/app/bin");
    }
}
