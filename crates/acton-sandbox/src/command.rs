//! A started command that ends together with everything it started.

use std::io;
use std::process::ExitStatus;

use tokio::io::AsyncReadExt;
use tokio::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command};

/// A started command, stopped when this value is dropped before
/// [`finish`](Self::finish).
///
/// Dropping is how a caller stops waiting: a time limit elapses, or the turn
/// the command belongs to is stopped. Killing only the command itself would
/// leave behind what it started, so the drop stops all of it. It never
/// waits, which makes it safe inside an actor.
///
/// What counts as started by the command:
///
/// - On Unix, its process group when it leads one, which holds its children
///   and what it put in the background. On Linux also its descendants in
///   groups of their own, as `timeout 60 make` makes one. A process that
///   started its own group and whose parent is gone, as a daemon arranges,
///   is out of reach.
/// - On Windows, the job object it is put in right after it starts. No console
///   window opens for the command there, also when this program has none.
///
/// A command that finished keeps what it left running in the background: a
/// development server started with `&` is there to be used.
#[derive(Debug)]
pub struct RunningCommand {
    /// What to stop, until the command has been waited for.
    entry: Option<running::Entry>,
    child: Child,
}

impl RunningCommand {
    /// Starts `command` in a process group of its own.
    ///
    /// The group separates it from the terminal, so Ctrl+C there no longer
    /// reaches the command by itself. A host that ends on a signal has to
    /// call [`stop_all`] first.
    ///
    /// # Errors
    ///
    /// Returns the error of starting the process, or
    /// [`io::ErrorKind::Interrupted`] after [`stop_all`].
    pub fn spawn(command: &mut Command) -> io::Result<Self> {
        #[cfg(unix)]
        command.process_group(0);
        Self::spawn_in_callers_group(command)
    }

    /// Starts `command` in the group of the calling process.
    ///
    /// For a host that is itself stopped as a group, such as the child side
    /// of a sandbox: stopping the host then stops the command as well.
    ///
    /// # Errors
    ///
    /// Returns the error of starting the process, or
    /// [`io::ErrorKind::Interrupted`] after [`stop_all`].
    pub fn spawn_in_callers_group(command: &mut Command) -> io::Result<Self> {
        let (child, entry) = running::start(command.kill_on_drop(true))?;
        Ok(Self { entry, child })
    }

    /// Takes the command's standard input, if it was piped and not taken.
    pub fn take_stdin(&mut self) -> Option<ChildStdin> {
        self.child.stdin.take()
    }

    /// Takes the command's standard output, if it was piped and not taken,
    /// to read it while the command runs. [`read_output`](Self::read_output)
    /// then finds nothing there.
    pub fn take_stdout(&mut self) -> Option<ChildStdout> {
        self.child.stdout.take()
    }

    /// Takes the command's standard error, as
    /// [`take_stdout`](Self::take_stdout) takes its output.
    pub fn take_stderr(&mut self) -> Option<ChildStderr> {
        self.child.stderr.take()
    }

    /// Reads standard output and standard error until both are closed.
    ///
    /// A stream that was not piped, or was read before, yields nothing. A
    /// background process that kept a stream open keeps this waiting.
    ///
    /// # Errors
    ///
    /// Returns the first error of reading either stream.
    pub async fn read_output(&mut self) -> io::Result<(Vec<u8>, Vec<u8>)> {
        let stdout = self.child.stdout.take();
        let stderr = self.child.stderr.take();
        // Together, because a command that fills one pipe while the other is
        // being read would never get to close either.
        tokio::try_join!(read_to_end(stdout), read_to_end(stderr))
    }

    /// Waits for the command to end, and leaves alone what it still has
    /// running in the background.
    ///
    /// Call it after [`read_output`](Self::read_output): a command waiting
    /// for its output to be read does not end.
    ///
    /// # Errors
    ///
    /// Returns the error of waiting for the process.
    pub async fn finish(mut self) -> io::Result<ExitStatus> {
        let status = self.child.wait().await?;
        // The process id is free for reuse from here on. Nothing is awaited
        // between the wait and this, so no drop can come in between, and
        // `stop_all` would have to within a few instructions.
        if let Some(entry) = self.entry.take() {
            running::release(entry);
        }
        Ok(status)
    }

    /// Waits for a command that failed to end, and stops what it still has
    /// running in the background.
    ///
    /// # Errors
    ///
    /// Returns the error of waiting for the process.
    pub async fn finish_and_stop(mut self) -> io::Result<ExitStatus> {
        // Dropped right after the wait. A process group keeps the id of its
        // leader taken for as long as it has a member, so the id still
        // names the command's own group if there is anything left in it.
        self.child.wait().await
    }
}

impl Drop for RunningCommand {
    fn drop(&mut self) {
        if let Some(entry) = self.entry.take() {
            running::stop(entry);
        }
    }
}

/// Stops every [`RunningCommand`] of this process with everything it started,
/// and lets no new one start.
///
/// For a program that is about to exit. Its commands belong to tasks on other
/// threads, and exiting does not wait for those to drop them. What finished
/// commands left running in the background is not touched. This waits for
/// commands that are being started or stopped at the moment, nothing else.
pub fn stop_all() {
    running::close();
}

/// The commands this process is waiting for.
///
/// State shared by the whole process, outside any actor, is an exception
/// here and not a pattern to copy. The list has to be there when the program
/// exits, and by then no actor is sure to run again.
///
/// Each function holds the lock until it is done. The program may exit as
/// soon as [`close`] returns, and by then a command must neither be starting
/// unseen nor be halfway through being stopped on another thread.
mod running {
    use super::tree::Tree;
    use std::collections::BTreeMap;
    use std::io;
    use std::sync::{Mutex, MutexGuard, PoisonError};
    use tokio::process::{Child, Command};

    /// `CREATE_NO_WINDOW`: the command gets a console, and no window for it.
    #[cfg(windows)]
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    #[derive(Debug)]
    pub(super) struct Entry(u64);

    struct Running {
        trees: BTreeMap<u64, Tree>,
        added: u64,
        closed: bool,
    }

    static RUNNING: Mutex<Running> = Mutex::new(Running {
        trees: BTreeMap::new(),
        added: 0,
        closed: false,
    });

    fn running() -> MutexGuard<'static, Running> {
        RUNNING.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Starts a command and enters it, unless the program is ending.
    pub(super) fn start(command: &mut Command) -> io::Result<(Child, Option<Entry>)> {
        let mut running = running();
        if running.closed {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "the program is ending",
            ));
        }
        // What a command says goes to its caller. Windows would give it a
        // console window as well when this program has none.
        #[cfg(windows)]
        command.creation_flags(CREATE_NO_WINDOW);
        let child = command.spawn()?;
        let entry = Tree::of(&child).map(|tree| {
            running.added += 1;
            let id = running.added;
            running.trees.insert(id, tree);
            Entry(id)
        });
        Ok((child, entry))
    }

    /// Stops a command, unless [`close`] did.
    pub(super) fn stop(entry: Entry) {
        let mut running = running();
        if let Some(tree) = running.trees.remove(&entry.0) {
            tree.stop();
        }
    }

    /// Lets go of a command that has ended.
    pub(super) fn release(entry: Entry) {
        let mut running = running();
        if let Some(tree) = running.trees.remove(&entry.0) {
            tree.release();
        }
    }

    pub(super) fn close() {
        let mut running = running();
        running.closed = true;
        for tree in std::mem::take(&mut running.trees).into_values() {
            tree.stop();
        }
    }
}

async fn read_to_end(stream: Option<impl tokio::io::AsyncRead + Unpin>) -> io::Result<Vec<u8>> {
    let mut read = Vec::new();
    if let Some(mut stream) = stream {
        stream.read_to_end(&mut read).await?;
    }
    Ok(read)
}

#[cfg(unix)]
mod tree {
    use nix::errno::Errno;
    use nix::sys::signal::{kill, killpg, Signal};
    use nix::unistd::{getpgid, Pid};
    use tokio::process::Child;

    /// The command's process id, usable until the command is waited for.
    #[derive(Debug)]
    pub(super) struct Tree {
        root: Pid,
        leads_group: bool,
    }

    impl Tree {
        pub(super) fn of(child: &Child) -> Option<Self> {
            let root = Pid::from_raw(i32::try_from(child.id()?).ok()?);
            Some(Self {
                root,
                leads_group: leads_group(root),
            })
        }

        pub(super) fn release(self) {}

        pub(super) fn stop(self) {
            // Listed first: a process whose parent is gone can no longer be
            // found from here.
            let descendants = descendants(self.root);
            end(self.root, self.leads_group);
            for pid in descendants {
                end(pid, leads_group(pid));
            }
        }
    }

    fn leads_group(pid: Pid) -> bool {
        getpgid(Some(pid)) == Ok(pid)
    }

    fn end(pid: Pid, leads_group: bool) {
        let ended = if leads_group {
            killpg(pid, Signal::SIGKILL)
        } else {
            kill(pid, Signal::SIGKILL)
        };
        match ended {
            // Gone already, which is what was wanted.
            Ok(()) | Err(Errno::ESRCH) => {}
            Err(error) => tracing::warn!(
                target: "acton_sandbox",
                %pid,
                %error,
                "could not stop a process the command started",
            ),
        }
    }

    /// Every process below `root`, from the kernel's own lists. Empty where
    /// the kernel keeps none, which leaves the process group.
    #[cfg(target_os = "linux")]
    fn descendants(root: Pid) -> Vec<Pid> {
        let mut found = children(root);
        let mut next = 0;
        while let Some(&pid) = found.get(next) {
            for child in children(pid) {
                if !found.contains(&child) {
                    found.push(child);
                }
            }
            next += 1;
        }
        found
    }

    #[cfg(not(target_os = "linux"))]
    fn descendants(_root: Pid) -> Vec<Pid> {
        Vec::new()
    }

    #[cfg(target_os = "linux")]
    fn children(pid: Pid) -> Vec<Pid> {
        let Ok(threads) = std::fs::read_dir(format!("/proc/{pid}/task")) else {
            return Vec::new();
        };
        threads
            .flatten()
            .filter_map(|thread| std::fs::read_to_string(thread.path().join("children")).ok())
            .flat_map(|list| parse_children(&list))
            .collect()
    }

    #[cfg(target_os = "linux")]
    fn parse_children(list: &str) -> Vec<Pid> {
        list.split_whitespace()
            .filter_map(|pid| pid.parse().ok())
            .map(Pid::from_raw)
            .collect()
    }

    #[cfg(all(test, target_os = "linux"))]
    mod tests {
        use super::*;

        #[test]
        fn a_list_of_children_is_read_and_anything_else_is_skipped() {
            assert_eq!(
                parse_children("12 345 \n"),
                vec![Pid::from_raw(12), Pid::from_raw(345)]
            );
            assert!(parse_children("").is_empty());
            assert!(parse_children("x").is_empty());
        }
    }
}

#[cfg(windows)]
mod tree {
    use tokio::process::Child;
    use win32job::{ExtendedLimitInfo, Job};

    /// A job object that ends its processes when its last handle closes,
    /// which also covers a host that is killed.
    #[derive(Debug)]
    pub(super) struct Tree(Job);

    impl Tree {
        pub(super) fn of(child: &Child) -> Option<Self> {
            let process = child.raw_handle()?;
            let mut limits = ExtendedLimitInfo::new();
            limits.limit_kill_on_job_close();
            let job = Job::create_with_limit_info(&limits).and_then(|job| {
                job.assign_process(process as isize)?;
                Ok(job)
            });
            match job {
                Ok(job) => Some(Self(job)),
                Err(error) => {
                    tracing::warn!(
                        target: "acton_sandbox",
                        %error,
                        "no job object: stopping this command will not stop what it starts",
                    );
                    None
                }
            }
        }

        /// Lets what is still running outlive the job.
        pub(super) fn release(self) {
            if let Err(error) = self.0.set_extended_limit_info(&ExtendedLimitInfo::new()) {
                tracing::warn!(
                    target: "acton_sandbox",
                    %error,
                    "what the command left running ends with it",
                );
            }
        }

        /// Closes the job, and so ends everything in it.
        pub(super) fn stop(self) {}
    }
}

#[cfg(not(any(unix, windows)))]
mod tree {
    use tokio::process::Child;

    /// Nothing to stop a tree with here. The command itself ends with its
    /// handle.
    #[derive(Debug)]
    pub(super) struct Tree;

    impl Tree {
        pub(super) fn of(_child: &Child) -> Option<Self> {
            None
        }
        pub(super) fn release(self) {}
        pub(super) fn stop(self) {}
    }
}

// The Unix side is covered with real shells in acton-ai's
// `tests/stopped_commands.rs`.
#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use std::path::Path;
    use std::process::Stdio;
    use std::time::Duration;

    /// A directory with `outer.bat`, which starts `inner.bat`, which leaves
    /// a file named `late` after two seconds.
    fn scripts(outer: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("a directory");
        let inner = "@echo x>started\r\n@ping -n 3 127.0.0.1 >nul\r\n@echo x>late\r\n";
        std::fs::write(dir.path().join("inner.bat"), inner).expect("a script");
        std::fs::write(dir.path().join("outer.bat"), outer).expect("a script");
        dir
    }

    fn start(dir: &Path) -> RunningCommand {
        let mut command = Command::new("cmd");
        command
            .args(["/C", "outer.bat"])
            .current_dir(dir)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        RunningCommand::spawn(&mut command).expect("it starts")
    }

    async fn appears(path: &Path) -> bool {
        for _ in 0..100 {
            if path.exists() {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        false
    }

    #[tokio::test]
    async fn a_dropped_command_ends_with_its_child() {
        let dir = scripts("@cmd /C inner.bat\r\n");
        let running = start(dir.path());
        assert!(appears(&dir.path().join("started")).await);
        drop(running);
        assert!(!appears(&dir.path().join("late")).await);
    }

    #[tokio::test]
    async fn a_finished_command_keeps_what_it_left_running() {
        let dir = scripts("@start /B cmd /C inner.bat\r\n");
        let status = start(dir.path()).finish().await.expect("it ends");
        assert!(status.success());
        assert!(appears(&dir.path().join("late")).await);
    }
}
