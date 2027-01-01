//! Running git so that nothing an agent wrote decides what runs.
//!
//! An agent can change every file in its worktree. Git's settings can name
//! programs, by a path in the project too, and git's own `.git` file says
//! where those settings are. So no step here reads the `.git` file of a
//! worktree: each names the git folder and the work tree itself. And each
//! goes by settings of ours laid over the person's:
//!
//! | Setting | What the steps do |
//! | --- | --- |
//! | hooks | none runs |
//! | `core.fsmonitor` | off |
//! | `filter.*` | Git LFS runs. Any other is off, and a folder that uses one gets no worktree |
//! | Git LFS's own server | never asked. A file whose content isn't on this machine stays the pointer it is |
//! | `merge.*.driver` | git's own three-way merge runs in its place |
//! | `diff.external`, `diff.*.command`, `diff.*.textconv` | never asked for |
//! | `commit.gpgSign` | commits are made without a signature |
//! | `submodule.recurse` | off |
//! | `gc.auto`, `maintenance.auto` | off |
//!
//! No step opens a connection, an editor, a pager or a question.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use tokio::io::AsyncWriteExt as _;
use tokio::process::Command;

/// How long one git command may take. Checking out a large repository takes
/// its time.
const LONGEST: Duration = Duration::from_secs(15 * 60);

/// A git command did not do what it was asked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct GitFailed {
    /// The command, such as `read-tree`.
    pub(super) command: String,
    /// What git said, or why it was not heard.
    pub(super) why: String,
}

impl std::fmt::Display for GitFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "git {} failed: {}", self.command, self.why)
    }
}

/// A checkout: a folder of files, and where git keeps what belongs to it.
#[derive(Clone, Debug)]
pub(super) struct Checkout {
    /// The top folder of its files.
    pub(super) top: PathBuf,
    /// Its own git folder, which has its index and its `HEAD`.
    pub(super) own: PathBuf,
    /// The git folder it shares with the other checkouts of the repository.
    pub(super) shared: PathBuf,
    laid_over: Vec<(String, String)>,
    /// Filters the repository's settings name that are not run.
    pub(super) not_run: Vec<Filter>,
}

/// A filter that git's settings name and that no step runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Filter {
    pub(super) name: String,
    pub(super) command: String,
}

impl Checkout {
    /// The checkout that `folder` of the person's is in, and the way from
    /// its top to the folder. `None` when git finds none.
    ///
    /// `empty` is an empty folder that stays so.
    pub(super) async fn around(
        folder: &Path,
        empty: &Path,
    ) -> Result<Option<(Self, PathBuf)>, GitFailed> {
        let asked = [
            "rev-parse",
            "--path-format=absolute",
            "--show-toplevel",
            "--absolute-git-dir",
            "--git-common-dir",
        ];
        let mut git = plain(folder);
        git.args(asked);
        let said = finish(git, "rev-parse", Input::None).await?;
        if said.code != Some(0) {
            return Ok(None);
        }
        let mut lines = said.out.split(|byte| *byte == b'\n').map(path_of);
        let (Some(top), Some(own), Some(shared)) = (lines.next(), lines.next(), lines.next())
        else {
            return Ok(None);
        };
        // On Windows without the `\\?\` that git has no use for.
        let really = |path: PathBuf| dunce::canonicalize(&path).unwrap_or(path);
        let (top, folder) = (really(top), really(folder.to_path_buf()));
        let Ok(inside) = folder.strip_prefix(&top).map(Path::to_path_buf) else {
            return Ok(None);
        };
        let checkout = Self::known(top, really(own), really(shared), empty).await?;
        Ok(Some((checkout, inside)))
    }

    /// The checkout with its files in `top`, of the same repository.
    pub(super) fn beside(&self, top: PathBuf, own: PathBuf) -> Self {
        Self {
            top,
            own,
            ..self.clone()
        }
    }

    async fn known(
        top: PathBuf,
        own: PathBuf,
        shared: PathBuf,
        empty: &Path,
    ) -> Result<Self, GitFailed> {
        let mut checkout = Self {
            top,
            own,
            shared,
            laid_over: Vec::new(),
            not_run: Vec::new(),
        };
        let settings = checkout.git(["config", "-z", "--list"]).read().await?;
        let settings = String::from_utf8_lossy(&settings).into_owned();
        let settings = settings.split('\0').filter_map(|setting| {
            let (key, value) = setting.split_once('\n').unwrap_or((setting, "true"));
            (!key.is_empty()).then_some((key, value))
        });
        let (laid_over, not_run) = lay_over(settings, &checkout, empty);
        checkout.laid_over = laid_over;
        checkout.not_run = not_run;
        Ok(checkout)
    }

    /// A git command over this checkout, with its own index.
    pub(super) fn git<A: AsRef<OsStr>>(&self, asked: impl IntoIterator<Item = A>) -> Call {
        let mut git = plain(&self.top);
        git.env("GIT_DIR", &self.own)
            .env("GIT_COMMON_DIR", &self.shared)
            .env("GIT_WORK_TREE", &self.top)
            .env("GIT_CONFIG_COUNT", self.laid_over.len().to_string());
        for (at, (key, value)) in self.laid_over.iter().enumerate() {
            git.env(format!("GIT_CONFIG_KEY_{at}"), key)
                .env(format!("GIT_CONFIG_VALUE_{at}"), value);
        }
        let mut name = String::new();
        for word in asked {
            if name.is_empty() {
                name = word.as_ref().to_string_lossy().into_owned();
            }
            git.arg(word);
        }
        Call {
            git,
            name,
            input: Input::None,
        }
    }
}

/// A git command that is about to run.
pub(super) struct Call {
    git: Command,
    name: String,
    input: Input,
}

/// What a git command finds at its standard input.
enum Input {
    None,
    Text(Vec<u8>),
    /// A file that it has open for as long as it runs, and doesn't read.
    Held(Stdio),
}

/// What a git command that ran to its end left.
pub(super) struct Said {
    pub(super) code: Option<i32>,
    pub(super) out: Vec<u8>,
    why: String,
}

impl Call {
    pub(super) fn arg(mut self, word: impl AsRef<OsStr>) -> Self {
        self.git.arg(word);
        self
    }

    pub(super) fn args<A: AsRef<OsStr>>(mut self, words: impl IntoIterator<Item = A>) -> Self {
        self.git.args(words);
        self
    }

    /// Goes by the index at `index` in place of the checkout's own.
    pub(super) fn index(mut self, index: &Path) -> Self {
        self.git.env("GIT_INDEX_FILE", index);
        self
    }

    pub(super) fn env(mut self, key: &str, value: &str) -> Self {
        self.git.env(key, value);
        self
    }

    /// Gives the command `input` to read.
    pub(super) fn input(mut self, input: impl Into<Vec<u8>>) -> Self {
        self.input = Input::Text(input.into());
        self
    }

    /// Has the command hold `file` open for as long as it runs. For one that
    /// reads no input.
    pub(super) fn holding(mut self, file: Stdio) -> Self {
        self.input = Input::Held(file);
        self
    }

    /// Runs it, whatever it ends with.
    pub(super) async fn said(self) -> Result<Said, GitFailed> {
        finish(self.git, &self.name, self.input).await
    }

    /// Runs it, and returns what it printed. Anything but success is a
    /// failure.
    pub(super) async fn read(self) -> Result<Vec<u8>, GitFailed> {
        let command = self.name.clone();
        let said = self.said().await?;
        match said.code {
            Some(0) => Ok(said.out),
            _ => Err(said.failed(&command)),
        }
    }

    /// The same for a command that prints one line, such as a commit's id.
    pub(super) async fn line(self) -> Result<String, GitFailed> {
        let out = self.read().await?;
        Ok(String::from_utf8_lossy(&out).trim().to_string())
    }
}

impl Said {
    pub(super) fn failed(self, command: &str) -> GitFailed {
        let why = match (self.why.is_empty(), self.code) {
            (false, _) => self.why,
            (true, Some(code)) => format!("it ended with {code}"),
            (true, None) => "it was stopped".to_string(),
        };
        GitFailed {
            command: command.to_string(),
            why,
        }
    }
}

/// Whether the git on this machine can merge without a work tree, which is
/// how a change is tried before anything is written. Returns its version
/// where it can't.
pub(super) async fn is_too_old(at: &Path) -> Result<Option<String>, GitFailed> {
    let mut git = plain(at);
    git.arg("version");
    let said = finish(git, "version", Input::None).await?;
    let said = String::from_utf8_lossy(&said.out).trim().to_string();
    let version = said.trim_start_matches("git version ").to_string();
    let mut numbers = version.split('.').map(|part| part.parse::<u32>().ok());
    let has = (
        numbers.next().flatten().unwrap_or(0),
        numbers.next().flatten().unwrap_or(0),
    );
    Ok((has < NEEDED).then_some(version))
}

/// The first git with `merge-tree --write-tree`.
pub(super) const NEEDED: (u32, u32) = (2, 38);

/// Git in `at`, without anything that this program was started with for
/// another repository.
fn plain(at: &Path) -> Command {
    let mut git = Command::new("git");
    // Without this, a console window opens for each of these on Windows when
    // the program has no console of its own.
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        git.creation_flags(CREATE_NO_WINDOW);
        git.env("NoDefaultCurrentDirectoryInExePath", "1");
    }
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("GIT_") {
            git.env_remove(&key);
        }
    }
    if let Some(path) = std::env::var_os("PATH").and_then(|path| without_relative(&path)) {
        git.env("PATH", path);
    }
    git.current_dir(at)
        .env("LC_ALL", "C")
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_PAGER", "cat")
        .env("GIT_EDITOR", ":")
        // Nothing is fetched, also not what a partial clone lacks.
        .env("GIT_ALLOW_PROTOCOL", "")
        .env("GIT_NO_LAZY_FETCH", "1")
        .env("GIT_LITERAL_PATHSPECS", "0")
        .kill_on_drop(true);
    git
}

/// `path` without folders that depend on where a program runs: a git step
/// runs where an agent can put files.
fn without_relative(path: &OsStr) -> Option<OsString> {
    let absolute = std::env::split_paths(path).filter(|folder| folder.is_absolute());
    std::env::join_paths(absolute).ok()
}

async fn finish(mut git: Command, name: &str, input: Input) -> Result<Said, GitFailed> {
    let failed = |why: String| GitFailed {
        command: name.to_string(),
        why,
    };
    let (stdin, input) = match input {
        Input::None => (Stdio::null(), None),
        Input::Text(text) => (Stdio::piped(), Some(text)),
        Input::Held(file) => (file, None),
    };
    git.stdin(stdin)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let running = async {
        let mut child = git.spawn()?;
        let given = child.stdin.take().zip(input);
        let give = async {
            if let Some((mut stdin, input)) = given {
                // One that ends without reading all of it says why itself.
                let _ = stdin.write_all(&input).await;
                let _ = stdin.shutdown().await;
            }
        };
        let (_, output) = tokio::join!(give, child.wait_with_output());
        output
    };
    let output = match tokio::time::timeout(LONGEST, running).await {
        Ok(Ok(output)) => output,
        Ok(Err(error)) => return Err(failed(format!("it could not be run: {error}"))),
        Err(_) => return Err(failed("it took too long and was stopped".to_string())),
    };
    Ok(Said {
        code: output.status.code(),
        out: output.stdout,
        why: String::from_utf8_lossy(&output.stderr).trim().to_string(),
    })
}

/// What is laid over the person's `settings`, and the filters that are
/// switched off with it.
fn lay_over<'a>(
    settings: impl Iterator<Item = (&'a str, &'a str)>,
    checkout: &Checkout,
    empty: &Path,
) -> (Vec<(String, String)>, Vec<Filter>) {
    let mut over: Vec<(String, String)> = [
        ("core.fsmonitor", "false"),
        ("core.splitindex", "false"),
        ("submodule.recurse", "false"),
        ("worktree.userelativepaths", "false"),
        ("add.ignoreerrors", "false"),
        ("gc.auto", "0"),
        ("maintenance.auto", "false"),
        ("diff.noprefix", "false"),
        ("diff.mnemonicprefix", "false"),
        ("user.useconfigonly", "true"),
        // A file `.lfsconfig` in the project can name another server. Git
        // LFS finds nothing here, and leaves its pointer in the file's place.
        ("lfs.url", "file:///acton-ai/fetches-nothing"),
        ("lfs.skipdownloaderrors", "true"),
    ]
    .map(|(key, value)| (key.to_string(), value.to_string()))
    .into();
    let hooks = empty.to_string_lossy().into_owned();
    over.push(("core.hookspath".to_string(), hooks));

    let mut filters: Vec<(String, Vec<String>)> = Vec::new();
    for (key, value) in settings {
        let Some((section, rest)) = key.split_once('.') else {
            continue;
        };
        let Some((name, variable)) = rest.rsplit_once('.') else {
            continue;
        };
        match (section, variable) {
            ("merge", "driver") => {
                let own = "git merge-file --marker-size=%L %A %O %B".to_string();
                over.push((key.to_string(), own));
            }
            ("filter", "clean" | "smudge" | "process") => {
                let at = filters.iter().position(|(known, _)| known == name);
                let at = at.unwrap_or_else(|| {
                    filters.push((name.to_string(), Vec::new()));
                    filters.len() - 1
                });
                filters[at].1.push(value.to_string());
            }
            _ => {}
        }
    }
    let mut not_run = Vec::new();
    for (name, commands) in filters {
        let unknown = commands
            .into_iter()
            .find(|command| !command.is_empty() && !is_git_lfs(command, checkout));
        let Some(command) = unknown else { continue };
        // Git runs no filter whose command is empty, and hands the file on
        // as it is where the filter isn't required.
        for variable in ["clean", "smudge", "process"] {
            over.push((format!("filter.{name}.{variable}"), String::new()));
        }
        over.push((format!("filter.{name}.required"), "false".to_string()));
        not_run.push(Filter { name, command });
    }
    (over, not_run)
}

/// Whether `command` is Git LFS and nothing beside it: found by its name, or
/// at a full path outside the repository.
fn is_git_lfs(command: &str, checkout: &Checkout) -> bool {
    if command.contains([';', '&', '|', '`', '$', '<', '>', '(', ')', '\n', '\\']) {
        return false;
    }
    let mut words = command.split_whitespace();
    let Some(program) = words.next().map(|word| word.trim_matches(['"', '\''])) else {
        return false;
    };
    match program {
        "git-lfs" => true,
        "git" => words.next() == Some("lfs"),
        path => {
            let path = Path::new(path);
            path.is_absolute()
                && path.file_stem() == Some(OsStr::new("git-lfs"))
                && !path.starts_with(&checkout.top)
                && dunce::canonicalize(path).is_ok_and(|path| !path.starts_with(&checkout.top))
        }
    }
}

/// A path as git prints it.
pub(super) fn path_of(printed: &[u8]) -> PathBuf {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt as _;
        PathBuf::from(OsStr::from_bytes(printed))
    }
    #[cfg(not(unix))]
    {
        PathBuf::from(String::from_utf8_lossy(printed).into_owned())
    }
}

/// A path as git reads it.
pub(super) fn as_git_reads(path: &Path) -> Vec<u8> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt as _;
        path.as_os_str().as_bytes().to_vec()
    }
    #[cfg(not(unix))]
    {
        path.to_string_lossy().replace('\\', "/").into_bytes()
    }
}

/// The parts of a list that git ends with a NUL each.
pub(super) fn parts(printed: &[u8]) -> impl Iterator<Item = &[u8]> {
    printed
        .split(|byte| *byte == 0)
        .filter(|part| !part.is_empty())
}

/// `paths` as a list for git to read.
pub(super) fn listed<'a>(paths: impl IntoIterator<Item = &'a Path>) -> Vec<u8> {
    let mut list = Vec::new();
    for path in paths {
        list.extend(as_git_reads(path));
        list.push(0);
    }
    list
}
