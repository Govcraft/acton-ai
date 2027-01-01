//! The safe start of a chat, as one builder call.
//!
//! [`SafeDefaults`] holds an agent to a folder. An application a person
//! works in has more to close: the ChatGPT sign-ins on the machine, what the
//! person agreed to, their settings, and files of its own. It also has to
//! know when nothing but the person keeps a shell command from a sign-in.
//! [`SafeStart`] says what is the application's to say, and
//! [`ActonAIBuilder::safe_start`] does the rest, so that a folder that needs
//! closing is closed in every application at once.
//!
//! A start is a plain value and remembers nothing. An application that
//! launches several runtimes in one run makes a new one for each, and each
//! launch looks at the machine again.

use std::path::{Path, PathBuf};

use super::{sign_in_folders, Approval, SafeDefaults};
use crate::approval::desk::Approvals;
use crate::config::ActonAIConfig;
use crate::error::ActonAIError;
use crate::facade::{ActonAI, ActonAIBuilder};
use crate::policy::ApprovalHookFn;
use crate::skills::{linked_in, own_folder};
use crate::tools::sandbox::HardeningMode;

/// What an application says about a run it starts, for
/// [`ActonAIBuilder::safe_start`].
///
/// ```rust
/// use acton_ai::approval::desk::Approvals;
/// use acton_ai::prelude::*;
/// use acton_ai::safe_defaults::SafeStart;
///
/// # fn main() -> Result<(), ActonAIError> {
/// # let config = acton_ai::config::ActonAIConfig::default();
/// let approvals = Approvals::as_configured();
/// let start = SafeStart::new("/work/project")
///     .ask_through(&approvals)
///     .own_files("/home/dana/.local/share/my-app")
///     .sign_in("/home/dana/.config/my-app/chatgpt");
/// let builder = ActonAI::builder().app_name("my-app").safe_start(config, start)?;
/// # let _ = builder;
/// # Ok(())
/// # }
/// ```
///
/// Tools that run outside the sandbox are not held by any of this: an MCP
/// server, a tool of your own, a command the person runs. Nor is a sign-in
/// known that another program built on this library keeps in a folder of its
/// own.
#[derive(Debug, Clone)]
#[must_use]
pub struct SafeStart {
    /// `None` for a run without tools.
    defaults: Option<SafeDefaults>,
    /// Whether the settings keep what is left out because it has no tools.
    keeps_left_out: bool,
    attended: bool,
    follows_auto: bool,
    sign_ins: Vec<PathBuf>,
    own_files: Vec<PathBuf>,
    settings: Vec<PathBuf>,
    also_read: Vec<PathBuf>,
}

impl SafeStart {
    fn with(defaults: Option<SafeDefaults>) -> Self {
        Self {
            defaults,
            keeps_left_out: false,
            attended: true,
            follows_auto: false,
            sign_ins: Vec::new(),
            own_files: Vec::new(),
            settings: Vec::new(),
            also_read: Vec::new(),
        }
    }

    /// A chat with a person, whose tools work in `folder`. A call that
    /// could change something is refused until [`ask`](Self::ask) or
    /// [`ask_through`](Self::ask_through) names who is asked.
    ///
    /// [`WorkFolder::of`] says whether a folder is one to give tools at all.
    pub fn new(folder: impl Into<PathBuf>) -> Self {
        Self::with(Some(SafeDefaults::new(folder)))
    }

    /// A chat whose model has no tools. The configuration's sandbox, tool
    /// rules, MCP servers and skills are left out with them.
    pub fn without_tools() -> Self {
        Self::with(None)
    }

    /// A runtime without tools that holds what others share, which are
    /// launched [`beside`](ActonAIBuilder::beside) it.
    ///
    /// It uses the configuration's sandbox, tool rules, MCP servers and
    /// skills as little as [`without_tools`](Self::without_tools) does. Its
    /// settings still say what the configuration says of them, such as
    /// whether the sandbox is on: they are the settings of the others too,
    /// whose tools go by them.
    pub fn to_share() -> Self {
        Self {
            keeps_left_out: true,
            ..Self::without_tools()
        }
    }

    fn defaults(mut self, change: impl FnOnce(SafeDefaults) -> SafeDefaults) -> Self {
        self.defaults = self.defaults.map(change);
        self
    }

    /// Has `hook` rule on every call, as [`SafeDefaults::ask`] does.
    ///
    /// The hook puts every shell command to the person where
    /// [`Safeguards::shell_each_time`] says so: an "always" they gave does
    /// not count for one there.
    pub fn ask<H>(self, hook: H) -> Self
    where
        H: ApprovalHookFn + 'static,
    {
        self.defaults(|defaults| defaults.ask(hook))
    }

    /// Has the approval desk rule on every call. The desk is told by itself
    /// where every shell command has to be put to the person.
    ///
    /// It asks also where the configuration's approval mode is `auto`,
    /// unless [`follow_auto`](Self::follow_auto) says otherwise.
    pub fn ask_through(self, approvals: &Approvals) -> Self {
        self.defaults(|defaults| defaults.ask_through(approvals))
    }

    /// Follows `approval = "auto"`: a desk under that mode lets every call
    /// run without a question.
    pub fn follow_auto(mut self) -> Self {
        self.follows_auto = true;
        self
    }

    /// Lets every call run without a question, because whoever started the
    /// run said so. The folder, the sandbox and the closed folders still
    /// hold.
    pub fn approve_everything(self) -> Self {
        self.defaults(SafeDefaults::approve_everything)
    }

    /// Offers only these built-in tools.
    pub fn builtin_tools<I, S>(self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.defaults(|defaults| defaults.builtin_tools(names))
    }

    /// Says that nobody is at this run: a job, an evaluation, a service.
    ///
    /// The same folders are closed. The one difference is a sign-in that
    /// somebody could make while the run goes on, in the folder the tools
    /// work in, on a system that keeps no command out of it. With a person
    /// there, every command is asked about from the start. Without one, the
    /// run does what its rules say.
    pub fn unattended(mut self) -> Self {
        self.attended = false;
        self
    }

    /// Closes the folder this application keeps its own ChatGPT sign-in in,
    /// to the file tools and to shell commands. The folders of
    /// [`sign_in_folders`] are closed without being named, and so is the one
    /// given to [`chatgpt`](ActonAIBuilder::chatgpt).
    pub fn sign_in(mut self, folder: impl Into<PathBuf>) -> Self {
        self.sign_ins.push(folder.into());
        self
    }

    /// Has the file tools refuse `path`, a file or folder this application
    /// keeps for itself.
    ///
    /// Where the tools work inside such a folder it stays open, since they
    /// would have nothing left to work on. [`Safeguards::left_open`] names
    /// it and the launch says so. To give the model no tools there instead,
    /// ask before you start.
    pub fn own_files(mut self, path: impl Into<PathBuf>) -> Self {
        self.own_files.push(path.into());
        self
    }

    /// Every folder a sign-in can be in, and what the application keeps for
    /// itself.
    pub(crate) fn kept_apart(&self) -> Vec<PathBuf> {
        let named = self.sign_ins.iter().chain(&self.own_files);
        let named = named.map(|path| std::path::absolute(path).unwrap_or_else(|_| path.clone()));
        sign_in_folders().into_iter().chain(named).collect()
    }

    /// Has the file tools leave `file` as it is, and lets them read it: the
    /// configuration this run was given by name. The person's own
    /// `config.toml` files are held the same way without being named.
    pub fn settings_file(mut self, file: impl Into<PathBuf>) -> Self {
        self.settings.push(file.into());
        self
    }

    /// Has the tools read in `folder` too, and change nothing there. See
    /// [`tools_also_read`](ActonAIBuilder::tools_also_read), also for what
    /// that means where commands run without a sandbox.
    pub fn also_reads(mut self, folder: impl Into<PathBuf>) -> Self {
        self.also_read.push(folder.into());
        self
    }
}

/// What a [`SafeStart`] leaves for launch to settle, when the folder and
/// the tool rules that count are known.
#[derive(Debug, Clone, Default)]
pub(crate) struct AtLaunch {
    /// Whether nothing the rules leave to a question runs without one.
    pub(crate) asked: bool,
    pub(crate) attended: bool,
    pub(crate) own_files: Vec<PathBuf>,
    /// The folder of the person's own skills.
    pub(crate) skills: Option<PathBuf>,
}

impl AtLaunch {
    /// What tools that work in `folder` must leave as it is, so that no
    /// model writes a skill for the chats to come: the folder of the
    /// person's skills, and the one in `read` that this runtime reads.
    ///
    /// Somebody who starts in the folder of one skill works on that skill,
    /// and it stays open. The folder of all of them never does.
    pub(crate) fn skills_for(&self, folder: Option<&Path>, read: Option<&Path>) -> Vec<PathBuf> {
        let is_in_one_of = |skills: &Path| {
            let skills = acton_sandbox::resolved(skills);
            folder.is_some_and(|folder| folder != skills && folder.starts_with(&skills))
        };
        let works_on = |skill: &Path| {
            let mut skill = acton_sandbox::resolved(skill);
            // Where a skill's own file lies is its folder.
            if skill.ends_with("SKILL.md") {
                skill.pop();
            }
            folder.is_some_and(|folder| folder.starts_with(&skill))
        };
        let mut places = Vec::new();
        for skills in self.skills.as_deref().into_iter().chain(read) {
            if !is_in_one_of(skills) {
                places.push(skills.to_path_buf());
            }
            places.extend(
                linked_in(skills)
                    .into_iter()
                    .filter(|skill| !works_on(skill)),
            );
        }
        places.sort();
        places.dedup();
        places
    }

    /// Parts the application's own files into those that are closed to
    /// tools that work in `folder`, and those that hold that folder.
    pub(crate) fn own_files_for(&self, folder: Option<&Path>) -> (Vec<PathBuf>, Vec<PathBuf>) {
        self.own_files.iter().cloned().partition(|own| {
            let own = acton_sandbox::resolved(own);
            !folder.is_some_and(|folder| folder.starts_with(&own))
        })
    }
}

impl ActonAIBuilder {
    /// Applies a configuration and everything that makes a run safe to
    /// start for a person: [`with_safe_defaults`](Self::with_safe_defaults),
    /// and then
    ///
    /// 1. closes every folder of [`sign_in_folders`] and of
    ///    [`SafeStart::sign_in`] to all built-in tools;
    /// 2. has the file tools refuse what the person agreed to, and the
    ///    application's own files;
    /// 3. has the file tools leave the person's configuration files, their
    ///    skills in `~/.agents/skills`, their agents in `~/.agents/agents`
    ///    and their projects in `~/.agents/projects` as they are;
    /// 4. works out whether every shell command has to be put to the
    ///    person, and holds the approval desk to it;
    /// 5. tells the model the date, unless the configuration says not to.
    ///
    /// [`ActonAI::safeguards`] says what came of it.
    ///
    /// # Errors
    ///
    /// Whatever [`apply_config`](Self::apply_config) refuses.
    pub fn safe_start(
        self,
        mut config: ActonAIConfig,
        start: SafeStart,
    ) -> Result<Self, ActonAIError> {
        config
            .defaults
            .get_or_insert_with(Default::default)
            .date_in_prompt
            .get_or_insert(true);
        let mut asked = false;
        let mut builder = match start.defaults {
            Some(mut defaults) => {
                if let Approval::Desk(approvals) = &defaults.approval {
                    if !start.follows_auto {
                        defaults.approval = Approval::Desk(approvals.clone().never_unasked());
                    }
                }
                asked = !matches!(defaults.approval, Approval::Everything);
                self.with_safe_defaults(config, defaults)?
            }
            None => {
                let whole = start.keeps_left_out.then(|| config.clone());
                config.mcp_servers.clear();
                config.skills = None;
                config.sandbox = None;
                config.tool_policy = None;
                let mut builder = self.apply_config(config)?;
                if let Some(whole) = whole {
                    builder.config_kept.is_all_of(&whole);
                }
                builder
            }
        };
        // The process can change its folder, and the sandbox takes no
        // relative path.
        let placed = |paths: Vec<PathBuf>| {
            paths
                .into_iter()
                .map(|path| std::path::absolute(&path).unwrap_or(path))
        };
        for folder in sign_in_folders().into_iter().chain(placed(start.sign_ins)) {
            builder = builder.keep_tools_out_of(folder);
        }
        // What the person agreed to is theirs to say, and no file tool's.
        let agreed = crate::agreements::shared_file()
            .and_then(|file| Some(file.parent()?.to_path_buf()))
            .into_iter()
            .chain(crate::config::records::ConfigRecords::own().agreed)
            // And so is which tasks there are, and how far they are.
            .chain(crate::projects::work::default_place());
        for path in agreed {
            builder = builder.shield_from_tools(path);
        }
        for file in settings_files(dirs::config_dir().as_deref())
            .into_iter()
            .chain(placed(start.settings))
        {
            builder = builder.keep_tools_from_changing(file);
        }
        for folder in placed(start.also_read) {
            builder = builder.tools_also_read(folder);
        }
        // Their own agents run without a question, with the provider and
        // the tools that their file names.
        // A project's file says which providers may see the project.
        let theirs = [crate::agents::own_folder(), crate::projects::own_folder()];
        for folder in theirs.into_iter().flatten() {
            builder = builder.keep_tools_from_changing(folder);
        }
        builder.start = AtLaunch {
            asked,
            attended: start.attended,
            own_files: placed(start.own_files).collect(),
            skills: own_folder(),
        };
        Ok(builder)
    }
}

/// The settings files of the project's own applications, for a person whose
/// configuration is in `config`.
fn settings_files(config: Option<&Path>) -> Vec<PathBuf> {
    config
        .into_iter()
        .flat_map(|config| {
            ["acton-ai", "acton-ai-desktop"].map(|app| config.join(app).join("config.toml"))
        })
        .collect()
}

/// What holds the built-in tools of a runtime, as its launch settled it:
/// facts for a front end to word. See [`ActonAI::safeguards`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Safeguards {
    /// What keeps a shell command and a file write in.
    pub confinement: Confinement,
    /// Whether every shell command is put to the person, with no "always".
    pub shell_each_time: bool,
    /// Folders no built-in tool may read or change.
    pub closed: Vec<PathBuf>,
    /// Files and folders the file tools refuse. A shell command can reach
    /// them.
    pub shielded: Vec<PathBuf>,
    /// Files and folders the file tools may read and not change.
    pub unwritable: Vec<PathBuf>,
    /// Folders the tools read beside the one they work in, and change
    /// nothing in.
    pub also_read: Vec<PathBuf>,
    /// Folders of the application's own that stayed open, because the tools
    /// work inside them.
    pub left_open: Vec<PathBuf>,
    /// What the launch had to say about it, a sentence or two each. The
    /// launch reporter was told the same.
    pub notices: Vec<String>,
}

/// What keeps a shell command and a file write in: what is in force, and
/// not what was asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Confinement {
    /// Nothing. A command can change whatever the person can.
    None,
    /// A process of its own with a cleaned environment and limits. The
    /// system does not keep its writes inside the folder: it cannot, or the
    /// configuration turned that off.
    Process,
    /// A process of its own that the system itself keeps from writing
    /// outside the folder and its temporary files.
    System,
}

impl Confinement {
    /// What a sandbox with this hardening comes to on a system that can, or
    /// cannot, keep a process inside a folder.
    pub(crate) const fn in_force(sandbox: Option<HardeningMode>, system_confines: bool) -> Self {
        match (sandbox, system_confines) {
            (None, _) => Self::None,
            (Some(HardeningMode::BestEffort | HardeningMode::Enforce), true) => Self::System,
            (Some(_), _) => Self::Process,
        }
    }
}

impl ActonAI {
    /// What holds this runtime's built-in tools, for showing it to a
    /// person.
    #[must_use]
    pub fn safeguards(&self) -> Safeguards {
        let inner = &self.inner;
        Safeguards {
            confinement: inner.confinement,
            shell_each_time: inner.shell_needs_asking,
            closed: inner.kept_out.clone(),
            shielded: inner.shielded.clone(),
            unwritable: inner.unwritable.clone(),
            also_read: inner.also_read.clone(),
            left_open: inner.left_open.clone(),
            notices: inner.safeguard_notices.clone(),
        }
    }
}

/// What kind of folder an application is about to give a model's tools.
///
/// The library starts in any of them. An application that a launcher starts
/// in the home folder may not want to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum WorkFolder {
    /// None of the others.
    Plain,
    /// The person's home folder.
    Home,
    /// The root of a file system.
    Root,
    /// A folder a ChatGPT sign-in is kept in, or one inside it. Every file
    /// tool refuses everything there.
    InSignIn,
}

impl WorkFolder {
    /// Looks at `folder`, by where it really is.
    #[must_use]
    pub fn of(folder: &Path) -> Self {
        Self::among(folder, dirs::home_dir().as_deref(), &sign_in_folders())
    }

    fn among(folder: &Path, home: Option<&Path>, sign_ins: &[PathBuf]) -> Self {
        let folder = acton_sandbox::resolved(folder);
        let resolved = |path: &Path| acton_sandbox::resolved(path);
        if sign_ins
            .iter()
            .any(|kept| folder.starts_with(resolved(kept)))
        {
            Self::InSignIn
        } else if folder.parent().is_none() {
            Self::Root
        } else if home.is_some_and(|home| resolved(home) == folder) {
            Self::Home
        } else {
            Self::Plain
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_folder_is_named_for_what_it_is_also_through_a_link() {
        let home = tempfile::tempdir().expect("a home folder");
        let sign_ins = [home.path().join("config/acton-ai/chatgpt")];
        let of = |folder: &Path| WorkFolder::among(folder, Some(home.path()), &sign_ins);
        std::fs::create_dir(home.path().join("work")).expect("a project");

        assert_eq!(of(&home.path().join("work")), WorkFolder::Plain);
        assert_eq!(of(&home.path().join("work/..")), WorkFolder::Home);
        assert_eq!(of(Path::new("/")), WorkFolder::Root);
        // Whether or not anybody signed in yet.
        assert_eq!(of(&sign_ins[0].join("inside")), WorkFolder::InSignIn);
        assert_eq!(of(&home.path().join("config")), WorkFolder::Plain);
    }

    #[test]
    fn own_files_that_hold_the_work_folder_stay_open() {
        let data = tempfile::tempdir().expect("a data folder");
        let data = data.path().canonicalize().expect("canonical");
        let start = AtLaunch {
            own_files: vec![data.join("app"), data.join("app/project/chats.db")],
            ..AtLaunch::default()
        };

        let (closed, open) = start.own_files_for(Some(&data.join("app/project")));
        assert_eq!(closed, [data.join("app/project/chats.db")]);
        assert_eq!(open, [data.join("app")]);

        let (closed, open) = start.own_files_for(Some(&data));
        assert_eq!((closed.len(), open.len()), (2, 0));
    }

    #[test]
    fn only_a_sandbox_the_system_backs_keeps_writes_in() {
        use Confinement as C;
        assert_eq!(C::in_force(None, true), C::None);
        for (hardening, backed) in [
            (HardeningMode::Off, C::Process),
            (HardeningMode::BestEffort, C::System),
            (HardeningMode::Enforce, C::System),
        ] {
            assert_eq!(C::in_force(Some(hardening), true), backed);
            assert_eq!(C::in_force(Some(hardening), false), C::Process);
        }
    }
}
