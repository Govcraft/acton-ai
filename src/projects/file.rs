//! What a project's file says, and how to change it without losing the rest.

use std::fmt;
use std::path::{Path, PathBuf};

use serde_yaml::Value;

use crate::accounting::{dollars_to_microusd, Allowance};
use crate::agents::is_name;
use crate::front_matter::{self, is_line, is_same_text, scalar, NoSettings, Parts};

const NAME: &str = "name";
const GOAL: &str = "goal";
const FOLDERS: &str = "folders";
const TEAM: &str = "team";
const PROVIDERS: &str = "providers";
const TASKS_AT_ONCE: &str = "tasks_at_once";
const WORKTREES: &str = "worktrees";
const BUDGET_USD: &str = "budget_usd";
const BUDGET_TOKENS: &str = "budget_tokens";
const TASK_BUDGET_USD: &str = "task_budget_usd";
const TASK_BUDGET_TOKENS: &str = "task_budget_tokens";
const COORDINATOR: &str = "coordinator";
const COORDINATOR_ASKS: &str = "coordinator_asks";
const CHECK: &str = "check";
const CHECKER: &str = "checker";
const CHECK_TRIES: &str = "check_tries";
const CHECK_MINUTES: &str = "check_minutes";
/// Every setting that is known here, in the order a new file gets them.
const KNOWN: [&str; 17] = [
    NAME,
    GOAL,
    FOLDERS,
    TEAM,
    PROVIDERS,
    TASKS_AT_ONCE,
    WORKTREES,
    BUDGET_USD,
    BUDGET_TOKENS,
    TASK_BUDGET_USD,
    TASK_BUDGET_TOKENS,
    COORDINATOR,
    COORDINATOR_ASKS,
    CHECK,
    CHECKER,
    CHECK_TRIES,
    CHECK_MINUTES,
];

/// The most characters of a name, which stands in lists.
const MOST_IN_A_NAME: usize = 100;
/// The most characters of a goal, which every agent is told.
const MOST_IN_A_GOAL: usize = 1024;
/// The most tasks that one project may have at work.
const MOST_AT_ONCE: u8 = 16;
/// The most dollars a budget can have. More is a slip of the keyboard.
const MOST_DOLLARS: f64 = 1_000_000.0;

/// The most characters of a command.
const MOST_IN_A_COMMAND: usize = 4096;
/// The most times that an agent is sent back to work by a failed check.
const MOST_TRIES: u8 = 5;
/// The longest that a command may run, in minutes.
const MOST_MINUTES: u8 = 60;

/// The commands that a task's work is checked with.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CheckCommands {
    /// The same one in each folder.
    One(String),
    /// One for each folder that has one, by the folder's own name, such as
    /// `server` for `~/code/server`. Where two have the same name, by all of
    /// it, as the project writes it.
    ByFolder(Vec<(String, String)>),
}

/// What a project is, as its file says.
///
/// ```
/// use acton_ai::projects::ProjectFile;
///
/// let text = "---
/// name: stats-lib 1.0
/// folders: [~/code/stats-lib]
/// providers: [local] # nothing leaves this machine
/// ---
/// One change for each pull request.
/// ";
/// let mut project = ProjectFile::parse(text, "stats-lib")?;
/// assert!(project.may_be_seen_by("local"));
/// assert!(!project.may_be_seen_by("chatgpt"));
///
/// project.goal = Some("Ship 1.0.".to_string());
/// let changed = project.written_into(text)?;
/// assert!(changed.contains("name: stats-lib 1.0\ngoal: Ship 1.0.\n"));
/// assert!(changed.contains("# nothing leaves this machine\n"));
/// # Ok::<(), acton_ai::projects::ProjectFileError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ProjectFile {
    /// What the person calls it.
    pub name: String,
    /// What it is for, in a line. Whoever works on it is told.
    pub goal: Option<String>,
    /// The folders it is about, as they are written, with `~` for the home
    /// folder. See [`folders_at`](Self::folders_at). A task changes one of
    /// them, the first where nobody says which. None may lie in another.
    pub folders: Vec<PathBuf>,
    /// The agents that work on it, by name. `None` for all that there are.
    pub team: Option<Vec<String>>,
    /// The providers that may see it, by their names in the configuration.
    /// `None` for all that there are. See
    /// [`may_be_seen_by`](Self::may_be_seen_by).
    pub providers: Option<Vec<String>>,
    /// How many tasks may be at work at the same time, from 1 to 16. `None`
    /// leaves it to the application.
    pub tasks_at_once: Option<u8>,
    /// Whether each task that changes files gets a
    /// [worktree](crate::worktrees) of its own. It does unless the file says
    /// `worktrees: false`.
    pub worktrees: bool,
    /// What all of its tasks together may use, from the first one on. No
    /// task begins once that is used up, and no request is sent. Raise it to
    /// go on.
    pub budget: Allowance,
    /// What each task may use that was given no budget of its own.
    pub task_budget: Allowance,
    /// The agent that hands out its tasks, by name: the
    /// [coordinator](crate::projects::work::coordinator). `None` for one
    /// without a role, on the configuration's default model.
    pub coordinator: Option<String>,
    /// Whether the person is asked about each task that the coordinator
    /// starts. Otherwise it starts them by itself, within the budget.
    pub coordinator_asks: bool,
    /// The command that says whether a task's work is right: it ends with 0
    /// when it is. It runs in the task's worktree each time the agent has
    /// answered and has changed files. `None` for no check by a command.
    ///
    /// A file can come from anywhere, so the person agrees to a command
    /// before it runs.
    pub check: Option<CheckCommands>,
    /// The agent that says whether a task's work is right, by name. It looks
    /// at what another agent changed, once [`check`](Self::check) has passed
    /// or where there is none, and can change nothing. It needn't be on the
    /// team. `None` for no check by an agent.
    pub checker: Option<String>,
    /// How often an agent is sent back to work after a check that failed,
    /// from 0 to 5. `None` for twice.
    pub check_tries: Option<u8>,
    /// How many minutes the command may run, from 1 to 60. `None` for ten.
    pub check_minutes: Option<u8>,
    /// What everybody who works on it is told.
    pub instructions: String,
    /// The settings in the file that mean nothing here, by name. They stay
    /// in the file. A front end says that they have no effect, since
    /// somebody wrote them to have one.
    pub unknown: Vec<String>,
}

impl ProjectFile {
    /// A project that has nothing but a name yet.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            goal: None,
            folders: Vec::new(),
            team: None,
            providers: None,
            tasks_at_once: None,
            worktrees: true,
            budget: Allowance::default(),
            task_budget: Allowance::default(),
            coordinator: None,
            coordinator_asks: false,
            check: None,
            checker: None,
            check_tries: None,
            check_minutes: None,
            instructions: String::new(),
            unknown: Vec::new(),
        }
    }

    /// Reads the text of a file. `called` is the name of a project whose
    /// file sets none: the file's own, without `.md`.
    ///
    /// # Errors
    ///
    /// Says what is wrong, and in which line when that is known.
    pub fn parse(text: &str, called: &str) -> Result<Self, ProjectFileError> {
        let parts = Parts::of(text)?;
        let mut settings = parts.settings()?;
        let wrong = |setting: &'static str| ProjectFileError {
            line: parts.line_of(setting),
            kind: ProjectFileErrorKind::Wrong {
                setting,
                takes: takes(setting),
            },
        };
        let mut project = Self::new(called);
        for setting in KNOWN {
            let value = settings.remove(setting).filter(|value| !value.is_null());
            let Some(value) = value else { continue };
            project
                .read(setting, &value)
                .ok_or_else(|| wrong(setting))?;
        }
        project.instructions = parts.instructions().to_string();
        project.unknown = front_matter::names_in(&settings);
        match project.first_wrong() {
            Some(setting) => Err(wrong(setting)),
            None => Ok(project),
        }
    }

    /// The text of a new file.
    ///
    /// # Errors
    ///
    /// When something in it can't be, such as a folder that is no whole path.
    pub fn to_text(&self) -> Result<String, ProjectFileError> {
        let settings = KNOWN.map(|name| (name, self.written(name)));
        self.read_back(front_matter::new_file(settings, &self.instructions))
    }

    /// `text` with this project in it: what a form saves over the file that
    /// it was filled from. Only the lines of settings that are different, and
    /// the instructions when they are, are written anew.
    ///
    /// # Errors
    ///
    /// When `text` is no project's file, when something in the project can't
    /// be, or when the settings are laid out in a way that can't be changed
    /// line by line. The person then changes the text itself.
    pub fn written_into(&self, text: &str) -> Result<String, ProjectFileError> {
        // One that sets no name is called after its file, and gets one here
        // when the person gives it another.
        let was = Self::parse(text, &self.name)?;
        let changed = KNOWN.map(|name| (name, self.written(name)));
        let changed = changed.into_iter();
        let changed = changed.filter(|(name, now)| *now != was.written(name));
        let has_others = self.instructions.trim() != was.instructions;
        let body = has_others.then_some(self.instructions.as_str());
        self.read_back(Parts::of(text)?.with(&KNOWN, changed, body))
    }

    /// The folders as whole paths, for a person whose home folder is `home`.
    #[must_use]
    pub fn folders_at(&self, home: &Path) -> Vec<PathBuf> {
        let folders = self.folders.iter();
        folders
            .map(|folder| match folder.strip_prefix("~") {
                Ok(inside) => home.join(inside),
                Err(_) => folder.clone(),
            })
            .collect()
    }

    /// The command that checks work in `folder`, which is one of the project's
    /// [`folders`](Self::folders) as they are written.
    #[must_use]
    pub fn check_in(&self, folder: &Path) -> Option<&str> {
        match self.check.as_ref()? {
            CheckCommands::One(command) => Some(command),
            CheckCommands::ByFolder(commands) => {
                let mut commands = commands.iter();
                let own = commands.find(|(name, _)| self.folder_named(name) == Some(folder));
                own.map(|(_, command)| command.as_str())
            }
        }
    }

    /// The whole path of each folder whose work is checked, and the command,
    /// for a person whose home folder is `home`.
    #[must_use]
    pub fn checks_at(&self, home: &Path) -> Vec<(PathBuf, &str)> {
        let folders = self.folders.iter().zip(self.folders_at(home));
        folders
            .filter_map(|(folder, whole)| Some((whole, self.check_in(folder)?)))
            .collect()
    }

    /// The one folder that `name` stands for. `None` when there is none, or
    /// more than one.
    fn folder_named(&self, name: &str) -> Option<&Path> {
        let folders = || self.folders.iter().map(PathBuf::as_path);
        if let Some(whole) = folders().find(|folder| *folder == Path::new(name)) {
            return Some(whole);
        }
        let mut named = folders().filter(|folder| folder.file_name() == Some(name.as_ref()));
        named.next().filter(|_| named.next().is_none())
    }

    /// Whether what is in the project may be sent to `provider`, by its name
    /// in the configuration. A further model of a provider, as
    /// `chatgpt/gpt-6-luna` names one, is that provider's.
    #[must_use]
    pub fn may_be_seen_by(&self, provider: &str) -> bool {
        let entry = provider
            .split_once('/')
            .map_or(provider, |(entry, _)| entry);
        let named = self.providers.as_ref();
        named.is_none_or(|named| named.iter().any(|it| it == entry || it == provider))
    }

    /// Whether it names a further model of the provider `entry` alone, as
    /// `chatgpt/gpt-6-luna` does.
    pub(crate) fn names_a_model_of(&self, entry: &str) -> bool {
        let mut named = self.providers.iter().flatten();
        named.any(|it| it.split_once('/').is_some_and(|(of, _)| of == entry))
    }

    /// Whether the agent `name` works on it.
    #[must_use]
    pub fn has_on_its_team(&self, name: &str) -> bool {
        let team = self.team.as_ref();
        team.is_none_or(|team| team.iter().any(|agent| agent == name))
    }

    /// Takes over what the file says for `setting`. `None` when that is no
    /// value of its kind.
    fn read(&mut self, setting: &str, value: &Value) -> Option<()> {
        match setting {
            NAME => self.name = front_matter::line_in(value)?,
            GOAL => self.goal = Some(front_matter::line_in(value)?),
            FOLDERS => {
                // A folder's name can have a comma in it.
                let folders = match value {
                    Value::String(one) => vec![one.trim().to_string()],
                    several => front_matter::list_in(several)?,
                };
                self.folders = folders.into_iter().map(PathBuf::from).collect();
            }
            TEAM => self.team = Some(front_matter::list_in(value)?),
            PROVIDERS => self.providers = Some(front_matter::list_in(value)?),
            TASKS_AT_ONCE => self.tasks_at_once = Some(value.as_u64()?.try_into().ok()?),
            WORKTREES => self.worktrees = value.as_bool()?,
            BUDGET_USD => self.budget.microusd = Some(dollars_in(value)?),
            BUDGET_TOKENS => self.budget.tokens = Some(value.as_u64()?),
            TASK_BUDGET_USD => self.task_budget.microusd = Some(dollars_in(value)?),
            TASK_BUDGET_TOKENS => self.task_budget.tokens = Some(value.as_u64()?),
            COORDINATOR => self.coordinator = Some(front_matter::line_in(value)?),
            COORDINATOR_ASKS => self.coordinator_asks = value.as_bool()?,
            CHECK => {
                self.check = Some(match value {
                    Value::Mapping(commands) => CheckCommands::ByFolder(
                        commands
                            .iter()
                            .map(|(name, command)| {
                                let (name, command) = (name.as_str()?, command.as_str()?);
                                Some((name.trim().to_string(), command.trim().to_string()))
                            })
                            .collect::<Option<_>>()?,
                    ),
                    // To YAML a bare `true` is no text. It says nothing of the work.
                    Value::String(command) => CheckCommands::One(command.trim().to_string()),
                    _ => return None,
                });
            }
            CHECKER => self.checker = Some(front_matter::line_in(value)?),
            CHECK_TRIES => self.check_tries = Some(value.as_u64()?.try_into().ok()?),
            CHECK_MINUTES => self.check_minutes = Some(value.as_u64()?.try_into().ok()?),
            _ => return None,
        }
        Some(())
    }

    /// What the file says for a setting, as it is written there.
    fn written(&self, setting: &str) -> Option<String> {
        match setting {
            NAME => Some(scalar(&self.name)),
            GOAL => self.goal.as_deref().map(scalar),
            FOLDERS => {
                let folders = self.folders.iter().map(|folder| folder.to_string_lossy());
                let folders: Vec<_> = folders.collect();
                (!folders.is_empty()).then(|| front_matter::list(&folders))
            }
            TEAM => self.team.as_deref().map(front_matter::list),
            PROVIDERS => self.providers.as_deref().map(front_matter::list),
            TASKS_AT_ONCE => self.tasks_at_once.map(|most| most.to_string()),
            WORKTREES => (!self.worktrees).then(|| false.to_string()),
            BUDGET_USD => self.budget.microusd.map(dollars),
            BUDGET_TOKENS => self.budget.tokens.map(|most| most.to_string()),
            TASK_BUDGET_USD => self.task_budget.microusd.map(dollars),
            TASK_BUDGET_TOKENS => self.task_budget.tokens.map(|most| most.to_string()),
            COORDINATOR => self.coordinator.as_deref().map(scalar),
            COORDINATOR_ASKS => self.coordinator_asks.then(|| true.to_string()),
            CHECK => self.check.as_ref().map(|check| match check {
                CheckCommands::One(command) => scalar(command),
                CheckCommands::ByFolder(commands) => {
                    let commands = commands.iter();
                    let commands = commands
                        .map(|(name, command)| format!("{}: {}", scalar(name), scalar(command)));
                    format!("{{{}}}", commands.collect::<Vec<_>>().join(", "))
                }
            }),
            CHECKER => self.checker.as_deref().map(scalar),
            CHECK_TRIES => self.check_tries.map(|most| most.to_string()),
            CHECK_MINUTES => self.check_minutes.map(|most| most.to_string()),
            _ => None,
        }
    }

    /// The first setting that has a value it can't have.
    fn first_wrong(&self) -> Option<&'static str> {
        let is_text = |text: &str, most: usize| {
            !text.trim().is_empty() && text.chars().count() <= most && is_line(text)
        };
        let is_folder = |folder: &PathBuf| {
            let is_whole = folder.is_absolute() || folder.starts_with("~");
            is_whole && folder.to_str().is_some_and(is_line)
        };
        // A name and never an address: where that is, the configuration says.
        let is_provider = |name: &String| is_text(name, usize::MAX) && !name.contains("://");
        let agents = self.team.iter().flatten();
        let providers = self.providers.iter().flatten();
        let is_command = |command: &String| is_text(command, MOST_IN_A_COMMAND);
        let are_commands = |check: &CheckCommands| match check {
            CheckCommands::One(command) => is_command(command),
            // A name that fits no folder would be a check that never runs.
            CheckCommands::ByFolder(commands) => {
                let folders: Vec<_> = commands
                    .iter()
                    .map(|(name, _)| self.folder_named(name))
                    .collect();
                let is_one = |(at, folder): (usize, &Option<&Path>)| {
                    folder.is_some() && !folders[..at].contains(folder)
                };
                !commands.is_empty()
                    && folders.iter().enumerate().all(is_one)
                    && commands.iter().all(|(_, command)| is_command(command))
            }
        };
        // Nothing can be done for nothing, so a zero is a mistake.
        let is_some = |most: Option<u64>| most != Some(0);
        let checks = [
            (NAME, is_text(&self.name, MOST_IN_A_NAME)),
            (
                GOAL,
                (self.goal.as_ref()).is_none_or(|goal| is_text(goal, MOST_IN_A_GOAL)),
            ),
            (FOLDERS, self.folders.iter().all(is_folder)),
            (TEAM, agents.clone().all(|name| is_name(name))),
            (PROVIDERS, providers.clone().all(is_provider)),
            (
                TASKS_AT_ONCE,
                (self.tasks_at_once).is_none_or(|most| (1..=MOST_AT_ONCE).contains(&most)),
            ),
            (BUDGET_USD, is_some(self.budget.microusd)),
            (BUDGET_TOKENS, is_some(self.budget.tokens)),
            (TASK_BUDGET_USD, is_some(self.task_budget.microusd)),
            (TASK_BUDGET_TOKENS, is_some(self.task_budget.tokens)),
            (COORDINATOR, self.coordinator.as_deref().is_none_or(is_name)),
            (CHECKER, self.checker.as_deref().is_none_or(is_name)),
            (CHECK, self.check.as_ref().is_none_or(are_commands)),
            (
                CHECK_TRIES,
                self.check_tries.is_none_or(|most| most <= MOST_TRIES),
            ),
            (
                CHECK_MINUTES,
                (self.check_minutes).is_none_or(|most| (1..=MOST_MINUTES).contains(&most)),
            ),
        ];
        let wrong = checks.into_iter().find(|(_, is_right)| !is_right);
        wrong.map(|(setting, _)| setting)
    }

    /// `text`, when it reads as this project.
    fn read_back(&self, text: String) -> Result<String, ProjectFileError> {
        if let Some(setting) = self.first_wrong() {
            let takes = takes(setting);
            return Err(ProjectFileErrorKind::Wrong { setting, takes }.into());
        }
        let is_same = Self::parse(&text, &self.name).is_ok_and(|read| {
            // A line ends as the others in the file do, and what is not known
            // stays, whatever the form made of it.
            is_same_text(&read.instructions, &self.instructions) && {
                let project = Self {
                    instructions: read.instructions.clone(),
                    unknown: read.unknown.clone(),
                    ..self.clone()
                };
                read == project
            }
        });
        match is_same {
            true => Ok(text),
            false => Err(ProjectFileErrorKind::LaidOutOtherwise.into()),
        }
    }
}

/// An amount in dollars, in micro-USD.
fn dollars_in(value: &Value) -> Option<u64> {
    let dollars = value.as_f64()?;
    (0.0..=MOST_DOLLARS)
        .contains(&dollars)
        .then(|| dollars_to_microusd(dollars))
}

/// An amount in micro-USD as a person writes it in dollars: `5`, `2.50`.
fn dollars(microusd: u64) -> String {
    let (whole, rest) = (microusd / 1_000_000, microusd % 1_000_000);
    match rest {
        0 => whole.to_string(),
        cents if cents % 10_000 == 0 => format!("{whole}.{:02}", cents / 10_000),
        rest => format!("{whole}.{rest:06}")
            .trim_end_matches('0')
            .to_string(),
    }
}

const fn takes(setting: &str) -> ProjectTakes {
    match setting.as_bytes() {
        b"folders" => ProjectTakes::Folders,
        b"team" => ProjectTakes::Agents,
        b"providers" => ProjectTakes::Providers,
        b"tasks_at_once" => ProjectTakes::Number { most: MOST_AT_ONCE },
        b"worktrees" | b"coordinator_asks" => ProjectTakes::YesOrNo,
        b"coordinator" | b"checker" => ProjectTakes::Agent,
        b"check" => ProjectTakes::Commands,
        b"check_tries" => ProjectTakes::UpTo { most: MOST_TRIES },
        b"check_minutes" => ProjectTakes::Number { most: MOST_MINUTES },
        b"budget_usd" | b"task_budget_usd" => ProjectTakes::Dollars,
        b"budget_tokens" | b"task_budget_tokens" => ProjectTakes::Tokens,
        _ => ProjectTakes::Line,
    }
}

/// Why a text is not a project's file.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ProjectFileError {
    /// The line it is in, counted from 1, when that is known.
    pub line: Option<usize>,
    /// What is wrong.
    pub kind: ProjectFileErrorKind,
}

/// What is wrong with a project's file.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProjectFileErrorKind {
    /// It does not begin with a line `---`, so it has no settings.
    NoSettings,
    /// The settings do not end: there is no second line `---`.
    NotClosed,
    /// The settings can't be read as YAML.
    NotReadable {
        /// What the reader said.
        reason: String,
    },
    /// A setting has a value it can't have.
    Wrong {
        /// Which one.
        setting: &'static str,
        /// What it takes.
        takes: ProjectTakes,
    },
    /// The file can be read, and its settings are laid out in a way that
    /// can't be changed one by one. The text itself can.
    LaidOutOtherwise,
}

/// What a setting of a project takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProjectTakes {
    /// Text in one line, and not too long.
    Line,
    /// Whole paths of folders, or paths that begin with `~`.
    Folders,
    /// The names of agents.
    Agents,
    /// The name of one agent.
    Agent,
    /// The names of providers in the configuration, and not addresses.
    Providers,
    /// A whole number from 1 on.
    Number {
        /// The highest.
        most: u8,
    },
    /// A whole number from 0 on.
    UpTo {
        /// The highest.
        most: u8,
    },
    /// A command in one line, or one for each of the project's folders by its
    /// name.
    Commands,
    /// `true` or `false`.
    YesOrNo,
    /// An amount in dollars, more than nothing.
    Dollars,
    /// A number of tokens, from 1 on.
    Tokens,
}

impl From<ProjectFileErrorKind> for ProjectFileError {
    fn from(kind: ProjectFileErrorKind) -> Self {
        Self { line: None, kind }
    }
}

impl From<NoSettings> for ProjectFileError {
    fn from(why: NoSettings) -> Self {
        match why {
            NoSettings::NoBeginning => Self {
                line: Some(1),
                kind: ProjectFileErrorKind::NoSettings,
            },
            NoSettings::NoEnd => ProjectFileErrorKind::NotClosed.into(),
            NoSettings::NotReadable { line, reason } => Self {
                line,
                kind: ProjectFileErrorKind::NotReadable { reason },
            },
        }
    }
}

impl fmt::Display for ProjectTakes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Line => f.write_str("a short text in one line"),
            Self::Folders => {
                f.write_str("a list of folders with their whole paths, such as [~/code/shop]")
            }
            Self::Agents => f.write_str("a list of your agents, such as [builder, reviewer]"),
            Self::Agent => f.write_str("the name of one of your agents, such as lead"),
            Self::Providers => {
                f.write_str("a list of your providers by their names, not their addresses")
            }
            Self::Number { most } => write!(f, "a whole number from 1 to {most}"),
            Self::UpTo { most } => write!(f, "a whole number from 0 to {most}"),
            Self::Commands => f.write_str(
                "a command, such as npm test, or one for each folder by its name, such as \
                 {server: cargo test, client: npm test}",
            ),
            Self::YesOrNo => f.write_str("true or false"),
            Self::Dollars => f.write_str("an amount in dollars, such as 5 or 2.50"),
            Self::Tokens => f.write_str("a number of tokens, such as 2000000"),
        }
    }
}

impl fmt::Display for ProjectFileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(line) = self.line {
            write!(f, "line {line}: ")?;
        }
        match &self.kind {
            ProjectFileErrorKind::NoSettings => {
                f.write_str("the file has to begin with its settings, between two lines `---`")
            }
            ProjectFileErrorKind::NotClosed => {
                f.write_str("the settings have no end: a second line `---` is missing")
            }
            ProjectFileErrorKind::NotReadable { reason } => {
                write!(f, "the settings can't be read: {reason}")
            }
            ProjectFileErrorKind::Wrong { setting, takes } => {
                write!(f, "`{setting}` takes {takes}")
            }
            ProjectFileErrorKind::LaidOutOtherwise => f.write_str(
                "the settings are laid out in a way that can't be changed one by one: \
                 change the text itself",
            ),
        }
    }
}

impl std::error::Error for ProjectFileError {}

#[cfg(test)]
mod tests {
    use super::*;

    const STATS: &str = "---
# For the talk in January.
name: stats-lib 1.0
goal: Ship 1.0.   # soon
folders:
  - ~/code/stats-lib
  - ~/code/docs, old
team: builder, reviewer
providers: [local, chatgpt/gpt-6-luna]
tasks_at_once: 3
budget_usd: 20.0
task_budget_usd: 2.5
task_budget_tokens: 2000000
links: [paper.pdf]
---

One change for each pull request.
";

    #[test]
    fn a_file_says_what_the_project_is() {
        let project = ProjectFile::parse(STATS, "stats-lib").expect("it can be read");
        assert_eq!(project.name, "stats-lib 1.0");
        assert_eq!(project.goal.as_deref(), Some("Ship 1.0."));
        let home = Path::new("/home/dana");
        let folders = ["/home/dana/code/stats-lib", "/home/dana/code/docs, old"];
        assert_eq!(project.folders_at(home), folders.map(PathBuf::from));
        assert!(project.has_on_its_team("builder") && !project.has_on_its_team("scout"));
        assert_eq!(project.tasks_at_once, Some(3));
        assert!(project.worktrees);
        let all = (project.budget.microusd, project.budget.tokens);
        assert_eq!(all, (Some(20_000_000), None));
        let each = (project.task_budget.microusd, project.task_budget.tokens);
        assert_eq!(each, (Some(2_500_000), Some(2_000_000)));
        assert_eq!(project.instructions, "One change for each pull request.");
        assert_eq!(project.unknown, ["links"]);

        assert!(project.may_be_seen_by("local"));
        assert!(project.may_be_seen_by("local/another"));
        assert!(project.may_be_seen_by("chatgpt/gpt-6-luna"));
        assert!(!project.may_be_seen_by("chatgpt"));
        assert!(!project.may_be_seen_by("chatgpt/another"));

        let bare = ProjectFile::parse("---\n---\n", "tea-shop").expect("it can be read");
        assert_eq!(bare, ProjectFile::new("tea-shop"));
        assert!(bare.may_be_seen_by("anybody") && bare.has_on_its_team("anybody"));
        let nobody = ProjectFile::parse("---\nproviders: []\n---\n", "x").expect("read");
        assert!(!nobody.may_be_seen_by("local"));
    }

    #[test]
    fn what_is_wrong_is_said_with_its_line() {
        for (line, says) in [
            (
                "name: \"\"",
                "line 2: `name` takes a short text in one line",
            ),
            (
                "folders: [code/shop]",
                "line 2: `folders` takes a list of folders",
            ),
            (
                "team: [Dana Scully]",
                "line 2: `team` takes a list of your agents",
            ),
            (
                "providers: [\"https://x.example\"]",
                "line 2: `providers` takes a list",
            ),
            (
                "tasks_at_once: 0",
                "line 2: `tasks_at_once` takes a whole number from 1 to 16",
            ),
            (
                "tasks_at_once: 300",
                "line 2: `tasks_at_once` takes a whole number",
            ),
            (
                "worktrees: often",
                "line 2: `worktrees` takes true or false",
            ),
            (
                "budget_usd: 0",
                "line 2: `budget_usd` takes an amount in dollars",
            ),
            ("budget_usd: -1", "line 2: `budget_usd` takes an amount"),
            ("task_budget_usd: .nan", "line 2: `task_budget_usd` takes"),
            (
                "task_budget_tokens: 1.5",
                "line 2: `task_budget_tokens` takes a number of tokens",
            ),
            (
                "coordinator: Dana Scully",
                "line 2: `coordinator` takes the name of one of your agents",
            ),
            (
                "coordinator_asks: often",
                "line 2: `coordinator_asks` takes true or false",
            ),
            ("team: [a", "line 2: the settings can't be read"),
        ] {
            let error = ProjectFile::parse(&format!("---\n{line}\n---\n"), "x");
            let error = error.expect_err(line).to_string();
            assert!(error.starts_with(says), "{line}: {error}");
        }
        let error = ProjectFile::parse("Just text.", "x").expect_err("no settings");
        assert_eq!(error.kind, ProjectFileErrorKind::NoSettings);
    }

    #[test]
    fn a_check_is_one_command_or_one_for_each_folder() {
        let read = |check: &str| {
            let folders = "folders: [~/code/server, ~/code/client, ~/old/client]";
            ProjectFile::parse(&format!("---\n{folders}\n{check}\n---\n"), "x")
        };
        let server = Path::new("~/code/server");
        let one = read("check: cargo test  # all of it").expect("read");
        assert_eq!(one.check_in(server), Some("cargo test"));
        let each = "check:\n  server: cargo test\n  ~/old/client: 'npm test, twice'";
        let mut each = read(each).expect("read");
        assert_eq!(each.check_in(server), Some("cargo test"));
        assert_eq!(each.check_in(Path::new("~/code/client")), None);
        let old = Path::new("~/old/client");
        assert_eq!(each.check_in(old), Some("npm test, twice"));
        (each.check_tries, each.check_minutes) = (Some(0), Some(60));
        each.checker = Some("reviewer".to_string());
        let text = each.to_text().expect("written");
        assert!(text.contains("\ncheck_tries: 0\n"), "{text}");
        assert_eq!(ProjectFile::parse(&text, "x"), Ok(each));

        for wrong in [
            "check: ''",
            "check: 12",
            "check: [cargo, test]",
            "check: {}",
            "check: {sever: cargo test}",
            "check: {client: npm test}",
            "check: {server: a, ~/code/server: b}",
            "check_tries: 6",
            "check_minutes: 0",
        ] {
            let error = read(wrong).expect_err(wrong).to_string();
            let name = wrong.split(':').next().unwrap_or_default();
            let says = format!("line 3: `{name}` takes");
            assert!(error.starts_with(&says), "{wrong}: {error}");
        }
    }

    #[test]
    fn a_form_changes_the_lines_it_changed_and_no_other() {
        let mut project = ProjectFile::parse(STATS, "stats-lib").expect("it can be read");
        assert_eq!(project.written_into(STATS).expect("written"), STATS);

        project.goal = Some("Ship 1.0: \"soon\"".to_string());
        project.folders.truncate(1);
        project.team = None;
        project.worktrees = false;
        project.budget.microusd = Some(22_250_000);
        project.task_budget.tokens = None;
        let changed = project.written_into(STATS).expect("written");
        assert_eq!(
            changed,
            "---
# For the talk in January.
name: stats-lib 1.0
goal: 'Ship 1.0: \"soon\"'   # soon
folders: [~/code/stats-lib]
providers: [local, chatgpt/gpt-6-luna]
tasks_at_once: 3
worktrees: false
budget_usd: 22.25
task_budget_usd: 2.5
links: [paper.pdf]
---

One change for each pull request.
"
        );
        let windows = STATS.replace('\n', "\r\n");
        let changed = project.written_into(&windows).expect("written");
        assert_eq!(
            changed.matches('\n').count(),
            changed.matches("\r\n").count()
        );
    }

    #[test]
    fn what_was_written_reads_back() {
        let mut project = ProjectFile::new("Tea: shop, #1");
        assert_eq!(
            project.to_text().expect("written"),
            "---\nname: 'Tea: shop, #1'\n---\n"
        );
        project.folders = vec!["~/tea, shop".into(), "~".into()];
        project.providers = Some(Vec::new());
        project.budget.microusd = Some(1);
        project.task_budget.microusd = Some(1_500_100);
        project.task_budget.tokens = Some(u64::MAX);
        project.instructions = "Be kind.\n\n---\nAnd brief.".to_string();
        let text = project.to_text().expect("written");
        assert!(text.contains("\nbudget_usd: 0.000001\n"), "{text}");
        assert!(text.contains("\ntask_budget_usd: 1.5001\n"), "{text}");
        assert!(!text.contains("coordinator"), "{text}");
        assert_eq!(ProjectFile::parse(&text, "x"), Ok(project.clone()));
        project.coordinator = Some("lead".to_string());
        project.coordinator_asks = true;
        let text = project.to_text().expect("written");
        assert!(
            text.contains("\ncoordinator: lead\ncoordinator_asks: true\n"),
            "{text}"
        );
        assert_eq!(ProjectFile::parse(&text, "x"), Ok(project.clone()));

        project.folders = vec!["tea".into()];
        let error = project.to_text().expect_err("no whole path");
        assert!(
            matches!(error.kind, ProjectFileErrorKind::Wrong { setting, .. } if setting == FOLDERS)
        );
    }
}
