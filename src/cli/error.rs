//! CLI-specific error types.
//!
//! Maps library errors to user-facing CLI errors with appropriate exit codes.

use crate::error::ActonAIError;
use crate::memory::PersistenceError;
use crate::remedy::Remedy;
use std::fmt;

/// Exit codes for the CLI.
pub mod exit_code {
    /// Successful execution.
    pub const SUCCESS: i32 = 0;
    /// Runtime error (provider down, session not found, job failed).
    pub const RUNTIME_ERROR: i32 = 1;
    // Note: exit code 2 is used by clap for usage errors automatically.
    /// The audit trail's hash chain does not verify.
    ///
    /// Distinct from a plain runtime error so a monitor can tell "the check
    /// could not run" from "the check ran and the evidence has been altered".
    /// The second one is an incident.
    pub const AUDIT_CHAIN_BROKEN: i32 = 3;
    /// The configuration or the request is wrong: no provider, a bad config
    /// file, a job or session that does not exist, no input. Running it
    /// again unchanged fails the same way.
    pub const CONFIGURATION: i32 = 4;
    /// The model provider could not be reached or failed. The run says
    /// nothing about the agent, and running it again may work.
    pub const PROVIDER: i32 = 5;
    /// The run was stopped at a limit it was given: its tool rounds or a
    /// spending cap.
    pub const LIMIT_REACHED: i32 = 6;
    /// The model finished without an answer: an empty reply, or not the
    /// structured answer the job asked for.
    pub const NO_ANSWER: i32 = 7;
    /// An evaluation ran to the end and its answers did not meet the bar it
    /// was given: a pass rate, or a comparison with a baseline.
    pub const EVAL_FAILED: i32 = 8;
    /// The run was stopped because it was making no progress: the model
    /// kept repeating the same tool calls and getting the same results.
    ///
    /// Apart from [`LIMIT_REACHED`] on purpose. A run at its round limit was
    /// working and may need more rounds. A run stopped here was not, and
    /// more rounds would not have helped.
    pub const NO_PROGRESS: i32 = 9;
    /// A provider uses a ChatGPT plan and nobody is signed in, or signing
    /// in did not finish. Only a person can fix it, in a browser, so a
    /// script should stop and say so instead of trying again.
    pub const SIGN_IN_REQUIRED: i32 = 10;
}

/// What kind of failure a [`CliError`] is, as a script needs to know it.
///
/// A harness that runs the CLI many times has to tell a run that failed
/// because of the agent from one that failed because of what it ran on. The
/// class decides the exit code and is named in the `--json` error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FailureClass {
    /// Not one of the others.
    Runtime,
    /// The audit trail's hash chain does not verify.
    AuditChainBroken,
    /// The configuration or the request is wrong.
    Configuration,
    /// The model provider could not be reached or failed.
    Provider,
    /// The run was stopped at a limit it was given.
    LimitReached,
    /// The model finished without an answer: an empty reply, or not the
    /// structured answer asked for.
    NoAnswer,
    /// An evaluation ran and its answers did not meet the bar.
    EvalFailed,
    /// The run was stopped because the model kept repeating itself.
    NoProgress,
    /// A person has to sign in with ChatGPT first.
    SignInRequired,
    /// A signal, such as Ctrl+C, ended the run. It holds the exit code: 128
    /// and the signal's number.
    Interrupted(i32),
}

impl FailureClass {
    /// The exit code a failure of this class ends the process with.
    #[must_use]
    pub fn exit_code(self) -> i32 {
        match self {
            Self::Runtime => exit_code::RUNTIME_ERROR,
            Self::AuditChainBroken => exit_code::AUDIT_CHAIN_BROKEN,
            Self::Configuration => exit_code::CONFIGURATION,
            Self::Provider => exit_code::PROVIDER,
            Self::LimitReached => exit_code::LIMIT_REACHED,
            Self::NoAnswer => exit_code::NO_ANSWER,
            Self::EvalFailed => exit_code::EVAL_FAILED,
            Self::NoProgress => exit_code::NO_PROGRESS,
            Self::SignInRequired => exit_code::SIGN_IN_REQUIRED,
            Self::Interrupted(code) => code,
        }
    }

    /// The name of this class in the `--json` error.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Runtime => "runtime",
            Self::AuditChainBroken => "audit_chain_broken",
            Self::Configuration => "configuration",
            Self::Provider => "provider",
            Self::LimitReached => "limit_reached",
            Self::NoAnswer => "no_answer",
            Self::EvalFailed => "eval_failed",
            Self::NoProgress => "no_progress",
            Self::SignInRequired => "sign_in_required",
            Self::Interrupted(_) => "interrupted",
        }
    }
}

/// CLI error with an associated exit code.
#[derive(Debug)]
pub struct CliError {
    /// The specific error that occurred.
    pub kind: CliErrorKind,
}

/// Specific CLI error types.
///
/// Marked `#[non_exhaustive]` so new failure kinds can be added without
/// breaking downstream `match`es.
#[derive(Debug)]
#[non_exhaustive]
pub enum CliErrorKind {
    /// Configuration error (bad config file, missing provider, etc.).
    Configuration(String),
    /// What was asked for cannot be done as asked, and no config file has
    /// a say in it: a flag that is missing or wrong, a file named on the
    /// command line that cannot be used.
    ///
    /// Fails like [`Configuration`](Self::Configuration), since running it
    /// again unchanged ends the same way, but is reported in its own words
    /// alone: pointing at `acton-ai.toml` would send the reader to a file
    /// that has nothing to do with it.
    Request(String),
    /// Session not found by name.
    SessionNotFound {
        name: String,
        /// Existing session names (for "did you mean?" suggestions and
        /// listing).
        available: Vec<String>,
        /// Closest-match suggestion derived from `available` via strsim.
        suggestion: Option<String>,
    },
    /// Session already exists (when --create is not appropriate).
    SessionAlreadyExists { name: String },
    /// Job not found by name.
    JobNotFound {
        name: String,
        available: Vec<String>,
    },
    /// LLM provider is unavailable or failed.
    ProviderUnavailable { reason: String },
    /// A provider uses a ChatGPT plan and cannot be used until a person
    /// signs in, or a sign-in did not finish.
    SignInRequired {
        /// What is in the way, as a sentence.
        reason: String,
    },
    /// A signal ended the run before it was done.
    Interrupted {
        /// The exit code: 128 and the signal's number.
        code: i32,
    },
    /// I/O error (stdin read failure, etc.).
    Io(std::io::Error),
    /// Persistence/database error.
    Persistence(String),
    /// Framework error from the ActonAI library.
    Framework(ActonAIError),
    /// No input provided (neither --message nor stdin).
    NoInput,
    /// No config file names a provider and the environment does not settle
    /// one.
    NoProvider {
        /// Whether `OPENAI_API_KEY` is set, which changes the next step.
        openai_key: bool,
    },
    /// Something failed after the command had already printed its answer.
    ///
    /// The answer stands and is on stdout. The command still fails, with the
    /// failure inside, because part of what was asked for did not happen.
    AfterAnswer(Box<CliError>),
    /// An evaluation ran to the end and did not meet the bar it was given.
    EvalFailed {
        /// Each bar that was missed, as a sentence.
        reasons: Vec<String>,
    },
    /// An evaluation missed its bar, and the runs the provider failed
    /// could account for all of it.
    EvalUndecided {
        /// The bar that was missed and why that settles nothing.
        reasons: Vec<String>,
    },
    /// The audit trail's hash chain is broken at a specific entry.
    AuditChainBroken {
        /// The trail that was checked.
        path: std::path::PathBuf,
        /// The first break found, walking from the genesis entry forward.
        break_found: crate::audit::ChainBreak,
    },
}

impl CliError {
    /// Returns the exit code for this error.
    #[must_use]
    pub fn exit_code(&self) -> i32 {
        self.class().exit_code()
    }

    /// Wraps a failure that happened after the answer was printed.
    #[must_use]
    pub fn after_answer(failure: Self) -> Self {
        Self {
            kind: CliErrorKind::AfterAnswer(Box::new(failure)),
        }
    }

    /// Whether the command's answer is already on stdout.
    ///
    /// When it is, the failure is reported on stderr only: stdout holds one
    /// result, and that result names what went wrong itself.
    #[must_use]
    pub fn answer_was_printed(&self) -> bool {
        matches!(self.kind, CliErrorKind::AfterAnswer(_))
    }

    /// What kind of failure this is.
    #[must_use]
    pub fn class(&self) -> FailureClass {
        use crate::error::ActonAIErrorKind as Kind;
        match &self.kind {
            CliErrorKind::AfterAnswer(failure) => failure.class(),
            CliErrorKind::AuditChainBroken { .. } => FailureClass::AuditChainBroken,
            CliErrorKind::EvalFailed { .. } => FailureClass::EvalFailed,
            CliErrorKind::Configuration(_)
            | CliErrorKind::Request(_)
            | CliErrorKind::SessionNotFound { .. }
            | CliErrorKind::SessionAlreadyExists { .. }
            | CliErrorKind::JobNotFound { .. }
            | CliErrorKind::NoInput
            | CliErrorKind::NoProvider { .. } => FailureClass::Configuration,
            CliErrorKind::ProviderUnavailable { .. } | CliErrorKind::EvalUndecided { .. } => {
                FailureClass::Provider
            }
            CliErrorKind::SignInRequired { .. } => FailureClass::SignInRequired,
            CliErrorKind::Interrupted { code } => FailureClass::Interrupted(*code),
            CliErrorKind::Framework(error) => match &error.kind {
                Kind::Configuration { .. } => FailureClass::Configuration,
                Kind::SignInRequired { .. } => FailureClass::SignInRequired,
                Kind::ProviderError { .. }
                | Kind::StreamError { .. }
                | Kind::AllProvidersFailed { .. } => FailureClass::Provider,
                Kind::BudgetExceeded { .. }
                | Kind::TokenCapReached { .. }
                | Kind::TokenCapWouldBeExceeded { .. }
                | Kind::SignInTokenCapReached { .. }
                | Kind::SignInTokenCapWouldBeExceeded { .. }
                | Kind::ToolRoundsExceeded { .. }
                | Kind::ToolCallCutOff {
                    reached_limit: true,
                    ..
                } => FailureClass::LimitReached,
                Kind::NoProgress { .. } => FailureClass::NoProgress,
                Kind::Extraction { .. }
                | Kind::EmptyAnswer { .. }
                | Kind::ToolCallCutOff { .. } => FailureClass::NoAnswer,
                _ => FailureClass::Runtime,
            },
            CliErrorKind::Io(_) | CliErrorKind::Persistence(_) => FailureClass::Runtime,
        }
    }

    /// The failure as the one JSON object `--json` prints for it.
    ///
    /// It carries the same `schemaVersion` as a response, so a reader tells
    /// the two apart by which of `error` and `stop_reason` is present.
    #[must_use]
    pub fn to_json(&self) -> serde_json::Value {
        let class = self.class();
        let mut error = serde_json::json!({
            "kind": class.name(),
            "message": self.to_string(),
            "exit_code": class.exit_code(),
        });
        if let Some(hint) = self.hint() {
            error["hint"] = hint.into();
        }
        serde_json::json!({ "schemaVersion": 2, "error": error })
    }

    /// Creates a configuration error.
    #[must_use]
    pub fn configuration(msg: impl Into<String>) -> Self {
        Self {
            kind: CliErrorKind::Configuration(msg.into()),
        }
    }

    /// Creates the error for a request that cannot be done as asked, for a
    /// reason no config file changes.
    ///
    /// The message is printed as it is, with no hint about config files.
    /// Use [`configuration`](Self::configuration) when the config file is
    /// where the fix goes.
    #[must_use]
    pub fn request(msg: impl Into<String>) -> Self {
        Self {
            kind: CliErrorKind::Request(msg.into()),
        }
    }

    /// Creates the error for a ChatGPT plan nobody is signed in to use.
    #[must_use]
    pub fn sign_in_required(reason: impl Into<String>) -> Self {
        Self {
            kind: CliErrorKind::SignInRequired {
                reason: reason.into(),
            },
        }
    }

    /// Creates a session not found error, computing a "did you mean?"
    /// suggestion from the list of existing sessions via Jaro-Winkler
    /// similarity.
    #[must_use]
    pub fn session_not_found(name: impl Into<String>, available: Vec<String>) -> Self {
        let name = name.into();
        let suggestion = closest_match(&name, &available, 0.75);
        Self {
            kind: CliErrorKind::SessionNotFound {
                name,
                available,
                suggestion,
            },
        }
    }

    /// Creates a session already exists error.
    #[must_use]
    pub fn session_already_exists(name: impl Into<String>) -> Self {
        Self {
            kind: CliErrorKind::SessionAlreadyExists { name: name.into() },
        }
    }

    /// Creates a job not found error.
    #[must_use]
    pub fn job_not_found(name: impl Into<String>, available: Vec<String>) -> Self {
        Self {
            kind: CliErrorKind::JobNotFound {
                name: name.into(),
                available,
            },
        }
    }

    /// Creates a provider unavailable error.
    #[must_use]
    pub fn provider_unavailable(reason: impl Into<String>) -> Self {
        Self {
            kind: CliErrorKind::ProviderUnavailable {
                reason: reason.into(),
            },
        }
    }

    /// Creates a no input error.
    #[must_use]
    pub fn no_input() -> Self {
        Self {
            kind: CliErrorKind::NoInput,
        }
    }

    /// Creates the error for an evaluation that missed its bar.
    #[must_use]
    pub fn eval_failed(reasons: Vec<String>) -> Self {
        Self {
            kind: CliErrorKind::EvalFailed { reasons },
        }
    }

    /// Creates the error for an evaluation that missed its bar only as far
    /// as the provider's failures can explain.
    #[must_use]
    pub fn eval_undecided(reasons: Vec<String>) -> Self {
        Self {
            kind: CliErrorKind::EvalUndecided { reasons },
        }
    }

    /// Creates the error for a run with no provider to talk to.
    #[must_use]
    pub fn no_provider(openai_key: bool) -> Self {
        Self {
            kind: CliErrorKind::NoProvider { openai_key },
        }
    }
}

impl CliError {
    /// Actionable advice rendered on a second, dim line after the primary
    /// `error: ...` line. Returns `None` when the error text already tells
    /// the user everything useful.
    #[must_use]
    pub fn hint(&self) -> Option<String> {
        self.hint_for(&crate::cli::program_name())
    }

    /// [`hint`](Self::hint) with the name to give the program in a command
    /// the reader is told to run.
    #[must_use]
    pub(crate) fn hint_for(&self, program: &str) -> Option<String> {
        match &self.kind {
            CliErrorKind::AfterAnswer(failure) => failure.hint_for(program),
            CliErrorKind::SessionNotFound {
                available,
                suggestion,
                ..
            } => {
                let mut parts = Vec::new();
                if let Some(s) = suggestion {
                    parts.push(format!("did you mean '{s}'?"));
                }
                if !available.is_empty() {
                    parts.push(format!(
                        "existing sessions: {}",
                        available.join(", ")
                    ));
                } else {
                    parts.push("pass --create to create a new session".to_string());
                }
                parts.push(format!("run `{program} session list` for details"));
                Some(parts.join("  "))
            }
            CliErrorKind::SessionAlreadyExists { .. } => Some(
                "pass a different --session name or drop --create to resume".to_string(),
            ),
            CliErrorKind::NoInput => Some(format!(
                "pipe input (`echo hi | {program} chat`) or pass `-m \"...\"`"
            )),
            CliErrorKind::SignInRequired { .. } => Some(sign_in_with(program)),
            CliErrorKind::ProviderUnavailable { .. } => Some(
                "check the provider config in acton-ai.toml; run with `-vv` for details"
                    .to_string(),
            ),
            CliErrorKind::NoProvider { openai_key: true } => Some(format!(
                "OPENAI_API_KEY is set: run `{program} init --provider openai --model <model-id>` \
                 to write acton-ai.toml"
            )),
            CliErrorKind::NoProvider { openai_key: false } => Some(format!(
                "set ANTHROPIC_API_KEY and run again, or run `{program} init` to write \
                 acton-ai.toml for another provider"
            )),
            CliErrorKind::Configuration(_) => {
                Some("see acton-ai.toml search paths: ./acton-ai.toml then ~/.config/acton-ai/config.toml".to_string())
            }
            CliErrorKind::Framework(error) => said_beside(&error.remedies(), program),
            _ => None,
        }
    }
}

/// What a failure's own words leave out about the step to take. They name
/// the setting or the account for the other steps already.
fn said_beside(remedies: &[Remedy], program: &str) -> Option<String> {
    let limit = remedies.iter().find_map(|remedy| match remedy {
        Remedy::AllowMoreRepeats { setting } => setting.split_last(),
        _ => None,
    });
    remedies.iter().find_map(|remedy| match remedy {
        Remedy::SignIn { .. } => Some(sign_in_with(program)),
        Remedy::SayItDifferently => {
            let mut said = "the model was stuck, so sending the same request again is likely to \
                            end the same way: say what to try instead, or use a stronger model"
                .to_string();
            if let Some((name, table)) = limit {
                said.push_str(&format!(
                    ". `{name}` under [{}] in acton-ai.toml sets the limit, and 0 turns the \
                     check off",
                    table.join(".")
                ));
            }
            Some(said)
        }
        _ => None,
    })
}

fn sign_in_with(program: &str) -> String {
    format!("run `{program} login chatgpt` in a terminal on this machine; it opens your browser")
}

/// Return the closest string in `candidates` to `input` above `threshold`,
/// measured by Jaro-Winkler similarity. Returns `None` when nothing is
/// close enough.
fn closest_match(input: &str, candidates: &[String], threshold: f64) -> Option<String> {
    candidates
        .iter()
        .map(|c| (c.clone(), strsim::jaro_winkler(input, c)))
        .filter(|(_, score)| *score >= threshold)
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(c, _)| c)
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            CliErrorKind::AfterAnswer(failure) => write!(f, "{failure}"),
            CliErrorKind::Configuration(msg) => write!(f, "configuration error: {msg}"),
            CliErrorKind::Request(msg) => write!(f, "{msg}"),
            CliErrorKind::SessionNotFound { name, .. } => {
                write!(f, "session '{name}' not found")
            }
            CliErrorKind::SessionAlreadyExists { name } => {
                write!(f, "session '{name}' already exists")
            }
            CliErrorKind::JobNotFound { name, available } => {
                if available.is_empty() {
                    write!(f, "job '{name}' not found; no jobs defined in config")
                } else {
                    write!(
                        f,
                        "job '{name}' not found; available jobs: {}",
                        available.join(", ")
                    )
                }
            }
            CliErrorKind::ProviderUnavailable { reason } => {
                write!(f, "provider unavailable: {reason}")
            }
            CliErrorKind::SignInRequired { reason } => write!(f, "{reason}"),
            CliErrorKind::Interrupted { .. } => {
                write!(f, "{}", ActonAIError::turn_cancelled())
            }
            CliErrorKind::Io(err) => write!(f, "I/O error: {err}"),
            CliErrorKind::Persistence(msg) => write!(f, "persistence error: {msg}"),
            CliErrorKind::Framework(err) => write!(f, "{err}"),
            CliErrorKind::NoInput => {
                write!(f, "no input provided; use --message or pipe via stdin")
            }
            CliErrorKind::EvalFailed { reasons } => {
                write!(f, "the evaluation did not pass: {}", reasons.join("; "))
            }
            CliErrorKind::EvalUndecided { reasons } => {
                write!(
                    f,
                    "the evaluation could not be judged: {}",
                    reasons.join("; ")
                )
            }
            CliErrorKind::NoProvider { .. } => write!(
                f,
                "no model provider is configured: there is no acton-ai.toml here or in \
                 ~/.config/acton-ai, and no API key in the environment settles one"
            ),
            CliErrorKind::AuditChainBroken { path, break_found } => {
                write!(
                    f,
                    "the audit trail at {} does not verify: {break_found}",
                    path.display()
                )
            }
        }
    }
}

impl std::error::Error for CliError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match &self.kind {
            CliErrorKind::Io(err) => Some(err),
            CliErrorKind::Framework(err) => Some(err),
            CliErrorKind::AfterAnswer(failure) => Some(failure.as_ref()),
            _ => None,
        }
    }
}

impl From<ActonAIError> for CliError {
    fn from(err: ActonAIError) -> Self {
        Self {
            kind: CliErrorKind::Framework(err),
        }
    }
}

impl From<PersistenceError> for CliError {
    fn from(err: PersistenceError) -> Self {
        Self {
            kind: CliErrorKind::Persistence(err.to_string()),
        }
    }
}

impl From<std::io::Error> for CliError {
    fn from(err: std::io::Error) -> Self {
        Self {
            kind: CliErrorKind::Io(err),
        }
    }
}

impl From<crate::job::JobError> for CliError {
    fn from(error: crate::job::JobError) -> Self {
        error.kind.into()
    }
}

impl From<crate::job::JobErrorKind> for CliError {
    fn from(kind: crate::job::JobErrorKind) -> Self {
        use crate::job::JobErrorKind;

        match kind {
            JobErrorKind::NoSuchJob { name, available } => Self::job_not_found(name, available),
            JobErrorKind::NoInput => Self::no_input(),
            JobErrorKind::Engine(error) => error.into(),
            JobErrorKind::SignInRequired { provider, why } => Self::sign_in_required(format!(
                "provider '{provider}' uses your ChatGPT plan, and {why}"
            )),
            JobErrorKind::NoWorkspace { path, why } => Self::request(format!(
                "cannot use '{}' as the workspace: {why}",
                path.display()
            )),
            JobErrorKind::PromptNotRead { .. }
            | JobErrorKind::AnswerFileNotRead { .. }
            | JobErrorKind::AnswerFileInvalid { .. }
            | JobErrorKind::UnknownTool { .. } => Self::configuration(kind.to_string()),
            JobErrorKind::FactsNotRead { .. }
            | JobErrorKind::Busy { .. }
            | JobErrorKind::SameRun
            | JobErrorKind::Stopping => Self::request(kind.to_string()),
        }
    }
}

impl From<crate::record::writer::RecordError> for CliError {
    fn from(error: crate::record::writer::RecordError) -> Self {
        Self::request(error.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accounting::BudgetScope;

    #[test]
    fn each_kind_of_failure_has_its_own_exit_code() {
        let cases: [(CliError, FailureClass, i32); 7] = [
            (
                CliError::configuration("bad"),
                FailureClass::Configuration,
                4,
            ),
            (
                CliError::job_not_found("nope", Vec::new()),
                FailureClass::Configuration,
                4,
            ),
            (
                ActonAIError::provider_error("down").into(),
                FailureClass::Provider,
                5,
            ),
            (
                ActonAIError::tool_rounds_exceeded(3).into(),
                FailureClass::LimitReached,
                6,
            ),
            (
                ActonAIError::budget_exceeded(BudgetScope::Total, 1, 2).into(),
                FailureClass::LimitReached,
                6,
            ),
            (
                ActonAIError::prompt_failed("anything else").into(),
                FailureClass::Runtime,
                1,
            ),
            (
                std::io::Error::other("disk").into(),
                FailureClass::Runtime,
                1,
            ),
        ];

        for (error, class, code) in cases {
            assert_eq!(error.class(), class, "{error}");
            assert_eq!(error.exit_code(), code, "{error}");
        }
    }

    #[test]
    fn the_json_error_names_the_class_the_message_and_the_code() {
        let error = CliError::no_input();

        let json = error.to_json();

        assert_eq!(json["schemaVersion"], 2);
        assert_eq!(json["error"]["kind"], "configuration");
        assert_eq!(json["error"]["exit_code"], 4);
        assert_eq!(json["error"]["message"], error.to_string());
        assert!(json["error"]["hint"].is_string());
    }

    #[test]
    fn a_wrong_request_fails_like_a_wrong_config_without_pointing_at_the_config_file() {
        let request = CliError::request("refusing to delete session 'work' without --force");
        let config = CliError::configuration("unknown job tool 'nope'");

        assert_eq!(request.class(), FailureClass::Configuration);
        assert_eq!(request.exit_code(), config.exit_code());
        assert_eq!(
            request.to_string(),
            "refusing to delete session 'work' without --force"
        );
        assert_eq!(request.hint(), None);
        assert_eq!(request.to_json()["error"].get("hint"), None);
        assert!(config
            .hint()
            .is_some_and(|hint| hint.contains("acton-ai.toml")));
    }

    #[test]
    fn a_command_to_run_next_names_the_program_as_it_was_started() {
        let cases = [
            (CliError::no_input(), "acton-ai-dev chat"),
            (CliError::no_provider(true), "`acton-ai-dev init --provider"),
            (CliError::no_provider(false), "`acton-ai-dev init`"),
            (
                CliError::session_not_found("work", Vec::new()),
                "`acton-ai-dev session list`",
            ),
            (
                CliError::after_answer(CliError::no_input()),
                "acton-ai-dev chat",
            ),
        ];

        for (error, command) in cases {
            let hint = error.hint_for("acton-ai-dev").expect("a next step");
            assert!(hint.contains(command), "{hint}");
        }
    }

    #[test]
    fn a_failure_with_no_advice_leaves_the_hint_out() {
        let error: CliError = ActonAIError::tool_rounds_exceeded(3).into();

        assert_eq!(error.to_json()["error"].get("hint"), None);
    }
}
