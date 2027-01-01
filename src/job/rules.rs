//! The rules one job runs under, read from its configuration.
//!
//! Plain functions: a job's definition and what a run lays over it go in,
//! and what every input is run with comes out. Settled once, so each run of
//! a job gets the same. Who approves a call, and the folder the tools work
//! in, are settled by the start of the runtime.

use std::fmt;
use std::path::{Path, PathBuf};

use super::error::{AnswerFileHolds, JobError, JobErrorKind};
use crate::config::{ActonAIConfig, JobConfig};
use crate::extract::{AnswerSpec, StructuredSpec};
use crate::llm::SamplingParams;
use crate::prompt::CHAT_MAX_TOOL_ROUNDS;
use crate::tools::builtins::{BuiltinTools, CHANGES_BY_THE_DAY};

/// The job name that stands for the interactive chat, where the config
/// defines no job of that name. It is what a chat turn's record has as
/// `meta.job`, so the cases made from chat turns run as this job.
const CHAT_JOB: &str = "chat";

/// What a program asks for in place of what the job's definition says.
///
/// What is not named here is as the job has it, and what the job does not
/// say is as its provider has it.
#[derive(Debug, Clone, Default)]
#[must_use]
pub struct JobOverrides {
    pub(crate) provider: Option<String>,
    pub(crate) sampling: SamplingParams,
    pub(crate) max_tokens: Option<u32>,
    pub(crate) max_rounds: Option<usize>,
    pub(crate) answer: Option<AnswerFile>,
}

impl JobOverrides {
    /// Asks the provider of this name.
    pub fn provider(mut self, name: impl Into<String>) -> Self {
        self.provider = Some(name.into());
        self
    }

    /// Lays these settings over the job's own, one by one.
    pub fn sampling(mut self, sampling: SamplingParams) -> Self {
        self.sampling = sampling;
        self
    }

    /// Generates at most this many tokens in each model call.
    pub const fn max_tokens(mut self, most: u32) -> Self {
        self.max_tokens = Some(most);
        self
    }

    /// Takes at most this many tool rounds.
    pub const fn max_rounds(mut self, most: usize) -> Self {
        self.max_rounds = Some(most);
        self
    }

    /// Has the answer satisfy the JSON Schema in `file`, whatever shape the
    /// job asks for itself. A relative path starts in the current folder.
    pub fn schema(mut self, file: impl Into<PathBuf>) -> Self {
        self.answer = Some(AnswerFile::Schema(file.into()));
        self
    }

    /// Has the answer propose to call one of the tools in `file`, a JSON
    /// array of them, whatever shape the job asks for itself. Nothing runs
    /// the call, and the job has no other tools. A relative path starts in
    /// the current folder.
    pub fn proposals(mut self, file: impl Into<PathBuf>) -> Self {
        self.answer = Some(AnswerFile::Proposals(file.into()));
        self
    }

    /// These with `over` laid over them, setting by setting.
    pub(crate) fn with(self, over: Self) -> Self {
        Self {
            provider: over.provider.or(self.provider),
            sampling: self.sampling.merge_with(&over.sampling),
            max_tokens: over.max_tokens.or(self.max_tokens),
            max_rounds: over.max_rounds.or(self.max_rounds),
            answer: over.answer.or(self.answer),
        }
    }
}

/// A file that says what shape an answer has.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AnswerFile {
    /// A JSON Schema for the final answer.
    Schema(PathBuf),
    /// A JSON array of tools, one of which the answer proposes to call.
    Proposals(PathBuf),
}

/// One job's rules, settled.
#[derive(Debug)]
pub(crate) struct Rules {
    /// The job's name.
    pub(crate) name: String,
    /// The provider the job runs against, when it is not the default.
    pub(crate) provider: Option<String>,
    /// The system prompt as the job wrote it.
    pub(crate) system_prompt: String,
    /// The sampling settings of every request, before the provider's own.
    pub(crate) sampling: SamplingParams,
    /// The only tools the job has. `None` for a job that lists none and is
    /// offered every tool.
    pub(crate) tools: Option<Vec<String>>,
    /// The shape the answer has to have, when it has to have one.
    pub(crate) answer: Option<AnswerSpec>,
    /// The most tool rounds, when the job or the run says.
    pub(crate) max_rounds: Option<usize>,
    /// The most when the configuration doesn't say either, where that is not
    /// the library's own.
    pub(crate) rounds_unless_set: Option<usize>,
    /// Whether a file has to be read before it is replaced, as in a chat.
    pub(crate) reads_first: bool,
    /// Which of the tools whose [answers change from day to
    /// day](CHANGES_BY_THE_DAY) the job named, and so has.
    pub(crate) names_live: Vec<&'static str>,
    template: Option<String>,
}

impl Rules {
    /// Settles the rules of the job `name` in `config`, with `over` laid
    /// over its definition. Relative paths in the definition start in
    /// `folder`; one that `over` brings starts in the current directory.
    /// `date` says whether the job, and any agent it hands work to, is told
    /// what day it is.
    ///
    /// What only holds when it is set before the runtime starts is written
    /// into `config`, from which the runtime is then to be launched: the
    /// limit on answers, the date, and the refusal of tools the job may not
    /// have. It holds for the agents the job hands work to as well.
    pub(crate) async fn settle(
        config: &mut ActonAIConfig,
        folder: &Path,
        name: &str,
        over: JobOverrides,
        date: bool,
    ) -> Result<Self, JobError> {
        let job = definition(config, name)?;
        let is_the_chat = name == CHAT_JOB && !names_a_job(config, name);
        let answer = match over.answer.or_else(|| own_answer_file(&job, folder)) {
            Some(file) => Some(file.read().await?),
            None => None,
        };
        // Config parsing guarantees exactly one prompt source. Read a file only
        // once so the model and a new session receive identical text.
        let system_prompt = match &job.system_prompt_file {
            Some(file) => {
                let path = folder.join(file);
                tokio::fs::read_to_string(&path).await.map_err(|error| {
                    JobErrorKind::PromptNotRead {
                        job: name.to_string(),
                        path,
                        why: error.to_string(),
                    }
                })?
            }
            None => job.system_prompt.clone().unwrap_or_default(),
        };
        let provider = over.provider.or_else(|| job.provider.clone());
        config.limit_answers_of(provider.as_deref(), over.max_tokens.or(job.max_tokens));

        let tools = if answer.as_ref().is_some_and(AnswerSpec::is_proposal) {
            // A proposal is data. Avoid launching external programs or loading
            // skills even if the normal tool set includes an executable namesake.
            config.mcp_servers.clear();
            config.skills = None;
            Some(Vec::new())
        } else {
            job.tools.as_deref().map(expand_tools)
        };
        // `"*"` and a job with no `tools` name no live tool. Denied in the
        // policy, so the tool is not offered and the record's configuration
        // shows why.
        let (names_live, refused) = live_tools(job.tools.as_deref().unwrap_or_default());
        if !refused.is_empty() {
            let policy = config.tool_policy.get_or_insert_with(Default::default);
            policy.deny.extend(refused.into_iter().map(str::to_string));
        }
        // A job is sent the same prompt on any day unless the run asks for
        // the date.
        config
            .defaults
            .get_or_insert_with(Default::default)
            .date_in_prompt = Some(date);

        Ok(Self {
            name: name.to_string(),
            provider,
            system_prompt,
            sampling: job.sampling().merge_with(&over.sampling),
            tools,
            answer,
            max_rounds: over.max_rounds.or(job.max_tool_rounds),
            // A turn of a chat that was kept as a case gets as far as it did
            // there.
            rounds_unless_set: is_the_chat.then_some(CHAT_MAX_TOOL_ROUNDS),
            reads_first: is_the_chat,
            names_live,
            template: job.message_template,
        })
    }

    /// The message one input becomes: the job's template filled in, or the
    /// input itself when the job has no template. `None` when there is
    /// neither.
    pub(crate) fn message(
        &self,
        input: Option<&str>,
        params: &[(String, String)],
    ) -> Option<String> {
        match &self.template {
            Some(template) => Some(apply_template(template, input, params)),
            None => input.map(str::to_string),
        }
    }
}

/// Whether the configuration has a job called `name`.
fn names_a_job(config: &ActonAIConfig, name: &str) -> bool {
    let jobs = config.jobs.as_ref();
    jobs.is_some_and(|jobs| jobs.contains_key(name))
}

/// The definition of the job `name`.
fn definition(config: &ActonAIConfig, name: &str) -> Result<JobConfig, JobError> {
    let jobs = config.jobs.as_ref();
    match jobs.and_then(|jobs| jobs.get(name)) {
        Some(job) => Ok(job.clone()),
        // The interactive chat is no job in the config, and a case made
        // from one of its turns still has to run.
        None if name == CHAT_JOB => Ok(chat_job(config)),
        None => Err(JobErrorKind::NoSuchJob {
            name: name.to_string(),
            available: jobs
                .map(|jobs| jobs.keys().cloned().collect())
                .unwrap_or_default(),
        }
        .into()),
    }
}

/// The interactive chat as a job: its system prompt, every tool, and no
/// template. What the chat adds for a screen is left out, since nothing is
/// drawn.
fn chat_job(config: &ActonAIConfig) -> JobConfig {
    let system = config
        .cli
        .as_ref()
        .and_then(|cli| cli.default_system_prompt.as_deref())
        .unwrap_or(crate::conversation::DEFAULT_SYSTEM_PROMPT);
    JobConfig::with_system_prompt(system)
}

/// Expand the job wildcard to built-ins only. MCP and skill tools use
/// their exact provider-facing names.
fn expand_tools(names: &[String]) -> Vec<String> {
    let mut tools = Vec::new();
    for name in names {
        if name == "*" {
            tools.extend(BuiltinTools::available().into_iter().map(str::to_string));
        } else {
            tools.push(name.clone());
        }
    }
    tools
}

/// Parts the tools whose [answers change from day to
/// day](CHANGES_BY_THE_DAY) into those that `named` names and those it does
/// not. A run that is to go the same way on any day is refused the second.
pub(crate) fn live_tools(named: &[String]) -> (Vec<&'static str>, Vec<&'static str>) {
    CHANGES_BY_THE_DAY
        .into_iter()
        .partition(|tool| named.iter().any(|name| name == tool))
}

/// The file the job itself names for its answer, if it names one.
fn own_answer_file(job: &JobConfig, folder: &Path) -> Option<AnswerFile> {
    let proposals = job.proposal_tools.as_ref();
    let schema = job.output_schema.as_ref();
    proposals
        .map(|file| AnswerFile::Proposals(folder.join(file)))
        .or_else(|| schema.map(|file| AnswerFile::Schema(folder.join(file))))
}

impl AnswerFile {
    /// What the file is to hold.
    const fn holds(&self) -> AnswerFileHolds {
        match self {
            Self::Schema(_) => AnswerFileHolds::Schema,
            Self::Proposals(_) => AnswerFileHolds::Proposals,
        }
    }

    /// Reads and checks the file, before the runtime can start tools or
    /// issue a model request.
    async fn read(self) -> Result<AnswerSpec, JobError> {
        let holds = self.holds();
        let (Self::Schema(path) | Self::Proposals(path)) = &self;
        let bytes =
            tokio::fs::read(path)
                .await
                .map_err(|error| JobErrorKind::AnswerFileNotRead {
                    holds,
                    path: path.clone(),
                    why: error.to_string(),
                })?;
        let unusable = |at: Option<String>, why: &dyn fmt::Display| {
            JobError::from(JobErrorKind::AnswerFileInvalid {
                holds,
                path: path.clone(),
                at,
                why: why.to_string(),
            })
        };
        match &self {
            Self::Proposals(_) => {
                let tools = serde_json::from_slice(&bytes).map_err(|why| unusable(None, &why))?;
                AnswerSpec::proposals(tools).map_err(|why| unusable(None, &why))
            }
            Self::Schema(_) => {
                // Tool parameters must be a JSON object.
                let schema: serde_json::Map<String, serde_json::Value> =
                    serde_json::from_slice(&bytes).map_err(|why| unusable(None, &why))?;
                StructuredSpec::for_schema(schema.into())
                    .map(AnswerSpec::Value)
                    .map_err(|why| unusable(Some(why.instance_path().to_string()), &why))
            }
        }
    }
}

/// Fills in a message template: `{{input}}` with the input and `{{key}}`
/// with each parameter's value.
///
/// The template is read once, from start to end. What is put in goes to the
/// model as it is, so an input that holds `{{key}}` itself keeps it. A
/// placeholder that nothing fills stays as written.
fn apply_template(template: &str, input: Option<&str>, params: &[(String, String)]) -> String {
    let fills = || {
        input
            .map(|text| ("input", text))
            .into_iter()
            .chain(params.iter().map(|(key, value)| (&**key, &**value)))
    };
    let mut filled = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(at) = rest.find("{{") {
        filled.push_str(&rest[..at]);
        let inside = &rest[at + 2..];
        let found = fills().find_map(|(key, value)| {
            let after = inside.strip_prefix(key)?.strip_prefix("}}")?;
            Some((value, after))
        });
        if let Some((value, after)) = found {
            filled.push_str(value);
            rest = after;
        } else {
            // One brace on, not two: `{{{input}}}` is a placeholder in braces.
            filled.push('{');
            rest = &rest[at + 1..];
        }
    }
    filled.push_str(rest);
    filled
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_template_replaces_input() {
        let result = apply_template("Summarize: {{input}}", Some("hello world"), &[]);
        assert_eq!(result, "Summarize: hello world");
    }

    #[test]
    fn apply_template_replaces_params() {
        let params = vec![
            ("lang".to_string(), "rust".to_string()),
            ("style".to_string(), "concise".to_string()),
        ];
        let result = apply_template("Write {{lang}} code, be {{style}}", None, &params);
        assert_eq!(result, "Write rust code, be concise");
    }

    #[test]
    fn apply_template_replaces_both() {
        let params = vec![("format".to_string(), "JSON".to_string())];
        let result = apply_template(
            "Convert {{input}} to {{format}}",
            Some("some data"),
            &params,
        );
        assert_eq!(result, "Convert some data to JSON");
    }

    #[test]
    fn apply_template_no_replacements() {
        let result = apply_template("plain text", None, &[]);
        assert_eq!(result, "plain text");
    }

    #[test]
    fn apply_template_input_not_replaced_when_none() {
        let result = apply_template("prefix {{input}} suffix", None, &[]);
        assert_eq!(result, "prefix {{input}} suffix");
    }

    #[test]
    fn apply_template_leaves_what_it_put_in_alone() {
        let params = [
            ("lang".to_string(), "{{style}} French".to_string()),
            ("style".to_string(), "formal".to_string()),
        ];
        let result = apply_template(
            "Translate to {{lang}} ({{style}}): {{input}}",
            Some("Write {{lang}} and {{input}} in the header"),
            &params,
        );
        assert_eq!(
            result,
            "Translate to {{style}} French (formal): Write {{lang}} and {{input}} in the header"
        );
    }

    #[test]
    fn apply_template_finds_a_placeholder_among_other_braces() {
        let params = [("key".to_string(), "é".to_string())];
        let result = apply_template("{{{input}}} {{ü}} {{key}}{{ {{key", Some("x"), &params);
        assert_eq!(result, "{x} {{ü}} é{{ {{key");
    }

    #[test]
    fn apply_template_prefers_the_input_and_the_first_of_two_params() {
        let params = [("input", "param"), ("key", "first"), ("key", "second")]
            .map(|(key, value)| (key.to_string(), value.to_string()));
        assert_eq!(
            apply_template("{{input}} {{key}}", Some("stdin"), &params),
            "stdin first"
        );
        assert_eq!(apply_template("{{input}}", None, &params), "param");
    }

    /// A configuration whose job `it` is `toml`.
    fn with_job(toml: &str) -> ActonAIConfig {
        crate::config::from_str(&format!("[jobs.it]\nsystem_prompt = \"Do it.\"\n{toml}"))
            .expect("the configuration parses")
    }

    async fn settled(config: &mut ActonAIConfig, name: &str) -> Result<Rules, JobError> {
        Rules::settle(config, Path::new(""), name, JobOverrides::default(), false).await
    }

    fn denied(config: &ActonAIConfig) -> Vec<String> {
        let policy = config.tool_policy.clone();
        policy.map(|policy| policy.deny).unwrap_or_default()
    }

    #[tokio::test]
    async fn a_live_tool_is_refused_unless_the_job_names_it() {
        for (tools, has, refused) in [
            ("", &[][..], &["web_search", "latest_release"][..]),
            ("tools = [\"*\"]", &[], &["web_search", "latest_release"]),
            (
                "tools = [\"*\", \"web_search\"]",
                &["web_search"],
                &["latest_release"],
            ),
            (
                "tools = [\"latest_release\", \"web_search\"]",
                &["web_search", "latest_release"],
                &[],
            ),
        ] {
            let mut config = with_job(tools);
            let rules = settled(&mut config, "it").await.expect("it settles");
            assert_eq!(rules.names_live, has, "{tools}");
            assert_eq!(denied(&config), refused, "{tools}");
        }
    }

    #[tokio::test]
    async fn a_job_is_told_the_date_only_when_the_run_asks() {
        let mut config = with_job("");
        config
            .defaults
            .get_or_insert_with(Default::default)
            .date_in_prompt = Some(true);
        settled(&mut config, "it").await.expect("it settles");
        let told = |config: &ActonAIConfig| config.defaults.as_ref().unwrap().date_in_prompt;
        assert_eq!(told(&config), Some(false));

        let over = JobOverrides::default();
        let rules = Rules::settle(&mut config, Path::new(""), "it", over, true).await;
        rules.expect("it settles");
        assert_eq!(told(&config), Some(true));
    }

    #[tokio::test]
    async fn a_proposal_job_has_no_tools_servers_or_skills() {
        let folder = tempfile::tempdir().expect("a folder");
        let tools =
            r#"[{"name": "bash", "description": "Run", "input_schema": {"type": "object"}}]"#;
        std::fs::write(folder.path().join("tools.json"), tools).expect("written");
        let mut config = with_job(
            "proposal_tools = \"tools.json\"\n\
             [skills]\npaths = [\"skills\"]\n\
             [mcp_servers.docs]\ncommand = \"docs\"",
        );
        assert!(!config.mcp_servers.is_empty() && config.skills.is_some());

        let rules = Rules::settle(
            &mut config,
            folder.path(),
            "it",
            JobOverrides::default(),
            false,
        )
        .await;

        let rules = rules.expect("it settles");
        assert_eq!(rules.tools, Some(Vec::new()));
        assert!(rules.answer.is_some_and(|answer| answer.is_proposal()));
        assert!(config.mcp_servers.is_empty() && config.skills.is_none());
    }

    #[tokio::test]
    async fn a_run_lays_its_settings_over_the_jobs() {
        let mut config = with_job(
            "provider = \"own\"\nmax_tool_rounds = 9\ntemperature = 0.5\nseed = 7\n\
             output_schema = \"not-there.json\"",
        );
        let folder = tempfile::tempdir().expect("a folder");
        let schema = folder.path().join("schema.json");
        std::fs::write(&schema, r#"{"type": "object"}"#).expect("written");
        let over = JobOverrides::default()
            .provider("other")
            .sampling(SamplingParams {
                temperature: Some(0.0),
                ..SamplingParams::default()
            })
            .max_rounds(2)
            // Takes the place of the job's file, which is never opened.
            .schema(schema);

        let rules = Rules::settle(&mut config, Path::new("/nowhere"), "it", over, false).await;

        let rules = rules.expect("it settles");
        assert_eq!(rules.provider.as_deref(), Some("other"));
        assert_eq!(rules.max_rounds, Some(2));
        assert_eq!(rules.sampling.temperature, Some(0.0));
        assert_eq!(rules.sampling.seed, Some(7));
        assert!(rules.answer.is_some());
    }

    #[tokio::test]
    async fn only_the_chat_runs_without_being_defined() {
        let mut config = with_job("");
        let missing = settled(&mut config, "other").await.unwrap_err();
        assert_eq!(
            missing.kind,
            JobErrorKind::NoSuchJob {
                name: "other".to_string(),
                available: vec!["it".to_string()],
            }
        );
        let chat = settled(&mut config, CHAT_JOB).await.expect("it settles");
        assert_eq!(
            chat.system_prompt,
            crate::conversation::DEFAULT_SYSTEM_PROMPT
        );
        assert_eq!(chat.tools, None);
        assert_eq!(chat.rounds_unless_set, Some(CHAT_MAX_TOOL_ROUNDS));
        let it = settled(&mut config, "it").await.expect("it settles");
        assert_eq!(it.rounds_unless_set, None);
        assert!(chat.reads_first && !it.reads_first);
    }
}
