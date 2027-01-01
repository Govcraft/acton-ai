//! Built-in tools for the Acton-AI framework.
//!
//! This module provides pre-built tools that can be registered with the
//! Tool Registry, enabling agents to interact with the filesystem, execute
//! commands, search content, and perform calculations.
//!
//! ## Available Tools
//!
//! ### Filesystem Tools
//! - **read_file**: Read file contents with line numbers
//! - **write_file**: Write content to files
//! - **edit_file**: Make targeted string replacements
//! - **list_directory**: List directory contents with metadata
//! - **glob**: Find files matching glob patterns
//! - **grep**: Search file contents with regex
//!
//! ### Execution Tools
//! - **bash**: Execute shell commands (sandboxed by default)
//! - **calculate**: Evaluate mathematical expressions
//!
//! ### Coordination Tools
//! - **update_plan**: Record the plan for the current task and its progress
//!
//! ### Web Tools
//! - **web_fetch**: Fetch content from URLs
//! - **web_search**: Search the web for titles, addresses and excerpts
//! - **latest_release**: The latest release of a project on GitHub
//!
//! ### Introspection Tools
//! - **get_context_remaining**: Report the conversation's context-window budget
//!
//! ## Usage
//!
//! ### Using the High-Level API
//!
//! ```rust,ignore
//! use acton_ai::prelude::*;
//!
//! let runtime = ActonAI::builder()
//!     .app_name("my-app")
//!     .ollama("qwen2.5:7b")
//!     .with_builtins()  // Enable all built-in tools
//!     .launch()
//!     .await?;
//! ```
//!
//! ### Selective Tool Registration
//!
//! ```rust,ignore
//! use acton_ai::prelude::*;
//!
//! let runtime = ActonAI::builder()
//!     .app_name("my-app")
//!     .ollama("qwen2.5:7b")
//!     .with_builtin_tools(&["read_file", "write_file", "glob"])
//!     .launch()
//!     .await?;
//! ```
//!
//! ### Direct Tool Access
//!
//! ```rust,ignore
//! use acton_ai::tools::builtins::{ReadFileTool, BuiltinTools};
//!
//! // Get tool configuration for manual registration
//! let config = ReadFileTool::config();
//!
//! // Or list all available tools
//! let tools = BuiltinTools::available();
//! ```

pub(super) mod bash;
mod calculate;
mod edit_feedback;
mod edit_file;
mod expression;
mod get_context_remaining;
mod glob;
mod grep;
mod latest_release;
mod list_directory;
mod public_only;
mod read_file;
mod search;

pub(crate) use search::has_cache_tag;
mod update_plan;
mod web_fetch;
mod web_search;
mod write_file;

mod skill_activate;
mod skill_list;

pub mod execution;

// Re-export the execution handle that pairs a builtin with its sandbox route.
pub use execution::BuiltinExecutor;

// Re-export tool implementations
pub use bash::BashTool;
pub use calculate::CalculateTool;
pub use edit_file::EditFileTool;
pub(crate) use edit_file::{sent_before, with_sent_before, EDIT_FILE_TOOL};
pub(crate) use get_context_remaining::inject_context_state;
pub use get_context_remaining::{GetContextRemainingTool, GET_CONTEXT_REMAINING_TOOL};
pub use glob::GlobTool;
pub use grep::GrepTool;
pub(crate) use latest_release::release_page;
pub use latest_release::{LatestReleaseTool, LATEST_RELEASE_TOOL};

/// The tools whose answers change from day to day: a search, and the
/// latest release of a project. A job has one only when it names it, so
/// that it runs the same on any day.
pub(crate) const CHANGES_BY_THE_DAY: [&str; 2] = [WEB_SEARCH_TOOL, LATEST_RELEASE_TOOL];
pub use list_directory::ListDirectoryTool;
pub use read_file::ReadFileTool;
pub(crate) use read_file::READ_FILE_TOOL;
pub(crate) use update_plan::mark_unchanged_plan;
pub use update_plan::UpdatePlanTool;
pub use web_fetch::WebFetchTool;
pub use web_search::{
    setup_hint, SearchProvider, SetupHint, WebSearchTool, DEFAULT_SEARCH_RESULTS,
    MAX_SEARCH_RESULTS, WEB_SEARCH_TOOL,
};
pub use write_file::WriteFileTool;
pub(crate) use write_file::WRITE_FILE_TOOL;

pub use skill_activate::ActivateSkillTool;
pub(crate) use skill_activate::ACTIVATE_SKILL_TOOL;
pub use skill_list::ListSkillsTool;
pub(crate) use skill_list::LIST_SKILLS_TOOL;

use crate::messages::ToolDefinition;
use crate::tools::security::{PathValidator, Spot};
use crate::tools::{BoxedToolExecutor, ToolConfig, ToolError, ToolErrorKind};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Registry of built-in tools.
///
/// Provides methods to access tool configurations and executors
/// for registration with the tool system.
///
/// The tools are kept in name order. A model reads its tool list as part of
/// the prompt, so the order they are offered in has to be the same on every
/// run: otherwise a fixed seed does not reproduce a run and a provider's
/// prompt cache never hits.
#[derive(Debug, Default)]
pub struct BuiltinTools {
    /// Tool configurations by name
    configs: BTreeMap<String, ToolConfig>,
    /// Tool executors by name
    executors: BTreeMap<String, Arc<BoxedToolExecutor>>,
}

/// The path validator a builtin checks its arguments against.
///
/// One place decides what "confined" means, so six tools cannot drift into
/// six different boundaries. Without a root the defaults stand — the process
/// working directory plus the system temp directory — which is what a
/// single-workspace CLI wants and what a multi-tenant daemon must not have.
pub(crate) fn scoped_validator(root: Option<&std::path::PathBuf>) -> PathValidator {
    root.map_or_else(PathValidator::new, |root| {
        PathValidator::scoped(root.clone())
    })
}

/// The [`scoped_validator`] of a tool that only reads, and does so in the
/// folders of `also_read` too. A tool that writes is never given those, so
/// it refuses them as it refuses every other place.
pub(crate) fn reading_validator(
    root: Option<&std::path::PathBuf>,
    also_read: &[std::path::PathBuf],
) -> PathValidator {
    let folders = also_read.iter().cloned();
    folders.fold(scoped_validator(root), PathValidator::with_allowed_root)
}

/// What to tell the model when a command or a write is refused in a session
/// whose folder holds a kept-out one, such as a home folder with a sign-in in it.
///
/// The sandbox cannot give such a folder whole. It gives what is in it, so
/// a command cannot list or add to the folders on the way down to the
/// kept-out one, and "Permission denied" alone does not say that.
///
/// `None` when no kept-out folder lies under `base`.
pub(crate) fn beside_a_kept_out_folder(
    kept_out: &[std::path::PathBuf],
    base: &std::path::Path,
) -> Option<String> {
    let base = base.canonicalize().unwrap_or_else(|_| base.to_path_buf());
    let mut on_the_way: Vec<String> = kept_out
        .iter()
        .map(|folder| acton_sandbox::resolved(folder))
        .filter(|folder| folder.starts_with(&base))
        .flat_map(|folder: std::path::PathBuf| {
            folder
                .ancestors()
                .skip(1)
                .take_while(|above| above.starts_with(&base))
                .map(|above| above.display().to_string())
                .collect::<Vec<_>>()
        })
        .collect();
    on_the_way.sort();
    on_the_way.dedup();
    if on_the_way.is_empty() {
        return None;
    }
    Some(format!(
        "A folder no command may read, such as a sign-in's, is below this one. Because of that, \
         a command here cannot list these folders or create, replace or delete an entry \
         directly in them: {}. Files and folders already in them can be read and changed, \
         and anything can be created inside their subfolders. If the refusal was for one \
         of these, work in a subfolder, or tell the user this session should be started \
         in a project folder.",
        on_the_way.join(", ")
    ))
}

/// What a file tool says when the system would not let it write `path`.
///
/// The system's own words, and after them the reason when `path` is in one
/// of the folders the sandbox cannot give whole because a kept-out folder
/// lies below it. "Permission denied" alone sends the model looking at the
/// file's mode, which is not the cause.
pub(crate) fn write_refused(
    kept_out: &[std::path::PathBuf],
    path: &std::path::Path,
    what: &str,
    error: &std::io::Error,
) -> String {
    let note = (error.kind() == std::io::ErrorKind::PermissionDenied)
        .then(|| path.parent())
        .flatten()
        .and_then(|folder| beside_a_kept_out_folder(kept_out, folder));
    match note {
        Some(note) => format!("{what}: {error}. {note}"),
        None => format!("{what}: {error}"),
    }
}

/// Resolves a path the model named for a filesystem builtin.
///
/// A confined tool reads a relative path as relative to its root, the way a
/// person in that directory would mean it. The model then does not have to
/// learn an absolute path it has no way to know before it can open a file.
/// An unconfined tool has no root to resolve against, and guessing the
/// process working directory is how a call lands in the wrong place, so
/// there a relative path is still refused.
///
/// The result is only *named*: the caller still runs it through the
/// validator, which is what keeps `../` and symlinks inside the boundary.
pub(crate) fn named_path(
    tool: &str,
    root: Option<&std::path::Path>,
    path: &str,
) -> Result<std::path::PathBuf, ToolError> {
    let path = std::path::Path::new(path);
    match (path.is_absolute(), root) {
        (true, _) => Ok(path.to_path_buf()),
        (false, Some(root)) => Ok(root.join(path)),
        (false, None) => Err(ToolError::validation_failed(tool, "path must be absolute")),
    }
}

/// The file a call of `tool` writes, where it really is, or why the call is
/// refused. It need not be there yet.
pub(crate) fn file_to_write(
    tool: &str,
    root: Option<&std::path::Path>,
    validator: &PathValidator,
    path: &str,
) -> Result<std::path::PathBuf, ToolError> {
    let path = named_path(tool, root, path)?;
    let file = validator.refuse_to_reach_out(&path).and_then(|()| {
        if path.exists() {
            validator.validate_file(&path)
        } else {
            validator.validate_parent(&path)
        }
    });
    file.map_err(|e| ToolError::validation_failed(tool, e.to_string()))
}

/// Does `what` with the file at `checked`, a path `validator` gave back, off
/// the actors' threads.
pub(crate) async fn at_spot<T: Send + 'static>(
    validator: &PathValidator,
    checked: &std::path::Path,
    what: impl FnOnce(&Spot) -> std::io::Result<T> + Send + 'static,
) -> std::io::Result<T> {
    let nowhere = || std::io::Error::other("it lies outside the allowed folders");
    let spot = validator.spot(checked).ok_or_else(nowhere)?;
    let work = tokio::task::spawn_blocking(move || what(&spot));
    work.await.map_err(std::io::Error::other)?
}

/// Builds a filesystem-capable builtin confined to `root`.
///
/// `None` means the named tool has no filesystem boundary to confine — a
/// calculator does not gain safety from a directory — and the registry's
/// shared executor is the right one to use.
///
/// Confinement is a construction-time property because
/// [`ToolExecutorTrait::execute`](crate::tools::ToolExecutorTrait::execute)
/// takes only arguments: there is nowhere to pass a per-call boundary, so a
/// host serving several workspaces builds one executor per workspace.
#[must_use]
pub fn scoped_executor(name: &str, root: &std::path::Path) -> Option<BoxedToolExecutor> {
    confined_executor(name, Some(root), &[])
}

/// A filesystem builtin confined to `root`, when one is given, and kept
/// out of every folder in `kept_out` wherever it lies: the folder a
/// sign-in is stored in, say. `None` for a name with no filesystem reach.
#[must_use]
pub fn confined_executor(
    name: &str,
    root: Option<&std::path::Path>,
    kept_out: &[std::path::PathBuf],
) -> Option<BoxedToolExecutor> {
    let reach = Reach {
        kept_out,
        ..Reach::default()
    };
    reaching_executor(name, root, reach)
}

/// What the file tools of a runtime may touch beside the folder they work
/// in, and what they may not.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Reach<'a> {
    /// Folders that no tool may read or change.
    pub(crate) kept_out: &'a [std::path::PathBuf],
    /// The same for the file tools alone. The shell can reach them.
    pub(crate) shielded: &'a [std::path::PathBuf],
    /// What the file tools may read and not change, where they can reach it.
    pub(crate) unwritable: &'a [std::path::PathBuf],
    /// Folders that the file tools read too, wherever they lie.
    pub(crate) also_read: &'a [std::path::PathBuf],
}

impl Reach<'_> {
    /// Whether there is nothing to it but the folder the tools work in.
    pub(crate) fn is_plain(&self) -> bool {
        let all = [
            self.kept_out,
            self.shielded,
            self.unwritable,
            self.also_read,
        ];
        all.iter().all(|paths| paths.is_empty())
    }
}

/// What [`confined_executor`] gives, with file tools that hold to all of
/// `reach`.
pub(crate) fn reaching_executor(
    name: &str,
    root: Option<&std::path::Path>,
    reach: Reach<'_>,
) -> Option<BoxedToolExecutor> {
    let Reach {
        kept_out,
        shielded,
        unwritable,
        also_read,
    } = reach;
    let also_read = also_read.to_vec();
    let kept = kept_out.to_vec();
    let both = [kept_out, shielded].concat();
    /// Builds one tool with its root and the folders it is kept out of.
    macro_rules! confined {
        ($tool:expr) => {{
            let tool = $tool;
            Some(Box::new(match root {
                Some(root) => tool.with_root(root.to_path_buf()),
                None => tool,
            }))
        }};
    }
    match name {
        "read_file" => confined!(ReadFileTool::new()
            .with_kept_out(both)
            .with_also_read(also_read)),
        "write_file" => confined!(WriteFileTool::new()
            .with_kept_out(kept)
            .with_shielded(shielded.to_vec())
            .with_unwritable(unwritable.to_vec())),
        "edit_file" => confined!(EditFileTool::new()
            .with_kept_out(kept)
            .with_shielded(shielded.to_vec())
            .with_unwritable(unwritable.to_vec())),
        "list_directory" => confined!(ListDirectoryTool::new()
            .with_kept_out(both)
            .with_also_read(also_read)),
        "glob" => confined!(GlobTool::new()
            .with_kept_out(both)
            .with_also_read(also_read)),
        "grep" => confined!(GrepTool::new()
            .with_kept_out(both)
            .with_also_read(also_read)),
        "bash" => confined!(BashTool::new().with_kept_out(kept)),
        _ => None,
    }
}

impl BuiltinTools {
    /// Creates a new registry with all built-in tools.
    #[must_use]
    pub fn all() -> Self {
        let mut registry = Self::default();

        // Register all tools
        registry.register(
            "read_file",
            ReadFileTool::config(),
            Box::new(ReadFileTool::new()),
        );
        registry.register(
            "write_file",
            WriteFileTool::config(),
            Box::new(WriteFileTool::new()),
        );
        registry.register(
            "edit_file",
            EditFileTool::config(),
            Box::new(EditFileTool::new()),
        );
        registry.register(
            "list_directory",
            ListDirectoryTool::config(),
            Box::new(ListDirectoryTool::new()),
        );
        registry.register("glob", GlobTool::config(), Box::new(GlobTool::new()));
        registry.register("grep", GrepTool::config(), Box::new(GrepTool::new()));
        registry.register("bash", BashTool::config(), Box::new(BashTool::new()));
        registry.register(
            "calculate",
            CalculateTool::config(),
            Box::new(CalculateTool::new()),
        );
        registry.register(
            "web_fetch",
            WebFetchTool::config(),
            Box::new(WebFetchTool::new()),
        );
        registry.register(
            WEB_SEARCH_TOOL,
            WebSearchTool::config(),
            Box::new(WebSearchTool::new()),
        );
        registry.register(
            LATEST_RELEASE_TOOL,
            LatestReleaseTool::config(),
            Box::new(LatestReleaseTool::new()),
        );
        registry.register(
            GET_CONTEXT_REMAINING_TOOL,
            GetContextRemainingTool::config(),
            Box::new(GetContextRemainingTool::new()),
        );
        registry.register(
            "update_plan",
            UpdatePlanTool::config(),
            Box::new(UpdatePlanTool::new()),
        );

        registry
    }

    /// Creates a new registry with only the specified tools.
    ///
    /// # Arguments
    ///
    /// * `tools` - Names of tools to include
    ///
    /// # Returns
    ///
    /// A registry containing only the specified tools, or an error if
    /// an unknown tool name is provided.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let tools = BuiltinTools::select(&["read_file", "write_file"])?;
    /// ```
    pub fn select(tools: &[&str]) -> Result<Self, ToolError> {
        let all = Self::all();
        let mut registry = Self::default();

        for name in tools {
            let config = all.configs.get(*name).ok_or_else(|| {
                ToolError::new(ToolErrorKind::NotFound {
                    tool_name: (*name).to_string(),
                })
            })?;

            let executor = all.executors.get(*name).ok_or_else(|| {
                ToolError::new(ToolErrorKind::Internal {
                    message: format!("executor not found for tool: {name}"),
                })
            })?;

            registry.configs.insert((*name).to_string(), config.clone());
            registry
                .executors
                .insert((*name).to_string(), Arc::clone(executor));
        }

        Ok(registry)
    }

    /// Lists all available built-in tool names.
    #[must_use]
    pub fn available() -> Vec<&'static str> {
        vec![
            "read_file",
            "write_file",
            "edit_file",
            "list_directory",
            "glob",
            "grep",
            "bash",
            "calculate",
            "web_fetch",
            WEB_SEARCH_TOOL,
            LATEST_RELEASE_TOOL,
            GET_CONTEXT_REMAINING_TOOL,
            "update_plan",
        ]
    }

    /// Returns the configuration for a specific tool.
    #[must_use]
    pub fn get_config(&self, name: &str) -> Option<&ToolConfig> {
        self.configs.get(name)
    }

    /// Returns the executor for a specific tool.
    #[must_use]
    pub fn get_executor(&self, name: &str) -> Option<Arc<BoxedToolExecutor>> {
        self.executors.get(name).cloned()
    }

    /// Returns an iterator over all tool configurations, in name order.
    pub fn configs(&self) -> impl Iterator<Item = (&String, &ToolConfig)> {
        self.configs.iter()
    }

    /// Returns an iterator over all tool executors, in name order.
    pub fn executors(&self) -> impl Iterator<Item = (&String, &Arc<BoxedToolExecutor>)> {
        self.executors.iter()
    }

    /// Returns the number of registered tools.
    #[must_use]
    pub fn len(&self) -> usize {
        self.configs.len()
    }

    /// Returns true if no tools are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.configs.is_empty()
    }

    /// Makes the search tool ask the service `tool` was built for, when
    /// the search tool is among these.
    ///
    /// The registry is built before the config is read, with a search tool
    /// that asks the default service. This is how a `[web_search]` section
    /// reaches it. The tool's definition is the same for every service, so
    /// only the executor changes.
    pub fn set_web_search(&mut self, tool: WebSearchTool) {
        if let Some(executor) = self.executors.get_mut(WEB_SEARCH_TOOL) {
            *executor = Arc::new(Box::new(tool));
        }
    }

    /// Gives the release tool the runtime's clock, when the tool is among
    /// these.
    pub fn set_latest_release(&mut self, tool: LatestReleaseTool) {
        if let Some(executor) = self.executors.get_mut(LATEST_RELEASE_TOOL) {
            *executor = Arc::new(Box::new(tool));
        }
    }

    /// Takes a tool out, so that it is neither offered nor run.
    pub(crate) fn remove(&mut self, name: &str) {
        self.configs.remove(name);
        self.executors.remove(name);
    }

    /// Internal method to register a tool.
    fn register(&mut self, name: &str, config: ToolConfig, executor: BoxedToolExecutor) {
        self.configs.insert(name.to_string(), config);
        self.executors.insert(name.to_string(), Arc::new(executor));
    }
}

/// Returns the tool definition for a builtin tool by name.
///
/// # Arguments
///
/// * `tool_name` - Name of the builtin tool
///
/// # Returns
///
/// The tool definition, or an error if the tool name is not recognized.
pub fn get_tool_definition(tool_name: &str) -> Result<ToolDefinition, ToolError> {
    match tool_name {
        "read_file" => Ok(ReadFileTool::config().definition),
        "write_file" => Ok(WriteFileTool::config().definition),
        "edit_file" => Ok(EditFileTool::config().definition),
        "list_directory" => Ok(ListDirectoryTool::config().definition),
        "glob" => Ok(GlobTool::config().definition),
        "grep" => Ok(GrepTool::config().definition),
        "bash" => Ok(BashTool::config().definition),
        "calculate" => Ok(CalculateTool::config().definition),
        "web_fetch" => Ok(WebFetchTool::config().definition),
        WEB_SEARCH_TOOL => Ok(WebSearchTool::config().definition),
        LATEST_RELEASE_TOOL => Ok(LatestReleaseTool::config().definition),
        GET_CONTEXT_REMAINING_TOOL => Ok(GetContextRemainingTool::config().definition),
        "update_plan" => Ok(UpdatePlanTool::config().definition),
        _ => Err(ToolError::not_found(tool_name)),
    }
}
/// Returns the names of all skill-related tools.
#[must_use]
pub fn skill_tool_names() -> Vec<&'static str> {
    vec!["list_skills", "activate_skill"]
}

/// Whether a tool of this name is one of acton-ai's own, and not one that an
/// MCP server or a program brings.
pub(crate) fn is_own_tool(name: &str) -> bool {
    use crate::memory::{
        MEMORY_FORGET_TOOL, MEMORY_SAVE_TOOL, MEMORY_SEARCH_TOOL, MEMORY_UPDATE_TOOL,
    };
    let beside = [
        MEMORY_SAVE_TOOL,
        MEMORY_SEARCH_TOOL,
        MEMORY_UPDATE_TOOL,
        MEMORY_FORGET_TOOL,
        LIST_SKILLS_TOOL,
        ACTIVATE_SKILL_TOOL,
        crate::approval::SETTINGS_TOOL,
        crate::tools::present_plan::PRESENT_PLAN_TOOL,
        crate::conversation::EXIT_CONVERSATION_TOOL,
    ];
    beside.contains(&name) || BuiltinTools::available().contains(&name)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Everything else writes, runs commands, or replaces the plan. That
    /// includes `web_fetch`, which can POST. `web_search` only reads, and
    /// goes one at a time so a search service does not see a burst.
    #[test]
    fn only_built_ins_that_read_or_compute_may_overlap() {
        let mut parallel: Vec<String> = BuiltinTools::all()
            .configs()
            .filter(|(_, config)| config.definition.parallel)
            .map(|(name, _)| name.clone())
            .collect();
        parallel.sort();
        assert_eq!(
            parallel,
            [
                "calculate",
                "get_context_remaining",
                "glob",
                "grep",
                "list_directory",
                "read_file"
            ]
        );
    }

    #[test]
    fn builtin_tools_all_creates_all_tools() {
        let tools = BuiltinTools::all();
        assert_eq!(tools.len(), 13);

        for name in BuiltinTools::available() {
            assert!(
                tools.get_config(name).is_some(),
                "missing config for {name}"
            );
            assert!(
                tools.get_executor(name).is_some(),
                "missing executor for {name}"
            );
        }
    }

    #[test]
    fn builtin_tools_select_specific() {
        let tools = BuiltinTools::select(&["read_file", "write_file"]).unwrap();
        assert_eq!(tools.len(), 2);

        assert!(tools.get_config("read_file").is_some());
        assert!(tools.get_config("write_file").is_some());
        assert!(tools.get_config("bash").is_none());
    }

    #[test]
    fn builtin_tools_select_unknown_fails() {
        let result = BuiltinTools::select(&["read_file", "unknown_tool"]);
        assert!(result.is_err());
    }

    #[test]
    fn builtin_tools_available_returns_all_names() {
        let names = BuiltinTools::available();
        assert_eq!(names.len(), 13);

        assert!(names.contains(&"read_file"));
        assert!(names.contains(&"write_file"));
        assert!(names.contains(&"edit_file"));
        assert!(names.contains(&"list_directory"));
        assert!(names.contains(&"glob"));
        assert!(names.contains(&"grep"));
        assert!(names.contains(&"bash"));
        assert!(names.contains(&"calculate"));
        assert!(names.contains(&"web_fetch"));
        assert!(names.contains(&GET_CONTEXT_REMAINING_TOOL));
        assert!(names.contains(&"update_plan"));
    }

    #[test]
    fn builtin_tools_configs_iterator() {
        let tools = BuiltinTools::all();
        let configs: Vec<_> = tools.configs().collect();
        assert_eq!(configs.len(), 13);
    }

    #[test]
    fn builtin_tools_executors_iterator() {
        let tools = BuiltinTools::all();
        let executors: Vec<_> = tools.executors().collect();
        assert_eq!(executors.len(), 13);
    }

    #[test]
    fn builtin_tools_empty() {
        let tools = BuiltinTools::default();
        assert!(tools.is_empty());
        assert_eq!(tools.len(), 0);
    }

    #[test]
    fn tool_configs_have_unique_names() {
        let tools = BuiltinTools::all();
        let mut names: Vec<_> = tools
            .configs()
            .map(|(_, c)| c.definition.name.clone())
            .collect();
        let original_len = names.len();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), original_len, "duplicate tool names found");
    }

    #[test]
    fn tool_configs_have_descriptions() {
        let tools = BuiltinTools::all();
        for (name, config) in tools.configs() {
            assert!(
                !config.definition.description.is_empty(),
                "tool {name} has empty description"
            );
        }
    }

    #[test]
    fn tool_configs_have_valid_schemas() {
        let tools = BuiltinTools::all();
        for (name, config) in tools.configs() {
            let schema = &config.definition.input_schema;
            assert!(schema.is_object(), "tool {name} schema is not an object");
            assert!(
                schema.get("type").is_some(),
                "tool {name} schema missing type"
            );
        }
    }
    #[test]
    fn a_write_refused_beside_a_kept_out_folder_says_why() {
        let home = tempfile::tempdir().unwrap();
        let kept = home.path().join(".config").join("sign-in");
        std::fs::create_dir_all(&kept).unwrap();
        let kept = [kept];
        let denied = std::io::Error::from(std::io::ErrorKind::PermissionDenied);

        // Straight into the folder the sign-in lies below: the sandbox
        // cannot give that folder whole, and the answer says so.
        let said = write_refused(
            &kept,
            &home.path().join("notes.txt"),
            "failed to write file",
            &denied,
        );
        assert!(said.starts_with("failed to write file: "), "{said}");
        assert!(said.contains("A folder no command may read"), "{said}");
        assert!(said.contains("work in a subfolder"), "{said}");

        // In a subfolder beside it, a refusal has some other cause.
        let project = home.path().join("project");
        std::fs::create_dir_all(&project).unwrap();
        let said = write_refused(
            &kept,
            &project.join("a.txt"),
            "failed to write file",
            &denied,
        );
        assert!(!said.contains("sign-in"), "{said}");

        // And an error that is no refusal is left as it is.
        let missing = std::io::Error::from(std::io::ErrorKind::NotFound);
        let said = write_refused(
            &kept,
            &home.path().join("notes.txt"),
            "failed to write file",
            &missing,
        );
        assert!(!said.contains("sign-in"), "{said}");
    }
}
