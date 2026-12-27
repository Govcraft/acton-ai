//! Tool definition and executor traits.
//!
//! Defines the core traits for tool execution and the ToolConfig structure
//! that wraps tool definitions with execution configuration.

use crate::messages::ToolDefinition;
use crate::tools::error::ToolError;
use serde_json::Value;
use std::fmt::Debug;
use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

// Re-export ToolDefinition for convenience
pub use crate::messages::ToolDefinition as ToolDef;

/// Configuration for a registered tool.
#[derive(Debug, Clone)]
pub struct ToolConfig {
    /// The tool definition
    pub definition: ToolDefinition,
    /// Whether this tool requires sandbox execution
    pub sandboxed: bool,
    /// Execution timeout
    pub timeout: Duration,
}

impl ToolConfig {
    /// Creates a new tool configuration.
    #[must_use]
    pub fn new(definition: ToolDefinition) -> Self {
        Self {
            definition,
            sandboxed: false,
            timeout: Duration::from_secs(30),
        }
    }

    /// Sets whether the tool requires sandbox execution.
    #[must_use]
    pub fn with_sandbox(mut self, sandboxed: bool) -> Self {
        self.sandboxed = sandboxed;
        self
    }

    /// Sets the execution timeout.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }
}

impl Default for ToolConfig {
    fn default() -> Self {
        Self {
            definition: ToolDefinition {
                idempotent: false,
                parallel: false,
                name: "unnamed".to_string(),
                description: "An unnamed tool".to_string(),
                input_schema: serde_json::json!({
                    "type": "object",
                    "properties": {},
                    "required": []
                }),
            },
            sandboxed: false,
            timeout: Duration::from_secs(30),
        }
    }
}

/// The result type for tool execution futures.
pub type ToolExecutionFuture =
    Pin<Box<dyn Future<Output = Result<Value, ToolError>> + Send + Sync + 'static>>;

/// Trait for executing tools.
///
/// Implement this trait to create custom tool executors.
/// Tools can be executed inline or in a sandbox depending on configuration.
///
/// # Example
///
/// ```rust
/// use acton_ai::tools::{ToolExecutorTrait, ToolError, ToolExecutionFuture};
/// use serde_json::Value;
///
/// #[derive(Debug)]
/// struct EchoTool;
///
/// impl ToolExecutorTrait for EchoTool {
///     fn execute(&self, args: Value) -> ToolExecutionFuture {
///         Box::pin(async move {
///             Ok(args)
///         })
///     }
/// }
/// ```
pub trait ToolExecutorTrait: Send + Sync + Debug {
    /// Executes the tool with the given arguments.
    ///
    /// # Arguments
    ///
    /// * `args` - JSON value containing the tool arguments
    ///
    /// # Returns
    ///
    /// A future that resolves to the result of the tool execution as a JSON value,
    /// or an error.
    fn execute(&self, args: Value) -> ToolExecutionFuture;

    /// Returns whether this tool requires sandbox execution.
    ///
    /// Sandboxed tools run in isolated environments (e.g., the
    /// [`super::sandbox::ProcessSandbox`] subprocess layer) for security
    /// when executing untrusted code.
    fn requires_sandbox(&self) -> bool {
        false
    }

    /// Returns the tool's timeout duration.
    fn timeout(&self) -> Duration {
        Duration::from_secs(30)
    }

    /// Validates the input arguments before execution.
    ///
    /// Override this to provide custom validation logic.
    /// The default implementation accepts any arguments.
    fn validate_args(&self, _args: &Value) -> Result<(), ToolError> {
        Ok(())
    }

    /// Why a call with these arguments is sure to be refused, when the
    /// arguments alone show it. The error is the one
    /// [`execute`](Self::execute) would come to, so the model can correct
    /// itself.
    ///
    /// A turn asks this before it puts the call to a person, who is then not
    /// asked about something that cannot work. Decide from `args` and
    /// nothing else: no file is read and no service is called before the
    /// person agreed. A tool registered with
    /// [`with_tool_executor`](crate::facade::ActonAIBuilder::with_tool_executor)
    /// has [`validate_args`](Self::validate_args) for this and need not
    /// answer here. The default is `None`.
    fn cannot_work(&self, _args: &Value) -> Option<ToolError> {
        None
    }

    /// Whether a call with these arguments puts a question to a person
    /// and waits for their answer.
    ///
    /// A turn does not hold such a call to its time limit for tools,
    /// which is for an operation that hangs. The default is `false`.
    fn waits_for_person(&self, _args: &Value) -> bool {
        false
    }

    /// What a call with these arguments may change on the person's disk.
    ///
    /// [`KeptFiles`](crate::kept_files::KeptFiles) keeps the file a tool
    /// names here as it was, so that the person can go back. The default is
    /// [`MayChange::Anything`]: nothing can be kept then, and the person is
    /// told that such a tool ran. A tool that only reads, or that changes
    /// something other than files, says [`MayChange::Nothing`].
    ///
    /// A tool declared [`idempotent`](ToolDefinition::idempotent) that says
    /// `Anything` is taken to change nothing, because most such tools only
    /// read. One that writes a file has to name it here.
    fn may_change(&self, _args: &Value) -> MayChange {
        MayChange::Anything
    }

    /// What the person said to the question this call put to them, read
    /// from what the call returned.
    ///
    /// For a tool that asks a person itself, as one that
    /// [`waits_for_person`](Self::waits_for_person) does. The turn's record
    /// then holds their answer, and a no counts as a call that did not run.
    /// The default is `None`: nobody was asked.
    fn person_said(&self, _result: &Value) -> Option<PersonSaid> {
        None
    }

    /// The text the model reads in place of the JSON of `result`, which the
    /// tool returned. Records, events and front ends still get `result`.
    ///
    /// For what a model takes better as plain words. The default is `None`:
    /// the model reads the JSON.
    fn in_words(&self, _result: &Value) -> Option<String> {
        None
    }
}

/// What a person answered to a question that a tool put to them.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum PersonSaid {
    /// Yes.
    Yes,
    /// No, with what they wrote beside it when they did. Also a no they
    /// gave to the same question before, which still stands.
    No {
        /// Their own words.
        words: Option<String>,
    },
    /// Nothing: the question was taken back before they answered, or there
    /// was nobody to ask.
    Nothing,
    /// Nothing either: the tool stopped the question itself, by a rule of
    /// its own, and they never saw it.
    NotAsked,
}

/// What a tool call may change on the person's disk.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum MayChange {
    /// No file.
    Nothing,
    /// This file and no other, with links resolved. It need not be there
    /// yet.
    File(std::path::PathBuf),
    /// Files nobody can name beforehand, as a shell command does.
    Anything,
}

/// A boxed tool executor for dynamic dispatch.
pub type BoxedToolExecutor = Box<dyn ToolExecutorTrait>;

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_definition(name: &str, description: &str) -> ToolDefinition {
        ToolDefinition {
            idempotent: false,
            parallel: false,
            name: name.to_string(),
            description: description.to_string(),
            input_schema: serde_json::json!({"type": "object"}),
        }
    }

    #[test]
    fn tool_config_default_timeout() {
        let config = ToolConfig::new(make_test_definition("t", "d"));
        assert_eq!(config.timeout, Duration::from_secs(30));
    }

    #[test]
    fn tool_config_with_sandbox() {
        let config = ToolConfig::new(make_test_definition("t", "d")).with_sandbox(true);
        assert!(config.sandboxed);
    }

    #[test]
    fn tool_config_with_timeout() {
        let config =
            ToolConfig::new(make_test_definition("t", "d")).with_timeout(Duration::from_secs(60));
        assert_eq!(config.timeout, Duration::from_secs(60));
    }

    #[test]
    fn tool_config_default() {
        let config = ToolConfig::default();
        assert_eq!(config.definition.name, "unnamed");
        assert!(!config.sandboxed);
        assert_eq!(config.timeout, Duration::from_secs(30));
    }
}
