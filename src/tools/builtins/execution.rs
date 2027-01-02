//! [`BuiltinExecutor`] — one built-in tool, callable, with its sandbox
//! routing already decided.
//!
//! This is the execution half of what `.use_builtins()` registers on a
//! prompt: the tool's in-process executor paired with the sandbox routing
//! its configuration asked for. Exposing it lets a downstream embedder wrap
//! built-in execution — with its own approval flow, logging, or protocol
//! adaptation — while keeping the exact sandboxing the framework would have
//! applied, instead of choosing between "call the raw executor and lose the
//! sandbox" and "re-implement the sandbox wiring".

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::Value;

use super::{
    with_sent_before, EditFileTool, WriteFileTool, EDIT_FILE_TOOL, READ_FILE_TOOL, WRITE_FILE_TOOL,
};
use crate::known_files::{KnownFiles, Knows, Seen};
use crate::tools::definition::BoxedToolExecutor;
use crate::tools::sandbox::SandboxedExecution;
use crate::tools::tool_trait::ToolFuture;
use crate::tools::{MayChange, ToolError};

/// A built-in tool's execution path, sandbox decision included.
///
/// Obtain one from [`ActonAI::builtin_executor`](crate::facade::ActonAI::builtin_executor),
/// which resolves the tool and applies the runtime's configuration: a tool
/// marked `sandboxed` on a runtime with a sandbox configured routes through
/// that sandbox, anything else runs in-process. Constructing one directly via
/// [`new`](Self::new) makes those decisions yours.
///
/// # This is the raw path
///
/// The tool-approval policy gate and the audit trail live in the prompt
/// loop, not in here. A wrapper registered on a prompt (via
/// [`PromptBuilder::tool`](crate::prompt::PromptBuilder::tool) or
/// [`add_tool`](crate::prompt::PromptBuilder::add_tool)) that delegates to
/// [`call`](Self::call) still gets both, because the loop wraps every
/// registered tool. Calling [`call`](Self::call) *outside* a prompt loop
/// runs the tool with no policy check and no audit entry — by design, since
/// an embedder driving its own loop owns that layer.
///
/// Cloning is cheap: the executor and the sandbox handle are shared.
#[derive(Clone)]
pub struct BuiltinExecutor {
    /// The tool's registered name, as the sandbox runner resolves it.
    tool_name: String,
    /// The in-process executor used when no sandbox routing applies.
    executor: Arc<BoxedToolExecutor>,
    /// The sandbox this tool's calls route through, when configured.
    sandbox: Option<SandboxedExecution>,
    /// The directory this tool is confined to, for the sandboxed path.
    ///
    /// The in-process executor already carries its own root — it was built
    /// with one — but the sandbox child is a fresh process and has to be told.
    root: Option<PathBuf>,
}

impl std::fmt::Debug for BuiltinExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BuiltinExecutor")
            .field("tool_name", &self.tool_name)
            .field("sandboxed", &self.sandbox.is_some())
            .field("root", &self.root)
            .finish_non_exhaustive()
    }
}

impl BuiltinExecutor {
    /// Pairs a tool's executor with an explicit sandbox decision.
    ///
    /// For the runtime's own decision — sandbox iff the tool is configured
    /// `sandboxed` and a sandbox exists — use
    /// [`ActonAI::builtin_executor`](crate::facade::ActonAI::builtin_executor)
    /// instead. This constructor exists for embedders that manage their own
    /// [`SandboxedExecution`] (a test pinning the worker binary, a host with
    /// per-tenant sandbox configs) and for pairing a sandbox with executors
    /// obtained from [`BuiltinTools`](super::BuiltinTools) directly.
    ///
    /// When `sandbox` is `Some`, the named tool must be one the sandbox
    /// worker dispatches — see
    /// [`runner::supports`](crate::tools::sandbox::process::runner::supports).
    #[must_use]
    pub fn new(
        tool_name: impl Into<String>,
        executor: Arc<BoxedToolExecutor>,
        sandbox: Option<SandboxedExecution>,
    ) -> Self {
        Self {
            tool_name: tool_name.into(),
            executor,
            sandbox,
            root: None,
        }
    }

    /// Confines this executor's sandboxed calls to `root`.
    ///
    /// Pair it with an executor built for the same root — which is what
    /// [`ActonAI::builtin_executor_in`](crate::facade::ActonAI::builtin_executor_in)
    /// does — so the in-process and sandboxed paths enforce one boundary
    /// rather than two.
    #[must_use]
    pub fn in_root(mut self, root: PathBuf) -> Self {
        self.root = Some(root);
        self
    }

    /// The directory this executor's calls are confined to, if any.
    #[must_use]
    pub fn root(&self) -> Option<&Path> {
        self.root.as_deref()
    }

    /// Runs a call the turn has already made `sent_before` times.
    ///
    /// `edit_file` and `write_file` answer a repeat differently from the
    /// first time, and are told the count beside the call's arguments. No
    /// other tool hears of it.
    pub(crate) fn call_again(&self, args: Value, sent_before: usize) -> ToolFuture {
        if matches!(self.tool_name.as_str(), EDIT_FILE_TOOL | WRITE_FILE_TOOL) {
            self.call(with_sent_before(args, Some(sent_before)))
        } else {
            self.call(args)
        }
    }

    /// Runs a call for a chat that keeps in `known` what it read.
    /// `sent_before` is as for [`call_again`](Self::call_again), `None`
    /// where nobody counts.
    ///
    /// The file tools are told what is known beside the call's arguments,
    /// and say beside their results what they saw, wherever they run.
    pub(crate) fn call_knowing(
        &self,
        args: Value,
        sent_before: Option<usize>,
        known: &KnownFiles,
    ) -> ToolFuture {
        let (this, known) = (self.clone(), known.clone());
        let is_file_tool = matches!(
            self.tool_name.as_str(),
            READ_FILE_TOOL | EDIT_FILE_TOOL | WRITE_FILE_TOOL
        );
        if !is_file_tool {
            return match sent_before {
                Some(before) => self.call_again(args, before),
                None => self.call(args),
            };
        }
        Box::pin(async move {
            let knows = this.knows(&args, &known).await;
            let args = knows.beside(with_sent_before(args, sent_before));
            let mut result = this.call(args).await?;
            if let Some(seen) = Seen::take_from(&mut result) {
                known.sees(seen).await;
            }
            Ok(result)
        })
    }

    /// Why `write_file` would not replace its file, or `edit_file` not find
    /// its text there, as the file is now. It is asked before a person is.
    ///
    /// An edit is held against a file only when the chat has read some of
    /// it: what the tool says of any other would show the model lines that
    /// nobody let it read.
    pub(crate) async fn fails_on_its_file(
        &self,
        args: Value,
        known: &KnownFiles,
    ) -> Option<ToolError> {
        let look = match self.tool_name.as_str() {
            WRITE_FILE_TOOL => WriteFileTool::unread,
            EDIT_FILE_TOOL => EditFileTool::finds_no_place,
            _ => return None,
        };
        let MayChange::File(file) = self.may_change(&args) else {
            return None;
        };
        let knows = known.of(&file).await;
        if self.tool_name == EDIT_FILE_TOOL && knows == Knows::Nothing {
            return None;
        }
        let args = knows.beside(args);
        let look = tokio::task::spawn_blocking(move || look(args, &file));
        look.await.ok().flatten()
    }

    /// What is known of the file that the call replaces.
    async fn knows(&self, args: &Value, known: &KnownFiles) -> Knows {
        match self.may_change(args) {
            MayChange::File(file) if self.tool_name == WRITE_FILE_TOOL => known.of(&file).await,
            _ => Knows::Nothing,
        }
    }

    /// Why a call with these arguments is sure to be refused, when the
    /// arguments alone show it. `sent_before` is as for
    /// [`call_again`](Self::call_again), `None` where nobody counts.
    ///
    /// The tool's own check of its arguments comes first, as it does in
    /// [`call`](Self::call).
    pub(crate) fn cannot_work(
        &self,
        args: &Value,
        sent_before: Option<usize>,
    ) -> Option<ToolError> {
        if let Err(refused) = self.executor.validate_args(args) {
            return Some(refused);
        }
        if matches!(self.tool_name.as_str(), EDIT_FILE_TOOL | WRITE_FILE_TOOL) {
            let args = with_sent_before(args.clone(), sent_before);
            self.executor.cannot_work(&args)
        } else {
            self.executor.cannot_work(args)
        }
    }

    /// What a call with these arguments may change on the person's disk:
    /// for `write_file` and `edit_file` the one file, for `bash` anything.
    #[must_use]
    pub fn may_change(&self, args: &Value) -> MayChange {
        self.executor.may_change(args)
    }

    /// The tool's registered name.
    #[must_use]
    pub fn tool_name(&self) -> &str {
        &self.tool_name
    }

    /// Whether calls route through a sandbox.
    #[must_use]
    pub fn is_sandboxed(&self) -> bool {
        self.sandbox.is_some()
    }

    /// Runs the tool against `args`, sandboxed when so configured.
    ///
    /// The tool's own
    /// [`validate_args`](crate::tools::ToolExecutorTrait::validate_args)
    /// comes first, here and for every tool, so a check that a tool has only
    /// there holds for the model's calls too. Nothing runs when it refuses.
    ///
    /// The returned future is the same shape a
    /// [`Tool::call`](crate::tools::Tool::call) returns, so a wrapper tool
    /// can hand it straight back:
    ///
    /// ```rust,ignore
    /// fn call(&self, args: serde_json::Value) -> ToolFuture {
    ///     // ... approval, logging, rewriting ...
    ///     self.inner.call(args)
    /// }
    /// ```
    ///
    /// The future resolves to a [`ToolError`] when
    /// the sandbox cannot be created, the tool fails or times out, or — on
    /// the sandboxed path — the name is not one the sandbox worker knows.
    #[must_use = "the tool does not run until the returned future is awaited"]
    pub fn call(&self, args: Value) -> ToolFuture {
        let executor = Arc::clone(&self.executor);
        match &self.sandbox {
            Some(sandbox) => {
                let sandbox = sandbox.clone();
                let tool_name = self.tool_name.clone();
                let root = self.root.clone();
                Box::pin(async move {
                    executor.validate_args(&args)?;
                    sandbox.execute_in(root.as_deref(), &tool_name, args).await
                })
            }
            None => Box::pin(async move {
                executor.validate_args(&args)?;
                executor.execute(args).await
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::builtins::BuiltinTools;
    use crate::tools::sandbox::StubSandboxFactory;
    use serde_json::json;

    fn calculate_executor() -> Arc<BoxedToolExecutor> {
        BuiltinTools::all()
            .get_executor("calculate")
            .expect("calculate is a built-in")
    }

    #[tokio::test]
    async fn an_unsandboxed_executor_runs_in_process() {
        let executor = BuiltinExecutor::new("calculate", calculate_executor(), None);

        assert!(!executor.is_sandboxed());
        let result = executor
            .call(json!({"expression": "2 + 2"}))
            .await
            .expect("in-process calculate succeeds");
        assert_eq!(result["result"], json!(4.0));
    }

    #[tokio::test]
    async fn a_sandboxed_executor_routes_through_the_sandbox() {
        let sandbox = SandboxedExecution::new(Arc::new(StubSandboxFactory::new()));
        let bash = BuiltinTools::all().get_executor("bash").expect("bash");
        let executor = BuiltinExecutor::new("bash", bash, Some(sandbox));

        assert!(executor.is_sandboxed());
        let result = executor
            .call(json!({"command": "echo hi"}))
            .await
            .expect("the stub sandbox answers");
        // The stub echoes the dispatched tool name back, proving the call
        // went to the sandbox and not to the in-process executor.
        assert_eq!(result["code_preview"], json!("bash"));
        assert_eq!(result["status"], json!("stub"));
    }

    /// A tool whose only check is in `validate_args`, as the next one may be.
    #[derive(Debug)]
    struct ChecksOnlyThere;

    impl crate::tools::ToolExecutorTrait for ChecksOnlyThere {
        fn execute(&self, _args: Value) -> crate::tools::ToolExecutionFuture {
            Box::pin(async { panic!("it ran") })
        }

        fn validate_args(&self, _args: &Value) -> Result<(), ToolError> {
            Err(ToolError::validation_failed("any", "it is refused"))
        }
    }

    #[tokio::test]
    async fn a_check_that_stands_only_in_validate_args_holds_for_every_call() {
        let stub = || SandboxedExecution::new(Arc::new(StubSandboxFactory::new()));
        for tool in ["edit_file", "write_file", "read_file", "glob"] {
            for sandbox in [None, Some(stub())] {
                let executor: Arc<BoxedToolExecutor> = Arc::new(Box::new(ChecksOnlyThere));
                let executor = BuiltinExecutor::new(tool, executor, sandbox);

                let once = executor.call(json!({})).await;
                let again = executor.call_again(json!({}), 1).await;
                for answer in [once, again] {
                    let refused = answer.expect_err("a refusal").to_string();
                    assert!(refused.contains("it is refused"), "{tool}: {refused}");
                }
                assert!(executor.cannot_work(&json!({}), Some(0)).is_some());
            }
        }
    }

    #[test]
    fn debug_names_the_tool_without_leaking_the_executor() {
        let executor = BuiltinExecutor::new("calculate", calculate_executor(), None);
        let rendered = format!("{executor:?}");
        assert!(rendered.contains("calculate"), "{rendered}");
        assert!(rendered.contains("sandboxed: false"), "{rendered}");
    }
}
