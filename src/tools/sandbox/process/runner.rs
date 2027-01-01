//! Child dispatch for Acton-AI built-in tools.

use std::path::{Path, PathBuf};

use serde_json::Value;
use tokio::runtime::Builder;

pub use acton_sandbox::runner::env_vars;

use super::protocol::{Request, Response};
use crate::tools::builtins::{BashTool, EditFileTool, WriteFileTool};
use crate::tools::check::{CheckTool, CHECK};
use crate::tools::{ToolError, ToolExecutorTrait};

/// Detours into the sandbox runner when this process was re-exec'd as a
/// sandbox child, and returns immediately otherwise.
///
/// The process sandbox re-execs the *current binary* and relies on that
/// binary routing into [`main`] when `ACTON_AI_SANDBOX_RUNNER=1` is set —
/// `acton-ai`'s own entry point does exactly this. A downstream embedder
/// whose binary hosts the framework as a library must uphold the same
/// contract, or the re-exec'd child will run their whole application against
/// the sandbox protocol. This helper is that contract in one call: put it at
/// the very top of `main()`, before any runtime, socket, or CLI setup.
///
/// ```rust,ignore
/// fn main() {
///     // Must run first: the sandbox child is a bounded one-shot executor
///     // and must never boot the application around it.
///     acton_ai::tools::sandbox::process::runner::run_if_sandbox_child();
///
///     my_daemon::main();
/// }
/// ```
pub fn run_if_sandbox_child() {
    acton_sandbox::run_if_sandbox_child(dispatch);
    GUARDED.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Set once this program has shown that it turns into the sandbox child
/// when it is started as one.
static GUARDED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether [`run_if_sandbox_child`] has been called in this process.
///
/// The process sandbox starts a second copy of the running program. A
/// program that never made this call would start its whole application
/// again instead of the one-shot child, so the sandbox refuses to start a
/// copy until the call has been made.
#[must_use]
pub fn child_guard_was_called() -> bool {
    GUARDED.load(std::sync::atomic::Ordering::Relaxed)
}

/// What to tell someone whose program has not made the call.
pub(crate) const GUARD_MISSING: &str = concat!(
    "the sandbox runs a second copy of this program, and this program has not said it can be one. ",
    "Call `acton_ai::tools::sandbox::process::runner::run_if_sandbox_child()` as the first line ",
    "of `main`, or switch the sandbox off with `[sandbox] enabled = false`",
);

/// Whether the sandbox runner can dispatch `tool_name`.
///
/// The child executes a fixed set of built-ins — the sandboxed ones — and
/// nothing else: custom `#[tool]` functions and MCP tools cannot cross the
/// process boundary. Embedders routing work through
/// [`SandboxedExecution`](crate::tools::sandbox::SandboxedExecution) use this
/// to decide, before spawning a child, whether a name will resolve inside it.
#[must_use]
pub fn supports(tool_name: &str) -> bool {
    sandbox_tool(tool_name, None).is_some()
}

/// The single source of truth for what the child can run.
///
/// [`supports`] and [`dispatch_async`] both consult this, so the advertised
/// set and the dispatched set cannot drift apart.
///
/// `root`, when the parent named one, is the only directory these tools may
/// touch — the same boundary the caller's session is held to, carried across
/// the process edge rather than re-derived from wherever the child landed.
fn sandbox_tool(tool_name: &str, root: Option<&Path>) -> Option<Box<dyn ToolExecutorTrait>> {
    let root = root.map(Path::to_path_buf);
    // Landlock keeps the child out of these where it is enforced. The
    // tools refuse them as well, for a kernel that enforces nothing.
    let kept_out = paths_from_env(env_vars::KEPT_OUT_PATHS);
    let shielded = || paths_from_env(env_vars::SHIELDED_PATHS);
    let unwritable = || paths_from_env(env_vars::UNWRITABLE_PATHS);
    match tool_name {
        "bash" => Some(Box::new({
            let bash = BashTool::new().in_callers_group().with_kept_out(kept_out);
            match root {
                Some(root) => bash.with_root(root),
                None => bash,
            }
        }) as Box<dyn ToolExecutorTrait>),
        "write_file" => Some(Box::new({
            let tool = WriteFileTool::new()
                .with_kept_out(kept_out)
                .with_shielded(shielded())
                .with_unwritable(unwritable());
            match root {
                Some(root) => tool.with_root(root),
                None => tool,
            }
        }) as Box<dyn ToolExecutorTrait>),
        "edit_file" => Some(Box::new({
            let tool = EditFileTool::new()
                .with_kept_out(kept_out)
                .with_shielded(shielded())
                .with_unwritable(unwritable());
            match root {
                Some(root) => tool.with_root(root),
                None => tool,
            }
        }) as Box<dyn ToolExecutorTrait>),
        CHECK => Some(Box::new(CheckTool::new(root).in_callers_group())),
        _ => None,
    }
}

/// The folders the parent lists in the variable `name`.
fn paths_from_env(name: &str) -> Vec<PathBuf> {
    std::env::var_os(name)
        .map(|raw| {
            std::env::split_paths(&raw)
                .filter(|path| !path.as_os_str().is_empty())
                .collect()
        })
        .unwrap_or_default()
}

/// The directory the parent confined this child to, if any.
fn root_from_env() -> Option<PathBuf> {
    std::env::var_os(env_vars::ROOT).map(PathBuf::from)
}

/// Child entry point.
///
/// Reads one [`Request`] from stdin, executes it against the in-process tool
/// registry, writes one [`Response`] to stdout, and terminates the process.
///
/// # Panics
///
/// This function never returns. Fatal errors before the response is emitted
/// cause the process to exit with code `1` after best-effort emitting an
/// error response.
pub fn main() -> ! {
    acton_sandbox::runner::run_child(dispatch)
}

/// Pure dispatcher: maps a [`Request`] to a [`Response`] by running the
/// named tool against its in-process executor.
///
/// Unknown tool names yield an `Err` response; tool-level failures are also
/// mapped to `Err` responses rather than propagating up the stack.
///
/// This function owns a minimal `current_thread` tokio runtime so it can
/// drive the async `ToolExecutorTrait::execute` without requiring the caller
/// to already be inside an async context. The runtime is built once per
/// invocation and dropped before the function returns.
#[must_use]
pub fn dispatch(req: Request) -> Response {
    let runtime = match Builder::new_current_thread().enable_all().build() {
        Ok(rt) => rt,
        Err(err) => {
            return Response::err(format!("sandbox: failed to build tokio runtime: {err}"));
        }
    };

    runtime.block_on(dispatch_async(req))
}

/// Async core of [`dispatch`]. Split out so callers that already have a
/// tokio runtime (notably tests) can `await` it directly.
pub async fn dispatch_async(req: Request) -> Response {
    let Request {
        tool_name, args, ..
    } = req;

    let result: Result<Value, ToolError> =
        match sandbox_tool(&tool_name, root_from_env().as_deref()) {
            Some(tool) => tool.execute(args).await,
            None => Err(ToolError::not_found(&tool_name)),
        };

    match result {
        Ok(value) => Response::ok(value),
        Err(err) => Response::err(err.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn dispatch_unknown_tool_returns_err() {
        let req = Request {
            tool_name: "nope".to_string(),
            args: json!({}),
            deadline_ms: 0,
        };
        let resp = dispatch(req);
        let err = resp.result.expect_err("unknown tool must fail");
        assert!(
            err.contains("nope"),
            "error should mention the unknown tool, got: {err}"
        );
    }

    // Needs a real POSIX bash on PATH, which Windows does not guarantee.
    #[cfg(unix)]
    #[test]
    fn dispatch_bash_echo_succeeds() {
        let req = Request {
            tool_name: "bash".to_string(),
            args: json!({"command": "echo hello"}),
            deadline_ms: 0,
        };
        let resp = dispatch(req);
        let value = resp
            .result
            .expect("bash echo should succeed in a healthy environment");
        let stdout = value
            .get("stdout")
            .and_then(Value::as_str)
            .expect("bash response must include stdout");
        assert!(
            stdout.contains("hello"),
            "stdout should contain echoed text, got: {stdout}"
        );
    }

    #[test]
    fn dispatch_write_file_creates_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("note.txt");
        let req = Request {
            tool_name: "write_file".to_string(),
            args: json!({
                "path": path.to_str().unwrap(),
                "content": "sandbox ok",
            }),
            deadline_ms: 0,
        };
        let resp = dispatch(req);
        resp.result
            .as_ref()
            .expect("write_file should succeed when path is writable");
        let written = std::fs::read_to_string(&path).expect("file should exist");
        assert_eq!(written, "sandbox ok");
    }
}
