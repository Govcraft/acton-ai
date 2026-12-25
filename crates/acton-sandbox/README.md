# acton-sandbox

Run one JSON request in a fresh subprocess. The parent starts a child, passes an allowlisted environment and a temporary directory, and waits for a framed response. The application decides which operations the child can run.

## Try the echo example

Run `cargo run --example echo` from the crate directory. For your own binary, add `acton-sandbox`, `serde_json`, and Tokio with the `rt` feature.

```rust,no_run
use acton_sandbox::{run_if_sandbox_child, ProcessSandbox, ProcessSandboxConfig, Response};
use serde_json::json;

fn main() -> std::io::Result<()> {
    run_if_sandbox_child(|request| match request.tool_name.as_str() {
        "echo" => Response::ok(request.args),
        _ => Response::err("unknown operation"),
    });

    let sandbox = ProcessSandbox::new(std::env::current_exe()?, ProcessSandboxConfig::default());
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    let echoed = runtime.block_on(sandbox.execute("echo", json!({"message": "hello"})))
        .map_err(std::io::Error::other)?;
    println!("{echoed}");
    Ok(())
}
```

Call `run_if_sandbox_child` before starting the application runtime. The dispatcher runs once in the child. Reserve stdout for the protocol and write diagnostics to stderr.

## Isolation limits

- On Unix, the child applies CPU, address-space and file-size limits. On macOS the data-size limit is best effort. Windows has no resource limits in this crate.
- The parent enforces a timeout while waiting for a response. An operation that times out, fails or whose future is dropped is stopped with everything it started: its process group on Unix, on Linux also descendants in groups of their own, and its job object on Windows. A daemon that left both its group and its parent survives, and on other platforms so do descendants. A successful operation keeps what it left running in the background.
- Linux builds enable the `sandbox-hardening` feature by default. It applies Landlock filesystem rules and a seccomp filter. The default policy tolerates installation failures. Use `HardeningMode::Enforce` to make installation failures fatal on a Linux build with this feature. Other builds skip these controls.
- An application must validate inputs and authorize the selected operation and working directory. The sandbox does not restrict network access. A working directory alone provides no filesystem isolation.
