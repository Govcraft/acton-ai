//! Send one JSON payload through a fresh copy of this executable.

use acton_sandbox::{run_if_sandbox_child, ProcessSandbox, ProcessSandboxConfig, Response};
use serde_json::json;

fn main() -> std::io::Result<()> {
    run_if_sandbox_child(|request| match request.tool_name.as_str() {
        "echo" => Response::ok(request.args),
        _ => Response::err("unknown operation"),
    });

    let sandbox = ProcessSandbox::new(std::env::current_exe()?, ProcessSandboxConfig::default());
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let payload = json!({"message": "hello"});
    let echoed = runtime
        .block_on(sandbox.execute("echo", payload.clone()))
        .map_err(std::io::Error::other)?;
    assert_eq!(echoed, payload);
    println!("{echoed}");
    Ok(())
}
