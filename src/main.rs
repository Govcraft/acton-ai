//! Acton-AI CLI entry point.
//!
//! This binary provides a command-line interface for the Acton-AI framework.
//! For library usage, see the `acton_ai` crate documentation.
//!
//! The same binary is also re-execed by the process sandbox as a child
//! worker. When the environment variable `ACTON_AI_SANDBOX_RUNNER=1` is set,
//! the entry point detours into [`acton_ai::tools::sandbox::process::runner::main`]
//! *before* any clap parsing or actor-runtime setup.

use acton_ai::cli::Cli;
use clap::Parser;

/// The static Linux build brings its own allocator. musl's has one lock for
/// the whole process, and it made an evaluation with long inputs, eight
/// trials at a time, take 24 seconds instead of 6.
///
/// An allocator that reserves a large range of addresses up front, as
/// mimalloc does, cannot be used: this binary is also the sandbox's child,
/// where the reservation counts against `max_memory_mb`.
#[cfg(target_env = "musl")]
#[global_allocator]
static ALLOCATOR: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

fn main() {
    // Sandbox runner mode: re-execed child from ProcessSandbox. Never returns
    // when the runner env var is set. Must run before any actor/tokio runtime
    // construction so the child stays a minimal one-shot executor. This is
    // the same guard embedder binaries are told to install, so the CLI and
    // the documented contract cannot drift apart.
    acton_ai::tools::sandbox::process::runner::run_if_sandbox_child();

    // Before clap, before the tokio runtime, before anything that could open a
    // socket: rustls honours only the first crypto provider installed in a
    // process, so a FIPS build has exactly one chance to install the right
    // one and this is it.
    if let Err(error) = acton_ai::fips::install_crypto_provider() {
        eprintln!("error: {error}");
        std::process::exit(acton_ai::cli::error::exit_code::RUNTIME_ERROR);
    }

    on_a_roomy_thread(cli_main);
}

/// The stack the command line runs on, on every platform.
///
/// What a main thread gets is the platform's choice: 8 MiB on Linux and
/// macOS, 1 MiB on Windows. An unoptimized build of this program needs
/// about 1 MiB to launch a runtime, so on Windows it ran out, and every
/// feature moved the line. Asking for the size makes the program behave
/// the same everywhere, and leaves room.
const STACK_BYTES: usize = 8 * 1024 * 1024;

/// Runs `command` on a thread with [`STACK_BYTES`] of stack and waits for it.
///
/// `command` ends the process itself with its exit code. Signals are not
/// tied to a thread: Tokio's handlers are installed for the process, and a
/// signal nobody handles ends the process whichever thread is running. The
/// thread is named `main` so a panic reads as it did, and it exits with the
/// code a panic on the main thread exits with.
fn on_a_roomy_thread(command: fn()) {
    /// What the standard library exits with after a panic on the main thread.
    const PANICKED: i32 = 101;

    let thread = std::thread::Builder::new()
        .name("main".to_string())
        .stack_size(STACK_BYTES)
        .spawn(command);
    match thread {
        Ok(thread) => {
            if thread.join().is_err() {
                std::process::exit(PANICKED);
            }
        }
        // No thread to be had. The main thread may still be enough.
        Err(_) => command(),
    }
}

/// Regular CLI entry point.
///
/// The `#[acton_main]` proc-macro hard-codes `fn main`, so we inline the
/// tokio runtime setup it would have generated and invoke our async body
/// manually.
fn cli_main() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed to build acton tokio runtime");
    let exit_code = runtime.block_on(async {
        let cli = Cli::parse();
        acton_ai::cli::stopping::run(cli).await
    });
    acton_ai::cli::stopping::stop_commands();
    std::process::exit(exit_code);
}
