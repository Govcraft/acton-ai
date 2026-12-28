---
title: Development Setup
---

Everything you need to clone, build, test, and contribute to acton-ai.

---

## Prerequisites

### Rust toolchain

Install Rust via [rustup](https://rustup.rs):

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

Use a current stable Rust toolchain. The main crate targets edition 2021 and declares Rust 1.91 as its minimum. Verify your installation and install cargo-nextest.

```bash
rustc --version
cargo --version
cargo install cargo-nextest --locked
```

### System dependencies

**Linux (Ubuntu / Debian):**

```bash
sudo apt-get update
sudo apt-get install -y build-essential pkg-config libssl-dev
```

**macOS:**

Xcode Command Line Tools are sufficient:

```bash
xcode-select --install
```

### Sandbox testing

The tool sandbox is a cross-platform process sandbox. No hypervisor is required. Sandboxed tool calls re-exec the current binary as a child process, apply rlimits and a wall-clock timeout, and on Linux additionally install a best-effort `landlock` + `seccomp` filter before running the tool.

The hardening layer is gated by the `sandbox-hardening` Cargo feature, which is enabled by default on Linux and compiled out on other platforms. Sandbox tests build and run on Linux (x86_64 + aarch64), macOS (Intel + Apple Silicon), and Windows x86_64 without any extra system dependencies.

{% callout type="note" title="Running sandbox tests without hardening" %}
To test the rlimits-only path (useful when reproducing behavior on older Linux kernels), build with `--no-default-features`. The sandbox still enforces resource limits and timeouts; only the landlock/seccomp layer is skipped.
{% /callout %}

### Optional: Ollama for integration testing

Many examples and integration tests use [Ollama](https://ollama.com) for local LLM access:

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull a small model for testing
ollama pull qwen2.5:7b
```

---

## Cloning the repository

```bash
git clone https://github.com/Govcraft/acton-ai.git
cd acton-ai
```

The Rust workspace contains the main runtime in `src/`, standalone libraries in `crates/`, examples in `examples/` and a Next.js site in `docs/`.

---

## Building the project

### Standard build

```bash
cargo build
```

See [Installation](/docs/installation#feature-flags) for the default features and TLS options.

### Build the documentation

Generate API documentation with `cargo doc --workspace --no-deps`. Build the website from the repository root with Node.js 20 and pnpm 10.

```bash
pnpm --dir docs install --frozen-lockfile
NEXT_PUBLIC_BASE_PATH=/acton-ai pnpm --dir docs build
```

The static export goes to `docs/out/`.

---

## Running tests

Run the workspace tests and documentation examples separately.

```bash
cargo nextest run --workspace
cargo test --workspace --doc
```

On Linux, `scripts/tests-leave-nothing.sh --workspace` runs the same tests with empty data and configuration folders and fails when a test leaves a file there, as the pull request check does. It touches nothing of yours, so an acton-ai in use on the same machine does not matter. A test that saves a setting gives its runtime a folder with `config_records_in`.

To focus on the model client or job selection, run one of these commands.

```bash
cargo nextest run -p acton-llm
cargo nextest run -p acton-ai --test run_job_tools
```

---

## Running examples

The `examples/` directory contains runnable examples demonstrating various features:

| Example | Description |
| --- | --- |
| `ollama_chat` | Basic chat with Ollama |
| `ollama_chat_advanced` | Advanced chat with streaming and system prompts |
| `ollama_tools` | Tool usage with Ollama |
| `conversation` | Multi-turn conversation management |
| `multi_provider` | Using multiple LLM providers |
| `multi_agent` | Multi-agent collaboration |
| `per_agent_tools` | Per-agent tool configuration |
| `process_sandbox` | Process-sandboxed bash execution |
| `agent_skills` | Agent skills system — loading and activating `.md` skills |

Run an example:

```bash
cargo run --example ollama_chat
cargo run --example agent_skills
```

{% callout type="note" title="LLM provider required" %}
Most examples require a running Ollama instance or an API key for Anthropic/OpenAI. Check the example source for provider configuration details.
{% /callout %}

---

## Development workflow tips

### Clippy

Always run Clippy before submitting changes:

```bash
cargo clippy --workspace --all-targets --all-features -- -D warnings
```

See the [Code Standards](/docs/code-standards) page for Clippy configuration details and known warnings.

### Formatting

Format your code with rustfmt:

```bash
cargo fmt
```

Check formatting without modifying files:

```bash
cargo fmt --all -- --check
```

### Watch mode

For rapid iteration, use `cargo-watch` to automatically rebuild on file changes:

```bash
cargo install cargo-watch
cargo watch -x check
```

Or run tests on every save:

```bash
cargo watch -x 'nextest run --workspace'
```

### Logging during development

Acton-ai uses `tracing` for structured logging. Set the `RUST_LOG` environment variable to control log output:

```bash
# See debug output from acton-ai
RUST_LOG=acton_ai=debug cargo run --example ollama_chat

# See trace-level output for a specific module
RUST_LOG=acton_ai::llm=trace cargo run --example ollama_chat

# See all logs at info level
RUST_LOG=info cargo nextest run --workspace --no-capture
```

### Useful cargo commands

```bash
# Check for compilation errors without building (faster)
cargo check

# Check with all features enabled
cargo check --all-features

# Build in release mode (for benchmarking)
cargo build --release

# View the dependency tree
cargo tree

# Check for outdated dependencies
cargo install cargo-outdated
cargo outdated
```

---

### Changelog entries

A pull request does not edit `CHANGELOG.md` or the upgrade guide of the next release. Add `changelog.d/<PR number>.md` with the entry under its section heading, such as `### Fixed`. Text for the upgrade guide goes in `changelog.d/<PR number>.guide.md`. The files are folded into the changelog and the guide when a release is prepared. See [changelog.d/README.md](https://github.com/Govcraft/acton-ai/blob/main/changelog.d/README.md).

## Project structure

```text
acton-ai/
  src/
    lib.rs            # Crate root, module declarations, prelude
    facade.rs         # High-level ActonAI facade (builder pattern)
    agent/            # Agent actor (individual AI agents)
    llm/              # LLM provider actor and shared client types
    tools/            # Tool registry, executors, builtins, sandbox
    memory/           # Persistence and context window management
    conversation.rs   # Actor-backed Conversation handle
    prompt.rs         # Fluent PromptBuilder API
    stream.rs         # Stream handling traits
    messages/         # Actor message definitions
    types/            # Identifiers for agents, turns and requests
    error.rs          # Error type hierarchy
    config/           # Configuration file loading
  crates/             # Standalone libraries including acton-llm and acton-inference-accounting
  examples/           # Runnable example programs
  docs/               # Documentation site (Next.js + Markdoc)
  Cargo.toml          # Package manifest
```

For a deeper look at the module responsibilities and how they interact, see the [Architecture Overview](/docs/architecture-overview) page.

---

## Next steps

- [Architecture Overview](/docs/architecture-overview) -- understand the actor hierarchy and message flow
- [Code Standards](/docs/code-standards) -- coding conventions, error handling patterns, and PR process
- [Two API Levels](/docs/two-api-levels) -- understand the high-level facade vs. low-level actor API
