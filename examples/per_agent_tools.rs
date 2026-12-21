//! Example: Per-Agent Tool Configuration
//!
//! Two agents share one runtime and its tools, but each can use only the
//! tools its own configuration names. It shows:
//!
//! 1. Giving an agent specific tools with `AgentConfig::with_tools`
//! 2. Starting agents with `Agent::create`
//! 3. Prompting an agent and handling its answer
//! 4. What happens when an agent asks for a tool the runtime does not have
//!
//! ## Configuration
//!
//! Create an `acton-ai.toml` file in the project root or at
//! `~/.config/acton-ai/config.toml`:
//!
//! ```toml
//! default_provider = "ollama"
//!
//! [providers.ollama]
//! type = "ollama"
//! model = "qwen2.5:7b"
//! base_url = "http://localhost:11434/v1"
//! ```
//!
//! ## Usage
//!
//! ```bash
//! cargo run --example per_agent_tools
//! ```

use acton_ai::prelude::*;
use colored::Colorize;
use std::time::Duration;

/// How long to wait for one answer.
const PATIENCE: Duration = Duration::from_secs(300);

/// Starts an agent and says which tools it has.
async fn start(runtime: &ActonAI, name: &str, config: AgentConfig) -> anyhow::Result<ActorHandle> {
    println!("{} {}", name.cyan().bold(), config.tools.join(", ").green());
    let agent = Agent::create(runtime, config.with_name(name))?;
    Ok(agent.start().await)
}

/// Prompts an agent and prints what it did and said.
async fn ask(agent: &ActorHandle, name: &str, question: &str) -> anyhow::Result<()> {
    println!("\n{} {question}", format!("[to {name}]").blue().bold());
    let answer = agent
        .ask_with_timeout(UserPrompt::new(question), PATIENCE)
        .await?;
    let response = answer.result?;
    for call in &response.tool_calls {
        println!("  {} {}", "used".dimmed(), call.name.yellow());
    }
    println!("{}", response.text);
    Ok(())
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    eprintln!("{}", "Loading configuration from acton-ai.toml...".dimmed());

    // The runtime decides which tools exist. No agent can go beyond them.
    let runtime = ActonAI::builder()
        .app_name("per-agent-tools")
        .from_config()?
        .with_builtin_tools(&["read_file", "glob", "grep", "calculate"])
        .launch()
        .await?;

    let reader = start(
        &runtime,
        "FileReader",
        AgentConfig::new("You find and read files. Use your tools, then answer briefly.")
            .with_tools(&["read_file", "glob"]),
    )
    .await?;
    let analyst = start(
        &runtime,
        "Analyst",
        AgentConfig::new("You do arithmetic. Always use the calculate tool, then answer briefly.")
            .with_tools(&["calculate"]),
    )
    .await?;

    // `bash` is not one of the runtime's tools, so this agent is refused
    // before it exists rather than misbehaving once it runs.
    let config = AgentConfig::new("You run commands.").with_tool("bash");
    if let Err(error) = Agent::create(&runtime, config) {
        println!("{} {error}", "Refused:".red().bold());
    }

    ask(
        &reader,
        "FileReader",
        "Which package does ./Cargo.toml define?",
    )
    .await?;
    ask(&analyst, "Analyst", "What is 15% of 331900000?").await?;

    runtime.shutdown().await?;
    Ok(())
}
