//! Example: a lead that delegates to two specialist agents
//!
//! The lead model is given two tools, `researcher` and `analyst`. Each is an
//! [`Agent`] with its own system prompt and its own tools, offered to the lead
//! through a [`Delegate`]. The lead decides when to call them and what to
//! ask; nothing in this file passes one answer on to the next.
//!
//! - **Researcher**: may use `web_fetch`, and nothing else.
//! - **Analyst**: may use `calculate`, and nothing else.
//! - **Lead**: has no tools of its own, only the two agents.
//!
//! Each task an agent is given runs as a turn of its own, from a clean
//! context. The runtime's tool policy, approval hook, budget and audit trail
//! cover those turns exactly as they cover the lead's. A `RunRecorder` on
//! the lead's prompt captures the specialists' work too, and the summary at
//! the end is printed from it.
//!
//! # Configuration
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
//! # Usage
//!
//! ```bash
//! cargo run --example multi_agent
//! ```

use acton_ai::prelude::*;
use acton_ai::record::{RunRecord, ToolResult};
use colored::Colorize;
use std::io::Write;
use std::time::Duration;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    println!("{}", "Multi-Agent Research Team".cyan().bold());
    println!("{}", "=========================".dimmed());
    eprintln!("{}", "Loading configuration from acton-ai.toml...".dimmed());
    eprintln!();

    // The runtime holds every tool any agent here may be given. With
    // `manual_builtins`, a prompt gets none of them unless it asks, which
    // leaves the lead with its two agents and nothing else.
    let runtime = ActonAI::builder()
        .app_name("multi-agent-research")
        .from_config()?
        .with_builtin_tools(&["web_fetch", "calculate"])
        .manual_builtins()
        .launch()
        .await?;

    // Two specialists. Each can use only the tools named in its own config.
    let researcher = Agent::create(
        &runtime,
        AgentConfig::new(
            "You are a research specialist. Use the web_fetch tool to retrieve data from \
             URLs. A country's latest population is at \
             https://api.worldbank.org/v2/country/{code}/indicator/SP.POP.TOTL?format=json&mrv=1, \
             where {code} is the country's three-letter ISO code, such as USA or FRA. \
             Answer with the facts you found and where they came from. If a page does not \
             have the answer, say so. Never fill it in from memory.",
        )
        .with_name("researcher")
        .with_tools(&["web_fetch"]),
    )?
    .start()
    .await;

    let analyst = Agent::create(
        &runtime,
        AgentConfig::new(
            "You are a data analyst. ALWAYS use the calculate tool for arithmetic. \
             Answer with the result and the expression you evaluated.",
        )
        .with_name("analyst")
        .with_tools(&["calculate"]),
    )?
    .start()
    .await;

    let question = "What is the population of the USA, and what is 15% of that number?";
    println!("{} {}\n", "User:".white().bold(), question);

    // The lead is offered the two agents as tools and decides how to use
    // them. A task that takes longer than its limit is stopped, and the lead
    // is told.
    let recorder = runtime.record_run().await;
    let answer = runtime
        .prompt(question)
        .system(
            "You lead a small team. Ask the researcher for facts and the analyst for \
             any arithmetic; do neither yourself. Each of them sees only the task you \
             write, so put everything they need into it. Then answer the user in two \
             or three sentences.",
        )
        .with_delegate(
            Delegate::new(
                "researcher",
                "Finds facts on the web. Give it one question to answer.",
                &researcher,
            )
            .timeout(Duration::from_secs(120)),
        )
        .with_delegate(
            Delegate::new(
                "analyst",
                "Does arithmetic exactly. Give it the numbers and what to compute.",
                &analyst,
            )
            .timeout(Duration::from_secs(60)),
        )
        .record(&recorder)
        .on_token(|token| {
            print!("{token}");
            std::io::stdout().flush().ok();
        })
        .collect()
        .await?;
    println!("\n");

    println!("{}", "=========================".dimmed());
    summarize(&recorder.finish().await?);
    println!(
        "\n{} {} delegated tasks",
        "Lead:".green().bold(),
        answer.tool_calls.len().to_string().green()
    );

    runtime.shutdown().await?;
    Ok(())
}

/// Prints who did what, from the record of the run.
fn summarize(record: &RunRecord) {
    println!("{}", "Who did what:".cyan().bold());
    for call in &record.tool_calls {
        let who = call.agent.as_deref().unwrap_or("lead");
        let outcome = match &call.result {
            ToolResult::Ok(_) => "ok".green(),
            ToolResult::Error(error) => format!("failed: {error}").red(),
        };
        println!(
            "  {:<11} {} {} {}",
            format!("[{who}]").blue(),
            call.name.yellow(),
            format!("({} ms)", call.duration_ms).dimmed(),
            outcome
        );
    }

    println!("{}", "Tokens:".cyan().bold());
    for who in ["lead", "researcher", "analyst"] {
        let rounds = record
            .rounds
            .iter()
            .filter(|round| round.agent.as_deref().unwrap_or("lead") == who);
        let (requests, tokens) = rounds.fold((0, 0), |(requests, tokens), round| {
            (requests + 1, tokens + round.usage.total_tokens())
        });
        println!(
            "  {:<11} {} requests, {} tokens",
            format!("[{who}]").blue(),
            requests,
            tokens.to_string().green()
        );
    }
}
