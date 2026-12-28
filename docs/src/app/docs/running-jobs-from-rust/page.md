---
title: Running Jobs from Rust
---

A program can run the jobs of its configuration itself. `acton_ai::job` holds the rules that `acton-ai run-job` goes by, so a job behaves the same whether a terminal, a server or a desktop app starts it. It needs Acton AI 0.45.0 or later.

See [Running Jobs](/docs/running-jobs) for what a job is and how to define one.

## Start a job and give it input

```rust
use std::path::Path;
use std::time::Duration;

use acton_ai::job::{Job, JobEnding, JobInput, JobSetup};
use acton_ai::tools::sandbox::process::runner::run_if_sandbox_child;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // First, in every program that starts jobs: a sandboxed tool runs in a
    // second copy of the program.
    run_if_sandbox_child();
    tokio::runtime::Runtime::new()?.block_on(triage("The app crashes on login."))
}

async fn triage(ticket: &str) -> Result<(), Box<dyn std::error::Error>> {
    let file = Path::new("/work/acton-ai.toml");
    let config = acton_ai::config::from_path(file)?;
    let setup = JobSetup::new(config, "triage", "/work/project").settings_file(file);
    let job = Job::start(setup).await?;

    let done = job.run(JobInput::text(ticket).param("lang", "en")).await?;
    match done.ending {
        JobEnding::Answered(answer) => println!("{}", answer.text()),
        JobEnding::Failed(error) => eprintln!("{error}"),
        _ => {}
    }

    let used = job.shutdown(Duration::from_secs(10)).await;
    used.stopped?;
    Ok(())
}
```

`JobSetup::new` takes the configuration, the job's name and the folder its tools work in. `settings_file` names the file the configuration came from. The prompt and answer files of the job are looked for beside it, and the job's tools can't change it.

`Job::start` reads what the job names, starts its MCP servers and skills, and returns an error if the job can't run as it was written. A misspelled tool, a missing prompt file or a ChatGPT plan nobody is signed in to is found here, before a model is asked.

One `Job` takes any number of inputs. Start it once and call `run` for each.

## What a run gives back

`run` returns an error only when there was no run: the job had no input, was busy or was stopping. A run that began and failed is a `JobFinished` too, because what it did and what it cost still matter.

| Field | What it holds |
| --- | --- |
| `ending` | `Answered`, `Failed` with the error, or `Stopped` |
| `response` | The model's last reply, with its token count |
| `tool_calls` | The tools it called, in order |
| `usage`, `cost_microusd`, `took` | What it used, cost and how long it took |
| `record` | Everything that happened, as data |
| `files` | The files you asked for with `record_to` and `trajectory_to` |
| `record_error` | Why the record couldn't be kept. The answer stands |

An answer is `Text`, a `Value` that satisfies the job's JSON Schema, or a proposed `ToolCall` that nothing ran. `answer.text()` gives any of them as text.

## Change something for this program

```rust
use acton_ai::job::JobOverrides;

let over = JobOverrides::default()
    .provider("local")
    .max_tokens(800)
    .max_rounds(5);
let setup = JobSetup::new(config, "triage", "/work/project").overriding(over);
```

These come before what the job says, which comes before what its provider says. `run-job` turns its flags into the same `JobOverrides`.

`JobSetup::building` adds what a file can't hold, such as a tool or a [model client](/docs/custom-model-clients) of your own.

## What a job may do

Nobody is there to ask while a job runs. These hold unless you say otherwise:

- **A tool call that could change something is refused**, and the model is told why. It runs if the job lists the tool under `tools` or `[tool_policy] allow` does. A written `deny` comes before both.
- **`approval = "auto"` doesn't count.** Call `follow_auto()` if the job should do what the file says. The command does.
- **`web_search` and `latest_release` are left out** unless the job names them, since their answers change from day to day. `tools = ["*"]` means the other built-in tools.
- **The job isn't told the date or the project's saved facts.** Ask for them with `telling_the_date(true)` and `telling_project_facts(true)`.
- **The `AGENTS.md` files of the workspace are read as the job starts** and sent to its provider with nobody asked. If your program asks its person about them, hand over what they agreed to with `instructed_by(..)`. The job then reads none itself.
- **Its rules stay as they are** for as long as the `Job` is there, whatever happens to the file. Read the file again and start another `Job` to use an edit.

`job.facts()` says what was settled: the provider and model, the tools, the approval mode, the `AGENTS.md` files in the prompt and what holds the built-in tools.

{% callout type="warning" title="A folder's own configuration" %}
The command holds back risky settings of an `acton-ai.toml` that it finds in a folder until its person agrees to them. The library takes the configuration you hand it. Don't read one from a folder you don't trust.
{% /callout %}

## Show a run as it goes

An actor doesn't wait in a handler. It sends `RunJob` to `job.handle()` and is told at once whether the run began. It then hears the messages a chat's front end hears, and one `JobFinished` after the last of them.

```rust
use acton_ai::conversation::StreamToken;
use acton_ai::job::{JobFinished, JobInput, JobStarted, RunJob, StopJob};
use acton_ai::prelude::*;

#[acton_actor]
struct Screen;

let mut screen = app.new_actor::<Screen>();
screen.act_on_sync::<StreamToken>(|_, ctx| print!("{}", ctx.message().text));
screen.act_on_sync::<JobFinished>(|_, ctx| println!("\n{:?}", ctx.message().ending));
let screen = screen.start().await;

let runs = job.handle().ok_or("the job has stopped")?;
let run = RunJob::new(JobInput::text(ticket), &screen);
let id = run.run().clone();
let JobStarted { result, .. } = runs.ask(run).await?;
result?;

// Later, if the person has seen enough:
runs.send(StopJob { run: id }).await;
```

A stopped run is over once its tools have let go, so its record is complete. Dropping the future of `job.run()` stops a run as well.

## More than one run

The runs of a job share a folder, so one goes at a time. `at_once(4)` lets four go. A run over the limit gets `JobErrorKind::Busy` and isn't queued.

## Beside an engine you have already

A `Job` has a runtime of its own. `Job::start_beside(setup, &ai)` has it count on the books of your `ActonAI` and under its spending cap, and use its ChatGPT sign-in. A provider that both have, with the same name, address and `requests_per_minute`, has one limit for both. It starts no run once that engine drains. If the engine keeps an audit trail, the job keeps its own in a file beside it, because a trail has one writer. Shut the job down before the engine.

## A job inside a job's tool

A tool may start another `Job` and wait for it. Stopping the outer run stops the inner one. A tool that runs the very job it was called from is told that the job is busy.

Nothing but money ends a job that keeps starting new ones. Start them beside an engine with a [spending cap](/docs/api-acton-ai), and the cap ends it.
