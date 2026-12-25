//! Example: Crash Recovery
//!
//! Kills an agent in the middle of a task, with `SIGKILL`, and restarts it.
//! Then checks what the restart did, from the files the run left behind:
//!
//! 1. No tool call that had finished ran a second time.
//! 2. A call that was cut off was handled by what its tool declares: an
//!    idempotent tool ran again, and one that is not was left alone and the
//!    model was told.
//! 3. The audit trail the two processes wrote is one chain, and it verifies.
//! 4. The budget of the restarted process counts what the killed one spent.
//!    The budget keeps a ledger file, and the restart reads it back.
//! 5. A request that could take spending past the cap is refused before it
//!    is sent, so spending never passes the cap.
//!
//! Each check prints `PASS` or `FAIL`, and the example exits with an error if
//! any fails.
//!
//! The kill is a process kill. It says nothing about a power cut, where
//! what matters is what had reached the disk.
//!
//! # No model needed
//!
//! The "model" is a small server inside this example that speaks the OpenAI
//! chat format and follows fixed rules (see [`model`]). It keeps no state. It
//! decides what to do next from the conversation it is sent, as a real model
//! does, so if the runtime lost a tool result across the restart, it would
//! ask for that tool again and the checks would catch it.
//!
//! # The task
//!
//! "Charge invoice INV-1042, record the payment and send the receipt." The
//! tools append to files, so every execution leaves a line that can be
//! counted afterwards:
//!
//! | Tool             | Idempotent | Effect                         |
//! |------------------|------------|--------------------------------|
//! | `charge_card`    | no         | appends a line to `charges`    |
//! | `find_charge`    | yes        | reads `charges`                |
//! | `record_payment` | no         | appends a line to `ledger`     |
//! | `send_receipt`   | yes        | appends a line to `receipts`   |
//!
//! Two runs, each in its own directory and each with its own kill:
//!
//! - **after-charge**: killed while `send_receipt` runs. The charge and the
//!   ledger entry have finished.
//! - **during-charge**: killed inside `charge_card`, after the charge went
//!   through and before the tool returned.
//!
//! # Usage
//!
//! ```bash
//! cargo run --example crash_recovery
//! ```
//!
//! The run's files are kept in a temporary directory whose path is printed,
//! so the CLI can check a trail independently:
//!
//! ```bash
//! acton-ai audit verify --file <path>/after-charge/audit.jsonl
//! ```

use acton_ai::audit::parse_entries;
use acton_ai::checkpoint::{CheckpointConfig, ResumePolicy};
use acton_ai::prelude::*;
use acton_ai::tools::ToolError;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{Duration, Instant};

const INVOICE: &str = "INV-1042";
const TASK: &str =
    "Charge invoice INV-1042 for 12900 cents, record the payment and send the receipt.";

/// Prices for the scripted model, so the budget has something to measure.
const DOLLARS_PER_MTOK: (f64, f64) = (3.0, 15.0);
/// Far above what the task costs. The recovery runs must never reach it.
const TASK_BUDGET_USD: f64 = 0.05;
/// Below what the task costs. The budget run must be refused.
const TIGHT_BUDGET_USD: f64 = 0.0055;
/// The most output a request may ask for. With the price of output, this is
/// most of what the budget sets aside for each request before sending it.
const MAX_OUTPUT_TOKENS: u32 = 256;

type Failure = Box<dyn std::error::Error + Send + Sync>;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let outcome = match args.as_slice() {
        [] => orchestrate(),
        [role, dir, kill_in] if role == "worker" => worker(Path::new(dir), kill_in),
        _ => Err("usage: crash_recovery".into()),
    };
    match outcome {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

// =============================================================================
// The orchestrator: starts workers, kills one, checks what was left behind
// =============================================================================

fn orchestrate() -> Result<bool, Failure> {
    let root = tempfile::Builder::new()
        .prefix("acton-crash-recovery-")
        .tempdir()?
        .keep();
    println!("Run files: {}\n", root.display());

    let mut checks = Checks::default();
    recovery_run(&root, "after-charge", "send_receipt", &mut checks)?;
    recovery_run(&root, "during-charge", "charge_card", &mut checks)?;
    budget_run(&root, &mut checks)?;

    println!(
        "\n{} of {} checks passed.",
        checks.passed,
        checks.passed + checks.failed
    );
    Ok(checks.failed == 0)
}

/// Runs the task, kills the worker inside `kill_in`, restarts it, and checks
/// the result.
fn recovery_run(
    root: &Path,
    name: &str,
    kill_in: &str,
    checks: &mut Checks,
) -> Result<(), Failure> {
    let dir = root.join(name);
    std::fs::create_dir_all(&dir)?;
    println!("== {name}: killed while `{kill_in}` runs ==");

    // First process. It never finishes: the tool named by `kill_in` signals
    // that it has started and then waits to be killed.
    let mut first = spawn_worker(&dir, kill_in)?;
    wait_for(&dir.join("in-flight"), &mut first)?;
    first.kill()?;
    let status = first.wait()?;
    println!("   first process killed ({status})");
    let charges_at_kill = lines(&dir.join("charges"));
    let ledger_at_kill = lines(&dir.join("ledger"));
    std::fs::remove_file(dir.join("in-flight"))?;

    // Second process. Same directory, so the same checkpoints and trail.
    let status = spawn_worker(&dir, "nothing")?.wait()?;
    let report = read_json(&dir.join("report.json"));
    println!("   second process exited ({status})");
    if let Some(answer) = report["answer"].as_str() {
        println!("   answer: {answer}");
    }

    checks.check(
        "the restarted process finished the task",
        status.success() && report["answer"].as_str().is_some(),
        format!("resumed {} turn(s)", report["resumed_turns"]),
    );
    checks.check(
        "the card was charged exactly once",
        lines(&dir.join("charges")) == 1,
        format!(
            "{} at the kill, {} at the end",
            charges_at_kill,
            lines(&dir.join("charges"))
        ),
    );
    checks.check(
        "the payment was recorded exactly once",
        lines(&dir.join("ledger")) == 1,
        format!(
            "{} at the kill, {} at the end",
            ledger_at_kill,
            lines(&dir.join("ledger"))
        ),
    );
    checks.check(
        "the receipt was sent",
        lines(&dir.join("receipts")) >= 1,
        format!(
            "{} send(s); the tool is idempotent",
            lines(&dir.join("receipts"))
        ),
    );

    if kill_in == "charge_card" {
        let told = report["uncertain_calls"].as_u64().unwrap_or(0);
        checks.check(
            "the cut-off charge was not re-run, and the model was told",
            told == 1 && lines(&dir.join("charges")) == 1,
            format!("{told} call(s) reported as uncertain"),
        );
    } else {
        checks.check(
            "the cut-off receipt ran again, because its tool is idempotent",
            lines(&dir.join("receipts")) == 2,
            format!("{} send(s)", lines(&dir.join("receipts"))),
        );
    }

    check_trail(&dir, kill_in, checks)?;

    let spent = report["spent_usd"].as_f64();
    checks.check(
        "the restarted process stayed under its budget",
        spent.is_some_and(|spent| spent < TASK_BUDGET_USD),
        format!("${:.6} of ${TASK_BUDGET_USD:.2}", spent.unwrap_or(f64::NAN)),
    );
    // The budget keeps a ledger file, so the restarted process starts from
    // what the killed one spent. The checkpoint carries the same figure,
    // which is what the ledger is checked against here.
    let before_kill = report["usd_before_kill"].as_f64().unwrap_or(0.0);
    let own = report["own_requests_usd"].as_f64().unwrap_or(f64::NAN);
    let counted = spent.is_some_and(|spent| spent >= own + before_kill - 1e-9);
    let evidence = format!(
        "${before_kill:.6} was spent before the kill and ${own:.6} after it; the restarted \
         process's budget shows ${:.6}",
        spent.unwrap_or(f64::NAN)
    );
    checks.check(
        "the budget counts spending from before the kill",
        counted && before_kill > 0.0,
        evidence,
    );
    println!();
    Ok(())
}

/// Reads the trail the two processes wrote and verifies it as one chain.
fn check_trail(dir: &Path, kill_in: &str, checks: &mut Checks) -> Result<(), Failure> {
    let path = dir.join("audit.jsonl");
    let entries = parse_entries(&std::fs::read_to_string(&path)?)?;
    let verified = verify_chain(&entries);
    checks.check(
        "the audit trail verifies as one chain",
        verified.is_ok(),
        match &verified {
            Ok(head) => format!("{} entries, head {}", head.entries, &head.hash[..12]),
            Err(broken) => format!("{broken}"),
        },
    );

    let calls = |tool: &str, resumed: bool| {
        entries
            .iter()
            .filter(|entry| entry.tool_name.as_deref() == Some(tool) && entry.resumed == resumed)
            .collect::<Vec<_>>()
    };
    let succeeded = |tool: &str, resumed: bool| {
        calls(tool, resumed)
            .iter()
            .filter(|entry| matches!(entry.outcome, Some(AuditOutcome::Success { .. })))
            .count()
    };

    if kill_in == "charge_card" {
        // Nothing had finished. The charge itself must not read as a success:
        // nobody saw it return.
        let charge = calls("charge_card", true);
        checks.check(
            "the trail records the cut-off charge as uncertain, not as run",
            charge.len() == 1
                && matches!(charge[0].outcome, Some(AuditOutcome::Uncertain { .. }))
                && calls("charge_card", false).is_empty(),
            format!("{} charge_card entry", charge.len()),
        );
    } else {
        checks.check(
            "calls finished before the kill are in the trail once, from the first process",
            succeeded("charge_card", false) == 1
                && succeeded("record_payment", false) == 1
                && calls("charge_card", true).is_empty()
                && calls("record_payment", true).is_empty(),
            format!(
                "charge_card {}, record_payment {}",
                succeeded("charge_card", false),
                succeeded("record_payment", false)
            ),
        );
        checks.check(
            "the call that ran after the restart is marked as resumed",
            succeeded("send_receipt", true) == 1,
            format!("send_receipt {}", succeeded("send_receipt", true)),
        );
    }
    Ok(())
}

/// Runs the task under a cap it cannot fit in.
fn budget_run(root: &Path, checks: &mut Checks) -> Result<(), Failure> {
    let dir = root.join("tight-budget");
    std::fs::create_dir_all(&dir)?;
    println!("== tight-budget: the same task under a ${TIGHT_BUDGET_USD} cap ==");
    spawn_worker(&dir, "tight-budget")?.wait()?;
    let report = read_json(&dir.join("report.json"));
    checks.check(
        "a request that could pass the cap is refused before it is sent",
        report["refused"] == json!(true)
            && report["requests_after_refusal"] == report["requests_before_refusal"],
        format!(
            "refused after {} request(s)",
            report["requests_before_refusal"]
        ),
    );
    // The budget sets an estimate of the most a request can cost aside first,
    // so spending stops short of the cap instead of one request past it.
    let spent = report["spent_usd"].as_f64().unwrap_or(f64::NAN);
    checks.check(
        "spending never passes the cap",
        spent > 0.0 && spent <= TIGHT_BUDGET_USD,
        format!("${spent:.6} spent against a ${TIGHT_BUDGET_USD} cap"),
    );
    Ok(())
}

fn spawn_worker(dir: &Path, kill_in: &str) -> Result<std::process::Child, Failure> {
    Ok(Command::new(std::env::current_exe()?)
        .arg("worker")
        .arg(dir)
        .arg(kill_in)
        .spawn()?)
}

/// Waits until the worker says a tool is running, or gives up.
fn wait_for(marker: &Path, worker: &mut std::process::Child) -> Result<(), Failure> {
    let deadline = Instant::now() + Duration::from_secs(60);
    while !marker.exists() {
        if let Some(status) = worker.try_wait()? {
            return Err(format!("the worker exited early ({status})").into());
        }
        if Instant::now() > deadline {
            worker.kill()?;
            return Err("the worker never reached the tool it was to be killed in".into());
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    Ok(())
}

fn lines(path: &Path) -> usize {
    std::fs::read_to_string(path).map_or(0, |text| text.lines().count())
}

fn read_json(path: &Path) -> Value {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or(Value::Null)
}

#[derive(Default)]
struct Checks {
    passed: usize,
    failed: usize,
}

impl Checks {
    fn check(&mut self, claim: &str, holds: bool, evidence: String) {
        if holds {
            self.passed += 1;
        } else {
            self.failed += 1;
        }
        let verdict = if holds { "PASS" } else { "FAIL" };
        println!("   {verdict}  {claim} ({evidence})");
    }
}

// =============================================================================
// The worker: one process of the agent
// =============================================================================

#[tokio::main]
async fn worker(dir: &Path, kill_in: &str) -> Result<bool, Failure> {
    let model_url = model::serve().await?;
    let tight = kill_in == "tight-budget";

    let mut builder = ActonAI::builder()
        .app_name("crash-recovery-example")
        .provider(
            ProviderConfig::openai_compatible(model_url, "scripted")
                .with_max_tokens(MAX_OUTPUT_TOKENS),
        )
        .pricing(
            DEFAULT_PROVIDER_NAME,
            ModelPricing::from_dollars_per_mtok(DOLLARS_PER_MTOK.0, DOLLARS_PER_MTOK.1),
        )
        // The ledger file is what lets a restarted process count what the
        // killed one spent.
        .budget(
            Budget::usd(if tight {
                TIGHT_BUDGET_USD
            } else {
                TASK_BUDGET_USD
            })
            .ledger(dir.join("spend.db")),
        )
        // Strict: an entry is on disk before the turn moves on.
        .audit(AuditConfig::new(dir.join("audit.jsonl")).with_durability(AuditDurability::Strict))
        // On request: this process decides when to pick a turn back up.
        .checkpoint(
            CheckpointConfig::new(dir.join("checkpoints.db").to_string_lossy())
                .policy(ResumePolicy::ResumeOnRequest),
        );
    for (definition, tool) in tools(dir, kill_in) {
        builder = builder.with_tool_executor(definition, tool);
    }
    let ai = builder.launch().await?;

    if tight {
        return tight_budget(&ai, dir).await;
    }

    // A turn left by an earlier process is finished before anything new starts.
    let interrupted = ai.interrupted_turns().await?;
    let usd_before_kill: f64 = interrupted.iter().map(|record| price(&record.usage)).sum();
    let resumed_turns = interrupted.len();
    let mut answer = None;
    let mut uncertain_calls = 0;
    for record in interrupted {
        let response = ai.resume_turn(record)?.collect().await?;
        uncertain_calls += response
            .tool_calls
            .iter()
            .filter(|call| {
                call.result
                    .as_ref()
                    .is_err_and(|error| error.contains("NOT re-run"))
            })
            .count();
        answer = Some(response.text);
    }
    if resumed_turns == 0 {
        // The first process. The orchestrator kills it inside this call.
        answer = Some(ai.prompt(TASK).collect().await?.text);
    }

    let usage = ai.usage().await?;
    let spent_usd = usage
        .budget
        .as_ref()
        .and_then(|budget| budget.total)
        .map_or(0.0, |total| total.spent_usd());
    let own_requests_usd = usage.total_usd().unwrap_or(0.0);
    std::fs::write(
        dir.join("report.json"),
        json!({
            "answer": answer,
            "resumed_turns": resumed_turns,
            "uncertain_calls": uncertain_calls,
            "spent_usd": spent_usd,
            "usd_before_kill": usd_before_kill,
            "own_requests_usd": own_requests_usd,
        })
        .to_string(),
    )?;
    ai.shutdown().await?;
    Ok(true)
}

/// Prompts until the cap refuses a request, and reports what was sent.
async fn tight_budget(ai: &ActonAI, dir: &Path) -> Result<bool, Failure> {
    let refused = match ai.prompt(TASK).collect().await {
        Err(error) if error.is_budget_exceeded() => {
            println!("   refused: {error}");
            true
        }
        Err(error) => return Err(error.into()),
        Ok(_) => false,
    };
    let requests_before_refusal = ai.usage().await?.requests;
    // A second attempt must not reach the model either.
    let again = ai.prompt(TASK).collect().await;
    let usage = ai.usage().await?;
    std::fs::write(
        dir.join("report.json"),
        json!({
            "refused": refused && again.is_err_and(|error| error.is_budget_exceeded()),
            "requests_before_refusal": requests_before_refusal,
            "requests_after_refusal": usage.requests,
            "spent_usd": usage.total_usd(),
        })
        .to_string(),
    )?;
    Ok(true)
}

fn price(usage: &Usage) -> f64 {
    (usage.input_tokens as f64 * DOLLARS_PER_MTOK.0
        + usage.output_tokens as f64 * DOLLARS_PER_MTOK.1)
        / 1_000_000.0
}

// =============================================================================
// The tools: each execution leaves a line in a file
// =============================================================================

/// One of the task's tools. Its effect is a line appended to a file in the
/// run directory, which is what makes an execution countable afterwards.
#[derive(Debug, Clone)]
struct FileTool {
    name: &'static str,
    dir: PathBuf,
    /// Signal the orchestrator and wait to be killed, once the effect is done.
    hang: bool,
}

impl FileTool {
    fn append(&self, file: &str, line: &str) -> Result<(), ToolError> {
        use std::io::Write as _;
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.dir.join(file))
            .and_then(|mut file| {
                writeln!(file, "{line}")?;
                file.sync_all()
            })
            .map_err(|error| ToolError::execution_failed(self.name, error.to_string()))
    }
}

impl acton_ai::tools::ToolExecutorTrait for FileTool {
    fn execute(&self, args: Value) -> acton_ai::tools::ToolExecutionFuture {
        let tool = self.clone();
        Box::pin(async move {
            let invoice = args["invoice"].as_str().unwrap_or(INVOICE).to_string();
            let result = match tool.name {
                "charge_card" => {
                    tool.append("charges", &format!("{invoice} {}", args["amount_cents"]))?;
                    json!({ "charged": invoice })
                }
                "find_charge" => {
                    let charges =
                        std::fs::read_to_string(tool.dir.join("charges")).unwrap_or_default();
                    json!({ "charges_found": charges.lines().filter(|l| l.starts_with(&invoice)).count() })
                }
                "record_payment" => {
                    tool.append("ledger", &invoice)?;
                    json!({ "recorded": invoice })
                }
                _ => {
                    tool.append("receipts", &invoice)?;
                    json!({ "receipt_sent": invoice })
                }
            };
            if tool.hang && !tool.dir.join("in-flight").exists() {
                // The effect has happened and the runtime has not heard. This
                // is the moment a crash is hardest to recover from.
                std::fs::write(tool.dir.join("in-flight"), tool.name)
                    .map_err(|error| ToolError::execution_failed(tool.name, error.to_string()))?;
                std::future::pending::<()>().await;
            }
            Ok(result)
        })
    }
}

fn tools(dir: &Path, kill_in: &str) -> Vec<(ToolDefinition, FileTool)> {
    let invoice = json!({
        "type": "object",
        "properties": { "invoice": { "type": "string" } },
        "required": ["invoice"],
    });
    let charge = json!({
        "type": "object",
        "properties": {
            "invoice": { "type": "string" },
            "amount_cents": { "type": "integer" },
        },
        "required": ["invoice", "amount_cents"],
    });
    [
        ToolDefinition::new("charge_card", "Charges the card on file.", charge),
        ToolDefinition::new(
            "find_charge",
            "Looks up charges for an invoice.",
            invoice.clone(),
        )
        .idempotent(),
        ToolDefinition::new(
            "record_payment",
            "Adds a payment to the ledger.",
            invoice.clone(),
        ),
        ToolDefinition::new(
            "send_receipt",
            "Sends the receipt. Safe to repeat.",
            invoice,
        )
        .idempotent(),
    ]
    .into_iter()
    .map(|definition| {
        let name = match definition.name.as_str() {
            "charge_card" => "charge_card",
            "find_charge" => "find_charge",
            "record_payment" => "record_payment",
            _ => "send_receipt",
        };
        let tool = FileTool {
            name,
            dir: dir.to_path_buf(),
            hang: name == kill_in,
        };
        (definition, tool)
    })
    .collect()
}

// =============================================================================
// The model: fixed rules over the conversation, no state
// =============================================================================

mod model {
    use super::{Failure, INVOICE};
    use axum::http::header;
    use axum::response::IntoResponse;
    use axum::routing::post;
    use axum::{Json, Router};
    use serde_json::{json, Value};

    /// Starts the model on a free local port and returns its base URL.
    pub async fn serve() -> Result<String, Failure> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        let app = Router::new().route("/v1/chat/completions", post(complete));
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Ok(format!("http://{address}/v1"))
    }

    /// What to do next, decided from the tool results in the conversation.
    ///
    /// The rules, first match wins:
    ///
    /// 1. A receipt result is present: answer.
    /// 2. The charge's outcome is unknown and has not been looked up: look.
    /// 3. The charge is known to have happened: record it and send the receipt.
    /// 4. Otherwise: charge the card.
    fn decide(messages: &[Value]) -> Reply {
        let result = |call_id: &str| {
            messages
                .iter()
                .rev()
                .find(|message| message["role"] == "tool" && message["tool_call_id"] == call_id)
                .map(|message| message["content"].to_string())
        };
        let invoice = json!({ "invoice": INVOICE });

        if result("receipt").is_some() {
            return Reply::Text(format!(
                "{INVOICE} is charged once, recorded, and the receipt is sent."
            ));
        }
        let charge = result("charge");
        let looked_up = result("lookup");
        let uncertain = charge
            .as_ref()
            .is_some_and(|text| text.contains("NOT re-run"));
        if uncertain && looked_up.is_none() {
            return Reply::Calls(vec![("lookup", "find_charge", invoice)]);
        }
        let charged = match (&charge, &looked_up) {
            (_, Some(found)) => found.contains("charges_found") && !found.contains(":0"),
            (Some(_), None) => true,
            (None, None) => false,
        };
        if charged {
            return Reply::Calls(vec![
                ("record", "record_payment", invoice.clone()),
                ("receipt", "send_receipt", invoice),
            ]);
        }
        Reply::Calls(vec![(
            "charge",
            "charge_card",
            json!({ "invoice": INVOICE, "amount_cents": 12900 }),
        )])
    }

    enum Reply {
        Text(String),
        Calls(Vec<(&'static str, &'static str, Value)>),
    }

    /// Answers one request as a stream of OpenAI chat completion chunks.
    async fn complete(Json(request): Json<Value>) -> impl IntoResponse {
        let messages = request["messages"].as_array().cloned().unwrap_or_default();
        let reply = decide(&messages);

        let chunk = |delta: Value, finish: Value| json!({ "id": "scripted", "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }] });
        let mut chunks = Vec::new();
        let finish = match &reply {
            Reply::Text(text) => {
                chunks.push(chunk(json!({ "content": text }), Value::Null));
                "stop"
            }
            Reply::Calls(calls) => {
                for (index, (id, name, arguments)) in calls.iter().enumerate() {
                    let call = json!({
                        "index": index,
                        "id": id,
                        "function": { "name": name, "arguments": arguments.to_string() },
                    });
                    chunks.push(chunk(json!({ "tool_calls": [call] }), Value::Null));
                }
                "tool_calls"
            }
        };
        chunks.push(chunk(json!({}), json!(finish)));
        // About four characters to a token, so a longer conversation costs more.
        let prompt_tokens = request["messages"].to_string().len() / 4;
        chunks.push(json!({
            "id": "scripted",
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": 40,
                "total_tokens": prompt_tokens + 40,
            },
        }));

        let mut body = String::new();
        for chunk in chunks {
            body.push_str(&format!("data: {chunk}\n\n"));
        }
        body.push_str("data: [DONE]\n\n");
        ([(header::CONTENT_TYPE, "text/event-stream")], body)
    }
}
