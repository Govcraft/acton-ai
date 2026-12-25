# Standalone crates and device recovery

Use the full `acton-ai` crate for conversations, tool execution, supervision and
checkpoint recovery. For a single capability, add the corresponding library
directly. Each has its own version and works without the Acton actor runtime.

| Crate | What it provides |
| --- | --- |
| [acton-ai-core](../../crates/acton-ai-core) | Allocation-free device turns, tool decisions, bounded wire messages and checkpoint recovery |
| [acton-llm](../../crates/acton-llm) | One model request, streaming, message and usage types, and circuit breaker transitions |
| [acton-inference-accounting](../../crates/acton-inference-accounting) | Token pricing, spend snapshots, budget decisions and threshold events |
| [acton-mcp](../../crates/acton-mcp) | MCP client connections, credentials and SEP-3415 events over stdio or Streamable HTTP |
| [acton-sandbox](../../crates/acton-sandbox) | Subprocess protocol, timeouts, Unix resource limits and optional Linux hardening |
| [acton-audit](../../crates/acton-audit) | Redaction, trail identity, exclusive writer claims and hash chain verification |
| [acton-ai-testkit](../../crates/acton-ai-testkit) | A scripted model server for testing agents without a live model |

For example, `cargo add acton-llm` gives a worker a model client. The worker
receives tool calls as data and decides what to do next. A separate consumer
can use `cargo add acton-inference-accounting` to price the same usage records
without pulling in the HTTP clients.

## Run the agent loop on a device

Use `acton-ai-core` on the board and `acton_ai::portable::RoundHost` on
the machine with model credentials. The board approves, refuses or delegates
each proposal. It also owns cancellation and limits on rounds and calls.
The host retains the transcript, JSON arguments, tool executors and answer.
Each turn uses a fresh `turn_…` TypeID. Every proposal refers to a particular
round and call position within that history.

Run `devices/agent/run.sh native` from the repository root for a repeatable
recovery test with a scripted provider. It should report one sensor sample,
one host conversion and one recovered reply. Run
`cargo nextest run -p acton-ai --test portable` for individual recovery cases.

The [ESP32 example](../../devices/agent/README.md) runs the controller on a
classic ESP32, in a C6 emulator or on your development machine. It drops
a committed tool response and stops the primary process. The new primary
automatically restores the host actor. After a reset the board reads
its checkpoint from flash, opens a fresh authenticated channel and calls
the same logical actor. Use three local processes or run the voters on
three Linux hosts over Tailscale. The gateway can use the scripted
provider or a local model selected with `ACTON_AGENT_MODEL`.

To try your own model in a single process, use the
[device turn example](../../examples/device_turn.rs). It drops a delegated
reply, restores both peers from separate RAM images and retries the request.
Pass an OpenAI-compatible endpoint and a model that supports tool calls.

```sh
cargo run --example device_turn -- "$BASE_URL" "$MODEL"
```

Check the tool arguments in the log. The sensor ID is `0` and the reading is
`23`. Look for `Converting 23 Celsius on the host`. A model can pass the sensor
ID to the converter by mistake, even when recovery succeeds.

| On the device | On the host |
| --- | --- |
| Inspect one tool code and signed 32-bit argument at a time | Validate the batch against offline JSON schemas and project each argument |
| Send a 33-byte request and check the full request echoed in the 40-byte response | Admit model rounds through the configured budget and run delegated tools through host approval, audit and timeouts |
| Commit a 44-byte checkpoint before actions and after results | Use `handle_durable` to atomically save intent and completed receipts before replying |

Keep a single active writer per turn, authenticate both endpoints and
protect both journals against rollback. Host images contain raw prompts
and arguments. Treat a tool code as a stable contract. A local operation
must be fully specified by its scalar input. For a delegated operation,
validate any additional fields in the projection and host policy.

On reboot, restore the latest device image with the original limits. A
completed result is reused. An interrupted local tool needs fresh approval
if safe to repeat. Otherwise the model hears that the effect is uncertain.
Restore the host's matching image before accepting retries. The host checks
its own idempotence declarations for delegated tools. An interrupted
inference requires an explicit decision about possible duplicate billing.

The hosted `PromptBuilder` continues to handle full conversations, provider
failover, compaction and parallel tools. Portable turns serialize decisions
against the default provider. Both paths use the same recovery and round
limit rules, the same provider driver and the same supervised tool actor.

See the [native and hardware instructions](../../devices/agent/README.md) for the loopback demo, three-host setup, and firmware build.
