# acton-ai-core

Drive an Acton AI turn on a device with no allocator. The device owns
approval, placement, cancellation and limits. An Acton AI host retains
messages, model credentials, raw tool calls and the final answer.

Create a `Turn` with an externally generated v7 `TurnKey` and `Limits`.
Drive the commands in order.

1. On `Save`, commit the 44-byte checkpoint atomically and acknowledge the
   exact image with `saved`. Only a successful acknowledgement can issue
   an `Execution` permitting one local tool call.
2. On `Request`, send the 33-byte encoded request to the host. Call
   `accept` with the decoded 40-byte response. A lost reply can be requested
   again using exactly the same request.
3. On `Review`, validate the tool code and argument against the trusted
   device registry. Use `decide` to refuse it, run it locally, or authorize
   host execution. The model has no authority to select the retry policy.
4. On `Waiting`, wait for the permitted operation to finish and call
   `complete` with its permit and outcome. On `Finished`, inspect the stop
   reason. `Answered` means the answer is available in the host's history.

A tool position refers to the exact ordered proposal in the host history.
The signed 32-bit projection must fully specify any local action. For
delegation, agree on the projection's meaning and validate any additional
arguments on the host. Give every turn a fresh key, authenticate both
endpoints and permanently bind that key to one history and tool registry.

Call `Turn::restore` with the latest durable image, original key and limits.
An interrupted local attempt that was unsafe to repeat yields uncertainty.
A repeatable one requires a fresh local decision. A saved result is sent
again without another execution. CRC-32C detects accidental corruption.
Use a storage layer that prevents rollback and concurrent writers, plus a
durable host receipt log before allowing delegated side effects.

See the [device turn example](https://github.com/Govcraft/acton-ai/blob/main/examples/device_turn.rs)
for a host and device working together. The
[ESP32 example](https://github.com/Govcraft/acton-ai/tree/main/devices/agent)
uses the same turn protocol with a portable Acton actor reference, an
authenticated channel and a replicated host journal.
