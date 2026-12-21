# Run a turn on a microcontroller

The hosted fork at c1f5641 separates decisions in `prompt/machine.rs` from
execution in `prompt/driver.rs`. The hosted machine owns strings, tool output,
context and a per-round map. A device cannot retain those unbounded values.
Use one host history per turn and a bounded projection of the next decision.
Keep an application in control of the transport, storage and hardware.

## Decision and transport contracts

* Add `crates/acton-ai-core` 0.1.0 with `#![no_std]`, no allocator and no
  runtime. Use MTI 2 without default features. `TurnKey` carries a turn TypeID
  suffix driven by caller-supplied time and entropy. A tool code identifies
  one entry in an agreed application contract. A round and its ordered call
  position refer to the exact large arguments held by the host. A scalar
  projection is the complete input to a local tool, not arbitrary JSON.
* `Turn::new(key, limits)` and `Turn::restore(key, limits, bytes)` produce a
  state owning the next command. `command()` reports `Save(Checkpoint)`,
  `Request(Request)`, `Review(Call)`, `Waiting`, or `Finished(Stop)`. Every
  external effect waits for `saved(&checkpoint)`. An exact save returns an
  optional one-use `Execution` permit for an approved local tool. Device
  policy calls `decide(call, decision)`. Return results using
  `complete(permit, outcome)` or cancel the turn explicitly. A restored call
  that started is reviewed again only if safe. Reuse the same recovery
  function in `src/checkpoint/plan.rs` and share round limit semantics.
* `Request` and `Response` encode to a bounded, versioned, endian-stable byte
  string with exact lengths and strict decoding. Reject invalid or stale
  replies before mutating the machine. Authenticate these bytes with the
  application transport. An inferred call never grants authority. A model
  cannot choose delegation, approve itself or declare itself safe to rerun.
* Test round and tool limits, exact save sequencing, cancellation, stale
  replies and calls, interrupted effects, retained answers, codec corruption,
  replay and both bare metal ARM targets. Use typed errors and examples.
* Expose `acton_ai::portable`. `RoundHost::new(&ai, key, messages, bindings)`
  retains transcript, raw calls and final answer. `handle(request).await`
  uses the provider request and budget path, enforces the local routing
  contract, deduplicates requests and invokes only explicitly selected
  hosted tools through Acton's existing approval and auditing machinery.
  Store the dispatch intent ahead of irreversible work on a durable host.
  Validate restored histories and refuse out-of-order or conflicting repeats.
  Test the actual provider against a scripted loopback server. Cover a mix
  of local and host calls, lost responses, policy refusal, budgets, malformed
  arguments, interrupted host work and final answers.
* Document an end-to-end example and show where deployment-specific storage,
  authority, credentials and transport enter. No network dependency in the
  portable crate and no dependency on the unreleased Acton 11.1 changes.
* Run cargo fmt, cargo check, cargo nextest run, clippy -D warnings, doctests,
  rustdoc and package checks as appropriate. Commit changes signed in small
  conventional commits. Keep everything on feat/portable-agent.

## Versioning

Acton AI's existing branch replaces parts of the public Agent API. The next
pre-1.0 release after 0.41.0 is 0.42.0. The facade version is owned by the
independent release on main, so this branch leaves it alone. Only the new
portable crate takes a new version. Publish acton-ai-core 0.1.0 before the
facade and configure release.yml as its trusted publisher.
