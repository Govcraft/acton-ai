# Runtime operations

## Traces and metrics

With the default `otel` feature, a configured OTLP collector receives an `acton_ai.turn` trace per prompt and child spans for each provider round and tool call. Metrics cover token usage, latency, and rate limits.

```rust
use acton_ai::prelude::*;

let runtime = ActonAI::builder()
    .anthropic(std::env::var("ANTHROPIC_API_KEY")?)
    .telemetry_otlp("http://localhost:4318")
    .launch()
    .await?;

// Send prompts here, then flush the last batch of telemetry.
runtime.shutdown().await?;
```

You can also set the endpoint in `acton-ai.toml`.

```toml
[telemetry]
otlp_endpoint = "http://localhost:4318"   # enables export
service_name = "my-agent"                 # default "acton-ai"
metrics_interval_secs = 60                # default 60

[telemetry.headers]                       # optional for authenticated collectors
authorization = "Bearer ..."
```

The exporter uses OTLP over HTTP with protobuf. Spans omit tool arguments and results. Correlation and agent IDs appear only on spans to limit the number of metric series. If you already have an OpenTelemetry provider, call `.telemetry_from_globals()`. See the [telemetry example](../../examples/telemetry.rs).

On a system without CA certificates, such as a slim container image, the exporter uses Mozilla's. An export there times out after 10 seconds, and `OTEL_EXPORTER_OTLP_TIMEOUT` has no effect.

## Live introspection

On Unix, the default `ipc` feature lets an application expose a local control socket. Enable it explicitly on the builder or in configuration.

```rust
use acton_ai::prelude::*;

let runtime = ActonAI::builder()
    .anthropic(std::env::var("ANTHROPIC_API_KEY")?)
    .introspection_at("/run/my-agent/control.sock")
    .drain_on_sigterm()
    .launch()
    .await?;
```

From another terminal, inspect the runtime, pause new work, or wait for active turns to finish.

```bash
acton-ai status --socket /run/my-agent/control.sock          # what is running
acton-ai status --socket /run/my-agent/control.sock --json   # the same, for jq
acton-ai pause  --socket /run/my-agent/control.sock          # refuse new turns
acton-ai resume --socket /run/my-agent/control.sock          # take them again
acton-ai drain  --socket /run/my-agent/control.sock --wait   # and wait for the last one
```

`status` includes active turns and tool calls, provider circuit breakers, MCP server restarts, token usage, and costs. A pause leaves active turns running. A drain stops new admissions and lets existing turns finish. With `drain_on_sigterm`, a second `SIGTERM` doesn't wait for them: it ends the process at once with exit code 143. A program that has something to save first listens for `EndSignal::TerminateAgain` from `acton_ai::ending` and ends itself. Callers can detect a rejected turn with `ActonAIError::is_turns_not_admitted`.

To enable the socket in configuration, use an owner-only mode and a directory your service can write to.

```toml
[introspection]
enabled = true                          # default true when the section exists
socket_path = "/run/my-agent/control.sock"  # default $XDG_RUNTIME_DIR/acton-ai/<app>-<pid>.sock
socket_mode = 0o600                     # owner only
```

Omit `socket_path` for a per-process address. Specify one for scripts or a systemd `ExecStop`. The runtime sends `READY=1` when startup completes and `STOPPING=1` as a drain begins. The [introspection example](../../examples/introspection.rs) includes a systemd unit. The in-process pause, resume, and drain methods also work with `ipc` disabled.

## Cargo features

The default features include `derive` for `#[tool]`, `sandbox-hardening` for Linux subprocess restrictions, `otel`, `ipc`, `pictures` for a copied picture, and `tls-ring`. See the [manifest](../../Cargo.toml) for feature combinations and the [sandbox guide](https://govcraft.github.io/acton-ai/docs/secure-tool-execution) for process limits.

## FIPS mode

The optional `fips` feature selects the AWS-LC FIPS provider for the framework's rustls connections. Use a release build with CMake and Go available on the build host.

```bash
cargo build --release --no-default-features \
    --features "fips,sandbox-hardening,derive,otel,ipc,pictures"
```

The CLI and `ActonAIBuilder::launch()` call `acton_ai::fips::install_crypto_provider()`. If your application opens TLS connections earlier, call it first. Startup fails if an incompatible provider is already installed. Use `acton_ai::fips::is_fips_build()` to check the build.

Check other dependencies separately. In particular, remote libSQL connections use their own TLS stack. The default local database avoids a remote connection. See the [provider setup](../../src/fips.rs) for build details.
