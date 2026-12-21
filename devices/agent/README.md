# Run an agent turn on an ESP32

The board decides which tools may run, where they run and when to stop.
The Acton AI host owns model access, the transcript and a supervised
conversion tool. The board addresses one logical actor while the host
changes. No model key, JSON parser, heap or operating system is needed
on the board.

## Run it from the Acton AI repository

Use Rust, Cargo, cargo-nextest and Python 3. Cargo downloads
[Acton Reactive 11.1](https://crates.io/crates/acton-reactive/11.1.0)
from crates.io on the first run.

```sh
devices/agent/run.sh test
devices/agent/run.sh native
```

To test local framework changes, set `ACTON_REACTIVE_ROOT` to the path
of an Acton Reactive checkout. Unset it to return to the published crates.

The native run uses the same [controller](src/lib.rs) and [scenario](scenario.rs)
as the firmware. The gateway starts three voter processes on loopback.
A local scripted provider makes the three model rounds deterministic.
No physical sensor, paid inference or external network is needed.

```text
Three TLS voters connected. Voter 3 owns the turn.
Dropped the reply and lost voter 3 after commit 8 in view 0.
Voter 1 restored the turn. Both survivors match at commit 12 in view 1.
PASS 23 C is 73.4 F. One device sample, one host conversion, three model rounds and one recovered reply.
```

## Run across three Linux hosts

The [Tailscale launcher](tailscale_voter.py) runs the same executable on
three machines. Use only machines you have permission to test. Pick three
distinct, online Linux hosts on your own account. One may be the gateway
machine. Supply their short host names as they appear in Tailscale.
The gateway keeps the model endpoint on loopback.

Before running, check these requirements.

- All three hosts can run the same Linux binary. Each needs Python 3,
  `nice` and a private temporary directory on an executable filesystem.
- The gateway has the Tailscale CLI and noninteractive SSH access to
  each remote host. Verify each short name's SSH host key in advance.
  The launcher requires an existing trusted key and disables SSH agent
  and port forwarding. When the SSH login is root, the remote shell uses
  `runuser` to drop to `nobody` before receiving the binary. Run the
  gateway unprivileged.
- The hosts can reach each other's tailnet IPv4 addresses on ephemeral
  TCP ports. The launcher makes no service or firewall changes.

Replace the three names below. The default build uses the gateway's
toolchain, so confirm CPU and C library compatibility first.

```sh
export ACTON_AGENT_VOTERS=gateway,replica,worker
devices/agent/run.sh tailnet native
```

For mixed x86-64 CPUs or an older glibc, use the optional Linux build.
It needs `cargo-zigbuild`, Zig and GNU `strip`. Set `ACTON_AGENT_GLIBC`
to the oldest supported glibc among the hosts. The example below uses
the default target and output directory.

```sh
ACTON_AGENT_GLIBC=2.39 devices/agent/run.sh linux-voter
export ACTON_AGENT_BINARY="$PWD/devices/agent/target/split-turn-linux"
devices/agent/run.sh tailnet native
```

Use the path printed by `linux-voter` if you set `CARGO_TARGET_DIR`.
After preparing the firmware as described below, you can replace `native`
with `emulate` or `serial /dev/ttyUSB0`. To run live inference, combine
either mode with `ACTON_AGENT_MODEL` and `ACTON_AGENT_PORT`.

The launcher numbers the voter slots in the order you supplied. It sends
the executable and one run-specific test identity per voter over a private
pipe. Each remote parent owns the test directory and removes it when its
child exits, including after the injected crash. Only control messages
and test evidence use the launcher pipes after setup. Acton carries the
requests, model calls, replication and elections over mutually
authenticated TLS connections. The launcher never sends the model files
or device channel key to a voter.

## Let a local model choose the tools

The same native, emulated and serial runs accept an OpenAI-compatible
tool-calling server at `http://127.0.0.1:PORT/v1`. Start a model you
already have and provide its name. The default port is 11434.

```sh
ACTON_AGENT_MODEL=qwen2.5:7b devices/agent/run.sh native
ACTON_AGENT_MODEL=my-model ACTON_AGENT_PORT=8080 devices/agent/run.sh emulate
```

Omit `ACTON_AGENT_MODEL` for the scripted provider. The runner sends the
prompt and tool results to the selected local endpoint. Use a trusted
server. The board never receives model credentials or free-form tool
arguments.

The live run asks for one `sample` call with value zero followed by one
`fahrenheit` call using the observed value. It accepts arbitrary call IDs
and answer text. It verifies the committed inputs, tool receipts, actual
conversion and counts. A model that skips a step fails this exercise. The
device enforces three rounds and two tool proposals. Each host request
has a 45-second deadline. Warm up slower models before testing.

## Run the firmware

- For the C6 emulator, install the `riscv32imac-unknown-none-elf` Rust
  target, `espflash` and Espressif's `esp-emu` on your path. Run
  `devices/agent/run.sh emulate`. This boots the merged image and talks
  to UART0 through a private pipe. Tested with esp-emu 1.6.0.
- For a classic ESP32, load the Espressif Xtensa Rust toolchain environment
  and run `devices/agent/run.sh classic`. This builds
  `devices/agent/firmware/target/xtensa-esp32-none-elf/release/agent-esp`.
  The script never flashes a board. Check the partition requirements below
  before installing the firmware on a dedicated development board.
- For a board already running this firmware, install Python 3 with pyserial.
  On Linux run `devices/agent/run.sh serial /dev/ttyUSB0` with the correct
  port. This pulses reset and uses UART0 at 115200 baud. Classic uses GPIO3
  for RX and GPIO1 for TX. C6 uses GPIO17 and GPIO16. Disconnect any
  serial monitor first.

### Reserve two sectors for the device checkpoint

The example [partition table](firmware/partitions.csv) has a 384 KiB
factory app and an 8 KiB `acton_turn` data partition. The
[flash driver](firmware/src/flash.rs) checks the partition type, flags,
address, size and overlap before using the two 4 KiB sectors. A missing
partition fails closed. The C6 runner builds a fresh image with that
layout each time.

On hardware, use an expendable development board with a compatible
4 MiB flash layout. Save existing contents before changing any layout.
Install the matching table and app using your board's normal tools. A new
turn needs both sectors in `acton_turn` erased. An existing checkpoint
will never be erased to make a new turn fit. After the demo, retain or
explicitly retire that test partition before starting another turn.

The host provisions a fresh turn ID and random channel key over a private
UART or emulator pipe. Keep keys and traffic out of logs. After the
firmware resets, the host provisions the **same turn ID and a new channel
key**. The firmware must never reuse a key after losing its packet counters.
The native run keeps its channel counters across a controller restart.

## Follow one decision through recovery

1. The host [binds two tools](examples/support/host.rs). The board allows
   only sensor zero and a bounded Celsius argument. It takes one simulated
   reading of 23 °C. It delegates the conversion through
   `ActorRef<Step, …>::ask`. The same controller can use a local mailbox
   or a gateway. [The handoff test](tests/controller.rs) exercises both.
2. [The host actor](examples/support/host.rs) runs the tool through Acton AI.
   It commits intent before work and stores the result before replying.
   Three authenticated voters use separate temporary journals. Only the
   journal image goes through the replicated state machine.
3. [The driver](examples/support/cluster.rs) discards the committed reply
   and makes the primary process exit without unwinding. Each surviving
   [voter](examples/support/voter.rs) watches its local replica. The
   [new primary](examples/support/quorum.rs) restores the worker and
   commits its checkpoint through a majority before advertising the
   original URI. A writer from an earlier view or revision cannot save.
   The gateway keeps its original grant.
4. The firmware reports one sensor sample and triggers a chip reset.
   It reloads its 44-byte checkpoint from flash, opens a new routing
   session and repeats the exact 33-byte request. The replacement returns
   the original 40-byte response. The driver checks the transcript,
   execution counts, new primary and both surviving state roots.

## What the recovery test covers

The native controller, C6 emulator and physical classic ESP32 all
completed a turn with three voters on separate Linux hosts over
Tailscale and a Gemma 4 26B A4B model on the gateway. In the physical
run, the worker moved between two bare-metal hosts. A KVM guest
supplied the third vote. The thermometer reading was simulated.

| Controller | How the controller restarted | What persisted |
| --- | --- | --- |
| Native | Dropped and rebuilt the controller | Two RAM banks, live channel counters |
| ESP32-C6 in esp-emu | Firmware reset and fresh channel | Emulated SPI flash |
| Classic ESP32 over USB | Software-triggered chip reset and fresh channel | On-board SPI flash |

The original primary exited after commit 8. Both survivors matched at commit
12 in the next view. The checks require one sample, one conversion and
three model requests. The final request includes both tool results.
The [model adapter](examples/support/inference.rs) accepts one configured
model and buffers each round, with a 64 KiB bound on each request and
response. It exposes no model listener on the tailnet.

## Deployment boundaries

This exercise stops the primary voter process. The computers, gateway
and model service stay online. The USB cable stays attached during the
board reset. A permanent deployment needs its own recovery plan for
those components, persistent identities, journal retention and a way
to restore lost replicas. The new worker starts from the committed
image. No running Rust future moves between machines.

The native fixture uses two 128-byte `RamFlash` banks. The ESP firmware
uses actual flash operations and performs a software reset after a commit.
This test does not cut power in the middle of a flash operation. Protect
the journal against rollback and account for erase endurance. Use one writer
per turn and retain the ID, limits and tool contracts. The host demo limits
an image to 5,500 bytes and deletes the journals on exit. Protect real
transcripts and tool inputs at rest.

A saved reply prevents the demonstrated duplicate tool call. For an
interrupted external action, reconcile with the target system or use an
idempotency key. Treat a lost inference response as a possible charge.
A device approval alone cannot make either effect atomic with a journal.
