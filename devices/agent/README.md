# Run an agent turn on an ESP32

The board decides which tools may run, where they run and when to stop.
The Acton AI host owns model access, the transcript and a supervised
conversion tool. The board addresses one logical actor while the host
changes. No model key, JSON parser, heap or operating system is needed
on the board.

## Run it from the Acton AI repository

Use Rust, Cargo and cargo-nextest. While Acton Reactive 11.1 is in development,
point the runner at a checkout with the 11.1 workspace. The two device
workspaces build independently of the main Acton AI workspace. Omit the
variable when the matching crates are available from the registry.

```sh
export ACTON_REACTIVE_ROOT=../acton-reactive
devices/agent/run.sh test
devices/agent/run.sh native
```

The native run uses the same [controller](src/lib.rs) and [scenario](scenario.rs)
as the firmware. A local scripted provider makes three OpenAI-compatible
requests deterministic. No paid inference, physical sensor or external
network service is needed. To try a live model independently, see
[device_turn](../../examples/device_turn.rs).

```text
Dropped the committed reply and stopped the first host
Restored history through commit 8 on another voter
PASS 23 C is 73.4 F. One device sample, one host conversion, three model rounds and one recovered reply.
```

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
3. [The driver](examples/split_turn.rs) discards the committed answer,
   stops the worker and shuts down its primary. The other two voters elect a
   successor. The driver restores the worker on the new primary and exports
   it at the original agent URI. The gateway keeps its original grant.
4. The firmware reports one sensor sample and triggers a chip reset.
   It reloads its 44-byte checkpoint from flash, resolves the same actor
   in the new routing session and repeats the exact 33-byte request. The replacement worker returns
   the same 40-byte response. The driver checks the committed transcript,
   tool counts, final answer and both surviving replicas' state roots.

## What the recovery test covers

The scripted provider and a local Gemma 4 26B A4B model both completed
the scenario on each controller. The observation was simulated in all
three runs. The host tool performed the conversion.

| Controller | How the controller restarted | What persisted |
| --- | --- | --- |
| Native | Dropped and rebuilt the controller | Two RAM banks, live channel counters |
| ESP32-C6 in esp-emu | Firmware reset and fresh channel | Emulated SPI flash |
| Classic ESP32 over USB | Hardware running a software-triggered chip reset and fresh channel | On-board SPI flash |

In each run the original primary stopped after committing the tool
response. The device recovered the same receipt from the successor.
The checks require one sample, one conversion and a final model round
that receives both tool results. The host reads the final transcript
from the replicated journal and compares the two surviving state roots.

## Deployment boundaries

The example runs the three voters and gateway in one process on loopback
with separate TLS identities. It exercises node loss while the computer
stays up. Deploy voters on separate machines to survive machine loss.
Your supervisor must fence the old writer and restore the replacement
worker. Acton routes messages to the new export. A running Rust future
does not move between machines.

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
