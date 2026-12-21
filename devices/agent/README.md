# Run an agent turn on an ESP32

The board decides which tools may run, where they run and when to stop.
The Acton AI host owns model access, the transcript and a supervised
conversion tool. The board keeps one actor reference while the host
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

## Run the firmware

- For the C6 emulator, install the `riscv32imac-unknown-none-elf` Rust
  target, `espflash` and Espressif's `esp-emu` on your path. Run
  `devices/agent/run.sh emulate`. This boots the merged image and talks
  to UART0 through a private pipe. Tested with esp-emu 1.6.0.
- For a classic ESP32, load the Espressif Xtensa Rust toolchain environment
  and run `devices/agent/run.sh classic`. This builds
  `devices/agent/firmware/target/xtensa-esp32-none-elf/release/agent-esp`.
  The script never flashes a board. Use your board's normal flashing
  procedure on a dedicated development board.
- For a board already running this firmware, install Python 3 with pyserial.
  On Linux run `devices/agent/run.sh serial /dev/ttyUSB0` with the correct
  port. This pulses reset and uses UART0 at 115200 baud. Classic uses RX3
  and TX1. C6 uses RX17 and TX16. Disconnect any serial monitor first.

Use a private UART. The host provisions a fresh turn ID and a random
channel key over that trusted connection before exchanging authenticated
packets. Keep the key out of logs. The simulated drop retains channel
counters. A cold reboot requires new channel keys and the original turn
identity to resume an existing turn.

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
4. The board reloads its 44-byte checkpoint, advances its routing session
   and repeats the exact 33-byte request. The replacement worker returns
   the same 40-byte response. The driver checks the provider transcript,
   tool counts, final answer and both surviving replicas' state roots.

## Deployment boundaries

The example runs the three voters and gateway in one process on loopback
with separate TLS identities. It exercises node loss while the computer
stays up. Deploy voters on separate machines to survive machine loss.
Your supervisor must fence the old writer and restore the replacement
worker. Acton routes messages to the new export. A running Rust future
does not move between machines.

The fixture uses two 128-byte `RamFlash` banks. The controller restarts
within the same boot. For power loss use an `acton_core::storage::Flash`
driver with two independently erasable banks and protect the journal
against rollback. Use one writer per turn and retain the key, limits and
tool contracts. The host demo limits an image to 5,500 bytes and deletes
the journals on exit. Protect real transcripts and tool inputs at rest.

A saved reply prevents the demonstrated duplicate tool call. For an
interrupted external action, reconcile with the target system or use an
idempotency key. Treat a lost inference response as a possible charge.
A device approval alone cannot make either effect atomic with a journal.
