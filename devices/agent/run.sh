#!/usr/bin/env bash
# The serial mode talks only to an already provisioned test board.
set -euo pipefail

root=
if [[ -n "${ACTON_REACTIVE_ROOT:-}" ]]; then
    root=$(\cd "$ACTON_REACTIVE_ROOT" && pwd -P)
fi
\cd "$(dirname "$0")"
patches=()
board=()
if [[ -n "${root:-}" ]]; then
    for crate in acton-core acton-reactive acton-macro acton-executor acton-tokio acton-consensus; do
        test -f "$root/$crate/Cargo.toml" || { echo "Missing $root/$crate" >&2; exit 1; }
        patches+=(--config "patch.crates-io.$crate.path=\"$root/$crate\"")
    done
    board=(--config "patch.crates-io.acton-core.path=\"$root/acton-core\"")
fi

run_host() {
    local provider=()
    if [[ -n "${ACTON_AGENT_MODEL:-}" ]]; then
        provider=(--local "${ACTON_AGENT_PORT:-11434}" "$ACTON_AGENT_MODEL")
    fi
    cargo run "${patches[@]}" --example split_turn -- "${provider[@]}" "$@"
}

case "${1:-native}" in
    native)
        run_host
        ;;
    test)
        cargo fmt --all -- --check
        cargo fmt --manifest-path firmware/Cargo.toml -- --check
        cargo clippy "${patches[@]}" --all-targets -- -D warnings
        cargo nextest run "${patches[@]}" --locked --test controller --example split_turn
        ;;
    emulate)
        target=riscv32imac-unknown-none-elf
        build=${AGENT_FIRMWARE_TARGET:-"$PWD/firmware/target"}
        RUSTFLAGS="${AGENT_RUSTFLAGS:-} -C link-arg=-Tlinkall.x" cargo build "${board[@]}" \
            --manifest-path firmware/Cargo.toml --target-dir "$build" --target "$target" --release
        folder=$(mktemp -d)
        trap 'rm -f "$folder/agent.bin"; rmdir "$folder"' EXIT
        espflash save-image --chip esp32c6 --flash-size 4mb --merge --partition-table firmware/partitions.csv \
            "$build/$target/release/agent-esp" "$folder/agent.bin"
        run_host --emulate "$folder/agent.bin"
        ;;
    classic)
        RUSTFLAGS="${AGENT_RUSTFLAGS:-} -C link-arg=-Tlinkall.x" cargo +esp build "${board[@]}" \
            --manifest-path firmware/Cargo.toml --target-dir "${AGENT_FIRMWARE_TARGET:-$PWD/firmware/target}" \
            -Zbuild-std=core --target xtensa-esp32-none-elf --release --no-default-features --features esp32
        ;;
    serial)
        [[ $# == 2 && -c "$2" ]] || { echo 'Supply the private device UART path.' >&2; exit 2; }
        run_host --serial "$2"
        ;;
    *)
        echo "Usage: $0 [native|test|emulate|classic|serial PORT]" >&2
        exit 2
        ;;
esac
