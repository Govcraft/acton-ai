#!/usr/bin/env bash
# The serial mode talks only to an already provisioned test board.
set -euo pipefail

root=
launcher=()
voter_binary=
if [[ "${1:-}" == tailnet ]]; then
    shift
    : "${ACTON_AGENT_VOTERS:?Specify exactly three authorized tailnet hosts}"
    [[ "${1:-native}" =~ ^(native|emulate|serial)$ ]] || { echo "Use tailnet with native, emulate or serial." >&2; exit 2; }
    if [[ -n "${ACTON_AGENT_BINARY:-}" ]]; then
        voter_binary=$(realpath "$ACTON_AGENT_BINARY")
        [[ -x "$voter_binary" ]] || { echo "Supply an executable ACTON_AGENT_BINARY." >&2; exit 2; }
    fi
    launcher=(--launcher ./tailscale_voter.py)
fi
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
    if [[ -n "$voter_binary" ]]; then
        "$voter_binary" "${launcher[@]}" "${provider[@]}" "$@"
    else
        cargo run "${patches[@]}" --locked --example split_turn -- "${launcher[@]}" "${provider[@]}" "$@"
    fi
}

case "${1:-native}" in
    native)
        run_host
        ;;
    linux-voter)
        # Cross-link against the oldest glibc used in this lab. Override
        # machine-specific Cargo settings so older CPUs can run the voter.
        build=${CARGO_TARGET_DIR:-"$PWD/target"}
        RUSTFLAGS="-C target-cpu=x86-64" cargo zigbuild "${patches[@]}" --locked \
            --example split_turn --target "x86_64-unknown-linux-gnu.${ACTON_AGENT_GLIBC:-2.39}"
        strip --strip-all -o "$build/split-turn-linux" "$build/x86_64-unknown-linux-gnu/debug/examples/split_turn"
        echo "$build/split-turn-linux"
        ;;
    test)
        cargo fmt --all -- --check
        cargo fmt --manifest-path firmware/Cargo.toml -- --check
        cargo clippy "${patches[@]}" --all-targets -- -D warnings
        cargo nextest run "${patches[@]}" --locked --test controller --example split_turn
        cargo run "${patches[@]}" --locked --example split_turn
        python3 -B -m unittest test_tailscale_voter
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
        echo "Usage: $0 [test|classic|linux-voter|[tailnet] native|emulate|serial PORT]" >&2
        exit 2
        ;;
esac
