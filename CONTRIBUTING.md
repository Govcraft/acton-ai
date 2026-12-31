# Contributing

Bug reports help most: [open an issue](https://github.com/Govcraft/acton-ai/issues/new/choose). For anything larger than a small fix, please open an issue first, so we can agree on the way before you spend time on it.

## Where a change belongs

The library in `src/` and the crates in `crates/` hold what an agent does. The `acton-ai` command in `src/cli/` and the [desktop app](https://github.com/Govcraft/acton-ai-desktop) are two front ends on it, and there may be more. Logic that a second front end would need goes in the library, and a front end adds only its screens and its words.

Acton AI is built on [acton-reactive](https://github.com/Govcraft/acton-reactive) actors. In short: every piece of changing state has one actor that owns it, work and results are messages, nothing waits inside a handler for a message that needs the same handler, and there are no shared locks where an owner would do. The [code standards](https://govcraft.github.io/acton-ai/docs/code-standards) have the rest: errors, naming, documentation and commit messages.

## Build and test

You need a current stable [Rust](https://rustup.rs) and [cargo-nextest](https://nexte.st). On Debian or Ubuntu, also `build-essential`, `clang`, `pkg-config` and `libssl-dev`. The [development setup](https://govcraft.github.io/acton-ai/docs/development-setup) says more, and how to build the website.

No test needs a model or a key. [acton-ai-testkit](crates/acton-ai-testkit) answers from a script.

## Before you open a pull request

CI runs these, and so can you:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
scripts/tests-leave-nothing.sh --workspace
cargo test --workspace --doc
```

- `scripts/tests-leave-nothing.sh` runs the tests on Linux with empty data and configuration folders, so they don't touch yours. On another system, use `cargo nextest run --workspace`.
- Add a test for what you change. For a bug, one that fails without the fix.
- Don't edit `CHANGELOG.md`. Add `changelog.d/<number of the pull request>.md`, as [its README](changelog.d/README.md) says. A change that nobody has to know about needs no file.
- When you change what a person sees or does, change the page about it in `docs/reference/` with it.

Your contribution is under the license of the project, [MIT](LICENSE-MIT).
