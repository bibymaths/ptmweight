# Install

## Python

```sh
pip install ptmweight
```

The wheels are built with the stable ABI (`abi3`) for **Python 3.11 and newer**, on Linux (x86_64, aarch64), macOS
(arm64, x86_64) and Windows (x64). The only dependency is NumPy ≥ 2; pandas is not needed.

The wheel is the Python API only; the command line is installed with Cargo (below).

## Command line

```sh
cargo install ptmweight-cli      # installs the `ptmweight` binary
```

Prebuilt Linux x86_64 binaries are attached to each
[GitHub release](https://github.com/bibymaths/ptmweight/releases).

## Rust library

```toml
[dependencies]
ptmweight-core = "0.1"
```

Features: `std` and `native` (rayon over the starts) by default; `plots` (the figures) and `wasm` on request. See the
[Rust API](rust.md).

## From a checkout

Rust stable (see `rust-toolchain.toml`):

```sh
cargo build --release -p ptmweight-cli           # target/release/ptmweight
pip install maturin && maturin build --release   # the Python wheel, in target/wheels
RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --release -p ptmweight-wasm --target wasm32-unknown-unknown
```

## Building these docs

```sh
pip install zensical mkdocstrings-python
zensical build                                          # into site/
cargo doc --no-deps -p ptmweight-core --all-features    # the Rust API, copied to site/rust/ by CI
```
