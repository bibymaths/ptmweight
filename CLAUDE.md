# CLAUDE.md — ptmweight

KinOpt (kinase → phosphosite) and TFOpt (TF → mRNA) as one pure-Rust library: a static mode with the behaviour
of KinOpt 0.14.0 and TFOpt 0.4.0, and a time-resolved mode (α(t), β(t), Pareto front). Native (AVX2/NEON), wasm32
(simd128), CLI, Python wheel.

- Spec: `docs/spec.md` (binding authority). Plan: `docs/plan.md`. Tolerances: `ACCEPTANCE.md` (fixed before
  measuring). Status: `GATES.md`, `PROGRESS.md`.
- Behaviour reference: the released sdists `kinopt==0.14.0`, `tfopt==0.4.0` (`pip download --no-deps --no-binary
  :all:`) in `.ref-env/` (ignored). Where the spec and the Python source disagree on static behaviour, the source
  wins; stop and record it in `PROGRESS.md` under "Spec corrections".

## Rules

1. Never change KinOpt, TFOpt, PhosKinTime, kinopt-vis, tfopt-vis or any other repo. Integration with them is out
   of scope.
2. Never push, tag, publish or deploy unless the owner asks. Work on `develop`, commit often, small commits.
3. **No data in git.** Reference studies stay outside the repo (`data/`, ignored). Test fixtures are small and
   invented.
4. Static mode: do not change equations, objective, losses, penalties, constraints, bounds or defaults relative to
   the Python tools. The internal parameter layout is ours; every reported table, sheet and array uses the Python
   tool's row and parameter order.
5. Never weaken a tolerance, skip a case or mark a gate passed to progress. Gate = `pass` / `fail` / `not run`, each
   with command and result file. Unit tests passing ≠ validation.
6. No timing claim without a measurement stated with its hardware; nothing invented.
7. BSD-3-Clause; only permissive dependencies (`cargo deny check licenses`). TFOpt-derived code keeps Philomina
   Lillie Normann's copyright (LICENSE).
8. Explicit SIMD: AVX2 (x86_64), NEON (aarch64), simd128 (wasm32) and a scalar reference. Runtime dispatch natively.
   Every kernel is **bit-identical** to the scalar reference (spec §7). No FMA, no `mul_add`.
9. Use maintained crates (spec §8); hand-roll only what the spec says to (projections, SPG, kernels, RNG, KKT).
10. Input is never altered silently: every change produces a `Warning` that lands in the manifest.
11. Hard stops: an irreversible action, a gate whose reference cannot be run, a spec/source conflict on static
    behaviour.
12. Keep it minimal: no feature that is not in the spec; no speculative abstraction; one way to do each thing.

## Commands

| Task | Command |
|---|---|
| Format, lint | `cargo fmt --all --check && cargo clippy --workspace --all-targets -- -D warnings` |
| Tests | `cargo test --workspace --release` |
| One test | `cargo test -p ptmweight-core --release --test <name>` |
| NEON compile | `cargo check -p ptmweight-core --target aarch64-unknown-linux-gnu --all-targets` |
| wasm build | `RUSTFLAGS="-C target-feature=+simd128" cargo build --release -p ptmweight-wasm --target wasm32-unknown-unknown` |
| wasm kernel tests | `CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner RUSTFLAGS="-C target-feature=+simd128" cargo test -p ptmweight-core --target wasm32-unknown-unknown --no-default-features --features std,wasm,testing --test kernels_wasm` |
| Python | `maturin develop --release && pytest python/tests` |
| Licences | `cargo deny check licenses` |
| Benches | `cargo bench -p ptmweight-core` |
| Reference env | `python3 -m venv .ref-env && .ref-env/bin/pip install kinopt==0.14.0 tfopt==0.4.0` |

## Layout

```
crates/ptmweight-core   model, presets, io, kernels, objective, solve (slsqp, spg, kkt, multistart), analysis, out, plots
crates/ptmweight-cli    binary `ptmweight` (subcommands kinopt / tfopt)
crates/ptmweight-wasm   wasm-bindgen bindings for a Web Worker
crates/ptmweight-py     PyO3 (own workspace, abi3-py311) → python/ptmweight
gates/                  gate scripts (Python, run with .ref-env/bin/python -I); results in gates/results/
docs/                   spec, plan, benchmarks
```

Core features: `std` (default), `native` (rayon, default), `wasm`, `plots`, `testing`.
