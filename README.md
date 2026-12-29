# ptmweight

KinOpt (kinase → phosphosite) and TFOpt (TF → mRNA) as one Rust library:

- **static mode**, with the behaviour of KinOpt 0.14.0 and TFOpt 0.4.0: the same equations, objective, losses,
  penalties, constraints, bounds and defaults, and the same tables, sheets and run bundles (contract 1.2);
- **smooth mode** (`weight_time_mode = "smooth"`): time-resolved weights α(t) (and β(t)) on a fit-versus-variation
  Pareto front, one point chosen by cross-validation or the knee, written as contract 1.3 (1.2 plus four tables).

It runs natively (AVX2 / NEON kernels, chosen at run time), in WebAssembly (simd128), from a command line and from
Python. Every kernel gives the same bits as the scalar reference.

Status: in development, not released. The gates and what they measured are in `GATES.md`; decisions and open
points in `PROGRESS.md`; the design in `docs/spec.md`.

## Install

From a checkout (Rust stable, see `rust-toolchain.toml`):

```sh
cargo build --release -p ptmweight-cli          # target/release/ptmweight
pip install maturin && maturin build --release  # the Python wheel (abi3, Python ≥ 3.11), in target/wheels
```

## Command line

```sh
ptmweight kinopt run config.toml        # KinOpt's config.toml, read as KinOpt reads it
ptmweight tfopt run path/to/study       # a study folder; results in <study>/results_tfopt
ptmweight kinopt example demo           # the invented example of `kinopt example`
ptmweight check-bundle demo/results/run.kinopt.zip
```

Options of `run`: `--threads N`, `--kernel auto|scalar|avx2|neon|simd128`, `--no-plots`, `--no-bundle`, `--png`,
`--condition NAME`. A run writes what the Python tool writes (workbook, `run_config.json`, figures, the run bundle)
plus the network exports (SBML, SBGN, SBML-qual).

Smooth mode is set in the config:

```toml
[kinopt]
weight_time_mode = "smooth"     # default "static"
weight_time_vary = "alpha"      # or "alpha_beta"
weight_time_select = "cv"       # or "knee"
```

## Python

```python
from ptmweight import KinOpt, TFOpt

r = KinOpt.from_config("config.toml").run()   # or TFOpt.from_study("study")
r.alpha["Alpha"]                              # dicts of NumPy columns, in the Python tool's row order
r.front                                       # smooth mode: the Pareto front (None for a static run)
r.write()                                     # what `ptmweight kinopt run config.toml` writes
```

No pandas dependency. `run(progress=...)` takes a callback that receives the stage, start and front-point events.

## WebAssembly

`crates/ptmweight-wasm` takes input bytes and returns the bundle and workbook bytes, with no file system or
network. `crates/ptmweight-wasm/js/worker-pool.js` runs the starts in a pool of workers (browser or Node); the
calling thread never fits.

```sh
RUSTFLAGS="-C target-feature=+simd128" cargo build --release -p ptmweight-wasm --target wasm32-unknown-unknown
wasm-bindgen --target web --out-dir target/wasm-pkg target/wasm32-unknown-unknown/release/ptmweight_wasm.wasm
```

```js
import { runJob } from "./worker-pool.js";
const out = await runJob({ tool: "kinopt", files, config, workers: 4, wasm });
// out.bundle, out.workbook: Uint8Array
```

## Reading a smooth-mode result

The model is algebraic, with no delays or decay. Part of any α(t) variation may be missing kinetics.
Cross-validation reduces this but doesn't remove it.

Each point of the front trades fit against variation over time. The chosen point's α(t) comes with a band (the
spread over the starts that reach the same objective) and, per edge, its total variation and largest step.

With one observation per target and time, the data alone don't fix α(t): the estimate is the smoothest α(t) that
explains them. It equals the true α(t) only when the truth is that smoothest explanation. The synthetic recovery
test (gate A8) passes on a layer built to meet that condition (α RMSE 0.023), and fails on one that doesn't (0.124;
`GATES.md`). Read α(t) on real data as the least-varying weights consistent with the fit.

## Credits

TFOpt's original core implementation is by Philomina Lillie Normann. KinOpt and TFOpt are the behaviour reference
(`kinopt==0.14.0`, `tfopt==0.4.0`).

## Licence

BSD-3-Clause (`LICENSE`). The parts derived from TFOpt keep Philomina Lillie Normann's copyright.
