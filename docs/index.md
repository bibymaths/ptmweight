---
title: ptmweight
---

<div class="hero" markdown>
![ptmweight](assets/brand/logo.svg){ width="160" }
</div>

# ptmweight

**KinOpt (kinase → phosphosite) and TFOpt (TF → mRNA) as one Rust library.** For every target it estimates how
much each of its regulators contributes (α, summing to one per target), and for every regulator how its protein and
site series combine into its activity (β, summing to one per regulator).

It has two modes:

- **Static mode** reproduces **KinOpt 0.14.0** and **TFOpt 0.4.0**. It keeps their equations, objective, losses,
  penalties, constraints, bounds and defaults. It writes the same workbook sheets, tables and run bundles
  (contract 1.2), in the same row and parameter order. A config the Python tool reads is read the same way.
- **Smooth mode** (`weight_time_mode = "smooth"`) gives weights that vary over time: α(t), and β(t) with
  `alpha_beta`. It traces a Pareto front that trades fit against variation over time, picks one point on it by
  cross-validation or the knee, and writes contract 1.3, which is 1.2 plus four tables.

ptmweight runs natively, with AVX2 or NEON kernels chosen at run time, and in WebAssembly (simd128). You can use it
from a [command line](cli.md), from [Python](python.md), from [Rust](rust.md) or in a [Web Worker](wasm.md). Every
kernel gives the same bits as the scalar reference, so a run gives the same result on every machine and with any
number of threads.

<div class="grid cards" markdown>

- **[Install](install.md)**: the CLI, the Python wheel and the crates.
- **[Command line](cli.md)**: `ptmweight kinopt run config.toml`.
- **[Configuration](configuration.md)**: the Python tools' settings, plus the smooth mode's own.
- **[Time-resolved weights](smooth.md)**: the front, the selection and how to read α(t).
- **[Outputs](outputs.md)**: workbook, run bundle, network exports and figures.
- **[Validation](validation.md)**: every gate, with its command, its result file and whether it passed.

</div>

## A first run

```sh
cargo install ptmweight-cli          # the command line (the Python API: pip install ptmweight)
ptmweight kinopt example demo         # the invented example project of `kinopt example`
ptmweight kinopt run demo/config.toml
ptmweight check-bundle demo/results/*.kinopt.zip
```

```python
from ptmweight import KinOpt

r = KinOpt.from_config("demo/config.toml").run()
r.alpha["Alpha"]          # NumPy arrays, in KinOpt's row order
r.write()                 # what `ptmweight kinopt run` writes
```

## Status

Version 0.1.0. The gates and what they measured are on the [validation](validation.md) page. The recorded failures
are listed under [known limitations](changelog.md).

ptmweight is part of the PhosKinTime family of projects. Its behaviour references are
[KinOpt](https://bibymaths.github.io/KinOpt/) and [TFOpt](https://bibymaths.github.io/TFOpt/).
