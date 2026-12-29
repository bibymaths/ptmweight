# Benchmarks

Measured 2026-12-29 on an Intel Xeon E5-2687W v4 @ 3.00 GHz (48 logical CPUs, 252 GiB, Linux 7.0.0-48,
x86_64). The machine is shared; the 1-minute load average before each run is recorded in the result files (3.2 to
6.6 for A11). rustc 1.100.1, Python 3.13.18, kinopt 0.14.0, tfopt 0.4.0, ptmweight at 6d9de9b (the working tree
differed only in docs, benches and gate scripts).

## Gate A11: Rust vs Python on Pinto2023

`gates/results/a11_speed.json`, from `.ref-env/bin/python -I gates/a11_speed.py --alpha-beta`. Each tool runs
with its defaults on a fresh copy of the study, including plots and the run bundle. Wall time and peak memory
(maximum resident set size) come from `/usr/bin/time -v`. Static mode has 3 runs per side (medians shown); smooth
mode has 1 run, ptmweight only (the Python tools have no smooth mode). A11 has no pass rule.

| Tool | Mode | Python 0.14.0 / 0.4.0 | ptmweight |
|---|---|---|---|
| KinOpt | static | 129.7 s, 665 MiB | 0.5 s, 24 MiB |
| TFOpt | static | 92.7 s, 896 MiB | 0.5 s, 40 MiB |
| KinOpt | smooth (alpha) | — | 0.5 s, 24 MiB (the front is the static point alone: nothing can vary, S6) |
| TFOpt | smooth (alpha) | — | 15.2 s, 41 MiB (the 128-point front of A9; fronts are deterministic, A5) |
| TFOpt | smooth (alpha_beta) | — | 636.0 s, 89 MiB (the 2500-point 2-D front of A9) |

What the two sides write is not quite the same:
- Both write the workbook, `run_config.json`, the multistart files, the run bundle and the figures.
- ptmweight's figure set is the Python tools' minus t-SNE and PCA: 188 of KinOpt's 218 figures and 92 of TFOpt's
  93 (R29). It writes each figure as SVG and PDF, not PNG (PNG with `--png`).
- ptmweight also writes the network exports (SBML, SBGN, SBML-qual).
- Python's time includes JAX start-up and its t-SNE / PCA.

The alpha_beta front's 636 s is shorter than the 29 min A9 recorded under load 45-190 on the same machine. At
this load the multistart's threads have the cores to themselves.

## Criterion benches

`gates/results/benches_core.txt`, from `cargo bench -p ptmweight-core --bench core`. The input is the invented
layer `synthetic::layer(1)`: 12 targets, 72 edges, 10 times, KinOpt preset. The interval is Criterion's estimate.

| Bench | scalar | avx2 |
|---|---|---|
| `dot4`, 4096 values | 1.262 µs | 1.071 µs |
| `vaxpy`, 4096 values | 2.213 µs | 1.654 µs |
| static objective + gradient | 1.801 µs | 1.834 µs |
| smooth Φ + gradient (T = 10) | 5.171 µs | 5.124 µs |
| whole static solve (multistart, rayon, 48 threads) | 167.9 ms (auto kernel) | |

On this layer the objective's rows are 12 values wide (10 times padded to 12), too short for AVX2 to beat the
scalar code. AVX2 gains only on long rows (the 4096-value kernels). NEON and simd128 were not timed: NEON was
checked under QEMU only (A4), and simd128 runs in Node (A5), where no bench was set up.
