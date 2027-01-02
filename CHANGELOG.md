# Changelog

All notable changes. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Smooth runs of both presets with plots draw figures at the selected point: α(t) per target and over all targets
  (`<target>_alpha_t`, `smooth_alpha_t_panels`), α(t) − static α (`smooth_alpha_t_heatmap`), β(t) with its bounds
  (`smooth_beta_t`), the most varying edges, the fit per target (`<target>_smooth_fit`), the fit gain and observed
  against estimated. KinOpt reads `[plots] top_n` too.
- TFOpt study folders read a layer from a ptmcurve bundle (`[[observables]] bundle = "<folder>"`, formats 2 and 3),
  as TFOpt 0.4.0 does (gate A0 part 4).
- TFOpt runs with plots draw the ten figures of `tfopt figures` (`tfopt_<name>`), from the run's readout tables,
  in ptmweight's own layout; `[plots] top_n` (default 25) sets how many entries the ranked figures show. A smooth
  run does not draw them yet.
- Gate A14 checks the selected point's α(t), β(t) (the run path's selection) within 1e-6 absolute.
- `ptmweight kinopt validate`, `ptmweight tfopt validate`, `ptmweight kinopt entities` and `ptmweight tfopt
  ids-input`, with the checks, tables, printed lines and exit codes of KinOpt's and TFOpt's commands (gate A0
  validate).

### Fixed

- L1 time variation: a solve whose Newton test passed where SPG's did not no longer stops at the iteration limit
  before its budget.

## [0.1.0] - 2027-01-01

### Added

- L1 time variation (`weight_time_variation = "l1"`): a total-variation penalty on α(t), β(t) (piecewise-constant
  solutions). The prox is exact (accelerated Chambolle–Pock). The λ scale runs to the static point's λ_max. The
  solve alternates SPG with a Newton step on the fused structure; the prox is solved by independent groups, pairs
  exactly. A7-L1 and A9-L1 pass; A14-L1 fails on the TFOpt variants that fail A14; see `GATES.md`.
- Static mode with the behaviour of KinOpt 0.14.0 and TFOpt 0.4.0: inputs (study folders, separate files, the
  tools' legacy defaults), the objective and its analytic gradient, multistart SLSQP with the tools' starts,
  acceptance and selection, TFOpt's polish, and every table, sheet, analysis and figure of the tools, in their row
  and parameter order. Run bundles of contract 1.2 that pass the tools' own `check_bundle` (gate A6).
- Smooth mode (`weight_time_mode = "smooth"`): time-resolved α(t), and β(t) with `weight_time_vary = "alpha_beta"`,
  on an adaptive fit-versus-variation Pareto front (1-D, or 2-D for alpha_beta), with the point chosen by
  leave-one-time-out cross-validation or the knee, bands over the accepted starts, and per-edge variation. Contract
  1.3: the 1.2 tables plus `edge_weights_t`, `regulator_weights_t`, `pareto_front`, `edge_variation` and the
  manifest's `smooth` block; four more workbook sheets.
- Network exports: SBML, SBGN and SBML-qual, with α(t) in the SBML annotation of smooth runs.
- Kernels: scalar reference, AVX2, NEON and simd128, bit-identical to the scalar one; runtime dispatch natively.
- Front ends: the `ptmweight` CLI (`kinopt`, `tfopt`, `check-bundle`), the Python wheel (`ptmweight.KinOpt`,
  `ptmweight.TFOpt`, abi3, Python ≥ 3.11) and the wasm module with `worker-pool.js`. One progress stream (stages,
  starts, front points) for all three.
- `weight_time_numerics = "refined"` (opt-in, default `standard`): the front starts from a polished static
  solution, takes the lower of coexisting minima at each point (warm starts from, and exchange with, the points
  around it) and ends with a projected Newton pass. A14 passed in this mode (12 of 12) before the exact
  H·v (R116); on 2d388e8 it fails at one flat-minimum point of 2499 (|Δv_α| 1.059e-6 against 1e-6). The default path is
  unchanged.
- Gates A0-A14 with their commands and results (`GATES.md`). A8 (synthetic recovery) passes on the R104 layer and fails on the R97 one; A14 fails; see there.

### Known limitations

Recorded in `GATES.md`; no tolerance was changed to pass them.

- A14 (scale-free smooth mode) fails on three TFOpt variants (1-D data ×10 from TFOpt's static solve accuracy,
  2-D time ×3 from different local minima, 2-D data ×10 from a different point count at the cap). All kinopt
  variants pass.
- Refined A14 fails at one point of 2499 (TFOpt 2-D data ×10, loss 0): a flat minimum, equal fit, α variation
  1.059e-6 apart against a 1e-6 floor.
- A14-L1 fails on the TFOpt variants where two runs reach different local minima; A14-L1 refined fails on two TFOpt 2-D variants. The A14 failures are tracked in
  [#2](https://github.com/bibymaths/ptmweight/issues/2).
- The TFOpt 2-D loss-0 fronts are slow (about 1 h 50 min on an AMD EPYC 7451): starts at the β corner crawl along
  flat directions.
- NEON (A4) ran under qemu-aarch64 only; no aarch64 hardware was available.
