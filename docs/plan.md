# ptmweight — plan

Work in order. Each task: tests first (TDD), then code, then its gate, then commit and update `PROGRESS.md`.
Done = its tests pass and its gate is `pass` in `GATES.md` with a result file. Independent tasks may run in
parallel (subagents) where marked ∥.

0. **Bootstrap.**
   - Reference env with both sdists (CLAUDE.md).
   - Ask the owner for the reference study paths; record them in `data/README.local.md` (ignored).
   - Run both Python tools once per study with defaults and keep the outputs under `runs/ref/` (ignored).
   - Owner confirms ACCEPTANCE.md.
1. **Model and config.** Settings of both `RunConfig`s (spec §1.1) with defaults and validation messages;
   refusals of §0; the problem struct (targets, regulators, components, CSR, padded rows).
2. **Inputs** ∥ (2a kinopt, 2b tfopt). Study folder, CSV files, ptmweave network, ids, times and values, PCHIP,
   `by_time` alignment, drive, prior, fallbacks, warnings. → **A0**, PCHIP part of **A1**.
3. **Objective and gradient, scalar.** All losses, transforms, penalties, prior and elastic net; JAX kink
   conventions; analytic gradient. → **A1**, **A2**.
4. **Kernels** ∥ with 5. avx2, neon, simd128 against the scalar reference; dispatch; `--kernel`;
   `tests/kernels_wasm.rs` under Node. → **A4**.
5. **Static solve.** RNG and starts per preset; basin SLSQP (1e-12 / `tol`, maxiter 20000, multiplier sign);
   KKT; acceptance and selection; rayon. → **A3**, threads part of **A5**.
6. **Outputs.** Workbook sheets; bundle 1.2 from the copied contracts; `run_config.json`. → **A6**.
7. **Analyses** ∥ (7a kinopt, 7b tfopt). Every table of contract 1.2 that the tools compute after the fit
   (activities, contributions, knockouts, dominance windows, fragility, loads, bound pressure, network, control DAG,
   curve similarity, …), same columns and rows. Covered by A6, plus value checks against `runs/ref` at 1e-9
   relative.
8. **Plots** ∥. The Python tools' plot set through charton (SVG/PDF, PNG with `--png`), embedded font; one golden
   SVG test per plot kind.
9. **Smooth mode.**
   - 9a: projection and prox-projection → **A10**.
   - 9b: SPG.
   - 9c: continuation, gap fill and polish → **A7**, **A9**.
   - 9d: CV, knee and bands.
   - 9e: 1.3 tables and sheets → **A6** (1.3).
   - 9f: synthetic generator → **A8**.
10. **Front ends.** CLI (spec §9); Python wheel with pytest smoke tests; wasm module, worker pool and Node test →
    wasm part of **A5**.
11. **Finish.** Criterion benches and `docs/BENCHMARKS.md` (**A11**); README (install, CLI, Python, wasm; credits);
    CHANGELOG; CITATION.cff; CI workflow (fmt, clippy, tests, NEON check, wasm build and test, deny, maturin build).
    Stop there: no tag and no publish unless the owner asks.
