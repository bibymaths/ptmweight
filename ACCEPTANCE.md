# ACCEPTANCE — tolerances (fixed before measuring)

Proposed 2026-12-28; **confirmed by the owner 2026-12-28, unchanged.** The owner confirms or changes them **before the first measurement**. After that, a tolerance
changes only by an owner amendment, recorded below with what had been measured before it. Reference: the sdists
of kinopt 0.14.0 and tfopt 0.4.0 in `.ref-env` (SciPy and JAX as their pins resolve; record the versions).

| Gate | What | Pass rule |
|---|---|---|
| A0 | Parse parity, every reference study | Observed matrix, time grid, edge set, components and their order equal the Python tool's exactly (Observed sheet, edge tables) |
| A1 | Objective at fixed points | at Python's selected x and at 100 random feasible x per study and loss: \|F_rust − F_py\| ≤ 1e-12·max(1, \|F_py\|); PCHIP values ≤ 1e-14 relative to SciPy's |
| A2 | Gradient | analytic vs num-dual: ≤ 1e-12 relative per entry (floor 1e-14); vs central differences (h = 1e-6): ≤ 1e-6 relative; every loss × transform × penalty, at kinks the JAX conventions of spec §3 |
| A3 | Same optimum, static, defaults, every reference study | F_sel,rust ≤ F_sel,py·(1 + 1e-8) + 1e-14; the selected start accepted (KKT pass); max \|ŷ_rust − ŷ_py\| ≤ 1e-6·max\|y\| when \|F_rust − F_py\| ≤ 1e-8·F_py; constraints ≤ 1e-10. If Rust is lower by more than 1e-8 relative, report it (not a failure) |
| A4 | Kernel bit-identity | scalar = avx2 = neon = simd128, bit for bit, on objective, gradient and every kernel output; proptest over T ∈ 1..40 (non-multiples of 4 included), random sparsity, all losses and transforms |
| A5 | Determinism | the same config gives bit-identical results and bundle tables for threads ∈ {1, 2, all}, and native vs wasm (Node) on the fixtures |
| A6 | Bundle | every Rust bundle passes the Python tool's `check_bundle` (1.2; and 1.3 for smooth with the 1.3 contract copied in) |
| A7 | Smooth λ = ∞ | equals the static solution tiled over t, bit for bit; F_α = F_β = 0 |
| A8 | Synthetic recovery | invented layer (12 targets, 6 regulators, 10 times, known piecewise-linear α(t) with one switching edge per target, noise σ = 0.01 of the range): the CV-selected α(t) has RMSE ≤ 0.05 against the truth, the switching edges rank in the top quartile of `edge_variation`, and static RMSE > smooth RMSE |
| A9 | Smooth KKT | every front point: ‖P(θ − ∇Φ) − θ‖∞ ≤ SPG_PG_TOL = 1e-9·max(1, \|∇Φ\|∞); polished points: \|μ_SLSQP − λ\| ≤ 1e-4·λ |
| A10 | Projections | proptest: feasible to 1e-15 (sum) and exactly within bounds; idempotent; equals the QP solution by basin SLSQP within 1e-12 |
| A11 | Speed | no pass rule: wall time and peak memory, Rust vs Python, per study and mode, hardware stated (`docs/BENCHMARKS.md`) |

Constants: `ACCEPT_RESIDUAL = 1e-10` and the KKT tolerances come from the sources; `BAND_REL = 1e-6`.

## Owner amendments

1. 2026-12-28, A2 central differences: the rule is "≤ 1e-6 relative, or ≤ 1e-9 absolute" (|g − g_fd| ≤
   max(1e-6 |g_fd|, 1e-9)). Measured before the amendment (`gates/results/a2_gradient.json`, commit 6f8bc4b): 17 of
   the central-difference entries missed the relative rule, all with |g| ≤ 2.2e-4 and absolute error ≤ 5.3e-10;
   max relative error vs num-dual 9.7e-13 (pass).
