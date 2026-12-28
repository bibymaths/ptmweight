# GATES — status

Tolerances: `ACCEPTANCE.md`. Status is `pass`, `fail` or `not run`, each with its command and result file. Unit
tests passing is not validation.

| Gate | Case | Status | Result file | Command |
|---|---|---|---|---|
| A0 | kinopt inputs = KinOpt 0.14.0 (Pinto2023 + 7 invented cases; sheets, in-memory arrays bit for bit, records) | pass | `gates/results/a0_kinopt.json` | `.ref-env/bin/python -I gates/a0_kinopt.py` |
| A0 | tfopt inputs = TFOpt 0.4.0 (Pinto2023 + invented example under 4 settings; 65 checks, 61 under A0 exact; `penalty_scale` 1 ulp off JAX in 2 cases, info) | pass | `gates/results/a0_tfopt.json` | `.ref-env/bin/python -I gates/a0_tfopt.py` |
| A1 | objective at fixed points | not run | | |
| A1 | PCHIP vs SciPy 1.18.1 (2000 random cases, 41834 values, all bit-equal) | pass | `gates/results/a1_pchip.json` | `.ref-env/bin/python -I gates/a1_pchip.py` |
| A2 | gradient vs num-dual, 144 loss × transform × penalty settings, 8226 entries (2809 at kinks) | pass | `gates/results/a2_gradient.json` | `cargo test -p ptmweight-core --release --test objective gate_a2_gradient` |
| A2 | gradient vs central differences (h = 1e-6), ≤ 1e-6 relative or ≤ 1e-9 absolute (owner amendment 1) | pass | `gates/results/a2_gradient.json` | `cargo test -p ptmweight-core --release --test objective gate_a2_gradient` |
| A3 | same optimum (static) | not run (waits for the task 2 inputs) | | |
| A4 | avx2 = scalar, bit for bit (proptest 256 cases × 2: every kernel output, objective, gradient; T ∈ 1..40, all losses, transforms, penalties), Xeon E5-2687W v4 | pass | `gates/results/a4_native.txt` | `cargo test -p ptmweight-core --release --test kernels` |
| A4 | simd128 = scalar under Node 26.2 (1404 settings × T ∈ 1..40) | pass | `gates/results/a4_wasm.txt` | CLAUDE.md "wasm kernel tests" |
| A4 | neon = scalar | not run (no aarch64 machine or emulator here; `cargo check`/`clippy` for aarch64 pass) | | `cargo test -p ptmweight-core --release --test kernels` on aarch64 |
| A5 | determinism, threads part: every start's x and F bit-identical for 1, 2 and 48 threads (fixtures), Xeon E5-2687W v4 | pass | `gates/results/a5_threads.txt` | `cargo test -p ptmweight-core --release --test solve results_do_not_depend_on_the_thread_count` |
| A5 | determinism, bundle tables and native vs wasm (Node) | not run (tasks 6, 10) | | |
| A6 | bundle check | not run | | |
| A7 | smooth λ = ∞ = static | not run | | |
| A8 | synthetic recovery | not run | | |
| A9 | smooth KKT / polish | not run | | |
| A10 | projections: sum ≤ 1e-15, bounds exact, idempotent, = QP by basin SLSQP ≤ 1e-12 | fail (2 of 2895 sweep cases: c = 0, n ≈ 31, 1.06e-12 and 1.92e-12 vs SLSQP; there our point equals an independent bisection to 8.9e-16 and SLSQP sits 1.5e-13 off its own active bounds. Sum 1.1e-16, idempotence 1.1e-16, L1 prox vs bisection 6.6e-15 (R15). Owner to decide the reference) | `gates/results/a10_projection.json` | `cargo test -p ptmweight-core --release --test project gate_a10` |
| A11 | speed and memory | not run | | |
