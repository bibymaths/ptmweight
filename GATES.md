# GATES — status

Tolerances: `ACCEPTANCE.md`. Status is `pass`, `fail` or `not run`, each with its command and result file. Unit
tests passing is not validation.

| Gate | Case | Status | Result file | Command |
|---|---|---|---|---|
| A0 | kinopt inputs = KinOpt 0.14.0 (Pinto2023 + 7 invented cases; sheets, in-memory arrays bit for bit, records) | pass | `gates/results/a0_kinopt.json` | `.ref-env/bin/python -I gates/a0_kinopt.py` |
| A0 | tfopt inputs = TFOpt 0.4.0 (Pinto2023 + invented example under 4 settings; 65 checks, 61 under A0 exact; `penalty_scale` 1 ulp off JAX in 2 cases, info) | pass | `gates/results/a0_tfopt.json` | `.ref-env/bin/python -I gates/a0_tfopt.py` |
| A1 | objective at fixed points: Python's selected x + 100 random feasible x, every loss × transform of both presets, Pinto2023 (36 cases, 3636 points) | pass (max 1.1e-15 ≤ 1e-12·max(1,\|F\|)) | `gates/results/a1_objective.json` | `.ref-env/bin/python -I gates/a1_objective.py` |
| A1 | PCHIP vs SciPy 1.18.1 (2000 random cases, 41834 values, all bit-equal) | pass | `gates/results/a1_pchip.json` | `.ref-env/bin/python -I gates/a1_pchip.py` |
| A2 | gradient vs num-dual, 144 loss × transform × penalty settings, 8226 entries (2809 at kinks) | pass | `gates/results/a2_gradient.json` | `cargo test -p ptmweight-core --release --test objective gate_a2_gradient` |
| A2 | gradient vs central differences (h = 1e-6), ≤ 1e-6 relative or ≤ 1e-9 absolute (owner amendment 1) | pass | `gates/results/a2_gradient.json` | `cargo test -p ptmweight-core --release --test objective gate_a2_gradient` |
| A3 | same optimum (static, defaults, Pinto2023): kinopt F 1.2295536789961525 vs 1.229553678996152 (rel +3.6e-16), ŷ 1.4e-11; tfopt F 31.310498205291967 vs 31.31049820529403 (rel −6.6e-14), ŷ 2.1e-8; selected start accepted (KKT pass), constraints ≤ 3e-12. Selected start id differs (27 vs 28, 49 vs 12; info: near-equal optima) | pass | `gates/results/a3_static.json` | `.ref-env/bin/python -I gates/a3_static.py` |
| A4 | avx2 = scalar, bit for bit (proptest 256 cases × 2: every kernel output, objective, gradient; T ∈ 1..40, all losses, transforms, penalties), Xeon E5-2687W v4 | pass | `gates/results/a4_native.txt` | `cargo test -p ptmweight-core --release --test kernels` |
| A4 | simd128 = scalar under Node 26.2 (1404 settings × T ∈ 1..40) | pass | `gates/results/a4_wasm.txt` | CLAUDE.md "wasm kernel tests" |
| A4 | neon = scalar (proptest 256 cases × 2, every kernel, objective, gradient), **emulated**: qemu-aarch64 10.2.1 user mode on the Xeon E5-2687W v4, target aarch64-unknown-linux-musl; the test asserts NEON is among the kernels compared. No aarch64 hardware (marvin, arthur are x86_64) | pass (emulated) | `gates/results/a4_neon.txt` | `CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_LINKER=rust-lld CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUSTFLAGS="-C target-feature=+crt-static" CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER=<qemu-aarch64> cargo test -p ptmweight-core --release --target aarch64-unknown-linux-musl --test kernels` |
| A5 | determinism, threads part: every start's x and F bit-identical for 1, 2 and 48 threads (fixtures), Xeon E5-2687W v4 | pass | `gates/results/a5_threads.txt` | `cargo test -p ptmweight-core --release --test solve results_do_not_depend_on_the_thread_count` |
| A5 | determinism, bundle tables: every table and array of the kinopt and tfopt fixture bundles bit-identical for 1, 2 and 48 threads (`runtime_s` excluded: a measurement), Xeon E5-2687W v4 | pass | `gates/results/a5_bundle.json` | `.ref-env/bin/python -I gates/a5_bundle.py` |
| A5 | determinism, native vs wasm (Node) | not run (wasm front end: task 10) | | |
| A6 | bundle check | pass (8 cases, 4 per tool, pass the tools' own `check_bundle`; changed-table and unlisted-file copies fail) | `gates/results/a6_bundle.json` | `.ref-env/bin/python -I gates/a6_bundle.py` |
| A7 | smooth λ = ∞ = static | not run | | |
| A8 | synthetic recovery | not run | | |
| A9 | smooth KKT / polish | not run | | |
| A10 | projections (amendment 2): sum ≤ 1e-15 (1.1e-16), bounds exact, idempotent (1.1e-16), = bisection on τ ≤ 1e-12 (4.9e-15 at c = 0, 6.6e-15 L1 prox); vs SLSQP 1.06e-12 (info); 2895 sweep cases + proptest 2000 | pass | `gates/results/a10_projection.json` | `cargo test -p ptmweight-core --release --test project` |
| A11 | speed and memory | not run | | |
| A12 | network exports (SBML core, TabularQual CSVs, SBGN-AF), Pinto2023 kinopt + tfopt static and the smooth fixture × 3 transforms: libSBML 5.22 0 errors (warnings 20518, 20702, 80701, 9950x: units, no values on rule variables); SBGN.xsd (libsbgn master, sha256 a83a2704…) valid; TabularQual 0.1.7 `to-sbml` ok, its SBML-qual 0 libSBML errors, signs kept (tfopt 50 positive, 4 negative); ŷ from the rules ≤ 2.2e-16 | pass | `gates/results/a12_exports.json` | `<venv>/bin/python -I gates/a12_exports.py --xsd <dir>/SBGN.xsd --to-sbml <venv>/bin/to-sbml` (scratch venv from the ref-env Python 3.13: tabularqual==0.1.7, lxml) |
