# GATES — status

Tolerances: `ACCEPTANCE.md`. Status is `pass`, `fail` or `not run`, each with its command and result file. Unit
tests passing is not validation.

| Gate | Case | Status | Result file | Command |
|---|---|---|---|---|
| A0 | parse parity | not run | | |
| A1 | objective at fixed points | not run | | |
| A1 | PCHIP vs SciPy 1.18.1 (2000 random cases, 41834 values, all bit-equal) | pass | `gates/results/a1_pchip.json` | `.ref-env/bin/python -I gates/a1_pchip.py` |
| A2 | gradient vs num-dual, 144 loss × transform × penalty settings, 8226 entries (2809 at kinks) | pass | `gates/results/a2_gradient.json` | `cargo test -p ptmweight-core --release --test objective gate_a2_gradient` |
| A2 | gradient vs central differences (h = 1e-6), ≤ 1e-6 relative | fail (17 entries, all with \|g\| ≤ 2.2e-4 and abs. error ≤ 5.3e-10, the round-off of the difference; pass with an absolute floor of 1e-9, which ACCEPTANCE does not state: owner to decide) | `gates/results/a2_gradient.json` | same |
| A3 | same optimum (static) | not run | | |
| A4 | kernel bit-identity | not run | | |
| A5 | determinism (threads, native vs wasm) | not run | | |
| A6 | bundle check | not run | | |
| A7 | smooth λ = ∞ = static | not run | | |
| A8 | synthetic recovery | not run | | |
| A9 | smooth KKT / polish | not run | | |
| A10 | projections | not run | | |
| A11 | speed and memory | not run | | |
