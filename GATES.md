# GATES — status

Tolerances: `ACCEPTANCE.md`. Status is `pass`, `fail` or `not run`, each with its command and result file. Unit
tests passing is not validation.

| Gate | Case | Status | Result file | Command |
|---|---|---|---|---|
| A0 | parse parity | not run | | |
| A1 | objective at fixed points | not run | | |
| A1 | PCHIP vs SciPy 1.18.1 (2000 random cases, 41834 values, all bit-equal) | pass | `gates/results/a1_pchip.json` | `.ref-env/bin/python -I gates/a1_pchip.py` |
| A2 | gradient | not run | | |
| A3 | same optimum (static) | not run | | |
| A4 | kernel bit-identity | not run | | |
| A5 | determinism (threads, native vs wasm) | not run | | |
| A6 | bundle check | not run | | |
| A7 | smooth λ = ∞ = static | not run | | |
| A8 | synthetic recovery | not run | | |
| A9 | smooth KKT / polish | not run | | |
| A10 | projections | not run | | |
| A11 | speed and memory | not run | | |
