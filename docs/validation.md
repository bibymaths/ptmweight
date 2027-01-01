# Validation

ptmweight is validated by **gates**. Each gate has tolerances fixed in `ACCEPTANCE.md` before anything was
measured, a command that runs it and a result file in `gates/results/`. A gate is `pass`, `fail` or `not run`. No
tolerance is ever loosened to turn a failure into a pass, and unit tests passing does not count as validation.

The behaviour references are the released `kinopt==0.14.0` and `tfopt==0.4.0`, run side by side with ptmweight.

| Gate | What it checks | Status |
|---|---|---|
| A0 | Inputs: the matrices, sheets and records built from a study equal the Python tool's | pass |
| A1 | The objective at fixed points (every loss × transform), and PCHIP against SciPy | pass |
| A2 | The analytic gradient against num-dual and central differences | pass |
| A3 | The same optimum as the Python tools on the reference study | pass |
| A4 | AVX2 = NEON = simd128 = scalar, bit for bit (NEON under qemu-aarch64) | pass |
| A5 | Results do not depend on the thread count, and native = wasm, bit for bit | pass |
| A6 | Run bundles pass the Python tools' own `check_bundle`; `ptmweight check-bundle` agrees with it | pass |
| A7 | Smooth mode at λ = ∞ is the static solution, bit for bit (L2, refined, L1) | pass |
| A8 | Synthetic recovery of a known α(t) on a recoverable layer (α RMSE 0.023 ≤ 0.05) | pass |
| A9 | Every front point is a KKT point of its ε-constrained problem (L2, refined, L1) | pass |
| A10 | The exact projections: sums, bounds, idempotence, agreement with bisection | pass |
| A11 | Speed and memory against the Python tools (measured, no pass rule) | measured |
| A12 | Network exports validate (libSBML, TabularQual, SBGN) | pass |
| A13 | `example` writes the same projects as the Python tools | pass |
| A14 | The front does not depend on the data scale, time unit or time design | **fail** |

A14 fails on three TFOpt variants, refined A14 at one flat-minimum point, and A14-L1 where two runs reach different
local minima. All KinOpt variants pass. The reasons are recorded row by row below and summarised under
[known limitations](changelog.md).

## Every gate

--8<-- "GATES.md:6:"
