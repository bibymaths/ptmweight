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
| A9 | Smooth KKT | every front point: ‖P(θ − ∇Φ) − θ‖∞ ≤ max(SPG_PG_TOL, PG_FLOOR), SPG_PG_TOL = 1e-9·max(S, \|∇Φ\|∞) with S = ‖∇F_fit(θ_static)‖∞ (F_static if 0; 1 if both 0; amendment 6), PG_FLOOR = ε_mach·‖θ‖∞·(λ_α‖∇²F_α‖∞ + λ_β‖∇²F_β‖∞) (amendment 5); polished points: \|μ − λ\| ≤ 1e-4·λ (each multiplier on a 2-D front), μ the ∞-norm (Chebyshev) multipliers at the point (R90) with residual ≤ max(SPG_PG_TOL, PG_FLOOR), and the SLSQP polish neither lowering F_fit beyond its accuracy nor moving θ by more than 1e-6·max(1, ‖θ‖∞) (amendment 8) |
| A10 | Projections | proptest: feasible to 1e-15 (sum) and exactly within bounds; idempotent; equals the QP solution by basin SLSQP within 1e-12 |
| A12 | Network exports | every export of the Pinto2023 kinopt and tfopt static runs and of the invented smooth fixture: libSBML `checkConsistency` 0 errors; the SBGN file valid against libsbgn 0.3 SBGN.xsd; TabularQual `to-sbml` on the CSVs succeeds with 0 libSBML errors; ŷ evaluated from the SBML rules at every time point equals Estimated within 1e-12 |
| A13 | Examples | `ptmweight kinopt example` and `tfopt example` (study folder and `--separate-files`) write what the Python commands write: the same file set; text files byte for byte (TFOpt's clock-time `created` in the network manifest checked against its pattern only); Parquet column names, order, row count and every value bit for bit (nulls in the same places); data.xlsx sheet names in order and every cell's value and type |
| A14 | Scale-free smooth mode | on the smooth fixtures of both presets, defaults and `vary = "alpha_beta"`: (i) the time unit changed (minutes → hours), (ii) the time design scaled by 3, (iii) the observed data scaled by 10 (TFOpt loss 0 and KinOpt base, `prediction_transform = "none"`, where F scales exactly by 100) each give the same front: the same number of points, every point's λ̂ within 1e-6 absolute, u and v within the point's solver-determined tolerance (amendment 8; never below 1e-6 absolute) at every point passing A9 in both runs, and the selected point's α(t) and β(t) within 1e-6 absolute (amendment 7); and a layer with no time-varying direction gives the static point alone with its Warning |
| A11 | Speed | no pass rule: wall time and peak memory, Rust vs Python, per study and mode, hardware stated (`docs/BENCHMARKS.md`) |

Constants: `ACCEPT_RESIDUAL = 1e-10` and the KKT tolerances come from the sources; `BAND_REL = 1e-6`.

## Owner amendments

1. 2026-12-28, A2 central differences: the rule is "≤ 1e-6 relative, or ≤ 1e-9 absolute" (|g − g_fd| ≤
   max(1e-6 |g_fd|, 1e-9)). Measured before the amendment (`gates/results/a2_gradient.json`, commit 6f8bc4b): 17 of
   the central-difference entries missed the relative rule, all with |g| ≤ 2.2e-4 and absolute error ≤ 5.3e-10;
   max relative error vs num-dual 9.7e-13 (pass).
2. 2026-12-28, A10 reference: the (prox-)projection must equal an independent bisection on τ (200 steps on
   S(τ) = Σ clip(soft(vᵢ − τ, c), lo, hi) = 1) within 1e-12, for c = 0 and c > 0; the distance to basin SLSQP (the
   QP directly for c = 0, the split form x = p − n for c > 0) is recorded as information. Measured before the
   amendment (`gates/results/a10_projection.json`, commit f86b345): 2 of 2895 sweep cases (c = 0, n ≈ 31) at
   1.06e-12 and 1.92e-12 from SLSQP, where SLSQP sat 1.5e-13 off its own active bounds and our point matched the
   bisection to 8.9e-16; L1 prox vs bisection 6.6e-15, vs split-form SLSQP up to 4.3e-6; sum 1.1e-16,
   idempotence 1.1e-16.

3. 2026-12-28, A12 added (network exports, spec §5) with the plan for them; nothing had been measured.

4. 2026-12-29, A13 added (the `example` commands, spec §9) at the owner's request. It had been measured before the
   amendment (`gates/results/a13_examples.json`, task 10a, merged in fa49c84): 6 of 6 cases pass (n_starts 4 and 7;
   KinOpt study, TFOpt study and separate files). The rule above is the one that run applied; it is not relaxed.

5. 2026-12-29, A9 floating-point floor. PG_FLOOR is the bound on the change of ∇(λ_α F_α + λ_β F_β) when every
   entry of θ is rounded once (|δθᵢ| ≤ ε_mach·‖θ‖∞, ε_mach = 2⁻⁵², F_α and F_β quadratic so their Hessians are
   exact constants of the τ grid): no point can be verified below it in double precision. It applies only where
   it exceeds SPG_PG_TOL; the multiplier rule is unchanged. Measured before the amendment
   (`gates/results/smooth_pinto2023_tfopt.json`, commit 5606fd3, Pinto2023 tfopt defaults): the path point at
   λ = 1e6·F_static (λ = 3.13e7, ‖∇²F_α‖∞ = 16.75 on τ = ln(1 + t/min) for t = 0, 180, …, 2880 min) had
   pg 1.90e-8 against SPG_PG_TOL 1.82e-9; ±1-ulp perturbations of θ there gave pg 3.5e-8 to 6.5e-8; PG_FLOOR at
   ‖θ‖∞ ≤ 1 is 1.16e-7. The two failing gap fills there (pg/tol 6001 and 148) are not covered by the floor; they are
   addressed by the recalibrated gap trigger (spec §6, R45), not by a tolerance.

6. 2026-12-29, the scale-free smooth mode (spec §6 S1-S6, R47). A9's SPG_PG_TOL takes the problem's own gradient
   scale S in place of the absolute 1, and A14 is added (rule above, fixed before it was measured). Measured before
   the amendment, with SPG_PG_TOL = 1e-9·max(1, ‖∇Φ‖∞) and the fixed λ grid: A9 pass on the 6 fixture cases
   (`gates/results/a9_smooth_kkt.json`, commit d5daec6) and fail on Pinto2023 tfopt at 3 of 23 points
   (`gates/results/smooth_pinto2023_tfopt.json`, commit 5606fd3; amendment 5's floor and R45 not yet applied).
   A14 had not been run.

7. 2026-12-29, A14 restricted (owner decision R67). A14 compares u and v at every point that passes the A9 KKT
   test in both runs of a variant, and α(t), β(t) only at the selected point, as the row says; until selection
   exists (task 9d) the α(t), β(t) part is `not run`. A point that fails A9 in either run is reported, not compared.
   Measured before the amendment (`gates/results/a14_scale_free.json`, branch smooth-2d-front at b78de67, comparing
   θ at every point): (iv) pass; 7 of 12 scale variants pass; failing: kinopt 2-D data ×10 (24 points over 1e-6,
   max Δθ 4.5e-3, 2 without a KKT pass), tfopt 1-D design ×3 (6, 9.7e-5, 0), tfopt 1-D data ×10 (60, Δθ 0.2,
   Δv 2e-3, 1), tfopt 2-D design ×3 (156, 4.8, 49), tfopt 2-D data ×10 (244, 1.0, 63). Minutes → hours was
   bit-identical in all four presets and λ̂ identical in every variant. Tolerances unchanged (1e-6 absolute).

8. 2026-12-29, A9 multipliers from the point and A14 tolerance tied to the solver (owner decisions R86, R88). A9:
   μ is taken from the converged point by least squares (spec §6 S2), not from SLSQP; the 1e-4·λ rule is unchanged,
   and SLSQP must confirm the point (no lower F_fit beyond its accuracy, Δθ ≤ 1e-6·max(1, ‖θ‖∞)). A14: u and v are
   compared against a per-point tolerance derived from that point's stopping accuracy, by the rule written into this
   amendment before it is measured. The rule (first order, from the point's own accuracy; written 2026-12-29
   before A14 was rerun, not fitted to the differences above): at a front point θ with λ = (λ_α, λ_β), let F be the
   free set of the Newton refinement's ε-active test at θ (spec §6; the entries not ε-active, in blocks with at least
   two of them), N the null space of the block sums on F, H = ∇²Φ_λ on N (as in the refinement: ∇²F_α, ∇²F_β exact,
   ∇²F_fit·v by central differences) and ρ = max(SPG_PG_TOL·max(S, ‖∇Φ‖∞), PG_FLOOR), the residual A9 allows. A
   point passing A9 differs from the stationary point θ* of its face by a gradient residual r on N with ‖r‖∞ ≤ ρ, so
   to first order θ − θ* = H⁻¹r. For each live component F_c (R73) let w_c = H⁻¹P_N∇F_c (minus the sensitivity
   ∂θ*/∂λ_c), solved by the refinement's preconditioned CG to its relative residual PN_CG_TOL. Then
   |F_c(θ) − F_c(θ*)| ≤ δ_c = ρ‖w_c‖₁, and, as ∇F_fit = −Σ_c λ_c∇F_c on N, |F_fit(θ) − F_fit(θ*)| ≤ δ_fit =
   ρΣ_c λ_c‖w_c‖₁. In S2's coordinates the point's tolerances are tol_u = δ_fit/(F_static − F_free) and tol_v_c =
   δ_c/F_c,free (1-D: the one component F_α + F_β; its tol_v applies to v_α and v_β). Two runs are compared at a point
   with max(1e-6, tol(run 1) + tol(run 2)) for u and for each v_c (each run is within its own bound of θ*, and θ* is
   the same in both by scale-freeness). A point whose curvature is not certified (CG meets pᵀHp ≤ 0, or does not
   reach PN_CG_TOL within |F| iterations) gets no allowance: its tolerance is 1e-6. Not covered, and so not
   allowed for: the second-order term of θ − θ*, a different θ* (another local minimum of the non-convex 2-D
   fit), and differences in what the point is computed from (θ_static, C_fit). The λ̂ part
   (1e-6), the point-count part and the α(t), β(t) part are unchanged. Measured before the amendment (branch
   smooth-2d-front at 54c60bb): A9 fixtures fail on tfopt 2-D only, 279 of 2498 points (14 KKT, 265 β multiplier,
   rel_err 1e-4 to 0.086); Pinto2023 tfopt alpha_beta 220 of 2500 (8 KKT, 212 β multiplier, rel_err 5e-4 to 0.15);
   A14 8 of 12 variants pass, failing tfopt 1-D time ×3 (2 points, Δv 3.0e-6), tfopt 1-D data ×10 (79 points,
   Δu 1.5e-6), tfopt 2-D time ×3 (2498 against 2499 points), tfopt 2-D data ×10 (2497 against 2500 points).

9. 2026-12-29, A9 precision clause (owner approval of issue #1, fix 3; written before it was measured, C and the
   probe fixed here). Every front point gets a `kkt_status`: `kkt` if pg ≤ SPG_PG_TOL·max(S, ‖∇Φ‖∞); otherwise
   `precision` if pg ≤ PG_FLOOR or the probe below passes; otherwise `fail`. The solver's stop (converged or its
   iteration limit) is reported beside it, not as part of it. The probe: d = P(θ − ∇Φ) − θ, the step pg measures (P
   the prox-projection, unit step); for s = 2⁻ᵏ, k = 0, 1, …, 52, Φ_λ(θ + s·d) ≥ Φ_λ(θ) − C·ulp(Φ_λ(θ)) with C = 4,
   Φ_λ = F_fit + λ_α F_α + λ_β F_β + h evaluated as the solver evaluates it (θ + s·d is feasible for s ≤ 1, on the
   segment between two feasible points). A point passes A9's KKT test, and counts as "passing A9" in A14, iff its
   `kkt_status` is not `fail`; the multiplier rule and its residual bound are unchanged. Measured before the
   amendment (develop at 19094b6): A9 pass on the fixtures and Pinto2023 (worst residual 1.000 of its bound, β
   multiplier rel_err 8.9e-5 against 1e-4); A14 8 of 12 variants pass, as in amendment 8's last line.

10. 2026-12-30, L1 variation (owner approval of `docs/l1-variation.md`, issue #1 fix 5; written before anything was
   measured). Gates of `weight_time_variation = "l1"` (spec §6), beside, not in place of, the L2 gates:
   - **Prox (unit test, phase 1).** The proximal step prox(v) = argmin ½‖x − v‖² + a·(c|x| + I_C)(x) +
     Σ_rows Σₘ wₘ|xₘ₊₁ − xₘ| by accelerated Chambolle–Pock, on generated problems (2-5 entries per block, 1-3 rows
     per block, 4-8 times, bounds [0, 1] and [0.1, 2], L1 weights 0 and 0.3, variation weights from 1e-3 to 10):
     (i) with every w = 0 it equals the block prox-projection to 1e-12 (∞-norm); (ii) with w large enough that every
     row is constant it equals the block prox of the time mean with a (corrected 2026-12-30 from "a/T": with
     xₘ = y the objective is T(½‖y − v̄‖² + a·g(y)) + const; on the test's bounds both give the same point, and the
     test checks both), to 1e-12; (iii) otherwise it agrees with an
     independent solve, projected gradient ascent on the same dual (step 1/‖K‖², 2·10⁵ iterations, from u = 0), to
     1e-9; (iv) its reported duality gap is ≥ 0 and its x feasible (sums to 1e-12, bounds exactly).
   - **A7-L1.** Both presets, both `vary`: every front point with λ̂ ≥ 1 is the static solution tiled, bit for bit,
     with F_α¹ = F_β¹ = 0; at λ̂ = 1 − 1e-3 the solution is not static (λ_max is tight).
   - **A9-L1.** Every finite front point: ‖prox(θ − ∇F) − θ‖∞ ≤ max(SPG_PG_TOL, PG_FLOOR) with SPG_PG_TOL as S4
     (no multiplier or SLSQP part: F_α¹ is nonsmooth).
   - **A14-L1.** A14's twelve variants under amendments 7 and 8 (tolerance 1e-6 where curvature is not certified).
   - **A8-L1.** Reported, no pass rule (the R104 layer was designed for the L2 penalty, R105).
   The design's "dense active-set QP" check of the prox is replaced by (iii) above (same purpose, an independent
   method on the same problem).
11. 2027-01-02, A0 TFOpt gene symbols (owner decision, R120; written before it was applied). TFOpt 0.4.0 replaces an
    accession's gene symbol with NaN when a later row of the same accession has none (`assemble`, pandas NaN is
    truthy); ptmweight keeps the symbol. A gene field where TFOpt has NaN and the same accession carries a symbol in
    an earlier row is this known difference: the gate lists every such field, and every other field must match
    exactly, as before. Measured before the amendment (`gates/results/a0_tfopt.json`, commit a9ae580): fail, 138 of
    151 checks pass, 11 fail (all in the ptmcurve bundle cases of part 4), 2 info; with that one TFOpt line patched
    in a scratch copy, 151 of 151.
    Widened 2027-01-02 (owner decision): a gene field where TFOpt has NaN, ptmweight has null and no row of the
    accession has a symbol (TFOpt with its NaN line corrected gives null too) is the same known difference. Measured
    before the widening (`gates/results/a0_tfopt.json`, commit 2474ec5): fail, 150 of 151, 19 known differences.
