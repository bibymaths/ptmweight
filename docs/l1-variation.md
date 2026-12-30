# L1 variation (issue #1 fix 5): design for the owner

Status: draft for the owner's approval (R108). Nothing here is implemented. The spec (§6) and ACCEPTANCE change only
once the owner accepts this; the tolerances below are proposed, fixed before any measurement.

## Setting

`weight_time_variation = "l2" | "l1"` (default `l2`, unchanged). With `l1`:

```
F_α¹ = Σ_{k,j} Σₘ |αₖⱼ(tₘ₊₁) − αₖⱼ(tₘ)| / Δτₘ      (b included)
F_β¹ = Σ_{j,s} Σₘ |βⱼₛ(tₘ₊₁) − βⱼₛ(tₘ)| / Δτₘ      (alpha_beta only)
Φ_λ  = F_fit + λ_α F_α¹ + λ_β F_β¹  (+ loss 5's c|β|)
```

Why: the static point satisfies Φ_λ's optimality conditions exactly for every λ ≥ λ_max, so the stiff end of the
front stops existing instead of being worked around, and a weight's path is piecewise constant: "did this edge
change, and when".

## Solver (owner's choice: exact, primal-dual)

SPG stays the outer method (BB step, non-monotone line search on differences, S3: |Δ'| − |Δ| per difference is
exact enough to compute directly). Its proximal step becomes

```
prox(v) = argmin_x ½‖x − v‖² + σ(λ_α F_α¹ + λ_β F_β¹)(x) + σ c|x| + I_C(x)
```

C = the sum-to-1 blocks and bounds of every time. The variation couples times within a row; C couples rows at a
time; the sum has no closed-form prox. It is computed by **accelerated Chambolle–Pock** (primal-dual, the strongly
convex variant, rate O(1/k²)): primal step = the existing exact block prox-projection; dual step = clip of the
weighted differences to |uₘ| ≤ σλ/Δτₘ. Stopped on its duality gap ≤ 1e-3 of SPG's own tolerance, dual variables
warm-started across SPG iterations. Hand-rolled (it is a projection, like the existing ones: rule 9).

## What changes around it

| part | L2 (today) | L1 (proposed) |
|---|---|---|
| λ scale (S1) | λ̂ = λ·C/C_fit | λ̂ = λ/λ_max, per component; λ_max by bisection on the exact test "θ_static = prox(θ_static − σ∇F)" (the set of λ passing it is [λ_max, ∞): KKT condition convex and growing in λ) |
| front | λ̂ ∈ [1e-6, 1e6], λ = ∞ point | λ̂ ∈ [lo, 1]; every λ̂ ≥ 1 is exactly the static point |
| KKT test (A9) | ‖P(θ − ∇Φ) − θ‖∞ ≤ tol | ‖prox(θ − ∇F) − θ‖∞ ≤ tol, same tol (S4) |
| Newton refinement | at SPG's iteration limit | not in phase 1 (TV is piecewise linear; a Newton step on the fused segments is phase 3 if A9 needs it) |
| gap fills | ε-constraint, augmented Lagrangian | bisection on λ only (issue fix 4a), down to λ ratio 1 + 1e-9; a pair still apart is a jump, reported as unresolved (the AL merit of a nonsmooth F_α¹ is not prox-friendly) |
| SLSQP polish | ε form | not run (F_α¹ is nonsmooth); A9's multiplier part does not apply |
| refined numerics (R107) | as today | the same four steps |
| selection, bands, outputs | — | unchanged; the bundle's manifest records `variation = "l1"` |

## Proposed gates (ACCEPTANCE amendment 10, fixed before measuring)

- **A7-L1:** for both presets and both `vary`, the front's points with λ̂ ≥ 1 are the static solution tiled, bit for
  bit, with F_α¹ = F_β¹ = 0; at λ̂ = 1 − 1e-3 the solution differs from static (λ_max is tight).
- **A9-L1:** every finite front point passes the prox-gradient KKT test above; no SLSQP part.
- **A14-L1:** A14's twelve variants and rule (amendments 7, 8, with tol = 1e-6 where curvature is not certified).
- **Prox unit test:** on small random blocks the Chambolle–Pock prox equals a dense quadratic programme's solution
  (an independent active-set solve in the test) to 1e-10, and its output satisfies the prox's optimality
  conditions.
- **A8-L1 (report only):** the R104 layer in L1 mode, α RMSE and ranks reported, no pass rule (the layer was
  designed for the L2 penalty, R105).

## Phases and size

1. Setting, F¹ terms and their S3 differences, the Chambolle–Pock prox with its unit test (about a day).
2. λ_max and the λ̂ scale, the 1-D and 2-D fronts with bisection fills, A7-L1 and A9-L1 (one to two days).
3. A14-L1, refined mode in L1, Newton on fused segments only if A9-L1 needs it, docs (one to two days).

Open for the owner: the default stays `l2`, and A8 is report-only in L1 mode.
